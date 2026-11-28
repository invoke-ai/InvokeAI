"""Class for Krea-2 model loading in InvokeAI."""

from abc import abstractmethod
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

import accelerate
import torch
from transformers import AutoConfig, AutoTokenizer

from invokeai.backend.model_manager.checkpoint_prefix import CheckpointPrefix
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    KREA2_DISCARDED_NATIVE_FINAL_LAYERS,
    Main_Checkpoint_Krea2_Config,
    Main_GGUF_Krea2_Config,
)
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_Config,
    Qwen3VLEncoder_GGUF_Config,
    Qwen3VLEncoder_Qwen3VLEncoder_Config,
)
from invokeai.backend.model_manager.load.load_default import (
    ModelLoader,
    _model_declared_skip_patterns,
)
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.generic_diffusers import GenericDiffusersLoader
from invokeai.backend.model_manager.load.model_util import calc_tokenizer_size_by_fs
from invokeai.backend.model_manager.load.quantized_embedding import materialize_quantized_embedding
from invokeai.backend.model_manager.qwen3_vl_labels import variant_label
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.model_manager.util.llamacpp_keys import convert_llamacpp_decoder_keys
from invokeai.backend.model_manager.util.qwen3_vl import (
    drop_qwen3vl_unloaded_keys,
    drop_qwen3vl_visual_tower,
    normalize_qwen3vl_rope_config,
    qwen3vl_target_key,
    qwen3vl_visual_tower_files,
    qwen3vl_visual_tower_nbytes,
    read_qwen3vl_visual_tower_tensors,
)
from invokeai.backend.quantization.fp8_scaled import (
    INPUT_SCALE_SUFFIXES,
    admit_mxfp8_scale_decode,
    attach_fp8_scales,
    cast_state_dict,
    count_fp8_weights,
    dequantize_fp8_scaled,
    detach_layer_sidechannel,
    extract_comfy_quant_hints,
    extract_fp8_scaled_layers,
    full_precision_hints_respected,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    reattach_layer_sidechannel,
    safetensors_backend,
    split_fp8_scaled_layers,
    strip_layer_path_prefix,
    warn_on_unattached_scales,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader
from invokeai.backend.quantization.int8_convrot import (
    drop_unconsumed_quantization_sidecars,
    extract_int8_convrot_markers,
    install_int8_convrot_layers,
    marker_layout,
    reject_unmarked_int8_weights,
    resolve_quantized_module_paths,
    split_int8_convrot_layers,
    swap_in_int8_linears,
)
from invokeai.backend.quantization.load_plan import reserve_for_load
from invokeai.backend.quantization.nvfp4 import (
    WEIGHT_SCALE_2_SUFFIX,
    install_nvfp4_layers,
    pop_nvfp4_layers,
    predict_nvfp4_install_host_size,
    predict_nvfp4_install_size,
)
from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
    _TOKENIZER_DIR as _QWEN3_VL_TOKENIZER_DIR,
)
from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
    build_qwen3_vl_processor,
    load_bundled_qwen3_vl_config_dict,
    load_bundled_qwen3_vl_tokenizer,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import HostMemoryReserver
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras, reject_incomplete_load

# Kept as a module-level alias: this helper moved to model_manager.util.qwen3_vl so the MiniMax H3
# loader can share it without importing across family loaders.
_normalize_qwen3vl_rope_config = normalize_qwen3vl_rope_config


def _to_plain_tensor(value: Any) -> Any:
    """Dequantize a GGMLTensor to a plain tensor (needed before reshape); pass others through."""
    if hasattr(value, "get_dequantized_tensor"):
        return value.get_dequantized_tensor()
    return value


def _put_unique_key(
    dest: dict[Any, Any], key: Any, value: Any, *, source: Any, source_of: dict[Any, Any], what: str
) -> None:
    """Assign ``dest[key] = value``, rejecting a collision produced by a different source key.

    These key normalizers map each source key to exactly one target key. A well-formed checkpoint is
    either fully native or already in the target layout, so two distinct source keys never collapse to
    the same target. A malformed *mixed-layout* checkpoint can, though — e.g. it carries both a native
    ``blocks.0.attn.wq.weight`` and an already-diffusers ``transformer_blocks.0.attn.to_q.weight`` that
    normalize to the same key. Silently overwriting would make the surviving tensor depend on dict
    iteration order, so reject with an actionable message instead of dropping one tensor.
    """
    if key in dest:
        raise RuntimeError(
            f"{what}: source keys {source_of.get(key)!r} and {source!r} both normalize to {key!r}. "
            "The checkpoint appears to mix native and target key layouts; refusing to silently drop "
            "one of the tensors."
        )
    dest[key] = value
    source_of[key] = source


def _int4_int8_split(markers: dict[str, dict[str, Any]]) -> str:
    """How the kept quantized layers divide into packed int4 and int8, for the load log."""
    int4 = sum(marker_layout(marker).packed_int4 for marker in markers.values())
    return f"{int4} int4, {len(markers) - int4} int8"


def _keep_rms_norms_in_fp32(model: torch.nn.Module) -> None:
    """Hold every `Krea2RMSNorm` weight in float32, as diffusers' `_keep_in_fp32_modules` does on a folder load.

    The norm upcasts its input to float32; a bf16 weight there both rounds `1 + weight` and makes torch skip the fused
    rms_norm kernel for the dtype mismatch (#10117). A GGUF stores these unquantized, so they are taken as stored
    rather than through the bf16 compute dtype.
    """
    from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm

    for module in model.modules():
        if not isinstance(module, Krea2RMSNorm):
            continue
        weight = module.weight
        if isinstance(weight, GGMLTensor):
            stored = weight.quantized_data
            weight = (
                stored
                if stored.is_floating_point() and stored.shape == weight.shape
                else weight.get_dequantized_tensor()
            )
        module.weight = torch.nn.Parameter(weight.detach().to(torch.float32), requires_grad=False)


def _stored_rms_norm_weights(model: torch.nn.Module, sd: dict[str, Any], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Float32 copies of the `Krea2RMSNorm` weights in `sd` that a cast to `dtype` would round: 16- or 32-bit floats of
    another dtype. Copies, because an mmap-backed view would pin the whole checkpoint file for the model's lifetime."""
    from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm

    keys = (f"{name}.weight" for name, module in model.named_modules() if isinstance(module, Krea2RMSNorm))
    return {
        key: tensor.to(torch.float32, copy=True)
        for key in keys
        if isinstance(tensor := sd.get(key), torch.Tensor)
        and tensor.is_floating_point()
        and tensor.element_size() >= 2
        and tensor.dtype != dtype
    }


def _is_native_krea2_format(sd: dict[str, Any]) -> bool:
    """Detect the native/ComfyUI Krea-2 key naming (e.g. GGUF) vs. the diffusers naming."""
    return any(
        isinstance(k, str) and (k.startswith(("blocks.", "txtfusion.", "first.")) or ".mod.lin" in k) for k in sd
    )


def _remap_native_layer_paths(layer_names: Any) -> dict[str, str]:
    """Map native/ComfyUI layer paths to their diffusers equivalents.

    ``_quantization_metadata`` names its layers in the checkpoint's own (native) scheme, but the
    scales are extracted after the state dict has been renamed. Rather than restating the rename
    rules - which would drift - each name is pushed through the real converter as a lone
    ``<name>.weight`` entry and the resulting key is read back.

    That assumes the module stores its parameter as ``weight``, which is true of every Linear and so
    of every nvfp4 layer, the one caller left -- and false of Krea-2's norms (``scale``) and
    modulation tables (``lin``). A caller that also has norms to place reads the conversion's own
    ``key_map`` instead of probing it; see the fp8 branch of ``_load_from_singlefile``.
    """
    mapping: dict[str, str] = {}
    for name in layer_names:
        if not isinstance(name, str):
            continue
        try:
            converted = _convert_krea2_native_to_diffusers({f"{name}.weight": torch.empty(0)})
        except Exception:
            continue
        for key in converted:
            if isinstance(key, str) and key.endswith(".weight"):
                mapping[name] = key[: -len(".weight")]
                break
    return mapping


def _drop_discarded_native_final_layers(sd: dict[str, Any]) -> dict[str, Any]:
    """Remove the dropped final-block projections together with their quantization metadata.

    An nvfp4 layer's global scale and any activation scale go too: left behind without its weight, the nvfp4 pass
    refuses a global scale as a malformed layer, and an activation scale would linger as an orphan.
    """
    doomed = {
        f"{path}{suffix}"
        for path in KREA2_DISCARDED_NATIVE_FINAL_LAYERS
        for suffix in (".weight", ".weight_scale", WEIGHT_SCALE_2_SUFFIX, ".comfy_quant", *INPUT_SCALE_SUFFIXES)
    }
    if not doomed & set(sd):
        return sd
    return {k: v for k, v in sd.items() if k not in doomed}


def _convert_krea2_native_to_diffusers(sd: dict[str, Any], *, key_map: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert a native/ComfyUI-format Krea-2 state dict (e.g. GGUF) to diffusers Krea2Transformer2DModel keys.

    Top-level module renames::

        blocks.N.*           -> transformer_blocks.N.*
        txtfusion.*          -> text_fusion.*
        first.*              -> img_in.*
        tmlp.0/2.*           -> time_embed.linear_1/2.*
        tproj.1.*            -> time_mod_proj.*
        txtmlp.0/1/3.*       -> txt_in.norm / linear_1 / linear_2.*
        last.linear/norm/modulation -> final_layer.linear / norm.weight / scale_shift_table

    Within every transformer / text-fusion block::

        attn.wq/wk/wv/wo            -> attn.to_q/to_k/to_v/to_out.0
        attn.gate                   -> attn.to_gate
        attn.qknorm.qnorm/knorm.scale -> attn.norm_q/norm_k.weight
        mlp.gate/up/down            -> ff.gate/up/down
        prenorm/postnorm.scale      -> norm1/norm2.weight
        mod.lin (6*H,)              -> scale_shift_table (6, H)

    The original final-block ``last.down``/``last.up`` projections have no counterpart in the diffusers
    ``Krea2FinalLayer`` (a clean AdaLN + linear) and are dropped.
    """
    new_sd: dict[str, Any] = {}
    source_of: dict[Any, Any] = {}
    for key, value in sd.items():
        if not isinstance(key, str):
            _put_unique_key(new_sd, key, value, source=key, source_of=source_of, what="Krea-2 checkpoint")
            continue
        # Drop original-only final-block projections (no diffusers equivalent).
        if key in tuple(f"{p}.weight" for p in KREA2_DISCARDED_NATIVE_FINAL_LAYERS):
            continue

        k = key
        # Top-level module prefixes.
        if k.startswith("blocks."):
            k = "transformer_blocks." + k[len("blocks.") :]
        elif k.startswith("txtfusion."):
            k = "text_fusion." + k[len("txtfusion.") :]
        elif k.startswith("first."):
            k = "img_in." + k[len("first.") :]
        elif k.startswith("tmlp.0."):
            k = "time_embed.linear_1." + k[len("tmlp.0.") :]
        elif k.startswith("tmlp.2."):
            k = "time_embed.linear_2." + k[len("tmlp.2.") :]
        elif k.startswith("tproj.1."):
            k = "time_mod_proj." + k[len("tproj.1.") :]
        elif k == "txtmlp.0.scale":
            k = "txt_in.norm.weight"
        elif k.startswith("txtmlp.1."):
            k = "txt_in.linear_1." + k[len("txtmlp.1.") :]
        elif k.startswith("txtmlp.3."):
            k = "txt_in.linear_2." + k[len("txtmlp.3.") :]
        elif k.startswith("last.linear."):
            # Prefix rather than an exact match per suffix: a quantized build carries
            # `last.linear.weight_scale` too, and an exact rule leaves it behind under the old name
            # -- which the loader only notices as a missing scale, well after the rename.
            k = "final_layer.linear." + k[len("last.linear.") :]
        elif k == "last.norm.scale":
            k = "final_layer.norm.weight"
        elif k == "last.modulation.lin":
            k = "final_layer.scale_shift_table"
            # Krea2FinalLayer.scale_shift_table is (2, hidden) (scale, shift). Reshape the flat native
            # table just like the per-block (6, hidden) tables below - otherwise load_state_dict(assign=True)
            # installs a wrong-shaped 1-D parameter (which the meta-only completeness guard cannot catch)
            # and the final layer fails at inference.
            value = torch.as_tensor(_to_plain_tensor(value)).reshape(2, -1)

        # Within-block sub-module renames (apply to transformer_blocks.* and text_fusion.*).
        k = k.replace(".attn.wq.weight", ".attn.to_q.weight")
        k = k.replace(".attn.wk.weight", ".attn.to_k.weight")
        k = k.replace(".attn.wv.weight", ".attn.to_v.weight")
        k = k.replace(".attn.wo.weight", ".attn.to_out.0.weight")
        k = k.replace(".attn.gate.weight", ".attn.to_gate.weight")
        k = k.replace(".attn.qknorm.qnorm.scale", ".attn.norm_q.weight")
        k = k.replace(".attn.qknorm.knorm.scale", ".attn.norm_k.weight")
        k = k.replace(".mlp.gate.weight", ".ff.gate.weight")
        k = k.replace(".mlp.up.weight", ".ff.up.weight")
        k = k.replace(".mlp.down.weight", ".ff.down.weight")
        k = k.replace(".prenorm.scale", ".norm1.weight")
        k = k.replace(".postnorm.scale", ".norm2.weight")

        # Per-image-block modulation table: flat (6*H,) -> (6, H).
        if k.endswith(".mod.lin"):
            k = k[: -len(".mod.lin")] + ".scale_shift_table"
            value = torch.as_tensor(_to_plain_tensor(value)).reshape(6, -1)

        _put_unique_key(new_sd, k, value, source=key, source_of=source_of, what="Krea-2 checkpoint")
        if key_map is not None:
            key_map[key] = k
    return new_sd


# Default Krea2Transformer2DModel config (from the Krea-2-Turbo transformer/config.json). Used when
# loading a bare single-file checkpoint that has no accompanying config.json.
KREA2_TRANSFORMER_CONFIG = {
    "attention_head_dim": 128,
    "axes_dims_rope": [32, 48, 48],
    "in_channels": 64,
    "intermediate_size": 16384,
    "norm_eps": 1e-05,
    "num_attention_heads": 48,
    "num_key_value_heads": 12,
    "num_layers": 28,
    "num_layerwise_text_blocks": 2,
    "num_refiner_text_blocks": 2,
    "num_text_layers": 12,
    "rope_theta": 1000.0,
    "text_hidden_dim": 2560,
    "text_intermediate_size": 6912,
    "text_num_attention_heads": 20,
    "text_num_key_value_heads": 20,
    "timestep_embed_dim": 256,
}


def _qwen3vl_tower_key(key: str) -> str:
    """A visual-tower checkpoint key relative to the tower (``model.visual.blocks.0...`` -> ``blocks.0...``)."""
    return qwen3vl_target_key(key)[len("visual.") :]


def _remap_qwen3vl_tower_keys(entries: dict[str, Any], *, key_map: dict[str, str] | None = None) -> dict[str, Any]:
    """Re-key tower tensors, or nvfp4 payloads by layer path, relative to the tower, refusing collisions.

    `key_map` records old key -> new key when given, for `resolve_quantized_module_paths`.
    """
    out: dict[str, Any] = {}
    source_of: dict[Any, Any] = {}
    for key, value in entries.items():
        new_key = _qwen3vl_tower_key(key)
        _put_unique_key(out, new_key, value, source=key, source_of=source_of, what="Qwen3-VL vision tower")
        if key_map is not None:
            key_map[key] = new_key
    return out


def _load_qwen3vl_visual_tower(
    files: list[Path],
    vision_config: Any,
    dtype: torch.dtype,
    *,
    reserve: HostMemoryReserver,
) -> torch.nn.Module:
    """Build a Qwen3-VL vision tower from the ``visual.*`` tensors of `files`, reading nothing else.

    Serves `SubModelType.VisionEncoder`: the encoders here drop their tower (see `drop_qwen3vl_visual_tower`),
    and edit modes (Krea-2, Qwen-Image-2.1) load it as its own cache entry, only when a prompt has reference images.

    The tower ends up at the compute dtype whatever the container, except for its quantized Linears, which are
    handled as on the encoder path: a ComfyUI ``int8_tensorwise`` repack's stay int8 as `Int8ConvrotLinear`, and
    Comfy ``nvfp4`` layers stay packed as `NVFP4Linear`. The single files seen so far, fp8_scaled and both nvfp4
    builds, store the tower in BF16, so the nvfp4 path is for repacks that pack the tower too. A scaled-fp8 tower
    would be folded to the compute dtype: at ~0.8 GiB it does not earn an fp8 matmul path of its own.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    what = "Qwen3-VL vision tower"
    mapped_storage_ids: set[int] = set()
    sd: dict[str, Any] = dict(read_qwen3vl_visual_tower_tensors(files, mapped_storage_ids))
    if not sd:
        raise RuntimeError(
            f"{', '.join(str(f) for f in files) or 'This encoder'} carries no Qwen3-VL vision tower weights, so it "
            "cannot read reference images. Use a Diffusers model's own encoder, or a Qwen3-VL encoder file or folder "
            "that includes the vision tower."
        )
    # The nvfp4 layers leave first, as on the encoder path: the sidecar drop below strips the markers that name
    # them, and the fp8 extraction discards their block scales. Each header names its layers in the key space `sd`
    # is still in. Identification ignores the tower, so this is where an undecodable tower layer is refused.
    header_layers: dict[str, Any] = {}
    for path in files:
        header_layers.update(parse_quantization_metadata(read_safetensors_metadata(path)))
    try:
        nvfp4_payloads = pop_nvfp4_layers(sd, header_layers=header_layers)
    except ValueError as e:
        raise ValueError(f"The {what}, which reference images need, cannot be loaded: {e}") from e
    # Markers are read in the checkpoint's key space, before the rename, as on the encoder path.
    int8_markers = extract_int8_convrot_markers(sd)
    reject_unmarked_int8_weights(sd, int8_markers, what)
    sd = drop_unconsumed_quantization_sidecars(sd)
    key_map: dict[str, str] = {}
    sd = _remap_qwen3vl_tower_keys(sd, key_map=key_map)
    nvfp4_payloads = _remap_qwen3vl_tower_keys(nvfp4_payloads)

    with accelerate.init_empty_weights():
        tower = Qwen3VLVisionModel._from_config(vision_config)
    skip_patterns = _model_declared_skip_patterns(tower)

    if int8_markers:
        install_int8_convrot_layers(
            tower,
            sd,
            resolve_quantized_module_paths(int8_markers, key_map),
            dtype,
            architecture=what,
            reserve=reserve,
            skip_patterns=skip_patterns,
            # The branch's only reservation, and the nvfp4 layers are no longer in `sd`.
            extra_reserved_bytes=predict_nvfp4_install_size(tower, nvfp4_payloads, dtype, skip_patterns),
            extra_host_bytes=predict_nvfp4_install_host_size(tower, nvfp4_payloads, dtype, skip_patterns),
            source_tensors_mapped=mapped_storage_ids,
        )
    else:
        # Whole keys were renamed, so each `.weight_scale` still sits beside its `.weight`.
        fp8_layers = extract_fp8_scaled_layers(sd)
        reserve_for_load(
            reserve,
            sd,
            dtype,
            keep_fp8=False,
            model=tower,
            fp8_layers=fp8_layers,
            nvfp4_payloads=nvfp4_payloads,
            skip_patterns=skip_patterns,
            source_tensors_mapped=mapped_storage_ids,
        )
        dequantize_fp8_scaled(sd, fp8_layers, dtype)
        fp8_layers = {}
        cast_state_dict(sd, dtype, keep_fp8=False, model=tower)

    install_nvfp4_layers(tower, sd, nvfp4_payloads, dtype, skip_patterns)
    load_state_dict_ignoring_extras(tower, sd, source=what, assign=True, allow_missing=True)
    _reject_incomplete_load(tower, what=what)
    return tower


@ModelLoaderRegistry.register(base=BaseModelType.Krea2, type=ModelType.Main, format=ModelFormat.Diffusers)
class Krea2DiffusersModel(GenericDiffusersLoader):
    """Class to load Krea-2 main models (Krea-2-Turbo) in diffusers format.

    Loads every submodel (transformer, vae, text_encoder, tokenizer, scheduler) from the diffusers
    pipeline folder via the class names declared in model_index.json. The transformer resolves to
    diffusers' ``Krea2Transformer2DModel`` (only available in diffusers main / >=0.39); the VAE to
    ``AutoencoderKLQwenImage`` and the text encoder to ``Qwen3VLModel``.

    Two submodels are not in model_index.json: ``vision_encoder``, the Qwen3-VL vision tower read from the
    ``visual.*`` tensors of ``text_encoder/`` (the text encoder drops it), and ``processor``, which wraps the
    pipeline's tokenizer for reference images. Krea-2's edit mode loads both only when a prompt has references.
    """

    _bfloat16_safe = True

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.VisionEncoder:
            return qwen3vl_visual_tower_nbytes(qwen3vl_visual_tower_files(model_path / SubModelType.TextEncoder.value))
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return calc_tokenizer_size_by_fs(model_path / SubModelType.Tokenizer.value)
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return calc_tokenizer_size_by_fs(model_path / SubModelType.Tokenizer.value, include_runtime_overhead=True)
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if isinstance(config, Checkpoint_Config_Base):
            raise NotImplementedError("CheckpointConfigBase is not implemented for the Krea-2 diffusers loader.")

        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading main pipelines.")

        model_path = Path(config.path)

        # model_index.json declares the tokenizer as the slow `Qwen2Tokenizer`, which requires
        # vocab.json/merges.txt. Krea-2 ships only a fast tokenizer.json, so load via AutoTokenizer
        # (which resolves to Qwen2TokenizerFast from tokenizer.json).
        #
        # Krea-2's tokenizer_config.json stores `extra_special_tokens` as a list (the special tokens
        # are already baked into tokenizer.json as added tokens). Newer transformers expects a dict and
        # crashes on the list, so override it with an empty dict — the special tokens are still
        # recognized from tokenizer.json.
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            tokenizer = AutoTokenizer.from_pretrained(
                model_path / SubModelType.Tokenizer.value, local_files_only=True, extra_special_tokens={}
            )
            return tokenizer if submodel_type is SubModelType.Tokenizer else build_qwen3_vl_processor(tokenizer)

        if submodel_type is SubModelType.VisionEncoder:
            encoder_path = model_path / SubModelType.TextEncoder.value
            return _load_qwen3vl_visual_tower(
                qwen3vl_visual_tower_files(encoder_path),
                AutoConfig.from_pretrained(encoder_path, local_files_only=True).vision_config,
                self._decision(config, submodel_type).dtype,
                reserve=self._ram_cache.make_room,
            )

        load_class = self.get_hf_load_class(model_path, submodel_type)
        repo_variant = config.repo_variant if isinstance(config, Diffusers_Config_Base) else None
        variant = repo_variant.value if repo_variant else None
        model_path = model_path / submodel_type.value

        # Reuse the constructor dtype that selected the shared-weight key.
        dtype = self._decision(config, submodel_type).dtype

        extra_kwargs: dict[str, Any] = {}
        if submodel_type is SubModelType.TextEncoder:
            # Krea-2's Qwen3-VL text_encoder config stores rope settings under `rope_parameters`, but the
            # installed transformers' Qwen3VL rotary embedding reads `rope_scaling` (None here) → crash.
            # Patch the config so rope_scaling mirrors rope_parameters before instantiating the model.
            te_config = _normalize_qwen3vl_rope_config(AutoConfig.from_pretrained(model_path, local_files_only=True))
            extra_kwargs["config"] = te_config

        try:
            result: AnyModel = load_class.from_pretrained(
                model_path,
                torch_dtype=dtype,
                variant=variant,
                **extra_kwargs,
            )
        except OSError as e:
            if variant and "no file named" in str(e):
                # try without the variant, just in case the user's preferences changed
                result = load_class.from_pretrained(model_path, torch_dtype=dtype, **extra_kwargs)
            else:
                raise e

        if submodel_type is SubModelType.TextEncoder:
            # The bundled encoder is the same Qwen3-VL as the standalone one, and this is the path a
            # user gets by default: the loader node falls back to the pipeline's encoder whenever no
            # standalone one is wired up, which is how the "Krea-2 Turbo" starter model is used.
            # Without this, that install keeps the ~0.8 GiB the standalone install no longer pays.
            drop_qwen3vl_visual_tower(result)

        result = self._apply_fp8_layerwise_casting(result, config, submodel_type)
        return result


@ModelLoaderRegistry.register(base=BaseModelType.Krea2, type=ModelType.Main, format=ModelFormat.Checkpoint)
class Krea2CheckpointModel(ModelLoader):
    """Class to load Krea-2 transformer models from single-file checkpoints (safetensors).

    Handles plain bf16/fp16 checkpoints, ComfyUI 'scaled fp8' checkpoints (fp8 weight +
    ``.weight_scale``) and ComfyUI 'int8_tensorwise' checkpoints (int8 weight + per-output-channel
    ``.weight_scale`` + a ``.comfy_quant`` marker, optionally convrot-rotated), in both the diffusers
    and native/ComfyUI key naming. Apply the fp8-storage setting to keep the (large) transformer
    fp8-resident (not for an int8 or int4 build, which keeps every layer as shipped); otherwise it loads in
    full precision.

    The int8 build stays int8-resident: `swap_in_int8_linears` installs `Int8ConvrotLinear`, which
    holds the stored codes and dequantizes per forward, so a 12.0 GiB checkpoint stays 12.0 GiB.
    What it does not get is int8 *compute* -- that needs a kernel InvokeAI does not have yet -- so
    the saving here is resident memory, not speed. The packed int4 builds (`convrot_w4a4`,
    `int4_tensorwise`), usually mixed with int8 layers, stay packed the same way as
    `Int4ConvrotLinear`; some name their layers only in the safetensors header. ComfyUI's 'nvfp4'
    build, whose layers the header names too, stays packed as `NVFP4Linear`.
    """

    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only CheckpointConfigBase models are supported here.")

        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                f"Only Transformer submodels are supported. Received: {submodel_type.value if submodel_type else 'None'}"
            )
        return self._load_from_singlefile(config)

    def _load_from_singlefile(self, config: AnyModelConfig) -> AnyModel:
        from diffusers import Krea2Transformer2DModel

        if not isinstance(config, Main_Checkpoint_Krea2_Config):
            raise TypeError(f"Expected Main_Checkpoint_Krea2_Config, got {type(config).__name__}.")
        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        _keep, model_dtype = self._storage_format(config, SubModelType.Transformer)

        # Discard what the key conversion below would discard anyway, before anything is spent on
        # it: not even read. One repack quantizes `last.up` with a blockwise scale grid this decode does not
        # implement; refusing a tensor that is on its way to the bin would be an odd way to fail.
        sd = load_safetensors_checkpoint(
            model_path,
            select=lambda names: _drop_discarded_native_final_layers(CheckpointPrefix.detect(names).strip(names)),
        )
        metadata = read_safetensors_metadata(model_path, self._logger)
        sd = CheckpointPrefix.detect(sd).strip(sd)

        # Comfy's nvfp4 build names its layers in the header, natively. Take them out before either side-channel
        # format below reads a scale: both pair every `weight_scale` with its weight, and the key conversion would
        # rename the packed codes without their global scale. `install_nvfp4_layers` puts them back, packed, under
        # their diffusers paths once the model exists. The key scheme is read once, here, for the layers and for
        # both branches below.
        header_layers = strip_layer_path_prefix(parse_quantization_metadata(metadata))
        native = _is_native_krea2_format(sd)
        nvfp4_payloads = pop_nvfp4_layers(sd, header_layers=header_layers)
        if nvfp4_payloads and native:
            path_map = _remap_native_layer_paths(nvfp4_payloads)
            nvfp4_payloads = {path_map.get(path, path): payload for path, payload in nvfp4_payloads.items()}

        # Two ComfyUI side-channel formats reach this loader and a checkpoint carries one or the
        # other, so the format is decided once here. `int8_tensorwise` has to be recognised before
        # the key conversion below: that conversion renames `.weight` by substring and so carries a
        # sibling `.weight_scale` along but NOT `.comfy_quant`, which would separate an int8 weight
        # from the marker that says it is rotated. Taken down the fp8 path instead, such a weight
        # would be scaled but never un-rotated -- a state dict that loads cleanly and generates
        # noise.
        # The packed int4 layouts are recognised here too, and from the header as well as per tensor: the
        # Starnodes converter writes its int4 and int8 builds with the header entries alone.
        int8_markers = extract_int8_convrot_markers(sd, accept_int4=True, header_layers=header_layers)

        # Outside the branch on purpose -- see the helper, which explains why. Z-Image has always
        # had this; Krea-2 did not, so an int8 weight whose marker was missing or unparseable was
        # cast to the compute dtype as raw codes and loaded silently.
        reject_unmarked_int8_weights(sd, int8_markers, "Krea-2", header_layers=header_layers)

        if int8_markers:
            sd = drop_unconsumed_quantization_sidecars(sd)
            # Native/ComfyUI key naming → diffusers Krea2Transformer2DModel keys.
            key_map: dict[str, str] = {}
            if native:
                sd = _convert_krea2_native_to_diffusers(sd, key_map=key_map)
            quantized = resolve_quantized_module_paths(int8_markers, key_map)
        else:
            # Per-layer `.comfy_quant` markers are read first (they are popped out of `sd` here, before
            # the key conversion). Checkpoints ship the flags in either the header or these markers;
            # without both, a checkpoint using only the per-tensor form has its
            # full_precision_matrix_mult layers silently multiplied in fp8. The header wins on the rare
            # checkpoint carrying both. Header names carry the prefix that was just stripped off the
            # state dict, so strip it from them too or they match nothing.
            layer_hints = {**extract_comfy_quant_hints(sd), **header_layers}
            if native:
                # Take the quantization side channel out before renaming. The converter renames
                # ".weight"-suffixed keys by substring and five more by whole-key equality, so a sibling
                # ".scale_weight", ".input_scale", or any scale on one of the equality-renamed keys
                # (e.g. `last.linear.weight_scale`) would be left behind at its old path while the
                # weight moves — and then silently dropped, leaving the weight unscaled.
                detached = detach_layer_sidechannel(sd)
                key_map = {}
                sd = _convert_krea2_native_to_diffusers(sd, key_map=key_map)
                # The metadata and the detached scales still name layers natively; rename both the way
                # the conversion just renamed their weights, or the scales are orphaned and the per-layer
                # flags (notably full_precision_matrix_mult) match nothing. Read from what the converter
                # did rather than inferred by probing it: a native norm stores its parameter as `scale`,
                # so `blocks.0.prenorm.scale` became `transformer_blocks.0.norm1.weight`, and a probe of
                # `blocks.0.prenorm.weight` matches no norm rule at all.
                #
                # Only a destination ending in `.weight` names a module a scale can hang on.
                # `blocks.0.mod.lin` became `transformer_blocks.0.scale_shift_table`, whose stem is a real
                # module; mapping it would reattach the scale there, count it as placed, and let
                # extraction drop it in silence. Left unmapped, it is reported below instead.
                path_map = {
                    native.rsplit(".", 1)[0]: converted[: -len(".weight")]
                    for native, converted in key_map.items()
                    if "." in native and converted.endswith(".weight")
                }
                orphaned = reattach_layer_sidechannel(sd, detached, path_map)
                if orphaned:
                    # INFO, not DEBUG: a dropped scale leaves its weight off by 1/weight_scale with no
                    # other symptom, so the one line that mentions it must be visible by default.
                    self._logger.info(
                        f"Krea-2: dropped quantization side-channel for {len(orphaned)} module(s) with no "
                        f"diffusers counterpart (e.g. {orphaned[0]})."
                    )
                layer_hints = {path_map.get(name, name): hints for name, hints in layer_hints.items()}

            # MXFP8 extraction widens compact scale grids before the regular reservation below can account for
            # them. Admit that decode peak first; the file-sized reservation already covers the compact source grids.
            admit_mxfp8_scale_decode(sd, layer_hints, self._ram_cache.make_room)
            # ComfyUI 'scaled fp8' checkpoints (fp8 weight + .weight_scale, optionally .input_scale).
            fp8_layers = extract_fp8_scaled_layers(sd, layer_hints=layer_hints)
            keep_fp8 = self._keep_fp8_weights(config, SubModelType.Transformer)

        with accelerate.init_empty_weights():
            model = Krea2Transformer2DModel(**KREA2_TRANSFORMER_CONFIG)
        # Honor the model's own precision-sensitive list on every path below. Krea-2 declares `time_embed` and the
        # `norm*` modules; `time_embed.linear_1/linear_2` are ordinary quantized Linears in a ComfyUI export, and a
        # module that reads its own weight's dtype finds a quantized dtype on a module left quantized.
        skip_patterns = _model_declared_skip_patterns(model)
        # A merged file's bundled submodels are not this model's: their dense weights fall to `strict=False` below,
        # and their packed layers go the same way instead of naming no module. The rest are added to either
        # reservation below as they will be held, since a reservation makes that much room rather than adding to one.
        modules = {name for name, _ in model.named_children()}
        nvfp4_payloads = {path: payload for path, payload in nvfp4_payloads.items() if path.split(".", 1)[0] in modules}
        nvfp4_bytes = predict_nvfp4_install_size(model, nvfp4_payloads, model_dtype, skip_patterns)
        # The casts below round every float to `model_dtype` before `_keep_rms_norms_in_fp32` widens the norms, so
        # hold back their stored copies or they arrive rounded (#10117). They are vectors; no reservation needed.
        stored_norms = _stored_rms_norm_weights(model, sd, model_dtype)

        if int8_markers:
            # A merged file's bundled submodels are in `sd` too -- this loader does not
            # prefix-filter them out and never loads them -- so the scale check inside is the one
            # that asks the model, not the dict.
            quantized = install_int8_convrot_layers(
                model,
                sd,
                quantized,
                model_dtype,
                architecture="Krea-2",
                reserve=self._ram_cache.make_room,
                skip_patterns=skip_patterns,
                extra_reserved_bytes=nvfp4_bytes,
                extra_host_bytes=predict_nvfp4_install_host_size(model, nvfp4_payloads, model_dtype, skip_patterns),
                source_tensors_mapped=source_tensors_mapped,
            )
            self._logger.info(
                f"Krea-2: kept {len(quantized)} of {len(int8_markers)} layer(s) quantized "
                f"({_int4_int8_split(quantized)}; dequantized per forward)"
            )
            # The fp8 reporting below is keyed on these; an int8 checkpoint keeps neither.
            fp8_layers = {}
            kept = 0
        else:
            # Reserve before anything below widens a weight -- the fold and the split both do, and
            # reserving afterwards lets either peak land on a cache that was only ever sized for the
            # file. `scaled_layers` is what keeps the prediction honest where the weights are kept:
            # the split also widens layers whose scale layout `scaled_mm` cannot apply, and without
            # the mapping the prediction would charge those 1 byte/element and arrive at 2. Where
            # they are not kept the prediction charges every float at `model_dtype`, folded yet or
            # not, so the number is the same on either side of the fold -- what changes is when the
            # room exists.
            reserve_for_load(
                self._ram_cache.make_room,
                sd,
                model_dtype,
                keep_fp8=keep_fp8,
                model=model,
                skip_patterns=skip_patterns,
                fp8_layers=fp8_layers,
                nvfp4_payloads=nvfp4_payloads,
                source_tensors_mapped=source_tensors_mapped,
            )

            if fp8_layers and not keep_fp8:
                # Neither consumer asked for them: keeping them quantized would halve VRAM but
                # dequantize on every forward, so fold the scales into the weights.
                dequantize_fp8_scaled(sd, fp8_layers, model_dtype)
                fp8_layers = {}

            # Scaled layers the cast would dequantize anyway (skip patterns, non-Linear weights) are
            # folded by the split, with their scale applied. Left to `cast_state_dict` they would be
            # cast *without* it and `attach_fp8_scales` would then skip them for no longer being fp8 —
            # a weight silently off by 1/weight_scale. Krea-2's `time_embed.linear_1/linear_2` are
            # ordinary quantized Linears in a ComfyUI export and match the model's `time_embed` pattern.
            fp8_layers = split_fp8_scaled_layers(sd, fp8_layers, model_dtype, model=model, skip_patterns=skip_patterns)
            # A checkpoint with raw fp8 weights (fp8 tensors and no weight_scale) yields no fp8_layers at
            # all, but its weights are still usable on the tensor cores, so the same `keep_fp8` covers
            # both kinds.
            kept = cast_state_dict(
                sd,
                model_dtype,
                keep_fp8=keep_fp8,
                model=model,
                skip_patterns=skip_patterns,
            )

        if nvfp4_payloads:
            packed = install_nvfp4_layers(model, sd, nvfp4_payloads, model_dtype, skip_patterns)
            self._logger.info(f"Krea-2: kept {packed} of {len(nvfp4_payloads)} nvfp4 layer(s) packed.")

        sd.update(stored_norms)
        load_state_dict_ignoring_extras(
            model, sd, source="Krea-2 single-file checkpoint", assign=True, allow_missing=True
        )
        _reject_incomplete_load(model, what="Krea-2 single-file checkpoint")
        # `assign=True` aliases every param to its `sd` tensor. Drop the dict's references before
        # the FP8 cast, or each param's `model_dtype` original stays reachable while its fp8 copy is
        # allocated, overshooting the `make_room()` reservation above by ~50%.
        sd.clear()

        if kept and not fp8_layers:
            # Raw fp8: no scales to attach, but say so — otherwise the tensor-core path is invisible,
            # and the only other fp8 log line (the scaled one below) never fires for this checkpoint.
            self._logger.info(
                f"Krea-2: kept {kept} raw fp8 weight(s) quantized (no weight_scale in the checkpoint); "
                "they will run on the fp8 tensor cores with unit scaling."
            )

        if fp8_layers:
            attached = attach_fp8_scales(model, fp8_layers)
            self._logger.info(
                f"Krea-2: kept {attached} layer(s) in fp8 (scaled fp8 checkpoint, kept for {self._fp8_kept_reason()})"
            )
            warn_on_unattached_scales(self._logger, "Krea-2", attached, fp8_layers)
            # Marked layers dequantize on every forward instead of using the tensor cores, which is
            # the single biggest lever on how much fp8_compute actually buys for a given checkpoint.
            # Surface it: otherwise "fp8_compute is on but barely faster" has no visible cause.
            marked = sum(1 for layer in fp8_layers.values() if layer.full_precision_matmul)
            if marked:
                if full_precision_hints_respected():
                    self._logger.info(
                        f"Krea-2: {marked} of {len(fp8_layers)} layer(s) are marked "
                        "full_precision_matrix_mult and will dequantize per forward. Set "
                        "fp8_compute_full_precision_hints=false to run them on the fp8 tensor cores "
                        "instead (faster, but overrides the checkpoint producer's instruction)."
                    )
                else:
                    self._logger.info(
                        f"Krea-2: ignoring the full_precision_matrix_mult marker on {marked} layer(s) "
                        "(fp8_compute_full_precision_hints=false)."
                    )
            # `fp8_storage` exists to *create* fp8 weights from full-precision ones. Here they are
            # already fp8 -- kept either by the matmul or by that setting itself -- so the cast has
            # nothing to add. Say so, otherwise a user who enabled it cannot tell whether it took.
            default_settings = getattr(config, "default_settings", None)
            if default_settings is not None and getattr(default_settings, "fp8_storage", None):
                self._logger.info(
                    "Krea-2: fp8_storage is satisfied by the checkpoint itself - its weights are already "
                    "fp8 and are kept that way, so the layerwise cast is skipped."
                )
            # The layerwise-casting path exists to *produce* fp8 weights from full-precision ones. The
            # checkpoint already is fp8, and its hooks would cast back to the compute dtype without
            # applying weight_scale, so it must not run here.
            _keep_rms_norms_in_fp32(model)
            return model

        _keep_rms_norms_in_fp32(model)
        # Honor the fp8-storage setting (re-quantizes the dequantized weights to fp8-resident on CUDA).
        model = self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Krea2, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class Krea2GGUFCheckpointModel(ModelLoader):
    """Class to load GGUF-quantized Krea-2 transformer models (single-file).

    GGUF ships only the transformer; the VAE (Qwen-Image), Qwen3-VL encoder, tokenizer and scheduler
    are sourced separately by the Krea-2 model-loader invocation (mix-and-match, like Z-Image/FLUX).
    The GGML tensors stay quantized and are dequantized on-the-fly during inference. ComfyUI-GGUF's
    ``Q8_CR`` and ``Q4_CR`` layers arrive from `gguf_sd_loader` as an ``int8_tensorwise`` or
    ``int4_tensorwise`` export and stay quantized as `Int8ConvrotLinear` or `Int4ConvrotLinear`, beside
    whatever GGML-quantized layers the same file mixes in.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only CheckpointConfigBase models are supported here.")
        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                f"Only Transformer submodels are supported. Received: {submodel_type.value if submodel_type else 'None'}"
            )
        return self._load_from_gguf(config)

    def _load_from_gguf(self, config: AnyModelConfig) -> AnyModel:
        from diffusers import Krea2Transformer2DModel

        if not isinstance(config, Main_GGUF_Krea2_Config):
            raise TypeError(f"Expected Main_GGUF_Krea2_Config, got {type(config).__name__}.")

        model_path = Path(config.path)
        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_krea2_transformer_dtype(is_gguf=True, device=target_device)

        # GGMLTensor wrappers (kept on CPU; dequantized on-the-fly by the cache during inference).
        sd = gguf_sd_loader(model_path, compute_dtype=compute_dtype, convrot="decode")
        sd = CheckpointPrefix.detect(sd).strip(sd)
        # As in the single-file loader: the key conversion drops these weights but not their markers.
        sd = _drop_discarded_native_final_layers(sd)
        # Before the key conversion, which carries `.weight_scale` along with its weight but not
        # `.comfy_quant` -- see the single-file loader above.
        int8_markers = extract_int8_convrot_markers(sd, accept_int4=True)
        # An `I8` tensor the metadata does not claim is still a GGMLTensor of dtype int8, and `gguf` has
        # no dequantizer for it: without this it fails on the first denoise step instead of here.
        # GGUF has no safetensors header: its quantization metadata already arrived as per-tensor markers.
        reject_unmarked_int8_weights(sd, int8_markers, "Krea-2 GGUF", header_layers={})
        # GGUF conversions use the native/ComfyUI compact key naming; remap to diffusers keys.
        key_map: dict[str, str] = {}
        if _is_native_krea2_format(sd):
            sd = _convert_krea2_native_to_diffusers(sd, key_map=key_map)

        with accelerate.init_empty_weights():
            model = Krea2Transformer2DModel(**KREA2_TRANSFORMER_CONFIG)

        if int8_markers:
            # Not `install_int8_convrot_layers`: its cast and RAM reservation are for a state dict of
            # dense tensors, and casting a GGMLTensor to another dtype raises. Everything else in this
            # file stays the GGMLTensor it already is, so only the split and the swap apply.
            quantized = split_int8_convrot_layers(
                sd,
                resolve_quantized_module_paths(int8_markers, key_map),
                compute_dtype,
                model=model,
                skip_patterns=_model_declared_skip_patterns(model),
            )
            swap_in_int8_linears(model, sd, quantized)
            self._logger.info(
                f"Krea-2: kept {len(quantized)} of {len(int8_markers)} layer(s) quantized "
                f"(ComfyUI-GGUF Q8_CR/Q4_CR, {_int4_int8_split(quantized)}; dequantized per forward)"
            )

        load_state_dict_ignoring_extras(model, sd, source="Krea-2 GGUF checkpoint", assign=True, allow_missing=True)
        # Reject GGUF layouts that don't fully populate the diffusers Krea2Transformer2DModel (city96/
        # ComfyUI GGUFs may use key names needing conversion). Failing here beats a confusing meta-tensor
        # crash mid-inference.
        _reject_incomplete_load(model, what="Krea-2 GGUF checkpoint")
        _keep_rms_norms_in_fp32(model)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3VLEncoder, format=ModelFormat.Qwen3VLEncoder)
class Qwen3VLEncoderLoader(ModelLoader):
    """Class to load standalone Qwen3-VL text encoder models for Krea-2 (directory format).

    Besides the tokenizer and the tower-less text encoder it serves the vision tower and a processor, which
    Krea-2's edit mode loads only when a prompt has reference images.
    """

    @staticmethod
    def _component_paths(model_path: Path) -> tuple[Path, Path]:
        """``(text_encoder, tokenizer)`` folders: a pipeline-style layout, or a standalone download at the root."""
        text_encoder_path = model_path / "text_encoder"
        if not text_encoder_path.exists() and (model_path / "config.json").exists():
            return model_path, model_path
        return text_encoder_path, model_path / "tokenizer"

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.VisionEncoder:
            return qwen3vl_visual_tower_nbytes(qwen3vl_visual_tower_files(self._component_paths(model_path)[0]))
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return calc_tokenizer_size_by_fs(self._component_paths(model_path)[1])
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return calc_tokenizer_size_by_fs(self._component_paths(model_path)[1], include_runtime_overhead=True)
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        from transformers import Qwen3VLModel

        if not isinstance(config, Qwen3VLEncoder_Qwen3VLEncoder_Config):
            raise ValueError("Only Qwen3VLEncoder_Qwen3VLEncoder_Config models are supported here.")

        text_encoder_path, tokenizer_path = self._component_paths(Path(config.path))

        match submodel_type:
            case SubModelType.Tokenizer | SubModelType.Processor:
                # extra_special_tokens={} works around Krea-2's list-format tokenizer_config (see
                # Krea2DiffusersModel); harmless for well-formed configs.
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_path, local_files_only=True, extra_special_tokens={}
                )
                return tokenizer if submodel_type is SubModelType.Tokenizer else build_qwen3_vl_processor(tokenizer)
            case SubModelType.VisionEncoder:
                return _load_qwen3vl_visual_tower(
                    qwen3vl_visual_tower_files(text_encoder_path),
                    AutoConfig.from_pretrained(text_encoder_path, local_files_only=True).vision_config,
                    TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device()),
                    reserve=self._ram_cache.make_room,
                )
            case SubModelType.TextEncoder:
                target_device = TorchDevice.choose_torch_device()
                model_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)
                te_config = _normalize_qwen3vl_rope_config(
                    AutoConfig.from_pretrained(text_encoder_path, local_files_only=True)
                )
                model = Qwen3VLModel.from_pretrained(
                    text_encoder_path,
                    config=te_config,
                    torch_dtype=model_dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
                # After the load rather than before it: `from_pretrained` builds the module tree
                # itself, so there is no point to intervene at. The tower's weights are therefore
                # read and then freed -- resident size drops, load peak does not.
                drop_qwen3vl_visual_tower(model)
                return model

        raise ValueError(
            f"Only Tokenizer, Processor, TextEncoder and VisionEncoder submodels are supported. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )


def _remap_qwen3vl_singlefile_keys(
    sd: dict[str, Any],
    *,
    key_map: dict[str, str] | None = None,
    what: str = "Qwen3-VL encoder checkpoint",
) -> dict[str, Any]:
    """Remap ComfyUI single-file Qwen3-VL keys to the transformers ``Qwen3VLModel`` layout.

    `key_map` records old key -> new key when given, which `resolve_quantized_module_paths` needs to
    carry `comfy_quant` markers onto the module paths the model actually has. `what` names the
    container in a collision message, so a GGUF is not reported as a checkpoint.
    """
    out: dict[str, Any] = {}
    source_of: dict[Any, Any] = {}
    for k, v in sd.items():
        if not isinstance(k, str):
            _put_unique_key(out, k, v, source=k, source_of=source_of, what=what)
            continue
        new_key = qwen3vl_target_key(k)
        _put_unique_key(out, new_key, v, source=k, source_of=source_of, what=what)
        if key_map is not None:
            key_map[k] = new_key
    return out


def _reject_incomplete_load(model: Any, *, what: str) -> None:
    """Krea-2's alias for the shared meta-device completeness sweep.

    ``strict=False`` is used to tolerate benign extra/renamed keys, but it also silently accepts a
    checkpoint that omits required weights — those tensors stay on the meta device and only fail much
    later during inference. Reject such loads here, naming the offending tensors, so an incomplete,
    misidentified, or differently-converted checkpoint fails at load time with an actionable message.
    """
    reject_incomplete_load(model, what=what)


QWEN3VL_GGUF_HAS_NO_VISION_TOWER = (
    "The GGUF Qwen3-VL encoder '{name}' has no vision tower (llama.cpp keeps it in a separate mmproj file), so it "
    "cannot read reference images. Select a Vision Tower model (the {variant} mmproj file) beside it, use a Qwen3-VL "
    "encoder file that includes the vision tower, or a Diffusers model's own encoder."
)


_Qwen3VLSingleFileConfig = TypeVar(
    "_Qwen3VLSingleFileConfig", Qwen3VLEncoder_Checkpoint_Config, Qwen3VLEncoder_GGUF_Config
)


class _Qwen3VLEncoderSingleFileLoader(ModelLoader, Generic[_Qwen3VLSingleFileConfig]):
    """Shared plumbing for the two single-file Qwen3-VL encoder loaders (safetensors and GGUF).

    Neither container ships a config or tokenizer, so both take them from the assets vendored in
    `invokeai.backend.qwen3_vl` -- the file itself says nothing about which Qwen3-VL it is beyond
    its shapes, so the config's recorded variant selects the config. Only the weight decoding
    differs, which is what the subclasses supply.
    """

    # Not a ClassVar: it is parameterized per subclass, which is what lets `_load_text_encoder`
    # narrow its argument to that subclass's config without violating the base's signature.
    CONFIG_CLASS: type[_Qwen3VLSingleFileConfig]

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, self.CONFIG_CLASS):
            raise ValueError(f"Only {self.CONFIG_CLASS.__name__} models are supported here.")

        match submodel_type:
            case SubModelType.Tokenizer:
                return load_bundled_qwen3_vl_tokenizer()
            case SubModelType.Processor:
                return build_qwen3_vl_processor(load_bundled_qwen3_vl_tokenizer())
            case SubModelType.TextEncoder:
                return self._load_text_encoder(config)
            case SubModelType.VisionEncoder:
                return self._load_vision_encoder(config)

        raise ValueError(
            f"Only Tokenizer, Processor, TextEncoder and VisionEncoder submodels are supported. "
            f"Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer

            if load_bundled_qwen3_vl_tokenizer.cache_info().currsize:
                return 0
            return calc_tokenizer_size_by_fs(_QWEN3_VL_TOKENIZER_DIR)
        if submodel_type is SubModelType.VisionEncoder:
            return self._vision_encoder_nbytes(model_path)
        return super().get_size_fs(config, model_path, submodel_type)

    def _get_host_bytes_needed(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer

            if load_bundled_qwen3_vl_tokenizer.cache_info().currsize:
                return 0
            return calc_tokenizer_size_by_fs(_QWEN3_VL_TOKENIZER_DIR, include_runtime_overhead=True)
        return super()._get_host_bytes_needed(config, model_path, submodel_type)

    @abstractmethod
    def _load_text_encoder(self, config: _Qwen3VLSingleFileConfig) -> AnyModel:
        """Decode this container's weights into the Qwen3-VL module tree."""

    @abstractmethod
    def _load_vision_encoder(self, config: _Qwen3VLSingleFileConfig) -> AnyModel:
        """Build the vision tower from this container, or refuse when it carries none."""

    @abstractmethod
    def _vision_encoder_nbytes(self, model_path: Path) -> int:
        """What loading the vision tower reads, for the cache to reserve beforehand."""

    def _load_te_config(self, config: _Qwen3VLSingleFileConfig) -> Any:
        """Build the architecture config for this variant from the vendored copy.

        Normalization stays here rather than being frozen into the vendored file: whether
        `rope_parameters` has to be mirrored onto `rope_scaling` is a property of the installed
        transformers, not of the release. It is a no-op on transformers 5.5.4, which already
        populates both; `TestNormalizeQwen3vlRopeConfig` covers the versions where it is not.
        """
        from transformers import Qwen3VLConfig

        config_dict = load_bundled_qwen3_vl_config_dict(config.variant)
        return _normalize_qwen3vl_rope_config(Qwen3VLConfig.from_dict(config_dict))


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3VLEncoder, format=ModelFormat.Checkpoint)
class Qwen3VLEncoderCheckpointLoader(_Qwen3VLEncoderSingleFileLoader[Qwen3VLEncoder_Checkpoint_Config]):
    """Loads a single-file Qwen3-VL encoder checkpoint (e.g. ComfyUI ``qwen3vl_4b_bf16`` / ``_fp8_scaled``).

    The checkpoint bundles the language model + visual tower; the tower is dropped on the way in, with the
    LM head (see ``drop_qwen3vl_unloaded_keys``). ComfyUI 'scaled fp8' weights are kept for the fp8 matmul or fp8
    storage where the device has either, and folded into the compute dtype otherwise. ``int8_tensorwise``
    layers stay int8 and Comfy's ``nvfp4`` layers stay packed, both dequantized per forward.
    """

    CONFIG_CLASS = Qwen3VLEncoder_Checkpoint_Config

    _fp8_checkpoint_submodels = frozenset({SubModelType.TextEncoder})
    _encoder_fp8_storage = True
    _encoder_layerwise_storage = True

    def _vision_encoder_nbytes(self, model_path: Path) -> int:
        return qwen3vl_visual_tower_nbytes([model_path])

    def _load_vision_encoder(self, config: Qwen3VLEncoder_Checkpoint_Config) -> AnyModel:
        model_path = Path(config.path)
        return _load_qwen3vl_visual_tower(
            [model_path],
            self._load_te_config(config).vision_config,
            TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device()),
            reserve=self._ram_cache.make_room,
        )

    def _load_text_encoder(self, config: Qwen3VLEncoder_Checkpoint_Config) -> AnyModel:
        import torch
        from transformers import Qwen3VLModel

        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"
        decision = self._decision(config, SubModelType.TextEncoder)
        keep_matmul_fp8 = decision.fp8_compute
        storage_supported = decision.storage_supported
        model_dtype = decision.dtype

        # The tower is never read, so never dequantized, cast, copied or reserved for. (The file *header* is still
        # read below for quantization metadata, which can therefore still name visual layers; those hints match no
        # surviving key and are ignored.) The LM head goes with it: this model has none, and a packed one would
        # name no module.
        sd = load_safetensors_checkpoint(str(model_path), select=drop_qwen3vl_unloaded_keys)
        metadata = read_safetensors_metadata(model_path, self._logger)

        # Comfy's nvfp4 build packs every language-model projection and names the layers in `.comfy_quant`
        # markers (a header in some repacks). Take them out before either side-channel branch reads a scale:
        # the int8 branch strips every remaining marker -- one of the two things that name an nvfp4 layer --
        # and the fp8 extraction pops every `weight_scale` and discards those whose weight is not float8,
        # nvfp4's block scales included. `install_nvfp4_layers` puts them back, packed, under the paths the
        # remap gives their weights.
        nvfp4_payloads = pop_nvfp4_layers(sd, header_layers=parse_quantization_metadata(metadata))
        nvfp4_payloads = _remap_qwen3vl_singlefile_keys(nvfp4_payloads)

        # Same one-or-the-other split as the transformer above, and here it also guards the fp8
        # *detection*: an int8 layer ships a `.weight_scale` too, so probing for scales without
        # ruling out int8 first would keep the encoder "fp8-resident" over weights that were never
        # fp8.
        int8_markers = extract_int8_convrot_markers(sd)

        # Outside the branch on purpose -- see the helper, which explains why. Z-Image has always
        # had this; Krea-2 did not, so an int8 weight whose marker was missing or unparseable was
        # cast to the compute dtype as raw codes and loaded silently.
        reject_unmarked_int8_weights(sd, int8_markers, "Qwen3-VL encoder")

        if int8_markers:
            sd = drop_unconsumed_quantization_sidecars(sd)
            key_map: dict[str, str] = {}
            sd = _remap_qwen3vl_singlefile_keys(sd, key_map=key_map)
            quantized = resolve_quantized_module_paths(int8_markers, key_map)
            source_is_fp8 = False
            fp8_layers = {}
            keep_matmul_fp8 = False
            # An int8 encoder stays int8-resident, so there is nothing for the fp8 matmul path to
            # keep. The storage pass below is off for a different reason: `_apply_fp8_to_nn_module`
            # casts only `_FP8_SUPPORTED_PYTORCH_LAYERS`, and `Int8ConvrotLinear` is not one of them
            # (nor does it own parameters), so it would walk past every quantized layer and convert
            # only what this path already left dense -- work with no saving on the layers that matter.
            use_fp8_storage = False
        else:
            # Per-layer markers must be read before extract_fp8_scaled_layers() drops them, and before
            # the key remap, which would not carry a ".comfy_quant" suffix to a sensible destination.
            layer_hints = {**extract_comfy_quant_hints(sd), **parse_quantization_metadata(metadata)}

            # Remap BEFORE pulling the scales out. The remap rewrites whole keys, so each
            # ".weight_scale" travels with its ".weight" and the recovered layer paths already match the
            # model's module paths — which is what attach_fp8_scales() resolves them against.
            sd = _remap_qwen3vl_singlefile_keys(sd)
            layer_hints = {qwen3vl_target_key(path): hints for path, hints in layer_hints.items()}

            admit_mxfp8_scale_decode(sd, layer_hints, self._ram_cache.make_room)
            # ComfyUI 'scaled fp8' (fp8 weight + .weight_scale). Only the language-model linears are
            # quantized in the checkpoints seen so far.
            fp8_layers = extract_fp8_scaled_layers(sd, layer_hints=layer_hints)
            source_is_fp8 = bool(fp8_layers) or any(
                getattr(t, "dtype", None) in (torch.float8_e4m3fn, torch.float8_e5m2) for t in sd.values()
            )
            # Both consumers were snapshotted before the shared-store lookup. Folding is irreversible,
            # so a later successful probe must not change the choice after the scales are gone.
            use_fp8_storage = source_is_fp8 and storage_supported

        # Every layer that arrived scaled, before the split folds the ones the matmul cannot take. The storage
        # pass below must leave those alone: cast again, they would be re-quantized *without* their scale.
        scaled_paths = set(fp8_layers)

        te_config = self._load_te_config(config)
        with accelerate.init_empty_weights():
            model = Qwen3VLModel._from_config(te_config)
        # Its weights were dropped from the state dict above, so the module has to go too -- left in
        # place it would stay on the meta device and `_reject_incomplete_load` would rightly refuse.
        drop_qwen3vl_visual_tower(model)
        # `Qwen3VLModel` declares no precision-sensitive modules, but read them rather than assume: in the
        # int8 split they are also what keeps a marker on a non-Linear (a "quantize everything" repack's 1-D
        # norms) out of `swap_in_int8_linears`, and the nvfp4 install decodes rather than packs under them.
        skip_patterns = _model_declared_skip_patterns(model)

        if int8_markers:
            quantized = install_int8_convrot_layers(
                model,
                sd,
                quantized,
                model_dtype,
                architecture="Qwen3-VL encoder",
                reserve=self._ram_cache.make_room,
                skip_patterns=skip_patterns,
                # The nvfp4 layers taken out above are held beside the int8 ones, and this is the
                # branch's only reservation.
                extra_reserved_bytes=predict_nvfp4_install_size(model, nvfp4_payloads, model_dtype, skip_patterns),
                extra_host_bytes=predict_nvfp4_install_host_size(model, nvfp4_payloads, model_dtype, skip_patterns),
                source_tensors_mapped=source_tensors_mapped,
            )
            self._logger.info(
                f"Qwen3-VL encoder: kept {len(quantized)} of {len(int8_markers)} layer(s) in int8 "
                "(int8_tensorwise checkpoint, dequantized per forward)"
            )
        else:
            # Same ordering contract as every other loader in this series: split *before* the cast.
            # A per-key `if dtype is not FP8_DTYPE` cast looks equivalent and is not — it keeps every
            # fp8 tensor quantized, including the ones that must not stay:
            #
            #  - a 1-D fp8 norm (checkpoints that "quantize everything" ship these) would keep its
            #    scale as an unused buffer on a non-Linear and the forward would compute on the raw
            #    fp8 codes, i.e. off by 1/weight_scale with nothing logged;
            #  - an e5m2 scaled weight would be cast *without* its scale, since only e4m3fn is spared;
            #  - a block-wise scale would reach `scaled_mm_linear` unchecked and raise mid-generation.
            #
            # `split_fp8_scaled_layers` applies exactly those filters and dequantizes the affected
            # layers *with* their scale, so what remains is what the matmul can actually consume.
            # The storage path below re-quantizes to fp8 anyway, so casting the raw fp8 Linears to
            # `model_dtype` here would double both this reservation and the host-RAM peak (~4.4 -> ~8.9
            # GiB on the 4B encoder) for a round trip that ends where it started -- e4m3fn is a subset
            # of bf16, so it is value-exact. Keep them for either consumer.
            keep_fp8 = keep_matmul_fp8 or use_fp8_storage
            # Reserve before anything below widens a weight: the fold widens every scaled layer and
            # the split dequantizes its unusable subset through fp32, so reserving afterwards lets
            # either peak land on a cache that was only ever sized for the file. `scaled_layers`
            # keeps the prediction in step with the split's own scale-layout filter; where the
            # weights are not kept it charges every float at `model_dtype`, folded yet or not, so the
            # number is the same on either side of the fold.
            reserve_for_load(
                self._ram_cache.make_room,
                sd,
                model_dtype,
                keep_fp8=keep_fp8,
                model=model,
                fp8_layers=fp8_layers,
                nvfp4_payloads=nvfp4_payloads,
                skip_patterns=skip_patterns,
                source_tensors_mapped=source_tensors_mapped,
            )
            if fp8_layers and not keep_fp8:
                # Neither consumer wants them packed: fold the scales into the weights. Both consumers
                # were resolved above, next to the matmul probe, because this fold is irreversible.
                dequantize_fp8_scaled(sd, fp8_layers, model_dtype)
                fp8_layers = {}
            # The model's own patterns (none, today) go to the reservation, the split, the cast and the nvfp4
            # install alike, so the prediction answers for what each of them then does. They are independent
            # of `_FP8_DEFAULT_SKIP_PATTERNS`, which the storage pass below applies itself: a `pos_embed` or
            # `patch_embed.proj` arriving fp8 and skipped there used to raise on the first forward, and
            # `_apply_fp8_to_nn_module` now restores the compute dtype on the modules it skips.
            fp8_layers = split_fp8_scaled_layers(sd, fp8_layers, model_dtype, model=model, skip_patterns=skip_patterns)
            cast_state_dict(sd, model_dtype, keep_fp8=keep_fp8, model=model, skip_patterns=skip_patterns)

        if nvfp4_payloads:
            packed = install_nvfp4_layers(model, sd, nvfp4_payloads, model_dtype, skip_patterns)
            self._logger.info(
                f"Qwen3-VL encoder '{config.name}': kept {packed} of {len(nvfp4_payloads)} nvfp4 layer(s) packed."
            )

        load_state_dict_ignoring_extras(
            model, sd, source="Qwen3-VL encoder checkpoint", assign=True, allow_missing=True
        )
        _reject_incomplete_load(model, what="Qwen3-VL encoder checkpoint")

        if fp8_layers:
            # Keep the weights quantized and let CustomLinear run their matmuls on the fp8 tensor
            # cores. Same resident VRAM as the layerwise-casting path below, but without paying a
            # fp8->bf16 round trip on every forward.
            attached = attach_fp8_scales(model, fp8_layers)
            warn_on_unattached_scales(self._logger, f"Qwen3-VL encoder '{config.name}'", attached, fp8_layers)
            # This pass was originally here to cast the bf16 visual tower, worth ~0.4GB resident. The
            # tower is now dropped before the load, and on qwen3vl_4b_fp8_scaled -- where every Linear
            # is already scaled -- what is left for it to cast is nothing: measured 0.000 GiB saved,
            # conditioning identical (cosine 1.000000).
            #
            # It stays for two reasons that survive the tower, and one that is weaker than it looks.
            # The weak one first: a build that scales only *some* of its Linears would still shrink --
            # but this pass quantizes those to *unscaled* fp8, and per the `nn.Embedding` note below
            # that costs real accuracy, so on such a build it is a trade, not a free win. The two that
            # hold: this is the only call on this branch that records the real compute dtype via
            # `set_fp8_compute_dtype`, without which `get_model_compute_dtype` falls back to scanning
            # for a non-fp8 float parameter -- which happens to work only because the embedding is
            # excluded here and stays bf16. And it installs the backstop that restores the compute
            # dtype on the modules its skip list and the default one both name, which is the documented
            # guard against those two lists ever overlapping. Two exclusions:
            #
            #  - anything carrying a `weight_scale`: those keep their scale and go through
            #    _scaled_mm; the cast hooks would upcast them without it, i.e. a wrong weight.
            #  - `nn.Embedding`: the token embedding table is this model's *input* representation
            #    and it is large (389M params). Measured on qwen3vl_4b_fp8_scaled, quantizing it
            #    doubles the encoder's error against bf16 (relative L2 0.0079 -> 0.0163) to save
            #    371MiB. That is a bad trade for a model whose entire job is text fidelity. (The
            #    old fp8_storage path did cast it — this is strictly more accurate than before.)
            self._apply_fp8_to_nn_module(
                model,
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=model_dtype,
                skip=lambda _name, module: getattr(module, "weight_scale", None) is not None
                or isinstance(module, torch.nn.Embedding),
            )
            self._logger.info(
                f"Qwen3-VL encoder '{config.name}': visual tower dropped; kept {attached} scaled "
                f"layer(s) quantized ({self._fp8_kept_reason()}, storage=float8_e4m3fn, "
                f"compute={model_dtype})."
            )
            # The layerwise-casting path below exists to *produce* fp8 weights from full-precision
            # ones. These already are fp8, and its hooks would cast them to the compute dtype without
            # applying weight_scale — a silently wrong weight. It must not run here.
            return model

        # Keep an fp8 encoder running in fp8 (storage=float8_e4m3fn, per-layer upcast to the compute
        # dtype during forward) on devices that support fp8 storage. `_should_use_fp8` deliberately
        # excludes text encoders (and the config has no fp8_storage toggle), so apply the hook-based
        # casting directly here. This roughly halves the encoder's resident VRAM (~8.9GB bf16 ->
        # ~4.4GB), which avoids partial-load thrashing when it shares the GPU with a large transformer.
        if use_fp8_storage:
            # `model.dtype` now reports the float8 storage dtype; `_apply_fp8_to_nn_module` records
            # the real compute dtype so callers can recover it via `get_model_compute_dtype`.
            #
            # A scaled layer reaches this branch only when the split folded it -- every one it had, or the
            # attach branch above would have run. The Linears among them go to fp8 storage like any other,
            # which is what this pass is for: an MXFP8 build's block scales are folded, and its language model
            # is held in fp8 rather than at twice the size. A folded embedding is not: Comfy's nvfp4 8B build
            # scales its token table, and cast again it would lose that scale for the accuracy cost measured
            # above for exactly this table -- the reason the attach branch leaves every embedding alone.
            self._apply_fp8_to_nn_module(
                model,
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=model_dtype,
                skip=lambda name, module: name in scaled_paths and not isinstance(module, torch.nn.Linear),
            )
        # Counted rather than assumed: on that nvfp4 build every Linear is packed and the embedding skipped, so
        # the pass leaves nothing in fp8, and saying it did would misdescribe the encoder.
        if use_fp8_storage and count_fp8_weights(model):
            self._logger.info(
                f"FP8 layerwise casting enabled for Qwen3-VL encoder '{config.name}' "
                f"(storage=float8_e4m3fn, compute={model_dtype})."
            )
        else:
            # Otherwise nothing above has said anything, and an encoder that just became ~0.8GiB
            # smaller than its file should say why.
            self._logger.info(f"Qwen3-VL encoder '{config.name}': visual tower dropped (never used for text).")

        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3VLEncoder, format=ModelFormat.GGUFQuantized)
class Qwen3VLEncoderGGUFLoader(_Qwen3VLEncoderSingleFileLoader[Qwen3VLEncoder_GGUF_Config]):
    """Loads a llama.cpp GGUF Qwen3-VL encoder (the language tower; the visual tower is a separate
    ``mmproj-*.gguf`` this loader neither needs nor accepts).

    The model is still built as a full ``Qwen3VLModel`` from the variant's HuggingFace config rather
    than as a hand-configured ``Qwen3ForCausalLM``. That matters for correctness, not tidiness:
    Qwen3-VL's language tower uses interleaved mRoPE with ``rope_theta`` 5e6 over a 262144-token
    context, none of which is inferable from tensor shapes. Synthesizing a plain Qwen3 config instead
    would silently substitute 1D RoPE at a different base -- a model that loads, runs, and conditions
    wrongly. Building the real architecture also keeps this encoder byte-identical to the safetensors
    one for both consumers, so neither the Krea-2 nor the Ideogram 4 invocation needs a GGUF branch.
    """

    CONFIG_CLASS = Qwen3VLEncoder_GGUF_Config

    def _vision_encoder_nbytes(self, model_path: Path) -> int:
        return 0

    def _load_vision_encoder(self, config: Qwen3VLEncoder_GGUF_Config) -> AnyModel:
        raise ValueError(
            QWEN3VL_GGUF_HAS_NO_VISION_TOWER.format(name=config.name, variant=variant_label(config.variant))
        )

    def _load_text_encoder(self, config: Qwen3VLEncoder_GGUF_Config) -> AnyModel:
        from transformers import Qwen3VLModel

        target_device = TorchDevice.choose_torch_device()
        model_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        # Before the file is read, not after. This is the one step that can need the network, and
        # `gguf_sd_loader` copies every tensor into RAM -- so resolving the config first turns a
        # cold-offline failure from "read 2.5 GB, then raise" into an immediate one.
        te_config = self._load_te_config(config)

        sd = gguf_sd_loader(Path(config.path), compute_dtype=model_dtype)
        # Unconditional: identification requires the llama.cpp `token_embd.weight`, so this file is
        # llama.cpp-named by construction. (The converter passes unrecognized keys through anyway.)
        sd = convert_llamacpp_decoder_keys(sd)
        # Reuse the single-file remap so both containers land on identical module paths.
        sd = _remap_qwen3vl_singlefile_keys(sd, what="Qwen3-VL encoder GGUF")

        with accelerate.init_empty_weights():
            model = Qwen3VLModel._from_config(te_config)
        # Nothing to load into it: llama.cpp keeps the visual tower in a companion mmproj file.
        drop_qwen3vl_visual_tower(model)

        load_state_dict_ignoring_extras(model, sd, source="Qwen3-VL encoder GGUF", assign=True, allow_missing=True)

        materialize_quantized_embedding(
            model.language_model.embed_tokens,
            ram_cache=self._ram_cache,
            model=model,
            state_dict=sd,
        )

        _reject_incomplete_load(model, what="Qwen3-VL encoder GGUF")

        self._logger.info(
            f"Qwen3-VL encoder '{config.name}': loaded {config.variant.value} from GGUF "
            f"(quantized weights kept, compute={model_dtype}); visual tower omitted."
        )
        return model
