"""Class for Krea-2 model loading in InvokeAI."""

from abc import abstractmethod
from logging import Logger
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

import accelerate
import torch
from transformers import AutoConfig, AutoTokenizer

from invokeai.backend.model_manager.checkpoint_prefix import FLUX_BUNDLED_COMPONENT_PREFIXES, CheckpointPrefix
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.factory import _BUNDLED_COMPONENT_KEY_PREFIXES, AnyModelConfig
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
    dense_skip_patterns,
)
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.generic_diffusers import GenericDiffusersLoader
from invokeai.backend.model_manager.load.model_util import TOKENIZER_RUNTIME_OVERHEAD_BYTES, TokenizerSizing
from invokeai.backend.model_manager.load.quantized_embedding import materialize_quantized_embedding
from invokeai.backend.model_manager.load.qwen3_vl_dtype import Qwen3VLModelLoader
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
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.dense_weights import DenseWeightsRecipe
from invokeai.backend.quantization.fp8_scaled import (
    FP8_WEIGHT_DTYPES,
    INPUT_SCALE_SUFFIXES,
    count_fp8_weights,
    detach_layer_sidechannel,
    full_precision_hints_respected,
    iter_weight_scale_pairs,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    reattach_layer_sidechannel,
    reject_undecoded_mx_scale,
    safetensors_backend,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader
from invokeai.backend.quantization.int8_convrot import (
    extract_int8_convrot_markers,
    full_precision_matmul_hint,
    int8_precision_hints,
    marker_layout,
    reject_unmarked_int8_weights,
    resolve_quantized_module_paths,
    split_int8_convrot_layers,
    swap_in_int8_linears,
)
from invokeai.backend.quantization.nvfp4 import (
    WEIGHT_SCALE_2_SUFFIX,
    NVFP4Payload,
    find_nvfp4_layers,
)
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion, SingleFileCheckpoint
from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
    build_qwen3_vl_processor,
    load_bundled_qwen3_vl_config_dict,
    load_bundled_qwen3_vl_tokenizer,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.ram import HostMemoryReserver
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras, reject_incomplete_load

logger = InvokeAILogger.get_logger(__name__)

_KREA2_BUNDLED_COMPONENT_PREFIXES = (*FLUX_BUNDLED_COMPONENT_PREFIXES, *_BUNDLED_COMPONENT_KEY_PREFIXES)
KREA2_DENSE_TARGETS = frozenset({"attn", "ff", "ff_context"})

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
    ``key_map`` instead of probing it; see ``_native_conversion``.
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


def _select_krea2_transformer_weights(names: dict[str, str]) -> dict[str, str]:
    """Select transformer tensors with the same wrapper and bundled-component rules as the loader."""
    prefix = CheckpointPrefix.detect(names)
    normalized = prefix.strip(names)
    if len(normalized) != len(names):
        normalized_sources: dict[str, str] = {}
        for key in names:
            if not isinstance(key, str):
                continue
            normalized_key = key.removeprefix(prefix.prefix) if prefix.prefix else key
            if normalized_key.startswith(_KREA2_BUNDLED_COMPONENT_PREFIXES):
                continue
            if normalized_key in normalized_sources:
                raise ValueError(
                    f"Krea-2 checkpoint has ambiguous wrapped and bare transformer keys "
                    f"{normalized_sources[normalized_key]!r} and {key!r}, both normalizing to "
                    f"{normalized_key!r}."
                )
            normalized_sources[normalized_key] = key
    if any(isinstance(key, str) and key.startswith(_KREA2_BUNDLED_COMPONENT_PREFIXES) for key in normalized):
        normalized = {
            key: value
            for key, value in normalized.items()
            if not isinstance(key, str) or not key.startswith(_KREA2_BUNDLED_COMPONENT_PREFIXES)
        }
    # The decoder cannot read the scale layout used for these discarded native final projections.
    return _drop_discarded_native_final_layers(normalized)


def _build_krea2_transformer() -> torch.nn.Module:
    """Build the checkpoint loader's architecture on meta tensors."""
    from diffusers import Krea2Transformer2DModel

    with accelerate.init_empty_weights():
        return Krea2Transformer2DModel(**KREA2_TRANSFORMER_CONFIG)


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


def _native_conversion(logger: Logger) -> KeyConversion:
    """The native layout's conversion for `SingleFileCheckpoint.recover`, carrying the side channel across it.

    `_convert_krea2_native_to_diffusers` renames `.weight` by substring and five keys by equality, so a `.comfy_quant`,
    a `.scale_weight`, an input scale, or any scale on an equality-renamed key would stay at its old path while its
    weight moves. The side channel is therefore detached, the state dict converted, and the side channel reattached
    where the converter sent each module's weight: read from its key map rather than by probing it, because a native
    norm stores its parameter as `scale` (`blocks.0.prenorm.scale` -> `transformer_blocks.0.norm1.weight`). Only a
    destination ending in `.weight` names a module a scale can hang on: `blocks.0.mod.lin` became
    `transformer_blocks.0.scale_shift_table`, whose stem is a real module that would take the scale, count it as
    placed, and lose it. Left unmapped, it is reported instead. The header entries follow the same map.
    """
    path_map: dict[str, str] = {}

    def state_dict(sd: dict[str, Any]) -> dict[str, Any]:
        detached = detach_layer_sidechannel(sd)
        key_map: dict[str, str] = {}
        converted = _convert_krea2_native_to_diffusers(sd, key_map=key_map)
        path_map.update(
            {
                native.rsplit(".", 1)[0]: diffusers[: -len(".weight")]
                for native, diffusers in key_map.items()
                if "." in native and diffusers.endswith(".weight")
            }
        )
        orphaned = reattach_layer_sidechannel(converted, detached, path_map)
        if orphaned:
            # INFO, not DEBUG: a dropped scale leaves its weight off by 1/weight_scale with no other symptom, so the
            # one line that mentions it must be visible by default.
            logger.info(
                f"Krea-2: dropped quantization side-channel for {len(orphaned)} module(s) with no "
                f"diffusers counterpart (e.g. {orphaned[0]})."
            )
        return converted

    def payloads(popped: dict[str, NVFP4Payload]) -> dict[str, NVFP4Payload]:
        # The packed weights have left the dict, so no key map names them; the converter is probed per path instead.
        paths = _remap_native_layer_paths(popped)
        return {paths.get(path, path): payload for path, payload in popped.items()}

    return KeyConversion(
        state_dict=state_dict,
        layers=lambda entries: {path_map.get(name, name): entry for name, entry in entries.items()},
        payloads=payloads,
    )


def _krea2_dense_conversion(logger: Logger):
    """Use Krea-2's native key conversion only for native checkpoint names."""

    def convert(state_dict: dict[str, Any]) -> dict[str, Any]:
        if _is_native_krea2_format(state_dict):
            return _native_conversion(logger).state_dict(state_dict)
        return state_dict

    return convert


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


def _remap_qwen3vl_tower_keys(entries: dict[str, Any]) -> dict[str, Any]:
    """Re-key tower tensors, or nvfp4 payloads by layer path, relative to the tower, refusing collisions."""
    out: dict[str, Any] = {}
    source_of: dict[Any, Any] = {}
    for key, value in entries.items():
        _put_unique_key(
            out, _qwen3vl_tower_key(key), value, source=key, source_of=source_of, what="Qwen3-VL vision tower"
        )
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
    # Each header names its layers in the key space `sd` is still in. Identification ignores the tower, so this is
    # where an undecodable tower layer is refused.
    header_layers: dict[str, dict[str, Any]] = {}
    try:
        for path in files:
            for key, entry in parse_quantization_metadata(read_safetensors_metadata(path)).items():
                # The weight and its scales can live in different shards. Only packed tower layers need hints.
                if (
                    f"{key}{WEIGHT_SCALE_2_SUFFIX}" not in sd
                    and getattr(sd.get(f"{key}.weight"), "dtype", None) is not torch.int8
                ):
                    continue
                if not isinstance(entry, dict):
                    raise ValueError(f"Layer '{key}': invalid quantization header entry")
                merged = header_layers.setdefault(key, {})
                if "format" in entry:
                    if "format" in merged and merged["format"] != entry["format"]:
                        raise ValueError(
                            f"Layer '{key}': conflicting formats {merged['format']!r} and {entry['format']!r}"
                        )
                    merged["format"] = entry["format"]
                merged["full_precision_matrix_mult"] = full_precision_matmul_hint(key, merged, entry)
        int8_hints = int8_precision_hints(header_layers)
        # What `recover`'s nvfp4 pop would refuse, refused here first so the message names the tower.
        find_nvfp4_layers(sd, header_layers)
    except ValueError as e:
        raise ValueError(f"The {what}, which reference images need, cannot be loaded: {e}") from e
    # The tower folds every scaled layer and has never read a layer hint, so an MXFP8 grid stays undecodable here.
    for weight_key, scale_key in iter_weight_scale_pairs(sd):
        if getattr(sd[weight_key], "dtype", None) in FP8_WEIGHT_DTYPES:
            reject_undecoded_mx_scale(weight_key.removesuffix(".weight"), sd[scale_key])
    checkpoint = SingleFileCheckpoint.recover(
        sd,
        what=what,
        header_layers=header_layers,
        int8_in_header=False,
        int8=True,
        accept_int4=False,
        nvfp4=True,
        scaled_fp8=True,
        reserve=reserve,
        # Scaled FP8 is always folded. Only marked INT8 layers still need their precision hints.
        convert=KeyConversion(
            state_dict=_remap_qwen3vl_tower_keys,
            layers=lambda _entries: _remap_qwen3vl_tower_keys(int8_hints),
            payloads=_remap_qwen3vl_tower_keys,
        ),
    )

    with accelerate.init_empty_weights():
        tower = Qwen3VLVisionModel._from_config(vision_config)

    def load(state_dict: dict[str, Any]) -> None:
        load_state_dict_ignoring_extras(tower, state_dict, source=what, assign=True, allow_missing=True)
        _reject_incomplete_load(tower, what=what)

    checkpoint.install(
        tower,
        dtype,
        keep_fp8=False,
        reserve=reserve,
        source_tensors_mapped=mapped_storage_ids,
        load=load,
        logger=logger,
        skip_patterns=_model_declared_skip_patterns(tower),
    )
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

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        # The VAE keeps the shared bfloat16-safe policy; only the components the Krea-2 nodes run opt into float16.
        if submodel_type is SubModelType.Transformer:
            return TorchDevice.choose_krea2_transformer_dtype(is_gguf=False, device=device)
        if submodel_type in (SubModelType.TextEncoder, SubModelType.VisionEncoder):
            return TorchDevice.choose_krea2_text_encoder_dtype(device)
        return super()._select_model_dtype(config, submodel_type, device)

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        if submodel_type is SubModelType.VisionEncoder:
            return qwen3vl_visual_tower_nbytes(qwen3vl_visual_tower_files(model_path / SubModelType.TextEncoder.value))
        return super().get_size_fs(config, model_path, submodel_type)

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return TokenizerSizing(model_path / SubModelType.Tokenizer.value, TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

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
                reserve=self._ram_cache.memory_manager.admit_construction,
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

        result = self._load_pretrained_variant(load_class, model_path, variant, torch_dtype=dtype, **extra_kwargs)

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
    holds the stored codes, so a 12.0 GiB checkpoint stays 12.0 GiB. A layer decodes per forward unless the
    global `int8_compute` switch is on and the device and layer qualify for the native kernels. The packed
    int4 builds (`convrot_w4a4`,
    `int4_tensorwise`), usually mixed with int8 layers, stay packed the same way as
    `Int4ConvrotLinear`; some name their layers only in the safetensors header. ComfyUI's 'nvfp4'
    build, whose layers the header names too, stays packed as `NVFP4Linear`.
    """

    _safetensors_readers = {SubModelType.Transformer: "auto"}
    _nvfp4_storage_supported = True
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    @classmethod
    def dense_weights_recipe(
        cls, config: AnyModelConfig, source_path: Path | None, logger: Logger
    ) -> DenseWeightsRecipe:
        return DenseWeightsRecipe(
            build_model=_build_krea2_transformer,
            targets=KREA2_DENSE_TARGETS,
            select=_select_krea2_transformer_weights,
            convert=lambda: _krea2_dense_conversion(logger),
            output_config_type=Main_Checkpoint_Krea2_Config,
            choose_compute_dtype=lambda device: TorchDevice.choose_krea2_transformer_dtype(
                is_gguf=False, device=device
            ),
        )

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        return TorchDevice.choose_krea2_transformer_dtype(is_gguf=False, device=device)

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
        if not isinstance(config, Main_Checkpoint_Krea2_Config):
            raise TypeError(f"Expected Main_Checkpoint_Krea2_Config, got {type(config).__name__}.")
        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        decision = self._decision(config, SubModelType.Transformer)
        keep_fp8, model_dtype = decision.keep_checkpoint_fp8, decision.dtype

        recipe = self.dense_weights_recipe(config, model_path, self._logger)
        model = recipe.build_model()

        dense_payloads = {}
        generated_fp8 = frozenset()
        generated_int8 = 0
        dense_read = None
        if decision.nvfp4_storage or decision.scaled_fp8_storage or decision.int8_storage:
            from invokeai.backend.quantization.dense_weights import read_dense_weights

            dense_read = read_dense_weights(
                model_path,
                model,
                model_dtype,
                storage=decision.weight_storage,
                device=decision.device,
                targets=recipe.targets,
                skip_patterns=dense_skip_patterns(model, recipe),
                reserve=self._ram_cache.memory_manager.admit_construction,
                select=recipe.select,
                convert=recipe.convert(),
            )

        if dense_read is None:
            if decision.nvfp4_storage or decision.scaled_fp8_storage or decision.int8_storage:
                self._admit_cold_load(config, model_path, SubModelType.Transformer)
            # The normal reader keeps its established backend and conversion behavior on every non-dense path.
            sd = load_safetensors_checkpoint(model_path, select=_select_krea2_transformer_weights)
            metadata = read_safetensors_metadata(model_path, self._logger)
            sd = CheckpointPrefix.detect(sd).strip(sd)
            header_layers = strip_layer_path_prefix(parse_quantization_metadata(metadata))
            conversion = _native_conversion(self._logger) if _is_native_krea2_format(sd) else None
        else:
            sd = dense_read.state_dict
            dense_payloads = dense_read.nvfp4_payloads
            generated_fp8 = dense_read.generated_fp8
            generated_int8 = sum(key.endswith(".comfy_quant") for key in dense_read.state_dict)
            header_layers = {}
            conversion = None
            source_tensors_mapped = False

        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Krea-2",
            header_layers=header_layers,
            int8_in_header=True,
            int8=True,
            accept_int4=True,
            nvfp4=True,
            scaled_fp8=True,
            convert=conversion,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )
        # Keep the source schemes before install consumes its side channels. The legacy cast is a
        # remainder policy, so protected-only or force-folded INT8/INT4/FP8 still governs its dense layers.
        legacy_fp8_remainder_blockers = (
            checkpoint.legacy_fp8_remainder_blockers(consumed_by=model) if decision.layerwise_storage else ()
        )
        checkpoint.nvfp4_payloads.update(dense_payloads)
        # A merged file's bundled submodels are not this model's: their dense weights fall to `strict=False` below,
        # and their packed layers go the same way instead of naming no module.
        modules = {name for name, _ in model.named_children()}
        checkpoint.nvfp4_payloads = {
            path: payload for path, payload in checkpoint.nvfp4_payloads.items() if path.split(".", 1)[0] in modules
        }
        # The cast rounds every float to `model_dtype` before `_keep_rms_norms_in_fp32` widens the norms, so hold back
        # their stored copies or they arrive rounded (#10117). They are vectors; no reservation needed.
        stored_norms = _stored_rms_norm_weights(model, checkpoint.state_dict, model_dtype)

        def load(state_dict: dict[str, Any]) -> None:
            state_dict.update(stored_norms)
            load_state_dict_ignoring_extras(
                model, state_dict, source="Krea-2 single-file checkpoint", assign=True, allow_missing=True
            )
            _reject_incomplete_load(model, what="Krea-2 single-file checkpoint")

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            dense=decision.weight_storage == "dense",
            generated_fp8=generated_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            source_tensors_mapped=source_tensors_mapped,
            load=load,
            logger=self._logger,
            # Krea-2 declares `time_embed` and the `norm*` modules; `time_embed.linear_1/linear_2` are ordinary
            # quantized Linears in a ComfyUI export, and a module that reads its own weight's dtype finds a
            # quantized dtype on a module left quantized.
            skip_patterns=_model_declared_skip_patterns(model),
        )

        if installed.int8_marked:
            self._logger.info(
                packed_storage_line(
                    "Krea-2",
                    "int8/int4",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    details=(
                        "rotated int8_tensorwise" if generated_int8 else "int8_tensorwise checkpoint",
                        _int4_int8_split(installed.int8_layers) if installed.int8_layers else "",
                    ),
                    converted=generated_int8,
                    decoded_reason="Dense storage" if decision.weight_storage == "dense" else "protected module paths",
                )
            )
        if installed.nvfp4_marked:
            self._logger.info(
                packed_storage_line(
                    "Krea-2",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                    converted=len(dense_payloads),
                    decoded_reason="Dense storage" if decision.weight_storage == "dense" else "protected module paths",
                )
            )

        if installed.nvfp4_packed:
            from invokeai.backend.krea2.nvfp4_projections import install_nvfp4_projections

            install_nvfp4_projections(model)

        if installed.fp8_kept and not installed.fp8_layers:
            # Raw fp8: no scales to attach, but say so — otherwise the tensor-core path is invisible,
            # and the only other fp8 log line (the scaled one below) never fires for this checkpoint.
            self._logger.info(
                f"Krea-2: kept {installed.fp8_kept} raw fp8 weight(s) quantized (no weight_scale in the checkpoint); "
                "they can run on the fp8 tensor cores with unit scaling."
            )

        fp8_layers = installed.fp8_layers
        if fp8_layers:
            generated_count = len(generated_fp8)
            published_count = installed.fp8_attached - generated_count
            retained_descriptions = []
            if generated_count:
                retained_descriptions.append(f"{generated_count} generated from dense weights")
            if published_count:
                retained_descriptions.append(f"{published_count} published from checkpoint")
            self._logger.info(
                f"Krea-2: retained scaled FP8 weights ({', '.join(retained_descriptions)}); "
                f"storage policy: {self._fp8_kept_reason()}."
            )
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
            # The FP8 storage selection is already satisfied by the checkpoint, so the layerwise cast has
            # nothing to add. Say so, otherwise a user who enabled it cannot tell whether it took.
            if decision.weight_storage == "fp8":
                self._logger.info(
                    "Krea-2: FP8 storage is satisfied by the checkpoint itself - its weights are already "
                    "fp8 and are kept that way, so the layerwise cast is skipped."
                )
            # The layerwise-casting path exists to *produce* fp8 weights from full-precision ones. The
            # checkpoint already is fp8, and its hooks would cast back to the compute dtype without
            # applying weight_scale, so it must not run here.
            _keep_rms_norms_in_fp32(model)
            return model

        _keep_rms_norms_in_fp32(model)
        # Honor the fp8-storage setting (re-quantizes the dequantized weights to fp8-resident on CUDA).
        if (
            legacy_fp8_remainder_blockers
            and decision.layerwise_storage
            and not installed.int8_layers
            and not installed.fp8_layers
            and not installed.fp8_kept
        ):
            schemes = ", ".join(legacy_fp8_remainder_blockers)
            self._logger.info(
                f"Krea-2: FP8 storage skipped for the dense remainder of a {schemes} checkpoint; "
                "the checkpoint's remaining weights stay at their shipped precision."
            )
        else:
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

    # The compute dtype is baked into the GGUF tensors, so the cache key must carry it: a second device with
    # a different dtype would otherwise adopt the first device's CPU weights.
    _bfloat16_safe = True

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        return TorchDevice.choose_krea2_transformer_dtype(is_gguf=True, device=device)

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
        compute_dtype = self._decision(config, SubModelType.Transformer).dtype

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
        architecture = "Krea-2 GGUF"
        reject_unmarked_int8_weights(sd, int8_markers, architecture, header_layers={})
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
                architecture=architecture,
            )
            swap_in_int8_linears(
                model,
                sd,
                quantized,
                dtype=compute_dtype,
                reserve=self._ram_cache.memory_manager.admit_construction,
                architecture=architecture,
            )
            self._logger.info(
                packed_storage_line(
                    "Krea-2",
                    "int8/int4",
                    kept=len(quantized),
                    marked=len(int8_markers),
                    dtype=compute_dtype,
                    details=("ComfyUI-GGUF Q8_CR/Q4_CR", _int4_int8_split(quantized) if quantized else ""),
                    decoded_reason="protected module paths",
                )
            )

        load_state_dict_ignoring_extras(model, sd, source="Krea-2 GGUF checkpoint", assign=True, allow_missing=True)
        # Reject GGUF layouts that don't fully populate the diffusers Krea2Transformer2DModel (city96/
        # ComfyUI GGUFs may use key names needing conversion). Failing here beats a confusing meta-tensor
        # crash mid-inference.
        _reject_incomplete_load(model, what="Krea-2 GGUF checkpoint")
        _keep_rms_norms_in_fp32(model)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3VLEncoder, format=ModelFormat.Qwen3VLEncoder)
class Qwen3VLEncoderLoader(Qwen3VLModelLoader):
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
        return super().get_size_fs(config, model_path, submodel_type)

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            return TokenizerSizing(self._component_paths(model_path)[1], TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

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
                    self._decision(config, SubModelType.VisionEncoder).dtype,
                    reserve=self._ram_cache.memory_manager.admit_construction,
                )
            case SubModelType.TextEncoder:
                model_dtype = self._decision(config, SubModelType.TextEncoder).dtype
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


def _remap_qwen3vl_singlefile_keys(sd: dict[str, Any], *, what: str = "Qwen3-VL encoder checkpoint") -> dict[str, Any]:
    """Remap ComfyUI single-file Qwen3-VL keys to the transformers ``Qwen3VLModel`` layout.

    Whole keys are rewritten, so a marker or scale follows its weight. `what` names the container in a collision
    message, so a GGUF is not reported as a checkpoint.
    """
    out: dict[str, Any] = {}
    source_of: dict[Any, Any] = {}
    for k, v in sd.items():
        new_key = qwen3vl_target_key(k) if isinstance(k, str) else k
        _put_unique_key(out, new_key, v, source=k, source_of=source_of, what=what)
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


class _Qwen3VLEncoderSingleFileLoader(Qwen3VLModelLoader, Generic[_Qwen3VLSingleFileConfig]):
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
        if submodel_type is SubModelType.VisionEncoder:
            return self._vision_encoder_nbytes(model_path)
        return super().get_size_fs(config, model_path, submodel_type)

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type in (SubModelType.Tokenizer, SubModelType.Processor):
            from invokeai.backend.qwen3_vl.qwen3_vl_assets import _TOKENIZER_DIR

            if load_bundled_qwen3_vl_tokenizer.cache_info().currsize:
                return TokenizerSizing(None, 0)
            return TokenizerSizing(_TOKENIZER_DIR, TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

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
    layers stay int8 and Comfy's ``nvfp4`` layers stay packed; the global compute switches decide whether they run natively.
    """

    CONFIG_CLASS = Qwen3VLEncoder_Checkpoint_Config

    _safetensors_readers = {SubModelType.TextEncoder: "auto"}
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
            self._decision(config, SubModelType.VisionEncoder).dtype,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )

    def _load_text_encoder(self, config: Qwen3VLEncoder_Checkpoint_Config) -> AnyModel:
        return self.load_language_model(config, reserve=self._ram_cache.memory_manager.admit_construction)

    def load_language_model(
        self,
        config: Qwen3VLEncoder_Checkpoint_Config,
        *,
        reserve: HostMemoryReserver,
    ) -> AnyModel:
        """Decode the file's language model into a `Qwen3VLModel`, without the visual tower and the LM head.

        The encoder and the Text LLM view of the same file (`TextLLMQwen3VLLoader`) both load through here, so every
        quantization decodes alike for both. `reserve` is asked for room before anything widens: the encoder passes
        the memory manager's `admit_construction`; the Text LLM view adds the LM head it widens afterwards.

        Where the weights run, whether fp8 stays packed and the compute dtype all come from this loader's load
        decision (`_decision`), so a caller that serves the file another way gets the same answers by giving the
        loader a config with the matching `cpu_only`.
        """
        import torch
        from transformers import Qwen3VLModel

        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"
        decision = self._decision(config, SubModelType.TextEncoder)
        model_dtype = decision.dtype

        # The tower is never read, so never dequantized, cast, copied or reserved for. (The file *header* is still
        # read below for quantization metadata, which can therefore still name visual layers; those hints match no
        # surviving key and are ignored.) The LM head goes with it: this model has none, and a packed one would
        # name no module.
        sd = load_safetensors_checkpoint(str(model_path), select=drop_qwen3vl_unloaded_keys)
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Qwen3-VL encoder",
            header_layers=parse_quantization_metadata(read_safetensors_metadata(model_path, self._logger)),
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=True,
            # The remap rewrites whole keys, so every marker and scale travels with its weight.
            convert=KeyConversion(
                state_dict=_remap_qwen3vl_singlefile_keys,
                layers=lambda entries: {qwen3vl_target_key(path): entry for path, entry in entries.items()},
                payloads=_remap_qwen3vl_singlefile_keys,
            ),
            reserve=reserve,
        )

        if checkpoint.int8_layers:
            # Nothing for the fp8 matmul to keep, and the storage pass casts only `_FP8_SUPPORTED_PYTORCH_LAYERS`,
            # which `Int8ConvrotLinear` is not: it would convert only what this path already left dense.
            keep_fp8 = use_fp8_storage = False
        else:
            source_is_fp8 = bool(checkpoint.fp8_layers) or any(
                getattr(t, "dtype", None) in (torch.float8_e4m3fn, torch.float8_e5m2)
                for t in checkpoint.state_dict.values()
            )
            # Both consumers were snapshotted before the shared-store lookup. Folding is irreversible,
            # so a later successful probe must not change the choice after the scales are gone.
            use_fp8_storage = source_is_fp8 and decision.storage_supported
            # The storage pass re-quantizes to fp8 anyway, so widening the raw fp8 Linears here would double the
            # reservation and the host-RAM peak (~4.4 -> ~8.9 GiB on the 4B encoder) for a value-exact round trip.
            keep_fp8 = source_is_fp8 and decision.keep_checkpoint_fp8

        # Every layer that arrived scaled, before the split folds the ones the matmul cannot take. The storage
        # pass below must leave those alone: cast again, they would be re-quantized *without* their scale.
        scaled_paths = set(checkpoint.fp8_layers)

        te_config = self._load_te_config(config)
        with accelerate.init_empty_weights():
            model = Qwen3VLModel._from_config(te_config)
        # Its weights were dropped from the state dict above, so the module has to go too -- left in
        # place it would stay on the meta device and `_reject_incomplete_load` would rightly refuse.
        drop_qwen3vl_visual_tower(model)

        def load(state_dict: dict[str, Any]) -> None:
            load_state_dict_ignoring_extras(
                model, state_dict, source="Qwen3-VL encoder checkpoint", assign=True, allow_missing=True
            )
            _reject_incomplete_load(model, what="Qwen3-VL encoder checkpoint")

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            reserve=reserve,
            source_tensors_mapped=source_tensors_mapped,
            load=load,
            logger=self._logger,
            # `Qwen3VLModel` declares none today; read rather than assumed. They are independent of
            # `_FP8_DEFAULT_SKIP_PATTERNS`, which the storage pass below applies itself.
            skip_patterns=_model_declared_skip_patterns(model),
        )
        if installed.int8_marked:
            self._logger.info(
                packed_storage_line(
                    "Qwen3-VL encoder",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    details=("int8_tensorwise checkpoint",),
                    decoded_reason="protected module paths",
                )
            )
        if installed.nvfp4_marked:
            self._logger.info(
                packed_storage_line(
                    f"Qwen3-VL encoder '{config.name}'",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                    decoded_reason="protected module paths",
                )
            )

        if installed.fp8_layers:
            # Keep the weights quantized and let CustomLinear run their matmuls on the fp8 tensor
            # cores. Same resident VRAM as the layerwise-casting path below, but without paying a
            # fp8->bf16 round trip on every forward.
            attached = installed.fp8_attached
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
            # above for exactly this table -- the reason the attach branch leaves every embedding alone. An
            # unscaled one is no exception: the Text LLM view ties a 4B's output head to this same table.
            self._apply_fp8_to_nn_module(
                model,
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=model_dtype,
                skip=lambda name, module: isinstance(module, torch.nn.Embedding)
                or (name in scaled_paths and not isinstance(module, torch.nn.Linear)),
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

        model_dtype = self._decision(config, SubModelType.TextEncoder).dtype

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
