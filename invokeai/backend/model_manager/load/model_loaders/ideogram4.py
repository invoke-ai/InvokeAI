"""Model loading for Ideogram 4 in InvokeAI.

The on-disk model is a diffusers pipeline folder bundling:
  - transformer/                 (Ideogram4Transformer, nf4 or fp8 quantized)
  - unconditional_transformer/   (Ideogram4Transformer, nf4 or fp8 quantized)
  - text_encoder/ + tokenizer/   (Qwen3-VL, nf4 or fp8)
  - vae/                         (FLUX.2-style AutoencoderKL; loaded via the vendored AutoEncoder)

The transformer is our vendored ``Ideogram4Transformer`` (not a diffusers class), so we
build it explicitly and load the prequantized state dict — mirroring how InvokeAI loads
FLUX nf4. Both transformer branches are returned as a single ``Ideogram4TransformerPair``.

Single files -- safetensors or GGUF -- hold one branch each; their loaders return a bare
``Ideogram4Transformer`` and the loader node pairs two of them.
"""

import itertools
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import accelerate
import torch
from safetensors.torch import load_file

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Ideogram4_Config,
    Main_Diffusers_Ideogram4_Config,
    Main_GGUF_Ideogram4_Config,
    _strip_comfyui_key_prefix,
)
from invokeai.backend.model_manager.load.fp8_capability import NotApplicable
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_util import TOKENIZER_RUNTIME_OVERHEAD_BYTES, TokenizerSizing
from invokeai.backend.model_manager.model_on_disk import read_safetensors_header
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.model_manager.util.qwen3_vl import (
    drop_qwen3vl_visual_tower,
    drop_qwen3vl_visual_tower_keys,
)
from invokeai.backend.quantization.fp8_scaled import (
    full_precision_hints_respected,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    reject_quantized_side_channel,
    safetensors_backend,
)
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, gguf_tensor_bytes, unpack_ggml_at_load
from invokeai.backend.quantization.int8_convrot import reject_int8_layers_a_plain_fold_cannot_decode
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import state_dict_cast_bytes
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras, log_unexpected_keys


def _load_local_state_dict(folder: Path, basename: str) -> dict[str, torch.Tensor]:
    """Load a (possibly sharded) safetensors checkpoint from a local diffusers component folder."""
    index_path = folder / f"{basename}.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        sd: dict[str, torch.Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            sd.update(load_file(folder / shard))
        return sd
    return load_file(folder / f"{basename}.safetensors")


def _fp8_dense_cast_bytes(sd: dict[str, torch.Tensor], compute_dtype: torch.dtype) -> int:
    return sum(
        tensor.nelement() * (torch.float32.itemsize if key.endswith(".weight_scale") else compute_dtype.itemsize)
        for key, tensor in sd.items()
        if tensor.is_floating_point()
        and tensor.dtype != torch.float8_e4m3fn
        and tensor.dtype != (torch.float32 if key.endswith(".weight_scale") else compute_dtype)
    )


def _verify_encoder_fully_materialized(model: torch.nn.Module, *, context: str) -> None:
    """Fail if any parameter is still on the meta device after loading the text encoder.

    The encoder is built under ``accelerate.init_empty_weights()`` (every param starts on the meta
    device) and then filled from the checkpoint. Missing keys are only acceptable for tied weights, which
    ``transformers`` materializes via ``tie_weights()``; any other missing key leaves a meta tensor that
    would pass loading but fail later during device movement or encoding. Re-tie, then hard-fail if any
    meta tensor remains so a bad/mismatched encoder is rejected at load time instead.
    """
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    meta = [
        name
        for name, tensor in itertools.chain(model.named_parameters(), model.named_buffers())
        if getattr(tensor, "is_meta", False)
    ]
    if meta:
        raise RuntimeError(
            f"{context}: {len(meta)} parameter(s) remain on the meta device after loading "
            f"(missing or mismatched weights): {meta[:10]}"
        )


@ModelLoaderRegistry.register(
    base=BaseModelType.Ideogram4,
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
    fp8_storage=NotApplicable(
        "every published build is nf4 or fp8 already: `Fp8Linear` keeps the fp8 one at a byte per weight, "
        "and casting the nf4 payload would corrupt it silently"
    ),
)
class Ideogram4DiffusersModel(ModelLoader):
    """Loads Ideogram 4 main models (nf4 / fp8) bundled in diffusers layout."""

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type is SubModelType.Tokenizer:
            return TokenizerSizing(model_path / "tokenizer", TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Diffusers_Ideogram4_Config):
            raise ValueError(f"Expected Main_Diffusers_Ideogram4_Config, got {type(config).__name__}.")
        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading Ideogram 4 main pipelines.")

        model_path = Path(config.path)

        match submodel_type:
            case SubModelType.Transformer:
                return self._load_transformer_pair(model_path)
            case SubModelType.TextEncoder:
                return self._load_text_encoder(model_path)
            case SubModelType.Tokenizer:
                from transformers import AutoTokenizer

                return AutoTokenizer.from_pretrained(model_path / "tokenizer", local_files_only=True)
            case SubModelType.VAE:
                return self._load_vae(model_path)

        raise ValueError(
            f"Unsupported submodel for Ideogram 4: {submodel_type.value if submodel_type else 'None'}. "
            "Supported: Transformer, TextEncoder, Tokenizer, VAE."
        )

    def _load_transformer_pair(self, model_path: Path) -> AnyModel:
        from invokeai.backend.ideogram4.transformer_pair import Ideogram4TransformerPair

        conditional = self._load_one_transformer(model_path / "transformer")
        unconditional = self._load_one_transformer(model_path / "unconditional_transformer")
        return Ideogram4TransformerPair(conditional=conditional, unconditional=unconditional)

    def _load_one_transformer(self, folder: Path) -> torch.nn.Module:
        from invokeai.backend.ideogram4.modeling_ideogram4 import Ideogram4Config, Ideogram4Transformer
        from invokeai.backend.ideogram4.quantized_loading import (
            is_bnb4bit_state_dict,
            is_fp8_state_dict,
            load_fp8_state_dict,
            reject_scale_spellings_this_path_drops,
            swap_linears_to_fp8,
        )

        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        sd = _load_local_state_dict(folder, "diffusion_pytorch_model")

        # Reject unsupported formats before admission can evict other models for a load that
        # cannot finish. Neither check fires on NF4 builds, which use `.absmax` and `.quant_state.*`
        # sidecars and uint8 weights.
        #
        # int8 first, for the reason `Ideogram4CheckpointModel._load_model` gives at its own probe:
        # an int8 layer ships a `.weight_scale` too, and `is_fp8_state_dict` is satisfied by that
        # suffix alone. Taken for this path's private fp8, a rotated weight gets the scale and never
        # the inverse rotation -- `Fp8Linear.forward` is `weight * weight_scale.unsqueeze(1)`, a fold
        # deferred to forward.
        #
        # What the guard lets through is an *unrotated* marked int8 build, where the scale is the
        # whole decode. Not free even so: `Fp8Linear` stores in e4m3, so the codes are requantized on
        # the way in (1.9% mean weight error, measured). No such build is published for this layout;
        # if one appears, that requantization is the thing to fix, not this refusal.
        reject_int8_layers_a_plain_fold_cannot_decode(sd, f"Ideogram 4 transformer {folder.name}")
        reject_scale_spellings_this_path_drops(sd, f"Ideogram 4 transformer {folder.name}")

        if is_bnb4bit_state_dict(sd):
            reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
            # These NF4 tensors are already packed; assign=True does not create another host copy.
            self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=0)
            # Here rather than at the top: bitsandbytes is not installed on macOS, and importing it
            # up front failed every load through this method there, fp8 and unquantized included.
            from invokeai.backend.quantization.bnb_nf4 import quantize_model_nf4

            # nf4: build the model with InvokeLinearNF4 layers (compress_statistics=False, matching
            # the on-disk single-quant format), then load the prequantized state dict. The model
            # stays on CPU/meta until the cache moves it to the GPU.
            with accelerate.init_empty_weights():
                model: torch.nn.Module = Ideogram4Transformer(Ideogram4Config())
                model = quantize_model_nf4(model, modules_to_not_convert=set(), compute_dtype=compute_dtype)
            load_state_dict_ignoring_extras(model, sd, source="Ideogram 4 nf4 transformer", assign=True)
            return model

        if is_fp8_state_dict(sd):
            reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
            additional_bytes = _fp8_dense_cast_bytes(sd, compute_dtype)
            raw_fp8_tensors = {
                key: tensor
                for key, tensor in sd.items()
                if tensor.dtype == torch.float8_e4m3fn and not (key.endswith(".weight") and f"{key}_scale" in sd)
            }
            additional_bytes += sum(tensor.nelement() * compute_dtype.itemsize for tensor in raw_fp8_tensors.values())
            self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=additional_bytes)
            # Weight-only fp8 (e4m3): dequantizes to compute dtype at forward time; runs on any device.
            with accelerate.init_empty_weights():
                model = Ideogram4Transformer(Ideogram4Config())
                # RoPE buffers are absent from the checkpoint and need the compute dtype before assignment.
                model.to(dtype=compute_dtype)
            with accelerate.init_empty_weights(include_buffers=True):
                swap_linears_to_fp8(model, sd, compute_dtype=compute_dtype)
            for key in raw_fp8_tensors:
                sd[key] = sd[key].to(dtype=compute_dtype)
            load_fp8_state_dict(model, sd, device=torch.device("cpu"), dtype=compute_dtype, assign=True)
            model.eval()
            return model

        # Unquantized fallback.
        reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
        _, additional_bytes = state_dict_cast_bytes(sd, compute_dtype, in_place=False)
        self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=additional_bytes)
        with accelerate.init_empty_weights():
            model = Ideogram4Transformer(Ideogram4Config())
        load_state_dict_ignoring_extras(model, sd, source="Ideogram 4 transformer", assign=True)
        return model.to(compute_dtype)

    def _load_text_encoder(self, model_path: Path) -> AnyModel:
        import accelerate
        from transformers import AutoConfig, AutoModel

        from invokeai.backend.ideogram4.quantized_loading import (
            FP8_TEXT_ENCODER_CONFIG_FLAG,
            load_fp8_state_dict,
            reject_scale_spellings_this_path_drops,
            swap_linears_to_fp8,
        )

        encoder_path = model_path / "text_encoder"
        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        raw_cfg = json.loads((encoder_path / "config.json").read_text(encoding="utf-8"))

        # Build the bare architecture from config, then load the prequantized weights ourselves. We must
        # NOT use transformers' native bitsandbytes loading (from_pretrained with a quantization_config)
        # because the resulting bnb Linear4bit layers are not compatible with InvokeAI's partial-loading
        # model cache. This mirrors how the FLUX T5 bnb encoder is loaded.
        cfg = AutoConfig.from_pretrained(encoder_path, local_files_only=True)
        # Drop the quantization_config so from_config builds a plain (unquantized) architecture.
        if hasattr(cfg, "quantization_config"):
            cfg.quantization_config = None

        sd = _load_local_state_dict(encoder_path, "model")
        # Ideogram 4 conditions on the Qwen3-VL language tower only -- `ideogram4/text_encoding.py`
        # drives `text_encoder.language_model` directly and never calls `forward`, so the visual tower
        # is never executed. Dropped before the reservation below, which is sized from this dict.
        sd = drop_qwen3vl_visual_tower_keys(sd)

        # Ahead of the reservation, which evicts other resident models to make space: a refusal below
        # it would flush the cache for a load that cannot finish.
        keeps_fp8 = bool(raw_cfg.get(FP8_TEXT_ENCODER_CONFIG_FLAG, False))
        if keeps_fp8:
            # The fp8 branch reads one spelling of the scale and would drop the other silently.
            reject_scale_spellings_this_path_drops(sd, f"Ideogram 4 text encoder {encoder_path.name}")
        else:
            # Everything without the flag goes to `load_state_dict(assign=True, strict=False)` below,
            # which would make the fp8 codes the parameters themselves and report the orphaned scale
            # at DEBUG. InvokeAI is the only producer that writes the flag, so a third-party fp8
            # repack of this encoder arrives here rather than in the branch above. The nf4 build is
            # unaffected: its sidecars are `.absmax` and `.quant_state.*`, which name no scale.
            reject_quantized_side_channel(sd, f"Ideogram 4 text encoder {encoder_path.name}")

        reserved_bytes = sum(t.nelement() * t.element_size() for t in sd.values())
        is_bnb_nf4 = "quantization_config" in raw_cfg and bool(raw_cfg["quantization_config"].get("load_in_4bit"))
        if is_bnb_nf4:
            # These NF4 tensors are already packed; assign=True does not create another host copy.
            additional_bytes = 0
        elif keeps_fp8:
            additional_bytes = _fp8_dense_cast_bytes(sd, compute_dtype)
        else:
            _, additional_bytes = state_dict_cast_bytes(sd, compute_dtype, in_place=False)
        self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=additional_bytes)

        if keeps_fp8:
            # Weight-only fp8 (e4m3): build the empty architecture, swap the quantized Linears for
            # Fp8Linear (gated on a saved per-row scale), then load. Mirrors the transformer fp8 branch;
            # runs on any device. strict=False tolerates the tied embed weights transformers resolves
            # itself; unexpected keys are logged at DEBUG and ignored (see `load_fp8_state_dict`).
            # assign=True fills the meta params directly.
            with accelerate.init_empty_weights():
                model: torch.nn.Module = AutoModel.from_config(cfg)
            # The folder's config can describe an encoder without a vision tower.
            drop_qwen3vl_visual_tower(model, required=False)
            with accelerate.init_empty_weights(include_buffers=True):
                swap_linears_to_fp8(model, sd, compute_dtype=compute_dtype)
            load_fp8_state_dict(model, sd, device=torch.device("cpu"), dtype=compute_dtype, assign=True, strict=False)
            _verify_encoder_fully_materialized(model, context="Ideogram 4 fp8 text encoder")
            model.eval()
            return model

        with accelerate.init_empty_weights():
            model = AutoModel.from_config(cfg)
            drop_qwen3vl_visual_tower(model, required=False)  # see the fp8 branch above
            if is_bnb_nf4:
                # Only this branch needs bitsandbytes, which macOS does not have; see the transformer.
                from invokeai.backend.quantization.bnb_nf4 import quantize_model_nf4

                model = quantize_model_nf4(model, modules_to_not_convert=set(), compute_dtype=compute_dtype)

        _, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        # Extra keys are exporter noise, not a correctness signal - log them and move on. Missing keys
        # are acceptable only for tied weights (resolved by _verify_encoder_fully_materialized via
        # tie_weights); any genuinely missing non-tied weight is caught there as a leftover meta tensor.
        log_unexpected_keys("Ideogram 4 text encoder", unexpected)
        _verify_encoder_fully_materialized(model, context="Ideogram 4 text encoder")
        if not is_bnb_nf4:
            model = model.to(compute_dtype)
        model.eval()
        return model

    def _load_vae(self, model_path: Path) -> AnyModel:
        from invokeai.backend.ideogram4.autoencoder import (
            AutoEncoder,
            AutoEncoderParams,
            convert_diffusers_state_dict,
        )

        target_device = TorchDevice.choose_torch_device()
        model_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        sd = load_file(model_path / "vae" / "diffusion_pytorch_model.safetensors")
        # No quantized layout reaches this decoder, and the load below drops what it does not
        # recognise: `load_state_dict_ignoring_extras` reports extras and copies on, so an fp8 conv
        # weight would be cast into a float32 parameter with its scale discarded. On the file's own
        # key names rather than the converted ones, so a rename cannot carry a scale out of sight.
        reject_quantized_side_channel(sd, f"Ideogram 4 VAE {model_path.name}")
        sd = convert_diffusers_state_dict(sd)
        ae = AutoEncoder(AutoEncoderParams())
        load_state_dict_ignoring_extras(ae, sd, source="Ideogram 4 VAE")
        ae.eval()
        return ae.to(model_dtype)


@ModelLoaderRegistry.register(base=BaseModelType.Ideogram4, type=ModelType.Main, format=ModelFormat.Checkpoint)
class Ideogram4CheckpointModel(ModelLoader):
    """Loads ONE branch of Ideogram 4's dual-branch transformer from a single file.

    Comfy-Org publishes the conditional and unconditional transformers as separate files
    (``ideogram4_*.safetensors`` / ``ideogram4_unconditional_*.safetensors``) whose keys are
    exactly this repository's ``Ideogram4Transformer`` state dict — no conversion. Each installs
    as its own model and the loader node pairs them, which is why this returns a bare transformer
    where the diffusers loader returns an ``Ideogram4TransformerPair``.

    Three storage schemes, distinguished by what sits next to the weights:

    - plain bf16/fp16 -- loaded verbatim;
    - ComfyUI "scaled fp8" (fp8 weight + per-tensor ``.weight_scale``, plus ``.comfy_quant``
      markers), kept quantized when either consumer wants it -- the fp8 matmul, or FP8 Storage asked
      of this model, which identification switches on for such a file by itself -- and folded into
      the compute dtype only when neither does. Kept, the 8.6 GiB file is 8.7 GiB resident; folded,
      it is 17.3 GiB. The same trade every other single-file loader here makes;
    - ComfyUI ``int8_tensorwise`` + ``convrot`` (int8 weight + per-output-channel ``.weight_scale``),
      kept in ``Int8ConvrotLinear`` and dequantized per forward, so the file's size is the resident
      size with no setting to enable and no dependence on the device.

    nvfp4 is refused at identification, not here.
    """

    _safetensors_readers = {SubModelType.Transformer: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_Ideogram4_Config):
            raise ValueError(f"Expected Main_Checkpoint_Ideogram4_Config, got {type(config).__name__}.")

        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                "A single-file Ideogram 4 checkpoint holds only a transformer; "
                f"'{submodel_type.value if submodel_type else 'None'}' is not in it. Select a standalone "
                "Qwen3-VL encoder and VAE on the model loader node, or install the diffusers pipeline."
            )

        from invokeai.backend.ideogram4.modeling_ideogram4 import Ideogram4Config, Ideogram4Transformer

        model_path = Path(config.path)
        # An Ideogram 4.6 file that an earlier release installed as Ideogram 4 (its fingerprint matched). Say so,
        # instead of failing the strict load below with a list of keys this model does not have.
        if _has_reference_projection(read_safetensors_header(model_path)):
            raise _installed_as_ideogram_4_by_mistake(config.name)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"
        _keep, model_dtype = self._storage_format(config, SubModelType.Transformer)

        sd: dict[str, torch.Tensor] = load_safetensors_checkpoint(model_path)

        # The keys are this model's and the header names them unprefixed: no conversion, no strip. The int8 build
        # marks every layer per tensor; the header carries scaled-fp8 flags on some repacks and wins over the markers.
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Ideogram 4",
            header_layers=parse_quantization_metadata(read_safetensors_metadata(model_path, self._logger)),
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=True,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )
        # Two consumers want scaled fp8 kept and either is enough: the fp8 matmul, and FP8 Storage asked of this
        # model. Folding for storage alone would leave the layerwise cast to re-encode the result as *unscaled* fp8.
        keep_fp8 = self._keep_fp8_weights(config, SubModelType.Transformer)

        with accelerate.init_empty_weights():
            model: torch.nn.Module = Ideogram4Transformer(Ideogram4Config())

        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            # Strict: the released files are key-for-key this model, so a missing or extra key means a
            # different checkpoint, not a benign naming difference.
            load=lambda state_dict: model.load_state_dict(state_dict, strict=True, assign=True),
            logger=self._logger,
            # `input_proj` and `t_embedding` must not stay quantized in either scheme: the model derives its
            # activation dtype from their weights (see `Ideogram4Transformer._skip_layerwise_casting_patterns`).
            skip_patterns=_model_declared_skip_patterns(model),
            source_tensors_mapped=source_tensors_mapped,
        )

        if installed.int8_marked:
            # `Int8ConvrotLinear` holds the stored codes and dequantizes per forward, so an 8.9 GiB file stays
            # 8.9 GiB resident on every device. What it does not get is int8 *compute*.
            self._logger.info(
                f"Ideogram 4: kept {len(installed.int8_layers)} layer(s) in int8 (int8_tensorwise checkpoint, "
                "dequantized per forward)"
            )
            return model

        fp8_layers = installed.fp8_layers
        if installed.fp8_kept and not fp8_layers:
            self._logger.info(
                f"Ideogram 4: kept {installed.fp8_kept} raw fp8 weight(s) quantized (no weight_scale in the "
                f"checkpoint), kept for {self._fp8_kept_reason()}"
            )

        if fp8_layers:
            self._logger.info(
                f"Ideogram 4: kept {installed.fp8_attached} layer(s) in fp8 (scaled fp8 checkpoint, kept for "
                f"{self._fp8_kept_reason()})"
            )
            marked = sum(1 for layer in fp8_layers.values() if layer.full_precision_matmul)
            # Only where the matmul is what runs. Kept for FP8 Storage alone, *every* layer
            # dequantizes per forward, so the hint decides nothing and the advice below would send a
            # user to override the checkpoint producer for a speedup that cannot happen.
            if marked and self._uses_fp8_compute(self._torch_device):
                if full_precision_hints_respected():
                    self._logger.info(
                        f"Ideogram 4: {marked} of {len(fp8_layers)} layer(s) are marked "
                        "full_precision_matrix_mult and will dequantize per forward. Set "
                        "fp8_compute_full_precision_hints=false to run them on the fp8 tensor cores "
                        "instead (faster, but overrides the checkpoint producer's instruction)."
                    )
                else:
                    self._logger.info(
                        f"Ideogram 4: ignoring the full_precision_matrix_mult marker on {marked} layer(s) "
                        "(fp8_compute_full_precision_hints=false)."
                    )
            # The layerwise-casting path exists to *produce* fp8 weights from full-precision ones.
            # These already are fp8, and its hooks would restore the compute dtype without applying
            # `weight_scale` — a silently wrong weight — while also disabling the matmul.
            return model

        return self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)


def _has_reference_projection(names: Iterable[str]) -> bool:
    """Whether tensor names include 4.6's reference-image projection, as identification reads them: through a ComfyUI
    `model.diffusion_model.` prefix."""
    return any(_strip_comfyui_key_prefix(name) == "ref_latent_proj.weight" for name in names)


def _installed_as_ideogram_4_by_mistake(name: str) -> ValueError:
    return ValueError(
        f"'{name}' is an Ideogram 4.6 model, not Ideogram 4: it carries the reference-image projection "
        "`ref_latent_proj`. It was installed as Ideogram 4 by an older version; re-identify it in the Model "
        "Manager (or remove and install it again) so it is registered as Ideogram 4.6."
    )


@ModelLoaderRegistry.register(base=BaseModelType.Ideogram4, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class Ideogram4GGUFModel(ModelLoader):
    """Loads ONE branch of Ideogram 4's dual-branch transformer from a GGUF file.

    The community GGUFs are conversions of the per-branch single files: key-for-key this
    repository's ``Ideogram4Transformer``, one branch per file, paired at the loader node exactly
    like the safetensors builds. The Linear weights stay packed as ``GGMLTensor`` and dequantize per
    forward through the model cache's autocast layers; what the model reads outside a matmul, and
    what is not actually quantized, is dequantized here (see `unpack_ggml_at_load`).

    No `fp8_storage` declaration: FP8 Storage is refused for every quantized format by rule, and a
    packed weight cannot be re-encoded anyway.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_GGUF_Ideogram4_Config):
            raise ValueError(f"Expected Main_GGUF_Ideogram4_Config, got {type(config).__name__}.")

        if submodel_type is not SubModelType.Transformer:
            raise ValueError(
                "A single-file Ideogram 4 GGUF holds only a transformer; "
                f"'{submodel_type.value if submodel_type else 'None'}' is not in it. Select a standalone "
                "Qwen3-VL encoder and VAE on the model loader node, or install the diffusers pipeline."
            )

        from invokeai.backend.ideogram4.modeling_ideogram4 import Ideogram4Config, Ideogram4Transformer

        # A 4.6 GGUF that an earlier release installed as Ideogram 4 (its fingerprint matched): named from the header,
        # as for the safetensors file, instead of the strict key error below.
        if _has_reference_projection(gguf_tensor_bytes(Path(config.path))):
            raise _installed_as_ideogram_4_by_mistake(config.name)

        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        sd: dict[str, torch.Tensor] = gguf_sd_loader(Path(config.path), compute_dtype=compute_dtype)

        with accelerate.init_empty_weights():
            model: torch.nn.Module = Ideogram4Transformer(Ideogram4Config())

        dequantized = unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )

        # Strict, as for the safetensors files: every published GGUF is key-for-key this model.
        model.load_state_dict(sd, strict=True, assign=True)
        sd.clear()

        self._logger.info(
            f"Ideogram 4: loaded the GGUF {config.branch} branch, {dequantized} unquantized or non-Linear "
            "tensor(s) dequantized at load, the remaining Linear weights kept packed"
        )
        return model
