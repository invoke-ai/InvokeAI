"""Class for Z-Image model loading in InvokeAI."""

from logging import Logger
from pathlib import Path
from typing import Any, Optional

import accelerate
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3ForCausalLM

from invokeai.backend.fun_controlnet.z_image import ZImageFunControl
from invokeai.backend.model_manager.checkpoint_prefix import COMFYUI_KEY_PREFIXES
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_ZImage_Config,
    Main_GGUF_ZImage_Config,
    Main_SDNQ_Diffusers_ZImage_Config,
    Main_SDNQ_ZImage_Config,
)
from invokeai.backend.model_manager.configs.qwen3_encoder import (
    QWEN3_EMBEDDING_WEIGHT,
    QWEN3_HEAD_DIM,
    QWEN3_LAYER0_WEIGHTS,
    Qwen3Encoder_Checkpoint_Config,
    Qwen3Encoder_GGUF_Config,
    Qwen3Encoder_Qwen3Encoder_Config,
    Qwen3Encoder_SDNQ_Config,
    Qwen3Encoder_SDNQ_Folder_Config,
    resolve_qwen3_encoder_dir,
)
from invokeai.backend.model_manager.load.fp8_capability import Unimplemented
from invokeai.backend.model_manager.load.load_default import (
    ModelLoader,
    _model_declared_skip_patterns,
    dense_skip_patterns,
    resolve_submodel_path,
)
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.generic_diffusers import GenericDiffusersLoader
from invokeai.backend.model_manager.load.model_util import (
    TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    TokenizerSizing,
    is_fast_vocabulary_name,
    iter_tokenizer_assets,
    iter_vocabulary_files,
)
from invokeai.backend.model_manager.load.quantized_embedding import materialize_quantized_embedding
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.model_manager.util.llamacpp_keys import (
    convert_llamacpp_decoder_keys,
    is_llamacpp_decoder_state_dict,
)
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.dense_weights import DenseWeightsRecipe
from invokeai.backend.quantization.fp8_scaled import (
    FP8_WEIGHT_DTYPES,
    QKV_SPLIT_SIDECHANNEL_SUFFIXES,
    full_precision_hints_respected,
    load_safetensors_checkpoint,
    parse_quantization_metadata,
    read_safetensors_metadata,
    reject_quantized_side_channel,
    safetensors_backend,
    split_qkv_sidechannel,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, unpack_ggml_tensor
from invokeai.backend.quantization.gguf.row_ops import chunk_rows as chunk_ggml_rows
from invokeai.backend.quantization.nvfp4 import (
    NVFP4Payload,
    split_nvfp4_rows,
)
from invokeai.backend.quantization.sdnq.detection import is_sdnq_folder
from invokeai.backend.quantization.sdnq.loaders import raise_on_incomplete_sdnq_load, sdnq_sd_loader
from invokeai.backend.quantization.sdnq.row_ops import chunk_rows as chunk_sdnq_rows
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion, SingleFileCheckpoint
from invokeai.backend.qwen3.qwen3_tokenizer import _TOKENIZER_DIR, load_bundled_qwen3_tokenizer
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import reraise_allocation_failure
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras


def _remap_z_image_layer_paths(layer_names: Any) -> dict[str, list[str]]:
    """Map native Z-Image layer paths to their diffusers equivalents.

    ``_quantization_metadata`` names its layers in the checkpoint's own scheme, but the scales are
    extracted after the state dict has been renamed. The converter and this metadata mapper share
    :func:`_z_image_source_targets`, so a fused ``qkv`` maps to the same three diffusers layers in
    both places.
    """
    mapping: dict[str, list[str]] = {}
    for name in layer_names:
        if not isinstance(name, str):
            continue
        targets = [key[: -len(".weight")] for key in _z_image_source_targets(f"{name}.weight")]
        if targets:
            mapping[name] = targets
    return mapping


def _is_z_image_transformer_key(key: Any) -> bool:
    """Whether a checkpoint key belongs to Z-Image's transformer before or after native conversion."""
    return isinstance(key, str) and (
        key.startswith(_Z_IMAGE_PREFIXES) or key in _Z_IMAGE_EXACT or key.startswith(("x_embedder.", "final_layer."))
    )


def _z_image_source_targets(key: str) -> tuple[str, ...]:
    """Map one source tensor name to its Z-Image tensor names without reading its payload."""
    if key.startswith("x_embedder."):
        return (f"all_x_embedder.2-1.{key[len('x_embedder.') :]}",)
    if key.startswith("final_layer."):
        return (f"all_final_layer.2-1.{key[len('final_layer.') :]}",)
    if key.startswith("norm_final."):
        return ()
    if ".attention.qkv." in key:
        prefix, suffix = key.rsplit(".attention.qkv.", 1)
        if suffix in ("weight", "bias", *QKV_SPLIT_SIDECHANNEL_SUFFIXES):
            return tuple(f"{prefix}.attention.{name}.{suffix}" for name in ("to_q", "to_k", "to_v"))
        return (key,)
    if ".attention." in key:
        return (
            key.replace(".q_norm.", ".norm_q.")
            .replace(".k_norm.", ".norm_k.")
            .replace(".attention.out.", ".attention.to_out.0."),
        )
    return (key,)


def _remap_nvfp4_payloads(payloads: dict[str, NVFP4Payload]) -> dict[str, NVFP4Payload]:
    """Move packed nvfp4 layers to their diffusers paths, splitting a fused QKV's tensors the way the converter
    splits its weight: into equal thirds by rows, which the block scales only survive on whole tile rows."""
    path_map = _remap_z_image_layer_paths(payloads.keys())
    remapped: dict[str, NVFP4Payload] = {}
    for name, payload in payloads.items():
        targets = path_map.get(name, [name])
        for target, split_payload in zip(targets, split_nvfp4_rows(name, payload, len(targets)), strict=True):
            if target in remapped:
                raise ValueError(
                    f"Z-Image transformer quantization paths {target!r} collide after native key conversion; "
                    "refusing to overwrite an NVFP4 payload."
                )
            remapped[target] = split_payload
    return remapped


# The ZImageTransformer2DModel's own keys. Merged checkpoints (e.g. LoRA-baked models) may bundle text encoder
# weights (text_encoders.*) beside them; those are dropped before the scales are read, so a bundled encoder's scale
# keys are not recovered as transformer layers that resolve to nothing.
_Z_IMAGE_PREFIXES = (
    "all_x_embedder.",
    "all_final_layer.",
    "layers.",
    "noise_refiner.",
    "context_refiner.",
    "t_embedder.",
    "cap_embedder.",
    "rope_embedder.",
)
_Z_IMAGE_EXACT = frozenset({"x_pad_token", "cap_pad_token"})
Z_IMAGE_DENSE_TARGETS = frozenset({"attention", "feed_forward"})


def _z_image_conversion() -> KeyConversion:
    """The native layout's conversion (when the file is native), then the drop of non-transformer keys.

    The native layout has keys like ``x_embedder.weight`` instead of ``all_x_embedder.2-1.weight``. The converter
    carries the side channel through the fused-QKV split itself; header entries and nvfp4 payloads are re-keyed by
    probing it, since they name checkpoint paths.
    """
    native = False

    def state_dict(sd: dict[str, Any]) -> dict[str, Any]:
        nonlocal native
        selected = _select_z_image_transformer_weights({key: key for key in sd})
        selected_sd = {source: sd[source] for source in selected.values()}
        native = any(k.startswith("x_embedder.") for k in selected_sd if isinstance(k, str))
        return _convert_z_image_gguf_to_diffusers(selected_sd) if native else selected_sd

    def layers(entries: Any) -> dict[str, Any]:
        if not native:
            return dict(entries)
        path_map = _remap_z_image_layer_paths(entries.keys())
        remapped: dict[str, Any] = {}
        sources: dict[str, str] = {}
        for name, hints in entries.items():
            for target in path_map.get(name, [name]):
                if target in remapped:
                    raise ValueError(
                        f"Z-Image transformer quantization hints {sources[target]!r} and {name!r} both map to "
                        f"{target!r}; refusing to overwrite a layer hint."
                    )
                remapped[target] = hints
                sources[target] = name
        return remapped

    def payloads(popped: dict[str, NVFP4Payload]) -> dict[str, NVFP4Payload]:
        remapped = _remap_nvfp4_payloads(popped) if native else popped
        # A bundled encoder's nvfp4 layers go the same way as its dense keys.
        return {path: payload for path, payload in remapped.items() if path.startswith(_Z_IMAGE_PREFIXES)}

    return KeyConversion(state_dict=state_dict, layers=layers, payloads=payloads)


def _pad_token_row(key: str, value: torch.Tensor) -> torch.Tensor:
    """A pad token as the plain ``[1, dim]`` tensor diffusers expects.

    Releases store it as ``[dim]`` or as ``[1, dim]`` (GGUF ``[dim, 1]``). Either way it has to arrive
    unpacked: the diffusers forward applies it with ``torch.where``, which a GGUF or SDNQ tensor does not
    dispatch, so a packed pad token fails the first denoising step. Anything that is not one row of
    values is refused rather than flattened into one.
    """
    if sum(extent != 1 for extent in value.shape) > 1:
        raise ValueError(f"Z-Image {key} has shape {tuple(value.shape)}; a pad token must be a single row of values.")
    if hasattr(value, "get_dequantized_tensor"):
        value = value.get_dequantized_tensor()
    return value.reshape(1, -1)


def _split_qkv_rows(key: str, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The q, k and v thirds of a fused ``qkv`` weight or bias along its leading (output) dimension.

    A packed weight is cut on its packed bytes whenever unpacking would make it larger (a quantized type, or
    F16/BF16 computed in float32). Slicing the wrapper instead would dequantize the whole weight for every
    slice and leave each part holding its own dense copy, three times what the cache counts. Each packed part
    owns its storage. Anything else is unpacked once and split as views of one storage.
    """
    if value.shape[0] % 3 != 0:
        raise ValueError(
            f"Cannot split QKV tensor '{key}': first dimension ({value.shape[0]}) "
            "is not divisible by 3. The model file may be corrupted or incompatible."
        )
    try:
        if isinstance(value, SDNQTensor):
            return chunk_sdnq_rows(value, 3)
        if isinstance(value, GGMLTensor):
            unpacked_bytes = value.tensor_shape.numel() * value.compute_dtype.itemsize
            # A 1-D bias has no rows to cut: BF16 stores it as raw bytes, two entries per value.
            if len(value.tensor_shape) > 1 and unpacked_bytes > value.quantized_data.nbytes:
                return chunk_ggml_rows(value, 3)
            value = unpack_ggml_tensor(value)
    except ValueError as error:
        raise ValueError(f"Cannot split QKV tensor '{key}': {error}") from error
    return value.chunk(3, dim=0)


def _convert_z_image_gguf_to_diffusers(sd: dict[str, Any]) -> dict[str, Any]:
    """Convert Z-Image GGUF state dict keys to diffusers format.

    The GGUF format uses original model keys that differ from diffusers:
    - qkv.weight (fused) -> to_q.weight, to_k.weight, to_v.weight (split)
    - out.weight -> to_out.0.weight
    - q_norm.weight -> norm_q.weight
    - k_norm.weight -> norm_k.weight
    - x_embedder.* -> all_x_embedder.2-1.*
    - final_layer.* -> all_final_layer.2-1.*
    - norm_final.* -> skipped (diffusers uses non-learnable LayerNorm)
    - x_pad_token, cap_pad_token -> a plain [1, dim] tensor (see _pad_token_row)

    Quantized fused weights stay packed through the split (see `_split_qkv_rows`). The fused weights in
    ``sd`` are consumed: each is removed once split, so callers must use the returned dict.
    """
    new_sd: dict[str, Any] = {}
    sources: dict[str, str] = {}

    def emit(target: Any, value: Any, source: str) -> None:
        if _is_z_image_transformer_key(target):
            if target in sources:
                raise ValueError(
                    f"Z-Image transformer source keys {sources[target]!r} and {source!r} both map to "
                    f"{target!r} during native key conversion; refusing to overwrite a weight or side channel."
                )
            sources[target] = source
        new_sd[target] = value

    for key in list(sd):
        value = sd[key]
        if not isinstance(key, str):
            emit(key, value, repr(key))
            continue

        if key in ("x_pad_token", "cap_pad_token"):
            emit(key, _pad_token_row(key, value), key)
            continue

        # Handle x_embedder -> all_x_embedder.2-1
        if key.startswith("x_embedder."):
            (new_key,) = _z_image_source_targets(key)
            emit(new_key, value, key)
            continue

        # Handle final_layer -> all_final_layer.2-1
        if key.startswith("final_layer."):
            (new_key,) = _z_image_source_targets(key)
            emit(new_key, value, key)
            continue

        # Skip norm_final keys - the diffusers model uses LayerNorm with elementwise_affine=False
        # (no learnable weight/bias), but some checkpoints (e.g., FP8) include these as all-zeros
        if key.startswith("norm_final."):
            continue

        # Handle fused QKV weights - need to split
        if ".attention.qkv." in key:
            # Get the side-channel or data suffix to decide whether it follows the split.
            suffix = key.rsplit(".attention.qkv.", 1)[1]

            if suffix not in ("weight", "bias"):
                # Quantization side-channel for the fused weight. It has to travel with the split,
                # or the recovered scale is keyed on `...attention.qkv`, a module path that no
                # longer exists — `attach_fp8_scales` then finds nothing and the three split
                # weights stay quantized but *unscaled*, i.e. off by 1/weight_scale. The same
                # applies to a `comfy_quant` marker, which is why that suffix is in the list too:
                # without it `extract_int8_convrot_markers` would find no marker for the split
                # weights and reject the checkpoint as having orphaned int8 tensors.
                if suffix in QKV_SPLIT_SIDECHANNEL_SUFFIXES:
                    for target, part in zip(
                        _z_image_source_targets(key), split_qkv_sidechannel(key, value), strict=True
                    ):
                        emit(target, part, key)
                    continue
                emit(key, value, key)
                continue

            # Split the fused QKV tensor into Q, K, V, and drop the fused weight from `sd` so only one
            # layer's packed copy exists at a time.
            for target, part in zip(_z_image_source_targets(key), _split_qkv_rows(key, value), strict=True):
                emit(target, part, key)
            del sd[key]
            continue

        # Handle attention key renaming
        if ".attention." in key:
            (new_key,) = _z_image_source_targets(key)
            emit(new_key, value, key)
            continue

        # For all other keys, just copy as-is
        emit(key, value, key)

    return new_sd


def _select_z_image_transformer_weights(names: dict[str, str]) -> dict[str, str]:
    """Select transformer tensors after removing supported wrappers from each source key."""
    selected: dict[str, str] = {}

    for source_key, raw_key in names.items():
        if not isinstance(source_key, str):
            continue
        _normalize_z_image_source_key(source_key, raw_key, selected)

    return selected


def _normalize_z_image_source_key(source_key: str, raw_key: str, seen_transformer_keys: dict[str, str]) -> str:
    """Normalize one source key and reject nested wrappers or duplicate transformer tensor names."""
    depth = 0
    offset = 0
    while True:
        prefix = next(
            (candidate for candidate in COMFYUI_KEY_PREFIXES if source_key.startswith(candidate, offset)),
            None,
        )
        if prefix is None:
            break
        depth += 1
        offset += len(prefix)
    unwrapped_key = source_key[offset:]
    if depth > 1 and _is_z_image_transformer_key(unwrapped_key):
        raise ValueError(
            f"Z-Image transformer tensor {raw_key!r} has {depth} nested ComfyUI wrappers before "
            f"{unwrapped_key!r}; only one wrapper is supported."
        )
    normalized_key = unwrapped_key if depth <= 1 else source_key
    if _is_z_image_transformer_key(normalized_key):
        previous_source = seen_transformer_keys.get(normalized_key)
        if previous_source is not None:
            raise ValueError(
                f"Z-Image transformer source keys {previous_source!r} and {raw_key!r} both normalize to "
                f"{normalized_key!r}; refusing to overwrite a selected tensor."
            )
        seen_transformer_keys[normalized_key] = raw_key
    return normalized_key


def _strip_z_image_checkpoint_prefix(sd: dict[str, Any]) -> dict[str, Any]:
    """Strip per-key source wrappers after rejecting selected transformer aliases that would collapse together."""
    normalized: dict[Any, Any] = {}
    seen_transformer_keys: dict[str, str] = {}
    changed = False
    for source_key, value in sd.items():
        if isinstance(source_key, str):
            normalized_key = _normalize_z_image_source_key(source_key, source_key, seen_transformer_keys)
            changed = changed or normalized_key != source_key
        else:
            normalized_key = source_key
        normalized[normalized_key] = value
    if not changed:
        return sd
    sd.clear()
    sd.update(normalized)
    return sd


def _build_z_image_transformer() -> torch.nn.Module:
    """Build the checkpoint loader's architecture on meta tensors."""
    from diffusers import ZImageTransformer2DModel

    with accelerate.init_empty_weights():
        return ZImageTransformer2DModel(
            all_patch_size=(2,),
            all_f_patch_size=(1,),
            in_channels=16,
            dim=3840,
            n_layers=30,
            n_refiner_layers=2,
            n_heads=30,
            n_kv_heads=30,
            norm_eps=1e-05,
            qk_norm=True,
            cap_feat_dim=2560,
            rope_theta=256.0,
            t_scale=1000.0,
            axes_dims=[32, 48, 48],
            axes_lens=[1024, 512, 512],
        )


@ModelLoaderRegistry.register(base=BaseModelType.ZImage, type=ModelType.Main, format=ModelFormat.Diffusers)
class ZImageDiffusersModel(GenericDiffusersLoader):
    """Class to load Z-Image main models (Z-Image-Turbo, Z-Image-Base, Z-Image-Edit)."""

    _bfloat16_safe = True

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        # Pipeline weights use the session dtype even when its text encoder is placed on CPU.
        return super()._select_model_dtype(config, submodel_type, self._torch_device)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if isinstance(config, Checkpoint_Config_Base):
            raise NotImplementedError("CheckpointConfigBase is not implemented for Z-Image models.")

        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading main pipelines.")

        model_path = Path(config.path)
        submodel_path = resolve_submodel_path(config, submodel_type, model_path / submodel_type.value)
        dtype = self._decision(config, submodel_type).dtype

        # Check if submodel folder has SDNQ quantization - if so, use SDNQ loader
        if self._is_sdnq_folder(submodel_path):
            if submodel_type == SubModelType.TextEncoder:
                return self._load_sdnq_text_encoder(submodel_path, dtype)
            elif submodel_type == SubModelType.Transformer:
                return self._load_sdnq_transformer(submodel_path, dtype)

        load_class = self.get_hf_load_class(model_path, submodel_type)
        repo_variant = config.repo_variant if isinstance(config, Diffusers_Config_Base) else None
        variant = repo_variant.value if repo_variant else None

        result = self._load_pretrained_variant(load_class, submodel_path, variant, torch_dtype=dtype)

        result = self._apply_fp8_layerwise_casting(result, config, submodel_type)
        return result

    def _is_sdnq_folder(self, folder_path: Path) -> bool:
        """Check if a folder contains SDNQ-quantized model weights.

        Shared detector, so this dispatch agrees with identification about markerless exports.
        """
        return is_sdnq_folder(folder_path)

    def _load_sdnq_text_encoder(self, text_encoder_path: Path, compute_dtype: torch.dtype) -> AnyModel:
        """Load SDNQ-quantized text encoder from folder."""
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from invokeai.backend.quantization.sdnq.loaders import sdnq_sd_loader
        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)
        logger.info(f"Loading SDNQ-quantized text encoder from {text_encoder_path}")

        # Load the SDNQ state dict
        sd = sdnq_sd_loader(text_encoder_path, compute_dtype=compute_dtype)

        # Determine Qwen model configuration from state dict
        layer_count = 0
        for key in sd.keys():
            if isinstance(key, str) and key.startswith("model.layers."):
                parts = key.split(".")
                if len(parts) > 2:
                    try:
                        layer_idx = int(parts[2])
                        layer_count = max(layer_count, layer_idx + 1)
                    except ValueError:
                        pass

        # Get hidden size from embed_tokens weight shape
        embed_weight = sd.get("model.embed_tokens.weight")
        if embed_weight is None:
            raise ValueError("Could not find model.embed_tokens.weight in state dict")

        embed_shape = embed_weight.shape if hasattr(embed_weight, "shape") else embed_weight.tensor_shape
        hidden_size = embed_shape[1]
        vocab_size = embed_shape[0]

        # Detect attention configuration from layer 0 weights
        q_proj_weight = sd.get("model.layers.0.self_attn.q_proj.weight")
        k_proj_weight = sd.get("model.layers.0.self_attn.k_proj.weight")
        gate_proj_weight = sd.get("model.layers.0.mlp.gate_proj.weight")

        if q_proj_weight is None or k_proj_weight is None or gate_proj_weight is None:
            raise ValueError("Could not find attention/mlp weights in state dict")

        q_shape = q_proj_weight.shape if hasattr(q_proj_weight, "shape") else q_proj_weight.tensor_shape
        k_shape = k_proj_weight.shape if hasattr(k_proj_weight, "shape") else k_proj_weight.tensor_shape
        gate_shape = gate_proj_weight.shape if hasattr(gate_proj_weight, "shape") else gate_proj_weight.tensor_shape

        head_dim = 128
        num_attention_heads = q_shape[0] // head_dim
        num_kv_heads = k_shape[0] // head_dim
        intermediate_size = gate_shape[0]

        logger.info(
            f"Qwen3 SDNQ config: layers={layer_count}, hidden={hidden_size}, "
            f"heads={num_attention_heads}, kv_heads={num_kv_heads}"
        )

        qwen_config = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=layer_count,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=40960,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            rope_theta=1000000.0,
            use_sliding_window=False,
            attention_bias=False,
            attention_dropout=0.0,
            torch_dtype=compute_dtype,
        )

        with accelerate.init_empty_weights():
            model = Qwen3ForCausalLM(qwen_config)

        # lm_head is tied to embed_tokens (re-shared below), so it is expected to be missing.
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        raise_on_incomplete_sdnq_load(
            "SDNQ Z-Image Qwen3 text encoder", missing, unexpected, allowed_missing={"lm_head.weight"}
        )

        if materialize_quantized_embedding(
            model.model.embed_tokens,
            ram_cache=self._ram_cache,
            model=model,
            state_dict=sd,
        ):
            logger.info("Dequantized embed_tokens weight for embedding lookups")

        # Handle tied weights
        if qwen_config.tie_word_embeddings:
            if model.lm_head.weight.is_meta:
                model.lm_head.weight = model.model.embed_tokens.weight
            else:
                model.tie_weights()

        # Re-initialize meta tensor buffers
        for name, buffer in list(model.named_buffers()):
            if buffer.is_meta:
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent = model.get_submodule(parts[0])
                    buffer_name = parts[1]
                else:
                    parent = model
                    buffer_name = name

                if buffer_name == "inv_freq":
                    base = qwen_config.rope_theta
                    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
                    parent.register_buffer(buffer_name, inv_freq.to(dtype=compute_dtype), persistent=False)

        # Fail fast if any required parameter is still on the meta device (e.g. a partial export).
        # This mirrors the standalone SDNQ Qwen3 encoder loader's final guard.
        meta_params = [name for name, p in model.named_parameters() if p.is_meta]
        if meta_params:
            raise RuntimeError(f"SDNQ Z-Image Qwen3 text encoder has parameters left on meta: {meta_params}")

        return model

    def _load_sdnq_transformer(self, transformer_path: Path, compute_dtype: torch.dtype) -> AnyModel:
        """Load SDNQ-quantized transformer from folder."""
        from invokeai.backend.quantization.sdnq.loaders import sdnq_sd_loader
        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)
        logger.info(f"Loading SDNQ-quantized transformer from {transformer_path}")

        # Load the SDNQ state dict
        sd = sdnq_sd_loader(transformer_path, compute_dtype=compute_dtype)

        # Check if conversion is needed (original format vs diffusers format)
        needs_conversion = any(k.startswith("x_embedder.") for k in sd.keys() if isinstance(k, str))
        if needs_conversion:
            sd = _convert_z_image_gguf_to_diffusers(sd)

        model = _build_z_image_transformer()

        load_state_dict_ignoring_extras(model, sd, source="Z-Image transformer", assign=True)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.ZImage, type=ModelType.Main, format=ModelFormat.Checkpoint)
class ZImageCheckpointModel(ModelLoader):
    """Class to load Z-Image transformer models from single-file checkpoints (safetensors, etc)."""

    _safetensors_readers = {SubModelType.Transformer: "auto"}
    _nvfp4_storage_supported = True
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})

    @classmethod
    def dense_weights_recipe(
        cls, config: AnyModelConfig, source_path: Path | None, logger: Logger
    ) -> DenseWeightsRecipe:
        return DenseWeightsRecipe(
            build_model=_build_z_image_transformer,
            targets=Z_IMAGE_DENSE_TARGETS,
            select=_select_z_image_transformer_weights,
            convert=lambda: _z_image_conversion().state_dict,
            output_config_type=Main_Checkpoint_ZImage_Config,
        )

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only CheckpointConfigBase models are currently supported here.")

        match submodel_type:
            case SubModelType.Transformer:
                return self._load_from_singlefile(config)

        raise ValueError(
            f"Only Transformer submodels are currently supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_from_singlefile(
        self,
        config: AnyModelConfig,
    ) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_ZImage_Config):
            raise TypeError(
                f"Expected Main_Checkpoint_ZImage_Config, got {type(config).__name__}. "
                "Model configuration type mismatch."
            )
        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        # Use the same dtype snapshot that selected the shared-weight cache key.
        decision = self._decision(config, SubModelType.Transformer)
        keep_fp8, model_dtype = decision.keep_checkpoint_fp8, decision.dtype

        # Create an empty model first so the reader can validate candidate weights against its modules.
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
            # Preserve the shared reader's in-place dict lifecycle for single-file recovery.
            sd = load_safetensors_checkpoint(model_path)
            sd = _strip_z_image_checkpoint_prefix(sd)
            header_hints = strip_layer_path_prefix(
                parse_quantization_metadata(read_safetensors_metadata(model_path, self._logger))
            )
            conversion = _z_image_conversion()
        else:
            sd = dense_read.state_dict
            dense_payloads = dense_read.nvfp4_payloads
            generated_fp8 = dense_read.generated_fp8
            generated_int8 = sum(key.endswith(".comfy_quant") for key in dense_read.state_dict)
            header_hints = {}
            conversion = None
            source_tensors_mapped = False

        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Z-Image",
            header_layers=header_hints,
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=True,
            convert=conversion,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )
        # Keep the source schemes before install consumes its side channels. The legacy cast is a
        # remainder policy, so protected-only or force-folded INT8/FP8 still governs its dense layers.
        legacy_fp8_remainder_blockers = (
            checkpoint.legacy_fp8_remainder_blockers(consumed_by=model) if decision.layerwise_storage else ()
        )
        checkpoint.nvfp4_payloads.update(dense_payloads)

        # Honor the model's own precision-sensitive list on every path below. Z-Image declares
        # ["t_embedder", "cap_embedder"] because `ZImageTimestepEmbedder.forward` reads
        # `self.mlp[0].weight.dtype` to pick the dtype it casts its activations to, and a quantized
        # weight there breaks that branch whichever scheme it comes from: an fp8 weight turns the
        # activations fp8 and the forward dies in `x.abs()`; an `Int8ConvrotLinear` or `NVFP4Linear`
        # reports an integer dtype, the forward falls through to a `compute_dtype` attribute these
        # modules do not have, and the timestep branch silently runs in float32 into a bf16 model.
        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            dense=decision.weight_storage == "dense",
            generated_fp8=generated_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            source_tensors_mapped=source_tensors_mapped,
            load=lambda state_dict: load_state_dict_ignoring_extras(
                model, state_dict, source="Z-Image transformer checkpoint", assign=True
            ),
            logger=self._logger,
            skip_patterns=_model_declared_skip_patterns(model),
        )

        if installed.int8_marked:
            # What did not stay int8 was widened to the compute dtype, which explains a resident size twice what
            # the file suggests.
            self._logger.info(
                packed_storage_line(
                    "Z-Image",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    details=("rotated int8_tensorwise" if generated_int8 else "int8_tensorwise checkpoint",),
                    converted=generated_int8,
                    decoded_reason="Dense storage" if decision.weight_storage == "dense" else "protected module paths",
                )
            )
        if installed.nvfp4_marked:
            self._logger.info(
                packed_storage_line(
                    "Z-Image",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                    converted=len(dense_payloads),
                    decoded_reason=(
                        "Dense storage" if decision.weight_storage == "dense" else "precision-sensitive or not a Linear"
                    ),
                )
            )

        if installed.nvfp4_packed:
            from invokeai.backend.z_image.nvfp4_projections import install_nvfp4_projections

            install_nvfp4_projections(model)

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
                f"Z-Image: retained scaled FP8 weights ({', '.join(retained_descriptions)}); "
                f"storage policy: {self._fp8_kept_reason()}."
            )
            marked = sum(1 for layer in fp8_layers.values() if layer.full_precision_matmul)
            if marked and full_precision_hints_respected():
                self._logger.info(
                    f"Z-Image: {marked} of {len(fp8_layers)} layer(s) are marked full_precision_matrix_mult "
                    "and will dequantize per forward. Set fp8_compute_full_precision_hints=false to run "
                    "them on the fp8 tensor cores instead."
                )
        elif installed.fp8_kept:
            self._logger.info(
                f"Z-Image: kept {installed.fp8_kept} raw fp8 weight(s) quantized (no weight_scale in the checkpoint); "
                "they can run on the fp8 tensor cores with unit scaling."
            )

        # FP8 *storage* on top. When nothing was kept quantized above, every param is uniform
        # `model_dtype` here, so the layerwise cast has one unambiguous compute dtype to restore to.
        # When weights *were* kept fp8, or an int8 layer was kept, `_apply_fp8_layerwise_casting` bails out on its
        # own (and says so in the log). For fp8 its hooks would restore the compute dtype before every forward,
        # which disables the fp8 matmul where there is one and drops the `weight_scale` where there is not -- and
        # saves no VRAM either way. An nvfp4 build is cast: its dense layers go to fp8, its nvfp4 buffers stay.
        if (
            legacy_fp8_remainder_blockers
            and decision.layerwise_storage
            and not generated_fp8
            and not installed.int8_layers
            and not installed.fp8_layers
            and not installed.fp8_kept
        ):
            schemes = ", ".join(legacy_fp8_remainder_blockers)
            self._logger.info(
                f"Z-Image: FP8 storage skipped for the dense remainder of a {schemes} checkpoint; "
                "the checkpoint's remaining weights stay at their shipped precision."
            )
        elif not generated_fp8:
            model = self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.ZImage, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class ZImageGGUFCheckpointModel(ModelLoader):
    """Class to load GGUF-quantized Z-Image transformer models."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only CheckpointConfigBase models are currently supported here.")

        match submodel_type:
            case SubModelType.Transformer:
                return self._load_from_singlefile(config)

        raise ValueError(
            f"Only Transformer submodels are currently supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_from_singlefile(
        self,
        config: AnyModelConfig,
    ) -> AnyModel:
        from diffusers import ZImageTransformer2DModel

        if not isinstance(config, Main_GGUF_ZImage_Config):
            raise TypeError(
                f"Expected Main_GGUF_ZImage_Config, got {type(config).__name__}. Model configuration type mismatch."
            )
        model_path = Path(config.path)

        # Determine safe dtype based on target device capabilities
        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        # Load the GGUF state dict
        sd = gguf_sd_loader(model_path, compute_dtype=compute_dtype)

        # Some Z-Image GGUF models have keys prefixed with "diffusion_model." or
        # "model.diffusion_model." (ComfyUI-style format). Check if we need to strip this prefix.
        sd = _strip_z_image_checkpoint_prefix(sd)

        # Convert GGUF format keys to diffusers format
        sd = _convert_z_image_gguf_to_diffusers(sd)

        # Create an empty model with the default Z-Image config
        # Z-Image-Turbo uses these default parameters from diffusers
        with accelerate.init_empty_weights():
            model = ZImageTransformer2DModel(
                all_patch_size=(2,),
                all_f_patch_size=(1,),
                in_channels=16,
                dim=3840,
                n_layers=30,
                n_refiner_layers=2,
                n_heads=30,
                n_kv_heads=30,
                norm_eps=1e-05,
                qk_norm=True,
                cap_feat_dim=2560,
                rope_theta=256.0,
                t_scale=1000.0,
                axes_dims=[32, 48, 48],
                axes_lens=[1024, 512, 512],
            )

        load_state_dict_ignoring_extras(model, sd, source="Z-Image GGUF transformer checkpoint", assign=True)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.ZImage, type=ModelType.Main, format=ModelFormat.SDNQQuantized)
class ZImageSDNQCheckpointModel(ModelLoader):
    """Class to load SDNQ-quantized Z-Image transformer models.

    Handles both single-file SDNQ checkpoints (``Main_SDNQ_ZImage_Config``) and full
    diffusers-pipeline folders (``Main_SDNQ_Diffusers_ZImage_Config``), where the
    quantized weights live under ``transformer/`` alongside a ``config.json`` that
    describes the architecture.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, (Main_SDNQ_ZImage_Config, Main_SDNQ_Diffusers_ZImage_Config)):
            raise ValueError(
                "Only Main_SDNQ_ZImage_Config or Main_SDNQ_Diffusers_ZImage_Config models are supported here."
            )

        # Single-file SDNQ checkpoints only carry the transformer.
        if isinstance(config, Main_SDNQ_ZImage_Config):
            if submodel_type == SubModelType.Transformer:
                return self._load_from_singlefile(config)
            raise ValueError(
                f"Single-file SDNQ Z-Image checkpoints only provide the Transformer submodel. "
                f"Received: {submodel_type.value if submodel_type else 'None'}"
            )

        # Full ZImagePipeline folder — dispatch each submodel out of its own subfolder so the
        # model can be used as a 'Qwen3 & VAE source model' for other Z-Image runs.
        match submodel_type:
            case SubModelType.Transformer:
                return self._load_from_diffusers_folder(config)
            case SubModelType.TextEncoder:
                return self._load_text_encoder(config)
            case SubModelType.Tokenizer:
                return self._load_tokenizer(config)
            case SubModelType.VAE:
                return self._load_vae(config)

        raise ValueError(
            f"Unsupported submodel type for SDNQ ZImagePipeline: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_text_encoder(self, config: Main_SDNQ_Diffusers_ZImage_Config) -> AnyModel:
        from transformers import AutoConfig, Qwen3ForCausalLM

        te_dir = resolve_submodel_path(config, SubModelType.TextEncoder, Path(config.path) / "text_encoder")
        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        te_config = AutoConfig.from_pretrained(te_dir, local_files_only=True)
        with accelerate.init_empty_weights():
            model = Qwen3ForCausalLM(te_config)

        sd = sdnq_sd_loader(te_dir, compute_dtype=compute_dtype)
        # Qwen3ForCausalLM may share lm_head.weight with model.embed_tokens.weight; missing keys
        # for that tie are expected and handled by re-sharing post-load.
        missing = load_state_dict_ignoring_extras(
            model, sd, source="SDNQ Qwen3 text encoder", assign=True, allowed_missing={"lm_head.weight"}
        )
        if missing == ["lm_head.weight"]:
            model.lm_head.weight = model.model.embed_tokens.weight
        return model

    def _load_tokenizer(self, config: Main_SDNQ_Diffusers_ZImage_Config) -> AnyModel:
        tok_dir = resolve_submodel_path(config, SubModelType.Tokenizer, Path(config.path) / "tokenizer")
        return AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)

    def _load_vae(self, config: Main_SDNQ_Diffusers_ZImage_Config) -> AnyModel:
        from diffusers import AutoencoderKL

        vae_dir = resolve_submodel_path(config, SubModelType.VAE, Path(config.path) / "vae")
        # The dtype `ZImageDiffusersModel` gives every component of a Diffusers pipeline.
        dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
        return AutoencoderKL.from_pretrained(vae_dir, torch_dtype=dtype, local_files_only=True)

    def _load_from_singlefile(
        self,
        config: Main_SDNQ_ZImage_Config,
    ) -> AnyModel:
        from diffusers import ZImageTransformer2DModel

        model_path = Path(config.path)

        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        sd = sdnq_sd_loader(model_path, compute_dtype=compute_dtype)

        # Some Z-Image SDNQ models may have keys prefixed with "diffusion_model." or
        # "model.diffusion_model." (ComfyUI-style format). Check if we need to strip this prefix.
        sd = _strip_z_image_checkpoint_prefix(sd)

        # Check if conversion is needed (original format vs diffusers format)
        needs_conversion = any(k.startswith("x_embedder.") for k in sd.keys() if isinstance(k, str))
        if needs_conversion:
            sd = _convert_z_image_gguf_to_diffusers(sd)

        # Create an empty model with the default Z-Image config
        with accelerate.init_empty_weights():
            model = ZImageTransformer2DModel(
                all_patch_size=(2,),
                all_f_patch_size=(1,),
                in_channels=16,
                dim=3840,
                n_layers=30,
                n_refiner_layers=2,
                n_heads=30,
                n_kv_heads=30,
                norm_eps=1e-05,
                qk_norm=True,
                cap_feat_dim=2560,
                rope_theta=256.0,
                t_scale=1000.0,
                axes_dims=[32, 48, 48],
                axes_lens=[1024, 512, 512],
            )

        load_state_dict_ignoring_extras(model, sd, source="SDNQ Z-Image transformer checkpoint", assign=True)
        return model

    def _load_from_diffusers_folder(
        self,
        config: Main_SDNQ_Diffusers_ZImage_Config,
    ) -> AnyModel:
        from diffusers import ZImageTransformer2DModel

        # When ZImagePipeline is registered with submodels, the transformer submodel's path points
        # into transformer/ directly. The pipeline-level Main config has its own path at the root.
        # Either way, locate the transformer/config.json + safetensors.
        model_path = Path(config.path)
        transformer_path = resolve_submodel_path(
            config,
            SubModelType.Transformer,
            model_path / "transformer" if (model_path / "transformer").is_dir() else model_path,
        )

        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        # Build the empty model from the on-disk architecture description so we honor non-default
        # axes_lens / dim / etc. that the single-file path hardcodes.
        with accelerate.init_empty_weights():
            model = ZImageTransformer2DModel.from_config(
                ZImageTransformer2DModel.load_config(transformer_path, local_files_only=True)
            )

        sd = sdnq_sd_loader(transformer_path, compute_dtype=compute_dtype)
        # Diffusers-format Z-Image keys already match ZImageTransformer2DModel.state_dict(),
        # so no BFL→diffusers conversion is needed here. The transformer has no tied/shared weights,
        # so we expect a complete state dict — any missing key would leave a required parameter on a
        # meta tensor and fail later during device movement or inference. Fail fast here instead.
        missing, unexpected = model.load_state_dict(sd, assign=True, strict=False)
        raise_on_incomplete_sdnq_load("SDNQ Z-Image transformer", missing, unexpected)
        return model


class _Qwen3BundledTokenizerLoader(ModelLoader):
    """Common tokenizer policy for encoder containers using the vendored vocabulary."""

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type is SubModelType.Tokenizer:
            if load_bundled_qwen3_tokenizer.cache_info().currsize:
                return TokenizerSizing(None, 0)
            return TokenizerSizing(_TOKENIZER_DIR, TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)


def _qwen3_tokenizer_dir(model_path: Path) -> Path:
    """Where a Qwen3 encoder folder keeps its tokenizer files: tokenizer/ beside text_encoder/, else the root."""
    is_nested = resolve_qwen3_encoder_dir(model_path) != model_path
    return model_path / "tokenizer" if is_nested else model_path


def _is_usable_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Whether a parsed tokenizer has a vocabulary and encodes text: none that turns "a" into no tokens passes.

    The vocabulary must hold a token that is neither added nor special. Without vocabulary files AutoTokenizer can
    still return a tokenizer, whose `vocab_size` need not be 0 and whose tokenizer_config.json may add tokens that are
    not special. Such a token can also be the class's own unknown token, so "a" is encoded too: it is a single byte,
    which every byte-level BPE vocabulary (Qwen's kind) holds.
    """
    declared = set(tokenizer.get_added_vocab()) | set(tokenizer.all_special_tokens)
    if not set(tokenizer.get_vocab()) - declared:
        return False
    try:
        return bool(tokenizer("a", add_special_tokens=False).input_ids)
    except Exception as e:
        reraise_allocation_failure(e)
        return False


def _names_a_qwen3_vocabulary(names: set[str]) -> bool:
    """Whether casefolded file names include a vocabulary Transformers reads without being told."""
    return (
        bool(names & {"tokenizer.json", "tokenizer.model", "tiktoken.model"}) or {"vocab.json", "merges.txt"} <= names
    )


def _has_standard_qwen3_vocabulary(tokenizer_dir: Path) -> bool:
    """Whether such a vocabulary is directly in the tokenizer folder, in any letter case. Opens no file."""
    files = iter_tokenizer_assets(tokenizer_dir, "*")
    return _names_a_qwen3_vocabulary({path.name.casefold() for path in files if path.is_file()})


def _may_load_local_qwen3_tokenizer(tokenizer_dir: Path) -> bool:
    """Whether the folder's own tokenizer is parsed, and therefore sized. Opens no file.

    That takes a standard vocabulary, or a tokenizer_config.json and, anywhere below the folder, which the config may
    name, a standard or versioned one. The config can also name a vocabulary this does not count: outside the folder,
    behind a link to a folder, or under another name. It is read only if the folder is parsed for another file; outside
    the folder, behind a link, or under a name no estimate counts, its bytes are not charged. A folder with only the
    config gets the bundled tokenizer.
    """
    if _has_standard_qwen3_vocabulary(tokenizer_dir):
        return True
    if not (tokenizer_dir / "tokenizer_config.json").is_file():
        return False
    names = {path.name.casefold() for path in iter_vocabulary_files(tokenizer_dir)}
    return _names_a_qwen3_vocabulary(names) or any(map(is_fast_vocabulary_name, names))


def _holds_tokenizer_files(tokenizer_dir: Path) -> bool:
    """Whether the folder brings anything of a tokenizer, so that replacing it is worth a warning."""
    metadata = {"tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}
    if any(path.name.casefold() in metadata for path in iter_tokenizer_assets(tokenizer_dir, "*")):
        return True
    return any(iter_vocabulary_files(tokenizer_dir))


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3Encoder, format=ModelFormat.Qwen3Encoder)
class Qwen3EncoderLoader(_Qwen3BundledTokenizerLoader):
    """Class to load standalone Qwen3 Encoder models for Z-Image (directory format)."""

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if submodel_type is SubModelType.Tokenizer:
            tokenizer_dir = _qwen3_tokenizer_dir(model_path)
            # Sizing precedes memory admission, so it opens no file. The load parses the folder and checks the result.
            if _may_load_local_qwen3_tokenizer(tokenizer_dir):
                return TokenizerSizing(tokenizer_dir, TOKENIZER_RUNTIME_OVERHEAD_BYTES, search_subfolders=True)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def _load_folder_tokenizer(self, tokenizer_dir: Path) -> PreTrainedTokenizerBase:
        """The folder's tokenizer where it is parsed and usable, else the bundled one.

        Which files the parser reads is its own business, so the result is checked rather than predicted. An error
        surfaces if the folder has a standard vocabulary: a tokenizer of its own under a default name is not replaced
        because it fails to load.
        """
        if _may_load_local_qwen3_tokenizer(tokenizer_dir):
            try:
                # Use local_files_only=True to prevent network requests for validation
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
            except Exception as e:
                reraise_allocation_failure(e)
                if _has_standard_qwen3_vocabulary(tokenizer_dir):
                    raise
                problem = f"could not be loaded ({e})"
            else:
                if _is_usable_tokenizer(tokenizer):
                    return tokenizer
                problem = "yielded no usable tokenizer"
        elif _holds_tokenizer_files(tokenizer_dir):
            problem = "include no vocabulary that is loaded"
        else:
            return load_bundled_qwen3_tokenizer()
        self._logger.warning(f"The tokenizer files in {tokenizer_dir} {problem}; using the bundled Qwen3 tokenizer.")
        return load_bundled_qwen3_tokenizer()

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Qwen3Encoder_Qwen3Encoder_Config):
            raise ValueError("Only Qwen3Encoder_Qwen3Encoder_Config models are supported here.")

        model_path = Path(config.path)

        match submodel_type:
            case SubModelType.Tokenizer:
                return self._load_folder_tokenizer(_qwen3_tokenizer_dir(model_path))
            case SubModelType.TextEncoder:
                # Determine safe dtype based on target device capabilities
                target_device = TorchDevice.choose_torch_device()
                model_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)
                # Use local_files_only=True to prevent network requests for validation
                return Qwen3ForCausalLM.from_pretrained(
                    resolve_qwen3_encoder_dir(model_path),
                    torch_dtype=model_dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )

        raise ValueError(
            f"Only Tokenizer and TextEncoder submodels are supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )


@ModelLoaderRegistry.register(
    base=BaseModelType.ZImage,
    type=ModelType.ControlNet,
    format=ModelFormat.Checkpoint,
    fp8_storage=Unimplemented(
        "the control is cast to the compute dtype at load and runs as its own module tree, so the layerwise cast "
        "would fit; the Union and Tile 2.1 builds are 6.7 GB in bf16, so this one is worth closing"
    ),
)
class ZImageFunControlNetLoader(ModelLoader):
    """Loads a Z-Image Fun-ControlNet (Union 1.0, 2.0, 2.1, 2.1 Lite, Tile 2.1) from its safetensors file.

    The file carries no config: `ZImageFunControl.from_state_dict` reads the width and the variant off the tensors.
    Cast to the device's bfloat16-safe dtype, the policy the transformer loaders follow.
    """

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        from safetensors.torch import load_file

        if not isinstance(config, Checkpoint_Config_Base):
            raise ValueError("Only checkpoint configs are supported here.")
        path = Path(config.path)
        sd = load_file(path)
        # Before the layout is read: the shapes mean nothing on a packed weight, and the tensors are assigned as they
        # are, so no scale would be folded in. alibaba-pai publishes dense bf16 files only.
        reject_quantized_side_channel(sd, f"Z-Image ControlNet checkpoint {path.name}")
        control = ZImageFunControl.from_state_dict(sd, dtype=TorchDevice.choose_bfloat16_safe_dtype(self._torch_device))
        self._logger.info(f"Z-Image ControlNet {path.name}: the {control.variant.name} layout")
        return control


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3Encoder, format=ModelFormat.Checkpoint)
class Qwen3EncoderCheckpointLoader(_Qwen3BundledTokenizerLoader):
    """Class to load single-file Qwen3 Encoder models for Z-Image (safetensors format).

    ComfyUI 'scaled fp8' Linear layers stay float8 with the file's own scale where the device can hold float8, and are
    dequantized per forward, never multiplied in fp8. Elsewhere, and for a CPU-only encoder, they are folded into the
    compute dtype. Embeddings are always folded; nvfp4 and int8 convrot layers stay packed, and the global compute
    switches decide whether they run natively.
    """

    _safetensors_readers = {SubModelType.TextEncoder: "auto"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.TextEncoder})
    _encoder_fp8_storage = True

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Qwen3Encoder_Checkpoint_Config):
            raise ValueError("Only Qwen3Encoder_Checkpoint_Config models are supported here.")

        match submodel_type:
            case SubModelType.TextEncoder:
                return self._load_from_singlefile(config)
            case SubModelType.Tokenizer:
                # Single-file checkpoints ship no tokenizer files; use the vendored copy.
                return self._load_bundled_tokenizer()

        raise ValueError(
            f"Only TextEncoder and Tokenizer submodels are supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_bundled_tokenizer(self) -> AnyModel:
        """Load the Qwen3 tokenizer from the vendored, bundled copy.

        Single-file / GGUF checkpoints do not ship tokenizer files. The Qwen3 BPE
        tokenizer is identical across the 0.6B / 4B / 8B variants, so we load the
        self-contained copy vendored in the package — fully offline, no HuggingFace
        download required.
        """
        return load_bundled_qwen3_tokenizer()

    def _load_from_singlefile(
        self,
        config: AnyModelConfig,
    ) -> AnyModel:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)

        if not isinstance(config, Qwen3Encoder_Checkpoint_Config):
            raise TypeError(
                f"Expected Qwen3Encoder_Checkpoint_Config, got {type(config).__name__}. "
                "Model configuration type mismatch."
            )
        model_path = Path(config.path)
        source_tensors_mapped = safetensors_backend(model_path) == "mmap"

        device_keeps_fp8, model_dtype = self._storage_format(config, SubModelType.TextEncoder)

        # Load the state dict from safetensors file
        sd = load_safetensors_checkpoint(model_path)
        original_key_count = len(sd)

        # `lm_head` is tied to the embeddings below, which replaces whatever it would be loaded with. Dropped whole
        # before the side channel is read: `tie_weights` would assign the embedding Parameter straight over an
        # installed `Int8ConvrotLinear`'s or `NVFP4Linear`'s buffers, and a scale left behind would be charged and
        # attached to nothing.
        for key in [k for k in sd if isinstance(k, str) and k.startswith("lm_head.")]:
            del sd[key]
        # Comfy's fp4_mixed encoders keep most projections in nvfp4, beside scaled fp8; the header names them.
        header_layers = parse_quantization_metadata(read_safetensors_metadata(model_path, logger))
        header_layers.pop("lm_head", None)
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="Qwen3 encoder",
            header_layers=header_layers,
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=True,
            reserve=self._ram_cache.memory_manager.admit_construction,
        )

        # Count the number of layers by looking at layer keys
        layer_count = 0
        for key in sd.keys():
            if isinstance(key, str) and key.startswith("model.layers."):
                parts = key.split(".")
                if len(parts) > 2:
                    try:
                        layer_idx = int(parts[2])
                        layer_count = max(layer_count, layer_idx + 1)
                    except ValueError:
                        pass

        # Get vocab size from embed_tokens weight shape
        embed_weight = sd.get("model.embed_tokens.weight")
        if embed_weight is None:
            raise ValueError("Could not find model.embed_tokens.weight in state dict")

        vocab_size = embed_weight.shape[0]
        embed_hidden_size = embed_weight.shape[1]

        # Detect model variant based on embed_tokens hidden size and layer count
        # FLUX 2 Klein / Z-Image uses Qwen3 configurations from ComfyUI:
        # Reference: https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/text_encoders/llama.py
        # - Qwen3-4B: hidden_size=2560, 36 layers, 32 heads, 8 KV heads, intermediate=9728
        # - Qwen3-8B: hidden_size=4096, 36 layers, 32 heads, 8 KV heads, intermediate=12288
        if embed_hidden_size == 2560 and layer_count == 36:
            # Qwen3-4B variant (FLUX 2 Klein / Z-Image)
            logger.info("Detected Qwen3-4B variant (FLUX 2 Klein / Z-Image)")
            hidden_size = 2560
            num_attention_heads = 32
            num_kv_heads = 8
            intermediate_size = 9728
            head_dim = 128
            max_position_embeddings = 40960
        elif embed_hidden_size == 4096 and layer_count == 36:
            # Qwen3-8B variant
            logger.info("Detected Qwen3-8B variant")
            hidden_size = 4096
            num_attention_heads = 32
            num_kv_heads = 8
            intermediate_size = 12288
            head_dim = 128
            max_position_embeddings = 40960
        else:
            # Unknown variant - try to detect from weights
            logger.warning(
                f"Unknown Qwen3 variant: embed_hidden_size={embed_hidden_size}, layers={layer_count}. "
                "Attempting to detect configuration from weights..."
            )

            def output_rows(path: str) -> int | None:
                # A packed layer's weight has left `sd`; its payload knows the rows.
                if path in checkpoint.nvfp4_payloads:
                    return checkpoint.nvfp4_payloads[path].out_features
                weight = sd.get(f"{path}.weight")
                return None if weight is None else weight.shape[0]

            q_rows = output_rows("model.layers.0.self_attn.q_proj")
            k_rows = output_rows("model.layers.0.self_attn.k_proj")
            gate_rows = output_rows("model.layers.0.mlp.gate_proj")

            if q_rows is None or k_rows is None or gate_rows is None:
                raise ValueError("Could not find attention/mlp weights to determine configuration")

            hidden_size = embed_hidden_size
            head_dim = 128
            num_attention_heads = q_rows // head_dim
            num_kv_heads = k_rows // head_dim
            intermediate_size = gate_rows
            max_position_embeddings = 40960

        logger.info(
            f"Qwen3 config: hidden_size={hidden_size}, layers={layer_count}, "
            f"heads={num_attention_heads}, kv_heads={num_kv_heads}, intermediate={intermediate_size}"
        )

        # Create Qwen3 config
        qwen_config = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=layer_count,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            rope_theta=1000000.0,
            use_sliding_window=False,
            attention_bias=False,
            attention_dropout=0.0,
            torch_dtype=model_dtype,
        )

        # Use Qwen3ForCausalLM - the correct model class for Z-Image text encoder
        # Use init_empty_weights for fast model creation, then load weights with assign=True. Built before the
        # reservation, which depends on its modules: they decide which nvfp4 layers stay packed.
        with accelerate.init_empty_weights():
            model = Qwen3ForCausalLM(qwen_config)

        # Text encoders have no FP8 Storage setting, so the device decides (`_storage_format`), as for the other
        # encoders: float8 where the device can hold it or multiply in it, folded into the compute dtype elsewhere.
        source_is_fp8 = bool(checkpoint.fp8_layers) or any(
            getattr(tensor, "dtype", None) in FP8_WEIGHT_DTYPES for tensor in sd.values()
        )
        keep_fp8 = source_is_fp8 and device_keeps_fp8
        if checkpoint.fp8_layers and not keep_fp8:
            logger.info(f"Qwen3 encoder: folded {len(checkpoint.fp8_layers)} scaled fp8 layer(s) into {model_dtype}.")
        logger.info(f"Loaded state dict with {len(sd)} keys (originally {original_key_count})")

        def load(state_dict: dict[str, Any]) -> None:
            # assign=True replaces meta tensors with real ones from state dict
            load_state_dict_ignoring_extras(
                model, state_dict, source="Qwen3 text encoder checkpoint", assign=True, allow_missing=True
            )

            # Handle tied weights: lm_head shares weight with embed_tokens when tie_word_embeddings=True
            # This doesn't work automatically with init_empty_weights, so we need to manually tie them
            if qwen_config.tie_word_embeddings:
                model.tie_weights()

            # Re-initialize any remaining meta tensor buffers (like rotary embeddings inv_freq)
            # These are computed from config, not loaded from checkpoint
            for name, buffer in list(model.named_buffers()):
                if buffer.is_meta:
                    # Get parent module and buffer name
                    parts = name.rsplit(".", 1)
                    if len(parts) == 2:
                        parent = model.get_submodule(parts[0])
                        buffer_name = parts[1]
                    else:
                        parent = model
                        buffer_name = name

                    # Re-initialize the buffer based on expected shape and dtype
                    # For rotary embeddings, this is inv_freq which is computed from config
                    if buffer_name == "inv_freq":
                        # Compute inv_freq from config (same logic as Qwen3RotaryEmbedding.__init__)
                        # NB: transformers 5.x moved rope_theta into the rope_parameters/rope_scaling dict
                        rope_params = (
                            getattr(qwen_config, "rope_parameters", None)
                            or getattr(qwen_config, "rope_scaling", None)
                            or {}
                        )
                        base = rope_params.get("rope_theta") or getattr(qwen_config, "rope_theta", 1000000.0)
                        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
                        parent.register_buffer(buffer_name, inv_freq.to(model_dtype), persistent=False)
                    else:
                        # For other buffers, log warning
                        logger.warning(f"Re-initializing unknown meta buffer: {name}")

        # The int8 projections stay int8-resident, which is the whole point of the build: 8.8 GiB on disk stays
        # 8.8 GiB, against the 15.3 GiB the bf16 release occupies. Scaled fp8 layers keep their float8 weights and
        # `CustomLinear` applies the scales per forward.
        installed = checkpoint.install(
            model,
            model_dtype,
            keep_fp8=keep_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            source_tensors_mapped=source_tensors_mapped,
            load=load,
            logger=logger,
            skip_patterns=_model_declared_skip_patterns(model),
        )
        if installed.int8_marked:
            logger.info(
                packed_storage_line(
                    "Qwen3 encoder",
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=model_dtype,
                    decoded_reason="protected module paths",
                )
            )
        if installed.nvfp4_marked:
            logger.info(
                packed_storage_line(
                    "Qwen3 encoder",
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=model_dtype,
                    decoded_reason="protected module paths",
                )
            )

        # Storage only, as for T5: the fp8 matmul quantizes the activations too, and one encoder pass per prompt gains
        # nothing from it while outliers in the activations cost conditioning accuracy. Raw fp8 weights included.
        kept = 0
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and module.weight.dtype in FP8_WEIGHT_DTYPES:
                module._fp8_full_precision_matmul = True
                kept += 1
        if kept:
            logger.info(f"Qwen3 encoder: kept {kept} Linear weight(s) in float8, dequantized per forward")

        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3Encoder, format=ModelFormat.GGUFQuantized)
class Qwen3EncoderGGUFLoader(_Qwen3BundledTokenizerLoader):
    """Class to load GGUF-quantized Qwen3 Encoder models for Z-Image."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Qwen3Encoder_GGUF_Config):
            raise ValueError("Only Qwen3Encoder_GGUF_Config models are supported here.")

        match submodel_type:
            case SubModelType.TextEncoder:
                return self._load_from_gguf(config)
            case SubModelType.Tokenizer:
                # GGUF checkpoints ship no tokenizer files; use the vendored copy.
                return self._load_bundled_tokenizer()

        raise ValueError(
            f"Only TextEncoder and Tokenizer submodels are supported. Received: {submodel_type.value if submodel_type else 'None'}"
        )

    def _load_bundled_tokenizer(self) -> AnyModel:
        """Load the Qwen3 tokenizer from the vendored, bundled copy.

        Single-file / GGUF checkpoints do not ship tokenizer files. The Qwen3 BPE
        tokenizer is identical across the 0.6B / 4B / 8B variants, so we load the
        self-contained copy vendored in the package — fully offline, no HuggingFace
        download required.
        """
        return load_bundled_qwen3_tokenizer()

    def _load_from_gguf(
        self,
        config: AnyModelConfig,
    ) -> AnyModel:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)

        if not isinstance(config, Qwen3Encoder_GGUF_Config):
            raise TypeError(
                f"Expected Qwen3Encoder_GGUF_Config, got {type(config).__name__}. Model configuration type mismatch."
            )
        model_path = Path(config.path)

        # Determine safe dtype based on target device capabilities
        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        # Load the GGUF state dict - this returns GGMLTensor wrappers (on CPU)
        # We keep them on CPU and let the model cache system handle GPU movement
        # via apply_custom_layers_to_model() and the partial loading cache
        sd = gguf_sd_loader(model_path, compute_dtype=compute_dtype)

        if is_llamacpp_decoder_state_dict(sd):
            logger.info("Detected llama.cpp GGUF format, converting keys to PyTorch format")
            sd = convert_llamacpp_decoder_keys(sd)

        # Determine Qwen model configuration from state dict
        # Count the number of layers by looking at layer keys
        layer_count = 0
        for key in sd.keys():
            if isinstance(key, str) and key.startswith("model.layers."):
                parts = key.split(".")
                if len(parts) > 2:
                    try:
                        layer_idx = int(parts[2])
                        layer_count = max(layer_count, layer_idx + 1)
                    except ValueError:
                        pass

        # Get vocab size from embed_tokens weight shape
        embed_weight = sd.get("model.embed_tokens.weight")
        if embed_weight is None:
            raise ValueError("Could not find model.embed_tokens.weight in state dict")

        # Handle GGMLTensor shape access
        embed_shape = embed_weight.shape if hasattr(embed_weight, "shape") else embed_weight.tensor_shape
        if len(embed_shape) != 2:
            raise ValueError(
                f"Expected 2D embed_tokens weight tensor, got shape {embed_shape}. "
                "The model file may be corrupted or incompatible."
            )
        vocab_size = embed_shape[0]

        # Detect attention configuration from layer weights
        # IMPORTANT: Use layer 1 (not layer 0) because some models like FLUX 2 Klein have a special
        # first layer with different dimensions (input projection layer) while the rest of the
        # transformer layers have a different hidden_size. Using a middle layer ensures we get
        # the representative hidden_size for the bulk of the model.
        # Fall back to layer 0 if layer 1 doesn't exist.
        q_proj_weight = sd.get("model.layers.1.self_attn.q_proj.weight")
        k_proj_weight = sd.get("model.layers.1.self_attn.k_proj.weight")
        gate_proj_weight = sd.get("model.layers.1.mlp.gate_proj.weight")

        # Fall back to layer 0 if layer 1 doesn't exist (single-layer model edge case)
        if q_proj_weight is None:
            q_proj_weight = sd.get("model.layers.0.self_attn.q_proj.weight")
            k_proj_weight = sd.get("model.layers.0.self_attn.k_proj.weight")
            gate_proj_weight = sd.get("model.layers.0.mlp.gate_proj.weight")

        if q_proj_weight is None or k_proj_weight is None or gate_proj_weight is None:
            raise ValueError("Could not find attention/mlp weights in state dict to determine configuration")

        # Handle GGMLTensor shape access
        q_shape = q_proj_weight.shape if hasattr(q_proj_weight, "shape") else q_proj_weight.tensor_shape
        k_shape = k_proj_weight.shape if hasattr(k_proj_weight, "shape") else k_proj_weight.tensor_shape
        gate_shape = gate_proj_weight.shape if hasattr(gate_proj_weight, "shape") else gate_proj_weight.tensor_shape

        # Calculate dimensions from actual weights
        # IMPORTANT: Use hidden_size from k_proj input dimension (not q_proj or embed_tokens).
        # Some models (like FLUX 2 Klein) have unusual architectures where:
        # - embed_tokens has a larger dimension (e.g., 2560)
        # - q_proj may have a larger input dimension for query expansion
        # - k_proj/v_proj have the actual transformer hidden_size (e.g., 1280)
        # Using k_proj ensures we get the correct internal hidden_size.
        head_dim = 128  # Standard head dimension for Qwen3 models
        hidden_size = k_shape[1]  # Use k_proj input dim as the hidden_size
        num_attention_heads = q_shape[0] // head_dim
        num_kv_heads = k_shape[0] // head_dim
        intermediate_size = gate_shape[0]

        logger.info(
            f"Qwen3 GGUF Encoder config detected: layers={layer_count}, hidden={hidden_size}, "
            f"heads={num_attention_heads}, kv_heads={num_kv_heads}, intermediate={intermediate_size}, "
            f"head_dim={head_dim}"
        )

        # Create Qwen3 config
        qwen_config = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=layer_count,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=40960,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            rope_theta=1000000.0,
            use_sliding_window=False,
            attention_bias=False,
            attention_dropout=0.0,
            torch_dtype=compute_dtype,
        )

        # Use Qwen3ForCausalLM with empty weights, then load GGUF tensors
        with accelerate.init_empty_weights():
            model = Qwen3ForCausalLM(qwen_config)

        # Load the GGUF weights with assign=True
        # GGMLTensor wrappers will be dequantized on-the-fly during inference
        load_state_dict_ignoring_extras(model, sd, source="Qwen3 GGUF text encoder", assign=True, allow_missing=True)

        if materialize_quantized_embedding(
            model.model.embed_tokens,
            ram_cache=self._ram_cache,
            model=model,
            state_dict=sd,
        ):
            logger.info("Dequantized embed_tokens weight for embedding lookups")

        # Handle tied weights - llama.cpp GGUF doesn't include lm_head.weight when embeddings are tied
        # So we need to manually tie them after loading
        if qwen_config.tie_word_embeddings:
            # Check if lm_head.weight is still a meta tensor (wasn't in GGUF state dict)
            if model.lm_head.weight.is_meta:
                # Directly assign embed_tokens weight to lm_head (now dequantized)
                model.lm_head.weight = model.model.embed_tokens.weight
                logger.info("Tied lm_head.weight to embed_tokens.weight (GGUF tied embeddings)")
            else:
                # If lm_head.weight was loaded, use standard tie_weights
                model.tie_weights()

        # Re-initialize any remaining meta tensor buffers (like rotary embeddings inv_freq)
        for name, buffer in list(model.named_buffers()):
            if buffer.is_meta:
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent = model.get_submodule(parts[0])
                    buffer_name = parts[1]
                else:
                    parent = model
                    buffer_name = name

                if buffer_name == "inv_freq":
                    # Compute inv_freq from config - keep on CPU, cache system will move to GPU as needed
                    # NB: transformers 5.x moved rope_theta into the rope_parameters/rope_scaling dict
                    rope_params = (
                        getattr(qwen_config, "rope_parameters", None)
                        or getattr(qwen_config, "rope_scaling", None)
                        or {}
                    )
                    base = rope_params.get("rope_theta") or getattr(qwen_config, "rope_theta", 1000000.0)
                    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
                    parent.register_buffer(buffer_name, inv_freq.to(dtype=compute_dtype), persistent=False)
                else:
                    logger.warning(f"Re-initializing unknown meta buffer: {name}")

        # Final check: ensure no meta tensors remain in parameters
        meta_params = [(name, p) for name, p in model.named_parameters() if p.is_meta]
        if meta_params:
            meta_names = [name for name, _ in meta_params]
            raise RuntimeError(
                f"Failed to load all parameters from GGUF. The following remain as meta tensors: {meta_names}. "
                "This may indicate missing keys in the GGUF file or a key mapping issue."
            )

        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.Qwen3Encoder, format=ModelFormat.SDNQQuantized)
class Qwen3EncoderSDNQLoader(_Qwen3BundledTokenizerLoader):
    """Class to load SDNQ-quantized Qwen3 Encoder models for Z-Image.

    SDNQ exports carry packed weights only, so the tokenizer comes from the copy vendored in
    `invokeai.backend.qwen3` -- the same one the single-file and GGUF Qwen3 encoders already use.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, (Qwen3Encoder_SDNQ_Config, Qwen3Encoder_SDNQ_Folder_Config)):
            raise ValueError(
                "Only Qwen3Encoder_SDNQ_Config or Qwen3Encoder_SDNQ_Folder_Config models are supported here."
            )

        match submodel_type:
            case SubModelType.TextEncoder:
                return self._load_from_sdnq(config)
            case SubModelType.Tokenizer:
                return load_bundled_qwen3_tokenizer()

        submodel_str = submodel_type.value if submodel_type else "None"
        raise ValueError(f"Only TextEncoder and Tokenizer submodels are supported. Received: {submodel_str}")

    def _load_from_sdnq(
        self,
        config: AnyModelConfig,
    ) -> AnyModel:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from invokeai.backend.util.logging import InvokeAILogger

        logger = InvokeAILogger.get_logger(self.__class__.__name__)

        if not isinstance(config, (Qwen3Encoder_SDNQ_Config, Qwen3Encoder_SDNQ_Folder_Config)):
            raise TypeError(
                f"Expected Qwen3Encoder_SDNQ_Config or Qwen3Encoder_SDNQ_Folder_Config, got {type(config).__name__}."
            )
        model_path = Path(config.path)

        # A folder encoder ships in one of two layouts: weights at the root, or under `text_encoder/`
        # next to a sibling `tokenizer/`. `sdnq_sd_loader` globs one directory and reads the
        # `quantization_config.json` beside it, so pointing it at the root of a nested install finds
        # no shards ("No safetensors files found") and would fall back to a default `group_size`.
        # Resolve the layout with the same helper identification used, so the loader can open every
        # folder identification accepts. Single-file configs carry a file path and are left alone.
        if isinstance(config, Qwen3Encoder_SDNQ_Folder_Config):
            model_path = Qwen3Encoder_SDNQ_Folder_Config.resolve_text_encoder_dir(model_path)

        # Determine safe dtype based on target device capabilities
        target_device = TorchDevice.choose_torch_device()
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(target_device)

        # Load the SDNQ state dict - this returns SDNQTensor wrappers (on CPU)
        sd = sdnq_sd_loader(model_path, compute_dtype=compute_dtype)

        # Determine Qwen model configuration from state dict
        layer_count = 0
        for key in sd.keys():
            if isinstance(key, str) and key.startswith("model.layers."):
                parts = key.split(".")
                if len(parts) > 2:
                    try:
                        layer_idx = int(parts[2])
                        layer_count = max(layer_count, layer_idx + 1)
                    except ValueError:
                        pass

        # Get hidden size from embed_tokens weight shape
        embed_weight = sd.get(QWEN3_EMBEDDING_WEIGHT)
        if embed_weight is None:
            raise ValueError(f"Could not find {QWEN3_EMBEDDING_WEIGHT} in state dict")

        embed_shape = embed_weight.shape if hasattr(embed_weight, "shape") else embed_weight.tensor_shape
        if len(embed_shape) != 2:
            raise ValueError(f"Expected 2D embed_tokens weight tensor, got shape {embed_shape}.")
        hidden_size = embed_shape[1]
        vocab_size = embed_shape[0]

        # Detect attention configuration from layer 0 weights
        q_proj_weight, k_proj_weight, gate_proj_weight = (sd.get(name) for name in QWEN3_LAYER0_WEIGHTS)

        if q_proj_weight is None or k_proj_weight is None or gate_proj_weight is None:
            raise ValueError("Could not find attention/mlp weights in state dict to determine configuration")

        q_shape = q_proj_weight.shape if hasattr(q_proj_weight, "shape") else q_proj_weight.tensor_shape
        k_shape = k_proj_weight.shape if hasattr(k_proj_weight, "shape") else k_proj_weight.tensor_shape
        gate_shape = gate_proj_weight.shape if hasattr(gate_proj_weight, "shape") else gate_proj_weight.tensor_shape

        head_dim = QWEN3_HEAD_DIM
        num_attention_heads = q_shape[0] // head_dim
        num_kv_heads = k_shape[0] // head_dim
        intermediate_size = gate_shape[0]

        logger.info(
            f"Qwen3 SDNQ Encoder config detected: layers={layer_count}, hidden={hidden_size}, "
            f"heads={num_attention_heads}, kv_heads={num_kv_heads}, intermediate={intermediate_size}, "
            f"head_dim={head_dim}"
        )

        # Create Qwen3 config
        qwen_config = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=layer_count,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=40960,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            rope_theta=1000000.0,
            use_sliding_window=False,
            attention_bias=False,
            attention_dropout=0.0,
            torch_dtype=compute_dtype,
        )

        # Use Qwen3ForCausalLM with empty weights, then load SDNQ tensors
        with accelerate.init_empty_weights():
            model = Qwen3ForCausalLM(qwen_config)

        # Load the SDNQ weights with assign=True. lm_head is tied to embed_tokens (re-shared below),
        # so it is expected to be missing; any other missing key (e.g. from a partial or incompatible
        # export) must fail here. Unexpected keys are exporter noise and are only logged at DEBUG
        # (see `raise_on_incomplete_sdnq_load`).
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        raise_on_incomplete_sdnq_load("SDNQ Qwen3 encoder", missing, unexpected, allowed_missing={"lm_head.weight"})

        if materialize_quantized_embedding(
            model.model.embed_tokens,
            ram_cache=self._ram_cache,
            model=model,
            state_dict=sd,
        ):
            logger.info("Dequantized embed_tokens weight for embedding lookups")

        # Handle tied weights
        if qwen_config.tie_word_embeddings:
            if model.lm_head.weight.is_meta:
                model.lm_head.weight = model.model.embed_tokens.weight
                logger.info("Tied lm_head.weight to embed_tokens.weight")
            else:
                model.tie_weights()

        # Re-initialize any remaining meta tensor buffers
        for name, buffer in list(model.named_buffers()):
            if buffer.is_meta:
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent = model.get_submodule(parts[0])
                    buffer_name = parts[1]
                else:
                    parent = model
                    buffer_name = name

                if buffer_name == "inv_freq":
                    base = qwen_config.rope_theta
                    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
                    parent.register_buffer(buffer_name, inv_freq.to(dtype=compute_dtype), persistent=False)
                else:
                    logger.warning(f"Re-initializing unknown meta buffer: {name}")

        # Final check: ensure no meta tensors remain in parameters
        meta_params = [(name, p) for name, p in model.named_parameters() if p.is_meta]
        if meta_params:
            meta_names = [name for name, _ in meta_params]
            raise RuntimeError(
                f"Failed to load all parameters from SDNQ. The following remain as meta tensors: {meta_names}."
            )

        return model
