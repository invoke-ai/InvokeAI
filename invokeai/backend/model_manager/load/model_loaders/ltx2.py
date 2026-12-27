"""Loader registrations for LTX-2 (Lightricks) audio-video generation models.

Three records make a generation (see ``configs/main.py`` for the split), the transformer either of the first two:

- ``Main`` / ``Checkpoint`` -- the 22B transformer as one official-layout single file: bf16, an
  Invoke-generated scaled-FP8 copy, or Comfy ``int8_tensorwise``(+convrot) / ``nvfp4`` with the layers
  named by a marker or in the header.
  Quantized linears stay packed (``Int8ConvrotLinear`` / ``NVFP4Linear``), decoding per forward unless the global
  ``int8_compute`` / ``nvfp4_compute`` switch is on and the device and layer qualify;
  BF16 2.5 files can encode eligible block Linears as scaled FP8, int8-convrot or NVFP4 at load. Legacy
  FP8 Storage remains a layerwise cast for dense files.
- ``Main`` / ``GGUFQuantized`` -- the same transformer from a community GGUF build. Its Linears stay
  packed as ``GGMLTensor``; the text connectors every build bundles beside it are never read.
- ``Main`` / ``Diffusers`` -- the component folder: video VAE, audio VAE, vocoder, text projection
  and connectors, latent upsamplers, each an official-layout single file mapped onto its diffusers
  class here. A folder that also holds a transformer file serves that too.
- ``Gemma4Encoder`` / ``Gemma4Encoder`` -- the Lightricks-tuned Gemma-4-12B text tower with its
  tokenizer, loaded into ``transformers.Gemma4TextModel`` (bf16 or int8-convrot).
- ``Gemma4Encoder`` / ``GGUFQuantized`` -- the same tower from a GGUF conversion, tokenizer packed in.

Every model class is the installed diffusers' / transformers' own; the pinned configs and key maps
live in ``invokeai.backend.ltx2.component_configs`` and were verified shape-for-shape against the
released 2.5 files.

Generated scaled-FP8 copies are accepted only with Invoke's per-layer format and generated marker. Their
weights stay scaled when the device supports FP8 storage, and scales are folded into compute dtype otherwise.

Cache accounting follows the discipline the loader-seam tests pin: ``get_size_fs`` sizes the file(s)
a submodel is read from so ``_load_and_cache`` reserves the read before it happens, and every path
reserves what a cast will produce *before* widening a tensor. Dense-to-nvfp4 reads instead
reserve the planned result and conversion scratch before reading the first tensor.
"""

import json
import math
from collections.abc import Callable, Iterable, Mapping
from logging import Logger
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional

import accelerate
import torch

from invokeai.backend.ltx2 import checkpoint_layout as layout
from invokeai.backend.ltx2 import component_configs as cc
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.gemma4_encoder import (
    GGUF_TOKENIZER_ASSETS,
    Gemma4Encoder_Gemma4Encoder_LTX2_Config,
    Gemma4Encoder_GGUF_LTX2_Config,
    gguf_gemma4_text_config,
)
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.configs.ltx2_duration_head import LTX2DurationHead_Checkpoint_Config
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_LTX2_Config,
    Main_Diffusers_LTX2_Config,
    Main_GGUF_LTX2_Config,
)
from invokeai.backend.model_manager.load.load_default import (
    ModelLoader,
    _model_declared_skip_patterns,
    dense_skip_patterns,
)
from invokeai.backend.model_manager.load.model_cache.memory_manager import HostMemoryEstimate
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders._single_file_guards import (
    reject_float8_weights,
    reject_formats_declared_in_the_header,
)
from invokeai.backend.model_manager.load.model_util import (
    GEMMA4_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    TokenizerSizing,
    calc_tokenizer_size_by_fs,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_safetensors_header, safetensors_payload_bytes
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.quantization.compute_report import packed_storage_line
from invokeai.backend.quantization.dense_weights import DenseWeightsRecipe, DenseWeightsUnavailable
from invokeai.backend.quantization.fp8_scaled import (
    COMFY_QUANT_SUFFIX,
    FP8_WEIGHT_DTYPES,
    INVOKEAI_GENERATED_FP8_HINT,
    cast_state_dict,
    load_safetensors_checkpoint,
    predict_cast_state_dict_size,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import WrappedGGUFReader, gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.int8_convrot import (
    INT8_TENSORWISE_FORMAT,
    int8_precision_hints,
    reject_unmarked_int8_weights,
)
from invokeai.backend.quantization.nvfp4 import NVFP4_FORMAT
from invokeai.backend.quantization.single_file_checkpoint import KeyConversion, SingleFileCheckpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import state_dict_cast_bytes
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras, reject_incomplete_load

_TRANSFORMER_SUPPORTED_NOTE = (
    "Only unquantized (bf16) LTX-2 transformer files, Invoke-generated scaled FP8 copies, and Comfy "
    "'int8_tensorwise' (int8-convrot) or 'nvfp4' files whose layers are named by a marker or in the header, "
    "are supported."
)
_ENCODER_SUPPORTED_NOTE = (
    "Only unquantized (bf16) and Comfy 'int8_tensorwise' (int8-convrot) LTX-2 Gemma-4 encoder files are supported."
)
_COMPONENT_SUPPORTED_NOTE = "LTX-2 component files (VAEs, vocoder, connectors, upsamplers) must be unquantized."

_ROLE_LABELS = {
    layout.ROLE_VIDEO_VAE: "video VAE",
    layout.ROLE_AUDIO_VAE: "audio VAE",
    layout.ROLE_VOCODER: "vocoder",
    layout.ROLE_TEXT_PROJECTION: "text projection",
    layout.ROLE_VIDEO_CONNECTOR: "video text connector",
    layout.ROLE_AUDIO_CONNECTOR: "audio text connector",
    layout.ROLE_SPATIAL_UPSAMPLER: "spatial latent upsampler",
    layout.ROLE_TEMPORAL_UPSAMPLER: "temporal latent upsampler",
    layout.ROLE_TRANSFORMER: "transformer",
}

# Which component files a submodel is read from; the connectors join three.
_SUBMODEL_ROLES: dict[SubModelType, tuple[str, ...]] = {
    SubModelType.Transformer: (layout.ROLE_TRANSFORMER,),
    SubModelType.VAE: (layout.ROLE_VIDEO_VAE,),
    SubModelType.AudioVAE: (layout.ROLE_AUDIO_VAE,),
    SubModelType.Vocoder: (layout.ROLE_VOCODER,),
    SubModelType.Connectors: (layout.ROLE_TEXT_PROJECTION, layout.ROLE_VIDEO_CONNECTOR, layout.ROLE_AUDIO_CONNECTOR),
    SubModelType.LatentUpsampler: (layout.ROLE_SPATIAL_UPSAMPLER,),
    SubModelType.TemporalLatentUpsampler: (layout.ROLE_TEMPORAL_UPSAMPLER,),
}

_CONNECTOR_KEY_PREFIXES = (
    "video_embeddings_connector.",
    "audio_embeddings_connector.",
    "text_embedding_projection.",
)
_TRANSFORMER_STORAGE_TARGETS = frozenset({"transformer_blocks"})
_GENERATED_FP8_VALIDATION_CHUNK_BYTES = 1 << 20


def _component_path(config: Main_Diffusers_LTX2_Config, role: str) -> Path:
    """The file a component folder holds for ``role``, or an actionable error naming what to install."""
    name = config.components.get(role)
    path = Path(config.path) / name if name is not None else None
    if path is None or not path.is_file():
        what = f"has no {_ROLE_LABELS.get(role, role)} file" if name is None else f"is missing its {name}"
        raise ValueError(
            f"This LTX-2 component folder {what}. Install the LTX-2.5 components (the starter model) or add the "
            "missing file to the folder."
        )
    return path


def _read_dense_component(
    path: Path, what: str, logger: Any, key_filter: Callable[[str], bool] | None = None
) -> dict[str, torch.Tensor]:
    """Read an unquantized component file, refusing a quantized one by name before the tensor read.

    With ``key_filter`` only the matching tensors are read (through the safetensors header), for a
    component that shares its file with another -- the official transformer files bundle the two
    connectors beside 38 GB of transformer weights.
    """
    from safetensors.torch import load_file

    reject_formats_declared_in_the_header(path, what, logger, frozenset(), _COMPONENT_SUPPORTED_NOTE)
    if key_filter is None:
        sd = load_file(path)
    else:
        sd = load_safetensors_checkpoint(
            path, select=lambda names: {key: key for key in names if key_filter(key)}, owned=True
        )
    reject_float8_weights(sd, what, path, _COMPONENT_SUPPORTED_NOTE)
    # An int8 build of a component declares itself nowhere this loader reads (it accepts no
    # quantized components at all); refuse it by name rather than at the strict load.
    reject_unmarked_int8_weights(sd, {}, "LTX-2")
    return sd


def _assign_state_dict(model: torch.nn.Module, sd: dict[str, torch.Tensor], what: str) -> torch.nn.Module:
    """Strict assignment onto a meta-built model; every tensor must land, and nothing may be left over."""
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading {what}: {sorted(unexpected)[:5]}...")
    if missing:
        raise RuntimeError(f"Missing keys loading {what}: {sorted(missing)[:5]}...")
    return model


def _is_bundled_component(key: str) -> bool:
    """Whether ``key`` belongs to a component a release stores beside the transformer (connectors, VAEs)."""
    return layout.strip_transformer_prefix(key).startswith(cc.TRANSFORMER_FOREIGN_PREFIXES)


def _safetensors_payload_size(path: Path, key_filter: Callable[[str], bool]) -> int:
    """Size only the connector tensors in a safetensors file without reading their payloads."""
    header = read_safetensors_header(path)
    return safetensors_payload_bytes(path, {key: entry for key, entry in header.items() if key_filter(key)})


def _diffusers_transformer_key_map(official_keys: Iterable[str]) -> dict[str, str]:
    """Official -> diffusers name for every bare transformer key, quantization side channels included.

    The converter re-inserts renamed keys at the end of the dict, so positions cannot be paired; sentinels can.
    """
    from diffusers.loaders.single_file_utils import convert_ltx2_transformer_to_diffusers

    renamed = convert_ltx2_transformer_to_diffusers({key: key for key in official_keys})
    renamed, _ = cc.finish_transformer_keys(renamed)
    return {old: new for new, old in renamed.items()}


def _bf16_transformer_keys(header: Mapping[str, Any]) -> dict[str, str]:
    """Map diffusers names to raw tensor names only for an unambiguous BF16 block layout."""
    keys = [key for key in header if not _is_bundled_component(key)]
    selected = {layout.strip_transformer_prefix(key): key for key in keys}
    if len(selected) != len(keys):
        return {}

    # The BF16 releases also carry FP32 scale-shift tables.
    key_map = _diffusers_transformer_key_map(selected)
    if key_map.keys() != selected.keys():
        return {}
    normalized = {new: selected[old] for old, new in key_map.items()}
    block_dtypes = {
        header[raw]["dtype"]
        for key, raw in normalized.items()
        if key.startswith("transformer_blocks.") and key.endswith(".weight") and len(header[raw]["shape"]) == 2
    }
    if block_dtypes != {"BF16"}:
        return {}
    return normalized


def _generated_fp8_layers(header: Mapping[str, Any], header_layers: Mapping[str, Any]) -> frozenset[str]:
    """Validate the narrow scaled-FP8 format written by Invoke and return its official module paths."""
    generated: set[str] = set()
    for raw_path, hint in header_layers.items():
        if not isinstance(hint, Mapping):
            continue
        marked = INVOKEAI_GENERATED_FP8_HINT in hint
        if not marked and hint.get("format") != "float8_e4m3fn":
            continue
        if hint.get("format") != "float8_e4m3fn" or hint.get(INVOKEAI_GENERATED_FP8_HINT) is not True:
            raise ValueError(f"LTX-2 transformer has malformed Invoke-generated FP8 metadata for layer '{raw_path}'.")
        path = raw_path
        if layout.TRANSFORMER_PREFIX in path:
            raise ValueError(f"LTX-2 transformer has a repeated or embedded metadata prefix for layer '{path}'.")
        generated.add(path)

    normalized_header: dict[str, tuple[str, Any]] = {}
    for raw_key, entry in header.items():
        if _is_bundled_component(raw_key):
            continue
        key = layout.strip_transformer_prefix(raw_key)
        if layout.TRANSFORMER_PREFIX in key:
            raise ValueError(f"LTX-2 transformer has a repeated or embedded tensor prefix in key '{raw_key}'.")
        if key in normalized_header:
            previous_key = normalized_header[key][0]
            raise ValueError(
                f"LTX-2 transformer has ambiguous normalized tensor key '{key}' from '{previous_key}' and '{raw_key}'."
            )
        normalized_header[key] = (raw_key, entry)

    float8_paths: set[str] = set()
    for key, (raw_key, entry) in normalized_header.items():
        if not isinstance(entry, Mapping) or entry.get("dtype") not in {"F8_E4M3", "F8_E5M2"}:
            continue
        if key.endswith((".weight_scale", ".weight_scale_2", ".scale_weight")):
            continue
        if not key.endswith(".weight") or entry["dtype"] != "F8_E4M3":
            raise ValueError(
                f"LTX-2 transformer carries unsupported float8 tensor '{raw_key}'. {_TRANSFORMER_SUPPORTED_NOTE}"
            )
        layer_path = key[: -len(".weight")]
        if layer_path not in generated:
            raise ValueError(
                f"LTX-2 transformer carries foreign or unmarked float8 weight '{raw_key}'. {_TRANSFORMER_SUPPORTED_NOTE}"
            )
        float8_paths.add(layer_path)

    if generated != float8_paths:
        path = sorted(generated.symmetric_difference(float8_paths))[0]
        raise ValueError(f"LTX-2 transformer has malformed Invoke-generated FP8 weight/metadata for layer '{path}'.")

    for path in generated:
        weight_pair = normalized_header.get(f"{path}.weight")
        scale_pair = normalized_header.get(f"{path}.weight_scale")
        weight = weight_pair[1] if weight_pair is not None else None
        scale = scale_pair[1] if scale_pair is not None else None
        scale_shape = scale.get("shape") if isinstance(scale, Mapping) else None
        if (
            not isinstance(weight, Mapping)
            or weight.get("dtype") != "F8_E4M3"
            or not isinstance(scale, Mapping)
            or scale.get("dtype") != "F32"
            or not isinstance(scale_shape, (tuple, list))
            or math.prod(scale_shape) != 1
        ):
            raise ValueError(f"LTX-2 Invoke-generated FP8 layer '{path}' requires one FP32 scalar weight_scale.")
    return frozenset(generated)


_DENSE_EXTRA_SKIP_PATTERNS = ("to_gate_logits",)


def _transformer_storage_skip_patterns(model: torch.nn.Module) -> tuple[str, ...]:
    """The skip rules shared by dense conversion and saved generated scaled-FP8 copies."""
    return (*_model_declared_skip_patterns(model), *_DENSE_EXTRA_SKIP_PATTERNS)


def _validate_generated_fp8_layer_targets(
    model: torch.nn.Module,
    header: Mapping[str, Any],
    key_map: Mapping[str, str],
    generated: frozenset[str],
) -> None:
    """Require generated weights to match the same block Linear policy used by dense conversion."""
    patterns = _transformer_storage_skip_patterns(model)
    generated_diffusers_paths: set[str] = set()
    for official_path in generated:
        official_key = f"{official_path}.weight"
        diffusers_key = key_map.get(official_key)
        if diffusers_key is None or not diffusers_key.endswith(".weight"):
            raise ValueError(f"LTX-2 Invoke-generated FP8 layer '{official_path}' has no transformer weight mapping.")
        path = diffusers_key[: -len(".weight")]
        if not (set(path.split(".")) & _TRANSFORMER_STORAGE_TARGETS) or any(
            pattern in diffusers_key for pattern in patterns
        ):
            raise ValueError(
                f"LTX-2 Invoke-generated FP8 layer '{official_path}' is outside eligible transformer blocks."
            )
        try:
            module = model.get_submodule(path)
        except AttributeError as exc:
            raise ValueError(f"LTX-2 Invoke-generated FP8 layer '{official_path}' is not a model module.") from exc
        header_weight = header.get(official_key) or header.get(f"model.diffusion_model.{official_key}")
        shape = header_weight.get("shape") if isinstance(header_weight, Mapping) else None
        if (
            not isinstance(module, torch.nn.Linear)
            or module.weight.ndim != 2
            or not isinstance(shape, (tuple, list))
            or tuple(module.weight.shape) != tuple(shape)
        ):
            raise ValueError(f"LTX-2 Invoke-generated FP8 layer '{official_path}' is not a matching 2-D Linear weight.")
        generated_diffusers_paths.add(path)

    for diffusers_key in key_map.values():
        parent, separator, leaf = diffusers_key.rpartition(".")
        if (
            separator
            and parent in generated_diffusers_paths
            and leaf != "weight_scale"
            and ("scale" in leaf.casefold() or leaf == "comfy_quant")
        ):
            raise ValueError(
                f"LTX-2 Invoke-generated FP8 layer '{parent}' has unsupported or conflicting sidecar '{diffusers_key}'."
            )


def _validate_generated_fp8_payloads(
    state_dict: Mapping[str, torch.Tensor],
    generated: frozenset[str],
    dtype: torch.dtype,
) -> None:
    """Check generated E4M3FN codes and their scaled compute values using bounded byte chunks."""
    for official_path in generated:
        weight_key = f"{official_path}.weight"
        scale_key = f"{official_path}.weight_scale"
        weight = state_dict.get(weight_key)
        scale = state_dict.get(scale_key)
        if (
            weight is None
            or weight.dtype is not torch.float8_e4m3fn
            or weight.ndim != 2
            or not weight.is_contiguous()
            or scale is None
            or scale.dtype is not torch.float32
            or scale.numel() != 1
            or not torch.isfinite(scale).all()
            or scale.item() <= 0
        ):
            raise ValueError(
                f"LTX-2 Invoke-generated FP8 layer '{official_path}' requires contiguous 2-D E4M3FN weights "
                "and a positive finite FP32 scalar weight_scale."
            )

        codes = weight.view(torch.uint8).reshape(-1)
        max_abs_code = 0
        for start in range(0, codes.numel(), _GENERATED_FP8_VALIDATION_CHUNK_BYTES):
            chunk_max = int(
                codes[start : start + _GENERATED_FP8_VALIDATION_CHUNK_BYTES].bitwise_and(0x7F).amax().item()
            )
            if chunk_max == 0x7F:
                raise ValueError(f"LTX-2 Invoke-generated FP8 layer '{official_path}' contains an E4M3FN NaN code.")
            max_abs_code = max(max_abs_code, chunk_max)

        peak_code = torch.tensor([max_abs_code], dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
        decoded_fp32 = peak_code * scale.detach().to(device="cpu", dtype=torch.float32).reshape(())
        decoded_compute = decoded_fp32.to(dtype)
        if not bool(torch.isfinite(decoded_fp32)) or not bool(torch.isfinite(decoded_compute)):
            raise ValueError(
                f"LTX-2 Invoke-generated FP8 layer '{official_path}' decodes to non-finite values in {dtype}."
            )


def _reject_foreign_fp8_weights(sd: Mapping[str, Any], generated: frozenset[str], what: str, path: Path) -> None:
    foreign = {
        key: value
        for key, value in sd.items()
        if getattr(value, "dtype", None) in FP8_WEIGHT_DTYPES and key.removesuffix(".weight") not in generated
    }
    if foreign:
        reject_float8_weights(foreign, what, path, _TRANSFORMER_SUPPORTED_NOTE)


def _diffusers_transformer_conversion(
    key_map: Mapping[str, str], refuse: Callable[[dict[str, Any]], None]
) -> KeyConversion:
    """The official -> diffusers rename for `SingleFileCheckpoint.recover`, with `refuse` run on the official names.

    The converter renames ``.weight`` by substring and carries a sibling ``.weight_scale`` along, but not
    ``.comfy_quant``: a marker, a header entry and an nvfp4 payload follow their weight's rename instead.
    """

    def module_path(official_path: str) -> str:
        return key_map.get(f"{official_path}.weight", f"{official_path}.weight")[: -len(".weight")]

    def state_dict(sd: dict[str, Any]) -> dict[str, Any]:
        refuse(sd)
        return {
            f"{module_path(key[: -len(COMFY_QUANT_SUFFIX)])}{COMFY_QUANT_SUFFIX}"
            if key.endswith(COMFY_QUANT_SUFFIX)
            else key_map[key]: value
            for key, value in sd.items()
        }

    return KeyConversion(
        state_dict=state_dict,
        layers=lambda entries: {module_path(name): entry for name, entry in entries.items()},
        payloads=lambda popped: {module_path(name): payload for name, payload in popped.items()},
    )


def _build_transformer(sd: Mapping[str, Any]) -> torch.nn.Module:
    """The diffusers transformer on the meta device, shaped for the file ``sd`` was read from.

    The keyframe absolute position embedding is a 2.5.1 addition that the nvfp4 release omits; its presence
    is a fact about the file, not the generation.
    """
    from diffusers import LTX2VideoTransformer3DModel

    config = {**cc.LTX2_5_TRANSFORMER_CONFIG, "use_keyframes_abs_pos_embedding": "keyframes_abs_pos_embedding" in sd}
    with accelerate.init_empty_weights():
        return LTX2VideoTransformer3DModel(**config)


def _require_transformer_submodel(submodel_type: Optional[SubModelType]) -> None:
    if submodel_type is not SubModelType.Transformer:
        raise ValueError(
            "LTX-2 single-file checkpoints serve only the transformer. The VAEs, vocoder and connectors "
            "come from an installed LTX-2 component folder and the text encoder from the Gemma-4 encoder "
            f"record. Received: {submodel_type.value if submodel_type else 'None'}"
        )


def _transformer_dense_recipe(config: AnyModelConfig, source_path: Path | None) -> DenseWeightsRecipe:
    """The BF16 transformer's dense conversion; the record's path must be `source_path`.

    Which records may convert at all is the config's `narrow_weight_storage_options`; this binds the recipe to the
    file. With a `source_path` the recipe is bound to that file's header: only an unambiguous BF16 block layout converts
    (`DenseWeightsUnavailable` otherwise, and the load then reads the file as published), and written copies keep
    the source's own tensor names. Without one it describes only what a written copy must be identified as.
    """
    if not isinstance(config, (Main_Checkpoint_LTX2_Config, Main_Diffusers_LTX2_Config)):
        raise ValueError("Dense conversion needs an LTX-2 transformer record.")
    if isinstance(config, Main_Checkpoint_LTX2_Config):
        if (
            source_path is not None
            and Path(config.path).is_absolute()
            and Path(config.path).resolve() != source_path.resolve()
        ):
            raise ValueError("The LTX-2 checkpoint path does not match the resolved transformer source file.")
    else:
        transformer_file = config.components.get(layout.ROLE_TRANSFORMER)
        if not transformer_file or (
            source_path is not None
            and Path(config.path).is_absolute()
            and (Path(config.path) / transformer_file).resolve() != source_path.resolve()
        ):
            raise ValueError("The resolved LTX-2 transformer path does not match the configured component file.")

    source_header = read_safetensors_header(source_path) if source_path is not None else {}
    selected = _bf16_transformer_keys(source_header) if source_path is not None else {}
    if source_path is not None and not selected:
        raise DenseWeightsUnavailable("The source is not an unambiguous BF16 LTX-2.5 transformer checkpoint.")
    return DenseWeightsRecipe(
        build_model=lambda: _build_transformer(selected),
        targets=_TRANSFORMER_STORAGE_TARGETS,
        select=lambda names: selected if source_path is not None and names.keys() == source_header.keys() else {},
        convert=lambda: None,
        output_config_type=Main_Checkpoint_LTX2_Config,
        extra_skip_patterns=_DENSE_EXTRA_SKIP_PATTERNS,
        output_keys_are_source=True,
        output_key_map=selected or None,
    )


class _LTX2ComponentLoading:
    """The per-component loaders, shared by the folder loader and (for the transformer) the
    single-file loader. Mixed into ``ModelLoader`` subclasses, so ``self._ram_cache`` / ``_logger`` exist."""

    _ram_cache: Any
    _logger: Any

    def _reserve_for_cast(self, sd: dict[str, torch.Tensor], dtype: torch.dtype) -> None:
        """Reserve the cast output and its temporary copies before any tensor widens."""
        reserved_bytes = predict_cast_state_dict_size(sd, dtype, keep_fp8=False)
        _, host_bytes_needed = state_dict_cast_bytes(sd, dtype, in_place=False)
        self._ram_cache.memory_manager.admit_construction(reserved_bytes, host_bytes_needed=host_bytes_needed)

    def _build_dense(
        self, factory: Callable[[], torch.nn.Module], sd: dict[str, torch.Tensor], what: str, dtype: torch.dtype
    ) -> AnyModel:
        self._reserve_for_cast(sd, dtype)
        cast_state_dict(sd, dtype, keep_fp8=False)
        with accelerate.init_empty_weights():
            model = factory()
        return _assign_state_dict(model, sd, what)

    def _load_video_vae(self, path: Path, dtype: torch.dtype) -> AnyModel:
        from diffusers import AutoencoderKLLTX2Video

        sd = cc.convert_video_vae_keys(_read_dense_component(path, "LTX-2 video VAE", self._logger))
        return self._build_dense(
            lambda: AutoencoderKLLTX2Video(**cc.LTX2_5_VIDEO_VAE_CONFIG), sd, "LTX-2 video VAE", dtype
        )

    def _load_audio_vae(self, path: Path) -> AnyModel:
        from diffusers import AutoencoderKLLTX2Audio

        # Kept fp32 like the H3 audio VAE: it is small (~0.1 GB) and half-precision artifacts in
        # decoded audio are audible.
        sd = cc.convert_audio_vae_keys(_read_dense_component(path, "LTX-2 audio VAE", self._logger))
        return self._build_dense(
            lambda: AutoencoderKLLTX2Audio(**cc.LTX2_5_AUDIO_VAE_CONFIG), sd, "LTX-2 audio VAE", torch.float32
        )

    def _load_vocoder(self, path: Path) -> AnyModel:
        from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

        # fp32 for the same reason as the audio VAE. The anti-aliasing resampler filter is a
        # non-persistent buffer the constructor computes; buffers are real even under the meta
        # context, so the strict load below never looks for it.
        sd = cc.convert_vocoder_keys(_read_dense_component(path, "LTX-2 vocoder", self._logger))
        return self._build_dense(
            lambda: LTX2VocoderWithBWE(**cc.LTX2_5_VOCODER_CONFIG), sd, "LTX-2 vocoder", torch.float32
        )

    def _load_connectors(self, config: Main_Diffusers_LTX2_Config) -> AnyModel:
        from diffusers import LTX2TextConnectors

        dtype = self._decision(config, SubModelType.Connectors).dtype
        sd: dict[str, torch.Tensor] = {}
        read_paths: set[Path] = set()
        for role in _SUBMODEL_ROLES[SubModelType.Connectors]:
            path = _component_path(config, role)
            if path in read_paths:
                continue
            read_paths.add(path)
            raw = _read_dense_component(
                path,
                f"LTX-2 {_ROLE_LABELS[role]}",
                self._logger,
                key_filter=lambda key: layout.strip_transformer_prefix(key).startswith(_CONNECTOR_KEY_PREFIXES),
            )
            sd.update(cc.convert_connector_keys(raw))
        return self._build_dense(
            lambda: LTX2TextConnectors(**cc.LTX2_5_CONNECTORS_CONFIG), sd, "LTX-2 text connectors", dtype
        )

    def _load_upsampler(self, path: Path, temporal: bool, dtype: torch.dtype) -> AnyModel:
        from diffusers import LTX2LatentUpsamplerModel

        what = "LTX-2 temporal latent upsampler" if temporal else "LTX-2 spatial latent upsampler"
        params = cc.LTX2_5_TEMPORAL_UPSAMPLER_CONFIG if temporal else cc.LTX2_5_SPATIAL_UPSAMPLER_CONFIG
        sd = _read_dense_component(path, what, self._logger)
        return self._build_dense(lambda: LTX2LatentUpsamplerModel(**params), sd, what, dtype)

    def _load_transformer_from_file(self, path: Path, config: AnyModelConfig) -> AnyModel:
        """The transformer from one official-layout file: BF16, generated scaled FP8, int8-convrot or NVFP4.

        Dense storage conversion uses only the uniquely mapped BF16 transformer. Other files load as published.
        """
        from safetensors.torch import load_file

        assert isinstance(self, ModelLoader)
        decision = self._decision(config, SubModelType.Transformer)
        what = "LTX-2 transformer"

        layers = reject_formats_declared_in_the_header(
            path,
            what,
            self._logger,
            {INT8_TENSORWISE_FORMAT, NVFP4_FORMAT, "float8_e4m3fn"},
            _TRANSFORMER_SUPPORTED_NOTE,
        )
        header: Mapping[str, Any] = {}
        has_fp8_declaration = any(
            isinstance(hint, Mapping) and (INVOKEAI_GENERATED_FP8_HINT in hint or hint.get("format") == "float8_e4m3fn")
            for hint in layers.values()
        )
        header_layers = strip_layer_path_prefix(layers)
        if has_fp8_declaration and len(header_layers) != len(layers):
            raise ValueError("LTX-2 transformer has ambiguous normalized quantization metadata paths.")
        generated_fp8 = frozenset()
        if has_fp8_declaration:
            header = read_safetensors_header(path)
            generated_fp8 = _generated_fp8_layers(header, header_layers)
        dense_read = None
        header_key_map: dict[str, str] = {}
        model = None
        dense_storage = (
            "nvfp4"
            if decision.nvfp4_storage
            else "fp8_invokeai"
            if decision.scaled_fp8_storage
            else "int8"
            if decision.int8_storage
            else None
        )
        if dense_storage is not None:
            from invokeai.backend.quantization.dense_weights import read_dense_weights

            try:
                recipe = self.dense_weights_recipe(config, path, self._logger)
            except DenseWeightsUnavailable:
                recipe = None
            if recipe is not None:
                model = recipe.build_model()
                dense_read = read_dense_weights(
                    path,
                    model,
                    decision.dtype,
                    storage=dense_storage,
                    device=decision.device,
                    targets=recipe.targets,
                    skip_patterns=dense_skip_patterns(model, recipe),
                    reserve=self._ram_cache.memory_manager.admit_construction,
                    select=recipe.select,
                    convert=recipe.convert(),
                )

        if dense_read is None:
            if decision.nvfp4_storage or decision.int8_storage or decision.scaled_fp8_storage:
                self._logger.info(
                    f"{what}: no eligible BF16 dense conversion was found for {path.name}, loading as published."
                )
                self._admit_cold_load(config, Path(config.path), SubModelType.Transformer)
            if generated_fp8:
                official_keys = [
                    layout.strip_transformer_prefix(key) for key in header if not _is_bundled_component(key)
                ]
                header_key_map = _diffusers_transformer_key_map(official_keys)
                if (
                    len(header_key_map) != len(official_keys)
                    or set(header_key_map) != set(official_keys)
                    or len(set(header_key_map.values())) != len(header_key_map)
                ):
                    raise ValueError("LTX-2 Invoke-generated FP8 file has ambiguous official-to-Diffusers mappings.")
                model = _build_transformer(dict.fromkeys(header_key_map.values()))
                _validate_generated_fp8_layer_targets(model, header, header_key_map, generated_fp8)
                self._ram_cache.memory_manager.admit_construction(
                    0, host_bytes_needed=_GENERATED_FP8_VALIDATION_CHUNK_BYTES
                )
            sd = load_file(path)
            # Bare names from here on (the prefix is optional in the official layout, and the header
            # names quantized layers without it). Components a bundled release stores beside the
            # transformer are not this model's: dropped by their official prefixes, before any accounting.
            foreign: list[str] = []
            for key in list(sd):
                bare = layout.strip_transformer_prefix(key)
                if _is_bundled_component(key):
                    foreign.append(key)
                    del sd[key]
                elif bare != key:
                    sd[bare] = sd.pop(key)
            if foreign:
                self._logger.info(
                    f"{what}: ignoring {len(foreign)} tensor(s) of bundled components (e.g. {foreign[0]})."
                )
            if generated_fp8:
                _validate_generated_fp8_payloads(sd, generated_fp8, decision.dtype)

            conversion = _diffusers_transformer_conversion(
                # Record every key before the nvfp4 payloads leave the dict.
                header_key_map or _diffusers_transformer_key_map(sd),
                # After nvfp4 payload removal, admit only the explicitly marked generated FP8 weights.
                refuse=lambda remaining: _reject_foreign_fp8_weights(remaining, generated_fp8, what, path),
            )
        else:
            sd = dense_read.state_dict
            conversion = None

        # Comfy's nvfp4 builds name their layers in the header.
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="LTX-2",
            header_layers=header_layers,
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=True,
            scaled_fp8=bool(generated_fp8 or (dense_read is not None and dense_read.generated_fp8)),
            drop_stray_fp8_sidecars=True,
            convert=conversion,
        )
        if dense_read is not None:
            checkpoint.nvfp4_payloads = dense_read.nvfp4_payloads
        if model is None:
            model = _build_transformer(sd)

        def load(state_dict: dict[str, Any]) -> None:
            load_state_dict_ignoring_extras(
                model, state_dict, source=f"{what} single file", assign=True, allow_missing=True
            )
            reject_incomplete_load(model, what=f"{what} single file")

        # Counted before the install: it empties the checkpoint's side channels in place, and with them this dict.
        converted_nvfp4 = len(dense_read.nvfp4_payloads) if dense_read is not None else 0
        installed = checkpoint.install(
            model,
            decision.dtype,
            keep_fp8=decision.keep_checkpoint_fp8,
            reserve=self._ram_cache.memory_manager.admit_construction,
            load=load,
            logger=self._logger,
            skip_patterns=_model_declared_skip_patterns(model),
            source_tensors_mapped=dense_read is None,
            generated_fp8=dense_read.generated_fp8 if dense_read is not None else frozenset(),
        )
        if installed.int8_marked:
            from_dense = dense_read is not None and dense_storage == "int8"
            self._logger.info(
                packed_storage_line(
                    what,
                    "int8",
                    kept=len(installed.int8_layers),
                    marked=installed.int8_marked,
                    dtype=decision.dtype,
                    details=("int8_tensorwise",) if from_dense else ("int8_tensorwise checkpoint",),
                    converted=installed.int8_marked if from_dense else 0,
                    decoded_reason="protected module paths",
                )
            )
        if installed.nvfp4_marked:
            self._logger.info(
                packed_storage_line(
                    what,
                    "nvfp4",
                    kept=installed.nvfp4_packed,
                    marked=installed.nvfp4_marked,
                    dtype=decision.dtype,
                    converted=converted_nvfp4,
                    decoded_reason="protected module paths",
                )
            )

        if installed.nvfp4_packed:
            from invokeai.backend.ltx2.nvfp4_attention import install_nvfp4_attention_processors

            install_nvfp4_attention_processors(model)

        if not installed.int8_layers and not installed.nvfp4_marked:
            model = self._apply_fp8_layerwise_casting(model, config, SubModelType.Transformer)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.LTX2, type=ModelType.Main, format=ModelFormat.Diffusers)
class LTX2FolderModel(_LTX2ComponentLoading, ModelLoader):
    """Loader for an LTX-2 component folder (and its transformer, when the folder has one)."""

    _safetensors_readers = {SubModelType.Transformer: "mmap"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})
    _bfloat16_safe = True
    _nvfp4_storage_supported = True

    @classmethod
    def dense_weights_recipe(
        cls, config: AnyModelConfig, source_path: Path | None, logger: Logger
    ) -> DenseWeightsRecipe:
        return _transformer_dense_recipe(config, source_path)

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if submodel_type in (SubModelType.AudioVAE, SubModelType.Vocoder):
            return torch.float32
        return super()._select_model_dtype(config, submodel_type, device)

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        """The file(s) the submodel is read from -- there is no ``<submodel>/`` subfolder to size."""
        if not isinstance(config, Main_Diffusers_LTX2_Config) or submodel_type not in _SUBMODEL_ROLES:
            return 0
        files = {config.components.get(role) for role in _SUBMODEL_ROLES[submodel_type]} - {None}
        total = 0
        for name in files:
            path = model_path / name
            if not path.is_file():
                continue
            if submodel_type is SubModelType.Connectors:
                total += _safetensors_payload_size(
                    path, lambda key: layout.strip_transformer_prefix(key).startswith(_CONNECTOR_KEY_PREFIXES)
                )
            else:
                total += path.stat().st_size
        return total

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Diffusers_LTX2_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for an LTX-2 folder loader.")
        if submodel_type is None:
            raise Exception("A submodel type must be provided when loading LTX-2 folders.")

        match submodel_type:
            case SubModelType.Transformer:
                if layout.ROLE_TRANSFORMER not in config.components:
                    raise ValueError(
                        "This LTX-2 folder holds only the shared components - it is a components-only install. "
                        "In the LTX-2 Model Loader, select a single-file LTX-2 transformer (safetensors or GGUF) "
                        "to use with it."
                    )
                return self._load_transformer_from_file(_component_path(config, layout.ROLE_TRANSFORMER), config)
            case SubModelType.VAE:
                return self._load_video_vae(
                    _component_path(config, layout.ROLE_VIDEO_VAE), self._decision(config, submodel_type).dtype
                )
            case SubModelType.AudioVAE:
                return self._load_audio_vae(_component_path(config, layout.ROLE_AUDIO_VAE))
            case SubModelType.Vocoder:
                return self._load_vocoder(_component_path(config, layout.ROLE_VOCODER))
            case SubModelType.Connectors:
                return self._load_connectors(config)
            case SubModelType.LatentUpsampler:
                return self._load_upsampler(
                    _component_path(config, layout.ROLE_SPATIAL_UPSAMPLER),
                    temporal=False,
                    dtype=self._decision(config, submodel_type).dtype,
                )
            case SubModelType.TemporalLatentUpsampler:
                return self._load_upsampler(
                    _component_path(config, layout.ROLE_TEMPORAL_UPSAMPLER),
                    temporal=True,
                    dtype=self._decision(config, submodel_type).dtype,
                )
            case SubModelType.TextEncoder | SubModelType.Tokenizer:
                raise ValueError(
                    "LTX-2 component folders carry no text encoder. The Gemma-4 encoder is its own model record; "
                    "select it in the LTX-2 Model Loader's text encoder field."
                )
            case _:
                raise ValueError(f"Unsupported submodel type {submodel_type} for LTX-2 folders.")


@ModelLoaderRegistry.register(base=BaseModelType.LTX2, type=ModelType.Main, format=ModelFormat.Checkpoint)
class LTX2CheckpointModel(_LTX2ComponentLoading, ModelLoader):
    """Loader for LTX-2 single-file transformers (bf16, generated scaled FP8, int8-convrot or nvfp4)."""

    _safetensors_readers = {SubModelType.Transformer: "mmap"}
    _fp8_checkpoint_submodels = frozenset({SubModelType.Transformer})
    _bfloat16_safe = True
    _nvfp4_storage_supported = True

    @classmethod
    def dense_weights_recipe(
        cls, config: AnyModelConfig, source_path: Path | None, logger: Logger
    ) -> DenseWeightsRecipe:
        return _transformer_dense_recipe(config, source_path)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_Checkpoint_LTX2_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for an LTX-2 checkpoint loader.")
        _require_transformer_submodel(submodel_type)
        return self._load_from_singlefile(config)

    def _load_from_singlefile(self, config: Main_Checkpoint_LTX2_Config) -> AnyModel:
        return self._load_transformer_from_file(Path(config.path), config)


@ModelLoaderRegistry.register(base=BaseModelType.LTX2, type=ModelType.Main, format=ModelFormat.GGUFQuantized)
class LTX2GGUFModel(ModelLoader):
    """Loader for LTX-2 single-file transformers in GGUF (the community Q2_K to Q8_0 builds).

    The Linear weights stay packed as ``GGMLTensor`` and dequantize per forward through the model cache's
    autocast layers; what the model reads outside a matmul, and what is not quantized at all, is unpacked
    here (see `unpack_ggml_at_load`). The text connectors every build bundles beside the transformer are
    skipped before their data is read: as for the official files, the component folder supplies them.

    No `fp8_storage` declaration: FP8 Storage is refused for every quantized format by rule.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Main_GGUF_LTX2_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for an LTX-2 GGUF loader.")
        _require_transformer_submodel(submodel_type)

        what = "LTX-2 transformer GGUF"
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
        foreign: list[str] = []

        def keep(key: str) -> bool:
            if _is_bundled_component(key):
                foreign.append(key)
                return False
            return True

        read = gguf_sd_loader(Path(config.path), compute_dtype, keep=keep)
        if foreign:
            self._logger.info(f"{what}: ignoring {len(foreign)} tensor(s) of bundled components (e.g. {foreign[0]}).")
        bare = {layout.strip_transformer_prefix(key): value for key, value in read.items()}
        read.clear()
        key_map = _diffusers_transformer_key_map(bare)
        sd = {key_map[key]: value for key, value in bare.items()}
        bare.clear()

        model = _build_transformer(sd)
        unpacked = unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )
        load_state_dict_ignoring_extras(model, sd, source=what, assign=True, allow_missing=True)
        reject_incomplete_load(model, what=what)
        sd.clear()

        self._logger.info(
            f"{what}: {unpacked} unquantized or non-Linear tensor(s) unpacked at load, the remaining Linear "
            "weights kept packed"
        )
        return model


# The text tower's tensors. The unified layout nests them under ``model.language_model`` beside vision/audio
# embedders and the tied head; Lightricks' with-proj release, and the GGUF conversions of it, add the text
# projection (the connectors', which the component folder supplies), vision/audio stubs and packed tokenizer and
# config files. Only what is named here is read; anything else a file carries is not the tower's. A bare
# `Gemma4TextModel` save names the same tensors without a root.
_GEMMA4_TOWER_PREFIXES = tuple(
    f"{root}{part}"
    for root in ("model.language_model.", "model.", "")
    for part in ("embed_tokens.", "layers.", "norm.")
)


def _is_gemma4_tower_key(key: str) -> bool:
    return key.startswith(_GEMMA4_TOWER_PREFIXES)


def _normalize_gemma4_tower_keys(sd: dict[str, Any]) -> None:
    """In place: drop what is not the tower and strip the prefix ``Gemma4TextModel`` names its tensors without."""
    for key in list(sd):
        if not _is_gemma4_tower_key(key):
            del sd[key]
            continue
        bare = key
        for prefix in ("model.language_model.", "model."):
            if bare.startswith(prefix):
                bare = bare[len(prefix) :]
                break
        if bare != key:
            sd[bare] = sd.pop(key)


def _gemma4_text_config(config: Mapping[str, Any]) -> Any:
    """``Gemma4TextConfig`` from a config.json: the unified model's ``text_config``, or the text config itself."""
    from transformers import Gemma4TextConfig

    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    return Gemma4TextConfig(
        **{k: v for k, v in text_config.items() if k not in ("architectures", "model_type", "transformers_version")}
    )


def _assign_gemma4_tower(model: torch.nn.Module, sd: dict[str, Any], what: str) -> None:
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading {what}: {sorted(unexpected)[:5]}...")
    # The rotary inverse-frequency buffers are computed by the constructor, not stored.
    stray = [k for k in missing if not k.startswith("rotary_emb.")]
    if stray:
        raise RuntimeError(f"Missing keys loading {what}: {sorted(stray)[:5]}...")


@ModelLoaderRegistry.register(base=BaseModelType.LTX2, type=ModelType.Gemma4Encoder, format=ModelFormat.Gemma4Encoder)
class LTX2Gemma4EncoderModel(ModelLoader):
    """Loader for the LTX-2.5 Gemma-4-12B text tower (bf16 or Comfy int8-convrot) and its tokenizer.

    Only the text tower is built (``Gemma4TextModel``, verified key-for-key against the release): the
    unified model's vision/audio embedders are never used, and the LM head is tied and never run.
    Quantized files keep their int8 weights + per-channel scales resident (``Int8ConvrotLinear``).
    """

    _safetensors_readers = {SubModelType.TextEncoder: "mmap"}

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        """Size the one weight file (the tokenizer is a few MB); the folder may nest it one level down."""
        if not isinstance(config, Gemma4Encoder_Gemma4Encoder_LTX2_Config):
            return 0
        if submodel_type is SubModelType.Tokenizer:
            return super().get_size_fs(config, model_path, submodel_type)
        root = model_path / config.subfolder if config.subfolder else model_path
        if submodel_type is SubModelType.TextEncoder:
            weight = root / config.weight_file
            return weight.stat().st_size if weight.is_file() else 0
        return calc_tokenizer_size_by_fs(root)

    def _tokenizer_sizing(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType]
    ) -> TokenizerSizing | None:
        if isinstance(config, Gemma4Encoder_Gemma4Encoder_LTX2_Config) and submodel_type is SubModelType.Tokenizer:
            root = model_path / config.subfolder if config.subfolder else model_path
            return TokenizerSizing(root, GEMMA4_TOKENIZER_RUNTIME_OVERHEAD_BYTES)
        return super()._tokenizer_sizing(config, model_path, submodel_type)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Gemma4Encoder_Gemma4Encoder_LTX2_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for an LTX-2 Gemma-4 loader.")
        root = Path(config.path) / config.subfolder if config.subfolder else Path(config.path)
        match submodel_type:
            case SubModelType.Tokenizer:
                from transformers import AutoTokenizer

                # ``fix_mistral_regex=False``: transformers' Mistral-regex heuristic short-circuits on
                # the sibling ``config.json``'s ``transformers_version``, which the release does not
                # carry, so it advises the fix for this folder whatever the model is. Taking the advice
                # prepends the Tekken split regex to Gemma's pre-tokenizer and shatters words
                # ("inconsistent" becomes "in" + "consistent"), which would mis-tokenize every prompt.
                # Passing it explicitly keeps the released pre-tokenizer -- what the reference
                # pipelines encode with -- and states the decision instead of repeating the advice.
                return AutoTokenizer.from_pretrained(root, local_files_only=True, fix_mistral_regex=False)
            case SubModelType.TextEncoder:
                return self._load_text_encoder(root / config.weight_file, root / "config.json")
            case _:
                raise ValueError(
                    "The LTX-2 Gemma-4 encoder serves the text encoder and its tokenizer. "
                    f"Received: {submodel_type.value if submodel_type else 'None'}"
                )

    def _load_text_encoder(self, weight_path: Path, config_path: Path) -> AnyModel:
        from safetensors.torch import load_file
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

        what = "LTX-2 Gemma-4 encoder"
        model_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())

        layers = reject_formats_declared_in_the_header(
            weight_path, what, self._logger, {INT8_TENSORWISE_FORMAT}, _ENCODER_SUPPORTED_NOTE
        )
        sd = load_file(weight_path)
        reject_float8_weights(sd, what, weight_path, _ENCODER_SUPPORTED_NOTE)

        _normalize_gemma4_tower_keys(sd)
        hints = int8_precision_hints(layers)
        _normalize_gemma4_tower_keys(hints)
        checkpoint = SingleFileCheckpoint.recover(
            sd,
            what="LTX-2 Gemma-4",
            header_layers=hints,
            int8_in_header=False,
            int8=True,
            accept_int4=False,
            nvfp4=False,
            scaled_fp8=False,
        )

        te_config = _gemma4_text_config(json.loads(config_path.read_text(encoding="utf-8")))
        with accelerate.init_empty_weights():
            model = Gemma4TextModel(te_config)
        checkpoint.install(
            model,
            model_dtype,
            keep_fp8=False,
            reserve=self._ram_cache.memory_manager.admit_construction,
            load=lambda state_dict: _assign_gemma4_tower(model, state_dict, what),
            logger=self._logger,
            skip_patterns=(),
            source_tensors_mapped=True,
        )
        return model


def _gguf_asset_bytes(value: torch.Tensor, name: str) -> bytes:
    """A file a GGUF conversion packed in one byte per element: as ``I8``, or widened to ``I16`` (elix3r)."""
    data = value.quantized_data if isinstance(value, GGMLTensor) else value
    if data.dtype == torch.int8:
        return data.view(torch.uint8).numpy().tobytes()
    if data.dtype.is_floating_point or (data.numel() and (int(data.min()) < 0 or int(data.max()) > 255)):
        raise ValueError(f"The GGUF's {name!r} is not a byte array.")
    return data.to(torch.uint8).numpy().tobytes()


def _packed_gemma4_tokenizer_sizes(path: Path) -> tuple[int, int]:
    """Stored tensor bytes and extracted file bytes (one byte per element)."""
    with WrappedGGUFReader(path) as reader:
        assets = [tensor for tensor in reader.tensors if tensor.name in GGUF_TOKENIZER_ASSETS]
        return sum(int(tensor.n_bytes) for tensor in assets), sum(int(tensor.n_elements) for tensor in assets)


@ModelLoaderRegistry.register(base=BaseModelType.LTX2, type=ModelType.Gemma4Encoder, format=ModelFormat.GGUFQuantized)
class LTX2Gemma4EncoderGGUFModel(ModelLoader):
    """Loader for the LTX-2.5 Gemma-4-12B text tower from a GGUF conversion, and the tokenizer packed into it.

    The tower keeps its Linear weights packed as ``GGMLTensor``. Everything read outside a matmul is unpacked
    here (see `unpack_ggml_at_load`), and it has to be: ``Gemma4RMSNorm`` reads ``weight.float()``, the layer
    scalars multiply activations directly and the embedding is indexed. The tokenizer is rebuilt from the
    packed files with the same call the folder loader makes, and the model config from the metadata.
    """

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        """The bytes a submodel reads from the file: the tower's tensors, or only the tokenizer's few MB."""
        if not isinstance(config, Gemma4Encoder_GGUF_LTX2_Config):
            return 0
        if submodel_type is SubModelType.Tokenizer:
            return _packed_gemma4_tokenizer_sizes(model_path)[0]
        if submodel_type is SubModelType.TextEncoder:
            with WrappedGGUFReader(model_path) as reader:
                return sum(int(tensor.n_bytes) for tensor in reader.tensors if _is_gemma4_tower_key(tensor.name))
        return 0

    def _get_load_size_estimates(
        self,
        config: AnyModelConfig,
        model_path: Path,
        submodel_type: Optional[SubModelType] = None,
        *,
        include_host: bool,
    ) -> tuple[int, HostMemoryEstimate]:
        if isinstance(config, Gemma4Encoder_GGUF_LTX2_Config) and submodel_type is SubModelType.Tokenizer:
            stored, extracted = _packed_gemma4_tokenizer_sizes(model_path)
            if include_host:
                # Reading copies mapped tensors; extraction owns both the packed tensors and a byte copy
                # (I16: a uint8 tensor plus its bytes). Parsing then still owns the packed tensors alongside
                # the extracted files and parser overhead. These stages do not overlap.
                return stored, max(2 * stored, stored + extracted + GEMMA4_TOKENIZER_RUNTIME_OVERHEAD_BYTES)
            return stored, None
        return super()._get_load_size_estimates(config, model_path, submodel_type, include_host=include_host)

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if not isinstance(config, Gemma4Encoder_GGUF_LTX2_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for an LTX-2 Gemma-4 GGUF loader.")
        path = Path(config.path)
        match submodel_type:
            case SubModelType.Tokenizer:
                return self._load_tokenizer(path)
            case SubModelType.TextEncoder:
                return self._load_text_encoder(path)
            case _:
                raise ValueError(
                    "The LTX-2 Gemma-4 encoder serves the text encoder and its tokenizer. "
                    f"Received: {submodel_type.value if submodel_type else 'None'}"
                )

    def _load_tokenizer(self, path: Path) -> AnyModel:
        from transformers import AutoTokenizer

        assets = gguf_sd_loader(path, torch.float32, keep=GGUF_TOKENIZER_ASSETS.__contains__)
        # The fast tokenizer reads both files into memory; a scanner still holding one must not fail the load.
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for name, file_name in GGUF_TOKENIZER_ASSETS.items():
                (Path(folder) / file_name).write_bytes(_gguf_asset_bytes(assets[name], name))
            # `fix_mistral_regex=False` for the reason the folder loader gives: the packed files are the
            # folder's, byte for byte.
            return AutoTokenizer.from_pretrained(folder, local_files_only=True, fix_mistral_regex=False)

    def _load_text_encoder(self, path: Path) -> AnyModel:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

        what = "LTX-2 Gemma-4 encoder GGUF"
        compute_dtype = TorchDevice.choose_bfloat16_safe_dtype(TorchDevice.choose_torch_device())
        sd = gguf_sd_loader(path, compute_dtype, keep=_is_gemma4_tower_key)
        try:
            te_config = _gemma4_text_config(gguf_gemma4_text_config(ModelOnDisk(path).metadata()))
        except NotAMatchError:
            raise ValueError(f"{path.name} carries no Gemma-4 model config in its metadata.") from None
        _normalize_gemma4_tower_keys(sd)
        with accelerate.init_empty_weights():
            model = Gemma4TextModel(te_config)
        unpacked = unpack_ggml_at_load(sd, model, (), self._ram_cache.memory_manager.admit_construction)
        _assign_gemma4_tower(model, sd, what)
        sd.clear()
        self._logger.info(
            f"{what}: {unpacked} tensor(s) read outside a matmul unpacked at load, the Linear weights kept packed"
        )
        return model


@ModelLoaderRegistry.register(base=BaseModelType.LTX2, type=ModelType.LTX2DurationHead, format=ModelFormat.Checkpoint)
class LTX2DurationHeadLoader(_LTX2ComponentLoading, ModelLoader):
    """Loads the LTX-2 duration head.

    The only LTX-2 component that needs no key conversion: it is published in diffusers layout
    already, in bf16.

    Widened to fp32 on the way in, for the same reason the audio VAE and the vocoder are: the head
    emits a single scalar, and everything downstream is a threshold. A clamp and a floor onto the
    8k+1 grid turn it into a frame count, so a prediction that lands near a grid boundary resolves
    to one of two answers a whole 8 frames apart -- and bf16 carries about three decimal digits.
    Paying 3.6 MB to take that coin-flip out of the shot's length is the cheapest trade here.
    """

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead

        if not isinstance(config, LTX2DurationHead_Checkpoint_Config):
            raise ValueError(f"Unexpected model config type: {type(config)}.")

        # The guarded reader, like every other LTX-2 component: a quantized build of the head carries
        # the same 19 keys, and upcasting its weights without their scales would load cleanly and
        # predict nonsense.
        sd = _read_dense_component(Path(config.path), "LTX-2 duration head", self._logger)
        return self._build_dense(LTX2DurationHead, sd, "LTX-2 duration head", torch.float32)
