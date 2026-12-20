"""Export and verify quantized copies of supported single-file transformer checkpoints."""

import uuid
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError

from invokeai.backend.model_manager.configs.factory import AnyModelConfig, ModelConfigFactory
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Krea2_Config,
    Main_Checkpoint_LTX2_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Diffusers_LTX2_Config,
)
from invokeai.backend.model_manager.load.load_default import _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import read_safetensors_header
from invokeai.backend.model_manager.taxonomy import ModelSourceType, SubModelType
from invokeai.backend.quantization.dense_weights import DenseWeightsPlan, plan_dense_weights
from invokeai.backend.quantization.fp8_scaled import (
    INVOKEAI_GENERATED_FP8_HINT,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.int8_convrot import read_comfy_quant_markers
from invokeai.backend.quantization.quantized_export import Storage, write_quantized_checkpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger

_COPY_STORAGES: tuple[Storage, ...] = ("fp8_scaled", "int8", "nvfp4")
_CPU = torch.device("cpu")


@dataclass(frozen=True)
class _CheckpointFamily:
    config_type: (
        type[Main_Checkpoint_Krea2_Config] | type[Main_Checkpoint_ZImage_Config] | type[Main_Checkpoint_LTX2_Config]
    )
    build_model: Callable[[], torch.nn.Module]
    select: Callable[[dict[str, str]], Mapping[str, str]]
    convert: Callable[[], Callable[[dict[str, Any]], dict[str, Any]] | None]
    targets: frozenset[str]
    extra_skip_patterns: tuple[str, ...] = ()
    output_keys_are_source: bool = False
    output_key_map: Mapping[str, str] | None = None


def _family_for_config(config: AnyModelConfig, source_path: Path | None = None) -> _CheckpointFamily:
    """Return the production model builder and tensor mapping for a supported checkpoint family."""
    if isinstance(config, Main_Checkpoint_Krea2_Config):
        from invokeai.backend.model_manager.load.model_loaders.krea2 import (
            KREA2_DENSE_TARGETS,
            _build_krea2_transformer,
            _krea2_dense_conversion,
            _select_krea2_transformer_weights,
        )

        return _CheckpointFamily(
            config_type=Main_Checkpoint_Krea2_Config,
            build_model=_build_krea2_transformer,
            select=_select_krea2_transformer_weights,
            convert=lambda: _krea2_dense_conversion(InvokeAILogger.get_logger("Krea2QuantizedCopy")),
            targets=KREA2_DENSE_TARGETS,
        )
    if isinstance(config, Main_Checkpoint_ZImage_Config):
        from invokeai.backend.model_manager.load.model_loaders.z_image import (
            Z_IMAGE_DENSE_TARGETS,
            _build_z_image_transformer,
            _select_z_image_transformer_weights,
            _z_image_conversion,
        )

        return _CheckpointFamily(
            config_type=Main_Checkpoint_ZImage_Config,
            build_model=_build_z_image_transformer,
            select=_select_z_image_transformer_weights,
            convert=lambda: _z_image_conversion().state_dict,
            targets=Z_IMAGE_DENSE_TARGETS,
        )
    if isinstance(config, (Main_Checkpoint_LTX2_Config, Main_Diffusers_LTX2_Config)):
        if config.generation != "2.5":
            raise ValueError(f"Quantized copies are supported only for LTX-2.5, not LTX-{config.generation}.")
        if isinstance(config, Main_Checkpoint_LTX2_Config):
            if (
                source_path is not None
                and Path(config.path).is_absolute()
                and Path(config.path).resolve() != source_path.resolve()
            ):
                raise ValueError("The LTX-2 checkpoint path does not match the resolved transformer source file.")
        else:
            from invokeai.backend.ltx2.checkpoint_layout import ROLE_TRANSFORMER

            transformer_file = config.components.get(ROLE_TRANSFORMER)
            if config.components_only or not transformer_file:
                raise ValueError("LTX-2 quantized copies require a full component folder with a transformer file.")
            expected_source = Path(config.path) / transformer_file
            if (
                source_path is not None
                and Path(config.path).is_absolute()
                and expected_source.resolve() != source_path.resolve()
            ):
                raise ValueError("The resolved LTX-2 transformer path does not match the configured component file.")
        from invokeai.backend.model_manager.load.model_loaders.ltx2 import _bf16_transformer_keys, _build_transformer

        source_header = read_safetensors_header(source_path) if source_path is not None else {}
        selected = _bf16_transformer_keys(source_header) if source_path is not None else {}

        def select_ltx2(names: dict[str, str]) -> Mapping[str, str]:
            return selected if source_path is not None and names.keys() == source_header.keys() else {}

        return _CheckpointFamily(
            config_type=Main_Checkpoint_LTX2_Config,
            build_model=lambda: _build_transformer(selected),
            select=select_ltx2,
            convert=lambda: None,
            targets=frozenset({"transformer_blocks"}),
            extra_skip_patterns=("to_gate_logits",),
            output_keys_are_source=True,
            output_key_map=selected if source_path is not None else None,
        )
    raise ValueError("Quantized copies are supported for Krea-2, Z-Image, and LTX-2 transformer checkpoints.")


def _build_meta_model(family: _CheckpointFamily) -> torch.nn.Module:
    """Build the loader's model shape while serializing accelerate's process-global init patches."""
    with MODEL_LOAD_LOCK.write_lock():
        return family.build_model()


def _plan_for_storage(
    source_path: Path,
    family: _CheckpointFamily,
    model: torch.nn.Module,
    dtype: torch.dtype,
    storage: Storage,
) -> DenseWeightsPlan:
    return plan_dense_weights(
        source_path,
        model,
        dtype,
        storage=storage,
        device=_CPU,
        targets=family.targets,
        skip_patterns=(*_model_declared_skip_patterns(model), *family.extra_skip_patterns),
        select=family.select,
        convert=family.convert(),
    )


def _require_source(source_path: Path) -> None:
    if source_path.suffix.lower() != ".safetensors" or not source_path.is_file():
        raise ValueError("Quantized copies require an existing single-file .safetensors checkpoint.")


def quantized_copy_options(
    config: AnyModelConfig, source_path: Path, *, execution_device: torch.device
) -> dict[str, str | None]:
    """Report supported formats from checkpoint headers using the loader's execution dtype, without payload reads."""
    _require_source(source_path)
    try:
        family = _family_for_config(config, source_path)
    except (SafetensorError, OSError, RuntimeError, ValueError, MemoryError) as error:
        return {storage: str(error) for storage in _COPY_STORAGES}
    if family.output_keys_are_source and not family.output_key_map:
        reason = "The source is not an unambiguous BF16 LTX-2.5 transformer checkpoint."
        return dict.fromkeys(_COPY_STORAGES, reason)
    model = _build_meta_model(family)
    dtype = TorchDevice.choose_bfloat16_safe_dtype(execution_device)
    choices: dict[str, str | None] = {}
    for storage in _COPY_STORAGES:
        try:
            plan = _plan_for_storage(source_path, family, model, dtype, storage)
        except SafetensorError as error:
            choices[storage] = f"The source checkpoint is not valid safetensors: {error}"
        except (OSError, RuntimeError, ValueError, MemoryError) as error:
            choices[storage] = str(error)
        else:
            choices[storage] = None if plan.available else plan.reason or "No eligible dense Linear weights were found."
    return choices


def write_quantized_copy(
    config: AnyModelConfig,
    source_path: Path,
    destination: Path,
    storage: Storage,
    *,
    ram_cache: ModelCache,
    check_cancelled: Callable[[], None],
    report_progress: Callable[[float], None],
) -> None:
    """Write one copy using the same model, prefix, skip, and conversion rules as its normal loader."""
    _require_source(source_path)
    family = _family_for_config(config, source_path)
    if storage not in _COPY_STORAGES:
        raise ValueError(f"Unsupported quantized-copy storage format: {storage}.")
    if family.output_keys_are_source and not family.output_key_map:
        raise ValueError("The source is not an unambiguous BF16 LTX-2.5 transformer checkpoint.")
    model = _build_meta_model(family)
    dtype = TorchDevice.choose_bfloat16_safe_dtype(ram_cache.execution_device)
    memory_manager = ram_cache.memory_manager
    integrated_host_admission = memory_manager.host_admission_applies()
    construction_lock = MODEL_LOAD_LOCK.write_lock() if integrated_host_admission else nullcontext()

    def reserve(cache_bytes: int, /, *, host_bytes_needed: int) -> None:
        if integrated_host_admission:
            memory_manager.admit_construction(cache_bytes, host_bytes_needed=host_bytes_needed)
        else:
            # Cache admission takes ModelCache's lock, so preserve the global-before-cache lock order while
            # releasing the global lock immediately afterward on hosts without shared device/host memory.
            with MODEL_LOAD_LOCK.write_lock():
                memory_manager.admit_construction(cache_bytes, host_bytes_needed=host_bytes_needed)

    with construction_lock:
        write_quantized_checkpoint(
            source_path,
            destination,
            model,
            dtype,
            storage=storage,
            device=_CPU,
            targets=family.targets,
            skip_patterns=(*_model_declared_skip_patterns(model), *family.extra_skip_patterns),
            reserve=reserve,
            select=family.select,
            convert=family.convert(),
            output_key_map=family.output_key_map,
            check_cancelled=check_cancelled,
            report_progress=report_progress,
        )


def _verify_storage_markers(staged_path: Path, storage: Storage, family: _CheckpointFamily) -> None:
    """Reject an output whose serialized storage format does not match the selected option."""
    from safetensors import safe_open

    from invokeai.backend.quantization.nvfp4 import WEIGHT_SCALE_2_SUFFIX

    with safe_open(staged_path, framework="pt", device="cpu", backend="pread") as file:
        keys = set(file.keys())
        metadata = dict(file.metadata() or {})
        dtypes = {key: file.get_slice(key).get_dtype() for key in keys}
    selected_keys = keys if family.output_keys_are_source else set(family.select({key: key for key in keys}))

    if storage == "fp8_scaled":
        generated = {
            path
            for path, hints in parse_quantization_metadata(metadata).items()
            if isinstance(path, str)
            and isinstance(hints, dict)
            and hints.get(INVOKEAI_GENERATED_FP8_HINT) is True
            and hints.get("format") == "float8_e4m3fn"
        }
        if not generated:
            raise ValueError("The staged file has no InvokeAI-generated scaled FP8 layer metadata.")
        for path in generated:
            if (
                f"{path}.weight" not in selected_keys
                or f"{path}.weight" not in keys
                or f"{path}.weight_scale" not in keys
                or dtypes.get(f"{path}.weight") != "F8_E4M3"
                or dtypes.get(f"{path}.weight_scale") != "F32"
                or f"{path}.input_scale" in keys
            ):
                raise ValueError(f"The staged FP8 layer '{path}' is missing its generated scalar scale contract.")
    else:
        markers = read_comfy_quant_markers(staged_path)
        expected_format = "int8_tensorwise" if storage == "int8" else "nvfp4"
        matching = {path: marker for path, marker in markers.items() if marker.get("format") == expected_format}
        if not matching:
            raise ValueError(f"The staged file has no {expected_format} tensor markers.")
        for path, marker in matching.items():
            if f"{path}.weight" not in selected_keys:
                raise ValueError(f"The staged {expected_format} marker '{path}' is outside its transformer component.")
            if storage == "int8":
                if marker.get("convrot") is not True or marker.get("convrot_groupsize") != 256:
                    raise ValueError(f"The staged INT8 layer '{path}' has an unsupported rotation marker.")
                valid_keys = (
                    f"{path}.weight" in keys
                    and f"{path}.weight_scale" in keys
                    and dtypes.get(f"{path}.weight") == "I8"
                    and dtypes.get(f"{path}.weight_scale") == "F32"
                )
            else:
                valid_keys = (
                    f"{path}.weight" in keys
                    and f"{path}.weight_scale" in keys
                    and f"{path}{WEIGHT_SCALE_2_SUFFIX}" in keys
                    and f"{path}.comfy_quant" in keys
                    and dtypes.get(f"{path}.weight") == "U8"
                    and dtypes.get(f"{path}.weight_scale") == "F8_E4M3"
                    and dtypes.get(f"{path}{WEIGHT_SCALE_2_SUFFIX}") == "F32"
                )
            if not valid_keys:
                raise ValueError(f"The staged {expected_format} layer '{path}' is missing required tensors.")


def _probe_staged_checkpoint(
    source_config: AnyModelConfig,
    staged_path: Path,
    probed_config: AnyModelConfig | None = None,
) -> AnyModelConfig:
    """Require the normal classifier to recognize the written file as the installed source family."""
    if probed_config is None:
        classification = ModelConfigFactory.from_model_on_disk(staged_path, allow_unknown=False)
        staged_config = classification.config
    else:
        staged_config = probed_config
    if staged_config is None:
        details = "; ".join(str(error) for error in classification.invalid_matches) if probed_config is None else ""
        suffix = f" Details: {details}" if details else ""
        raise ValueError(f"The quantized copy was not recognized as a loadable model checkpoint.{suffix}")
    family = _family_for_config(source_config)
    if type(staged_config) is not family.config_type:
        raise ValueError(
            f"The quantized copy was recognized as {type(staged_config).__name__}, expected "
            f"{family.config_type.__name__}."
        )
    if Path(staged_config.path).resolve() != staged_path.resolve():
        raise ValueError("The normal probe result does not describe the staged quantized copy.")
    if hasattr(source_config, "generation") and staged_config.generation != source_config.generation:
        raise ValueError(
            f"The quantized copy was recognized as LTX-{staged_config.generation}, expected "
            f"LTX-{source_config.generation}."
        )
    return staged_config.model_copy(
        update={
            "key": str(uuid.uuid4()),
            "name": staged_path.stem,
            "path": str(staged_path.resolve()),
            "source": str(staged_path.resolve()),
            "source_type": ModelSourceType.Path,
            "file_size": staged_path.stat().st_size,
            "variant": source_config.variant,
            # Reload policy must come from the generated file's markers and normal device defaults.
            "default_settings": None,
        }
    )


def verify_quantized_copy(
    config: AnyModelConfig,
    staged_path: Path,
    storage: Storage,
    *,
    ram_cache: ModelCache,
    app_config: Any,
    probed_config: AnyModelConfig | None = None,
) -> None:
    """Probe and uncached-load a staged copy through the registered production loader."""
    family = _family_for_config(config)
    _require_source(staged_path)
    if storage not in _COPY_STORAGES:
        raise ValueError(f"Unsupported quantized-copy storage format: {storage}.")
    _verify_storage_markers(staged_path, storage, family)
    staged_config = _probe_staged_checkpoint(config, staged_path, probed_config)
    loader_class, load_config, submodel_type = ModelLoaderRegistry.get_implementation(
        staged_config, SubModelType.Transformer
    )
    if submodel_type is not SubModelType.Transformer:
        raise RuntimeError("The staged quantized copy did not resolve to the transformer component.")

    ephemeral_key = staged_config.key
    loaded_model = None
    model = None
    try:
        loader = loader_class(
            app_config=app_config,
            logger=InvokeAILogger.get_logger("QuantizedCopyVerification"),
            ram_cache=ram_cache,
        )
        loaded_model = loader.load_model(load_config, submodel_type)
        with loaded_model.model_in_ram() as model:
            if not isinstance(model, torch.nn.Module) or any(parameter.is_meta for parameter in model.parameters()):
                raise ValueError(f"The staged {family.config_type.__name__} checkpoint did not load real weights.")
    finally:
        model = None
        loaded_model = None
        with MODEL_LOAD_LOCK.write_lock():
            ram_cache.drop_model(ephemeral_key)
