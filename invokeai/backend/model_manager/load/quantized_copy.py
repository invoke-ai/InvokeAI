"""Export and verify quantized copies of supported single-file transformer checkpoints."""

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError

from invokeai.backend.model_manager.configs.factory import AnyModelConfig, ModelConfigFactory
from invokeai.backend.model_manager.load.fp8_capability import weight_storage_options_for_config
from invokeai.backend.model_manager.load.load_default import dense_skip_patterns
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.taxonomy import ModelSourceType, SubModelType
from invokeai.backend.quantization.dense_weights import (
    DENSE_STORAGES,
    DenseStorage,
    DenseWeightsPlan,
    DenseWeightsRecipe,
    plan_dense_weights,
)
from invokeai.backend.quantization.fp8_scaled import (
    INVOKEAI_GENERATED_FP8_HINT,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.int8_convrot import read_comfy_quant_markers
from invokeai.backend.quantization.quantized_export import write_quantized_checkpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger

_CPU = torch.device("cpu")


class QuantizedCopyBusyError(RuntimeError):
    """The options probe could not acquire the model construction lock."""


def quantized_copy_formats(config: AnyModelConfig) -> tuple[DenseStorage, ...]:
    """The copy formats this record offers: its weight-storage choices that a copy can be written in."""
    options = weight_storage_options_for_config(config)
    return tuple(storage for storage in DENSE_STORAGES if storage in options)


def _recipe_for_copy(config: AnyModelConfig, source_path: Path | None) -> DenseWeightsRecipe:
    """The record's loader recipe, so a copy holds exactly what that loader would build. Raises `ValueError`."""
    if not quantized_copy_formats(config):
        raise ValueError("This model's weight storage choices include no quantized format a copy can be written in.")
    loader_class, _, _ = ModelLoaderRegistry.get_implementation(config, SubModelType.Transformer)
    recipe = loader_class.dense_weights_recipe(config, source_path, InvokeAILogger.get_logger("QuantizedCopy"))
    if recipe is None:
        raise ValueError(
            "This model's loader does not convert dense weights, so it cannot be saved as a quantized copy."
        )
    return recipe


def _copy_dtype(recipe: DenseWeightsRecipe, device: torch.device) -> torch.dtype:
    choose_dtype = recipe.choose_compute_dtype or TorchDevice.choose_bfloat16_safe_dtype
    return choose_dtype(device)


def _build_meta_model(recipe: DenseWeightsRecipe, *, wait_for_lock: bool = True) -> torch.nn.Module:
    """Build the loader's model shape while serializing accelerate's process-global init patches."""
    if wait_for_lock:
        with MODEL_LOAD_LOCK.write_lock():
            return recipe.build_model()

    with MODEL_LOAD_LOCK.try_write_lock() as acquired:
        if not acquired:
            raise QuantizedCopyBusyError(
                "Model construction is busy. Wait for it to finish and retry the options request."
            )
        return recipe.build_model()


def _plan_for_storage(
    source_path: Path,
    recipe: DenseWeightsRecipe,
    model: torch.nn.Module,
    dtype: torch.dtype,
    storage: DenseStorage,
) -> DenseWeightsPlan:
    return plan_dense_weights(
        source_path,
        model,
        dtype,
        storage=storage,
        device=_CPU,
        targets=recipe.targets,
        skip_patterns=dense_skip_patterns(model, recipe),
        select=recipe.select,
        convert=recipe.convert(),
    )


def _require_source(source_path: Path) -> None:
    if source_path.suffix.lower() != ".safetensors" or not source_path.is_file():
        raise ValueError("Quantized copies require an existing single-file .safetensors checkpoint.")


def quantized_copy_options(
    config: AnyModelConfig, source_path: Path, *, execution_device: torch.device, wait_for_model_lock: bool = True
) -> dict[str, str | None]:
    """Report supported formats from checkpoint headers using the loader's execution dtype, without payload reads."""
    _require_source(source_path)
    try:
        recipe = _recipe_for_copy(config, source_path)
    except (SafetensorError, OSError, RuntimeError, ValueError, MemoryError) as error:
        return {storage: str(error) for storage in DENSE_STORAGES}
    formats = quantized_copy_formats(config)
    model = _build_meta_model(recipe, wait_for_lock=wait_for_model_lock)
    dtype = _copy_dtype(recipe, execution_device)
    choices: dict[str, str | None] = {}
    for storage in DENSE_STORAGES:
        if storage not in formats:
            choices[storage] = f"This model does not offer {storage} weight storage."
            continue
        try:
            plan = _plan_for_storage(source_path, recipe, model, dtype, storage)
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
    storage: DenseStorage,
    *,
    ram_cache: ModelCache,
    check_cancelled: Callable[[], None],
    report_progress: Callable[[float], None],
) -> None:
    """Write one copy using the same model, prefix, skip, and conversion rules as its normal loader."""
    _require_source(source_path)
    if storage not in DENSE_STORAGES:
        raise ValueError(f"Unsupported quantized-copy storage format: {storage}.")
    recipe = _recipe_for_copy(config, source_path)
    if storage not in quantized_copy_formats(config):
        raise ValueError(f"This model does not offer {storage} weight storage.")
    model = _build_meta_model(recipe)
    dtype = _copy_dtype(recipe, ram_cache.execution_device)
    with ram_cache.memory_manager.construction_reserver() as reserve:
        write_quantized_checkpoint(
            source_path,
            destination,
            model,
            dtype,
            storage=storage,
            device=_CPU,
            targets=recipe.targets,
            skip_patterns=dense_skip_patterns(model, recipe),
            reserve=reserve,
            select=recipe.select,
            convert=recipe.convert(),
            output_key_map=recipe.output_key_map,
            check_cancelled=check_cancelled,
            report_progress=report_progress,
        )


def _verify_storage_markers(staged_path: Path, storage: DenseStorage, recipe: DenseWeightsRecipe) -> None:
    """Reject an output whose serialized storage format does not match the selected option."""
    from safetensors import safe_open

    from invokeai.backend.quantization.nvfp4 import WEIGHT_SCALE_2_SUFFIX

    with safe_open(staged_path, framework="pt", device="cpu", backend="pread") as file:
        keys = set(file.keys())
        metadata = dict(file.metadata() or {})
        dtypes = {key: file.get_slice(key).get_dtype() for key in keys}
    selected_keys = keys if recipe.output_keys_are_source else set(recipe.select({key: key for key in keys}))

    if storage == "fp8_invokeai":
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
    output_type = _recipe_for_copy(source_config, None).output_config_type
    if type(staged_config) is not output_type:
        raise ValueError(
            f"The quantized copy was recognized as {type(staged_config).__name__}, expected {output_type.__name__}."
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
    storage: DenseStorage,
    *,
    ram_cache: ModelCache,
    app_config: Any,
    probed_config: AnyModelConfig | None = None,
) -> None:
    """Probe and uncached-load a staged copy through the registered production loader."""
    recipe = _recipe_for_copy(config, None)
    _require_source(staged_path)
    if storage not in DENSE_STORAGES:
        raise ValueError(f"Unsupported quantized-copy storage format: {storage}.")
    _verify_storage_markers(staged_path, storage, recipe)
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
                raise ValueError(
                    f"The staged {recipe.output_config_type.__name__} checkpoint did not load real weights."
                )
    finally:
        model = None
        loaded_model = None
        with MODEL_LOAD_LOCK.write_lock():
            ram_cache.drop_model(ephemeral_key)
