"""Shared rules for when a model record change invalidates loaded instances of that model, and for visiting the
per-device caches that hold them."""

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, TypeVar

from pydantic import BaseModel, Field

from invokeai.backend.model_manager.configs.factory import AnyModelConfig

_LOAD_AFFECTING_SETTINGS: tuple[str, ...] = ("fp8_storage", "cpu_only")
_MODEL_METADATA_FIELDS: tuple[str, ...] = (
    "name",
    "description",
    "cover_image",
    "source",
    "source_type",
    "source_api_response",
    "source_url",
    "source_urls",
    "trigger_phrases",
)


def _model_load_fingerprint(config: AnyModelConfig, models_path: Optional[Path]) -> dict[str, Any]:
    """Return record values whose change can make a cached model instance stale."""
    if model_dump := getattr(config, "model_dump", None):
        fingerprint = model_dump(mode="python")
    else:
        fingerprint = vars(config).copy()
    for field in _MODEL_METADATA_FIELDS:
        fingerprint.pop(field, None)

    # Keep hash and file_size: re-identification recomputes them from disk, and a changed value can mean
    # the bytes at an unchanged path no longer match the loaded module.

    if models_path is not None and fingerprint.get("path") is not None:
        # The loader rewrites `config.path` to an absolute path in place; a config object it has already
        # loaded from must still match its stored, models-relative record.
        fingerprint["path"] = (models_path / fingerprint["path"]).resolve()

    default_settings = fingerprint.pop("default_settings", None)
    fingerprint["default_settings"] = {
        field: default_settings.get(field)
        if isinstance(default_settings, dict)
        else getattr(default_settings, field, None)
        for field in _LOAD_AFFECTING_SETTINGS
    }
    return fingerprint


def load_settings_changed(
    previous: AnyModelConfig, updated: AnyModelConfig, models_path: Optional[Path] = None
) -> bool:
    """Return True if anything that influences how the model is loaded changed.

    Such values are read by the loader during `_load_model` and baked into the resulting nn.Module, so a
    cached entry built under the old value must be evicted for the change to take effect, and a load that
    started from the old value must not be admitted after that eviction. Pass `models_path` to compare
    paths after resolving them against it.
    """
    return _model_load_fingerprint(previous, models_path) != _model_load_fingerprint(updated, models_path)


_Cache = TypeVar("_Cache")


def distinct_caches(caches: Iterable[_Cache]) -> list[_Cache]:
    """Each cache once, in first-seen order.

    `ModelLoadServiceBase.ram_caches` can map several device keys to one cache (the default cache is filed under its
    own device key, which another key can also name), so a pass over every cache that counts, clears or drops must
    visit each once.
    """
    return list(dict.fromkeys(caches))


class ModelCacheTotals(BaseModel):
    """What the model caches hold, without naming any model."""

    ram_used_bytes: int = Field(description="RAM the model caches use (shared weights counted once)")
    ram_limit_bytes: int = Field(description="RAM the model caches may use")
    model_count: int = Field(description="Cache entries held; a submodel is its own entry, per device")
    stale: bool = Field(
        description="A device cache was busy (e.g. moving a model to VRAM), so its entries are from its last read"
    )


class ModelCacheEntry(BaseModel):
    cache_key: str = Field(description="Stable id of the entry; pass it to unload")
    model_key: Optional[str] = Field(description="Key of the installed model, or null for a file loaded by path")
    name: str = Field(description="The model's name, or the file name of one loaded by path")
    submodel: Optional[str] = Field(description="The submodel or part of the model this entry holds")
    size_bytes: int
    vram_bytes: int = Field(description="Bytes of the weights on `device`")
    device: Optional[str] = Field(description="Generation device holding some of the weights; null when all are in RAM")
    cache_device: str = Field(description="Generation device whose cache holds the entry")
    state: Literal["in_use", "idle"] = Field(description="in_use: locked, or about to be locked; never unloaded")
    idle_since: Optional[datetime] = Field(description="Admission or last release; null while in use")


class ModelCacheDevice(BaseModel):
    device: str = Field(description="Device id, as in generation_devices (e.g. 'cuda:0')")
    name: str = Field(description="The device's name")
    vram_used_bytes: int = Field(description="Bytes of cached model weights on the device")
    vram_limit_bytes: Optional[int] = Field(
        description="max_cache_vram_gb when set, else the device's total memory; null when unknown"
    )
    held_cache_key: Optional[str] = Field(description="The entry the device holds: in use first, then most VRAM")
    held_name: Optional[str] = Field(description="Name of the held entry's model")


class ModelCacheState(ModelCacheTotals):
    devices: list[ModelCacheDevice] = Field(description="One per generation device with VRAM; none on CPU")
    models: list[ModelCacheEntry]
    idle_count: int
    idle_bytes: int = Field(description="Sum of idle entries' sizes; shared weights free RAM only once")


class UnloadModelsResult(BaseModel):
    models_unloaded: int
    bytes_freed: int
    skipped_in_use: list[str] = Field(description="Cache keys left loaded because they are in use")
    vram_release_refused: bool = Field(
        description="The device kept its cached memory after the models were dropped; the models were still dropped"
    )
