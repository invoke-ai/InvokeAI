"""Shared rules for when a model record change invalidates loaded instances of that model, and for visiting the
per-device caches that hold them."""

from pathlib import Path
from typing import Any, Iterable, Optional, TypeVar

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings, resolve_weight_storage
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.qwen_image_variant import names_qwen_image_edit_2511

_LOAD_AFFECTING_SETTINGS: tuple[str, ...] = ("cpu_only",)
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

    # The name is metadata, but the Qwen Image loader derives zero_cond_t from it. Keep that derived value, not the
    # name, so a rename that leaves it unchanged does not evict the cached transformer.
    fingerprint["names_qwen_image_edit_2511"] = names_qwen_image_edit_2511(config)

    # Keep hash and file_size: re-identification recomputes them from disk, and a changed value can mean
    # the bytes at an unchanged path no longer match the loaded module.

    if models_path is not None and fingerprint.get("path") is not None:
        # The loader rewrites `config.path` to an absolute path in place; a config object it has already
        # loaded from must still match its stored, models-relative record.
        fingerprint["path"] = (models_path / fingerprint["path"]).resolve()

    default_settings = fingerprint.pop("default_settings", None)
    get_setting = (
        default_settings.get
        if isinstance(default_settings, dict)
        else lambda field: getattr(default_settings, field, None)
    )
    normalized_settings = None
    if default_settings is not None:
        normalized_settings = MainModelDefaultSettings.model_construct(
            fp8_storage=get_setting("fp8_storage"), weight_storage=get_setting("weight_storage")
        )
    fingerprint["default_settings"] = {
        **{field: get_setting(field) for field in _LOAD_AFFECTING_SETTINGS},
        "weight_storage": resolve_weight_storage(normalized_settings),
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
