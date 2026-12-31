"""Tests for `load_settings_changed` — the predicate that decides both whether a model record change evicts
cached model entries and whether a load that read the record before that change may still be admitted to the
cache. Load-affecting values (e.g. effective weight storage, `cpu_only`, loader identity) are baked into the loaded
nn.Module at load time, so changing them silently has no effect until the cached entry is evicted. The
predicate must catch those changes while ignoring ones that don't affect how the model loads (e.g. name,
description).
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from invokeai.app.services.model_load.model_load_common import load_settings_changed
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_QwenImage_Config,
    Main_Diffusers_QwenImage_Config,
    Main_GGUF_QwenImage_Config,
)
from invokeai.backend.model_manager.configs.roles import view_as
from invokeai.backend.model_manager.taxonomy import ModelType, Qwen35VariantType, QwenImageVariantType
from tests.fixtures.model_roles import text_llm_file


def _config(*, fp8: bool | None = None, weight_storage: str | None = None, cpu_only: bool | None = None, **fields):
    return SimpleNamespace(
        cpu_only=cpu_only,
        default_settings=SimpleNamespace(fp8_storage=fp8, weight_storage=weight_storage),
        **fields,
    )


def test_no_change_returns_false():
    assert load_settings_changed(_config(fp8=True), _config(fp8=True)) is False
    assert load_settings_changed(_config(fp8=None), _config(fp8=None)) is False


def test_fp8_storage_toggle_returns_true():
    """The primary motivating case: a user toggling FP8 storage in the Model Manager must
    drop the cached entry, otherwise inference keeps using the old (non-FP8) module."""
    assert load_settings_changed(_config(fp8=False), _config(fp8=True)) is True
    assert load_settings_changed(_config(fp8=True), _config(fp8=False)) is True
    assert load_settings_changed(_config(fp8=None), _config(fp8=True)) is True
    assert load_settings_changed(_config(fp8=True), _config(fp8=None)) is True
    assert load_settings_changed(_config(fp8=False), _config(fp8=None)) is False


def test_cpu_only_toggle_returns_true():
    """`cpu_only` is also read by the loader (in `_get_execution_device`) and baked into the
    cache entry's execution device — toggling it after load is a silent no-op without eviction."""
    assert load_settings_changed(_config(cpu_only=False), _config(cpu_only=True)) is True
    assert load_settings_changed(_config(cpu_only=True), _config(cpu_only=None)) is True


def test_missing_default_settings_is_handled():
    """default_settings can legitimately be None (e.g. a freshly identified config)."""
    no_settings = SimpleNamespace(cpu_only=None, default_settings=None)
    assert load_settings_changed(no_settings, no_settings) is False
    assert load_settings_changed(no_settings, _config(fp8=True)) is True


def test_default_generation_steps_change_does_not_invalidate_model_cache():
    """Generation defaults are read per invocation, not baked into the loaded model module."""
    previous = SimpleNamespace(cpu_only=None, default_settings=SimpleNamespace(fp8_storage=None, steps=20))
    updated = SimpleNamespace(cpu_only=None, default_settings=SimpleNamespace(fp8_storage=None, steps=40))

    assert load_settings_changed(previous, updated) is False


@pytest.mark.parametrize("field", ["fp8_storage", "cpu_only"])
def test_pydantic_nested_load_setting_changes_trigger_invalidation(field: str) -> None:
    from pydantic import BaseModel

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings

    class PydanticConfig(BaseModel):
        default_settings: MainModelDefaultSettings | None = None

    previous = PydanticConfig(default_settings=MainModelDefaultSettings(**{field: False}))
    updated = PydanticConfig(default_settings=MainModelDefaultSettings(**{field: True}))

    assert load_settings_changed(previous, updated) is True


def test_unrelated_field_does_not_trigger_invalidation():
    """A config missing the fp8/cpu_only attributes entirely (e.g. a model type with no such
    fields) must not falsely report a change."""
    bare_a = SimpleNamespace()
    bare_b = SimpleNamespace()
    assert load_settings_changed(bare_a, bare_b) is False


@pytest.mark.parametrize("field", ["path", "base", "type", "format", "variant", "repo_variant", "hash", "file_size"])
def test_model_identity_changes_trigger_invalidation(field: str):
    """Loader identity or changed on-disk content must evict a module loaded from the previous record."""
    previous = _config(**{field: "old"})
    updated = _config(**{field: "new"})
    assert load_settings_changed(previous, updated) is True


def test_path_made_absolute_by_the_loader_matches_its_stored_record(tmp_path: Path):
    """The loader rewrites `config.path` in place; that must not read as a change against the record."""
    stored = _config(path="sd-1/main/model.safetensors")
    loaded_from = _config(path=str(tmp_path / "sd-1/main/model.safetensors"))

    assert load_settings_changed(loaded_from, stored, models_path=tmp_path) is False
    assert load_settings_changed(loaded_from, _config(path="sd-1/main/other.safetensors"), models_path=tmp_path)


def test_a_role_view_differs_from_its_record_but_not_from_the_view_of_an_unchanged_record():
    record = text_llm_file("llm")
    view = view_as(record, ModelType.Qwen35Encoder)

    assert load_settings_changed(view, record)
    assert not load_settings_changed(view, view_as(record, ModelType.Qwen35Encoder))
    assert load_settings_changed(
        view, view_as(text_llm_file("llm", Qwen35VariantType.Qwen35_4B), ModelType.Qwen35Encoder)
    )


def test_weight_storage_changes_invalidate_loads():
    assert load_settings_changed(_config(weight_storage="nvfp4"), _config(weight_storage="default"))


def test_storage_aliases_with_the_same_effective_choice_do_not_invalidate_loads():
    assert not load_settings_changed(_config(fp8=True), _config(fp8=True, weight_storage="fp8"))
    assert not load_settings_changed(
        _config(fp8=True, weight_storage="nvfp4"), _config(fp8=None, weight_storage="nvfp4")
    )


def _qwen_config(config_class, *, path: str, name: str, variant: QwenImageVariantType):
    return config_class(path=path, name=name, hash="h", file_size=1, source="s", source_type="path", variant=variant)


_SINGLE_FILE_QWEN = [
    (Main_GGUF_QwenImage_Config, "qwen/edit-{}.gguf"),
    (Main_Checkpoint_QwenImage_Config, "qwen/edit-{}.safetensors"),
]


@pytest.mark.parametrize(("config_class", "path_template"), _SINGLE_FILE_QWEN)
class TestSingleFileQwenImageEditRename:
    """The Qwen Image loader switches on zero_cond_t when the file stem or record name says 2511, so a rename that
    changes that answer must evict the cached transformer; any other rename must not."""

    def _edit(self, config_class, path_template, stem: str, name: str):
        return _qwen_config(config_class, path=path_template.format(stem), name=name, variant=QwenImageVariantType.Edit)

    def test_rename_adding_2511_changes_the_load(self, config_class, path_template):
        before = self._edit(config_class, path_template, "fp8", "My Edit")
        after = before.model_copy(update={"name": "My Edit 2511"})
        assert load_settings_changed(before, after) is True

    def test_rename_removing_2511_changes_the_load(self, config_class, path_template):
        before = self._edit(config_class, path_template, "fp8", "My Edit 2511")
        after = before.model_copy(update={"name": "My Edit"})
        assert load_settings_changed(before, after) is True

    def test_ordinary_rename_keeps_the_load(self, config_class, path_template):
        before = self._edit(config_class, path_template, "fp8", "My Edit")
        after = before.model_copy(update={"name": "Renamed Edit"})
        assert load_settings_changed(before, after) is False

    def test_rename_keeps_the_load_when_the_file_name_already_says_2511(self, config_class, path_template):
        gains = (self._edit(config_class, path_template, "2511", "My Edit"), "My Edit 2511")
        loses = (self._edit(config_class, path_template, "2511", "My Edit 2511"), "My Edit")
        for before, new_name in (gains, loses):
            after = before.model_copy(update={"name": new_name})
            assert load_settings_changed(before, after) is False

    def test_rename_does_not_depend_on_how_the_path_is_resolved(self, config_class, path_template, tmp_path: Path):
        before = self._edit(config_class, path_template, "fp8", "My Edit")
        after = before.model_copy(update={"name": "My Edit 2511"})
        assert load_settings_changed(before, after, models_path=tmp_path) is True
        assert load_settings_changed(before, before.model_copy(update={"name": "other"}), models_path=tmp_path) is False

    def test_generate_variant_rename_keeps_the_load(self, config_class, path_template):
        before = _qwen_config(
            config_class, path=path_template.format("fp8"), name="Gen", variant=QwenImageVariantType.Generate
        )
        assert load_settings_changed(before, before.model_copy(update={"name": "Gen 2511"})) is False


def test_diffusers_qwen_image_edit_rename_to_2511_keeps_the_load():
    before = _qwen_config(
        Main_Diffusers_QwenImage_Config, path="qwen/edit", name="Edit", variant=QwenImageVariantType.Edit
    )
    assert load_settings_changed(before, before.model_copy(update={"name": "Edit 2511"})) is False
