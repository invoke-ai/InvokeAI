"""The `weight_storage` setting and the resolver that turns default settings into one effective choice.

The resolver is the choice-resolution policy: an explicit `weight_storage` always wins — `default` included —
and without one the legacy `fp8_storage` switch decides: True asks for `fp8`, anything else keeps `default`.
"""

import pytest
from pydantic import ValidationError

from invokeai.backend.model_manager.configs.default_settings import (
    MainModelDefaultSettings,
    project_fp8_storage,
    project_weight_storage,
    resolve_weight_storage,
)

# --- the field ---


@pytest.mark.parametrize("choice", ["default", "dense", "fp8", "fp8_invokeai", "int8", "nvfp4"])
def test_accepts_each_weight_storage_choice(choice: str) -> None:
    assert MainModelDefaultSettings(weight_storage=choice).weight_storage == choice


@pytest.mark.parametrize("choice", ["fp16", "int4", "FP8", "fp8 storage", ""])
def test_rejects_a_choice_that_is_not_a_known_weight_storage(choice: str) -> None:
    with pytest.raises(ValidationError):
        MainModelDefaultSettings(weight_storage=choice)


def test_an_unset_weight_storage_is_left_out_of_a_dump() -> None:
    """Same reason as `components`: an older server forbids unknown fields, so a record that carries the key even as
    null would get skipped by it."""
    assert "weight_storage" not in MainModelDefaultSettings(steps=20).model_dump()
    assert "weight_storage" not in MainModelDefaultSettings(steps=20).model_dump_json()
    assert MainModelDefaultSettings(weight_storage="fp8").model_dump()["weight_storage"] == "fp8"


@pytest.mark.parametrize("choice", ["default", "dense", "fp8", "fp8_invokeai", "int8", "nvfp4"])
def test_weight_storage_round_trips_through_a_dump_and_back(choice: str) -> None:
    """The record store persists settings as JSON and reads them back through pydantic, so a choice that does not
    survive a dump would silently reset to unset."""
    settings = MainModelDefaultSettings(weight_storage=choice, steps=20)
    assert MainModelDefaultSettings(**settings.model_dump()) == settings
    assert MainModelDefaultSettings.model_validate_json(settings.model_dump_json()) == settings


def test_an_unset_weight_storage_stays_unset_through_a_round_trip() -> None:
    settings = MainModelDefaultSettings(steps=20)
    assert MainModelDefaultSettings(**settings.model_dump()) == settings
    assert MainModelDefaultSettings.model_validate_json(settings.model_dump_json()).weight_storage is None


# --- the resolver ---


def test_an_explicit_default_choice_wins_over_a_legacy_fp8_request() -> None:
    """`default` is a choice, not the absence of one: it overrides the legacy switch like any other."""
    settings = MainModelDefaultSettings(weight_storage="default", fp8_storage=True)
    assert resolve_weight_storage(settings) == "default"


@pytest.mark.parametrize("fp8_storage", [None, True, False])
@pytest.mark.parametrize("choice", ["default", "fp8", "int8", "nvfp4"])
def test_an_explicit_choice_wins_whatever_the_legacy_switch_says(choice: str, fp8_storage: bool | None) -> None:
    settings = MainModelDefaultSettings(weight_storage=choice, fp8_storage=fp8_storage)
    assert resolve_weight_storage(settings) == choice


def test_a_legacy_fp8_request_maps_to_fp8_when_no_choice_is_set() -> None:
    assert resolve_weight_storage(MainModelDefaultSettings(fp8_storage=True)) == "fp8"


def test_a_declined_legacy_fp8_request_maps_to_default_when_no_choice_is_set() -> None:
    assert resolve_weight_storage(MainModelDefaultSettings(fp8_storage=False)) == "default"


@pytest.mark.parametrize("settings", [MainModelDefaultSettings(), MainModelDefaultSettings(fp8_storage=None)])
def test_no_request_at_all_maps_to_default(settings: MainModelDefaultSettings) -> None:
    """Both spellings of "the record asks nothing": the field never written, and written as null."""
    assert settings.fp8_storage is None
    assert resolve_weight_storage(settings) == "default"


def test_a_record_without_default_settings_maps_to_default() -> None:
    assert resolve_weight_storage(None) == "default"


def test_resolver_rejects_a_malformed_model_constructed_record() -> None:
    invalid = MainModelDefaultSettings.model_construct(weight_storage="not-a-storage-token")

    with pytest.raises(ValueError, match="Unknown weight storage choice"):
        resolve_weight_storage(invalid)


@pytest.mark.parametrize(
    ("choice", "api2", "fp8"),
    [
        ("default", "default", None),
        ("dense", "dense", None),
        ("fp8", "fp8", True),
        ("fp8_invokeai", "fp8_invokeai", True),
        ("int8", "int8", None),
        ("nvfp4", "nvfp4", None),
    ],
)
def test_weight_storage_is_projected_for_each_api_dialect(choice: str, api2: str, fp8: bool | None) -> None:
    settings = MainModelDefaultSettings(weight_storage=choice)

    assert project_weight_storage(settings, 0) is None
    assert project_weight_storage(settings, 2) == api2
    assert project_fp8_storage(settings) is fp8


def test_legacy_fp8_projection_uses_the_resolved_choice() -> None:
    assert project_weight_storage(MainModelDefaultSettings(fp8_storage=True), 2) is None
    assert project_fp8_storage(MainModelDefaultSettings(fp8_storage=True)) is True


def test_the_unreleased_fp8_scaled_name_reads_as_fp8_invokeai() -> None:
    """Earlier builds stored `fp8_scaled` for this choice; a record that no longer parsed would be skipped."""
    assert MainModelDefaultSettings(weight_storage="fp8_scaled").weight_storage == "fp8_invokeai"
    stored = MainModelDefaultSettings.model_validate_json('{"weight_storage": "fp8_scaled", "steps": 20}')
    assert stored.weight_storage == "fp8_invokeai"
    assert stored.steps == 20
    assert "fp8_scaled" not in stored.model_dump_json()
