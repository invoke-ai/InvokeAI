"""The `nvfp4_compute` setting: a plain bool beside the other compute settings, opt-in like them."""

from pathlib import Path

import yaml

from invokeai.app.services.config.config_default import (
    DefaultInvokeAIAppConfig,
    InvokeAIAppConfig,
    load_and_migrate_config,
)


def test_nvfp4_compute_defaults_to_false() -> None:
    # Native NVFP4 compute changes images at the same seed, so it must stay opt-in
    # like the fp8_compute and int8_compute siblings.
    assert InvokeAIAppConfig().nvfp4_compute is False


def test_nvfp4_compute_true_loads_from_a_config_file(tmp_path: Path) -> None:
    config_file = tmp_path / "invokeai.yaml"
    config_file.write_text('schema_version: "4.0.3"\nnvfp4_compute: true\n')

    assert load_and_migrate_config(config_file).nvfp4_compute is True


def test_nvfp4_compute_round_trips_through_the_config_file(tmp_path: Path) -> None:
    config_path = tmp_path / "invokeai.yaml"
    config = DefaultInvokeAIAppConfig(nvfp4_compute=True)
    config.write_file(config_path)

    loaded = InvokeAIAppConfig.model_validate(yaml.safe_load(config_path.read_text()))
    assert loaded.nvfp4_compute is True


def test_nvfp4_compute_appears_in_the_settings_dump() -> None:
    dumped = InvokeAIAppConfig().model_dump()
    assert dumped["nvfp4_compute"] is False


def test_nvfp4_compute_description_documents_the_setting() -> None:
    description = InvokeAIAppConfig.model_fields["nvfp4_compute"].description
    assert description is not None
    assert "NVFP4" in description
    assert "falls back automatically" in description
