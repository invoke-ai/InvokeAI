"""Copy metadata and external storage validation through the install service."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from invokeai.app.services.model_install.model_install_common import InstallStatus
from invokeai.app.services.model_records.model_records_base import ModelRecordChanges
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.taxonomy import Krea2VariantType
from tests.backend.model_manager.load.test_quantized_copy import _krea2_tiny_source, fake_ram_cache


@pytest.mark.parametrize(
    ("filename", "expected_variant"),
    [
        ("Krea-2-Raw.safetensors", Krea2VariantType.Base),
        ("Krea-2-Turbo.safetensors", Krea2VariantType.Turbo),
    ],
)
def test_quantized_copy_stores_freshly_probed_variant_and_curated_metadata(
    mm2_installer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, expected_variant: Krea2VariantType
) -> None:
    _, generated_path = _krea2_tiny_source(tmp_path, monkeypatch)
    source_path = tmp_path / filename
    generated_path.rename(source_path)
    source_bytes = source_path.read_bytes()
    source = mm2_installer._probe(
        source_path,
        ModelRecordChanges(name=filename.removesuffix(".safetensors"), source=source_path.as_posix()),
    ).model_copy(
        update={
            "source_url": "https://example.com/krea2-source",
            "source_urls": ["https://example.com/krea2-source", "https://example.com/krea2-mirror"],
            "trigger_phrases": {"krea subject"},
        }
    )
    assert source.variant is expected_variant
    mm2_installer.record_store.add_model(source)
    source = mm2_installer.record_store.get_model(source.key)

    ram_cache = fake_ram_cache([])
    mm2_installer._model_load = SimpleNamespace(ram_cache=ram_cache)

    job = mm2_installer.save_quantized_copy(source.key, f"{filename} copy", "nvfp4")
    mm2_installer.wait_for_job(job, timeout=8)

    assert job.status is InstallStatus.COMPLETED
    assert job.config_out is not None
    stored = mm2_installer.record_store.get_model(job.config_out.key)
    copied_path = mm2_installer.app_config.models_path / stored.path
    assert copied_path.is_file()
    stored_source = Path(stored.source)
    if not stored_source.is_absolute():
        stored_source = mm2_installer.app_config.models_path / stored_source
    assert stored_source.resolve() == copied_path.resolve()
    assert stored.variant is expected_variant
    assert stored.source_url == "https://example.com/krea2-source"
    assert stored.source_urls == ["https://example.com/krea2-source", "https://example.com/krea2-mirror"]
    assert stored.trigger_phrases == {"krea subject"}
    assert mm2_installer.record_store.get_model(source.key) == source
    assert source_path.read_bytes() == source_bytes

    mm2_installer.record_store.del_model(source.key)
    mm2_installer.record_store.del_model(stored.key)
    copy_key = mm2_installer.register_path(copied_path)
    reimported = mm2_installer.record_store.get_model(copy_key)
    assert reimported.variant is expected_variant
    assert source_path.read_bytes() == source_bytes
    assert mm2_installer.record_store.search_by_path(source_path.as_posix()) == []
    assert [model.key for model in mm2_installer.record_store.search_by_path(reimported.path)] == [copy_key]


def test_external_install_strictly_refuses_unsupported_storage_without_replacing_existing_row(mm2_installer) -> None:
    source = "external://openai/gpt-image-1"
    existing_job = mm2_installer.heuristic_import(source, config=ModelRecordChanges(name="Existing"))
    mm2_installer.wait_for_job(existing_job, timeout=8)
    assert existing_job.status is InstallStatus.COMPLETED
    assert existing_job.config_out is not None
    existing = mm2_installer.record_store.get_model(existing_job.config_out.key)

    job = mm2_installer.heuristic_import(
        source,
        config=ModelRecordChanges(
            name="Must not replace",
            default_settings=MainModelDefaultSettings(weight_storage="nvfp4"),
        ),
    )
    mm2_installer.wait_for_job(job, timeout=8)

    assert job.status is InstallStatus.ERROR
    assert mm2_installer.record_store.get_model(existing.key) == existing


def test_external_install_preference_reports_unsupported_storage(mm2_installer) -> None:
    job = mm2_installer.heuristic_import(
        "external://openai/gpt-image-1",
        config=ModelRecordChanges(
            name="External with preference",
            default_settings=MainModelDefaultSettings(weight_storage="nvfp4"),
        ),
        weight_storage_if_supported=True,
    )
    mm2_installer.wait_for_job(job, timeout=8)

    assert job.status is InstallStatus.COMPLETED
    assert job.skipped_weight_storage == "nvfp4"


def test_recovery_removes_owned_raw_copy_checkpoint(mm2_installer, mm2_app_config) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    staging = scratch_root / "quantized_copy_71_abcdef12"
    staging.mkdir()
    (staging / "checkpoint-raw.safetensors").write_bytes(b"partial raw copy")
    (staging / ".invokeai_quantized_copy_owner").write_bytes(
        b"invokeai-quantized-copy-staging-v1\n71\ncheckpoint-raw.safetensors\n"
    )

    mm2_installer._recover_abandoned_quantized_copy_staging()

    assert not staging.exists()
