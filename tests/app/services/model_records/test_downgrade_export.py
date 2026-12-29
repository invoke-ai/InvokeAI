import hashlib
import json
import locale
import logging
from pathlib import Path

import pytest
import yaml

from invokeai.app.services.config.config_default import InvokeAIAppConfig, load_and_migrate_config
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.system_prompt_records.system_prompt_records_common import SystemPromptWithoutId
from invokeai.backend.model_manager.configs.default_settings import WEIGHT_STORAGE_VALUES, MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_SD1_Config
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelSourceType,
    ModelType,
    ModelVariantType,
    SchedulerPredictionType,
)
from scripts.export_model_records_for_downgrade import export_downgrade
from tests.fixtures.sqlite_database import create_mock_sqlite_database


def _main_record(key: str, selector: str | None, *, fp8_storage: bool | None = None) -> Main_Checkpoint_SD1_Config:
    return Main_Checkpoint_SD1_Config(
        key=key,
        path=f"/tmp/{key}.safetensors",
        name=key,
        format=ModelFormat.Checkpoint,
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        config_path="/tmp/config.yaml",
        variant=ModelVariantType.Normal,
        hash=f"hash-{key}",
        file_size=1024,
        source=f"/tmp/{key}.safetensors",
        source_type=ModelSourceType.Path,
        prediction_type=SchedulerPredictionType.Epsilon,
        default_settings=MainModelDefaultSettings(weight_storage=selector, fp8_storage=fp8_storage),
    )


@pytest.fixture
def source_files(tmp_path: Path) -> tuple[Path, Path, dict[str, dict]]:
    database_path = tmp_path / "source" / "invokeai.db"
    database_path.parent.mkdir()
    config_path = tmp_path / "source" / "invokeai.yaml"
    config_path.write_text(
        "models_dir: ./models\nfp8_compute: true\nnvfp4_compute: true\nreserve_vram_gb: 2\n", encoding="utf-8"
    )
    db = create_mock_sqlite_database(
        InvokeAIAppConfig(db_dir=database_path.parent), logging.getLogger("downgrade-test")
    )
    records = {
        "dense": _main_record("dense", "dense", fp8_storage=True),
        "scaled": _main_record("scaled", "fp8_invokeai"),
        "scaled-old": _main_record("scaled-old", "fp8_invokeai"),
        "int8": _main_record("int8", "int8"),
        "nvfp4": _main_record("nvfp4", "nvfp4"),
        "fp8": _main_record("fp8", "fp8"),
        "default": _main_record("default", "default", fp8_storage=True),
        "legacy": _main_record("legacy", None, fp8_storage=True),
        "legacy-null": _main_record("legacy-null", None, fp8_storage=True),
    }
    expected: dict[str, dict] = {}
    with db.queries.transaction() as q:
        for key, record in records.items():
            value = record.model_dump(mode="json")
            if key == "legacy-null":
                value["default_settings"]["weight_storage"] = None
            if key == "scaled-old":
                # Written by earlier builds, read raw by the export script.
                value["default_settings"]["weight_storage"] = "fp8_scaled"
            expected[key] = value
            q.models.insert(key, json.dumps(value, separators=(",", ":")))
        q.system_prompts.insert(
            "keep-this-prompt", SystemPromptWithoutId(name="Keep", content="Unrelated data"), "system", True
        )
    db.dispose()
    return database_path, config_path, expected


def _source_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_database_snapshot(path: Path) -> dict[str, bytes]:
    return {
        candidate.name: candidate.read_bytes()
        for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm"), Path(f"{path}-journal"))
        if candidate.exists()
    }


def _read_records(path: Path) -> dict[str, dict]:
    db = Database.open_sqlite(path, logging.getLogger("downgrade-test"))
    try:
        with db.queries.transaction(read_only=True) as q:
            encoded = q.models.search(
                name=None,
                base=None,
                model_type=None,
                model_format=None,
                order_by="name",
                descending=False,
            )
            return {record["key"]: record for record in (json.loads(row) for row in encoded)}
    finally:
        db.dispose()


def test_pre_selector_export_removes_selector_and_only_incompatible_yaml_key(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]]
) -> None:
    database_path, config_path, expected = source_files
    source_db_snapshot = _source_database_snapshot(database_path)
    output = tmp_path / "old-export"

    summary = export_downgrade(database_path, config_path, output)

    assert summary.record_count == len(expected)
    assert {loss.key for loss in summary.losses} == {"dense", "scaled", "scaled-old", "int8", "nvfp4", "default"}
    assert {(loss.key, loss.original, loss.exported) for loss in summary.losses} == {
        ("dense", "dense", "default"),
        ("scaled", "fp8_invokeai", "default"),
        ("scaled-old", "fp8_scaled", "default"),
        ("int8", "int8", "Default"),
        ("nvfp4", "nvfp4", "Default"),
        ("default", "explicit default", "unset selector"),
    }
    assert "nvfp4_compute" in summary.config_removed
    exported = _read_records(output / "invokeai.db")
    assert set(exported) == set(expected)
    assert all("weight_storage" not in record.get("default_settings", {}) for record in exported.values())
    assert exported["fp8"]["default_settings"]["fp8_storage"] is True
    assert exported["legacy"]["default_settings"]["fp8_storage"] is True
    assert exported["legacy-null"]["default_settings"]["fp8_storage"] is True
    for key in ("dense", "scaled", "scaled-old", "int8", "nvfp4", "default"):
        assert exported[key]["default_settings"]["fp8_storage"] is None
    assert _read_records(output / "invokeai.db.backup") == expected

    yaml_text = (output / "invokeai.yaml").read_text(encoding="utf-8")
    assert "nvfp4_compute" not in yaml_text
    config = yaml.safe_load(yaml_text)
    assert config == {"models_dir": "./models", "fp8_compute": True, "reserve_vram_gb": 2}
    assert (output / "invokeai.yaml.backup").read_bytes() == config_path.read_bytes()
    assert _source_database_snapshot(database_path) == source_db_snapshot
    assert {path.name for path in output.iterdir()} == {
        "downgrade-report.txt",
        "invokeai.db",
        "invokeai.db.backup",
        "invokeai.yaml",
        "invokeai.yaml.backup",
    }


def test_legacy_only_record_does_not_claim_older_loader_behavior(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]], capsys: pytest.CaptureFixture[str]
) -> None:
    database_path, config_path, _ = source_files
    db = Database.open_sqlite(database_path, logging.getLogger("downgrade-test"))
    try:
        with db.queries.transaction() as q:
            for key in ("dense", "scaled", "scaled-old", "int8", "nvfp4", "fp8", "default"):
                assert q.models.delete(key)
    finally:
        db.dispose()

    summary = export_downgrade(database_path, config_path, tmp_path / "legacy-export", dry_run=True)

    report = capsys.readouterr().out
    assert summary.losses == ()
    assert "No model storage behavior losses were identified." in report
    assert "No model storage behavior changes were required." not in report
    assert "memory" not in report.lower()


def test_lossless_fp8_selector_translation_does_not_claim_no_selector_changes(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]]
) -> None:
    database_path, config_path, _ = source_files
    db = Database.open_sqlite(database_path, logging.getLogger("downgrade-test"))
    try:
        with db.queries.transaction() as q:
            for key in ("dense", "scaled", "scaled-old", "int8", "nvfp4", "default", "legacy", "legacy-null"):
                assert q.models.delete(key)
    finally:
        db.dispose()

    output = tmp_path / "lossless-fp8-export"
    summary = export_downgrade(database_path, config_path, output)

    report = (output / "downgrade-report.txt").read_text(encoding="utf-8")
    exported = _read_records(output / "invokeai.db")["fp8"]["default_settings"]
    assert summary.changed_records == 1
    assert summary.losses == ()
    assert exported["fp8_storage"] is True
    assert "Model records changed: 1" in report
    assert "No model storage behavior losses were identified." in report


@pytest.mark.parametrize("encoding", ["cp1252", "utf-8"])
def test_exported_yaml_preserves_unicode_for_invoke_config_reader(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]], monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    database_path, config_path, _ = source_files
    config_path.write_text("schema_version: '4.0.3'\nmodels_dir: ./caf\u00e9\nnvfp4_compute: true\n", encoding=encoding)
    monkeypatch.setattr(locale, "getpreferredencoding", lambda: encoding)

    export_downgrade(database_path, config_path, tmp_path / f"unicode-{encoding}")
    output = tmp_path / f"unicode-{encoding}"
    loaded = load_and_migrate_config(output / "invokeai.yaml")

    assert loaded.models_dir == Path("./caf\u00e9")
    assert (output / "invokeai.yaml.backup").read_bytes() == config_path.read_bytes()


def test_dry_run_reports_changes_without_publishing_or_changing_sources(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]], capsys: pytest.CaptureFixture[str]
) -> None:
    database_path, config_path, _ = source_files
    db_snapshot = _source_database_snapshot(database_path)
    config_digest = _source_digest(config_path)
    output = tmp_path / "dry-run"

    summary = export_downgrade(database_path, config_path, output, dry_run=True)

    captured = capsys.readouterr()
    assert "Behavior changes in this export:" in captured.out
    assert "nvfp4_compute" in captured.out
    assert "No output files were published." in captured.out
    assert summary.changed_records == 8
    assert not output.exists()
    assert not list(tmp_path.glob(".dry-run.stage-*"))
    assert _source_database_snapshot(database_path) == db_snapshot
    assert _source_digest(config_path) == config_digest


def test_existing_output_path_is_refused_without_changing_anything(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]]
) -> None:
    database_path, config_path, _ = source_files
    output = tmp_path / "occupied"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    source_db_snapshot = _source_database_snapshot(database_path)
    source_config = config_path.read_bytes()

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        export_downgrade(database_path, config_path, output)

    assert marker.read_text(encoding="utf-8") == "keep"
    assert _source_database_snapshot(database_path) == source_db_snapshot
    assert config_path.read_bytes() == source_config


def test_invalid_selector_fails_before_export_and_keeps_source_unchanged(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]]
) -> None:
    database_path, config_path, _ = source_files
    db = Database.open_sqlite(database_path, logging.getLogger("downgrade-test"))
    try:
        raw = json.loads(db.queries.models.get("dense"))
        raw["default_settings"]["weight_storage"] = "unknown-token"
        raw["description"] = {"private": "invalid-input"}
        with db.queries.transaction() as q:
            assert q.models.save("dense", json.dumps(raw))
    finally:
        db.dispose()
    source_db_snapshot = _source_database_snapshot(database_path)
    source_config = config_path.read_bytes()
    output = tmp_path / "invalid-export"

    with pytest.raises(ValueError, match="unknown weight_storage") as error:
        export_downgrade(database_path, config_path, output)

    assert "unknown-token" not in str(error.value)
    assert not output.exists()
    assert _source_database_snapshot(database_path) == source_db_snapshot
    assert config_path.read_bytes() == source_config


def test_export_preserves_and_reports_an_invalid_record_without_a_selector(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]], capsys: pytest.CaptureFixture[str]
) -> None:
    database_path, config_path, expected = source_files
    invalid = {**expected["legacy"], "description": {"private": "invalid-input"}}
    encoded = json.dumps(invalid, indent=2)
    logger = logging.getLogger("downgrade-test")
    db = Database.open_sqlite(database_path, logger)
    try:
        assert db.queries.models.save("legacy", encoded)
    finally:
        db.dispose()
    source_snapshot = _source_database_snapshot(database_path)
    output = tmp_path / "export-with-invalid-record"

    dry_run = export_downgrade(database_path, config_path, output, dry_run=True)

    assert not output.exists()
    assert dry_run.invalid_record_keys == ("legacy",)
    dry_run_report = capsys.readouterr().out
    assert "'legacy' has an invalid model configuration" in dry_run_report
    assert "invalid-input" not in dry_run_report

    summary = export_downgrade(database_path, config_path, output)

    assert summary == dry_run
    exported = _read_records(output / "invokeai.db")
    assert set(exported) == set(expected)
    assert exported["fp8"]["default_settings"]["fp8_storage"] is True
    assert "weight_storage" not in exported["fp8"]["default_settings"]
    for filename in ("invokeai.db", "invokeai.db.backup"):
        db = Database.open_sqlite(output / filename, logger)
        try:
            assert db.queries.models.get("legacy") == encoded
        finally:
            db.dispose()
    assert _source_database_snapshot(database_path) == source_snapshot
    report = (output / "downgrade-report.txt").read_text(encoding="utf-8")
    assert "'legacy' has an invalid model configuration" in report
    assert "invalid-input" not in report


def test_export_refuses_a_record_that_remains_invalid_after_selector_conversion(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]]
) -> None:
    database_path, config_path, expected = source_files
    invalid = {**expected["dense"], "description": {"private": "invalid-input"}}
    db = Database.open_sqlite(database_path, logging.getLogger("downgrade-test"))
    try:
        assert db.queries.models.save("dense", json.dumps(invalid))
    finally:
        db.dispose()
    source_snapshot = _source_database_snapshot(database_path)
    output = tmp_path / "export-with-invalid-conversion"

    with pytest.raises(ValueError, match="Model 'dense' is invalid after storage settings conversion") as error:
        export_downgrade(database_path, config_path, output)

    assert "invalid-input" not in str(error.value)
    assert not output.exists()
    assert not list(tmp_path.glob(".export-with-invalid-conversion.stage-*"))
    assert _source_database_snapshot(database_path) == source_snapshot


def test_database_symlink_snapshot_includes_committed_wal_changes(
    tmp_path: Path, source_files: tuple[Path, Path, dict[str, dict]]
) -> None:
    database_path, config_path, expected = source_files
    symlink_path = tmp_path / "invokeai-alias.db"
    try:
        symlink_path.symlink_to(database_path)
    except (NotImplementedError, OSError) as error:
        pytest.skip(f"This filesystem cannot create a database symlink: {error}")

    source_db = Database.open_sqlite(database_path, logging.getLogger("downgrade-test"))
    try:
        main_file_before_delete = database_path.read_bytes()
        with source_db.queries.transaction() as q:
            assert q.models.delete("legacy")
        assert source_db.queries.models.get("legacy") is None
        assert database_path.read_bytes() == main_file_before_delete
        wal_path = Path(f"{database_path}-wal")
        assert wal_path.is_file() and wal_path.stat().st_size > 0
        source_snapshot = _source_database_snapshot(database_path)
        output = tmp_path / "symlink-export"

        summary = export_downgrade(symlink_path, config_path, output)

        expected_keys = set(expected) - {"legacy"}
        assert summary.record_count == len(expected_keys)
        assert set(_read_records(output / "invokeai.db.backup")) == expected_keys
        assert set(_read_records(output / "invokeai.db")) == expected_keys
        assert _source_database_snapshot(database_path) == source_snapshot
        assert source_db.queries.models.get("legacy") is None
    finally:
        source_db.dispose()


@pytest.mark.parametrize("storage", WEIGHT_STORAGE_VALUES)
def test_every_current_weight_storage_value_exports(tmp_path: Path, storage: str) -> None:
    """A storage value added without a downgrade rule stops the export instead of exporting with a wrong note."""
    database_path = tmp_path / "source" / "invokeai.db"
    database_path.parent.mkdir()
    config_path = tmp_path / "source" / "invokeai.yaml"
    config_path.write_text("models_dir: ./models\n", encoding="utf-8")
    db = create_mock_sqlite_database(
        InvokeAIAppConfig(db_dir=database_path.parent), logging.getLogger("downgrade-test")
    )
    with db.queries.transaction() as q:
        record = _main_record("model", storage).model_dump(mode="json")
        q.models.insert("model", json.dumps(record, separators=(",", ":")))
    db.dispose()

    export_downgrade(database_path, config_path, tmp_path / "export")

    exported = _read_records(tmp_path / "export" / "invokeai.db")["model"]["default_settings"]
    assert "weight_storage" not in exported
    assert exported["fp8_storage"] is (True if storage == "fp8" else None)
