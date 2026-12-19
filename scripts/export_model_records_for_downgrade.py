#!/usr/bin/env python3
"""Create an offline, copy-only model-record export for an older InvokeAI build.

The source database is never opened by SQLite. InvokeAI must be stopped while this script copies the database and its
SQLite sidecars. It makes a consistent SQLite backup from those staged copies, transforms only the staged export, and
publishes the finished directory atomically without replacing an existing path.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from invokeai.app.services.shared.database.database import Database
from invokeai.app.util.no_replace import rename_noreplace
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory

Target = Literal["phase1", "pre-selector"]
PHASE1_CHOICES = {"default", "fp8", "int8", "nvfp4"}
NEW_CHOICES = {"dense", "fp8_scaled"}
LEGACY_FP8 = "fp8"
LOGGER = logging.getLogger("InvokeAI.DowngradeExport")


@dataclass(frozen=True)
class Loss:
    key: str
    original: str
    exported: str
    behavior: str


@dataclass(frozen=True)
class ExportSummary:
    target: Target
    record_count: int
    changed_records: int
    config_removed: tuple[str, ...]
    losses: tuple[Loss, ...]


def _file_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _snapshot_database(source: Path, destination: Path) -> None:
    """Copy the offline SQLite files and refuse a source that changed while being copied."""
    with source.open("rb") as source_file:
        header = source_file.read(16)
    if header != b"SQLite format 3\x00":
        raise ValueError(f"{source} is not a SQLite database")

    sidecars = [Path(f"{source}-wal"), Path(f"{source}-shm"), Path(f"{source}-journal")]
    present_sidecars = tuple(path for path in sidecars if path.is_file())
    files = [source, *present_sidecars]
    before = {path: _file_signature(path) for path in files}
    destination.mkdir()
    for path in files:
        shutil.copy2(path, destination / path.name)
    after = {path: _file_signature(path) for path in files}
    if before != after or present_sidecars != tuple(path for path in sidecars if path.is_file()):
        raise RuntimeError("The source database changed during the snapshot. Stop InvokeAI and retry.")
    for path in files:
        copied = destination / path.name
        if copied.stat().st_size != before[path][2]:
            raise RuntimeError("The source database snapshot is incomplete. Stop InvokeAI and retry.")


def _read_records(database: Database) -> dict[str, dict[str, Any]]:
    with database.queries.transaction(read_only=True) as q:
        raw_rows = q.models.search(
            name=None,
            base=None,
            model_type=None,
            model_format=None,
            order_by="name",
            descending=False,
        )
        records: dict[str, dict[str, Any]] = {}
        for encoded in raw_rows:
            value = json.loads(encoded)
            key = value.get("key")
            if not isinstance(key, str) or not key:
                raise ValueError("A model record has no valid key")
            if key in records:
                raise ValueError(f"The model key {key!r} appears more than once")
            if q.models.get(key) != encoded:
                raise ValueError(f"The database row for model {key!r} does not match its stored record key")
            records[key] = value
    return records


def _settings(record: dict[str, Any]) -> dict[str, Any] | None:
    value = record.get("default_settings")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"Model {record.get('key')!r} has invalid default_settings")
    return value


def _downgrade_record(record: dict[str, Any], target: Target) -> tuple[dict[str, Any], tuple[Loss, ...]]:
    result = json.loads(json.dumps(record))
    settings = _settings(result)
    if settings is None or "weight_storage" not in settings:
        return result, ()

    key = str(result["key"])
    choice = settings.get("weight_storage")
    if choice is not None and (not isinstance(choice, str) or choice not in PHASE1_CHOICES | NEW_CHOICES):
        raise ValueError(f"Model {key!r} has an unknown weight_storage value {choice!r}")

    losses: list[Loss] = []
    if choice in NEW_CHOICES:
        settings["weight_storage"] = "default"
        behavior = (
            "The target cannot force dense weights. Its Default loader may retain or re-pack checkpoint FP8 weights, "
            "so memory use or output can differ. The legacy lossy FP8 cast was not selected."
            if choice == "dense"
            else "The target cannot retain scaled FP8 storage. Default may dequantize weights and use more memory; "
            "the legacy lossy FP8 cast was not selected."
        )
        losses.append(Loss(key, choice, "default", behavior))
        choice = "default"

    if target == "phase1":
        settings["weight_storage"] = choice
        ModelConfigFactory.from_dict(result)
        if choice is not None and choice not in PHASE1_CHOICES:
            raise ValueError(f"Model {key!r} cannot be represented by the Phase 1 selector")
        return result, tuple(losses)

    if choice in {"int8", "nvfp4"}:
        losses.append(
            Loss(
                key,
                str(choice),
                "Default",
                "The pre-selector target cannot request this representation. Default may expand weights and use "
                "more memory.",
            )
        )
    elif choice == "default":
        losses.append(
            Loss(
                key,
                "explicit default",
                "unset selector",
                "The pre-selector target cannot retain the explicit Default override. The exported legacy switch is "
                "cleared so the reset keeps Default behavior.",
            )
        )

    # In the pre-selector schema, fp8_storage is the only storage control. Convert the selector before removing it so
    # an explicit Default does not accidentally inherit a stale legacy True value.
    if "weight_storage" in settings:
        if choice is None:
            settings["fp8_storage"] = True if settings.get("fp8_storage") is True else None
        else:
            settings["fp8_storage"] = True if choice == LEGACY_FP8 else None
        del settings["weight_storage"]

    ModelConfigFactory.from_dict(result)
    if "weight_storage" in settings:
        raise ValueError(f"Model {key!r} still contains a selector for the pre-selector target")
    return result, tuple(losses)


def _validate_target(records: dict[str, dict[str, Any]], target: Target) -> None:
    """Validate all records through the current config factory and the target's selector schema contract."""
    for key, record in records.items():
        ModelConfigFactory.from_dict(record)
        settings = _settings(record)
        if settings is None:
            continue
        if target == "phase1":
            choice = settings.get("weight_storage")
            if choice is not None and choice not in PHASE1_CHOICES:
                raise ValueError(f"Model {key!r} has a selector the Phase 1 schema does not accept: {choice!r}")
        elif "weight_storage" in settings:
            raise ValueError(f"Model {key!r} contains weight_storage, which the pre-selector schema forbids")


def _config_copy(source: Path, backup: Path, destination: Path, target: Target) -> tuple[str, ...]:
    before = _file_signature(source)
    original_text = source.read_text(encoding="utf-8")
    if before != _file_signature(source):
        raise RuntimeError("The InvokeAI YAML configuration changed while being read. Stop InvokeAI and retry.")
    shutil.copy2(source, backup)
    if backup.read_text(encoding="utf-8") != original_text or before != _file_signature(source):
        raise RuntimeError("The InvokeAI YAML configuration changed during the backup. Stop InvokeAI and retry.")
    original = yaml.safe_load(original_text)
    if original is None:
        original = {}
    if not isinstance(original, dict):
        raise ValueError("The InvokeAI YAML configuration must contain a mapping")
    if target == "phase1" or "nvfp4_compute" not in original:
        shutil.copy2(backup, destination)
        return ()

    adjusted = dict(original)
    del adjusted["nvfp4_compute"]
    destination.write_text(yaml.safe_dump(adjusted, sort_keys=False, allow_unicode=True), encoding="utf-8")
    reread = yaml.safe_load(destination.read_text(encoding="utf-8")) or {}
    expected = dict(original)
    del expected["nvfp4_compute"]
    if reread != expected:
        raise ValueError("The copied YAML configuration did not preserve its unrelated settings")
    return ("nvfp4_compute",)


def _build_report(summary: ExportSummary, *, dry_run: bool) -> str:
    lines = [
        f"InvokeAI model-record downgrade export to {summary.target}",
        "Source files were not modified.",
        f"Model records validated: {summary.record_count}",
        f"Model records changed: {summary.changed_records}",
    ]
    lines.append(
        "Dry-run only. No output files were published."
        if dry_run
        else "The export includes original database and YAML backups."
    )
    if summary.config_removed:
        lines.append("YAML settings removed: " + ", ".join(summary.config_removed))
    if summary.losses:
        lines.extend(("", "Behavior changes in this export:"))
        for loss in summary.losses:
            lines.append(f"- {loss.key}: {loss.original} -> {loss.exported}. {loss.behavior}")
    else:
        lines.extend(("", "No model storage behavior changes were required."))
    return "\n".join(lines) + "\n"


def export_downgrade(
    database_path: Path,
    config_path: Path,
    output_dir: Path,
    target: Target,
    *,
    dry_run: bool = False,
) -> ExportSummary:
    """Plan or publish an older-compatible export without opening either source file for modification."""
    database_path = database_path.expanduser().resolve(strict=True)
    config_path = config_path.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().absolute()
    if target not in ("phase1", "pre-selector"):
        raise ValueError(f"Unsupported target {target!r}")
    if not database_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("Both the SQLite database and InvokeAI YAML configuration must exist")
    if not output_dir.parent.is_dir():
        raise FileNotFoundError(f"The output parent directory does not exist: {output_dir.parent}")
    if os.path.lexists(output_dir):
        raise FileExistsError(f"Refusing to replace the existing output path {output_dir}")
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage-", dir=output_dir.parent))
    try:
        snapshot_dir = stage / "snapshot"
        _snapshot_database(database_path, snapshot_dir)
        snapshot_path = snapshot_dir / database_path.name
        backup_path = stage / "invokeai.db.backup"
        snapshot_db = Database.open_sqlite(snapshot_path, LOGGER)
        try:
            snapshot_db.backup(backup_path)
            source_records = _read_records(snapshot_db)
        finally:
            snapshot_db.dispose()
        backup_db = Database.open_sqlite(backup_path, LOGGER)
        try:
            if set(_read_records(backup_db)) != set(source_records):
                raise ValueError("The database backup does not contain the exact source model key set")
        finally:
            backup_db.dispose()

        transformed: dict[str, dict[str, Any]] = {}
        losses: list[Loss] = []
        for key, record in source_records.items():
            downgraded, record_losses = _downgrade_record(record, target)
            transformed[key] = downgraded
            losses.extend(record_losses)
        _validate_target(transformed, target)
        changed_records = sum(transformed[key] != source_records[key] for key in source_records)

        output_config = stage / "invokeai.yaml"
        config_backup = stage / "invokeai.yaml.backup"
        removed = _config_copy(config_path, config_backup, output_config, target)
        summary = ExportSummary(target, len(source_records), changed_records, removed, tuple(losses))
        report = _build_report(summary, dry_run=dry_run)

        if dry_run:
            print(report, end="")
            shutil.rmtree(stage)
            return summary

        working_path = stage / "invokeai.db"
        shutil.copy2(backup_path, working_path)
        working_db = Database.open_sqlite(working_path, LOGGER)
        try:
            with working_db.queries.transaction() as q:
                for key, record in transformed.items():
                    if record == source_records[key]:
                        continue
                    if not q.models.save(key, json.dumps(record, ensure_ascii=False, separators=(",", ":"))):
                        raise ValueError(f"The staged export lost model {key!r} during its transaction")
            exported_records = _read_records(working_db)
            if set(exported_records) != set(source_records):
                raise ValueError("The staged export changed the exact model key set")
            if exported_records != transformed:
                raise ValueError("The staged export records differ from the validated downgrade plan")
            _validate_target(exported_records, target)
        finally:
            working_db.dispose()

        (stage / "downgrade-report.txt").write_text(report, encoding="utf-8")
        shutil.rmtree(snapshot_dir)
        if os.path.lexists(output_dir):
            raise FileExistsError(f"Refusing to replace the existing output path {output_dir}")
        rename_noreplace(stage, output_dir)
        print(report, end="")
        print(f"Export written to {output_dir}")
        return summary
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True, help="Path to the stopped instance's invokeai.db")
    parser.add_argument("--config", type=Path, required=True, help="Path to its invokeai.yaml")
    parser.add_argument("--output", type=Path, required=True, help="New directory to create for the export")
    parser.add_argument("--target", choices=("phase1", "pre-selector"), required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without publishing output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    args = _parse_args(argv)
    try:
        export_downgrade(args.database, args.config, args.output, args.target, dry_run=args.dry_run)
        return 0
    except Exception as error:
        print(f"Export refused: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
