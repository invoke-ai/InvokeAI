"""The artist-engram flag of MOSS-Image checkpoints installed before the field existed."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from sqlalchemy import select

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.models import models
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import MigrationBase
from tests.fixtures.migration_state import build_application_migrations, migrate_to_before, run_migrations

MIGRATION_ID = "2026_12_23_add_moss_image_artist_engrams"
VOCAB = json.dumps({"version": 1, "artists": ["by wlop"]})


@pytest.fixture
def migrations(tmp_path: Path) -> list[MigrationBase]:
    return build_application_migrations(tmp_path)


def _record(path: str, **fields: Any) -> dict[str, Any]:
    return {
        "type": "main",
        "base": "moss-image",
        "format": "checkpoint",
        "name": Path(path).stem,
        "path": path,
        "hash": "x",
        "source": path,
        "source_type": "path",
        "file_size": 1,
        **fields,
    }


def _insert(database: Database, records: dict[str, dict[str, Any]]) -> None:
    with database.begin(write=True) as conn:
        for model_id, config in records.items():
            conn.execute(models.insert().values(id=model_id, config=json.dumps(config)))


def _flags(database: Database) -> dict[str, Any]:
    with database.begin(write=False) as conn:
        rows = conn.execute(select(models.c.id, models.c.config)).all()
    return {model_id: json.loads(config).get("has_artist_engrams") for model_id, config in rows}


def _checkpoint(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None) -> str:
    save_file(tensors, path, metadata=metadata)
    return str(path)


def test_checkpoints_get_the_flag_their_header_decides(
    empty_database: Database, migrations: list[MigrationBase], tmp_path: Path
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"not safetensors")
    weight = torch.zeros(1, 1, 4096, dtype=torch.float16)
    table_key = {"engram.tensor_key": "moss_engrams.weight"}
    (tmp_path / "models").mkdir()
    _checkpoint(
        tmp_path / "models" / "named.safetensors",
        {"layers.0.x": torch.zeros(1), "engrams": weight},
        {"vocab_json": VOCAB, "engram.tensor_key": "engrams"},
    )
    _insert(
        empty_database,
        {
            "tard": _record(
                _checkpoint(
                    tmp_path / "tard.safetensors",
                    {"layers.0.x": torch.zeros(1), "moss_engrams.weight": weight},
                    {"vocab_json": VOCAB, **table_key},
                )
            ),
            # Relative paths resolve against the models directory, as the record service resolves them.
            "relative": _record("named.safetensors"),
            "plain": _record(_checkpoint(tmp_path / "plain.safetensors", {"layers.0.x": torch.zeros(1)}, None)),
            "no-names": _record(
                _checkpoint(
                    tmp_path / "no-names.safetensors", {"moss_engrams.weight": weight}, {"engram.tensor_key": "x"}
                )
            ),
            "no-table": _record(
                _checkpoint(tmp_path / "no-table.safetensors", {"layers.0.x": torch.zeros(1)}, {"vocab_json": VOCAB})
            ),
            "malformed": _record(
                _checkpoint(
                    tmp_path / "malformed.safetensors",
                    {"moss_engrams.weight": torch.zeros(1, 1, 4, dtype=torch.float16)},
                    {"vocab_json": VOCAB},
                )
            ),
            "rows-mismatch": _record(
                _checkpoint(
                    tmp_path / "rows.safetensors",
                    {"moss_engrams.weight": torch.zeros(2, 1, 4096, dtype=torch.float16)},
                    {"vocab_json": VOCAB},
                )
            ),
            "flat": _record(
                _checkpoint(
                    tmp_path / "flat.safetensors",
                    {"moss_engrams.weight": torch.zeros(4096, dtype=torch.float16)},
                    {"vocab_json": VOCAB},
                )
            ),
            "zero-tokens": _record(
                _checkpoint(
                    tmp_path / "zero-tokens.safetensors",
                    {"moss_engrams.weight": torch.zeros(1, 0, 4096, dtype=torch.float16)},
                    {"vocab_json": VOCAB},
                )
            ),
            "bad-vocab": _record(
                _checkpoint(tmp_path / "bad-vocab.safetensors", {"moss_engrams.weight": weight}, {"vocab_json": "[1]"})
            ),
            "missing": _record(str(tmp_path / "gone.safetensors")),
            "not-safetensors": _record(str(junk)),
        },
    )

    assert run_migrations(empty_database, migrations)

    assert _flags(empty_database) == {
        "tard": True,
        "relative": True,
        "plain": False,
        "no-names": False,
        "no-table": False,
        "malformed": False,
        "rows-mismatch": False,
        "flat": False,
        "zero-tokens": False,
        "bad-vocab": False,
        "missing": False,
        "not-safetensors": False,
    }


def test_recorded_flags_and_other_models_are_left_alone(
    empty_database: Database, migrations: list[MigrationBase], tmp_path: Path
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    tard = _checkpoint(
        tmp_path / "tard.safetensors",
        {"moss_engrams.weight": torch.zeros(1, 1, 4096, dtype=torch.float16)},
        {"vocab_json": VOCAB},
    )
    _insert(
        empty_database,
        {
            # A recorded flag is the identification's word, not the file's.
            "recorded": _record(tard, has_artist_engrams=False),
            "gguf": _record(tard + ".gguf", format="gguf_quantized"),
            "other-base": _record(tard + ".other", base="anima"),
            "lora": _record(tard + ".lora", type="lora"),
        },
    )

    assert run_migrations(empty_database, migrations)

    assert _flags(empty_database) == {"recorded": False, "gguf": None, "other-base": None, "lora": None}
