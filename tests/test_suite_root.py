"""The suite works in a root of its own, whatever installation the environment names (set up in `tests/conftest.py`)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.shared.database.database import Database


def _contents(directory: Path) -> dict[str, bytes | None]:
    """Every file with its bytes and every folder below a directory."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes() if path.is_file() else None
        for path in directory.rglob("*")
    }


def test_the_default_config_stays_in_the_suite_root(mock_sqlite_database: Database) -> None:
    """Opens a migrated database as well: `test_a_run_leaves_the_installation_the_environment_names_unchanged` starts
    this test as its run."""
    config = InvokeAIAppConfig()
    directories = {name: getattr(config, name) for name in InvokeAIAppConfig.model_fields if name.endswith("_dir")}

    assert config.root_path.name.startswith("invokeai-test-root-")
    assert "models_dir" in directories
    assert [
        name for name, path in directories.items() if not (config.root_path / path).is_relative_to(config.root_path)
    ] == []


def test_a_run_leaves_the_installation_the_environment_names_unchanged(tmp_path: Path) -> None:
    # The root is settled while pytest loads the conftest, so it takes a pytest run of its own to set another one.
    # Both directories hold what migrations 11, 12 and 24 delete: old caches, core models, and empty folders.
    installation, models_elsewhere = tmp_path / "installation", tmp_path / "models_elsewhere"
    for models in (installation / "models", models_elsewhere):
        (models / "being_installed").mkdir(parents=True)
        for file in (".cache/a", ".convert_cache/a", "core/upscaling/a", "any/annotators/a", "installed/a"):
            (models / file).parent.mkdir(parents=True)
            (models / file).write_bytes(b"weights")
    before = _contents(tmp_path)

    inner_test = test_the_default_config_stays_in_the_suite_root.__name__
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", f"{__file__}::{inner_test}"],
        env={
            **os.environ,
            "INVOKEAI_ROOT": str(installation),
            "INVOKEAI_MODELS_DIR": str(models_elsewhere),
            "INVOKEAI_DB_URL": "mysql+pymysql://nobody@127.0.0.1:1/nothing",
            "INVOKEAI_LOG_HANDLERS": json.dumps([f"file={installation / 'invokeai.log'}"]),
        },
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert _contents(tmp_path) == before
    assert run.returncode == 0, run.stdout + run.stderr
