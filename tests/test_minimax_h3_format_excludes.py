"""`ruff format` skips the vendored MiniMax-H3 files and nothing else in their package.

The vendored files are kept identical to upstream (see `invokeai/backend/minimax_h3/__init__.py`), while
the first-party modules beside them must stay formatted. A directory or glob exclude could silently exempt
both, so `[tool.ruff.format].exclude` may only list literal files, and the top-level `[tool.ruff]`
excludes must not hide any module in the package.
"""

import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "invokeai/backend/minimax_h3"
VENDORED = {
    f"{PACKAGE}/{name}"
    for name in (
        "autoencoder_kl_minimax_h3.py",
        "autoencoder_kl_minimax_h3_audio.py",
        "packing.py",
        "scheduling_minimax_h3.py",
        "transformer_minimax_h3.py",
    )
}


def _format_excludes() -> list[str]:
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["tool"]["ruff"]["format"]["exclude"]


@pytest.mark.platform_independent
def test_each_format_exclude_is_a_literal_file() -> None:
    # Not modelling ruff's glob syntax: any pattern, directory or `./` spelling is rejected outright.
    not_literal = [
        entry
        for entry in _format_excludes()
        if entry != PurePosixPath(entry).as_posix() or ".." in entry.split("/") or not (REPO_ROOT / entry).is_file()
    ]
    assert not not_literal, f"list each excluded file by its path from the repository root: {not_literal}"


@pytest.mark.platform_independent
def test_only_the_vendored_files_in_the_package_are_excluded_from_formatting() -> None:
    assert {entry for entry in _format_excludes() if entry.startswith(f"{PACKAGE}/")} == VENDORED


def test_no_module_in_the_package_is_hidden_from_ruff() -> None:
    # Ask ruff which files it finds, so that top-level `exclude` / `extend-exclude` follow its own rules.
    # It must search from "." because a path named on the command line bypasses the excludes.
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--show-files", "--no-cache", "."],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    found = {Path(line).resolve() for line in result.stdout.splitlines()}
    hidden = sorted(p.name for p in (REPO_ROOT / PACKAGE).rglob("*.py") if p.resolve() not in found)
    assert not hidden, f"excluded from ruff altogether: {hidden}"
