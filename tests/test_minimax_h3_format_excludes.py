"""`ruff format` skips the vendored MiniMax-H3 files and nothing else in their package.

The vendored files are kept identical to upstream (see `invokeai/backend/minimax_h3/__init__.py`), while
the first-party modules beside them must stay formatted. A directory glob would silently exempt both.
"""

import tomllib
from fnmatch import fnmatch
from pathlib import Path

import pytest

pytestmark = pytest.mark.platform_independent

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


def _is_excluded(path: str, pattern: str) -> bool:
    """True if `pattern` names the file, its basename, or a directory above it."""
    parts = path.split("/")
    candidates = parts + ["/".join(parts[:depth]) for depth in range(2, len(parts) + 1)]
    return any(fnmatch(candidate, pattern.rstrip("/")) for candidate in candidates)


def test_each_vendored_file_is_excluded_by_name() -> None:
    assert VENDORED <= set(_format_excludes())


def test_no_other_module_in_the_package_is_excluded() -> None:
    excludes = _format_excludes()
    modules = [p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / PACKAGE).rglob("*.py")]
    excluded = {module for module in modules if any(_is_excluded(module, pattern) for pattern in excludes)}
    assert excluded == VENDORED
