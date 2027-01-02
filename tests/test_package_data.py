"""Runtime packages and vendored backend data ship in the wheel.

Vendored tokenizers and configs are read from the installed package, so a file that
`[tool.setuptools.package-data]` does not match is absent from a wheel install: the loader raises
`FileNotFoundError`, or -- for a tokenizer missing only its vocabulary -- encodes every prompt to
nothing. A source checkout has every file, so nothing but this test notices.
"""

import tomllib
from fnmatch import fnmatch
from pathlib import Path
from shutil import copyfile, copytree

from setuptools.config.expand import find_packages

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND = REPO_ROOT / "invokeai" / "backend"
EXTERNAL_CATALOG = REPO_ROOT / "invokeai" / "app" / "services" / "external_generation" / "catalog"
DATA_SUFFIXES = (".json", ".json.gz")


with open(REPO_ROOT / "pyproject.toml", "rb") as f:
    SETUPTOOLS = tomllib.load(f)["tool"]["setuptools"]


def test_wheel_discovery_includes_mcp_server(tmp_path: Path) -> None:
    # Limit setuptools' recursive scan to the real MCP package, avoiding frontend dependencies and other worktrees.
    copytree(REPO_ROOT / "invokeai/mcp", tmp_path / "invokeai/mcp")
    copyfile(REPO_ROOT / "invokeai/__init__.py", tmp_path / "invokeai/__init__.py")
    packages = find_packages(root_dir=tmp_path, **SETUPTOOLS["packages"]["find"])
    assert "invokeai.mcp" in packages


def _is_shipped(path: Path, package_data: dict[str, list[str]]) -> bool:
    """True if a package-data glob of `path`'s package, or of any package above it, matches it."""
    relative = path.relative_to(REPO_ROOT)
    parts = relative.parts
    for depth in range(len(parts) - 1, 0, -1):
        package = ".".join(parts[:depth])
        member = "/".join(parts[depth:])
        for pattern in package_data.get(package, []):
            # setuptools globs: `**` spans directories, `*` stays within one.
            if fnmatch(member, pattern) and (pattern.count("/") == member.count("/") or "**" in pattern):
                return True
    return False


def test_every_vendored_backend_data_file_is_package_data() -> None:
    package_data = SETUPTOOLS["package-data"]
    vendored = [
        p for p in BACKEND.rglob("*") if p.is_file() and p.name.endswith(DATA_SUFFIXES) and "__pycache__" not in p.parts
    ]
    assert vendored, "found no vendored data files -- the scan is broken"

    missing = sorted(str(p.relative_to(REPO_ROOT)) for p in vendored if not _is_shipped(p, package_data))
    assert not missing, "not matched by [tool.setuptools.package-data] in pyproject.toml:\n  " + "\n  ".join(missing)


def test_every_external_catalog_file_is_package_data() -> None:
    """The external model catalog is read from the installed package at startup; a wheel without it has no external
    models, and nothing but the startup log says so."""
    catalog_files = list(EXTERNAL_CATALOG.glob("*.json"))
    assert catalog_files, "found no catalog files -- the scan is broken"

    package_data = SETUPTOOLS["package-data"]
    missing = sorted(str(p.relative_to(REPO_ROOT)) for p in catalog_files if not _is_shipped(p, package_data))
    assert not missing, "not matched by [tool.setuptools.package-data] in pyproject.toml:\n  " + "\n  ".join(missing)
