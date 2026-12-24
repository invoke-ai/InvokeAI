"""Every read of a shard index's `weight_map` goes through `read_shard_index_weight_map`.

The shard names in an index are untrusted file content; the helper is the one place that refuses names that would
leave the model folder. A reader that parses `weight_map` itself skips that check, so this fails on any module other
than the helper's that names the key. Modelled on tests/backend/architectures/test_layering.py: one assertion listing
every violation, and self-tests proving the checker catches things, since an AST walker with a bug stays green.
"""

import ast
from collections.abc import Iterable
from pathlib import Path

import pytest

pytestmark = pytest.mark.platform_independent

REPO_ROOT = Path(__file__).parents[3]
OWNER = "invokeai/backend/model_manager/model_on_disk.py"

# Vendored third-party trees, mirroring [tool.ruff] exclude, plus the frontend.
EXCLUDED = (
    "invokeai/backend/image_util/mlsd",
    "invokeai/backend/image_util/normal_bae",
    "invokeai/backend/image_util/pidi",
    "invokeai/backend/image_util/imwatermark",
    "invokeai/frontend",
)


def _violations(path: str, source: str) -> list[str]:
    if path == OWNER:
        return []
    return [
        f"{path}:{node.lineno} names 'weight_map'; read a shard index with read_shard_index_weight_map"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and node.value == "weight_map"
    ]


def _production_files() -> Iterable[tuple[str, str]]:
    for p in sorted((REPO_ROOT / "invokeai").rglob("*.py")):
        path = p.relative_to(REPO_ROOT).as_posix()
        if path.startswith(EXCLUDED):
            continue
        yield path, p.read_text(encoding="utf-8")


def test_the_walk_reaches_the_owner_and_a_reader() -> None:
    paths = {path for path, _ in _production_files()}
    assert OWNER in paths
    assert "invokeai/backend/model_manager/load/model_loaders/wan.py" in paths


def test_no_module_reads_weight_map_itself() -> None:
    violations = [v for path, source in _production_files() for v in _violations(path, source)]
    assert not violations, "\n" + "\n".join(violations)


def test_catches_a_subscript_read() -> None:
    assert _violations("invokeai/x.py", 'names = index["weight_map"].values()\n')


def test_catches_a_get_read() -> None:
    assert _violations("invokeai/x.py", 'names = index.get("weight_map")\n')


def test_allows_the_owner_and_unrelated_code() -> None:
    assert not _violations(OWNER, 'index.get("weight_map")\n')
    assert not _violations("invokeai/x.py", 'index["metadata"]\n')
