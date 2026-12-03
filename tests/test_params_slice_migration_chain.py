"""The legacy params slice's persisted-state migration steps form one unbroken chain.

Two branches can each add a step from the same version, and git merges them without a conflict. The
second step is then dead code: the first one already moved `_version` on, so the fields the second one
seeds are never added and the persisted slice fails to parse on upgrade.

This reads the TypeScript sources, because CI does not run the legacy frontend's tests.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.platform_independent

REPO_ROOT = Path(__file__).resolve().parents[1]
STORE = REPO_ROOT / "invokeai/frontend/webv1/src/features/controlLayers/store"


def _migration_steps() -> list[tuple[str, str]]:
    """`(from, to)` of every version step in `applyParamsVersionMigrations`, in source order."""
    source = (STORE / "paramsSlice.ts").read_text(encoding="utf-8")
    body = re.search(r"^export const applyParamsVersionMigrations\b.*?^};", source, re.DOTALL | re.MULTILINE)
    assert body is not None, "applyParamsVersionMigrations not found in paramsSlice.ts"
    guards = re.findall(r"state\._version === (\w+)", body[0])
    targets = re.findall(r"state\._version = (\w+)", body[0])
    assert len(guards) == len(targets), f"{len(guards)} version guards but {len(targets)} version assignments"
    return list(zip(guards, targets, strict=True))


def _schema_version() -> int:
    source = (STORE / "types.ts").read_text(encoding="utf-8")
    match = re.search(
        r"^export const zParamsState = z\.object\(\{\s*_version: z\.literal\((\d+)\)", source, re.MULTILINE
    )
    assert match is not None, "_version literal not found at the top of zParamsState in types.ts"
    return int(match[1])


def test_no_two_migration_steps_start_from_the_same_version() -> None:
    sources = [source for source, _ in _migration_steps()]
    duplicates = sorted({source for source in sources if sources.count(source) > 1})
    assert not duplicates, f"more than one migration step from _version {duplicates}: only the first one runs"


def test_the_migration_chain_ends_at_the_schema_version() -> None:
    version = _schema_version()
    # v0 blobs carry no `_version`, so the first step starts from `undefined`.
    expected = [("undefined", "1")] + [(str(n), str(n + 1)) for n in range(1, version)]
    assert _migration_steps() == expected, f"expected one step per version, in order, ending at _version {version}"
