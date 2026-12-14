"""The legacy params slice's persisted-state migration steps form one unbroken chain.

Two branches can each add a step from the same version, and git can merge them without a conflict. The
second step is then dead code, because the first one already moved `_version` on, so any data it
transforms is silently left as it was. (A key it only seeds is backfilled by `repairParamsState`.) A
chain that stops short of the schema's `_version` still fails the parse at the end of `migrate`.

This reads the TypeScript sources, because CI does not run the legacy frontend's tests.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.platform_independent

REPO_ROOT = Path(__file__).resolve().parents[1]
STORE = REPO_ROOT / "invokeai/frontend/webv1/src/features/controlLayers/store"


def _strip_comments(source: str) -> str:
    """`source` without `//` and `/* */` comments. String literals are matched so they are kept whole."""
    token = r"""('(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*"|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*.*?\*/"""
    return re.sub(token, lambda match: match[1] or " ", source, flags=re.DOTALL)


def _migration_steps() -> list[tuple[str, str]]:
    """`(from, to)` of every version step in `applyParamsVersionMigrations`, in source order."""
    source = (STORE / "paramsSlice.ts").read_text(encoding="utf-8")
    body = re.search(r"^export const applyParamsVersionMigrations\b.*?^};", source, re.DOTALL | re.MULTILINE)
    assert body is not None, "applyParamsVersionMigrations not found in paramsSlice.ts"
    # Splitting on a captured group gives [preamble, guard, step, guard, step, ...].
    parts = re.split(r"state\._version === (\w+)", _strip_comments(body[0]))
    assert not re.search(r"state\._version\s*=", parts[0]), (
        "preamble before first migration guard contains a _version assignment"
    )
    steps = []
    for guard, step in zip(parts[1::2], parts[2::2], strict=True):
        # A repeated, identical assignment is harmless: a conflict resolved by keeping both sides.
        targets = set(re.findall(r"state\._version = (\w+)", step))
        assert len(targets) == 1, (
            f"the step from _version {guard} must assign exactly one new version, found {sorted(targets)}"
        )
        steps.append((guard, targets.pop()))
    return steps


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
