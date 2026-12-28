"""Offline-qualified choices for contiguous BF16 projections in the canonical NVFP4 layout."""

import functools
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Literal, NamedTuple

import torch

from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey

Tile = tuple[int, int, int, int, int]  # M, N, K, warps, stages
StageKind = Literal["single", "group", "cross"]


class ProjectionShape(NamedTuple):
    rows: int
    n: int
    k: int
    chunk_rows: int  # min(rows, workspace chunk size); together these determine the tail
    bias: bool
    calibrated: bool


Stage = tuple[StageKind, tuple[ProjectionShape, ...], tuple[int, ...]]


class StackFingerprint(NamedTuple):
    system: str
    machine: str
    gpu: str
    capability: tuple[int, int]
    driver: str
    cuda: str
    torch_build: str
    torch_commit: str
    triton_distribution: str
    triton_build: str
    layout_revision: int


# Bump when the kernels, strategy, partition, or canonical BF16/32x4x4 layout contract changes.
_LAYOUT_REVISION = 1
# Generated offline only. A stage entry covers the ordered projections, including every chunk and tail.
_PROFILES: dict[StageKind, dict[StackFingerprint, dict[Stage, tuple[Tile, ...]]]] = {}


def has_triton_profiles(stage: StageKind, *, context: _CapabilityKey | None = None) -> bool:
    if (by_stack := _PROFILES.get(stage)) is None:
        return False
    return context is None or stack_fingerprint(context) in by_stack


@functools.lru_cache(maxsize=32)
def stack_fingerprint(context: _CapabilityKey) -> StackFingerprint | None:
    """Describe a qualified stack without importing Triton or querying the driver again."""
    if not (
        context.identity and context.capability and context.driver and context.runtime and torch.version.git_version
    ):
        return None
    system = platform.system()
    distribution = "triton-windows" if system == "Windows" else "triton"
    try:
        triton_build = version(distribution)
    except (PackageNotFoundError, OSError):
        return None
    return StackFingerprint(
        system,
        platform.machine(),
        context.identity[0],
        context.capability,
        context.driver,
        context.runtime,
        context.build,
        torch.version.git_version,
        distribution,
        triton_build,
        _LAYOUT_REVISION,
    )


def has_triton_stage(stage: Stage) -> bool:
    """Reject unprofiled stages before consulting live device qualification."""
    by_stack = _PROFILES.get(stage[0])
    return by_stack is not None and any(stage in profile for profile in by_stack.values())


def select_triton_tiles(
    context: _CapabilityKey, stage: StageKind, projections: tuple[ProjectionShape, ...], *, order: tuple[int, ...] = ()
) -> tuple[Tile, ...] | None:
    """Select one tile per ordered projection after the caller's live eligibility checks."""
    if (by_stack := _PROFILES.get(stage)) is None:
        return None
    fingerprint = stack_fingerprint(context)
    if fingerprint is not None and (profile := by_stack.get(fingerprint)) is not None:
        return profile.get((stage, projections, order))
    return None
