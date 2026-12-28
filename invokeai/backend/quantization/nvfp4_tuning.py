"""Offline-qualified choices for contiguous BF16 projections in the canonical NVFP4 layout."""

import functools
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Literal, NamedTuple

import torch

from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey
from invokeai.backend.quantization.torch_builds import is_linux_gb10_build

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
_GB10_STACK = StackFingerprint(
    system="Linux",
    machine="aarch64",
    gpu="NVIDIA GB10",
    capability=(12, 1),
    driver="580.178.04",
    cuda="13.0",
    torch_build="2.14.1+cu130",
    torch_commit="5c4886908584029761b579af026dcfb627c84070",
    triton_distribution="triton",
    triton_build="3.8.0",
    layout_revision=1,
)


def _installed_triton_build(distribution: str) -> str | None:
    try:
        return version(distribution)
    except (PackageNotFoundError, OSError):
        return None


def _release_profiles() -> dict[StageKind, dict[StackFingerprint, dict[Stage, tuple[Tile, ...]]]]:
    if (
        not is_linux_gb10_build()
        or torch.version.git_version != _GB10_STACK.torch_commit
        or _LAYOUT_REVISION != _GB10_STACK.layout_revision
        or _installed_triton_build(_GB10_STACK.triton_distribution) != _GB10_STACK.triton_build
    ):
        return {}

    # Independently rechecked offline, then observed on real LTX-2.5, Krea-2 and Z-Image Turbo forwards.
    square_tile = (128, 128, 128, 4, 3)
    singles = {
        ProjectionShape(320, 16384, 4096, 320, False, False): (128, 64, 256, 4, 2),
        ProjectionShape(4608, 6144, 6144, 4464, False, False): square_tile,
        ProjectionShape(4608, 16384, 6144, 2560, False, False): square_tile,
        ProjectionShape(4096, 3840, 3840, 2960, False, False): square_tile,
        ProjectionShape(4608, 3840, 3840, 2960, False, False): (128, 128, 128, 4, 2),
        ProjectionShape(4608, 10240, 3840, 4128, False, False): square_tile,
        ProjectionShape(4608, 3840, 10240, 3680, False, False): square_tile,
        ProjectionShape(16384, 3840, 3840, 2960, False, False): square_tile,
        ProjectionShape(16896, 3840, 3840, 2960, False, False): square_tile,
        ProjectionShape(16896, 10240, 3840, 4128, False, False): square_tile,
        ProjectionShape(16896, 3840, 10240, 3680, False, False): square_tile,
    }
    audio_9 = ProjectionShape(9, 2048, 2048, 9, True, False)
    audio_33 = ProjectionShape(34, 2048, 2048, 34, True, False)
    audio_text = ProjectionShape(1024, 2048, 2048, 912, True, False)
    video_cross = ProjectionShape(1920, 2048, 4096, 1760, True, False)
    video_self = ProjectionShape(1920, 4096, 4096, 1920, True, False)
    perturbed_order = (2, 0, 1)
    audio_cross_tile = (64, 64, 128, 4, 3)
    return {
        "single": {_GB10_STACK: {("single", (shape,), ()): (tile,) for shape, tile in singles.items()}},
        "group": {
            _GB10_STACK: {
                ("group", (audio_9,) * 3, ()): ((16, 128, 256, 4, 2),) * 3,
                ("group", (video_self,) * 3, ()): (square_tile,) * 3,
            }
        },
        "cross": {
            _GB10_STACK: {
                ("cross", (audio_9, audio_text, audio_text), perturbed_order): ((16, 128, 128, 4, 3),)
                + (square_tile,) * 2,
                ("cross", (audio_33, audio_text, audio_text), perturbed_order): (audio_cross_tile,)
                + ((64, 128, 128, 4, 3),) * 2,
                ("cross", (audio_33, video_cross, video_cross), perturbed_order): (audio_cross_tile,)
                + (square_tile,) * 2,
                ("cross", (video_cross, audio_33, audio_33), perturbed_order): (square_tile,) + (audio_cross_tile,) * 2,
            }
        },
    }


_PROFILES = _release_profiles()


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
    if (triton_build := _installed_triton_build(distribution)) is None:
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
