"""Offline-qualified choices for contiguous BF16 projections in the canonical NVFP4 layout."""

import functools
import platform
from importlib.metadata import PackageNotFoundError, version
from threading import Lock
from typing import Literal, NamedTuple

import torch

from invokeai.backend.quantization.nvfp4_capability import (
    _CapabilityKey,
    _device_identity,
    safe_nvfp4_execution_context,
)
from invokeai.backend.quantization.torch_builds import is_linux_gb10_build, is_windows_n1x_build
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger(__name__)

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
_N1X_STACK = StackFingerprint(
    system="Windows",
    machine="ARM64",
    gpu="NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
    capability=(12, 1),
    driver="621.47",
    cuda="13.4",
    torch_build="2.14.0+cu134",
    torch_commit="2b3ec34829036a65cd9d1398ea72a0167dc37470",
    triton_distribution="triton-windows",
    triton_build="3.8.0.post29",
    layout_revision=1,
)


def _installed_triton_build(distribution: str) -> str | None:
    try:
        return version(distribution)
    except (PackageNotFoundError, OSError):
        return None


def _n1x_bias_rounding() -> dict[tuple[int, int, int], bool] | None:
    if not is_windows_n1x_build():
        return None
    if (
        platform.machine() != _N1X_STACK.machine
        or torch.version.git_version != _N1X_STACK.torch_commit
        or _LAYOUT_REVISION != _N1X_STACK.layout_revision
        or _installed_triton_build(_N1X_STACK.triton_distribution) != _N1X_STACK.triton_build
    ):
        return {}

    # Match observed PyTorch bias rounding for the padded multiply dimensions, including tails.
    return {
        (16, 2048, 2048): True,
        (16, 2048, 8192): True,
        (16, 8192, 2048): True,
        (48, 2048, 2048): True,
        (48, 2048, 8192): True,
        (48, 8192, 2048): True,
        (112, 2048, 2048): True,
        (160, 2048, 4096): True,
        (320, 2048, 4096): True,
        (320, 4096, 2048): False,
        (320, 4096, 4096): True,
        (912, 2048, 2048): False,
        (1024, 4096, 4096): False,
        (1760, 2048, 4096): False,
        (1920, 4096, 2048): False,
        (1920, 4096, 4096): False,
    }


_N1X_BIAS_ROUNDING = _n1x_bias_rounding()


def separate_bias_rounding(padded_m: int, n: int, k: int) -> bool | None:
    """Select the bias epilogue for an admitted packed multiply, or decline an unmeasured N1X shape."""
    if _N1X_BIAS_ROUNDING is None:
        return False
    return _N1X_BIAS_ROUNDING.get((padded_m, n, k))


def _image_group_profiles() -> dict[Stage, tuple[Tile, ...]]:
    # Rechecked on both release stacks and observed on Z-Image Turbo and Krea-2 Turbo forwards.
    tile = (128, 128, 128, 4, 3)
    return {
        ("group", (ProjectionShape(rows, n, k, chunk_rows, False, False),) * count, ()): (tile,) * count
        for rows, n, k, chunk_rows, count in (
            (4096, 3840, 3840, 2960, 3),
            (4608, 3840, 3840, 2960, 3),
            (16384, 3840, 3840, 2960, 3),
            (16896, 3840, 3840, 2960, 3),
            (4608, 10240, 3840, 4128, 2),
            (16384, 10240, 3840, 4128, 2),
            (16896, 10240, 3840, 4128, 2),
            (4608, 1536, 6144, 1584, 2),
            (4608, 16384, 6144, 2560, 2),
        )
    }


_SQUARE_IMAGE_TILE = (128, 128, 128, 4, 3)
_GB10_QWEN_GROUP: Stage = ("group", (ProjectionShape(4096, 3072, 3072, 2144, True, True),) * 3, ())
_GB10_LTX_VIDEO_FF_OUT = ProjectionShape(1920, 4096, 16384, 1920, False, False)


def _calibrated_z_profiles(
    kind: Literal["single", "group"], signatures: tuple[tuple[int, int, int, int, int, Tile | None], ...]
) -> tuple[dict[Stage, tuple[Tile, ...]], dict[Stage, tuple[Tile, ...]]]:
    gb10: dict[Stage, tuple[Tile, ...]] = {}
    n1x: dict[Stage, tuple[Tile, ...]] = {}
    for rows, n, k, chunk_rows, count, n1x_tile in signatures:
        stage = (kind, (ProjectionShape(rows, n, k, chunk_rows, False, True),) * count, ())
        gb10[stage] = (_SQUARE_IMAGE_TILE,) * count
        if n1x_tile is not None:
            n1x[stage] = (n1x_tile,) * count
    return gb10, n1x


_GB10_CALIBRATED_Z_GROUPS, _N1X_CALIBRATED_Z_GROUPS = _calibrated_z_profiles(
    "group",
    (
        (4224, 3840, 3840, 2960, 3, _SQUARE_IMAGE_TILE),
        (4224, 10240, 3840, 4128, 2, (128, 128, 128, 4, 2)),
        (3200, 3840, 3840, 2960, 3, _SQUARE_IMAGE_TILE),
        (3200, 10240, 3840, 3200, 2, _SQUARE_IMAGE_TILE),
    ),
)
_GB10_CALIBRATED_Z_SINGLES, _N1X_CALIBRATED_Z_SINGLES = _calibrated_z_profiles(
    "single",
    (
        (4224, 3840, 3840, 2960, 1, _SQUARE_IMAGE_TILE),
        (4224, 10240, 3840, 4128, 1, (128, 128, 128, 4, 2)),
        (4224, 3840, 10240, 3680, 1, (64, 128, 128, 4, 3)),
        (3200, 3840, 3840, 2960, 1, _SQUARE_IMAGE_TILE),
        (3200, 10240, 3840, 3200, 1, None),
        (3200, 3840, 10240, 3200, 1, _SQUARE_IMAGE_TILE),
    ),
)


def _n1x_release_profiles() -> dict[StageKind, dict[StackFingerprint, dict[Stage, tuple[Tile, ...]]]]:
    if not _N1X_BIAS_ROUNDING:
        return {}

    # Successful dispatches from the paired 9- and 33-frame LTX-2.5 comparisons.
    audio_9 = ProjectionShape(9, 2048, 2048, 9, True, False)
    video_9 = ProjectionShape(320, 2048, 4096, 320, True, False)
    video_ff_out = ProjectionShape(320, 4096, 16384, 320, False, False)
    audio = ProjectionShape(34, 2048, 2048, 34, True, False)
    text = ProjectionShape(1024, 2048, 2048, 912, True, False)
    video = ProjectionShape(1920, 2048, 4096, 1760, True, False)
    perturbed_order = (2, 0, 1)
    audio_tile = (32, 128, 128, 4, 2)
    short_audio_tile = (16, 64, 128, 4, 2)
    short_video_tile = (64, 128, 128, 4, 3)
    square_tile = (128, 128, 128, 4, 3)
    return {
        "single": {
            _N1X_STACK: {
                ("single", (video_ff_out,), ()): ((128, 64, 256, 4, 2),),
                **_N1X_CALIBRATED_Z_SINGLES,
            }
        },
        "group": {
            _N1X_STACK: {
                ("group", (audio,) * 3, ()): (audio_tile,) * 3,
                **_image_group_profiles(),
                **_N1X_CALIBRATED_Z_GROUPS,
            }
        },
        "cross": {
            _N1X_STACK: {
                ("cross", (audio_9, video_9, video_9), perturbed_order): (
                    audio_tile,
                    short_video_tile,
                    short_video_tile,
                ),
                ("cross", (audio_9, text, text), perturbed_order): (short_audio_tile, square_tile, square_tile),
                ("cross", (video_9, audio_9, audio_9), perturbed_order): (
                    short_video_tile,
                    short_audio_tile,
                    short_audio_tile,
                ),
                ("cross", (audio, text, text), perturbed_order): ((64, 128, 128, 4, 3), square_tile, square_tile),
                ("cross", (audio, video, video), perturbed_order): ((64, 64, 128, 4, 3), square_tile, square_tile),
                ("cross", (video, audio, audio), perturbed_order): ((128, 128, 128, 4, 2), audio_tile, audio_tile),
            }
        },
    }


def _rtx50_release_profiles() -> dict[StageKind, dict[StackFingerprint, dict[Stage, tuple[Tile, ...]]]]:
    system, machine = platform.system(), platform.machine()
    if system == "Linux" and machine == "x86_64":
        drivers = ("620.70.06", "620.85.02")
        distribution, triton_build = "triton", "3.8.0"
    elif system == "Windows" and machine in {"AMD64", "x86_64"}:
        drivers = ("621.47",)
        distribution, triton_build = "triton-windows", "3.8.0.post29"
    else:
        return {}

    cuda, torch_build, torch_commit, layout_revision = (
        "13.0",
        "2.14.1+cu130",
        "5c4886908584029761b579af026dcfb627c84070",
        1,
    )
    if (
        not safe_nvfp4_execution_context()
        or str(torch.__version__) != torch_build
        or torch.version.cuda != cuda
        or torch.version.git_version != torch_commit
        or _LAYOUT_REVISION != layout_revision
        or _installed_triton_build(distribution) != triton_build
    ):
        return {}

    # These Z-Image Turbo software-packed tile vectors passed both screening seeds on all three RTX 50 stacks.
    single: dict[Stage, tuple[Tile, ...]] = {
        ("single", (ProjectionShape(16896, 10240, 3840, 4128, False, False),), ()): (_SQUARE_IMAGE_TILE,),
    }
    groups: dict[Stage, tuple[Tile, ...]] = {
        ("group", (ProjectionShape(rows, n, 3840, chunk_rows, False, calibrated),) * count, ()): (tile,) * count
        for rows, n, chunk_rows, calibrated, count, tile in (
            (4608, 10240, 4128, False, 2, _SQUARE_IMAGE_TILE),
            (16896, 10240, 4128, False, 2, _SQUARE_IMAGE_TILE),
            (16384, 10240, 4128, False, 2, _SQUARE_IMAGE_TILE),
            (4224, 3840, 2960, True, 3, (128, 128, 128, 4, 2)),
            (4224, 10240, 4128, True, 2, _SQUARE_IMAGE_TILE),
        )
    }
    # Match exact desktop names so Laptop GPUs and other SM 12.0 devices do not inherit these profiles.
    stacks = [
        StackFingerprint(
            system,
            machine,
            f"NVIDIA GeForce RTX {model}",
            (12, 0),
            driver,
            cuda,
            torch_build,
            torch_commit,
            distribution,
            triton_build,
            layout_revision,
        )
        for model in ("5050", "5060", "5060 Ti", "5070", "5070 Ti", "5080", "5090", "5090 D", "5090 D v2")
        for driver in drivers
    ]
    return {"single": dict.fromkeys(stacks, single), "group": dict.fromkeys(stacks, groups)}


def _release_profiles() -> dict[StageKind, dict[StackFingerprint, dict[Stage, tuple[Tile, ...]]]]:
    if is_windows_n1x_build():
        return _n1x_release_profiles()
    if not is_linux_gb10_build():
        return _rtx50_release_profiles()
    if (
        torch.version.git_version != _GB10_STACK.torch_commit
        or _LAYOUT_REVISION != _GB10_STACK.layout_revision
        or _installed_triton_build(_GB10_STACK.triton_distribution) != _GB10_STACK.triton_build
    ):
        return {}

    # Independently rechecked offline, then observed on real model forwards.
    square_tile = (128, 128, 128, 4, 3)
    singles = {
        ProjectionShape(320, 16384, 4096, 320, False, False): (128, 64, 256, 4, 2),
        _GB10_LTX_VIDEO_FF_OUT: square_tile,
        ProjectionShape(512, 12288, 4096, 512, False, False): (64, 128, 128, 4, 3),  # Qwen3 and Qwen3-VL 8B MLP
        ProjectionShape(4096, 3072, 3072, 2144, True, True): square_tile,  # Qwen-Image calibrated projections
        ProjectionShape(4096, 12288, 3072, 3856, True, True): square_tile,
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
    audio_18 = ProjectionShape(18, 2048, 2048, 18, True, False)
    audio_33 = ProjectionShape(34, 2048, 2048, 34, True, False)
    audio_text = ProjectionShape(1024, 2048, 2048, 912, True, False)
    video_cross = ProjectionShape(1920, 2048, 4096, 1760, True, False)
    video_self = ProjectionShape(1920, 4096, 4096, 1920, True, False)
    image_refiner_ff = ProjectionShape(4096, 10240, 3840, 4096, False, False)
    perturbed_order = (2, 0, 1)
    audio_cross_tile = (64, 64, 128, 4, 3)
    return {
        "single": {
            _GB10_STACK: {("single", (shape,), ()): (tile,) for shape, tile in singles.items()}
            | _GB10_CALIBRATED_Z_SINGLES
        },
        "group": {
            _GB10_STACK: {
                ("group", (audio_9,) * 3, ()): ((16, 128, 256, 4, 2),) * 3,
                ("group", (audio_18,) * 3, ()): ((128, 64, 256, 4, 2),) * 3,
                ("group", (audio_text,) * 2, ()): ((64, 128, 128, 4, 3),) * 2,
                ("group", (video_self,) * 3, ()): (square_tile,) * 3,
                ("group", (image_refiner_ff,) * 2, ()): (square_tile,) * 2,
                _GB10_QWEN_GROUP: (square_tile,) * 3,
                **_image_group_profiles(),
                **_GB10_CALIBRATED_Z_GROUPS,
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


_RELEASE_PROFILES = _release_profiles()
_PROFILES = _RELEASE_PROFILES
_logged_unmatched_release_stacks: set[StackFingerprint] = set()
_unmatched_release_stacks_lock = Lock()

# Both screening seeds and paired model forwards qualified these guarded native packing variants.
_GB10_NATIVE_PACK_PROFILES: dict[Stage, tuple[Tile, ...]] = (
    {
        (kind, (ProjectionShape(rows, n, k, chunk_rows, False, False),) * count, ()): (_SQUARE_IMAGE_TILE,) * count
        for kind, rows, n, k, chunk_rows, count in (
            ("single", 4608, 6144, 6144, 4464, 1),  # Krea-2 attention output
            ("group", 4608, 1536, 6144, 1584, 2),  # Krea-2 K/V
            ("single", 4608, 3840, 10240, 3680, 1),  # Z-Image joint feed-forward output
            ("group", 4608, 3840, 3840, 2960, 3),  # Z-Image joint Q/K/V
            ("single", 16384, 3840, 3840, 2960, 1),  # Z-Image image-refiner attention output
            ("single", 16896, 3840, 3840, 2960, 1),
            ("single", 16896, 3840, 10240, 3680, 1),
            ("group", 16896, 3840, 3840, 2960, 3),
            ("group", 16896, 10240, 3840, 4128, 2),  # Z-Image joint w1/w3
            ("group", 16384, 3840, 3840, 2960, 3),  # Z-Image image-refiner Q/K/V
        )
    }
    | _GB10_CALIBRATED_Z_GROUPS
    | _GB10_CALIBRATED_Z_SINGLES
    | {("single", (_GB10_LTX_VIDEO_FF_OUT,), ()): (_SQUARE_IMAGE_TILE,), _GB10_QWEN_GROUP: (_SQUARE_IMAGE_TILE,) * 3}
)
_N1X_NATIVE_PACK_PROFILES = _N1X_CALIBRATED_Z_GROUPS | _N1X_CALIBRATED_Z_SINGLES


def _uses_native_packing(context: _CapabilityKey, stage: Stage, tiles: tuple[Tile, ...]) -> bool:
    # Offline tile screening replaces the profile table and keeps the software packer as its control.
    if _PROFILES is not _RELEASE_PROFILES:
        return False
    if _GB10_NATIVE_PACK_PROFILES.get(stage) == tiles and stack_fingerprint(context) == _GB10_STACK:
        return True
    return _N1X_NATIVE_PACK_PROFILES.get(stage) == tiles and stack_fingerprint(context) == _N1X_STACK


def has_image_group_stage(device: torch.device, projections: tuple[ProjectionShape, ...]) -> bool:
    """Check group shape and static device identity before live NVFP4 admission."""
    if (by_stack := _PROFILES.get("group")) is None:
        return False
    stage = ("group", projections, ())
    if _PROFILES is _RELEASE_PROFILES:
        # Release stacks for the current build share one stage dictionary.
        profile = next(iter(by_stack.values()), None)
        return bool(profile and stage in profile and _device_fingerprint(device) in by_stack)
    return any(profile.get(stage) and stack == _device_fingerprint(device) for stack, profile in by_stack.items())


def has_calibrated_qwen_group() -> bool:
    """Check the loaded profile table before installing the Qwen-Image processor."""
    return _GB10_QWEN_GROUP in _PROFILES.get("group", {}).get(_GB10_STACK, {})


def has_triton_profiles(stage: StageKind, *, context: _CapabilityKey | None = None) -> bool:
    if (by_stack := _PROFILES.get(stage)) is None:
        return False
    if context is None:
        return True
    fingerprint = stack_fingerprint(context)
    if fingerprint in by_stack:
        return True
    if fingerprint is not None and _PROFILES is _RELEASE_PROFILES:
        _log_unmatched_release_stack(fingerprint)
    return False


def _log_unmatched_release_stack(fingerprint: StackFingerprint) -> None:
    with _unmatched_release_stacks_lock:
        if fingerprint in _logged_unmatched_release_stacks or any(
            fingerprint in by_stack for by_stack in _RELEASE_PROFILES.values()
        ):
            return
        _logged_unmatched_release_stacks.add(fingerprint)
    logger.info(
        f"No shipped NVFP4 Triton profile matches {fingerprint.gpu} with compute capability "
        f"{fingerprint.capability} and driver {fingerprint.driver}. "
        "Profiles require an exact stack match. Eligible NVFP4 projections use protected PyTorch."
    )


@functools.lru_cache(maxsize=32)
def stack_fingerprint(context: _CapabilityKey) -> StackFingerprint | None:
    """Describe a qualified stack without importing Triton or querying the driver again."""
    return _stack_fingerprint(context.build, context.runtime, context.identity, context.capability, context.driver)


@functools.lru_cache(maxsize=32)
def _device_fingerprint(device: torch.device) -> StackFingerprint | None:
    # Device, driver and installed build are process-static. Stream admission is checked by the caller.
    return _stack_fingerprint(str(torch.__version__), torch.version.cuda, *_device_identity(device))


def _stack_fingerprint(
    build: str,
    runtime: str | None,
    identity: tuple[str, str] | None,
    capability: tuple[int, int] | None,
    driver: str | None,
) -> StackFingerprint | None:
    if not (identity and capability and driver and runtime and torch.version.git_version):
        return None
    system = platform.system()
    distribution = "triton-windows" if system == "Windows" else "triton"
    if (triton_build := _installed_triton_build(distribution)) is None:
        return None
    return StackFingerprint(
        system,
        platform.machine(),
        identity[0],
        capability,
        driver,
        runtime,
        build,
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
