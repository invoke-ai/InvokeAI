"""Temporary desktop RTX 50 profiles for Z-Image validation with real weights.

Remove this override once every candidate on each screened stack has a release tuning entry
or a recorded rejection from checkpoint validation. Benchmark shipped profiles through the
release selector.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization.nvfp4_tuning import ProjectionShape, StackFingerprint
from invokeai.backend.util.devices import TorchDevice
from scripts.benchmark_nvfp4 import _benchmark_fingerprint

_LINUX_5080 = StackFingerprint(
    system="Linux",
    machine="x86_64",
    gpu="NVIDIA GeForce RTX 5080",
    capability=(12, 0),
    driver="620.70.06",
    cuda="13.0",
    torch_build="2.14.1+cu130",
    torch_commit="5c4886908584029761b579af026dcfb627c84070",
    triton_distribution="triton",
    triton_build="3.8.0",
    layout_revision=1,
)
_LINUX_5090 = _LINUX_5080._replace(gpu="NVIDIA GeForce RTX 5090", driver="620.85.02")
_WINDOWS_5090 = _LINUX_5090._replace(
    system="Windows",
    machine="AMD64",
    driver="621.47",
    triton_distribution="triton-windows",
    triton_build="3.8.0.post29",
)
_STACKS = (_LINUX_5080, _LINUX_5090, _WINDOWS_5090)

# The complete ordered tile vectors passed both synthetic seeds on all three stacks.
STAGES: dict[str, tuning.Stage] = {
    "z-image-2048-joint-text512-ff-in": ("single", (ProjectionShape(16896, 10240, 3840, 4128, False, False),), ()),
    "z-image-1024-joint-text512-w1-w3": ("group", (ProjectionShape(4608, 10240, 3840, 4128, False, False),) * 2, ()),
    "z-image-2048-joint-text512-w1-w3": ("group", (ProjectionShape(16896, 10240, 3840, 4128, False, False),) * 2, ()),
    "z-image-2048-image-refiner-w1-w3": ("group", (ProjectionShape(16384, 10240, 3840, 4128, False, False),) * 2, ()),
    "trace-001": ("group", (ProjectionShape(4224, 3840, 3840, 2960, False, True),) * 3, ()),
    "trace-002": ("group", (ProjectionShape(4224, 10240, 3840, 4128, False, True),) * 2, ()),
}


def require_stack(device: torch.device) -> tuning.StackFingerprint:
    """Require an exact screened stack and successful live native NVFP4 admission."""
    if not matmul.is_nvfp4_compute_enabled():
        raise RuntimeError("Enable native NVFP4 compute before validating desktop RTX 50 profiles")
    if device.type != "cuda" or not caps.safe_nvfp4_execution_context():
        raise RuntimeError(f"Native NVFP4 is unavailable on {device} with torch {torch.__version__}")
    device = TorchDevice.normalize(device)
    context = caps._capability_key_for(device, torch.bfloat16)
    stack = tuning.stack_fingerprint(context)
    if stack is None or stack not in _STACKS:
        raise RuntimeError(
            f"Expected an exact screened desktop RTX 50 stack. Found {stack!r} ({context.concurrency_mode})"
        )
    if _benchmark_fingerprint(device) != stack:
        raise RuntimeError(f"Native NVFP4 qualification failed on {device}")
    return stack


@contextmanager
def candidate_profiles(stack: tuning.StackFingerprint, *, single_only: bool = False) -> Iterator[None]:
    """Select the screened software-packed profiles while running an isolated benchmark arm."""
    if stack not in _STACKS:
        raise RuntimeError(f"Expected an exact screened desktop RTX 50 stack. Found {stack!r}")
    profiles: dict[tuning.StageKind, dict[StackFingerprint, dict[tuning.Stage, tuple[tuning.Tile, ...]]]] = {}
    for name, stage in STAGES.items():
        kind, projections, _ = stage
        if single_only and kind != "single":
            continue
        tile = (128, 128, 128, 4, 2 if name == "trace-001" else 3)
        profiles.setdefault(kind, {stack: {}})[stack][stage] = (tile,) * len(projections)
    with patch.object(tuning, "_PROFILES", profiles):
        yield
