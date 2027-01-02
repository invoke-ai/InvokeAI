"""Expected desktop RTX 50 dispatch for Z-Image validation with real weights."""

import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization.nvfp4_tuning import ProjectionShape, StackFingerprint
from invokeai.backend.util.devices import TorchDevice
from scripts.benchmark_nvfp4 import _benchmark_fingerprint

STAGES: dict[str, tuning.Stage] = {
    "z-image-2048-joint-text512-ff-in": ("single", (ProjectionShape(16896, 10240, 3840, 4128, False, False),), ()),
    "z-image-1024-joint-text512-w1-w3": ("group", (ProjectionShape(4608, 10240, 3840, 4128, False, False),) * 2, ()),
    "z-image-2048-joint-text512-w1-w3": ("group", (ProjectionShape(16896, 10240, 3840, 4128, False, False),) * 2, ()),
    "z-image-2048-image-refiner-w1-w3": ("group", (ProjectionShape(16384, 10240, 3840, 4128, False, False),) * 2, ()),
    "trace-001": ("group", (ProjectionShape(4224, 3840, 3840, 2960, False, True),) * 3, ()),
    "trace-002": ("group", (ProjectionShape(4224, 10240, 3840, 4128, False, True),) * 2, ()),
}


def require_stack(device: torch.device) -> StackFingerprint:
    """Require a desktop RTX 50 release stack and successful live native NVFP4 admission."""
    if not matmul.is_nvfp4_compute_enabled():
        raise RuntimeError("Enable native NVFP4 compute before validating desktop RTX 50 profiles")
    if device.type != "cuda" or not caps.safe_nvfp4_execution_context():
        raise RuntimeError(f"Native NVFP4 is unavailable on {device} with torch {torch.__version__}")
    if not tuning.has_triton_profiles("group"):
        raise RuntimeError("No desktop RTX 50 release profiles are loaded for this software stack")
    device = TorchDevice.normalize(device)
    context = caps._capability_key_for(device, torch.bfloat16)
    stack = tuning.stack_fingerprint(context)
    if stack is None or stack.capability != (12, 0) or not tuning.has_triton_profiles("group", context=context):
        raise RuntimeError(
            f"Expected a supported desktop RTX 50 release stack. Found {stack!r} ({context.concurrency_mode})"
        )
    for name, (stage, shapes, order) in STAGES.items():
        if tuning.select_triton_tiles(context, stage, shapes, order=order) is None:
            raise RuntimeError(f"Release NVFP4 profile for {name} is unavailable on {stack.gpu}")
    if _benchmark_fingerprint(device) != stack:
        raise RuntimeError(f"Native NVFP4 qualification failed on {device}")
    return stack
