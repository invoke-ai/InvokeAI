"""Process-wide owner for torch's ``allow_fp16_accumulation`` matmul flag.

With the flag on, cuBLAS accumulates float16 matmuls in float16 instead of float32, which is faster on NVIDIA GPUs whose
float16 accumulate rate is higher than their float32 one. The flag is process-global, not thread-local, and InvokeAI
runs one worker thread per GPU, so a window cannot just set and restore it: two overlapping windows would restore each
other's value. :func:`fp16_accumulation_scope` therefore counts the open windows. The first one saves the flag's
previous value and turns it on, the last one to close restores that value.

Only the windows that opt in turn it on, and only around an SD1/SDXL model that runs in float16 on an NVIDIA GPU. ROCm
builds are left alone: measured on an RX 9060 XT, the flag changes neither the result nor the time there. Work in the
same process that runs concurrently with such a window (another session, a prompt-expansion model) accumulates in
float16 as well while it lasts; the flag cannot be scoped any narrower.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from invokeai.backend.model_manager.taxonomy import BaseModelType

# SD2 is not measured, and its float16 UNet is prone to NaN already.
FP16_ACCUMULATION_BASES = frozenset(
    {BaseModelType.StableDiffusion1, BaseModelType.StableDiffusionXL, BaseModelType.StableDiffusionXLRefiner}
)

_lock = threading.Lock()
_open_windows = 0
_saved_value = False


@contextmanager
def fp16_accumulation_scope(
    enabled: bool, base: BaseModelType, dtype: torch.dtype, device: torch.device
) -> Iterator[None]:
    """Accumulate float16 matmuls in float16 inside the block, process-wide.

    A no-op unless ``enabled``, the model's ``base`` is SD1, SDXL or the SDXL refiner, it computes in float16
    (``dtype``) on a CUDA device, and the torch build is CUDA's, not ROCm's (which reports its devices as ``cuda`` too).
    """
    if not (
        enabled
        and base in FP16_ACCUMULATION_BASES
        and dtype == torch.float16
        and device.type == "cuda"
        and torch.version.hip is None
    ):
        yield
        return

    global _open_windows, _saved_value
    matmul = torch.backends.cuda.matmul
    with _lock:
        if _open_windows == 0:
            _saved_value = matmul.allow_fp16_accumulation
            matmul.allow_fp16_accumulation = True
        _open_windows += 1
    try:
        yield
    finally:
        with _lock:
            _open_windows -= 1
            if _open_windows == 0:
                matmul.allow_fp16_accumulation = _saved_value
