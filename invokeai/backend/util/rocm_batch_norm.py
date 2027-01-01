"""Keep BatchNorm off MIOpen on Windows + ROCm.

MIOpen compiles its BatchNorm kernels at run time, and on Windows that fails with "'type_traits' file not found"
(https://github.com/ROCm/TheRock/issues/9206). Models that go through `torch.nn.functional` get torch's own GPU kernel
instead. TorchScript archives call `torch.batch_norm` directly and can't be redirected: run those on the CPU (see
`LaMaInfillInvocation`).
"""

import sys

import torch
import torch.nn.functional as F

_SENTINEL = "_invokeai_rocm_batch_norm"


def miopen_batch_norm_is_broken() -> bool:
    """Whether this process runs the ROCm build of torch on Windows, where MIOpen can't compile BatchNorm."""
    return sys.platform == "win32" and torch.version.hip is not None


def install_rocm_batch_norm_workaround() -> None:
    """Rebind `torch.nn.functional.batch_norm` so GPU inference skips MIOpen. Idempotent; a no-op on other platforms.

    `torch.batch_norm` ignores its `cudnn_enabled` argument (seen in torch 2.13) and reads only
    `torch.backends.cudnn.enabled`, which is process-global and would also move convolutions off MIOpen. Calling the
    native kernel by name avoids both. Training and empty inputs keep torch's function.
    """
    original = F.batch_norm
    if not miopen_batch_norm_is_broken() or getattr(original, _SENTINEL, False):
        return

    def batch_norm(
        input: torch.Tensor,
        running_mean: torch.Tensor | None,
        running_var: torch.Tensor | None,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        training: bool = False,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        if training or input.device.type != "cuda" or input.numel() == 0:
            return original(input, running_mean, running_var, weight, bias, training, momentum, eps)
        return torch.native_batch_norm(input, weight, bias, running_mean, running_var, False, momentum, eps)[0]

    setattr(batch_norm, _SENTINEL, True)
    F.batch_norm = batch_norm
