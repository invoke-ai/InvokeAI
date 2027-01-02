"""Keep BatchNorm and InstanceNorm off MIOpen on Windows + ROCm.

MIOpen is chosen when the norm weights are float32, also for fp16 and bf16 input. It compiles its BatchNorm kernels at
run time, and on Windows that fails with "'type_traits' file not found" unless a host C++ standard library is installed
(https://github.com/ROCm/TheRock/issues/9206). Calls through `torch.nn.functional` are rerouted to torch's own GPU
kernel. TorchScript calls `torch.batch_norm` directly and can't be redirected here (see `LaMaInfillInvocation`).

Remove this module, and LaMa's CPU placement with it, once the `rocm` extra pins a release with
https://github.com/ROCm/rocm-libraries/pull/13437, which ROCm 10.2 lacks.
"""

import sys

import torch
import torch.nn.functional as F

_SENTINEL = "_invokeai_rocm_batch_norm"


def miopen_batch_norm_is_broken() -> bool:
    """Whether this process runs the ROCm build of torch on Windows, where MIOpen can't compile BatchNorm."""
    return sys.platform == "win32" and torch.version.hip is not None


def install_rocm_batch_norm_workaround() -> None:
    """Rebind `batch_norm` and `instance_norm` in `torch.nn.functional` so GPU calls skip MIOpen.

    Idempotent; a no-op on other platforms.
    """
    if not miopen_batch_norm_is_broken():
        return
    _install_batch_norm()
    _install_instance_norm()


def _install_batch_norm() -> None:
    """`torch.batch_norm` ignores its `cudnn_enabled` argument (seen in torch 2.13) and reads only
    `torch.backends.cudnn.enabled`, which is process-global and would also move convolutions off MIOpen. Calling the
    native kernel by name avoids both. It skips `torch.batch_norm`'s check that statistics and weights match the
    channel count. Training and empty inputs keep torch's function.
    """
    original = F.batch_norm
    if getattr(original, _SENTINEL, False):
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


def _install_instance_norm() -> None:
    """torch selects MIOpen only when weight and bias are given, so normalize without them and apply them afterwards."""
    original = F.instance_norm
    if getattr(original, _SENTINEL, False):
        return

    def instance_norm(
        input: torch.Tensor,
        running_mean: torch.Tensor | None = None,
        running_var: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        use_input_stats: bool = True,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        if weight is None or bias is None or input.device.type != "cuda":
            return original(input, running_mean, running_var, weight, bias, use_input_stats, momentum, eps)
        normalized = original(input, running_mean, running_var, None, None, use_input_stats, momentum, eps)
        per_channel = (1, -1) + (1,) * (input.dim() - 2)
        return (normalized * weight.view(per_channel) + bias.view(per_channel)).to(input.dtype)

    setattr(instance_norm, _SENTINEL, True)
    F.instance_norm = instance_norm
