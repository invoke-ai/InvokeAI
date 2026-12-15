"""Batch normalization as plain elementwise arithmetic, for the BiRefNet loader.

BiRefNet runs in eval mode only, where `nn.BatchNorm2d` is a per-channel affine transform of the running statistics.
MIOpen's batch-norm kernel fails on some ROCm builds (`miopenStatusUnknownError` in float32 on RDNA 4, where the full
forward then hangs), so the loader swaps every `nn.BatchNorm2d` for `FrozenBatchNorm2d` after the weights are loaded:
the result is the same, and no backend normalization kernel is called.
"""

import torch
from torch import nn


class FrozenBatchNorm2d(nn.Module):
    """The eval-mode `nn.BatchNorm2d`: `(x - running_mean) / sqrt(running_var + eps) * weight + bias`.

    The statistics are buffers in the module's dtype, so they move and cast with the model. The per-channel scale and
    shift are computed in float32 and cast to the input's dtype, and the input is scaled and shifted in its own dtype
    (two roundings, where the native kernel does the affine in float32 and rounds once): in float16 the result differs
    by a few ulps, measured at a worst absolute 0.010 on the real HR statistics. The shift is added in place, so the
    module holds the same two live feature maps as the native kernel.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
        eps: float,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.register_buffer("running_mean", running_mean)
        self.register_buffer("running_var", running_var)

    @classmethod
    def from_batch_norm(cls, module: nn.BatchNorm2d) -> "FrozenBatchNorm2d":
        if module.weight is None or module.running_mean is None or module.running_var is None:
            raise ValueError("Only an affine BatchNorm2d with running statistics can be frozen.")
        return cls(module.weight.detach(), module.bias.detach(), module.running_mean, module.running_var, module.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight.float() * (self.running_var.float() + self.eps).rsqrt()
        shift = self.bias.float() - self.running_mean.float() * scale
        out = x * scale.reshape(1, -1, 1, 1).to(x.dtype)
        return out.add_(shift.reshape(1, -1, 1, 1).to(x.dtype))


def freeze_batch_norms(model: nn.Module) -> nn.Module:
    """Replaces every `nn.BatchNorm2d` of `model` with a `FrozenBatchNorm2d` of the same statistics, in place."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(parent, name, FrozenBatchNorm2d.from_batch_norm(child))
    return model
