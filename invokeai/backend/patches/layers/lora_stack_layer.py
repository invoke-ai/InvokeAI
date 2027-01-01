from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.util.calc_tensor_size import calc_tensors_size

if TYPE_CHECKING:
    from invokeai.backend.patches.region_mask import RegionMask

# A LoRA for the stack: the layer, its patch weight, and its mask if it is the LoRA of a region.
StackedLoRA = tuple[LoRALayer, float, "RegionMask | None"]


class LoRAStackLayer(BaseLayerPatch):
    """The plain low-rank LoRAs of one Linear as a single pair of factors: their downs stacked along the rank, their
    ups side by side.

    However many LoRAs it holds, the sidecar forward is one down matmul and one up matmul that adds straight onto the
    module's output, where one pass per LoRA writes, scales and adds a residual of the output's size each time. A region
    LoRA is in it with its mask, which is applied between the two.

    `LayerPatcher` builds the stacks of the modules that run one (`CustomModuleMixin.supports_lora_stack`). The LoRAs
    stay where the model cache holds them. A stack of one LoRA that needed no move or cast shares its tensors, so the
    factors are never written to.
    """

    def __init__(self, loras: Sequence[StackedLoRA], device: torch.device, dtype: torch.dtype):
        """Every layer in `loras` is one that the stack `accepts`."""
        self.up = self._join([layer.up for layer, _, _ in loras], 1, device, dtype)
        self.down = self._join([layer.down for layer, _, _ in loras], 0, device, dtype)
        # The mask of each region LoRA, with the start and stop of its ranks. Every forward asks the mask for its tensor, on
        # the output's device, so `to` has nothing to move and the text weights of the pass apply.
        self.masks: list[tuple[RegionMask, int, int]] = []
        stop = 0
        for layer, _, mask in loras:
            start, stop = stop, stop + layer.down.shape[0]
            if mask is not None:
                self.masks.append((mask, start, stop))
        # One per rank: the patch weight and alpha of the LoRA it belongs to. Always float32: the compute dtype may be too
        # narrow for a small scale, and so would factors with the scale folded in.
        self.rank_scales = torch.tensor(
            [weight * layer.scale() for layer, weight, _ in loras for _ in range(layer.down.shape[0])],
            dtype=torch.float32,
            device=device,
        )

    @staticmethod
    def accepts(patch: BaseLayerPatch) -> bool:
        """Whether `patch` is nothing but `up @ down` times a scale. Subclasses of `LoRALayer` are not: a Control LoRA
        reads a wider input."""
        return type(patch) is LoRALayer and patch.mid is None and patch.bias is None and patch.are_ranks_equal

    @staticmethod
    def _join(factors: list[torch.Tensor], dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Factors saved for a 1x1 convolution have two trailing dimensions, which are dropped here as in merging.
        matrices = [factor.reshape(factor.shape[0], -1) for factor in factors]
        # Joined where the LoRAs are and moved once: a copy of each LoRA on the way would leave holes in VRAM. Cast after
        # the move, which is faster for 16-bit CPU tensors than one call (see `LayerPatcher`), but holds the uncast factor
        # in VRAM until the cast is done.
        joined = matrices[0] if len(matrices) == 1 else torch.cat(matrices, dim=dim)
        return joined.to(device=device).to(dtype=dtype)

    def get_parameters(self, orig_parameters: dict[str, torch.Tensor], weight: float) -> dict[str, torch.Tensor]:
        raise RuntimeError("A LoRA stack is only run as a sidecar, never merged into a weight.")

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        self.up = self.up.to(device=device, dtype=dtype)
        self.down = self.down.to(device=device, dtype=dtype)
        self.rank_scales = self.rank_scales.to(device=device)

    def calc_size(self) -> int:
        return calc_tensors_size([self.up, self.down, self.rank_scales])
