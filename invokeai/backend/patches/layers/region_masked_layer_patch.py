from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch

if TYPE_CHECKING:
    from invokeai.backend.patches.region_mask import RegionMask


class RegionMaskedLayerPatch(BaseLayerPatch):
    """A patch layer whose residual is multiplied by a region mask.

    It only works as a sidecar. `LayerPatcher` puts a plain low-rank layer into the module's `LoRAStackLayer`, with the
    mask. Of every other layer, the custom module computes the residual on its own and masks it.
    """

    def __init__(self, layer: BaseLayerPatch, mask: RegionMask):
        super().__init__()
        self.layer = layer
        self.mask = mask

    def get_parameters(self, orig_parameters: dict[str, torch.Tensor], weight: float) -> dict[str, torch.Tensor]:
        raise RuntimeError("A region-masked patch cannot be applied to a weight, only as a sidecar.")

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        # The mask follows the output it is applied to, so only the layer moves.
        self.layer.to(device=device, dtype=dtype)

    def calc_size(self) -> int:
        return self.layer.calc_size()
