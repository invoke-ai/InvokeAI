"""Which tokens the layers of the Krea-2 transformer hold, for region LoRAs (see `SequenceRegionalLoRAs`)."""

import re
from collections.abc import Callable

import torch

from invokeai.backend.patches.region_mask import RegionMask, SequenceRegion, TokenKind

# Norms and modulation tables are no Linears.
_NOT_A_TOKEN_LINEAR = re.compile(r"(?:^|\.)(?:norm\w*|scale_shift_table)(?:\.|$)")


class TextAsBatchMask(RegionMask):
    """A region's text weights for the layerwise text blocks, whose outputs `(B * L, K, C)` have one batch row per
    text token."""

    def __init__(self, region: SequenceRegion):
        self.region = region

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        weights = self.region.weights(TokenKind.TEXT, output.device, output.dtype)
        if output.ndim != 3 or output.shape[0] % weights.shape[0] != 0:
            raise ValueError(
                f"A region LoRA has weights for {weights.shape[0]} text tokens, but met an output of shape "
                f"{tuple(output.shape)} with {output.shape[0]} rows."
            )
        return weights.repeat(output.shape[0] // weights.shape[0]).reshape(-1, 1, 1)


def krea2_token_kind(key: str) -> TokenKind | Callable[[SequenceRegion], RegionMask] | None:
    """The tokens a transformer layer's output holds, or None for a layer a region cannot limit."""
    if _NOT_A_TOKEN_LINEAR.search(key):
        return None
    if key in ("img_in", "final_layer.linear"):
        return TokenKind.IMAGE
    if key.startswith("text_fusion.layerwise_blocks."):
        return TextAsBatchMask
    if key == "text_fusion.projector" or key.startswith(("text_fusion.refiner_blocks.", "txt_in.")):
        return TokenKind.TEXT
    if key.startswith("transformer_blocks."):
        return TokenKind.JOINT
    # The time embedding and its projection, which have no tokens, and keys of no known module.
    return None
