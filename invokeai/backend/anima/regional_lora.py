"""Which tokens the layers of the Anima transformer hold, for region LoRAs (see `SequenceRegionalLoRAs`).

Anima keeps image and text apart: self-attention works on the image tokens, and cross-attention takes its queries from
them and its keys and values from the text context, one 512-token block per prompt. The MLP, the patch embedding and
the final projection run on the image as a grid `(B, T, H, W, C)`.
"""

import re
from collections.abc import Callable

import torch

from invokeai.backend.patches.region_mask import (
    RegionMask,
    SequenceRegion,
    SequenceTokenMask,
    TokenKind,
)

# `(B, T*H*W, C)` in and out. Cross-attention's queries and output are image tokens, its keys and values text tokens.
_IMAGE_TOKEN_LAYER = re.compile(r"blocks\.\d+\.(?:self_attn\.(?:[qkv]_proj|output_proj)|cross_attn\.(?:q|output)_proj)")
_TEXT_TOKEN_LAYER = re.compile(r"blocks\.\d+\.cross_attn\.[kv]_proj")
_IMAGE_GRID_LAYER = re.compile(r"x_embedder\.proj\.1|final_layer\.linear|blocks\.\d+\.mlp\.layer[12]")


class ImageGridMask(RegionMask):
    """A region's image weights for the modules that run on the grid `(B, T, H, W, C)`, with one frame.

    ControlNet-LLLite calls `mlp.layer1` with the grid flattened to `(B, H*W, C)`, so that shape is taken too.
    """

    def __init__(self, region: SequenceRegion):
        self.region = region

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        if output.ndim != 5:
            return SequenceTokenMask(self.region, TokenKind.IMAGE).for_output(output)
        weights = self.region.weights(TokenKind.IMAGE, output.device, output.dtype)
        _, frames, height, width, _ = output.shape
        if frames != 1 or height * width != weights.shape[0]:
            raise ValueError(
                f"A region LoRA has weights for {weights.shape[0]} image tokens of one frame, but met an output of "
                f"shape {tuple(output.shape)}."
            )
        return weights.reshape(1, 1, height, width, 1)


def anima_token_kind(key: str) -> TokenKind | Callable[[SequenceRegion], RegionMask] | None:
    """The tokens a transformer layer's output holds, or None for a layer a region cannot limit.

    Without tokens are the timestep embedding and the modulations. The LLM adapter and the semantic connector make the
    context outside the transformer pass, one prompt at a time, so a region cannot limit them either.
    """
    if _IMAGE_TOKEN_LAYER.fullmatch(key):
        return TokenKind.IMAGE
    if _TEXT_TOKEN_LAYER.fullmatch(key):
        return TokenKind.TEXT
    if _IMAGE_GRID_LAYER.fullmatch(key):
        return ImageGridMask
    return None
