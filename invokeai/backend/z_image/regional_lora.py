"""Which tokens the layers of the Z-Image transformer hold, for region LoRAs (see `SequenceRegionalLoRAs`).

Keys are module paths of diffusers' `ZImageTransformer2DModel`. The image and the caption tokens are each padded to a
multiple of `SEQ_MULTI_OF`, and the padding tokens take part in attention. The noise refiner sees the padded image, the
context refiner the padded caption, and the main layers and the final layer see `[image | padding | caption | padding]`.
The two embedders run before the streams have a batch axis, on `(tokens, C)`.
"""

import re
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_z_image import SEQ_MULTI_OF

from invokeai.backend.patches.region_mask import RegionMask, SequenceRegion, TokenKind, region_text_weight


class ZImageTokenMask(RegionMask):
    """A region's weights along a sequence of padded streams, for outputs `(..., tokens, C)`."""

    def __init__(self, region: SequenceRegion, *, streams: tuple[TokenKind, ...]):
        """`streams` names the token kinds the sequence holds, in its order."""
        self._region = region
        self._streams = streams
        # A padding token has no place in the image, so it counts like a prompt without a mask.
        image_weights = region.weights(TokenKind.IMAGE, torch.device("cpu"), torch.float32)
        self._padding_weight = region_text_weight(image_weights, None)

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        device, dtype = output.device, output.dtype
        weights = self._region.cached(self._streams, device, dtype, lambda: self._padded_weights(device, dtype))
        if output.ndim < 2 or output.shape[-2] != weights.shape[0]:
            raise ValueError(
                f"A region LoRA has weights for {weights.shape[0]} padded tokens, but met an output of shape "
                f"{tuple(output.shape)}, whose token axis is its second to last."
            )
        return weights.unsqueeze(-1)

    def _padded_weights(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for kind in self._streams:
            weights = self._region.weights(kind, device, dtype)
            parts.append(F.pad(weights, (0, -weights.shape[0] % SEQ_MULTI_OF), value=self._padding_weight))
        return torch.cat(parts)


_IMAGE = partial(ZImageTokenMask, streams=(TokenKind.IMAGE,))
_TEXT = partial(ZImageTokenMask, streams=(TokenKind.TEXT,))
_UNIFIED = partial(ZImageTokenMask, streams=(TokenKind.IMAGE, TokenKind.TEXT))

# The Linears of a block that run over its tokens. Its modulation and norms are left out.
_BLOCK_LINEAR = re.compile(
    r"(layers|noise_refiner|context_refiner)\.\d+\.(?:attention\.(?:to_[qkv]|to_out\.0)|feed_forward\.w[123])"
)
_BLOCK_MASKS = {"layers": _UNIFIED, "noise_refiner": _IMAGE, "context_refiner": _TEXT}
# `all_x_embedder` and `all_final_layer` hold one module per patch size.
_OTHER_LINEARS = (
    (re.compile(r"all_x_embedder\.\d+-\d+"), _IMAGE),
    (re.compile(r"cap_embedder\.1"), _TEXT),
    (re.compile(r"all_final_layer\.\d+-\d+\.linear"), _UNIFIED),
)


def z_image_token_kind(key: str) -> Callable[[SequenceRegion], RegionMask] | None:
    """The mask of a transformer layer, or None for a layer a region cannot limit.

    The time embedding and the modulations have no tokens.
    """
    if block := _BLOCK_LINEAR.fullmatch(key):
        return _BLOCK_MASKS[block[1]]
    return next((mask for pattern, mask in _OTHER_LINEARS if pattern.fullmatch(key)), None)
