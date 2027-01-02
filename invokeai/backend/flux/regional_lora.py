"""Which tokens the layers of the FLUX.1 transformer hold, for region LoRAs (see `SequenceRegionalLoRAs`).

Keys are module paths of `Flux`, the BFL layout every FLUX.1 LoRA format is converted to.
"""

import re

from invokeai.backend.patches.region_mask import TokenKind

_DOUBLE_BLOCK_LAYER = re.compile(r"double_blocks\.\d+\.(img|txt)_(?:attn\.(?:qkv|proj)|mlp\.[02])")
_SINGLE_BLOCK_LAYER = re.compile(r"single_blocks\.\d+\.linear[12]")


def flux_token_kind(key: str) -> TokenKind | None:
    """The tokens a transformer layer's output holds, or None for a layer a region cannot limit.

    The embeddings of time, guidance and the pooled CLIP vector, and the modulations they drive, have no tokens.
    """
    if key in ("img_in", "final_layer.linear"):
        return TokenKind.IMAGE
    if key == "txt_in":
        return TokenKind.TEXT
    if match := _DOUBLE_BLOCK_LAYER.fullmatch(key):
        return TokenKind.IMAGE if match[1] == "img" else TokenKind.TEXT
    if _SINGLE_BLOCK_LAYER.fullmatch(key):
        return TokenKind.JOINT
    return None
