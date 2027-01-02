"""Which tokens the layers of the FLUX.2 transformer hold, for region LoRAs (see `SequenceRegionalLoRAs`).

Keys are module paths of diffusers' `Flux2Transformer2DModel`.
"""

import re

from invokeai.backend.patches.region_mask import TokenKind

# In a double block, `add_*`, `to_add_out` and `ff_context` are the text stream.
_DOUBLE_BLOCK_IMAGE_LAYER = re.compile(
    r"transformer_blocks\.\d+\.(?:attn\.(?:to_[qkv]|to_out\.0)|ff\.linear_(?:in|out))"
)
_DOUBLE_BLOCK_TEXT_LAYER = re.compile(
    r"transformer_blocks\.\d+\.(?:attn\.(?:add_[qkv]_proj|to_add_out)|ff_context\.linear_(?:in|out))"
)
_SINGLE_BLOCK_LAYER = re.compile(r"single_transformer_blocks\.\d+\.attn\.(?:to_qkv_mlp_proj|to_out)")


def flux2_token_kind(key: str) -> TokenKind | None:
    """The tokens a transformer layer's output holds, or None for a layer a region cannot limit.

    The time and guidance embeddings and the modulations, which all blocks share, have no tokens.
    """
    if key in ("x_embedder", "proj_out") or _DOUBLE_BLOCK_IMAGE_LAYER.fullmatch(key):
        return TokenKind.IMAGE
    if key == "context_embedder" or _DOUBLE_BLOCK_TEXT_LAYER.fullmatch(key):
        return TokenKind.TEXT
    if _SINGLE_BLOCK_LAYER.fullmatch(key):
        return TokenKind.JOINT
    return None
