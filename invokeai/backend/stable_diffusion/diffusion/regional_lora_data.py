import math
import re
from collections.abc import Callable

import torch
import torch.nn.functional as F

from invokeai.backend.patches.region_mask import RegionMask

# UNet layer keys are flattened (`..._attn2_to_k`) or dotted (`...attn2.to_k`).
_TEXT_INPUT_LAYER = re.compile(r"attn2[._]to[._][kv]$")
# The time and size embeddings.
_LAYER_WITHOUT_IMAGE_POSITION = re.compile(r"(?:^|[._])(?:time_embedding|time_emb_proj|add_embedding)(?:[._]|$)")
# Downscale factors of the UNet levels, as in `RegionalPromptData`: each halves the size, rounding up.
_NUM_LEVELS = 6


class SpatialRegionMask(RegionMask):
    """A mask over image positions, for token outputs `(B, N, C)` and feature maps `(B, C, H, W)`."""

    def __init__(self, mask: torch.Tensor):
        """`mask` is `(1, 1, h, w)` at latent resolution with values in 0..1."""
        if mask.ndim != 4 or mask.shape[:2] != (1, 1):
            raise ValueError(f"Expected a region mask of shape (1, 1, h, w), got {tuple(mask.shape)}.")
        self._mask = mask.to(dtype=torch.float32)
        self._cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def resize(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """The mask at `(height, width)`, shape `(1, 1, height, width)`."""
        key = (height, width, device, dtype)
        if key not in self._cache:
            # Area rather than max pooling: borders stay soft, and masks that add up to 1 still do, so neighbouring
            # regions never overlap in the deep levels.
            self._cache[key] = F.interpolate(self._mask, size=(height, width), mode="area").to(
                device=device, dtype=dtype
            )
        return self._cache[key]

    def token_grid(self, num_tokens: int) -> tuple[int, int]:
        """The `(height, width)` of the UNet level that has `num_tokens` image tokens."""
        height, width = self._mask.shape[-2:]
        for _ in range(_NUM_LEVELS):
            if height * width == num_tokens:
                return height, width
            height, width = math.ceil(height / 2), math.ceil(width / 2)
        latent_height, latent_width = self._mask.shape[-2:]
        raise ValueError(
            f"A region LoRA met {num_tokens} tokens, which no UNet level of a {latent_height}x{latent_width} latent has."
        )

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        if output.ndim == 4:
            return self.resize(output.shape[2], output.shape[3], output.device, output.dtype)
        if output.ndim == 3:
            height, width = self.token_grid(output.shape[1])
            return self.resize(height, width, output.device, output.dtype).reshape(1, -1, 1)
        raise ValueError(f"A region mask cannot be applied to an output of shape {tuple(output.shape)}.")


class TextCopyRegionMask(RegionMask):
    """Selects one of the `num_copies` copies of the text along the sequence axis of `(B, num_copies * L, C)`."""

    def __init__(self, copy_index: int, num_copies: int):
        if not 0 <= copy_index < num_copies:
            raise ValueError(f"Copy index {copy_index} is out of range for {num_copies} copies.")
        self._copy_index = copy_index
        self._num_copies = num_copies
        self._cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        if output.ndim != 3 or output.shape[1] % self._num_copies != 0:
            raise ValueError(
                f"Expected a text output of {self._num_copies} equally long copies, got shape {tuple(output.shape)}."
            )
        key = (output.shape[1], output.device, output.dtype)
        if key not in self._cache:
            length = output.shape[1] // self._num_copies
            mask = torch.zeros((1, output.shape[1], 1), device=output.device, dtype=output.dtype)
            mask[:, self._copy_index * length : (self._copy_index + 1) * length] = 1
            self._cache[key] = mask
        return self._cache[key]


class RegionalLoRAData:
    """The regions of a generation's region LoRAs.

    Cross-attention keys and values come from text tokens, which have no image position. So the text is repeated
    along the sequence axis as `[base, region 1, ..., region R]`, the LoRAs of region r change the keys and values
    of copy r only, and `get_cross_attn_bias` decides which copy each image token reads.
    """

    def __init__(self, masks: list[torch.Tensor]):
        """`masks[r]` is the `(1, 1, h, w)` mask of region r at latent resolution, with values in 0..1."""
        self.spatial_masks = [SpatialRegionMask(mask) for mask in masks]
        self.num_copies = len(masks) + 1
        self.text_masks = [TextCopyRegionMask(i, self.num_copies) for i in range(1, self.num_copies)]
        self._bias_cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def mask_for_key(self, region: int) -> Callable[[str], RegionMask | None]:
        """The mask of each UNet layer of region `region`'s LoRAs, for `mask_model_patch`."""

        def mask_for_key(key: str) -> RegionMask | None:
            if _LAYER_WITHOUT_IMAGE_POSITION.search(key):
                return None
            return self.text_masks[region] if _TEXT_INPUT_LAYER.search(key) else self.spatial_masks[region]

        return mask_for_key

    def get_cross_attn_bias(
        self, query_seq_len: int, key_seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """The additive attention mask over the repeated text, shape `(1, query_seq_len, num_copies * key_seq_len)`.

        Each copy gets the logarithm of its share of the image token: the region masks, and for the base what they
        leave. A copy with no share gets -inf; no row is -inf throughout, as the shares add up to at least 1.
        """
        key = (query_seq_len, key_seq_len, device, dtype)
        if key not in self._bias_cache:
            height, width = self.spatial_masks[0].token_grid(query_seq_len)
            weights = [
                mask.resize(height, width, device, torch.float32).reshape(query_seq_len) for mask in self.spatial_masks
            ]
            regions = torch.stack(weights, dim=1)
            base = (1 - regions.sum(dim=1, keepdim=True)).clamp(0, 1)
            log_weights = torch.cat([base, regions], dim=1).log().to(dtype)
            self._bias_cache[key] = log_weights.repeat_interleave(key_seq_len, dim=1).unsqueeze(0)
        return self._bias_cache[key]
