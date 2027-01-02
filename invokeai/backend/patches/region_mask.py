"""Limiting a LoRA to a region of the image.

A region LoRA runs as a sidecar whose residual is multiplied by a mask, in the same forward pass as everything else.
Which mask depends on what the positions of a module's output stand for, and each model family says so per layer key.

This module has the masks of transformers that see text and image as one sequence, and limits a model patch to a region.
The masked patch layer is `RegionMaskedLayerPatch`.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Sequence
from enum import Enum, auto
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.region_masked_layer_patch import RegionMaskedLayerPatch
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.util import InvokeAILogger
from invokeai.backend.util.mask import to_standard_float_mask

if TYPE_CHECKING:
    # Only the type: importing it at runtime would load the whole diffusion package.
    from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Range


class RegionMask(ABC):
    """The weight of a region LoRA's residual at every position of a module's output."""

    @abstractmethod
    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        """The mask, broadcastable to `output` and on its device and dtype (`RegionMaskSum`: in float32).

        For a Linear it has one weight per token, so its last dimension is 1: in a `LoRAStackLayer` it is applied to the
        LoRA's ranks, before they become features of the output.
        """


class RegionMaskSum(RegionMask):
    """Several uses of one LoRA as a single mask: the mask of each region times the LoRA's patch weight there, plus its
    patch weight everywhere.

    The sum is made anew for every output, because the masks change with the text weights of a pass.
    """

    def __init__(self, everywhere: float, regional: Sequence[tuple[float, RegionMask]]):
        """`everywhere` is 0 if the LoRA is only used in regions, of which there is at least one."""
        self._everywhere = everywhere
        self._regional = regional

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        # In float32, because these are patch weights, which bf16 would round by up to 0.4%.
        weighted = (weight * mask.for_output(output).float() for weight, mask in self._regional)
        return sum(weighted, start=self._everywhere)


class TokenKind(Enum):
    """What the token axis of a transformer module's output holds, and where that axis is."""

    IMAGE = auto()
    """`(B, N, ...)`, the image tokens."""
    TEXT = auto()
    """`(B, L, ...)`, the text tokens."""
    JOINT = auto()
    """`(B, L + N, ...)`, the text tokens followed by the image tokens."""


class SequenceRegion:
    """One region over the tokens of a transformer that sees text and image as a sequence.

    The image weights are fixed. The text weights belong to the prompts of one transformer pass: set them before each
    pass.
    """

    def __init__(self, image_weights: torch.Tensor):
        """`image_weights` holds one value in 0..1 per image token."""
        self._image_weights = image_weights.reshape(-1).to(dtype=torch.float32)
        self._text_weights: torch.Tensor | None = None
        self._cache: dict[tuple[Hashable, torch.device, torch.dtype], torch.Tensor] = {}

    def set_text_weights(self, text_weights: torch.Tensor) -> None:
        """`text_weights` holds one value in 0..1 per text token of the coming pass."""
        self._text_weights = text_weights.reshape(-1).to(dtype=torch.float32)
        self._cache.clear()

    def weights(self, kind: TokenKind, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """One weight per token of `kind`."""

        def build() -> torch.Tensor:
            if kind is TokenKind.IMAGE:
                return self._image_weights
            if self._text_weights is None:
                raise RuntimeError("The text weights of a region LoRA were not set for this pass.")
            if kind is TokenKind.JOINT:
                return torch.cat([self._text_weights, self._image_weights])
            return self._text_weights

        return self.cached(kind, device, dtype, build)

    def cached(
        self, layout: Hashable, device: torch.device, dtype: torch.dtype, build: Callable[[], torch.Tensor]
    ) -> torch.Tensor:
        """The weights that `build` makes for tokens in `layout`, kept until the text weights change.

        Every module of a pass asks for its mask, and the modules of a layout share it.
        """
        key = (layout, device, dtype)
        if key not in self._cache:
            self._cache[key] = build().to(device=device, dtype=dtype)
        return self._cache[key]


class SequenceTokenMask(RegionMask):
    """A region's weights along the token axis of the modules of one `TokenKind`."""

    def __init__(self, region: SequenceRegion, kind: TokenKind):
        self.region = region
        self.kind = kind

    def for_output(self, output: torch.Tensor) -> torch.Tensor:
        weights = self.region.weights(self.kind, output.device, output.dtype)
        if output.ndim < 3 or output.shape[1] != weights.shape[0]:
            raise ValueError(
                f"A region LoRA has weights for {weights.shape[0]} {self.kind.name.lower()} tokens, but met an output "
                f"of shape {tuple(output.shape)}, whose token axis is its second."
            )
        return weights.reshape([1, -1] + [1] * (output.ndim - 2))


def mask_model_patch(
    patch: ModelPatchRaw,
    *,
    prefix: str,
    name: str,
    mask_for_key: Callable[[str], RegionMask | None],
) -> ModelPatchRaw:
    """A new patch that applies `patch`'s layers under `prefix` only inside a region. `patch` is not changed.

    `mask_for_key` gives the mask of a layer from its key without the prefix, or None for a layer that cannot be limited
    to a region, which is left out.
    """
    layers: dict[str, BaseLayerPatch] = {}
    dropped: list[str] = []
    for key, layer in patch.layers.items():
        if not key.startswith(prefix):
            continue
        mask = mask_for_key(key[len(prefix) :])
        if mask is None:
            dropped.append(key)
            continue
        layers[key] = RegionMaskedLayerPatch(layer, mask)

    if dropped:
        InvokeAILogger.get_logger(__name__).info(
            f"Region LoRA '{name}': {len(dropped)} layers cannot be limited to a region and are not applied, "
            f"e.g. {dropped[0]}."
        )
    return ModelPatchRaw(layers)


def token_grid_mask(mask: torch.Tensor, grid_height: int, grid_width: int) -> torch.Tensor:
    """An image mask as one weight per image token, `(grid_height, grid_width)`, soft at the borders."""
    # Cloned because the standardization thresholds in place, and the loaded tensor is cached.
    mask = to_standard_float_mask(mask.clone(), out_dtype=torch.float32)
    return F.interpolate(mask.unsqueeze(0).cpu(), size=(grid_height, grid_width), mode="area")[0, 0]


def region_text_weight(region: torch.Tensor, prompt: torch.Tensor | None) -> float:
    """How much a region's LoRA acts on a prompt's text tokens. Both masks are token grid masks.

    A masked prompt gets the share of its area that the region covers. A prompt without a mask speaks of the whole image,
    so only a region that covers all of it acts on it.
    """
    if prompt is None:
        return 1.0 if bool((region >= 1.0).all()) else 0.0
    area = prompt.sum()
    return float(torch.minimum(region, prompt).sum() / area) if area > 0 else 0.0


class SequenceRegionalLoRAs:
    """The regions of one generation's region LoRAs in a transformer that sees text and image as a sequence.

    The text is every prompt's tokens one after the other. So a region LoRA needs one weight per token: the region mask on
    the image tokens, and on each prompt's tokens the share `region_text_weight` gives. The two CFG passes have their own
    prompts, so the text weights change with the pass.
    """

    def __init__(
        self,
        lora_mask_names: Sequence[str],
        load_mask: Callable[[str], torch.Tensor],
        *,
        grid_size: tuple[int, int],
        token_kind: Callable[[str], TokenKind | Callable[[SequenceRegion], RegionMask] | None],
    ):
        """One region per distinct name in `lora_mask_names`, which holds the mask of every LoRA in order.

        `grid_size` is the `(height, width)` of the image tokens, and `token_kind` the model family's layer key table.
        For a module whose tokens lie differently, the table gives the mask to build from the region instead of a kind.
        """
        names = list(dict.fromkeys(lora_mask_names))
        self._lora_regions = [names.index(name) for name in lora_mask_names]
        self._load_mask = load_mask
        self._grid_size = grid_size
        self._token_kind = token_kind
        self._region_masks = [token_grid_mask(load_mask(name), *grid_size) for name in names]
        self.regions = [SequenceRegion(mask) for mask in self._region_masks]

    @property
    def lora_image_weights(self) -> list[torch.Tensor]:
        """Per LoRA of `lora_mask_names`, its region on the image token grid, `(height, width)`."""
        return [self._region_masks[index] for index in self._lora_regions]

    def text_weights(
        self, prompt_mask_names: Sequence[str | None], embedding_ranges: Sequence["Range"]
    ) -> list[torch.Tensor]:
        """Each region's weights over the concatenated text of one pass's prompts, of which None is a global prompt."""
        prompt_masks = [
            None if name is None else token_grid_mask(self._load_mask(name), *self._grid_size)
            for name in prompt_mask_names
        ]
        length = embedding_ranges[-1].end
        all_weights: list[torch.Tensor] = []
        for region_mask in self._region_masks:
            weights = torch.zeros(length)
            for prompt_mask, embedding_range in zip(prompt_masks, embedding_ranges, strict=True):
                weights[embedding_range.start : embedding_range.end] = region_text_weight(region_mask, prompt_mask)
            all_weights.append(weights)
        return all_weights

    def set_pass(self, text_weights: Sequence[torch.Tensor]) -> None:
        """Set the text weights of the pass about to run, from `text_weights`."""
        for region, weights in zip(self.regions, text_weights, strict=True):
            region.set_text_weights(weights)

    def mask_patch(self, lora_index: int, patch: ModelPatchRaw, *, prefix: str, name: str) -> ModelPatchRaw:
        """The patch of the LoRA at `lora_index` of `lora_mask_names`, limited to its region."""
        region = self.regions[self._lora_regions[lora_index]]

        def mask_for_key(key: str) -> RegionMask | None:
            kind = self._token_kind(key)
            if kind is None:
                return None
            return SequenceTokenMask(region, kind) if isinstance(kind, TokenKind) else kind(region)

        return mask_model_patch(patch, prefix=prefix, name=name, mask_for_key=mask_for_key)
