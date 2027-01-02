"""What the region of a region LoRA does to the image self-attention of Z-Image.

Z-Image leaves image self-attention open, and a LoRA on a part of the image then hardly acts. So a region LoRA splits
it at the border of its region, in the blocks that take the regional attention mask.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class RegionSplit:
    """One region on the image tokens, as the boolean CPU tensors `(tokens,)`."""

    inside: torch.Tensor
    sees_both_sides: torch.Tensor
    """The tokens of the soft border, on both sides of it."""
    has_border: bool = True

    def without_border(self) -> "RegionSplit":
        """The region once it no longer splits the image: every token sees both sides, but it still counts as a partner
        of the other regions."""
        return replace(self, sees_both_sides=torch.ones_like(self.inside), has_border=False)


def region_split(weights: torch.Tensor, transition: float) -> RegionSplit | None:
    """The split of a region given on the token grid, `(height, width)`, or None if it splits nothing.

    A token is inside a region that covers more than half of it. The soft border reaches `transition` times the
    region's depth to each side, and at least one token for a `transition` above 0. The depth is the distance from the
    region's border to its farthest point, or that of the rest of the image, if that is smaller. The edge of the image is
    no border.
    """
    inside = (weights > 0.5).cpu().numpy()
    if inside.all() or not inside.any():
        return None
    soft = np.zeros_like(inside)
    if transition > 0:
        # Each token's squared distance to the nearest token on the other side. It is a whole number, which cv2's
        # float32 distances miss by a little: enough to drop a ring of tokens from one side.
        from_inside, from_outside = (
            np.rint(
                np.square(
                    cv2.distanceTransform(side.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE), dtype=np.float64
                )
            )
            for side in (inside, ~inside)
        )
        depth = math.sqrt(min(from_inside.max(), from_outside.max()))
        soft = np.where(inside, from_inside, from_outside) <= max(1, round(transition * depth)) ** 2
    return RegionSplit(inside=torch.from_numpy(inside).flatten(), sees_both_sides=torch.from_numpy(soft).flatten())


def write_image_attention(image_block: torch.Tensor, splits: Sequence[RegionSplit]) -> None:
    """Write into `image_block`, `(tokens, tokens)`, which image token (row) attends to which (column).

    A token does not attend to a token on the other side of a region's border, unless it lies in the soft border, or
    both tokens lie in a partner of the region. Every other region is a partner, except a larger one that holds more than
    half of the region. So regions that overlap let the picture flow from one into the other, and a region lying mostly
    inside a larger one stays apart. A region without a border splits nothing and still is a partner, so that attention
    only opens when a border goes.
    """
    image_block[:] = True
    if not splits:
        return
    inside = torch.stack([split.inside for split in splits], dim=1)
    sees_both_sides = torch.stack([split.sees_both_sides for split in splits], dim=1)
    shared = inside.long().T @ inside.long()
    sizes = shared.diagonal()
    # `partners[r, s]`: s is a partner of r. That the two overlap needs no check: tokens of s that r separates show it.
    partners = ~((sizes[:, None] < sizes[None, :]) & (2 * shared > sizes[:, None]))
    # Tokens alike in every region have equal rows: compute each such row once.
    patterns, pattern_of_token = torch.unique(torch.cat([inside, sees_both_sides], dim=1), dim=0, return_inverse=True)
    for index, pattern in enumerate(patterns):
        own_side, own_soft = pattern.chunk(2)
        # Per token and region, whether a partner of the region holds both that token and the row's.
        in_a_partner = (inside[:, None, :] & (partners & own_side)).any(dim=2)
        row = (own_soft | (inside == own_side) | in_a_partner).all(dim=1)
        image_block[(pattern_of_token == index).to(image_block.device)] = row.to(image_block.device, image_block.dtype)
