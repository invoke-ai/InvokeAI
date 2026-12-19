"""Reference-image preprocessing for native SenseNova editing."""

import torch
from PIL import Image

from invokeai.backend.sensenova._vendor.utils import load_image_native

MAX_REFERENCE_IMAGES = 4
_REFERENCE_PATCH_SIZE = 16
_REFERENCE_DOWNSAMPLE_RATIO = 0.5
_REFERENCE_TOTAL_PIXEL_BUDGET = 2048 * 2048


def preprocess_reference_image(
    image: Image.Image, *, reference_count: int, max_side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one reference on CPU using a shared editing pixel budget.

    The count includes every reference in the request, not just this image.
    The returned grid is in vision patches, before the 2x2 token merge.
    """
    if not 1 <= reference_count <= MAX_REFERENCE_IMAGES:
        raise ValueError(f"SenseNova requires between 1 and {MAX_REFERENCE_IMAGES} reference images for editing.")
    if min(image.size) <= 0:
        raise ValueError("SenseNova reference dimensions must be positive.")

    # Bound the combined multimodal prefix, whose eager attention
    # workspace grows quadratically with the sequence length.
    max_pixels = _REFERENCE_TOTAL_PIXEL_BUDGET // reference_count
    with torch.device("cpu"):
        pixels, grid_hw = load_image_native(
            image,
            patch_size=_REFERENCE_PATCH_SIZE,
            downsample_ratio=_REFERENCE_DOWNSAMPLE_RATIO,
            min_pixels=512 * 512,
            max_pixels=max_pixels,
            upscale=False,
        )

    if int(grid_hw.max().item()) * _REFERENCE_PATCH_SIZE > max_side:
        raise ValueError(f"SenseNova preprocessed reference dimensions must not exceed {max_side:,} pixels per side.")

    return pixels, grid_hw
