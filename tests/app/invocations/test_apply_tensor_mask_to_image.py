import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy
import pytest
import torch
from PIL import Image

from invokeai.app.invocations.fields import ImageField, TensorField
from invokeai.app.invocations.mask import ApplyMaskTensorToImageInvocation


def _apply_tensor_mask(image: Image.Image, mask: torch.Tensor, invert: bool = False) -> numpy.ndarray:
    context = MagicMock()
    context.images.has_precise_asset.return_value = False
    context.images.get_pil.return_value = image
    context.tensors.load.return_value = mask
    saved: list[Image.Image] = []

    def save(image: Image.Image) -> SimpleNamespace:
        saved.append(image)
        return SimpleNamespace(image_name="out", width=image.width, height=image.height)

    context.images.save.side_effect = save

    ApplyMaskTensorToImageInvocation(
        image=ImageField(image_name="image"), mask=TensorField(tensor_name="mask"), invert=invert
    ).invoke(context)

    assert saved[0].mode == "RGBA"
    return numpy.asarray(saved[0])


@pytest.mark.parametrize("invert", [False, True])
def test_apply_tensor_mask_keeps_partial_alpha_inside_the_mask(invert: bool) -> None:
    # One row of alphas, from transparent through semi-transparent to opaque, repeated on two rows.
    alphas = [0, 1, 64, 128, 200, 254, 255]
    pixels = numpy.zeros((2, len(alphas), 4), dtype=numpy.uint8)
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = 10, 120, 230
    pixels[..., 3] = alphas
    image = Image.fromarray(pixels, mode="RGBA")

    # The first row is masked in, the second row is masked out (swapped when inverting).
    mask = torch.tensor([[True] * len(alphas), [False] * len(alphas)]).unsqueeze(0)
    if invert:
        mask = ~mask

    result = _apply_tensor_mask(image, mask, invert=invert)

    # Inside the mask the original alpha is kept as is; outside it the pixel becomes transparent.
    assert result[0, :, 3].tolist() == alphas
    assert result[1, :, 3].tolist() == [0] * len(alphas)
    # The colour channels are never touched.
    assert numpy.array_equal(result[..., :3], pixels[..., :3])


def test_apply_tensor_mask_thresholds_a_float_mask() -> None:
    image = Image.new("RGBA", (3, 1), (50, 60, 70, 100))
    mask = torch.tensor([[0.9, 0.1, 0.6]])

    result = _apply_tensor_mask(image, mask)

    assert result[0, :, 3].tolist() == [100, 0, 100]


@pytest.mark.parametrize(
    ["mask_shape", "reported_shape"],
    [
        ((1, 4), (1, 4)),  # One row: would broadcast across every row of the image.
        ((3, 1), (3, 1)),  # One column: would broadcast across every column.
        ((1, 1, 4), (1, 4)),  # One row with a channel dimension, which is removed first.
        ((2, 3, 4), (2, 3, 4)),  # Two channels: only a single channel dimension is removed.
        ((4, 3), (4, 3)),  # Height and width swapped.
    ],
)
def test_apply_tensor_mask_rejects_a_mask_that_does_not_match_the_image(
    mask_shape: tuple[int, ...], reported_shape: tuple[int, ...]
) -> None:
    # A 4-pixel-wide, 3-pixel-tall image.
    image = Image.new("RGBA", (4, 3), (50, 60, 70, 100))
    mask = torch.ones(mask_shape, dtype=torch.bool)

    with pytest.raises(ValueError, match=re.escape("Expected a mask with shape (3, 4)")) as exc_info:
        _apply_tensor_mask(image, mask)
    assert str(exc_info.value).endswith(f"got {reported_shape}")


@pytest.mark.parametrize("mask_shape", [(3, 4), (1, 3, 4)])
def test_apply_tensor_mask_accepts_a_mask_that_matches_the_image(mask_shape: tuple[int, ...]) -> None:
    image = Image.new("RGBA", (4, 3), (50, 60, 70, 100))
    mask = torch.zeros(mask_shape, dtype=torch.bool)
    mask[..., 0, :] = True

    result = _apply_tensor_mask(image, mask)

    assert result[..., 3].tolist() == [[100] * 4, [0] * 4, [0] * 4]
