"""Reference preprocessing follows the native SenseNova editing recipe."""

from unittest.mock import patch

import pytest
import torch
from PIL import Image

from invokeai.backend.sensenova.reference_images import preprocess_reference_image


@pytest.mark.parametrize(
    ("size", "expected_grid"),
    [((512, 512), (32, 32)), ((256, 256), (32, 32)), ((768, 512), (32, 48)), ((513, 767), (48, 32))],
)
def test_reference_resize_and_patch_layout(size, expected_grid):
    pixels, grid = preprocess_reference_image(Image.new("RGB", size), reference_count=1, max_side=4096)

    assert grid.tolist() == [list(expected_grid)]
    assert grid.dtype == torch.long
    assert pixels.shape == (expected_grid[0] * expected_grid[1], 3 * 16 * 16)
    assert pixels.dtype == torch.float32
    assert pixels.device.type == grid.device.type == "cpu"
    assert pixels.shape[0] // 4 == (expected_grid[0] // 2) * (expected_grid[1] // 2)


def test_reference_rgb_normalization_and_patch_order():
    image = Image.new("RGB", (512, 512), (0, 128, 255))
    image.paste((255, 0, 0), (16, 0, 32, 16))
    pixels, _ = preprocess_reference_image(image, reference_count=1, max_side=4096)

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    expected = (torch.tensor([0.0, 128 / 255, 1.0]) - mean) / std
    red = (torch.tensor([1.0, 0.0, 0.0]) - mean) / std
    torch.testing.assert_close(pixels[0].reshape(3, 16, 16), expected[:, None, None].expand(3, 16, 16))
    torch.testing.assert_close(pixels[1].reshape(3, 16, 16), red[:, None, None].expand(3, 16, 16))
    torch.testing.assert_close(pixels[2], pixels[0])


def test_transparent_reference_uses_native_white_background():
    pixels, _ = preprocess_reference_image(
        Image.new("RGBA", (512, 512), (255, 0, 0, 0)), reference_count=1, max_side=4096
    )
    white, _ = preprocess_reference_image(
        Image.new("RGB", (512, 512), (255, 255, 255)), reference_count=1, max_side=4096
    )
    torch.testing.assert_close(pixels, white)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_reference_budget_matches_native_editing(count):
    image = Image.new("RGB", (512, 512))
    with patch("invokeai.backend.sensenova.reference_images.load_image_native") as load:
        load.return_value = (torch.empty(0), torch.tensor([[32, 32]]))
        preprocess_reference_image(image, reference_count=count, max_side=4096)
        load.assert_called_once_with(
            image,
            patch_size=16,
            downsample_ratio=0.5,
            min_pixels=512 * 512,
            max_pixels=min(2048 * 2048, (4096 * 4096) // count),
            upscale=False,
        )


@pytest.mark.parametrize("count", [0, 5])
def test_invalid_reference_count_is_rejected(count):
    with pytest.raises(ValueError, match="reference images for editing"):
        preprocess_reference_image(Image.new("RGB", (512, 512)), reference_count=count, max_side=4096)


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError, match="dimensions must be positive"):
        preprocess_reference_image(Image.new("RGB", (0, 512)), reference_count=1, max_side=4096)


def test_reference_beyond_vision_position_limit_is_rejected():
    with pytest.raises(ValueError, match="must not exceed 512 pixels per side"):
        preprocess_reference_image(Image.new("RGB", (768, 512)), reference_count=1, max_side=512)


def test_large_reference_is_downscaled_to_native_pixel_budget():
    pixels, grid = preprocess_reference_image(Image.new("RGB", (2304, 2048)), reference_count=4, max_side=4096)

    assert grid.tolist() == [[120, 134]]
    assert pixels.shape == (120 * 134, 3 * 16 * 16)
    assert 120 * 134 * 16**2 <= 2048**2


def test_extreme_aspect_ratio_is_rejected():
    with pytest.raises(ValueError, match="absolute aspect ratio"):
        preprocess_reference_image(Image.new("RGB", (201, 1)), reference_count=1, max_side=4096)
