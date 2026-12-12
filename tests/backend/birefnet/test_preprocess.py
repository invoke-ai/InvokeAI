"""The reference image transform of BiRefNet, and how its matte is applied."""

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from invokeai.backend.birefnet.preprocess import apply_matte, matte_from_probabilities, preprocess_image


def _noise_image(width: int, height: int, mode: str = "RGB") -> Image.Image:
    rng = np.random.default_rng(0)
    channels = len(mode)
    array = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    return Image.fromarray(array if channels > 1 else array[..., 0])


@pytest.mark.parametrize("size", [(517, 333), (64, 64), (300, 900)])
def test_preprocess_equals_the_reference_torchvision_transform(size: tuple[int, int]) -> None:
    image = _noise_image(*size)
    reference = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )(image)

    result = preprocess_image(image, 128)

    assert result.shape == (1, 3, 128, 128) and result.dtype == torch.float32
    torch.testing.assert_close(result[0], reference, rtol=0, atol=1e-5)


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_preprocess_reads_the_color_of_any_mode_as_rgb(mode: str) -> None:
    image = _noise_image(40, 30, mode)

    torch.testing.assert_close(preprocess_image(image, 64), preprocess_image(image.convert("RGB"), 64), rtol=0, atol=0)


def test_the_matte_is_the_probabilities_resized_to_the_image() -> None:
    probabilities = torch.full((1, 1, 32, 32), 0.5)
    probabilities[..., :, 16:] = 1.0

    matte = matte_from_probabilities(probabilities, width=80, height=48)

    assert matte.shape == (48, 80) and matte.dtype == np.float32
    assert matte[:, 0].max() == pytest.approx(0.5, abs=1e-3)
    assert matte[:, -1].min() == pytest.approx(1.0, abs=1e-3)
    assert 0.0 <= matte.min() and matte.max() <= 1.0


def test_the_matte_keeps_its_soft_values_instead_of_thresholding() -> None:
    probabilities = torch.linspace(-4, 4, 32 * 32).reshape(1, 1, 32, 32).sigmoid()

    matte = matte_from_probabilities(probabilities, width=32, height=32)

    assert ((matte > 0.05) & (matte < 0.95)).sum() > 100


def test_applying_a_matte_multiplies_the_sources_alpha_and_leaves_the_colors() -> None:
    source = Image.fromarray(
        np.array([[(10, 20, 30, 255), (40, 50, 60, 255), (70, 80, 90, 100), (1, 2, 3, 0)]], dtype=np.uint8)
    )
    matte = np.array([[1.0, 0.5, 0.5, 1.0]], dtype=np.float32)

    cutout, mask = apply_matte(source, matte)

    assert np.asarray(cutout)[0].tolist() == [[10, 20, 30, 255], [40, 50, 60, 128], [70, 80, 90, 50], [1, 2, 3, 0]]
    assert mask.mode == "L" and np.asarray(mask)[0].tolist() == [255, 128, 50, 0]


def test_a_matte_of_another_size_than_the_image_is_refused() -> None:
    with pytest.raises(ValueError, match="matte is"):
        apply_matte(Image.new("RGBA", (4, 3)), np.zeros((4, 3), dtype=np.float32))
