import torch

from invokeai.backend.image_util.pidi.model import createConvFunc


def test_radial_difference_uses_the_weights_device_and_precision() -> None:
    image = torch.zeros(1, 1, 5, 5, dtype=torch.float64)
    image[0, 0, 2, 2] = 1
    weights = torch.zeros(1, 1, 3, 3, dtype=torch.float64)
    weights[0, 0, 0, 1] = 1.5
    expected = torch.zeros_like(image)
    expected[0, 0, 4, 4] = 1.5
    expected[0, 0, 3, 3] = -1.5

    with torch.device("meta"):
        result = createConvFunc("rd")(image, weights)
    torch.testing.assert_close(result, expected)
