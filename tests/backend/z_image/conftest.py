import pytest
import torch
from diffusers import ZImageTransformer2DModel

from tests.fixtures.z_image_regional_lora import tiny_z_image_transformer as build_tiny_z_image_transformer


@pytest.fixture
def tiny_z_image_transformer() -> ZImageTransformer2DModel:
    """The real Z-Image transformer at toy width, in float32 on the CPU. Also seeds the global generator."""
    torch.manual_seed(0)
    return build_tiny_z_image_transformer()
