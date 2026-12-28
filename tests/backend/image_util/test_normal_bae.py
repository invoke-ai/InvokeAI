from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from invokeai.backend.image_util.normal_bae import NormalMapDetector
from invokeai.backend.image_util.normal_bae.nets.NNET import NNET


@pytest.fixture(scope="module")
def model() -> NNET:
    return NNET(SimpleNamespace(mode="client", architecture="BN", sampling_ratio=0.4, importance_ratio=0.7)).eval()


def test_the_detector_keeps_the_image_size(model: NNET) -> None:
    result = NormalMapDetector(model).run(Image.new("RGB", (70, 45), "white"))

    assert result.size == (70, 45)


def test_the_encoder_is_tensorflow_efficientnet_b5(model: NNET) -> None:
    """The checkpoint fixes the shapes; activation, epsilon and padding would change the normals without an error."""
    encoder = model.encoder.original_model

    assert [len(stage) for stage in encoder.blocks] == [3, 5, 5, 7, 7, 9, 3]
    assert [stage[-1].bn3.num_features for stage in encoder.blocks[1:]] == [40, 64, 128, 176, 304, 512]
    assert [stage[0].conv_dw.kernel_size[0] for stage in encoder.blocks] == [3, 3, 5, 3, 5, 5, 3]
    assert [stage[0].conv_dw.stride[0] for stage in encoder.blocks] == [1, 2, 2, 2, 1, 2, 1]
    assert encoder.conv_head.out_channels == 2048
    assert isinstance(encoder.act1, torch.nn.SiLU)
    assert {type(block.act1) for stage in encoder.blocks for block in stage} == {torch.nn.SiLU}
    assert {m.eps for m in encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)} == {1e-3}
    # TF "same" padding of a strided conv depends on the input size, which a fixed `padding` cannot express.
    strided = [m for m in encoder.modules() if isinstance(m, torch.nn.Conv2d) and m.stride == (2, 2)]
    assert {type(m).__name__ for m in strided} == {"Conv2dSame"}
