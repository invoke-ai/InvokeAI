from types import SimpleNamespace

from PIL import Image

from invokeai.backend.image_util.normal_bae import NormalMapDetector
from invokeai.backend.image_util.normal_bae.nets.NNET import NNET


def test_the_network_builds_from_the_vendored_efficientnet_and_keeps_the_image_size() -> None:
    model = NNET(SimpleNamespace(mode="client", architecture="BN", sampling_ratio=0.4, importance_ratio=0.7)).eval()

    result = NormalMapDetector(model).run(Image.new("RGB", (70, 45), "white"))

    assert result.size == (70, 45)
