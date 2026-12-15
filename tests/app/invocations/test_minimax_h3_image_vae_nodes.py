"""MiniMax-H3-Image VAE nodes and their working-memory estimator, on a tiny VAE of the real architecture."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Image
from PIL import Image

from invokeai.app.invocations.fields import ImageField, LatentsField
from invokeai.app.invocations.model import ModelIdentifierField, VAEField
from invokeai.app.invocations.vae.minimax_h3_image_image_to_latents import MiniMaxH3ImageImageToLatentsInvocation
from invokeai.app.invocations.vae.minimax_h3_image_latents_to_image import MiniMaxH3ImageLatentsToImageInvocation
from invokeai.backend.minimax_h3_image.vae import estimate_minimax_h3_image_vae_working_memory
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate
from invokeai.backend.working_memory.spec import import_estimator_modules


@pytest.fixture(scope="module")
def vae() -> AutoencoderKLMiniMaxH3Image:
    torch.manual_seed(0)
    return AutoencoderKLMiniMaxH3Image(
        latent_channels=6,
        block_out_channels=(8,) * 6,
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_num_register_tokens=2,
        latents_mean=(0.1, -0.2, 0.3, 0.0, 0.5, -0.4),
        latents_std=(1.5, 0.8, 1.2, 1.0, 0.7, 2.0),
    ).eval()


class _VaeInfo:
    compute_device = torch.device("cpu")

    def __init__(self, vae: AutoencoderKLMiniMaxH3Image, reservations: list[int]) -> None:
        self.model = vae
        self.reservations = reservations

    @contextmanager
    def model_on_device(self, *, working_memory: WorkingMemoryEstimate):
        self.reservations.append(working_memory.reservation_bytes)
        yield None, self.model


class _Store:
    """The image and tensor services of a context, with what the node saved."""

    def __init__(self, vae: AutoencoderKLMiniMaxH3Image, images: dict[str, Image.Image] | None = None) -> None:
        self.reservations: list[int] = []
        self.tensors: dict[str, torch.Tensor] = {}
        self.saved_images: list[Image.Image] = []
        self.context = SimpleNamespace(
            models=SimpleNamespace(load=lambda _identifier: _VaeInfo(vae, self.reservations)),
            images=SimpleNamespace(
                get_pil=lambda name: (images or {})[name],
                save=self._save_image,
            ),
            tensors=SimpleNamespace(load=self.tensors.__getitem__, save=self._save_tensor),
            util=SimpleNamespace(signal_progress=lambda _message: None),
        )

    def _save_image(self, image: Image.Image):
        self.saved_images.append(image)
        return SimpleNamespace(
            image_name="out", width=image.width, height=image.height, image_category="general", is_intermediate=False
        )

    def _save_tensor(self, tensor: torch.Tensor) -> str:
        self.tensors["saved"] = tensor
        return "saved"


def _vae_field() -> VAEField:
    return VAEField(
        vae=ModelIdentifierField(
            key="vae",
            hash="h",
            name="vae",
            base=BaseModelType.MiniMaxH3Image,
            type=ModelType.VAE,
            submodel_type=SubModelType.VAE,
        )
    )


def test_encoding_an_image_gives_normalized_latents_on_the_32px_grid(vae, monkeypatch) -> None:
    monkeypatch.setattr(
        "invokeai.app.invocations.vae.minimax_h3_image_image_to_latents.MemoryManager.reclaim_unused_memory",
        lambda **_: None,
    )
    image = Image.effect_noise((100, 70), 64).convert("RGB")
    store = _Store(vae, {"source": image})
    node = MiniMaxH3ImageImageToLatentsInvocation(id="n", image=ImageField(image_name="source"), vae=_vae_field())

    output = node.invoke(store.context)

    latents = store.tensors["saved"]
    # 100x70 is cropped-free down to 96x64: 4x6 latent cells of 16 pixels, one channel per config channel.
    assert (output.width, output.height) == (96, 64)
    assert latents.shape == (1, vae.config.latent_channels, 4, 6)
    assert latents.dtype == torch.float32 and latents.device.type == "cpu"
    assert store.reservations == [
        estimate_minimax_h3_image_vae_working_memory("encode", vae, 64, 96, torch.device("cpu")).reservation_bytes
    ]


def test_an_image_below_one_grid_cell_is_refused(vae) -> None:
    store = _Store(vae, {"tiny": Image.new("RGB", (31, 64))})
    node = MiniMaxH3ImageImageToLatentsInvocation(id="n", image=ImageField(image_name="tiny"), vae=_vae_field())

    with pytest.raises(ValueError, match="at least 32x32"):
        node.invoke(store.context)


def test_decoding_the_encoded_latents_gives_an_image_of_the_original_size(vae, monkeypatch) -> None:
    monkeypatch.setattr(
        "invokeai.app.invocations.vae.minimax_h3_image_latents_to_image.MemoryManager.reclaim_unused_memory",
        lambda **_: None,
    )
    store = _Store(vae)
    store.tensors["latents"] = torch.randn(1, vae.config.latent_channels, 4, 6)
    node = MiniMaxH3ImageLatentsToImageInvocation(
        id="n", latents=LatentsField(latents_name="latents"), vae=_vae_field()
    )

    node.invoke(store.context)

    (image,) = store.saved_images
    assert image.mode == "RGB" and image.size == (96, 64)
    assert store.reservations == [
        estimate_minimax_h3_image_vae_working_memory("decode", vae, 64, 96, torch.device("cpu")).reservation_bytes
    ]


def test_latents_of_another_shape_are_refused(vae) -> None:
    store = _Store(vae)
    store.tensors["wrong"] = torch.zeros(1, vae.config.latent_channels + 1, 4, 6)
    node = MiniMaxH3ImageLatentsToImageInvocation(id="n", latents=LatentsField(latents_name="wrong"), vae=_vae_field())

    with pytest.raises(ValueError, match="must be shaped"):
        node.invoke(store.context)


@pytest.mark.parametrize("operation", ["encode", "decode"])
def test_the_estimate_grows_with_the_image_area(vae, operation) -> None:
    cpu = torch.device("cpu")
    sizes = [(256, 256), (1024, 1024), (2048, 2048), (2048, 4096), (6272, 6272)]

    estimates = [
        estimate_minimax_h3_image_vae_working_memory(operation, vae, h, w, cpu).reservation_bytes for h, w in sizes
    ]

    assert estimates == sorted(estimates) and len(set(estimates)) == len(estimates)


def test_the_estimator_is_registered_with_the_shipped_coefficients(vae) -> None:
    assert "vae.minimax_h3_image" in import_estimator_modules()
    # A decode in the decoder's own dtype reserves less than in float32, and an encode is float32 either way.
    cpu = torch.device("cpu")
    half = AutoencoderKLMiniMaxH3Image.from_config(vae.config).to(torch.bfloat16)
    assert (
        estimate_minimax_h3_image_vae_working_memory("decode", half, 2048, 2048, cpu).reservation_bytes
        < estimate_minimax_h3_image_vae_working_memory("decode", vae, 2048, 2048, cpu).reservation_bytes
    )
