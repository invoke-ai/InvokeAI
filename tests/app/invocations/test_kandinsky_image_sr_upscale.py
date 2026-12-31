"""The Kandinsky ImageSR node: what it refuses before it puts a model on the device, and what it reserves there."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny
from PIL import Image

from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.kandinsky_image_sr import kandinsky_image_sr_upscale as node_module
from invokeai.app.invocations.kandinsky_image_sr.kandinsky_image_sr_upscale import (
    KandinskyImageSRUpscaleInvocation,
    _transformer_phase,
)
from invokeai.app.invocations.model import ModelIdentifierField, VAEField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.flux.util import get_flux_vae_diffusers_config
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.kandinsky_image_sr.working_memory import KANDINSKY_IMAGE_SR_TRANSFORMER_SPEC
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.util.attention import SDPA_MATH_BYTES_PER_SCORE_ELEMENT
from invokeai.backend.util.calc_tensor_size import largest_module_bytes
from invokeai.backend.working_memory.coefficients import shipped_coefficients
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate
from invokeai.backend.working_memory.platform import Platform
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import load_transformer, write_gguf, write_table_layout


def identifier(name: str, model_type: ModelType) -> ModelIdentifierField:
    return ModelIdentifierField(key=name, hash="blake3:x", name=name, base=BaseModelType.Any, type=model_type)


def node(**fields) -> KandinskyImageSRUpscaleInvocation:
    fields.setdefault("model", identifier("Kandinsky ImageSR 2.0 (GGUF Q8_0)", ModelType.KandinskyImageSR))
    return KandinskyImageSRUpscaleInvocation(id="upscale", image=ImageField(image_name="input.png"), **fields)


def context(image_size: tuple[int, int], model_format: ModelFormat) -> MagicMock:
    ctx = MagicMock()
    ctx.images.get_pil.return_value = Image.new("RGB", image_size)
    ctx.models.get_config.return_value = SimpleNamespace(format=model_format)
    return ctx


@pytest.mark.parametrize(
    ("size", "factor", "message"),
    [
        ((2400, 2400), 4, "A 9600x9600 result is larger than"),
        # A thin strip is padded to one 1024px tile per side: 100 tiles' canvas for a 100,000 px result.
        ((100_000, 1), 1, "needs a 100000x1024 canvas, which is larger than .* Use a smaller input\\.$"),
        ((50_000, 1), 2, "needs a 100000x1024 canvas, .* Use a lower upscale factor or a smaller input\\.$"),
    ],
)
def test_a_canvas_too_large_to_open_again_is_refused_before_any_model_loads(
    size: tuple[int, int], factor: int, message: str
) -> None:
    ctx = context(size, ModelFormat.Diffusers)
    with pytest.raises(ValueError, match=message):
        node(upscale_factor=factor).invoke(ctx)
    ctx.models.load.assert_not_called()


def test_the_canvas_stays_bounded_when_pils_own_check_is_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)
    ctx = context((100_000, 1), ModelFormat.Diffusers)
    with pytest.raises(ValueError, match="larger than the 89,478,485 pixels"):
        node(upscale_factor=1).invoke(ctx)
    ctx.models.load.assert_not_called()


def test_a_transformer_only_model_without_a_vae_is_refused_before_any_model_loads() -> None:
    ctx = context((64, 64), ModelFormat.GGUFQuantized)
    with pytest.raises(ValueError, match="Connect a FLUX.1 VAE"):
        node().invoke(ctx)
    ctx.models.load.assert_not_called()


def test_a_vae_of_another_latent_space_is_refused_before_the_transformer_loads() -> None:
    sd3_vae = SimpleNamespace(config={"latent_channels": 16, "scaling_factor": 1.5305, "shift_factor": 0.0609})
    ctx = context((64, 64), ModelFormat.GGUFQuantized)
    ctx.models.load.side_effect = [SimpleNamespace(model=sd3_vae)]
    with pytest.raises(ValueError, match="^SD3 VAE is not a FLUX.1 VAE"):
        node(vae=VAEField(vae=identifier("SD3 VAE", ModelType.VAE))).invoke(ctx)
    assert ctx.models.load.call_count == 1


@pytest.mark.parametrize(("in_channels", "out_channels"), [(3, 1), (1, 3)])
def test_a_connected_vae_that_is_not_rgb_is_refused_before_the_transformer_loads(
    in_channels: int, out_channels: int
) -> None:
    """Its latent space is FLUX.1's, so that check passes, and one decoded channel would come out as grayscale."""
    config = {**get_flux_vae_diffusers_config(), "in_channels": in_channels, "out_channels": out_channels}
    vae = SimpleNamespace(config=config)
    ctx = context((64, 64), ModelFormat.GGUFQuantized)
    ctx.models.load.side_effect = [SimpleNamespace(model=vae)]
    message = f"^Gray VAE has in_channels {in_channels} and out_channels {out_channels}, not 3 and 3"
    with pytest.raises(ValueError, match=message):
        node(vae=VAEField(vae=identifier("Gray VAE", ModelType.VAE))).invoke(ctx)
    assert ctx.models.load.call_count == 1


def _flux_latent_vae(down: int, up: int, widths: int, down_type: str = "DownEncoderBlock2D") -> AutoencoderKL:
    """A real RGB VAE of the FLUX.1 latent space with this many down blocks, up blocks and `block_out_channels`."""
    return AutoencoderKL(
        **{
            **get_flux_vae_diffusers_config(),
            "down_block_types": [down_type] * down,
            "up_block_types": ["UpDecoderBlock2D"] * up,
            "block_out_channels": [8] * widths,
            "norm_num_groups": 8,
            "layers_per_block": 1,
        }
    )


# The sizes are what a real encode and decode of such a VAE give: the transformer's latent is 128x128.
@pytest.mark.parametrize(
    ("down", "up", "widths", "latent", "tile"),
    [(3, 3, 3, 256, 512), (4, 3, 5, 64, 1024), (4, 2, 4, 128, 512), (3, 4, 5, 128, 2048)],
    ids=["4x", "only the encoder is off", "only the decoder halves", "only the decoder doubles"],
)
def test_a_connected_vae_of_another_scale_is_refused_before_the_transformer_loads(
    down: int, up: int, widths: int, latent: int, tile: int
) -> None:
    ctx = context((64, 64), ModelFormat.GGUFQuantized)
    ctx.models.load.side_effect = [SimpleNamespace(model=_flux_latent_vae(down, up, widths))]
    message = (
        f"^Other VAE encodes a 1024px tile to a {latent}x{latent} latent and decodes a 128x128 latent to "
        f"{tile}x{tile}px.*Connect the FLUX.1 VAE"
    )
    with pytest.raises(ValueError, match=message):
        node(vae=VAEField(vae=identifier("Other VAE", ModelType.VAE))).invoke(ctx)
    assert ctx.models.load.call_count == 1


def test_a_connected_vae_whose_blocks_cannot_run_is_refused_before_the_transformer_loads() -> None:
    """`DownBlock2D` builds in an autoencoder and fails there with an `AttributeError`, not a torch error."""
    ctx = context((64, 64), ModelFormat.GGUFQuantized)
    ctx.models.load.side_effect = [SimpleNamespace(model=_flux_latent_vae(4, 4, 4, down_type="DownBlock2D"))]
    with pytest.raises(ValueError, match="^Other VAE does not run on a 1024px tile.*Connect the FLUX.1 VAE"):
        node(vae=VAEField(vae=identifier("Other VAE", ModelType.VAE))).invoke(ctx)
    assert ctx.models.load.call_count == 1


def test_a_connected_tiny_autoencoder_is_refused_before_the_transformer_loads() -> None:
    """It can carry the FLUX.1 constants, and is installed as a FLUX VAE from a folder that does."""
    vae = AutoencoderTiny(
        latent_channels=16,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        encoder_block_out_channels=(8, 8, 8, 8),
        decoder_block_out_channels=(8, 8, 8, 8),
    )
    ctx = context((64, 64), ModelFormat.GGUFQuantized)
    ctx.models.load.side_effect = [SimpleNamespace(model=vae)]
    with pytest.raises(ValueError, match="^TAE loads as AutoencoderTiny, not as an AutoencoderKL"):
        node(vae=VAEField(vae=identifier("TAE", ModelType.VAE))).invoke(ctx)
    assert ctx.models.load.call_count == 1


@contextmanager
def _sdpa_materializes(materializes: bool) -> Iterator[None]:
    """Answer torch's SDPA question for a non-HIP build, so the reservation does not depend on the runner."""
    with (
        patch("torch.version.hip", None),
        patch("invokeai.backend.util.attention._IS_ROCM", False),
        patch("invokeai.backend.util.attention._torch_sdpa_materializes_score_matrix", return_value=materializes),
    ):
        yield


@pytest.mark.parametrize("materializes", [False, True])
def test_the_transformer_reserves_its_forward_the_streamed_layer_the_dequantized_weight_and_any_score_matrix(
    tmp_path: Path, materializes: bool
) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path)
    transformer = load_transformer(path)
    requested: dict[str, WorkingMemoryEstimate] = {}

    @contextmanager
    def model_on_device(**kwargs: WorkingMemoryEstimate) -> Iterator[tuple[None, torch.nn.Module]]:
        requested.update(kwargs)
        yield None, transformer

    # Any CUDA device object: the probe is patched, so nothing is allocated on it.
    loaded = SimpleNamespace(model=transformer, compute_device=torch.device("cuda"), model_on_device=model_on_device)
    with _sdpa_materializes(materializes), _transformer_phase(loaded, 0.1):
        pass

    # The tiny config: 64 wide in heads of 16 + 8 + 8 = 32, so 2 heads; a 128x128 latent in 16x16 patches, so 64 tokens.
    tokens = 64
    per_token = shipped_coefficients(KANDINSKY_IMAGE_SR_TRANSFORMER_SPEC, Platform("cudnn", "native", "linux")).values[
        "k_token"
    ]
    dequantized = peak_dequant_transient_bytes(transformer, torch.bfloat16)
    assert dequantized > 0
    score_matrix = 2 * tokens * tokens * SDPA_MATH_BYTES_PER_SCORE_ELEMENT if materializes else 0
    expected = int(per_token * tokens) + largest_module_bytes(transformer) + dequantized + score_matrix
    assert requested["working_memory"].reservation_bytes == expected


def test_a_transformer_kept_in_fp8_also_reserves_the_widened_copies_of_its_largest_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda device, logger=None: True)
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path)
    transformer = load_transformer(path)
    requested: dict[str, WorkingMemoryEstimate] = {}

    @contextmanager
    def model_on_device(**kwargs: WorkingMemoryEstimate) -> Iterator[tuple[None, torch.nn.Module]]:
        requested.update(kwargs)
        yield None, transformer

    loaded = SimpleNamespace(model=transformer, compute_device=torch.device("cuda"), model_on_device=model_on_device)
    with _sdpa_materializes(False), _transformer_phase(loaded, 0.1):
        pass

    tokens = 64
    per_token = shipped_coefficients(KANDINSKY_IMAGE_SR_TRANSFORMER_SPEC, Platform("cudnn", "native", "linux")).values[
        "k_token"
    ]
    # The widest block Linear (the feed-forward's 128 x 64), widened to bf16 twice: itself and its product with the scale.
    widest = max(p.numel() for p in transformer.parameters() if p.dtype is torch.float8_e4m3fn)
    assert widest == 128 * 64
    expected = int(per_token * tokens) + largest_module_bytes(transformer) + 2 * widest * 2
    assert requested["working_memory"].reservation_bytes == expected


class _Locks:
    """Records when each model's device lock is taken and released, as `LoadedModel.model_on_device` would hold it."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def loaded(self, label: str, model: torch.nn.Module) -> SimpleNamespace:
        @contextmanager
        def model_on_device(**_: WorkingMemoryEstimate) -> Iterator[tuple[None, torch.nn.Module]]:
            self.events.append(f"lock {label}")
            try:
                yield None, model
            finally:
                self.events.append(f"release {label}")

        return SimpleNamespace(model=model, compute_device=torch.device("cpu"), model_on_device=model_on_device)


class _CancelingVAE(AutoencoderKL):
    """A VAE that has the run canceled once it has decoded."""

    canceled = False

    def decode(self, *args, **kwargs):
        result = super().decode(*args, **kwargs)
        self.canceled = True
        return result


def _tiny_flux_vae(seed: int, vae_class: type[AutoencoderKL] = AutoencoderKL) -> AutoencoderKL:
    config = {**get_flux_vae_diffusers_config(), "block_out_channels": [8] * 4, "norm_num_groups": 8}
    torch.manual_seed(seed)
    return vae_class(**{**config, "layers_per_block": 1}).eval()


def _float32_predict_tile(
    transformer: torch.nn.Module, latent: torch.Tensor, timestep: float, device: torch.device
) -> torch.Tensor:
    """Stands in for `predict_tile`, whose bf16 autocast forward the transformer's own tests cover; the node still
    hands it the transformer it loaded."""
    assert isinstance(transformer, KandinskyImageSRBakedTransformer3DModel)
    return torch.sin(3 * latent)


def _one_tile_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_format: ModelFormat,
    vae_class: type[AutoencoderKL] = AutoencoderKL,
    connected_vae: AutoencoderKL | None = None,
):
    """The node over a 512px image at x2, which is one tile, at the creativity whose timestep (0.15) the tiny
    transformer has baked: a tiny real FLUX.1-shaped VAE per VAE the run may choose, and a tiny real transformer."""
    monkeypatch.setattr(node_module, "predict_tile", _float32_predict_tile)
    gguf_path = tmp_path / "tiny.gguf"
    write_gguf(gguf_path)
    locks = _Locks()
    folder_vae = _tiny_flux_vae(1, vae_class)
    models = {
        "transformer": locks.loaded("transformer", load_transformer(gguf_path)),
        "folder vae": locks.loaded("folder vae", folder_vae),
        "connected vae": locks.loaded("connected vae", connected_vae or _tiny_flux_vae(2)),
    }
    requested: list[ModelIdentifierField] = []

    def load(identifier: ModelIdentifierField) -> SimpleNamespace:
        requested.append(identifier)
        if identifier.name == "Connected FLUX.1 VAE":
            return models["connected vae"]
        return models["folder vae" if identifier.submodel_type is SubModelType.VAE else "transformer"]

    ctx = context((512, 512), model_format)
    pixels = torch.rand(512, 512, 3, generator=torch.Generator().manual_seed(0)).mul(255).to(torch.uint8)
    ctx.images.get_pil.return_value = Image.fromarray(pixels.numpy())
    ctx.models.load.side_effect = load
    ctx.util.is_canceled.side_effect = lambda: folder_vae.canceled if isinstance(folder_vae, _CancelingVAE) else False
    ctx.images.save.return_value = SimpleNamespace(image_name="result.png", width=1024, height=1024)
    return ctx, locks, requested


@pytest.mark.parametrize(
    ("model_format", "connect_vae"),
    [(ModelFormat.Diffusers, False), (ModelFormat.Diffusers, True), (ModelFormat.GGUFQuantized, True)],
)
def test_a_run_loads_the_selected_models_runs_the_three_phases_and_saves_the_upscaled_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_format: ModelFormat, connect_vae: bool
) -> None:
    ctx, locks, requested = _one_tile_run(tmp_path, monkeypatch, model_format)
    name = f"Kandinsky ImageSR ({model_format.value})"
    fields = {"vae": VAEField(vae=identifier("Connected FLUX.1 VAE", ModelType.VAE))} if connect_vae else {}

    output = node(model=identifier(name, ModelType.KandinskyImageSR), upscale_factor=2, **fields).invoke(ctx)

    # The VAE first (a refusal costs no transformer load), then the transformer. A connected VAE wins over the folder's.
    assert [(m.name, m.submodel_type) for m in requested] == [
        (("Connected FLUX.1 VAE", None) if connect_vae else (name, SubModelType.VAE)),
        (name, SubModelType.Transformer),
    ]
    vae = "connected vae" if connect_vae else "folder vae"
    assert locks.events == [
        f"lock {vae}",
        f"release {vae}",
        "lock transformer",
        "release transformer",
        f"lock {vae}",
        f"release {vae}",
    ]
    ctx.images.save.assert_called_once()
    saved = ctx.images.save.call_args.kwargs["image"]
    assert (saved.mode, saved.size) == ("RGB", (1024, 1024))
    assert (output.image.image_name, output.width, output.height) == ("result.png", 1024, 1024)
    # Not blank, and not the input handed back.
    result = np.asarray(saved, dtype=np.float32)
    source = np.asarray(
        ctx.images.get_pil.return_value.resize((1024, 1024), Image.Resampling.BICUBIC), dtype=np.float32
    )
    assert result.std() > 1
    assert np.abs(result - source).mean() > 1


def test_a_connected_vae_that_downsamples_by_8_with_three_blocks_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a fourth width, diffusers downsamples in all three blocks, so the block count does not say the scale."""
    ctx, _, _ = _one_tile_run(
        tmp_path, monkeypatch, ModelFormat.GGUFQuantized, connected_vae=_flux_latent_vae(3, 3, 4).eval()
    )

    node(vae=VAEField(vae=identifier("Connected FLUX.1 VAE", ModelType.VAE)), upscale_factor=2).invoke(ctx)

    assert ctx.images.save.call_args.kwargs["image"].size == (1024, 1024)


@pytest.mark.parametrize("stage", ["last decode", "conversion"])
def test_a_cancellation_during_the_last_decode_or_the_conversion_saves_nothing_and_releases_every_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """The last cancellation check used to precede the final tile's decode, and then the conversion to an image, so a
    run canceled in either still saved."""
    ctx, locks, _ = _one_tile_run(
        tmp_path, monkeypatch, ModelFormat.Diffusers, _CancelingVAE if stage == "last decode" else AutoencoderKL
    )
    if stage == "conversion":
        canceled = False
        convert = node_module.tensor_to_pil

        def cancel_while_converting(output: torch.Tensor) -> Image.Image:
            nonlocal canceled
            image = convert(output)
            canceled = True
            return image

        monkeypatch.setattr(node_module, "tensor_to_pil", cancel_while_converting)
        ctx.util.is_canceled.side_effect = lambda: canceled

    model = identifier(f"Kandinsky ImageSR ({ModelFormat.Diffusers.value})", ModelType.KandinskyImageSR)
    with pytest.raises(CanceledException):
        node(model=model, upscale_factor=2).invoke(ctx)

    ctx.images.save.assert_not_called()
    assert locks.events == [
        "lock folder vae",
        "release folder vae",
        "lock transformer",
        "release transformer",
        "lock folder vae",
        "release folder vae",
    ]
