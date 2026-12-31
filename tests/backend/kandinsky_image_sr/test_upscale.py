"""The three-phase tiled run against a plain per-tile loop, on small float32 stand-ins for the VAE and transformer, and
the calling conventions each phase uses for its model."""

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from PIL import Image

from invokeai.backend.flux.util import get_flux_vae_diffusers_config
from invokeai.backend.kandinsky_image_sr.upscale import (
    decode_tile,
    encode_tile,
    pil_to_tensor,
    predict_tile,
    raise_for_other_vae_scale,
    tensor_to_pil,
    upscale_tiles,
    vae_decode_autocast,
)

TILE = 64
LATENT_CHANNELS = 4
TIMESTEP = 0.244
_GENERATOR = torch.Generator().manual_seed(0)
_ENCODE = torch.randn(LATENT_CHANNELS, 3, generator=_GENERATOR)
_DECODE = torch.randn(3, LATENT_CHANNELS, generator=_GENERATOR)


def encode(pixels: torch.Tensor) -> torch.Tensor:
    """An 8x downsampling 'VAE encoder' with a channel mix."""
    return torch.einsum("oc,bchw->bohw", _ENCODE, F.avg_pool2d(pixels, 8))


def predict(latent: torch.Tensor) -> torch.Tensor:
    """A 'transformer' whose output depends on the whole tile, so tile order and content show."""
    return torch.tanh(latent.roll(1, dims=-1) + latent.mean())


def decode(latent: torch.Tensor) -> torch.Tensor:
    """An 8x upsampling 'VAE decoder' with a channel mix, overshooting [-1, 1] so the clamp matters."""
    return torch.einsum("oc,bchw->bohw", _DECODE, F.interpolate(latent, scale_factor=8, mode="nearest"))


def reference_upscale(image: torch.Tensor, factor: int) -> torch.Tensor:
    """The reference pipeline's per-tile loop, written out independently: pad, tile, then each tile through encode,
    transformer and decode in turn, Hann-blended with edge-facing halves flattened to one."""
    lq_tile = TILE // factor
    stride = int(lq_tile * 0.75)
    height, width = image.shape[-2:]
    padded = F.pad(image, (0, max(0, lq_tile - width), 0, max(0, lq_tile - height)), mode="replicate")

    def starts(length: int) -> list[int]:
        if length <= lq_tile:
            return [0]
        found = list(range(0, length - lq_tile, stride))
        return found if found[-1] + lq_tile >= length else [*found, length - lq_tile]

    def hann(first: bool, last: bool) -> torch.Tensor:
        w = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(TILE) / TILE)
        if first:
            w[: TILE // 2] = 1.0
        if last:
            w[TILE // 2 :] = 1.0
        return w

    tops, lefts = starts(padded.shape[-2]), starts(padded.shape[-1])
    out = torch.zeros(1, 3, padded.shape[-2] * factor, padded.shape[-1] * factor)
    weights = torch.zeros(1, 1, *out.shape[-2:])
    for row, top in enumerate(tops):
        for col, left in enumerate(lefts):
            tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
            if factor != 1:
                tile = F.interpolate(tile, size=(TILE, TILE), mode="bicubic", align_corners=False)
            lq = encode(tile.clamp(0.0, 1.0) * 2.0 - 1.0)
            corrected = lq - TIMESTEP * predict(lq)
            pixels = (decode(corrected).clamp(-1.0, 1.0) + 1.0) * 0.5
            window = hann(row == 0, row == len(tops) - 1)[:, None] * hann(col == 0, col == len(lefts) - 1)[None, :]
            out[:, :, top * factor : top * factor + TILE, left * factor : left * factor + TILE] += pixels * window
            weights[:, :, top * factor : top * factor + TILE, left * factor : left * factor + TILE] += window
    return (out / weights.clamp_min(1e-6))[:, :, : height * factor, : width * factor]


def random_image(height: int, width: int, seed: int = 0) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8))


def run(image: Image.Image, factor: int, **phases) -> torch.Tensor:
    return upscale_tiles(
        image,
        factor,
        TIMESTEP,
        encode=phases.get("encode", nullcontext(encode)),
        predict=phases.get("predict", nullcontext(predict)),
        decode=phases.get("decode", nullcontext(decode)),
        on_tile=phases.get("on_tile", lambda phase, step, total: None),
        tile_size=TILE,
    )


@pytest.mark.parametrize(
    ("height", "width", "factor"),
    [
        (5, 9, 4),  # smaller than one input tile: padded, then cropped back
        (37, 70, 4),  # several tiles, non-square
        (50, 23, 2),
        (100, 64, 1),
    ],
)
def test_three_phases_give_the_per_tile_result_at_input_size_times_factor(height: int, width: int, factor: int) -> None:
    image = random_image(height, width, seed=height)
    output = run(image, factor)
    assert output.shape == (1, 3, height * factor, width * factor)
    torch.testing.assert_close(output, reference_upscale(pil_to_tensor(image), factor), rtol=0, atol=0)


@pytest.fixture
def restored_default_dtype() -> Iterator[torch.dtype]:
    """torch's default dtype is process-wide: a test that changes it must not leave it changed for the others."""
    previous = torch.get_default_dtype()
    yield previous
    torch.set_default_dtype(previous)


@pytest.mark.parametrize("other", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("while_", ["the_blend_buffers_are_allocated", "a_window_is_built", "the_whole_run"])
def test_blending_stays_float32_when_the_default_dtype_changes(
    while_: str, other: torch.dtype, restored_default_dtype: torch.dtype
) -> None:
    """Another thread's `from_pretrained(torch_dtype=...)` changes torch's process-wide default dtype while it builds
    its model. The two points are apart, so each change is undone before the next one could hide it. The whole run
    holds wherever in it those tensors are created."""
    # 2x2 overlapping tiles, so every window keeps a Hann half on both axes.
    image = random_image(28, 28)
    control = run(image, 4)
    changes = 0

    def change() -> None:
        nonlocal changes
        changes += 1
        torch.set_default_dtype(other)

    def restore() -> None:
        torch.set_default_dtype(restored_default_dtype)

    # The buffers are allocated between the end of the transformer phase and the start of the decode.
    @contextmanager
    def predict_phase() -> Iterator[Callable]:
        yield predict
        if while_ == "the_blend_buffers_are_allocated":
            change()

    # A tile's window is built between its decode and the next `on_tile`, or the end of the phase for the last one.
    @contextmanager
    def decode_phase() -> Iterator[Callable]:
        if while_ == "the_blend_buffers_are_allocated":
            restore()

        def decode_then_change(latent: torch.Tensor) -> torch.Tensor:
            pixels = decode(latent)
            if while_ == "a_window_is_built":
                change()
            return pixels

        yield decode_then_change
        restore()

    try:
        if while_ == "the_whole_run":
            change()
            output = run(image, 4)
            assert torch.get_default_dtype() == other  # nothing in the run put it back
        else:
            output = run(image, 4, predict=predict_phase(), decode=decode_phase(), on_tile=lambda *_: restore())
    finally:
        restore()

    assert changes == {"the_blend_buffers_are_allocated": 1, "a_window_is_built": 4, "the_whole_run": 1}[while_]
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, control, rtol=0, atol=0)


def test_an_identity_model_at_1x_returns_the_input() -> None:
    """Blending normalizes: whatever the overlaps, a model that changes nothing leaves the image as it was."""
    image = random_image(90, 133, seed=1)
    output = run(
        image,
        1,
        encode=nullcontext(lambda x: x),
        predict=nullcontext(torch.zeros_like),
        decode=nullcontext(lambda x: x),
    )
    torch.testing.assert_close(output, pil_to_tensor(image), rtol=0, atol=1e-6)


def test_the_vae_gets_contiguous_tiles_at_1x() -> None:
    """At 1x a tile is a slice of the image, a channels-last view. The reference hands its VAE contiguous NCHW tiles,
    and the VAE's convolutions round differently on the other layout."""
    contiguous: list[bool] = []

    def encode_and_record(pixels: torch.Tensor) -> torch.Tensor:
        contiguous.append(pixels.is_contiguous())
        return torch.zeros(1, LATENT_CHANNELS, 128, 128)

    upscale_tiles(
        random_image(1100, 1050),
        1,
        TIMESTEP,
        encode=nullcontext(encode_and_record),
        predict=nullcontext(torch.zeros_like),
        decode=nullcontext(lambda latent: torch.zeros(1, 3, 1024, 1024)),
    )
    assert len(contiguous) == 4 and all(contiguous)


def test_each_phase_holds_its_model_alone_and_for_all_tiles() -> None:
    events: list[str] = []

    @contextmanager
    def phase(name: str, function: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[Callable]:
        events.append(f"enter {name}")

        def call(x: torch.Tensor) -> torch.Tensor:
            events.append(name)
            return function(x)

        yield call
        events.append(f"exit {name}")

    run(
        random_image(37, 20),
        4,
        encode=phase("encode", encode),
        predict=phase("predict", predict),
        decode=phase("decode", decode),
    )
    tiles = events.count("encode")
    assert tiles > 1
    assert events == [
        "enter encode",
        *["encode"] * tiles,
        "exit encode",
        "enter predict",
        *["predict"] * tiles,
        "exit predict",
        "enter decode",
        *["decode"] * tiles,
        "exit decode",
    ]


def test_progress_counts_every_tile_of_every_phase_and_can_stop_the_run() -> None:
    seen: list[tuple[str, int, int]] = []
    decode_entered = False

    @contextmanager
    def watched_decode() -> Iterator[Callable]:
        nonlocal decode_entered
        decode_entered = True
        yield decode

    def on_tile(phase: str, step: int, total: int) -> None:
        seen.append((phase, step, total))
        if phase == "Upscaling":
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run(random_image(37, 20), 4, decode=watched_decode(), on_tile=on_tile)
    tiles = len(seen) - 1
    assert seen == [*(("Encoding", step, 3 * tiles) for step in range(tiles)), ("Upscaling", tiles, 3 * tiles)]
    assert not decode_entered


def test_images_convert_to_and_from_unit_range_tensors() -> None:
    image = Image.new("RGB", (3, 2), (255, 128, 0))
    tensor = pil_to_tensor(image)
    assert tensor.shape == (1, 3, 2, 3)
    torch.testing.assert_close(tensor[0, :, 0, 0], torch.tensor([1.0, 128 / 255, 0.0]))
    assert tensor_to_pil(tensor).getpixel((2, 1)) == (255, 128, 0)


@pytest.mark.parametrize(
    ("device", "vae_dtype", "autocast_dtype"),
    [
        ("cuda", torch.bfloat16, torch.bfloat16),
        ("cuda", torch.float16, torch.float16),
        ("mps", torch.bfloat16, torch.bfloat16),
        ("cpu", torch.bfloat16, torch.bfloat16),
        ("cpu", torch.float16, None),
        ("cuda", torch.float32, None),
        ("xpu", torch.bfloat16, None),
    ],
)
def test_the_decode_runs_under_the_references_autocast(
    device: str, vae_dtype: torch.dtype, autocast_dtype: torch.dtype | None
) -> None:
    """The VAE's half precision on CUDA and MPS, bf16 on the CPU, nothing for a float32 VAE or elsewhere."""
    context = vae_decode_autocast(torch.device(device), vae_dtype)
    if autocast_dtype is None:
        assert not isinstance(context, torch.autocast)
    else:
        assert isinstance(context, torch.autocast)
        assert (context.device, context.fast_dtype) == (device, autocast_dtype)


def flux_like_vae() -> AutoencoderKL:
    """A tiny float32 `AutoencoderKL` with the FLUX.1 VAE's latent constants."""
    torch.manual_seed(0)
    return AutoencoderKL(
        latent_channels=16,
        block_out_channels=(8,),
        layers_per_block=1,
        norm_num_groups=8,
        scaling_factor=0.3611,
        shift_factor=0.1159,
    ).eval()


@torch.no_grad()
def test_the_latent_is_the_scaled_mode_without_the_flux_shift_and_the_decode_unscales_it() -> None:
    vae = flux_like_vae()
    pixels = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0)) * 2 - 1
    cpu = torch.device("cpu")

    latent = encode_tile(vae, pixels, cpu)

    expected = vae.encode(pixels).latent_dist.mode() * 0.3611
    torch.testing.assert_close(latent, expected, rtol=0, atol=0)
    torch.testing.assert_close(decode_tile(vae, latent, cpu), vae.decode(expected / 0.3611).sample, rtol=0, atol=0)


class _FlipRows(torch.nn.Module):
    """A transformer stand-in that is not symmetric in height and width: it flips the frame's rows."""

    def forward(self, hidden_states: torch.Tensor, timestep: float) -> torch.Tensor:
        assert hidden_states.shape == (1, 1, 4, 6, 2) and hidden_states.dtype == torch.bfloat16
        assert torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu") == torch.bfloat16
        assert timestep == 0.1
        return hidden_states.flip(2)


def test_the_transformer_gets_one_channels_last_bf16_frame_under_autocast_and_gives_it_back_channels_first() -> None:
    latent = torch.randn(1, 2, 4, 6, generator=torch.Generator().manual_seed(0))
    prediction = predict_tile(_FlipRows(), latent, 0.1, torch.device("cpu"))
    assert torch.equal(prediction, latent.to(torch.bfloat16).flip(2))


def test_the_flux_vae_passes_the_scale_check_when_the_default_dtype_changes_during_its_build() -> None:
    """torch's default dtype is process-global, and another thread's `from_pretrained(torch_dtype=...)` changes it
    while it instantiates a model. Here it changes once the encoder is built, so the decoder is built in another."""

    def change_dtype(module: torch.nn.Module, name: str, submodule: torch.nn.Module | None) -> None:
        if name == "encoder":
            torch.set_default_dtype(torch.bfloat16)

    previous = torch.get_default_dtype()
    hook = torch.nn.modules.module.register_module_module_registration_hook(change_dtype)
    try:
        raise_for_other_vae_scale(get_flux_vae_diffusers_config())
        assert torch.get_default_dtype() == torch.bfloat16  # the change happened
    finally:
        hook.remove()
        torch.set_default_dtype(previous)
