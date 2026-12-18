"""Qwen-Image-2.1's RGBA VAE: how a decode becomes an image, what an encode reads -- a canvas image or an edit's
reference -- and the tile geometry it runs in."""

from types import SimpleNamespace

import accelerate
import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLQwenImage21
from PIL import Image

from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.qwen_image_2_1 import vae as vae_module
from invokeai.backend.qwen_image_2_1.vae import (
    MIN_TILE_SIZE,
    SPATIAL_SCALE,
    SPEC,
    choose_tile_size,
    default_tile_size,
    estimate_working_memory,
    reference_size,
    tile_size_for_the_room_left,
    to_image,
    to_reference,
    to_vae_input,
    untiled_peak_bytes,
)
from invokeai.backend.util import wddm
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.qwen_image_vae import patch_qwen_image_vae_tiling
from invokeai.backend.working_memory import platform as platform_module
from invokeai.backend.working_memory.bounds import MAX_OVER_RESERVATION
from invokeai.backend.working_memory.coefficients import shipped_data
from invokeai.backend.working_memory.fit import SHIPPED_MARGIN


def _decode(alpha: torch.Tensor) -> torch.Tensor:
    """A (4, H, W) decode in [-1, 1]: mid-grey colour and the given alpha in 0..255."""
    rgb = torch.zeros(3, *alpha.shape)
    return torch.cat([rgb, (alpha.float() / 127.5 - 1)[None]])


def test_an_opaque_decode_is_saved_as_rgb() -> None:
    image = to_image(_decode(torch.full((64, 64), 252)))
    assert image.mode == "RGB"


def test_tiling_seams_in_alpha_do_not_make_an_opaque_image_transparent() -> None:
    alpha = torch.full((100, 100), 252)
    alpha[0, :5] = 181  # 0.05 % of pixels, as 256px tiles leave them
    assert to_image(_decode(alpha)).mode == "RGB"


def test_a_transparent_background_is_kept() -> None:
    alpha = torch.full((64, 64), 255)
    alpha[:, :32] = 0
    image = to_image(_decode(alpha))
    assert image.mode == "RGBA"
    assert image.getpixel((0, 0))[3] == 0 and image.getpixel((63, 0))[3] == 255


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_values_map_exactly_as_the_pipelines_postprocess(dtype: torch.dtype) -> None:
    from diffusers.image_processor import VaeImageProcessor

    generator = torch.Generator().manual_seed(0)
    decoded = (torch.rand(4, 64, 64, generator=generator) * 2.4 - 1.2).to(dtype)
    decoded[3] = 1.0
    expected = VaeImageProcessor(vae_scale_factor=16).postprocess(decoded[None], output_type="pil")[0]
    assert np.array_equal(np.asarray(to_image(decoded)), np.asarray(expected.convert("RGB")))


def test_an_encode_ignores_the_images_alpha() -> None:
    image = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
    pixels = to_vae_input(image)
    assert pixels.shape == (1, 4, 32, 32)
    assert torch.equal(pixels[0, 3], torch.ones(32, 32))
    assert pixels[0, 0].unique().tolist() == [1.0] and pixels[0, 1].unique().tolist() == [-1.0]


@pytest.fixture
def vae() -> AutoencoderKLQwenImage21:
    # Tiling is geometry on the module; a minimal network is enough to hold it.
    return AutoencoderKLQwenImage21(
        base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 1], num_res_blocks=1, temperal_downsample=[False]
    )


def test_tiles_stride_on_the_16px_grid_and_the_modules_geometry_is_restored(vae: AutoencoderKLQwenImage21) -> None:
    before = (vae.use_tiling, vae.tile_sample_min_height, vae.tile_sample_stride_height)
    with patch_qwen_image_vae_tiling(vae, 1008, SPATIAL_SCALE):
        assert vae.use_tiling
        assert (vae.tile_sample_min_height, vae.tile_sample_min_width) == (1008, 1008)
        # 3/4 of 1008 is 756, which the 8x Qwen-Image grid would keep; at 16x it must drop to 752.
        assert (vae.tile_sample_stride_height, vae.tile_sample_stride_width) == (752, 752)
    assert (vae.use_tiling, vae.tile_sample_min_height, vae.tile_sample_stride_height) == before


def test_the_geometry_is_restored_when_the_decode_fails(vae: AutoencoderKLQwenImage21) -> None:
    before = (vae.use_tiling, vae.tile_sample_min_height)
    with pytest.raises(RuntimeError), patch_qwen_image_vae_tiling(vae, 512, SPATIAL_SCALE):
        raise RuntimeError("out of memory")
    assert (vae.use_tiling, vae.tile_sample_min_height) == before


CPU = torch.device("cpu")
GPU = torch.device("cuda")


def _reserved(operation: str, size: int, tile: int | None, element_size: int, device: torch.device) -> int:
    return estimate_working_memory(operation, size, size, tile, element_size, device).reservation_bytes


def _reserved_frame(height: int, width: int, tile: int | None) -> int:
    return estimate_working_memory("decode", height, width, tile, 2, GPU).reservation_bytes


def _tile_term(height: int, width: int, tile: int | None) -> float:
    """What a bf16 decode's convolutions term prices: the part the untiled line holds."""
    estimate = estimate_working_memory("decode", height, width, tile, 2, GPU)
    return next(term.bytes for term in estimate.terms if term.name == "convolutions")


GIB = 1024**3


def _peak(operation: str, size: int, element_size: int) -> int:
    """A reservation without the shipped margin: the untiled peak the tiling decision prices where no point decides."""
    return int(_reserved(operation, size, None, element_size, GPU) / (1 + SHIPPED_MARGIN))


_W7900 = {"conv_backend": "miopen", "allocator": "native"}


def _measured(
    platform: dict[str, str], operation: str, dtype: str, height: int, width: int, tile: int | None = None
) -> int:
    """The shipped points' measured bytes, the largest as the tiling decision reads them, so a re-measure or a refit
    does not break what the test states."""
    return max(
        point.measured_bytes
        for data in shipped_data().values()
        for point in data.points
        if point.estimator == SPEC.id
        and point.platform == platform
        and point.features["operation"] == operation
        and point.features["dtype"] == dtype
        and (point.features["height"], point.features["width"], point.features["tile"]) == (height, width, tile)
    )


def _pin(monkeypatch: pytest.MonkeyPatch, conv_backend: str, allocator: str = "native", os: str = "linux") -> None:
    """Pin the platform a `GPU` estimate prices: the convolution backend, and the allocator and OS rather than the
    host's allocator backend and variables. No host's video-memory budget either: a test's card is as large as it says."""
    monkeypatch.setattr(torch.version, "hip", "10.0.0" if conv_backend == "miopen" else None)
    monkeypatch.setattr(wddm, "local_video_memory", lambda device: None)
    monkeypatch.setattr(
        platform_module, "_allocator_for", lambda device: allocator if device.type == "cuda" else "native"
    )
    monkeypatch.setattr(platform_module, "_host_os", lambda: os)


@pytest.mark.parametrize(
    ("operation", "size", "element_size", "expected"),
    [
        # The bf16 decode covers the RTX 4090's 8.38 GiB at 1024px by the shipped margin, past which it is measured.
        ("decode", 1152, 2, 8396 * 1152 * 1152 + 615 * 2**20),
        # The pricing shipped before the working-memory data: 4000 bytes per pixel per element byte, plus 0.6 GiB (to a MiB).
        ("encode", 1024, 2, 8000 * 1024 * 1024 + 615 * 2**20),
        ("decode", 1536, 4, 16000 * 1536 * 1536 + 615 * 2**20),
        ("encode", 1536, 4, 16000 * 1536 * 1536 + 615 * 2**20),
    ],
)
def test_on_cuda_an_untiled_operation_is_priced_on_the_stand_in(
    operation: str, size: int, element_size: int, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, "cudnn")
    assert _reserved(operation, size, None, element_size, GPU) == expected
    # With no point of this operation and dtype to read, the tiling decision prices that figure: it carries no margin.
    if (operation, element_size) != ("decode", 2):
        assert untiled_peak_bytes(operation, size, size, element_size, GPU) == expected
    # A tile covering the frame runs the single pass, and is priced as one.
    assert _reserved(operation, size, size, element_size, GPU) == expected


@pytest.mark.parametrize(
    ("height", "width", "tile_height"),
    # 1536^2 tiles, and 1152x1536 ones clamped to the frame: both past the step.
    [(2048, 2048, 1536), (1152, 2048, 1152)],
)
def test_on_miopen_a_tile_past_the_step_costs_what_the_frame_of_its_size_does(
    height: int, width: int, tile_height: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, "miopen")
    assert _tile_term(height, width, 1536) == _tile_term(tile_height, 1536, None)
    # The W7900's untiled 1536px decode measured 32.6 GiB.
    if tile_height == 1536:
        assert _tile_term(height, width, 1536) >= 32.6 * GIB


def test_on_cuda_a_large_frame_is_not_split_off_the_decode_line() -> None:
    features = {"operation": "decode", "height": 1536, "width": 1536, "tile": None, "dtype": "bf16"}
    assert SPEC.line({**features, "conv_backend": "cudnn"}).suffix == "decode_bf16"
    assert SPEC.line({**features, "conv_backend": "miopen"}).suffix == "decode_large_bf16"


def test_on_rocm_a_decode_is_priced_above_the_original_and_an_encode_below_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")
    original = 1024 * 1024 * 4000 * 2 + 615 * 2**20
    assert _reserved("encode", 1024, None, 2, GPU) < original < _reserved("decode", 1024, None, 2, GPU)
    # The reservation covers the W7900's measured 1024px decode.
    assert _reserved("decode", 1024, None, 2, GPU) >= _measured(_W7900, "decode", "bf16", 1024, 1024)
    # A VAE on the CPU of a ROCm build is not on MIOpen.
    assert _reserved("decode", 1024, None, 2, CPU) == 8396 * 1024 * 1024 + 615 * 2**20


def test_a_frame_is_tiled_when_either_side_exceeds_the_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")
    # A tile covering the frame runs the single pass; a side past the tile prices one tile.
    assert _reserved("decode", 1024, 1024, 2, GPU) == _reserved("decode", 1024, None, 2, GPU)
    tiled = estimate_working_memory("decode", 1024, 1536, 1024, 2, GPU).reservation_bytes
    assert tiled < estimate_working_memory("decode", 1024, 1536, None, 2, GPU).reservation_bytes


def test_a_tile_is_clamped_to_the_frame_per_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")
    # A 512x1536 frame in 1024px tiles runs tiles of 512x1024, and a 1536x512 one tiles of 1024x512.
    assert _tile_term(512, 1536, 1024) == _tile_term(512, 1024, None)
    assert _tile_term(1536, 512, 1024) == _tile_term(1024, 512, None)
    # What tiling adds grows with the tile on MIOpen, so it is the same for both, and less than a whole tile's.
    assert _reserved_frame(1536, 512, 1024) == _reserved_frame(512, 1536, 1024)

    def tiled(height: int, width: int) -> float:
        estimate = estimate_working_memory("decode", height, width, 1024, 2, GPU)
        return next(term.bytes for term in estimate.terms if term.name == "tiled")

    assert tiled(512, 1536) < tiled(1024, 1536)


def test_a_tile_prices_below_the_frame_it_covers_in_part(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")
    for tile in (512, 768, 1024):
        assert _reserved("decode", 2048, tile, 2, GPU) < _reserved("decode", 2048, None, 2, GPU)


@pytest.mark.parametrize(
    ("conv_backend", "allocator", "os", "frame", "tile"),
    [
        ("cudnn", "native", "linux", 2048, 1024),
        ("cudnn", "native", "linux", 2048, 768),
        ("cudnn", "native", "linux", 2048, 512),
        ("miopen", "native", "linux", 3072, 512),
        ("miopen", "native", "windows", 3072, 512),
        ("miopen", "native", "windows", 1536, 512),
        ("miopen", "expandable", "windows", 2048, 512),
    ],
)
def test_a_measured_tile_is_reserved(
    conv_backend: str, allocator: str, os: str, frame: int, tile: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, conv_backend, allocator, os)
    platform = {"conv_backend": conv_backend, "allocator": allocator} | ({"os": os} if os == "windows" else {})
    assert _reserved("decode", frame, tile, 2, GPU) >= _measured(platform, "decode", "bf16", frame, frame, tile)


def test_on_miopen_a_bf16_decode_past_the_step_prices_on_its_own_line(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")

    def per_pixel(height: int, width: int) -> float:
        return _tile_term(height, width, None) / (height * width)

    # Measured: 1248^2 12510 bytes per pixel, 1024x1536 (1.573 Mpx) 12067, 1264^2 12887, 1280^2 14382. The real jump is
    # between 1264^2 and 1280^2, and the step leaves the first two on the low line.
    low, large = per_pixel(1024, 1024), per_pixel(1600, 1600)
    assert large > low
    assert per_pixel(1248, 1248) == per_pixel(1024, 1536) == low
    # Exactly at the step is still below it.
    assert per_pixel(1000, 1580) == low
    assert per_pixel(1264, 1264) == per_pixel(1280, 1280) == large
    # Both sides of the step are reserved within the shared bound of what they measured.
    for height, width in ((1024, 1024), (1024, 1536)):
        measured = _measured(_W7900, "decode", "bf16", height, width)
        reserved = estimate_working_memory("decode", height, width, None, 2, GPU).reservation_bytes
        assert measured <= reserved <= MAX_OVER_RESERVATION * measured


def test_only_a_known_element_size_is_priced() -> None:
    with pytest.raises(ValueError, match="1-byte elements"):
        estimate_working_memory("decode", 1024, 1024, None, 1, CPU)
    with pytest.raises(ValueError, match="8-byte elements"):
        untiled_peak_bytes("decode", 1024, 1024, 8, CPU)


def test_on_rocm_the_tiling_decision_follows_the_measured_untiled_curve(
    monkeypatch: pytest.MonkeyPatch, vae_on
) -> None:
    _pin(monkeypatch, "miopen")
    decode_1024 = _measured(_W7900, "decode", "bf16", 1024, 1024)
    decode_1088 = _measured(_W7900, "decode", "bf16", 1088, 1088)
    # Measured points are their measured bytes; between two, the chord in bytes.
    assert untiled_peak_bytes("decode", 1024, 1024, 2, GPU) == decode_1024
    between = (1024 * 1088 - 1024 * 1024) / (1088 * 1088 - 1024 * 1024)
    expected = decode_1024 + (decode_1088 - decode_1024) * between
    assert untiled_peak_bytes("decode", 1024, 1088, 2, GPU) == pytest.approx(expected, abs=1)
    # Past the last measured area (1600px) it is that point plus what the peak grows by from it.
    last = untiled_peak_bytes("decode", 1600, 1600, 2, GPU)
    grown = _peak("decode", 2048, 2) - _peak("decode", 1600, 2)
    assert untiled_peak_bytes("decode", 2048, 2048, 2, GPU) == last + grown

    # On a card that holds less than the 1024px decode reserves but more than it measured, it stays whole; and an encode
    # reads its own curve, not the decode's (32.6 GiB at 1536px).
    ceiling = (decode_1024 + _reserved("decode", 1024, None, 2, GPU)) // 2
    monkeypatch.setattr(vae_module, "should_pretile_vae_decode", lambda limit, needed: needed > ceiling)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=48 * GIB))
    assert choose_tile_size("decode", 1024, 1024, 2, vae_on("cuda"), tiled=False, tile_size=768, auto_tile=True) is None
    assert untiled_peak_bytes("encode", 1536, 1536, 2, GPU) == _measured(_W7900, "encode", "bf16", 1536, 1536)
    assert choose_tile_size("encode", 1536, 1536, 2, vae_on("cuda"), tiled=False, tile_size=768, auto_tile=True) is None
    assert choose_tile_size("decode", 1536, 1536, 2, vae_on("cuda"), tiled=False, tile_size=768, auto_tile=True) == 768


def test_nothing_is_tiled_unless_asked_or_too_large(monkeypatch: pytest.MonkeyPatch, vae_on) -> None:
    # Stand in for the device: it holds 12 GiB of working memory.
    monkeypatch.setattr(vae_module, "should_pretile_vae_decode", lambda limit, needed: needed > 12 * GIB)

    def choose(size: int, **kwargs) -> int | None:
        defaults = {"tiled": False, "tile_size": 0, "auto_tile": True}
        return choose_tile_size("decode", size, size, 2, vae_on("cpu"), **(defaults | kwargs))

    assert choose(1024) is None
    # 2048x2048 untiled needs ~32 GiB: tiled, at the device's tile size.
    assert choose(2048) == 1024
    assert choose(2048, auto_tile=False) is None
    assert choose(1024, tiled=True) == 1024


@pytest.mark.parametrize(
    ("tiled", "height", "width", "total_gib", "tile"),
    [
        (False, 1024, 1536, 24, None),
        (True, 1024, 1024, 16, 768),
        (True, 1024, 4096, 24, 1024),
        (True, 512, 512, 24, None),
        (True, 784, 784, 24, 768),
    ],
    ids=[
        "one-pass",
        "requested-where-a-1024px-tile-never-runs",
        "requested-in-a-large-frame",
        "requested-where-every-tile-covers-the-frame",
        "requested-where-a-smaller-tile-costs-more",
    ],
)
def test_the_limit_is_asked_for_the_pass_in_question(
    tiled: bool, height: int, width: int, total_gib: int, tile: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a pass that does not fit at once the model cache may trim the allocator, so it has to hear the right size:
    the untiled one an automatic tiling may keep, or, for a requested tiling, the pass of the largest tile that splits
    the frame (at the frame itself), else the frame's one pass. A tile that covers the frame is priced in a frame no
    tile covers, and a 1024px tile of that does not fit half of a 16 GiB card, so that card runs 768px tiles at most.
    At 784x784 a 1024px tile covers the frame and 768px tiles split it; at 512x512 every tile covers it."""
    _pin(monkeypatch, "cudnn")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(total_memory=total_gib * GIB, is_integrated=False),
    )
    asked: list[tuple[int, float]] = []
    vae_info = SimpleNamespace(compute_device=GPU, untiled_pass_limit_bytes=lambda *args: asked.append(args))
    choose_tile_size("encode", height, width, 2, vae_info, tiled=tiled, tile_size=0, auto_tile=True)

    if tiled:
        needed = estimate_working_memory("encode", height, width, tile, 2, GPU).reservation_bytes
    else:
        needed = untiled_peak_bytes("encode", height, width, 2, GPU)
    assert asked == [(needed, 0.9)]


def _short_after_the_lock(limit_gib: float | None, before_gib: float = 13.0) -> SimpleNamespace:
    """A handle whose room reads `before_gib` GiB when the tiles are chosen and `limit_gib` after the lock (None: no
    reading), on a 16 GiB card priced as cuDNN: a 1152x1152 bf16 decode reserves 10.98 GiB as one pass (peaks at 10.45),
    9.08 GiB in 1024px tiles (over half the card), 5.49 in 768px and 2.93 in 512px."""
    return SimpleNamespace(
        compute_device=GPU,
        untiled_pass_limit_bytes=lambda *_: int(before_gib * GIB),
        pass_limit_after_lock_bytes=lambda _fraction: None if limit_gib is None else int(limit_gib * GIB),
    )


@pytest.mark.parametrize(
    ("side", "tiled", "saved", "auto", "limit_gib", "chosen", "after"),
    [
        # The pass the automatic path kept as one runs where the choice at the new limit would: half the card caps the
        # default tile (1024px would reserve 9.08 GiB, over the 8 GiB half, though it fits the 9.9 GiB).
        (1152, False, 0, True, 9.9, None, 768),
        (1152, False, 0, True, 3.0, None, 512),
        # The saved field's tiles come first where they fit, as in the choice.
        (1152, False, 512, True, 9.9, None, 512),
        (1152, False, 768, True, 3.0, None, 512),
        # A requested tiling with no field of its own takes the largest candidate that fits.
        (1152, True, 0, True, 3.0, 768, 512),
        # Where the pass fits what the lock left, or no tile needs less, nothing changes.
        (1152, False, 0, True, 12.0, None, None),
        (1152, True, 0, True, 6.0, 768, 768),
        (1152, True, 0, True, 0.5, 512, 512),
        (1152, False, 0, True, None, None, None),
        # A tile the field asked for with `tiled`, and an untiled pass with automatic tiling off, stay though the lock
        # left no room for them.
        (1152, True, 1024, True, 1.0, 1024, 1024),
        (1152, False, 0, False, 1.0, None, None),
        (1152, False, 512, False, 1.0, None, None),
        # A tile that covers a small frame is its one pass (2.78 GiB), and the smaller tile would need more (2.91).
        (528, True, 0, True, 2.5, 768, None),
    ],
    ids=[
        "one-pass-takes-the-default-the-choice-would-at-the-new-limit",
        "one-pass-and-almost-no-room",
        "the-saved-field-first-where-it-fits",
        "a-saved-field-that-does-not-fit-either",
        "requested",
        "the-pass-fits-what-the-lock-left",
        "the-tiles-fit-what-the-lock-left",
        "no-tile-is-smaller",
        "no-reading-after-the-lock",
        "a-field-tile-asked-for-with-tiled",
        "automatic-tiling-off",
        "automatic-tiling-off-and-a-saved-field",
        "a-small-frame-the-smaller-tile-needs-more-for",
    ],
)
def test_the_tile_after_the_lock_is_the_one_the_choice_picks_at_the_room_left(
    side: int,
    tiled: bool,
    saved: int,
    auto: bool,
    limit_gib: float | None,
    chosen: int | None,
    after: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a smaller pass than `chosen` comes out of the check after the lock, picked by the rule of the choice."""
    _pin(monkeypatch, "cudnn")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=16 * GIB, is_integrated=False)
    )
    handle = _short_after_the_lock(limit_gib)
    if auto and not tiled:
        # The premise of the automatic rows: before the lock the pass is kept whole, with or without a saved field.
        assert choose_tile_size("decode", side, side, 2, handle, tiled=tiled, tile_size=saved, auto_tile=auto) is None
    if side != 1152:
        assert choose_tile_size("decode", side, side, 2, handle, tiled=tiled, tile_size=saved, auto_tile=auto) == chosen

    result = tile_size_for_the_room_left(
        "decode", side, side, 2, handle, chosen, tiled=tiled, tile_size=saved, auto_tile=auto
    )

    assert result == (chosen if after is None else after)


def test_a_vae_on_the_cpu_is_tiled_only_on_request(vae_on) -> None:
    def choose(tiled: bool) -> int | None:
        return choose_tile_size("decode", 4096, 4096, 2, vae_on("cpu"), tiled=tiled, tile_size=0, auto_tile=True)

    assert choose(tiled=False) is None
    assert choose(tiled=True) == 1024


def test_the_default_tile_is_the_largest_whose_working_memory_fits_half_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin(monkeypatch, "miopen")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=42 * GIB))
    # On a 42 GiB MIOpen card a 1024px fp32 decode tile reserves 23.32 GiB, over half of it. A 1024px encode tile
    # (6.64 GiB) fits.
    assert default_tile_size("decode", 2048, 2048, 4, GPU, None) == 768
    assert default_tile_size("encode", 2048, 2048, 4, GPU, None) == 1024


@pytest.mark.parametrize("operation", ["decode", "encode"])
def test_the_default_tile_shrinks_as_the_frame_grows_where_the_frame_adds_to_it(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, "cudnn")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=24 * GIB, is_integrated=False)
    )
    # On cuDNN what tiling adds grows with the frame: the limit that just holds 768px tiles of a 2048px frame, or of one
    # with as many pixels, does not hold them at 4096px.
    limit = _reserved(operation, 2048, 768, 2, GPU)
    assert default_tile_size(operation, 2048, 2048, 2, GPU, limit) == 768
    assert default_tile_size(operation, 1024, 4096, 2, GPU, limit) == 768
    assert default_tile_size(operation, 4096, 4096, 2, GPU, limit) == 512
    assert default_tile_size(operation, 4096, 4096, 2, GPU, None) == 1024
    # Other programs fill the card: no tile fits, which is not the same as no limit.
    assert default_tile_size(operation, 4096, 4096, 2, GPU, 0) == 512


def test_an_integrated_cuda_default_tile_uses_current_host_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "cudnn")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(MemoryManager, "integrated_cuda_free", lambda _: 16 * GIB)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=64 * GIB, is_integrated=True)
    )

    assert default_tile_size("decode", 2048, 2048, 2, torch.device("cuda:1"), None) == 768


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_the_largest_tile_is_default_without_a_device_limit(device: str) -> None:
    assert default_tile_size("decode", 2048, 2048, 2, torch.device(device), None) == 1024


def test_an_unreported_card_size_uses_the_smallest_default_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "cudnn")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=0, is_integrated=False)
    )
    assert default_tile_size("decode", 2048, 2048, 2, torch.device("cuda:1"), None) == 512


@pytest.mark.parametrize(
    ("total_gib", "height", "width", "expected"),
    [(8, 512, 768, 512), (16, 1024, 768, 768), (16, 4096, 4096, 768), (24, 1024, 1024, 1024)],
    ids=["small-frame-small-card", "small-frame", "large-frame", "the-tile-covers-the-frame"],
)
def test_a_requested_tiling_picks_its_tile_for_a_frame_no_tile_covers(
    total_gib: int, height: int, width: int, expected: int, monkeypatch: pytest.MonkeyPatch, vae_on
) -> None:
    """Priced at a small frame, a larger tile would cover it, count as one pass and fit half of the card: a tile is not
    picked for covering the frame. One picked for a larger frame can still cover it, and the frame runs in one pass."""
    _pin(monkeypatch, "cudnn")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(total_memory=total_gib * GIB, is_integrated=False),
    )
    assert choose_tile_size("decode", height, width, 2, vae_on("cuda"), tiled=True, tile_size=0, auto_tile=True) == (
        expected
    )


@pytest.mark.parametrize(
    ("height", "width", "runs", "tile", "free_gib", "inactive_gib", "priced_at"),
    [
        (512, 2048, 1024, 1024, 7, 9, 1024),
        (512, 512, None, 768, 7, 9, 1024),
        (768, 768, None, 768, 7, 9, 1024),
        (512, 1024, 768, 768, 4.5, 9.5, 768),
    ],
    ids=[
        "a-frame-no-tile-covers",
        "a-frame-every-tile-covers",
        "a-frame-a-768px-tile-covers",
        "a-frame-one-side-of-which-a-tile-covers",
    ],
)
def test_a_requested_tiling_asks_for_no_trim_its_frame_does_not_need(
    windows_nvidia_card,
    allocator,
    vae_on,
    monkeypatch: pytest.MonkeyPatch,
    height,
    width,
    runs,
    tile,
    free_gib,
    inactive_gib,
    priced_at,
) -> None:
    """NVML reads `free_gib` free on a 24 GiB card next to a GPU that runs another session, and all but 1 GiB (0.5 in
    the last layout) of the allocator's 10 unused GiB lie between live tensors. A tile that covers the frame is priced
    in a frame no tile covers (a 1024px tile at 9.12 GiB, a 768px tile at 5.53), but no pass this tiling runs here takes
    as much: a 512x2048 frame runs its 1024px tiles, a frame every tile covers runs one pass, and a 512x1024 frame runs
    one pass of 4.70 GiB in the 1024px tile that covers it or 768px tiles of 3.94 GiB, which fit before any trim. Asked
    for the synthetic price, the cache would trim past that GPU for what it returns."""
    _pin(monkeypatch, "cudnn", "cudaMallocAsync", "windows")
    trims = allocator("backend:cudaMallocAsync")
    windows_nvidia_card.update(
        free=int(free_gib * GIB), reserved=17 * GIB, allocated=7 * GIB, inactive=int(inactive_gib * GIB)
    )
    monkeypatch.setattr(TorchDevice, "_another_generation_device_busy", classmethod(lambda cls: True))
    monkeypatch.setattr(TorchDevice, "runs_session_on", classmethod(lambda cls, device: True))
    assert _reserved_frame(height, width, runs) < free_gib * GIB < _reserved_frame(2048, 2048, priced_at)

    chosen = choose_tile_size("decode", height, width, 2, vae_on("cuda:0"), tiled=True, tile_size=0, auto_tile=False)

    assert chosen == tile
    assert trims == []


def test_an_encode_takes_its_own_default_tile(monkeypatch: pytest.MonkeyPatch, vae_on) -> None:
    _pin(monkeypatch, "miopen", "expandable", "windows")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=16 * GIB))
    # On a 16 GiB card with expandable segments a 1024px bf16 encode tile fits in half of it; a decode tile does not.
    choose = {"tiled": True, "tile_size": 0, "auto_tile": False}
    assert choose_tile_size("encode", 2048, 2048, 2, vae_on("cuda"), **choose) == 1024
    assert choose_tile_size("decode", 2048, 2048, 2, vae_on("cuda"), **choose) == 768


@pytest.mark.parametrize(
    ("conv_backend", "allocator", "os"),
    [
        ("cudnn", "native", "linux"),
        ("miopen", "native", "linux"),
        ("miopen", "expandable", "windows"),
        ("miopen", "native", "windows"),
    ],
)
@pytest.mark.parametrize(("tile", "below"), [(1024, 768), (768, 512)])
def test_the_default_bf16_decode_tile_changes_exactly_at_each_memory_tier(
    conv_backend: str, allocator: str, os: str, tile: int, below: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, conv_backend, allocator, os)
    # A tile is picked once its reservation, what tiling this frame adds included, fits half the card.
    threshold = 2 * _reserved("decode", 2048, tile, 2, GPU)
    for total, expected in ((threshold, tile), (threshold - 1, below)):
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device, total=total: SimpleNamespace(total_memory=total)
        )
        assert default_tile_size("decode", 2048, 2048, 2, GPU, None) == expected


@pytest.mark.parametrize(
    ("allocator", "os", "points"),
    [
        ("native", "linux", _W7900),
        # The RX 9060 XT's own points, under each allocator.
        ("native", "windows", {**_W7900, "os": "windows"}),
        ("expandable", "windows", {"conv_backend": "miopen", "allocator": "expandable", "os": "windows"}),
        # Off Windows expandable segments are priced as the native allocator.
        ("expandable", "linux", _W7900),
    ],
)
def test_the_tiling_decision_reads_the_points_of_the_platform_it_is_priced_as(
    allocator: str, os: str, points: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, "miopen", allocator, os)
    assert untiled_peak_bytes("decode", 1024, 1024, 2, GPU) == _measured(points, "decode", "bf16", 1024, 1024)
    assert untiled_peak_bytes("encode", 1536, 1536, 2, GPU) == _measured(points, "encode", "bf16", 1536, 1536)


def test_below_its_first_point_the_tiling_decision_takes_the_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")
    # The W7900's first untiled fp32 decode is at 1024px; scaled down to 512px through the origin it would drop the
    # line's base.
    assert untiled_peak_bytes("decode", 512, 512, 4, GPU) == _peak("decode", 512, 4)


def test_the_tiling_decision_never_falls_as_a_frame_grows_into_the_first_point(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen", "native", "windows")
    # Just below the RX 9060 XT's first untiled bf16 decode, 512px, even the reservation without its margin lies above
    # that point's bytes at 496x512.
    at_point = untiled_peak_bytes("decode", 512, 512, 2, GPU)
    reserved = estimate_working_memory("decode", 496, 512, None, 2, GPU).reservation_bytes
    assert reserved / (1 + SHIPPED_MARGIN) > at_point
    assert untiled_peak_bytes("decode", 496, 512, 2, GPU) == at_point


def test_one_point_decides_the_tiling_decision_from_its_size_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "cudnn")
    # One untiled bf16 decode is measured on cuDNN, at 1024px. Past it, the point plus the peak's growth from it.
    at_point = untiled_peak_bytes("decode", 1024, 1024, 2, GPU)
    assert at_point == _measured({"conv_backend": "cudnn", "allocator": "native"}, "decode", "bf16", 1024, 1024)
    grown = _peak("decode", 1152, 2) - _peak("decode", 1024, 2)
    assert untiled_peak_bytes("decode", 1152, 1152, 2, GPU) == at_point + grown


def test_the_tiling_decision_never_falls_across_the_w7900s_dip_below_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin(monkeypatch, "miopen")
    # The W7900's 1024x1536 decode (1.573 Mpx) peaked below the 1248x1248 one (1.558 Mpx); frames between them in area
    # must not decide below the smaller.
    shapes = sorted([(1248, 1248), (1088, 1440), (1248, 1264), (1024, 1536)], key=lambda shape: shape[0] * shape[1])
    decisions = [untiled_peak_bytes("decode", height, width, 2, GPU) for height, width in shapes]
    assert decisions == sorted(decisions)


@pytest.mark.parametrize("allocator", ["native", "cudaMallocAsync"])
@pytest.mark.parametrize(
    ("size", "total_gib", "tiled"),
    [
        # 8.38 GiB measured at 1024px; 1152px peaks near 10.45 GiB, under the 10.8 GiB ceiling of a 12 GiB card,
        # though it reserves 10.98.
        (1152, 12, False),
        # Below the point, the reservation without its margin: 6.99 GiB at 928px, under the 7.2 GiB ceiling of an 8 GiB
        # card though it reserves 7.33; 7.21 GiB at 944px, over it.
        (928, 8, False),
        (944, 8, True),
    ],
)
def test_on_nvidia_the_tiling_decision_grows_from_the_measured_point(
    size: int, total_gib: int, tiled: bool, allocator: str, monkeypatch: pytest.MonkeyPatch, vae_on
) -> None:
    _pin(monkeypatch, "cudnn", allocator)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=total_gib * GIB)
    )
    chosen = choose_tile_size("decode", size, size, 2, vae_on("cuda"), tiled=False, tile_size=0, auto_tile=True)
    assert (chosen is not None) == tiled


@pytest.mark.parametrize(("total_gib", "expected"), [(9.5, None), (9.3, 512)])
def test_on_nvidia_a_1024px_decode_tiles_on_its_measured_bytes(
    total_gib: float, expected: int | None, monkeypatch: pytest.MonkeyPatch, vae_on
) -> None:
    _pin(monkeypatch, "cudnn")
    total = int(total_gib * GIB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=total))
    # The tiling ceiling is 90% of the card: 9.18e9 bytes of 9.5 GiB, 8.99e9 of 9.3 GiB, around the 8997956485 measured.
    # The 8.80 GiB (9449M) reserved would tile on both.
    assert (
        choose_tile_size("decode", 1024, 1024, 2, vae_on("cuda"), tiled=False, tile_size=0, auto_tile=True) == expected
    )


def test_under_cuda_malloc_async_the_tiling_decision_reads_the_native_allocators_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # cudaMallocAsync has no untiled point of its own; native, which needs more, decides for it. A native fp32 decode
    # point at half its reservation, which no stand-in reproduces, shows which points decide.
    _pin(monkeypatch, "cudnn", "cudaMallocAsync")
    reserved = _reserved("decode", 1024, None, 4, GPU)
    data = dict(shipped_data())
    file = data["qwen_image_2_1_vae.json"]
    template = next(
        point for point in file.points if point.platform == {"conv_backend": "cudnn", "allocator": "native"}
    )
    native = template.model_copy(
        update={
            "features": {
                **template.features,
                "operation": "decode",
                "height": 1024,
                "width": 1024,
                "tile": None,
                "dtype": "fp32",
            },
            "measured_bytes": reserved // 2,
            "method": "reserved_peak",
            "in_fit": True,
        }
    )
    data["qwen_image_2_1_vae.json"] = file.model_copy(update={"points": [*file.points, native]})
    monkeypatch.setattr(vae_module, "shipped_data", lambda: data)
    vae_module._measured_untiled_peaks.cache_clear()
    try:
        assert untiled_peak_bytes("decode", 1024, 1024, 4, GPU) == reserved // 2
    finally:
        vae_module._measured_untiled_peaks.cache_clear()


@pytest.mark.parametrize("wider_first", [False, True])
def test_the_tiling_decision_reads_the_larger_of_two_shapes_of_one_area(
    wider_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, "miopen")
    expected = untiled_peak_bytes("decode", 1024, 1024, 2, GPU)
    data = dict(shipped_data())
    file = data["qwen_image_2_1_vae.json"]
    measured = next(
        point
        for point in file.points
        if point.platform == {"conv_backend": "miopen", "allocator": "native"}
        and point.features["operation"] == "decode"
        and point.features["dtype"] == "bf16"
        and point.features["height"] == point.features["width"] == 1024
    )
    # A 512x2048 decode, the same area as 1024x1024, at twice its bytes, read before or after it.
    wider = measured.model_copy(
        update={
            "features": {**measured.features, "height": 512, "width": 2048},
            "measured_bytes": 2 * measured.measured_bytes,
        }
    )
    points = [wider, *file.points] if wider_first else [*file.points, wider]
    data["qwen_image_2_1_vae.json"] = file.model_copy(update={"points": points})
    monkeypatch.setattr(vae_module, "shipped_data", lambda: data)
    vae_module._measured_untiled_peaks.cache_clear()
    try:
        assert untiled_peak_bytes("decode", 1024, 1024, 2, GPU) == 2 * expected
    finally:
        vae_module._measured_untiled_peaks.cache_clear()


@pytest.mark.parametrize(
    "update",
    [{"in_fit": False}, {"method": "probe_demand"}, {"version": 2}],
    ids=["out_of_fit", "lower_bound_only", "other_version"],
)
def test_the_tiling_decision_ignores_points_that_cap_no_line(update: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _pin(monkeypatch, "miopen")
    expected = untiled_peak_bytes("decode", 1024, 1024, 2, GPU)
    data = dict(shipped_data())
    file = data["qwen_image_2_1_vae.json"]
    measured = next(
        point
        for point in file.points
        if point.platform == {"conv_backend": "miopen", "allocator": "native"}
        and point.features["operation"] == "decode"
        and point.features["dtype"] == "bf16"
        and point.features["height"] == point.features["width"] == 1024
    )
    extra = measured.model_copy(update={"measured_bytes": 2 * measured.measured_bytes, **update})
    data["qwen_image_2_1_vae.json"] = file.model_copy(update={"points": [*file.points, extra]})
    monkeypatch.setattr(vae_module, "shipped_data", lambda: data)
    vae_module._measured_untiled_peaks.cache_clear()
    try:
        assert untiled_peak_bytes("decode", 1024, 1024, 2, GPU) == expected
    finally:
        vae_module._measured_untiled_peaks.cache_clear()


def test_the_shipped_data_agrees_with_itself() -> None:
    """A stand-in entry copied from another goes stale silently when its source is refitted; and a point's estimate
    reads its backend from its features, which must name the platform it was measured on."""
    entries = {
        tuple(sorted(entry.platform.items())): entry.values
        for data in shipped_data().values()
        for entry in data.coefficients
        if entry.estimator == "vae.qwen_image_2_1"
    }
    copies = {
        (("allocator", "cudaMallocAsync"), ("conv_backend", "cudnn")): (
            ("allocator", "native"),
            ("conv_backend", "cudnn"),
        ),
    }
    for copy, source in copies.items():
        assert entries[copy] == entries[source], copy
    for data in shipped_data().values():
        for point in data.points:
            if point.estimator == "vae.qwen_image_2_1":
                assert point.features["conv_backend"] == point.platform["conv_backend"], point.provenance


# What the RX 9060 XT measured against the W7900 at the same features: the scale a Windows stand-in takes the W7900's
# line at, by allocator and line. Bytes as measured, so a stand-in solved back from a bound rather than grounded shows.
_RX9060XT_OVER_W7900 = {
    ("native", "decode_large_bf16"): 15099494400 / 12683575296,  # the 1024px bf16 decode
}


def test_a_stand_in_on_an_amd_entry_is_grounded_and_covers_its_own_points() -> None:
    """A stand-in on Windows stands for what the RX 9060 XT did not measure: the W7900's line at the ratio the two
    measured at the same features, or, where expandable segments have no decode step, the entry's own decode line. Either
    way it covers the entry's own points on that line by the shipped margin, as `build_shipped` raises it to."""
    entries = [
        entry
        for data in shipped_data().values()
        for entry in data.coefficients
        if entry.estimator == "vae.qwen_image_2_1" and entry.platform["conv_backend"] == "miopen"
    ]
    points = [point for data in shipped_data().values() for point in data.points if point.estimator == SPEC.id]
    w7900 = next(entry.values for entry in entries if "os" not in entry.platform)
    checked = 0
    for entry in (entry for entry in entries if "os" in entry.platform):
        allocator = entry.platform["allocator"]
        for line in {name[2:] for name in entry.stand_ins}:
            k, b = entry.values[f"k_{line}"], entry.values[f"b_{line}"]
            if (allocator, line) == ("expandable", "decode_large_bf16"):
                floor = (entry.values["k_decode_bf16"], entry.values["b_decode_bf16"])
            else:
                scale = _RX9060XT_OVER_W7900[(allocator, line)]
                floor = (scale * w7900[f"k_{line}"], scale * w7900[f"b_{line}"])
            assert k >= floor[0] and b >= floor[1], (entry.platform, line)
            for point in points:
                placed = SPEC.line(point.features)
                if point.platform == entry.platform and placed.suffix == line and placed.sits_on is None:
                    assert k * placed.size + b >= 1.05 * point.measured_bytes, (entry.platform, placed.label)
            checked += 1
    assert checked == len(_RX9060XT_OVER_W7900) + 1, "a stand-in nobody grounded, or the check is broken"


def test_a_tiled_stand_in_on_cudnn_prices_at_least_two_rgba_copies_of_the_frame_and_a_tile_margin() -> None:
    """Nothing else holds a tiled stand-in no point measures. On cuDNN the tiled line is over the frame's pixels: the
    slope is two RGBA copies of the image, 8 elements per pixel; the base at least the margin at a 768px tile, 266 MiB in
    bf16, scaled by the element size. (MIOpen's tiled stand-ins, over the tile's pixels, are the W7900's lines scaled.)"""
    elements = {"bf16": 2, "fp32": 4}
    checked = 0
    for data in shipped_data().values():
        for entry in data.coefficients:
            if entry.estimator != "vae.qwen_image_2_1" or entry.platform["conv_backend"] != "cudnn":
                continue
            for line in {name[2:] for name in entry.stand_ins if "_tiled_" in name}:
                element = elements[line.rsplit("_", 1)[1]]
                assert entry.values[f"k_{line}"] >= 8 * element, (entry.platform, line)
                assert entry.values[f"b_{line}"] >= 133 * element * 2**20, (entry.platform, line)
                checked += 1
    assert checked, "the check is broken"


@pytest.mark.parametrize(
    ("dedicated", "limit", "expected"),
    [(True, None, 512), (False, None, 1024), (False, 7 * GIB, 768)],
    ids=["discrete", "integrated", "integrated-with-a-limit"],
)
def test_a_discrete_xpu_picks_its_tile_from_its_memory(
    dedicated: bool, limit: int | None, expected: int, monkeypatch
) -> None:
    monkeypatch.setattr("invokeai.backend.util.devices.xpu_device_is_integrated", lambda _: not dedicated)
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda device: SimpleNamespace(total_memory=8 * GIB))
    # Priced as cuDNN: on 8 GiB only a 512px bf16 decode tile (2.93 GiB) fits in half. An integrated XPU shares system
    # RAM and keeps the largest tile (9.12 GiB), unless that is more than one pass may take.
    assert default_tile_size("decode", 2048, 2048, 2, torch.device("xpu"), limit) == expected


def test_a_tile_size_field_below_the_floor_is_raised_to_it(vae_on) -> None:
    assert (
        choose_tile_size("decode", 2048, 2048, 2, vae_on("cpu"), tiled=True, tile_size=16, auto_tile=False)
        == MIN_TILE_SIZE
    )
    assert choose_tile_size("decode", 2048, 2048, 2, vae_on("cpu"), tiled=True, tile_size=768, auto_tile=False) == 768


@pytest.mark.parametrize(
    ("precision", "expected"),
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32)],
)
def test_the_pipelines_vae_loads_at_the_configured_precision_but_never_float16(
    precision: torch.dtype, expected: torch.dtype, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel
    from invokeai.backend.model_manager.taxonomy import SubModelType

    loaded: dict[str, torch.dtype] = {}

    class _VAE:
        @staticmethod
        def from_pretrained(_path, *, torch_dtype, **_kwargs):
            loaded["dtype"] = torch_dtype
            return torch.nn.Identity()

    loader = object.__new__(QwenImage21DiffusersModel)
    loader._torch_dtype = precision
    loader._torch_device = torch.device("cpu")
    monkeypatch.setattr(loader, "get_hf_load_class", lambda *_args: _VAE)

    loader._load_model(SimpleNamespace(path=str(tmp_path)), SubModelType.VAE)

    assert loaded["dtype"] is expected


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        # sqrt(1024^2 * 5/3) = 1322.0 -> 41.3 x 32 -> 1312; 1322.0 / (5/3) = 793.2 -> 24.8 x 32 -> 800.
        ((500, 300), (1312, 800)),
        ((1024, 1024), (1024, 1024)),
        # sqrt(1024^2 * 3) = 1773.6 -> 1760; 591.2 -> 576.
        ((3000, 1000), (1760, 576)),
    ],
)
def test_a_reference_is_read_at_one_megapixel_on_the_32px_grid(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    assert reference_size(*size) == expected


def test_a_reference_encodes_exactly_as_the_pipeline_preprocesses_it() -> None:
    from diffusers.image_processor import VaeImageProcessor

    generator = torch.Generator().manual_seed(0)
    pixels = torch.randint(0, 256, (300, 500, 4), generator=generator, dtype=torch.uint8).numpy()
    image = Image.fromarray(pixels, mode="RGBA")
    width, height = reference_size(*image.size)
    expected = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64).preprocess(
        image, width=width, height=height
    )

    # The alpha is the reference's own, unlike a canvas encode.
    assert torch.equal(to_vae_input(to_reference(image), keep_alpha=True), expected.float())


@pytest.mark.parametrize(
    ("height", "width", "field", "expected"),
    [
        (1024, 1024, 0, 768),
        (1024, 1024, 2048, 768),
        (1024, 1024, 512, 512),
        (896, 1152, 1024, 768),
    ],
    ids=["no-field", "field-covers-the-frame", "field-fits", "fields-tiles-do-not-fit"],
)
def test_up_front_tiling_picks_tiles_that_fit_the_room_the_check_allowed(
    height: int, width: int, field: int, expected: int, vae_on, windows_nvidia_card, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 24 GiB card with another program next to us: NVML reads 7 GiB free, less than these bf16 decodes peak at
    (8.38 GiB at 1024x1024). Half the card (12 GiB) would allow 1024px tiles, but they cover the square frame, and one
    of them reserves 8.05 GiB of the wide one's 8.67. A saved field counts only if its tiles fit; asked for with
    `tiled`, it is taken as it is."""
    _pin(monkeypatch, "cudnn", "native", "windows")
    windows_nvidia_card["free"] = 7 * GIB
    vae = vae_on("cuda")

    def choose(tiled: bool) -> int | None:
        return choose_tile_size("decode", height, width, 2, vae, tiled=tiled, tile_size=field, auto_tile=True)

    assert choose(tiled=False) == expected
    assert estimate_working_memory("decode", height, width, expected, 2, GPU).reservation_bytes <= 7 * GIB
    if field:
        assert choose(tiled=True) == field


@pytest.mark.parametrize(("tile", "in_tiles"), [(768, True), (1024, False), (None, False)])
@pytest.mark.parametrize("operation", ["decode", "encode"])
def test_diffusers_tiles_a_frame_exactly_where_it_is_priced_in_tiles(
    operation: str, tile: int | None, in_tiles: bool
) -> None:
    """A 1024x1024 frame on the real VAE class: which path its own size check takes, without running the model."""
    with accelerate.init_empty_weights():
        vae = AutoencoderKLQwenImage21()
    taken: list[str] = []

    def stop(path: str):
        def forward(*args, **kwargs):
            taken.append(path)
            raise RuntimeError("stop before the model runs")

        return forward

    vae.tiled_decode = vae.tiled_encode = stop("tiles")
    vae.decoder.forward = vae.encoder.forward = stop("one pass")
    latents = torch.empty(1, vae.config.z_dim, 1, 64, 64, device="meta")
    image = torch.empty(1, 4, 1, 1024, 1024, device="meta")
    with patch_qwen_image_vae_tiling(vae, tile, SPATIAL_SCALE), pytest.raises(RuntimeError, match="stop before"):
        vae.decode(latents) if operation == "decode" else vae.encode(image)

    assert taken == ["tiles" if in_tiles else "one pass"]
    priced = estimate_working_memory(operation, 1024, 1024, tile, 2, CPU)
    assert (priced.features["tile"] is not None) is in_tiles
