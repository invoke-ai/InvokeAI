"""Qwen-Image-2.1's RGBA VAE: working memory, tile choice, and how an RGBA decode becomes an image.

The tile geometry itself is applied by `patch_qwen_image_vae_tiling`, which this VAE shares with the Qwen-Image
and Wan VAEs (same tiling attributes, 16x instead of 8x).
"""

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch
from PIL import Image

from invokeai.backend.model_manager.memory_capacity import execution_capacity_bytes
from invokeai.backend.util.vae_working_memory import (
    VAE_PRETILE_VRAM_FRACTION,
    automatic_tile_size,
    note_smaller_pass_after_lock,
    should_pretile_vae_decode,
)
from invokeai.backend.working_memory.coefficients import find_entry, shipped_data
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import SHIPPED_MARGIN, Line, convolution_line
from invokeai.backend.working_memory.platform import Platform, platform_for, priced_as
from invokeai.backend.working_memory.spec import EstimatorSpec, register

if TYPE_CHECKING:
    from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig

SPATIAL_SCALE = 16

# Peak reserved memory of an encode or decode, on the convolution lines of `backend/util/vae_working_memory.py`:
# `k_<line>` bytes per output pixel plus `b_<line>` bytes, per convolution backend, allocator (`platform_for`) and, where
# an entry names it, OS. The coefficients and the measured points that bound them are in
# `backend/working_memory/data/qwen_image_2_1_vae.json`; `backend/working_memory/fit.py` explains how they are fitted.
# This VAE is far hungrier than the family's: a 1024px bf16 decode peaks at 8.38 GiB on an RTX 4090, 11.81 GiB on a W7900
# on Linux, and 14.06 GiB (10.49 GiB with expandable segments) on an RX 9060 XT on Windows.
#
# On MIOpen the bf16 decode steps up from ~12.5 KB per pixel to ~14.4 KB between 1264px and 1280px on the W7900, so frames
# past the step price on a line of their own, `decode_large_bf16` (the RX 9060 XT with expandable segments has no step,
# and its entry prices that line as its own decode line). A tiled operation prices its tile on the untiled line, the
# tile clamped to the frame per axis, plus `tiled_<operation>_<dtype>` for what tiling adds (`fit.Line.sits_on`): over
# the tile's pixels on MIOpen, over the frame's on cuDNN, whose stand-in is two RGBA copies of the image.
_LINES = ("decode_bf16", "decode_fp32", "encode_bf16", "encode_fp32")
_COEFFICIENTS = frozenset(
    f"{part}_{line}"
    for part in ("k", "b")
    for line in (*_LINES, *(f"tiled_{line}" for line in _LINES), "decode_large_bf16")
)
_DTYPES = {2: "bf16", 4: "fp32"}
_MIOPEN_DECODE_STEP_PIXELS = 1_580_000


def _dtype(element_size: int) -> str:
    """The dtype of a VAE with elements this wide. Two bytes are bf16: the loader never holds this VAE in fp16."""
    dtype = _DTYPES.get(element_size)
    if dtype is None:
        raise ValueError(f"Qwen-Image-2.1's VAE has no working-memory lines for {element_size}-byte elements.")
    return dtype


def _untiled_line(suffix: str, pixels: int, features: Mapping[str, FeatureValue]) -> str:
    """The untiled line `pixels` price on: past MIOpen's step, a bf16 decode's own."""
    stepped = (
        suffix == "decode_bf16" and features.get("conv_backend") == "miopen" and pixels > _MIOPEN_DECODE_STEP_PIXELS
    )
    return "decode_large_bf16" if stepped else suffix


def _line(features: Mapping[str, FeatureValue]) -> Line | None:
    """`convolution_line`, without the assembly phase, and with what lies past MIOpen's bf16 decode step on its own line:
    an untiled frame, and a tile that large, which costs what the frame of its size does. On MIOpen what tiling adds
    grows with the tile, not the frame, so the tiled line's size there is the tile's area; cuDNN's is the frame's.

    The features' `tile` is None where the tile covers the frame (`estimate_working_memory`)."""
    line = convolution_line(features)
    if line is None:
        return None
    if line.sits_on is not None:
        beneath, tile_area = line.sits_on
        size = tile_area if features.get("conv_backend") == "miopen" else line.size
        # shortcut: on MIOpen nothing here grows with the frame, but tile peaks do (W7900 bf16 decodes by ~78 B/px at a
        # 512px tile, ~136 at 768, ~220 at 1024; fp32 512px tiles ~19, ~26-28 on the RX with expandable segments). The
        # reservation covers the measured frames only. W7900: decodes to 5120px, encodes to 4096px, every dtype and
        # tile. RX 9060 XT (Windows), largest frame per tile 512/768/1024: bf16 decodes 6144 at each; fp32 decodes
        # 6144/2048/3072; bf16 encodes 5120/5120/5120; fp32 encodes 4096/4096/4096. Extending each line's last measured
        # segment crosses its reservation from ~4200px (encodes: W7900 bf16 768px tiles, RX fp32 512px tiles) and
        # ~5490px (decodes: W7900 bf16 512px tiles; RX from ~5870, fp32 1024px tiles). Tiles above 1024px are measured
        # nowhere: their reservations extrapolate the lines, and an AMD encode there reserves less than the formula this
        # replaced. Measure them and add terms if needed.
        return line._replace(size=size, sits_on=(_untiled_line(beneath, tile_area, features), tile_area), assembly=None)
    return line._replace(suffix=_untiled_line(line.suffix, line.size, features))


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    line = _line(features)
    assert line is not None, "an estimate's features always place it on a line"
    if line.sits_on is None:
        return (
            WorkingMemoryTerm.fitted("convolutions", f"k_{line.suffix}", line.size, values),
            WorkingMemoryTerm.fitted("convolution_base", f"b_{line.suffix}", 1, values),
        )
    beneath, tile_area = line.sits_on
    return (
        WorkingMemoryTerm.fitted("convolutions", f"k_{beneath}", tile_area, values),
        WorkingMemoryTerm.fitted("convolution_base", f"b_{beneath}", 1, values),
        WorkingMemoryTerm.fitted("tiled", f"k_{line.suffix}", line.size, values),
        WorkingMemoryTerm.fitted("tiled_base", f"b_{line.suffix}", 1, values),
    )


SPEC = register(
    EstimatorSpec(
        id="vae.qwen_image_2_1",
        version=1,
        coefficients=_COEFFICIENTS,
        platform_keys=("conv_backend", "allocator"),
        terms=_terms,
        line=_line,
    )
)

# Tiles of 256px (diffusers' default) leave visible seams: against an untiled fp32 decode a 2048x2048 image came
# to 35.6 dB with alpha off by up to 73/255; 1024px tiles reach 47.7 dB and 16/255. Smaller tiles only where
# memory forces them.
_TILE_SIZES = (1024, 768, 512)
# A cost floor for the node field: at 16x a 256px tile is 16 latents, and the tile count grows with the inverse
# square of the size -- a 32px tile would decode a 2048x2048 image as ~16k tiles.
MIN_TILE_SIZE = 256


def estimate_working_memory(
    operation: Literal["encode", "decode"],
    height: int,
    width: int,
    tile_size: int | None,
    element_size: int,
    device: torch.device,
) -> WorkingMemoryEstimate:
    """The working memory an encode or decode of a `height` x `width` image needs on `device`, untiled or in
    `tile_size` tiles. `element_size` is the byte width of the VAE's dtype: 2 is bf16, 4 fp32."""
    covering = tile_size is None or (tile_size >= height and tile_size >= width)
    features = {
        "operation": operation,
        "height": height,
        "width": width,
        # The VAE tiles only when a side is larger than the tile; a tile covering the frame runs the single pass.
        "tile": None if covering else tile_size,
        "dtype": _dtype(element_size),
        "conv_backend": priced_as(platform_for(device)).conv_backend,
    }
    return SPEC.estimate(features, device)


@functools.cache
def _measured_untiled_peaks(operation: str, platform: Platform, dtype: str) -> tuple[tuple[int, int, int, int], ...]:
    """The shipped untiled points of `operation` in `dtype` that cap the line where `platform` is priced, as (area,
    bytes, height, width) by area, the bytes a running maximum: the W7900's 1024x1536 decode peaked below the smaller
    1248x1248 one, and the decision must not fall as a frame grows. Where a non-native allocator has no point of this
    operation and dtype (cuDNN under `cudaMallocAsync`), the native allocator's, which `priced_as` documents as the
    larger."""
    data = shipped_data().values()
    entries = [entry for file in data for entry in file.coefficients]
    priced = {key: str(value) for key, value in dataclasses.asdict(priced_as(platform)).items()}
    measured_on = find_entry(entries, SPEC.id, SPEC.version, priced, str(priced)).platform
    peaks: dict[int, tuple[int, int, int]] = {}
    for file in data:
        for point in file.points:
            features = point.features
            if (
                point.estimator == SPEC.id
                and point.version == SPEC.version
                and point.in_fit
                and point.holds_upper_bound
                and point.platform == measured_on
                and features["operation"] == operation
                and features["tile"] is None
                and features["dtype"] == dtype
            ):
                height, width = cast(int, features["height"]), cast(int, features["width"])
                if point.measured_bytes > peaks.get(height * width, (0,))[0]:
                    peaks[height * width] = (point.measured_bytes, height, width)
    if not peaks and platform.allocator != "native":
        return _measured_untiled_peaks(operation, dataclasses.replace(platform, allocator="native"), dtype)
    running = 0
    measured = []
    for area, (peak, height, width) in sorted(peaks.items()):
        running = max(running, peak)
        measured.append((area, running, height, width))
    return tuple(measured)


def untiled_peak_bytes(
    operation: Literal["encode", "decode"], height: int, width: int, element_size: int, device: torch.device
) -> int:
    """What an untiled encode or decode is expected to peak at, for the up-front tiling decision only.

    The reservation carries up to 1.3x headroom over the measured points; deciding to tile on it would tile frames
    that fit, and tiled output is not pixel-identical. So within the measured untiled points of the platform the device
    is priced as (each OS-specific entry has its own) this is the chord between the two neighbouring points, in bytes,
    and past the last one that point's bytes plus what the peak grows by from it. One point decides from its own size
    on: cuDNN's, so a 1024px decode on NVIDIA tiles on its measured 8.38 GiB rather than on what it reserves. Around
    the points the peak is the reservation without `fit.SHIPPED_MARGIN`, which a line fitted or raised on them carries:
    below the first point (which keeps the line's base that a proportional scaling of the point would drop, but never
    more than the first point's bytes, so the decision does not fall as a frame grows into it) and its growth past the
    last. cuDNN is measured at 1024px only, so its growth past that rests on the stand-in slope. With no point at all
    (cuDNN's fp32 decode and both encodes, the original pricing, which carries no margin) it is the reservation.
    """
    peaks = _measured_untiled_peaks(operation, platform_for(device), _dtype(element_size))

    def reserved(height: int, width: int) -> int:
        reservation = estimate_working_memory(operation, height, width, None, element_size, device).reservation_bytes
        return int(reservation / (1 + SHIPPED_MARGIN))

    area = height * width
    if not peaks:
        return estimate_working_memory(operation, height, width, None, element_size, device).reservation_bytes
    if area < peaks[0][0]:
        return min(reserved(height, width), peaks[0][1])
    last_area, last_bytes, last_height, last_width = peaks[-1]
    if area > last_area:
        return last_bytes + reserved(height, width) - reserved(last_height, last_width)
    for (previous_area, previous_bytes, *_), (measured_area, measured_bytes, *_) in zip(peaks, peaks[1:], strict=False):
        if area <= measured_area:
            span = (measured_bytes - previous_bytes) / (measured_area - previous_area)
            return int(previous_bytes + span * (area - previous_area))
    return last_bytes


def _largest_tile_within(budget: float, reservation: Callable[[int], int]) -> int:
    """The largest of `_TILE_SIZES` whose `reservation(tile)` is at most `budget`, the smallest where none is."""
    for size in _TILE_SIZES:
        if reservation(size) <= budget:
            return size
    return _TILE_SIZES[-1]


def _half_of_the_device(device: torch.device) -> float:
    """What one tile may take of `device`'s memory by its estimate: half of it, no cap where its size is unknown."""
    total = execution_capacity_bytes(device, purpose="vae_tile")
    return math.inf if total is None else total // 2


def default_tile_size(
    operation: Literal["encode", "decode"],
    height: int,
    width: int,
    element_size: int,
    device: torch.device,
    limit_bytes: int | None,
) -> int:
    """The largest tile in which a `height` x `width` frame takes at most half the device's memory by its estimate, and
    no more than `limit_bytes`, what one pass may take (None: no limit). On cuDNN what tiling adds grows with the frame,
    so a tile that fits a small frame can be too large for a big one."""
    budget = min(_half_of_the_device(device), math.inf if limit_bytes is None else limit_bytes)
    return _largest_tile_within(
        budget,
        lambda size: estimate_working_memory(operation, height, width, size, element_size, device).reservation_bytes,
    )


def _selection_price(
    operation: Literal["encode", "decode"], height: int, width: int, element_size: int, device: torch.device
) -> Callable[[int], int]:
    """What a requested tiling prices each default tile at (`choose_tile_size`). A tile that covers both sides of the
    frame runs its single pass, which a smaller tile that splits the frame can cost more than, so it is not picked for
    covering the frame: it is priced at a frame that no tile covers. A tile that splits the frame is priced at the
    frame itself, since growing its short side would price it above what it runs at."""
    synthetic = 2 * _TILE_SIZES[0]

    def price(tile: int) -> int:
        covering = tile >= height and tile >= width
        frame = (synthetic, synthetic) if covering else (height, width)
        return estimate_working_memory(operation, *frame, tile, element_size, device).reservation_bytes

    return price


def _requested_tile_size(price: Callable[[int], int], device: torch.device, limit_bytes: int | None) -> int:
    """The tile a requested tiling with no field of its own takes: the largest by `price` within half of the device and
    `limit_bytes` (None: no limit), the smallest where none is."""
    return _largest_tile_within(
        min(_half_of_the_device(device), math.inf if limit_bytes is None else limit_bytes), price
    )


def _automatic_tile_size(
    operation: Literal["encode", "decode"],
    height: int,
    width: int,
    element_size: int,
    device: torch.device,
    limit_bytes: int | None,
    field: int | None,
) -> int | None:
    """The tile an automatic tiling takes for a pass that `limit_bytes` refused as a whole: the field's size (None: the
    default's) if its tiles fit the limit, else the default size (`default_tile_size`), or whichever needs less where
    neither fits; None where tiles need no less than one pass (`automatic_tile_size`)."""
    default = default_tile_size(operation, height, width, element_size, device, limit_bytes)

    def reserved(tile: int | None) -> int:
        return estimate_working_memory(operation, height, width, tile, element_size, device).reservation_bytes

    return automatic_tile_size(
        limit_bytes, reserved(None), {size: reserved(size) for size in dict.fromkeys((field or default, default))}
    )


def choose_tile_size(
    operation: Literal["encode", "decode"],
    height: int,
    width: int,
    element_size: int,
    vae_info: "LoadedModelWithoutConfig",
    *,
    tiled: bool,
    tile_size: int,
    auto_tile: bool,
) -> int | None:
    """The tile size an encode or decode runs at, or None to run it in one piece.

    `tiled` is the node's request (or `force_tiled_decode`); `auto_tile` (`auto_tiled_decode`) also tiles a frame
    whose untiled peak (`untiled_peak_bytes`) would claim too much of the device. `tile_size` is the node field: 0 picks the
    largest tile for the frame and the device (`default_tile_size`), anything else is floored at `MIN_TILE_SIZE`. An
    automatic tiling falls back to that default where the field's tiles would not fit either (`automatic_tile_size`).
    A requested tiling with no field picks by `_selection_price`: a tile that covers the frame is priced at a frame no
    tile covers, one that splits it at the frame. The model cache is asked for the limit for the price of the largest
    candidate that splits the frame (the frame's one pass where none does), and a covering candidate is picked only
    where the limit covers its synthetic price, which is more than its pass.
    """
    field = max(tile_size, MIN_TILE_SIZE) if tile_size > 0 else None
    if tiled and field is not None:
        return field
    if not tiled and not auto_tile:
        return None
    device = vae_info.compute_device
    if tiled:
        price = _selection_price(operation, height, width, element_size, device)
        half = _half_of_the_device(device)
        fitting = [tile for tile in _TILE_SIZES if price(tile) <= half] or [_TILE_SIZES[-1]]
        # The limit is asked for the price of the largest candidate that splits the frame. Where every candidate covers
        # it each choice runs the frame's one pass, and a covering tile's synthetic price (more than that pass) would
        # only ask a trim for choosing between covering tiles.
        splitting = [tile for tile in fitting if tile < max(height, width)]
        needed = (
            price(splitting[0])
            if splitting
            else estimate_working_memory(operation, height, width, None, element_size, device).reservation_bytes
        )
        return _requested_tile_size(price, device, vae_info.untiled_pass_limit_bytes(needed, VAE_PRETILE_VRAM_FRACTION))
    # One limit for the whole choice (see `should_pretile_vae_decode`).
    untiled_peak = untiled_peak_bytes(operation, height, width, element_size, device)
    limit = vae_info.untiled_pass_limit_bytes(untiled_peak, VAE_PRETILE_VRAM_FRACTION)
    if not should_pretile_vae_decode(limit, untiled_peak):
        return None
    return _automatic_tile_size(operation, height, width, element_size, device, limit, field)


def tile_size_for_the_room_left(
    operation: Literal["encode", "decode"],
    height: int,
    width: int,
    element_size: int,
    vae_info: "LoadedModelWithoutConfig",
    chosen: int | None,
    *,
    tiled: bool,
    tile_size: int,
    auto_tile: bool,
) -> int | None:
    """`chosen`, what `choose_tile_size` returned for these arguments, checked again once the model cache's lock has
    placed the VAE (inside `model_on_device`): offloaded weights can leave gaps between live tensors, which the room the
    choice counted does not know of (`MemoryManager.pass_limit_after_lock_bytes`).

    Only a smaller pass comes out, and only where the room decided: a tile the field asked for (`tiled` with
    `tile_size`) and an untiled pass with `auto_tile` off stay as they are, and so does `chosen` where the lock reading
    gives no limit or the pass fits it. Whether it fits is judged as the choice judged it: by the untiled peak
    (`untiled_peak_bytes`) for one pass the automatic path kept, else by the reservation of the tile at the frame (a
    tile that covers it prices as one pass). Past the limit the tile is the one the choice would pick at the limit now
    (the field's first for an automatic tiling, `_automatic_tile_size`, else `_requested_tile_size`), kept only if it is
    a smaller pass than `chosen` by the reservation at the frame (a smaller tile can cost more on a small frame).
    """
    if (tiled and tile_size > 0) or (not tiled and not auto_tile):
        return chosen
    limit = vae_info.pass_limit_after_lock_bytes(VAE_PRETILE_VRAM_FRACTION)
    if limit is None:
        return chosen
    device = vae_info.compute_device

    def reserved(tile: int | None) -> int:
        return estimate_working_memory(operation, height, width, tile, element_size, device).reservation_bytes

    current = untiled_peak_bytes(operation, height, width, element_size, device) if chosen is None else reserved(chosen)
    if current <= limit:
        return chosen
    if tiled:
        after = _requested_tile_size(_selection_price(operation, height, width, element_size, device), device, limit)
    else:
        field = max(tile_size, MIN_TILE_SIZE) if tile_size > 0 else None
        after = _automatic_tile_size(operation, height, width, element_size, device, limit, field)
    if after is None or reserved(after) >= reserved(chosen):
        return chosen
    note_smaller_pass_after_lock(current, limit, f"in {after}px tiles")
    return after


# Opaque content decodes with alpha just under 255, and tiling adds seam noise: untiled fp32 decodes of opaque
# images bottom out at 252, 1024px tiles at 239, 256px tiles at 181 on 0.03 % of pixels. A transparent prompt
# leaves ~40 % of pixels near 0. So "opaque" is: at most 0.1 % of pixels below 224.
_OPAQUE_ALPHA = 224
_MAX_TRANSPARENT_FRACTION = 0.001


def to_image(decoded: torch.Tensor) -> Image.Image:
    """A `(4, H, W)` decode in [-1, 1] as an RGB image when it is opaque, RGBA when it is not.

    Mapped to [0, 1] in the decode's own dtype and only then widened, as the pipeline's `VaeImageProcessor` does:
    from a bf16 decode, widening first rounds 1 in ~8 % of pixels the other way.
    """
    unit = (decoded * 0.5 + 0.5).clamp(0, 1).float()
    pixels = (unit * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    alpha = pixels[..., 3]
    if np.count_nonzero(alpha < _OPAQUE_ALPHA) <= _MAX_TRANSPARENT_FRACTION * alpha.size:
        return Image.fromarray(np.ascontiguousarray(pixels[..., :3]), mode="RGB")
    return Image.fromarray(pixels, mode="RGBA")


def to_vae_input(image: Image.Image, keep_alpha: bool = False) -> torch.Tensor:
    """An image as the VAE's `(1, 4, H, W)` input in [-1, 1].

    For image-to-image and the canvas, alpha is set to 1 rather than read from the image: the canvas hands its masks
    over in alpha, and a transparent region there means "repaint", not "transparent pixels". A reference image keeps
    its alpha (`keep_alpha`), as the pipeline encodes it.
    """
    rgba = image.convert("RGBA")
    # In the pipeline's `VaeImageProcessor` order, so the result matches it to the bit.
    pixels = torch.from_numpy(np.asarray(rgba).astype(np.float32) / 255.0).permute(2, 0, 1) * 2.0 - 1.0
    if not keep_alpha:
        pixels[3] = 1.0
    return pixels[None]


# The area every reference image is resized to, as the pipeline's default `output_resolution` sets it.
REFERENCE_AREA = 1024 * 1024


def reference_size(width: int, height: int) -> tuple[int, int]:
    """The size a `width` x `height` reference is read at: `REFERENCE_AREA` at its aspect ratio, on the 32px grid.

    The text encoder and the VAE must both read it at this size: each `<|image_pad|>` slot the encoder emits
    stands for 2x2 of the reference's latents, and the transformer drops the latents into those slots.
    """
    ratio = width / height
    scaled_width = math.sqrt(REFERENCE_AREA * ratio)
    # Python's round (half to even) is the pipeline's `calculate_dimensions`.
    return round(scaled_width / 32) * 32, round(scaled_width / ratio / 32) * 32


def to_reference(image: Image.Image) -> Image.Image:
    """A reference image as both the text encoder and the VAE read it: RGBA, resized to `reference_size`."""
    rgba = image.convert("RGBA")
    return rgba.resize(reference_size(*rgba.size), resample=Image.LANCZOS)
