"""Measure the working memory of MiniMax-H3-Image VAE encodes and decodes, as shipped-data points for
`vae.minimax_h3_image`.

What a point measures: one fresh window (`working_memory/measurement.py`) with the real weights (`--vae`, the model's
`vae_diffusers` directory) on the device, around one `encode_image_to_latents` or `decode_latents_to_uint8` of random
input, as the nodes run them: the VAE's own default tiling (256px tiles, 64px overlap), the pixel conversion and, for a
decode, the uint8 conversion included. A window the measurement voids (an allocator retry, a spill, out of memory) is
recorded as invalid, never as a point. Its bytes are the reserved growth of that one cold window, a `reserved_peak`. Each
point runs in a fresh process (`scripts/working_memory/fresh_points.py`) that first applies the server's runtime, with
`--alloc-conf` or the platform's default allocator. A point whose process raises is recorded as failed and the run goes
on; one predicted not to fit free device memory is skipped unless `--force`, since Windows drivers page such an
allocation instead of failing it.

The decoder is measured in bf16 and fp32; the encoder is pinned to float32 by the model, so it has one line. Sizes span
the tile (256px) up to the largest canvas (6272px) so that the base and the per-pixel slope are both pinned.

Runs on CUDA and ROCm, where `--out` collects the point file `scripts/working_memory/build_shipped.py --points` reads:

    python scripts/calibrate_minimax_h3_image_vae_working_memory.py --vae /path/to/vae_diffusers --out points.jsonl
"""

import argparse
import dataclasses
import datetime
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

# None of these imports torch: a measuring process has to configure the allocator before torch is imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.working_memory import fresh_points  # noqa: E402

if TYPE_CHECKING:
    from invokeai.backend.working_memory.measurement import FreshWindow

LOGGER_NAME = "calibrate_minimax_h3_image_vae_working_memory"
# As `invokeai.backend.minimax_h3_image.constants`, whose import starts CUDA in the parent, which must stay free of torch.
SPATIAL_SCALE = 16
# The encoder is pinned to float32, so an encode has no other dtype.
DTYPES = {"decode": ("bf16", "fp32"), "encode": ("fp32",)}
_COLUMNS = f"{'op':7}{'dtype':9}{'size':>12}"


@dataclass(frozen=True)
class Point:
    """One encode or decode to measure, in a process of its own."""

    vae: str
    operation: str
    dtype: str
    height: int
    width: int
    fit: bool = True


def plan(vae: str, operations: Sequence[str], shapes: Sequence[tuple[int, int]]) -> list[Point]:
    """Per operation, each of its dtypes at each of the `shapes`."""
    return [
        Point(vae, operation, dtype, height, width)
        for operation in operations
        for dtype in DTYPES[operation]
        for height, width in shapes
    ]


def point_line(
    point: Point, common: Mapping[str, Any], window: "FreshWindow", facts: Mapping[str, Any], date: str
) -> dict[str, Any]:
    """The line of a measured window: a `reserved_peak` point, or invalid for the window's reasons."""
    line = fresh_points.point_line(
        point,
        common=common,
        provenance=(
            f"scripts/calibrate_minimax_h3_image_vae_working_memory.py, {date}: {fresh_points.runtime_provenance(facts)}, "
            "real weights, one fresh process per point, max_memory_reserved minus the baseline after the weights loaded."
        ),
        windows=[window],
        raw={"runtime": facts},
        reasons=[] if window.reserved is not None else ["reserved_unreadable"],
    )
    if line["status"] != "point":
        return line
    return line | {"measured_bytes": window.reserved, "method": "reserved_peak"}


def _measure(point: Point, force: bool) -> dict[str, Any]:
    import numpy as np
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Image
    from PIL import Image

    from invokeai.backend.minimax_h3.rocm_causal_conv3d import patch_minimax_h3_causal_conv3d_for_rocm
    from invokeai.backend.minimax_h3_image.vae import (
        MINIMAX_H3_IMAGE_VAE_SPEC,
        decode_latents_to_uint8,
        encode_image_to_latents,
        estimate_minimax_h3_image_vae_working_memory,
    )
    from invokeai.backend.working_memory import platform as working_memory_platform
    from invokeai.backend.working_memory.measurement import measure

    device = torch.device("cuda")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[point.dtype]
    facts = fresh_points.runtime_facts(
        device, working_memory_platform.platform_for(device).os, working_memory_platform.__file__
    )
    common = {
        "estimator": MINIMAX_H3_IMAGE_VAE_SPEC.id,
        "version": MINIMAX_H3_IMAGE_VAE_SPEC.version,
        "platform": dataclasses.asdict(working_memory_platform.platform_for(device)),
        "features": {
            "operation": point.operation,
            "height": point.height,
            "width": point.width,
            "dtype": point.dtype,
        },
        "device": facts["device"],
    }

    # As the loader does: on ROCm the encoder's conv3d runs decomposed, which is what the server measures.
    patch_minimax_h3_causal_conv3d_for_rocm()
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(point.vae, torch_dtype=dtype, local_files_only=True).to(device)
    vae.eval()
    predicted = estimate_minimax_h3_image_vae_working_memory(
        point.operation, vae, point.height, point.width, device
    ).reservation_bytes
    free = torch.cuda.mem_get_info(device)[0]
    if predicted > free and not force:
        raw = {"predicted_bytes": predicted, "free_bytes": free, "runtime": facts}
        return fresh_points.skipped_line(point, common, raw)

    height, width = point.height, point.width
    if point.operation == "decode":
        latents = torch.randn(1, vae.config.latent_channels, height // SPATIAL_SCALE, width // SPATIAL_SCALE)
        latents = latents.to(device)

        def operation() -> object:
            return decode_latents_to_uint8(vae, latents)

    else:
        image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8))

        def operation() -> object:
            return encode_image_to_latents(vae, image, device)

    with torch.inference_mode():
        window = measure(device, operation)
    return point_line(point, common, window, facts, datetime.date.today().isoformat())


def _head(line: Mapping[str, Any]) -> str:
    point = line["point"]
    size = f"{point['height']}x{point['width']}"
    return f"{point['operation']:7}{point['dtype']:9}{size:>12}"


def shapes(text: str) -> list[tuple[int, int]]:
    """`512,896x1152` as (height, width) pairs: a bare side is a square."""
    sides = [part.split("x") for part in text.split(",") if part]
    # Unpacking raises the ValueError argparse reports for anything but a side or a pair of them.
    return [(int(height), int(width)) for height, width in (side * 2 if len(side) == 1 else side for side in sides)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae", help="The model's `vae_diffusers` directory. Required to measure.")
    parser.add_argument("--out", type=Path, help="The JSON-lines file the points are appended to. Required to measure.")
    parser.add_argument("--operations", default="decode,encode")
    parser.add_argument(
        "--sizes",
        type=shapes,
        default="256,512,1024,1536,2048,3072,4096,5120,6272",
        help="Image sides or HxW shapes, px.",
    )
    parser.add_argument("--alloc-conf", default="", help="As the server's pytorch_cuda_alloc_conf. Empty: the default.")
    parser.add_argument("--force", action="store_true", help="Run points predicted not to fit free device memory.")
    parser.add_argument("--single", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single is not None:
        fresh_points.measure_in_this_process(args.single, point_type=Point, measure=_measure, logger_name=LOGGER_NAME)
    if args.vae is None or args.out is None:
        parser.error("--vae and --out are required to measure")
    fresh_points.check_alloc_conf(parser, args.alloc_conf)
    # The VAE works on whole 16px cells, so an off-grid side would run smaller than the point it records.
    off_grid = sorted({side for shape in args.sizes for side in shape if side % SPATIAL_SCALE})
    if off_grid:
        parser.error(f"--sizes must be multiples of {SPATIAL_SCALE}; these are not: {off_grid}")
    points = plan(args.vae, args.operations.split(","), args.sizes)
    lines = fresh_points.measure_points(
        points,
        script=Path(__file__).resolve(),
        out=args.out,
        alloc_conf=args.alloc_conf,
        force=args.force,
        logger_name=LOGGER_NAME,
        columns=_COLUMNS,
        head=_head,
    )
    fresh_points.print_counts(lines, args.out)


if __name__ == "__main__":
    main()
