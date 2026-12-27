"""Measure the working memory of the Qwen-Image transformer's forward, as shipped-data points for `denoise.qwen_image`.

What a point measures
---------------------
The demand of one transformer forward, measured as a fresh window (`invokeai/backend/working_memory/measurement.py`,
whose definitions the in-server probe's windows share). With the model and its inputs resident: synchronize, release the
allocator's cached blocks, read the baseline and reset the peaks; run the forward; the demand is then the largest growth
of three counters over the baseline: the driver's figure for this process, torch's reserved peak and its allocated peak.
A forward whose allocations failed, or only succeeded after the allocator released its cache and retried (a squeezed
peak), or after which Windows keeps more than `measurement.SPILL_TOLERANCE_BYTES` of the process in shared memory, is
invalid: it is recorded as such, not as a point.

Every point runs in a fresh process (`scripts/working_memory/fresh_points.py`, which the calibration scripts share),
which first applies the server's runtime (`apply_server_runtime` in `invokeai/app/run_app.py`), with the settings of a
server without a config file except the allocator configuration: `--alloc-conf`, or without one the platform default
the server uses (expandable segments for ROCm on Windows, torch's native allocator elsewhere). The forward then runs
twice, cold and warm, and the point takes the larger demand (`measure_cold_and_warm` and `measured_bytes_and_method`):
a `demand_peak` where both forwards read the driver's figure, else a `reserved_peak` of torch's counters alone.

The node runs the transformer in bfloat16 alone, so this script measures nothing else. The guidance branches run one
after the other (the node's loop calls the transformer once per branch), so a point is one forward and CFG adds nothing.

The inputs are what the node hands the transformer: the packed image tokens (64 channels, one token per 16x16 pixels) of
the noisy latents and, for an Edit build, of a reference segment concatenated to them; a caption of `--text-tokens`
encoder states and no attention mask, as the node runs a single prompt (the text encoder drops a mask whose tokens are
all valid; `--mask` passes an all-valid one, for a conditioning that carries padding); the timestep and `img_shapes`,
one segment per image. A point carries the features of `estimate_qwen_image_denoise_working_memory`,
taken in the measuring process after the runtime setup, so its `score_matrix_bytes` reflects the attention kernel this
build really runs.

Two sources of the transformer
------------------------------
- `fit`, `large`, `blocks`: `QwenImageTransformer2DModel` at its default geometry (hidden 3072: 24 heads of 128, joint
  attention width 3584), with random weights in bfloat16, because memory depends on shapes, not on weight values. It has
  2 blocks: a no-grad forward frees each block's intermediates, which `--extra-blocks` re-checks at 1024px. These are
  the plain forwards the estimator's line admits, so they are fit points (`"fit": true`).
- `model`: a real single file given with `--model`, loaded through the node's loaders (`QwenImageGGUFCheckpointModel`
  for `.gguf`, `QwenImageCheckpointModel` for safetensors, whose fp8 storage `--fp8-storage` switches on as a model
  record's setting does) and placed on the device the way the model cache places it (`apply_custom_layers_to_model`,
  then `CachedModelOnlyFullLoad.full_load_to_vram`). A GGUF or fp8 build carries the
  dequantization or cast transient, which the estimator prices as an analytic term off the line, so these points are
  out-of-fit checks (`"fit": false`): the estimate has to cover them. `--variant` is taken from the file (its
  `__index_timestep_zero__` marker, else an `edit` token in its name), the loader decides `zero_cond_t` (Edit 2511
  only), and the real block count runs, which the point records. Priced beforehand with the loaded model's tensor bytes as its weights.

Each point is priced before it runs: the estimate for it plus its weights. It is skipped when that exceeds free device
memory, unless `--force`. An oversized allocation does not always fail: where the driver backs it with system RAM
(NVIDIA's sysmem fallback, AMD on Windows) it pages, which can stall the whole machine.

Modes
-----
- `fit` (default): squares of `--sizes` (512, 768, 1024, 1328, 1536, 1664 px) and the `--non-square` sizes (768x1344,
  1344x768, 1024x1536, 1664x928), each with a `--text-tokens` caption (256). The `--short-text-sizes` (1024, 1328) also
  run each of `--text-sweep` (64, 512), for the caption slope: one slope prices image and caption tokens alike, and
  this checks it. The `--references` run an edit reference beside the output: `OUT:REF` in px, square (768:768,
  1024:1024, 1024:512, 1328:1328, 1328:768). `--extra-blocks N` adds one forward with N blocks at 1024px.
- `large`: long joint sequences: `--large-references` (1536:1536, 1664:1664, 2048:1024) with a reference, and 2048px
  without. The node caps neither side; longer sequences price on the line extrapolated.
- `model`: the real file, `--model`. Output sizes with and without a same-size reference (768 with, 1024 without and
  with, 1328 without and with), the 1024px caption sweep and `--large-references` where the card has the room.
- `captions`: captions beyond the fit grid's 512 tokens, as an Edit prompt reaches them (about 334 vision-language
  tokens per reference image): `--long-captions` (768, 1024, 1536) at 1024px, at 1024px with a 1024px reference and at
  1328px. Out-of-fit checks (`"fit": false`) that the line covers a long caption, not points of it. With `--model` they run the real file instead of the random-weight model.

The fit grid's and the large grid's points are fit points: the plain forwards the line admits
(`denoise_working_memory._line`). A fit point is `in_fit` only where the line admits its features: on a build whose SDPA
kernel materializes the score matrix, the forwards carry a score term on top of the line, so they measure that term
rather than the line, as a check does. The extra-blocks forward and the real model's forwards are marked `"fit": false`.

Output
------
Every measured point is appended to `--out` as one JSON object per line, the point file
`scripts/working_memory/build_shipped.py --points` reads. It carries the fields of a `MeasuredPoint`
(`invokeai/backend/working_memory/coefficients.py`): `estimator`, `version`, `features`, `platform` (OS included; the
builder names the OS only where the data needs it), `measured_bytes`, `method`, `device`, `in_fit` and `provenance`.
The other keys are the script's, which the builder ignores: `fit`, `point` (the grid entry), `raw` (each forward's
counter deltas, the prediction, the runtime facts and `zero_cond_t`). An invalid, skipped or failed forward is no point:
it shows in the table on stdout, with its reasons, and stays out of the file.

A platform's `denoise.qwen_image` entry is `legacy` (hand-set constants) until points replace it: the builder fits an
entry once its points fit the line, each platform (card and allocator) from its own file. A point names the card as
torch does (`NVIDIA GeForce RTX 4090`, `AMD Radeon RX 9060 XT (gfx1200)`).

Usage
-----
RTX 4090 (CUDA): the native allocator, then `cudaMallocAsync`; each in the fit, large, captions and model modes.

    python scripts/calibrate_qwen_image_working_memory.py --out 4090-native.jsonl --extra-blocks 4
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-native.jsonl --mode large
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-native.jsonl --mode captions
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-native.jsonl --mode model --model Q4_K_M.gguf
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-async.jsonl --alloc-conf backend:cudaMallocAsync
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-async.jsonl --mode large \
        --alloc-conf backend:cudaMallocAsync
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-async.jsonl --mode captions \
        --alloc-conf backend:cudaMallocAsync
    python scripts/calibrate_qwen_image_working_memory.py --out 4090-async.jsonl --mode model --model Q4_K_M.gguf \
        --alloc-conf backend:cudaMallocAsync

RX 9060 XT (ROCm on Windows): the server's default expandable segments, then the native allocator.

    python scripts/calibrate_qwen_image_working_memory.py --out 9060xt-expandable.jsonl --extra-blocks 4
    python scripts/calibrate_qwen_image_working_memory.py --out 9060xt-expandable.jsonl --mode large
    python scripts/calibrate_qwen_image_working_memory.py --out 9060xt-expandable.jsonl --mode captions
    python scripts/calibrate_qwen_image_working_memory.py --out 9060xt-native.jsonl --alloc-conf expandable_segments:False
    python scripts/calibrate_qwen_image_working_memory.py --out 9060xt-native.jsonl --mode large \
        --alloc-conf expandable_segments:False
    python scripts/calibrate_qwen_image_working_memory.py --out 9060xt-native.jsonl --mode captions \
        --alloc-conf expandable_segments:False

`--dry-run` prints the planned points without touching a device, each priced as a CPU prices it.
"""

import argparse
import dataclasses
import datetime
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

# None of these imports torch: a measuring process has to configure the allocator before torch is imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.working_memory import fresh_points  # noqa: E402

if TYPE_CHECKING:
    import torch

    from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate

GIB = 2**30
MIB = 2**20

PIXELS_PER_TOKEN_SIDE = 16
"""The VAE's 8x downsampling times the transformer's 2x2 patches."""
IN_CHANNELS = 64
"""A packed token's channels: the Qwen-Image VAE's 16 latent channels times the 2x2 patch."""
CHECK_PX = 1024
"""The size the extra-blocks forward runs at."""
DEFAULT_SIZES = (512, 768, 1024, 1328, 1536, 1664)
DEFAULT_NON_SQUARE = ((768, 1344), (1344, 768), (1024, 1536), (1664, 928))
"""Width, height."""
DEFAULT_REFERENCES = ((768, 768), (1024, 1024), (1024, 512), (1328, 1328), (1328, 768))
"""The fit grid's edit references: output side and reference side, px, both square."""
DEFAULT_LARGE_REFERENCES = ((1536, 1536), (1664, 1664), (2048, 1024))
LARGE_NO_REFERENCE_PX = 2048
MODEL_GRID = ((768, 768), (1024, 0), (1024, 1024), (1328, 0), (1328, 1328))
"""The real model's forwards: output side and the side of a reference of its own (0 for none), the cases the
hand-measured probe ran."""
MODEL_TEXT_SWEEP_PX = 1024
"""The size the real model runs the caption sweep at."""
DEFAULT_LONG_CAPTIONS = (768, 1024, 1536)
CAPTION_GRID = ((1024, 0), (1024, 1024), (1328, 0))
"""The caption checks' forwards: output side and the side of a reference of its own (0 for none)."""
DTYPE = "bfloat16"
TIMESTEP = 0.5
LOGGER_NAME = "calibrate_qwen_image_working_memory"

Kind = Literal["fit", "blocks", "caption", "model"]
Mode = Literal["fit", "large", "captions", "model"]
Variant = Literal["edit", "generate"]


@dataclasses.dataclass(frozen=True)
class Point:
    """One transformer forward to measure, in its own process."""

    kind: Kind
    """`fit` for a plain forward of the fit or large grid; otherwise the check it serves: another block count
    (`blocks`), a caption beyond the fit grid's (`caption`) or the real model (`model`)."""
    width: int
    height: int
    text_tokens: int
    dtype: str = DTYPE
    """A torch dtype name. The node runs bfloat16 alone; another is for the script's CPU tests."""
    blocks: int = 2
    ref_width: int = 0
    ref_height: int = 0
    """The reference segment's size, px; 0 for none."""
    variant: Variant = "edit"
    """Whether the random-weight transformer is built with `zero_cond_t` (an Edit build)."""
    mask: bool = False
    """Whether the caption carries an (all-valid) padding mask; the node's encoder drops it for a single prompt."""
    model: str = ""
    """The single file of a `model` point."""
    fp8_storage: bool = False

    @property
    def fit(self) -> bool:
        return self.kind == "fit"

    @property
    def has_reference(self) -> bool:
        return bool(self.ref_width and self.ref_height)


def plan(
    mode: Mode,
    *,
    sizes: Sequence[int],
    non_square: Sequence[tuple[int, int]],
    text_tokens: int,
    text_sweep: Sequence[int],
    short_text_sizes: Sequence[int],
    references: Sequence[tuple[int, int]],
    large_references: Sequence[tuple[int, int]],
    blocks: int = 2,
    extra_blocks: int = 0,
    variant: Variant = "edit",
    mask: bool = False,
    long_captions: Sequence[int] = DEFAULT_LONG_CAPTIONS,
    model: str = "",
    fp8_storage: bool = False,
) -> list[Point]:
    """The forwards a run measures, in order."""
    common: dict[str, Any] = {"variant": variant, "mask": mask}
    if mode == "captions":
        points = [
            Point("caption", px, px, text, ref_width=ref, ref_height=ref, **common)
            for px, ref in CAPTION_GRID
            for text in long_captions
        ]
        if model:
            points = [
                dataclasses.replace(point, kind="model", model=model, fp8_storage=fp8_storage) for point in points
            ]
            return points
        return [dataclasses.replace(point, blocks=blocks) for point in points]
    if mode == "model":
        grid = [Point("model", px, px, text_tokens, ref_width=ref, ref_height=ref) for px, ref in MODEL_GRID]
        grid += [Point("model", MODEL_TEXT_SWEEP_PX, MODEL_TEXT_SWEEP_PX, text) for text in text_sweep]
        grid += [Point("model", px, px, text_tokens, ref_width=ref, ref_height=ref) for px, ref in large_references]
        return [dataclasses.replace(p, model=model, fp8_storage=fp8_storage, mask=mask, variant=variant) for p in grid]
    if mode == "large":
        points = [
            Point("fit", px, px, text_tokens, ref_width=ref, ref_height=ref, **common) for px, ref in large_references
        ]
        return points + [Point("fit", LARGE_NO_REFERENCE_PX, LARGE_NO_REFERENCE_PX, text_tokens, **common)]
    points = [Point("fit", px, px, text_tokens, **common) for px in sizes]
    points += [Point("fit", width, height, text_tokens, **common) for width, height in non_square]
    points += [Point("fit", px, px, text, **common) for px in short_text_sizes for text in text_sweep]
    points += [Point("fit", px, px, text_tokens, ref_width=ref, ref_height=ref, **common) for px, ref in references]
    if extra_blocks:
        points.append(Point("blocks", CHECK_PX, CHECK_PX, text_tokens, blocks=extra_blocks, **common))
    return [dataclasses.replace(point, blocks=point.blocks if point.kind == "blocks" else blocks) for point in points]


def grid_shape(width: int, height: int) -> tuple[int, int]:
    """A segment's packed grid, rows and columns of tokens."""
    return height // PIXELS_PER_TOKEN_SIDE, width // PIXELS_PER_TOKEN_SIDE


def segments(point: Point) -> list[tuple[int, int, int]]:
    """The `img_shapes` of one sample: the noisy latents' segment, then the reference's if any."""
    rows, columns = grid_shape(point.width, point.height)
    shapes = [(1, rows, columns)]
    if point.has_reference:
        rows, columns = grid_shape(point.ref_width, point.ref_height)
        shapes.append((1, rows, columns))
    return shapes


def image_tokens(point: Point) -> int:
    """The joint image sequence: the noisy tokens and the reference's."""
    return sum(math.prod(shape) for shape in segments(point))


def provenance(point: Point, facts: Mapping[str, Any], date: str, zero_cond_t: bool) -> str:
    """A measured point's `provenance`: where and how it was measured."""
    if point.kind == "model":
        source = f"The real transformer {Path(point.model).name}{' with FP8 Storage' if point.fp8_storage else ''}"
    else:
        blocks = f"{point.blocks} block{'' if point.blocks == 1 else 's'}"
        source = f"Random-init Qwen-Image transformer with the default geometry, {blocks}; memory does not depend on weight values"
    return (
        f"scripts/calibrate_qwen_image_working_memory.py ({date}): {fresh_points.runtime_provenance(facts)}. "
        f"{source}, zero_cond_t={zero_cond_t}, "
        f"{'a padding mask' if point.mask else 'no attention mask'}. A fresh process with the server's runtime, the "
        "larger demand of a cold and a warm forward; no failed allocation, allocator retry or spill."
    )


# Everything below imports torch. In a measuring process it runs only after `fresh_points.apply_server_runtime`.


def _transformer(blocks: int, zero_cond_t: bool, device: str = "meta") -> "torch.nn.Module":
    """The Qwen-Image transformer at its default geometry with `blocks` blocks, on the meta device unless `device`
    says otherwise. A measuring process builds it for real: the rotary embedding keeps plain tensor attributes, which
    `to_empty` leaves on the meta device."""
    import torch
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel

    with torch.device(device):
        return QwenImageTransformer2DModel(num_layers=blocks, zero_cond_t=zero_cond_t)


def file_variant(path: Path) -> Variant:
    """Whether a single file is an Edit build, as the model manager decides at install: its
    `__index_timestep_zero__` marker, else an `edit` token in its name."""
    from invokeai.backend.model_manager.configs.main import _infer_qwen_image_variant

    if path.suffix.lower() == ".gguf":
        from gguf import GGUFReader

        names = [tensor.name for tensor in GGUFReader(str(path)).tensors]
    else:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as file:
            names = list(file.keys())
    return "edit" if _infer_qwen_image_variant(dict.fromkeys(names), path).value == "edit" else "generate"


def load_model(path: Path, variant: Variant, fp8_storage: bool) -> "torch.nn.Module":
    """The real transformer of a single file on the CPU, built by the node's loader for its format."""
    from types import SimpleNamespace

    from invokeai.app.services.config.config_default import get_config
    from invokeai.backend.model_manager.configs.main import (
        Main_Checkpoint_QwenImage_Config,
        Main_GGUF_QwenImage_Config,
    )
    from invokeai.backend.model_manager.load.model_loaders.qwen_image import (
        QwenImageCheckpointModel,
        QwenImageGGUFCheckpointModel,
    )
    from invokeai.backend.model_manager.taxonomy import QwenImageVariantType, SubModelType
    from invokeai.backend.util.logging import InvokeAILogger

    taxonomy_variant = QwenImageVariantType.Edit if variant == "edit" else QwenImageVariantType.Generate
    logger = InvokeAILogger.get_logger(LOGGER_NAME)
    # Standalone calibration has no other cached models to evict during construction.
    ram_cache: Any = SimpleNamespace(
        memory_manager=SimpleNamespace(admit_construction=lambda cache_bytes, *, host_bytes_needed=None: None)
    )
    if path.suffix.lower() == ".gguf":
        gguf_loader = QwenImageGGUFCheckpointModel(get_config(), logger, ram_cache)
        gguf_config = Main_GGUF_QwenImage_Config.model_construct(
            path=str(path), name=path.stem, variant=taxonomy_variant
        )
        return gguf_loader._load_model(gguf_config, SubModelType.Transformer)  # type: ignore[return-value]
    loader = QwenImageCheckpointModel(get_config(), logger, ram_cache)
    config = Main_Checkpoint_QwenImage_Config.model_construct(
        path=str(path),
        name=path.stem,
        variant=taxonomy_variant,
        default_settings=SimpleNamespace(fp8_storage=fp8_storage),
    )
    return loader._load_model(config, SubModelType.Transformer)  # type: ignore[return-value]


def place_on_device(model: "torch.nn.Module", device: "torch.device") -> None:
    """Place the model as the model cache does: its custom layers first (`apply_custom_layers_to_model`), which
    dequantize GGML weights and run kept fp8 weights, then the cache's own full load (`CachedModelOnlyFullLoad`), which
    moves the quantized GGML parameters that `Module.to()` leaves behind."""
    from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
        CachedModelOnlyFullLoad,
    )
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )

    apply_custom_layers_to_model(model)
    CachedModelOnlyFullLoad(model, device, weight_bytes(model)).full_load_to_vram()


def weight_bytes(model: "torch.nn.Module") -> int:
    """The bytes of the model's tensors as stored: what its weights take on the device."""
    from invokeai.backend.util.calc_tensor_size import calc_tensors_size

    return calc_tensors_size(list(model.state_dict().values()))


def _estimate(
    point: Point, transformer: "torch.nn.Module", device: "torch.device", dtype: "torch.dtype"
) -> "WorkingMemoryEstimate":
    """The estimate for the point's denoise on `device`, priced in the kernel regime the caller holds."""
    from invokeai.backend.qwen_image.denoise_working_memory import estimate_qwen_image_denoise_working_memory

    return estimate_qwen_image_denoise_working_memory(
        transformer,
        image_seq_len=image_tokens(point),
        text_seq_len=point.text_tokens,
        has_attention_mask=point.mask,
        # Measured whole on the device: nothing is streamed per forward.
        weights_resident=True,
        device=device,
        dtype=dtype,
    )


def forward(point: Point, transformer: "torch.nn.Module", device: "torch.device") -> Callable[[], object]:
    """The operation a point measures, with the inputs the node hands the transformer, allocated now."""
    import torch

    dtype = getattr(torch, point.dtype)
    config = transformer.config
    hidden_states = torch.randn(1, image_tokens(point), config.in_channels, device=device, dtype=dtype)
    caption = torch.randn(1, point.text_tokens, config.joint_attention_dim, device=device, dtype=dtype)
    mask = torch.ones(1, point.text_tokens, dtype=torch.long, device=device) if point.mask else None
    timestep = torch.full((1,), TIMESTEP, device=device, dtype=dtype)
    img_shapes = [segments(point)]

    def step() -> object:
        return transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=caption,
            encoder_hidden_states_mask=mask,
            timestep=timestep,
            img_shapes=img_shapes,
            return_dict=False,
        )

    return step


def _measure(point: Point, force: bool) -> dict[str, Any]:
    """The output line of `point`, measured in this process after `fresh_points.apply_server_runtime`."""
    import torch

    from invokeai.backend.qwen_image import denoise_working_memory
    from invokeai.backend.util.devices import TorchDevice
    from invokeai.backend.working_memory.measurement import measure_cold_and_warm
    from invokeai.backend.working_memory.platform import platform_for

    # The device the node itself takes.
    device = TorchDevice.choose_torch_device()
    if device.type != "cuda":
        raise SystemExit(f"Needs a CUDA or ROCm device; this process would run on {device}.")
    dtype = getattr(torch, point.dtype)

    # No inference mode, which the node does not run in either: a GGML tensor's `.to` and `linear` break under it.
    with torch.no_grad():
        if point.kind == "model":
            transformer = load_model(Path(point.model), point.variant, point.fp8_storage)
            # The real block count runs, whatever the grid said.
            point = dataclasses.replace(point, blocks=len(transformer.transformer_blocks))
        else:
            transformer = _transformer(point.blocks, point.variant == "edit", device="cpu").to(dtype)
        weights = weight_bytes(transformer)
        zero_cond_t = bool(getattr(transformer, "zero_cond_t", False))
        estimate = _estimate(point, transformer, device, dtype)
        platform = platform_for(device)
        facts = fresh_points.runtime_facts(device, platform.os, denoise_working_memory.__file__)
        common = {
            "estimator": estimate.estimator,
            "version": estimate.version,
            "platform": dataclasses.asdict(platform),
            "features": dict(estimate.features),
            "device": facts["device"],
        }
        free, _ = TorchDevice.cuda_mem_get_info(device)
        raw = {
            "reservation_bytes": estimate.reservation_bytes,
            "weight_bytes": weights,
            "predicted_bytes": estimate.reservation_bytes + weights,
            "free_bytes": free,
            "zero_cond_t": zero_cond_t,
            "runtime": facts,
        }
        if raw["predicted_bytes"] > free and not force:
            return fresh_points.skipped_line(point, common, raw)

        if point.kind == "model":
            place_on_device(transformer, device)
        else:
            # Randomly initialized in the measured dtype, then moved: memory depends on shapes, not on values.
            for param in transformer.parameters():
                torch.nn.init.normal_(param, std=0.02)
            transformer = transformer.to(device)
        transformer.eval()
        raw["allocated_weight_bytes"] = torch.cuda.memory_allocated(device)
        windows = measure_cold_and_warm(device, forward(point, transformer, device))
    date = datetime.date.today().isoformat()
    return fresh_points.point_line(
        point,
        common=common,
        provenance=provenance(point, facts, date, zero_cond_t),
        windows=windows,
        raw=raw,
    )


_COLUMNS = f"{'kind':>6} {'blocks':>6} {'size':>9} {'text':>5} {'ref':>9} {'tokens':>7}"


def _grid(point: Mapping[str, Any]) -> str:
    ref = f"{point['ref_width']}x{point['ref_height']}" if point["ref_width"] else ""
    return (
        f"{point['kind']:>6} {point['blocks']:>6} {str(point['width']) + 'x' + str(point['height']):>9} "
        f"{point['text_tokens']:>5} {ref:>9}"
    )


def _head(line: Mapping[str, Any]) -> str:
    """A line's grid columns in the table, with its size on the line."""
    return f"{_grid(line['point'])} {line['features']['tokens'] if 'features' in line else '':>7}"


def _summarize(lines: Sequence[Mapping[str, Any]], text_tokens: int) -> None:
    """The slope of the plain forwards with the default caption from the smallest to the largest, and where every
    other point lies against it; per point out of the fit, what the shipped estimate reserves for it."""
    measured = [line for line in lines if line["status"] == "point"]
    fit = [line for line in measured if line["in_fit"]]
    main = sorted(
        (line for line in fit if not line["point"]["ref_width"] and line["point"]["text_tokens"] == text_tokens),
        key=lambda line: line["features"]["tokens"],
    )
    if len(main) >= 2:
        lo, hi = main[0], main[-1]
        slope = (hi["measured_bytes"] - lo["measured_bytes"]) / (hi["features"]["tokens"] - lo["features"]["tokens"])
        base = lo["measured_bytes"] - slope * lo["features"]["tokens"]
        print(f"{slope / MIB:.4f} MiB per token, intercept {base / GIB:.3f} GiB")
        for line in fit:
            point, tokens = line["point"], line["features"]["tokens"]
            ref = f"{point['ref_width']}x{point['ref_height']} reference" if point["ref_width"] else "no reference"
            print(
                f"{point['width']}x{point['height']}, {point['text_tokens']} text, {ref}: "
                f"{line['measured_bytes'] / GIB:.3f} GiB at {tokens} tokens, "
                f"{line['measured_bytes'] / (base + slope * tokens):.3f}x the line"
            )
    for line in (line for line in measured if not line["in_fit"]):
        point, reserved = line["point"], line["raw"]["reservation_bytes"]
        ref = f"{point['ref_width']}x{point['ref_height']} reference" if point["ref_width"] else "no reference"
        print(
            f"{point['kind']} {point['width']}x{point['height']}, {point['text_tokens']} text, {ref}, "
            f"{point['blocks']} blocks: {line['measured_bytes'] / GIB:.3f} GiB; the shipped "
            f"estimate reserves {reserved / GIB:.3f} GiB ({reserved / line['measured_bytes']:.3f}x)"
        )


def _print_plan(points: Sequence[Point]) -> None:
    """The planned points, each priced as a CPU prices it, plus the weights of a random-weight model."""
    import torch

    print(f"{_COLUMNS} {'estimate GiB':>12}")
    cpu = torch.device("cpu")
    transformers: dict[tuple[int, bool], torch.nn.Module] = {}
    for point in points:
        if point.kind == "model":
            # The real file is not read here: its dequantization transient and weights are the run's to find.
            transformer = _transformer(point.blocks, point.variant == "edit")
        else:
            key = (point.blocks, point.variant == "edit")
            transformer = transformers.setdefault(key, _transformer(*key))
        estimate = _estimate(point, transformer, cpu, getattr(torch, point.dtype))
        print(
            f"{_grid(dataclasses.asdict(point))} {estimate.features['tokens']:>7} "
            f"{estimate.reservation_bytes / GIB:>12.2f}"
        )
    print(f"{len(points)} forwards, one process each")


def _ints(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of integers: {text!r}")


def _check_sides(sides: Sequence[int], text: str) -> None:
    if any(px <= 0 or px % PIXELS_PER_TOKEN_SIDE for px in sides):
        raise argparse.ArgumentTypeError(
            f"sizes must be positive multiples of {PIXELS_PER_TOKEN_SIDE} px, got {text!r}"
        )


def _sizes(text: str) -> list[int]:
    sizes = _ints(text)
    _check_sides(sizes, text)
    return sizes


def _counts(text: str) -> list[int]:
    counts = _ints(text)
    if any(count <= 0 for count in counts):
        raise argparse.ArgumentTypeError(f"counts must be positive, got {text!r}")
    return counts


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {text!r}")
    return value


def _non_negative(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}")
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {text!r}")
    return value


def _pairs(text: str) -> list[tuple[int, int]]:
    """`A:B,C:D` as pairs of sides, px."""
    try:
        pairs = [tuple(int(side) for side in part.split(":")) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of A:B pairs of integers: {text!r}")
    if any(len(pair) != 2 for pair in pairs):
        raise argparse.ArgumentTypeError(f"not a comma-separated list of A:B pairs: {text!r}")
    _check_sides([side for pair in pairs for side in pair], text)
    return pairs  # type: ignore[return-value]


def _dims(text: str) -> list[tuple[int, int]]:
    """`WxH,WxH` as widths and heights, px."""
    try:
        dims = [tuple(int(side) for side in part.lower().split("x")) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of WxH sizes: {text!r}")
    if any(len(dim) != 2 for dim in dims):
        raise argparse.ArgumentTypeError(f"not a comma-separated list of WxH sizes: {text!r}")
    _check_sides([side for dim in dims for side in dim], text)
    return dims  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("fit", "large", "captions", "model"), default="fit", help="Default: fit.")
    parser.add_argument("--out", type=Path, help="The JSON-lines file the lines are appended to. Required to measure.")
    parser.add_argument(
        "--sizes", type=_sizes, default="512,768,1024,1328,1536,1664", help="The fit grid's squares, px."
    )
    parser.add_argument(
        "--non-square", type=_dims, default="768x1344,1344x768,1024x1536,1664x928", help="Fit mode: WxH sizes, px."
    )
    parser.add_argument("--text-tokens", type=_positive, default=256, help="The caption at every size. Default 256.")
    parser.add_argument(
        "--text-sweep", type=_counts, default="64,512", help="The caption slope check's captions. Default 64,512."
    )
    parser.add_argument(
        "--short-text-sizes", type=_sizes, default="1024,1328", help="Fit sizes that also run the caption sweep."
    )
    parser.add_argument(
        "--references",
        type=_pairs,
        default="768:768,1024:1024,1024:512,1328:1328,1328:768",
        help="Fit mode: OUT:REF sides in px, a square reference beside the output.",
    )
    parser.add_argument(
        "--large-references",
        type=_pairs,
        default="1536:1536,1664:1664,2048:1024",
        help="Large and model modes: OUT:REF sides in px. Default 1536:1536,1664:1664,2048:1024.",
    )
    parser.add_argument(
        "--long-captions",
        type=_counts,
        default="768,1024,1536",
        help="Captions mode: caption tokens beyond the fit grid's 512. Default 768,1024,1536.",
    )
    parser.add_argument(
        "--blocks", type=_positive, default=2, help="Transformer blocks of the random model. Default 2."
    )
    parser.add_argument(
        "--extra-blocks", type=_non_negative, default=0, help="Fit mode: this block count at 1024px as well."
    )
    parser.add_argument(
        "--variant",
        choices=("edit", "generate"),
        help="The random model's zero_cond_t (edit), default edit; the real file's variant is read from the file.",
    )
    parser.add_argument(
        "--mask",
        action="store_true",
        help="Pass an all-valid padding mask. The node's encoder drops it for a single prompt, so the default is none.",
    )
    parser.add_argument(
        "--model", type=Path, help="Model and captions modes: the real transformer, a .gguf or a safetensors file."
    )
    parser.add_argument("--fp8-storage", action="store_true", help="With --model, safetensors: load with FP8 Storage.")
    parser.add_argument(
        "--alloc-conf",
        default="",
        help="The allocator configuration, as the server's pytorch_cuda_alloc_conf. Empty: the platform's default.",
    )
    parser.add_argument("--force", action="store_true", help="Run points predicted not to fit free device memory.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned points without touching a device.")
    parser.add_argument("--single", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single is not None:
        fresh_points.measure_in_this_process(args.single, point_type=Point, measure=_measure, logger_name=LOGGER_NAME)
    if args.mode == "model" and args.model is None:
        parser.error("--mode model needs --model, the path of a transformer file")
    if args.model is not None:
        if args.mode not in ("model", "captions"):
            parser.error("--model and --fp8-storage need --mode model or captions")
        if not args.model.is_file():
            parser.error(f"--model {args.model} is not a file")
        if args.variant is not None:
            parser.error("--variant is for the random model: the real file's comes from the file")
        if args.fp8_storage and args.model.suffix.lower() == ".gguf":
            parser.error("--fp8-storage applies to safetensors checkpoints, not GGUF")
        variant: Variant = file_variant(args.model)
    elif args.fp8_storage:
        parser.error("--model and --fp8-storage need --mode model or captions")
    else:
        variant = args.variant or "edit"
    points = plan(
        args.mode,
        sizes=args.sizes,
        non_square=args.non_square,
        text_tokens=args.text_tokens,
        text_sweep=args.text_sweep,
        short_text_sizes=args.short_text_sizes,
        references=args.references,
        large_references=args.large_references,
        blocks=args.blocks,
        extra_blocks=args.extra_blocks,
        variant=variant,
        mask=args.mask,
        long_captions=args.long_captions,
        model=str(args.model) if args.model else "",
        fp8_storage=args.fp8_storage,
    )
    if args.dry_run:
        _print_plan(points)
        return
    if args.out is None:
        parser.error("--out is required to measure")
    fresh_points.check_alloc_conf(parser, args.alloc_conf)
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

    print()
    _summarize(lines, args.text_tokens)
    fresh_points.print_counts(lines, args.out)


if __name__ == "__main__":
    main()
