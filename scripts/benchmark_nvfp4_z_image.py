"""Compare protected PyTorch NVFP4 and release Triton dispatch on resident Z-Image-Turbo.

Run from the repository root with one visible desktop RTX 50 GPU on a supported release stack::

    python -m scripts.benchmark_nvfp4_z_image --checkpoint PATH --output NEW.json

Use a calibrated NVFP4 checkpoint at 1024 or a dense BF16 checkpoint at 1024 or
2048. Dense weights are packed at load time. All arms use the same resident
transformer, seeded latent and synthetic conditioning.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from math import ceil
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from invokeai.backend.quantization import nvfp4_matmul, nvfp4_tuning
from invokeai.backend.quantization.nvfp4_health import matmul_health
from invokeai.backend.quantization.nvfp4_tuning import ProjectionShape, Stage
from scripts.nvfp4_rtx50_profiles import STAGES, require_stack
from scripts.nvfp4_z_image import DENOISE_STEPS, make_denoiser, resident_transformer
from scripts.trace_nvfp4 import trace_nvfp4

_Denoise = Callable[[], tuple[torch.Tensor, ...]]
_BASELINE = "baseline"
_GROUPED = "candidate"
_SINGLE = "single_only"


def _workload(
    size: int, calibrated: bool, joint_blocks: int, image_blocks: int
) -> tuple[int, dict[str, dict[str, int]]]:
    joint = joint_blocks * DENOISE_STEPS
    image = image_blocks * DENOISE_STEPS
    if calibrated:
        return 128, {_GROUPED: {"trace-001": joint, "trace-002": joint}}
    if size == 1024:
        return 512, {_GROUPED: {"z-image-1024-joint-text512-w1-w3": joint}}
    return 512, {
        _GROUPED: {
            "z-image-2048-joint-text512-w1-w3": joint,
            "z-image-2048-image-refiner-w1-w3": image,
        },
        _SINGLE: {"z-image-2048-joint-text512-ff-in": 2 * joint},
    }


def _check_outputs(
    outputs: tuple[torch.Tensor, ...], reference: tuple[torch.Tensor, ...] | None, arm: str
) -> tuple[torch.Tensor, ...]:
    if len(outputs) != DENOISE_STEPS + 1:
        raise RuntimeError(f"{arm} did not return each denoising prediction and the final latent")
    actual = tuple(tensor.cpu().contiguous() for tensor in outputs)
    for index, tensor in enumerate(actual):
        label = f"denoising step {index + 1}" if index < DENOISE_STEPS else "final latent"
        if not tensor.numel() or not torch.isfinite(tensor).all():
            raise RuntimeError(f"{arm} produced an empty or non-finite tensor at {label}")
        if reference is not None:
            expected = reference[index]
            if (
                tensor.dtype != expected.dtype
                or tensor.shape != expected.shape
                or not torch.equal(tensor.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
            ):
                raise RuntimeError(f"{arm} was not bitwise equal to baseline at {label}")
    return actual if reference is None else reference


def _measure(forward: _Denoise, device: torch.device, arm: str) -> tuple[tuple[torch.Tensor, ...], dict]:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    before = Counter(matmul_health.fallback_counts())
    started = time.perf_counter()
    outputs = forward()
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    fallbacks = dict(Counter(matmul_health.fallback_counts()) - before)
    if fallbacks:
        raise RuntimeError(f"{arm} recorded NVFP4 fallback during denoising: {fallbacks}")
    return outputs, {
        "wall_seconds": seconds,
        "allocated_before_bytes": allocated,
        "reserved_before_bytes": reserved,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "health_fallback_counts": fallbacks,
    }


def _validate_dispatch(report: dict, arm: str, expected: dict[str, int]) -> tuple[dict, Counter[ProjectionShape]]:
    if report["health_fallback_counts"]:
        raise RuntimeError(f"{arm} recorded NVFP4 fallback in the trace: {report['health_fallback_counts']}")
    if not report["native_projections"] or report["decoded_projections"]:
        raise RuntimeError(f"{arm} did not keep all traced NVFP4 projections native")

    wanted = Counter({STAGES[name]: hits for name, hits in expected.items()})
    published: Counter[Stage] = Counter()
    logical: Counter[ProjectionShape] = Counter()
    routes = []
    for row in report["stages"]:
        stage, resident, route, calls, counts = (row[key] for key in ("stage", "resident", "route", "calls", "counts"))
        # Unmatched shape lookups are normal for nontarget layers. Dispatch misses are not.
        if (
            not all(resident)
            or route not in {"reference_eager", "reference_fused", "triton"}
            or any(
                counts.get(key) for key in ("triton_misses", "triton_retries", "reference_misses", "reference_retries")
            )
            or any(key.startswith("fallback:") for key in counts)
        ):
            raise RuntimeError(f"{arm} recorded an incomplete or nonresident NVFP4 dispatch: {row}")
        if route == "triton":
            if stage not in wanted:
                raise RuntimeError(f"{arm} published an unexpected Triton stage: {stage}")
            chunks = [ceil(shape.rows / shape.chunk_rows) for shape in stage[1]]
            if (
                counts.get("triton_hits") != calls
                or counts.get("triton_shape_hits") != calls
                or counts.get("scale_checks") != calls
                or counts.get("status_reads") != calls
                or counts.get("guarded_pack_launches") != calls * chunks[0]
                or counts.get("triton_matmul_launches") != calls * sum(chunks)
            ):
                raise RuntimeError(f"{arm} traced incomplete guarded Triton work: {row}")
            published[stage] += calls
        for shape in stage[1]:
            logical[shape._replace(chunk_rows=0)] += calls
        routes.append({key: row[key] for key in ("stage", "resident", "route", "calls", "counts")})

    if any(hits <= 0 for hits in wanted.values()) or published != wanted:
        observed = {name: published[STAGES[name]] for name in expected}
        raise RuntimeError(f"{arm} published unexpected Triton dispatches. Expected {expected}, observed {observed}")
    return {
        "native_projections": report["native_projections"],
        "decoded_projections": report["decoded_projections"],
        "health_fallback_counts": report["health_fallback_counts"],
        "cases": {name: {"stage": STAGES[name], "calls": published[STAGES[name]]} for name in expected},
        "routes": routes,
    }, logical


def _compare(forward: _Denoise, device: torch.device, plans: dict[str, dict[str, int]], pairs: int) -> dict:
    reference = None

    def scope(arm):
        if arm == _BASELINE:
            return nvfp4_matmul.use_nvfp4_reference_strategy()
        if arm == _SINGLE:
            return patch.object(
                nvfp4_tuning,
                "_PROFILES",
                {stage: profiles for stage, profiles in nvfp4_tuning._PROFILES.items() if stage != "group"},
            )
        return nullcontext()

    def sample(arm, phase):
        nonlocal reference
        print(f"{phase} for {arm}", flush=True)
        with scope(arm):
            outputs, timing = _measure(forward, device, arm)
        reference = _check_outputs(outputs, reference, arm)
        return timing

    arms = (_BASELINE, *plans)
    cold = {arm: sample(arm, "First resident denoise") for arm in arms}
    warmup = {arm: sample(arm, "Warmup") for arm in arms}
    comparisons = {}
    for candidate in plans:
        samples = []
        for index in range(pairs):
            order = (_BASELINE, candidate) if index % 2 == 0 else (candidate, _BASELINE)
            phase = f"Warm pair {index + 1}/{pairs} ({candidate} comparison)"
            timings = {arm: sample(arm, phase) for arm in order}
            samples.append({"order": order, **timings})
        ratios = [row[candidate]["wall_seconds"] / row[_BASELINE]["wall_seconds"] for row in samples]
        comparisons[candidate] = {"warm_pairs": samples, "median_candidate_to_baseline_wall_ratio": median(ratios)}

    dispatch = {}
    baseline_logical = None
    for arm in arms:
        print(f"Tracing {arm} dispatch", flush=True)
        with scope(arm), trace_nvfp4(device) as trace:
            outputs = forward()
        _check_outputs(outputs, reference, arm)
        del outputs
        dispatch[arm], logical = _validate_dispatch(trace.report(), arm, plans.get(arm, {}))
        if baseline_logical is None:
            baseline_logical = logical
        elif logical != baseline_logical:
            raise RuntimeError(f"{arm} did not publish the same logical NVFP4 projections as baseline")

    return {
        "first_resident_denoise": cold,
        "warmup": warmup,
        "comparisons": comparisons,
        "dispatch": dispatch,
        "correctness": {"finite": True, "bitwise_equal": True, "step_predictions": DENOISE_STEPS, "final_latent": True},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local Z-Image-Turbo safetensors checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Write a new JSON report after all checks pass")
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024, help="Square image size in pixels")
    parser.add_argument("--pairs", type=int, default=3, help="Number of warm pairs per comparison")
    parser.add_argument("--seed", type=int, default=10728, help="Seed for the latent and synthetic conditioning")
    args = parser.parse_args(argv)
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be between 0 and 2**64 - 1")
    if not args.checkpoint.is_file():
        parser.error("--checkpoint must be an existing file")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("--output must name a new file in an existing directory")
    if torch.cuda.device_count() != 1:
        parser.error("Z-Image NVFP4 validation requires exactly one visible NVIDIA CUDA device")

    device = torch.device("cuda:0")
    with torch.inference_mode(), torch.cuda.device(device), patch.object(nvfp4_matmul, "_nvfp4_compute_override", True):
        stack = require_stack(device)
        print(f"Loading resident Z-Image transformer on {stack.gpu}", flush=True)
        with resident_transformer(args.checkpoint, device, size=args.size) as (model, calibrated):
            tokens, plans = _workload(args.size, calibrated, len(model.layers), len(model.noise_refiner))
            forward = make_denoiser(model, device, size=args.size, tokens=tokens, seed=args.seed)
            print(f"Benchmarking {args.size}x{args.size} with {tokens} synthetic caption tokens", flush=True)
            report = _compare(forward, device, plans, args.pairs)
            del forward, model

    report.update(
        stack=stack._asdict(),
        checkpoint_type="calibrated_nvfp4" if calibrated else "dense_bf16_to_nvfp4",
        width=args.size,
        height=args.size,
        text_tokens=tokens,
        seed=args.seed,
        first_resident_denoise_scope="First call per arm in one process with shared caches, excluding model load",
    )
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print("Wrote validation report.", flush=True)


if __name__ == "__main__":
    main()
