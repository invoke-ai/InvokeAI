"""Qualify NVFP4 tiles offline against Invoke's protected CUDA projection paths."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import ExitStack, nullcontext, suppress
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import NamedTuple, TextIO
from unittest.mock import patch

import torch

from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, quantize_dense_to_nvfp4
from invokeai.backend.quantization.nvfp4_health import matmul_health
from invokeai.backend.quantization.nvfp4_tuning import ProjectionShape, Stage, StageKind, Tile
from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows
from invokeai.backend.util.devices import TorchDevice

_PAIRS = 6
_MAX_SEED = 2**64 - 1
_BIAS_SEED_OFFSET = 1_000_003
_MAX_TRACE_BYTES = 256 * 1024
_MAX_TRACE_STAGES = 512
_MAX_TRACE_DIMENSION = 65_536
_MAX_TRACE_FIXTURE_ELEMENTS = 512 * 2**20


# Complete RTX 5080 plans selected for cross-device validation, in projection order.
_RTX50_TARGETS: dict[str, tuple[tuple[Tile, ...], ...]] = {
    "ltx-9-video-text-cross": (((64, 128, 128, 4, 3),) * 3,),
    "ltx-9-video-text-cross-perturbed": (
        ((64, 128, 128, 4, 3),) * 3,
        ((64, 128, 128, 4, 2), (64, 128, 128, 4, 3), (64, 128, 128, 4, 3)),
    ),
    "ltx-9-video-av-cross": (
        ((64, 128, 128, 4, 3), (32, 128, 128, 4, 2), (32, 128, 128, 4, 2)),
        ((64, 128, 128, 4, 3), (16, 64, 128, 4, 2), (16, 64, 128, 4, 2)),
    ),
    "ltx-9-video-av-cross-perturbed": (
        ((64, 128, 256, 4, 2), (16, 64, 128, 4, 2), (16, 64, 128, 4, 2)),
        ((64, 128, 128, 4, 2), (16, 64, 128, 4, 2), (16, 64, 128, 4, 2)),
    ),
    "ltx-9-audio-ff-in": (
        ((16, 128, 128, 4, 3),),
        ((16, 256, 128, 4, 2),),
    ),
    "ltx-9-audio-text-cross": (
        ((16, 128, 256, 4, 2), (64, 128, 128, 4, 2), (64, 128, 128, 4, 2)),
        ((16, 128, 128, 4, 2), (64, 64, 128, 4, 3), (64, 64, 128, 4, 3)),
    ),
    "ltx-9-audio-av-cross-perturbed": (
        ((16, 64, 128, 4, 2), (64, 128, 128, 4, 3), (64, 128, 128, 4, 3)),
        ((16, 128, 128, 4, 2), (64, 128, 128, 4, 3), (64, 128, 128, 4, 3)),
    ),
    "ltx-33-video-av-cross": (
        ((128, 128, 128, 4, 2), (32, 64, 64, 4, 2), (32, 64, 64, 4, 2)),
        ((64, 128, 128, 4, 3), (32, 128, 128, 4, 2), (32, 128, 128, 4, 2)),
    ),
    "ltx-33-video-av-cross-perturbed": (
        ((128, 128, 128, 4, 2), (128, 128, 64, 4, 4), (128, 128, 64, 4, 4)),
        ((64, 128, 128, 4, 3), (128, 128, 64, 4, 4), (128, 128, 64, 4, 4)),
    ),
    "ltx-33-audio-self": (
        ((64, 128, 256, 4, 2),) * 3,
        ((128, 128, 64, 4, 4),) * 3,
    ),
    "ltx-33-audio-ff-in": (
        ((64, 128, 128, 4, 2),),
        ((64, 128, 128, 4, 3),),
    ),
    "ltx-33-audio-text-cross": (
        ((64, 64, 128, 4, 3), (128, 64, 256, 4, 2), (128, 64, 256, 4, 2)),
        ((128, 64, 256, 4, 2),) * 3,
    ),
    "ltx-33-audio-av-cross": (
        ((64, 128, 256, 4, 2), (128, 128, 128, 4, 2), (128, 128, 128, 4, 2)),
        ((128, 128, 128, 8, 3), (64, 128, 128, 4, 3), (64, 128, 128, 4, 3)),
    ),
    "ltx-33-audio-av-cross-perturbed": (
        ((128, 128, 128, 4, 2), (64, 128, 128, 4, 3), (64, 128, 128, 4, 3)),
        ((64, 128, 128, 4, 2), (64, 128, 128, 4, 3), (64, 128, 128, 4, 3)),
    ),
    "z-image-context-refiner-text512-qkv": (
        ((64, 128, 128, 4, 3),) * 3,
        ((64, 128, 128, 4, 2),) * 3,
    ),
}


def _shape(rows: int, n: int, k: int, bias: bool = True, calibrated: bool = False) -> ProjectionShape:
    chunk = nvfp4_chunk_rows(n, k, fused=True)
    if not (rows > 0 and n > 0 and k > 0 and n % 128 == k % 64 == 0 and chunk > 0):
        raise ValueError("expected positive rows, N divisible by 128, K divisible by 64 and a valid workspace")
    return ProjectionShape(rows, n, k, min(rows, chunk), bias, calibrated)


def _cases() -> dict[str, Stage]:
    def single(rows: int, n: int, k: int, *, bias: bool = True, calibrated: bool = False) -> Stage:
        return ("single", (_shape(rows, n, k, bias=bias, calibrated=calibrated),), ())

    cases = {
        # Keep synthetic smoke shapes independent of the measured bias-rounding table.
        "smoke": single(19, 128, 64, bias=False),
        "smoke-group": ("group", (_shape(19, 128, 64, bias=False),) * 3, ()),
        "smoke-cross": (
            "cross",
            (_shape(19, 128, 64, bias=False), *(_shape(27, 128, 128, bias=False),) * 2),
            (0, 1, 2),
        ),
        "krea2-attention-out": single(4608, 6144, 6144, bias=False),
        "krea2-ff-in": single(4608, 16384, 6144, bias=False),
        "krea2-ff-out": single(4608, 6144, 16384, bias=False),
        "z-image-1024-attention-out": single(4096, 3840, 3840, bias=False),
        "z-image-2048-attention-out": single(16384, 3840, 3840, bias=False),
    }
    for frames, video_rows, audio_rows in ((9, 320, 9), (33, 1920, 34)):
        for stream, width, rows, other_width, other_rows, ff_bias in (
            ("video", 4096, video_rows, 2048, audio_rows, False),
            ("audio", 2048, audio_rows, 4096, video_rows, True),
        ):
            name = f"ltx-{frames}-{stream}"
            shape = _shape(rows, width, width)
            cases[f"{name}-self"] = ("group", (shape,) * 3, ())
            cases[f"{name}-proj"] = single(rows, width, width)
            cases[f"{name}-ff-in"] = single(rows, 4 * width, width, bias=ff_bias)
            cases[f"{name}-ff-out"] = single(rows, width, 4 * width, bias=ff_bias)
            text = (shape, *(_shape(1024, width, width),) * 2)
            mixed = (_shape(rows, 2048, width), *(_shape(other_rows, 2048, other_width),) * 2)
            for label, shapes in (("text-cross", text), ("av-cross", mixed)):
                cases[f"{name}-{label}"] = ("cross", shapes, (0, 1, 2))
                cases[f"{name}-{label}-perturbed"] = ("cross", shapes, (2, 0, 1))
        cases[f"ltx-{frames}-video-av-out"] = single(video_rows, 4096, 2048)
    cases["krea2-1024-joint-text512-attention-kv"] = single(4096 + 512, 1536, 6144, bias=False)
    for px, image_rows in ((1024, 4096), (2048, 16384)):
        name = f"z-image-{px}-joint-text512"
        rows = image_rows + 512
        cases[f"{name}-attention"] = single(rows, 3840, 3840, bias=False)
        cases[f"{name}-ff-in"] = single(rows, 10240, 3840, bias=False)
        cases[f"{name}-ff-out"] = single(rows, 3840, 10240, bias=False)
    cases["qwen3-8b-prefill512-ff-in"] = single(512, 12288, 4096, bias=False)
    cases["qwen-image-4096-attention"] = single(4096, 3072, 3072, calibrated=True)
    cases["qwen-image-4096-ff-in"] = single(4096, 12288, 3072, calibrated=True)
    return cases


def _shared_cases() -> dict[str, Stage]:
    cases: dict[str, Stage] = {}
    for name, rows in (
        ("z-image-1024-joint-text512", 4608),
        ("z-image-2048-joint-text512", 16896),
        ("z-image-1024-image-refiner", 4096),
        ("z-image-2048-image-refiner", 16384),
        ("z-image-context-refiner-text512", 512),
    ):
        cases[f"{name}-qkv"] = ("group", (_shape(rows, 3840, 3840, bias=False),) * 3, ())
        cases[f"{name}-w1-w3"] = ("group", (_shape(rows, 10240, 3840, bias=False),) * 2, ())
    cases["krea2-1024-joint-text512-kv"] = ("group", (_shape(4608, 1536, 6144, bias=False),) * 2, ())
    cases["krea2-1024-joint-text512-gate-up"] = ("group", (_shape(4608, 16384, 6144, bias=False),) * 2, ())
    return cases


def _tiles(shape: ProjectionShape) -> tuple[Tile, ...]:
    if shape.chunk_rows <= 16:
        return (
            (16, 64, 64, 4, 2),
            (16, 64, 128, 4, 2),
            (16, 128, 128, 4, 2),
            (16, 128, 256, 4, 2),
            (16, 128, 128, 4, 3),
            (16, 256, 128, 4, 2),
            (32, 128, 128, 4, 2),
        )
    return (
        (32, 64, 64, 4, 2),
        (32, 128, 128, 4, 2),
        (64, 64, 128, 4, 3),
        (64, 128, 128, 4, 2),
        (64, 128, 128, 4, 3),
        (64, 128, 256, 4, 2),
        (128, 128, 128, 4, 2),
        (128, 128, 128, 4, 3),
        (128, 128, 128, 8, 3),
        (128, 64, 256, 4, 2),
        (128, 128, 64, 4, 4),
    )


def _tile_plans(stage: Stage, ranked: dict[ProjectionShape, list[Tile]]) -> Iterable[tuple[Tile, ...]]:
    unique = tuple(dict.fromkeys(stage[1]))
    for tiles in itertools.product(*(ranked[shape] for shape in unique)):
        choices = dict(zip(unique, tiles, strict=True))
        yield tuple(choices[shape] for shape in stage[1])


def _paired_result(reference: list[float], candidate: list[float]) -> tuple[float, int, bool]:
    if len(reference) != _PAIRS or len(candidate) != _PAIRS:
        raise ValueError("expected six complete timing pairs")
    if not all(x > 0 and math.isfinite(x) for x in (*reference, *candidate)):
        raise ValueError("timings must be positive and finite")
    ratios = [b / a for a, b in zip(reference, candidate, strict=True)]
    ratio, wins = median(ratios), sum(r < 1 for r in ratios)
    return ratio, wins, ratio < 0.98 and wins >= 5


class _Fixture(NamedTuple):
    query: torch.Tensor
    context: torch.Tensor
    modules: tuple[NVFP4Linear, ...]


def _fixture(stage: Stage, device: torch.device, rng: torch.Generator) -> _Fixture:
    kind, shapes, _ = stage
    dtype = torch.bfloat16

    def activation(shape: ProjectionShape) -> torch.Tensor:
        return torch.randn((1, shape.rows, shape.k), dtype=dtype, device=device, generator=rng)

    query = activation(shapes[0])
    context = activation(shapes[1]) if kind == "cross" else query
    modules = []
    for i, shape in enumerate(shapes):
        dense = torch.randn((shape.n, shape.k), dtype=dtype, device=device, generator=rng)
        payload = quantize_dense_to_nvfp4(dense, "benchmark")
        del dense
        bias = torch.randn(shape.n, dtype=dtype, device=device, generator=rng) * 0.05 if shape.bias else None
        input_scale = torch.tensor(0.002, dtype=torch.float32, device=device) if shape.calibrated else None
        # Distinct per-tensor scales exercise products over one shared activation scale.
        modules.append(
            NVFP4Linear(payload.weight, payload.weight_scale, payload.weight_scale_2 * (i + 1), bias, input_scale)
        )
    return _Fixture(query, context, tuple(modules))


def _calibrated_group(stage: Stage) -> bool:
    return stage[0] == "group" and stage[1][0].calibrated


def _input_groups(stage: Stage, fixture: _Fixture, *, protected: bool = False) -> tuple:
    kind, shapes, order = stage
    query, context, modules = fixture
    if protected and _calibrated_group(stage):
        return tuple((query, (shape,), (module,)) for shape, module in zip(shapes, modules, strict=True))
    if kind != "cross":
        return ((query, shapes, modules),)
    q = (query, shapes[:1], modules[:1])
    if order[0] == 2:
        return (context, shapes[:0:-1], modules[:0:-1]), q
    return q, (context, shapes[1:], modules[1:])


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.isfinite(a).all().item()
        and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    )


def _stage_call(stage: Stage, fixture: _Fixture) -> tuple[torch.Tensor, ...]:
    kind, _, order = stage
    query, context, modules = fixture
    if kind == "single":
        return (modules[0](query),)
    if kind == "group":
        if _calibrated_group(stage) and not tuning.has_triton_profiles("group"):
            return tuple(module(query) for module in modules)
        outputs = matmul.try_nvfp4_projections(query, modules)
        if not isinstance(outputs, tuple):
            raise _Rejected("production grouped projection declined or replayed")
        return outputs
    if tuning.has_triton_profiles("cross"):
        outputs = matmul.try_nvfp4_cross_projections(query, context, modules, order=order)
        if not isinstance(outputs, tuple):
            raise _Rejected("production cross projection declined or replayed")
        return outputs

    def kv(ordered: tuple[NVFP4Linear, ...]) -> tuple[torch.Tensor, ...]:
        outputs = matmul.try_nvfp4_projections(context, ordered)
        if outputs is None:
            raise _Rejected("production cross reference declined grouped KV")
        return outputs

    if order[0] == 2:
        v, k = kv((modules[2], modules[1]))
        q = modules[0](query)
    else:
        q = modules[0](query)
        k, v = kv(modules[1:])
    return q, k, v


class _Rejected(Exception):
    """A candidate cannot produce an eligible, bit-identical native result."""


class _Packed(NamedTuple):
    activation: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    weight: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
    guard_inputs: tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor | None, ...]]
    status: torch.Tensor
    rows: int
    expected: torch.Tensor


def _scale_check(kernels, minimum, maximum, factors, input_scales, *, deferred: bool):
    if len(factors) == 1:
        check = kernels.global_scale_and_check_device if deferred else kernels.global_scale_and_check
        return check(minimum, maximum, factors[0], input_scales[0])
    if any(scale is not None for scale in input_scales):
        g, status = kernels.group_global_scale_and_check_device(minimum, maximum, factors, input_scales=input_scales)
        return g, status if deferred else int(status.item())
    check = kernels.group_global_scale_and_check_device if deferred else kernels.group_global_scale_and_check
    return check(minimum, maximum, factors)


def _prepack(stage: Stage, fixtures: tuple[_Fixture, ...]) -> dict[ProjectionShape, list[_Packed]]:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    packed: dict[ProjectionShape, list[_Packed]] = {}
    for fixture in fixtures:
        for activation, shapes, modules in _input_groups(stage, fixture):
            x = activation.view(-1, shapes[0].k)
            minimum, maximum = torch.aminmax(x)
            weights = tuple((m.weight, m.weight_scale, m.weight_scale_2, m.bias) for m in modules)
            factors = tuple(w[2] for w in weights)
            input_scales = tuple(getattr(m, "input_scale", None) for m in modules)
            guard_inputs = (minimum, maximum, factors, input_scales)
            protected = (
                tuple(((factor,), (scale,)) for factor, scale in zip(factors, input_scales, strict=True))
                if _calibrated_group(stage)
                else ((factors, input_scales),)
            )
            g, status = _scale_check(kernels, *guard_inputs, deferred=True)
            if code := status.item():
                raise _Rejected(f"the guarded scale check rejected projection inputs (status {code})")
            references = []
            for ref_factors, ref_scales in protected:
                ref_g, ref_status = _scale_check(kernels, minimum, maximum, ref_factors, ref_scales, deferred=False)
                if ref_status or not _same_bits(g.reshape(1), ref_g.reshape(1)):
                    raise _Rejected("the guarded global scale did not match the protected scale")
                references.append(ref_g)
            for chunk in x.split(shapes[0].chunk_rows):
                guarded_a, guarded_grid = kernels.guarded_pack_activation(chunk, g, status)
                for ref_g in references:
                    a, grid, _ = kernels.fused_activation(chunk, ref_g, source_checked=True)
                    if not (torch.equal(a, guarded_a) and torch.equal(grid, guarded_grid)):
                        raise _Rejected("guarded and protected pack bytes differ")
                operands = (a, grid, g)
                for shape, weight in zip(shapes, weights, strict=True):
                    packed.setdefault(shape, []).append(
                        _Packed(
                            operands,
                            weight,
                            guard_inputs,
                            status,
                            len(chunk),
                            matmul._scaled_mm(*operands, *weight, torch.bfloat16)[: len(chunk)],
                        )
                    )
    return packed


class _Timing(NamedTuple):
    us: float
    allocated: int
    reserved: int
    peak_allocated: int
    peak_reserved: int


def _time(fn: Callable, fixtures: tuple, iterations: int, device: torch.device) -> _Timing:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    start = time.perf_counter_ns()
    for _ in range(iterations):
        for fixture in fixtures:
            fn(fixture)
    torch.cuda.synchronize(device)
    return _Timing(
        (time.perf_counter_ns() - start) / (1_000 * iterations * len(fixtures)),
        allocated,
        reserved,
        torch.cuda.max_memory_allocated(device),
        torch.cuda.max_memory_reserved(device),
    )


def _first_fixture_sweep(
    fn: Callable[[_Fixture], tuple[torch.Tensor, ...]], fixtures: tuple[_Fixture, ...], device: torch.device
) -> tuple[tuple[tuple[torch.Tensor, ...], ...], float]:
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    outputs = tuple(fn(fixture) for fixture in fixtures)
    torch.cuda.synchronize(device)
    return outputs, time.perf_counter() - start


def _preparation_timings(
    stage: Stage, fixtures: tuple[_Fixture, ...], args: argparse.Namespace, device: torch.device
) -> dict:
    """Isolate completed extrema, scale checks/readback, and packs on the stage's real input groups."""
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    def groups(fixture: _Fixture, *, protected: bool = False) -> tuple:
        return tuple(
            (
                x.view(-1, shapes[0].k),
                tuple(m.weight_scale_2 for m in modules),
                tuple(getattr(m, "input_scale", None) for m in modules),
                shapes[0].chunk_rows,
            )
            for x, shapes, modules in _input_groups(stage, fixture, protected=protected)
        )

    def extrema(sample: tuple) -> tuple:
        return tuple(torch.aminmax(x) for x, _, _, _ in sample)

    def guards(sample: tuple, *, deferred: bool) -> tuple:
        groups, values = sample
        result = []
        for (_, factors, input_scales, _), (minimum, maximum) in zip(groups, values, strict=True):
            g, status = _scale_check(kernels, minimum, maximum, factors, input_scales, deferred=deferred)
            result.append(matmul._DeviceGuard(minimum, maximum, g, status) if deferred else (g, status))
        return tuple(result)

    def packs(sample: tuple, *, deferred: bool) -> None:
        groups, results = sample
        for (x, _, _, chunk_rows), result in zip(groups, results, strict=True):
            for chunk in x.split(chunk_rows):
                if deferred:
                    kernels.guarded_pack_activation(chunk, result.scale, result.status)
                else:
                    kernels.fused_activation(chunk, result[0], source_checked=True)

    inputs = tuple(map(groups, fixtures))
    guarded_inputs = tuple((sample, extrema(sample)) for sample in inputs)
    reference_groups = inputs
    reference_inputs = guarded_inputs
    if _calibrated_group(stage):
        reference_groups = tuple(groups(fixture, protected=True) for fixture in fixtures)
        reference_inputs = tuple((sample, extrema(sample)) for sample in reference_groups)
    protected = tuple(guards(sample, deferred=False) for sample in reference_inputs)
    deferred = tuple(guards(sample, deferred=True) for sample in guarded_inputs)
    if any(status for results in protected for _, status in results) or any(
        status for results in deferred for status in matmul._read_device_guards(results)
    ):
        raise _Rejected("invalid scale check input in preparation diagnostics")

    def measure(fn, samples):
        return _time(fn, samples, args.iterations, device)._asdict()

    report = {
        "fixture_calls_per_arm": len(fixtures) * args.iterations,
        "activation_extrema": measure(extrema, inputs),
        "scale_guard_and_read": {
            "reference": measure(lambda sample: guards(sample, deferred=False), reference_inputs),
            "candidate_combined_read": measure(
                lambda sample: matmul._read_device_guards(guards(sample, deferred=True)), guarded_inputs
            ),
            "candidate_device_only": measure(lambda sample: guards(sample, deferred=True), guarded_inputs),
        },
        "activation_pack": {
            "reference": measure(
                lambda sample: packs(sample, deferred=False),
                tuple(zip(reference_groups, protected, strict=True)),
            ),
            "candidate": measure(
                lambda sample: packs(sample, deferred=True), tuple(zip(inputs, deferred, strict=True))
            ),
        },
    }
    if _calibrated_group(stage):
        report["reference_activation_extrema"] = measure(extrema, reference_groups)
    return report


def _pairs(
    reference: Callable,
    candidate: Callable,
    fixtures: tuple,
    args: argparse.Namespace,
    device: torch.device,
    *,
    candidate_profile: dict | None = None,
) -> dict:
    reference_times: list[_Timing] = []
    candidate_times: list[_Timing] = []
    runners = ((reference, reference_times, None), (candidate, candidate_times, candidate_profile))
    for round_ in range(_PAIRS):
        for fn, times, profile in runners if round_ % 2 == 0 else reversed(runners):
            with patch.object(tuning, "_PROFILES", profile) if profile is not None else nullcontext():
                times.append(_time(fn, fixtures, args.iterations, device))
    ratio, wins, qualified = _paired_result([t.us for t in reference_times], [t.us for t in candidate_times])
    return {
        "reference": [t._asdict() for t in reference_times],
        "candidate": [t._asdict() for t in candidate_times],
        "median_ratio": ratio,
        "wins": wins,
        "qualified": qualified,
        "calls_per_arm": _PAIRS * args.iterations * len(fixtures),
    }


def _rank_tiles(
    packed: list[_Packed],
    args: argparse.Namespace,
    device: torch.device,
    choices: tuple[Tile, ...],
) -> list[dict]:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels
    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error, triton_matmul

    def reference(sample: _Packed) -> torch.Tensor:
        return matmul._scaled_mm(*sample.activation, *sample.weight, torch.bfloat16)

    records = []
    for tile in choices:

        def candidate(sample: _Packed, tile: Tile = tile) -> torch.Tensor:
            return triton_matmul(*sample.activation, *sample.weight, sample.status, rows=sample.rows, tile=tile)

        started = time.perf_counter()
        compile_lookup_seconds = 0.0
        try:
            candidate_ok = True
            for sample in packed:
                compile_start = time.perf_counter()

                def inspected(_ptx: str, compile_start: float = compile_start) -> None:
                    nonlocal compile_lookup_seconds
                    compile_lookup_seconds += time.perf_counter() - compile_start

                actual = triton_matmul(
                    *sample.activation,
                    *sample.weight,
                    sample.status,
                    rows=sample.rows,
                    tile=tile,
                    inspect_kernel=inspected,
                )
                candidate_ok &= _same_bits(actual, sample.expected)
        except UnsupportedTritonNVFP4Error as error:
            records.append(
                {"tile": tile, "compile_and_preflight_seconds": time.perf_counter() - started, "rejected": str(error)}
            )
            continue
        record = {
            "tile": tile,
            "rows": sorted({s.rows for s in packed}),
            "native_ptx": True,  # The real launch wrapper rejects emulated PTX before enqueue.
            "byte_parity": candidate_ok,
            "compile_or_lookup_seconds": compile_lookup_seconds,
            "compile_and_preflight_seconds": time.perf_counter() - started,
        }
        records.append(record)
        if not candidate_ok:
            continue
        record["prepacked_multiply"] = _pairs(reference, candidate, tuple(packed), args, device)
        if args.host_control:

            def guard_and_multiply(sample: _Packed, *, early: bool, tile: Tile = tile) -> torch.Tensor:
                g, status = _scale_check(kernels, *sample.guard_inputs, deferred=True)
                if early and status.item():
                    raise _Rejected("invalid input in the host status control")
                a, grid, _ = sample.activation
                result = triton_matmul(a, grid, g, *sample.weight, status, rows=sample.rows, tile=tile)
                if not early and status.item():
                    raise _Rejected("invalid input in the deferred status control")
                return result

            record["prepacked_host_control"] = _pairs(
                lambda sample: guard_and_multiply(sample, early=True),
                lambda sample: guard_and_multiply(sample, early=False),
                tuple(packed),
                args,
                device,
            )
            record["prepacked_host_control"]["status_reads_per_call"] = {"reference": 1, "candidate": 1}
    return records


def _bias_control(
    packed: list[_Packed],
    choices: tuple[Tile, ...],
    rng: torch.Generator,
    totals: dict[tuple[int, int, int], dict],
) -> None:
    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error, triton_matmul

    def mismatch_count(actual: torch.Tensor, expected: torch.Tensor) -> int:
        if actual.shape != expected.shape or actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16:
            raise RuntimeError("Expected matching BF16 result geometry for bias control")
        return int((actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero().item())

    biases: dict[int, torch.Tensor] = {}
    native_tiles: dict[tuple[int, int, int], Tile] = {}
    for sample in packed:
        weight, grid, factor, original_bias = sample.weight
        if original_bias is None:
            continue
        n, packed_k = weight.shape
        k = packed_k * 2
        key = (sample.activation[0].shape[0], n, k)
        stats = totals.setdefault(
            key, {"padded_shape": key, "logical_rows": [], "tiles": [], "comparisons": {}, "unsupported": {}}
        )
        if sample.rows not in stats["logical_rows"]:
            stats["logical_rows"].append(sample.rows)
        operand = id(sample.weight)
        if operand not in biases:
            bias = torch.randn(n, dtype=torch.float32, device=weight.device, generator=rng)
            biases[operand] = bias.mul_(math.sqrt(k)).to(torch.bfloat16)
        operands = (*sample.activation, weight, grid, factor, biases[operand])
        expected = matmul._scaled_mm(*operands, torch.bfloat16)[: sample.rows]
        mismatches: dict[str, int] = {}
        unsupported: dict[str, str] = {}
        tiles = (native_tiles[key],) if key in native_tiles else choices
        if not tiles:
            continue
        for tile in tiles:
            mismatches.clear()
            unsupported.clear()
            for method, separate in (("fused", False), ("separate", True)):
                try:
                    with patch.object(tuning, "separate_bias_rounding", return_value=separate):
                        actual = triton_matmul(*operands, sample.status, rows=sample.rows, tile=tile)
                except UnsupportedTritonNVFP4Error as error:
                    unsupported[method] = str(error)
                    continue
                mismatches[method] = mismatch_count(actual, expected)
                del actual
            if mismatches:
                native_tiles[key] = tile
                break

        elements = expected.numel()
        del expected
        no_bias_operands = (*operands[:-1], None)
        expected_no_bias = matmul._scaled_mm(*no_bias_operands, torch.bfloat16)[: sample.rows]
        try:
            actual = triton_matmul(*no_bias_operands, sample.status, rows=sample.rows, tile=tile)
        except UnsupportedTritonNVFP4Error as error:
            unsupported["no_bias"] = str(error)
        else:
            mismatches["no_bias"] = mismatch_count(actual, expected_no_bias)
            del actual
        del expected_no_bias
        if mismatches and tile not in stats["tiles"]:
            stats["tiles"].append(tile)

        for method, count in mismatches.items():
            comparison = stats["comparisons"].setdefault(
                method, {"chunks": 0, "elements": 0, "mismatched_chunks": 0, "mismatched_elements": 0}
            )
            comparison["chunks"] += 1
            comparison["elements"] += elements
            comparison["mismatched_chunks"] += bool(count)
            comparison["mismatched_elements"] += count
        for method, reason in unsupported.items():
            stats["unsupported"].setdefault(method, Counter())[reason] += 1


def _verify_warm_route(fn: Callable, fixtures: tuple[_Fixture, ...], stage: Stage, *, custom: bool) -> dict[str, int]:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels
    from invokeai.backend.quantization import nvfp4_triton_matmul as triton

    counts: Counter[str] = Counter()

    def count(owner, name: str):
        original = getattr(owner, name)

        def call(*args, **kwargs):
            if owner is not torch.Tensor or (args[0].is_cuda and args[0].dtype is torch.int32):
                counts[name] += 1
            return original(*args, **kwargs)

        return patch.object(owner, name, call)

    with ExitStack() as stack:
        for owner, name in (
            (matmul, "_scaled_mm"),
            (triton, "triton_matmul"),
            (kernels, "fused_activation"),
            (kernels, "guarded_pack_activation"),
            (kernels, "global_scale_and_check_device"),
            (kernels, "group_global_scale_and_check_device"),
            (NVFP4Linear, "_dequantized_weight"),
            (torch.Tensor, "item"),
            (torch.Tensor, "tolist"),
        ):
            stack.enter_context(count(owner, name))
        for fixture in fixtures:
            fn(fixture)
    kind, shapes, _ = stage
    fixture_count = len(fixtures)
    chunk_counts = [math.ceil(shape.rows / shape.chunk_rows) for shape in shapes]
    multiplies = fixture_count * sum(chunk_counts)
    reference_singles = not custom and _calibrated_group(stage)
    packs = multiplies if reference_singles else fixture_count * sum(chunk_counts[: 2 if kind == "cross" else 1])
    single_checks = fixture_count * (len(shapes) if reference_singles else int(kind != "group"))
    group_checks = fixture_count if kind != "single" and not reference_singles else 0
    reads = fixture_count if custom else single_checks + group_checks
    status_reads = counts["item"] + counts["tolist"]
    expected = {
        "_scaled_mm": 0 if custom else multiplies,
        "triton_matmul": multiplies if custom else 0,
        "fused_activation": 0 if custom else packs,
        "guarded_pack_activation": packs if custom else 0,
        "global_scale_and_check_device": single_checks,
        "group_global_scale_and_check_device": group_checks,
        "_dequantized_weight": 0,
    }
    if any(counts[name] != count for name, count in expected.items()) or status_reads != reads:
        raise _Rejected(
            f"expected {multiplies} warm native multiplies, {packs} packs and {reads} status reads, "
            f"observed {dict(counts)}"
        )
    return {
        **counts,
        "scale_guard_launches": counts["global_scale_and_check_device"] + counts["group_global_scale_and_check_device"],
        "status_reads": status_reads,
    }


def _stage_record(
    stage: Stage,
    fixtures: tuple[_Fixture, ...],
    tiles: tuple[Tile, ...],
    reference: tuple[tuple[torch.Tensor, ...], ...],
    reference_counts: dict,
    fingerprint: tuning.StackFingerprint,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    profile = {stage[0]: {fingerprint: {stage: tiles}}}

    def run(fixture: _Fixture) -> tuple[torch.Tensor, ...]:
        return _stage_call(stage, fixture)

    before = matmul_health.fallback_counts()
    try:
        with patch.object(tuning, "_PROFILES", profile):
            candidate, first_use_seconds = _first_fixture_sweep(run, fixtures, device)
            elements = 0
            for outputs, expected in zip(candidate, reference, strict=True):
                for actual, ref in zip(outputs, expected, strict=True):
                    if not _same_bits(actual, ref):
                        raise _Rejected("full projection stage differs from the reference")
                    elements += ref.numel()
            del candidate, outputs, actual
            candidate_counts = _verify_warm_route(run, fixtures, stage, custom=True)
        timings = _pairs(run, run, fixtures, args, device, candidate_profile=profile)
        if matmul_health.fallback_counts() != before:
            raise _Rejected("production reported a fallback during candidate preflight or timing")
    except _Rejected as error:
        return {"tiles": tiles, "rejected": str(error)}
    return {
        "tiles": tiles,
        "candidate_first_use_seconds": first_use_seconds,
        "exact_output_elements": elements,
        "warm_counts_per_fixture_sweep": {"reference": reference_counts, "candidate": candidate_counts},
        "timings": timings,
    }


def _case_record(
    stage: Stage,
    fingerprint: tuning.StackFingerprint,
    args: argparse.Namespace,
    generator: torch.Generator,
    device: torch.device,
    previous: dict | None,
    *,
    bias_rng: torch.Generator | None = None,
    targets: tuple[tuple[Tile, ...], ...] | None = None,
) -> dict:
    record = {"stage": stage, "prepacked": [], "stages": []}
    fixtures = tuple(_fixture(stage, device, generator) for _ in range(args.fixtures))
    initial = matmul_health.fallback_counts()
    try:

        def run(fixture: _Fixture) -> tuple[torch.Tensor, ...]:
            return _stage_call(stage, fixture)

        reference, first_use_seconds = _first_fixture_sweep(run, fixtures, device)
        record["reference_first_use_seconds"] = first_use_seconds
        counts = _verify_warm_route(run, fixtures, stage, custom=False)
        if matmul_health.fallback_counts() != initial:
            raise _Rejected("production reported a fallback while warming the reference")
        packed = _prepack(stage, fixtures)
        record["packing_byte_parity"] = True
        record["preparation_timings"] = _preparation_timings(stage, fixtures, args, device)
    except _Rejected as error:
        if targets is not None:
            record["stages"] = [{"tiles": plan, "rejected": str(error)} for plan in targets]
        return {**record, "rejected": str(error)}

    prior = []
    if targets is not None:
        plans = list(targets)
    elif previous is not None:
        prior = [row for row in previous["stages"] if row.get("timings")]
        prior.sort(key=lambda row: (not row["timings"]["qualified"], row["timings"]["median_ratio"]))
        plans = [tuple(tuple(tile) for tile in row["tiles"]) for row in prior[: args.top]]
    else:
        plans = []
    ranked = {}
    choices_by_shape = {}
    for shape in packed:
        if targets is not None:
            choices = tuple(
                dict.fromkeys(tile for plan in targets for s, tile in zip(stage[1], plan, strict=True) if s == shape)
            )
        elif previous is None:
            choices = _tiles(shape)
        else:
            selected = {tile for plan in plans for s, tile in zip(stage[1], plan, strict=True) if s == shape}
            if not selected.issubset(_tiles(shape)):
                raise ValueError("the previous report contains a tile outside the enumerated candidates")
            choices = tuple(sorted(selected))
        choices_by_shape[shape] = choices
        measured = _rank_tiles(packed[shape], args, device, choices)
        record["prepacked"].append({"shape": shape, "results": measured})
        viable = [row for row in measured if row.get("byte_parity")]
        if targets is None:
            viable.sort(key=lambda row: median(t["us"] for t in row["prepacked_multiply"]["candidate"]))
            viable = viable[: args.top]
        ranked[shape] = [row["tile"] for row in viable]

    if targets is None:
        if previous is None:
            plans = list(_tile_plans(stage, ranked))
        else:
            plans = [
                plan for plan in plans if all(tile in ranked[shape] for shape, tile in zip(stage[1], plan, strict=True))
            ]
    if bias_rng is not None:
        bias_totals: dict[tuple[int, int, int], dict] = {}
        for row in record["prepacked"]:
            shape = row["shape"]
            if shape.bias:
                first_native = next((result["tile"] for result in row["results"] if result.get("native_ptx")), None)
                candidates = choices_by_shape[shape] if targets is not None else _tiles(shape)
                if first_native is not None:
                    candidates = (first_native, *(tile for tile in candidates if tile != first_native))
                _bias_control(packed[shape], candidates, bias_rng, bias_totals)
        record["bias_control"] = [bias_totals[key] for key in sorted(bias_totals)]
    del packed
    for plan in plans:
        if targets is not None and any(tile not in ranked[shape] for shape, tile in zip(stage[1], plan, strict=True)):
            record["stages"].append({"tiles": plan, "rejected": "plan did not pass prepacked preflight"})
        else:
            record["stages"].append(_stage_record(stage, fixtures, plan, reference, counts, fingerprint, args, device))

    timed = [row for row in record["stages"] if row.get("timings")]
    if not timed:
        if targets is None and previous is not None and not prior:
            record["rejected"] = "previous report contains no timed guarded stage to recheck"
        elif not plans:
            record["rejected"] = "no complete guarded stage passed prepacked preflight"
        else:
            record["rejected"] = "no guarded stage passed full projection preflight and timing"
        return record

    winners = [row for row in timed if row["timings"]["qualified"]]
    if winners:
        record["selected"] = min(winners, key=lambda row: row["timings"]["median_ratio"])["tiles"]
    if previous is not None:
        old = tuple(tuple(tile) for tile in previous.get("selected", ()))
        if any(row["tiles"] == old for row in winners):
            record["rechecked_profile"] = old
    return record


def _custom(kind: StageKind, values: list[int], *, bias: bool, calibrated: bool, perturbed: bool) -> Stage:
    if kind == "single":
        return kind, (_shape(*values, bias=bias, calibrated=calibrated),), ()
    if kind == "group":
        rows, n, k, count = values
        if count not in (2, 3):
            raise ValueError("a grouped stage requires two or three projections")
        return kind, (_shape(rows, n, k, bias, calibrated),) * count, ()
    if calibrated:
        raise ValueError("calibrated activation scales are supported for singles and groups")
    q_rows, n, q_k, kv_rows, kv_k = values
    return (
        kind,
        (_shape(q_rows, n, q_k, bias), *(_shape(kv_rows, n, kv_k, bias),) * 2),
        (2, 0, 1) if perturbed else (0, 1, 2),
    )


def _json_equivalent(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def trace_replay_stage(kind, projections, order) -> Stage:
    """Validate one captured stage against the benchmark's fixture and workspace limits."""
    if kind not in ("single", "group", "cross") or not isinstance(projections, (list, tuple)):
        raise ValueError("expected a single, group or cross stage with projections")
    if len(projections) not in {"single": (1,), "group": (2, 3), "cross": (3,)}[kind]:
        raise ValueError(f"unexpected projection count for {kind}")
    if not isinstance(order, (list, tuple)) or any(type(index) is not int for index in order):
        raise ValueError("expected an integer execution order")
    order = tuple(order)
    if order not in (((0, 1, 2), (2, 0, 1)) if kind == "cross" else ((),)):
        raise ValueError(f"unsupported execution order for {kind}")
    shapes = []
    for projection in projections:
        if not isinstance(projection, (list, tuple)) or len(projection) != 6:
            raise ValueError("expected rows, N, K, chunk rows, bias and calibration")
        rows, n, k, chunk, bias, calibrated = projection
        if any(type(dim) is not int or not 0 < dim <= _MAX_TRACE_DIMENSION for dim in (rows, n, k, chunk)):
            raise ValueError(f"trace dimensions must be positive integers up to {_MAX_TRACE_DIMENSION}")
        if type(bias) is not bool or type(calibrated) is not bool:
            raise ValueError("trace bias and calibration flags must be booleans")
        if calibrated and kind == "cross":
            raise ValueError("calibrated activation scales are supported for singles and groups")
        shape = _shape(rows, n, k, bias=bias, calibrated=calibrated)
        if shape.chunk_rows != chunk:
            raise ValueError("trace chunk rows do not match the fused workspace partition")
        shapes.append(shape)
    shared = shapes[1:] if kind == "cross" else shapes
    if any(shape[:4] != shared[0][:4] for shape in shared[1:]):
        raise ValueError("shared projections must have the same rows, N, K and chunk rows")
    if kind == "group" and any(shape.calibrated != shared[0].calibrated for shape in shared[1:]):
        raise ValueError("grouped projections must all use the same calibration mode")
    inputs = (shapes[0], shapes[1]) if kind == "cross" else (shapes[0],)
    elements = sum(s.rows * s.k for s in inputs) + sum(s.n * (s.rows + s.k) for s in shapes)
    if elements > _MAX_TRACE_FIXTURE_ELEMENTS:
        raise ValueError("trace stage exceeds the synthetic fixture size limit")
    return kind, tuple(shapes), order


def _trace_cases(rows) -> dict[str, Stage]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_TRACE_STAGES:
        raise ValueError(f"expected 1 to {_MAX_TRACE_STAGES} trace stages")
    cases = {}
    for entry in rows:
        if not isinstance(entry, dict) or entry.keys() != {"label", "kind", "projections", "order"}:
            raise ValueError("expected a trace stage with label, kind, projections and order")
        label = entry["label"]
        if not isinstance(label, str) or not re.fullmatch(r"trace-[0-9]{3}", label) or label == "trace-000":
            raise ValueError("expected a numeric trace label from trace-001 through trace-999")
        if label in cases:
            raise ValueError(f"duplicate label {label}")
        try:
            cases[label] = trace_replay_stage(entry["kind"], entry["projections"], entry["order"])
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
    return cases


def write_trace_shapes(path: Path, cases: dict[str, Stage]) -> None:
    """Write the bounded shape metadata accepted by --trace-shapes, in capture order."""
    rows = [
        {"label": label, "kind": kind, "projections": shapes, "order": order}
        for label, (kind, shapes, order) in cases.items()
    ]
    _trace_cases(rows)
    payload = (json.dumps(rows, separators=(",", ":")) + "\n").encode("utf-8")
    if len(payload) > _MAX_TRACE_BYTES:
        raise ValueError(f"trace shape file exceeds {_MAX_TRACE_BYTES} bytes")
    path.write_bytes(payload)


def _read_trace_shapes(path: Path) -> dict[str, Stage]:
    with path.open("rb") as source:
        payload = source.read(_MAX_TRACE_BYTES + 1)
    if len(payload) > _MAX_TRACE_BYTES:
        raise ValueError(f"trace shape file exceeds {_MAX_TRACE_BYTES} bytes")
    try:
        rows = json.loads(payload.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError("expected a UTF-8 JSON trace shape file") from error
    return _trace_cases(rows)


def _timed_plans(record: dict) -> int:
    return sum(bool(row.get("timings")) for row in record["stages"])


def _run_pass(requested, fingerprint, args, device, previous, *, pending: TextIO | None = None) -> tuple[dict, int]:
    report = {
        "stack": fingerprint._asdict(),
        "seed": args.seed,
        "fixtures": args.fixtures,
        "iterations": args.iterations,
        "top": args.top,
        "recheck_seed": previous["seed"] if previous else None,
        "first_use_timing_scope": {
            "reference": "Synchronized first production fixture sweep for this case with current caches.",
            "candidate": "Same sweep after prepacked Triton preflight. Compiler entries may already be warm.",
        },
        "cases": {},
    }
    if args.rtx50_targets:
        report["preset"] = "rtx50-targets"
        report["expected_plans"] = sum(map(len, _RTX50_TARGETS.values()))
    generator = torch.Generator(device=device).manual_seed(args.seed)
    bias_rng = None
    if args.bias_control:
        bias_seed = (args.seed + _BIAS_SEED_OFFSET) % (_MAX_SEED + 1)
        bias_rng = torch.Generator(device=device).manual_seed(bias_seed)
        report["bias_control"] = {
            "seed": bias_seed,
            "bias": "Sample standard normal in FP32, multiply by sqrt(K), cast to BF16 once per operand.",
            "reference": "Protected PyTorch scaled_mm, compared bitwise over logical output rows.",
            "methods": {
                "fused": "FP32 fused multiply-add",
                "separate": "Separate FP32 multiply and add",
                "no_bias": "Same packed operands and tile with no bias in either multiply",
            },
        }
    total_timed_plans = 0
    with patch.object(tuning, "_PROFILES", {}):
        if pending is not None:
            print(json.dumps(report, allow_nan=False), file=pending, flush=True)
        for label, stage in requested.items():
            message = f"Benchmarking {label}"
            if pending is not None:
                message += f" (seed {args.seed})"
            print(message, file=sys.stderr, flush=True)
            record = _case_record(
                stage,
                fingerprint,
                args,
                generator,
                device,
                previous["cases"][label] if previous else None,
                bias_rng=bias_rng,
                targets=_RTX50_TARGETS[label] if args.rtx50_targets else None,
            )
            report["cases"][label] = record
            timed_plans = _timed_plans(record)
            total_timed_plans += timed_plans
            if pending is not None:
                print(json.dumps({"case": label, "record": record}, allow_nan=False), file=pending, flush=True)
            else:
                print(
                    json.dumps(
                        {
                            "case": label,
                            "timed_plans": timed_plans,
                            "selected": record.get("selected"),
                            "rejected": record.get("rejected"),
                        }
                    ),
                    file=sys.stderr,
                )
    return report, total_timed_plans


def _publish_report(path: Path, report: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(temporary, path)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _sweep_paths(output: Path) -> tuple[Path, Path, Path]:
    rechecked = output.with_name(f"{output.stem}-rechecked.json")
    first_progress = output.with_name(f"{output.stem}.partial.jsonl")
    second_progress = rechecked.with_name(f"{rechecked.stem}.partial.jsonl")
    return rechecked, first_progress, second_progress


def _run_sweep_pass(requested, fingerprint, args, device, previous, output: Path, progress: Path) -> tuple[dict, int]:
    with progress.open("x", encoding="utf-8") as pending:
        identity = os.fstat(pending.fileno())
        report, timed = _run_pass(requested, fingerprint, args, device, previous, pending=pending)
    _publish_report(output, report)
    with suppress(OSError):
        if os.path.samestat(identity, progress.lstat()):
            progress.unlink()
    return report, timed


def _print_sweep_summary(first: dict, second: dict) -> None:
    for label, candidate in first["cases"].items():
        rechecked = second["cases"][label]
        summary = {
            "case": label,
            "first_timed_plans": _timed_plans(candidate),
            "recheck_timed_plans": _timed_plans(rechecked),
        }
        if first.get("preset") == "rtx50-targets":
            summary["expected_plans"] = len(_RTX50_TARGETS[label])
        if profile := rechecked.get("rechecked_profile"):
            summary["rechecked_profile"] = profile
        elif reason := candidate.get("rejected") or rechecked.get("rejected"):
            summary["rejected"] = reason
        elif candidate.get("selected"):
            summary["unqualified"] = "first-pass selection was not confirmed on the second seed"
        else:
            summary["unqualified"] = "no first-pass selection"
        print(json.dumps(summary), file=sys.stderr)


def _benchmark_fingerprint(device: torch.device) -> tuning.StackFingerprint | None:
    context = matmul._qualified_context(torch.empty((1, 64), dtype=torch.bfloat16, device=device), 64)
    return tuning.stack_fingerprint(context) if context is not None else None


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    presets = _cases()
    shared = _shared_cases()
    cases = presets | shared
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list preset projection stages and exit")
    parser.add_argument(
        "--rtx50-targets",
        action="store_true",
        help="time the 29 ordered RTX 5080 target plans on both seeds (requires --recheck-seed and --output)",
    )
    parser.add_argument(
        "--case", action="append", choices=cases, metavar="NAME", help="select a preset; repeat for multiple stages"
    )
    parser.add_argument(
        "--model-presets",
        action="store_true",
        help="select measured presets for LTX-2.5, Krea-2, Z-Image Turbo, Qwen3, Qwen3-VL and Qwen-Image",
    )
    parser.add_argument("--shared-presets", action="store_true", help="select traced Krea-2 and Z-Image Turbo groups")
    custom = parser.add_mutually_exclusive_group()
    custom.add_argument("--single", nargs=3, type=int, metavar=("ROWS", "N", "K"))
    custom.add_argument("--group", nargs=4, type=int, metavar=("ROWS", "N", "K", "COUNT"))
    custom.add_argument("--cross", nargs=5, type=int, metavar=("Q_ROWS", "N", "Q_K", "KV_ROWS", "KV_K"))
    parser.add_argument("--trace-shapes", type=Path, help="replay ordered shape metadata from a trace JSON file")
    parser.add_argument("--no-bias", action="store_true", help="omit bias from a custom stage")
    parser.add_argument(
        "--calibrated", action="store_true", help="use equal static activation scales for a custom stage"
    )
    parser.add_argument("--perturbed", action="store_true", help="use V,Q,K execution order for a custom cross stage")
    parser.add_argument(
        "--host-control",
        action="store_true",
        help="compare resolving status before and after the same prepacked Triton multiply",
    )
    parser.add_argument("--bias-control", action="store_true", help="compare BF16 bias rounding outside timings")
    parser.add_argument("--fixtures", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--iterations", type=int, choices=range(1, 101), default=4, metavar="1-100")
    parser.add_argument("--top", type=int, choices=range(1, 5))
    parser.add_argument("--seed", type=int, default=0, help="a nonnegative 64-bit seed")
    recheck = parser.add_mutually_exclusive_group()
    recheck.add_argument(
        "--recheck", type=Path, help="revisit top complete stages from an earlier report on fresh inputs"
    )
    recheck.add_argument(
        "--recheck-seed",
        type=int,
        help="sweep both seeds and save a companion -rechecked.json report (requires --output)",
    )
    parser.add_argument("--output", type=Path, help="save JSON to a new file; default is stdout")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= _MAX_SEED:
        parser.error("--seed must be an unsigned 64-bit integer")
    if args.rtx50_targets:
        if args.recheck_seed is None:
            parser.error("--rtx50-targets requires --recheck-seed")
        if args.top is not None:
            parser.error("--rtx50-targets cannot be used with --top")
        if any(
            (
                args.list,
                args.case,
                args.model_presets,
                args.shared_presets,
                args.single,
                args.group,
                args.cross,
                args.trace_shapes,
                args.no_bias,
                args.calibrated,
                args.perturbed,
            )
        ):
            parser.error("--rtx50-targets cannot be used with other case selectors or custom stage options")
    elif args.top is None:
        args.top = 2
    sweep_paths = None
    if args.recheck_seed is not None:
        if not 0 <= args.recheck_seed <= _MAX_SEED:
            parser.error("--recheck-seed must be an unsigned 64-bit integer")
        if args.recheck_seed == args.seed:
            parser.error("--recheck-seed requires a different seed from --seed")
        if args.output is None or not args.output.name:
            parser.error("--recheck-seed requires --output with a report filename")
        sweep_paths = _sweep_paths(args.output)
        for path in (args.output, *sweep_paths):
            if path.exists() or path.is_symlink():
                parser.error(f"sweep requires unused report and progress paths: {path}")
            if args.trace_shapes is not None and path.resolve() == args.trace_shapes.resolve():
                parser.error(f"sweep report and progress paths must differ from --trace-shapes: {path}")
    if args.list:
        for name, stage in cases.items():
            print(name, json.dumps(stage))
        return

    if sweep_paths is None and args.output is not None:
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            parser.error(f"--output must name a new file in an existing directory: {args.output}")
    if args.no_bias and not (args.single or args.group or args.cross):
        parser.error("--no-bias requires a custom projection stage")
    if args.calibrated and args.single is None and args.group is None:
        parser.error("--calibrated requires --single or --group")
    if args.perturbed and args.cross is None:
        parser.error("--perturbed requires --cross")
    previous = None
    if args.recheck is not None:
        try:
            previous = json.loads(args.recheck.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"could not read --recheck report {args.recheck}: {error}")
        if not isinstance(previous, dict):
            parser.error("--recheck report must be a JSON object")
        previous_seed = previous.get("seed")
        if type(previous_seed) is not int or not 0 <= previous_seed <= _MAX_SEED:
            parser.error("the previous report's seed must be an unsigned 64-bit integer")
        if args.seed == previous_seed:
            parser.error("--recheck requires a different --seed")
        previous_cases = previous.get("cases")
        if not isinstance(previous_cases, dict) or not previous_cases:
            parser.error("the previous report's cases must be a nonempty JSON object")
    requested = (
        {
            label: stage
            for label, stage in presets.items()
            if label.startswith(("ltx-", "krea2-", "z-image-", "qwen3-", "qwen-image-"))
        }
        if args.model_presets
        else {}
    )
    if args.shared_presets:
        requested.update(shared)
    requested.update((label, cases[label]) for label in args.case or ())
    for kind, values in (("single", args.single), ("group", args.group), ("cross", args.cross)):
        if values is not None:
            try:
                requested[f"custom-{kind}"] = _custom(
                    kind, values, bias=not args.no_bias, calibrated=args.calibrated, perturbed=args.perturbed
                )
            except ValueError as error:
                parser.error(str(error))
    if args.trace_shapes is not None:
        try:
            requested.update(_read_trace_shapes(args.trace_shapes))
        except OSError:
            parser.error("could not read --trace-shapes")
        except ValueError as error:
            parser.error(str(error))
    if args.rtx50_targets:
        for label, plans in _RTX50_TARGETS.items():
            if label not in cases or not plans or len(set(plans)) != len(plans):
                parser.error(f"invalid --rtx50-targets case or duplicate plan: {label}")
            stage = cases[label]
            for plan in plans:
                if len(plan) != len(stage[1]) or any(
                    tile not in _tiles(shape) for shape, tile in zip(stage[1], plan, strict=True)
                ):
                    parser.error(f"invalid --rtx50-targets plan for {label}: {plan}")
            requested[label] = stage
    if not requested:
        if previous is None:
            requested = {"smoke": cases["smoke"]}
        else:
            for label in previous["cases"]:
                if label in cases:
                    requested[label] = cases[label]
                elif label.startswith("trace-"):
                    parser.error("repeat --trace-shapes when rechecking a traced stage")
                else:
                    parser.error("repeat the custom shape arguments when rechecking a custom stage")
    if previous is not None:
        for label, stage in requested.items():
            previous_case = previous["cases"].get(label)
            if not isinstance(previous_case, dict) or not _json_equivalent(stage, previous_case.get("stage")):
                parser.error(f"stage {label} does not match the previous report")
            previous_stages = previous_case.get("stages")
            if not isinstance(previous_stages, list) or not all(isinstance(row, dict) for row in previous_stages):
                parser.error(f"the previous report's stages for {label} must be a JSON array of objects")
        previous_stack = previous.get("stack")
        if not isinstance(previous_stack, dict) or previous_stack.keys() != set(tuning.StackFingerprint._fields):
            parser.error("the previous report's stack must be a JSON object with the fingerprint fields")

    if sweep_paths is not None:
        try:
            with TemporaryDirectory(dir=args.output.parent) as directory:
                source = Path(directory) / "report"
                source.touch()
                os.link(source, source.with_name("link"))
        except OSError as error:
            parser.error(
                f"sweep requires a writable output directory with hard-link support at {args.output.parent} ({error})"
            )

    if not torch.cuda.is_available():
        parser.error("qualification requires a supported CUDA device")
    device = TorchDevice.normalize(torch.device("cuda"))
    matmul.set_nvfp4_compute_enabled(True)
    fingerprint = _benchmark_fingerprint(device)
    if fingerprint is None:
        parser.error("the current CUDA and Triton stack did not qualify")
    if previous is not None and not _json_equivalent(previous["stack"], fingerprint._asdict()):
        parser.error("the previous report's device and software fingerprint differs from the current stack")

    if sweep_paths is not None:
        rechecked, first_progress, second_progress = sweep_paths
        first, first_timed = _run_sweep_pass(requested, fingerprint, args, device, None, args.output, first_progress)
        if _benchmark_fingerprint(device) != fingerprint:
            parser.error("the device and software fingerprint changed before recheck")
        args.seed = args.recheck_seed
        second, second_timed = _run_sweep_pass(requested, fingerprint, args, device, first, rechecked, second_progress)
        _print_sweep_summary(first, second)
        if args.rtx50_targets:
            expected = first["expected_plans"]
            print(
                f"RTX 50 targets timed {first_timed}/{expected} plans on seed {first['seed']} "
                f"and {second_timed}/{expected} on seed {second['seed']}.",
                file=sys.stderr,
            )
            if first_timed != expected or second_timed != expected:
                parser.exit(1, "RTX 50 target sweep incomplete. See per-plan diagnostics in both reports.\n")
        elif not first_timed or not second_timed:
            parser.exit(
                1, "A sweep pass timed no guarded projection stages. See the per-case diagnostics in both reports.\n"
            )
        return

    report, timed = _run_pass(requested, fingerprint, args, device, previous)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(rendered + "\n")
        except OSError as error:
            parser.error(f"could not write --output report {args.output}: {error}")
    else:
        print(rendered)
    if not timed:
        parser.exit(1, "No guarded projection stages were timed. See the per-case diagnostics in the report.\n")


if __name__ == "__main__":
    main()
