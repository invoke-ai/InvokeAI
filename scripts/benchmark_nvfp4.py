"""Qualify NVFP4 tiles offline against Invoke's protected CUDA projection paths."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from typing import NamedTuple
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


def _shape(rows: int, n: int, k: int, bias: bool = True, calibrated: bool = False) -> ProjectionShape:
    chunk = nvfp4_chunk_rows(n, k, fused=True)
    if not (rows > 0 and n > 0 and k > 0 and n % 128 == k % 64 == 0 and chunk > 0):
        raise ValueError("expected positive rows, N divisible by 128, K divisible by 64 and a valid workspace")
    return ProjectionShape(rows, n, k, min(rows, chunk), bias, calibrated)


def _cases() -> dict[str, Stage]:
    def single(rows: int, n: int, k: int, *, bias: bool = True) -> Stage:
        return ("single", (_shape(rows, n, k, bias),), ())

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
        outputs = matmul.try_nvfp4_projections(query, modules)
        if outputs is None:
            raise _Rejected("production grouped projection declined")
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
    guard_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
    status: torch.Tensor
    rows: int
    expected: torch.Tensor


def _prepack(stage: Stage, fixtures: tuple[_Fixture, ...]) -> dict[ProjectionShape, list[_Packed]]:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    packed: dict[ProjectionShape, list[_Packed]] = {}
    for query, context, modules in fixtures:
        for i, (shape, module) in enumerate(zip(stage[1], modules, strict=True)):
            x = (query if i == 0 else context).view(-1, shape.k)
            minimum, maximum = torch.aminmax(x)
            input_scale = getattr(module, "input_scale", None)
            weight = (module.weight, module.weight_scale, module.weight_scale_2, module.bias)
            ref_g, ref_status = kernels.global_scale_and_check(minimum, maximum, weight[2], input_scale)
            g, status = kernels.global_scale_and_check_device(minimum, maximum, weight[2], input_scale)
            if ref_status or status.item() or not _same_bits(g.reshape(1), ref_g.reshape(1)):
                raise _Rejected("the guarded global scale did not match the protected scale")
            for chunk in x.split(shape.chunk_rows):
                a, grid, _ = kernels.fused_activation(chunk, ref_g, source_checked=True)
                guarded_a, guarded_grid = kernels.guarded_pack_activation(chunk, g, status)
                if not (torch.equal(a, guarded_a) and torch.equal(grid, guarded_grid)):
                    raise _Rejected("guarded and protected pack bytes differ")
                packed.setdefault(shape, []).append(
                    _Packed(
                        (a, grid, g),
                        weight,
                        (minimum, maximum, weight[2], input_scale),
                        status,
                        len(chunk),
                        matmul._scaled_mm(a, grid, g, *weight, torch.bfloat16)[: len(chunk)],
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

    def projection(x, modules, shape):
        return (
            x.view(-1, shape.k),
            tuple(m.weight_scale_2 for m in modules),
            getattr(modules[0], "input_scale", None),
            shape.chunk_rows,
        )

    def groups(fixture: _Fixture) -> tuple:
        query, context, modules = fixture
        if stage[0] != "cross":
            return (projection(query, modules, stage[1][0]),)
        q = projection(query, modules[:1], stage[1][0])
        kv = projection(context, modules[1:], stage[1][1])
        return (kv, q) if stage[2][0] == 2 else (q, kv)

    def extrema(sample: tuple) -> tuple:
        return tuple(torch.aminmax(x) for x, _, _, _ in sample)

    def guards(sample: tuple, *, deferred: bool) -> tuple:
        groups, values = sample
        result = []
        for (_, factors, input_scale, _), (minimum, maximum) in zip(groups, values, strict=True):
            if len(factors) == 1:
                check = kernels.global_scale_and_check_device if deferred else kernels.global_scale_and_check
                g, status = check(minimum, maximum, factors[0], input_scale)
            else:
                check = (
                    kernels.group_global_scale_and_check_device if deferred else kernels.group_global_scale_and_check
                )
                g, status = check(minimum, maximum, factors)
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
    protected = tuple(guards(sample, deferred=False) for sample in guarded_inputs)
    deferred = tuple(guards(sample, deferred=True) for sample in guarded_inputs)
    if any(status for results in protected for _, status in results) or any(
        status for results in deferred for status in matmul._read_device_guards(results)
    ):
        raise _Rejected("invalid scale check input in preparation diagnostics")

    def measure(fn, samples):
        return _time(fn, samples, args.iterations, device)._asdict()

    return {
        "fixture_calls_per_arm": len(fixtures) * args.iterations,
        "activation_extrema": measure(extrema, inputs),
        "scale_guard_and_read": {
            "reference": measure(lambda sample: guards(sample, deferred=False), guarded_inputs),
            "candidate_combined_read": measure(
                lambda sample: matmul._read_device_guards(guards(sample, deferred=True)), guarded_inputs
            ),
            "candidate_device_only": measure(lambda sample: guards(sample, deferred=True), guarded_inputs),
        },
        "activation_pack": {
            "reference": measure(
                lambda sample: packs(sample, deferred=False), tuple(zip(inputs, protected, strict=True))
            ),
            "candidate": measure(
                lambda sample: packs(sample, deferred=True), tuple(zip(inputs, deferred, strict=True))
            ),
        },
    }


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
    from invokeai.backend.quantization.nvfp4_matmul_kernels import global_scale_and_check_device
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
                g, status = global_scale_and_check_device(*sample.guard_inputs)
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
    multiplies = len(fixtures) * sum(math.ceil(shape.rows / shape.chunk_rows) for shape in stage[1])
    actual = counts["triton_matmul" if custom else "_scaled_mm"]
    other = counts["_scaled_mm" if custom else "triton_matmul"]
    pack = counts["guarded_pack_activation" if custom else "fused_activation"]
    if actual != multiplies or other or not pack or counts["_dequantized_weight"]:
        raise _Rejected(f"expected {multiplies} warm native multiplies, observed {dict(counts)}")
    return {
        **counts,
        "scale_guard_launches": counts["global_scale_and_check_device"] + counts["group_global_scale_and_check_device"],
        "status_reads": counts["item"] + counts["tolist"],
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
        return {**record, "rejected": str(error)}

    if previous is not None:
        prior = [row for row in previous["stages"] if row.get("timings")]
        prior.sort(key=lambda row: (not row["timings"]["qualified"], row["timings"]["median_ratio"]))
        plans = [tuple(tuple(tile) for tile in row["tiles"]) for row in prior[: args.top]]
    else:
        plans = []
    ranked = {}
    for shape in packed:
        if previous is None:
            choices = _tiles(shape)
        else:
            selected = {tile for plan in plans for s, tile in zip(stage[1], plan, strict=True) if s == shape}
            if not selected.issubset(_tiles(shape)):
                raise ValueError("the previous report contains a tile outside the enumerated candidates")
            choices = tuple(sorted(selected))
        measured = _rank_tiles(packed[shape], args, device, choices)
        record["prepacked"].append({"shape": shape, "results": measured})
        viable = [row for row in measured if row.get("byte_parity")]
        viable.sort(key=lambda row: median(t["us"] for t in row["prepacked_multiply"]["candidate"]))
        ranked[shape] = [row["tile"] for row in viable[: args.top]]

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
                candidates = _tiles(shape)
                if first_native is not None:
                    candidates = (first_native, *(tile for tile in candidates if tile != first_native))
                _bias_control(packed[shape], candidates, bias_rng, bias_totals)
        record["bias_control"] = [bias_totals[key] for key in sorted(bias_totals)]
    del packed
    for plan in plans:
        record["stages"].append(_stage_record(stage, fixtures, plan, reference, counts, fingerprint, args, device))

    winners = [row for row in record["stages"] if row.get("timings", {}).get("qualified")]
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
    if calibrated:
        raise ValueError("calibrated activation scales are supported for a single projection only")
    if kind == "group":
        rows, n, k, count = values
        if count not in (2, 3):
            raise ValueError("a grouped stage requires two or three projections")
        return kind, (_shape(rows, n, k, bias),) * count, ()
    q_rows, n, q_k, kv_rows, kv_k = values
    return (
        kind,
        (_shape(q_rows, n, q_k, bias), *(_shape(kv_rows, n, kv_k, bias),) * 2),
        (2, 0, 1) if perturbed else (0, 1, 2),
    )


def _json_equivalent(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@torch.inference_mode()
def main() -> None:
    cases = _cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list preset projection stages and exit")
    parser.add_argument(
        "--case", action="append", choices=cases, metavar="NAME", help="select a preset; repeat for multiple stages"
    )
    parser.add_argument(
        "--model-presets", action="store_true", help="select all LTX-2.5, Krea-2 and Z-Image Turbo presets"
    )
    custom = parser.add_mutually_exclusive_group()
    custom.add_argument("--single", nargs=3, type=int, metavar=("ROWS", "N", "K"))
    custom.add_argument("--group", nargs=4, type=int, metavar=("ROWS", "N", "K", "COUNT"))
    custom.add_argument("--cross", nargs=5, type=int, metavar=("Q_ROWS", "N", "Q_K", "KV_ROWS", "KV_K"))
    parser.add_argument("--no-bias", action="store_true", help="omit bias from a custom stage")
    parser.add_argument("--calibrated", action="store_true", help="use a static activation scale for a custom single")
    parser.add_argument("--perturbed", action="store_true", help="use V,Q,K execution order for a custom cross stage")
    parser.add_argument(
        "--host-control",
        action="store_true",
        help="compare resolving status before and after the same prepacked Triton multiply",
    )
    parser.add_argument("--bias-control", action="store_true", help="compare BF16 bias rounding outside timings")
    parser.add_argument("--fixtures", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--iterations", type=int, choices=range(1, 101), default=4, metavar="1-100")
    parser.add_argument("--top", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--seed", type=int, default=0, help="a nonnegative 64-bit seed")
    parser.add_argument(
        "--recheck", type=Path, help="revisit top complete stages from an earlier report on fresh inputs"
    )
    parser.add_argument("--output", type=Path, help="save JSON here; default is stdout")
    args = parser.parse_args()
    if not 0 <= args.seed <= _MAX_SEED:
        parser.error("--seed must be an unsigned 64-bit integer")
    if args.list:
        for name, stage in cases.items():
            print(name, json.dumps(stage))
        return

    if args.no_bias and not (args.single or args.group or args.cross):
        parser.error("--no-bias requires a custom projection stage")
    if args.calibrated and args.single is None:
        parser.error("--calibrated requires --single")
    if args.perturbed and args.cross is None:
        parser.error("--perturbed requires --cross")
    previous = json.loads(args.recheck.read_text(encoding="utf-8")) if args.recheck else None
    if previous is not None:
        previous_seed = previous.get("seed")
        if type(previous_seed) is not int or not 0 <= previous_seed <= _MAX_SEED:
            parser.error("the previous report's seed must be an unsigned 64-bit integer")
        if args.seed == previous_seed:
            parser.error("--recheck requires a different --seed")
    requested = (
        {label: stage for label, stage in cases.items() if label.startswith(("ltx-", "krea2-", "z-image-"))}
        if args.model_presets
        else {}
    )
    requested.update((label, cases[label]) for label in args.case or ())
    for kind, values in (("single", args.single), ("group", args.group), ("cross", args.cross)):
        if values is not None:
            try:
                requested[f"custom-{kind}"] = _custom(
                    kind, values, bias=not args.no_bias, calibrated=args.calibrated, perturbed=args.perturbed
                )
            except ValueError as error:
                parser.error(str(error))
    if not requested:
        if previous is None:
            requested = {"smoke": cases["smoke"]}
        else:
            for label in previous["cases"]:
                if label in cases:
                    requested[label] = cases[label]
                else:
                    parser.error("repeat the custom shape arguments when rechecking a custom stage")
    if previous is not None:
        for label, stage in requested.items():
            if label not in previous["cases"] or not _json_equivalent(stage, previous["cases"][label]["stage"]):
                parser.error(f"stage {label} does not match the previous report")

    if not torch.cuda.is_available():
        parser.error("qualification requires a supported CUDA device")
    device = TorchDevice.normalize(torch.device("cuda"))
    matmul.set_nvfp4_compute_enabled(True)
    context = matmul._qualified_context(torch.empty((1, 64), dtype=torch.bfloat16, device=device), 64)
    fingerprint = tuning.stack_fingerprint(context) if context is not None else None
    if fingerprint is None:
        parser.error("the current CUDA and Triton stack did not qualify")
    if previous is not None and not _json_equivalent(previous["stack"], fingerprint._asdict()):
        parser.error("the previous report's device and software fingerprint differs from the current stack")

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
    with patch.object(tuning, "_PROFILES", {}):
        for label, stage in requested.items():
            print(f"Benchmarking {label}", file=sys.stderr, flush=True)
            record = _case_record(
                stage,
                fingerprint,
                args,
                generator,
                device,
                previous["cases"][label] if previous else None,
                bias_rng=bias_rng,
            )
            report["cases"][label] = record
            print(
                json.dumps({"case": label, "selected": record.get("selected"), "rejected": record.get("rejected")}),
                file=sys.stderr,
            )
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
