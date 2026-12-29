"""Diagnose the NVFP4 stages in one warmed, installed-model workload.

Run in a dedicated process and on the thread submitting the forward. For example, from the repo root::

    from pathlib import Path
    from scripts.trace_nvfp4 import trace_nvfp4

    with trace_nvfp4(latents.device) as trace:
        output = model(latents, **conditioning)
    trace.write_report(Path("nvfp4-trace.json"))
    trace.write_shapes(Path("nvfp4-shapes.json"))

Pass the shapes file to ``python -m scripts.benchmark_nvfp4 --trace-shapes``. The report's CUDA event
spans include any idle/dispatch gaps between markers on the workload stream. They are diagnostic
attribution, so use a separate, uninstrumented run to measure model performance. Warm the actual
routes before entering the context to keep initialization and first-use validation out of the trace.
Launch counts include provisional or device-predicated work. Coverage counts published outputs.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch

from invokeai.backend.quantization import nvfp4
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.nvfp4_tuning import ProjectionShape, Stage
from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows

_TRACE_LOCK = threading.Lock()
_PENDING_SPANS = 2048
_NATIVE_ROUTES = {"reference_eager", "reference_fused", "triton"}


def _signature(x, operands, input_scales):
    k = x.shape[-1] if x.ndim else 0
    rows = x.numel() // k if k else 0
    shapes = tuple(
        ProjectionShape(rows, w.shape[0], k, 0, b is not None, scale is not None)
        for (w, _, _, b), scale in zip(operands, input_scales, strict=True)
    )
    resident = tuple(
        all(t is None or t.device == x.device for t in (*weights, scale))
        for weights, scale in zip(operands, input_scales, strict=True)
    )
    return shapes, resident


def _partition(shape: ProjectionShape) -> dict[str, int]:
    tail = (shape.rows - 1) % shape.chunk_rows + 1
    return {
        "chunks": (shape.rows + shape.chunk_rows - 1) // shape.chunk_rows,
        "tail_rows": tail,
        **{
            f"{prefix}_{label}_rows": (rows + tile - 1) // tile * tile
            for prefix, rows in (("chunk", shape.chunk_rows), ("tail", tail))
            for label, tile in (("packed", matmul._GEMM_ROW_ALIGNMENT), ("scale", matmul.TILE_ROWS))
        },
    }


def _replayable(stage: Stage, resident: tuple[bool, ...], route: str) -> bool:
    from scripts.benchmark_nvfp4 import trace_replay_stage

    if route not in _NATIVE_ROUTES or not all(resident):
        return False
    kind, shapes, _ = stage
    if kind == "group" and shapes[0].calibrated and route != "triton":
        return False
    try:
        trace_replay_stage(*stage)
    except ValueError:
        return False
    return True


@dataclass
class _Totals:
    calls: int = 0
    elapsed_ms: float = 0
    counts: Counter[str] = field(default_factory=Counter)


@dataclass
class _Sample:
    stage: Stage
    resident: tuple[bool, ...]
    route: str = "declined"
    counts: Counter[str] = field(default_factory=Counter)
    strategy: bool = False
    scale_guard: bool = False


class _Timeline:
    def __init__(self, device: torch.device):
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.pending: deque[tuple[torch.cuda.Event, torch.cuda.Event, _Totals]] = deque()

    def mark(self) -> torch.cuda.Event:
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("NVFP4 tracing requires the workload to submit projections on one CUDA stream")
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def add(self, start: torch.cuda.Event, end: torch.cuda.Event, totals: _Totals) -> None:
        self.pending.append((start, end, totals))
        if len(self.pending) >= _PENDING_SPANS:
            # Keep event storage bounded even when a long denoising run queues work faster than the GPU.
            self.pending[0][1].synchronize()
            while self.pending and self.pending[0][1].query():
                self._collect_one()

    def _collect_one(self) -> None:
        start, end, totals = self.pending.popleft()
        totals.elapsed_ms += start.elapsed_time(end)

    def collect_completed(self) -> None:
        while self.pending:
            self._collect_one()


class NVFP4Trace:
    def __init__(self) -> None:
        self._stages: dict[tuple[Stage, tuple[bool, ...], str], _Totals] = defaultdict(_Totals)
        self._model_ms: float | None = None
        self._wall_ms: float = 0
        self._health_fallback_counts: dict[str, int] = {}

    def report(self) -> dict:
        if self._model_ms is None:
            raise RuntimeError("NVFP4 trace has no completed native workload")
        native = decoded = 0
        native_ms = 0.0
        rows = []
        for (stage, resident, route), totals in self._stages.items():
            kind, shapes, _ = stage
            if route in _NATIVE_ROUTES:
                native += totals.calls * len(shapes)
                native_ms += totals.elapsed_ms
            elif route == "decoded":
                decoded += totals.calls * len(shapes)
            rows.append(
                {
                    "stage": stage,
                    "sources": (0, 1, 1) if kind == "cross" else (0,) * len(shapes),
                    "resident": resident,
                    "route": route,
                    "calls": totals.calls,
                    "replayable": _replayable(stage, resident, route),
                    "counts": dict(totals.counts),
                    "partitions": [_partition(s) if s.chunk_rows else None for s in shapes],
                    "elapsed_ms": totals.elapsed_ms,
                    "model_share": totals.elapsed_ms / self._model_ms,
                }
            )
        return {
            "model_ms": self._model_ms,
            "model_wall_ms": self._wall_ms,
            "native_projections": native,
            "decoded_projections": decoded,
            "native_coverage": native / (native + decoded),
            "native_model_share": native_ms / self._model_ms,
            "health_fallback_counts": self._health_fallback_counts,
            "stages": rows,
        }

    def write_report(self, path: Path) -> None:
        path.write_text(json.dumps(self.report(), indent=2) + "\n", encoding="utf-8")

    def write_shapes(self, path: Path) -> None:
        from scripts.benchmark_nvfp4 import write_trace_shapes

        if self._model_ms is None:
            raise RuntimeError("NVFP4 trace has no completed native workload")
        stages = dict.fromkeys(stage for stage, resident, route in self._stages if _replayable(stage, resident, route))
        if not stages:
            raise RuntimeError("NVFP4 trace has no compatible shapes for guarded benchmark replay")
        write_trace_shapes(path, {f"trace-{i:03}": stage for i, stage in enumerate(stages, 1)})


def trace_nvfp4(device: torch.device | str) -> AbstractContextManager[NVFP4Trace]:
    """Trace completed CUDA work and NVFP4 dispatches from the calling thread; requires native activity."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("NVFP4 tracing requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _trace(device)


@contextmanager
def _trace(device: torch.device) -> Iterator[NVFP4Trace]:
    if not _TRACE_LOCK.acquire(blocking=False):
        raise RuntimeError("Another NVFP4 trace is active")

    trace = NVFP4Trace()
    thread = threading.get_ident()
    active: _Sample | None = None
    try:
        timeline = _Timeline(device)

        def current() -> _Sample | None:
            return active if threading.get_ident() == thread else None

        def run(stage, resident, call, *, route="declined", reason=None):
            nonlocal active
            start = timeline.mark()
            sample = _Sample(stage, resident, route)
            if reason is not None:
                sample.counts[f"fallback:{reason}"] += 1
            active = sample
            try:
                result = call()
            finally:
                active = None
            end = timeline.mark()
            totals = trace._stages[sample.stage, resident, sample.route]
            totals.calls += 1
            totals.counts.update(sample.counts)
            timeline.add(start, end, totals)
            return result

        def single(original, x, w, g, f, b, *, input_scale=None, **kwargs):
            if threading.get_ident() != thread or x.device != device or active is not None:
                return original(x, w, g, f, b, input_scale=input_scale, **kwargs)
            shapes, resident = _signature(x, ((w, g, f, b),), (input_scale,))
            return run(
                ("single", shapes, ()),
                resident,
                lambda: original(x, w, g, f, b, input_scale=input_scale, **kwargs),
            )

        def group(original, x, modules, **kwargs):
            return grouped(original, (x,), modules, (), kwargs)

        def cross(original, query, context, modules, *, order=(0, 1, 2)):
            return grouped(original, (query, context), modules, order, {"order": order})

        def grouped(original, sources, modules, order, kwargs):
            def call():
                return original(*sources, modules, **kwargs)

            cross = len(sources) == 2
            if (
                threading.get_ident() != thread
                or active is not None
                or any(x.device != device for x in sources)
                or not isinstance(modules, tuple)
                or len(modules) not in ((3,) if cross else (2, 3))
                or (cross and order not in ((0, 1, 2), (2, 0, 1)))
                or any(type(m) not in matmul._projection_types() for m in modules)
            ):
                return call()
            operands = tuple(map(matmul._module_operands, modules))
            scales = tuple(getattr(m, "input_scale", None) for m in modules)
            if cross:
                query, q_resident = _signature(sources[0], operands[:1], scales[:1])
                context, kv_resident = _signature(sources[1], operands[1:], scales[1:])
                return run(("cross", query + context, order), q_resident + kv_resident, call)
            shapes, resident = _signature(sources[0], operands, scales)
            return run(("group", shapes, ()), resident, call)

        def decoded(original, module, x):
            if threading.get_ident() != thread or x.device != device or not isinstance(module, nvfp4.NVFP4Linear):
                return original(module, x)
            if active is not None:
                active.route = "decoded"
                return original(module, x)
            shapes, resident = _signature(
                x, (matmul._module_operands(module),), (getattr(module, "input_scale", None),)
            )
            return run(
                ("single", shapes, ()),
                resident,
                lambda: original(module, x),
                route="decoded",
                reason=module.native_ineligibility_reason,
            )

        def reference(original, projection, **kwargs):
            sample = current()
            if sample is None:
                return original(projection, **kwargs)
            before = sample.counts["fused_pack_calls"]
            sample.strategy = True
            try:
                result = original(projection, **kwargs)
            finally:
                sample.strategy = False
            if isinstance(result, tuple):
                sample.counts["reference_hits"] += 1
                fused = sample.counts["fused_pack_calls"] > before
                kind, shapes, order = sample.stage
                sample.stage = (
                    kind,
                    tuple(s._replace(chunk_rows=min(s.rows, nvfp4_chunk_rows(s.n, s.k, fused=fused))) for s in shapes),
                    order,
                )
                sample.route = "reference_fused" if fused else "reference_eager"
            else:
                sample.counts["reference_misses" if result is None else "reference_retries"] += 1
            return result

        def triton(original, selected, *projections, **kwargs):
            sample = current()
            if sample is None:
                return original(selected, *projections, **kwargs)
            sample.strategy = True
            try:
                result = original(selected, *projections, **kwargs)
            except matmul._RetryWithEager:
                sample.counts["triton_retries"] += 1
                raise
            finally:
                sample.strategy = False
            if isinstance(result, tuple):
                sample.counts["triton_hits"] += 1
                sample.stage = selected.stage, selected.shapes, sample.stage[2]
                sample.route = "triton"
            else:
                sample.counts["triton_misses" if result is None else "triton_retries"] += 1
            return result

        def select(original, *args, **kwargs):
            selected = original(*args, **kwargs)
            if (sample := current()) is not None:
                sample.counts["triton_shape_misses" if selected is None else "triton_shape_hits"] += 1
            return selected

        def count(key):
            def counted(original, *args, **kwargs):
                result = original(*args, **kwargs)
                if (sample := current()) is not None and sample.strategy:
                    sample.counts[key] += 1
                return result

            return counted

        def read(original, tensor, *args, **kwargs):
            result = original(tensor, *args, **kwargs)
            if (sample := current()) is not None and sample.strategy and tensor.device == device:
                sample.counts["host_reads"] += 1
                if sample.scale_guard or tensor.dtype is torch.int32:
                    sample.counts["status_reads"] += 1
            return result

        def scale_guard(original, *args, **kwargs):
            if (sample := current()) is None or not sample.strategy:
                return original(*args, **kwargs)
            sample.counts["scale_checks"] += 1
            sample.scale_guard = True
            try:
                return original(*args, **kwargs)
            finally:
                sample.scale_guard = False

        def fallback(original, reason):
            original(reason)
            if (sample := current()) is not None:
                sample.counts[f"fallback:{reason}"] += 1

        with ExitStack() as patches:
            patched = set()

            def wrap(owner, name, handler):
                original = getattr(owner, name)

                @wraps(original)
                def wrapped(*args, **kwargs):
                    return handler(original, *args, **kwargs)

                patches.enter_context(patch.object(owner, name, wrapped))

            def load(original, names):
                module = original()
                if threading.get_ident() == thread and not isinstance(module, str) and id(module) not in patched:
                    patched.add(id(module))
                    for name, key in names:
                        wrap(module, name, count(key))
                return module

            wrap(
                matmul,
                "_load_fused_activation_kernels",
                lambda original: load(
                    original,
                    (
                        ("fused_activation", "fused_pack_calls"),
                        ("guarded_pack_activation", "guarded_pack_launches"),
                        ("global_scale_and_check_device", "scale_checks"),
                        ("group_global_scale_and_check_device", "scale_checks"),
                    ),
                ),
            )
            wrap(
                matmul,
                "_load_triton_matmul",
                lambda original: load(original, (("triton_matmul", "triton_matmul_launches"),)),
            )
            matmul_health = matmul.health.matmul_health
            for owner, name, handler in (
                (nvfp4, "nvfp4_native_linear", single),
                (matmul, "try_nvfp4_projections", group),
                (matmul, "try_nvfp4_cross_projections", cross),
                (DequantizingLinear, "forward", decoded),
                (matmul._reference_strategy, "run", reference),
                (matmul._triton_strategy, "run", triton),
                (matmul, "_select_triton_stage", select),
                (matmul, "_pack_activation", count("eager_pack_calls")),
                (matmul, "_scaled_mm", count("reference_matmul_launches")),
                (matmul, "_check_global_scale_pair", scale_guard),
                (matmul_health, "count_fallback", fallback),
                (torch.Tensor, "item", read),
                (torch.Tensor, "tolist", read),
            ):
                wrap(owner, name, handler)

            torch.cuda.synchronize(device)
            fallbacks_before = Counter(matmul_health.fallback_counts())
            wall_start = time.perf_counter()
            model_start = timeline.mark()
            yield trace
            model_end = timeline.mark()
            torch.cuda.synchronize(device)
            trace._wall_ms = (time.perf_counter() - wall_start) * 1000
            trace._health_fallback_counts = dict(Counter(matmul_health.fallback_counts()) - fallbacks_before)
        timeline.collect_completed()
        model_ms = model_start.elapsed_time(model_end)
        native = [(route, totals) for (_, _, route), totals in trace._stages.items() if route in _NATIVE_ROUTES]
        if (
            model_ms <= 0
            or not native
            or any(
                totals.counts["triton_matmul_launches" if route == "triton" else "reference_matmul_launches"]
                < totals.calls
                for route, totals in native
            )
        ):
            raise RuntimeError("NVFP4 trace observed no published native work; use a qualified enabled workload")
        trace._model_ms = model_ms
    finally:
        _TRACE_LOCK.release()
