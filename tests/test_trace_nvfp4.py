"""NVFP4 trace attribution with CPU tensors and simulated CUDA dispatch and events."""

import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4
from invokeai.backend.quantization import nvfp4_matmul as matmul
from scripts import benchmark_nvfp4, trace_nvfp4


@pytest.fixture
def traced_cpu(monkeypatch):
    device = torch.device("cpu")
    sequence = itertools.count()
    complete = -1
    stream = object()

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, cuda_stream):
            assert cuda_stream is stream
            self.timestamp = next(sequence)

        def elapsed_time(self, other):
            assert other.timestamp <= complete
            return float(other.timestamp - self.timestamp)

        def synchronize(self):
            nonlocal complete
            complete = self.timestamp

        def query(self):
            return self.timestamp <= complete

    def synchronize(target):
        nonlocal complete
        assert target == device
        complete = next(sequence)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda target: stream)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(trace_nvfp4, "_PENDING_SPANS", 2)
    monkeypatch.setattr(matmul.health, "matmul_health", matmul.health.NVFP4MatmulHealth())
    return device


def _linear(*, bias=False, decoded=False):
    return nvfp4.NVFP4Linear(
        torch.zeros(128, 32, dtype=torch.uint8),
        torch.zeros(128, 4, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.ones(()),
        torch.zeros(128) if bias else None,
        full_precision_matmul=decoded,
    )


def test_trace_attributes_completed_ordered_routes_and_exports_replay_shapes(monkeypatch, tmp_path, traced_cpu):
    query, context = torch.zeros(17, 64), torch.zeros(11, 64)
    modules = _linear(bias=True), _linear(), _linear(bias=True)
    static = _linear(decoded=True)
    kernels = SimpleNamespace(fused_activation=lambda x: x, guarded_pack_activation=lambda x: x)
    triton = SimpleNamespace(triton_matmul=lambda x: x.new_zeros(len(x), 128))
    original_fused, original_triton = kernels.fused_activation, triton.triton_matmul
    native_call, group_call = nvfp4.nvfp4_native_linear, matmul.try_nvfp4_projections

    def reference(projection, **kwargs):
        x, operands, _, _ = projection
        if len(operands) == 1:
            matmul._check_global_scale_pair(torch.ones(()), torch.ones(()))
            x = matmul._pack_activation(x)
        else:
            torch.zeros((), dtype=torch.int32).item()
            x = matmul._load_fused_activation_kernels().fused_activation(x)
        return tuple(matmul._scaled_mm(x) for _ in operands)

    def select(*projections, order=()):
        shapes = tuple(
            shape
            for x, weights, _, _ in projections
            for shape in matmul._triton_projection_shapes(x, 128, tuple(w[-1] is not None for w in weights))
        )
        return matmul._TritonSelection("cross" if order else "single", shapes, ())

    def deferred(selected, query_projection, context_projection=None, *, order=()):
        kernels = matmul._load_fused_activation_kernels()
        native = matmul._load_triton_matmul()
        if selected.stage == "single":
            native.triton_matmul(kernels.guarded_pack_activation(query_projection.x))
            matmul.health.matmul_health.count_fallback("triton_unsupported_variant")
            return matmul.NVFP4_PROJECTION_REPLAY
        assert order == (2, 0, 1)
        assert torch.zeros(2, dtype=torch.int32).tolist() == [0, 0]
        key_value = kernels.guarded_pack_activation(context_projection.x)
        value = native.triton_matmul(key_value)
        query = native.triton_matmul(kernels.guarded_pack_activation(query_projection.x))
        return query, native.triton_matmul(key_value), value

    def layout(x, group):
        return None if static in group else (128, x.shape[-1])

    marker = object()
    monkeypatch.setattr(matmul, "_qualified_context", lambda *args: marker)
    monkeypatch.setattr(matmul, "_projection_group_layout", layout)
    monkeypatch.setattr(matmul.tuning, "has_triton_profiles", lambda kind, **kwargs: kind != "group")
    monkeypatch.setattr(matmul, "_select_triton_stage", select)
    monkeypatch.setattr(matmul, "_load_fused_activation_kernels", lambda: kernels)
    monkeypatch.setattr(matmul, "_load_triton_matmul", lambda: triton)
    monkeypatch.setattr(matmul, "_pack_activation", lambda x: x)
    monkeypatch.setattr(matmul, "_scaled_mm", lambda x: x.new_zeros(len(x), 128))
    monkeypatch.setattr(matmul._reference_strategy, "run", reference)
    monkeypatch.setattr(matmul._triton_strategy, "run", deferred)

    with trace_nvfp4._trace(traced_cpu) as trace:
        assert nvfp4.NVFP4Linear.forward is nvfp4.NVFP4_LINEAR_FORWARD
        assert len(matmul.try_nvfp4_projections(query, modules)) == 3
        assert matmul.try_nvfp4_projections(query, (modules[0], static)) is None
        assert len(matmul.try_nvfp4_cross_projections(query, context, modules, order=(2, 0, 1))) == 3
        assert modules[0](query).shape == modules[0](query).shape == static(query).shape == (17, 128)

    assert nvfp4.nvfp4_native_linear is native_call
    assert matmul.try_nvfp4_projections is group_call
    assert kernels.fused_activation is original_fused
    assert triton.triton_matmul is original_triton
    report_path = tmp_path / "report.json"
    trace.write_report(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["native_coverage"] == 8 / 9
    assert report["native_model_share"] == 4 / 13
    group, declined, cross, single, decoded = report["stages"]
    assert group["stage"] == ["group", [[17, 128, 64, 17, bias, False] for bias in (True, False, True)], []]
    assert group["counts"] == {
        "host_reads": 1,
        "status_reads": 1,
        "fused_packs": 1,
        "reference_multiplies": 3,
        "reference_hits": 1,
    }
    assert group["resident"] == [True, True, True]
    assert declined["route"] == "declined" and not declined["replayable"]
    assert cross["stage"] == [
        "cross",
        [[17, 128, 64, 17, True, False], [11, 128, 64, 11, False, False], [11, 128, 64, 11, True, False]],
        [2, 0, 1],
    ]
    assert cross["sources"] == [0, 1, 1]
    assert cross["counts"] == {
        "triton_shape_hits": 1,
        "host_reads": 1,
        "status_reads": 1,
        "guarded_packs": 2,
        "triton_multiplies": 3,
        "triton_hits": 1,
    }
    assert cross["partitions"][1]["tail_packed_rows"] == 16
    assert cross["partitions"][1]["tail_scale_rows"] == 128
    assert single["route"] == "reference_eager"
    assert single["calls"] == single["counts"]["eager_packs"] == single["counts"]["status_reads"] == 2
    assert single["counts"]["triton_retries"] == single["counts"]["fallback:triton_unsupported_variant"] == 2
    assert single["counts"]["reference_multiplies"] == single["counts"]["triton_multiplies"] == 2
    assert decoded["route"] == "decoded"
    assert decoded["counts"] == {"fallback:static_hint": 1}

    shapes_path = tmp_path / "shapes.json"
    trace.write_shapes(shapes_path)
    replay = benchmark_nvfp4._read_trace_shapes(shapes_path)
    assert [stage[0] for stage in replay.values()] == ["group", "cross", "single"]
    assert replay["trace-002"][2] == (2, 0, 1)


def test_trace_restores_dispatch_when_forward_raises_and_rejects_decode_only(monkeypatch, traced_cpu):
    linear = _linear(decoded=True)
    value = torch.zeros(3, 64)
    group_call, tensor_read = matmul.try_nvfp4_projections, torch.Tensor.item
    kernels = SimpleNamespace(fused_activation=lambda x: x, guarded_pack_activation=lambda x: x)
    original_fused = kernels.fused_activation
    monkeypatch.setattr(matmul, "_load_fused_activation_kernels", lambda: kernels)

    with pytest.raises(KeyboardInterrupt), trace_nvfp4._trace(traced_cpu):
        matmul._load_fused_activation_kernels()
        raise KeyboardInterrupt
    assert matmul.try_nvfp4_projections is group_call
    assert kernels.fused_activation is original_fused
    assert torch.Tensor.item is tensor_read

    with pytest.raises(RuntimeError, match="Another NVFP4 trace"), trace_nvfp4._trace(traced_cpu):
        with trace_nvfp4._trace(traced_cpu):
            pytest.fail("nested trace acquired an active trace context")
    with pytest.raises(RuntimeError, match="no completed native multiplies"), trace_nvfp4._trace(traced_cpu) as trace:
        assert torch.equal(linear(value), torch.zeros(3, 128))
    with pytest.raises(RuntimeError, match="no completed native workload"):
        trace.report()
