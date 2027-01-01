"""NVFP4 trace attribution with CPU tensors and simulated CUDA dispatch and events."""

import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey
from invokeai.backend.util.triton_kernels import TritonKernelHealth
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


def _linear(*, bias=False, decoded=False, input_scale=None):
    return nvfp4.NVFP4Linear(
        torch.zeros(128, 32, dtype=torch.uint8),
        torch.zeros(128, 4, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.ones(()),
        torch.zeros(128) if bias else None,
        input_scale=input_scale,
        full_precision_matmul=decoded,
    )


def _fused_kernels():
    def scale_check(*args):
        return torch.ones(()), torch.zeros((), dtype=torch.int32)

    return SimpleNamespace(
        fused_activation=lambda x: x,
        guarded_pack_activation=lambda x, scale, status: (x, None),
        global_scale_and_check_device=scale_check,
        group_global_scale_and_check_device=scale_check,
    )


def test_trace_attributes_completed_ordered_routes_and_exports_replay_shapes(monkeypatch, tmp_path, traced_cpu):
    query, context = torch.zeros(17, 64), torch.zeros(11, 64)
    modules = _linear(bias=True), _linear(), _linear(bias=True)
    static = _linear(decoded=True)
    kernels = _fused_kernels()
    triton = SimpleNamespace(triton_matmul=lambda *args, out, **kwargs: out.zero_())
    original_fused, original_triton = kernels.fused_activation, triton.triton_matmul
    native_call, group_call = nvfp4.nvfp4_native_linear, matmul.try_nvfp4_projections
    marker = _CapabilityKey(build="test", device=traced_cpu, dtype=query.dtype, concurrency_mode="serial")
    health = matmul.health.matmul_health
    weight, grid, scale, bias = matmul._module_operands(modules[0])
    key = matmul.health.variant_key(
        marker,
        original_input=query,
        x=query,
        packed=torch.zeros(32, 32, dtype=torch.uint8),
        grid=grid,
        g=scale,
        weight=weight,
        weight_scale=grid,
        weight_scale_2=scale,
        bias=bias,
        calibrated=False,
        fused=False,
    )

    def unsupported():
        raise RuntimeError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")

    assert health.run(key, launch=unsupported, validate=lambda _: None) is None

    def reference(projection, **kwargs):
        x, operands, _, _ = projection
        if len(operands) == 1:
            matmul._check_global_scale_pair(torch.ones(()), torch.ones(()))
            x = matmul._pack_activation(x)
        else:
            kernels = matmul._load_fused_activation_kernels()
            _, status = kernels.group_global_scale_and_check_device()
            assert status.item() == 0
            x = kernels.fused_activation(x)
        return tuple(matmul._scaled_mm(x) for _ in operands)

    def select(*projections, order=()):
        shapes = tuple(
            shape
            for x, weights, _, _ in projections
            for shape in matmul._triton_projection_shapes(x, 128, tuple(w[-1] is not None for w in weights))
        )
        return matmul._TritonSelection("cross" if order else "single", shapes, ((16, 64, 64, 4, 2),) * len(shapes))

    def deferred(selected, *projections, order=()):
        kernels = matmul._load_fused_activation_kernels()
        native = matmul._load_triton_matmul()
        if selected.stage == "single":
            x = projections[0].x
            kernels.guarded_pack_activation(x, None, torch.tensor(4, dtype=torch.int32))
            native.triton_matmul(out=x.new_empty((0, 128)))
            matmul.health.matmul_health.count_fallback("triton_unsupported_variant")
            return matmul.NVFP4_PROJECTION_REPLAY
        return matmul._triton_strategy._launch(
            projections, selected.shapes, selected.tiles, order, marker, kernels, native, None, first=False
        )

    def layout(x, group):
        return None if static in group else (128, x.shape[-1])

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
    monkeypatch.setattr(matmul._triton_strategy, "_check_ready", lambda *args: None)

    with trace_nvfp4._trace(traced_cpu) as trace:
        assert nvfp4.NVFP4Linear.forward is nvfp4.NVFP4_LINEAR_FORWARD
        assert len(matmul.try_nvfp4_projections(query, modules)) == 3
        assert matmul.try_nvfp4_projections(query, (modules[0], static)) is None
        assert len(matmul.try_nvfp4_cross_projections(query, context, modules, order=(2, 0, 1))) == 3
        assert modules[0](query).shape == modules[0](query).shape == static(query).shape == (17, 128)
        assert health.run(key, launch=lambda: pytest.fail("cached rejection launched"), validate=lambda _: None) is None

    assert nvfp4.nvfp4_native_linear is native_call
    assert matmul.try_nvfp4_projections is group_call
    assert kernels.fused_activation is original_fused
    assert triton.triton_matmul is original_triton
    report_path = tmp_path / "report.json"
    trace.write_report(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["native_coverage"] == 8 / 9
    assert report["native_model_share"] == 4 / 13
    assert report["health_fallback_counts"] == {
        "unsupported_variant": 1,
        "triton_unsupported_variant": 2,
        "static_hint": 1,
    }
    group, declined, cross, single, decoded = report["stages"]
    assert group["stage"] == ["group", [[17, 128, 64, 17, bias, False] for bias in (True, False, True)], []]
    assert group["counts"] == {
        "host_reads": 1,
        "status_reads": 1,
        "scale_checks": 1,
        "fused_pack_calls": 1,
        "reference_matmul_launches": 3,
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
        "scale_checks": 2,
        "guarded_pack_launches": 2,
        "triton_matmul_launches": 3,
        "triton_hits": 1,
    }
    assert cross["partitions"][1]["tail_packed_rows"] == 16
    assert cross["partitions"][1]["tail_scale_rows"] == 128
    assert single["route"] == "reference_eager"
    assert single["calls"] == single["counts"]["eager_pack_calls"] == single["counts"]["status_reads"] == 2
    assert single["counts"]["scale_checks"] == 2
    assert single["counts"]["triton_retries"] == single["counts"]["fallback:triton_unsupported_variant"] == 2
    assert single["counts"]["reference_matmul_launches"] == single["counts"]["triton_matmul_launches"] == 2
    assert single["counts"]["guarded_pack_launches"] == 2
    assert decoded["route"] == "decoded"
    assert decoded["counts"] == {"fallback:static_hint": 1}

    shapes_path = tmp_path / "shapes.json"
    trace.write_shapes(shapes_path)
    replay = benchmark_nvfp4._read_trace_shapes(shapes_path)
    assert [stage[0] for stage in replay.values()] == ["group", "cross", "single"]
    assert replay["trace-002"][2] == (2, 0, 1)


def test_trace_exports_published_calibrated_groups_and_retains_declines(monkeypatch, tmp_path, traced_cpu):
    x = torch.zeros(19, 64)
    modules = (_linear(input_scale=torch.tensor(0.02)), _linear(input_scale=torch.tensor(0.02)))
    marker = _CapabilityKey(build="test", device=traced_cpu, dtype=x.dtype, concurrency_mode="serial")
    triton = SimpleNamespace(triton_matmul=lambda activation: activation.new_zeros(len(activation), 128))

    def deferred(selected, projection, *, input_scales):
        assert all(shape.calibrated for shape in selected.shapes)
        assert input_scales[0] is projection.input_scale
        if not torch.equal(*input_scales):
            return None
        native = matmul._load_triton_matmul()
        return tuple(native.triton_matmul(projection.x) for _ in projection.operands)

    monkeypatch.setattr(matmul, "_qualified_context", lambda *args: marker)
    monkeypatch.setattr(matmul, "_projection_group_layout", lambda *args: (128, 64))
    monkeypatch.setattr(matmul, "_load_triton_matmul", lambda: triton)
    monkeypatch.setattr(matmul.tuning, "has_triton_profiles", lambda kind, **kwargs: kind == "group")
    monkeypatch.setattr(matmul.tuning, "select_triton_tiles", lambda *args, **kwargs: ((16, 64, 64, 4, 2),) * 2)
    monkeypatch.setattr(matmul._triton_strategy, "run", deferred)
    with trace_nvfp4._trace(traced_cpu) as trace:
        assert isinstance(matmul.try_nvfp4_projections(x, modules), tuple)
        modules[1].input_scale.fill_(0.04)
        assert matmul.try_nvfp4_projections(x, modules) is None
    published, declined = trace.report()["stages"]
    expected = benchmark_nvfp4._custom("group", [19, 128, 64, 2], bias=False, calibrated=True, perturbed=False)
    assert published["stage"] == expected and published["replayable"]
    assert published["counts"]["triton_hits"] == 1
    assert declined["route"] == "declined" and not declined["replayable"]
    assert all(shape.calibrated for shape in declined["stage"][1])
    assert declined["counts"]["triton_misses"] == 1
    assert declined["counts"].get("triton_retries", 0) == 0
    path = tmp_path / "shapes.json"
    trace.write_shapes(path)
    assert benchmark_nvfp4._read_trace_shapes(path) == {"trace-001": expected}


def test_trace_restores_dispatch_when_forward_raises_and_rejects_decode_only(monkeypatch, traced_cpu):
    linear = _linear(decoded=True)
    value = torch.zeros(3, 64)
    group_call, tensor_read = matmul.try_nvfp4_projections, torch.Tensor.item
    kernels = _fused_kernels()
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
    with pytest.raises(RuntimeError, match="no published native work"), trace_nvfp4._trace(traced_cpu) as trace:
        assert torch.equal(linear(value), torch.zeros(3, 128))
    with pytest.raises(RuntimeError, match="no completed native workload"):
        trace.report()


@pytest.mark.parametrize(("failure", "provisional_launches"), [("guard", 0), ("multiply", 1)])
def test_trace_counts_only_published_singles_after_protected_group_replay(
    monkeypatch, tmp_path, traced_cpu, failure, provisional_launches
):
    x = torch.ones(3, 64)
    modules = _linear(), _linear(bias=True)
    modules[1].bias.fill_(2.0)
    context = _CapabilityKey(build="test", device=traced_cpu, dtype=x.dtype, concurrency_mode="serial")
    kernels = _fused_kernels()
    cpu_pack = matmul._pack_activation
    active_failure = None
    launches = 0

    def check_scale_device(minimum, maximum, factors, input_scale=None):
        scale = torch.maximum(minimum.abs(), maximum.abs()) / 2688
        status = 4 if isinstance(factors, tuple) and active_failure == "guard" else 0
        return scale, torch.tensor(status, dtype=torch.int32)

    def read_status(check, *args):
        scale, status = check(*args)
        return scale, int(status.item())

    def scaled_mm(packed, grid, g, weight, weight_scale, weight_scale_2, bias, dtype):
        nonlocal launches
        launches += 1
        output = torch.zeros(len(packed), len(weight), dtype=dtype)
        return output if bias is None else output + bias

    def check_ready(_context):
        return active_failure != "multiply" or launches != 1 or matmul._force_reference.get()

    kernels.fused_activation = cpu_pack
    kernels.global_scale_and_check_device = check_scale_device
    kernels.group_global_scale_and_check_device = check_scale_device
    kernels.global_scale_and_check = lambda *args: read_status(kernels.global_scale_and_check_device, *args)
    kernels.group_global_scale_and_check = lambda *args: read_status(kernels.group_global_scale_and_check_device, *args)
    monkeypatch.setattr(matmul, "_projection_group_layout", lambda *_: (128, 64))
    monkeypatch.setattr(matmul, "_qualified_context", lambda *_: context)
    monkeypatch.setattr(matmul, "_fused_activation_qualified", lambda *_: True)
    monkeypatch.setattr(matmul, "_fused_activation_supported", lambda *_: True)
    monkeypatch.setattr(matmul, "_load_fused_activation_kernels", lambda: kernels)
    monkeypatch.setattr(matmul, "_fused_variant_locks", {})
    monkeypatch.setattr(matmul, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(matmul, "_group_guard_health", TritonKernelHealth())
    monkeypatch.setattr(matmul, "_scaled_mm", scaled_mm)
    monkeypatch.setattr(matmul, "is_nvfp4_compute_enabled", lambda: True)
    monkeypatch.setattr(matmul.caps, "check_launch", check_ready)
    monkeypatch.setattr(matmul.tuning, "has_triton_profiles", lambda *args, **kwargs: False)

    def group():
        return matmul.try_nvfp4_projections(x, modules, report_replay=True)

    expected = group()
    assert isinstance(expected, tuple) and len(expected) == 2
    launches = 0
    active_failure = failure
    with trace_nvfp4._trace(traced_cpu) as trace:
        assert group() is matmul.NVFP4_PROJECTION_REPLAY
        assert launches == provisional_launches
        with matmul.use_nvfp4_reference_strategy():
            outputs = tuple(layer(x) for layer in modules)
    assert all(torch.equal(output, baseline) for output, baseline in zip(outputs, expected, strict=True))

    active_failure = None
    assert isinstance(group(), tuple)

    report = trace.report()
    assert report["native_projections"] == 2
    assert report["native_coverage"] == 1.0
    rejected, *singles = report["stages"]
    assert rejected["route"] == "declined" and not rejected["replayable"]
    assert rejected["counts"]["reference_retries"] == 1
    assert rejected["counts"].get("reference_matmul_launches", 0) == provisional_launches
    assert len(singles) == 2 and all(single["counts"]["reference_hits"] == 1 for single in singles)

    shapes_path = tmp_path / "shapes.json"
    trace.write_shapes(shapes_path)
    replay = benchmark_nvfp4._read_trace_shapes(shapes_path)
    assert [stage[0] for stage in replay.values()] == ["single", "single"]
