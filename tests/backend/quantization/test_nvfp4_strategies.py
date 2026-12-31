"""Exercise real orchestration with CPU tensor stand-ins for the CUDA launchers."""

import importlib.util
import weakref
from concurrent.futures import ThreadPoolExecutor
from subprocess import CalledProcessError
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_health
from invokeai.backend.quantization import nvfp4_matmul as mm
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.triton_kernels import MAX_CACHE_FAILURES, TritonKernelHealth


class _Unsupported(RuntimeError):
    pass


def _layer(
    bias: int, *, input_scale: torch.Tensor | None = None, weight_scale_2: torch.Tensor | None = None
) -> NVFP4Linear:
    return NVFP4Linear(
        torch.zeros((128, 32), dtype=torch.uint8),
        torch.ones((128, 4), dtype=torch.float8_e4m3fn),
        torch.tensor(0.5) if weight_scale_2 is None else weight_scale_2,
        torch.full((128,), bias, dtype=torch.bfloat16),
        input_scale=input_scale,
    )


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch):
    trace = []
    output_refs = []
    native_pack_requests = []
    state = SimpleNamespace(
        error_at=None,
        error=None,
        corrupt=False,
        corrupt_pack=False,
        bad_arities=set(),
        calibrated_status_override=None,
        ready=True,
        lose_context=False,
        opt_out=False,
    )
    strategy = mm._TritonStrategy()
    context = mm.caps._CapabilityKey("test", torch.device("cpu"), torch.bfloat16, "serial")
    read_guards = mm._read_device_guards
    real_reference = mm._launch_scaled_mm
    real_selector = mm.tuning.select_triton_tiles
    chunk_rows = 2

    def guard(minimum, maximum, factors, input_scale=None, *, input_scales=()):
        if input_scales:
            input_scale = input_scales[0]
        dynamic = input_scale is None
        source_finite = bool(torch.isfinite(minimum) & torch.isfinite(maximum))
        g = (
            torch.maximum(minimum.float().abs(), maximum.float().abs())
            .div(2688)
            .clamp_min(torch.finfo(torch.float32).tiny)
        )
        if not dynamic:
            g = input_scale
        status = 0
        if not source_finite:
            status |= 1 if dynamic else 8
        if not torch.isfinite(g) or g <= 0:
            status |= 1
        for factor in factors:
            if not torch.isfinite(factor) or factor <= 0:
                status |= 2
            product = g * factor
            if not torch.isfinite(product) or product.abs() < torch.finfo(torch.float32).tiny:
                status |= 4
        if input_scales and any(
            not torch.equal(input_scales[0].view(torch.int32), scale.view(torch.int32)) for scale in input_scales[1:]
        ):
            status |= 16
        if input_scales and state.calibrated_status_override is not None:
            status = state.calibrated_status_override
        device_status = torch.tensor(0 if len(factors) in state.bad_arities else status, dtype=torch.int32)
        trace.append(("guard", int(device_status), id(device_status), float(g)))
        return g, device_status

    def guarded_pack(x, g, status, *, native_conversion=False):
        native_pack_requests.append(native_conversion)
        trace.append(("pack", len(x), id(status)))
        if state.lose_context:
            state.ready = False
        if state.opt_out:
            mm.set_nvfp4_compute_enabled(False)
        if int(status):
            # The kernel's invalid branch leaves its new buffers unwritten.
            return torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint8)
        packed, grid, _ = mm._pack_activation(x, g, source_checked=True)
        if state.corrupt_pack:
            packed[0, 0] ^= 1
        return packed, grid

    def launch(packed, grid, g, weight, weight_grid, weight_scale_2, bias, status, *, rows, tile, out):
        trace.append(
            ("multiply", rows, int(bias[0]), id(status), out.untyped_storage().data_ptr(), out.storage_offset())
        )
        output_refs.append(weakref.ref(out._base))
        if state.error_at == len(output_refs):
            raise state.error()
        if int(status) == 0:
            assert packed.numel() and grid.numel()
            out.copy_(bias + int(state.corrupt))
        return out

    def resolve(guards):
        trace.append(("resolve", len(guards)))
        return read_guards(guards)

    def reference(_x, *_operands, **_kwargs):
        assert all(ref() is None for ref in output_refs)
        trace.append(("reference",))
        return torch.full((_x.shape[0], 128), 15, dtype=_x.dtype)

    def host_guard(lo, hi, factors, scale=None):
        trace.append(("host_guard", len(factors)))
        g, status = guard(lo, hi, factors, scale)
        return g, int(status)

    kernels = SimpleNamespace(
        global_scale_and_check_device=lambda lo, hi, factor, scale: guard(lo, hi, (factor,), scale),
        group_global_scale_and_check_device=guard,
        global_scale_and_check=lambda lo, hi, factor, scale=None: host_guard(lo, hi, (factor,), scale),
        group_global_scale_and_check=host_guard,
        fused_activation=lambda x, g, *, source_checked: mm._pack_activation(x, g, source_checked=source_checked),
        guarded_pack_activation=guarded_pack,
    )
    monkeypatch.setattr(mm, "_triton_strategy", strategy)
    monkeypatch.setattr(mm, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(mm, "_group_guard_health", TritonKernelHealth())
    monkeypatch.setattr(mm, "_fused_variant_locks", {})
    monkeypatch.setattr(mm, "_nvfp4_compute_override", True)
    monkeypatch.setattr(nvfp4_health, "matmul_health", nvfp4_health.NVFP4MatmulHealth())
    monkeypatch.setattr(mm.caps, "_capability_key", lambda _: context)
    monkeypatch.setattr(mm.caps, "_native_compute_available", lambda _: state.ready)
    monkeypatch.setattr(mm.caps, "check_launch", lambda _: state.ready)
    monkeypatch.setattr(mm, "_projection_group_layout", lambda x, _: (128, x.shape[-1]))
    monkeypatch.setattr(mm, "_fused_activation_supported", lambda _: True)
    monkeypatch.setattr(mm, "nvfp4_chunk_rows", lambda *_, **__: chunk_rows)
    monkeypatch.setattr(mm, "_fused_activation_qualified", lambda _: True)
    monkeypatch.setattr(mm, "_load_fused_activation_kernels", lambda: kernels)
    monkeypatch.setattr(
        mm,
        "_load_triton_matmul",
        lambda: SimpleNamespace(triton_matmul=launch, UnsupportedTritonNVFP4Error=_Unsupported),
    )
    monkeypatch.setattr(mm, "_read_device_guards", resolve)
    monkeypatch.setattr(mm, "_launch_scaled_mm", reference)
    monkeypatch.setattr(mm.tuning, "has_triton_profiles", lambda *_, **__: True)
    monkeypatch.setattr(
        mm.tuning, "select_triton_tiles", lambda _context, _stage, shapes, **_: ((16, 64, 64, 4, 2),) * len(shapes)
    )
    return SimpleNamespace(
        trace=trace,
        outputs=output_refs,
        native_pack_requests=native_pack_requests,
        state=state,
        strategy=strategy,
        reference=reference,
        real_reference=real_reference,
        real_selector=real_selector,
    )


@pytest.mark.parametrize("corrupt", [False, True], ids=["transient-cache-failure", "invalid-packed-bytes"])
def test_native_packing_requalifies_a_software_stage_and_replays_before_retry(runtime, monkeypatch, corrupt):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1), _layer(2))
    shape = mm.tuning.ProjectionShape(5, 128, 64, 2, True, False)
    stage = ("group", (shape,) * 2, ())
    tiles = ((16, 64, 64, 4, 2),) * 2
    fingerprint = mm.tuning._GB10_STACK
    profiles = {"group": {fingerprint: {stage: tiles}}}
    monkeypatch.setattr(mm.tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(mm.tuning, "_PROFILES", profiles)
    monkeypatch.setattr(mm.tuning, "_GB10_NATIVE_PACK_PROFILES", {stage: tiles})
    monkeypatch.setattr(mm.tuning, "stack_fingerprint", lambda _: fingerprint)
    monkeypatch.setattr(mm.tuning, "select_triton_tiles", runtime.real_selector)

    def project():
        return mm.try_nvfp4_projections(x, modules, report_replay=True)

    with monkeypatch.context() as screening:
        screening.setattr(mm.tuning, "_PROFILES", profiles.copy())
        assert isinstance(project(), tuple)
    assert runtime.native_pack_requests == [False] * 3
    runtime.native_pack_requests.clear()
    runtime.trace.clear()

    runtime.state.corrupt_pack = corrupt
    if not corrupt:
        runtime.state.error_at = len(runtime.outputs) + 2
        runtime.state.error = lambda: OSError("Triton cache write failed")
    assert project() is mm.NVFP4_PROJECTION_REPLAY
    assert runtime.native_pack_requests == [True]
    assert [event[0] for event in runtime.trace[:3]] == ["guard", "resolve", "pack"]
    assert all(ref() is None for ref in runtime.outputs)
    with mm.use_nvfp4_reference_strategy():
        assert all(torch.all(module(x) == 15) for module in modules)
    assert runtime.native_pack_requests == [True]

    assert runtime.strategy._health.is_retired(x.device) is corrupt
    if not corrupt:
        runtime.state.error_at = None
        runtime.native_pack_requests.clear()
        outputs = project()
        assert isinstance(outputs, tuple)
        assert all(torch.all(output == value) for value, output in enumerate(outputs, 1))
        assert runtime.native_pack_requests == [True] * 3


@pytest.mark.parametrize("calibrated", [False, True])
def test_single_warm_call_reads_one_complete_guard_and_writes_final_tail_slice(runtime, calibrated):
    x = torch.full((5, 64), 2, dtype=torch.bfloat16)
    x[-1] = 9
    layer = _layer(3, input_scale=torch.tensor(0.125) if calibrated else None)
    assert torch.equal(layer(x), torch.full_like(x[:, :1].expand(-1, 128), 3))
    runtime.trace.clear()

    output = layer(x)
    guard, *events = runtime.trace
    _, status, identity, g = guard
    assert status == 0 and g == pytest.approx(0.125 if calibrated else 9 / 2688)
    assert events[-1] == ("resolve", 1)
    assert events[::2][:-1] == [("pack", size, identity) for size in (2, 2, 1)]
    assert events[1::2] == [
        ("multiply", size, 3, identity, output.untyped_storage().data_ptr(), offset)
        for size, offset in ((2, 0), (2, 256), (1, 512))
    ]
    assert torch.equal(output, torch.full_like(output, 3))


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_cross_resolves_both_activations_once_and_returns_qkv(runtime, order):
    x = torch.ones((3, 64), dtype=torch.bfloat16)
    context = torch.full((5, 64), 2, dtype=x.dtype)
    modules = (_layer(1), _layer(2), _layer(3))
    assert isinstance(mm.try_nvfp4_cross_projections(x, context, modules, order=order), tuple)
    runtime.trace.clear()

    outputs = mm.try_nvfp4_cross_projections(x, context, modules, order=order)
    assert isinstance(outputs, tuple)
    assert [len(output) for output in outputs] == [3, 5, 5]
    for i, output in enumerate(outputs, 1):
        assert (output == i).all()
    trace = runtime.trace
    q_guard, kv_guard = trace[:2] if order[0] == 0 else trace[1::-1]
    assert q_guard[2] != kv_guard[2]
    assert q_guard[3] == pytest.approx(1 / 2688)
    assert kv_guard[3] == pytest.approx(2 / 2688)
    expected_launches = [1, 1, *([2, 3] * 3)] if order[0] == 0 else [*([3, 2] * 3), 1, 1]
    assert [event[2] for event in trace if event[0] == "multiply"] == expected_launches
    assert trace[-1] == ("resolve", 2)
    assert trace.count(("resolve", 2)) == 1


@pytest.mark.parametrize("cross", [False, True])
def test_final_nonfinite_or_unsafe_factor_declines_whole_stage_then_retries(runtime, cross):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1), _layer(2), _layer(3))
    query = torch.ones((3, 64), dtype=torch.bfloat16)

    def project(value):
        if cross:
            return mm.try_nvfp4_cross_projections(query, value, modules)
        return mm.try_nvfp4_projections(value, modules, report_replay=True)

    assert isinstance(project(x), tuple)
    x[-1, -1] = float("nan")
    runtime.trace.clear()

    assert project(x) is mm.NVFP4_PROJECTION_REPLAY
    assert all(ref() is None for ref in runtime.outputs)
    assert runtime.trace[-1] == ("resolve", 2 if cross else 1)
    x[-1, -1] = 1
    modules[-1].weight_scale_2.fill_(torch.finfo(torch.float32).tiny)
    assert project(x) is mm.NVFP4_PROJECTION_REPLAY
    modules[-1].weight_scale_2.fill_(0.5)
    assert isinstance(project(x), tuple)


def test_single_unsafe_product_decodes_only_that_input_and_nonfinite_errors_propagate(runtime):
    layer = _layer(3)
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    fallback_calls = []

    def forward(value):
        return mm.nvfp4_native_linear(
            value,
            layer.weight,
            layer.weight_scale,
            layer.weight_scale_2,
            layer.bias,
            module=layer,
            fallback=lambda original: fallback_calls.append(original) or torch.zeros((len(original), 128)),
        )

    assert (forward(x) == 3).all()
    tiny = torch.full_like(x, 1.0e-37)
    assert not forward(tiny).any()
    assert len(fallback_calls) == 1 and fallback_calls[0] is tiny
    assert (forward(x) == 3).all()
    x[-1, -1] = float("inf")
    with pytest.raises(ValueError, match="activation global scale"):
        forward(x)
    assert len(fallback_calls) == 1


def test_first_use_group_false_zero_retires_only_its_shared_arity(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    runtime.state.bad_arities = {2}
    modules = (_layer(1), _layer(2))
    modules[-1].weight_scale_2.zero_()

    assert mm.try_nvfp4_projections(x, modules, report_replay=True) is mm.NVFP4_PROJECTION_REPLAY
    assert [entry[0] for entry in runtime.trace] == ["guard", "resolve"]
    assert mm._group_guard_health.is_retired((x.device, 2))
    with mm.use_nvfp4_reference_strategy():
        assert mm.try_nvfp4_projections(x, modules) is None
    assert [entry[0] for entry in runtime.trace] == ["guard", "resolve"]
    assert isinstance(mm.try_nvfp4_projections(x, (_layer(1), _layer(2), _layer(3))), tuple)
    assert not mm._fused_pack_health.is_retired(x.device)
    assert not runtime.strategy._health.is_retired(x.device)
    assert not nvfp4_health.matmul_health.is_retired(x.device)


def test_calibrated_group_mismatch_discards_results_and_next_equal_call_qualifies(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    scales = (torch.full((3,), 0.125)[::3], torch.full((3,), 0.25)[::3])
    assert all(scale.is_contiguous() and scale.stride() == (3,) for scale in scales)
    modules = (_layer(1, input_scale=scales[0]), _layer(2, input_scale=scales[1]))

    def project():
        return mm.try_nvfp4_projections(x, modules, report_replay=True)

    assert project() is None
    assert [entry[0] for entry in runtime.trace] == ["guard", "resolve"]
    modules[1].input_scale.copy_(modules[0].input_scale)
    runtime.trace.clear()
    outputs = project()
    assert isinstance(outputs, tuple)
    assert all(torch.all(output == value) for value, output in enumerate(outputs, 1))
    assert [entry[0] for entry in runtime.trace[:3]] == ["guard", "resolve", "pack"]
    del outputs

    modules[1].input_scale.fill_(0.25)
    assert project() is None
    assert all(ref() is None for ref in runtime.outputs)
    assert not mm._group_guard_health.is_retired((x.device, 2, True))
    assert not nvfp4_health.matmul_health.fallback_counts()
    modules[1].input_scale.copy_(modules[0].input_scale)
    x[-1, -1] = float("nan")
    assert project() is mm.NVFP4_PROJECTION_REPLAY
    assert nvfp4_health.matmul_health.fallback_counts() == {"triton_input_range": 1}
    x[-1, -1] = 1
    assert isinstance(project(), tuple)


def test_calibrated_group_checks_alignment_of_a_warmed_later_scale(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    aligned = torch.tensor(0.125)
    modules = (_layer(1, input_scale=torch.tensor(0.125)), _layer(2, input_scale=aligned))

    def project():
        return mm.try_nvfp4_projections(x, modules, report_replay=True)

    assert isinstance(project(), tuple)
    unaligned = torch.full((2,), 0.125)[1:]
    assert unaligned.data_ptr() % 16 and unaligned.data_ptr() % 4 == 0
    modules[1].input_scale = unaligned
    runtime.trace.clear()
    assert project() is None
    assert runtime.trace == []
    modules[1].input_scale = aligned
    assert isinstance(project(), tuple)


def test_calibrated_mismatch_clears_guard_failure_streak_without_retiring_it(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1, input_scale=torch.tensor(0.125)), _layer(2, input_scale=torch.tensor(0.125)))
    kernels = mm._load_fused_activation_kernels()
    guard = kernels.group_global_scale_and_check_device
    cache_failure = False

    def intermittent_guard(*args, **kwargs):
        if cache_failure:
            raise OSError(5, "Triton cache write failed")
        return guard(*args, **kwargs)

    def project():
        return mm.try_nvfp4_projections(x, modules, report_replay=True)

    monkeypatch.setattr(kernels, "group_global_scale_and_check_device", intermittent_guard)
    assert isinstance(project(), tuple)
    guard_key = (x.device, 2, True)
    for _ in range(MAX_CACHE_FAILURES + 1):
        cache_failure = True
        assert project() is mm.NVFP4_PROJECTION_REPLAY
        cache_failure = False
        modules[1].input_scale.fill_(0.25)
        assert project() is None
        assert not mm._group_guard_health.is_retired(guard_key)
    cache_failure = True
    assert project() is mm.NVFP4_PROJECTION_REPLAY
    cache_failure = False
    modules[1].input_scale.fill_(0.125)
    assert isinstance(project(), tuple)
    cache_failure = True
    for _ in range(MAX_CACHE_FAILURES):
        assert project() is mm.NVFP4_PROJECTION_REPLAY
    assert mm._group_guard_health.is_retired(guard_key)
    assert not mm._group_guard_health.is_retired((x.device, 2))
    cache_failure = False
    assert project() is None


@pytest.mark.parametrize("status", [0, 48], ids=["false-equality", "unknown-bit-with-mismatch"])
def test_calibrated_group_wrong_status_retires_static_guard_before_writing_outputs(runtime, status):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1, input_scale=torch.tensor(0.125)), _layer(2, input_scale=torch.tensor(0.25)))
    runtime.state.calibrated_status_override = status
    assert mm.try_nvfp4_projections(x, modules, report_replay=True) is mm.NVFP4_PROJECTION_REPLAY
    assert [entry[0] for entry in runtime.trace] == ["guard", "resolve"]
    assert mm._group_guard_health.is_retired((x.device, 2, True))
    assert not mm._group_guard_health.is_retired((x.device, 2))
    assert isinstance(mm.try_nvfp4_projections(x, (_layer(1), _layer(2))), tuple)


def test_first_use_scalar_false_zero_replays_real_eager_guard_before_multiply(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    runtime.state.bad_arities = {1}
    layer = _layer(1)
    layer.weight_scale_2.zero_()
    monkeypatch.setattr(mm, "_launch_scaled_mm", runtime.real_reference)

    def protected_multiply(packed, grid, g, weight, weight_grid, factor, bias, dtype):
        assert factor > 0
        runtime.trace.append(("protected_multiply",))
        return bias.expand(len(packed), -1).clone()

    monkeypatch.setattr(mm, "_scaled_mm", protected_multiply)
    with pytest.raises(ValueError, match="weight_scale_2"):
        layer(x)
    assert [entry[0] for entry in runtime.trace] == ["guard", "resolve"]
    assert mm._fused_pack_health.is_retired(x.device)
    assert not runtime.strategy._health.is_retired(x.device)

    # Even though the synchronous wrapper shares the bad kernel, the next valid call can use eager packing.
    layer.weight_scale_2.fill_(0.5)
    assert (layer(x) == 1).all()
    assert [entry[0] for entry in runtime.trace[2:]] == ["protected_multiply"] * 3


def test_first_use_calibrated_single_rejects_a_dynamic_scale(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    layer = _layer(1, input_scale=torch.tensor(0.125))
    kernels = mm._load_fused_activation_kernels()
    guard = kernels.global_scale_and_check_device

    def uncalibrated_guard(minimum, maximum, factor, _input_scale):
        return guard(minimum, maximum, factor, None)

    monkeypatch.setattr(kernels, "global_scale_and_check_device", uncalibrated_guard)

    assert (layer(x) == 15).all()
    assert not runtime.native_pack_requests
    assert not runtime.outputs
    assert mm._fused_pack_health.is_retired(x.device)
    assert not runtime.strategy._health.is_retired(x.device)


def test_reference_group_retirement_during_warm_cross_discards_the_stage(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1), _layer(2), _layer(3))
    assert isinstance(mm.try_nvfp4_cross_projections(x, x, modules), tuple)
    resolve = mm._read_device_guards

    def interleaved_resolve(guards):
        runtime.state.bad_arities = {2}
        modules[-1].weight_scale_2.zero_()
        with mm.use_nvfp4_reference_strategy():
            assert mm.try_nvfp4_projections(x, modules[1:]) is None
        return resolve(guards)

    monkeypatch.setattr(mm, "_read_device_guards", interleaved_resolve)
    assert mm.try_nvfp4_cross_projections(x, x, modules) is mm.NVFP4_PROJECTION_REPLAY
    assert mm._group_guard_health.is_retired((x.device, 2))
    assert all(ref() is None for ref in runtime.outputs)
    assert mm.try_nvfp4_cross_projections(x, x, modules) is None
    assert not mm._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize("during_pack", [True, False], ids=["after-pack", "unmatched-profile"])
def test_single_opt_out_decodes_without_attempting_reference_native(runtime, during_pack, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    layer = _layer(1)
    if during_pack:
        runtime.state.opt_out = True
    else:

        def unmatched(*_args, **_kwargs):
            mm.set_nvfp4_compute_enabled(False)
            return None

        monkeypatch.setattr(mm.tuning, "select_triton_tiles", unmatched)

    def fallback(value):
        assert value is x
        runtime.trace.append(("decode",))
        return torch.zeros_like(value)

    y = mm.nvfp4_native_linear(
        x, layer.weight, layer.weight_scale, layer.weight_scale_2, layer.bias, fallback=fallback, module=layer
    )
    assert not y.any()
    expected = ["guard", "resolve", "pack", "decode"] if during_pack else ["decode"]
    assert [event[0] for event in runtime.trace] == expected


def test_size_one_rank_three_factors_and_calibration_use_scalar_views(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    scale = torch.full((1, 1, 1), 0.125)
    factor = torch.full((1, 1, 1), 0.5)
    layer = _layer(1, input_scale=scale, weight_scale_2=factor)
    assert (layer(x) == 1).all()
    assert (layer(x) == 1).all()
    assert layer.input_scale.shape == layer.weight_scale_2.shape == (1, 1, 1)
    assert not any(event[0] == "reference" for event in runtime.trace)


@pytest.mark.parametrize("failure_at", [2, 6])
def test_group_failure_discards_provisional_outputs_before_reference_replay(runtime, failure_at):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1), _layer(2))
    runtime.state.error_at = failure_at
    runtime.state.error = lambda: RuntimeError("Triton Error [CUDA]: invalid argument")

    assert mm.try_nvfp4_projections(x, modules, report_replay=True) is mm.NVFP4_PROJECTION_REPLAY
    assert all(ref() is None for ref in runtime.outputs)
    with mm.use_nvfp4_reference_strategy():
        assert all((layer(x) == 15).all() for layer in modules)
    assert runtime.strategy._health.is_retired(x.device)
    assert not nvfp4_health.matmul_health.is_retired(x.device)


def test_first_use_output_error_retires_candidate_and_runs_protected_single(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    runtime.state.corrupt = True

    assert (_layer(1)(x) == 15).all()
    assert runtime.trace[-1] == ("reference",)
    assert runtime.strategy._health.is_retired(x.device)
    assert not nvfp4_health.matmul_health.is_retired(x.device)


def test_guarded_pack_mismatch_keeps_independently_validated_shared_packer(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    runtime.state.corrupt_pack = True

    assert (_layer(1)(x) == 15).all()
    assert not runtime.outputs
    assert runtime.strategy._health.is_retired(x.device)
    assert not mm._fused_pack_health.is_retired(x.device)


def test_shared_packer_failure_uses_existing_eager_retry(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    attempts = []

    def pack(*_args):
        raise mm._RetryWithEager

    def reference(*args, use_fused_activation, **kwargs):
        attempts.append(use_fused_activation)
        return runtime.reference(*args, **kwargs)

    monkeypatch.setattr(mm, "_pack_fused", pack)
    monkeypatch.setattr(mm, "_launch_scaled_mm", reference)
    assert (_layer(1)(x) == 15).all()
    assert attempts == [False]
    assert not runtime.strategy._health.is_retired(x.device)


def test_successful_deferred_calls_clear_shared_guard_cache_failure_streak(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    layer = _layer(1)
    kernels = mm._load_fused_activation_kernels()
    guard = kernels.global_scale_and_check_device
    cache_failure = False

    def intermittent_guard(*args):
        if cache_failure:
            raise OSError("Triton cache write failed")
        return guard(*args)

    def eager_multiply(packed, grid, g, weight, weight_grid, factor, bias, dtype):
        runtime.trace.append(("eager_multiply",))
        return bias.expand(len(packed), -1).clone()

    monkeypatch.setattr(kernels, "global_scale_and_check_device", intermittent_guard)
    monkeypatch.setattr(mm, "_launch_scaled_mm", runtime.real_reference)
    monkeypatch.setattr(mm, "_scaled_mm", eager_multiply)

    for cache_failure in (True, False, True, False, True, False):
        runtime.trace.clear()
        assert (layer(x) == 1).all()
        events = [event[0] for event in runtime.trace]
        if cache_failure:
            assert events == ["eager_multiply"] * 3
        else:
            assert events.count("multiply") == 3 and events.count("resolve") == 1
    assert not mm._fused_pack_health.is_retired(x.device)


def test_unsupported_variant_refuses_only_its_stage(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    module = _layer(1)
    runtime.state.error_at = 1
    runtime.state.error = lambda: _Unsupported("compiler did not emit native instructions")
    assert (module(x) == 15).all()
    assert (module(x) == 15).all()
    assert len(runtime.outputs) == 1
    assert (module(x[:3]) == 1).all()


@pytest.mark.parametrize(
    "error",
    [
        torch.OutOfMemoryError("out of memory"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("unrecognized compiler failure"),
        CalledProcessError(-9, ["gcc", "-shared"]),
    ],
)
def test_unknown_fatal_or_cancelled_kernel_error_propagates(runtime, error):
    runtime.state.error_at = 2
    runtime.state.error = lambda: error
    x = torch.ones((5, 64), dtype=torch.bfloat16)

    with pytest.raises(type(error)) as caught:
        _layer(1)(x)
    assert caught.value is error
    assert not runtime.strategy._health.is_retired(x.device)
    assert ("reference",) not in runtime.trace


def test_changed_stream_after_pack_declines_before_launch_and_can_requalify(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1), _layer(2))
    runtime.state.lose_context = True
    assert mm.try_nvfp4_projections(x, modules, report_replay=True) is mm.NVFP4_PROJECTION_REPLAY
    assert not runtime.outputs
    runtime.state.lose_context = False
    runtime.state.ready = True
    assert isinstance(mm.try_nvfp4_projections(x, modules, report_replay=True), tuple)


def test_concurrent_warm_calls_resolve_independent_status_words(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    y = x.clone()
    y[-1, -1] = torch.inf
    modules = (_layer(1), _layer(2))

    def project(value):
        return mm.try_nvfp4_projections(value, modules, report_replay=True)

    assert isinstance(project(x), tuple)
    barrier = Barrier(2)
    resolve = mm._read_device_guards

    def overlapped_resolve(guards):
        barrier.wait(timeout=10)
        return resolve(guards)

    monkeypatch.setattr(mm, "_read_device_guards", overlapped_resolve)
    with ThreadPoolExecutor(max_workers=2) as executor:
        good = executor.submit(project, x)
        bad = executor.submit(project, y)
        assert bad.result(timeout=10) is mm.NVFP4_PROJECTION_REPLAY
        results = good.result(timeout=10)
    assert isinstance(results, tuple)
    assert all((out == value).all() for value, out in enumerate(results, 1))
    assert not runtime.strategy._health.is_retired(x.device)


def test_unprofiled_patched_or_strided_single_uses_protected_execution(runtime, monkeypatch):
    x = torch.ones((5, 128), dtype=torch.bfloat16)
    layer = _layer(1)
    assert (layer(x[:, :64]) == 15).all()
    layer._patches_and_weights = [object()]
    assert (layer(x[:, ::2].contiguous()) == 15).all()
    layer._patches_and_weights.clear()
    monkeypatch.setattr(mm.tuning, "has_triton_profiles", lambda *_: False)
    assert (layer(x[:, ::2].contiguous()) == 15).all()
    assert runtime.trace == [("reference",)] * 3


def test_reference_scope_uses_protected_pytorch_for_profiled_single(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    layer = _layer(1)
    monkeypatch.setattr(mm, "_launch_scaled_mm", runtime.real_reference)

    def protected_multiply(packed, grid, g, weight, weight_grid, factor, bias, dtype):
        runtime.trace.append(("protected_multiply",))
        return bias.expand(len(packed), -1).clone()

    monkeypatch.setattr(mm, "_scaled_mm", protected_multiply)
    assert (layer(x) == 1).all()
    deferred_launches = len(runtime.outputs)
    assert deferred_launches > 0
    runtime.trace.clear()

    with mm.use_nvfp4_reference_strategy():
        assert (layer(x) == 1).all()
        assert ("protected_multiply",) in runtime.trace
        assert len(runtime.outputs) == deferred_launches

    assert (layer(x) == 1).all()
    assert len(runtime.outputs) > deferred_launches


def test_profiled_single_declines_when_weight_is_on_another_device(runtime):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    layer = _layer(1)
    assert (layer(x) == 1).all()
    weight = layer.weight
    deferred_launches = len(runtime.outputs)
    assert deferred_launches > 0

    layer.weight = weight.to(device="meta")
    assert (layer(x) == 15).all()
    assert len(runtime.outputs) == deferred_launches

    layer.weight = weight
    assert (layer(x) == 1).all()
    assert len(runtime.outputs) > deferred_launches


def test_unrelated_single_profile_skips_deferred_layout_and_second_admission(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    layer = _layer(1)
    shape = mm.tuning.ProjectionShape(5, 128, 64, 2, True, False)
    fingerprint = object()
    profile = {("single", (shape,), ()): ((16, 64, 64, 4, 2),)}
    monkeypatch.setattr(mm.tuning, "stack_fingerprint", lambda _: fingerprint)
    monkeypatch.setattr(mm.tuning, "_PROFILES", {"single": {fingerprint: profile}})
    monkeypatch.setattr(mm.tuning, "select_triton_tiles", runtime.real_selector)
    assert (layer(x) == 1).all()

    profile[("single", (shape._replace(rows=7),), ())] = profile.pop(("single", (shape,), ()))
    admit = mm._qualified_context
    admitted = []

    def counted_admission(*args):
        admitted.append(True)
        return admit(*args)

    monkeypatch.setattr(mm, "_qualified_context", counted_admission)
    monkeypatch.setattr(mm, "_triton_projection_supported", lambda *_: pytest.fail("deferred layout was inspected"))
    assert (layer(x) == 15).all()
    assert admitted == [True]


def test_unrelated_cross_shape_is_rejected_by_profile_filter(runtime, monkeypatch):
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    modules = (_layer(1), _layer(2), _layer(3))
    other = mm.tuning.ProjectionShape(7, 128, 64, 2, True, False)
    key = ("cross", (other,) * 3, (0, 1, 2))
    monkeypatch.setattr(mm.tuning, "_PROFILES", {"cross": {object(): {key: ((16, 64, 64, 4, 2),) * 3}}})
    monkeypatch.setattr(mm, "_projection_group_layout", lambda *_: pytest.fail("group layout was inspected"))
    monkeypatch.setattr(mm, "_qualified_context", lambda *_: pytest.fail("device admission was consulted"))
    assert not mm.has_deferred_nvfp4_cross_shape(x, x, modules, order=(0, 1, 2))
    matching_x = torch.ones((7, 64), dtype=x.dtype)
    assert mm.has_deferred_nvfp4_cross_shape(matching_x, matching_x, modules, order=(0, 1, 2))


@pytest.mark.slow
@torch.inference_mode()
def test_cuda_cross_parity_and_replay_with_a_nonfinite_final_chunk(monkeypatch: pytest.MonkeyPatch):
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        pytest.skip("requires the qualified native NVFP4 CUDA and Triton stack")
    device = torch.device("cuda", torch.cuda.current_device())
    query = ((torch.arange(3 * 128, device=device) % 13) - 6).view(3, 128).to(torch.bfloat16)
    context = ((torch.arange(5 * 128, device=device) % 11) - 5).view(5, 128).to(torch.bfloat16)
    monkeypatch.setattr(mm, "_nvfp4_compute_override", True)
    monkeypatch.setattr(nvfp4_health, "matmul_health", nvfp4_health.NVFP4MatmulHealth())
    fused = mm._fused_activation_qualified(query)
    if fused is not True or mm._qualified_context(query, 128) is None:
        pytest.skip(f"requires the qualified fused NVFP4 packer and runtime: {fused}")
    monkeypatch.setattr(mm, "_triton_strategy", mm._TritonStrategy())
    monkeypatch.setattr(mm, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(mm, "_fused_variant_locks", {})
    monkeypatch.setattr(mm, "nvfp4_chunk_rows", lambda *_, **__: 2)
    monkeypatch.setattr(mm.tuning, "has_triton_profiles", lambda *_, **__: True)
    monkeypatch.setattr(
        mm.tuning, "select_triton_tiles", lambda _context, _stage, shapes, **_: ((16, 128, 128, 4, 2),) * len(shapes)
    )
    # The synthetic profile also needs a bias entry for its 16-row-padded chunks.
    monkeypatch.setattr(mm.tuning, "_N1X_BIAS_ROUNDING", {(16, 128, 128): False})
    weight_grid = torch.ones((128, 8), dtype=torch.float8_e4m3fn, device=device)
    weights = torch.full((128, 64), 0x31, dtype=torch.uint8, device=device)
    modules = tuple(
        NVFP4Linear(
            weights.clone(),
            weight_grid.clone(),
            torch.tensor(0.5, device=device),
            torch.full((128,), value, dtype=torch.bfloat16, device=device),
        )
        for value in (1, 2, 3)
    )
    with mm.use_nvfp4_reference_strategy():
        reference = tuple(module(x) for module, x in zip(modules, (query, context, context), strict=True))
    cold = mm.try_nvfp4_cross_projections(query, context, modules)
    assert isinstance(cold, tuple)
    warm = mm.try_nvfp4_cross_projections(query, context, modules)
    assert isinstance(warm, tuple)
    for initial, result, expected in zip(cold, warm, reference, strict=True):
        assert torch.equal(result, initial)
        torch.testing.assert_close(result, expected, atol=0.03125, rtol=0.005)
    context[-1, -1] = torch.nan
    assert mm.try_nvfp4_cross_projections(query, context, modules) is mm.NVFP4_PROJECTION_REPLAY
    context[-1, -1] = 1
    assert isinstance(mm.try_nvfp4_cross_projections(query, context, modules), tuple)
