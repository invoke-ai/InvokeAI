from __future__ import annotations

import importlib
import threading
import weakref
from subprocess import CalledProcessError
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_matmul as mmod
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey
from invokeai.backend.util.triton_kernels import TritonKernelHealth

_TRITON_COMPILER_FAILURES = (
    RuntimeError(
        "Failed to find C compiler. Please specify via CC environment variable or set triton.knobs.build.impl."
    ),
    RuntimeError(
        "Failed to find C++ compiler. Please specify via CXX environment variable or set triton.knobs.build.impl."
    ),
    RuntimeError("No C compiler found"),
    RuntimeError("No C compiler found. Set CC to a working compiler."),
    RuntimeError("No C compiler was found"),
    *(
        FileNotFoundError(2, "No such file or directory", name)
        for name in ("cl.exe", "gcc", "g++", "cc", "c++", "clang", "clang++")
    ),
)


def _layer(value: float = 1.0) -> NVFP4Linear:
    n, k = 128, 64
    return NVFP4Linear(
        torch.zeros((n, k // 2), dtype=torch.uint8),
        torch.ones((n, k // 16), dtype=torch.float8_e4m3fn),
        torch.tensor(value, dtype=torch.float32),
        bias=torch.full((n,), value, dtype=torch.bfloat16),
    )


def test_cpu_and_unsupported_group_shape_decline_before_native_admission(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mmod, "_qualified_context", lambda *_: pytest.fail("native admission was consulted"))
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    modules = (_layer(), _layer(2.0))

    assert mmod.try_nvfp4_projections(x, modules, report_replay=True) is None
    assert mmod.try_nvfp4_projections(x, modules[:1]) is None


def test_group_guard_oracle_compares_scale_bytes_and_unsafe_status_bits(monkeypatch: pytest.MonkeyPatch):
    scale = torch.tensor(0.125, dtype=torch.float32)
    factors = (torch.tensor(1.0), torch.tensor(2.0))
    statuses = {id(factors[0]): 0, id(factors[1]): 4}

    class ScalarOracle:
        @staticmethod
        def global_scale_and_check(minimum, maximum, factor):
            return scale.clone(), statuses[id(factor)]

    monkeypatch.setattr(mmod, "_group_guard_launch_ready", lambda _context: True)
    minimum, maximum = torch.tensor(-2.0), torch.tensor(4.0)
    assert mmod._group_guard_matches_oracle(ScalarOracle, object(), minimum, maximum, factors, scale, 4)
    assert not mmod._group_guard_matches_oracle(ScalarOracle, object(), minimum, maximum, factors, scale, 0)
    assert not mmod._group_guard_matches_oracle(
        ScalarOracle, object(), minimum, maximum, factors, torch.tensor(0.25), 4
    )


def _mock_group_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    factor_statuses: tuple[int, ...] = (0, 0),
    chunk_rows: int = 3,
    input_rows: int = 3,
    health_none_at: int | None = None,
    oom_at: int | None = None,
    module_count: int = 2,
    cache_error: bool = False,
    cache_error_arity: int | None = None,
    group_mismatch: bool = False,
):
    modules = tuple(_layer(float(index + 1)) for index in range(module_count))
    x = torch.arange(input_rows * 64, dtype=torch.float32).reshape(input_rows, 64).to(torch.bfloat16)
    context = _CapabilityKey("test", x.device, x.dtype, "serial")
    group_scale = torch.tensor(0.125, dtype=torch.float32)
    factor_statuses = factor_statuses + (0,) * max(0, module_count - len(factor_statuses))
    stats_by_factor = {id(module.weight_scale_2): factor_statuses[index] for index, module in enumerate(modules)}
    group_guard_calls = []
    pack_calls = []
    matmul_calls = []
    packed_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    output_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    health_runs = 0

    class MatmulHealth:
        @staticmethod
        def count_fallback(_reason):
            return None

        def run(self, _key, *, launch, validate):
            nonlocal health_runs
            health_runs += 1
            if health_runs == oom_at:
                raise torch.OutOfMemoryError("injected OOM")
            if health_runs == health_none_at:
                return None
            return launch()

    class Kernels:
        @staticmethod
        def group_global_scale_and_check(minimum, maximum, factors):
            group_guard_calls.append((minimum, maximum, factors))
            if cache_error and (cache_error_arity is None or len(factors) == cache_error_arity):
                raise OSError(5, "Triton cache write failed")
            status = 0
            for factor in factors:
                status |= stats_by_factor[id(factor)]
            scale = torch.tensor(0.25) if group_mismatch else group_scale
            return scale.clone(), status

        @staticmethod
        def global_scale_and_check(minimum, maximum, factor):
            return group_scale.clone(), stats_by_factor[id(factor)]

    def pack(_kernels, activation, g, _context, _calibrated):
        if packed_refs and any(reference() is not None for reference in packed_refs):
            raise AssertionError("previous chunk pack buffers survived until the next chunk allocation")
        packed = torch.zeros((len(activation), activation.shape[1] // 2), dtype=torch.uint8)
        grid = torch.zeros((128, activation.shape[1] // 16), dtype=torch.uint8)
        packed_refs.append(weakref.ref(packed))
        pack_calls.append((activation.shape[0], g))
        return packed, grid

    def scaled_mm(packed, _grid, _g, _weight, _weight_scale, _weight_scale_2, bias, dtype):
        matmul_calls.append(len(packed))
        output = (
            bias.expand(len(packed), -1).clone() if bias is not None else torch.zeros(len(packed), 128, dtype=dtype)
        )
        output_refs.append(weakref.ref(output))
        return output

    monkeypatch.setattr(mmod, "_projection_group_layout", lambda _x, _modules: (128, 64))
    monkeypatch.setattr(mmod, "_qualified_context", lambda *_: context)
    monkeypatch.setattr(mmod.caps, "check_launch", lambda _context: True)
    monkeypatch.setattr(mmod, "_fused_activation_supported", lambda _activation: True)
    monkeypatch.setattr(mmod, "_select_fused_kernels", lambda *_: Kernels)
    monkeypatch.setattr(mmod, "_group_guard_launch_ready", lambda _context: True)
    monkeypatch.setattr(mmod, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(mmod, "_fused_missing_logged", set())
    monkeypatch.setattr(mmod, "_fused_variant_locks", {})
    monkeypatch.setattr(mmod, "_fused_variant_locks_guard", threading.Lock())
    monkeypatch.setattr(mmod, "_group_guard_health", TritonKernelHealth())
    monkeypatch.setattr(mmod, "nvfp4_chunk_rows", lambda _n, _k, *, fused=False: chunk_rows)
    monkeypatch.setattr(mmod, "_pack_fused", pack)
    monkeypatch.setattr(mmod, "_scaled_mm", scaled_mm)
    monkeypatch.setattr(mmod.health, "matmul_health", MatmulHealth())
    return SimpleNamespace(
        x=x,
        modules=modules,
        group_guard_calls=group_guard_calls,
        pack_calls=pack_calls,
        matmul_calls=matmul_calls,
        packed_refs=packed_refs,
        output_refs=output_refs,
    )


@pytest.mark.parametrize("inference_mode", (False, True))
def test_group_projects_once_in_order_under_no_grad_or_inference(monkeypatch, inference_mode):
    probe = _mock_group_runtime(monkeypatch)
    shape = mmod.tuning.ProjectionShape(3, 128, 64, 3, True, False)
    monkeypatch.setattr(
        mmod.tuning,
        "_PROFILES",
        {"group": {mmod.tuning._GB10_STACK: {("group", (shape,) * 2, ()): ((16, 64, 64, 4, 2),) * 2}}},
    )
    mode = torch.inference_mode() if inference_mode else torch.no_grad()
    with mode:
        outputs = mmod.try_nvfp4_projections(probe.x, probe.modules)

    assert outputs is not None and len(outputs) == 2
    assert torch.equal(outputs[0], torch.ones_like(outputs[0]))
    assert torch.equal(outputs[1], torch.full_like(outputs[1], 2.0))
    assert len(probe.group_guard_calls) == 1
    assert len(probe.pack_calls) == 1 and probe.pack_calls[0][0] == 3
    assert probe.matmul_calls == [3, 3]


def test_unsafe_or_status_declines_before_pack_or_matmul(monkeypatch: pytest.MonkeyPatch):
    probe = _mock_group_runtime(monkeypatch, factor_statuses=(0, 4))
    with torch.no_grad():
        outputs = mmod.try_nvfp4_projections(probe.x, probe.modules)

    assert outputs is None
    assert len(probe.group_guard_calls) == 1
    assert probe.pack_calls == []
    assert probe.matmul_calls == []


def test_calibrated_group_does_not_enter_dynamic_reference_group(monkeypatch):
    probe = _mock_group_runtime(monkeypatch)
    monkeypatch.setattr(mmod.tuning, "_PROFILES", {})
    assert isinstance(mmod.try_nvfp4_projections(probe.x, probe.modules), tuple)
    probe.group_guard_calls.clear()
    for module in probe.modules:
        module.input_scale = torch.tensor(0.125)

    assert mmod.try_nvfp4_projections(probe.x, probe.modules, report_replay=True) is None
    shape = mmod.tuning.ProjectionShape(3, 128, 64, 3, True, True)
    monkeypatch.setattr(
        mmod.tuning,
        "_PROFILES",
        {"group": {mmod.tuning._GB10_STACK: {("group", (shape,) * 2, ()): ((16, 64, 64, 4, 2),) * 2}}},
    )
    with mmod.use_nvfp4_reference_strategy():
        assert mmod.try_nvfp4_projections(probe.x, probe.modules, report_replay=True) is None
    assert probe.group_guard_calls == []


@pytest.mark.parametrize("kind", ["mixed", "non-scalar", "wrong-dtype", "negative-view"])
def test_malformed_calibrated_group_declines_before_device_admission(monkeypatch, kind):
    probe = _mock_group_runtime(monkeypatch)
    probe.modules[0].input_scale = torch.tensor(0.125)
    probe.modules[1].input_scale = {
        "mixed": None,
        "non-scalar": torch.ones(2),
        "wrong-dtype": torch.tensor(0.125, dtype=torch.float64),
        "negative-view": torch._neg_view(torch.tensor(-0.125)),
    }[kind]
    monkeypatch.setattr(mmod, "_qualified_context", lambda *_: pytest.fail("device admission was consulted"))
    assert mmod.try_nvfp4_projections(probe.x, probe.modules, report_replay=True) is None


@pytest.mark.parametrize(("failure_at", "chunks"), [(2, [2]), (4, [2, 2]), (6, [2, 2, 1])])
@pytest.mark.parametrize("report_replay", [False, True])
def test_partial_group_failure_releases_provisional_results_for_replay(monkeypatch, failure_at, chunks, report_replay):
    probe = _mock_group_runtime(monkeypatch, chunk_rows=2, input_rows=5, health_none_at=failure_at)
    with torch.no_grad():
        outputs = mmod.try_nvfp4_projections(probe.x, probe.modules, report_replay=report_replay)

    assert outputs is (mmod.NVFP4_PROJECTION_REPLAY if report_replay else None)
    assert [rows for rows, _ in probe.pack_calls] == chunks
    assert len(probe.matmul_calls) == failure_at - 1
    assert all(reference() is None for reference in (*probe.packed_refs, *probe.output_refs))


def test_group_oom_propagates(monkeypatch: pytest.MonkeyPatch):
    probe = _mock_group_runtime(monkeypatch, oom_at=2)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError, match="injected OOM"):
        mmod.try_nvfp4_projections(probe.x, probe.modules, report_replay=True)


@pytest.mark.parametrize(
    "failure, reason",
    [
        (ModuleNotFoundError("No module named 'triton'", name="triton"), "triton"),
        (ImportError("DLL load failed while importing triton._C"), "triton"),
    ]
    + [(failure, "compiler") for failure in _TRITON_COMPILER_FAILURES],
)
def test_unavailable_triton_logs_once_and_declines_grouped_path(
    monkeypatch: pytest.MonkeyPatch, caplog, failure, reason
):
    caplog.set_level("INFO", logger=mmod.__name__)
    original_select = mmod._select_fused_kernels
    probe = _mock_group_runtime(monkeypatch)
    loader = mmod._load_fused_activation_kernels
    original_import = importlib.import_module

    def import_kernel(name):
        if name == mmod._FUSED_KERNELS_MODULE:
            raise failure
        return original_import(name)

    monkeypatch.setattr(mmod, "_select_fused_kernels", original_select)
    monkeypatch.setattr(mmod, "_fused_activation_qualified", lambda _x: True)
    monkeypatch.setattr(mmod.importlib, "import_module", import_kernel)
    loader.cache_clear()
    try:
        with torch.no_grad():
            assert mmod.try_nvfp4_projections(probe.x, probe.modules) is None
            assert mmod.try_nvfp4_projections(probe.x, probe.modules) is None
    finally:
        loader.cache_clear()

    records = [record for record in caplog.records if record.name == mmod.__name__]
    assert len(records) == 1
    assert reason in records[0].message.lower() and "eager" in records[0].message.lower()
    assert probe.group_guard_calls == [] and probe.pack_calls == [] and probe.matmul_calls == []


@pytest.mark.parametrize(
    "failure",
    (*_TRITON_COMPILER_FAILURES, CalledProcessError(1, ["gcc", "driver.c", "-shared", "-o", "cuda_utils.so"])),
)
def test_lazy_compiler_failure_retires_grouped_fused_path_once(monkeypatch: pytest.MonkeyPatch, caplog, failure):
    caplog.set_level("INFO", logger=mmod.__name__)
    probe = _mock_group_runtime(monkeypatch)
    calls = []

    class Kernels:
        @staticmethod
        def group_global_scale_and_check(*_args):
            calls.append(True)
            raise failure

    monkeypatch.setattr(mmod, "_select_fused_kernels", lambda *_args: Kernels)
    with torch.no_grad():
        assert mmod.try_nvfp4_projections(probe.x, probe.modules) is None
        assert mmod.try_nvfp4_projections(probe.x, probe.modules) is None

    assert calls == [True]
    assert mmod._fused_pack_health.is_retired(probe.x.device)
    records = [record for record in caplog.records if record.name == mmod.__name__]
    assert len(records) == 1 and "compiler" in records[0].message.lower() and "throughput" in records[0].message.lower()


def test_group_cache_failures_retire_even_when_ordinary_fallback_succeeds(monkeypatch: pytest.MonkeyPatch):
    probe = _mock_group_runtime(monkeypatch, cache_error=True)
    ordinary_health = mmod._fused_pack_health
    guard_key = (probe.x.device, len(probe.modules))

    for _ in range(4):
        ordinary_health.record_failure(probe.x.device, OSError(5, "Triton cache write failed"))
        with torch.no_grad():
            assert mmod.try_nvfp4_projections(probe.x, probe.modules) is None
        # The regular eager fallback succeeds and clears only ordinary packer cache failures.
        ordinary_health.record_success(probe.x.device)

    assert len(probe.group_guard_calls) == 3
    assert mmod._group_guard_health.is_retired(guard_key)


def test_group_guard_health_is_independent_between_arities(monkeypatch: pytest.MonkeyPatch):
    probe = _mock_group_runtime(monkeypatch, module_count=3, cache_error=True, cache_error_arity=2)
    two_key = (probe.x.device, 2)

    for _ in range(2):
        with torch.no_grad():
            assert mmod.try_nvfp4_projections(probe.x, probe.modules[:2]) is None
        mmod._fused_pack_health.record_success(probe.x.device)

    with torch.no_grad():
        assert mmod.try_nvfp4_projections(probe.x, probe.modules) is not None
    assert not mmod._group_guard_health.is_retired((probe.x.device, 3))

    with torch.no_grad():
        assert mmod.try_nvfp4_projections(probe.x, probe.modules[:2]) is None
        assert mmod.try_nvfp4_projections(probe.x, probe.modules[:2]) is None
    assert len([call for call in probe.group_guard_calls if len(call[2]) == 2]) == 3
    assert mmod._group_guard_health.is_retired(two_key)
    assert len([call for call in probe.group_guard_calls if len(call[2]) == 3]) == 1


def test_guard_mismatch_retires_before_waiter_can_launch_again(monkeypatch: pytest.MonkeyPatch):
    probe = _mock_group_runtime(monkeypatch, group_mismatch=True)
    input_ref = weakref.ref(probe.x)
    owner_inside_guard = threading.Event()
    release_owner = threading.Event()
    original_group_guard = mmod._select_fused_kernels(probe.x, None).group_global_scale_and_check

    def blocked_mismatch(minimum, maximum, factors):
        owner_inside_guard.set()
        assert release_owner.wait(timeout=5)
        return original_group_guard(minimum, maximum, factors)

    kernels = mmod._select_fused_kernels(probe.x, None)
    monkeypatch.setattr(kernels, "group_global_scale_and_check", blocked_mismatch)
    results: list[tuple[torch.Tensor, ...] | None] = []

    def invoke() -> None:
        with torch.no_grad():
            results.append(mmod.try_nvfp4_projections(probe.x, probe.modules))

    owner = threading.Thread(target=invoke)
    waiter = threading.Thread(target=invoke)
    owner.start()
    assert owner_inside_guard.wait(timeout=5)
    validation_event = next(iter(mmod._fused_variant_locks.values()))
    waiter_blocked = threading.Event()
    wait_for_validation = validation_event.wait

    def tracked_wait(timeout=None):
        waiter_blocked.set()
        return wait_for_validation(timeout)

    validation_event.wait = tracked_wait
    waiter.start()
    assert waiter_blocked.wait(timeout=5)
    release_owner.set()
    owner.join(timeout=5)
    waiter.join(timeout=5)

    assert not owner.is_alive() and not waiter.is_alive()
    assert results == [None, None]
    assert len(probe.group_guard_calls) == 1
    assert mmod._group_guard_health.is_retired((probe.x.device, 2))
    probe.x = None
    assert input_ref() is None


def test_grouped_result_is_declined_if_another_layout_retires_its_arity(monkeypatch: pytest.MonkeyPatch):
    probe = _mock_group_runtime(monkeypatch)
    with torch.no_grad():
        assert mmod.try_nvfp4_projections(probe.x, probe.modules) is not None

    kernels = mmod._select_fused_kernels(probe.x, None)
    original_group_guard = kernels.group_global_scale_and_check
    warm_guard_entered = threading.Event()
    release_warm_guard = threading.Event()
    guard_call = 0

    def interleaved_guard(minimum, maximum, factors):
        nonlocal guard_call
        guard_call += 1
        if guard_call == 1:
            warm_guard_entered.set()
            assert release_warm_guard.wait(timeout=5)
            return original_group_guard(minimum, maximum, factors)
        if guard_call == 2:
            _, status = original_group_guard(minimum, maximum, factors)
            return torch.tensor(0.25), status
        return original_group_guard(minimum, maximum, factors)

    monkeypatch.setattr(kernels, "group_global_scale_and_check", interleaved_guard)
    warm_result: list[tuple[torch.Tensor, ...] | None] = []

    def invoke_warm_layout() -> None:
        with torch.no_grad():
            warm_result.append(mmod.try_nvfp4_projections(probe.x, probe.modules))

    warm_call = threading.Thread(target=invoke_warm_layout)
    warm_call.start()
    assert warm_guard_entered.wait(timeout=5)
    other_layout = torch.arange(4 * 64, dtype=torch.float32).reshape(4, 64).to(torch.bfloat16)
    with torch.no_grad():
        assert mmod.try_nvfp4_projections(other_layout, probe.modules) is None
    release_warm_guard.set()
    warm_call.join(timeout=5)

    assert not warm_call.is_alive()
    assert warm_result == [None]
    assert len(probe.pack_calls) == 1
    assert mmod._group_guard_health.is_retired((probe.x.device, 2))
