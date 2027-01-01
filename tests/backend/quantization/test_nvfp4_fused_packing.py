"""Policy for the optional fused NVFP4 activation packer.

The kernel itself has CUDA-only byte tests. These CPU tests exercise opt-in routing, first-use checks,
health retirement, and fallback ownership with a fake kernel backed by the eager reference.
"""

import errno
import importlib
import platform
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from subprocess import CalledProcessError
from types import FunctionType, SimpleNamespace

import pytest
import torch

import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
from invokeai.backend.quantization import torch_builds
from invokeai.backend.quantization.nvfp4_matmul import _pack_activation
from invokeai.backend.util.triton_kernels import MAX_CACHE_FAILURES, TritonKernelHealth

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
    CalledProcessError(1, ["gcc", "driver.c", "-shared", "-o", "cuda_utils.so"]),
    CalledProcessError(2, ["cl.exe", "driver.c", "/LD", "/OUT:cuda_utils.pyd"]),
    *(
        FileNotFoundError(2, "No such file or directory", name)
        for name in ("cl.exe", "gcc", "g++", "cc", "c++", "clang", "clang++")
    ),
)


@pytest.fixture
def fused_candidate(monkeypatch):
    monkeypatch.setattr(nvfp4_matmul, "_NATIVE_DTYPES", (torch.float32, torch.bfloat16))
    monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", True)
    monkeypatch.setattr(nvfp4_matmul.caps, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul.caps, "check_launch", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul.health, "matmul_health", nvfp4_matmul.health.NVFP4MatmulHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks", {})
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks_guard", threading.Lock())
    monkeypatch.setattr(nvfp4_matmul, "_fused_missing_logged", set())
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_supported", lambda x: True)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda x: True)


@pytest.fixture
def packed_operands(fused_candidate, monkeypatch):
    """Capture the bytes that reach the multiply. A zero weight has an exact zero product."""
    weight = torch.zeros(128, 32, dtype=torch.uint8)
    scales = torch.full((128, 4), 56, dtype=torch.uint8)
    captured = threading.local()

    def multiply(packed, grid, g, weight, weight_scale, weight_scale_2, bias, dtype):
        captured.operands = packed, grid, g
        return torch.zeros(len(packed), len(weight), dtype=dtype)

    def run(x, input_scale=None):
        nvfp4_matmul.nvfp4_native_linear(
            x,
            weight,
            scales,
            torch.tensor(1.0),
            None,
            fallback=lambda _: pytest.fail("unexpected decode"),
            input_scale=input_scale,
        )
        operands = captured.operands
        del captured.operands
        return operands

    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", multiply)
    return run


def _reference_kernel(x: torch.Tensor, input_scale: torch.Tensor | None = None, **kwargs):
    return _pack_activation(x, input_scale)


def _fake_scale_and_check(
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    weight_scale_2: torch.Tensor,
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    if input_scale is None:
        from invokeai.backend.quantization.nvfp4 import _e4m3_values_on, _nvfp4_global_scale

        peak = torch.maximum(minimum.float().abs(), maximum.float().abs())
        global_scale = _nvfp4_global_scale(peak, _e4m3_values_on(minimum.device).flatten()[:127])
    else:
        global_scale = input_scale
    try:
        nvfp4_matmul._check_global_scale_pair(global_scale, weight_scale_2)
    except nvfp4_matmul._UnsafeScaleProduct:
        return global_scale, 4
    return global_scale, 0


def _fake_kernels(fused_activation):
    return SimpleNamespace(fused_activation=fused_activation, global_scale_and_check=_fake_scale_and_check)


def test_unverified_fused_packer_stays_closed_and_uses_eager_reference(packed_operands, monkeypatch):
    x = torch.randn(129, 64)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda x: False)

    def unexpected_load():
        raise AssertionError("the unqualified path must not import Triton")

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", unexpected_load)

    actual = packed_operands(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_fused_first_use_checks_complete_global_and_real_tail_rows_then_reuses_validation(packed_operands, monkeypatch):
    x = torch.randn(300, 64, dtype=torch.bfloat16)
    monkeypatch.setattr(nvfp4_matmul, "nvfp4_fused_reference_rows", lambda k: 32)
    eager_rows = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(rows, input_scale=None, **kwargs):
        eager_rows.append(rows.shape[0])
        return real_eager(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: _fake_kernels(_reference_kernel),
    )

    first = packed_operands(x, None)
    checked_rows = eager_rows.copy()
    second = packed_operands(x, None)

    expected = real_eager(x, None)
    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    assert max(checked_rows) <= 32 and sum(checked_rows) == 257
    assert eager_rows == checked_rows  # warm calls do not revalidate


def test_a_corrupt_last_real_row_retires_only_fused_packing_and_releases_it_before_eager_retry(
    packed_operands, monkeypatch
):
    x = torch.randn(129, 64)
    allocations = []
    released_before_retry = []

    def corrupt_tail(rows, input_scale=None, **kwargs):
        packed, grid, g = _reference_kernel(rows, input_scale)
        packed = packed.clone()
        packed[rows.shape[0] - 1, 0] ^= 1
        allocations.append(weakref.ref(packed))
        return packed, grid, g

    real_eager = nvfp4_matmul._pack_activation

    def eager_after_cleanup(rows, input_scale=None, **kwargs):
        if rows.data_ptr() == x.data_ptr():
            released_before_retry.append(allocations[0]() is None)
        return real_eager(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", eager_after_cleanup)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(corrupt_tail))
    expected = real_eager(x, None)

    actual = packed_operands(x, None)
    next_call = packed_operands(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(next_call, expected, strict=True))
    assert released_before_retry == [True, True]
    assert allocations and allocations[0]() is None
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_a_triton_cache_write_error_uses_eager_and_retries_on_a_later_call(packed_operands, monkeypatch):
    x = torch.randn(32, 64)
    calls = 0

    def flaky(rows, input_scale=None, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError("Triton cache write failed: [WinError 5] Access is denied")
        return _reference_kernel(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(flaky))
    expected = _pack_activation(x, None)

    first = packed_operands(x, None)
    second = packed_operands(x, None)

    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    assert calls == 2
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_missing_triton_uses_eager_and_retires_fused_packer(packed_operands, monkeypatch):
    x = torch.randn(32, 64)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: "it needs Triton")

    actual = packed_operands(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize(
    "failure, reason",
    [
        (ModuleNotFoundError("No module named 'triton'", name="triton"), "triton"),
        (ImportError("DLL load failed while importing triton._C"), "triton"),
    ]
    + [(failure, "compiler") for failure in _TRITON_COMPILER_FAILURES],
)
def test_unavailable_triton_uses_eager_and_logs_once(packed_operands, monkeypatch, caplog, failure, reason):
    x = torch.randn(32, 64)
    caplog.set_level("INFO", logger=nvfp4_matmul.__name__)
    original_import = importlib.import_module
    loader = nvfp4_matmul._load_fused_activation_kernels

    def import_kernel(name):
        if name == nvfp4_matmul._FUSED_KERNELS_MODULE:
            raise failure
        return original_import(name)

    monkeypatch.setattr(nvfp4_matmul.importlib, "import_module", import_kernel)
    loader.cache_clear()
    try:
        first = packed_operands(x, None)
        second = packed_operands(x, None)
    finally:
        loader.cache_clear()

    expected = _pack_activation(x, None)
    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    records = [record for record in caplog.records if record.name == nvfp4_matmul.__name__]
    assert len(records) == 1
    assert reason in records[0].message.lower() and "eager" in records[0].message.lower()
    assert "throughput" in records[0].message.lower()
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_unmatched_triton_version_logs_once_and_uses_eager(packed_operands, monkeypatch, caplog):
    x = torch.randn(32, 64)
    caplog.set_level("INFO", logger=nvfp4_matmul.__name__)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda _: "it needs Triton 3.8.0")
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: pytest.fail("unmatched Triton must not import fused kernels"),
    )

    first = packed_operands(x, None)
    second = packed_operands(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    records = [record for record in caplog.records if record.name == nvfp4_matmul.__name__]
    assert len(records) == 1 and "throughput" in records[0].message.lower()
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize(
    "failure",
    _TRITON_COMPILER_FAILURES,
)
def test_lazy_compiler_failure_retires_only_fused_packing_and_retries_eager_once(
    packed_operands, monkeypatch, caplog, failure
):
    x = torch.randn(32, 64)
    caplog.set_level("INFO", logger=nvfp4_matmul.__name__)
    calls = 0

    def compile_on_launch(rows, input_scale=None, **kwargs):
        nonlocal calls
        calls += 1
        raise failure

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(compile_on_launch))
    expected = _pack_activation(x, None)
    first = packed_operands(x, None)
    second = packed_operands(x, None)

    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    assert calls == 1
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)
    assert not nvfp4_matmul.health.matmul_health.is_retired(x.device)
    records = [record for record in caplog.records if record.name == nvfp4_matmul.__name__]
    assert len(records) == 1 and "compiler" in records[0].message.lower() and "throughput" in records[0].message.lower()


@pytest.mark.parametrize(
    "variable, executable",
    [("CC", "gcc-13"), ("CXX", "aarch64-linux-gnu-g++"), ("CC", r"C:\Build Tools\compiler-wrapper.exe")],
)
def test_a_missing_configured_triton_compiler_uses_eager_packing(packed_operands, monkeypatch, variable, executable):
    monkeypatch.setenv(variable, executable)
    x = torch.randn(32, 64)

    def compile_on_launch(*args, **kwargs):
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", executable)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(compile_on_launch))
    actual = packed_operands(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize(
    "executable, error_number, winerror",
    [
        pytest.param(r"C:\Build Tools\missing.exe", errno.ENOENT, 2, id="missing"),
        pytest.param(r"C:\Build Tools", errno.EACCES, 5, id="directory"),
        pytest.param(r"C:\Build Tools\invalid.exe", errno.EINVAL, 216, id="invalid-program"),
        pytest.param("", errno.EINVAL, 87, id="empty"),
        pytest.param(r"C:\Build Tools\compiler.exe", errno.ENOMEM, 8, id="out-of-memory"),
    ],
)
@pytest.mark.parametrize("source", ["configured-compiler", "unrelated-process", "outside-triton"])
def test_filename_less_windows_launch_failure_only_retires_the_configured_compiler(
    packed_operands, monkeypatch, source, executable, error_number, winerror
):
    x = torch.randn(32, 64)
    monkeypatch.setenv("CC", executable)
    command = [executable, "driver.c", "-shared"] if source != "unrelated-process" else ["ldconfig", "-p"]
    failure = OSError(error_number, "CreateProcess failed")
    failure.winerror = winerror

    def _build(cc_cmd, error):
        raise error

    build = _build
    if source != "outside-triton":
        build = FunctionType(_build.__code__, {"__name__": "triton.runtime.build"})
    calls = []

    def launch(*_args, **_kwargs):
        calls.append(command)
        build(command, failure)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(launch))
    if source != "configured-compiler" or error_number == errno.ENOMEM:
        with pytest.raises(type(failure)) as caught:
            packed_operands(x, None)
        assert caught.value is failure
        assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)
        return

    expected = _pack_activation(x, None)
    for _ in range(2):
        actual = packed_operands(x, None)
        assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert calls == [command]
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)
    assert not nvfp4_matmul.health.matmul_health.is_retired(x.device)


@pytest.mark.parametrize("from_triton", [True, False], ids=["triton-build", "unrelated-load"])
def test_cuda_utils_load_failure_only_retires_the_triton_build(packed_operands, monkeypatch, tmp_path, from_triton):
    x = torch.randn(32, 64)
    binary = tmp_path / ("cuda_utils" + importlib.machinery.EXTENSION_SUFFIXES[-1])
    binary.write_bytes(b"invalid shared library")
    path = str(binary)

    def _load_module_from_path(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        return importlib.util.module_from_spec(spec)

    load = _load_module_from_path
    if from_triton:
        load = FunctionType(load.__code__, {"__name__": "triton.runtime.build", "importlib": importlib})
    calls = []

    def launch(*_args, **_kwargs):
        calls.append(path)
        load("cuda_utils", path)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(launch))
    if not from_triton:
        with pytest.raises(ImportError) as caught:
            packed_operands(x, None)
        assert (caught.value.name, caught.value.path) == ("cuda_utils", path)
        assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)
        return

    expected = _pack_activation(x, None)
    for _ in range(2):
        actual = packed_operands(x, None)
        assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert calls == [path]
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)
    assert not nvfp4_matmul.health.matmul_health.is_retired(x.device)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("unrelated runtime failure"),
        OSError("unrelated storage failure"),
        OSError("Triton cache load failed"),
        FileNotFoundError(2, "No such file or directory", "ld.gold"),
        FileNotFoundError(2, "No such file or directory", "model.safetensors"),
        CalledProcessError(1, ["/sbin/ldconfig", "-p"]),
    ],
)
def test_unrelated_optional_kernel_import_failures_propagate(monkeypatch, error):
    loader = nvfp4_matmul._load_fused_activation_kernels
    original_import = importlib.import_module

    def fail_import(name):
        if name == nvfp4_matmul._FUSED_KERNELS_MODULE:
            raise error
        return original_import(name)

    monkeypatch.setattr(nvfp4_matmul.importlib, "import_module", fail_import)
    loader.cache_clear()
    try:
        with pytest.raises(type(error)):
            loader()
    finally:
        loader.cache_clear()


def test_a_known_recoverable_triton_launch_error_retires_only_fused_packing(packed_operands, monkeypatch):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None, **kwargs):
        raise RuntimeError("Triton Error [CUDA]: invalid argument")

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(failed))

    actual = packed_operands(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize("kind", ["negative-activation", "negative-scale"])
def test_negative_views_never_reach_fused_packer_even_after_a_variant_was_warmed(packed_operands, monkeypatch, kind):
    neg_view = getattr(torch, "_neg_view", None)
    if neg_view is None:
        pytest.skip("this torch build does not expose negative views")
    x = torch.randn(32, 64)
    kernel_calls = []

    def pack(rows, input_scale=None, **kwargs):
        kernel_calls.append((rows, input_scale))
        return _reference_kernel(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(pack))
    packed_operands(x, None)
    packed_operands(x, None)
    warmed_calls = len(kernel_calls)

    if kind == "negative-activation":
        activation = neg_view(x)
        scale = None
    else:
        activation = x
        scale = neg_view(torch.tensor(-0.5))

    if kind == "negative-activation":
        assert not nvfp4_matmul.can_use_nvfp4_matmul(activation, 64)
        return
    actual = packed_operands(activation, scale)
    expected = _pack_activation(activation, scale)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert len(kernel_calls) == warmed_calls


def test_adjacent_calibrated_fp32_views_get_separate_first_use_validation(packed_operands, monkeypatch):
    x = torch.randn(32, 64)
    storage = torch.tensor([0.5, 0.5, 0.5, 0.5])
    first_scale = storage[0].detach()
    adjacent_scale = storage[1].detach()
    scales_before = storage.clone()
    assert first_scale._base is None and adjacent_scale._base is None
    assert first_scale.data_ptr() % 16 != adjacent_scale.data_ptr() % 16
    eager_rows = []
    kernel_scales = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(rows, input_scale=None, **kwargs):
        eager_rows.append(rows.shape[0])
        return real_eager(rows, input_scale)

    def pack(rows, input_scale=None, **kwargs):
        kernel_scales.append(input_scale.data_ptr() % 16)
        return _reference_kernel(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(pack))

    first = packed_operands(x, first_scale)
    second = packed_operands(x, adjacent_scale)
    warm = packed_operands(x, adjacent_scale)

    assert all(torch.equal(a, e) for a, e in zip(first, real_eager(x, first_scale), strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, real_eager(x, adjacent_scale), strict=True))
    assert all(torch.equal(a, e) for a, e in zip(warm, real_eager(x, adjacent_scale), strict=True))
    assert kernel_scales == [
        first_scale.data_ptr() % 16,
        adjacent_scale.data_ptr() % 16,
        adjacent_scale.data_ptr() % 16,
    ]
    assert torch.equal(storage, scales_before)
    assert eager_rows == [32, 32]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        ValueError("activation metadata is corrupt"),
        OSError("unrelated storage failure"),
        CalledProcessError(1, ["/sbin/ldconfig", "-p"]),
        CalledProcessError(1, ["gcc", "--version"]),
        CalledProcessError(-9, ["gcc", "driver.c", "-shared", "-o", "cuda_utils.so"]),
        CalledProcessError(0xC0000017, ["cl.exe", "driver.c", "/LD", "/OUT:cuda_utils.pyd"]),
    ],
    ids=[
        "fatal-cuda",
        "corrupt-input",
        "unknown-os-error",
        "ldconfig",
        "unrelated-gcc",
        "killed-compiler",
        "compiler-out-of-memory-ntstatus",
    ],
)
def test_unknown_and_fatal_errors_propagate_without_retiring(packed_operands, monkeypatch, error):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None, **kwargs):
        raise error

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(failed))

    with pytest.raises(type(error)):
        packed_operands(x, None)

    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENOMEM, "out of memory", "/tmp/.triton/cache/kernel"),
        OSError("Triton cache write failed: out of memory"),
        OSError(getattr(errno, "ECANCELED", errno.EINTR), "operation canceled", "/tmp/.triton/cache/kernel"),
    ],
    ids=["cache-path-enomem", "cache-oom-message", "cache-path-canceled"],
)
def test_cache_path_resource_errors_propagate_without_eager_retry_or_retirement(packed_operands, monkeypatch, error):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None, **kwargs):
        raise error

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(failed))
    eager_calls = []
    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", lambda *args, **kwargs: eager_calls.append(True))

    with pytest.raises(OSError):
        packed_operands(x, None)

    assert eager_calls == []
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_oom_propagates_without_eager_retry_or_pack_retirement(packed_operands, monkeypatch):
    x = torch.randn(32, 64)

    def oom(rows, input_scale=None, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(oom))
    eager_calls = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(*args, **kwargs):
        eager_calls.append(True)
        return real_eager(*args, **kwargs)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)

    with pytest.raises(torch.OutOfMemoryError):
        packed_operands(x, None)

    assert eager_calls == []
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_concurrent_first_calls_validate_one_variant_once_even_during_eviction(packed_operands, monkeypatch):
    monkeypatch.setattr(nvfp4_matmul, "_MAX_FUSED_VARIANTS", 2)
    x = torch.randn(32, 64)
    entered = threading.Event()
    release = threading.Event()
    eager_rows = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(rows, input_scale=None, **kwargs):
        eager_rows.append(rows.shape[0])
        return real_eager(rows, input_scale)

    def blocking_pack(rows, input_scale=None, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(timeout=5)
        return real_eager(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: _fake_kernels(blocking_pack),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(packed_operands, x, None)
        assert entered.wait(timeout=5)
        # The oldest slot is still checking x. Only the completed one-row variant may be evicted.
        packed_operands(x[:1])
        packed_operands(x[:2])
        second = pool.submit(packed_operands, x, None)
        release.set()
        actual = [first.result(timeout=5), second.result(timeout=5)]

    expected = real_eager(x, None)
    assert all(all(torch.equal(a, e) for a, e in zip(result, expected, strict=True)) for result in actual)
    assert eager_rows == [1, 2, 32]  # one validation of x, even under pressure


def test_a_subnormal_scale_product_retries_the_same_layer_on_its_next_input(fused_candidate, monkeypatch):
    monkeypatch.setattr(nvfp4_matmul, "_logged_recoverable_failures", set())
    weight = torch.zeros((128, 32), dtype=torch.uint8)
    weight_scale = torch.ones((128, 4), dtype=torch.uint8)
    weight_scale_2 = torch.tensor(2.0**-64)
    bias = None
    tiny = torch.zeros((16, 64))
    tiny[0, 0] = 2688.0 * 2.0**-64
    normal = torch.ones_like(tiny)
    pack_calls = 0
    fallbacks = []

    def pack(x, input_scale=None, **kwargs):
        nonlocal pack_calls
        pack_calls += 1
        return _reference_kernel(x, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(pack))

    class _ScalingType:
        BlockWise1x16 = object()
        TensorWise = object()

    class _SwizzleType:
        SWIZZLE_32_4_4 = object()
        NO_SWIZZLE = object()

    if not hasattr(torch, "float4_e2m1fn_x2"):
        monkeypatch.setattr(torch, "float4_e2m1fn_x2", torch.uint8, raising=False)
    if not hasattr(torch, "float8_e4m3fn"):
        monkeypatch.setattr(torch, "float8_e4m3fn", torch.uint8, raising=False)
    if not hasattr(torch.nn.functional, "ScalingType"):
        monkeypatch.setattr(torch.nn.functional, "ScalingType", _ScalingType, raising=False)
    if not hasattr(torch.nn.functional, "SwizzleType"):
        monkeypatch.setattr(torch.nn.functional, "SwizzleType", _SwizzleType, raising=False)
    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_mm",
        lambda a, b, *args, output_dtype, **kwargs: torch.zeros(
            (a.shape[0], b.shape[1]), dtype=output_dtype, device=a.device
        ),
        raising=False,
    )

    def fallback(x):
        fallbacks.append(x)
        return torch.full((x.shape[0], weight.shape[0]), 3.0)

    first = nvfp4_matmul.nvfp4_native_linear(tiny, weight, weight_scale, weight_scale_2, bias, fallback=fallback)
    second = nvfp4_matmul.nvfp4_native_linear(normal, weight, weight_scale, weight_scale_2, bias, fallback=fallback)

    assert fallbacks == [tiny]
    assert torch.equal(first, torch.full_like(first, 3.0))
    assert not second.any()
    assert pack_calls == 1  # refused the unsafe pair before packing
    assert not nvfp4_matmul._fused_pack_health.is_retired(tiny.device)


@pytest.mark.parametrize(
    (
        "system",
        "machine",
        "torch_build",
        "cuda_version",
        "driver",
        "triton_version",
        "triton_windows_version",
        "device_name",
        "capability",
        "expected",
    ),
    [
        ("Linux", "aarch64", "2.14.1+cu130", "13.0", "580.178.04", "3.8.0", None, "NVIDIA GB10", (12, 0), True),
        (
            "Linux",
            "x86_64",
            "2.14.1+cu130",
            "13.0",
            "620.70.06",
            "3.8.0",
            None,
            "NVIDIA GeForce RTX 5080",
            (12, 1),
            True,
        ),
        (
            "Linux",
            "x86_64",
            "2.14.1+cu130",
            "13.0",
            "620.100.01",
            "3.8.0",
            None,
            "NVIDIA GeForce RTX 5090",
            (12, 1),
            True,
        ),
        (
            "Linux",
            "x86_64",
            "2.14.1+cu130",
            "13.0",
            "621.47",  # NVML can report Linux drivers without a trailing zero patch component.
            "3.8.0",
            None,
            "NVIDIA GeForce RTX 5090",
            (12, 1),
            True,
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X",
            (12, 1),
            True,
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.48",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X",
            (12, 1),
            True,
        ),
        (
            "Windows",
            "aarch64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.0",
            "3.8.0.post29",
            "unrecognized model",
            (12, 0),
            True,
        ),
        (
            "Windows",
            "AMD64",
            "2.14.1+cu130",
            "13.0",
            "621.47",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA GeForce RTX 5090",
            (12, 0),
            True,
        ),
        (
            "Windows",
            "x86_64",
            "2.14.1+cu130",
            "13.0",
            "621.47",
            "3.8.0",
            "3.8.0.post29",
            "unrecognized model",
            (12, 1),
            True,
        ),
        (
            "Linux",
            "aarch64",
            "2.14.1+cu130",
            "13.0",
            "580.178.04",
            "3.8.1",
            None,
            "NVIDIA GB10",
            (12, 1),
            "it needs Triton 3.8.0 for fused NVFP4 activation packing",
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.1",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X",
            (12, 1),
            "it needs Triton 3.8.0 for fused NVFP4 activation packing",
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.0",
            "3.8.0",
            "NVIDIA RTX Spark N1X",
            (12, 1),
            "it needs triton-windows 3.8.0.post29 for fused NVFP4 activation packing",
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.0",
            "missing",
            "NVIDIA RTX Spark N1X",
            (12, 1),
            "it needs triton-windows 3.8.0.post29 for fused NVFP4 activation packing",
        ),
        (
            "Windows",
            "AMD64",
            "2.14.1+cu130",
            "13.0",
            "621.48",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA GeForce RTX 5090",
            (12, 0),
            True,
        ),
        (
            "Linux",
            "aarch64",
            "2.14.1+cu130",
            "13.0",
            "580.178.03",
            "3.8.0",
            None,
            "NVIDIA GB10",
            (12, 1),
            False,
        ),
        (
            "Linux",
            "x86_64",
            "2.14.1+cu130",
            "13.0",
            "620.70.05",
            "3.8.0",
            None,
            "NVIDIA GeForce RTX 5090",
            (12, 1),
            False,
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.46",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X",
            (12, 1),
            False,
        ),
        (
            "Windows",
            "AMD64",
            "2.14.1+cu130",
            "13.0",
            "620.70.06",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA GeForce RTX 5090",
            (12, 0),
            False,
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X",
            (10, 0),
            False,
        ),
        (
            "Windows",
            "ARM64",
            "2.14.0+cu134",
            "13.4",
            "621.47",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X",
            (11, 0),
            False,
        ),
        ("Linux", "aarch64", "2.14.0+cu130", "13.0", "580.178.04", "3.8.0", None, "NVIDIA GB10", (12, 1), False),
        ("Linux", "aarch64", "2.14.1+cu130", "13.0", "580.178.04", "3.8.0", None, "NVIDIA GB10X", (12, 1), True),
        ("Linux", "aarch64", "2.14.1+cu130", "13.0", "580.178.04", "3.8.0", None, "NVIDIA GB10", (13, 0), False),
    ],
)
def test_cached_profile_gate_admits_supported_platform_drivers(
    monkeypatch,
    system,
    machine,
    torch_build,
    cuda_version,
    driver,
    triton_version,
    triton_windows_version,
    device_name,
    capability,
    expected,
):
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(platform, "release", lambda: "6.8.0-52-generic")
    monkeypatch.setattr(torch_builds, "_has_wsl_gpu_bridge", lambda: False)
    monkeypatch.setattr(torch, "__version__", torch_build)
    monkeypatch.setattr(torch.version, "cuda", cuda_version)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(nvfp4_matmul.caps.nvml, "driver_version", lambda: driver)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name=device_name, uuid="GPU-test", major=capability[0], minor=capability[1]),
    )
    monkeypatch.setattr(
        nvfp4_matmul.importlib,
        "import_module",
        lambda name: SimpleNamespace(__version__=triton_version),
    )

    def distribution_version(name):
        assert name == "triton-windows"
        if triton_windows_version == "missing":
            raise nvfp4_matmul.metadata.PackageNotFoundError(name)
        return triton_windows_version

    monkeypatch.setattr(nvfp4_matmul.metadata, "version", distribution_version)
    nvfp4_matmul._fused_device_qualified.cache_clear()
    nvfp4_matmul.caps._device_identity.cache_clear()
    try:
        assert nvfp4_matmul._fused_device_qualified(0) == expected
        assert nvfp4_matmul._fused_device_qualified(0) == expected
    finally:
        nvfp4_matmul._fused_device_qualified.cache_clear()
        nvfp4_matmul.caps._device_identity.cache_clear()


def test_validation_rejects_a_global_scale_based_on_only_the_trailing_rows(packed_operands, monkeypatch):
    x = torch.ones(300, 64)
    x[20, -1] = 1000

    def wrong_global(rows, input_scale=None, **kwargs):
        local_g = _reference_kernel(rows[-256:], None)[2]
        return _reference_kernel(rows, local_g)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(wrong_global))

    packed_operands(x, None)

    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_successful_early_chunks_cannot_reset_a_late_cache_failure_streak(packed_operands, monkeypatch, caplog):
    x = torch.ones(5, 64)
    failures = 0

    def partial(rows, g, **kwargs):
        nonlocal failures
        if len(rows) == 1:
            failures += 1
            raise PermissionError("Triton cache write failed")
        return _reference_kernel(rows, g)

    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k, *, fused=False: 4)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(partial))
    for _ in range(MAX_CACHE_FAILURES + 1):
        packed_operands(x)
    assert failures == MAX_CACHE_FAILURES
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)
    assert not nvfp4_matmul.health.matmul_health.is_retired(x.device)
    assert sum("fused packing is disabled" in record.message for record in caplog.records) == 1


def test_new_fused_tail_can_replace_a_cold_variant_without_relaunching_the_full_chunk(packed_operands, monkeypatch):
    # A two-entry cache holds the full chunk plus one tail. Exercise the same pressure as 128 real shapes.
    monkeypatch.setattr(nvfp4_matmul, "_MAX_FUSED_VARIANTS", 2)
    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k, *, fused=False: 8)
    checks = []
    launches = []
    transfers = []
    multiply = nvfp4_matmul._scaled_mm
    check = nvfp4_matmul._validate_fused_activation
    transfer = nvfp4_matmul.cast_to_device

    def count_launch(*args):
        launches.append(len(args[0]))
        return multiply(*args)

    def count_checks(x, *args):
        checks.append(len(x))
        return check(x, *args)

    def count_weights(t, device):
        if t.shape == (128, 32):
            transfers.append(t.shape)
        return transfer(t, device)

    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", count_launch)
    monkeypatch.setattr(nvfp4_matmul, "_validate_fused_activation", count_checks)
    monkeypatch.setattr(nvfp4_matmul, "cast_to_device", count_weights)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: _fake_kernels(_reference_kernel))
    for rows in (9, 11, 11, 9):
        packed_operands(torch.ones(rows, 64))
    assert len(transfers) == 4 and len(launches) == 8
    assert checks == [8, 1, 3, 1]
