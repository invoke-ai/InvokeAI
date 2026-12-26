"""Policy for the optional fused NVFP4 activation packer.

The kernel itself has CUDA-only byte tests. These CPU tests exercise opt-in routing, first-use checks,
health retirement, and fallback ownership with a fake kernel backed by the eager reference.
"""

import errno
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
from invokeai.backend.quantization.nvfp4_matmul import _pack_activation
from invokeai.backend.util.triton_kernels import MAX_CACHE_FAILURES, TritonKernelHealth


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
        lambda: SimpleNamespace(fused_activation=_reference_kernel),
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
    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=corrupt_tail)
    )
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

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=flaky))
    expected = _pack_activation(x, None)

    first = packed_operands(x, None)
    second = packed_operands(x, None)

    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    assert calls == 2
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_missing_triton_uses_eager_without_retiring_device(packed_operands, monkeypatch):
    x = torch.randn(32, 64)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: "it needs Triton")

    actual = packed_operands(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_a_known_recoverable_triton_launch_error_retires_only_fused_packing(packed_operands, monkeypatch):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None, **kwargs):
        raise RuntimeError("Triton Error [CUDA]: invalid argument")

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=failed)
    )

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

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=pack))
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
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=pack))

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
    assert eager_rows == [32, 32]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        ValueError("activation metadata is corrupt"),
        OSError("unrelated storage failure"),
    ],
    ids=["fatal-cuda", "corrupt-input", "unknown-os-error"],
)
def test_unknown_and_fatal_errors_propagate_without_retiring(packed_operands, monkeypatch, error):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None, **kwargs):
        raise error

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=failed)
    )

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

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=failed)
    )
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

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=oom))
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
        lambda: SimpleNamespace(fused_activation=blocking_pack),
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

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=pack))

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
        "torch_build",
        "triton_version",
        "triton_windows_version",
        "device_name",
        "capability",
        "expected",
    ),
    [
        ("Linux", "2.14.1+cu130", "3.8.0", None, "NVIDIA GB10", (12, 1), True),
        ("Windows", "2.14.1+cu130", "3.8.0", None, "NVIDIA GB10", (12, 1), False),
        (
            "Windows",
            "2.14.0+cu134",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
            (12, 1),
            True,
        ),
        (
            "Windows",
            "2.14.0+cu134",
            "3.8.1",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
            (12, 1),
            False,
        ),
        (
            "Windows",
            "2.14.0+cu134",
            "3.8.0",
            "3.8.0",
            "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
            (12, 1),
            False,
        ),
        (
            "Windows",
            "2.14.0+cu134",
            "3.8.0",
            "missing",
            "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
            (12, 1),
            False,
        ),
        (
            "Windows",
            "2.14.0+cu134",
            "3.8.0",
            "3.8.0.post29",
            "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
            (12, 0),
            False,
        ),
        ("Linux", "2.14.0+cu130", "3.8.0", None, "NVIDIA GB10", (12, 1), False),
        ("Linux", "2.14.1+cu130", "3.8.1", None, "NVIDIA GB10", (12, 1), False),
        ("Linux", "2.14.1+cu130", "3.8.0", None, "NVIDIA GB10X", (12, 1), False),
        ("Linux", "2.14.1+cu130", "3.8.0", None, "NVIDIA GB10", (12, 0), False),
    ],
)
def test_the_cached_profile_gate_admits_only_the_measured_combination(
    monkeypatch, system, torch_build, triton_version, triton_windows_version, device_name, capability, expected
):
    monkeypatch.setattr(nvfp4_matmul.platform, "system", lambda: system)
    monkeypatch.setattr(nvfp4_matmul.platform, "machine", lambda: "ARM64" if system == "Windows" else "aarch64")
    monkeypatch.setattr(torch, "__version__", torch_build)
    monkeypatch.setattr(torch.version, "cuda", "13.4" if "cu134" in torch_build else "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name=device_name, major=capability[0], minor=capability[1]),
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
    try:
        assert nvfp4_matmul._fused_device_qualified(0) is expected
        assert nvfp4_matmul._fused_device_qualified(0) is expected
    finally:
        nvfp4_matmul._fused_device_qualified.cache_clear()


def test_validation_rejects_a_global_scale_based_on_only_the_trailing_rows(packed_operands, monkeypatch):
    x = torch.ones(300, 64)
    x[20, -1] = 1000

    def wrong_global(rows, input_scale=None, **kwargs):
        local_g = _reference_kernel(rows[-256:], None)[2]
        return _reference_kernel(rows, local_g)

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=wrong_global)
    )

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
    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=partial)
    )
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
    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=_reference_kernel)
    )
    for rows in (9, 11, 11, 9):
        packed_operands(torch.ones(rows, 64))
    assert len(transfers) == 4 and len(launches) == 8
    assert checks == [8, 1, 3, 1]
