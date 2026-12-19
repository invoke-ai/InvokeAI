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
from invokeai.backend.util.triton_kernels import TritonKernelHealth


@pytest.fixture
def fused_candidate(monkeypatch):
    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks", {})
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks_guard", threading.Lock())
    monkeypatch.setattr(nvfp4_matmul, "_fused_missing_logged", set())
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_supported", lambda x: True)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda x: True)


def _reference_kernel(x: torch.Tensor, input_scale: torch.Tensor | None = None):
    return _pack_activation(x, input_scale)


def test_unverified_fused_packer_stays_closed_and_uses_eager_reference(monkeypatch):
    x = torch.randn(129, 64)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda x: False)

    def unexpected_load():
        raise AssertionError("the unqualified path must not import Triton")

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", unexpected_load)

    actual = nvfp4_matmul._pack_activation_optional_fused(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_fused_first_use_checks_complete_global_and_real_tail_rows_then_reuses_validation(fused_candidate, monkeypatch):
    x = torch.randn(300, 64, dtype=torch.bfloat16)
    eager_rows = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(rows, input_scale=None):
        eager_rows.append(rows.shape[0])
        return real_eager(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: SimpleNamespace(fused_activation=_reference_kernel),
    )

    first = nvfp4_matmul._pack_activation_optional_fused(x, None)
    checked_rows = eager_rows.copy()
    second = nvfp4_matmul._pack_activation_optional_fused(x, None)

    expected = real_eager(x, None)
    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    assert checked_rows and checked_rows[-1] <= 261 and checked_rows[-1] != x.shape[0]
    assert eager_rows == checked_rows  # warm calls do not revalidate


def test_a_corrupt_last_real_row_retires_only_fused_packing_and_releases_it_before_eager_retry(
    fused_candidate, monkeypatch
):
    x = torch.randn(129, 64)
    allocations = []
    released_before_retry = []

    def corrupt_tail(rows, input_scale=None):
        packed, grid, g = _reference_kernel(rows, input_scale)
        packed = packed.clone()
        packed[rows.shape[0] - 1, 0] ^= 1
        allocations.append(weakref.ref(packed))
        return packed, grid, g

    real_eager = nvfp4_matmul._pack_activation

    def eager_after_cleanup(rows, input_scale=None):
        if rows is x:
            released_before_retry.append(allocations[0]() is None)
        return real_eager(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", eager_after_cleanup)
    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=corrupt_tail)
    )
    expected = real_eager(x, None)

    actual = nvfp4_matmul._pack_activation_optional_fused(x, None)
    next_call = nvfp4_matmul._pack_activation_optional_fused(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(next_call, expected, strict=True))
    assert released_before_retry == [True, True]
    assert allocations and allocations[0]() is None
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_a_triton_cache_write_error_uses_eager_and_retries_on_a_later_call(fused_candidate, monkeypatch):
    x = torch.randn(32, 64)
    calls = 0

    def flaky(rows, input_scale=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError("Triton cache write failed: [WinError 5] Access is denied")
        return _reference_kernel(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=flaky))
    expected = _pack_activation(x, None)

    first = nvfp4_matmul._pack_activation_optional_fused(x, None)
    second = nvfp4_matmul._pack_activation_optional_fused(x, None)

    assert all(torch.equal(a, e) for a, e in zip(first, expected, strict=True))
    assert all(torch.equal(a, e) for a, e in zip(second, expected, strict=True))
    assert calls == 2
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_missing_triton_uses_eager_without_retiring_device(fused_candidate, monkeypatch):
    x = torch.randn(32, 64)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: "it needs Triton")

    actual = nvfp4_matmul._pack_activation_optional_fused(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_a_known_recoverable_triton_launch_error_retires_only_fused_packing(fused_candidate, monkeypatch):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None):
        raise RuntimeError("Triton Error [CUDA]: invalid argument")

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=failed)
    )

    actual = nvfp4_matmul._pack_activation_optional_fused(x, None)
    expected = _pack_activation(x, None)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize("kind", ["negative-activation", "negative-scale"])
def test_negative_views_use_eager_even_after_a_variant_was_warmed(fused_candidate, monkeypatch, kind):
    neg_view = getattr(torch, "_neg_view", None)
    if neg_view is None:
        pytest.skip("this torch build does not expose negative views")
    x = torch.randn(32, 64)
    kernel_calls = []

    def pack(rows, input_scale=None):
        kernel_calls.append((rows, input_scale))
        return _reference_kernel(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=pack))
    nvfp4_matmul._pack_activation_optional_fused(x, None)
    nvfp4_matmul._pack_activation_optional_fused(x, None)
    warmed_calls = len(kernel_calls)

    if kind == "negative-activation":
        activation = neg_view(x)
        scale = None
    else:
        activation = x
        scale = neg_view(torch.tensor(-0.5))

    actual = nvfp4_matmul._pack_activation_optional_fused(activation, scale)
    expected = _pack_activation(activation, scale)

    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
    assert len(kernel_calls) == warmed_calls


def test_adjacent_calibrated_fp32_views_get_separate_first_use_validation(fused_candidate, monkeypatch):
    x = torch.randn(32, 64)
    storage = torch.tensor([0.5, 0.5, 0.5, 0.5])
    first_scale = storage[:1].detach()
    adjacent_scale = storage[1:2].detach()
    assert first_scale._base is None and adjacent_scale._base is None
    assert first_scale.data_ptr() % 16 != adjacent_scale.data_ptr() % 16
    eager_rows = []
    kernel_scales = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(rows, input_scale=None):
        eager_rows.append(rows.shape[0])
        return real_eager(rows, input_scale)

    def pack(rows, input_scale=None):
        kernel_scales.append(input_scale.data_ptr() % 16)
        return _reference_kernel(rows, input_scale)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)
    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=pack))

    first = nvfp4_matmul._pack_activation_optional_fused(x, first_scale)
    second = nvfp4_matmul._pack_activation_optional_fused(x, adjacent_scale)
    warm = nvfp4_matmul._pack_activation_optional_fused(x, adjacent_scale)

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
def test_unknown_and_fatal_errors_propagate_without_retiring(fused_candidate, monkeypatch, error):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None):
        raise error

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=failed)
    )

    with pytest.raises(type(error)):
        nvfp4_matmul._pack_activation_optional_fused(x, None)

    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENOMEM, "out of memory", "/tmp/.triton/cache/kernel"),
        OSError(getattr(errno, "ECANCELED", errno.EINTR), "operation canceled", "/tmp/.triton/cache/kernel"),
    ],
    ids=["cache-path-enomem", "cache-path-canceled"],
)
def test_cache_path_resource_errors_propagate_without_eager_retry_or_retirement(fused_candidate, monkeypatch, error):
    x = torch.randn(32, 64)

    def failed(rows, input_scale=None):
        raise error

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=failed)
    )
    eager_calls = []
    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", lambda *args, **kwargs: eager_calls.append(True))

    with pytest.raises(OSError):
        nvfp4_matmul._pack_activation_optional_fused(x, None)

    assert eager_calls == []
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_oom_propagates_without_eager_retry_or_pack_retirement(fused_candidate, monkeypatch):
    x = torch.randn(32, 64)

    def oom(rows, input_scale=None):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=oom))
    eager_calls = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(*args, **kwargs):
        eager_calls.append(True)
        return real_eager(*args, **kwargs)

    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counted_eager)

    with pytest.raises(torch.OutOfMemoryError):
        nvfp4_matmul._pack_activation_optional_fused(x, None)

    assert eager_calls == []
    assert not nvfp4_matmul._fused_pack_health.is_retired(x.device)


def test_concurrent_first_calls_validate_one_variant_once(fused_candidate, monkeypatch):
    x = torch.randn(32, 64)
    entered = threading.Event()
    release = threading.Event()
    eager_rows = []
    real_eager = nvfp4_matmul._pack_activation

    def counted_eager(rows, input_scale=None):
        eager_rows.append(rows.shape[0])
        return real_eager(rows, input_scale)

    def blocking_pack(rows, input_scale=None):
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
        first = pool.submit(nvfp4_matmul._pack_activation_optional_fused, x, None)
        assert entered.wait(timeout=5)
        second = pool.submit(nvfp4_matmul._pack_activation_optional_fused, x, None)
        release.set()
        actual = [first.result(timeout=5), second.result(timeout=5)]

    expected = real_eager(x, None)
    assert all(all(torch.equal(a, e) for a, e in zip(result, expected, strict=True)) for result in actual)
    assert eager_rows == [32]  # one bounded eager validation while the second caller waits for it


def test_a_subnormal_scale_product_retries_the_same_layer_on_its_next_input(fused_candidate, monkeypatch):
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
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

    def pack(x, input_scale=None):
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
    assert pack_calls == 2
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


def test_the_native_probe_forces_eager_packing_even_when_fused_is_qualified(monkeypatch):
    from invokeai.backend.quantization.nvfp4 import dequantize_nvfp4_weight

    launch_modes = []

    def fake_launch(x, weight, weight_scale, weight_scale_2, bias, *, input_scale=None, use_fused_activation=True):
        launch_modes.append(use_fused_activation)
        packer = nvfp4_matmul._pack_activation_optional_fused if use_fused_activation else _pack_activation
        packer(x, input_scale)
        decoded = dequantize_nvfp4_weight(weight, weight_scale, weight_scale_2, torch.float32)
        return x.float() @ decoded.t()

    monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", fake_launch)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_pack_activation_optional_fused",
        lambda *args, **kwargs: pytest.fail("the capability probe must use the eager packer"),
    )

    key = nvfp4_matmul._CapabilityKey(
        build=torch.__version__,
        device=torch.device("cpu"),
        dtype=torch.float32,
        concurrency_mode=nvfp4_matmul._CONCURRENCY_MODE,
    )
    nvfp4_matmul._probe_native_compute(key)

    assert launch_modes == [False]


def test_validation_rejects_a_global_scale_based_on_only_the_trailing_rows(fused_candidate, monkeypatch):
    x = torch.ones(300, 64)
    x[20, -1] = 1000

    def wrong_global(rows, input_scale=None):
        local_g = _reference_kernel(rows[-256:], None)[2]
        return _reference_kernel(rows, local_g)

    monkeypatch.setattr(
        nvfp4_matmul, "_load_fused_activation_kernels", lambda: SimpleNamespace(fused_activation=wrong_global)
    )

    nvfp4_matmul._pack_activation_optional_fused(x, None)

    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)
