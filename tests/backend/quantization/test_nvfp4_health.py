"""CPU coverage for native NVFP4 launch decisions. No CUDA or Triton calls."""

import logging
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_health as health
from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey
from invokeai.backend.quantization.nvfp4_validation import NVFP4ValidationError


def _key(m=128, *, device="cpu", build="build", **changes):
    x = torch.empty(m, 64)
    operands = {
        "original_input": x,
        "x": x,
        "packed": torch.empty((m + 15) // 16 * 16, 32, dtype=torch.uint8),
        "grid": torch.empty((m + 127) // 128 * 128, 4, dtype=torch.uint8),
        "g": torch.ones(()),
        "weight": torch.empty(128, 32, dtype=torch.uint8),
        "weight_scale": torch.empty(128, 4, dtype=torch.uint8),
        "weight_scale_2": torch.ones(()),
        "bias": None,
        "calibrated": False,
        "fused": False,
    }
    return health.variant_key(
        _CapabilityKey(build=build, device=torch.device(device), dtype=x.dtype, concurrency_mode="serial"),
        **(operands | changes),
    )


def _launch():
    return torch.ones(())


def _raise(error):
    raise error


def test_new_storage_reuses_validation_but_different_operands_and_packing_paths_do_not():
    matmul = health.NVFP4MatmulHealth()
    checks = []
    keys = [
        _key(127),
        _key(128),  # Same padded dimensions as 127.
        _key(build="another"),
        _key(calibrated=True),
        _key(fused=True),
        _key(bias=torch.empty(128)),
        _key(original_input=torch.empty(256, 64)),
        _key(x=torch.empty(128, 128)[:, :64]),
        _key(x=torch.empty(128 * 64 + 1)[1:].view(128, 64)),
        _key(grid=torch.empty(4, 128, dtype=torch.uint8).t()),
        _key(weight=torch.empty(256, 32, dtype=torch.uint8)),
    ]
    for key in [*keys, _key(127), _key()]:
        assert matmul.run(key, launch=_launch, validate=checks.append) is not None
    assert len(checks) == len(keys)


@pytest.mark.parametrize(
    "reason",
    [
        "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul",
        "Expected trailing dimension of mat1 to be divisible by 16 but got 9",
    ],
)
def test_unsupported_shape_skips_only_that_variant_and_both_decisions_are_bounded(monkeypatch, reason):
    monkeypatch.setattr(health, "_MAX_VARIANTS", 2)
    matmul = health.NVFP4MatmulHealth()
    a, b, c = _key(1), _key(2), _key(3)
    checks = []

    assert matmul.run(a, launch=_launch, validate=checks.append) is not None
    assert matmul.run(b, launch=lambda: _raise(RuntimeError(reason)), validate=checks.append) is None
    assert matmul.run(b, launch=lambda: pytest.fail("unavailable"), validate=checks.append) is None
    assert matmul.fallback_counts() == {"unsupported_variant": 2}
    # C displaces A, then A displaces B. Both evictions require a new validated launch.
    for key in (c, a, b):
        assert matmul.run(key, launch=_launch, validate=checks.append) is not None
    assert len(checks) == 4


def test_warm_backend_failure_retires_only_this_device_and_releases_tensors_even_with_log_capture(caplog):
    matmul = health.NVFP4MatmulHealth()
    refs = []

    def fail():
        temporary = torch.empty(2)
        refs.append(weakref.ref(temporary))
        raise RuntimeError("CUDA error: CUBLAS_STATUS_ARCH_MISMATCH when calling cublasLtMatmul")

    caplog.set_level(logging.WARNING, logger=health.__name__)
    assert matmul.run(_key(), launch=_launch, validate=lambda result: None) is not None
    assert matmul.run(_key(), launch=fail, validate=lambda result: None) is None
    assert matmul.run(_key(129), launch=fail, validate=lambda result: None) is None
    assert len(refs) == 1 and refs[0]() is None
    assert matmul.run(_key(device="cpu:1"), launch=_launch, validate=lambda result: None) is not None
    messages = [record.message for record in caplog.records if record.name == health.__name__]
    assert len(messages) == 1 and "ARCH_MISMATCH" in messages[0] and "128" in messages[0]
    assert matmul.fallback_counts() == {"backend_failure": 1, "retired": 1}


@pytest.mark.parametrize(
    "error",
    [
        torch.OutOfMemoryError("CUBLAS_STATUS_NOT_SUPPORTED"),
        RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("CUDA error: device-side assert triggered"),
        RuntimeError("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED"),
        RuntimeError("lost context after CUBLAS_STATUS_NOT_SUPPORTED"),
        RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul\nCUDA error: device-side assert"),
        RuntimeError("unknown shape calculation error"),
        ValueError("malformed scale"),
        OSError("cache write failed"),
        CancelledError(),
    ],
)
def test_unhandled_launch_failure_propagates_and_never_publishes_or_retires(error):
    matmul = health.NVFP4MatmulHealth()
    with pytest.raises(type(error)) as caught:
        matmul.run(_key(), launch=lambda: _raise(error), validate=lambda result: None)
    assert caught.value is error
    checks = []
    assert matmul.run(_key(), launch=_launch, validate=checks.append) is not None
    assert len(checks) == 1 and not matmul.fallback_counts()


def test_first_launch_waits_for_the_consumer_stream_and_propagates_async_faults(monkeypatch):
    matmul = health.NVFP4MatmulHealth()
    key = _key(device="cuda:1")
    events = []

    def synchronize():
        events.append("synchronize")
        if len(events) == 2:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    def stream(device):
        assert device == torch.device("cuda:1")
        return SimpleNamespace(synchronize=synchronize)

    def launch():
        events.append("launch")
        return _launch()

    monkeypatch.setattr(torch.cuda, "current_stream", stream)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        matmul.run(key, launch=launch, validate=lambda result: pytest.fail("used a failed launch"))
    assert events == ["launch", "synchronize"]
    for _ in range(2):
        assert matmul.run(key, launch=launch, validate=lambda result: events.append("validate")) is not None
    assert events[2:] == ["launch", "synchronize", "validate", "launch"]


def test_backend_error_from_the_reference_is_not_a_native_failure():
    matmul = health.NVFP4MatmulHealth()
    error = RuntimeError("CUDA error: CUBLAS_STATUS_ARCH_MISMATCH when calling cublasLtMatmul")
    with pytest.raises(RuntimeError, match="ARCH_MISMATCH"):
        matmul.run(_key(), launch=_launch, validate=lambda result: _raise(error))
    checks = []
    assert matmul.run(_key(), launch=_launch, validate=checks.append) is not None
    assert len(checks) == 1 and not matmul.fallback_counts()


@pytest.mark.parametrize("mismatch", [False, True])
def test_only_same_variant_waits_for_validation_and_rechecks_retirement(mismatch):
    matmul = health.NVFP4MatmulHealth()
    checking, contender, finish = Event(), Event(), Event()
    same, other = _key(), _key(129)
    launches = []
    refs = []

    def check(result):
        refs.append(weakref.ref(result))
        checking.set()
        assert finish.wait(10)
        if mismatch:
            raise NVFP4ValidationError("incorrect value")

    def compete():
        contender.set()
        return matmul.run(
            same,
            launch=lambda: launches.append("second") or _launch(),
            validate=lambda result: pytest.fail("validated twice"),
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first = pool.submit(matmul.run, same, launch=_launch, validate=check)
            assert checking.wait(10)
            second = pool.submit(compete)
            assert contender.wait(10)
            third = pool.submit(matmul.run, other, launch=_launch, validate=lambda result: None)
            assert third.result(timeout=10) is not None
            assert not launches and not second.done()
        finally:
            finish.set()
        if mismatch:
            assert first.result(timeout=10) is None and second.result(timeout=10) is None
            assert not launches and refs[0]() is None
            assert matmul.fallback_counts() == {"validation_failed": 1, "retired": 1}
        else:
            assert first.result(timeout=10) is not None and second.result(timeout=10) is not None
            assert launches == ["second"]
