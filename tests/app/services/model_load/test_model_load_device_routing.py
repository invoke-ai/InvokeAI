"""Tests that ModelLoadService routes to the per-device cache for the calling thread (multi-GPU)."""

import threading
from collections.abc import Iterator

import pytest
import torch

from invokeai.app.services.config.config_default import InvokeAIAppConfig, get_config
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.backend.util.devices import TorchDevice


@pytest.fixture(autouse=True)
def restore_global_device() -> Iterator[None]:
    """`get_config()` is a process-wide singleton; restore `device` so we don't leak a CUDA device
    into later CPU-only tests (e.g. the model-loading suite on the CUDA-less CI runner)."""
    config = get_config()
    original_device = config.device
    try:
        yield
    finally:
        config.device = original_device
        TorchDevice.clear_session_device()


class _FakeCache:
    """Stand-in for ModelCache; ModelLoadService only needs `.execution_device` for keying."""

    def __init__(self, device: str):
        self.execution_device = torch.device(device)


def _build_service() -> tuple[ModelLoadService, _FakeCache, _FakeCache]:
    cache0 = _FakeCache("cuda:0")
    cache1 = _FakeCache("cuda:1")
    service = ModelLoadService(
        app_config=InvokeAIAppConfig(),
        ram_cache=cache0,  # type: ignore[arg-type]
        ram_caches={"cuda:0": cache0, "cuda:1": cache1},  # type: ignore[arg-type]
    )
    return service, cache0, cache1


def test_ram_cache_routes_to_pinned_device():
    """A thread pinned to cuda:1 resolves to that device's cache; the default thread to cuda:0."""
    service, cache0, cache1 = _build_service()

    # The default thread has no session device; point config.device at cuda:0 so it resolves there.
    get_config().device = "cuda:0"
    assert service.ram_cache is cache0

    results: dict[str, object] = {}

    def worker():
        TorchDevice.set_session_device("cuda:1")
        try:
            results["cache"] = service.ram_cache
        finally:
            TorchDevice.clear_session_device()

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert results["cache"] is cache1
    # Main thread is unaffected by the worker's pinning.
    assert service.ram_cache is cache0


def test_ram_caches_exposes_all_devices():
    service, cache0, cache1 = _build_service()
    caches = service.ram_caches
    assert set(caches.keys()) == {"cuda:0", "cuda:1"}
    assert caches["cuda:0"] is cache0
    assert caches["cuda:1"] is cache1


def test_unknown_device_falls_back_to_default():
    """A thread pinned to a device with no cache falls back to the default cache."""
    service, cache0, _ = _build_service()

    results: dict[str, object] = {}

    def worker():
        TorchDevice.set_session_device("cuda:7")
        try:
            results["cache"] = service.ram_cache
        finally:
            TorchDevice.clear_session_device()

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert results["cache"] is cache0


def test_cache_totals_count_a_shared_ram_budget_once():
    """Every device cache reports the one global RamBudget; summing them would multiply RAM by the GPU count."""
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget

    budget = RamBudget(max_bytes=10**9, shared_store=None)
    caches = []
    for _ in range(2):
        cache = ModelCache(
            execution_device_working_mem_gb=1.0,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=True,
            execution_device="cpu",
            storage_device="cpu",
            shared_cpu_weights=None,
        )
        cache.set_ram_budget(budget)
        cache.put("model", torch.randn(256))
        caches.append(cache)
    service = ModelLoadService(
        app_config=InvokeAIAppConfig(),
        ram_cache=caches[0],
        ram_caches={"cuda:0": caches[0], "cuda:1": caches[1]},
    )

    totals = service.get_cache_totals()

    model_bytes = caches[0].get("model").cached_model.total_bytes()
    assert (totals.ram_used_bytes, totals.ram_limit_bytes, totals.model_count) == (2 * model_bytes, 10**9, 2)
    for cache in caches:
        cache.shutdown()
