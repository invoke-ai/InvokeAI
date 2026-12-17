"""Model cache keep-alive scheduling and eviction."""

import logging
import threading
from unittest.mock import Mock

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.model_cache import GB, ModelCache
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from tests.backend.model_manager.conftest import patch_integrated_cuda
from tests.backend.model_manager.load.model_cache.cached_model.utils import DummyModule


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.started: list[threading.Timer] = []

    def time(self) -> float:
        return self.now

    def expire(self) -> None:
        timer = self.started[-1]
        assert not timer.finished.is_set()
        assert timer.interval == 5 * 60
        self.now += timer.interval
        timer.function()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()

    class ManualTimer(threading.Timer):
        def start(self) -> None:
            clock.started.append(self)

    monkeypatch.setattr(model_cache_module, "time", clock)
    monkeypatch.setattr(model_cache_module, "threading", Mock(wraps=threading, Timer=ManualTimer))
    return clock


@pytest.fixture
def cache(request: pytest.FixtureRequest, clock: _Clock):
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=1,
        execution_device="cpu",
        logger=logging.Logger(__name__, level=logging.INFO),
        keep_alive_minutes=getattr(request, "param", 5),
        shared_cpu_weights=None,
    )
    yield cache
    cache.shutdown()


def test_timeout_clears_cache(cache: ModelCache, clock: _Clock):
    cache.put("idle", DummyModule())
    assert "idle" in cache._cached_models

    clock.expire()
    assert not cache._cached_models


def test_activity_resets_timeout(cache: ModelCache, clock: _Clock):
    cache.put("idle", DummyModule())
    original = clock.started[-1]
    clock.now += 150
    cache.get("idle")
    assert original.finished.is_set()
    assert not clock.started[-1].finished.is_set()

    # A callback already dispatched before cancellation may reach the cache after the get.
    clock.now += 150
    original.function()
    assert "idle" in cache._cached_models

    clock.expire()
    assert not cache._cached_models


@pytest.mark.parametrize("cache", [0], indirect=True)
def test_no_timeout_keeps_models(cache: ModelCache, clock: _Clock):
    cache.put("idle", DummyModule())
    assert not clock.started
    cache.get("idle")
    assert not clock.started
    assert "idle" in cache._cached_models


def test_shutdown_cancels_timer(cache: ModelCache, clock: _Clock):
    cache.put("idle", DummyModule())
    record = cache.get("idle")
    cache.lock(record, None)
    cache.unlock(record)
    timer = clock.started[-1]
    assert not timer.finished.is_set()

    cache.shutdown()
    assert timer.finished.is_set()
    assert "idle" not in cache._cached_models

    # Even a callback already in flight must not restart the timer after shutdown.
    clock.now += timer.interval
    timer.function()
    assert cache._timeout_timer is None


def test_integrated_cuda_timeout_evicts_idle_model_despite_impossible_host_admission(
    cache: ModelCache, clock: _Clock, monkeypatch: pytest.MonkeyPatch
):
    cache.put("idle", DummyModule())
    cache.put("held", DummyModule())
    held = cache.get("held")
    cache.lock(held, None)
    try:
        patch_integrated_cuda(monkeypatch, cache=cache, host_available=0)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {})
        assert not cache.make_room(GB).ram_headroom_satisfied
        assert set(cache._cached_models) == {"idle", "held"}

        clock.expire()
        assert set(cache._cached_models) == {"held"}
        assert held.is_locked
    finally:
        cache.unlock(held)


@pytest.mark.parametrize("cap_gib", [8, 1200])
def test_timeout_clears_only_idle_records_on_its_own_device(
    cache: ModelCache, clock: _Clock, monkeypatch: pytest.MonkeyPatch, cap_gib: int
):
    budget = RamBudget(max_bytes=cap_gib * GB, shared_store=None)
    cache.set_ram_budget(budget)
    peer = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        execution_device="cpu",
        ram_budget=budget,
    )
    try:
        peer.put("peer", DummyModule(), prefetch=True)
        cache.put("idle", DummyModule())
        admission = cache.put("admitting", DummyModule(), claim_admission=True)
        cache.put("warm", DummyModule())
        warm, claim = cache.get_with_first_use_claim("warm")
        cache.put("live", DummyModule())
        patch_integrated_cuda(monkeypatch, host_available=0)
        handle = LoadedModelWithoutConfig(cache.get("live"), cache)
        with handle.model_in_ram():
            pass

        clock.expire()
        assert set(cache._cached_models) == {"admitting", "warm", "live"}
        assert set(peer._cached_models) == {"peer"}
        assert cache.get("warm") is warm
        assert admission is not None and claim is not None
        admission.release()
        claim.release()
        with handle.model_in_ram() as model:
            assert model is cache.get("live").cached_model.model
    finally:
        peer.shutdown()
