"""Exercise keep-alive deadlines without racing a background thread."""

import threading
from unittest.mock import Mock

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import model_cache


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> list[threading.Timer]:
    started: list[threading.Timer] = []

    class ManualTimer(threading.Timer):
        def start(self) -> None:
            started.append(self)

    monkeypatch.setattr(model_cache, "threading", Mock(wraps=threading, Timer=ManualTimer))
    return started


@pytest.fixture
def cache(request, timers):
    cache = model_cache.ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        keep_alive_minutes=getattr(request, "param", 1),
    )
    yield cache
    cache.shutdown()


def test_activity_restarts_the_idle_period(cache, timers, monkeypatch: pytest.MonkeyPatch):
    clock = Mock()
    monkeypatch.setattr(model_cache, "time", clock)
    clock.time.return_value = 0
    cache.put("model", torch.ones(1))
    [first] = timers
    assert first.interval == 60

    clock.time.return_value = 45
    cache.get("model")
    assert first.finished.is_set()
    assert not timers[-1].finished.is_set()

    # A cancelled callback may already have entered the wait for the cache lock.
    clock.time.return_value = 60
    first.function()
    assert "model" in cache._cached_models

    current = timers[-1]
    assert current.interval == 60
    assert not current.finished.is_set()
    clock.time.return_value = 120
    current.function()
    assert "model" not in cache._cached_models


@pytest.mark.parametrize("cache", [0], indirect=True)
def test_disabled_timeout_never_schedules_eviction(cache, timers):
    cache.put("model", torch.ones(1))
    cache.get("model")
    assert timers == []
    assert "model" in cache._cached_models


def test_shutdown_cancels_eviction_and_releases_idle_models(cache, timers):
    cache.put("model", torch.ones(1))
    record = cache.get("model")
    cache.lock(record, None)
    cache.unlock(record)
    active = timers[-1]
    assert not active.finished.is_set()

    cache.shutdown()
    assert active.finished.is_set()
    assert "model" not in cache._cached_models
    active.function()
    assert cache._timeout_timer is None
