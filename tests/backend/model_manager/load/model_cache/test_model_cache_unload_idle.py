"""`ModelCache.state()` and `ModelCache.unload_idle()`: the model-cache read and the unload behind the queue's cache
popover."""

import logging
import threading
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache


@pytest.fixture
def cache():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=logger,
    )
    yield cache
    cache.shutdown()


def test_unload_idle_frees_idle_entries_and_keeps_in_use_ones(cache: ModelCache):
    cache.put("idle", torch.randn(256))
    cache.put("busy", torch.randn(1024))
    idle_bytes = cache.get("idle").cached_model.total_bytes()
    busy = cache.get("busy")
    cache.lock(busy, None)

    state = {entry.cache_key: entry for entry in cache.state().entries}
    assert (state["busy"].in_use, state["busy"].idle_since) == (True, None)
    assert state["idle"].in_use is False and state["idle"].idle_since is not None
    assert state["idle"].current_vram_bytes == 0

    result = cache.unload_idle()

    assert set(cache._cached_models) == {"busy"}
    assert (result.cleared.models_cleared, result.cleared.bytes_freed) == (1, idle_bytes)
    assert result.skipped_in_use == ["busy"]

    released_before = state["idle"].idle_since
    cache.unlock(busy)
    after_release = cache.state().entries[0]
    assert after_release.in_use is False and after_release.idle_since >= released_before
    assert cache.unload_idle().cleared.models_cleared == 1
    assert cache._cached_models == {}


def test_named_unload_touches_only_the_named_keys(cache: ModelCache):
    for key in ("model_a", "model_a:vae", "model_b"):
        cache.put(key, torch.randn(64))
    busy = cache.get("model_a")
    cache.lock(busy, None)

    result = cache.unload_idle(["model_a", "model_a:vae", "not_cached"])

    assert set(cache._cached_models) == {"model_a", "model_b"}
    assert result.cleared.models_cleared == 1
    assert result.skipped_in_use == ["model_a"]
    cache.unlock(busy)


def test_state_answers_from_the_last_read_while_the_cache_is_busy(cache: ModelCache):
    cache.put("held", torch.randn(64))
    assert cache.state().stale is False
    holding, release = threading.Event(), threading.Event()

    def busy_operation() -> None:
        with cache._lock:
            holding.set()
            release.wait(timeout=10)

    holder = threading.Thread(target=busy_operation)
    holder.start()
    holding.wait(timeout=10)
    try:
        state = cache.state()
    finally:
        release.set()
        holder.join()

    assert state.stale is True
    assert [entry.cache_key for entry in state.entries] == ["held"]
