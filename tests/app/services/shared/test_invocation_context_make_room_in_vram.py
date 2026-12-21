"""`context.models.make_room_in_vram` must reach the calling thread's device cache and hand back its answer: the
invocation context is the only route an invocation has to the cache, and the post-offload availability is what the
caller compares its request against."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.util.devices import TorchDevice


def test_make_room_in_vram_delegates_to_the_threads_ram_cache():
    services = MagicMock()
    services.model_manager.load.ram_cache.make_room_in_vram.return_value = 123
    models = ModelsInterface(services=services, data=MagicMock(), util=MagicMock())

    assert models.make_room_in_vram(10) == 123
    services.model_manager.load.ram_cache.make_room_in_vram.assert_called_once_with(10)


def test_make_room_retains_weights_during_concurrent_construction(offload_race, monkeypatch):
    def offload(cache):
        monkeypatch.setattr(cache.memory_manager, "_get_physical_vram_available", lambda *_: 0)
        services = SimpleNamespace(model_manager=SimpleNamespace(load=SimpleNamespace(ram_cache=cache)))
        return ModelsInterface(services=services, data=None, util=None).make_room_in_vram(16)

    assert offload_race(offload, construction_first=True) == 0
    assert offload_race(offload, construction_first=False) == 0


@pytest.fixture
def cpu_cache():
    """A real ModelCache on a CPU execution device: `make_room_in_vram` reports 0 there, and the call still
    exercises the real cache code the write-lock variant delegates to."""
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


def _models_over(cache: ModelCache) -> ModelsInterface:
    services = SimpleNamespace(model_manager=SimpleNamespace(load=SimpleNamespace(ram_cache=cache)), logger=MagicMock())
    return ModelsInterface(services=services, data=None, util=None)


def test_uncached_construction_rechecks_the_workers_shared_memory_before_allocation(cpu_cache: ModelCache, monkeypatch):
    device = torch.device("cuda:1")
    monkeypatch.setattr(cpu_cache, "_execution_device", device)
    # An unknown worker device falls back to the default cache. Admission and placement must agree.
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cuda:2"))
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda selected: selected == device)
    available = 1024
    monkeypatch.setattr(cpu_cache.memory_manager, "_get_physical_vram_available", lambda *_: available)
    monkeypatch.setattr(cpu_cache.memory_manager, "_offload_unlocked_models", lambda *args, **kwargs: 0)
    construction = _models_over(cpu_cache).uncached_construction(estimated_bytes=1024, description="test encoder")

    assert construction.device == device
    construction.check_before_read()
    assert construction.available_bytes == 1024
    available -= 1
    with pytest.raises(torch.OutOfMemoryError, match="cuda:1.*test encoder.*refusing construction"):
        with construction.construct():
            pytest.fail("the checkpoint read consumed the last byte of headroom")
    assert construction.available_bytes == 1023
    assert not MODEL_LOAD_LOCK.write_lock_held_by_current_thread()


def test_with_write_lock_raises_when_the_caller_holds_no_write_lock(cpu_cache: ModelCache):
    """`make_room_in_vram_with_write_lock` deliberately skips the MODEL_LOAD_LOCK read lock its sibling takes.
    A caller that has not taken the write lock - e.g. a custom node - would race the construction monkey-patches
    with zero protection, so the contract must fail loudly instead of silently."""
    models = _models_over(cpu_cache)

    with pytest.raises(RuntimeError, match="MODEL_LOAD_LOCK"):
        models.make_room_in_vram_with_write_lock(16)


def test_with_write_lock_delegates_while_the_caller_holds_the_write_lock(cpu_cache: ModelCache):
    """The supported call: the caller holds the write lock, the cache call takes its own internal locks, and
    nothing deadlocks against the write lock already held on this thread."""
    models = _models_over(cpu_cache)

    with MODEL_LOAD_LOCK.write_lock():
        assert models.make_room_in_vram_with_write_lock(16) == 0
