"""Shared-pool admission of blocking transfer scratch. Meta stands in for CUDA destinations."""

import logging
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager, model_cache
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.util import weight_transfer
from tests.backend.model_manager.conftest import patch_integrated_cuda

MB = 2**20
META = torch.device("meta")


@pytest.fixture
def cache(monkeypatch):
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    cache = model_cache.ModelCache(
        execution_device_working_mem_gb=0,
        execution_device="cpu",
        storage_device="cpu",
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        shared_cpu_weights=SharedCpuWeightsStore(),
        logger=logger,
    )
    patch_integrated_cuda(monkeypatch, cache=cache, host_available=128 * MB)
    monkeypatch.setattr(cache.memory_manager, "_get_vram_in_use", lambda: 0)
    monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
    monkeypatch.setattr(weight_transfer, "sys", memory_manager.sys)
    monkeypatch.setattr(weight_transfer, "device_is_integrated_cuda", lambda _: True)
    # External CPU storage whose backing could not be classified must take the bounded path.
    monkeypatch.setattr(weight_transfer, "_anonymous_ranges", lambda: [])
    yield cache
    cache.shutdown()


def _external_layer():
    layer = torch.nn.Linear(6 * MB // 4, 1, bias=False, device=META)
    layer.weight = torch.nn.Parameter(torch.frombuffer(bytearray(6 * MB), dtype=torch.float32).view(1, -1))
    return layer


@pytest.mark.parametrize("kind", ["streamed", "required", "buffer"])
def test_transfer_scratch_must_fit_before_the_first_move_and_on_retry(cache, monkeypatch, kind):
    model = torch.nn.Module()
    layer = _external_layer()
    if kind == "streamed":
        model.add_module("linear", layer)
    elif kind == "required":
        model.register_parameter("weight", layer.weight)
    else:
        model.register_buffer("scale", layer.weight.detach(), persistent=False)
    cache.put("model", model, execution_device=META)
    entry = cache.get("model")
    # Only the streamed layer may stay on CPU. All three paths can need 4 MiB of blocking scratch.
    required = 0 if kind == "streamed" else 6 * MB
    room = 2 * MB + required + 4 * MB - 1
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: room)
    with pytest.raises(torch.OutOfMemoryError):
        cache.lock(entry, 2 * MB)
    assert not entry.is_locked
    assert all(t.device.type == "cpu" for t in [*model.parameters(), *model.buffers()])
    room += 1
    assert cache.lock(entry, 2 * MB)
    try:
        assert sum(t.nbytes for t in [*model.parameters(), *model.buffers()] if t.is_meta) == required
    finally:
        cache.unlock(entry)


@pytest.mark.parametrize("shadow", [False, True])
@pytest.mark.parametrize("buffer", [False, True])
def test_full_only_scratch_is_needed_only_until_resident(cache, monkeypatch, shadow, buffer):
    cache.memory_manager._enable_partial_loading = False
    cache.memory_manager._keep_ram_copy_of_weights = shadow
    model = torch.nn.Module()
    source = _external_layer().weight
    if buffer:
        model.register_buffer("scale", source.detach(), persistent=False)
    else:
        model.register_parameter("weight", source)
    cache.put("model", model, execution_device=META)
    entry = cache.get("model")
    # The device cap fits exactly the weights and working memory. Scratch needs real host pages.
    cache.memory_manager._max_vram_cache_size_gb = 8 / 1024
    room = 12 * MB - 1
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: room)
    with pytest.raises(torch.OutOfMemoryError):
        cache.lock(entry, 2 * MB)
    assert not entry.is_locked
    assert all(t.device.type == "cpu" for t in [*model.parameters(), *model.buffers()])
    room += 1
    assert cache.lock(entry, 2 * MB)
    cache.unlock(entry)
    assert all(t.is_meta for t in [*model.parameters(), *model.buffers()])
    # With no room beyond working memory, charging scratch on a warm lock would unload an idle peer.
    cache.memory_manager._keep_ram_copy_of_weights = True
    peer = torch.nn.Linear(1, 1)
    cache.put("peer", peer, execution_device=META)
    other = cache.get("peer")
    assert cache.lock(other, None)
    cache.unlock(other)
    room = 2 * MB
    assert cache.lock(entry, 2 * MB)
    cache.unlock(entry)
    assert peer.weight.is_meta


@pytest.mark.parametrize("shadow", [False, True])
def test_full_only_reload_prices_only_mappings_retained_after_offload(cache, monkeypatch, shadow):
    cache.memory_manager._enable_partial_loading = False
    cache.memory_manager._keep_ram_copy_of_weights = shadow

    class RoundTripModule(torch.nn.Module):
        def to(self, device):
            # Meta has no data to read back. Model the fresh host storage a device copy would allocate.
            if device.type == "cpu":
                return self._apply(lambda t: torch.empty_like(t, device="cpu") if t.is_meta else t)
            return super().to(device)

    model = RoundTripModule()
    source = _external_layer().weight.detach().flatten()
    model.weight = torch.nn.Parameter(source[: MB // 4])
    model.register_buffer("scale", source[MB // 4 :], persistent=False)
    cache.put("model", model, execution_device=META)
    entry = cache.get("model")
    assert cache.lock(entry, 2 * MB)
    cache.unlock(entry)
    assert cache.unload_model_from_vram(entry, 6 * MB) == 6 * MB

    # The 5 MiB nonpersistent buffer now owns its CPU storage. Only a retained 1 MiB shadow needs scratch.
    room = (9 if shadow else 8) * MB - 1
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: room)
    with pytest.raises(torch.OutOfMemoryError):
        cache.lock(entry, 2 * MB)
    room += 1
    assert cache.lock(entry, 2 * MB)
    cache.unlock(entry)


def test_device_cap_cannot_block_streaming_when_host_can_fund_scratch(cache):
    model = torch.nn.Sequential(_external_layer())
    cache.put("model", model, execution_device=META)
    entry = cache.get("model")
    # The 2 MiB working reserve exceeds the 1 MiB cache cap, but host RAM covers it and the 4 MiB scratch.
    cache.memory_manager._max_vram_cache_size_gb = 1 / 1024
    assert cache.lock(entry, 2 * MB)
    try:
        assert model[0].weight.device.type == "cpu"
    finally:
        cache.unlock(entry)


def test_allocator_credit_cannot_fund_cpu_scratch(cache, monkeypatch):
    cache.put("model", torch.nn.Sequential(_external_layer()), execution_device=META)
    entry = cache.get("model")
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 4 * MB - 1)
    monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 32 * MB)
    with pytest.raises(torch.OutOfMemoryError):
        cache.lock(entry, None)
    assert not entry.is_locked


def test_idle_cpu_peer_can_fund_scratch_that_allocator_credit_cannot(cache, monkeypatch):
    cache.put("peer", torch.nn.Linear(512, 512, bias=False), execution_device=META)
    cache._cached_models["peer"].awaiting_first_use = False
    model = torch.nn.Module()
    model.register_parameter("weight", _external_layer().weight)
    cache.put("model", model, execution_device=META)
    entry = cache.get("model")
    # A 6 MiB destination fits the reusable blocks. The last 1 MiB of scratch needs actual host pages.
    monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 32 * MB)
    monkeypatch.setattr(
        memory_manager, "_host_memory_available", lambda: (3 if "peer" in cache._cached_models else 4) * MB
    )
    assert cache.lock(entry, None)
    try:
        assert "peer" not in cache._cached_models
        assert model.weight.is_meta
    finally:
        cache.unlock(entry)


def test_optional_streaming_cannot_displace_required_weights_or_blocking_scratch(cache, fake_streaming, monkeypatch):
    _, runtime = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", 5 * MB)
    model = torch.nn.Sequential(_external_layer(), _external_layer())
    model.register_parameter("required", _external_layer().weight)
    cache.put("model", model, execution_device=META)

    # 2 MiB working + 4 scratch + 6 required fits. Holding back another 5 for optional copies does not.
    def available():
        return 12 * MB - sum(p.nbytes for p in model.parameters() if p.is_meta)

    monkeypatch.setattr(memory_manager, "_host_memory_available", available)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", available)
    with LoadedModelWithoutConfig(cache.get("model"), cache).model_on_device(working_mem_bytes=2 * MB):
        assert model.required.is_meta
        assert all(layer.weight.device.type == "cpu" for layer in model)
        assert not runtime.registered


def test_scratch_can_require_offloading_an_idle_peer_without_using_the_device_cap(cache, monkeypatch):
    peer = torch.nn.Sequential(torch.nn.Linear(512, 512, bias=False))
    cache.put("peer", peer, execution_device=META)
    entry = cache.get("peer")
    assert cache.lock(entry, None)
    cache.unlock(entry)
    assert peer[0].weight.is_meta

    model = torch.nn.Sequential(_external_layer())
    cache.put("model", model, execution_device=META)
    # The cache cap fits both layers. The 4 MiB CPU buffer leaves the shared pool one byte short.
    cache.memory_manager._max_vram_cache_size_gb = 7 / 1024

    def resident():
        return sum(p.nbytes for layer in (peer, model) for p in layer.parameters() if p.is_meta)

    monkeypatch.setattr(cache.memory_manager, "_get_vram_in_use", resident)
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 11 * MB - 1 - resident())
    entry = cache.get("model")
    assert cache.lock(entry, None)
    try:
        assert peer[0].weight.device.type == "cpu"
        assert model[0].weight.is_meta
    finally:
        cache.unlock(entry)


@pytest.mark.parametrize("paced", [False, True])
def test_scratch_stays_available_between_moves_and_is_released_at_full_residency(cache, monkeypatch, paced):
    model = torch.nn.Sequential(_external_layer(), _external_layer())
    cache.put("model", model, execution_device=META)
    entry = cache.get("model")
    # One byte short of the second layer plus scratch. Every visible destination consumes its own bytes.
    room = 2 * MB + 12 * MB + 4 * MB - 1
    monkeypatch.setattr(
        memory_manager, "_host_memory_available", lambda: room - sum(p.nbytes for p in model.parameters() if p.is_meta)
    )
    settled = cache.lock(entry, 2 * MB, max_move_bytes=6 * MB if paced else None)
    try:
        if paced:
            assert not settled
            assert cache.continue_lock(entry, 2 * MB)
        assert sum(p.is_meta for p in model.parameters()) == 1
    finally:
        cache.unlock(entry)
    room += 1
    assert cache.lock(entry, 2 * MB)
    cache.unlock(entry)
    assert all(p.is_meta for p in model.parameters())
    room -= 4 * MB
    assert cache.lock(entry, 2 * MB)
    cache.unlock(entry)
    assert all(p.is_meta for p in model.parameters())


@pytest.mark.parametrize("shortfall,expected", [(0, 1), (1, 0)])
def test_new_pins_leave_one_scratch_buffer_for_synchronous_fallback(
    cache, fake_streaming, monkeypatch, shortfall, expected
):
    _, runtime = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", 5 * MB)
    monkeypatch.setattr(weight_streaming, "sys", memory_manager.sys)
    cache.put("model", torch.nn.Sequential(_external_layer(), _external_layer()))
    # 2 MiB working, 5 in flight, 4 scratch, 6 for a pin. The cache cap limits only device residency.
    cache.memory_manager._max_vram_cache_size_gb = 11 / 1024
    room = 17 * MB - shortfall
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: room)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: room)
    entry = cache.get("model")
    with LoadedModelWithoutConfig(entry, cache).model_on_device(working_mem_bytes=2 * MB):
        assert len(runtime.registered) == expected


@pytest.mark.parametrize("partial", [False, True])
def test_adopted_shadow_determines_scratch_and_failed_classification_releases_it(cache, monkeypatch, partial):
    cache.memory_manager._enable_partial_loading = partial
    store = cache.shared_cpu_weights
    canonical = store.acquire("model", torch.nn.Sequential(_external_layer()).state_dict())
    cache.put("model", torch.nn.Sequential(torch.nn.Linear(6 * MB // 4, 1, bias=False)), execution_device=META)
    entry = cache.get("model")
    assert entry.cached_model.get_cpu_state_dict() is canonical
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: (4 if partial else 10) * MB - 1)
    with pytest.raises(torch.OutOfMemoryError):
        cache.lock(entry, None)

    def fail():
        raise MemoryError("could not classify mapping")

    monkeypatch.setattr(weight_transfer, "_anonymous_ranges", fail)
    with pytest.raises(MemoryError, match="classify mapping") as error:
        if partial:
            CachedModelWithPartialLoad(torch.nn.Sequential(_external_layer()), META, True, store, "model")
        else:
            CachedModelOnlyFullLoad(torch.nn.Sequential(_external_layer()), META, 6 * MB, True, store, "model")
    # Keep the traceback alive so GC cannot hide an unbalanced reference in the failed constructor.
    assert store.refcount("model") == 2
    del error
    store.release("model", canonical)
