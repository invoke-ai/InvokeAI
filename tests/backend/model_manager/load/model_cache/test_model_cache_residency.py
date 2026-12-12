"""An explicit residency target limits optional weights independently of admission and pacing."""

from contextlib import ExitStack

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import MB, ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from tests.backend.model_manager.conftest import patch_integrated_cuda


@pytest.fixture
def cache(monkeypatch):
    # Use real selection, tied-weight transfers and CPU shadow restores. Only the destination
    # and its available bytes are simulated. Each 512x512 float32 layer costs 1 MiB.
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda device: device.type == "meta")
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda device: False)
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        max_vram_cache_size_gb=64 / 1024,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        shared_cpu_weights=None,
    )
    monkeypatch.setattr(
        cache.memory_manager,
        "_get_vram_in_use",
        lambda: sum(entry.cached_model.cur_vram_bytes() for entry in cache._cached_models.values()),
    )
    try:
        yield cache
    finally:
        cache.shutdown()


def _layers():
    return torch.nn.Sequential(*(torch.nn.Linear(512, 512, bias=False, dtype=torch.float32) for _ in range(4)))


@pytest.mark.parametrize("warm", [False, True])
def test_target_limits_admission_and_transfer_without_displacing_idle_weights(cache, warm):
    cache.put("idle", _layers(), execution_device=torch.device("meta"))
    idle = cache.get("idle")
    assert cache.lock(idle, None)
    cache.unlock(idle)
    cache.put("targeted", _layers(), execution_device=torch.device("meta"))
    targeted = cache.get("targeted")
    if warm:
        assert cache.lock(targeted, None)
        cache.unlock(targeted)
    # Cap fits the idle model, 2 MiB of working memory and the requested single layer.
    cache.memory_manager._max_vram_cache_size_gb = 7 / 1024
    assert cache.lock(targeted, 2 * MB, max_resident_bytes=MB)
    assert targeted.cached_model.cur_vram_bytes() == MB
    assert idle.cached_model.cur_vram_bytes() == 4 * MB
    cache.unlock(targeted)


def test_warm_target_preserves_other_holder_and_trims_on_next_exclusive_lock(cache):
    model = _layers()
    cache.put("m", model, execution_device=torch.device("meta"))
    entry = cache.get("m")
    assert cache.lock(entry, None)
    assert cache.lock(entry, None, max_resident_bytes=0)
    assert all(layer.weight.is_meta for layer in model)
    cache.unlock(entry)
    cache.unlock(entry)
    assert cache.lock(entry, None, max_resident_bytes=MB)
    assert sum(layer.weight.is_meta for layer in model) == 1
    cache.unlock(entry)
    assert cache.lock(entry, None, max_resident_bytes=0)
    assert all(layer.weight.device.type == "cpu" for layer in model)
    cache.unlock(entry)


@pytest.mark.parametrize("target", [0, MB, 2 * MB])
def test_tied_required_weight_has_priority_and_nonpersistent_buffer_is_separate(cache, target):
    model = _layers()
    required = torch.nn.Module()
    required.register_parameter("tied", model[0].weight)
    required.register_buffer("scale", torch.ones_like(required.tied), persistent=False)
    model.append(required)
    cache.put("m", model, execution_device=torch.device("meta"))
    entry = cache.get("m")
    # The required name aliases the first optional layer. It is unmovable even through that name.
    for bound in [target, None, target]:
        assert cache.lock(entry, None, max_resident_bytes=bound)
        assert required.tied.is_meta and model[0].weight.is_meta and required.scale.is_meta
        assert entry.cached_model.cur_vram_bytes() == (4 * MB if bound is None else max(MB, target))
        cache.unlock(entry)


def test_shared_pool_rechecks_room_and_target_across_funded_and_paced_passes(cache, monkeypatch):
    patch_integrated_cuda(monkeypatch, host_available=32 * MB)
    model = _layers()
    cache.put("m", model, execution_device=torch.device("meta"))
    entry = cache.get("m")
    # A replenished pool funds one layer per inner pass. A new holder occupies it between paced passes.
    room = MB
    monkeypatch.setattr(cache.memory_manager, "_get_vram_available", lambda working: room)
    assert not cache.lock(entry, None, max_move_bytes=2 * MB, max_resident_bytes=3 * MB)
    assert entry.cached_model.cur_vram_bytes() == 2 * MB
    room = MB - 1
    assert cache.continue_lock(entry, None, max_move_bytes=2 * MB, max_resident_bytes=3 * MB)
    assert entry.cached_model.cur_vram_bytes() == 2 * MB
    cache.unlock(entry)
    room = MB
    assert cache.lock(entry, None, max_resident_bytes=3 * MB)
    assert entry.cached_model.cur_vram_bytes() == 3 * MB
    cache.unlock(entry)


@pytest.mark.parametrize("integrated", [False, True])
def test_streaming_fits_alongside_required_weights_or_withdraws_existing_pins(
    cache, monkeypatch, fake_streaming, integrated
):
    registry, _ = fake_streaming
    if integrated:
        patch_integrated_cuda(monkeypatch, host_available=128 * MB)
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", MB)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 128 * MB)
    model = _layers()
    model.register_parameter("required", torch.nn.Parameter(torch.ones(512, 512)))
    device = torch.device("meta")
    cache.put("m", model, execution_device=device)
    entry = cache.get("m")
    for target, resident, streaming in [(3 * MB, 2 * MB, True), (2 * MB - 1, MB, False), (2 * MB, MB, True)]:
        assert cache.lock(entry, None, max_resident_bytes=target)
        entry.cached_model.pin_streamed_weights()
        assert model.required.is_meta
        assert entry.cached_model.cur_vram_bytes() == resident
        assert registry.wants_anything_on(device) == streaming
        cache.unlock(entry)


@pytest.mark.parametrize("inner_target", [None, 0, 4 * MB, 5 * MB])
def test_a_second_lock_preserves_active_streaming_until_last_unlock(cache, monkeypatch, fake_streaming, inner_target):
    registry, _ = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", MB)
    device = torch.device("meta")
    cache.put("m", _layers(), execution_device=device)
    entry = cache.get("m")
    loaded = LoadedModelWithoutConfig(entry, cache)
    with loaded.model_on_device(max_resident_bytes=2 * MB):
        assert loaded.resident_weight_bytes == MB
        assert registry.wants_anything_on(device)
        weights = tuple(loaded.model.parameters())
        with loaded.model_on_device(max_resident_bytes=inner_target):
            assert loaded.resident_weight_bytes == MB
            assert all(p is original for p, original in zip(loaded.model.parameters(), weights, strict=True))
            assert registry.wants_anything_on(device)
        assert loaded.resident_weight_bytes == MB
        assert registry.wants_anything_on(device)
    with loaded.model_on_device(max_resident_bytes=0):
        assert loaded.resident_weight_bytes == 0
        assert not registry.wants_anything_on(device)


def test_a_tighter_dedicated_hold_withdraws_copies_without_moving_weights(cache, monkeypatch, fake_streaming):
    registry, _ = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", MB)
    device = torch.device("meta")
    cache.put("m", _layers(), execution_device=device)
    loaded = LoadedModelWithoutConfig(cache.get("m"), cache)
    with loaded.model_on_device(max_resident_bytes=MB):
        assert loaded.resident_weight_bytes == 0 and registry.wants_anything_on(device)
        assert loaded.hold_resident_bytes(MB - 1) == 0
        assert not registry.wants_anything_on(device)


def test_a_corrective_trim_releases_allocator_blocks_only_after_a_positive_move(cache, monkeypatch):
    cache.put("m", _layers(), execution_device=torch.device("meta"))
    entry = cache.get("m")
    releases = []
    monkeypatch.setattr(
        memory_manager.TorchDevice, "empty_cache", lambda: releases.append(entry.cached_model.cur_vram_bytes())
    )
    for bound in [2 * MB, MB, MB]:
        assert cache.lock(entry, None, max_resident_bytes=bound)
        assert entry.cached_model.cur_vram_bytes() == bound
        cache.unlock(entry)
    assert releases == [MB]


def test_partial_loading_disabled_still_loads_all_weights_for_a_zero_target(cache):
    cache._enable_partial_loading = False
    model = _layers()
    cache.put("m", model, execution_device=torch.device("meta"))
    loaded = LoadedModelWithoutConfig(cache.get("m"), cache)
    with loaded.model_on_device(max_resident_bytes=0):
        assert all(layer.weight.is_meta for layer in model)
    assert cache.locks_held() == 0


def test_targeted_pin_failure_releases_the_lock_and_retries(cache, monkeypatch, fake_streaming):
    registry, runtime = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", MB)
    device = torch.device("meta")
    cache.put("m", _layers(), execution_device=device)
    loaded = LoadedModelWithoutConfig(cache.get("m"), cache)

    def interrupt(ptr, nbytes):
        raise RuntimeError("registration canceled")

    with monkeypatch.context() as failed:
        failed.setattr(runtime, "register", interrupt)
        with pytest.raises(RuntimeError, match="registration canceled"):
            with loaded.model_on_device(max_resident_bytes=2 * MB):
                pytest.fail("A failed registration reached the forward")
    assert cache.locks_held() == 0 and not registry.wants_anything_on(device)
    with loaded.model_on_device(max_resident_bytes=2 * MB):
        assert loaded.resident_weight_bytes == MB
        assert registry.wants_anything_on(device)


@pytest.mark.parametrize("first_exit", ["ram", "device"])
def test_ram_and_device_holders_can_exit_in_either_order(cache, first_exit):
    cache.put("m", _layers(), execution_device=torch.device("meta"))
    loaded = LoadedModelWithoutConfig(cache.get("m"), cache)
    with ExitStack() as ram, ExitStack() as device:
        ram.enter_context(loaded.model_in_ram())
        device.enter_context(loaded.model_on_device(max_resident_bytes=MB))
        assert loaded.resident_weight_bytes == MB
        if first_exit == "ram":
            ram.close()
        else:
            device.close()
        with loaded.model_on_device():
            assert loaded.resident_weight_bytes == (MB if first_exit == "ram" else 4 * MB)
    assert cache.locks_held() == 0


def test_paced_continuation_preserves_a_device_holder_that_entered_between_passes(cache):
    cache.put("m", _layers(), execution_device=torch.device("meta"))
    entry = cache.get("m")
    assert not cache.lock(entry, None, max_move_bytes=MB)
    assert entry.cached_model.cur_vram_bytes() == MB
    assert cache.lock(entry, None, max_resident_bytes=MB)
    assert cache.continue_lock(entry, None, max_move_bytes=MB)
    assert entry.cached_model.cur_vram_bytes() == MB
    cache.unlock(entry)
    cache.unlock(entry)
    assert cache.lock(entry, None)
    assert entry.cached_model.cur_vram_bytes() == 4 * MB
    cache.unlock(entry)
