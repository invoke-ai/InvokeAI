"""An explicit residency target limits optional weights independently of admission and pacing."""

import gc
import threading
import weakref
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModel, LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import GB, MB, ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.util import devices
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


@pytest.mark.parametrize(("base", "expected"), [(None, 4), (MB, 4), (5 * MB, 6)])
def test_extra_memory_is_above_the_working_floor_and_separate_from_the_system_reserve(cache, base, expected):
    cache.memory_manager._execution_device_working_mem_gb = 3 / 1024
    cache.memory_manager._reserve_vram_gb = 1 / 1024
    cache.put("m", _layers(), execution_device=torch.device("meta"))
    handle = LoadedModelWithoutConfig(cache.get("m"), cache)
    working = handle.working_memory_with_extra(MB, working_mem_bytes=base)
    assert working == expected * MB

    # The device reserve is separate and is applied only once, at the lock.
    cache.memory_manager._max_vram_cache_size_gb = (expected + 2) / 1024
    with handle.model_on_device(working_mem_bytes=working, max_resident_bytes=3 * MB):
        assert handle.resident_weight_bytes == MB


def test_full_residency_preflight_counts_warm_weights_without_reclaiming_them(cache, monkeypatch):
    cache.put("optional", _layers(), execution_device=torch.device("meta"))
    entry = cache.get("optional")
    handle = LoadedModelWithoutConfig(entry, cache)
    with handle.model_on_device(max_resident_bytes=2 * MB):
        assert not handle.is_fully_resident
    monkeypatch.setattr(cache, "_execution_device", torch.device("meta"))

    # The target is the only evictable model. Counting its own resident half as
    # available would wrongly admit it with just three MiB of physical capacity.
    capacity = 3 * MB

    def available(device):
        assert cache._lock._is_owned()
        return capacity

    monkeypatch.setattr(memory_manager.TorchDevice, "memory_available_to_process", available)
    assert not handle.prepare_full_residency(working_mem_bytes=0)
    assert handle.resident_weight_bytes == 2 * MB
    assert cache.locks_held() == 0

    capacity = 5 * MB
    assert handle.prepare_full_residency(working_mem_bytes=MB)
    with handle.model_on_device(working_mem_bytes=MB):
        assert handle.is_fully_resident
    capacity = 0
    assert handle.prepare_full_residency(working_mem_bytes=MB)


def test_full_residency_preflight_checks_physical_room_but_the_lock_applies_the_cache_cap(cache, monkeypatch):
    cache.put("optional", _layers(), execution_device=torch.device("meta"))
    handle = LoadedModelWithoutConfig(cache.get("optional"), cache)
    monkeypatch.setattr(cache, "_execution_device", torch.device("meta"))
    monkeypatch.setattr(memory_manager.TorchDevice, "memory_available_to_process", lambda _: 5 * MB)
    cache.memory_manager._max_vram_cache_size_gb = 1 / 1024
    assert handle.prepare_full_residency(working_mem_bytes=MB)
    with handle.model_on_device(working_mem_bytes=MB):
        assert not handle.is_fully_resident
    assert cache.locks_held() == 0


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


def test_a_shared_device_lock_does_not_unload_the_weights_another_holder_is_using(cache):
    model = _layers()
    cache.put("m", model, execution_device=torch.device("meta"))
    entry = cache.get("m")
    assert cache.lock(entry, None)
    # The 64 MiB cache cap leaves -1 MiB after 4 MiB of weights and a 61 MiB
    # working-memory request on the second, shared lock.
    assert cache.lock(entry, 61 * MB)
    try:
        assert entry.has_multiple_device_locks
        assert all(parameter.is_meta for parameter in model.parameters())
    finally:
        cache.unlock(entry)
        cache.unlock(entry)


def test_an_explicit_residency_hold_does_not_trim_weights_another_holder_uses(cache):
    model = _layers()
    cache.put("m", model, execution_device=torch.device("meta"))
    entry = cache.get("m")
    loaded = LoadedModelWithoutConfig(entry, cache)
    with loaded.model_on_device():
        assert cache.lock(entry, None)
        try:
            assert entry.has_multiple_device_locks
            assert loaded.hold_resident_bytes(0) == 0
            assert all(parameter.is_meta for parameter in model.parameters())
        finally:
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
    cache.memory_manager._enable_partial_loading = False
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


def _preference_handle(cache, monkeypatch, *, device="cuda:1", partial=True):
    """Real cache and handle. Only the physical device and the size of the checkpoint are synthetic."""
    cache.memory_manager._enable_partial_loading = partial
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda device: device.type == "cuda")
    cache.put("component", torch.nn.Linear(4, 4), execution_device=torch.device(device))
    entry = cache.get("component")
    monkeypatch.setattr(entry.cached_model, "total_bytes", lambda: 87 * GB // 10)
    return LoadedModel(None, entry, cache)


@pytest.mark.parametrize(
    "device,integrated,total,partial,expected",
    [
        ("cpu", False, 24, False, None),
        ("meta", False, 24, True, None),
        ("cuda:1", False, 2, True, None),
        ("cuda:1", False, 1, True, None),
        ("cuda:1", False, 12, True, 2 * GB),
        ("cuda:1", False, 12, False, 2 * GB),
        ("cuda:1", True, 1, True, 2 * GB),
    ],
)
def test_residency_target_preserves_preference_and_unsupported_device_bypass(
    cache, monkeypatch, device, integrated, total, partial, expected
):
    loaded = _preference_handle(cache, monkeypatch, device=device, partial=partial)
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda device: integrated)

    def properties(queried):
        assert queried == torch.device("cuda:1") and not integrated
        return SimpleNamespace(total_memory=total * GB)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert loaded.residency_target(2 * GB) == expected


@pytest.mark.parametrize(
    "total,companion,estimate,expected",
    [
        (24, 9, 5, 7 * GB),
        (32, 17, 5, 7 * GB),  # Asymmetric pair.
        (24, 9, 2, 7 * GB),  # Configured 5 GiB floor.
        (24, 9, 8, 4 * GB),
        (16, 9, 5, 2 * GB),  # Minimum working set.
        (26, 9, 5, None),
        (48, 9, 5, None),
    ],
)
def test_companion_residency_target_on_dedicated_device(cache, monkeypatch, total, companion, estimate, expected):
    loaded = _preference_handle(cache, monkeypatch)
    cache.memory_manager._max_vram_cache_size_gb = None
    cache.memory_manager._execution_device_working_mem_gb = 5

    def memory_info(device):
        assert device == torch.device("cuda:1")
        return GB, total * GB

    monkeypatch.setattr(torch.cuda, "mem_get_info", memory_info)
    target = loaded.companion_residency_target(
        companion_bytes=companion * GB,
        working_mem_bytes=estimate * GB,
        leave_free_bytes=3 * GB,
        minimum_bytes=2 * GB,
    )
    assert (target.max_resident_bytes if target is not None else None) == expected


@pytest.mark.parametrize(
    "resident,headroom,expected",
    [
        (0, 14 * GB, 6 * GB),
        (8 * GB, 6 * GB, 6 * GB),
        (8 * GB, 9 * GB, None),
        (87 * GB // 10, 8 * GB, None),
        (0, 4 * GB, 2 * GB),
    ],
)
def test_companion_residency_target_uses_shared_headroom_plus_resident_weights(
    cache, monkeypatch, resident, headroom, expected
):
    loaded = _preference_handle(cache, monkeypatch)
    cache.memory_manager._max_vram_cache_size_gb = None
    monkeypatch.setattr(cache.get("component").cached_model, "cur_vram_bytes", lambda: resident)
    patch_integrated_cuda(monkeypatch, host_available=headroom, device_total_bytes=128 * GB)
    target = loaded.companion_residency_target(
        companion_bytes=17 * GB, working_mem_bytes=5 * GB, leave_free_bytes=3 * GB, minimum_bytes=2 * GB
    )
    assert (target.max_resident_bytes if target is not None else None) == expected


@pytest.mark.parametrize("platform,cuda_room,expected", [("linux", 15, 4), ("win32", 15, 4), ("win32", 11, 3)])
def test_companion_residency_target_accounts_for_pending_pins_only_in_the_host_pool(
    cache, monkeypatch, fake_streaming, platform, cuda_room, expected
):
    loaded = _preference_handle(cache, monkeypatch)
    cache.memory_manager._max_vram_cache_size_gb = None
    patch_integrated_cuda(monkeypatch, platform=platform, host_available=14 * GB)
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 14 * GB)

    def memory_info(device):
        assert device == torch.device("cuda:1")
        return cuda_room * GB, 32 * GB

    monkeypatch.setattr(memory_manager.TorchDevice, "cuda_mem_get_info", memory_info)
    registry, _ = fake_streaming
    registry._host_reserved_bytes = 2 * GB
    # The 12 GiB host/commit limit and the Windows CUDA pool are independent.
    target = loaded.companion_residency_target(
        companion_bytes=17 * GB, working_mem_bytes=5 * GB, leave_free_bytes=3 * GB, minimum_bytes=2 * GB
    )
    assert (target.max_resident_bytes if target is not None else None) == expected * GB


@pytest.mark.parametrize("device,partial,cap", [("cuda", True, 16), ("cuda", False, None), ("cpu", False, None)])
def test_companion_residency_target_leaves_explicit_caps_and_whole_models_alone(
    cache, monkeypatch, device, partial, cap
):
    loaded = _preference_handle(cache, monkeypatch, device=device, partial=partial)
    cache.memory_manager._max_vram_cache_size_gb = cap
    assert (
        loaded.companion_residency_target(
            companion_bytes=17 * GB, working_mem_bytes=5 * GB, leave_free_bytes=3 * GB, minimum_bytes=2 * GB
        )
        is None
    )


def _outgoing(cache):
    # Raw LayerNorm weights are required even when optional layers stream. A switch
    # must return them as well, but only after every holder has finished with them.
    model = torch.nn.Sequential(torch.nn.LayerNorm(16), torch.nn.Linear(16, 16))
    cache.put("outgoing", model, execution_device=torch.device("meta"))
    loaded = LoadedModel(None, cache.get("outgoing"), cache)
    with loaded.model_on_device():
        assert all(p.is_meta for p in model.parameters())
    return loaded


def test_prepare_for_switch_releases_idle_weights_and_flushes_before_the_first_load(cache, monkeypatch):
    outgoing = _outgoing(cache)
    released = []
    switch_thread = threading.current_thread()

    def release():
        # A deferred worker can also release the process-wide pool during this test.
        if threading.current_thread() is switch_thread:
            released.append(outgoing.resident_weight_bytes)

    monkeypatch.setattr(memory_manager.TorchDevice, "empty_cache", release)
    LoadedModel.prepare_for_switch(None)
    LoadedModel.prepare_for_switch(outgoing)
    assert released == [outgoing.weight_bytes, 0]
    assert cache.get("outgoing").cached_model.model is outgoing.model
    assert all(p.device.type == "cpu" for p in outgoing.model.parameters())


def test_prepare_for_switch_preserves_a_colocked_or_claimed_record(cache):
    outgoing = _outgoing(cache)
    other = LoadedModel(None, cache.get("outgoing"), cache)
    with other.model_on_device():
        with outgoing.model_on_device():
            pass
        LoadedModel.prepare_for_switch(outgoing)
        assert all(p.is_meta for p in other.model.parameters())
    _, claim = cache.get_with_first_use_claim("outgoing")
    assert claim is not None
    try:
        LoadedModel.prepare_for_switch(outgoing)
        assert all(p.is_meta for p in other.model.parameters())
    finally:
        claim.release()
    LoadedModel.prepare_for_switch(outgoing)
    assert all(p.device.type == "cpu" for p in other.model.parameters())


def test_prepare_for_switch_releases_the_detached_record_and_preserves_the_replacement(cache):
    outgoing = _outgoing(cache)
    cache.drop_model("outgoing")
    replacement = _outgoing(cache)
    LoadedModel.prepare_for_switch(outgoing)
    assert all(p.device.type == "cpu" for p in outgoing.model.parameters())
    assert all(p.is_meta for p in replacement.model.parameters())


def test_prepare_for_switch_drops_a_failed_transfer_without_retaining_the_handle(cache, monkeypatch):
    outgoing = _outgoing(cache)
    model_ref = weakref.ref(outgoing.model)

    def failed_transfer(*args, **kwargs):
        raise RuntimeError("failed transfer")

    monkeypatch.setattr(CachedModelWithPartialLoad, "partial_unload_from_vram", failed_transfer)
    LoadedModel.prepare_for_switch(outgoing)
    assert "outgoing" not in cache.cached_model_keys()
    del outgoing
    gc.collect()
    assert model_ref() is None


@pytest.mark.parametrize(
    "warm,companion,desktop,system_reserve,expected_idle,expected_second,expected_free",
    [
        (0, True, 1, 0, 0, 7, 2),  # One of the three system MiB is already occupied.
        (7, True, 1, 0, 0, 7, 2),  # An at-target re-lock still needs headroom.
        (9, True, 1, 0, 0, 7, 2),  # Trim the warm excess before admitting the companion.
        (0, True, 1, 2, 0, 7, 2),  # The configured reserve already protects those bytes.
        (0, True, 3, 0, 0, 7, 0),  # The desktop already occupies the whole share.
        (0, True, 4, 0, 0, 6, 0),  # Physical room can fund less than the preference.
        (0, False, 1, 0, 2, 7, 0),  # An ordinary ceiling deliberately spares idle peers.
    ],
)
def test_companion_admission_keeps_the_system_share_clear_of_idle_models(
    cache, monkeypatch, warm, companion, desktop, system_reserve, expected_idle, expected_second, expected_free
):
    """24 MiB device, two 9 MiB models, a 5 MiB forward and a 3 MiB system share."""

    def handle(key, count):
        layers = torch.nn.Sequential(*(torch.nn.Linear(512, 512, bias=False) for _ in range(count)))
        cache.put(key, layers, execution_device=torch.device("meta"))
        return LoadedModel(None, cache.get(key), cache)

    idle, first, second = handle("encoder", 4), handle("first", 9), handle("second", 9)
    with idle.model_on_device():
        pass
    if warm:
        with second.model_on_device(max_resident_bytes=warm * MB):
            pass
    with first.model_on_device(working_mem_bytes=5 * MB):
        # Start the pressure after setup, so even the warm case begins with a resident encoder.
        cache.memory_manager._max_vram_cache_size_gb = None
        cache.memory_manager._reserve_vram_gb = system_reserve / 1024
        capacity = (24 - desktop) * MB
        monkeypatch.setattr(memory_manager.TorchDevice, "memory_available_to_process", lambda device: capacity)
        # Select CUDA policy while using real partial-load CPU/meta transfers.
        with monkeypatch.context() as simulated:
            simulated.setattr(cache.get("second").cached_model, "_compute_device", torch.device("cuda:1"))
            simulated.setattr(memory_manager.TorchDevice, "cuda_mem_get_info", lambda device: (0, 24 * MB))
            target = second.companion_residency_target(
                companion_bytes=first.weight_bytes,
                working_mem_bytes=5 * MB,
                leave_free_bytes=3 * MB,
                minimum_bytes=2 * MB,
            )
        with second.model_on_device(working_mem_bytes=5 * MB, max_resident_bytes=target if companion else 7 * MB):
            assert idle.resident_weight_bytes == expected_idle * MB
            assert first.resident_weight_bytes == 9 * MB
            assert second.resident_weight_bytes == expected_second * MB
            assert capacity - cache.memory_manager._get_vram_in_use() - 5 * MB == expected_free * MB
