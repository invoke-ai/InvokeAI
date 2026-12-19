"""`ModelCache.offload_models_from_vram_except`: what an architecture switch moves out of VRAM, and what it keeps.

The entries stay cached (in RAM); locked entries and every submodel of a kept model stay where they are.
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.util.devices import EmptyCacheOutcome
from tests.backend.model_manager.conftest import patch_integrated_cuda

MB = 2**20
MODULE = "invokeai.backend.model_manager.load.model_cache.memory_manager"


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


@pytest.fixture
def moved(cache: ModelCache):
    """Record which entries the cache moves to RAM. A CPU cache stands in for a GPU one: it reports its entries as
    resident and its device as having dedicated VRAM, but nothing really moves."""
    keys: list[str] = []

    def move(cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        assert vram_bytes_to_free is None, "explicit offloads must request the whole model"
        keys.append(cache_entry.key)
        return cache_entry.cached_model.total_bytes()

    with (
        patch.object(cache, "_execution_device", torch.device("cuda")),
        patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=move),
        patch(f"{MODULE}.device_has_dedicated_vram", return_value=True),
        patch(f"{MODULE}.TorchDevice.empty_cache", return_value=EmptyCacheOutcome.RAN) as empty_cache,
    ):
        yield keys, empty_cache


def _put(cache: ModelCache, key: str, mb: int, in_vram: bool = True) -> None:
    cache.put(key, torch.nn.Linear(mb * MB // 4, 1, bias=False))
    cached_model = cache._cached_models[key].cached_model
    vram = cached_model.total_bytes() if in_vram else 0
    cached_model.cur_vram_bytes = lambda: vram  # type: ignore[method-assign]


def test_models_the_session_does_not_name_move_to_ram_and_stay_cached(cache: ModelCache, moved):
    keys, empty_cache = moved
    _put(cache, "flux:transformer", 8)
    _put(cache, "flux:vae", 1)
    _put(cache, "qwen3:text_encoder", 4)  # shared with the next session
    _put(cache, "zimage:transformer", 2)
    _put(cache, r"D:\models\upscaler.safetensors", 1)  # loaded by path, names no model key

    freed = cache.offload_models_from_vram_except({"zimage", "qwen3"})

    assert sorted(keys) == sorted(["flux:transformer", "flux:vae", r"D:\models\upscaler.safetensors"])
    assert freed == 10 * MB
    assert len(cache._cached_models) == 5
    empty_cache.assert_called_once()


def test_locked_entries_stay(cache: ModelCache, moved):
    keys, _ = moved
    _put(cache, "flux:transformer", 8)
    _put(cache, "borrowed:text_encoder", 4)
    cache._cached_models["borrowed:text_encoder"].lock()

    cache.offload_models_from_vram_except(set())

    assert keys == ["flux:transformer"]


def test_entries_already_in_ram_are_not_moved_again(cache: ModelCache, moved):
    keys, empty_cache = moved
    _put(cache, "flux:transformer", 8, in_vram=False)

    assert cache.offload_models_from_vram_except(set()) == 0
    assert keys == []
    empty_cache.assert_not_called()


def test_nothing_to_move_spends_no_empty_cache(cache: ModelCache, moved):
    keys, empty_cache = moved
    _put(cache, "zimage:transformer", 2)

    assert cache.offload_models_from_vram_except({"zimage"}) == 0
    assert keys == []
    empty_cache.assert_not_called()


def test_offload_model_from_vram_still_moves_one_model_with_its_submodels(cache: ModelCache, moved):
    keys, _ = moved
    _put(cache, "flux", 1)
    _put(cache, "flux:vae", 1)
    _put(cache, "fluxier:vae", 1)  # shares the prefix text, not the key

    cache.offload_model_from_vram("flux")

    assert sorted(keys) == ["flux", "flux:vae"]


@pytest.fixture
def partial_cache(cache: ModelCache, monkeypatch: pytest.MonkeyPatch) -> ModelCache:
    patch_integrated_cuda(monkeypatch, cache=cache, host_available=8 * 1024**3)
    monkeypatch.setattr(cache.memory_manager, "_enable_partial_loading", True)
    return cache


def _put_partial_model(cache: ModelCache) -> torch.nn.Module:
    model = torch.nn.Module()
    model.register_buffer("weight", torch.ones(4))
    cache.put("m", model)
    return model


def test_explicit_offload_returns_foreign_only_weights_without_local_credit(partial_cache: ModelCache):
    from torch._subclasses.fake_tensor import FakeTensorMode

    model = _put_partial_model(partial_cache)
    with FakeTensorMode():
        model.weight = torch.empty(4, device="cuda:1")

    assert partial_cache.offload_model_from_vram("m") == 0
    assert model.weight.device.type == "cpu"


def test_lock_and_trim_count_a_weight_reloaded_from_another_gpu_once(partial_cache: ModelCache):
    from torch._subclasses.fake_tensor import FakeTensorMode

    model = _put_partial_model(partial_cache)
    entry = partial_cache._cached_models["m"]
    with FakeTensorMode():
        model.weight = torch.empty(4, device="cuda:0")
        assert entry.cached_model.cur_vram_bytes() == 16
        model.weight = model.weight.to("cuda:1")

        assert partial_cache.lock(entry, None)
        try:
            assert model.weight.device == torch.device("cuda:0")
            resident = entry.cached_model.cur_vram_bytes()
        finally:
            partial_cache.unlock(entry)
        assert partial_cache.unload_model_from_vram(entry, 16) == 16
        assert model.weight.device.type == "cpu"
        assert (resident, entry.cached_model.cur_vram_bytes()) == (16, 0)


def test_lock_and_trim_ignore_buffers_registered_after_caching(partial_cache: ModelCache):
    from torch._subclasses.fake_tensor import FakeTensorMode

    model = _put_partial_model(partial_cache)
    entry = partial_cache._cached_models["m"]
    cpu_buffer = torch.arange(8)
    with FakeTensorMode():
        model.weight = torch.empty(4, device="cuda:0")
        assert entry.cached_model.cur_vram_bytes() == 16
        device_buffer = torch.empty(8, device="cuda:0")
    model.register_buffer("added_on_device", device_buffer)
    model.register_buffer("added_on_cpu", cpu_buffer)

    assert partial_cache.lock(entry, None)
    try:
        assert entry.cached_model.cur_vram_bytes() == entry.cached_model.total_bytes() == 16
    finally:
        partial_cache.unlock(entry)
    assert partial_cache.unload_model_from_vram(entry, 32) == 16
    assert entry.cached_model.cur_vram_bytes() == 0

    assert model.added_on_device.untyped_storage() is device_buffer.untyped_storage()
    assert model.added_on_cpu.untyped_storage() is cpu_buffer.untyped_storage()
    torch.testing.assert_close(model.weight, torch.ones(4))


def test_first_lock_after_external_move_fills_the_residency_target(partial_cache: ModelCache):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        model = torch.nn.Sequential(*(torch.nn.Linear(2, 2, bias=False) for _ in range(3)))
        partial_cache.put("m", model)
        entry = partial_cache._cached_models["m"]
        model[0].weight = torch.nn.Parameter(torch.empty(2, 2, device="cuda:0"), requires_grad=False)
        assert entry.cached_model.cur_vram_bytes() == 16
        model[0].weight = torch.nn.Parameter(model[0].weight.to("cuda:1"), requires_grad=False)

        assert partial_cache.lock(entry, None, max_resident_bytes=16)
        try:
            assert sum(layer.weight.device == torch.device("cuda:0") for layer in model) == 1
            assert entry.cached_model.cur_vram_bytes() == 16
        finally:
            partial_cache.unlock(entry)


@pytest.mark.parametrize("local", [None, "a", "b"])
@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_lock_reuses_one_storage_for_split_tied_buffers(
    partial_cache: ModelCache, monkeypatch: pytest.MonkeyPatch, local: str | None, keep_ram_copy: bool
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(partial_cache.memory_manager, "_keep_ram_copy_of_weights", keep_ram_copy)
    model = torch.nn.Module()
    model.register_buffer("a", torch.ones(4))
    model.register_buffer("b", model.a)
    partial_cache.put("m", model)
    entry = partial_cache._cached_models["m"]
    assert isinstance(entry.cached_model, CachedModelWithPartialLoad)
    with FakeTensorMode():
        model.a = model.b = torch.empty(4, device="cuda:0")
        assert entry.cached_model.cur_vram_bytes() == 16
        original = model.a.untyped_storage()
        if local != "a":
            model.a = model.a.to("cuda:1")
        if local != "b":
            model.b = model.b.to("cuda:1")

        assert entry.cached_model.required_weight_bytes_to_load() == (16 if local is None else 0)
        assert partial_cache.lock(entry, None, max_resident_bytes=16)
        try:
            assert model.a.device == model.b.device == torch.device("cuda:0")
            assert model.a.untyped_storage() is model.b.untyped_storage()
            if local is not None:
                assert model.a.untyped_storage() is original
            assert entry.cached_model.cur_vram_bytes() == 16
        finally:
            partial_cache.unlock(entry)


def test_switch_checks_host_room_for_all_gpus_before_offloading_any_weight(
    cache: ModelCache, monkeypatch: pytest.MonkeyPatch
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    available = 8 * 1024**3
    patch_integrated_cuda(monkeypatch, cache=cache, host_available=lambda: available)
    monkeypatch.setattr(cache.memory_manager, "_enable_partial_loading", True)
    monkeypatch.setattr(cache.memory_manager, "_keep_ram_copy_of_weights", False)
    model = torch.nn.Module()
    model.register_buffer("local", torch.ones(4))
    model.register_buffer("foreign", torch.ones(8))
    cache.put("m", model)
    entry = cache._cached_models["m"]
    entry.awaiting_first_use = False
    with FakeTensorMode():
        model.local = torch.empty(4, device="cuda:0")
        model.foreign = torch.empty(8, device="cuda:1")

        available = 47
        cache.release_for_switch(entry)
        assert model.local.device == torch.device("cuda:0")
        assert model.foreign.device == torch.device("cuda:1")
        assert cache._cached_models["m"] is entry

        available = 48
        cache.release_for_switch(entry)
        assert model.local.device.type == model.foreign.device.type == "cpu"


def test_integrated_cuda_without_ram_copy_skips_single_model_offload(cache: ModelCache):
    _put(cache, "flux", 1)
    with (
        patch.object(cache, "_execution_device", torch.device("cuda:0")),
        patch.object(cache.memory_manager, "_keep_ram_copy_of_weights", False),
        patch(f"{MODULE}.device_has_dedicated_vram", return_value=False),
        patch(f"{MODULE}.device_is_integrated_cuda", return_value=True),
        patch.object(cache.memory_manager, "_move_model_to_ram", return_value=MB) as move,
    ):
        assert cache.offload_model_from_vram("flux") == 0
    move.assert_not_called()


def test_integrated_cuda_with_ram_copy_still_offloads_single_model(cache: ModelCache):
    _put(cache, "flux", 1)
    with (
        patch.object(cache, "_execution_device", torch.device("cuda:0")),
        patch(f"{MODULE}.device_has_dedicated_vram", return_value=False),
        patch(f"{MODULE}.device_is_integrated_cuda", return_value=True),
        patch.object(cache.memory_manager, "_move_model_to_ram", return_value=MB) as move,
    ):
        assert cache.offload_model_from_vram("flux") == MB
    move.assert_called_once()


@pytest.mark.parametrize("device", ["cpu", "xpu:2"])
def test_a_device_whose_vram_is_system_ram_moves_nothing(cache: ModelCache, device: str):
    """CPU and integrated XPU: moving a model "to RAM" would copy it within the same memory."""
    _put(cache, "flux:transformer", 1)
    with (
        patch.object(cache, "_execution_device", torch.device(device)),
        patch("invokeai.backend.util.devices.xpu_device_is_integrated", return_value=True),
        patch.object(cache.memory_manager, "_move_model_to_ram", return_value=MB) as move,
        patch(f"{MODULE}.TorchDevice.empty_cache", return_value=EmptyCacheOutcome.RAN),
    ):
        assert cache.offload_models_from_vram_except(set()) == 0
    move.assert_not_called()


@pytest.mark.parametrize("offload", ["architecture_switch", "clear_vram"])
def test_mps_bulk_offload_does_not_move_weights_between_shared_memory_regions(cache: ModelCache, offload: str):
    _put(cache, "flux:transformer", 1)
    with (
        patch.object(cache, "_execution_device", torch.device("mps")),
        patch(f"{MODULE}.device_has_dedicated_vram", return_value=False),
        patch(f"{MODULE}.device_is_integrated_cuda", return_value=False),
        patch.object(cache.memory_manager, "_move_model_to_ram", return_value=MB) as move,
    ):
        if offload == "architecture_switch":
            assert cache.offload_models_from_vram_except(set()) == 0
        else:
            assert cache.offload_unlocked_models_from_vram() == 0
    move.assert_not_called()


@pytest.mark.parametrize("offload", ["architecture_switch", "clear_vram"])
@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_integrated_cuda_bulk_offload_obeys_ram_copy_setting(cache: ModelCache, offload: str, keep_ram_copy: bool):
    _put(cache, "flux:transformer", 1)
    with (
        patch.object(cache, "_execution_device", torch.device("cuda:0")),
        patch.object(cache.memory_manager, "_keep_ram_copy_of_weights", keep_ram_copy),
        patch(f"{MODULE}.device_has_dedicated_vram", return_value=False),
        patch(f"{MODULE}.device_is_integrated_cuda", return_value=True),
        patch.object(cache.memory_manager, "_move_model_to_ram", return_value=MB) as move,
        patch(f"{MODULE}.TorchDevice.empty_cache", return_value=EmptyCacheOutcome.RAN),
    ):
        freed = (
            cache.offload_models_from_vram_except(set())
            if offload == "architecture_switch"
            else cache.offload_unlocked_models_from_vram()
        )

    assert freed == (MB if keep_ram_copy else 0)
    assert move.called is keep_ram_copy


def test_a_calibration_offload_moves_every_other_unlocked_entry_out_whole(cache: ModelCache, moved):
    """`offload_unlocked_models_from_vram` keeps exact cache keys: the VAE being locked stays, its UNet sibling goes,
    and each entry is asked to free all its bytes, so none is split."""
    keys, empty_cache = moved
    _put(cache, "sdxl:unet", 8)
    _put(cache, "sdxl:text_encoder_2", 2)
    _put(cache, "sdxl:vae", 1)
    _put(cache, "controlnet", 1)
    cache._cached_models["controlnet"].lock()

    freed = cache.offload_unlocked_models_from_vram(keep_cache_keys=("sdxl:vae",))

    assert sorted(keys) == ["sdxl:text_encoder_2", "sdxl:unet"]
    assert freed == 10 * MB and len(cache._cached_models) == 4
    empty_cache.assert_called_once()
