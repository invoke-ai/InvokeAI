"""The last `ModelCache.unlock` returns weights a holder cast in place to the dtypes the cache counts them in.

The SD VAE nodes cast the cached VAE to the dtype they run, fp16 to fp32 for an upcast, and the cast reaches the weights
on the CPU as well as those on the compute device. The cache counts every weight in the dtype it was cached with, so a
weight left in fp32 holds more than the cache charges: the next load moves it into VRAM past the room the cache made,
and the next decode's estimate, reading an fp32 VAE, reserves nothing for its upcast.

Partial loading runs on dedicated VRAM only. The meta device stands in for it here so the tests run on any machine: it
keeps every tensor's dtype and size but no data, so values are compared wherever a weight holds data.
"""

import logging
import threading
from unittest.mock import MagicMock, patch

import accelerate
import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import counted_dtypes, memory_manager
from invokeai.backend.model_manager.load.model_cache.cache_stats import CacheStats
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.counted_dtypes import LossyCastError, cast_back_to_counted_dtype
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.util.calc_tensor_size import calc_tensor_size
from tests.backend.model_manager.load.model_cache.cached_model.utils import TiedWeightsModule

devices = pytest.mark.parametrize(
    "device",
    [
        "meta",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")),
    ],
)
keep_ram_copy = pytest.mark.parametrize("keep_ram_copy", [True, False])
partial_loading = pytest.mark.parametrize("partial_loading", [True, False], ids=["partial", "full"])


def _upcast(model: torch.nn.Module) -> None:
    model.to(dtype=torch.float32)


def _upcast_and_back(model: torch.nn.Module) -> None:
    """Two holders of one lock running the VAE in different dtypes: the weights are in their counted dtype again, but
    each one cast its own copy."""
    model.to(dtype=torch.float32)
    model.to(dtype=torch.float16)


def _narrow(model: torch.nn.Module) -> None:
    """A holder that runs the fp16-counted VAE in bf16: the weights keep bf16's rounding unless they come back from the
    RAM copy. Only a model with a RAM copy can be restored from it."""
    model.to(dtype=torch.bfloat16)


casts = pytest.mark.parametrize(
    "cast", [_upcast, _upcast_and_back, _narrow], ids=["upcast", "upcast-and-back", "narrow"]
)


def _needs_ram_copy(cast, keep_ram_copy: bool) -> None:
    if cast is _narrow and not keep_ram_copy:
        pytest.skip("a narrowing cast is undone from the RAM copy; without one the model is dropped (tested apart)")


@pytest.fixture
def make_cache():
    caches: list[ModelCache] = []

    def make(
        keep_ram_copy: bool,
        enable_partial_loading: bool = True,
        shared_cpu_weights: SharedCpuWeightsStore | None = None,
        execution_device: str = "cpu",
    ) -> ModelCache:
        logger = MagicMock()
        logger.getEffectiveLevel.return_value = logging.INFO
        cache = ModelCache(
            execution_device_working_mem_gb=1.0,
            enable_partial_loading=enable_partial_loading,
            keep_ram_copy_of_weights=keep_ram_copy,
            execution_device=execution_device,
            storage_device="cpu",
            logger=logger,
            shared_cpu_weights=shared_cpu_weights,
        )
        caches.append(cache)
        return cache

    yield make
    for cache in caches:
        cache.shutdown()


def _put(cache: ModelCache, model: torch.nn.Module, partial_loading: bool):
    """Cache `model` and return its record: for partial loading on the meta stand-in for VRAM, else to run on the CPU."""
    if partial_loading:
        with patch.object(memory_manager, "device_has_dedicated_vram", return_value=True):
            cache.put("vae", model, execution_device=torch.device("meta"))
    else:
        cache.put("vae", model)
    record = cache.get("vae")
    assert isinstance(record.cached_model, CachedModelWithPartialLoad if partial_loading else CachedModelOnlyFullLoad)
    return record


def _bytes_on(model: torch.nn.Module, device_type: str) -> int:
    """The bytes the model's weights hold on a device, each storage once however many names share it. Storages are told
    apart by identity: the meta device has no data pointers to compare."""
    storages = {
        t.untyped_storage()._cdata: calc_tensor_size(t)
        for t in model.state_dict().values()
        if t.device.type == device_type
    }
    return sum(storages.values())


def _snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: t.clone() for key, t in model.state_dict().items() if t.device.type != "meta"}


def _is_tied(model: TiedWeightsModule) -> bool:
    return model.head.weight.untyped_storage()._cdata == model.embed.weight.untyped_storage()._cdata


def _assert_at_the_counted_state(
    model: TiedWeightsModule,
    cached_model: CachedModelWithPartialLoad | CachedModelOnlyFullLoad,
    device: str,
    snapshot: dict[str, torch.Tensor],
) -> None:
    """Every weight in the dtype the cache counts and at the value it was cached with, the tied matrix one tensor, the
    CPU weights the RAM copy when there is one, and the bytes on each device what the cache reports."""
    state_dict = model.state_dict()
    assert {t.dtype for t in state_dict.values()} == {torch.float16}
    for key, before in snapshot.items():
        if state_dict[key].device.type != "meta":
            assert torch.equal(state_dict[key].cpu(), before.cpu()), key
    assert _is_tied(model)
    cpu_state_dict = cached_model.get_cpu_state_dict()
    if cpu_state_dict is not None:
        for key, t in state_dict.items():
            if t.device.type == "cpu":
                assert t.data_ptr() == cpu_state_dict[key].data_ptr(), key
    on_device = _bytes_on(model, device) if device != "cpu" else 0
    assert on_device == cached_model.cur_vram_bytes()
    assert on_device + _bytes_on(model, "cpu") == cached_model.total_bytes()


@devices
@keep_ram_copy
@casts
def test_the_last_unlock_returns_a_partially_resident_model_to_its_counted_state(
    make_cache, device: str, keep_ram_copy: bool, cast
):
    """`Module.to(dtype)` can split the tied matrix while the weights are on both devices. On the last pin release, the
    cache restores each weight's counted dtype and reties the matrix; CPU weights share the RAM copy again when one
    exists. The VRAM count then matches the resident weights."""
    _needs_ram_copy(cast, keep_ram_copy)
    cache = make_cache(keep_ram_copy)
    model = TiedWeightsModule().to(torch.float16)
    with patch.object(memory_manager, "device_has_dedicated_vram", return_value=True):
        cache.put("vae", model, execution_device=torch.device(device))
    record = cache.get("vae")
    cached_model = record.cached_model
    assert isinstance(cached_model, CachedModelWithPartialLoad)
    # The untied linear on the device, the tied matrix on the CPU.
    cached_model.partial_load_to_vram(calc_tensor_size(model.linear.weight) + calc_tensor_size(model.linear.bias))
    cached_model.cur_vram_bytes()  # Counted now, as `lock()` counts it before it loads.
    placement = {key: t.device.type for key, t in model.state_dict().items()}
    snapshot = _snapshot(model)
    cache.lock_in_ram(record)
    cast(model)

    cache.unlock(record)

    assert {key: t.device.type for key, t in model.state_dict().items()} == placement
    _assert_at_the_counted_state(model, cached_model, device, snapshot)
    cached_model.partial_load_to_vram(cached_model.total_bytes())
    assert cached_model.cur_vram_bytes() == cached_model.total_bytes()
    _assert_at_the_counted_state(model, cached_model, device, snapshot)
    if device == "meta" and not keep_ram_copy:
        # Without a RAM copy an offload copies the weights off the device, and the meta device holds no data.
        return
    cached_model.partial_unload_from_vram(calc_tensor_size(model.linear.weight))
    assert model.embed.weight.device.type == "cpu" and model.linear.weight.device.type == device
    _assert_at_the_counted_state(model, cached_model, device, snapshot)


@devices
@keep_ram_copy
@casts
def test_the_last_unlock_returns_a_fully_loaded_model_to_its_counted_state(
    make_cache, device: str, keep_ram_copy: bool, cast
):
    _needs_ram_copy(cast, keep_ram_copy)
    cache = make_cache(keep_ram_copy, enable_partial_loading=False)
    model = TiedWeightsModule().to(torch.float16)
    cache.put("vae", model, execution_device=torch.device(device))
    record = cache.get("vae")
    cached_model = record.cached_model
    assert isinstance(cached_model, CachedModelOnlyFullLoad)
    snapshot = _snapshot(model)
    cached_model.full_load_to_vram()
    cache.lock_in_ram(record)
    cast(model)

    cache.unlock(record)

    _assert_at_the_counted_state(model, cached_model, device, snapshot)
    if device == "meta" and not keep_ram_copy:
        # Without a RAM copy an offload copies the weights off the device, and the meta device holds no data.
        return
    cached_model.full_unload_from_vram()
    _assert_at_the_counted_state(model, cached_model, device, snapshot)


@keep_ram_copy
@casts
def test_the_last_unlock_returns_a_cpu_only_model_to_its_counted_state(make_cache, keep_ram_copy: bool, cast):
    """A model that runs on the CPU is never moved, so nothing but the unlock would ever put it back."""
    _needs_ram_copy(cast, keep_ram_copy)
    cache = make_cache(keep_ram_copy)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading=False)
    snapshot = _snapshot(model)
    cache.lock(record, None)
    cast(model)

    cache.unlock(record)

    _assert_at_the_counted_state(model, record.cached_model, "cpu", snapshot)


def _resident_bytes(*state_dicts: dict[str, torch.Tensor]) -> int:
    """The bytes the tensors of `state_dicts` hold, each storage once however many names and dicts share it."""
    return sum(
        {t.untyped_storage().data_ptr(): calc_tensor_size(t) for sd in state_dicts for t in sd.values()}.values()
    )


@partial_loading
def test_a_cast_round_trip_leaves_a_tied_weight_adopted_from_another_device_one_tensor(
    make_cache, partial_loading: bool
):
    """The second device adopts the first device's RAM copy with `load_state_dict(assign=True)`, leaving each tied name
    as a separate `Parameter` over one tensor. A dtype cast can split that storage; the last pin release restores the
    counted dtype and points both names at one tensor, keeping resident bytes equal to the shared store's count."""
    store = SharedCpuWeightsStore()
    first = _put(
        make_cache(True, enable_partial_loading=partial_loading, shared_cpu_weights=store),
        TiedWeightsModule().to(torch.float16),
        partial_loading,
    )
    cache = make_cache(True, enable_partial_loading=partial_loading, shared_cpu_weights=store)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading)
    cpu_state_dict = record.cached_model.get_cpu_state_dict()
    # Adopted: the second model's weights are the first device's RAM copy, its tied names two `Parameter`s over it.
    assert cpu_state_dict is not None and cpu_state_dict is first.cached_model.get_cpu_state_dict()
    for key, t in model.state_dict().items():
        assert t.untyped_storage().data_ptr() == cpu_state_dict[key].untyped_storage().data_ptr(), key
    assert model.embed.weight is not model.head.weight and _is_tied(model)
    cache.lock_in_ram(record)
    _upcast_and_back(model)

    cache.unlock(record)

    assert cache.get("vae") is record
    assert {model.embed.weight.dtype, model.head.weight.dtype} == {torch.float16}
    assert (
        model.embed.weight.untyped_storage().data_ptr()
        == model.head.weight.untyped_storage().data_ptr()
        == cpu_state_dict["embed.weight"].untyped_storage().data_ptr()
    )
    assert _resident_bytes(model.state_dict(), cpu_state_dict) == store.total_bytes_in_use()
    assert store.total_bytes_in_use() == record.cached_model.total_bytes()


class _MixedDtypeModule(TiedWeightsModule):
    """Weights counted in two dtypes, and a persistent buffer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(64))


@partial_loading
def test_every_weight_returns_to_its_own_counted_dtype_buffers_included(make_cache, partial_loading: bool):
    cache = make_cache(keep_ram_copy=False, enable_partial_loading=partial_loading)
    model = _MixedDtypeModule().to(torch.float16)
    model.linear.to(torch.float32)
    counted = {key: t.dtype for key, t in model.state_dict().items()}
    record = _put(cache, model, partial_loading)
    if partial_loading:
        record.cached_model.partial_load_to_vram(
            calc_tensor_size(model.linear.weight) + calc_tensor_size(model.linear.bias)
        )
    cache.lock_in_ram(record)
    model.to(dtype=torch.float32)

    cache.unlock(record)

    assert {key: t.dtype for key, t in model.state_dict().items()} == counted


def test_a_model_cast_back_in_part_is_restored_in_full(make_cache):
    """The upcast encode casts the decoder's mid-block back to the VAE's dtype before it runs, so at the unlock some
    weights already hold their counted dtype and the rest do not."""
    cache = make_cache(keep_ram_copy=False)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading=True)
    cache.lock_in_ram(record)
    model.to(dtype=torch.float32)
    model.linear.to(torch.float16)

    cache.unlock(record)

    assert {t.dtype for t in model.state_dict().values()} == {torch.float16}
    assert _is_tied(model)


def test_an_inner_unlock_keeps_the_cast_an_outer_holder_runs_with(make_cache):
    cache = make_cache(keep_ram_copy=True)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading=False)
    cache.lock(record, None)
    model.to(dtype=torch.float32)
    cache.lock(record, None)

    cache.unlock(record)
    assert {p.dtype for p in model.parameters()} == {torch.float32}

    cache.unlock(record)
    assert {p.dtype for p in model.parameters()} == {torch.float16}


def test_a_paced_lock_failing_after_the_holders_unlock_returns_the_cast(make_cache, monkeypatch: pytest.MonkeyPatch):
    """A holder that unlocks while another lock is still streaming the model in leaves its cast to that lock. When a
    later pass of the stream fails, the failed lock releases the last pin, and the cast is returned there."""
    cache = make_cache(keep_ram_copy=False)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading=True)
    cache.lock_in_ram(record)
    model.to(dtype=torch.float32)
    # The stream's first pass stops at its cap, the next one fails.
    monkeypatch.setattr(
        cache.memory_manager, "load_locked_model", MagicMock(side_effect=[False, RuntimeError("stream failed")])
    )
    assert cache.lock(record, None, max_move_bytes=1) is False
    cache.unlock(record, ram_only=True)
    assert {t.dtype for t in model.state_dict().values()} == {torch.float32}

    with pytest.raises(RuntimeError, match="stream failed"):
        cache.continue_lock(record, None, max_move_bytes=1)

    assert not record.is_locked
    assert cache.get("vae") is record
    assert {t.dtype for t in model.state_dict().values()} == {torch.float16}
    assert _is_tied(model)


def test_a_record_evicted_as_stale_at_its_unlock_is_not_restored_first(make_cache, monkeypatch: pytest.MonkeyPatch):
    """Restoring a model the same unlock evicts would only allocate on its device outside any reservation."""
    cache = make_cache(keep_ram_copy=False)
    record = _put(cache, TiedWeightsModule().to(torch.float16), partial_loading=True)
    cache.lock_in_ram(record)
    record.cached_model.model.to(dtype=torch.float32)
    restore = MagicMock()
    monkeypatch.setattr(record.cached_model, "restore_counted_dtypes", restore)
    assert cache.drop_model("vae") == 0

    cache.unlock(record)

    restore.assert_not_called()
    with pytest.raises(IndexError):
        cache.get("vae")


@partial_loading
@keep_ram_copy
def test_a_restore_during_a_model_construction_keeps_real_weights(
    make_cache, partial_loading: bool, keep_ram_copy: bool
):
    """A construction on another thread routes every `register_parameter` to the meta device while it runs
    (`accelerate.init_empty_weights` patches it process-wide), and an unlock does not wait for one."""
    cache = make_cache(keep_ram_copy, enable_partial_loading=partial_loading)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading)
    cache.lock_in_ram(record)
    model.to(dtype=torch.float32)
    constructing, construction_done = threading.Event(), threading.Event()

    def construction() -> None:
        with accelerate.init_empty_weights():
            constructing.set()
            construction_done.wait(timeout=10)

    builder = threading.Thread(target=construction, daemon=True)
    builder.start()
    try:
        assert constructing.wait(timeout=10)
        cache.unlock(record)
    finally:
        construction_done.set()
        builder.join(timeout=10)

    assert {t.device.type for t in model.state_dict().values()} == {"cpu"}
    assert {t.dtype for t in model.state_dict().values()} == {torch.float16}
    assert _is_tied(model)


def test_a_restore_that_fails_drops_the_entry_and_lets_the_run_finish(make_cache, monkeypatch: pytest.MonkeyPatch):
    """Partly restored, the model no longer matches its counts, as after a failed move. The unlock runs in the `finally`
    of a run whose result is not saved yet, so it warns instead of raising."""
    cache = make_cache(keep_ram_copy=True)
    record = _put(cache, TiedWeightsModule().to(torch.float16), partial_loading=False)
    cache.lock(record, None)
    monkeypatch.setattr(record.cached_model, "restore_counted_dtypes", MagicMock(side_effect=RuntimeError("no room")))
    monkeypatch.setattr(cache, "_logger", MagicMock())

    cache.unlock(record)

    assert not record.is_locked
    cache._logger.warning.assert_called_once()
    with pytest.raises(IndexError):
        cache.get("vae")


def test_a_weight_cast_to_a_narrower_dtype_is_restored_from_the_ram_copy_not_cast_back() -> None:
    """The SD VAE nodes may run an fp16-cached VAE in bf16. Casting the bf16 weights back to fp16 would keep their
    rounding until the next offload; the RAM copy holds the cached values. Values are compared on the CPU, where the
    weights hold data on every machine."""
    ram_copy = torch.randn(4096).to(torch.float16)
    cast_to_bf16 = ram_copy.to(torch.bfloat16)

    restored = cast_back_to_counted_dtype(cast_to_bf16, torch.float16, ram_copy)

    assert torch.equal(restored, ram_copy)
    assert not torch.equal(cast_to_bf16.to(torch.float16), ram_copy)


def test_a_weight_cast_to_float32_is_cast_back_exactly_and_a_narrowing_without_a_ram_copy_is_refused() -> None:
    cached = torch.randn(4096).to(torch.float16)

    assert torch.equal(cast_back_to_counted_dtype(cached.to(torch.float32), torch.float16, None), cached)
    with pytest.raises(LossyCastError):
        cast_back_to_counted_dtype(cached.to(torch.bfloat16), torch.float16, None)
    with pytest.raises(LossyCastError):
        cast_back_to_counted_dtype(cached.to(torch.float32).to(torch.float16), torch.float32, None)


FLOAT8 = [dtype for dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dtype]


@pytest.mark.parametrize("current", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("counted", FLOAT8, ids=str)
@pytest.mark.parametrize("ram_copy", [True, False], ids=["ram-copy", "no-ram-copy"])
def test_a_float8_weight_cast_wider_is_cast_back_exactly_with_or_without_a_ram_copy(counted, current, ram_copy) -> None:
    """`torch.promote_types` has no rule for float8; widening one is lossless, so nothing is dropped for it."""
    cached = torch.randn(4096).to(counted)

    restored = cast_back_to_counted_dtype(cached.to(current), counted, cached.clone() if ram_copy else None)

    assert restored.dtype == counted and torch.equal(restored.float(), cached.float())


@pytest.mark.skipif(len(FLOAT8) < 2, reason="needs two float8 formats")
def test_a_float8_weight_cast_to_another_float8_is_restored_from_the_ram_copy_or_refused() -> None:
    cached = torch.randn(4096).to(FLOAT8[0])
    narrowed = cached.to(FLOAT8[1])

    assert torch.equal(cast_back_to_counted_dtype(narrowed, FLOAT8[0], cached.clone()).float(), cached.float())
    with pytest.raises(LossyCastError):
        cast_back_to_counted_dtype(narrowed, FLOAT8[0], None)


@pytest.mark.skipif(not FLOAT8, reason="no float8 dtype")
@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["ram-copy", "no-ram-copy"])
def test_a_float8_model_run_in_bf16_stays_cached_and_returns_to_float8(make_cache, keep_ram_copy: bool) -> None:
    cache = make_cache(keep_ram_copy, enable_partial_loading=False)
    model = TiedWeightsModule().to(FLOAT8[0])
    record = _put(cache, model, partial_loading=False)
    cache.lock_in_ram(record)
    model.to(dtype=torch.bfloat16)

    cache.unlock(record)

    assert cache.get("vae") is record
    assert {t.dtype for t in model.state_dict().values()} == {FLOAT8[0]}


@pytest.mark.parametrize("partial_loading", [True, False], ids=["partial", "full"])
@pytest.mark.parametrize(
    "cast", [_narrow, lambda m: m.to(torch.float32).to(torch.float16)], ids=["narrow", "fp32-cached"]
)
def test_a_model_run_in_a_narrower_dtype_without_a_ram_copy_is_dropped_to_reload(make_cache, partial_loading, cast):
    """Casting the rounded weights back would hand a later run values it was never loaded with, so the model leaves the
    cache and its next use reloads it from the source."""
    cache = make_cache(keep_ram_copy=False, enable_partial_loading=partial_loading)
    fp32_cached = cast is not _narrow
    model = TiedWeightsModule().to(torch.float32 if fp32_cached else torch.float16)
    record = _put(cache, model, partial_loading)
    cache.lock_in_ram(record)
    cast(model)

    cache.unlock(record)

    with pytest.raises(IndexError):
        cache.get("vae")


@pytest.mark.parametrize("failure", ["lossy-cast", "restore-error"])
def test_a_model_dropped_at_its_last_unlock_leaves_the_statistics_and_tells_the_observers(
    make_cache, failure: str, monkeypatch: pytest.MonkeyPatch
):
    """The drop is an eviction like any other: the statistics the Queue gauge reads stop counting the model, and the
    cleared callbacks fire once, without waiting for another cache operation."""
    cache = make_cache(keep_ram_copy=False, enable_partial_loading=False)
    cache.stats = CacheStats()
    model = TiedWeightsModule().to(torch.float16)
    size = _bytes_on(model, "cpu")
    record = _put(cache, model, partial_loading=False)
    cache.lock_in_ram(record)
    assert (cache.stats.in_cache, cache.stats.cache_used) == (1, size)
    if failure == "lossy-cast":
        _narrow(model)
    else:
        monkeypatch.setattr(record.cached_model, "restore_counted_dtypes", MagicMock(side_effect=RuntimeError("x")))
    cleared = MagicMock()
    cache.on_cache_models_cleared(cleared)

    cache.unlock(record)

    assert cache.stats.in_cache == 0 and cache.stats.cache_used == 0 and cache.stats.cleared == 1
    cleared.assert_called_once()
    assert cleared.call_args.kwargs["models_cleared"] == 1
    assert cleared.call_args.kwargs["bytes_freed"] == size


@pytest.mark.parametrize("partial_loading", [True, False], ids=["partial", "full"])
def test_a_widening_cast_without_a_ram_copy_keeps_the_model_cached(make_cache, partial_loading):
    cache = make_cache(keep_ram_copy=False, enable_partial_loading=partial_loading)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading)
    cache.lock_in_ram(record)
    _upcast(model)

    cache.unlock(record)

    assert cache.get("vae") is record
    assert {t.dtype for t in model.state_dict().values()} == {torch.float16}


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["ram-copy", "no-ram-copy"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available.")),
    ],
)
def test_an_fp32_run_gives_the_same_result_before_and_after_a_bf16_run_and_an_offload(
    make_cache, device: str, keep_ram_copy: bool
):
    """A bf16 run and an fp32 run again: the fp32 result must not depend on the bf16 run, neither right after it (the
    unlock's restore alone: with a RAM copy the weights come back from it, without one the rounded model is dropped and
    the next use reloads it from the source) nor after an offload, which on its own would reload the weights from the
    RAM copy and hide a broken restore. The offload moves the weights off the GPU only on CUDA: on the CPU there is
    nothing to offload."""
    source = TiedWeightsModule().to(torch.float16)
    tokens = torch.arange(16).reshape(1, 16).to(device)
    cache = make_cache(keep_ram_copy, enable_partial_loading=False, execution_device=device)

    def run(dtype: torch.dtype, offload: bool = False) -> torch.Tensor:
        try:
            record = cache.get("vae")
        except IndexError:  # the source is read again, as a loader would
            fresh = TiedWeightsModule().to(torch.float16)
            fresh.load_state_dict(source.state_dict())
            cache.put("vae", fresh, execution_device=torch.device(device))
            record = cache.get("vae")
        if device == "cuda":
            record.cached_model.full_load_to_vram()
        cache.lock_in_ram(record)
        model = record.cached_model.model
        model.to(dtype=dtype)
        with torch.no_grad():
            out = model(tokens).float().cpu().clone()
        cache.unlock(record)
        if offload and keep_ram_copy and device == "cuda":
            record.cached_model.full_unload_from_vram()
        return out

    before = run(torch.float32)
    run(torch.bfloat16)
    assert ("vae" in cache._cached_models) == keep_ram_copy
    restored = run(torch.float32)
    run(torch.bfloat16, offload=True)
    offloaded = run(torch.float32)

    assert torch.equal(before, restored)
    assert torch.equal(before, offloaded)


def test_the_restore_goes_through_the_bounded_transfer_helper(make_cache) -> None:
    """The last unlock copies an off-CPU weight back from its RAM copy through `copy_weight_to_device`, which stages a
    mapped source on integrated CUDA. The meta device stands in for the compute device."""
    cache = make_cache(keep_ram_copy=True)
    model = TiedWeightsModule().to(torch.float16)
    record = _put(cache, model, partial_loading=True)
    record.cached_model.partial_load_to_vram(record.cached_model.total_bytes())
    cache.lock_in_ram(record)
    _narrow(model)

    with patch.object(counted_dtypes, "copy_weight_to_device", wraps=counted_dtypes.copy_weight_to_device) as helper:
        cache.unlock(record)

    assert helper.call_count > 0
    assert all(call.args[1].type == "meta" and call.kwargs["placement"] is True for call in helper.call_args_list)


def test_the_last_unlock_restores_before_it_ends_the_streaming_lock_and_marks_the_weights_idle(make_cache) -> None:
    """The restore copies from the RAM copy's pinned storages, which the registry allows only while the model holds its
    streaming lock: the lock ends, and the weights go idle, after it."""
    cache = make_cache(keep_ram_copy=True)
    model = TiedWeightsModule().to(torch.float16)
    with patch.object(memory_manager, "device_has_dedicated_vram", return_value=True):
        cache.put("vae", model, execution_device=torch.device("meta"))
    record = cache.get("vae")
    cached_model = record.cached_model
    assert isinstance(cached_model, CachedModelWithPartialLoad)
    cache.lock_in_ram(record)
    cache.lock_in_ram(record)
    order: list[str] = []
    for name in ("restore_counted_dtypes", "end_streaming_lock", "mark_streamed_weights_idle"):
        real = getattr(cached_model, name)
        setattr(cached_model, name, lambda *a, _real=real, _name=name, **k: (order.append(_name), _real(*a, **k))[1])

    cache.unlock(record)
    assert order == ["end_streaming_lock"]
    order.clear()
    cache.unlock(record)

    assert order == ["restore_counted_dtypes", "end_streaming_lock", "mark_streamed_weights_idle"]


def test_a_model_dropped_for_a_narrowing_run_is_logged_at_info_once(make_cache) -> None:
    """Without a RAM copy every narrowing run drops its model: the log says so once per model, then at debug."""
    cache = make_cache(keep_ram_copy=False, enable_partial_loading=False)
    cache._logger = MagicMock()
    cache._logger.getEffectiveLevel.return_value = logging.INFO
    for _ in range(3):
        record = _put(cache, TiedWeightsModule().to(torch.float16), partial_loading=False)
        cache.lock_in_ram(record)
        _narrow(record.cached_model.model)
        cache.unlock(record)

    levels = [call.args[0] for call in cache._logger.log.call_args_list if "Dropped 'vae'" in call.args[1]]

    assert levels == [logging.INFO, logging.DEBUG, logging.DEBUG]
