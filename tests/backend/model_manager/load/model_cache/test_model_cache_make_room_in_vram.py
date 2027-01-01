"""Tests for `ModelCache.make_room_in_vram` - the entry point for loads that put a model on the GPU *outside*
the cache (e.g. a BitsAndBytes-quantized text encoder that cannot be moved between devices).

Such a load never passes through `lock()`, which is where the cache normally makes room for the model being
locked, so without an explicit request it only gets whatever VRAM the resident models happened to leave free.
Issue #9147: the quantized Qwen2.5-VL encoder was planned onto the CPU by `device_map="auto"` because the cached
transformer and VAE still filled the card, and BitsAndBytes int8 refused to run that way.
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.util.devices import EmptyCacheOutcome, TorchDevice, device_has_dedicated_vram
from tests.backend.model_manager.load.model_cache.cached_model.utils import DummyModule

MB = 2**20


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


@pytest.fixture
def cache(mock_logger):
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=mock_logger,
    )
    yield cache
    cache.shutdown()


class _FakeVram:
    """Simulates the execution device's physically free VRAM as the cache offloads models.

    `MemoryManager._get_physical_vram_available` needs a real accelerator, so the CPU-only tests below replace it with
    this bookkeeping: `available` grows by whatever `_move_model_to_ram` reports freed.
    """

    def __init__(self, available: int):
        self.available = available
        self.moved: list[tuple[str, int]] = []

    def get_physical_vram_available(self, working_mem_bytes=None):
        return self.available

    def move_model_to_ram(self, cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        freed = cache_entry.cached_model.total_bytes()
        self.moved.append((cache_entry.key, vram_bytes_to_free))
        self.available += freed
        return freed


def _put(cache: ModelCache, key: str, size_bytes: int) -> None:
    """Cache a module whose weights occupy exactly `size_bytes` (a bare tensor is sized at 0 by the cache)."""
    assert size_bytes % 4 == 0
    module = torch.nn.Linear(size_bytes // 4, 1, bias=False)  # fp32: 4 bytes per weight
    assert sum(p.numel() * p.element_size() for p in module.parameters()) == size_bytes
    cache.put(key, module)


def _make_gpu_accounting_cache(mock_logger, **kwargs) -> ModelCache:
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=mock_logger,
        **kwargs,
    )
    cache._execution_device = torch.device("cuda")  # policy only; every VRAM touch is patched out in the tests
    return cache


@pytest.fixture
def gpu_accounting_cache(mock_logger, monkeypatch: pytest.MonkeyPatch):
    """A cache whose execution device is a GPU as far as the policy is concerned, without touching a real one.

    `_get_physical_vram_available` needs an accelerator; the tests replace it (and the VRAM moves) with `_FakeVram`.
    `_FakeVram` reports freed memory immediately, as the real measurement does through the allocator's
    reserved-but-unallocated pool.
    """
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: False)
    # Device-class pin: the faked CUDA device behaves as dedicated VRAM on any host, but a test that switches the
    # execution device to a shared-memory one (MPS) must still see it as shared, as every real MPS is.
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda device: device.type in ("cuda", "xpu"))
    cache = _make_gpu_accounting_cache(mock_logger)
    yield cache
    cache._execution_device = torch.device("cpu")
    cache.shutdown()


def test_cpu_execution_device_is_a_no_op(cache: ModelCache):
    """A CPU-only install has no VRAM to make room in. `_get_vram_available` raises for a cpu device, and the
    quantized encoder path calls this on every run once anything is cached, so it must short-circuit."""
    _put(cache, "resident", 40 * MB)

    assert cache.make_room_in_vram(30 * MB) == 0
    assert "resident" in cache._cached_models


def test_offload_runs_under_the_cache_lock(gpu_accounting_cache: ModelCache):
    """Out-of-cache callers race the session workers' own lock()/unlock(); the offload must own the cache lock."""
    cache = gpu_accounting_cache
    _put(cache, "resident", 40 * MB)
    owned: list[bool] = []

    def offload(vram_bytes_required, working_mem_bytes=None, vram_available_fn=None, **_kwargs):
        owned.append(cache._lock._is_owned())
        return 0

    with (
        patch.object(cache.memory_manager, "_offload_unlocked_models", side_effect=offload),
        patch.object(cache.memory_manager, "_get_physical_vram_available", return_value=0),
    ):
        cache.make_room_in_vram(30 * MB)

    assert owned == [True]


def test_offloads_unlocked_models_until_the_request_is_satisfied(gpu_accounting_cache: ModelCache):
    """Recently used models that are no text encoders are offloaded smallest-first, and the loop stops once the
    availability check reports enough free VRAM - the larger model that is not needed stays resident."""
    cache = gpu_accounting_cache
    _put(cache, "small", 10 * MB)
    _put(cache, "medium", 20 * MB)
    _put(cache, "large", 40 * MB)
    vram = _FakeVram(available=5 * MB)

    with (
        patch.object(
            cache.memory_manager, "_get_physical_vram_available", side_effect=vram.get_physical_vram_available
        ),
        patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=vram.move_model_to_ram),
    ):
        available = cache.make_room_in_vram(30 * MB)

    assert [key for key, _ in vram.moved] == ["small", "medium"]
    assert available == 35 * MB


def _offload_order(cache: ModelCache) -> list[str]:
    """Offload everything that is not locked and return the keys in the order they left the device."""
    vram = _FakeVram(available=0)
    with (
        patch.object(
            cache.memory_manager, "_get_physical_vram_available", side_effect=vram.get_physical_vram_available
        ),
        patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=vram.move_model_to_ram),
    ):
        cache.make_room_in_vram(1000 * MB)
    return [key for key, _ in vram.moved]


@pytest.mark.parametrize("encoder", ["model:text_encoder", "model:text_encoder_2:storage=full-float32"])
def test_a_text_encoder_is_offloaded_before_a_smaller_transformer(gpu_accounting_cache: ModelCache, encoder: str):
    cache = gpu_accounting_cache
    _put(cache, "model:transformer", 10 * MB)
    _put(cache, encoder, 40 * MB)

    assert _offload_order(cache) == [encoder, "model:transformer"]


def test_models_no_recent_session_used_are_offloaded_first(gpu_accounting_cache: ModelCache):
    cache = gpu_accounting_cache
    _put(cache, "unused:transformer", 40 * MB)
    for session in range(4):
        cache.begin_session(f"session-{session}")
    _put(cache, "recent:transformer", 10 * MB)
    _put(cache, "recent:text_encoder", 20 * MB)

    assert _offload_order(cache) == ["unused:transformer", "recent:text_encoder", "recent:transformer"]


@pytest.mark.parametrize(
    ("sessions_since_use", "expected"),
    [(3, ["small", "large"]), (4, ["large", "small"])],
    ids=["still-recent", "unused"],
)
def test_a_model_is_unused_once_the_current_and_three_earlier_sessions_did_not_use_it(
    gpu_accounting_cache: ModelCache, sessions_since_use: int, expected: list[str]
):
    cache = gpu_accounting_cache
    _put(cache, "large", 40 * MB)
    for session in range(sessions_since_use):
        cache.begin_session(f"session-{session}")
    _put(cache, "small", 10 * MB)

    assert _offload_order(cache) == expected


@pytest.mark.parametrize("ram_only", [False, True])
def test_locking_an_unused_model_makes_it_recent_again(gpu_accounting_cache: ModelCache, ram_only: bool):
    cache = gpu_accounting_cache
    _put(cache, "used", 40 * MB)
    _put(cache, "unused", 50 * MB)
    for session in range(4):
        cache.begin_session(f"session-{session}")
    record = cache.get("used")
    if ram_only:
        cache.lock_in_ram(record)
        cache.unlock(record, ram_only=True)
    else:
        # The pin is real; placing the weights would need a GPU.
        with patch.object(cache.memory_manager, "load_locked_model", return_value=True):
            cache.lock(record, working_mem_bytes=None)
        cache.unlock(record)

    assert _offload_order(cache) == ["unused", "used"]


def test_a_repeated_prompt_keeps_the_transformer_in_vram_across_sessions(
    gpu_accounting_cache: ModelCache, monkeypatch: pytest.MonkeyPatch
):
    """A batch with one prompt: the encoder runs in the first session only, so it is what the VAE decode's working memory
    pushes out, although it is larger than the transformer."""
    cache = gpu_accounting_cache
    manager = cache.memory_manager
    on_device: set[str] = set()
    loads: list[tuple[int, str]] = []
    session = 0

    def vram_available(working_mem_bytes=None, honor_cap=True):
        held = sum(cache._cached_models[key].cached_model.total_bytes() for key in on_device)
        return 16 * MB - held - (working_mem_bytes or 0)

    def move_model_to_ram(entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        if entry.key not in on_device:
            return 0
        on_device.remove(entry.key)
        return entry.cached_model.total_bytes()

    def move_model_to_vram(entry, vram_available, max_move_bytes=None, *, working_mem_bytes=None):
        if entry.key in on_device:
            return 0, False
        on_device.add(entry.key)
        loads.append((session, entry.key))
        return entry.cached_model.total_bytes(), False

    monkeypatch.setattr(manager, "_get_vram_available", vram_available)
    monkeypatch.setattr(manager, "_move_model_to_ram", move_model_to_ram)
    monkeypatch.setattr(manager, "_move_model_to_vram", move_model_to_vram)
    monkeypatch.setattr(manager, "_release_allocator_blocks_for_reserve", lambda *args, **kwargs: False)
    monkeypatch.setattr(manager, "_uses_cuda_async_pool", lambda: False)

    def run_node(key: str, working_mem_bytes: int = MB) -> None:
        record = cache.get(key)
        cache.lock(record, working_mem_bytes)
        cache.unlock(record)

    _put(cache, "model:text_encoder", 8 * MB)
    _put(cache, "model:transformer", 6 * MB)
    _put(cache, "model:vae", MB // 2)
    for session in range(1, 7):
        cache.begin_session(str(session))
        if session == 1:
            run_node("model:text_encoder")
        run_node("model:transformer")
        run_node("model:vae", working_mem_bytes=4 * MB)

    assert [number for number, key in loads if key == "model:transformer"] == [1]


def test_a_session_that_resumes_is_not_counted_again(gpu_accounting_cache: ModelCache):
    """A workflow that calls a saved workflow is dispatched again after the called one ran."""
    cache = gpu_accounting_cache
    cache.begin_session("earlier")
    _put(cache, "model:transformer", 40 * MB)
    for session in ("parent", "child", "parent", "next"):
        cache.begin_session(session)
    _put(cache, "model:text_encoder", 10 * MB)

    assert _offload_order(cache) == ["model:text_encoder", "model:transformer"]


def test_a_resumed_session_is_the_latest_again_and_keeps_what_it_used(gpu_accounting_cache: ModelCache):
    cache = gpu_accounting_cache
    cache.begin_session("parent")
    _put(cache, "model:transformer", 40 * MB)
    for session in ("child", "parent", "next-1", "next-2", "next-3"):
        cache.begin_session(session)
    _put(cache, "model:text_encoder", 10 * MB)

    assert _offload_order(cache) == ["model:text_encoder", "model:transformer"]


def test_a_model_key_that_looks_like_a_suffix_does_not_break_locking(
    gpu_accounting_cache: ModelCache, monkeypatch: pytest.MonkeyPatch
):
    """The install API accepts such a key, and every lock ranks every entry."""
    cache = gpu_accounting_cache
    manager = cache.memory_manager
    monkeypatch.setattr(manager, "_get_vram_available", lambda working_mem_bytes=None, honor_cap=True: 1000 * MB)
    monkeypatch.setattr(manager, "_move_model_to_vram", lambda *args, **kwargs: (0, False))
    monkeypatch.setattr(manager, "_release_allocator_blocks_for_reserve", lambda *args, **kwargs: False)
    monkeypatch.setattr(manager, "_uses_cuda_async_pool", lambda: False)
    _put(cache, "storage=demo", 10 * MB)
    _put(cache, "model:transformer", 20 * MB)

    for key in ("storage=demo", "model:transformer"):
        record = cache.get(key)
        cache.lock(record, working_mem_bytes=None)
        cache.unlock(record)


def test_locked_models_are_never_offloaded(gpu_accounting_cache: ModelCache):
    cache = gpu_accounting_cache
    """A locked model is in use by another invocation; it must be skipped even when the request cannot otherwise
    be satisfied."""
    _put(cache, "in_use", 40 * MB)
    _put(cache, "idle", 10 * MB)
    cache._cached_models["in_use"].lock()
    vram = _FakeVram(available=0)

    with (
        patch.object(
            cache.memory_manager, "_get_physical_vram_available", side_effect=vram.get_physical_vram_available
        ),
        patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=vram.move_model_to_ram),
    ):
        available = cache.make_room_in_vram(100 * MB)

    assert [key for key, _ in vram.moved] == ["idle"]
    assert available == 10 * MB, "the caller must be able to see that the request was not met"


def test_no_op_when_enough_vram_is_already_free(gpu_accounting_cache: ModelCache):
    cache = gpu_accounting_cache
    _put(cache, "resident", 40 * MB)
    vram = _FakeVram(available=50 * MB)

    with (
        patch.object(
            cache.memory_manager, "_get_physical_vram_available", side_effect=vram.get_physical_vram_available
        ),
        patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=vram.move_model_to_ram),
    ):
        available = cache.make_room_in_vram(30 * MB)

    assert vram.moved == []
    assert available == 50 * MB


def test_reports_the_availability_re_measured_after_the_offloads_empty_cache(gpu_accounting_cache: ModelCache):
    """The result is a fresh measurement taken *after* the offload and its trailing `empty_cache()`, not the believed
    sizes of the offloaded models nor the loop's last reading: whatever the driver reports at that point (here,
    memory that only became visible at `empty_cache()`) is what the caller gets."""
    cache = gpu_accounting_cache
    _put(cache, "resident", 40 * MB)
    vram = _FakeVram(available=0)

    def move_model_to_ram(cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        # Believed size is freed, once: the model has nothing left on the device afterwards. The driver does not see
        # it yet.
        freed = 0 if vram.moved else cache_entry.cached_model.total_bytes()
        vram.moved.append((cache_entry.key, vram_bytes_to_free))
        return freed

    def empty_cache(force=False):
        vram.available = 30 * MB  # now the driver sees (some of) it; a repeated trim shows nothing more
        return EmptyCacheOutcome.RAN

    with (
        patch.object(
            cache.memory_manager, "_get_physical_vram_available", side_effect=vram.get_physical_vram_available
        ),
        patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=move_model_to_ram),
        patch.object(TorchDevice, "empty_cache", side_effect=empty_cache),
    ):
        available = cache.make_room_in_vram(10 * MB)

    assert [key for key, _ in vram.moved] == ["resident"]
    assert available == 30 * MB


def test_the_cache_vram_cap_does_not_apply_to_an_out_of_cache_load(mock_logger, monkeypatch: pytest.MonkeyPatch):
    """`max_vram_cache_size_gb` caps what the *cache* may occupy. An out-of-cache model is not subject to it, so
    the request is judged against physically free VRAM: with plenty of room on the card nothing is offloaded, and
    the (negative, here) capped budget is not what gets reported back."""
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: False)
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _device: True)
    cache = _make_gpu_accounting_cache(mock_logger, max_vram_cache_size_gb=0.5)
    try:
        _put(cache, "resident", 40 * MB)
        vram = _FakeVram(available=50 * MB)
        with (
            patch.object(
                cache.memory_manager, "_get_physical_vram_available", side_effect=vram.get_physical_vram_available
            ),
            patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=vram.move_model_to_ram),
            patch.object(cache.memory_manager, "_get_vram_in_use", return_value=40 * MB),
        ):
            assert (
                cache.memory_manager._get_vram_available(None) < 0
            )  # the capped budget: cap (0.5 GB) - working mem (1 GB) - use
            available = cache.make_room_in_vram(30 * MB)

        assert vram.moved == []
        assert available == 50 * MB
    finally:
        cache._execution_device = torch.device("cpu")
        cache.shutdown()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not device_has_dedicated_vram(torch.device("cuda")),
    reason="This test exercises moving weights out of dedicated CUDA VRAM.",
)
@pytest.mark.parametrize("partial", [False, True])
def test_gpu_make_room_in_vram_actually_moves_weights_off_the_device(partial: bool):
    """Real-accelerator check: after `make_room_in_vram`, the unlocked models' weights are on the CPU and the
    locked model's weights are still on the GPU, with both cached-model flavours."""
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    cache = ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=partial,
        keep_ram_copy_of_weights=True,
        execution_device="cuda",
        storage_device="cpu",
        logger=logger,
    )
    try:
        idle, in_use = DummyModule(), DummyModule()
        cache.put("idle", idle)
        cache.put("in_use", in_use)
        for key in ("idle", "in_use"):
            cache._cached_models[key].cached_model.full_load_to_vram()
        cache._cached_models["in_use"].lock()
        assert all(p.device.type == "cuda" for p in idle.parameters())

        # Ask for more than the whole card so every unlocked model has to go.
        _, total = torch.cuda.mem_get_info()
        available = cache.make_room_in_vram(2 * total)

        # The answer is the re-measured physical availability (which cannot meet a request of twice the card).
        assert available < 2 * total
        assert available == pytest.approx(cache.memory_manager._get_physical_vram_available(), abs=256 * MB)
        assert all(p.device.type == "cpu" for p in idle.parameters())
        assert all(p.device.type == "cuda" for p in in_use.parameters())
        # Same policy as lock(): the entry is offloaded, not evicted, so the next use re-streams weights.
        assert "idle" in cache._cached_models
    finally:
        cache.shutdown()


class _SteppedOffload:
    """One model's offload as a series of steps, each (bytes it believes it freed, bytes the driver gets back).

    A step the series does not offer fails the test, so a loop that does not end cannot hang it.
    """

    def __init__(self, steps: list[tuple[int, int]], on_device: int):
        self.steps = iter(steps)
        self.on_device = on_device
        self.available = 0
        self.asked: list[int] = []

    def get_physical_vram_available(self, working_mem_bytes=None):
        return self.available

    def cur_vram_bytes(self) -> int:
        return self.on_device

    def move_model_to_ram(self, cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        self.asked.append(vram_bytes_to_free)
        believed, returned = next(self.steps)
        self.on_device -= believed
        self.available += returned
        return believed

    def make_room(self, cache: ModelCache, vram_bytes_needed: int) -> int:
        with (
            patch.object(
                cache.memory_manager, "_get_physical_vram_available", side_effect=self.get_physical_vram_available
            ),
            patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=self.move_model_to_ram),
            patch.object(cache._cached_models["big"].cached_model, "cur_vram_bytes", side_effect=self.cur_vram_bytes),
        ):
            return cache.make_room_in_vram(vram_bytes_needed)


def test_an_offload_that_returns_less_than_believed_continues_with_the_same_model(gpu_accounting_cache: ModelCache):
    """A partial unload frees believed sizes, and the driver gets back less (granularity, late unmapping). The last,
    largest model must not end the loop with the shortfall unmet while it still has weights on the device. A follow-up
    asks for double the multiple of the remaining shortfall the previous one did, and at least 64 MB, so a model that
    keeps returning little takes logarithmically many steps."""
    cache = gpu_accounting_cache
    _put(cache, "big", 100 * MB)
    offload = _SteppedOffload([(40 * MB, 30 * MB), (40 * MB, 30 * MB), (20 * MB, 20 * MB)], on_device=100 * MB)

    available = offload.make_room(cache, 80 * MB)

    # 30 MB came back for the 80 MB asked; 50 MB missing -> ask twice that, 100; 30 MB more came back; 20 MB missing ->
    # four times that, 80.
    assert offload.asked == [80 * MB, 100 * MB, 80 * MB]
    assert available == 80 * MB


class _ChunkedOffload(_SteppedOffload):
    """A model whose offload frees what is asked, and whose memory the driver gets back in whole `chunk`s only."""

    def __init__(self, chunk: int, on_device: int):
        super().__init__([], on_device)
        self.chunk = chunk
        self.freed = 0

    def move_model_to_ram(self, cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        self.asked.append(vram_bytes_to_free)
        believed = min(vram_bytes_to_free, self.on_device)
        self.on_device -= believed
        self.freed += believed
        self.available = self.freed // self.chunk * self.chunk
        return believed


def test_a_sliver_left_by_a_partial_offload_takes_one_follow_up(gpu_accounting_cache: ModelCache):
    """2 MB short after the first step, with the driver getting memory back in 32 MB chunks: asking for twice the
    sliver, then twice that, would take four more steps (4, 8, 16, 32 MB) to reach the next chunk."""
    cache = gpu_accounting_cache
    _put(cache, "big", 100 * MB)
    offload = _ChunkedOffload(32 * MB, on_device=100 * MB)

    available = offload.make_room(cache, 66 * MB)

    assert offload.asked == [66 * MB, 64 * MB]
    assert available == 96 * MB


@pytest.mark.parametrize(
    ("second_step", "on_device_after"),
    [((0, 0), 36 * MB), ((36 * MB, 0), 0)],
    ids=["a-step-frees-nothing", "nothing-left-on-the-device"],
)
def test_the_follow_up_ends_when_the_model_cannot_give_more(
    gpu_accounting_cache: ModelCache, second_step: tuple[int, int], on_device_after: int
):
    cache = gpu_accounting_cache
    _put(cache, "big", 100 * MB)
    offload = _SteppedOffload([(64 * MB, 20 * MB), second_step], on_device=100 * MB)

    available = offload.make_room(cache, 60 * MB)

    assert offload.asked == [60 * MB, 80 * MB]
    assert offload.on_device == on_device_after
    assert available == 20 * MB


def test_a_device_with_shared_memory_does_not_follow_up_on_a_model(gpu_accounting_cache: ModelCache):
    """Moving weights off a device whose memory is the system's frees nothing net: re-measuring after each step would
    unload every unlocked model whole."""
    cache = gpu_accounting_cache
    cache._execution_device = torch.device("mps")
    _put(cache, "big", 100 * MB)
    offload = _SteppedOffload([(64 * MB, 0)], on_device=100 * MB)

    offload.make_room(cache, 60 * MB)

    assert offload.asked == [60 * MB]
