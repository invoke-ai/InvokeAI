"""Loaded-VAE handles on a real model cache whose device is only a policy.

The decode nodes ask the handle what a pass may take (`LoadedModelWithoutConfig.untiled_pass_limit_bytes`), and the cache
answers from its records, its allocator and its own `reserve_vram_gb`. A test states the device facts (card size, NVML's
free bytes, what the allocator holds) by patching the torch and driver queries; no model weights are allocated, and no
card is touched.
"""

import logging
import sys
import threading
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.memory_capacity import untiled_decode_limit_bytes
from invokeai.backend.util import devices as devices_module

GIB = 2**30


def _weight(size: int) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.empty(size, dtype=torch.uint8, device="meta"), requires_grad=False)


class _Weights(torch.nn.Module):
    """`size` bytes of weights that take no memory (the meta device): `required` of them in a module the cache cannot
    stream (a 3D convolution, as in the video VAEs), the rest in one it can."""

    def __init__(self, size: int, required: int):
        super().__init__()
        self.streamed = torch.nn.Linear(1, 1, bias=False, device="meta")
        self.streamed.weight = _weight(size - required)
        self.required = torch.nn.Conv3d(1, 1, 1, bias=False, device="meta")
        self.required.weight = _weight(required)
        apply_custom_layers_to_model(self)


def add_record(
    cache: ModelCache,
    key: str,
    *,
    device: str | None = None,
    size: int = 160 * 2**20,
    resident: int = 0,
    required: int = 0,
    partial: bool = True,
    locked: bool = False,
) -> CacheRecord:
    """A record of `size` bytes of weights on `device` (default: the cache's), `resident` of them on the device. With
    `partial` loading the cache streams all but `required` of them."""
    compute = torch.device(device) if device is not None else cache.execution_device
    weights = _Weights(size, required)
    model: CachedModelWithPartialLoad | CachedModelOnlyFullLoad
    if partial:
        model = CachedModelWithPartialLoad(weights, compute)
    else:
        model = CachedModelOnlyFullLoad(weights, compute, size)
    model.cur_vram_bytes = lambda: resident  # type: ignore[method-assign]
    record = CacheRecord(key=key, cached_model=model)
    if locked:
        record._device_locks = 1
    cache._cached_models[key] = record
    return record


def _stop_worker(thread: threading.Thread | None, work_queue, stop: object) -> None:
    if thread is not None:
        work_queue.put(stop)  # behind the releases already queued
        thread.join(timeout=10)
        assert not thread.is_alive(), f"{thread.name} did not stop"


def _stop_workers(cache: ModelCache) -> None:
    """Returns once the cache's background threads have run what was queued for them and exited. `shutdown()` leaves
    them running: a handle dropped without a lock is released by one of them, whose `gc.collect()` can then run into
    interpreter exit and abort the process."""
    _stop_worker(cache._deferred_work_thread, cache._deferred_work_queue, model_cache_module._DEFERRED_STOP)
    # Read only now: the first worker may have started this one while draining.
    _stop_worker(
        cache._shutdown_deferred_work_thread,
        cache._shutdown_deferred_work_queue,
        model_cache_module._SHUTDOWN_DEFERRED_STOP,
    )


@pytest.fixture
def caches() -> Iterator[Callable[..., ModelCache]]:
    """Builds caches on demand, with `execution_device` as their device (policy only: every device query is faked)
    and their own `reserve_vram_gb`; shuts them down and stops their threads afterwards."""
    made: list[ModelCache] = []

    def make(
        execution_device: str, reserve_vram_gb: float = 0.0, max_vram_cache_size_gb: float | None = None
    ) -> ModelCache:
        cache = ModelCache(
            execution_device_working_mem_gb=1.0,
            enable_partial_loading=True,
            keep_ram_copy_of_weights=True,
            reserve_vram_gb=reserve_vram_gb,
            max_vram_cache_size_gb=max_vram_cache_size_gb,
            execution_device="cpu",
            storage_device="cpu",
            logger=logging.getLogger(__name__),
            shared_cpu_weights=None,
        )
        cache._execution_device = torch.device(execution_device)
        made.append(cache)
        return cache

    yield make
    for cache in made:
        cache._execution_device = torch.device("cpu")
        # A handle can outlive the test (a failed test's traceback). It must have nothing left to release when it
        # dies, because on an integrated GPU that release starts a new thread.
        for record in [*cache._cached_models.values(), *cache._detached_handle_records]:
            record.live_handles.clear()
            record.detached = False
        cache._detached_handle_records.clear()
        cache.shutdown()
        _stop_workers(cache)
        cache._budget_reconcile_pending.clear()  # or a late handle on an integrated GPU starts a thread for it


@pytest.fixture
def vae_on(caches: Callable[..., ModelCache]) -> Callable[..., LoadedModelWithoutConfig]:
    """A loaded VAE on `device`, in a cache of its own whose execution device is that device. `record` takes the
    arguments of `add_record`."""

    def make(device: str, *, reserve_vram_gb: float = 0.0, **record) -> LoadedModelWithoutConfig:
        cache = caches(device, reserve_vram_gb)
        return LoadedModelWithoutConfig(add_record(cache, "vae", **record), cache)

    return make


@pytest.fixture
def windows_nvidia_card(monkeypatch):
    """A 24 GiB NVIDIA card under Windows. Returns the state to set: `free`, what NVML reports free (None: it does not
    answer), and the allocator's `reserved`, `allocated` and `inactive` (free bytes inside partly used segments)."""
    state = {"free": None, "reserved": 0, "allocated": 0, "inactive": 0}
    monkeypatch.setattr(devices_module, "sys", SimpleNamespace(platform="win32", maxsize=sys.maxsize))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(devices_module, "device_is_integrated", lambda device: False)
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: MagicMock(total_memory=24 * GIB, is_integrated=False)
    )
    monkeypatch.setattr("invokeai.backend.util.wddm.local_video_memory", lambda device: None)
    monkeypatch.setattr("torch.cuda.memory_reserved", lambda device=None: state["reserved"])
    monkeypatch.setattr("torch.cuda.memory_allocated", lambda device=None: state["allocated"])
    monkeypatch.setattr(
        "torch.cuda.memory_stats", lambda device=None: {"inactive_split_bytes.all.current": state["inactive"]}
    )
    monkeypatch.setattr(devices_module.nvml, "free_memory", lambda device: state["free"])
    return state


@pytest.fixture
def allocator(windows_nvidia_card, monkeypatch):
    """`allocator(conf)` puts the allocator of that `pytorch_cuda_alloc_conf` on the card and returns the list of its
    trims, the bytes each gave back. Each allocator returns the same memory to the driver: what is unused and not
    between live allocations (`inactive`). Only for the native one without that setting does the cache know beforehand
    how much that is."""
    trims: list[int] = []
    thread_under_test = threading.get_ident()

    def release() -> None:
        if threading.get_ident() != thread_under_test:
            return  # a cache's background worker, which trims on a schedule of its own
        unused = windows_nvidia_card["reserved"] - windows_nvidia_card["allocated"] - windows_nvidia_card["inactive"]
        windows_nvidia_card["reserved"] -= unused
        windows_nvidia_card["free"] += unused
        trims.append(unused)

    def use(conf: str) -> list[int]:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", conf)
        backend = conf.removeprefix("backend:") if conf.startswith("backend:") else "native"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: backend)
        monkeypatch.setattr(torch.cuda, "empty_cache", release)
        if backend == "cudaMallocAsync":
            monkeypatch.setattr(torch.cuda, "memory_stats", lambda device=None: {})
        return trims

    return use


def untiled_limit_of(vae_info: MagicMock) -> Callable[[int, float], int | None]:
    """`untiled_pass_limit_bytes` for a mocked loaded VAE: the rule on its `compute_device` with nothing of the cache's
    in the room (no other records, no unused allocator blocks, no reserve), for nodes tested against a mock."""

    def limit(pass_bytes: int, vram_fraction: float) -> int | None:
        device = vae_info.compute_device
        free = devices_module.windows_cuda_free_bytes(device)
        return untiled_decode_limit_bytes(device, vram_fraction, room_bytes=free, reserve_bytes=0)

    return limit


def limit_after_lock_of(vae_info: MagicMock) -> Callable[[float], int | None]:
    """`pass_limit_after_lock_bytes` for a mocked loaded VAE, counting the room as `untiled_limit_of` does: the lock of
    a mock moves nothing, so the room is what the tiling check saw."""

    def limit(vram_fraction: float) -> int | None:
        return untiled_limit_of(vae_info)(0, vram_fraction)

    return limit
