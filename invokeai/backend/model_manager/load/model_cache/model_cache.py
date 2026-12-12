import gc
import logging
import queue
import sys
import threading
import time
import weakref
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from functools import wraps
from logging import Logger
from typing import Any, Callable, Collection, Dict, Generator, Iterable, List, NamedTuple, Optional, Protocol

import psutil
import torch

from invokeai.app.util.torch_cuda_allocator import expandable_segments_enabled
from invokeai.backend.model_manager.cache_key import get_model_cache_key  # noqa: F401 - public import compatibility
from invokeai.backend.model_manager.load.memory_snapshot import MemorySnapshot
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cache_stats import CacheStats
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
    HostMemoryAdmissionError,
)
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import (
    SHARED_CPU_WEIGHTS,
    SharedCpuWeightsPin,
    SharedCpuWeightsStore,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data
from invokeai.backend.model_manager.taxonomy import AnyModel
from invokeai.backend.util.devices import (
    EmptyCacheOutcome,
    TorchDevice,
    _host_memory_available,
    device_has_dedicated_vram,
    device_is_integrated_cuda,
)
from invokeai.backend.util.level_zero import xpu_device_is_integrated
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.prefix_logger_adapter import PrefixedLoggerAdapter
from invokeai.backend.working_memory import probe

# Size of a GB in bytes.
GB = 2**30

# Size of a MB in bytes.
MB = 2**20

# Default RAM-cache sizing constants. These are used both by the per-device heuristic
# (_calc_ram_available_to_model_cache) and by the multi-GPU global budget cap
# (ModelManagerService.build_model_manager), so the two stay consistent.
#
# - RAM_CACHE_SYSTEM_FRACTION: fraction of total system RAM the model cache may use by default.
# - RAM_CACHE_BASELINE_BYTES:  assumed non-model RAM used by InvokeAI itself, reserved before sizing.
# - MIN_RAM_CACHE_BYTES:       absolute floor so the cache is never sized uselessly small.
RAM_CACHE_SYSTEM_FRACTION = 0.5
RAM_CACHE_BASELINE_BYTES = 2 * GB
MIN_RAM_CACHE_BYTES = 4 * GB

_DEFERRED_RECONCILE = object()
_DEFERRED_STOP = object()
_SHUTDOWN_DEFERRED_STOP = object()


class _AbandonedHolderRelease(NamedTuple):
    """Deferred-work item: a LoadedModel wrapper was dropped without ever locking its record.

    `held_first_use` records whether that wrapper had armed a first-use hold (see
    CacheRecord.first_use_holds), so the release decrements only what its own wrapper armed - a
    grace-only wrapper (one constructed while no worker was running to arm a hold) must not
    consume a hold that belongs to a different, still-live wrapper of the same record.
    `hold_epoch` is the CacheRecord.first_use_holds_epoch the hold was armed under; a release
    from before a dead-worker zeroing sweep must not decrement a hold armed after it.

    The record is referenced WEAKLY. An item can outlive every chance to drain it: the normal
    worker may die after a finalizer dispatches, and a shutdown cache cannot rely on that worker or
    a later admission. A strong reference would pin that record - and through it the model's whole
    CPU state dict - for the life of the process, while the store and the budget both report the
    bytes as released.

    Resolving weakly costs nothing. While the release still has work to do, the record is the live
    occupant of its key in _cached_models, which holds it strongly; and a record already dropped
    from there is one _release_abandoned_holder can do nothing useful for - everything past its
    identity check is gated on live occupancy, and the hold decrement above that check is inert on
    a detached record, since a detached record is never re-attached (put() mints a fresh
    CacheRecord) and every reader of first_use_holds is itself gated on occupancy.
    """

    cache_entry_ref: "weakref.ReferenceType[CacheRecord]"
    held_first_use: bool
    hold_epoch: int


class _DetachedHandleRelease(NamedTuple):
    """Deferred work for an integrated-device handle finalizer.

    The record is weak here: a finalizer can run while the record is still attached, and queued work
    must not pin an entry that pressure eviction has already released. Truly detached records are
    kept strongly by ``ModelCache._detached_handle_records`` until this work is handled.
    """

    cache: "ModelCache"
    cache_entry_ref: "weakref.ReferenceType[CacheRecord]"


class FirstUseClaim:
    """Ownership of a first-use hold armed by `ModelCache.get_with_first_use_claim()`.

    The hold is armed under the SAME lock acquisition as the lookup that produced the record,
    which is what makes the shield gapless. Arming it from the LoadedModel constructor instead
    (its original home) leaves the caller's whole get()->construct stretch unshielded, and that
    stretch is not always a few instructions: the configured loader retrieves its record deep
    inside `_load_and_cache` and does the shared-store shell registration and two returns before
    `load_model` wraps it. An eviction landing in that gap - a shutdown sweep, a peer's reconcile
    - detaches the record its holder is about to lock, releasing shared-store ownership while the
    tensors live on, so a peer's reload of the key mints a duplicate canonical copy that the
    budget counts once (JPPhoto review, 2026-08-30).

    The claim releases its hold exactly once, whichever comes first:

    - `release()`, called by the LoadedModel wrapper that adopted the claim when it reaches its
      first lock (see `LoadedModelWithoutConfig._end_first_use_window`);
    - its weakref finalizer, when the claim is dropped without that ever happening - with the
      wrapper that adopted it (dropped un-entered), or with the frame that requested it, if the
      load raised before any wrapper could be built. The finalizer route goes through
      `ModelCache.release_first_use_grace`, so it never takes a lock on the collecting thread
      (see that method), and it quotes the epoch the hold was armed under, so a hold that
      dead-worker recovery already zeroed is never re-released against a successor hold.

    An unadopted claim is therefore not a leak: dropping it is a complete release. That is what
    lets the record be shielded from the moment it is looked up, before any wrapper exists to own
    the shield. After shutdown, its release goes through the dedicated cleanup queue.

    A claim can also be armed with NO hold (`hold_epoch=None`): that is what a lookup hands out
    while no deferred worker is running to carry a hold's finalizer release (a worker that could
    not be started under thread exhaustion). Such a claim has nothing to decrement, but it is
    still the owner of its window in the two ways that matter without a worker. Published on the
    record by a claimed put() (see CacheRecord.admission_claim_ref), it keeps the admission's
    eviction sweeps honest about whether the admitting load is still running - a fact that needs
    no releaser to stay true. And its finalizer still travels the abandonment route, which on a
    stale record queues the eviction that stale-ness owes; after shutdown, the dedicated cleanup
    worker drains that queue independently of the normal worker (see _dispatch_deferred and
    _release_abandoned_holder).

    A put() into a shut-down cache with no worker is the one place this is NOT enough - no worker
    is guaranteed to ever run to drain that kept item, and no later cache operation is guaranteed
    either - so put() refuses that admission outright rather than minting a claim for it (see
    ModelCache.put()). A hold-less claim therefore only ever shields a live cache's admission, or
    a lookup (get_with_first_use_claim) of a record that is already resident - including one the
    shutdown sweep retained, whose eventual eviction the kept queue item does drive.
    """

    def __init__(self, cache: "ModelCache", cache_entry: CacheRecord, hold_epoch: Optional[int]) -> None:
        self._cache = cache
        self._cache_entry = cache_entry
        self._hold_epoch = hold_epoch
        # Seeded first so release() is well defined on a claim whose construction failed partway.
        # It cannot make the construction atomic - weakref.finalize registers itself before it
        # returns, so an async exception landing between that call and the store below leaves a
        # live finalizer for a claim _claim_first_use is about to hand the hold back for, and that
        # finalizer's later release is one this class cannot intercept. A one-bytecode window,
        # unreachable without an asynchronous exception, and it costs at worst one holder's shield
        # rather than a permanently shielded record.
        self._finalizer: Optional[weakref.finalize] = None
        # The finalizer's arguments keep the cache and the record alive for as long as the claim
        # itself is - exactly the lifetime over which the release still has work to do.
        self._finalizer = weakref.finalize(
            self,
            cache.release_first_use_grace,
            cache_entry,
            hold_epoch is not None,
            hold_epoch if hold_epoch is not None else 0,
        )
        self._finalizer.atexit = False

    def release(self) -> None:
        """Release the hold now, synchronously. Idempotent.

        Called from the adopting wrapper's first lock, which runs in an ordinary thread context
        (never a finalizer), so the direct - locking - release is safe here.
        """
        finalizer, self._finalizer = self._finalizer, None
        if finalizer is None:
            return
        if finalizer.detach() is None:
            # Already dead or detached: a racing release() on this same claim has the hold.
            # Releasing it again would decrement a hold armed by a different holder and unshield
            # their window.
            return
        self._cache.release_first_use_hold(self._cache_entry, self._hold_epoch, admission_claim=self)


def _run_deferred_work(cache_ref: "weakref.ReferenceType[ModelCache]", work_queue: "queue.SimpleQueue[object]") -> None:
    """Drain one ModelCache's deferred-work queue until it is stopped or the cache is collected.

    Deliberately a module-level function taking a *weak* reference rather than a bound method: a
    running thread is reachable from `threading._active` and keeps its target alive, so a bound
    method would make every ModelCache that has ever admitted a model immortal - pinning all of its
    cached models in RAM for the life of the process unless shutdown() happened to be called. The
    `weakref.finalize` registered alongside this thread (see ModelCache._ensure_deferred_worker)
    pushes _DEFERRED_STOP when the cache is collected, so a parked worker wakes and exits rather
    than leaking a thread per abandoned cache.

    The worker outlives shutdown() on purpose for work already in its queue. New abandonment
    releases for shutdown-retained records use a separate cleanup worker, so they remain reclaimable
    even if this worker dies.

    An exit that is NOT one of those two orderly endings runs ModelCache._recover_from_dead_worker
    before the thread unwinds. Every shield this queue exists to release is granted only while a
    worker is alive, so a worker that stops without a successor leaves those shields with nothing
    to lift them; recovering from inside the dying thread makes that recovery independent of a
    later admission, which after shutdown() may never come.
    """
    stopped_on_purpose = False
    try:
        while True:
            work = work_queue.get()
            cache = None
            cache_entry = None
            try:
                if work is _DEFERRED_STOP:
                    stopped_on_purpose = True
                    return
                cache = cache_ref()
                if cache is None:
                    # The cache was collected; nothing can ever need doing again.
                    stopped_on_purpose = True
                    return
                if work is _DEFERRED_RECONCILE:
                    cache._reconcile_budget_if_pending()
                else:
                    assert isinstance(work, (_AbandonedHolderRelease, _DetachedHandleRelease))
                    cache_entry = work.cache_entry_ref()
                    if cache_entry is not None:
                        if isinstance(work, _AbandonedHolderRelease):
                            # Dequeued means gone: whatever happens to this item from here on - the
                            # handler raising, this thread dying inside it, a fork snapshotting it
                            # mid-drain - it will never be queued again, so the coalescing gate it
                            # closed (CacheRecord.abandonment_release_pending) must open now, not in
                            # the handler and not in a recovery that a raise or a fork can skip. A
                            # finalizer landing between here and the handler queues at most one
                            # duplicate, which drains as a no-op.
                            cache_entry.abandonment_release_pending = False
                            cache._release_abandoned_holder(cache_entry, work.held_first_use, work.hold_epoch)
                        else:
                            cache._release_detached_model_handle(cache_entry)
            except Exception:
                if cache is not None:
                    cache._logger.exception("Error processing deferred model-cache work")
            finally:
                # Drop both references before blocking on the next get(): locals stay bound for as
                # long as this frame lives. `work` may carry a CacheRecord, which transitively holds
                # its model's CPU weights - and _release_abandoned_holder can evict that very
                # record, removing it from the cache AND subtracting its bytes from the RamBudget,
                # so holding it would leave the budget under-reporting a model that is still
                # resident. `cache` must go for the same reason this function takes a weakref at
                # all. A detached-handle item intentionally owns its record through this point;
                # clearing both references before blocking lets the worker release that ownership.
                work = None
                cache = None
                cache_entry = None
    finally:
        # Reached only for an abnormal end (a BaseException - including one raised asynchronously
        # into this thread - or a failure of work_queue.get() itself). The two orderly exits above
        # both mean no shield can outlive the worker: _DEFERRED_STOP is pushed by the
        # cache-collection finalizer, and a collected cache has no records left to shield.
        if not stopped_on_purpose:
            cache = cache_ref()
            if cache is not None:
                try:
                    cache._recover_from_dead_worker(threading.current_thread())
                except Exception:
                    cache._logger.exception("Error recovering from a dead model-cache deferred-work thread")
                cache = None


def _log_best_effort(logger: Any, method: str, message: str) -> None:
    """Report housekeeping failures without allowing a broken logging handler to stop cleanup."""
    try:
        getattr(logger, method)(message)
    except Exception:
        pass


def _run_shutdown_deferred_work(
    cache_ref: "weakref.ReferenceType[ModelCache]", work_queue: "queue.SimpleQueue[object]"
) -> None:
    """Drain abandonment releases after shutdown without depending on the normal worker.

    Shutdown can retain a record for a live first-use claim, then the normal deferred worker can
    die before that claim is dropped. This worker is started by shutdown in an ordinary thread
    context. It also handles detached ownership and the last handle's pending budget reconcile.
    It catches BaseException per item: cleanup must survive the same failures as the normal worker.
    """
    while True:
        work = work_queue.get()
        cache = None
        cache_entry = None
        try:
            if work is _SHUTDOWN_DEFERRED_STOP:
                return
            cache = work.cache if isinstance(work, _DetachedHandleRelease) else cache_ref()
            if cache is None:
                return
            if work is _DEFERRED_RECONCILE:
                cache._handle_reconcile_queued = False
                cache._reconcile_budget_if_pending()
                continue
            assert isinstance(work, (_AbandonedHolderRelease, _DetachedHandleRelease))
            cache_entry = work.cache_entry_ref()
            if cache_entry is not None:
                if isinstance(work, _AbandonedHolderRelease):
                    cache_entry.abandonment_release_pending = False
                    cache._release_abandoned_holder(cache_entry, work.held_first_use, work.hold_epoch)
                else:
                    cache._release_detached_model_handle(cache_entry)
        except BaseException:
            if cache is not None:
                _log_best_effort(cache._logger, "exception", "Error processing shutdown model-cache work")
        finally:
            work = None
            cache = None
            cache_entry = None


class _ModelLoadReadWriteLock:
    """A write-preferring readers-writer lock that serializes model construction against VRAM moves.

    The model load machinery depends on PROCESS-GLOBAL monkey-patches that are not thread-safe:
    model CONSTRUCTION (diffusers `from_pretrained` / `accelerate.init_empty_weights`) temporarily
    replaces `torch.nn.Module.register_parameter` so that every newly-registered parameter is routed
    to the `meta` device. While that patch is installed, ANY `register_parameter` call in ANY thread
    is hijacked onto `meta`. VRAM load/unload uses `nn.Module.load_state_dict(assign=True)`, which
    assigns `Parameter`s via `__setattr__` -> `register_parameter` - so if it runs concurrently with
    a construction on another worker thread, its real weights get stranded on `meta`. That surfaces
    later as "Cannot copy out of meta tensor; no data!" or "unrecognized device meta".

    - Construction takes the WRITE lock (exclusive - no reader and no other writer may run).
    - VRAM load/unload takes the READ lock (shared, so concurrent moves on different GPUs still
      overlap each other; they only block while a construction holds the write lock).

    Write-preferring: once a construction is waiting, new readers queue behind it, so a steady stream
    of VRAM moves from busy workers can't starve a pending load.

    Lock-ordering contract: callers MUST acquire this lock *before* any `ModelCache._lock`, never
    after. Readers do so by taking the read lock around the outer `ModelCache.lock()` call (see
    `LoadedModelWithoutConfig`), and writers around the whole construction (see
    `ModelLoader._load_and_cache`). Acquiring it in the other order - cache lock first, then this
    lock - would risk an AB-BA deadlock with a writer that takes a cache lock during `put()`.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False
        self._writer_thread_id: Optional[int] = None

    @contextmanager
    def read_lock(self) -> Generator[None, None, None]:
        with self._cond:
            # Defer to any active or waiting writer (write-preferring).
            while self._writer_active or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write_lock(self) -> Generator[None, None, None]:
        with self._cond:
            self._writers_waiting += 1
            acquired = False
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
                self._writer_thread_id = threading.get_ident()
                acquired = True
            finally:
                # Decrement even if wait() raises (e.g. an async exception delivered to
                # this thread). Leaking the count would leave read_lock's
                # `_writers_waiting > 0` guard permanently true, blocking every VRAM move
                # in the process for the rest of its life. read_lock needs no equivalent
                # guard: it increments only after its wait loop, so a raising wait() there
                # leaves no state behind.
                self._writers_waiting -= 1
                if not acquired:
                    # Giving up without becoming the writer — wake the readers that were
                    # deferring to us, since nothing else will.
                    self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._writer_thread_id = None
                self._cond.notify_all()

    def write_lock_held_by_current_thread(self) -> bool:
        """True only when the calling thread is the one currently holding the write lock.

        Reads lock state that only the writer itself writes: `_writer_thread_id` is set at acquisition and
        cleared at release, so no extra locking is needed - while this thread holds the write lock, no other
        thread can change these fields, and the worst a racing reader can observe is the released (False) state.
        """
        return self._writer_active and self._writer_thread_id == threading.get_ident()


# Process-global lock guarding the non-thread-safe model load machinery. See _ModelLoadReadWriteLock.
MODEL_LOAD_LOCK = _ModelLoadReadWriteLock()

# Pacing cap for partial-load VRAM moves: `LoadedModelWithoutConfig` splits a long RAM->VRAM
# stream into passes of at most this many bytes, dropping MODEL_LOAD_LOCK's read lock between
# passes. Without this, a multi-GB stream (e.g. a partially-loaded video transformer) holds the
# read lock for its full duration, and because the lock is write-preferring, one construction
# queued behind it stalls every VRAM move on every GPU for that long. The cap bounds any queued
# construction's wait during these streams to roughly one pass; full offloads and the first lock
# pass are not paced. 1 GiB keeps the per-pass overhead (lock churn plus a
# re-scan of the model's state dict) negligible against the transfer itself.
VRAM_MOVE_PASS_BYTES = 1 << 30


def synchronized(method: Callable[..., Any]) -> Callable[..., Any]:
    """A decorator that applies the class's self._lock to the method.

    After the lock is released, any pending peer-eviction request is honored (see
    ModelCache.request_budget_reconcile): a peer whose eviction request found this cache's
    lock contended relies on this hook - without it, nothing re-checks the shared RAM
    budget when the lock frees, and the budget could stay exceeded indefinitely.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            with self._lock:  # Automatically acquire and release the lock
                return method(self, *args, **kwargs)
        finally:
            # Only the outermost frame reconciles: the RLock may still be held by an
            # enclosing synchronized method on this thread, and eviction must not run in
            # the middle of its operation.
            if not self._lock._is_owned():
                try:
                    self._reconcile_budget_if_pending()
                except Exception:
                    # The reconcile is deferrable housekeeping and must not fail the operation
                    # that triggered it. It can still raise (the clear callbacks, budget bookkeeping) -
                    # and this hook runs inside the caller's frame AFTER the method body, so a raise
                    # out of lock_in_ram()/lock() here would propagate before LoadedModel's
                    # unlock-pairing try block is entered, leaking a permanently locked record (the
                    # same shape as a keep-alive Timer.start() failure, handled in _record_activity).
                    # The pending flag is only cleared once the budget is satisfied, so the next lock
                    # release retries.
                    self._logger.exception("Error reconciling the shared RAM budget after a lock release")

    return wrapper


def cuda_device_synchronized(method: Callable[..., Any]) -> Callable[..., Any]:
    """Acquire device-allocation admission before the cache lock for transfer entry points."""
    synchronized_method = synchronized(method)

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with cuda_device_allocation_lock(self._execution_device):
            return synchronized_method(self, *args, **kwargs)

    return wrapper


def record_activity(method: Callable[..., Any]) -> Callable[..., Any]:
    """A decorator that records activity after a method completes successfully.

    Note: This decorator should be applied to methods that already hold self._lock.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        self._record_activity()
        return result

    return wrapper


@dataclass
class CacheEntrySnapshot:
    cache_key: str
    total_bytes: int
    current_vram_bytes: int


@dataclass(frozen=True)
class CacheClearResult:
    models_cleared: int
    bytes_freed: int
    vram_release_refused: bool  # the device refused to return its cached blocks after the drop
    ram_headroom_satisfied: bool = True  # enough configured and live host RAM remained for the request


class CacheMissCallback(Protocol):
    def __call__(
        self,
        model_key: str,
        cache_snapshot: dict[str, CacheEntrySnapshot],
    ) -> None: ...


class CacheHitCallback(Protocol):
    def __call__(
        self,
        model_key: str,
        cache_snapshot: dict[str, CacheEntrySnapshot],
    ) -> None: ...


class CacheModelsClearedCallback(Protocol):
    def __call__(
        self,
        models_cleared: int,
        bytes_requested: int,
        bytes_freed: int,
        cache_snapshot: dict[str, CacheEntrySnapshot],
    ) -> None: ...


# Below this, torch's releasable cache cannot matter to the driver's share of a working-memory reserve (kernel modules
# and library workspaces run to hundreds of MB), and releasing it would cost a device synchronization per lock. The
# same size is the least shortfall worth a trim, or a rescue offload, to close.
_MIN_RELEASABLE_FOR_RESERVE = 256 * MB

# The least a follow-up step asks a partly offloaded model for (`_offload_unlocked_models`). The driver gets memory back
# in allocator chunks (segments of 2-20 MB and up, pool chunks, pages unmapped late), so a step for a remainder of a few
# MB can return nothing, and doubling up from it takes several steps to reach a chunk. 64 MB covers in one step the
# 35-55 MB left after a VAE's partial offload (as measured), and costs at most that much re-streaming later.
_MIN_FOLLOW_UP_OFFLOAD = 64 * MB


@dataclass
class OffloadLedger:
    """What the offloads of one request leave pending (`ModelCache._offload_unlocked_models`): a lock across all its
    paced passes (`_lock_paced` hands one to `lock` and each `continue_lock`), one `make_room_in_vram` call, or one
    reserve release. Nothing outlives the request.

    `peer_trim_left`: whether the request may still run its one trim past a busy peer device (`ModelCache._force_trim`).
    A lock's passes share one; its reserve release on Windows renews it, since a reserve left short hangs there.
    `raise_on_failure`: that trim raises a backend failure instead of logging it (the reserve release on Windows).
    `deferred_bytes`: bytes the pool still holds for the request because a busy device deferred their trim: weights it
    offloaded, or the pool's unused bytes the reserve release counts on. The driver does not see them and an async pool
    or expandable segments credit none of a pool's unused bytes, so without them each paced pass would offload the same
    shortfall again from the next models. They count until a release runs (`TorchDevice.release_epoch` moves past
    `deferred_epoch`, the count when the first of them was deferred), and never for more than the pool's unused bytes,
    which the load's own allocations reuse first. Only the request's own deferrals and the releases that ran count:
    another device's later deferral or a refused release neither settles nor revives them.
    """

    peer_trim_left: bool = True
    raise_on_failure: bool = False
    deferred_bytes: int = 0
    deferred_epoch: int = 0

    def defer(self, nbytes: int, epoch: int) -> None:
        """Credit bytes whose trim a busy device deferred. `epoch` is `TorchDevice.release_epoch()` read before that
        trim was asked for: a release that ran since an earlier deferral has returned those bytes, and one that ran
        in between may have returned these, so neither stays credited."""
        if epoch != self.deferred_epoch:
            self.deferred_bytes = 0
            self.deferred_epoch = epoch
        self.deferred_bytes += nbytes


def _is_integrated_xpu(device: torch.device) -> bool:
    """Whether ``device`` is an Intel integrated GPU, i.e. one whose VRAM *is* system RAM.

    Narrower than ``not device_has_dedicated_vram()``: CPU and MPS also share memory, but their
    keep-RAM-copy behaviour is long-standing and out of scope here.
    """
    return device.type == "xpu" and xpu_device_is_integrated(device) is True


# shortcut: coordinates one process only; multi-process coordination requires a shared reservation.
_INTEGRATED_CUDA_ADMISSION_LOCK = threading.RLock()


@contextmanager
def cuda_device_allocation_lock(device: torch.device) -> Generator[None, None, None]:
    """Serialize allocations across an integrated CUDA device's shared memory pool.

    Dedicated CUDA/ROCm devices yield without locking: their VRAM is not the host pool, the cache lock already
    serializes the transfers that touch it, and out-of-cache allocations on them stay unserialized.
    """
    if device_is_integrated_cuda(device):
        with _INTEGRATED_CUDA_ADMISSION_LOCK:
            yield
    else:
        yield


# Stages of an integrated-CUDA offload, in the order `_offload_unlocked_models` walks them.
_UNLOAD_SHORTFALL, _UNLOAD_REST, _DROP_IDLE, _REVISIT_CPU = range(4)


class ModelCache:
    """A cache for managing models in memory.

    The cache is based on two levels of model storage:
    - execution_device: The device where most models are executed (typically "cuda", "mps", or "cpu").
    - storage_device: The device where models are offloaded when not in active use (typically "cpu").

    The model cache is based on the following assumptions:
    - storage_device_mem_size > execution_device_mem_size
    - disk_to_storage_device_transfer_time >> storage_device_to_execution_device_transfer_time

    A copy of a cached model is kept on the storage_device when `keep_ram_copy_of_weights` retains it (unset
    resolves to off on integrated CUDA, on elsewhere). A subset of the models also have a copy on the
    execution_device.

    Models are moved between the storage_device and the execution_device as necessary. Cache size limits are enforced
    on both the storage_device and the execution_device. The execution_device cache uses a smallest-first offload
    policy. The storage_device cache uses a least-recently-used (LRU) offload policy.

    Note: Neither of these offload policies has really been compared against alternatives. It's likely that different
    policies would be better, although the optimal policies are likely heavily dependent on usage patterns and HW
    configuration.

    A locked entry is pinned into the execution_device: `lock()` returns False only when a paced move needs
    `continue_lock()` to finish the transfer, and `unlock()` releases it.

    Example usage:
    ```
    cache = ModelCache(
        execution_device_working_mem_gb=2.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=False,
    )
    cache.put('runwayml/stable-diffusion-1-5', sd1)
    record = cache.get('runwayml/stable-diffusion-1-5')
    cache.lock(record, working_mem_bytes=None)
    try:
        do_something_on_gpu(record.cached_model)
    finally:
        cache.unlock(record)
    ```
    """

    def __init__(
        self,
        execution_device_working_mem_gb: float,
        enable_partial_loading: bool,
        keep_ram_copy_of_weights: bool,
        max_ram_cache_size_gb: float | None = None,
        max_vram_cache_size_gb: float | None = None,
        execution_device: torch.device | str = "cuda",
        storage_device: torch.device | str = "cpu",
        log_memory_usage: bool = False,
        logger: Optional[Logger] = None,
        keep_alive_minutes: float = 0,
        shared_cpu_weights: SharedCpuWeightsStore | None = SHARED_CPU_WEIGHTS,
        ram_budget: RamBudget | None = None,
        reserve_vram_gb: float = 0.0,
    ):
        """Initialize the model RAM cache.

        :param execution_device_working_mem_gb: The amount of working memory to keep on the GPU (in GB) i.e. non-model
            VRAM.
        :param enable_partial_loading: Whether to enable partial loading of models.
        :param max_ram_cache_size_gb: The maximum amount of CPU RAM to use for model caching in GB. This parameter is
            kept to maintain compatibility with previous versions of the model cache, but should be deprecated in the
            future. If set, this parameter overrides the default cache size logic.
        :param max_vram_cache_size_gb: The amount of VRAM to use for model caching in GB. This parameter is kept to
            maintain compatibility with previous versions of the model cache, but should be deprecated in the future.
            If set, this parameter overrides the default cache size logic.
        :param execution_device: Torch device to load active model into [torch.device('cuda')]
        :param storage_device: Torch device to save inactive model in [torch.device('cpu')]
        :param log_memory_usage: If True, a memory snapshot will be captured before and after every model cache
            operation, and the result will be logged (at debug level). There is a time cost to capturing the memory
            snapshots, so it is recommended to disable this feature unless you are actively inspecting the model cache's
            behaviour.
        :param logger: InvokeAILogger to use (otherwise creates one)
        :param keep_alive_minutes: How long to keep models in cache after last use (in minutes). 0 means keep indefinitely.
        :param shared_cpu_weights: Process-global store that lets per-device caches share a single CPU copy of each
            model's weights (see SharedCpuWeightsStore). Defaults to the global store so that, in multi-GPU mode, a
            model loaded on multiple GPUs occupies RAM only once. Pass None to disable sharing for this cache.
        :param ram_budget: Optional shared RamBudget used as the single global RAM authority across all per-device
            caches. When provided, eviction decisions are made against the deduplicated, system-wide RAM total rather
            than this cache's local (double-counted) sum. When None, the cache uses its own local RAM accounting.
        :param reserve_vram_gb: VRAM (in GB) to subtract from the available memory budget.
        """
        self._shared_cpu_weights = shared_cpu_weights
        self._ram_budget = ram_budget
        self._budget_counts_store = (
            ram_budget is not None and shared_cpu_weights is not None and ram_budget.counts_store(shared_cpu_weights)
        )
        self._enable_partial_loading = enable_partial_loading
        self._keep_ram_copy_of_weights = keep_ram_copy_of_weights
        # Notices already emitted, keyed by (topic, device), so each is logged once rather than
        # on every model load.
        self._warned_once: set[tuple[str, str]] = set()
        self._execution_device_working_mem_gb = execution_device_working_mem_gb
        self._execution_device: torch.device = torch.device(execution_device)
        self._storage_device: torch.device = torch.device(storage_device)

        self._max_ram_cache_size_gb = max_ram_cache_size_gb
        self._max_vram_cache_size_gb = max_vram_cache_size_gb
        self._reserve_vram_gb = reserve_vram_gb

        self._logger = PrefixedLoggerAdapter(
            logger or InvokeAILogger.get_logger(self.__class__.__name__), "MODEL CACHE"
        )
        self._log_memory_usage = log_memory_usage
        self._stats: Optional[CacheStats] = None

        self._cached_models: Dict[str, CacheRecord] = {}
        self._cache_stack: List[str] = []
        # Locks on this cache's records, detached ones included (see `locks_held`); changed only with `_lock` held.
        self._locks_held = 0

        self._ram_cache_size_bytes = self._calc_ram_available_to_model_cache()

        # A lock applied to all public method calls to make the ModelCache thread-safe.
        # At the time of writing, the ModelCache should only be accessed from two threads:
        # - The graph execution thread
        # - Requests to empty the cache from a separate thread
        self._lock = threading.RLock()
        # Set by a peer whose eviction request found this cache's lock contended; honored
        # by the synchronized-decorator hook as soon as the current operation releases the
        # lock. See request_budget_reconcile / _reconcile_budget_if_pending.
        self._budget_reconcile_pending = threading.Event()
        self._handle_reconcile_queued = False

        self._on_cache_hit_callbacks: set[CacheHitCallback] = set()
        self._on_cache_miss_callbacks: set[CacheMissCallback] = set()
        self._on_cache_models_cleared_callbacks: set[CacheModelsClearedCallback] = set()

        # Keep-alive timeout support
        self._keep_alive_minutes = keep_alive_minutes
        self._last_activity_time: Optional[float] = None
        self._timeout_timer: Optional[threading.Timer] = None
        self._shutdown_event = threading.Event()
        # Whether `_delete_cache_entry` has said once that a model left with page-locked weights.
        self._pinned_eviction_logged = False
        self._deferred_work_queue: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._deferred_work_thread: Optional[threading.Thread] = None
        self._deferred_work_finalizer: Optional[weakref.finalize] = None
        self._shutdown_deferred_work_queue: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._shutdown_deferred_work_thread: Optional[threading.Thread] = None
        self._shutdown_deferred_work_finalizer: Optional[weakref.finalize] = None
        self._shutdown_deferred_worker_start_lock = threading.Lock()
        # Detached records stay strong until their finalizer release is handled. Queue items are
        # weak, so an attached record can still be evicted and collected before a delayed callback.
        self._detached_handle_records: list[CacheRecord] = []

        if ram_budget is not None:
            ram_budget.register_cache(self)

    def on_cache_hit(self, cb: CacheHitCallback) -> Callable[[], None]:
        self._on_cache_hit_callbacks.add(cb)

        def unsubscribe() -> None:
            self._on_cache_hit_callbacks.discard(cb)

        return unsubscribe

    def on_cache_miss(self, cb: CacheMissCallback) -> Callable[[], None]:
        self._on_cache_miss_callbacks.add(cb)

        def unsubscribe() -> None:
            self._on_cache_miss_callbacks.discard(cb)

        return unsubscribe

    def on_cache_models_cleared(self, cb: CacheModelsClearedCallback) -> Callable[[], None]:
        self._on_cache_models_cleared_callbacks.add(cb)

        def unsubscribe() -> None:
            self._on_cache_models_cleared_callbacks.discard(cb)

        return unsubscribe

    @property
    def execution_device(self) -> torch.device:
        """Return the default execution device this cache loads models onto."""
        return self._execution_device

    @property
    def shared_cpu_weights(self) -> SharedCpuWeightsStore | None:
        """The process-global store this cache deduplicates CPU weights into, or None if disabled.

        Exposed so the loader can check (via `peek`) whether another device already holds a model's
        canonical CPU weights and adopt them at construction time instead of re-reading from disk.
        """
        return self._shared_cpu_weights

    def set_ram_budget(self, ram_budget: RamBudget) -> None:
        """Attach the shared global RamBudget after construction.

        Used by the model manager once all per-device caches exist and the global cap has been
        computed from their individual sizes (see ModelManagerService.build_model_manager).
        """
        self._ram_budget = ram_budget
        self._budget_counts_store = self._shared_cpu_weights is not None and ram_budget.counts_store(
            self._shared_cpu_weights
        )
        ram_budget.register_cache(self)

    @property
    def local_ram_cache_size_bytes(self) -> int:
        """The RAM cache size this cache computed for itself (from max_cache_ram_gb or the heuristic).

        Used by the model manager to seed the global RamBudget cap when no explicit limit is set.
        """
        return self._ram_cache_size_bytes

    @property
    @synchronized
    def stats(self) -> Optional[CacheStats]:
        """Return collected CacheStats object."""
        return self._stats

    @stats.setter
    @synchronized
    def stats(self, stats: CacheStats) -> None:
        """Set the CacheStats object for collecting cache statistics."""
        self._stats = stats
        # Populate the cache size in the stats object when it's set. Prefer the global budget cap
        # (the real system-wide limit) when one is attached.
        if self._stats is not None:
            self._stats.cache_size = (
                self._ram_budget.max_bytes if self._ram_budget is not None else self._ram_cache_size_bytes
            )

    def _record_activity(self) -> None:
        """Record model activity and reset the timeout timer if configured.

        Note: This method should only be called when self._lock is already held.
        """
        # Retry detached cleanup on every activity. A failed dedicated-worker start can happen on
        # a live cache too, and the strong detached-record owner must not wait for shutdown.
        if self._detached_handle_records:
            self._ensure_shutdown_deferred_worker(blocking=False)
        # A shut-down cache must not arm a new timer: shutdown() is idempotent (it returns early
        # once the event is set), so a timer armed by a post-shutdown operation would never be
        # cancelled by a later shutdown() and would outlive the cache it belongs to.
        if self._shutdown_event.is_set():
            return
        if self._keep_alive_minutes <= 0:
            return

        self._last_activity_time = time.time()

        # Cancel any existing timer
        if self._timeout_timer is not None:
            self._timeout_timer.cancel()

        # Start a new timer
        timeout_seconds = self._keep_alive_minutes * 60
        self._timeout_timer = threading.Timer(timeout_seconds, self._on_timeout)
        # Set as daemon so it doesn't prevent application shutdown
        self._timeout_timer.daemon = True
        try:
            self._timeout_timer.start()
        except RuntimeError:
            # Thread/pid exhaustion (RLIMIT_NPROC, a container's pids.max). The keep-alive timer is
            # an optimization; it must not fail the cache operation that triggered it. Every
            # @record_activity method runs this AFTER its real work - e.g. lock_in_ram() has already
            # incremented the record's lock count - so an exception here would propagate to callers
            # like LoadedModelWithoutConfig.model_in_ram() before their unlock-pairing try block is
            # entered, leaking a permanent pin. Swallow it: the next activity re-arms the timer.
            self._timeout_timer = None
            self._logger.warning(
                "Could not start the model-cache keep-alive timer; the keep-alive timeout is disabled until the "
                "next cache activity."
            )
            return
        self._logger.debug(f"Model cache activity recorded. Timeout set to {self._keep_alive_minutes} minutes.")

    @synchronized
    @record_activity
    def _on_timeout(self) -> None:
        """Called when the keep-alive timeout expires. Clears the model cache."""
        if self._shutdown_event.is_set():
            return

        # Double-check if there has been activity since the timer was set
        # This handles the race condition where activity occurred just before the timer fired
        if self._last_activity_time is not None and self._keep_alive_minutes > 0:
            elapsed_minutes = (time.time() - self._last_activity_time) / 60
            if elapsed_minutes < self._keep_alive_minutes:
                # Activity occurred, don't clear cache
                self._logger.debug(
                    f"Model cache timeout fired but activity detected {elapsed_minutes:.2f} minutes ago. "
                    f"Skipping cache clear."
                )
                return

        # Check if there are any unlocked models that can be cleared
        unlocked_models = [key for key, entry in self._cached_models.items() if not entry.is_locked]

        if len(unlocked_models) > 0:
            self._logger.info(
                f"Model cache keep-alive timeout of {self._keep_alive_minutes} minutes expired. "
                f"Clearing {len(unlocked_models)} unlocked model(s) from cache."
            )
            # Clear the cache by requesting a very large amount of space.
            # This is the same logic used by the "Clear Model Cache" button.
            # Using 1000 GB ensures all unlocked models are removed.
            self._make_room_internal(1000 * GB)
        elif len(self._cached_models) > 0:
            # All models are locked, don't log at info level
            self._logger.debug(
                f"Model cache timeout fired but all {len(self._cached_models)} model(s) are locked. "
                f"Skipping cache clear."
            )
        else:
            self._logger.debug("Model cache timeout fired but cache is already empty.")

    @synchronized
    def shutdown(self) -> None:
        """Shutdown the model cache: cancel any pending timers and evict the resident records."""
        if self._shutdown_event.is_set():
            # A finalizer may have queued detached cleanup while the dedicated worker could not
            # start. Retry on an explicit later shutdown call so the strong detached-record owner
            # is not stranded until process exit.
            if self._detached_handle_records:
                self._ensure_shutdown_deferred_worker()
            return
        self._shutdown_event.set()
        # The deferred worker is deliberately NOT stopped here. The sweep below retains records
        # still owned by a live LoadedModel wrapper or claimed admission; a wrapper that has not
        # yet locked its record may simply be dropped instead of used, so its finalizer-initiated
        # release, carried by the worker, is then the only event left that can evict the record.
        # Stopping the worker at shutdown would strand such records (and their shared-store
        # references and budget bytes) for the life of the process. The worker parks on its queue
        # and is stopped by the cache-collection finalizer
        # registered in _ensure_deferred_worker when the ModelCache itself is finally dropped.
        if self._timeout_timer is not None:
            self._timeout_timer.cancel()
            self._timeout_timer = None
        # If no live worker remains, the shields it was carrying releases for have nothing left to
        # lift them and would make the sweep below stale-retain their records forever: the
        # wrappers' finalizer releases were (or will be) dropped by the dispatch check, and no
        # unlock() is coming for a never-locked holder. Lift them now so the sweep can evict those
        # records (see _recover_stranded_shields for the trade this takes).
        #
        # The condition is "no live worker", not "a dead thread still in the slot": a worker that
        # ran its own dying recovery retires the slot, and an empty slot means just as surely that
        # nothing is left to carry a release. Keying on the dead thread would skip this lift in
        # exactly the case the dying recovery deliberately leaves for it - a grace it declined to
        # touch because the cache was still live at the time.
        if self._deferred_work_thread is None or not self._deferred_work_thread.is_alive():
            try:
                self._recover_stranded_shields()
            except Exception:
                _log_best_effort(self._logger, "exception", "Error recovering model-cache shields during shutdown")
        # Evict the resident records now rather than merely releasing their shared-store
        # references. Releasing while retaining the records would make the accounting lie two
        # ways: the store stops counting bytes whose tensors the retained wrappers still hold (so
        # a post-shutdown load of the same key on a peer cache registers a duplicate canonical
        # alongside the still-resident released copy), and a later eviction of such a record -
        # put() after shutdown() is reachable, see the note in put() - reads uses_shared_weights
        # as already-False and debits the non-shared budget for bytes that were admitted as
        # shared. Routing through _delete_cache_entry() keeps store ownership until the record
        # itself goes away, so the accounting stays truthful at every point. The release must be
        # synchronous regardless: waiting for collection would leave the refcounts to the
        # wrappers' finalizers - which only ENQUEUE, and at teardown there may be no later store
        # operation to drain the queue. shutdown() runs in a normal thread context, so the direct
        # (locking) release inside _delete_cache_entry() is safe here.
        #
        # Records still in use keep their references: entries locked by an in-flight generation,
        # entries with a first-use wrapper hold, and entries with a claimed admission are marked
        # stale instead. Their eventual release evicts them through this same path: unlock() once
        # the generation lets go, or the appropriate claim/finalizer release if it is abandoned.
        # Without this protection, shutdown() racing the gap between retrieval and __enter__()
        # would evict the record its holder is about to lock, releasing shared-store ownership
        # while the tensors remain live and allowing a peer to mint a duplicate canonical copy.

        # An admission whose load never came back for it is NOT retained here, and needs no
        # special case to avoid it: the loaders claim their admissions (put(claim_admission=True)),
        # so a load cancelled or errored between its put() and its retrieval drops that claim by
        # dying, and the claim's release - the same abandonment path a dropped LoadedModel takes -
        # evicts the record with its shared-store reference and its budget bytes. Without it, the
        # put()-set grace on such a record had no releaser left after shutdown (its other two are
        # the loader's own get() -> lock() and the sweep at the top of the NEXT put(), which is no
        # longer guaranteed to run), and the sweep below stale-RETAINED the record for the life of
        # the cache object (JPPhoto review, 2026-08-30).
        #
        # `awaiting_first_use` is deliberately excluded from the shutdown shield. It is an
        # unowned grace period set by an unclaimed put(), with no wrapper or finalizer able to
        # release it when the load is cancelled before get(). Production loaders use
        # claim_admission=True for this gap; an unclaimed admission must not pin model state after
        # shutdown has removed its next-put sweep backstop.
        #
        # Marked stale BEFORE the shield is consulted, not after. A hold-less abandonment
        # (release_first_use_grace) decides lock-free whether it owes the queue an eviction: it
        # clears its grace, then reads is_stale, and queues nothing for a record that is not
        # stale - the record is ordinarily evictable, so nothing is owed. Consulting the shield
        # first and marking afterwards opens a two-step window that such a finalizer can land
        # in: the shield is read as standing, the finalizer clears it and reads not-stale, and
        # the mark then retains a record with no lock, no shield, no queued item and nothing
        # left to evict it. Marking first closes it in both orders: a finalizer that reads the
        # mark queues the eviction; one that read before it was written has already cleared its
        # shield (the clear precedes the read), so the check below finds the record unshielded
        # and evicts it here. The same holds for a claim dying concurrently - its weak reference
        # is dead before its finalizer runs. A record evicted below carries a stale mark nobody
        # will read; every later reader of a detached record is gated on identity first.
        models_cleared = 0
        bytes_freed = 0
        for cache_entry in list(self._cached_models.values()):
            cache_entry.is_stale = True
            if not (cache_entry.is_locked or cache_entry.first_use_holds > 0 or cache_entry.admission_in_flight):
                bytes_freed += self._delete_cache_entry(cache_entry)
                models_cleared += 1

        # A claimed admission or first-use wrapper can still be released after the normal worker
        # dies. Give those finalizers a shutdown-specific queue and worker that does not share the
        # normal worker's failure state.
        detached_handles_pending = bool(self._detached_handle_records)
        if detached_handles_pending and (
            self._deferred_work_thread is None or not self._deferred_work_thread.is_alive()
        ):
            # A finalizer may have queued a detached release just before shutdown while the normal
            # worker was already dead. Revive it so that pre-shutdown queue items are not stranded.
            self._ensure_deferred_worker()
        if detached_handles_pending or any(
            entry.first_use_holds > 0 or entry.admission_in_flight or entry.abandonment_release_pending
            for entry in self._cached_models.values()
        ):
            self._ensure_shutdown_deferred_worker()

        if models_cleared:
            self._notify_models_cleared(
                models_cleared=models_cleared,
                bytes_requested=0,
                bytes_freed=bytes_freed,
            )

    @synchronized
    @record_activity
    def put(
        self,
        key: str,
        model: AnyModel,
        execution_device: Optional[torch.device] = None,
        prefetch: bool = False,
        claim_admission: bool = False,
        *,
        adoption: SharedCpuWeightsPin | None = None,
    ) -> Optional[FirstUseClaim]:
        """Add a model to the cache.

        Args:
            key: Cache key for the model
            model: The model to cache
            execution_device: Optional device to use for this specific model. If None, uses the cache's default
                execution_device. Use torch.device("cpu") to force a model to run on CPU.
            prefetch: The model is being cached opportunistically (e.g. the unused submodels of a
                single-file pipeline load) and no loader will retrieve it after this call. It is
                admitted without the post-admission grace, so budget reconciles may evict it
                immediately -- and it is refused outright once the cache has shut down, where
                nothing is guaranteed to evict it either.
            claim_admission: Shield the new record with an owned admission claim and return the
                claim that owns it (None only if this call was a no-op because the key was already
                resident; a claim armed while no worker could be started carries no hold, but still
                owns the window - see FirstUseClaim).
                Every loader that is going to retrieve the record it just admitted should ask for
                one and hold it until its retrieval has armed a claim of its own: an owned shield
                cannot outlive its load, so a load that is cancelled or errors before its
                retrieval releases the admission by dying, instead of leaving a grace standing
                that nothing can clear (see shutdown()).
            adoption: Source pin passed by the loader so a full reservation can release it early.
        """
        if key in self._cached_models:
            self._logger.debug(
                f"Attempted to add model {key} ({model.__class__.__name__}), but it already exists in the cache. No action necessary."
            )
            return None

        # Start (or revive) the worker before mutating cache state. Every deferred task concerns an
        # admitted record, so this makes later dispatch queue-only while avoiding a thread for an
        # unused cache.
        self._ensure_deferred_worker()

        # Any entry still carrying the post-admission grace belongs to an earlier load: cold loads
        # are serialized under MODEL_LOAD_LOCK's write lock and each load's only graced put() is
        # its final one, so a flag that survives to the next admission is stale - its loader
        # either errored out before retrieving the model or dropped the LoadedModel without ever
        # locking it. Clear such flags so an orphaned record cannot dodge budget reconciles
        # indefinitely. Only the put()-set grace is swept: an entry whose LoadedModel wrapper is
        # already constructed is tracked by first_use_holds instead, which a concurrent cold load
        # must NOT clear - a node may retrieve several models before entering any of their
        # contexts - and whose release is guaranteed by the wrapper's finalizer rather than by
        # this sweep. (An entry retrieved but with no wrapper hold yet loses its shield here; if
        # a reconcile then evicts it, lock() falls back to the tolerated issue-7513 path and
        # proceeds on the detached record.)
        for stale_entry in self._cached_models.values():
            stale_entry.awaiting_first_use = False

        # A shut-down cache that could not start a worker just now has no releaser to offer any
        # new admission and no guarantee of a future cache operation to stand in for one: no
        # worker to drain an abandonment release, and no later put() to run make_room or the
        # sweep below. A record admitted here whose loader then dies before retrieving it - a
        # claimed admission's claim dropped, a wrapper dropped un-entered - would be stale,
        # unshielded and pinned, with its shared-store reference and budget bytes, for the life
        # of the cache object; the queued abandonment release its finalizer leaves cannot help,
        # because nothing will drain it (JPPhoto review, 2026-09-04). So every admission is
        # refused in this state, the same standard the post-shutdown prefetch is already refused
        # under below, and for the same reason. A load racing shutdown into a thread-exhausted
        # process is failing regardless (its retrieval raises IndexError, exactly as a refused
        # prefetch's would); refusing here trades that already-doomed load for the certainty that
        # nothing is left pinned.
        #
        # First, though, reclaim any record ALREADY stranded this way - one admitted while a
        # worker was alive, retained by the shutdown sweep for a live holder, then orphaned when
        # that worker died with the holder's abandonment release undrained. This is the same
        # terminal sweep the dying worker runs (_recover_from_dead_worker), making the same
        # trade: a live un-entered wrapper whose hold the recovery above just zeroed loses its
        # record here and falls back to the tolerated issue-7513 detached path, while a record
        # whose admitting load is still running is owned by the loader's claim
        # (CacheRecord.admission_claim_ref) and is left alone. It is run here, not in
        # _ensure_deferred_worker's failure branch, because that branch also runs under
        # register_first_use_hold in the same lock frame as a lookup, where the record just
        # handed to the retriever is exactly what the sweep would evict; in put() the only record
        # in anyone's hands is the one this call has not inserted yet (cold loads are serialized
        # under MODEL_LOAD_LOCK's write lock, so no other load is between its own put() and its
        # retrieval while this one runs).
        if self._shutdown_event.is_set() and (
            self._deferred_work_thread is None or not self._deferred_work_thread.is_alive()
        ):
            self._evict_stale_unshielded_entries()
            self._logger.debug(
                f"Refusing admission of {key} into a shut-down cache with no deferred worker: "
                "nothing would be guaranteed to release it."
            )
            return None

        # A prefetch admission into a cache that has already shut down has no *guaranteed*
        # releaser -- the same standard the post-admission grace is withheld under, below.
        # Prefetch is the promise that no loader will come back for this record, so there is no
        # get() -> lock() -> unlock() to run the stale eviction below, no wrapper whose finalizer
        # could carry an abandonment release, and no claim whose expiry could stand in for
        # either. What is left are the paths that may or may not run -- another admission's
        # make_room, a budget reconcile, a peer's eviction request, the eviction sweep of a worker
        # death -- and after shutdown not one of them is guaranteed to come. The record is
        # therefore reclaimable only by luck, and otherwise holds its model, its shared-store
        # reference and its budget charge until the cache object is collected.
        #
        # Refusing costs only a reload. The sole caller (the single-file pipeline's submodel
        # prefetch) takes the submodel it was actually asked for from the pipeline object, not
        # from the cache, and discards the rest with the pipeline; a later load reads them from
        # disk again.
        #
        # Placement, each bound of which is load-bearing:
        # - after _ensure_deferred_worker() above, because a post-shutdown prefetch must still
        #   revive the worker that carries the shutdown-retained records' abandonment releases;
        # - after the stale-grace sweep above, because on a shut-down cache with a LIVE worker
        #   that sweep is the only backstop a stale grace has left (shutdown() runs the recovery
        #   only when no worker is alive), so returning above it would strand the very kind of
        #   record this method is careful never to strand. (The worker-less shut-down case has
        #   already returned above - every admission is refused there, prefetch included - so
        #   this refusal only ever fires with a LIVE worker present.);
        # - before _make_room_internal below, so nothing resident is evicted to house a model this
        #   call is about to refuse.
        if prefetch and self._shutdown_event.is_set():
            self._logger.debug(
                f"Refusing prefetch admission of {key} into a cache that has been shut down: "
                "nothing will retrieve it, and nothing is guaranteed to release it."
            )
            return None

        size = calc_model_size_by_data(self._logger, model)

        # Use the provided execution device, or fall back to the cache's default
        effective_execution_device = execution_device if execution_device is not None else self._execution_device

        # Partial loading needs a device whose residency is worth bounding.
        # - When running on CPU, there is no 'loading' to do.
        # - When running on MPS, memory is shared with the CPU, so the default OS memory management already handles this
        #   well.
        # - An Intel integrated GPU shares memory the same way, but is deliberately included: it is the only bounded
        #   loading path there. partial_load_to_vram() respects vram_available, whereas the full-load path ignores it
        #   ("no choice but to try and fit it all"), and on Linux that overshoot is an uncatchable OOM-kill rather than
        #   a degraded load. Combined with keep_ram_copy=False below, streaming moves weights rather than copying them.
        running_with_dedicated_vram = device_has_dedicated_vram(effective_execution_device)
        integrated_xpu = _is_integrated_xpu(effective_execution_device)
        supports_partial_loading = (
            running_with_dedicated_vram or integrated_xpu or device_is_integrated_cuda(effective_execution_device)
        )

        # The model manager resolves automatic topology policy for CUDA. Integrated XPU always drops
        # the duplicate CPU copy because its device residency is system RAM.
        keep_ram_copy = self._keep_ram_copy_of_weights and not integrated_xpu

        # Overriding a setting the user turned on is worth saying once, rather than leaving someone
        # to wonder why it made no difference.
        if self._keep_ram_copy_of_weights and integrated_xpu:
            self._warn_once(
                "keep_ram_copy",
                effective_execution_device,
                f"`keep_ram_copy_of_weights` is enabled but is being ignored on {effective_execution_device}: "
                "it is an integrated GPU, whose VRAM is system RAM, so a RAM copy would double each model's "
                "footprint against the same memory. Weights are moved rather than copied.",
            )

        store = self._shared_cpu_weights
        if adoption is not None and (store is None or not isinstance(model, torch.nn.Module)):
            raise RuntimeError("Adoption requires a module and a shared CPU weights store.")
        reservation: AbstractContextManager[bool] = nullcontext(False)
        if store is not None and isinstance(model, torch.nn.Module):
            check_match = keep_ram_copy and self._budget_counts_store
            if check_match or adoption is not None:
                reservation = store.pin_for_admission(key, model if check_match else None, size, adoption)

        with reservation as shares_reservation:
            self._make_room_internal(0 if shares_reservation else size)

            # Inject custom modules into the model.
            if isinstance(model, torch.nn.Module):
                apply_custom_layers_to_model(model)

            if isinstance(model, torch.nn.Module) and supports_partial_loading and self._enable_partial_loading:
                wrapped_model = CachedModelWithPartialLoad(
                    model,
                    effective_execution_device,
                    keep_ram_copy=keep_ram_copy,
                    shared_store=store,
                    cache_key=key,
                )
            else:
                wrapped_model = CachedModelOnlyFullLoad(
                    model,
                    effective_execution_device,
                    size,
                    keep_ram_copy=keep_ram_copy,
                    shared_store=store,
                    cache_key=key,
                )

        # awaiting_first_use protects an unclaimed new entry from the asynchronous eviction paths
        # (budget reconcile, peer-requested eviction) until the loader locks it - see CacheRecord.
        # A claimed admission uses its owned claim as the authoritative shield instead: unlike this
        # unowned grace, that claim remains observable after worker recovery and can be honored by
        # synchronous eviction paths too. A prefetch admission gets no grace: nothing will come
        # back for it, so it must stay ordinarily evictable.
        #
        # Neither does an unclaimed admission made while no deferred worker is running to release
        # the grace if the loader abandons the model (a worker that could not be started under thread
        # exhaustion, or one lost to an unexpected error before this put()'s restart attempt
        # could succeed): the flag would never be cleared, leaving the record permanently
        # invisible to every asynchronous eviction path while its bytes stay charged to the
        # shared budget. Without the grace the record is merely ordinarily evictable; lock()
        # still clears the flag on the normal path, so nothing changes when the worker is
        # healthy.
        #
        # Nor does an unclaimed admission after shutdown() (Invoker.stop() stops model_manager before
        # session_processor, so an in-flight generation can land here). The grace has exactly two
        # releasers: the loader's own forward progress (get() -> lock(), or the wrapper's
        # abandonment finalizer once one exists), and the sweep at the top of the NEXT put(). A
        # load cancelled between this put() and the LoadedModel's construction - no wrapper, so no
        # finalizer - depends entirely on that sweep, and after shutdown no further put() is
        # guaranteed to come: the flag would stand for the life of the process, hiding the record
        # from every asynchronous eviction path while its bytes stay charged to the shared budget.
        # Withholding it costs only the shield: the record is ordinarily evictable, is_stale below
        # makes its eventual release evict it, and a loader that does come back gets the same
        # first_use_holds shield as any other wrapper. A loader that claimed its admission is
        # covered between put() and get() regardless, by the claim it holds (see the arming at
        # the end of this method) - a shield that needs no worker and no grace. An unclaimed
        # admission is not: if an eviction wins the race to it while its loader is still between
        # put() and get(), that get() raises rather than falling back - the same trade the
        # synchronous paths (make_room, drop_model) have always made against this flag, taken
        # here only for admissions into an already-shut-down cache.
        #
        # A claimed admission does not get the unowned grace: the record's weak reference to the
        # claim (see the arming at the end of this method, and CacheRecord.admission_claim_ref) is
        # the authoritative shield. It survives worker recovery and is honored by every eviction
        # path, while the claim's finalizer makes the record ordinary again when the load dies.
        worker_running = self._deferred_work_thread is not None and self._deferred_work_thread.is_alive()
        shutting_down = self._shutdown_event.is_set()
        cache_record = CacheRecord(
            key=key,
            cached_model=wrapped_model,
            awaiting_first_use=not prefetch and not claim_admission and worker_running and not shutting_down,
        )
        # An admission after shutdown() (reachable, see above) missed the shutdown sweep, so
        # nothing would ever evict it: mark it stale at birth so its final release - unlock(), or
        # the abandonment path - evicts it instead of leaving it resident until process exit.
        if shutting_down:
            cache_record.is_stale = True
        self._cached_models[key] = cache_record
        self._cache_stack.append(key)
        # Account this model's RAM in the global budget. Shared weights are tracked once by the
        # SharedCpuWeightsStore; only non-deduplicated models are added to the budget's non-shared
        # total (a non-shared model resident on N devices correctly counts N times).
        if self._ram_budget is not None and not wrapped_model.uses_shared_weights:
            self._ram_budget.add_non_shared(wrapped_model.total_bytes(), cache=self)
        self._logger.debug(
            f"Added model {key} (Type: {model.__class__.__name__}, Wrap mode: {wrapped_model.__class__.__name__}, Model size: {size / MB:.2f}MB)"
        )

        if self._ram_budget is not None and self._ram_budget.available() < 0:
            # Admission left the shared budget exceeded: make-room above exhausted this cache's
            # own evictable entries, and best-effort peer eviction fell short (a peer's lock was
            # contended, or the remaining RAM is held by locked in-use entries). Record a
            # reconcile request on every peer so each sheds unlocked entries as soon as it can -
            # the cap must not stay exceeded merely because a peer was busy at the moment we
            # asked. This runs after the new model is counted so the peers' budget checks see
            # the true (exceeded) state.
            for peer in self._ram_budget.peer_caches(exclude=self):
                peer.request_budget_reconcile()
            # If the overshoot is held by THIS cache's own locked entries, the peers may have
            # nothing to evict. That case is handled by unlock(): any unlock that leaves the
            # shared budget exceeded records a reconcile request on its own cache, so the entry
            # that eventually becomes evictable triggers the reconcile itself. (A request on
            # self here would be worse than useless: _make_room_internal already evicted
            # everything unlocked, so the only entry a self-reconcile could ever claim is the
            # model just admitted - evicting it out from under its own loader.)

        # Synced once the admission is committed and after any inline reconcile above, so the
        # figure reflects post-reconcile usage; every path below returns, so this is the last
        # point common to unclaimed and claimed admissions.
        self._sync_current_stats()
        # Shield the put() -> retrieval window with an owned claim when the caller asked for one.
        # The claim lives in the loader's frame, so a load cancelled or
        # errored before its retrieval releases it by dying - which is what lets shutdown() retain
        # a claimed admission for a load that is really still in flight (whose local still holds
        # these very tensors) while retiring the unowned graces that nothing can release. The
        # loader hands the shield over to its retrieval's own claim and drops this one.
        #
        # Armed last, once the admission is fully committed. _claim_first_use can raise
        # (weakref.finalize allocates, and this cache runs at the RAM ceiling by design), and a
        # raise between the record's insertion above and the budget accounting would leave a
        # resident, store-owning record that the budget never counted - whose eventual eviction
        # then debits bytes it never added, permanently stealing another record's charge (the
        # debit is clamped to what this cache has tracked). Everything above this point is
        # committed, so the worst a failure here costs is the claim: the record is an ordinary
        # admission, exactly as if the caller had not asked to claim it.
        if not claim_admission or prefetch:
            return None
        admission_claim = self._claim_first_use(cache_record)
        if admission_claim is not None:
            # The record's weak reference to the claim - not the hold, and not the grace - is what
            # actually shields this window (see CacheRecord.admission_claim_ref): it expires with
            # the loader's frame, so no event has to release it, and neither a worker death
            # (which zeroes holds) nor another holder's abandonment (which clears the grace) can
            # strip it while the load is still running. On a LIVE cache the claim is minted even
            # when no worker is running to carry a hold (a hold-less claim, hold_epoch=None): the
            # record is not stale there, so it just becomes ordinary cache content once the load
            # is done, and the ownership still keeps a concurrent worker-less admission's sweep
            # from mistaking a running load for an abandoned one. On a shut-down worker-less
            # cache the admission never reaches this point - it was refused above - so no
            # unreleasable claimed record is ever created.
            cache_record.admission_claim_ref = weakref.ref(admission_claim)
        return admission_claim

    def _warn_once(self, topic: str, device: torch.device, message: str) -> None:
        """Log `message` the first time `topic` arises for `device`.

        Undecorated on purpose: only ever called from put(), which already holds the cache lock
        and records activity.
        """
        key = (topic, str(device))
        if key in self._warned_once:
            return
        self._warned_once.add(key)
        self._logger.warning(message)

    def cached_model_keys(self) -> set[str]:
        """Return the base model keys of every model currently resident in this cache.

        Used by the session queue's device-affinity heuristic to prefer pending items whose
        models are already warm on the claiming device. Two properties matter to that caller:

        - Entries keyed by `get_model_cache_key` are reported without their optional submodel, role,
          and storage suffixes so they match plain model keys; a part of a model loaded from its file
          (`get_model_part_cache_key`) reports its model. Entries keyed by
          filesystem path alone (`load_model_from_path`) are excluded: a path - or the bare Windows
          drive letter that splitting ``C:\\...`` on ``:`` would leave - is not a model key, and
          such short strings would corrupt substring-based affinity scoring.
        - Non-blocking: the cache lock is held across long operations (VRAM transfers, cache
          clears), and this feeds an opportunistic scheduling heuristic - returning an empty set
          when the lock is contended is better than stalling a worker's dequeue. For the same
          reason, a pending budget reconcile observed at release time is handed to a background
          thread rather than performed inline.
        """
        if not self._lock.acquire(blocking=False):
            return set()
        try:
            base_keys = (key.split(":", 1)[0] for key in self._cached_models)
            return {k for k in base_keys if len(k) >= 16 and "/" not in k and "\\" not in k}
        finally:
            self._lock.release()
            # This manual release must honor a pending budget reconcile just like the
            # synchronized-decorator hook: a peer whose request found the lock held by this
            # method relies on the release to process the flag (see request_budget_reconcile).
            # But reconciliation evicts models and runs gc.collect(), which can pause for
            # seconds - running it inline would break this method's no-stall contract. Hand the
            # work to the cache's background worker instead: it may wait on the cache lock and do
            # the slow work; this caller returns immediately.
            if self._ram_budget is not None and self._budget_reconcile_pending.is_set() and not self._lock._is_owned():
                self._dispatch_deferred(_DEFERRED_RECONCILE)

    def release_first_use_grace(
        self, cache_entry: CacheRecord, held_first_use: bool = False, hold_epoch: int = 0
    ) -> None:
        """Make an abandoned, never-locked record available for eviction again.

        Called from a `weakref.finalize` callback (see LoadedModelWithoutConfig), which runs at an
        arbitrary decref/garbage-collection point in an arbitrary thread. That thread may already
        hold the SharedCpuWeightsStore or RamBudget lock - `SharedCpuWeightsStore.acquire()` sums
        tensor sizes inside its critical section, so a generational collection can fire there - and
        both of those are plain, non-reentrant locks.

        So this method must do NO locking work itself. Taking the cache lock here would run the
        synchronized-decorator release hook, whose `_reconcile_budget_if_pending` reads
        `RamBudget.available()` -> `SharedCpuWeightsStore.total_bytes_in_use()`, i.e. back through
        the very locks the collecting thread may be holding. That inverts the documented
        cache-lock -> (store-lock | budget-lock) order (see RamBudget) and deadlocks the thread
        against itself, wedging the whole process. The same hook would also run evictions,
        gc.collect() and empty_cache() inline in whatever unrelated thread dropped the reference.

        The work is therefore handed to the cache's background worker, exactly as
        cached_model_keys() does with its own reconcile. SimpleQueue.put() is reentrant and never
        waits on the cache, store or budget locks, so it is safe from a finalizer.

        `held_first_use` says whether the dropped wrapper had armed a first-use hold (see
        register_first_use_hold); the deferred release decrements only what that wrapper armed,
        and only while `hold_epoch` still matches the record's - a hold zeroed by dead-worker
        recovery must not be re-released against a successor hold.

        A hold-less abandonment (a wrapper or claim built while no worker was running to arm a
        hold) has nothing to decrement, and its two effects are handled differently:

        - The grace is cleared HERE, lock-free. That is safe for the same reason the read below
          is: the flag is monotonic (put() sets it on a brand-new record and nothing sets it
          again), so a clear from any thread at any point is one the record's other releasers
          would have made anyway, only later. Clearing it through the worker instead is what let
          the queue grow without bound: while no worker could be started, every warm get() whose
          wrapper was dropped un-entered enqueued one more item, and nothing short of a lock() or
          another admission ever cleared the flag that kept them coming (JPPhoto review,
          2026-09-04).
        - The eviction a stale record owes still needs the cache lock, so it is queued - but at
          most once per record (CacheRecord.abandonment_release_pending, re-opened by the worker
          the moment it dequeues the item), since one queued eviction is as good as any number. A record that is not stale owes nothing: with the
          grace cleared it is ordinarily evictable again. What may still be owed is a budget
          reconcile that was waiting on exactly this record becoming evictable (a peer over the
          shared cap asked this cache to shed, and the graced record was all it had): the drained
          item used to run that reconcile from the worker's release hook, so the worker is still
          woken for it - with a reconcile item, which _dispatch_deferred drops while no worker
          runs, and which the next cache operation's release hook makes redundant anyway.

        Hold-carrying releases are never coalesced. Each one retires exactly one hold, and their
        count is bounded by the holds themselves, which are armed only while a worker is alive.
        """
        # Unsynchronized reads: awaiting_first_use and is_stale are both monotonic (put() is the
        # only writer that sets the grace, and only on a brand-new record; is_stale is only ever
        # set), and a caller passing held_first_use owns the hold it is releasing, so a
        # nothing-to-release reading is final. Losing a race here at worst queues work that
        # no-ops under the lock. The one ordering that matters is against the stale-marking
        # sweep in shutdown(): the grace is cleared BEFORE is_stale is read, and shutdown()
        # writes the mark BEFORE it consults the shield, so a not-stale reading here means the
        # clear already preceded shutdown()'s look and the sweep itself evicts the record.
        if not held_first_use:
            cache_entry.awaiting_first_use = False
            if not cache_entry.is_stale:
                if self._ram_budget is not None and self._budget_reconcile_pending.is_set():
                    self._dispatch_deferred(_DEFERRED_RECONCILE)
                return
            # Two finalizers racing this unsynchronized check can both pass it and queue two
            # items; the second drains as a no-op. What matters is that a third cannot follow
            # while one is still queued.
            if cache_entry.abandonment_release_pending:
                return
            cache_entry.abandonment_release_pending = True
        self._dispatch_deferred(_AbandonedHolderRelease(weakref.ref(cache_entry), held_first_use, hold_epoch))

    def _ensure_deferred_worker(self) -> None:
        """Start the background worker if it is not currently running. Caller must hold the lock.

        A `threading.Thread` cannot be restarted, so a fresh one is created whenever the previous
        worker has exited. Without that, a worker lost to an unexpected error (e.g. a logging
        handler that raises, or `os.fork()`, neither of which clears `Thread.ident`) would silently
        disable every later grace release and budget reconcile for the life of the process - the
        record would keep shielding an idle cache from eviction, which is exactly the failure this
        mechanism exists to prevent.

        Revival applies after shutdown() too: the worker is what carries abandonment releases for
        the records the shutdown sweep retained, so a post-shutdown admission must restore it the
        same as any other.
        """
        if self._deferred_work_thread is not None and self._deferred_work_thread.is_alive():
            return
        # No worker is running. Recover unconditionally rather than only when a dead thread is
        # still in the slot: the previous worker may have died without running its own recovery (a
        # fork, or a death this call raced), or its recovery may have failed partway through and
        # retired the slot on the way out. The sweep is idempotent and costs nothing on a cache
        # that has no shields standing, so re-running it at every worker start is what makes a
        # failed recovery retryable.
        try:
            self._recover_stranded_shields()
        except Exception:
            # Recovery is best-effort housekeeping. Leave the slot empty so a later admission can
            # retry it; failing the admission would make a transient logger or cleanup failure
            # surface as a model-load failure, while starting a worker with shields still stranded
            # would make the worker-less state impossible to recover.
            _log_best_effort(self._logger, "exception", "Error recovering shields before starting a model-cache worker")
            return
        thread = threading.Thread(
            target=_run_deferred_work,
            args=(weakref.ref(self), self._deferred_work_queue),
            name="model-cache-deferred-work",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            # Thread/pid exhaustion (RLIMIT_NPROC, a container's pids.max). Deferred work is an
            # optimization, so it must not take the model load that this put() is completing down
            # with it. _dispatch_deferred drops reconciles while no worker is running (it keeps
            # abandonment releases, whose holders are already gone), and the next put() both
            # retries the start and clears stale grace flags itself, so no record can stay
            # shielded from eviction indefinitely.
            #
            # Not evicted here, deliberately, even on a shut-down cache where a failed start means
            # nothing is coming: this method also runs from register_first_use_hold, in the same
            # lock frame as the lookup that just handed a record to its retriever, and that record
            # - stale at birth after shutdown, with no hold this call could arm - is exactly what
            # a sweep here would evict, out from under the caller. put() runs that sweep instead,
            # where the only record in anyone's hands is the one it has not inserted yet.
            self._logger.warning(
                "Could not start the model-cache deferred-work thread; deferred cache work is disabled until the "
                "next model admission."
            )
            return
        if self._deferred_work_finalizer is None:
            # Wake the parked worker when this cache is collected so it exits instead of leaking.
            # This binds the queue and the sentinel only - never `self`, which would reintroduce the
            # strong reference that passing a weakref to the thread exists to avoid.
            self._deferred_work_finalizer = weakref.finalize(self, self._deferred_work_queue.put, _DEFERRED_STOP)
            self._deferred_work_finalizer.atexit = False
        self._deferred_work_thread = thread

    def _ensure_shutdown_deferred_worker(self, *, blocking: bool = True) -> bool:
        """Start the finalizer-only worker needed by records retained across shutdown.

        The startup guard is separate from the cache lock because detached-handle finalizers cannot
        acquire that lock. ``blocking=False`` is for finalizer callers: another startup may win,
        and the caller can still enqueue work on this worker's queue without waiting.

        This worker is intentionally separate from the normal worker: shutdown-retained claims must
        still be reclaimable if the normal worker dies, and restarting the normal worker would
        unnecessarily revive budget-reconcile machinery.
        """
        if not self._shutdown_deferred_worker_start_lock.acquire(blocking=blocking):
            return False
        try:
            if self._shutdown_deferred_work_thread is not None and self._shutdown_deferred_work_thread.is_alive():
                return True
            thread = threading.Thread(
                target=_run_shutdown_deferred_work,
                args=(weakref.ref(self), self._shutdown_deferred_work_queue),
                name="model-cache-shutdown-deferred-work",
                daemon=True,
            )
            try:
                thread.start()
            except RuntimeError:
                _log_best_effort(
                    self._logger,
                    "warning",
                    "Could not start the model-cache shutdown cleanup thread; abandoned records may remain resident.",
                )
                return False
            if self._shutdown_deferred_work_finalizer is None:
                self._shutdown_deferred_work_finalizer = weakref.finalize(
                    self, self._shutdown_deferred_work_queue.put, _SHUTDOWN_DEFERRED_STOP
                )
                self._shutdown_deferred_work_finalizer.atexit = False
            self._shutdown_deferred_work_thread = thread
            return True
        finally:
            self._shutdown_deferred_worker_start_lock.release()

    def _dispatch_deferred(self, work: object) -> None:
        """Hand work to the background worker, without blocking and without a lock.

        Neither caller may block: release_first_use_grace() runs inside a weakref finalizer (see its
        docstring) and cached_model_keys() has a no-stall contract. `SimpleQueue.put()` satisfies
        both. Before shutdown, the normal worker drains this queue; after shutdown, abandonment
        releases are handed to the dedicated cleanup queue when available, with a live normal worker
        as the fallback if its thread could not be started.

        A reconcile is dropped: cached_model_keys() can request one on every call, so keeping them
        would grow the queue without bound, and the synchronized release hook of the next cache
        operation re-runs it anyway.

        An abandonment release is KEPT. Its holder is already gone - finalizers fire once - so no
        lock, no unlock and no second finalizer is ever coming for that record; this item is the
        only thing left that can retire it. Before shutdown it stays in this queue for a replacement
        normal worker. After shutdown it goes to the dedicated cleanup queue, whose worker is
        independent of this one. Dropping it is what leaves a record resident, stale and charged
        for the life of the process.

        The backlog this can build is bounded, in two parts. A hold-carrying item is one per hold
        abandoned while no worker runs, and a hold is only ever armed while a worker is alive, so
        those are capped by the holders that existed at the last worker's death. A hold-less item
        is at most one per record between drains: release_first_use_grace clears the grace itself
        and queues only the eviction a stale record owes, coalesced through
        CacheRecord.abandonment_release_pending - so a warm get() whose wrapper is dropped
        un-entered, repeated indefinitely under thread exhaustion, contributes one item, not one
        per repetition. An item whose record has since gone drains as a no-op.

        The shields themselves are still lifted by the dead-worker recovery rather than by this
        queue - put()'s grace and register_first_use_hold's holds are both granted only while a
        worker is running, and put() sweeps stale grace flags itself. What must never happen is a
        record that is shielded with nothing left to unshield it; that is what the pairing of these
        rules prevents.

        The liveness gate is deliberately unsynchronized (a finalizer must not take the cache lock),
        so it is only advisory before shutdown. After shutdown, dispatch does not consult the normal
        worker's liveness: it queues to the dedicated cleanup worker, which is started before
        shutdown returns whenever a retained record needs a finalizer release. Both work kinds use
        weak record references; detached records are held strongly by the cache until their release
        runs, while attached records remain evictable if the worker is delayed.
        """
        if isinstance(work, _DetachedHandleRelease):
            # Always use the serialized cleanup queue so a normal-worker death immediately after a
            # liveness check cannot strand the item. The record itself is weak in the work item.
            # Keep it on that queue even when nonblocking startup returns False: that result also
            # means startup-lock contention, and the next activity can retry it after the normal
            # worker has died. Routing to the normal queue here creates a death-after-liveness race.
            self._ensure_shutdown_deferred_worker(blocking=False)
            self._shutdown_deferred_work_queue.put(work)
            return

        if self._shutdown_event.is_set() and isinstance(work, _AbandonedHolderRelease):
            # Finalizers after shutdown should not depend on the normal worker. The dedicated queue
            # is drained by a worker whose lifetime is independent of that worker.
            if isinstance(work, _AbandonedHolderRelease) and self._shutdown_deferred_work_thread is not None:
                # Preserve queued abandonment work for the dedicated worker's replacement, even
                # when the previous cleanup thread has already exited.
                self._shutdown_deferred_work_queue.put(work)
                return
            # If the dedicated thread could not be started, a still-live normal worker is a safe
            # fallback. Keep the old liveness gate below for the worker-less case.

        thread = self._deferred_work_thread
        if thread is None or not thread.is_alive():
            if not isinstance(work, (_AbandonedHolderRelease, _DetachedHandleRelease)):
                return
        self._deferred_work_queue.put(work)

    @synchronized
    def register_first_use_hold(self, cache_entry: CacheRecord) -> Optional[int]:
        """Shield a record while a holder is between retrieving it and its first lock. Returns the
        hold's epoch when armed, None when it could not be.

        Normally reached through get_with_first_use_claim(), which arms the hold in the same lock
        acquisition as the lookup; called directly only by a LoadedModel wrapper built from a
        record that was retrieved with plain get().

        The eviction sweeps treat a held record like a locked one (see
        CacheRecord.in_first_use_window) - in particular, shutdown() retains it with its
        shared-store ownership and budget accounting intact instead of evicting it out from under
        the holder. The caller (LoadedModelWithoutConfig) releases the hold exactly once: via
        release_first_use_hold() on its first lock, or via its weakref finalizer if it is dropped
        without ever locking - both quoting the returned epoch, so a hold that dead-worker
        recovery already zeroed is never re-released against a successor (see
        CacheRecord.first_use_holds_epoch). Because the finalizer route travels through the
        deferred worker, the hold is only granted while a worker is running to carry it - the
        same liveness gate as put()'s admission grace - after first attempting to revive a dead
        worker, which also clears any holds stranded by the death (see _ensure_deferred_worker).

        Not armed for a record that is no longer the occupant under its key: an eviction already
        won the race against this wrapper's construction, the tolerated issue-7513 detached path
        is already in effect, and a hold on a detached record shields nothing.
        """
        self._ensure_deferred_worker()
        if self._deferred_work_thread is None or not self._deferred_work_thread.is_alive():
            return None
        if self._cached_models.get(cache_entry.key) is not cache_entry:
            return None
        cache_entry.first_use_holds += 1
        if self._shutdown_event.is_set():
            self._ensure_shutdown_deferred_worker()
        return cache_entry.first_use_holds_epoch

    @synchronized
    def release_first_use_hold(
        self,
        cache_entry: CacheRecord,
        hold_epoch: Optional[int],
        admission_claim: Optional["FirstUseClaim"] = None,
    ) -> None:
        """Release a register_first_use_hold() hold whose holder reached its first lock.

        `hold_epoch` is None for a claim that was armed with no hold (see FirstUseClaim); there
        is then nothing to decrement, and only the admission shield below is retired.

        `admission_claim`, when given, is the claim doing the releasing: if the record still
        points at it as its admission shield (CacheRecord.admission_claim_ref), that shield is
        retired here too. The shield is object liveness, not claim validity, so without this a
        spent claim would go on shielding the record for as long as the loader's frame - or the
        traceback that captured it - kept the object alive, well past the retrieval it was meant
        to cover.
        """
        if (
            hold_epoch is not None
            and cache_entry.first_use_holds > 0
            and cache_entry.first_use_holds_epoch == hold_epoch
        ):
            cache_entry.first_use_holds -= 1
        if admission_claim is not None:
            claim_ref = cache_entry.admission_claim_ref
            if claim_ref is not None and claim_ref() is admission_claim:
                cache_entry.admission_claim_ref = None

    def _clear_stranded_first_use_holds(self) -> None:
        """Zero every record's holds after the deferred worker is found dead. Caller must hold
        the cache lock.

        A hold's finalizer-initiated release may have been dispatched toward the dead thread and
        dropped - finalizers fire once, so a dropped release is never retried - and such a hold
        would shield its record from every eviction path forever. Bumping the epoch makes the
        surviving wrappers' own releases (and any release still sitting in the queue from before
        the death) no-ops, so they cannot consume holds armed afresh under a later worker. A
        still-live wrapper unshielded here merely falls back to the tolerated issue-7513 detached
        path if an eviction actually races its lock, which is recoverable; a permanently shielded
        record is not.
        """
        dropped: list[tuple[str, int]] = []
        for entry in self._cached_models.values():
            if entry.first_use_holds > 0:
                dropped.append((entry.key, entry.first_use_holds))
                entry.first_use_holds = 0
                entry.first_use_holds_epoch += 1
        # Report only once every record is actually unshielded. A logging handler that raises is
        # one of the ways the worker dies in the first place (see _ensure_deferred_worker), and
        # logging inside the loop would let that same handler abort this sweep partway through,
        # leaving the records it had not reached shielded with nothing left to unshield them.
        for key, count in dropped:
            self._logger.warning(
                f"Dropping {count} first-use hold(s) on cache entry {key}: the deferred-work thread died, "
                "so their releases may have been lost."
            )

    def _recover_stranded_shields(self) -> None:
        """Lift the first-use shields whose release depended on a deferred worker that is gone.
        Caller must hold the cache lock. Does not evict - see _evict_stale_unshielded_entries.

        Holds are always lifted: a hold's only releases are its wrapper's first lock and, if that
        never comes, the finalizer-initiated release this worker carried. With the worker gone the
        latter is dropped by _dispatch_deferred before shutdown, and finalizers never fire twice,
        so a hold left standing shields its record from every eviction path for the life of the
        process. A wrapper unshielded here merely falls back to the tolerated issue-7513 detached
        path if an eviction really does race its lock, which is recoverable; a permanently shielded
        record is not. After shutdown, the dedicated cleanup queue carries later releases.

        The put()-set admission grace is lifted only once the cache is shut down, because only
        then has it actually lost a releaser. On a live cache the grace's backstop is the sweep at
        the top of the next put() - not the worker - and that sweep still runs; clearing it here
        would instead unshield a load that is only midway between its put() and its get(), whose
        record a reconcile could then evict out from under it, turning a worker death into a
        failed load. After shutdown that backstop is gone (no further put() is guaranteed) and
        put() no longer arms the grace at all.

        The admission shield a claimed put() published (CacheRecord.admission_claim_ref) is never
        touched here, shut down or not. Nothing has to release it, so a worker death cannot strand
        it: it expires by itself when the loader's frame does. And unlike a hold, it cannot be
        traded away for certainty - a claim that is still alive means a load that is still
        between its put() and its retrieval, and evicting that record does not fall back to the
        tolerated issue-7513 detached path; the retrieval raises and the load fails (JPPhoto
        review, 2026-09-04). What a shut-down cache with a dead worker actually needs for such a
        record is an eviction once the claim has died, and that no longer depends on this
        worker: the claim's finalizer queues an abandonment release for the dedicated shutdown
        worker, and every later admission that cannot start a worker sweeps unowned stale records
        itself (see put()).
        """
        try:
            self._clear_stranded_first_use_holds()
        finally:
            # The hold sweep reports after mutating every hold, but a logging handler can still
            # raise before control reaches this method's old post-sweep cleanup. Shutdown has no
            # later put() to clear this grace, so make that part unconditional once the cache is
            # shut down; _recover_from_dead_worker will then still run the stale eviction sweep.
            if self._shutdown_event.is_set():
                for entry in self._cached_models.values():
                    entry.awaiting_first_use = False

    def _evict_stale_unshielded_entries(self) -> None:
        """Evict records left stale with no lock and no first-use shield. Caller holds the lock.

        Only for a shut-down cache with no normal deferred worker - one that died, or one that could not
        be started by the admission running this (see put()). A record the shutdown sweep marked
        stale and retained *because* of a shield now has nothing left to evict it: the shield is
        lifted, no unlock() is coming for a holder that never locked, no abandonment release can
        be carried, and no further admission is guaranteed to run make_room. Before
        shutdown this is deliberately not done - the ordinary eviction paths are all still
        running, and evicting here would release a record's shared-store ownership while live
        wrappers still hold its tensors, which is the accounting lie shutdown() itself refuses to
        make (a peer's reload would mint a duplicate canonical while the budget counted one).
        """
        evicted = 0
        bytes_freed = 0
        for entry in list(self._cached_models.values()):
            if entry.is_stale and not entry.is_locked and not entry.in_first_use_window:
                key = entry.key
                bytes_freed += self._delete_cache_entry(entry)
                evicted += 1
                _log_best_effort(
                    self._logger,
                    "debug",
                    f"Evicting stale cache entry {key}: nothing is left to release it (no deferred worker).",
                )
        if evicted:
            self._notify_models_cleared(
                models_cleared=evicted,
                bytes_requested=0,
                bytes_freed=bytes_freed,
            )
            gc.collect()
            TorchDevice.empty_cache()

    @synchronized
    def _recover_from_dead_worker(self, worker: threading.Thread) -> None:
        """Run stranded-shield recovery from inside the deferred worker as it dies abnormally.

        The other two recovery sites both depend on something else happening first: the next
        admission (_ensure_deferred_worker) or shutdown(). Neither is guaranteed - a cache that is
        already shut down takes no more admissions, and shutdown()'s own liveness check passes if
        the worker is still running at that moment and dies a moment later. That leaves the
        records the shutdown sweep retained for a live holder shielded by holds nothing can
        release. Recovering here makes the recovery a property of the death itself.
        """
        if self._deferred_work_thread is not worker:
            # A replacement worker has already taken this slot, so the shields standing now were
            # granted under it and are its to release. _ensure_deferred_worker cleared whatever
            # this thread stranded when it started that replacement.
            return
        # Retire the slot first. This thread is still `is_alive()` while it unwinds its own frame,
        # so a concurrent admission would otherwise read the worker as healthy and arm a shield
        # that this recovery is about to zero. With the slot empty, put() withholds the grace and
        # register_first_use_hold starts a replacement worker instead. (An unsynchronized
        # _dispatch_deferred that read the slot just before this can still enqueue against the
        # dying thread; that item is simply never drained, and _AbandonedHolderRelease holds its
        # record weakly so it pins nothing.)
        self._deferred_work_thread = None
        try:
            self._recover_stranded_shields()
        except Exception:
            # Recovery must not prevent the shutdown sweep. In particular, a logging handler can
            # be the reason this worker died and can raise again while _clear_stranded... reports.
            _log_best_effort(self._logger, "exception", "Error recovering shields from a dead model-cache worker")
        finally:
            if self._shutdown_event.is_set():
                try:
                    self._evict_stale_unshielded_entries()
                except Exception:
                    _log_best_effort(self._logger, "exception", "Error evicting stale model-cache entries")
                finally:
                    if any(
                        entry.first_use_holds > 0 or entry.admission_in_flight or entry.abandonment_release_pending
                        for entry in self._cached_models.values()
                    ):
                        self._ensure_shutdown_deferred_worker()

    @synchronized
    def _release_abandoned_holder(self, cache_entry: CacheRecord, held_first_use: bool, hold_epoch: int) -> None:
        """Deferred-worker handler for a LoadedModel wrapper dropped without ever locking.

        Releases whatever shield the wrapper held, then - if the abandoned record is stale
        (shutdown() or drop_model() marked it while the wrapper kept it retained) and nothing else
        holds it - evicts it here, because no unlock() is ever coming to run the usual
        stale-eviction path. The synchronized release hook then reconciles the budget as usual.
        """
        if held_first_use and cache_entry.first_use_holds > 0 and cache_entry.first_use_holds_epoch == hold_epoch:
            cache_entry.first_use_holds -= 1
        if self._cached_models.get(cache_entry.key) is not cache_entry:
            return
        if not cache_entry.is_locked:
            cache_entry.awaiting_first_use = False
        if cache_entry.is_stale and not cache_entry.is_locked and not cache_entry.in_first_use_window:
            key = cache_entry.key
            bytes_freed = self._delete_cache_entry(cache_entry)
            self._notify_models_cleared(
                models_cleared=1,
                bytes_requested=0,
                bytes_freed=bytes_freed,
            )
            gc.collect()
            TorchDevice.empty_cache()
            _log_best_effort(self._logger, "debug", f"Evicted stale cache entry {key} after its holder was abandoned.")

    @synchronized
    def _get_cache_snapshot(self) -> dict[str, CacheEntrySnapshot]:
        overview: dict[str, CacheEntrySnapshot] = {}
        for cache_key, cache_entry in self._cached_models.items():
            total_bytes = cache_entry.cached_model.total_bytes()
            current_vram_bytes = cache_entry.cached_model.cur_vram_bytes()
            overview[cache_key] = CacheEntrySnapshot(
                cache_key=cache_key,
                total_bytes=total_bytes,
                current_vram_bytes=current_vram_bytes,
            )

        return overview

    def _sync_current_stats(self) -> None:
        if self.stats:
            self.stats.cache_used = self._get_ram_in_use()
            self.stats.in_cache = len(self._cached_models)

    @synchronized
    @record_activity
    def get(self, key: str, stats_name: Optional[str] = None) -> CacheRecord:
        """Retrieve a model from the cache.

        :param key: Model key
        :param stats_name: A human-readable id for the model for the purposes of stats reporting.

        Raises IndexError if the model is not in the cache.
        """
        cache_entry = self._cached_models.get(key)
        if (
            cache_entry is not None
            and cache_entry.is_stale
            and not self._shutdown_event.is_set()
            and not cache_entry.is_locked
            and not cache_entry.in_first_use_window
        ):
            # A dead-worker recovery can leave a stale, previously held record with no release
            # worker. Do not return it as a cache hit: drop it before the miss path so the loader
            # can construct a replacement instead of silently reusing invalidated weights.
            self._delete_cache_entry(cache_entry)
            cache_entry = None

        if cache_entry is not None:
            if self.stats:
                self.stats.hits += 1
        else:
            for cb in self._on_cache_miss_callbacks:
                cb(model_key=key, cache_snapshot=self._get_cache_snapshot())
            if self.stats:
                self.stats.misses += 1
            self._logger.debug(f"Cache miss: {key}")
            raise IndexError(f"The model with key {key} is not in the cache.")

        cache_entry = self._cached_models[key]
        # Deliberately NOT clearing awaiting_first_use here: this method is synchronized, so its
        # own lock-release hook may run a pending budget reconcile before returning - ending the
        # grace now would let that hook evict the very record this call just selected, detaching
        # a live model from the cache (and from the RAM accounting) before the caller can lock
        # it. The grace ends at lock(), when the entry becomes pinned anyway.

        # more stats
        if self.stats:
            stats_name = stats_name or key
            self.stats.high_watermark = max(self.stats.high_watermark, self._get_ram_in_use())
            self.stats.cache_used = self._get_ram_in_use()
            self.stats.in_cache = len(self._cached_models)
            self.stats.loaded_model_sizes[stats_name] = max(
                self.stats.loaded_model_sizes.get(stats_name, 0), cache_entry.cached_model.total_bytes()
            )

        # This moves the entry to the top (right end) of the stack.
        self._cache_stack = [k for k in self._cache_stack if k != key]
        self._cache_stack.append(key)

        self._logger.debug(f"Cache hit: {key} (Type: {cache_entry.cached_model.model.__class__.__name__})")
        for cb in self._on_cache_hit_callbacks:
            cb(model_key=key, cache_snapshot=self._get_cache_snapshot())

        return cache_entry

    @synchronized
    def get_with_first_use_claim(
        self, key: str, stats_name: Optional[str] = None
    ) -> tuple[CacheRecord, Optional[FirstUseClaim]]:
        """get(), with the retrieved record's first-use hold armed atomically with the lookup.

        Every caller that is going to wrap the record in a LoadedModel should retrieve it through
        this method rather than get(): the returned claim shields the record from the asynchronous
        eviction sweeps for the whole stretch between the lookup and the wrapper's first lock,
        with no unshielded gap at the front of it (see FirstUseClaim). Both calls below run under
        this frame's lock acquisition, and the synchronized decorator's reconcile hook fires only
        on the outermost frame, so no eviction can run between the lookup and the arming.

        The claim must be handed to the wrapper
        (`LoadedModelWithoutConfig(..., first_use_claim=claim)`) or simply dropped; either way its
        hold is released exactly once and the caller has nothing to clean up.

        While no deferred worker is running to carry a hold's finalizer release (one could not be
        started under thread exhaustion), the claim is armed with no hold: it shields nothing
        from the sweeps, so the caller is exactly where it was before this method existed - the
        record may be evicted under it, and lock() falls back to the tolerated issue-7513
        detached path - but it still owns the window in the sense that matters without a worker
        (see FirstUseClaim). Returns `(record, None)` only when an eviction already detached the
        record, which is the one case there is nothing left to own.

        Raises IndexError if the model is not in the cache, exactly as get() does.
        """
        cache_entry = self.get(key, stats_name)
        return cache_entry, self._claim_first_use(cache_entry)

    def _claim_first_use(self, cache_entry: CacheRecord) -> Optional[FirstUseClaim]:
        """Arm a first-use hold, if a worker is running to carry its release, and wrap it in the
        claim that owns the window. Caller holds the lock. Returns None only for a record that is
        no longer the occupant under its key."""
        hold_epoch = self.register_first_use_hold(cache_entry)
        if hold_epoch is None and self._cached_models.get(cache_entry.key) is not cache_entry:
            return None
        try:
            claim = FirstUseClaim(self, cache_entry, hold_epoch)
            if self._shutdown_event.is_set():
                self._ensure_shutdown_deferred_worker()
            return claim
        except BaseException:
            # The hold is armed, but the object that was to carry its release does not exist -
            # weakref.finalize() allocates, and this cache runs at the RAM ceiling by design. An
            # orphaned hold is the one failure this whole mechanism must not produce: it shields
            # its record from every eviction path, shutdown()'s sweep included, for the life of
            # the process. Hand the hold back before letting the failure out.
            self.release_first_use_hold(cache_entry, hold_epoch)
            raise

    @synchronized
    def locks_held(self) -> int:
        """How many locks this cache's records hold right now: VRAM and RAM pins of every thread together.

        The working-memory probe compares it with the locks its own thread took, so that a window opening while
        another thread holds a model on this device knows it shares the device. Counted as locks are taken and
        released, not over the cached records: a record dropped while locked (the VRAM-move error paths) still holds
        its model on the device until its holder unlocks it.
        """
        return self._locks_held

    def _pin(self, cache_entry: CacheRecord, working_mem_bytes: Optional[int] = None) -> None:
        """Lock `cache_entry` and count the lock in `locks_held`. Caller holds the lock.

        A model with a RAM copy first locks its weights' storages in the registry of page-locked memory, which may wait
        for one that another thread is unregistering. That thread needs none of this cache's locks.
        """
        cached_model = cache_entry.cached_model
        if isinstance(cached_model, CachedModelWithPartialLoad):
            cached_model.begin_streaming_lock(
                self._working_mem_reserve(working_mem_bytes) + int(self._reserve_vram_gb * GB)
            )
        cache_entry.lock()
        self._locks_held += 1

    def _unpin(self, cache_entry: CacheRecord) -> None:
        """Release a lock `_pin` took. Caller holds the lock. The record refuses an unlock it has no lock for before
        either count changes, so a double unlock leaves `locks_held` right.

        The last release, an unlock or a failed `lock`/`continue_lock` alike, marks the weights the model streamed as
        idle: they stay page-locked, but another model may reclaim them (`PinnedStorageRegistry`). It also returns
        weights a holder cast in place to their counted dtypes (see `_restore_counted_dtypes`), except on a record that
        is detached or stale: it leaves the cache, and a restore would only allocate on the device outside any
        reservation.
        """
        cache_entry.unlock()
        self._locks_held -= 1
        if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            cache_entry.cached_model.end_streaming_lock()
        if cache_entry.is_locked:
            return
        if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            cache_entry.cached_model.mark_streamed_weights_idle()
        if not cache_entry.is_stale and self._cached_models.get(cache_entry.key) is cache_entry:
            self._restore_counted_dtypes(cache_entry)

    @synchronized
    @record_activity
    def lock_in_ram(self, cache_entry: CacheRecord) -> None:
        """Pin a cache entry in RAM without moving it to its execution device."""
        if cache_entry.key not in self._cached_models:
            # Same diagnostic as lock()/unlock(): without it, a detached record pinned here would
            # produce only the unlock-side warning at the end of the generation, with no matching
            # lock-side message to correlate it with.
            self._logger.info(
                f"Pinning model cache entry {cache_entry.key} "
                f"(Type: {cache_entry.cached_model.model.__class__.__name__}), but it has already been dropped from "
                "the RAM cache. This is a sign that the model loading order is non-optimal in the invocation code "
                "(See https://github.com/invoke-ai/InvokeAI/issues/7513)."
            )
        self._pin(cache_entry)
        cache_entry.awaiting_first_use = False

    @synchronized
    @record_activity
    def lock(
        self,
        cache_entry: CacheRecord,
        working_mem_bytes: Optional[int],
        max_move_bytes: Optional[int] = None,
        offload_ledger: Optional[OffloadLedger] = None,
    ) -> bool:
        """Lock a model for use and move it into VRAM.

        `max_move_bytes` optionally paces the RAM->VRAM stream: at most that many bytes are moved
        in this call. Returns True when the move is settled (the model is as resident as the VRAM
        budget allows); False when the pacing cap ended the pass early — the caller must then call
        `continue_lock()` (re-taking its outer locks in between) until it returns True. The entry
        is pinned by this call either way; a False return leaves it runnable (autocast wrappers
        stay enabled for the still-offloaded weights).

        `offload_ledger`: what this lock's offloads leave pending (`OffloadLedger`), which a paced caller hands on to
        each `continue_lock`; a fresh one when omitted.
        """
        if cache_entry.key not in self._cached_models:
            self._logger.info(
                f"Locking model cache entry {cache_entry.key} "
                f"(Type: {cache_entry.cached_model.model.__class__.__name__}), but it has already been dropped from "
                "the RAM cache. This is a sign that the model loading order is non-optimal in the invocation code "
                "(See https://github.com/invoke-ai/InvokeAI/issues/7513)."
            )
        # cache_entry = self._cached_models[key]
        self._pin(cache_entry, working_mem_bytes)
        # End of the post-admission grace: from here the entry is pinned by its lock count, and
        # after the final unlock it is ordinary evictable cache content.
        cache_entry.awaiting_first_use = False

        self._logger.debug(
            f"Locking model {cache_entry.key} (Type: {cache_entry.cached_model.model.__class__.__name__})"
        )

        # A CPU compute_device means there's no VRAM load to do. This happens in two distinct situations:
        #   1. The model is explicitly configured cpu_only, but the cache's default execution device is a GPU.
        #   2. The whole install is CPU-only (no GPU), so every model's compute_device is CPU by default.
        # Only case 1 is noteworthy - surface it at INFO with the "(cpu_only)" cause so it mirrors the
        # "Loaded model ... onto <device> device" line emitted for GPU loads below. Case 2 would fire for every
        # lock of every model and says nothing about a per-model choice, so keep it at DEBUG and drop the wording.
        model_compute_device = cache_entry.cached_model.compute_device
        if model_compute_device.type == "cpu":
            if self._execution_device.type != "cpu":
                self._logger.info(
                    f"Loaded model '{cache_entry.key}' ({cache_entry.cached_model.model.__class__.__name__}) onto "
                    f"cpu device (cpu_only); skipping VRAM load"
                )
            else:
                self._logger.debug(
                    f"Loaded model '{cache_entry.key}' ({cache_entry.cached_model.model.__class__.__name__}) onto "
                    f"cpu device; skipping VRAM load"
                )
            return True

        try:
            settled = self._load_locked_model(
                cache_entry,
                working_mem_bytes,
                max_move_bytes=max_move_bytes,
                offload_ledger=offload_ledger if offload_ledger is not None else OffloadLedger(),
            )
            self._logger.debug(
                f"Finished locking model {cache_entry.key} (Type: {cache_entry.cached_model.model.__class__.__name__})"
            )
        except torch.OutOfMemoryError:
            self._logger.warning("Insufficient GPU memory to load model. Aborting")
            self._unpin(cache_entry)
            raise
        except Exception:
            self._unpin(cache_entry)
            raise

        self._log_cache_state()
        return settled

    @synchronized
    @record_activity
    def continue_lock(
        self,
        cache_entry: CacheRecord,
        working_mem_bytes: Optional[int],
        max_move_bytes: Optional[int] = None,
        stream_started_at: Optional[float] = None,
        offload_ledger: Optional[OffloadLedger] = None,
    ) -> bool:
        """Continue a paced VRAM move begun by `lock(..., max_move_bytes=...)` that returned False.

        Moves at most `max_move_bytes` more bytes toward the same budget and returns True once the
        move is settled. The entry is already pinned by the initial `lock()` call, so this does NOT
        pin it again; on failure it releases that original pin (mirroring `lock()`), so the caller
        must treat an exception here exactly like a failed `lock()` and not unlock again.

        `stream_started_at` (a `time.time()` value from before the initial `lock()`) makes the
        final pass's "Loaded model ..." line report the whole stream's elapsed time rather than
        the last pass's.

        `offload_ledger`: the one the initial `lock()` got. Without it this pass credits nothing earlier passes left
        pending and runs no trim past a busy peer, so a lock never runs more than one.
        """
        if cache_entry.key not in self._cached_models:
            # Same diagnostic as lock()/unlock() (issue 7513) — but at DEBUG: lock() already said
            # it once at INFO, and a paced stream repeats this method dozens of times, which turned
            # one detached record into a page of identical log lines.
            self._logger.debug(
                f"Continuing paced lock of model cache entry {cache_entry.key} "
                f"(Type: {cache_entry.cached_model.model.__class__.__name__}), but it has already been dropped from "
                "the RAM cache. This is a sign that the model loading order is non-optimal in the invocation code "
                "(See https://github.com/invoke-ai/InvokeAI/issues/7513)."
            )
        try:
            settled = self._load_locked_model(
                cache_entry,
                working_mem_bytes,
                max_move_bytes=max_move_bytes,
                stream_started_at=stream_started_at,
                offload_ledger=offload_ledger if offload_ledger is not None else OffloadLedger(peer_trim_left=False),
            )
        except torch.OutOfMemoryError:
            self._logger.warning("Insufficient GPU memory to load model. Aborting")
            self._unpin(cache_entry)
            raise
        except Exception:
            self._unpin(cache_entry)
            raise

        if settled:
            self._log_cache_state()
        return settled

    @synchronized
    @record_activity
    def unlock(self, cache_entry: CacheRecord) -> None:
        """Unlock a model.

        The last unlock returns weights a holder cast in place to the dtypes the cache counts them in (see `_unpin`).
        """
        if cache_entry.key not in self._cached_models:
            self._logger.info(
                f"Unlocking model cache entry {cache_entry.key} "
                f"(Type: {cache_entry.cached_model.model.__class__.__name__}), but it has already been dropped from "
                "the RAM cache. This is a sign that the model loading order is non-optimal in the invocation code "
                "(See https://github.com/invoke-ai/InvokeAI/issues/7513)."
            )
        # cache_entry = self._cached_models[key]
        self._unpin(cache_entry)
        self._logger.debug(
            f"Unlocked model {cache_entry.key} (Type: {cache_entry.cached_model.model.__class__.__name__})"
        )

        # If `drop_model()` marked this entry stale (e.g. settings changed while a generation
        # was using it), evict now so the next load rebuilds with the new settings rather than
        # silently reusing the pre-change cached module.
        # Identity check, not key membership: if this record was already detached (error-path
        # delete) and the key re-admitted, the occupant is a different, non-stale record that must
        # not be evicted - and no cleared-callback should fire for a no-op.
        # A first-use hold defers the eviction the same way a lock does: another wrapper may
        # already hold this record for its own upcoming lock, and evicting here would detach it
        # mid-window. Whatever releases the hold - that holder's own unlock() after use, or the
        # abandonment path (_release_abandoned_holder) - performs the stale eviction instead.
        # (Only the hold half of the first-use window can be live here: awaiting_first_use is
        # cleared by every lock entry point, and a brand-new record has no lockers before that,
        # so no unlock() can observe it set.)
        if (
            cache_entry.is_stale
            and not cache_entry.is_locked
            and cache_entry.first_use_holds == 0
            and not cache_entry.admission_in_flight
            and self._cached_models.get(cache_entry.key) is cache_entry
        ):
            bytes_freed = self._delete_cache_entry(cache_entry)
            self._notify_models_cleared(
                models_cleared=1,
                bytes_requested=0,
                bytes_freed=bytes_freed,
                cumulative_stats=True,
            )
            gc.collect()
            TorchDevice.empty_cache()
            self._logger.debug(f"Evicted stale cache entry {cache_entry.key} after unlock.")

        # If the shared budget is exceeded, this unlock may have just made the offending entry
        # evictable. This is the only reconcile trigger for an overshoot held by this cache's
        # OWN locked entries: put() requests reconciles from its peers only (see put()), so
        # when the admitting cache itself holds the locked RAM, no pending request exists
        # anywhere until the lock releases. Recording it here lets this unlock's own release
        # hook perform the eviction.
        if self._ram_budget is not None and self._ram_budget.available() < 0:
            self._budget_reconcile_pending.set()

    def _restore_counted_dtypes(self, cache_entry: CacheRecord) -> None:
        """Return the weights the entry's holders cast in place to the dtypes the cache counts them in.

        The SD VAE nodes cast the cached VAE to the dtype they run, fp16 to fp32 for an upcast. The cache counts every
        weight in the dtype it was cached with, and the next decode's estimate prices its upcast from the dtype the VAE
        holds before its lock, so a VAE left in fp32 holds more than the cache charges and gets nothing reserved for the
        next cast. Only the last release of a pin restores (see `_unpin`): until then another holder may be running the
        model in its cast dtype.
        The passes do not restore on purpose; only an offload with a RAM copy puts the RAM copy back for the weights it
        moves, and with it their counted dtype, even while the model is held, as it always has.
        """
        try:
            cache_entry.cached_model.restore_counted_dtypes()
        except Exception as e:
            # As after a failed move: partly restored, the model no longer matches its counts, and dropping it contains
            # that. Not raised: an unlock runs in the `finally` of a finished run, whose result is not saved yet, and a
            # failed lock raises its own error.
            self._logger.warning(
                f"Could not return the weights of '{cache_entry.key}' to the dtypes the cache counts them in ({e}); "
                "dropped it from the cache."
            )
            self._delete_cache_entry(cache_entry)

    def _load_locked_model(
        self,
        cache_entry: CacheRecord,
        working_mem_bytes: Optional[int] = None,
        max_move_bytes: Optional[int] = None,
        stream_started_at: Optional[float] = None,
        offload_ledger: Optional[OffloadLedger] = None,
    ) -> bool:
        """Helper function for self.lock(). Loads a locked model into VRAM.

        Returns True when the move is settled (fully resident, or as resident as the VRAM budget
        allows); False when `max_move_bytes` truncated the pass and another pass is needed.
        """
        start_time = stream_started_at if stream_started_at is not None else time.time()
        if offload_ledger is None:
            offload_ledger = OffloadLedger()

        # Calculate model_vram_needed, the amount of additional VRAM that will be used if we fully load the model into
        # VRAM.
        model_cur_vram_bytes = cache_entry.cached_model.cur_vram_bytes()
        model_total_bytes = cache_entry.cached_model.total_bytes()
        model_vram_needed = model_total_bytes - model_cur_vram_bytes
        buffer_bytes_needed = 0
        host_scratch = 0
        if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            buffer_bytes_needed = cache_entry.cached_model.non_persistent_bytes_to_load()
            model_vram_needed += buffer_bytes_needed
            if model_vram_needed > 0:
                host_scratch = cache_entry.cached_model.transfer_scratch_bytes

        vram_available = self._get_vram_available(working_mem_bytes)
        self._logger.debug(
            f"Before unloading: {self._get_vram_state_str(model_cur_vram_bytes, model_total_bytes, vram_available)}"
        )

        # Make room for the model in VRAM.
        # 1. If the model can fit entirely in VRAM, then make enough room for it to be loaded fully.
        # 2. If the model can't fit fully into VRAM, then unload all other models and load as much of the model as
        #    possible.
        # Only the first pass of a paced lock trims the pool first: later passes would repeat a trim that found
        # nothing. The ledger carries what earlier passes left pending (see `_offload_unlocked_models`).
        vram_bytes_freed = self._offload_unlocked_models(
            model_vram_needed,
            working_mem_bytes,
            pretrim=stream_started_at is None,
            ledger=offload_ledger,
            all_or_nothing=isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad),
            host_scratch=host_scratch,
        )
        self._logger.debug(f"Unloaded models (if necessary): vram_bytes_freed={(vram_bytes_freed / MB):.2f}MB")

        # Check the updated vram_available after offloading.
        vram_available = self._weight_move_room(working_mem_bytes, host_scratch)
        self._logger.debug(
            f"After unloading: {self._get_vram_state_str(model_cur_vram_bytes, model_total_bytes, vram_available)}"
        )

        # A model that will run partially loaded with async weight streaming holds copies in flight on top of its
        # resident weights and the working memory. Plan for them by loading that much less of it; a model that fits
        # streams nothing and needs no reserve. Other models are already offloaded at this point (it did not fit).
        integrated_cuda = device_is_integrated_cuda(cache_entry.cached_model.compute_device)
        move_slack = 0 if integrated_cuda else MB
        streaming_reserve = 0
        if (
            not integrated_cuda
            and model_vram_needed > vram_available + move_slack
            and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad)
        ):
            streaming_reserve = cache_entry.cached_model.weight_streaming_reserve_bytes()
            vram_available -= streaming_reserve

        # On integrated CUDA, moving a no-shadow model to the host consumes the same shared pool and cannot
        # create admission room. Leave it resident; the partial-load minimum check below will refuse only when
        # required weights truly cannot fit.
        # A full-load resident with a shadow is already usable; unloading it before a short reload would strand it.
        can_unload_own_model = not (
            integrated_cuda
            and (
                cache_entry.cached_model.get_cpu_state_dict() is None
                or (isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad) and model_cur_vram_bytes > 0)
            )
        )
        if vram_available < 0 and can_unload_own_model:
            # There is insufficient VRAM available. As a last resort, try to unload the model being locked from VRAM,
            # as it may still be loaded from a previous use.
            vram_bytes_freed_from_own_model = self._move_model_to_ram(cache_entry, -vram_available)
            if vram_bytes_freed_from_own_model and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
                host_scratch = cache_entry.cached_model.transfer_scratch_bytes
            vram_available = self._weight_move_room(working_mem_bytes, host_scratch) - streaming_reserve
            self._logger.debug(
                f"Unloaded {vram_bytes_freed_from_own_model / MB:.2f}MB from the model being locked ({cache_entry.key})."
            )

        working_mem_reserve = self._working_mem_reserve(working_mem_bytes)
        # A below-reserve budget can still leave pool headroom; reject only at zero physical capacity, where the next
        # activation allocation can OOM-kill Linux.
        if (
            integrated_cuda
            and hasattr(cache_entry.cached_model.model, "to")
            and working_mem_reserve > 0
            and vram_available < 0
            and self._get_physical_vram_available(working_mem_bytes) + working_mem_reserve <= 0
        ):
            detail, advice = self._shared_memory_diagnostic(working_mem_bytes, streaming_reserve)
            raise torch.OutOfMemoryError(
                f"Cannot run model '{cache_entry.key}' on {cache_entry.cached_model.compute_device}: no physical "
                f"shared memory remains for the working-memory reservation. {detail}. {advice}"
            )

        if integrated_cuda and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            # Even a wholly streamed forward needs one blocking copy buffer. A device cache cap can
            # prevent residency without limiting that CPU allocation.
            if (
                host_scratch
                and vram_available < 0
                and (
                    self._max_vram_cache_size_gb is None
                    or self._integrated_cuda_budget_limits(working_mem_bytes, False, host_scratch=host_scratch)[0] < 0
                )
            ):
                detail, advice = self._shared_memory_diagnostic(working_mem_bytes, streaming_reserve)
                raise torch.OutOfMemoryError(
                    f"Cannot run model '{cache_entry.key}' on {cache_entry.cached_model.compute_device}: "
                    f"blocking weight copies need {host_scratch / MB:.2f}MB of host scratch. {detail}. {advice}"
                )
            required_bytes = cache_entry.cached_model.required_weight_bytes_to_load() + buffer_bytes_needed
            if required_bytes > max(vram_available, 0):
                detail, advice = self._shared_memory_diagnostic(working_mem_bytes, host_scratch)
                raise torch.OutOfMemoryError(
                    f"Cannot load the minimum required weights for model '{cache_entry.key}' onto "
                    f"{cache_entry.cached_model.compute_device}: they need {required_bytes / MB:.2f}MB but only "
                    f"{max(vram_available, 0) / MB:.2f}MB is usable: {detail}. The device shares memory with the "
                    f"CPU, so proceeding would exhaust system memory. {advice}"
                )
            # Copies in flight are optional. Plan only from what the shared pool leaves after the
            # mandatory move and blocking scratch, including when the entire model can stay on CPU.
            if model_total_bytes - cache_entry.cached_model.cur_vram_bytes() + buffer_bytes_needed > vram_available:
                streaming_reserve = cache_entry.cached_model.weight_streaming_reserve_bytes(
                    vram_available - required_bytes
                )
                vram_available -= streaming_reserve

        if (
            vram_available < 0
            and stream_started_at is None
            and model_total_bytes - cache_entry.cached_model.cur_vram_bytes() + buffer_bytes_needed > 0
        ):
            # The budget is still short after offloading everything offloadable: the model will run
            # with its minimum weight set streamed from RAM. Name what is occupying the device —
            # in particular anything still LOCKED, which the offload pass cannot touch — so a
            # too-small budget is diagnosable from the default log. First pass only (paced
            # continuations would repeat it).
            resident = [
                f"{entry.key}={entry.cached_model.cur_vram_bytes() / MB:.0f}MB"
                + (" [locked]" if entry.is_locked else "")
                for entry in self._cached_models.values()
                if entry.cached_model.cur_vram_bytes() > 0 and entry.key != cache_entry.key
            ]
            # The reservation _get_vram_available actually applied: callers passing None (the
            # majority) get the configured default, and smaller values are clamped up to it —
            # printing the raw argument would report 0MB for the very number being diagnosed.
            effective_working_mem = self._working_mem_reserve(working_mem_bytes) + streaming_reserve
            self._logger.warning(
                f"VRAM budget for '{cache_entry.key}' is short by {-vram_available / MB:.0f}MB even after "
                f"offloading (working memory reservation: {effective_working_mem / MB:.0f}MB); the model will "
                f"run with minimum weights resident. Other models still in VRAM: {', '.join(resident) or 'none'}."
            )

        # Move as much of the model as possible into VRAM.
        # For testing, only allow 10% of the model to be loaded into VRAM.
        # vram_available = int(model_vram_needed * 0.1)
        # We add 1 MB to the available VRAM to account for small errors in memory tracking (e.g. off-by-one). A fully
        # loaded model is much faster than a 95% loaded model.
        move_budget = max(vram_available, 0) if integrated_cuda else vram_available + move_slack
        if integrated_cuda and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            # A move can release CPU storage. Only the next sample can fund more weights from that release.
            model_bytes_loaded, truncated = self._move_model_to_vram_funded(
                cache_entry,
                move_budget,
                max_move_bytes,
                streaming_reserve,
                working_mem_bytes=working_mem_bytes,
                host_scratch=host_scratch,
                buffer_bytes_needed=buffer_bytes_needed,
            )
        else:
            model_bytes_loaded, truncated = self._move_model_to_vram(
                cache_entry, move_budget, max_move_bytes, working_mem_bytes=working_mem_bytes
            )
        if self._cached_models.get(cache_entry.key) is not cache_entry:
            # A record dropped earlier (see `lock`): no later drop reports the weights this put on the device.
            probe.dropped(self, cache_entry)

        if truncated:
            # A paced pass that stopped at max_move_bytes with more weights still to move. Keep the
            # per-pass logging at DEBUG — the settled pass below emits the one INFO summary line.
            self._logger.debug(
                f"Paced VRAM move for {cache_entry.key}: moved {model_bytes_loaded / MB:.2f}MB this pass, "
                f"{(cache_entry.cached_model.total_bytes() - cache_entry.cached_model.cur_vram_bytes()) / MB:.2f}MB "
                "still to move."
            )
            return False

        model_cur_vram_bytes = cache_entry.cached_model.cur_vram_bytes()
        if model_cur_vram_bytes == model_total_bytes:
            host_scratch = 0
        vram_available = self._weight_move_room(working_mem_bytes, host_scratch) - streaming_reserve
        loaded_percent = model_cur_vram_bytes / model_total_bytes if model_total_bytes > 0 else 0
        # Use the model's actual compute_device for logging, not the cache's default
        model_device = cache_entry.cached_model.compute_device
        if model_device.type in ("cuda", "xpu") and model_device.index is not None:
            device_label = f"{model_device.type} device #{model_device.index}"
        else:
            device_label = f"{model_device.type} device"
        # A lock that found the model already fully resident and moved nothing is a no-op: it
        # reports exactly the state the load that first put it there already reported. Callers
        # that re-lock in a tight loop (e.g. the image index worker, which loads the model once
        # per batch of images) would otherwise emit one of these lines per iteration and bury the
        # log. Genuine loads - anything that moved bytes, or that left the model short of fully
        # resident - stay at INFO.
        is_no_op_relock = model_vram_needed <= 0 and model_bytes_loaded == 0
        log_loaded = self._logger.debug if is_no_op_relock else self._logger.info
        log_loaded(
            f"Loaded model '{cache_entry.key}' ({cache_entry.cached_model.model.__class__.__name__}) onto "
            f"{device_label} in {(time.time() - start_time):.2f}s. "
            f"Total model size: {model_total_bytes / MB:.2f}MB, "
            f"VRAM: {model_cur_vram_bytes / MB:.2f}MB ({loaded_percent:.1%})"
        )
        self._logger.debug(
            f"Loaded model onto execution device: model_bytes_loaded={(model_bytes_loaded / MB):.2f}MB, "
        )
        self._logger.debug(
            f"After loading: {self._get_vram_state_str(model_cur_vram_bytes, model_total_bytes, vram_available)}"
        )
        self._release_allocator_blocks_for_reserve(
            self._working_mem_reserve(working_mem_bytes) + streaming_reserve + host_scratch
            if streaming_reserve or host_scratch
            else working_mem_bytes,
            offload_ledger,
        )
        return True

    def _working_mem_reserve(self, working_mem_bytes: Optional[int]) -> int:
        """The working memory a lock keeps free: the request, but never less than `device_working_mem_gb`."""
        default = int(self._execution_device_working_mem_gb * GB)
        return max(working_mem_bytes or default, default)

    def _shared_memory_diagnostic(self, working_mem_bytes: Optional[int], extra_reserve: int = 0) -> tuple[str, str]:
        """The (detail, advice) of a shared-memory refusal message: what the host has free and what
        the cache's reservations hold back from it, then what the user can change.

        Re-samples the host figure and prices what `_get_vram_available` subtracts from it: the
        working-memory reserve with any `extra_reserve` the caller added on top, and `reserve_vram_gb`
        under its own name. So a refusal that reports zero usable memory also says how much of the
        free RAM the reservations hold back. The `max_cache_vram_gb` cap is named only when it is the
        binding limit (`_vram_cap_binds`), with the bytes the cache already holds on the device, which
        count against it; the advice then points at the cap, because telling that user to free RAM
        sends them after memory they already have free.
        Only reached when raising: re-sampling costs nothing next to that.

        Raise-proof: it runs on the way out of a refusal, and a sampler failing at that instant must
        not replace the refusal with the sampler's own error. The cap is judged before the host
        figure is sampled for display, so a failure of that sample does not hide a binding cap.
        """
        working_mem = self._working_mem_reserve(working_mem_bytes) + extra_reserve
        held = f"{working_mem / MB:.2f}MB held back for working memory (`device_working_mem_gb`)"
        reserve_vram_bytes = int(self._reserve_vram_gb * GB)
        if reserve_vram_bytes > 0:
            held += f" and {reserve_vram_bytes / MB:.2f}MB for `reserve_vram_gb`"
        cap_binds, in_use = False, 0
        try:
            cap_binds = self._vram_cap_binds(working_mem_bytes)
            in_use = self._get_vram_in_use() if cap_binds else 0
        except Exception:
            pass
        windows_cuda = sys.platform == "win32" and device_is_integrated_cuda(self._execution_device)
        resource = "CUDA allocation headroom (including the Windows commit limit)" if windows_cuda else "host memory"
        try:
            free = (
                self._integrated_cuda_free()
                if windows_cuda
                else weight_streaming.PINNED_STORAGES.host_memory_available(_host_memory_available)
            )
            detail = f"{free / MB:.2f}MB of {resource} is free, with {held}"
        except Exception:
            detail = f"{resource} could not be sampled, with {held}"
        remedies = "use a smaller or more heavily quantized model, or lower `device_working_mem_gb`"
        if not cap_binds:
            release = "Close applications using CUDA memory or system commit" if windows_cuda else "Free up RAM"
            return detail, f"{release}, {remedies}."
        assert self._max_vram_cache_size_gb is not None
        cap_bytes = int(self._max_vram_cache_size_gb * GB)
        detail += f", and `max_cache_vram_gb` limits the cache, working memory included, to {cap_bytes / MB:.2f}MB"
        if in_use > 0:
            detail += f", of which {in_use / MB:.2f}MB is already in use on the device"
        return detail, f"Raise or unset `max_cache_vram_gb`, {remedies}."

    def _release_allocator_blocks_for_reserve(
        self, working_mem_bytes: Optional[int], ledger: Optional["OffloadLedger"] = None, *, force: bool = False
    ) -> bool:
        """Return torch's unused blocks to the driver when the working-memory reserve is not free there.

        `_get_vram_available` counts the blocks torch's caching allocator holds but does not use as available, and
        to torch's own allocations they are. The driver cannot hand them out, though, and part of a node's working
        memory is the driver's: cuDNN loads a convolution engine's kernel module into VRAM the first time it runs
        it. On Windows such an allocation is not refused when it does not fit; the driver keeps retrying while the
        GPU shows 100% load. Measured on an RTX 4090 with torch 2.13: a 1024px FLUX.1 VAE decode (2.4 GiB peak)
        with 2.0 GiB driver-free and 3.0 GiB cached by torch had not finished after 100 s; after `empty_cache()`
        (5.0 GiB driver-free) it took 0.36 s. In a server the same state left decodes running for 25+ minutes.

        Only blocks `empty_cache()` can actually return count, and only a holding that could matter: a partial load
        fills the budget to within a megabyte, so the reserve is short by construction after one, and releasing
        slivers would cost a device synchronization on every lock.

        On Windows the release is forced past a busy peer's deferral, which would otherwise leave the reserve short
        exactly on multi-GPU machines; the peer then stalls for the rest of its step, which beats a hang. A backend
        failure of the forced release raises: the node cannot run as if it had returned anything. Elsewhere an
        allocation that does not fit fails instead of hanging, so the deferral (and the convoy it avoids, see
        `TorchDevice.empty_cache`) stays. A cudaMallocAsync pool has rules of its own:
        `_release_async_pool_for_reserve`, which is the one exception to a lock's one trim past a busy peer: on
        Windows it has a trim of its own (see there).

        `force=True` (the cold-load host-admission retry in `_make_room_internal`): run the release even when
        driver-free already covers the reserve, and log the retry reason instead of the reserve shortfall.
        Integrated CUDA measures allocation headroom from host RAM on Linux or the CUDA pool and system commit on
        Windows. Returns True when a release ran.
        """
        if self._execution_device.type != "cuda":
            return False
        reserve = self._working_mem_reserve(working_mem_bytes)
        driver_free = self._cuda_driver_free()
        if driver_free >= reserve and not force:
            return False
        if self._uses_cuda_async_pool():
            self._release_async_pool_for_reserve(
                reserve, driver_free, working_mem_bytes, ledger if ledger is not None else OffloadLedger()
            )
            return True
        if expandable_segments_enabled():
            # Freed pages inside a segment are not counted as reclaimable there, but empty_cache() unmaps them.
            releasable = torch.cuda.memory_reserved(self._execution_device) - torch.cuda.memory_allocated(
                self._execution_device
            )
        else:
            releasable = self._get_reclaimable_allocator_bytes()
        if releasable < _MIN_RELEASABLE_FOR_RESERVE:
            return False
        if TorchDevice.empty_cache(force=self._trim_past_busy_peer()) is EmptyCacheOutcome.RAN:
            if force:
                self._logger.debug(
                    f"Returned {releasable / MB:.0f}MB of the allocator's unused blocks to the driver: "
                    "during the cold-load host-admission retry."
                )
            else:
                self._log_reserve_release(driver_free, releasable, reserve)
            return True
        return False

    def _release_async_pool_for_reserve(
        self, reserve: int, driver_free: int, working_mem_bytes: Optional[int], ledger: "OffloadLedger"
    ) -> None:
        """`_release_allocator_blocks_for_reserve` for a cudaMallocAsync pool, whose trim (`cudaMemPoolTrimTo`) returns
        only the chunks without a live allocation: the pool's unused bytes are what it may return, not what it will.

        When the reserve is still short after the trim, the unlocked models' weights are the only memory left to give
        back, so they are offloaded, measured against the driver's free memory rather than the cache's cap.

        On Windows the release runs past a busy device (a short reserve hangs there), and that trim raises a backend
        failure, since the node cannot run as if it had returned anything. It is the one exception to a lock's one trim
        past a busy peer: the release gets a trim of its own even when the lock's passes spent theirs, because a second
        stall of the peer beats a hang. It shares the lock's `ledger` for the credit of trims its passes deferred. A caller that
        does not run a session on this cache's device (`TorchDevice.runs_session_on`: a sessionless thread, an off-queue
        borrow) gets just that trim, on the pool, and no offload. A session's caller first tries an unforced trim. When
        a busy device defers it and unlocked weights are on the device, they are offloaded for the reserve's shortfall
        first, their own trims deferred and credited (`OffloadLedger`), and the one forced trim then returns them
        together with the pool's free chunks; the driver's figure after it decides any follow-up. The pool's unused
        bytes are not counted as pending, since fragmentation can keep most of them back, so the offload may take
        weights the pool alone would have covered: that costs a re-stream, a short reserve a hang. Without weights to
        offload the forced trim goes to the pool. A first trim the backend refuses is retried forced, and raises;
        nothing was deferring it, so the retry stalls no peer and does not spend the ledger's trim. A reserve still
        short after the offload (its trims refused, or returning too little) ends in the one forced trim too. A reserve
        short by less than `_MIN_RELEASABLE_FOR_RESERVE` after the first trim ran or was deferred ends the release. Off
        Windows nothing is forced: a deferred trim ends the release.
        """
        releasable = torch.cuda.memory_reserved(self._execution_device) - self._get_vram_in_use()
        if releasable < _MIN_RELEASABLE_FOR_RESERVE:
            return
        on_windows = self._trim_past_busy_peer()
        # The one exception to a lock's one trim past a busy peer: on Windows the reserve release gets a trim of its own,
        # whatever the lock's passes spent, because a reserve left short there hangs the node, which a second stall of
        # the peer does not. Off Windows nothing is forced. The rest of the ledger (credit, raising) stays the lock's.
        ledger.raise_on_failure = True
        ledger.peer_trim_left = on_windows
        if on_windows and not TorchDevice.runs_session_on(self._execution_device):
            TorchDevice.empty_cache(force=True)
            self._log_reserve_release(driver_free, releasable, reserve)
            return
        outcome = TorchDevice.empty_cache()
        if outcome is EmptyCacheOutcome.REFUSED:
            if not on_windows:
                return
            # A short reserve hangs here: retried forced, so a refusal raises. Nothing deferred the first attempt, so
            # this is the same release, not one more stall.
            TorchDevice.empty_cache(force=True)
            outcome = EmptyCacheOutcome.RAN
        released_free = driver_free
        if outcome is EmptyCacheOutcome.DEFERRED:
            if not on_windows:
                return
        else:
            released_free = self._log_reserve_release(driver_free, releasable, reserve)
        if reserve - released_free < _MIN_RELEASABLE_FOR_RESERVE:
            return
        if outcome is EmptyCacheOutcome.DEFERRED and not self._has_offloadable_vram():
            if ledger.peer_trim_left:
                ledger.peer_trim_left = False
                TorchDevice.empty_cache(force=True)
                self._log_reserve_release(driver_free, releasable, reserve)
            return
        believed = self._offload_unlocked_models(
            0,
            working_mem_bytes,
            honor_cap=False,
            pretrim=False,
            ledger=ledger,
        )
        rescued_free = self._cuda_driver_free()
        if ledger.peer_trim_left and reserve - rescued_free >= _MIN_RELEASABLE_FOR_RESERVE:
            # Still short with the one forced trim unspent: the offload's trims were refused, or ran and returned too
            # little. On Windows the release ends in that trim whatever the credit was, and raises if it is refused.
            ledger.peer_trim_left = False
            self._force_trim(ledger)
            rescued_free = self._cuda_driver_free()
        if believed > 0:
            self._logger.info(
                f"Driver-free memory was short of the working-memory reserve ({released_free / MB:.0f}MB of "
                f"{reserve / MB:.0f}MB): offloaded {believed / MB:.0f}MB of "
                f"unlocked weights, {rescued_free / MB:.0f}MB driver-free now."
            )

    def _log_reserve_release(self, driver_free: int, releasable: int, reserve: int) -> int:
        """Log what a release for the working-memory reserve returned to the driver; returns the driver-free bytes."""
        released_free = self._cuda_driver_free()
        self._logger.debug(
            f"Returned {max(0, released_free - driver_free) / MB:.0f}MB of the allocator's unused blocks to the driver "
            f"({releasable / MB:.0f}MB were believed releasable): {released_free / MB:.0f}MB driver-free, against "
            f"the {reserve / MB:.0f}MB working-memory reserve."
        )
        return released_free

    def _has_offloadable_vram(self) -> bool:
        """Whether an offload or integrated whole-entry drop can release device memory."""
        if any(
            not entry.is_locked and entry.cached_model.cur_vram_bytes() > 0 for entry in self._cached_models.values()
        ):
            return True
        return device_is_integrated_cuda(self._execution_device) and any(
            not entry.is_locked
            and not entry.in_first_use_window
            and not entry.live_handles
            and isinstance(entry.cached_model, CachedModelWithPartialLoad)
            and entry.cached_model.non_persistent_eviction_bytes(self._execution_device)[1] > 0
            for entry in self._cached_models.values()
        )

    @staticmethod
    def _trim_past_busy_peer() -> bool:
        """Whether a trim runs despite a busy peer device: where a driver allocation that does not fit hangs instead of
        failing (Windows), waiting would leave the node short of memory it cannot do without; see
        `_release_allocator_blocks_for_reserve`."""
        return sys.platform == "win32"

    def _uses_cuda_async_pool(self) -> bool:
        """Whether this cache's device allocates from a cudaMallocAsync pool.

        That backend reports no inactive splits and `empty_cache()` (`cudaMemPoolTrimTo`) returns only chunks without
        a live allocation, so a pool's unused bytes say nothing about what the driver would get back. CPU-only torch
        builds have no allocator backend to ask.
        """
        return (
            self._execution_device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_allocator_backend() == "cudaMallocAsync"
        )

    def _move_model_to_vram(
        self,
        cache_entry: CacheRecord,
        vram_available: int,
        max_move_bytes: Optional[int] = None,
        *,
        working_mem_bytes: Optional[int] = None,
    ) -> tuple[int, bool]:
        """Move up to `vram_available` bytes of the model into VRAM (at most `max_move_bytes` of it
        in this call, when set). Returns (bytes_moved, truncated); truncated is only ever True for
        partial-load models — full-load models move in one indivisible pass. `working_mem_bytes` is
        the in-flight lock's request, carried only so a shared-memory refusal can price the
        holdback it actually applied (None: the configured default)."""
        if isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad):
            # Partial load is not supported, so the only choice is to try and fit it all into VRAM.
            #
            # On an integrated GPU that gamble is not survivable: "VRAM" is system RAM, so
            # overshooting means the kernel OOM-killer delivers SIGKILL and the process dies with
            # no exception to catch and nothing useful in the log. vram_available there is read
            # from actual free system memory, so it is worth trusting -- refuse up front and
            # leave the caller an error it can act on. Devices with their own VRAM keep the
            # try-anyway behaviour, where the failure is a catchable allocator error.
            #
            # MPS shares memory the same way and would benefit from the same guard, but macOS
            # degrades differently (compressed memory, a large default swap) and changing Mac
            # behaviour is out of scope here.
            #
            # The comparison must be against the bytes still to be moved, not the model's
            # total: a resident model's weights already occupy the same DRAM that vram_available
            # is read from, so its total can exceed "available" precisely because it is loaded.
            # full_load_to_vram() is a no-op for a resident model; comparing the total would
            # refuse every re-lock.
            #
            # The refusal is raised outside the `try` below: nothing has moved, so the model is not
            # in a bad state and its cache entry stays for a later retry. It is a plain
            # torch.OutOfMemoryError because the queue reports the exception's class name as the
            # item's error type, and the legacy UI keys its out-of-memory help on that name.
            model_bytes_needed = cache_entry.cached_model.total_bytes() - cache_entry.cached_model.cur_vram_bytes()
            device = cache_entry.cached_model.compute_device
            if (
                hasattr(cache_entry.cached_model.model, "to")
                and (_is_integrated_xpu(device) or device_is_integrated_cuda(device))
                and model_bytes_needed > max(vram_available, 0)
            ):
                detail, advice = self._shared_memory_diagnostic(working_mem_bytes)
                raise torch.OutOfMemoryError(
                    f"Cannot load model '{cache_entry.key}' onto {device}: it needs "
                    f"{model_bytes_needed / MB:.2f}MB but only {max(vram_available, 0) / MB:.2f}MB is usable: "
                    f"{detail}. {device} shares memory with the CPU, and models are loaded onto it in full, "
                    f"so proceeding would exhaust system memory. {advice}"
                )
        try:
            if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
                return cache_entry.cached_model.partial_load_to_vram_chunk(vram_available, max_bytes=max_move_bytes)
            elif isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad):  # type: ignore
                return cache_entry.cached_model.full_load_to_vram(), False
            else:
                raise ValueError(f"Unsupported cached model type: {type(cache_entry.cached_model)}")
        except Exception as e:
            if isinstance(e, torch.OutOfMemoryError):
                self._logger.warning("Insufficient GPU memory to load model. Aborting")
            # If an exception occurs, the model could be left in a bad state, so we delete it from the cache entirely.
            self._delete_cache_entry(cache_entry)
            raise

    def _move_model_to_vram_funded(
        self,
        cache_entry: CacheRecord,
        initial_budget: int,
        max_move_bytes: Optional[int],
        streaming_reserve: int,
        *,
        working_mem_bytes: Optional[int] = None,
        host_scratch: int = 0,
        buffer_bytes_needed: int = 0,
    ) -> tuple[int, bool]:
        """Move an integrated-CUDA partial-load model in funded passes, re-sampling the pool after each.

        A move may return CPU pages, but allocator retention, file mappings and CPU shadows can leave
        the pool unchanged or reduce it. A fresh sample funds the next pass whenever room remains, without
        assuming any storage class or final residency. ``max_move_bytes`` bounds this call's total moves;
        a pass that reaches it with weights still to move reports truncated so the caller continues.
        """
        weight_bytes = 0
        pass_cap = max_move_bytes
        budget = initial_budget
        # The first pass always runs, even at a zero budget: a settled lock reports its state (and the
        # autocast wrappers / buffers settle) whether or not a byte moves. Later passes re-sample.
        while True:
            moved, truncated = self._move_model_to_vram(
                cache_entry, budget, pass_cap, working_mem_bytes=working_mem_bytes
            )
            weight_bytes += moved
            # The first chunk always moves the outstanding buffers. Its return count includes only
            # resident state-dict weights, but buffers also make progress and consume the pacing cap.
            transferred = moved + buffer_bytes_needed
            buffer_bytes_needed = 0
            if truncated or not transferred:
                break
            if cache_entry.cached_model.cur_vram_bytes() >= cache_entry.cached_model.total_bytes():
                break
            if pass_cap is not None:
                pass_cap -= transferred
                if pass_cap <= 0:
                    return weight_bytes, True
            budget = max(self._weight_move_room(working_mem_bytes, host_scratch) - streaming_reserve, 0)
            if budget <= 0:
                break
        return weight_bytes, truncated

    def _move_model_to_ram(
        self,
        cache_entry: CacheRecord,
        vram_bytes_to_free: int,
        keep_required_weights_in_vram: bool | None = None,
    ) -> int:
        if probe.armed:
            probe.offloading(self, cache_entry)
        try:
            if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
                host_bytes_available = None
                if device_is_integrated_cuda(cache_entry.cached_model.compute_device):
                    host_bytes_available = weight_streaming.PINNED_STORAGES.host_memory_available(
                        _host_memory_available
                    )
                return cache_entry.cached_model.partial_unload_from_vram(
                    vram_bytes_to_free,
                    keep_required_weights_in_vram=(
                        cache_entry.is_locked
                        if keep_required_weights_in_vram is None
                        else keep_required_weights_in_vram
                    ),
                    host_bytes_available=host_bytes_available,
                )
            elif isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad):  # type: ignore
                if device_is_integrated_cuda(cache_entry.cached_model.compute_device):
                    resident_bytes = (
                        cache_entry.cached_model.cur_vram_bytes()
                        if cache_entry.cached_model.get_cpu_state_dict() is None
                        else 0
                    ) + cache_entry.cached_model.host_bytes_needed_for_full_unload()
                    host_bytes_available = weight_streaming.PINNED_STORAGES.host_memory_available(
                        _host_memory_available
                    )
                    if resident_bytes > max(host_bytes_available, 0):
                        raise HostMemoryAdmissionError(
                            f"Its {resident_bytes / MB:.2f}MB resident tensors/state need more than the "
                            f"{max(host_bytes_available, 0) / MB:.2f}MB available."
                        )
                return cache_entry.cached_model.full_unload_from_vram()
            else:
                raise ValueError(f"Unsupported cached model type: {type(cache_entry.cached_model)}")
        except HostMemoryAdmissionError as e:
            # The queue and legacy UI recognize the exact torch.OutOfMemoryError class name.
            raise torch.OutOfMemoryError(f"Cannot unload model '{cache_entry.key}' to host memory: {e}") from e
        except Exception:
            # If an exception occurs, the model could be left in a bad state, so we delete it from the cache entirely.
            self._delete_cache_entry(cache_entry)
            raise

    @cuda_device_synchronized
    def unload_model_from_vram(
        self,
        cache_entry: CacheRecord,
        vram_bytes_to_free: int,
        keep_required_weights_in_vram: bool = False,
    ) -> int:
        """Unload model weights through cache error handling.

        Caller must hold the model's usage lock when unloading a model that is in use.
        The cache entry may already have been evicted; the cached model remains safe to
        operate on while its owning handle is still alive.
        """
        return self._move_model_to_ram(
            cache_entry,
            vram_bytes_to_free,
            keep_required_weights_in_vram=keep_required_weights_in_vram,
        )

    @synchronized
    def working_mem_for_residency(self, cache_entry: CacheRecord, max_resident_bytes: int) -> int:
        """Working-memory request that leaves room to bring this model up to its resident weight target."""
        if cache_entry.cached_model.compute_device.type == "cpu":
            return 0
        additional_weights = max(0, max_resident_bytes - cache_entry.cached_model.cur_vram_bytes())
        # The lock will subtract the requested working memory in place of its default reserve.
        capacity = self._get_vram_available(None) + self._working_mem_reserve(None)
        return max(0, capacity - additional_weights)

    @synchronized
    def hold_model_residency(self, cache_entry: CacheRecord, max_resident_bytes: int) -> int:
        """Trim a locked model that keeps running to at most ``max_resident_bytes`` of resident weights, counting what
        it streams in: returns the bytes moved to RAM.

        A model that streams from RAM (`async_weight_streaming`) holds up to `weight_streaming_reserve_bytes()` of
        copies in flight on top of its resident weights, which the caller's limit has to leave room for, whether the
        lock settled above the limit or already under it by the reserve its own load planned. The reserve is asked for
        here, which also plans the streaming that follows (a lock that planned none registers nothing new). A model
        that stays fully resident streams nothing.
        """
        cached_model = cache_entry.cached_model
        resident = cached_model.cur_vram_bytes()
        if isinstance(cached_model, CachedModelWithPartialLoad) and max_resident_bytes < cached_model.total_bytes():
            if device_is_integrated_cuda(cached_model.compute_device):
                # An in-lock trim can introduce streaming. Only current headroom can fund it, since
                # the trim itself may release no pages. The pin reserve already includes reserve_vram_gb.
                working_mem = cached_model.pin_reserve_bytes - int(self._reserve_vram_gb * GB)
                room = self._weight_move_room(working_mem, cached_model.transfer_scratch_bytes)
                resident += cached_model.weight_streaming_reserve_bytes(min(room, max_resident_bytes))
            else:
                resident += cached_model.weight_streaming_reserve_bytes()
        excess = resident - max_resident_bytes
        if excess <= 0:
            return 0
        freed = self._move_model_to_ram(cache_entry, excess, keep_required_weights_in_vram=True)
        if (
            freed < excess
            and isinstance(cached_model, CachedModelWithPartialLoad)
            and device_is_integrated_cuda(cached_model.compute_device)
        ):
            # Required weights (including tied names) stayed resident. The remaining allowance
            # cannot cover the planned copies, even though the plan alone fitted the target.
            cached_model.weight_streaming_reserve_bytes(0)
        return freed

    def _weight_move_room(self, working_mem_bytes: Optional[int], host_scratch: int) -> int:
        """A blocking transfer's staging buffer competes with Linux shared RAM, outside the VRAM cache cap."""
        if not host_scratch:
            return self._get_vram_available(working_mem_bytes)
        return min(
            self._integrated_cuda_budget_limits(
                working_mem_bytes, self._max_vram_cache_size_gb is not None, host_scratch=host_scratch
            )
        )

    def _get_vram_available(self, working_mem_bytes: Optional[int], honor_cap: bool = True) -> int:
        """Calculate the amount of additional VRAM available for the cache to use (takes into account the working
        memory).

        `honor_cap=False` measures the device instead of `max_vram_cache_size_gb`: see
        `_get_physical_vram_available`.
        """
        capped = honor_cap and self._max_vram_cache_size_gb is not None
        if device_is_integrated_cuda(self._execution_device):
            return min(self._integrated_cuda_budget_limits(working_mem_bytes, capped))
        if capped:
            return self._get_vram_cap_room(working_mem_bytes)

        available = TorchDevice.memory_available_to_process(self._execution_device) - self._get_vram_in_use()
        if device_has_dedicated_vram(self._execution_device):
            available += self._get_reclaimable_allocator_bytes()
        return available - self._working_mem_reserve(working_mem_bytes) - int(self._reserve_vram_gb * GB)

    def _cuda_driver_free(self) -> int:
        if device_is_integrated_cuda(self._execution_device):
            return self._integrated_cuda_free()
        free, _ = TorchDevice.cuda_mem_get_info(self._execution_device)
        return free

    def _integrated_cuda_free(self) -> int:
        return TorchDevice.integrated_cuda_memory_free(
            self._execution_device, after_pending_pins=weight_streaming.PINNED_STORAGES.host_memory_available
        )

    def _integrated_cuda_budget_limits(
        self, working_mem_bytes: Optional[int], capped: bool, trim_credit: int = 0, *, host_scratch: int = 0
    ) -> tuple[int, int]:
        """Room under the host pool and device-only constraints, from one sample of each."""
        host, device = TorchDevice.integrated_cuda_memory_limits(
            self._execution_device, after_pending_pins=weight_streaming.PINNED_STORAGES.host_memory_available
        )
        adjustment = (
            self._get_reclaimable_allocator_bytes()
            - self._working_mem_reserve(working_mem_bytes)
            - int(self._reserve_vram_gb * GB)
        )
        # A pending allocator trim can improve the physical limits. Freeing the weights already
        # improved the cache cap, so apply that cap after crediting the trim.
        adjustment += trim_credit
        device += adjustment
        if capped:
            device = min(device, self._get_vram_cap_room(working_mem_bytes))
        # Torch can reuse its allocator blocks for destinations. CPU scratch needs actual host pages.
        host_room = host + adjustment - host_scratch
        if host_scratch > host:
            host_room = min(host_room, host - host_scratch)
        return host_room, device

    def _get_vram_cap_room(self, working_mem_bytes: Optional[int]) -> int:
        """What `max_cache_vram_gb` still leaves the cache: the cap less the working-memory reserve, the bytes the
        cache holds on the device and `reserve_vram_gb`. Only meaningful with the cap set.

        It samples no host memory. On integrated CUDA the budget is the smaller of this and the pool's room, so
        which of the two binds is decided against a single pool sample: two samples of the pool can differ by a
        page and name the wrong one.
        """
        assert self._max_vram_cache_size_gb is not None
        return (
            int(self._max_vram_cache_size_gb * GB)
            - self._working_mem_reserve(working_mem_bytes)
            - self._get_vram_in_use()
            - int(self._reserve_vram_gb * GB)
        )

    def _vram_cap_binds(self, working_mem_bytes: Optional[int]) -> bool:
        """Whether `max_cache_vram_gb`, not free memory, is what limits the cache's budget right now.

        On integrated CUDA the budget is the smaller of the cap's room and the pool's, so the cap binds when its
        room is no larger. On any other device a set cap is the whole budget.
        """
        if self._max_vram_cache_size_gb is None:
            return False
        if not device_is_integrated_cuda(self._execution_device):
            return True
        return self._get_vram_cap_room(working_mem_bytes) <= self._get_vram_available(
            working_mem_bytes, honor_cap=False
        )

    def _inactive_cuda_split_bytes(self) -> int:
        """Bytes held in free blocks of partially occupied native CUDA segments."""
        try:
            return int(torch.cuda.memory_stats(self._execution_device).get("inactive_split_bytes.all.current", 0))
        except RuntimeError:
            return 0

    def _get_reclaimable_allocator_bytes(self) -> int:
        """Bytes the torch caching allocator holds for this device but is not using, excluding
        inactive-split slack (free space inside partially-occupied segments, which cannot serve a
        large contiguous allocation and which empty_cache() cannot return to the driver).

        Best-effort: 0 when the backend does not expose allocator stats, and 0 under
        expandable-segments mode — there, freed blocks inside a segment are NOT counted as
        inactive splits and a large allocation cannot use the holes, so the whole
        (reserved - allocated) figure is untrustworthy (a measured hard OOM on an allocation the
        credited budget claimed would fit). empty_cache() does unmap the freed pages, which is why
        `_offload_unlocked_models` runs one after each offload in that mode; what it cannot do is
        make the credit trustworthy before it runs.

        Likewise 0 under cudaMallocAsync (`_uses_cuda_async_pool`): the pool reports no inactive splits, so a
        fragmented pool's whole reserved-minus-allocated gap would count while a trim can return only the chunks
        without a live allocation.
        """
        if expandable_segments_enabled() or self._uses_cuda_async_pool():
            return 0
        try:
            if self._execution_device.type == "cuda":
                reserved = torch.cuda.memory_reserved(self._execution_device)
                allocated = torch.cuda.memory_allocated(self._execution_device)
                stats = torch.cuda.memory_stats(self._execution_device)
            elif self._execution_device.type == "xpu":
                reserved = torch.xpu.memory_reserved(self._execution_device)
                allocated = torch.xpu.memory_allocated(self._execution_device)
                stats = torch.xpu.memory_stats(self._execution_device)
            else:
                return 0
            inactive_split = int(stats.get("inactive_split_bytes.all.current", 0))
            return max(0, int(reserved) - int(allocated) - inactive_split)
        except Exception:
            return 0

    def _get_physical_vram_available(self, working_mem_bytes: Optional[int] = None) -> int:
        """VRAM a load *outside* the cache can still take on the execution device, less the working-memory reserve
        (`working_mem_bytes`, never less than the configured one).

        Unlike `_get_vram_available`, this ignores `max_vram_cache_size_gb`: the cap limits how much of the card the
        cache may occupy, but an out-of-cache model (e.g. the BitsAndBytes-quantized Qwen encoder) is not subject to
        it - its only limit is what the device physically has free. Measuring the cap here would report a shortfall
        on every run and offload every unlocked model regardless of how much room the card has.

        The device measurement is the same one `lock()` budgets from, including its credit for the allocator's
        reclaimable reserve (`_get_reclaimable_allocator_bytes`), where offloaded weights sit until the offload's
        `empty_cache()`; under expandable segments and cudaMallocAsync there is no credit, and the offload trims after
        each model. Crediting the raw reserved-minus-allocated figure instead over-reports in both and by
        intra-segment slack — the measured-OOM cases that helper exists to exclude.
        """
        return self._get_vram_available(working_mem_bytes, honor_cap=False)

    def calibration_capacity(self) -> int:
        """What the measured lock of a working-memory calibration can get on the execution device, its working memory
        and the model it locks together: `_get_vram_available` without a working-memory reserve, which the calibration
        sizes itself, as it stands once the calibration's pre-lock offload (`offload_unlocked_models_from_vram`) ran.

        On a device with dedicated VRAM that offload attempts every other unlocked model, so what successfully leaves
        the cache's device counts as available. A host-memory refusal may leave one resident. On one whose memory is
        system RAM (MPS, an integrated GPU) it moves nothing, so what is allocated now stays subtracted, as the lock
        subtracts it. Within `max_vram_cache_size_gb` (the lock budgets
        against the cap; the device must still hold it), less `reserve_vram_gb`. Non-expandable integrated CUDA includes
        the allocator's reclaimable credit in both capped and uncapped budgets, matching `_get_vram_available()`.
        """
        live = 0 if device_has_dedicated_vram(self._execution_device) else self._get_vram_in_use()
        if device_is_integrated_cuda(self._execution_device):
            available = self._integrated_cuda_free() + self._get_reclaimable_allocator_bytes()
        else:
            available = TorchDevice.memory_available_to_process(self._execution_device) - live
        if self._max_vram_cache_size_gb is not None:
            available = min(available, int(self._max_vram_cache_size_gb * GB) - live)
        return available - int(self._reserve_vram_gb * GB)

    def _get_vram_in_use(self) -> int:
        """Get the amount of VRAM currently in use by the cache."""
        if self._execution_device.type == "cuda":
            # Must be queried for THIS cache's execution device, not the process-current device. In
            # multi-GPU mode each worker calls torch.cuda.set_device for its own GPU, so the current
            # device flips between workers; querying without the device argument can read a different
            # (e.g. idle) GPU's allocation. That breaks the cancellation in _get_vram_available
            # (which adds vram_allocated(execution_device)), inflating "available" toward total VRAM
            # so the cache never offloads - causing VRAM OOMs that ignore device_working_mem_gb.
            return torch.cuda.memory_allocated(self._execution_device)
        elif self._execution_device.type == "xpu":
            # Same per-device requirement as CUDA above.
            return torch.xpu.memory_allocated(self._execution_device)
        elif self._execution_device.type == "mps":
            return torch.mps.current_allocated_memory()
        else:
            raise ValueError(f"Unsupported execution device type: {self._execution_device.type}")
        # Alternative definition of VRAM in use:
        # return sum(ce.cached_model.cur_vram_bytes() for ce in self._cached_models.values())

    def _calc_ram_available_to_model_cache(self) -> int:
        """Calculate the amount of RAM available for the cache to use."""
        # If self._max_ram_cache_size_gb is set, then it overrides the default logic.
        if self._max_ram_cache_size_gb is not None:
            self._logger.info(f"Using user-defined RAM cache size: {self._max_ram_cache_size_gb} GB.")
            return int(self._max_ram_cache_size_gb * GB)

        # Heuristics for dynamically calculating the RAM cache size, **in order of increasing priority**:
        # 1. As an initial default, use 50% of the total RAM for InvokeAI.
        #   - Assume a 2GB baseline for InvokeAI's non-model RAM usage, and use the rest of the RAM for the model cache.
        # 2. On a system with a lot of RAM, users probably don't want InvokeAI to eat up too much RAM.
        #    There are diminishing returns to storing more and more models. So, we apply an upper bound. (Keep in mind
        #    that most OSes have some amount of disk caching, which we still benefit from if there is excess memory,
        #    even if we drop models from the cache.)
        #    - On systems without a CUDA device, the upper bound is 32GB.
        #    - On systems with CUDA, the upper bound is 1x the device-reported pool (less working memory).
        #      For integrated CUDA, that pool is shared with the host and bounds both cache and device use.
        # 3. Absolute minimum of 4GB.

        # NOTE(ryand): We explored dynamically adjusting the RAM cache size based on memory pressure (using psutil), but
        # decided against it for now, for the following reasons:
        # - It was surprisingly difficult to get memory metrics with consistent definitions across OSes. (If you go
        #   down this path again, don't underestimate the amount of complexity here and be sure to test rigorously on all
        #   OSes.)
        # - Making the RAM cache size dynamic opens the door for performance regressions that are hard to diagnose and
        #   hard for users to understand. It is better for users to see that their RAM is maxed out, and then override
        #   the default value if desired.

        # Lookup the total VRAM size for the CUDA or XPU execution device. CUDA's integrated
        # devices need the allocation total from mem_get_info(): on Spark, device properties can
        # expose only the dedicated carveout while CUDA allocations may use the combined pool.
        # This creates a CUDA context at startup, unlike the property query, but is required for
        # the cache cap to match the allocation budget used by runtime admission. XPU keeps the
        # property query because its mem_get_info() path may not be available on all systems.
        total_vram_bytes: int | None = None
        if self._execution_device.type == "cuda":
            integrated_cuda = device_is_integrated_cuda(self._execution_device)
            properties = torch.cuda.get_device_properties(self._execution_device)
            if integrated_cuda:
                _, total_vram_bytes = TorchDevice.cuda_mem_get_info(self._execution_device)
                if self._max_vram_cache_size_gb is not None:
                    total_vram_bytes = min(total_vram_bytes, int(self._max_vram_cache_size_gb * GB))
                    return max(total_vram_bytes - int(self._execution_device_working_mem_gb * GB), 0)
                return max(total_vram_bytes - int(self._execution_device_working_mem_gb * GB), MIN_RAM_CACHE_BYTES)
            total_vram_bytes = properties.total_memory
        elif self._execution_device.type == "xpu" and device_has_dedicated_vram(self._execution_device):
            # A total of 0 means "unknown" (the device couldn't report total_memory). Treat it like
            # the CPU case (None) so the RAM heuristic below doesn't compute a negative cache cap.
            #
            # Integrated GPUs are excluded above: their total_memory is a share of system RAM, so
            # capping the RAM cache at "1x VRAM" would cap RAM against itself (heuristic 2).
            total_vram_bytes = int(torch.xpu.get_device_properties(self._execution_device).total_memory) or None

        # Apply heuristic 1.
        # ------------------
        heuristics_applied = [1]
        total_system_ram_bytes = psutil.virtual_memory().total
        # Assumed baseline RAM used by InvokeAI for non-model stuff.
        baseline_ram_used_by_invokeai = RAM_CACHE_BASELINE_BYTES
        ram_available_to_model_cache = int(
            total_system_ram_bytes * RAM_CACHE_SYSTEM_FRACTION - baseline_ram_used_by_invokeai
        )

        # Apply heuristic 2.
        # ------------------
        max_ram_cache_size_bytes = 32 * GB
        if total_vram_bytes is not None:
            if self._max_vram_cache_size_gb is not None:
                max_ram_cache_size_bytes = int(self._max_vram_cache_size_gb * GB)
            else:
                max_ram_cache_size_bytes = total_vram_bytes - int(self._execution_device_working_mem_gb * GB)
        if ram_available_to_model_cache > max_ram_cache_size_bytes:
            heuristics_applied.append(2)
            ram_available_to_model_cache = max_ram_cache_size_bytes

        # Apply heuristic 3.
        # ------------------
        if ram_available_to_model_cache < MIN_RAM_CACHE_BYTES:
            heuristics_applied.append(3)
            ram_available_to_model_cache = MIN_RAM_CACHE_BYTES

        self._logger.info(
            f"Calculated model RAM cache size: {ram_available_to_model_cache / MB:.2f} MB. Heuristics applied: {heuristics_applied}."
        )
        return ram_available_to_model_cache

    @staticmethod
    def calc_system_ram_headroom_bytes() -> int:
        """The default system-wide cap on TOTAL model-cache RAM, leaving headroom for the OS.

        This is the maximum RAM the model caches should collectively use when the user has not set an
        explicit `max_cache_ram_gb`. It mirrors heuristic 1 of `_calc_ram_available_to_model_cache`
        (a fraction of system RAM, less InvokeAI's baseline) with the same minimum floor.

        In multi-GPU mode there is one cache per device, and each device's heuristic independently
        allows up to this fraction of system RAM; summed across N devices that would claim ~Nx as
        much RAM and cause the system to swap. The model manager uses this value to cap that sum so a
        safe amount of RAM is always left for the OS and other processes.
        """
        total_system_ram_bytes = psutil.virtual_memory().total
        return max(
            int(total_system_ram_bytes * RAM_CACHE_SYSTEM_FRACTION) - RAM_CACHE_BASELINE_BYTES,
            MIN_RAM_CACHE_BYTES,
        )

    def _get_ram_in_use(self) -> int:
        """Get the amount of RAM currently in use.

        With a shared RamBudget attached, this returns the deduplicated, system-wide total across all
        per-device caches (shared model weights counted once). Without one, it returns this cache's
        local sum.
        """
        if self._ram_budget is not None:
            return self._ram_budget.total_in_use()
        return sum(ce.cached_model.total_bytes() for ce in self._cached_models.values())

    def _get_ram_available(self) -> int:
        """Get the amount of RAM available for the cache to use."""
        if self._ram_budget is not None:
            return self._ram_budget.available()
        return self._ram_cache_size_bytes - self._get_ram_in_use()

    def _capture_memory_snapshot(self) -> Optional[MemorySnapshot]:
        if self._log_memory_usage:
            return MemorySnapshot.capture()
        return None

    def _get_vram_state_str(self, model_cur_vram_bytes: int, model_total_bytes: int, vram_available: int) -> str:
        """Helper function for preparing a VRAM state log string."""
        model_cur_vram_bytes_percent = model_cur_vram_bytes / model_total_bytes if model_total_bytes > 0 else 0
        return (
            f"model_total={model_total_bytes / MB:.0f} MB, "
            + f"model_vram={model_cur_vram_bytes / MB:.0f} MB ({model_cur_vram_bytes_percent:.1%} %), "
            # + f"vram_total={int(self._max_vram_cache_size * GB)/MB:.0f} MB, "
            + f"vram_available={(vram_available / MB):.0f} MB, "
        )

    def _offload_unlocked_models(
        self,
        vram_bytes_required: int,
        working_mem_bytes: Optional[int] = None,
        pretrim: bool = True,
        ledger: Optional["OffloadLedger"] = None,
        all_or_nothing: bool = False,
        honor_cap: bool = True,
        host_scratch: int = 0,
    ) -> int:
        """Best-effort offload of unlocked models from the execution_device until room is available or all eligible
        entries have been attempted. Host-memory admission refusal may leave an entry resident; unexpected transfer
        failures propagate. Locked models are never offloaded.

        `all_or_nothing`: the caller can use the room only if the whole request is met (a model that loads in full,
        an out-of-cache load). Idle entries are then dropped only if dropping them can meet it:
        emptying the cache for a request that is refused anyway costs every later load a read from disk.

        On integrated CUDA an offload can evict, because RAM and the device are one pool: an idle entry without a
        RAM copy can be dropped to return its pages. Entries with a RAM copy unload redundant device weights first.

        `honor_cap=False` measures physical headroom for a driver reserve or out-of-cache allocation,
        which is independent of the cache's own VRAM cap.

        `pretrim`: under cudaMallocAsync, trim the allocator's pool once before the first offload when it holds enough
        unused bytes to matter. Off for a caller that just trimmed it and for the continuation passes of a paced lock,
        so it only runs in a request's first offload, whose ledger still has its trim past a busy peer.
        `ledger`: what the caller's earlier offloads left pending, and whether it may still run its one trim past a
        busy peer (`OffloadLedger`). By default a fresh one: the call is a request of its own.

        Returns:
            int: The number of bytes freed based on believed model sizes. The actual change in VRAM may be different.
        """
        if ledger is None:
            ledger = OffloadLedger()
        # The cache's own budget is measured against the cap: a trim cannot show up in it, and an offload shows up
        # at once through the allocated bytes.
        capped = honor_cap and self._max_vram_cache_size_gb is not None
        integrated_cuda = device_is_integrated_cuda(self._execution_device)
        host_room: int | None = None
        device_room: int | None = None
        measure = self._get_vram_available if honor_cap else self._get_physical_vram_available

        def measure_available(trim_credit: int = 0) -> int:
            nonlocal host_room, device_room
            if integrated_cuda:
                # Compare both constraints from the same sample that drives the shortfall.
                # CPU-only weights can improve only the host/commit side of this budget.
                host_room, device_room = self._integrated_cuda_budget_limits(
                    working_mem_bytes, capped, trim_credit, host_scratch=host_scratch
                )
                return min(host_room, device_room)
            return measure(working_mem_bytes) + trim_credit

        self._logger.debug(
            f"Offloading unlocked models with goal of making room for {vram_bytes_required / MB:.2f}MB of VRAM."
        )
        vram_bytes_freed = 0
        # Under expandable segments and cudaMallocAsync the measurement credits no allocator-held blocks, so an
        # offload only shows up once empty_cache() returns its pages; without it every unlocked model would
        # be unloaded by the full shortfall. When a peer device is mid-session that release is
        # deferred, and the bytes just freed are credited to the measurement instead. That credit is
        # the optimistic figure `_get_reclaimable_allocator_bytes` refuses to grant -- the
        # allocator holds those bytes, but a large contiguous allocation may not be servable from
        # them -- so it only steers offloading: the load that follows re-measures for itself (`lock`,
        # `make_room_in_vram`) and streams from RAM if the room did not materialize. A deferred
        # release stays pending, so its bytes are credited for the rest of the caller's request, every
        # paced pass of a lock included (`OffloadLedger`); otherwise each pass would offload the same
        # shortfall again. A release the backend refused is credited for this call only: torch reuses
        # those blocks all the same, but no release is pending for them.
        #
        # Under cudaMallocAsync a request turns the deferred credit into room once
        # (`_force_trim`): when the credit is what meets the shortfall, or every unlocked model is
        # out, it runs the deferred trim past the peer and goes on from what the driver then reports,
        # so a trim that returned less than believed is followed up like any other short offload.
        # That trim waits out the peer's current kernel (40-100 s for a video step) while this thread
        # holds the cache lock and the model-load read lock, and the peer cannot allocate meanwhile.
        # Trims deferred after it are credited and stay deferred.
        async_pool = self._uses_cuda_async_pool()
        empty_cache_per_offload = expandable_segments_enabled() or async_pool
        # A capped budget credits no trim, so it has none to turn into room.
        may_trim_past_peer = async_pool and not capped
        vram_bytes_refused = 0

        def deferred_credit() -> int:
            if ledger.deferred_bytes and TorchDevice.release_epoch() != ledger.deferred_epoch:
                # A release ran since the deferral (another thread's step-boundary flush, or another device's
                # session): the pool is process-global, so it returned these bytes too.
                ledger.deferred_bytes = 0
            if ledger.deferred_bytes <= 0:
                return 0
            # The load's own allocations reuse the pool's unused bytes first. A backend without a reserved figure
            # leaves the credit uncapped, as it always was.
            if self._execution_device.type == "cuda":
                reserved = torch.cuda.memory_reserved(self._execution_device)
            elif self._execution_device.type == "xpu":
                reserved = torch.xpu.memory_reserved(self._execution_device)
            else:
                return ledger.deferred_bytes
            return max(0, min(ledger.deferred_bytes, reserved - self._get_vram_in_use()))

        def released() -> None:
            # A release of this request ran: the driver sees everything it freed, the refused bytes included.
            nonlocal vram_bytes_refused
            ledger.deferred_bytes = 0
            vram_bytes_refused = 0

        def trim_deferred_offload() -> bool:
            """Spend the request's trim past a busy peer on the weights its deferred trims hold back."""
            if not (may_trim_past_peer and ledger.peer_trim_left) or deferred_credit() <= 0:
                return False
            ledger.peer_trim_left = False
            if not self._force_trim(ledger):
                # The bytes are still the pool's and torch still reuses them: the credit stands, as for a refusal.
                return False
            released()
            return True

        def shortfall() -> int:
            # We do not fully trust the count of bytes freed, so this measures again each time.
            short = vram_bytes_required - measure_available(deferred_credit() + vram_bytes_refused)
            if short <= 0 and trim_deferred_offload():
                short = vram_bytes_required - measure_available()
            return short

        if async_pool and pretrim and not capped:
            # A trim returns the pool's unused bytes, which may cover part or all of the shortfall: offload only for
            # what is still short afterwards.
            short = vram_bytes_required - measure_available()
            unused_in_pool = torch.cuda.memory_reserved(self._execution_device) - self._get_vram_in_use()
            if (
                short > 0
                and unused_in_pool >= _MIN_RELEASABLE_FOR_RESERVE
                and TorchDevice.empty_cache() is EmptyCacheOutcome.DEFERRED
                and unused_in_pool >= short
                and ledger.peer_trim_left
                and self._has_offloadable_vram()
            ):
                # A busy peer deferred it. With weights to offload, the request would free them and then spend its
                # trim past the peer on them, and that trim would return these unused bytes too: spend it here
                # instead, and offload only what is still short after it. Without weights to offload no trim would be
                # forced, so none is here either: unused bytes alone (an earlier node's activations) do not buy a stall
                # of the peer, and the load's allocations reuse them anyway. The trade-off: the pool's unused bytes
                # are not what the trim returns (chunks with a live allocation stay), so a trim that returns too
                # little has spent the request's one trim, and the rest is offloaded with trims that stay deferred,
                # credited (`OffloadLedger`), while the load streams what does not fit.
                ledger.peer_trim_left = False
                self._force_trim(ledger)
        # A partial offload that returned less than believed is followed up on the same entry, which only a device
        # with memory of its own can tell: on shared memory (MPS, an integrated GPU) moving weights frees nothing net.
        remeasure_entry = device_has_dedicated_vram(self._execution_device)
        # TODO(ryand): Give more thought to the offloading policy used here.
        models_cleared = 0
        integrated_bytes_freed = 0
        if integrated_cuda:

            def offload_integrated_entries() -> None:
                # Keep only keys, so an eviction releases its model before the next memory sample.
                # A shadow makes device weights cheap to unload. Try those moves before dropping any
                # model that would have to be read from disk again.
                keys = sorted(self._cached_models, key=lambda key: self._cached_models[key].cached_model.total_bytes())
                shadowed = [
                    key for key in keys if self._cached_models[key].cached_model.get_cpu_state_dict() is not None
                ]
                deferred_cpu: list[str] = []
                remaining_pool_bytes: int | None = None
                remaining_device_bytes = 0
                pool_ceiling_is_sound: bool | None = None

                def account_release(epoch: int, freed: int) -> None:
                    """Account one offload's release of the bytes it freed: a ran trim clears the
                    request's pending credit, a deferred one is credited to the request for the rest
                    of the request, a refused one is counted for this call only."""
                    nonlocal vram_bytes_refused
                    if freed <= 0 or not empty_cache_per_offload:
                        return
                    outcome = TorchDevice.empty_cache()
                    if outcome is EmptyCacheOutcome.RAN:
                        released()
                    elif outcome is EmptyCacheOutcome.DEFERRED:
                        ledger.defer(freed, epoch)
                    else:
                        vram_bytes_refused += freed

                def unload_shadowed(stage: int) -> bool:
                    """Unload the shadowed entries' device weights, smallest first, until the measured
                    shortfall is met: `_UNLOAD_SHORTFALL` asks each entry for the shortfall, and
                    `_UNLOAD_REST` takes everything the entry still holds on the device. Returns whether
                    the shortfall is met and the walk can stop."""
                    nonlocal vram_bytes_freed
                    for key in shadowed:
                        cache_entry = self._cached_models.get(key)
                        if cache_entry is None:
                            continue
                        # We do not fully trust the count of bytes freed, so this measures again each time.
                        vram_bytes_shortfall = shortfall()
                        if vram_bytes_shortfall <= 0:
                            return True
                        if cache_entry.is_locked or cache_entry.in_first_use_window:
                            # TODO(ryand): In the future, we may want to partially unload locked models, but this requires
                            # careful handling of model patches (e.g. LoRA).
                            continue
                        assert host_room is not None and device_room is not None
                        # The cache already owns a complete CPU shadow, so the device copy is redundant:
                        # unload the device weights in place and keep the entry cached, live handles or
                        # not - a drop would force a rebuild from disk for weights the cache still holds.
                        # For a record with live handles, detaching would additionally leave the handle's
                        # device weights resident while reporting zero bytes freed.
                        bytes_to_unload = vram_bytes_shortfall
                        if stage == _UNLOAD_REST:
                            # An unload can show up as less free memory than the bytes it moved. The next stage
                            # drops entries, so everything still on the device goes first.
                            bytes_to_unload = cache_entry.cached_model.cur_vram_bytes()
                            if bytes_to_unload <= 0:
                                continue
                        epoch = TorchDevice.release_epoch()
                        try:
                            cache_entry_bytes_freed = self._move_model_to_ram(cache_entry, bytes_to_unload)
                        except torch.OutOfMemoryError as exc:
                            if isinstance(exc.__cause__, HostMemoryAdmissionError):
                                continue
                            raise
                        if cache_entry_bytes_freed > 0:
                            self._logger.debug(
                                f"Unloaded {cache_entry.key} from VRAM to free {(cache_entry_bytes_freed / MB):.0f} MB."
                            )
                            account_release(epoch, cache_entry_bytes_freed)
                        vram_bytes_freed += cache_entry_bytes_freed
                    return False

                def drop_entries(stage_keys: list[str], stage: int) -> bool:
                    """Drop whole entries, smallest first, until the measured shortfall is met.
                    `_DROP_IDLE` walks every key and defers a CPU-only entry to revisit once when
                    only the host side can still cover the request; `_REVISIT_CPU` re-examines those
                    deferrals. Returns whether the walk stops: the shortfall is met, or the
                    all-or-nothing ceiling shows every eligible drop still cannot cover the request."""
                    nonlocal vram_bytes_freed, models_cleared, integrated_bytes_freed
                    nonlocal remaining_pool_bytes, remaining_device_bytes, pool_ceiling_is_sound
                    for key in stage_keys:
                        cache_entry = self._cached_models.get(key)
                        if cache_entry is None:
                            continue
                        # We do not fully trust the count of bytes freed, so this measures again each time.
                        vram_bytes_shortfall = shortfall()
                        if vram_bytes_shortfall <= 0:
                            return True
                        if cache_entry.is_locked or cache_entry.in_first_use_window:
                            # TODO(ryand): In the future, we may want to partially unload locked models, but this requires
                            # careful handling of model patches (e.g. LoRA).
                            continue
                        assert host_room is not None and device_room is not None
                        # Detaching a live handle frees nothing and makes the next lookup rebuild a
                        # model the handle still owns. Explicit invalidation can still detach it.
                        if cache_entry.live_handles:
                            continue
                        entry_pool_bytes, cache_entry_bytes_freed = self._integrated_eviction_bytes(cache_entry)
                        if all_or_nothing:
                            if pool_ceiling_is_sound is None:
                                eligible_keys = [
                                    entry.key
                                    for entry in self._cached_models.values()
                                    if not entry.is_locked and not entry.in_first_use_window and not entry.live_handles
                                ]
                                pool_ceiling_is_sound = all(
                                    self._has_sound_host_eviction_ceiling(self._cached_models[eligible_key])
                                    for eligible_key in eligible_keys
                                )
                                remaining_pool_bytes, remaining_device_bytes = self._integrated_eviction_ceiling(
                                    self._cached_models[eligible_key] for eligible_key in eligible_keys
                                )
                            required_device_room = vram_bytes_required - remaining_device_bytes
                            # An entry without a sound host-size estimate makes the host ceiling unreliable, but the
                            # device ceiling remains useful: if every eligible device byte still cannot satisfy the
                            # request, keep the cache intact.
                            missing = required_device_room - device_room
                            if pool_ceiling_is_sound:
                                assert remaining_pool_bytes is not None
                                missing = max(vram_bytes_shortfall - remaining_pool_bytes, missing)
                            # A device entry can be the last live block in a native segment. Only its
                            # inactive splits are missing from the measured physical budget. A segment
                            # release cannot grow the cap. The caller measures again after the drop.
                            if missing > 0 and (
                                remaining_device_bytes <= 0
                                or empty_cache_per_offload
                                or (capped and required_device_room > self._get_vram_cap_room(working_mem_bytes))
                                or missing > self._inactive_cuda_split_bytes()
                            ):
                                return True
                            if cache_entry_bytes_freed == 0 and device_room < vram_bytes_required:
                                # Only device-resident drops can cover this side of the request. If
                                # those leave host/commit short, these CPU weights can still cover it.
                                if stage == _DROP_IDLE:
                                    deferred_cpu.append(key)
                                continue
                            # A mapped weight may return fewer pages than its size. Recheck the next
                            # measured shortfall against only the entries we can still drop.
                            if pool_ceiling_is_sound:
                                assert remaining_pool_bytes is not None
                                remaining_pool_bytes -= entry_pool_bytes
                            remaining_device_bytes -= cache_entry_bytes_freed
                        if cache_entry_bytes_freed == 0 and device_room <= host_room:
                            # Only the cap or CUDA pool is short; a CPU-only entry cannot increase either.
                            continue
                        epoch = TorchDevice.release_epoch()
                        self._delete_cache_entry(cache_entry)
                        del cache_entry
                        models_cleared += 1
                        integrated_bytes_freed += entry_pool_bytes
                        account_release(epoch, cache_entry_bytes_freed)
                        vram_bytes_freed += cache_entry_bytes_freed
                    return False

                # Stage order: unload the shadowed shortfall, then the device bytes the shadows still
                # hold, then drop whole idle entries, then revisit the deferred CPU candidates once.
                room_met = unload_shadowed(_UNLOAD_SHORTFALL)
                if not room_met:
                    room_met = unload_shadowed(_UNLOAD_REST)
                if not room_met:
                    room_met = drop_entries(keys, _DROP_IDLE)
                if not room_met:
                    drop_entries(deferred_cpu, _REVISIT_CPU)

            offload_integrated_entries()
        else:
            for cache_entry in sorted(self._cached_models.values(), key=lambda x: x.cached_model.total_bytes()):
                # We do not fully trust the count of bytes freed, so this measures again each time.
                vram_bytes_shortfall = shortfall()
                if vram_bytes_shortfall <= 0:
                    break
                if cache_entry.is_locked:
                    # TODO(ryand): In the future, we may want to partially unload locked models, but this requires
                    # careful handling of model patches (e.g. LoRA).
                    continue
                vram_bytes_to_free = vram_bytes_shortfall
                follow_ups = 0
                while True:
                    # Before the move: a release that runs from here on may have returned these bytes.
                    epoch = TorchDevice.release_epoch()
                    cache_entry_bytes_freed = self._move_model_to_ram(cache_entry, vram_bytes_to_free)
                    if cache_entry_bytes_freed > 0:
                        self._logger.debug(
                            f"Unloaded {cache_entry.key} from VRAM to free {(cache_entry_bytes_freed / MB):.0f} MB."
                        )
                        if empty_cache_per_offload:
                            outcome = TorchDevice.empty_cache()
                            if outcome is EmptyCacheOutcome.RAN:
                                released()
                            elif capped:
                                pass
                            elif outcome is EmptyCacheOutcome.DEFERRED:
                                ledger.defer(cache_entry_bytes_freed, epoch)
                            else:
                                vram_bytes_refused += cache_entry_bytes_freed
                    vram_bytes_freed += cache_entry_bytes_freed
                    # A partial unload frees believed sizes, and the driver gets back less (granularity, pages unmapped
                    # late). Re-measure and keep taking from this entry until the shortfall is met or it has nothing
                    # left on the device; otherwise the last, largest entry would end the loop with the shortfall
                    # unmet. A step that freed nothing ends it, so it cannot spin. Each follow-up asks for double the
                    # multiple of the remaining shortfall the previous one did, and at least `_MIN_FOLLOW_UP_OFFLOAD`,
                    # so a model that returns little costs a logarithmic number of steps (each walks the state dict and
                    # in the modes above, synchronizes and trims) instead of one per small remainder.
                    if cache_entry_bytes_freed <= 0 or not remeasure_entry:
                        break
                    vram_bytes_shortfall = shortfall()
                    if vram_bytes_shortfall <= 0 or cache_entry.cached_model.cur_vram_bytes() <= 0:
                        break
                    follow_ups += 1
                    vram_bytes_to_free = max(vram_bytes_shortfall * 2**follow_ups, _MIN_FOLLOW_UP_OFFLOAD)
                if vram_bytes_shortfall <= 0:
                    break
        # When every unlocked model is out and the credit still falls short, the weights the deferred trims hold back
        # are room the load can use all the same.
        trim_deferred_offload()

        if models_cleared > 0:
            self._notify_models_cleared(
                models_cleared=models_cleared,
                bytes_requested=vram_bytes_required,
                bytes_freed=integrated_bytes_freed,
                cumulative_stats=True,
            )
            gc.collect()

        # Only pay for empty_cache() when something was actually offloaded. Paced VRAM moves run
        # this method once per pass, and on most passes there is nothing left to offload —
        # an unconditional empty_cache() would return the allocator's blocks to the driver
        # (and synchronize the device on ROCm) dozens of times per stream for no benefit.
        if vram_bytes_freed > 0 and not empty_cache_per_offload:
            TorchDevice.empty_cache()
        return vram_bytes_freed

    def _integrated_eviction_bytes(self, entry: CacheRecord) -> tuple[int, int]:
        """Upper bounds on shared-pool and device bytes released by dropping the whole entry."""
        cached = entry.cached_model
        device_bytes = cached.cur_vram_bytes()
        if isinstance(cached, CachedModelOnlyFullLoad) and cached.get_cpu_state_dict() is not None:
            shadow_bytes = cached.cpu_state_dict_bytes()
            pool_bytes = shadow_bytes + max(device_bytes, cached.total_bytes() - shadow_bytes)
        else:
            pool_bytes = cached.total_bytes() + (device_bytes if cached.get_cpu_state_dict() is not None else 0)
        if isinstance(cached, CachedModelWithPartialLoad):
            buffer_pool, buffer_device = cached.non_persistent_eviction_bytes(self._execution_device)
            pool_bytes += buffer_pool
            device_bytes += buffer_device
        return pool_bytes, device_bytes

    def _integrated_eviction_ceiling(self, entries: Iterable[CacheRecord]) -> tuple[int, int]:
        """Maximum pool and device bytes the caller's eligible whole-entry drops could return."""
        pool_bytes = device_bytes = 0
        for entry in entries:
            pool, device = self._integrated_eviction_bytes(entry)
            pool_bytes += pool
            device_bytes += device
        return pool_bytes, device_bytes

    def _force_trim(self, ledger: "OffloadLedger") -> bool:
        """Trim the allocator's pool past a busy device for a request whose own trim it deferred (`OffloadLedger`);
        returns whether the trim ran.

        Only from a thread that runs a session on this cache's device (`TorchDevice.runs_session_on`): the trim then
        stalls peers only. From any other thread (an API request, background work outside the session queue) the busy
        device can be this one, with a session the caller does not own, or the trim would stall a session for
        background work, so nothing runs and the load streams at what the driver reports. A backend failure is logged,
        not raised, unless the ledger says otherwise (the reserve release): an offload must complete, and the load
        after it measures the device for itself.
        """
        if not TorchDevice.runs_session_on(self._execution_device):
            return False
        try:
            TorchDevice.empty_cache(force=True)
        except RuntimeError as e:
            if ledger.raise_on_failure:
                raise
            reason = str(e)
            self._logger.warning(
                "Could not return the offloaded weights to the driver: "
                f"{reason.splitlines()[0] if reason else type(e).__name__}. The model loads into the VRAM the driver "
                "reports free and streams the rest from RAM."
            )
            return False
        self._logger.debug("Trimmed the allocator pool past a busy peer device for the offloaded weights.")
        return True

    def _log_cache_state(self, title: str = "Model cache state:", include_entry_details: bool = True):
        if self._logger.getEffectiveLevel() > logging.DEBUG:
            # Short circuit if the logger is not set to debug. Some of the data lookups could take a non-negligible
            # amount of time.
            return

        log = f"{title}\n"

        log_format = "  {:<30} Limit: {:>7.1f} MB, Used: {:>7.1f} MB ({:>5.1%}), Available: {:>7.1f} MB ({:>5.1%})\n"

        ram_in_use_bytes = self._get_ram_in_use()
        ram_available_bytes = self._get_ram_available()
        ram_size_bytes = ram_in_use_bytes + ram_available_bytes
        ram_in_use_bytes_percent = ram_in_use_bytes / ram_size_bytes if ram_size_bytes > 0 else 0
        ram_available_bytes_percent = ram_available_bytes / ram_size_bytes if ram_size_bytes > 0 else 0
        log += log_format.format(
            f"Storage Device ({self._storage_device.type})",
            ram_size_bytes / MB,
            ram_in_use_bytes / MB,
            ram_in_use_bytes_percent,
            ram_available_bytes / MB,
            ram_available_bytes_percent,
        )

        if self._execution_device.type != "cpu":
            # Diagnostic only: a broken device context must not fail the eviction that logs its state.
            try:
                vram_in_use_bytes = self._get_vram_in_use()
                vram_available_bytes = self._get_vram_available(None)
            except RuntimeError as e:
                log += f"  Compute Device ({self._execution_device.type}): unavailable ({e})\n"
            else:
                vram_size_bytes = vram_in_use_bytes + vram_available_bytes
                vram_in_use_bytes_percent = vram_in_use_bytes / vram_size_bytes if vram_size_bytes > 0 else 0
                vram_available_bytes_percent = vram_available_bytes / vram_size_bytes if vram_size_bytes > 0 else 0
                log += log_format.format(
                    f"Compute Device ({self._execution_device.type})",
                    vram_size_bytes / MB,
                    vram_in_use_bytes / MB,
                    vram_in_use_bytes_percent,
                    vram_available_bytes / MB,
                    vram_available_bytes_percent,
                )

        # Dispatch on this cache's execution device, not on availability order: a box with both
        # an NVIDIA card and an Arc would otherwise take the CUDA branch while running on XPU and
        # report a constant 0.0 MB. Query the execution device for correct per-device numbers in
        # multi-GPU mode -- see _get_vram_in_use.
        if self._execution_device.type == "cuda" and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(self._execution_device)
            log += "  {:<30} {:.1f} MB\n".format("CUDA Memory Allocated:", allocated / MB)
        elif self._execution_device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            allocated = torch.xpu.memory_allocated(self._execution_device)
            log += "  {:<30} {:.1f} MB\n".format("XPU Memory Allocated:", allocated / MB)
        log += "  {:<30} {}\n".format("Total models:", len(self._cached_models))

        if include_entry_details and len(self._cached_models) > 0:
            log += "  Models:\n"
            log_format = (
                "    {:<80} total={:>7.1f} MB, vram={:>7.1f} MB ({:>5.1%}), ram={:>7.1f} MB ({:>5.1%}), locked={}\n"
            )
            for cache_record in self._cached_models.values():
                total_bytes = cache_record.cached_model.total_bytes()
                cur_vram_bytes = cache_record.cached_model.cur_vram_bytes()
                cur_vram_bytes_percent = cur_vram_bytes / total_bytes if total_bytes > 0 else 0
                cur_ram_bytes = total_bytes - cur_vram_bytes
                cur_ram_bytes_percent = cur_ram_bytes / total_bytes if total_bytes > 0 else 0

                log += log_format.format(
                    f"{cache_record.key} ({cache_record.cached_model.model.__class__.__name__}):",
                    total_bytes / MB,
                    cur_vram_bytes / MB,
                    cur_vram_bytes_percent,
                    cur_ram_bytes / MB,
                    cur_ram_bytes_percent,
                    cache_record.is_locked,
                )

        self._logger.debug(log)

    @staticmethod
    def _is_evictable_by_make_room(cache_entry: CacheRecord) -> bool:
        """Whether `make_room`'s sweep may drop this entry (guards explained at its use in the
        eviction loop). Shared with the up-front host-admission ceiling so its estimate of what
        eviction could free matches what eviction may free."""
        return (
            not cache_entry.is_locked
            and not cache_entry.live_handles
            and cache_entry.first_use_holds == 0
            and not cache_entry.admission_in_flight
        )

    @staticmethod
    def _has_sound_host_eviction_ceiling(cache_entry: CacheRecord) -> bool:
        """Whether the cached model's byte count is a usable upper bound for host reclamation."""
        cached_model = cache_entry.cached_model
        return cached_model.total_bytes() > 0 and isinstance(cached_model.model, torch.nn.Module)

    def host_admission_applies(self) -> bool:
        """Whether this cache's host-RAM admission can act: the gate `_make_room_internal` applies, exposed so
        callers can skip host-only estimation it would discard."""
        return device_is_integrated_cuda(self._execution_device)

    @synchronized
    def make_room(
        self, bytes_needed: int, *, host_bytes_needed: int | None = None, force: bool = False
    ) -> CacheClearResult:
        """Make enough room in the cache to accommodate a new model of indicated size.

        Note: This function deletes all of the cache's internal references to a model in order to free it. If there are
        external references to the model, there's nothing that the cache can do about it, and those models will not be
        garbage-collected.

        `force=True` asks for eviction, not admission: it skips the integrated-CUDA host-admission
        checks so a caller that means "empty the cache" (the Clear Model Cache route's 1000GB ask)
        is not refused up front without dropping anything.
        """
        # This is the cold-load admission path. Only integrated CUDA shares its execution pool with host RAM.
        return self._make_room_internal(bytes_needed, check_host_memory=not force, host_bytes_needed=host_bytes_needed)

    def _make_room_internal(
        self, bytes_needed: int, *, check_host_memory: bool = False, host_bytes_needed: int | None = None
    ) -> CacheClearResult:
        """Internal implementation of make_room(). Assumes the lock is already held."""
        # Dedicated devices and CPU/MPS use the cache cap; only integrated CUDA shares host RAM with execution.
        check_host_memory = check_host_memory and self.host_admission_applies()
        self._logger.debug(f"Making room for {bytes_needed / MB:.2f}MB of RAM.")
        self._log_cache_state(title="Before dropping models:")

        ram_bytes_available = self._get_ram_available()
        ram_bytes_to_free = max(0, bytes_needed - ram_bytes_available)
        host_bytes_needed = bytes_needed if host_bytes_needed is None else host_bytes_needed

        deferred_device_bytes = 0
        deferred_epoch = 0

        def has_host_headroom(pending: int = 0) -> bool:
            if not check_host_memory:
                return True
            # Use a fresh sample after eviction. Cache bytes may already be represented by reclaimable
            # file pages, or may still be held by a deferred/refused CUDA allocator release.
            available = weight_streaming.PINNED_STORAGES.host_memory_available(_host_memory_available)
            return host_bytes_needed <= available + pending

        def has_room() -> bool:
            # A cache cap is an eviction target, not a hard per-model load limit. If one model is
            # larger than the cap, require the cap's worth of cache capacity and let host-memory
            # admission decide whether construction is safe.
            cache_capacity = self._ram_budget.max_bytes if self._ram_budget is not None else self._ram_cache_size_bytes
            required_cache_bytes = min(bytes_needed, cache_capacity)
            if required_cache_bytes > self._get_ram_available():
                return False
            # A pending local release can stop peer eviction for the same bytes. Admission below
            # always requires measured headroom, even when the release has yet to run.
            if deferred_device_bytes and TorchDevice.release_epoch() == deferred_epoch:
                return has_host_headroom(pending=deferred_device_bytes)
            return has_host_headroom()

        # Up-front host-admission ceiling: on integrated CUDA, eviction only helps admission through
        # the same host sample, so when headroom plus everything this sweep could evict (plus the
        # allocator blocks the no-eviction path below would return to the driver) cannot cover the
        # host request, no eviction sequence can satisfy it. Refusing after evicting anyway would
        # force every later load to reload the idle cache (the retry pattern the Ideogram 4 loader's
        # comments call out to avoid), so return the refusal with the cache intact. Skip this proof
        # when an eligible record has no sound byte estimate: valid cached objects such as tokenizers
        # can retain host memory without a tensor-size estimate, and dropping one may make the next
        # host sample fit. Two other skips keep existing satisfaction paths: with budget peers, their
        # eviction releases host RAM this ceiling cannot sample; the shared-cache cap path is
        # deliberately untouched.
        trim_attempted = False
        if check_host_memory and (self._ram_budget is None or not self._ram_budget.peer_caches(exclude=self)):
            host_available = weight_streaming.PINNED_STORAGES.host_memory_available(_host_memory_available)
            shortfall = host_bytes_needed - host_available
            evictable_bytes = device_bytes = 0
            ceiling_is_sound = True
            if shortfall > 0:
                eligible_keys = [
                    key for key in self._cache_stack if self._is_evictable_by_make_room(self._cached_models[key])
                ]
                ceiling_is_sound = all(
                    self._has_sound_host_eviction_ceiling(self._cached_models[key]) for key in eligible_keys
                )
                if ceiling_is_sound:
                    evictable_bytes, device_bytes = self._integrated_eviction_ceiling(
                        self._cached_models[key] for key in eligible_keys
                    )
            reclaimable = 0
            if ceiling_is_sound and 0 < evictable_bytes < shortfall:
                must_measure = expandable_segments_enabled() or self._uses_cuda_async_pool()
                try:
                    reserved = torch.cuda.memory_reserved(self._execution_device)
                    unused = reserved - torch.cuda.memory_allocated(self._execution_device)
                    if not must_measure and not device_bytes:
                        # CPU-only drops cannot empty a partially occupied native segment.
                        unused -= self._inactive_cuda_split_bytes()
                except RuntimeError:
                    # Without a reliable upper bound a release could cover the remaining shortfall.
                    unused = shortfall
                if must_measure:
                    # Fragmented blocks may stay mapped. Probe once if a trim could change the
                    # decision, without offloading weights for a separate working-memory reserve.
                    if unused + evictable_bytes >= shortfall:
                        trim_attempted = True
                        TorchDevice.empty_cache()
                        host_available = weight_streaming.PINNED_STORAGES.host_memory_available(_host_memory_available)
                else:
                    reclaimable = max(0, unused)
            if (
                ceiling_is_sound
                and evictable_bytes > 0
                and host_available + evictable_bytes + reclaimable < host_bytes_needed
            ):
                self._logger.debug(
                    f"Refusing {host_bytes_needed / MB:.2f}MB of host admission without evicting: "
                    f"{host_available / MB:.2f}MB of headroom plus {evictable_bytes / MB:.2f}MB evictable "
                    "could not cover it even with an empty cache."
                )
                return CacheClearResult(
                    models_cleared=0,
                    bytes_freed=0,
                    vram_release_refused=False,
                    ram_headroom_satisfied=False,
                )

        ram_bytes_freed = 0
        pos = 0
        models_cleared = 0
        while pos < len(self._cache_stack):
            # Stop once there is enough room. With a shared RamBudget, re-check the global,
            # deduplicated availability each iteration: evicting a model that other devices still
            # hold frees no RAM (its shared weights stay live until the last reference is released),
            # so a fixed "bytes freed" tally would be wrong. Without a budget, the local tally is
            # exact, so the original cheaper check is kept.
            if check_host_memory:
                if has_room():
                    break
            elif self._ram_budget is not None:
                if bytes_needed <= self._get_ram_available():
                    break
            elif ram_bytes_freed >= ram_bytes_to_free:
                break

            model_key = self._cache_stack[pos]
            cache_entry = self._cached_models[model_key]

            # A first-use hold or live admission claim shields here: a wrapper obtained warm can
            # sit un-entered, or a loader can be between put() and get(), while another model's
            # cold load makes room. Evicting either record would detach it from the holder about
            # to lock it (see CacheRecord.first_use_holds and admission_in_flight). The put()-set
            # grace deliberately does NOT shield from this path (matching its long-standing
            # semantics): its releaser is the loader's own forward progress, not a finalizer, so
            # an orphaned grace must stay reachable by the synchronous eviction paths.
            if self._is_evictable_by_make_room(cache_entry):
                self._logger.debug(
                    f"Dropping {model_key} from RAM cache to free {(cache_entry.cached_model.total_bytes() / MB):.2f}MB."
                )
                device_bytes_freed = self._integrated_eviction_bytes(cache_entry)[1] if check_host_memory else 0
                ram_bytes_freed += self._delete_cache_entry(cache_entry)
                del cache_entry
                models_cleared += 1
                if check_host_memory and device_bytes_freed > 0:
                    # This loop re-samples the shared host pool after every drop, but a dropped
                    # entry's device pages sit in torch's caching allocator — their host pages still
                    # mapped — until a release runs, so without one the sample never rises and every
                    # idle entry goes for a shortfall one drop could cover. Same visibility need as
                    # the per-offload `empty_cache()` in `_offload_unlocked_models`. A busy generation
                    # peer defers the release: the sample cannot rise until it runs from a quiet
                    # moment, so stop dropping and keep the remaining idle entries rather than
                    # clearing them for bytes the deferred release will return.
                    deferred_epoch = TorchDevice.release_epoch()
                    if TorchDevice.empty_cache() is EmptyCacheOutcome.DEFERRED:
                        deferred_device_bytes = device_bytes_freed
                        break
            else:
                pos += 1

        needs_peer_eviction = not has_room() if check_host_memory else bytes_needed > self._get_ram_available()
        if self._ram_budget is not None and needs_peer_eviction:
            # The local sweep stopped, but admission is still short on either shared-cache or
            # live host headroom. The remaining usage may be held by another device cache -
            # e.g. a shared model whose weights stay live because another (possibly idle) cache retains them.
            # Ask each peer to drop its unlocked entries. Whatever still cannot be freed is held by locked
            # (in-use) entries, which release later or cause cold-load admission to refuse safely.
            for peer in self._ram_budget.peer_caches(exclude=self):
                if has_room():
                    break
                peer_cleared = peer.evict_unlocked_for_peer(
                    is_satisfied=has_room,
                )
                models_cleared += peer_cleared or 0
            # A peer whose lock was contended (peer_cleared is None) could not be evicted here. In
            # host-headroom mode the caller reports admission failure before construction; in the
            # shared-cap-only path, put() re-checks the budget after counting the new model and records
            # a reconcile request on every peer (see request_budget_reconcile).

        # A cold load can fail host admission even when no cache entry was evicted: on shared-memory
        # CUDA systems, inactive allocator blocks still occupy host pages until returned to the driver.
        # Release eligible blocks once, then resample below; never loop on a permanently insufficient host.
        if check_host_memory and models_cleared == 0 and not trim_attempted and not has_host_headroom():
            self._release_allocator_blocks_for_reserve(None, force=True)

        if models_cleared > 0:
            # There would likely be some 'garbage' to be collected regardless of whether a model was cleared or not, but
            # there is a significant time cost to calling `gc.collect()`, so we want to use it sparingly. (The time cost
            # is high even if no garbage gets collected.)
            #
            # Calling gc.collect(...) when a model is cleared seems like a good middle-ground:
            # - If models had to be cleared, it's a signal that we are close to our memory limit.
            # - If models were cleared, there's a good chance that there's a significant amount of garbage to be
            #   collected.
            #
            # Keep in mind that gc is only responsible for handling reference cycles. Most objects should be cleaned up
            # immediately when their reference count hits 0.
            self._notify_models_cleared(
                models_cleared=models_cleared,
                bytes_requested=bytes_needed,
                bytes_freed=ram_bytes_freed,
            )
            gc.collect()

        self._sync_current_stats()

        # Only pay for empty_cache() when this make_room actually dropped something. It is a
        # GLOBAL operation: it takes every device's caching-allocator mutex and hipFree/cudaFrees
        # their cached blocks, and freeing on a device with a long kernel in flight blocks until
        # that kernel completes — with the mutex held, so even a peer worker's ordinary tensor
        # deallocations stall until the step boundary (observed via py-spy on a dual-GPU ROCm
        # box: a no-op make_room during one worker's model load froze the other worker's denoise
        # step for its full duration). make_room runs on every put(), and most of those evict
        # nothing, so the unconditional call turned every submodel load into a cross-GPU stall.
        vram_release_refused = models_cleared > 0 and TorchDevice.empty_cache() is EmptyCacheOutcome.REFUSED
        self._logger.debug(f"Dropped {models_cleared} models to free {ram_bytes_freed / MB:.2f}MB of RAM.")
        self._log_cache_state(title="After dropping models:")
        return CacheClearResult(
            models_cleared=models_cleared,
            bytes_freed=ram_bytes_freed,
            vram_release_refused=vram_release_refused,
            ram_headroom_satisfied=has_host_headroom(),
        )

    def evict_unlocked_for_peer(
        self,
        is_satisfied: Callable[[], bool],
    ) -> Optional[int]:
        """Evict this cache's unlocked entries on behalf of another device's cache (best effort).

        Called by a peer whose own eviction stack is exhausted while admission still lacks shared-cache
        or host headroom - typically because this cache holds the last reference to shared weights the
        peer already dropped. `is_satisfied` is re-checked after every eviction so no more entries are
        dropped than the peer actually needs.

        The peer calls this while holding its own cache lock, so this cache's lock is taken
        NON-blocking: if it is contended, this device is actively working and the peer simply skips
        it - blocking here could deadlock two caches making room for each other simultaneously.

        Returns the number of entries evicted, or None if the lock was contended and nothing could
        be attempted. If admission remains unsatisfied, the caller either refuses before construction
        or records a deferred shared-budget reconcile after counting the new model.

        """
        if not self._lock.acquire(blocking=False):
            return None
        try:
            models_cleared = 0
            bytes_freed = 0
            pos = 0
            while pos < len(self._cache_stack) and not is_satisfied():
                cache_entry = self._cached_models[self._cache_stack[pos]]
                if cache_entry.is_locked or cache_entry.live_handles or cache_entry.in_first_use_window:
                    pos += 1
                    continue
                self._logger.debug(
                    f"Dropping {cache_entry.key} from RAM cache on behalf of a peer device cache "
                    f"({(cache_entry.cached_model.total_bytes() / MB):.2f}MB)."
                )
                bytes_freed += self._delete_cache_entry(cache_entry)
                del cache_entry
                models_cleared += 1
            # Cumulative: a peer request can follow this cache's own make_room within one session.
            self._notify_models_cleared(
                models_cleared=models_cleared,
                bytes_requested=0,
                bytes_freed=bytes_freed,
                cumulative_stats=True,
            )
            return models_cleared
        finally:
            self._lock.release()
            # This manual release must honor a pending budget reconcile just like the
            # synchronized-decorator hook - a requester whose inline attempt found the lock
            # held by this method depends on it (see request_budget_reconcile). Non-blocking:
            # the peer calling this method holds its own cache lock, and blocking on this
            # cache's lock while holding another cache's lock is the one shape that could
            # deadlock; on contention the new holder's release hook processes the flag.
            if not self._lock._is_owned():
                self._reconcile_budget_if_pending(blocking=False)

    def request_budget_reconcile(self) -> None:
        """Ask this cache to shed unlocked entries until the shared budget is satisfied.

        Called by a peer that admitted a model while the global RamBudget was exceeded and could
        not free enough by evicting from this cache directly (evict_unlocked_for_peer found the
        lock contended, or everything evictable was already gone). Setting the pending flag alone
        is not enough: this cache's busy operation may have released its lock - running its
        reconcile hook while the flag was still unset - just before the flag was set here, and if
        the cache then stays idle no future lock release would ever honor the request (lost
        wakeup). The inline attempt below closes that window: either the lock is free now and the
        reconcile runs immediately, or it is still held and the eventual release hook - which runs
        strictly after the flag set below - performs it.
        """
        self._budget_reconcile_pending.set()
        # Non-blocking: the caller holds its own cache lock, and blocking here could deadlock two
        # caches requesting reconciles from each other.
        self._reconcile_budget_if_pending(blocking=False)

    def _reconcile_budget_if_pending(self, blocking: bool = True) -> None:
        """Evict this cache's unlocked entries while a requested reconcile is pending and the
        shared budget is exceeded.

        Called (blocking) from the synchronized-decorator hook after each lock release,
        (non-blocking) inline from request_budget_reconcile and from the manual lock release in
        evict_unlocked_for_peer, and (blocking, on a dedicated background thread) from
        cached_model_keys' release, which must not stall. The pending flag stays set until the
        budget is actually satisfied. Unlock runs the synchronized hook; the last live handle's
        finalizer queues another reconcile when the handle was keeping the record attached.
        """
        if self._ram_budget is None or not self._budget_reconcile_pending.is_set():
            return
        while True:
            if self._ram_budget.available() >= 0:
                # Budget satisfied: retire the request. Clearing races a concurrent admission -
                # a peer counts its new model (driving the budget negative) BEFORE setting the
                # flag, so if the budget is negative again after the clear, the clear may have
                # wiped a request whose own inline attempt already saw the flag unset and
                # returned. Restore the flag and keep reconciling in that case.
                self._budget_reconcile_pending.clear()
                if self._ram_budget.available() >= 0:
                    return
                self._budget_reconcile_pending.set()
            models_cleared = 0
            bytes_freed = 0
            # Acquire immediately before the try: a BaseException delivered between the two leaks
            # the RLock, and a cache lock owned by a thread that is unwinding blocks every other
            # thread for the life of the process. This narrows that window to the interpreter's
            # own check between acquire() returning and SETUP_FINALLY rather than closing it -
            # inherent to acquiring a lock without `with`, which the blocking flag rules out here.
            if not self._lock.acquire(blocking=blocking):
                # Contended (non-blocking caller only): the holder releases through a reconcile
                # hook, which re-runs this reconcile with the flag still set.
                return
            try:
                pos = 0
                while pos < len(self._cache_stack) and self._ram_budget.available() < 0:
                    cache_entry = self._cached_models[self._cache_stack[pos]]
                    if cache_entry.is_locked or cache_entry.live_handles or cache_entry.in_first_use_window:
                        pos += 1
                        continue
                    self._logger.debug(
                        f"Dropping {cache_entry.key} from RAM cache to reconcile the shared RAM budget "
                        f"({(cache_entry.cached_model.total_bytes() / MB):.2f}MB)."
                    )
                    bytes_freed += self._delete_cache_entry(cache_entry)
                    # Keep only the key past the drop: the loop local would otherwise hold the last
                    # dropped wrapper through the reconcile's gc.collect()/empty_cache(), keeping its
                    # pages mapped past the trim sample (the same loop-local lifetime the eviction
                    # sweeps release with a del).
                    del cache_entry
                    models_cleared += 1
            finally:
                self._lock.release()
            if models_cleared > 0:
                # Cumulative: several reconciles can land within one session's stats window.
                self._notify_models_cleared(
                    models_cleared=models_cleared,
                    bytes_requested=0,
                    bytes_freed=bytes_freed,
                    cumulative_stats=True,
                )
                gc.collect()
                TorchDevice.empty_cache()
            if self._ram_budget.available() < 0:
                # Leave the request pending until a lock, handle, or admission hold is released.
                return
            # Satisfied: loop back to retire the flag via the guarded clear above.

    def _delete_cache_entry(self, cache_entry: CacheRecord) -> int:
        """Delete cache_entry from the cache if it is the record currently held under its key.
        No exception is thrown if it is absent (or the key is now held by a different record).

        Returns the model bytes released, or zero when the entry is absent, detached for a live handle, or otherwise a no-op.
        """
        # Identity, not key membership: a record can be deleted while still locked (the VRAM-move
        # error paths) and the key re-admitted before the record's last unlock() runs the
        # stale-eviction path. A key-only check would pop the NEW record from the cache - detaching
        # it from all accounting - and, the old record's shared release having already happened,
        # read uses_shared_weights as False and debit the non-shared budget for bytes that were
        # admitted as shared. The identity guard makes a delete of a detached record a full no-op,
        # which also keeps the release exactly-once for double-deletes (release_shared_weights is
        # itself idempotent, but the budget debit is not).
        if self._cached_models.get(cache_entry.key) is not cache_entry:
            return 0
        if cache_entry.live_handles:
            cache_entry.detached = True
            self._detached_handle_records.append(cache_entry)
            # The finalizer's WeakSet callback can run between the first check and publication of
            # the detached record. Recheck after the strong owner is visible; if the last handle
            # is already gone, finish ordinary deletion instead of leaving a detached record with
            # no release work.
            if not cache_entry.live_handles:
                cache_entry.detached = False
                self._detached_handle_records.remove(cache_entry)
            else:
                if self._shutdown_event.is_set():
                    # A post-shutdown eviction can create a detached record after shutdown's sweep;
                    # make the finalizer-only worker available before the handle can disappear.
                    self._ensure_shutdown_deferred_worker()
                self._cache_stack = [key for key in self._cache_stack if key != cache_entry.key]
                del self._cached_models[cache_entry.key]
                return 0
        # Armed or not: the weights may die during a later calibration window.
        probe.dropped(self, cache_entry)
        self._cache_stack = [key for key in self._cache_stack if key != cache_entry.key]
        del self._cached_models[cache_entry.key]
        # Drop this device's reference to the shared canonical CPU weights so they can be freed once
        # the last device releases them.
        uses_shared = cache_entry.cached_model.uses_shared_weights
        total_bytes = cache_entry.cached_model.total_bytes()
        cache_entry.cached_model.release_shared_weights()
        # Drop the matching non-shared contribution from the global budget (shared weights are
        # released via the store above). Captured before release_shared_weights() flips the flag.
        if self._ram_budget is not None and not uses_shared:
            self._ram_budget.remove_non_shared(total_bytes, cache=self)
        # Last, after the bookkeeping above: it waits for the device. It does not raise, but a hang or
        # an interrupt there must not leave the record half removed.
        if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            had_pins = cache_entry.cached_model.release_pinned_weights()
            if had_pins and not self._pinned_eviction_logged and not self._shutdown_event.is_set():
                # Its next load page-locks the weights again, which can cost more than streaming saves when it
                # happens between the images of one generation (measured on Linux with an 8 GB RAM cache).
                self._pinned_eviction_logged = True
                self._logger.info(
                    f"async_weight_streaming: {cache_entry.key} left the RAM cache with page-locked weights; loading "
                    "it again locks them again. If that happens between images, raise max_cache_ram_gb so the models "
                    "of one generation fit."
                )
        return total_bytes

    def _register_loaded_model_handle(self, cache_entry: CacheRecord, handle: Any) -> bool:
        if not device_is_integrated_cuda(self._execution_device):
            return False
        cache_entry.live_handles.add(handle)
        return True

    def _release_loaded_model_handle(self, cache_entry: CacheRecord) -> None:
        """Queue release of an integrated-device handle from its finalizer.

        ``weakref.finalize`` can run while the collecting thread owns the shared-weight store or
        budget lock. The callback must therefore only enqueue; the worker performs the lock-taking
        release. The queue item weakly references the record so attached entries can still be
        evicted while the worker is delayed; detached entries are strongly owned by the cache until
        this work completes.
        """
        if cache_entry.detached:
            self._dispatch_deferred(_DetachedHandleRelease(self, weakref.ref(cache_entry)))
        elif self._budget_reconcile_pending.is_set() and not cache_entry.live_handles:
            # A previously used handle can be the last thing that kept a peer's reconcile
            # from meeting the shared budget. There may be no further activity on this cache,
            # and the normal worker may have died. One cleanup item covers every released handle.
            self._ensure_shutdown_deferred_worker(blocking=False)
            if not self._handle_reconcile_queued:
                self._handle_reconcile_queued = True
                self._shutdown_deferred_work_queue.put(_DEFERRED_RECONCILE)

    @synchronized
    def _release_detached_model_handle(self, cache_entry: CacheRecord) -> None:
        """Release detached accounting once the last integrated-device handle has gone away."""
        if not cache_entry.detached or any(cache_entry.live_handles):
            return
        cache_entry.detached = False
        self._detached_handle_records = [entry for entry in self._detached_handle_records if entry is not cache_entry]
        probe.dropped(self, cache_entry)
        uses_shared = cache_entry.cached_model.uses_shared_weights
        total_bytes = cache_entry.cached_model.total_bytes()
        if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            cache_entry.cached_model.release_pinned_weights()
        cache_entry.cached_model.release_shared_weights()
        if self._ram_budget is not None and not uses_shared:
            self._ram_budget.remove_non_shared(total_bytes, cache=self)
        # This is a handle release, not a cache eviction: refresh residency only and leave the
        # clear counter/callbacks untouched.
        self._sync_current_stats()

    def _notify_models_cleared(
        self,
        models_cleared: int,
        bytes_requested: int,
        bytes_freed: int,
        *,
        cumulative_stats: bool = False,
    ) -> None:
        """Update clear statistics and notify observers after one or more records were evicted.

        Residency stats are re-synced here because every eviction path funnels through this
        method: without it a cache that evicted outside a session (peer eviction, drop_model)
        would report a stale cache_used/in_cache until its device next ran one - and the
        /models/stats aggregate takes max(cache_used) across per-device caches, so one stale
        idle cache pins the reported usage high for the whole system.
        """
        if models_cleared <= 0:
            return
        if self.stats:
            if cumulative_stats:
                self.stats.cleared = (self.stats.cleared or 0) + models_cleared
            else:
                self.stats.cleared = models_cleared
            self._sync_current_stats()
        snapshot = self._get_cache_snapshot()
        for cb in self._on_cache_models_cleared_callbacks:
            cb(
                models_cleared=models_cleared,
                bytes_requested=bytes_requested,
                bytes_freed=bytes_freed,
                cache_snapshot=snapshot,
            )

    @synchronized
    def drop_model(self, model_key: str) -> int:
        """Drop all cache entries belonging to a model so the next load rebuilds them.

        Cache keys start with `<model_key>` and may have submodel, role, and storage suffixes
        (see `get_model_cache_key`), or name a part of the model read from its file (`get_model_part_cache_key`). Locked entries and entries inside a first-use window are marked
        `is_stale` and evicted as soon as the last lock (or the window) releases - without that,
        a setting toggled during an in-flight generation would survive on the locked entry and quietly
        get reused by the next generation.

        Callers must serialize this operation against loads and admissions in every device cache,
        using MODEL_LOAD_LOCK.write_lock() if they may run concurrently. The per-cache lock alone
        cannot provide that fence.

        Returns the number of entries immediately dropped (locked entries that are only marked
        stale do not count).
        """
        prefix = f"{model_key}:"
        matching: list[CacheRecord] = [
            entry for key, entry in self._cached_models.items() if key == model_key or key.startswith(prefix)
        ]

        dropped: list[CacheRecord] = []
        bytes_freed = 0
        for entry in matching:
            # A record with a first-use hold or live admission claim is deferred exactly like a
            # locked one: a live wrapper is about to lock it, or its loader is about to retrieve
            # it, and evicting now would detach the record mid-window. The stale mark makes the
            # hold/claim release - unlock() after use, or the abandonment path - perform the
            # eviction. (An orphaned put()-grace, by contrast, stays evictable here, as it always
            # has been on the synchronous paths.)
            if entry.is_locked or entry.first_use_holds > 0 or entry.admission_in_flight:
                entry.is_stale = True
                continue
            released = self._delete_cache_entry(entry)
            bytes_freed += released
            if self._cached_models.get(entry.key) is not entry:
                dropped.append(entry)

        # Also forget this model's canonical shared CPU weights. A locked (stale-marked) entry keeps
        # its shared-store reference alive until unlock; without this, another device's rebuild of
        # the same key would acquire() that old canonical and silently adopt the pre-change weights.
        if self._shared_cpu_weights is not None:
            self._shared_cpu_weights.invalidate(model_key)

        if dropped:
            self._notify_models_cleared(
                models_cleared=len(dropped),
                bytes_requested=0,
                bytes_freed=bytes_freed,
            )
            gc.collect()
            TorchDevice.empty_cache()
        return len(dropped)

    @cuda_device_synchronized
    def make_room_in_vram(self, vram_bytes_needed: int, working_mem_bytes: Optional[int] = None) -> int:
        """Offload unlocked models from VRAM to RAM until `vram_bytes_needed` bytes are free on the execution device.

        The caller must hold `MODEL_LOAD_LOCK`'s read lock before entering the cache lock.

        This is the entry point for code that has to put a model on the GPU *outside* the cache - e.g. a
        BitsAndBytes-quantized text encoder, which is pinned to the device it was quantized on and so cannot be
        managed by the cache. Such a load competes with cached models for VRAM, but never passes through `lock()`,
        which is where the cache normally makes room for the model being locked. Without an explicit request, the
        out-of-cache load only sees whatever VRAM the resident models happened to leave free.

        The same policy as `lock()` is used (`_offload_unlocked_models`): unlocked models are offloaded to RAM until
        the availability check is satisfied, and kept in the cache so a later use re-streams weights instead of
        rebuilding from disk (on integrated CUDA, where RAM and the device are one pool, an idle model can be
        dropped instead). Locked (in-use) models are never touched. The working-memory reserve is kept free on
        top of the request, exactly as in `lock()`: `working_mem_bytes`, but never less than `device_working_mem_gb`.
        A caller that will lock a model with `working_mem_bytes` can thus ask beforehand whether the lock would fit
        it. The availability check is the device's *physical*
        free memory (`_get_physical_vram_available`), not the cache's own budget: `max_vram_cache_size_gb` caps what
        the cache may occupy, not what an out-of-cache model may.

        A CPU execution device has no VRAM to make room in, so the call is a no-op there (as `lock()` is) and
        reports 0.

        Returns the VRAM available to the caller *after* offloading, re-measured (physically free VRAM less the
        working-memory reserve, so it can be negative) rather than the believed sizes of the offloaded models: a
        locked model can leave the request unmet, and the caller has to be able to tell before it allocates.
        """
        if self._execution_device.type == "cpu":
            return 0

        self._offload_unlocked_models(
            vram_bytes_needed,
            working_mem_bytes=working_mem_bytes,
            all_or_nothing=True,
            honor_cap=False,
        )
        return self._get_physical_vram_available(working_mem_bytes)

    @cuda_device_synchronized
    def offload_model_from_vram(self, model_key: str) -> int:
        """Move a model (and its submodels) from VRAM to RAM without dropping it from the cache.

        The caller must hold `MODEL_LOAD_LOCK`'s read lock before entering the cache lock.

        Unlike `drop_model`, the cache entry is kept, so the model stays resident in RAM and the next load does
        not have to rebuild it from disk - only re-stream its weights back to VRAM. This is useful for freeing
        VRAM after a one-shot use (e.g. a text encoder that has already produced its embeddings) before a much
        larger model loads. Locked (in-use) entries are skipped.

        Returns the number of VRAM bytes freed.
        """
        if (
            self._execution_device.type == "cpu"
            or (self._execution_device.type == "xpu" and not device_has_dedicated_vram(self._execution_device))
            or (device_is_integrated_cuda(self._execution_device) and not self._keep_ram_copy_of_weights)
        ):
            return 0
        prefix = f"{model_key}:"
        return self._offload_entries_from_vram(lambda key: key == model_key or key.startswith(prefix))

    @cuda_device_synchronized
    def offload_models_from_vram_except(self, keep_model_keys: Collection[str]) -> int:
        """Move every model whose key is not in `keep_model_keys` from VRAM to RAM, keeping it cached.

        The caller must hold `MODEL_LOAD_LOCK`'s read lock before entering the cache lock.

        `keep_model_keys` are plain model keys; a kept model keeps its submodels too. As with
        `offload_model_from_vram`, the entries stay resident in RAM, so a later use re-streams weights instead of
        rebuilding from disk, and locked (in-use) entries are skipped.

        Returns the number of VRAM bytes freed.
        """
        device = self._execution_device
        integrated_cuda = device_is_integrated_cuda(device)
        if (not device_has_dedicated_vram(device) and not integrated_cuda) or (
            integrated_cuda and not self._keep_ram_copy_of_weights
        ):
            return 0
        keep = set(keep_model_keys)
        return self._offload_entries_from_vram(lambda key: key.split(":", 1)[0] not in keep, skip_host_refusals=True)

    @cuda_device_synchronized
    def offload_unlocked_models_from_vram(self, keep_cache_keys: Collection[str] = ()) -> int:
        """Best-effort move of every unlocked entry but those in `keep_cache_keys` from VRAM to RAM whole, keeping it cached.

        Host-memory admission refusal may leave an entry resident; unexpected transfer failures propagate.

        The caller must hold `MODEL_LOAD_LOCK`'s read lock before entering the cache lock.

        `keep_cache_keys` are exact cache keys: keeping a submodel (`<model key>:vae`) keeps none of its siblings, unlike
        `offload_models_from_vram_except`. Each entry leaves whole, where `lock()` moves out only its shortfall and so
        splits the last model it reaches. A working-memory calibration calls this before its measured lock
        (`LoadedModelWithoutConfig.model_on_device`), so that lock has nothing to split.

        Returns the number of VRAM bytes freed.
        """
        device = self._execution_device
        integrated_cuda = device_is_integrated_cuda(device)
        if (not device_has_dedicated_vram(device) and not integrated_cuda) or (
            integrated_cuda and not self._keep_ram_copy_of_weights
        ):
            return 0
        keep = set(keep_cache_keys)
        return self._offload_entries_from_vram(lambda key: key not in keep, skip_host_refusals=True)

    def _offload_entries_from_vram(self, select: Callable[[str], bool], *, skip_host_refusals: bool = False) -> int:
        bytes_freed = 0
        for key, entry in list(self._cached_models.items()):
            if select(key) and not entry.is_locked and entry.cached_model.cur_vram_bytes() > 0:
                try:
                    bytes_freed += self._move_model_to_ram(entry, entry.cached_model.total_bytes())
                except torch.OutOfMemoryError as exc:
                    if skip_host_refusals and isinstance(exc.__cause__, HostMemoryAdmissionError):
                        continue
                    raise
        if bytes_freed > 0:
            gc.collect()
            TorchDevice.empty_cache()
        return bytes_freed
