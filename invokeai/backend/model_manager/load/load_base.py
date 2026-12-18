"""
Base class for model loading in InvokeAI.
"""

import time
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, ExitStack, contextmanager
from logging import Logger
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Optional, Tuple
from weakref import finalize

import torch

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.memory_manager import CompanionResidencyTarget, MemoryManager
from invokeai.backend.model_manager.load.model_cache.model_cache import (
    MODEL_LOAD_LOCK,
    VRAM_MOVE_PASS_BYTES,
    FirstUseClaim,
    ModelCache,
    OffloadLedger,
    cuda_device_allocation_lock,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.taxonomy import AnyModel, SubModelType
from invokeai.backend.util.devices import device_is_integrated_cuda
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.working_memory import probe
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate


class LoadedModelWithoutConfig:
    """Context manager object that mediates transfer from RAM<->VRAM.

    This is a context manager object that has two distinct APIs:

    1. Older API (deprecated):
    Use the LoadedModel object directly as a context manager.  It will move the model into VRAM (on CUDA devices), and
    return the model in a form suitable for passing to torch.
    Example:
    ```
    loaded_model_= loader.get_model_by_key('f13dd932', SubModelType('vae'))
    with loaded_model as vae:
      image = vae.decode(latents)[0]
    ```

    2. Newer API (recommended):
    Call the LoadedModel's `model_on_device()` method in a context. It returns a tuple consisting of a copy of the
    model's state dict in CPU RAM followed by a copy of the model in VRAM. The state dict is provided to allow LoRAs and
    other model patchers to return the model to its unpatched state without expensive copy and restore operations.

    Example:
    ```
    loaded_model_= loader.get_model_by_key('f13dd932', SubModelType('vae'))
    with loaded_model.model_on_device() as (state_dict, vae):
        image = vae.decode(latents)[0]
    ```

    The state_dict should be treated as a read-only object and never modified. Also be aware that some loadable models
    do not have a state_dict, in which case this value will be None.
    """

    def __init__(self, cache_record: CacheRecord, cache: ModelCache, first_use_claim: Optional[FirstUseClaim] = None):
        self._cache_record = cache_record
        self._cache = cache
        # What the allocator's pool held unused right after the trim of this handle's last `untiled_pass_limit_bytes`
        # (None: it ran none); the handle's next lock takes it as its baseline (`_lock_paced`).
        self._pool_unused_after_trim: int | None = None
        # The record must stay shielded from the eviction sweeps until this wrapper's first lock:
        # without that, a sweep racing the window — a peer's budget reconcile, another model's
        # make-room, or the cache's shutdown() — evicts the record out from under the wrapper,
        # detaching it from the cache's RAM accounting and (for shared weights) from store
        # ownership while its tensors live on, so a peer's reload of the key mints a duplicate
        # canonical copy the budget counts once.
        #
        # `first_use_claim` is that shield, and callers should always supply one: it was armed by
        # ModelCache.get_with_first_use_claim() under the same lock acquisition as the lookup, so
        # the window is covered from its very first instruction. Adopting it is just holding the
        # reference — its hold is released on the first lock (_end_first_use_window) or, if this
        # wrapper is dropped un-entered, by the claim's own finalizer when it dies with us.
        self._first_use_claim = first_use_claim
        if cache is not None and hasattr(cache, "_register_loaded_model_handle"):
            # Register this callback before the cache's WeakSet callback. Weakref callbacks run
            # in reverse registration order; otherwise the finalizer can observe this dying handle
            # as still live, release nothing, and never be retried.
            handle_finalizer = finalize(self, cache._release_loaded_model_handle, cache_record)
            handle_finalizer.atexit = False
            if not cache._register_loaded_model_handle(cache_record, self):
                handle_finalizer.detach()
        # Fallback for a record obtained through plain get() (or by a caller that could not get a
        # claim): arm the hold here instead. The instructions between that get() returning and
        # this constructor are then unshielded — an eviction landing exactly there is the
        # pre-existing, tolerated issue-7513 detached path, and register_first_use_hold declines
        # to arm on a record that already lost that race. The finalizer below also covers the
        # put()-set admission grace for a record whose hold could not be armed (no deferred worker
        # running). Both release routes quote the epoch the hold was armed under, so a hold the
        # cache's dead-worker recovery already zeroed is never re-released against a successor.
        release_grace = getattr(cache, "release_first_use_grace", None)
        register_hold = getattr(cache, "register_first_use_hold", None)
        self._first_use_hold_epoch: Optional[int] = (
            register_hold(cache_record)
            if first_use_claim is None and register_hold is not None and release_grace is not None
            else None
        )
        self._first_use_finalizer = None
        try:
            if (
                first_use_claim is None
                and release_grace is not None
                and (self._first_use_hold_epoch is not None or cache_record.awaiting_first_use)
            ):
                self._first_use_finalizer = finalize(
                    self,
                    release_grace,
                    cache_record,
                    self._first_use_hold_epoch is not None,
                    self._first_use_hold_epoch if self._first_use_hold_epoch is not None else 0,
                )
                self._first_use_finalizer.atexit = False
        except BaseException:
            # finalize() allocates, and the cache runs at the RAM ceiling by design. A hold armed
            # above with no finalizer to carry its release would shield its record from every
            # eviction path — shutdown()'s sweep included — for the life of the process. Detach
            # first: a failure AFTER the finalizer was registered would otherwise leave it live,
            # and its later release would double-decrement, consuming a hold that by then may
            # belong to a different holder.
            if self._first_use_finalizer is not None:
                self._first_use_finalizer.detach()
                self._first_use_finalizer = None
            if self._first_use_hold_epoch is not None:
                release_hold = getattr(cache, "release_first_use_hold", None)
                if release_hold is not None:
                    release_hold(cache_record, self._first_use_hold_epoch)
                self._first_use_hold_epoch = None
            raise

    def _end_first_use_window(self) -> None:
        """This wrapper's first lock ended its get()->lock() window: the record is now pinned by
        its lock count, so drop the abandonment finalizer and release the first-use hold. Runs at
        most once — later re-entries of the context manager find nothing to release."""
        if self._first_use_claim is not None:
            claim, self._first_use_claim = self._first_use_claim, None
            claim.release()
        if self._first_use_finalizer is not None:
            self._first_use_finalizer.detach()
            self._first_use_finalizer = None
        if self._first_use_hold_epoch is not None:
            hold_epoch = self._first_use_hold_epoch
            self._first_use_hold_epoch = None
            release_hold = getattr(self._cache, "release_first_use_hold", None)
            if release_hold is not None:
                release_hold(self._cache_record, hold_epoch)

    def _lock_paced(
        self,
        working_mem_bytes: Optional[int],
        *,
        max_resident_bytes: int | CompanionResidencyTarget | None = None,
    ) -> None:
        """Move the model into VRAM in bounded passes, yielding the global load lock between them.

        Each pass holds the MODEL_LOAD_LOCK read lock across its slice of the VRAM load (the move
        runs load_state_dict(assign=True), which calls register_parameter, so it must not overlap
        a concurrent model construction that has the global register_parameter -> meta patch
        active), acquired before the cache's own lock to keep the documented lock order. Only the
        pin survives between passes, so a construction (write lock) queued on any worker runs in the
        gap instead of waiting out the entire multi-GB stream — the write-preferring lock
        guarantees the queued construction wins that gap. A failed pass behaves exactly like a
        failed lock(): the cache has already unpinned the entry, so no unlock is owed here.

        Known trade-off of yielding mid-stream: another load on the SAME device cache can slip
        into a gap and pin VRAM this stream's budget had counted on. The stream then settles at
        correspondingly lower residency (after trimming its own bytes if needed to preserve the
        working-memory reservation) — exactly what a fresh lock() would compute at that instant.
        Pre-pacing behavior made the interleaver wait instead. Residency recovers at the next
        invocation's re-lock, once the interleaver unlocks.

        Every pass gets the lock's one `OffloadLedger`: what earlier passes offloaded while a busy device deferred its
        release stays credited, and the lock runs at most one trim past a busy peer. The ledger starts with the trim
        baseline of this handle's tiling check (`untiled_pass_limit_bytes`), which only this lock takes: a second lock
        of the handle, an out-of-memory retry's among them, starts without one.
        """
        stream_started_at = time.time()
        offload_ledger = OffloadLedger(pool_unused_after_trim=self._pool_unused_after_trim)
        self._pool_unused_after_trim = None
        # Keep existing cache implementations' call signatures when no special placement is requested.
        residency = {} if max_resident_bytes is None else {"max_resident_bytes": max_resident_bytes}
        owns_pin = False
        try:
            with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(self.compute_device):
                settled = self._cache.lock(
                    self._cache_record,
                    working_mem_bytes,
                    max_move_bytes=VRAM_MOVE_PASS_BYTES,
                    offload_ledger=offload_ledger,
                    **residency,
                )
                owns_pin = True
            # A competing load can repeatedly undo a pass. Eventually drop the pacing cap to guarantee termination.
            remaining_capped_passes = self._cache_record.cached_model.total_bytes() // VRAM_MOVE_PASS_BYTES + 8
            while not settled:
                remaining_capped_passes -= 1
                with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(self.compute_device):
                    # The cache unpins on failure inside a pass. We own cleanup between passes, including readmission.
                    owns_pin = False
                    settled = self._cache.continue_lock(
                        self._cache_record,
                        working_mem_bytes,
                        max_move_bytes=VRAM_MOVE_PASS_BYTES if remaining_capped_passes > 0 else None,
                        stream_started_at=stream_started_at,
                        offload_ledger=offload_ledger,
                        **residency,
                    )
                    owns_pin = True
                if remaining_capped_passes <= 0:
                    assert settled, "uncapped continue_lock pass did not settle"
        except BaseException:
            if owns_pin:
                self._cache.unlock(self._cache_record)
            raise

    def _lock_on_device(
        self,
        working_mem_bytes: Optional[int],
        *,
        offload_others: bool = False,
        max_resident_bytes: int | CompanionResidencyTarget | None = None,
    ) -> None:
        """Lock the model onto its compute device and repair its required tensors there. Nothing stays locked if this
        raises.

        While a calibration scope is open anywhere (`probe.armed`), the working-memory probe hears of the lock from its
        start until it has settled with the tensors repaired: inside a measured window on this thread that interval is
        a co-lock, which moves weights and is kept out of the window's peak; on another thread it voids the window.
        The lock is in `probe.locking` from before `armed` is read until it has settled or failed, so a window that
        opens on this cache meanwhile is void even if this read missed the scope arming.

        `offload_others`: best-effort move every other unlocked model on the device to RAM whole, within that interval.
        A host-memory admission refusal may leave a peer resident; unexpected transfer failures propagate. A
        calibration lock asks for this sweep (`model_on_device`): the lock itself offloads only its shortfall and
        splits the last model it moves, and a split returns less than its believed size by an amount that varies from
        run to run.
        The lock follows that up, but a measured window must not depend on how a split came out, or it fits no line.
        Locked models, a window's co-locks among them, stay.
        """
        observed = locked = False
        probe.locking.append(self._cache)
        try:
            observed = probe.armed
            if observed:
                probe.lock_started(self._cache, self._cache_record)
            if offload_others:
                # The global load lock: a move to RAM loads state dicts, which must not overlap a model
                # construction. Device-allocation admission is taken inside the decorated cache method.
                with MODEL_LOAD_LOCK.read_lock():
                    self._cache.offload_unlocked_models_from_vram(keep_cache_keys=(self._cache_record.key,))
            self._lock_paced(working_mem_bytes, max_resident_bytes=max_resident_bytes)
            locked = True
            self._end_first_use_window()
            self.repair_required_tensors_on_device()
            cached_model = self._cache_record.cached_model
            if isinstance(cached_model, CachedModelWithPartialLoad):
                self._pin_streamed_weights(cached_model)
        except BaseException:
            if locked:
                self._cache.unlock(self._cache_record)
                locked = False
            raise
        finally:
            probe.locking.remove(self._cache)
            if observed:
                probe.lock_settled(self._cache, self._cache_record, locked)

    def _unlock(self, *, ram_only: bool = False) -> None:
        if ram_only:
            self._cache.unlock(self._cache_record, ram_only=True)
        else:
            self._cache.unlock(self._cache_record)
        if probe.armed:
            probe.unlocked(self._cache, self._cache_record)
        cached_model = self._cache_record.cached_model
        if isinstance(cached_model, CachedModelWithPartialLoad):
            weight_streaming.release_side_pool(cached_model.compute_device)

    def __enter__(self) -> AnyModel:
        self._lock_on_device(None)
        return self.model

    def __exit__(self, *args: Any, **kwargs: Any) -> None:
        self._unlock()

    @contextmanager
    def model_on_device(
        self,
        working_mem_bytes: Optional[int] = None,
        *,
        working_memory: Optional[WorkingMemoryEstimate] = None,
        max_resident_bytes: int | CompanionResidencyTarget | None = None,
    ) -> Generator[Tuple[Optional[Dict[str, torch.Tensor]], AnyModel], None, None]:
        """Return a tuple consisting of the model's state dict (if it exists) and the locked model on execution device.

        :param working_mem_bytes: The amount of working memory to keep available on the compute device when loading the
            model.
        :param working_memory: A working-memory estimate whose `reservation_bytes` is kept available instead; see
            `invokeai.backend.working_memory`. Pass this or `working_mem_bytes`, not both. Inside a calibration scope
            (`working_memory.probe`) on a GPU, the lock first makes a best-effort whole-model sweep of every other
            unlocked model on the device to RAM, reserves calibration headroom on top, and the probe measures the
            operation from the settled lock until the unlock. Host-memory admission refusal may leave a peer resident;
            unexpected transfer failures still propagate.
        :param max_resident_bytes: Best-effort ceiling for this model's resident weights and streaming copies in
            flight, independent of working memory. Negative values count as zero. Pass the plan returned by
            `companion_residency_target()` in place of a byte count to also reclaim idle weights for system
            headroom. Required weights and existing holders take priority, and models without
            partial loading still load in full.
        """
        if isinstance(working_mem_bytes, WorkingMemoryEstimate):
            raise TypeError(
                "model_on_device() got a WorkingMemoryEstimate as working_mem_bytes; pass it as working_memory=."
            )
        calibration: Optional[probe.ProbeScope] = None
        if working_memory is not None:
            if working_mem_bytes is not None:
                raise ValueError("Pass either working_mem_bytes or working_memory to model_on_device(), not both.")
            working_mem_bytes = working_memory.reservation_bytes
            message = (
                f"Working memory for {self._cache_record.key}: {working_memory.estimator} reserves "
                f"{working_mem_bytes / 2**20:.0f} MB ({working_memory.source})"
            )
            calibration, working_mem_bytes = probe.lock_reservation(working_mem_bytes, self.compute_device)
            if calibration is not None:
                message += f"; the calibration lock reserves {working_mem_bytes / 2**20:.0f} MB"
            InvokeAILogger.get_logger(__name__).debug(message)
        self._lock_on_device(
            working_mem_bytes,
            offload_others=calibration is not None,
            max_resident_bytes=max_resident_bytes,
        )
        window = None
        try:
            if calibration is not None:
                assert working_memory is not None and working_mem_bytes is not None
                window = calibration.open_window(self._cache, self._cache_record, working_memory, working_mem_bytes)
            yield (self._cache_record.cached_model.get_cpu_state_dict(), self._cache_record.cached_model.model)
        except BaseException as error:
            if window is not None:
                window.close(error)
                window = None
            raise
        finally:
            if window is not None:
                window.close(None)
            self._unlock()

    def model_for_generation(
        self,
        resources: ExitStack,
        *,
        timeout: float,
        check_canceled: Callable[[], None],
        poll_interval: float,
        progress_token: object,
        owner: str,
        synchronous_placement: bool = False,
    ) -> AbstractContextManager[Tuple[Optional[Dict[str, torch.Tensor]], AnyModel]]:
        """Wait for this record's generation turn, extending the wait while its holder makes progress."""

        def abandon_before_lock() -> None:
            if self._first_use_claim is not None or self._first_use_finalizer is not None:
                self._end_first_use_window()
                # Without an unlock, a stale record has no other synchronous eviction trigger.
                self._cache.retire_abandoned_record(self._cache_record)

        resources.callback(abandon_before_lock)
        self._cache_record.acquire_generation_turn(
            progress_token,
            owner,
            timeout=timeout,
            poll_interval=poll_interval,
            check_canceled=check_canceled,
            synchronous_placement=synchronous_placement,
        )
        resources.callback(self._cache_record.release_generation_turn, progress_token)
        check_canceled()
        return self.model_on_device()

    def report_generation_progress(self, progress_token: object) -> None:
        """Refresh this generation turn's wait bound if it still owns the cache record."""
        self._cache_record.report_generation_progress(progress_token)

    @property
    def key(self) -> str:
        return self._cache_record.key

    @property
    def model(self) -> AnyModel:
        """Return the model without locking it."""
        return self._cache_record.cached_model.model

    def temporary_host_allocation(self, estimate: Callable[[], int]) -> AbstractContextManager[None]:
        """Use this model's cache to admit a request-local allocation, such as a tokenizer copy."""
        return self._cache.memory_manager.temporary_host_allocation(estimate)

    @contextmanager
    def model_in_ram(self) -> Generator[AnyModel, None, None]:
        """Pin the model's cache record in RAM without moving the model to its execution device."""
        self._cache.lock_in_ram(self._cache_record)
        if probe.armed:
            probe.locked_in_ram(self._cache, self._cache_record)
        try:
            self._end_first_use_window()
            yield self.model
        finally:
            self._unlock(ram_only=True)

    @property
    def compute_device(self) -> torch.device:
        """Return the model's intended compute device.

        This is the device the model is meant to execute on (typically CUDA/MPS, or CPU when the model is configured
        cpu_only or the whole install is CPU-only). Unlike inferring the device from current parameter residency (e.g.
        `get_effective_device`), this is stable even when partial loading has temporarily offloaded all of the model's
        weights to RAM, so it is the correct device to place inputs on before running the model.
        """
        return self._cache_record.cached_model.compute_device

    @property
    def supports_partial_loading(self) -> bool:
        """Whether this model can stream individual weights between RAM and the compute device."""
        return isinstance(self._cache_record.cached_model, CachedModelWithPartialLoad)

    @property
    def weight_bytes(self) -> int:
        """Total size of this model's weights, resident or not."""
        return self._cache_record.cached_model.total_bytes()

    @property
    def resident_weight_bytes(self) -> int:
        """How many of this model's weight bytes currently sit on the compute device.

        A caller that has to bound its own residency — because it holds a second model of the same
        size at the same time — needs this to size its `unload_from_vram` request. Exposed here so
        such a caller does not have to reach through `_cache_record.cached_model`, whose lifetime
        the cache owns.
        """
        return self._cache_record.cached_model.cur_vram_bytes()

    def repair_required_tensors_on_device(self) -> int:
        """Repair required tensors that should be resident on the cached model's execution device."""
        cached_model = self._cache_record.cached_model
        if not isinstance(cached_model, CachedModelWithPartialLoad):
            return 0
        # Repair runs load_state_dict(assign=True) -> register_parameter, so it must hold the read
        # lock to avoid being hijacked onto the `meta` device by a concurrent construction. This is
        # also called directly (outside __enter__/model_on_device) by some text-encoder invocations,
        # so the guard lives here rather than only at the call sites.
        with MODEL_LOAD_LOCK.read_lock():
            with cuda_device_allocation_lock(self.compute_device):
                return cached_model.repair_required_tensors_on_compute_device()

    def unload_from_vram(self, vram_bytes_to_free: int, keep_required_weights_in_vram: bool = False) -> int:
        """Unload model weights through the cache's failure-safe path.

        The model may be partially resident. The caller must keep its model handle
        alive while unloading; the cache entry can be evicted independently.
        Full-load-only entries ignore the requested byte count and unload all weights.
        """
        with MODEL_LOAD_LOCK.read_lock():
            freed = self._cache.unload_model_from_vram(
                self._cache_record,
                vram_bytes_to_free,
                keep_required_weights_in_vram=keep_required_weights_in_vram,
            )
        if freed:
            self._pin_streamed_weights_of_a_trimmed_lock(freed)
        return freed

    def working_memory_with_extra(self, extra_bytes: int, *, working_mem_bytes: int | None = None) -> int:
        """Reserve additional live allocations above the working-memory floor for this model."""
        return self._cache.memory_manager.working_memory_with_extra(extra_bytes, working_mem_bytes=working_mem_bytes)

    def prepare_full_residency(self, working_mem_bytes: int) -> bool:
        """Make room for an optional full load before locking it.

        This measures physical room. Check `is_fully_resident` inside the subsequent
        `model_on_device` block, since capacity can change and the cache cap still applies.
        """
        if self.compute_device.type == "cpu":
            return True
        with MODEL_LOAD_LOCK.read_lock():
            return self._cache.prepare_full_residency(self._cache_record, working_mem_bytes)

    @property
    def is_fully_resident(self) -> bool:
        """Whether the model can run without fetching weights from a different device."""
        return self.compute_device.type == "cpu" or self.resident_weight_bytes >= self.weight_bytes

    def residency_target(self, preferred_bytes: int) -> int | None:
        """Return the preferred weight limit when applicable to this model's compute device."""
        return MemoryManager.residency_target(self.compute_device, preferred_bytes)

    def companion_residency_target(
        self, *, companion_bytes: int, working_mem_bytes: int, leave_free_bytes: int, minimum_bytes: int
    ) -> CompanionResidencyTarget | None:
        """Plan placement while another model of `companion_bytes` remains in use.
        Pass the result unchanged to `model_on_device(max_resident_bytes=...)`.
        """
        return self._cache.companion_residency_target(
            self._cache_record,
            companion_bytes=companion_bytes,
            working_mem_bytes=working_mem_bytes,
            leave_free_bytes=leave_free_bytes,
            minimum_bytes=minimum_bytes,
        )

    def untiled_pass_limit_bytes(self, pass_bytes: int, vram_fraction: float) -> int | None:
        """The largest single pass of this model, in bytes, that its compute device takes without paging, or None where
        it has no such limit (see `MemoryManager.untiled_pass_limit_bytes`). A pass above it is tiled up front: on
        Windows an allocation that does not fit is paged instead of refused, so waiting for an out-of-memory error does
        not work there. `pass_bytes` is what the pass in question needs: where it does not fit at once, the allocator
        may be trimmed for the answer. `vram_fraction` is the share of the device a pass may take at most.

        What the pool still holds unused after such a trim stays on this handle, as the baseline of its next lock
        (`_lock_paced`): the cache keeps nothing, so another handle's lock between this check and the lock of this
        request cannot take it, and a request that never locks leaves nothing behind."""
        answer = self._cache.untiled_pass_limit_bytes(self._cache_record, pass_bytes, vram_fraction)
        self._pool_unused_after_trim = answer.pool_unused_after_trim
        return answer.limit_bytes

    def pass_limit_after_lock_bytes(self, vram_fraction: float) -> int | None:
        """The limit `untiled_pass_limit_bytes` gives, read again inside `model_on_device`: what the lock left of the
        room that call counted (None: no reading). A node that sized its pass by that room checks its pass against this
        one, and runs a smaller pass where the lock left less. Never trims or offloads."""
        return self._cache.pass_limit_after_lock_bytes(self._cache_record, vram_fraction)

    @staticmethod
    def prepare_for_switch(outgoing: "LoadedModelWithoutConfig | None") -> None:
        """Release an outgoing model after its context exits and before acquiring the next handle.

        The first load also needs space left in the allocator by the previous operation.
        """
        if outgoing is not None:
            outgoing._release_for_switch()
            del outgoing
        MemoryManager.reclaim_unused_memory(collect_cycles=False)

    def _release_for_switch(self) -> None:
        with MODEL_LOAD_LOCK.read_lock():
            self._cache.release_for_switch(self._cache_record)

    def working_mem_for_residency(self, max_resident_bytes: int) -> int:
        """Size a pre-lock working-memory request for a target weight residency under this cache's current budget."""
        return self._cache.working_mem_for_residency(self._cache_record, max_resident_bytes)

    def hold_resident_bytes(self, max_resident_bytes: int) -> int:
        """Trim the locked model to at most ``max_resident_bytes`` of resident weights, leaving room within that for the
        copies in flight when what it moved to RAM streams (`async_weight_streaming`). Returns the bytes moved. For a
        node that holds a second model of the same size at the same time: prefer this to sizing an `unload_from_vram`
        request from `resident_weight_bytes`, which does not know that reserve."""
        with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(self.compute_device):
            freed = self._cache.hold_model_residency(self._cache_record, max_resident_bytes)
            # Withdraw unfunded copies before releasing shared-pool admission. Dedicated pins can wait on a slow
            # registration, so keep even their withdrawal outside the model-load lock.
            if not freed and device_is_integrated_cuda(self.compute_device):
                self._pin_streamed_weights_of_a_trimmed_lock(freed)
                return freed
        self._pin_streamed_weights_of_a_trimmed_lock(freed)
        return freed

    def _pin_streamed_weights_of_a_trimmed_lock(self, freed: int) -> None:
        cached_model = self._cache_record.cached_model
        if self._cache_record.is_locked and isinstance(cached_model, CachedModelWithPartialLoad):
            if freed:
                self._pin_streamed_weights(cached_model)
            else:
                cached_model.pin_streamed_weights(withdraw_only=True)

    def _pin_streamed_weights(self, cached_model: CachedModelWithPartialLoad) -> None:
        """Pin without global locks except on integrated CUDA, where model-load precedes admission."""
        if device_is_integrated_cuda(self.compute_device):
            with MODEL_LOAD_LOCK.read_lock(), cuda_device_allocation_lock(self.compute_device):
                cached_model.pin_streamed_weights()
        else:
            cached_model.pin_streamed_weights()


class LoadedModel(LoadedModelWithoutConfig):
    """Context manager object that mediates transfer from RAM<->VRAM."""

    def __init__(
        self,
        config: Optional[AnyModelConfig],
        cache_record: CacheRecord,
        cache: ModelCache,
        first_use_claim: Optional[FirstUseClaim] = None,
        *,
        model_path: Path | None = None,
    ):
        super().__init__(cache_record=cache_record, cache=cache, first_use_claim=first_use_claim)
        self.config = config
        # On a cache hit config.path can still be relative to the loader's models directory.
        self.model_path = model_path


class StaleModelConfigError(RuntimeError):
    """The model record changed in a load-affecting way after the caller read it.

    Raised instead of admitting a model built from the superseded record: the edit has already
    invalidated the cache, so admitting it would serve the old weights to later requests.
    """


class ModelLoaderBase(ABC):
    """Abstract base class for loading models into RAM/VRAM."""

    @abstractmethod
    def __init__(
        self,
        app_config: InvokeAIAppConfig,
        logger: Logger,
        ram_cache: ModelCache,
    ):
        """Initialize the loader."""
        pass

    @abstractmethod
    def load_model(self, model_config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> LoadedModel:
        """
        Return a model given its confguration.

        Given a model identified in the model configuration backend,
        return a ModelInfo object that can be used to retrieve the model.

        :param model_config: Model configuration, as returned by ModelConfigRecordStore
        :param submodel_type: an ModelType enum indicating the portion of
               the model to retrieve (e.g. ModelType.Vae)
        """
        pass

    @abstractmethod
    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        """Return size in bytes of the model, calculated before loading."""
        pass

    @property
    @abstractmethod
    def ram_cache(self) -> ModelCache:
        """Return the ram cache associated with this loader."""
        pass
