import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Optional

from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)


@dataclass
class CacheRecord:
    """A class that represents a model in the model cache."""

    # Cache key.
    key: str
    # Model in memory.
    cached_model: CachedModelWithPartialLoad | CachedModelOnlyFullLoad
    # Handles keep an evicted model alive; retain its RAM/shared-weight accounting until they die.
    live_handles: weakref.WeakSet = field(default_factory=weakref.WeakSet, repr=False)
    detached: bool = False
    # The ModelCache session number at which this record was last admitted or locked, by a session that ran on or
    # borrowed its device.
    last_used_session: int = 0
    _device_locks: int = 0
    _generation_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _generation_state_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    _generation_progress_at: Optional[float] = field(default=None, init=False, repr=False, compare=False)
    _generation_progress_token: object | None = field(default=None, init=False, repr=False, compare=False)
    _generation_owner: Optional[str] = field(default=None, init=False, repr=False, compare=False)
    _ram_locks: int = field(default=0, init=False)
    # Set by ModelCache.drop_model() when the entry was locked at invalidation time.
    # ModelCache.unlock() evicts the entry as soon as the last lock releases so a setting
    # change (e.g. fp8_storage toggled during an in-flight generation) takes effect on the
    # next load instead of silently being ignored.
    is_stale: bool = False
    # Post-admission grace: set by ModelCache.put() for unclaimed, non-prefetch admissions and
    # cleared on the entry's first lock(). A freshly admitted model is about to be used - its
    # loader calls get() as soon as put() returns, then
    # locks it for inference - so the asynchronous eviction paths (shared-budget reconcile,
    # peer-requested eviction) must not treat it as idle: they would evict the record out from
    # under the in-flight load, breaking the loader's get() or detaching a live model from the
    # cache's RAM accounting. The grace deliberately survives get(): get() is synchronized, and
    # its own lock-release hook may run a pending reconcile before the caller can lock the record
    # it was just handed. The flag cannot shield a record forever: the synchronous eviction
    # paths (make_room, drop_model) ignore it, and the next admission on the same cache clears
    # any flag still standing (see the sweep in ModelCache.put()), so a load that errors out
    # between put() and the LoadedModel's construction cannot dodge budget reconciles
    # indefinitely. That backstop is why the flag is withheld whenever it could outlive its
    # releasers: an unclaimed admission made with no deferred worker running, and one made after
    # shutdown() - after which no further put() is guaranteed to run the sweep. Claimed admissions
    # use admission_claim_ref below instead, including when no worker can carry a hold. For the same
    # reason shutdown() evicts a record whose only shield is this flag rather than stale-retaining
    # it: a load cancelled before its retrieval leaves no wrapper, so nothing but that sweep could
    # ever have released it. From the retrieval on, the window is
    # tracked by first_use_holds below, whose release is guaranteed by a finalizer rather than by
    # the sweep.
    awaiting_first_use: bool = False
    # Count of live holders of this record that have retrieved it but not yet locked it. Armed by
    # ModelCache.register_first_use_hold() - from the cache lookup itself
    # (ModelCache.get_with_first_use_claim, so that the window has no unshielded head), or from
    # LoadedModelWithoutConfig.__init__ for a record obtained through plain get() - and released
    # exactly once per holder: on the holder's first lock, or by the weakref finalizer of the
    # FirstUseClaim (or the wrapper) that owns it, if it is dropped without ever locking. Unlike
    # awaiting_first_use, these holds are NOT swept by the next admission: a warm get()'s holder
    # can legitimately sit un-entered across another model's cold load (a node retrieves several
    # models before entering their contexts), and its finalizer guarantees the release the sweep
    # exists to backstop. The only recovery sweep is
    # ModelCache zeroing the counts once the deferred worker - the thread that carries
    # finalizer-initiated releases - is gone (from inside the dying worker itself, and as a
    # backstop at the next worker start and at shutdown), since a release dispatched toward a
    # dead worker may be dropped and would otherwise shield the record forever.
    first_use_holds: int = 0
    # Bumped whenever stranded holds are zeroed (dead-worker recovery). Every hold release
    # carries the epoch it was armed under and is ignored across a bump: without this, a
    # surviving wrapper's late release - or a release enqueued before the old worker died and
    # drained after the restart - would decrement a FRESH hold armed by a different wrapper
    # under the healthy replacement worker, silently unshielding that wrapper's window.
    first_use_holds_epoch: int = 0
    # Weak reference to the FirstUseClaim handed to the loader that admitted this record
    # (ModelCache.put(claim_admission=True)), or None if the admission was not claimed. Resolving
    # it answers, synchronously and with no release path of any kind, the one question the
    # asynchronous eviction sweeps actually need to ask about a just-admitted record: is the load
    # that put it here still running? While it resolves, that loader's own local still holds these
    # tensors, so evicting the record would release shared-store ownership (and debit the budget)
    # for bytes that are still resident - a peer's reload would then mint a duplicate canonical
    # the budget counts once - and would fail the load with an IndexError from a retrieval that
    # can no longer find its own model.
    #
    # This is why the shield the asynchronous sweeps consult is the reference and not the two
    # flags above. awaiting_first_use is unowned: any holder's abandonment
    # (_release_abandoned_holder) and the next admission's sweep clear it on behalf of whoever
    # ran, so one load can strip another's shield. first_use_holds is owned but its release rides
    # on the deferred worker, so dead-worker recovery must zero it - deliberately trading a live
    # holder's shield for the certainty that no record stays shielded forever. A weak reference
    # has neither problem: nothing has to release it, so nothing can release it early or fail to
    # release it at all. That is also why no recovery ever retires it, not even on a shut-down
    # cache with a dead worker: a claim that is still alive means a load that is still between its
    # put() and its retrieval, and evicting its record does not fall back to anything - the
    # retrieval raises. What such a record needs once its claim has died is an eviction trigger,
    # and that is supplied by the claim's finalizer (an abandonment release the queue keeps even
    # with no worker to drain it) and by the sweep every later admission runs when no worker can
    # be started (see ModelCache.put()).
    #
    # Only the asynchronous sweeps consult it, through in_first_use_window below. Synchronous
    # paths ignore this unowned grace, but honor admission_claim_ref because a live claimed load
    # has no other safe fallback after worker recovery.
    admission_claim_ref: Optional["weakref.ref"] = None
    # Set, lock-free, by ModelCache.release_first_use_grace when a hold-less abandonment of this
    # record (a wrapper or claim that never armed a first-use hold) finds it stale and queues the
    # eviction that stale-ness now owes; cleared by the deferred worker the moment it dequeues that
    # item - before the handler runs, so that neither a raise in the handler, nor the worker dying
    # inside it, nor a fork can leave the gate closed with nothing queued behind it. Such
    # abandonments carry nothing to decrement, so one queued
    # item per record is as good as any number, and this flag is what bounds the queue while no
    # worker is draining it: without it every warm get() whose wrapper is dropped un-entered
    # would add an item that nothing removes (JPPhoto review, 2026-09-04). Hold-carrying
    # releases are deliberately not coalesced - each one retires exactly one hold - and are
    # bounded instead by the holds themselves, which are armed only while a worker is alive.
    abandonment_release_pending: bool = False

    def acquire_generation_turn(
        self,
        token: object,
        owner: str,
        *,
        timeout: float,
        poll_interval: float,
        check_canceled: Callable[[], None],
        synchronous_placement: bool = False,
    ) -> None:
        if token is None:
            raise ValueError("Generation turn token cannot be None")
        deadline = time.monotonic() + timeout
        while True:
            check_canceled()
            with self._generation_state_lock:
                progress_at = self._generation_progress_at
                placement_active = self._generation_progress_token is not None and progress_at is None
                holder = self._generation_owner
                now = time.monotonic()
            if progress_at is not None:
                deadline = max(deadline, progress_at + timeout)
            elif placement_active:
                deadline = max(deadline, now + timeout)
            remaining = deadline - now
            if remaining <= 0:
                raise RuntimeError(
                    f"Model {self.key} is busy generating after {timeout}s without progress (holder: {holder})"
                )
            if self._generation_lock.acquire(timeout=min(remaining, poll_interval)):
                with self._generation_state_lock:
                    self._generation_progress_token = token
                    self._generation_progress_at = None if synchronous_placement else time.monotonic()
                    self._generation_owner = owner
                return

    def report_generation_progress(self, token: object) -> None:
        with self._generation_state_lock:
            if self._generation_progress_token is token:
                self._generation_progress_at = time.monotonic()

    def release_generation_turn(self, token: object) -> None:
        with self._generation_state_lock:
            if token is None or self._generation_progress_token is not token:
                raise RuntimeError(f"Generation turn for model {self.key} is not owned by this token")
            self._generation_progress_token = None
            self._generation_progress_at = None
            self._generation_owner = None
        self._generation_lock.release()

    def lock(self, *, ram_only: bool = False) -> None:
        """Both kinds prevent eviction. Only a device holder depends on the current placement."""
        if ram_only:
            self._ram_locks += 1
        else:
            self._device_locks += 1

    def unlock(self, *, ram_only: bool = False) -> None:
        """A bare unlock pairs with a device lock, or a RAM pin when there are only RAM pins.
        Mixed holders identify RAM releases explicitly, so their exit order does not matter.
        """
        if not self.is_locked or (ram_only and not self._ram_locks):
            raise RuntimeError(f"Model cache entry {self.key} was unlocked more often than it was locked")
        if ram_only or not self._device_locks:
            self._ram_locks -= 1
        else:
            self._device_locks -= 1

    @property
    def is_locked(self) -> bool:
        return self._device_locks > 0 or self._ram_locks > 0

    @property
    def has_multiple_device_locks(self) -> bool:
        """A second device holder may already be using the resident weights."""
        return self._device_locks > 1

    @property
    def admission_in_flight(self) -> bool:
        """True while the load that admitted this record is still between its put() and its
        retrieval - see admission_claim_ref."""
        claim_ref = self.admission_claim_ref
        return claim_ref is not None and claim_ref() is not None

    @property
    def in_first_use_window(self) -> bool:
        """True while a load, a live first-use claim, or a live LoadedModel wrapper is between
        obtaining this record and locking it - including the load that admitted it, for as long as
        it has not come back to retrieve it (admission_in_flight). The asynchronous eviction sweeps
        (budget reconcile and peer-requested eviction) treat such a record like a locked one:
        evicting it would detach a record whose holder is about to lock it, splitting the model from
        the cache's RAM accounting and - for shared weights - releasing store ownership while the
        tensors live on, so a peer's reload would mint a duplicate canonical copy. shutdown() honors
        the owned portions of this window (first_use_holds and admission_in_flight) but deliberately
        does not retain the unowned awaiting_first_use grace. The synchronous paths (make_room,
        drop_model, unlock's stale eviction) honor first_use_holds and admission_claim_ref, but
        ignore the unowned awaiting_first_use grace."""
        return self.awaiting_first_use or self.first_use_holds > 0 or self.admission_in_flight
