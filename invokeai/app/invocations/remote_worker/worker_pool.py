from __future__ import annotations

import itertools
import json
import re
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Literal
from urllib.error import HTTPError
from weakref import WeakSet, WeakValueDictionary

from invokeai.app.invocations.primitives import ImageOutput, VideoOutput
from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_TYPE as _AUTOMATIC_NODE_TYPE,
)
from invokeai.app.invocations.remote_worker.early_dispatch import (
    find_automatic_remote_dispatch,
    invocation_type,
    iter_queued_remote_only_items,
)
from invokeai.app.invocations.remote_worker.errors import (
    RemoteWorkerAuthenticationError,
    RemoteWorkerConfigurationError,
    is_transient_remote_error,
)
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteEnqueueUncertainError,
    RemoteHTTPError,
    RemoteInvokeClient,
    RemoteInvokeError,
    RemoteModelTransferCapacityError,
    RemoteModelUnavailableError,
    RemoteOutcomeUncertainError,
    RemoteQueueAdmissionRejectedError,
)
from invokeai.app.services.shared.invocation_context import InvocationContextData, build_invocation_context
from invokeai.app.util.remote_worker_security import (
    RemoteModelTransfersDisabledError,
    RemoteWorkerPolicyError,
    RemoteWorkersDisabledError,
    WorkerDestinationPolicy,
    canonical_worker_url,
    require_remote_model_transfer_enabled,
    require_remote_workers_enabled,
)

# A local worker that looks idle but cannot claim must not strand remote work.
_LOCAL_PREFERENCE_GRACE_SECONDS = 1.0

_POOL_LOCK = threading.Lock()
_POOLS: dict[tuple[int, str, str], "_RemoteWorkerPool"] = {}
_REMOTE_SHUTDOWN_TIMEOUT_SECONDS = 10.0
_SLOT_LOCKS_GUARD = threading.Lock()
# Live pools and callers retain strong references. An unused destination must
# not leave a permanent entry in the process-wide host registry.
_SLOT_LOCKS: WeakValueDictionary[str, "_RemoteHostSlots"] = WeakValueDictionary()
_MAX_REMOTE_LANES = 16
_CAPACITY_CACHE_SECONDS = 30.0
_POOL_HISTORY_PRUNE_SECONDS = 5.0


@dataclass(frozen=True)
class WorkerSpec:
    url: str
    name: str
    slot: int


@dataclass(frozen=True)
class PoolSettings:
    mode: Literal["Distributed", "Remote Only"]
    workers: tuple[WorkerSpec, ...]
    result_destination: Literal["gallery", "canvas"]
    local_gallery_board_id: str
    keep_remote_copies: bool
    auto_transfer_missing_models: bool
    model_transfer_host: str
    model_transfer_timeout_seconds: int
    poll_interval_seconds: float
    timeout_seconds: int


def _node_value(node: Any, name: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(name, default)
    return getattr(node, name, default)


def _helper_for_queue_item(queue_item: Any) -> Any | None:
    try:
        return find_automatic_remote_dispatch(queue_item.session.graph)
    except Exception:
        return None


def _worker_key(url: str) -> str:
    try:
        return canonical_worker_url(url)
    except RemoteWorkerPolicyError:
        # Preserve invalid inputs for admission validation rather than silently discarding them.
        return url


def _split_urls(primary: str, additional: str) -> list[str]:
    raw: list[str] = []
    if primary.strip():
        raw.append(primary.strip())
    raw.extend(part.strip() for part in re.split(r"[,;\n\r]+", additional or "") if part.strip())

    seen: set[str] = set()
    result: list[str] = []
    for value in raw:
        try:
            key = canonical_worker_url(value)
            normalized = value.removesuffix("/")
        except RemoteWorkerPolicyError:
            key = normalized = value
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
    return result


def _settings_from_helper(helper: Any) -> PoolSettings | None:
    mode = str(_node_value(helper, "dispatch_mode", "Distributed"))
    if mode not in {"Distributed", "Remote Only"}:
        return None

    urls = _split_urls(
        str(_node_value(helper, "remote_url", "") or ""),
        str(_node_value(helper, "additional_remote_urls", "") or ""),
    )
    if not urls and mode != "Remote Only":
        return None

    try:
        decoded = json.loads(str(_node_value(helper, "remote_worker_names", "[]") or "[]"))
    except Exception:
        decoded = []
    names = decoded if isinstance(decoded, list) else []

    workers = tuple(
        WorkerSpec(
            url=url,
            name=(
                str(names[index]).strip() if index < len(names) and str(names[index]).strip() else f"Remote {index + 1}"
            ),
            slot=index + 1,
        )
        for index, url in enumerate(urls)
    )

    destination = str(_node_value(helper, "result_destination", "gallery"))
    if destination not in {"gallery", "canvas"}:
        destination = "gallery"

    return PoolSettings(
        mode=mode,  # type: ignore[arg-type]
        workers=workers,
        result_destination=destination,  # type: ignore[arg-type]
        local_gallery_board_id=str(_node_value(helper, "local_gallery_board_id", "") or ""),
        keep_remote_copies=bool(_node_value(helper, "keep_remote_copies", False)),
        auto_transfer_missing_models=bool(_node_value(helper, "auto_transfer_missing_models", True)),
        model_transfer_host=str(_node_value(helper, "model_transfer_host", "") or ""),
        model_transfer_timeout_seconds=max(
            60, int(_node_value(helper, "model_transfer_timeout_seconds", 7200) or 7200)
        ),
        poll_interval_seconds=max(0.25, float(_node_value(helper, "collector_poll_interval_seconds", 0.75) or 0.75)),
        timeout_seconds=max(10, int(_node_value(helper, "collector_timeout_seconds", 14400) or 14400)),
    )


def _destination_policy() -> WorkerDestinationPolicy:
    from invokeai.app.services.config.config_default import get_config

    config = get_config()
    require_remote_workers_enabled(config)
    return WorkerDestinationPolicy(
        config.remote_worker_allowed_urls,
        config.remote_worker_hostname_addresses,
        mode=config.remote_worker_security_mode,
    )


_SAVED_WORKFLOW_REMOTE_ONLY_ERROR = (
    "Call Saved Workflow requires local execution because the worker's saved workflow definition cannot be verified. "
    "Use Distributed mode or disable remote rendering."
)


def _has_saved_workflow_call(nodes: dict[str, Any]) -> bool:
    return any(invocation_type(node) == "call_saved_workflow" for node in nodes.values())


def validate_remote_worker_batch(batch: Any) -> None:
    graph = batch.graph

    # Dispatch configuration is fixed for the entire submitted batch.
    for group in batch.data or []:
        for datum in group:
            node = graph.get_node(datum.node_path)
            if invocation_type(node) == _AUTOMATIC_NODE_TYPE:
                raise RemoteWorkerConfigurationError(
                    "Batch parameters cannot modify the internal Remote Worker dispatch helper."
                )

    validate_remote_worker_graph(graph)


def validate_remote_worker_graph(graph: Any) -> None:
    """Validate fixed dispatch inputs and destinations for submissions and retries."""
    helpers = {node_id: node for node_id, node in graph.nodes.items() if invocation_type(node) == _AUTOMATIC_NODE_TYPE}
    if not helpers:
        return
    # The administrator gate applies even to helpers with no worker URLs.
    try:
        policy = _destination_policy()
    except RemoteWorkerPolicyError as exc:
        raise RemoteWorkerConfigurationError(str(exc)) from exc
    if len(helpers) != 1:
        raise RemoteWorkerConfigurationError("Only one internal Remote Worker dispatch helper is allowed.")
    for edge in getattr(graph, "edges", ()):
        if edge.destination.node_id in helpers:
            raise RemoteWorkerConfigurationError(
                "Graph inputs cannot modify the internal Remote Worker dispatch helper."
            )

    helper = next(iter(helpers.values()))
    mode = _node_value(helper, "dispatch_mode", "Distributed")
    if mode == "Remote Only" and _has_saved_workflow_call(graph.nodes):
        raise RemoteWorkerConfigurationError(_SAVED_WORKFLOW_REMOTE_ONLY_ERROR)
    requested_host = str(_node_value(helper, "model_transfer_host", "") or "")
    if requested_host:
        from invokeai.app.services.config.config_default import get_config
        from invokeai.app.util.remote_worker_security import resolve_model_transfer_host

        try:
            resolve_model_transfer_host(requested_host, get_config().remote_worker_model_transfer_host)
        except RemoteWorkerPolicyError as exc:
            raise RemoteWorkerConfigurationError(str(exc)) from exc
    settings = _settings_from_helper(helper)
    if mode == "Remote Only" and (settings is None or not settings.workers):
        raise RemoteWorkerConfigurationError("Remote Only requires at least one enabled remote worker.")
    if settings is None:
        return
    for worker in settings.workers:
        try:
            canonical_worker_url(worker.url)
        except RemoteWorkerPolicyError as exc:
            raise RemoteWorkerConfigurationError(f"{mode} requires valid HTTP or HTTPS worker URLs.") from exc
        try:
            policy.authorize(worker.url)
        except RemoteWorkerPolicyError as exc:
            raise RemoteWorkerConfigurationError(str(exc)) from exc


def _settings_for_queue_item(queue_item: Any) -> PoolSettings | None:
    helper = _helper_for_queue_item(queue_item)
    settings = _settings_from_helper(helper) if helper is not None else None
    if settings is None or not settings.workers:
        return settings

    # A saved workflow ID is installation-local; never resolve it against another library.
    if _has_saved_workflow_call(queue_item.session.graph.nodes):
        return replace(settings, workers=())

    # Persisted jobs may predate the policy or an administrator's latest configuration.
    # Keep the dispatch mode even when all workers are removed; Remote Only must not run locally.
    try:
        policy = _destination_policy()
    except RemoteWorkersDisabledError:
        # Preserve Remote Only semantics; an empty authorized worker set prevents
        # pool creation and uses the existing guarded queue failure path.
        return replace(settings, workers=())
    workers = []
    for worker in settings.workers:
        try:
            policy.authorize(worker.url)
        except RemoteWorkerPolicyError:
            continue
        workers.append(worker)
    return replace(settings, workers=tuple(workers))


def _has_primary_execution_progress(queue_item: Any) -> bool:
    """A fresh remote graph cannot resume a primary's partially executed session."""
    device = getattr(queue_item, "device", None)
    if getattr(queue_item, "started_at", None) is not None and not (
        isinstance(device, str) and device.startswith("remote:")
    ):
        return True

    # Requeued remote attempts keep their start stamp and remote device, but
    # never execute the primary graph. Persisted execution evidence wins over
    # those stamps, including a native parent waiting on or returning from a call.
    session = getattr(queue_item, "session", None)
    return any(
        getattr(session, field, None)
        for field in (
            "executed",
            "executed_history",
            "results",
            "errors",
            "workflow_call_history",
            "waiting_workflow_call",
            "waiting_workflow_call_execution",
            "waiting_workflow_call_child_session",
            "execution_effects",
            "execution_child_dependencies",
        )
    )


def _settings_for_remote_claim(queue_item: Any) -> PoolSettings | None:
    if _has_primary_execution_progress(queue_item):
        return None
    settings = _settings_for_queue_item(queue_item)
    if settings is not None and (
        queue_item.status == "pending" or (settings.mode == "Remote Only" and queue_item.status == "waiting")
    ):
        return settings
    return None


def _matching_worker(settings: PoolSettings, worker: WorkerSpec) -> WorkerSpec | None:
    key = _worker_key(worker.url)
    return next((candidate for candidate in settings.workers if _worker_key(candidate.url) == key), None)


@dataclass(frozen=True)
class _SlotWaiter:
    """The job a lane would claim next, as ranked by the queue policy."""

    user_id: str
    priority: int
    # None while every eligible job is still reserved for Local workers.
    item_id: int | None
    round_robin: bool
    # Claims seen on the host before this job was chosen.
    claims: int = 0


# As in native round robin, who was served last outlives idle hosts and retired lanes.
_LAST_SERVED: dict[str, int] = {}
_SERVICE_TURNS = itertools.count(1)


def _record_service(user_id: str) -> None:
    _LAST_SERVED[user_id] = next(_SERVICE_TURNS)


class _RemoteHostSlots:
    """Share remote capacity leases across all users of this primary server.

    Reducing capacity leaves existing leases intact and delays new claims until
    enough jobs finish. The remote queue still arbitrates its own submissions.

    In multi-user mode, lanes with eligible work wait in line, so a released lease
    goes to the account the queue policy would serve next, not to whichever lane
    polls first. While accounts compete, leases are granted one claim at a time: a
    claim changes whose turn it is and which job each lane would take next, so every
    account's lanes must choose again before the next lease is granted.
    A lane must leave the line as soon as it no longer wants a lease.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._capacity = 1
        self._active = 0
        self._waiting: dict[threading.Thread, _SlotWaiter] = {}
        # Lanes holding a lease they have not yet used to claim a job.
        self._claiming: set[threading.Thread] = set()
        self._claims = 0

    def set_capacity(self, capacity: int) -> None:
        with self._guard:
            self._capacity = max(1, min(_MAX_REMOTE_LANES, int(capacity)))

    def acquire(self, blocking: bool = False) -> bool:
        # Both callers are nonblocking polling loops. Do not hold a thread here;
        # a caller must be able to notice cancellation and worker changes.
        if blocking:
            raise ValueError("Remote host slots support only nonblocking acquisition")
        with self._guard:
            free = self._capacity - self._active
            if free < 1:
                return False
            lane = threading.current_thread()
            mine = self._waiting.get(lane)
            if mine is not None:
                rivals = self._rivals(mine.user_id)
                if any(
                    other.claims != self._claims for other in self._waiting.values() if other.user_id != mine.user_id
                ):
                    return False
                if rivals and (
                    self._claiming
                    or mine.item_id is None
                    or mine.claims != self._claims
                    or any(self._rank(rival) < self._rank(mine) for rival in rivals)
                ):
                    return False
                del self._waiting[lane]
                self._claiming.add(lane)
            self._active += 1
            return True

    def _rivals(self, user_id: str) -> list[_SlotWaiter]:
        return [other for other in self._waiting.values() if other.user_id != user_id and other.item_id is not None]

    def _rank(self, waiter: _SlotWaiter) -> tuple[int, int]:
        # Match native dequeue: the account served longest ago, or else priority then age.
        assert waiter.item_id is not None
        if waiter.round_robin:
            return _LAST_SERVED.get(waiter.user_id, 0), waiter.item_id
        return -waiter.priority, waiter.item_id

    def claim_count(self) -> int:
        with self._guard:
            return self._claims

    def is_contested(self, user_id: str) -> bool:
        with self._guard:
            return bool(self._rivals(user_id))

    def record_claim(self, user_id: str) -> None:
        with self._guard:
            self._claims += 1
            self._claiming.discard(threading.current_thread())
            _record_service(user_id)

    def wait_in_line(self, waiter: _SlotWaiter) -> None:
        with self._guard:
            self._waiting[threading.current_thread()] = waiter

    def leave_line(self) -> None:
        with self._guard:
            self._waiting.pop(threading.current_thread(), None)

    def release(self) -> None:
        with self._guard:
            if self._active < 1:
                raise RuntimeError("Remote host slot released without acquisition")
            self._claiming.discard(threading.current_thread())
            self._active -= 1


class _RemoteExecutionSlots:
    """Bound concurrent remote work across every worker and account in this process."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._active = 0

    def acquire(self, limit: int) -> bool:
        with self._guard:
            if self._active >= limit:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._guard:
            if self._active < 1:
                raise RuntimeError("Remote execution slot released without acquisition")
            self._active -= 1


_EXECUTION_SLOTS = _RemoteExecutionSlots()


class _LaneThreadBudget:
    """Count live lane threads, including lanes that have not claimed a job.

    A thread stays counted until it actually exits. Do not release a permit
    from its own finally block while it is still alive.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._threads: WeakSet[threading.Thread] = WeakSet()
        self._pressure_until = 0.0

    def _live_count(self) -> int:
        return sum(thread.is_alive() for thread in tuple(self._threads))

    def _available_locked(self, limit: int) -> bool:
        if self._live_count() < limit:
            return True
        self._pressure_until = time.monotonic() + 1.0
        return False

    def available(self, limit: int) -> bool:
        with self._guard:
            return self._available_locked(limit)

    def start(self, thread: threading.Thread, limit: int) -> bool:
        with self._guard:
            if not self._available_locked(limit):
                return False
            self._threads.add(thread)
            try:
                thread.start()
            except Exception:
                self._threads.discard(thread)
                raise
            return True

    def should_yield(self, limit: int) -> bool:
        with self._guard:
            if threading.current_thread() not in self._threads:
                return False
            count = self._live_count()
            return count > limit or (count >= limit and time.monotonic() < self._pressure_until)


_LANE_THREAD_BUDGET = _LaneThreadBudget()


def _takes_user_turns(services: Any) -> bool:
    config = services.configuration
    return bool(config.multiuser) and getattr(config, "session_queue_mode", None) == "round_robin"


def _configured_global_capacity() -> int:
    from invokeai.app.services.config.config_default import get_config

    return get_config().remote_worker_max_concurrent_lanes


def _slot_lock(worker: WorkerSpec) -> _RemoteHostSlots:
    """Return the same host limiter for every lane and primary user."""
    key = _worker_key(worker.url)
    with _SLOT_LOCKS_GUARD:
        slots = _SLOT_LOCKS.get(key)
        if slots is None:
            slots = _RemoteHostSlots()
            _SLOT_LOCKS[key] = slots
        return slots


class RemoteExecutionFailedError(RemoteInvokeError):
    """An admitted remote job failed; replay may repeat completed side effects."""


class RemoteOwnerRevokedError(RemoteInvokeError):
    """The primary account may no longer authenticate to a worker."""


def _remote_owner_is_active(services: Any, user_id: str) -> bool:
    from invokeai.app.services.session_processor.session_processor_default import execution_owner_is_active

    return execution_owner_is_active(services, user_id)


def _authorized_remote_client(services: Any, url: str, user_id: str) -> RemoteInvokeClient:
    from invokeai.app.invocations.remote_worker.remote_nodes import _remote_client

    def authorize() -> None:
        if not _remote_owner_is_active(services, user_id):
            raise RemoteOwnerRevokedError("Remote Worker owner is not authorized to execute")

    authorize()
    client = _remote_client(url, user_id)
    # Check again at the actual password boundary, including token refresh.
    # An existing token may still be used to cancel an already-dispatched job.
    client.authorize_login = authorize
    return client


def _configured_remote_capacity(worker: WorkerSpec, user_id: str, services: Any) -> int:
    """Ask the authenticated remote for its configured generation workers.

    A failed capacity probe falls back to one outstanding item per remote URL.
    """
    try:
        client = _authorized_remote_client(services, worker.url, user_id)
        # Use a short capacity probe to avoid delaying pool startup.
        client.request_timeout_seconds = 2.5
        return max(1, min(_MAX_REMOTE_LANES, client.get_generation_worker_capacity()))
    except RemoteOwnerRevokedError:
        raise
    except Exception:
        return 1


def _processor_is_stopping(services: Any) -> bool:
    processor = getattr(services, "session_processor", None)
    stop_event = getattr(processor, "_stop_event", None)
    return isinstance(stop_event, threading.Event) and stop_event.is_set()


def _remote_shutdown_requested(services: Any) -> bool:
    queue = getattr(services, "session_queue", None)
    return getattr(queue, "_remote_worker_stopping", False) is True or _processor_is_stopping(services)


def _queue_is_paused(services: Any) -> bool:
    """Use the primary session processor's pause state for remote dispatch."""
    processor = getattr(services, "session_processor", None)
    get_status = getattr(processor, "get_status", None)
    return callable(get_status) and get_status().is_started is False


def _local_worker_reservation(services: Any, first_seen: float | None) -> tuple[int, float | None]:
    """Temporarily reserve the oldest Distributed items for idle Local workers.

    This is a best-effort hint, not a lock: the backend queue's atomic claim
    still determines who executes each item. A bounded grace period prevents a
    stalled or slow-to-dequeue Local worker from blocking remotes indefinitely.
    """
    processor = getattr(services, "session_processor", None)
    available = getattr(processor, "get_available_local_worker_count", None)
    if not callable(available):
        return 0, None
    try:
        idle = max(0, int(available()))
    except Exception:
        # An unavailable status observer must never stop remote dispatch.
        return 0, None
    if not idle:
        return 0, None
    now = time.monotonic()
    first_seen = now if first_seen is None else first_seen
    if now - first_seen >= _LOCAL_PREFERENCE_GRACE_SECONDS:
        return 0, first_seen
    return idle, first_seen


class _RemoteQueueRecoveryError(RuntimeError):
    """A persisted-root scan or claim failed; the lane must leave a recovery wakeup."""


def _queue_root_priorities(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    statuses: tuple[str, ...],
) -> dict[int, int]:
    if not statuses:
        return {}
    try:
        return services.session_queue.get_root_queue_item_priorities(queue_id, user_id, statuses)
    except Exception as exc:
        raise _RemoteQueueRecoveryError("Could not read remote queue roots") from exc


def _queue_item_for_scan(services: Any, item_id: int) -> Any | None:
    """Only a deleted item is absent; failed reads must retain a recovery wakeup."""
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    try:
        return services.session_queue.get_queue_item(item_id)
    except SessionQueueItemNotFoundError:
        return None
    except Exception as exc:
        raise _RemoteQueueRecoveryError(f"Could not read remote queue item {item_id}") from exc


def _cancel_revoked_remote_only_items(services: Any, queue_id: str, user_id: str) -> None:
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    item_ids = _queue_root_priorities(services, queue_id=queue_id, user_id=user_id, statuses=("pending", "waiting"))
    for item in iter_queued_remote_only_items(services.session_queue, user_id, item_ids):
        try:
            _cancel_if_owner_revoked(services, item)
        except SessionQueueItemNotFoundError:
            continue


def _status(services: Any, item_id: int) -> str:
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    try:
        return str(services.session_queue.get_queue_item(item_id).status or "").lower()
    except SessionQueueItemNotFoundError:
        # Deleted local items no longer need remote execution.
        return "canceled"
    except Exception:
        return ""


def _settle_unacknowledged_claim(
    services: Any, item_id: int, *, queue_id: str, user_id: str, device: str, sequence: int
) -> None:
    """Settle only the exact abandoned claim, before releasing the pool's claim guard.

    All remote claims for this queue and owner share one registered pool and its
    claim guard. Native lanes never claim with a remote device label. Together
    with the next status sequence, this identifies our write, not another lane's
    claim or a later execution. No remote admission has been attempted yet.
    """
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    queue = services.session_queue
    delay = _DEFERRED_LANE_RETRY_SECONDS
    while not _remote_shutdown_requested(services):
        try:
            item = queue.get_queue_item(item_id)
            if (
                item.status != "in_progress"
                or item.queue_id != queue_id
                or item.user_id != user_id
                or item.device != device
                or item.status_sequence != sequence
            ):
                return
            queue.transition_queue_item_if_status(
                item_id,
                "failed",
                ("in_progress",),
                queue_item=item,
                expected_status_sequence=sequence,
                error_type="RemoteWorkerClaimError",
                error_message=(
                    "Remote queue claim could not be acknowledged. No remote execution was started; retry this item."
                ),
                error_traceback="",
            )
            return
        except SessionQueueItemNotFoundError:
            return
        except Exception:
            # A read or settlement may fail too, including after settlement
            # committed. Keep the exact ownership fence until the DB responds.
            # Reuse this lane (no extra threads), back off, and honor shutdown.
            time.sleep(delay)
            delay = min(delay * 2, 2.0)


def _iter_worker_candidates(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    worker: WorkerSpec,
    excluded: set[int],
    item_ids: Iterable[int] | None = None,
    turns: dict[int, int] | None = None,
    local_reservation: int = 0,
    distributed: set[int] | None = None,
) -> Iterator[tuple[int, Any, PoolSettings, WorkerSpec]]:
    """Read authorized, unclaimed roots in discovery order, or in claim order given the claim's turns and reservation.

    ``distributed`` receives the Distributed roots reserved or reached along the way.
    """
    excluded = excluded | _admission_retry_exclusions(services, worker)
    if item_ids is None:
        item_ids = _queue_root_priorities(services, queue_id=queue_id, user_id=user_id, statuses=("pending", "waiting"))
    if turns:
        priorities = item_ids if isinstance(item_ids, dict) else dict.fromkeys(item_ids, 0)
        item_ids = _ordered_root_ids(priorities, turns)
        # Rotation must not change the existing native reservation. Only when
        # rotation differs from discovery order during the local grace period do
        # we need a separate eligibility scan for the reserved Distributed roots.
        if local_reservation and item_ids != list(priorities):
            reserved_ids: set[int] = set()
            for item_id, _, settings, _ in _iter_worker_candidates(
                services, queue_id=queue_id, user_id=user_id, worker=worker, excluded=excluded, item_ids=priorities
            ):
                if settings.mode == "Distributed":
                    reserved_ids.add(item_id)
                    if len(reserved_ids) == local_reservation:
                        break
            excluded = excluded | reserved_ids
            local_reservation = 0
            if distributed is not None:
                distributed.update(reserved_ids)

    reserved = 0
    for item_id in item_ids:
        if item_id in excluded:
            continue
        candidate = _queue_item_for_scan(services, item_id)
        if candidate is None:
            continue
        settings = _settings_for_remote_claim(candidate)
        if settings is None:
            continue
        job_worker = _matching_worker(settings, worker)
        if job_worker is None:
            continue
        # Preserve the earliest eligible Distributed work for the idle Local GPUs.
        # Remote Only remains remote-only and never participates in this reservation.
        if settings.mode == "Distributed":
            if distributed is not None:
                distributed.add(item_id)
            if reserved < local_reservation:
                reserved += 1
                continue
        yield item_id, candidate, settings, job_worker


def _ordered_root_ids(priorities: dict[int, int], turns: dict[int, int]) -> list[int]:
    # A fresh root's item ID is its insertion position. A consumed turn moves
    # behind the existing backlog; insertion order resolves retries at the same
    # boundary. Only attempted live roots require history, not ordinary backlog.
    if not turns:
        return list(priorities)
    retry_rank = {item_id: rank for rank, item_id in enumerate(turns, 1)}
    return sorted(
        priorities,
        key=lambda item_id: (-priorities[item_id], turns.get(item_id, item_id), retry_rank.get(item_id, 0)),
    )


def _claim_for_worker(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    worker: WorkerSpec,
    excluded: set[int],
    local_reservation: int = 0,
    turns: dict[int, int] | None = None,
    active_item_ids: Collection[int] = (),
    expected_item_id: int | None = None,
) -> tuple[Any, PoolSettings, WorkerSpec] | None:
    from invokeai.app.services.session_processor.session_processor_default import storage_maintenance_claim_guard

    if _queue_is_paused(services):
        return None
    queue = services.session_queue
    priorities = _queue_root_priorities(services, queue_id=queue_id, user_id=user_id, statuses=("pending", "waiting"))
    if turns is None:
        turns = {}
    for item_id in tuple(turns):
        if item_id not in priorities and item_id not in active_item_ids:
            del turns[item_id]

    for item_id, candidate, settings, job_worker in _iter_worker_candidates(
        services,
        queue_id=queue_id,
        user_id=user_id,
        worker=worker,
        excluded=excluded,
        item_ids=priorities,
        turns=turns,
        local_reservation=local_reservation,
    ):
        if expected_item_id is not None and item_id != expected_item_id:
            # The lane won its host slot with a job that is no longer its next one.
            return None

        # Share the native claim boundary, not a second remote maintenance lock.
        # Keep graph inspection and network work outside this nonblocking guard.
        claim_error: Exception | None = None
        sequence = getattr(candidate, "status_sequence", None) or 0
        device = f"remote:{job_worker.name}"
        with storage_maintenance_claim_guard(services) as allowed:
            if not allowed or _queue_is_paused(services):
                return None

            # A local lane may claim, suspend and resume the item while this lane
            # inspects it. Compare the status sequence as well as the status so
            # an old, fresh snapshot cannot claim a resumed primary session.
            try:
                claimed = queue.transition_queue_item_if_status(
                    item_id,
                    "in_progress",
                    (candidate.status,),
                    device=device,
                    queue_item=candidate,
                    expected_status_sequence=sequence,
                )
            except Exception as exc:
                claim_error = exc
                claimed = None
        if claim_error is not None:
            # Release the maintenance guard before retrying database reads.
            # The caller still holds the pool's claim guard, so another remote
            # lane cannot acquire or abandon this same ownership transition.
            _settle_unacknowledged_claim(
                services, item_id, queue_id=queue_id, user_id=user_id, device=device, sequence=sequence + 1
            )
            raise _RemoteQueueRecoveryError(f"Could not claim remote queue item {item_id}") from claim_error
        if claimed is not None:
            # A confirmed guarded claim consumes one opportunity. Keep the
            # boundary monotonic even when higher-ID roots were deleted.
            boundary = max(max(priorities), max(turns.values(), default=0))
            turns.pop(item_id, None)
            turns[item_id] = boundary
            return claimed, settings, job_worker
    return None


def _has_eligible_item(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    worker: WorkerSpec,
    excluded: set[int] | None = None,
    head: list[tuple[int, int]] | None = None,
    turns: dict[int, int] | None = None,
    local_reservation: int = 0,
    distributed: set[int] | None = None,
) -> bool:
    """Whether a root is ready. ``head`` receives the priority and item ID of the one a claim would take now."""
    excluded = excluded or set()
    found = next(
        _iter_worker_candidates(
            services,
            queue_id=queue_id,
            user_id=user_id,
            worker=worker,
            excluded=excluded,
            turns=turns,
            local_reservation=local_reservation,
            distributed=distributed,
        ),
        None,
    )
    if found is None:
        # Work reserved for Local workers still keeps the lane ready.
        return bool(local_reservation) and _has_eligible_item(
            services, queue_id=queue_id, user_id=user_id, worker=worker, excluded=excluded
        )
    if head is not None:
        item_id, candidate, _, _ = found
        head.append((getattr(candidate, "priority", 0), item_id))
    return True


def _settle_remote_claim(
    services: Any,
    queue_item: Any,
    target: Literal["pending", "waiting", "failed"],
    *,
    error_type: str | None = None,
    error_message: str | None = None,
) -> bool:
    """Confirm an error settlement without releasing or replaying the active claim.

    A write may fail before commit or after the database has accepted it. Keep
    the original ownership fence even if the queue service mutates its snapshot
    before raising. Only retry the same claim; a newer execution owns its state.
    """
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    queue = services.session_queue
    item_id = int(queue_item.item_id)
    sequence = getattr(queue_item, "status_sequence", None) or 0
    queue_id = getattr(queue_item, "queue_id", None)
    user_id = getattr(queue_item, "user_id", None)
    device = getattr(queue_item, "device", None)
    delay = _DEFERRED_LANE_RETRY_SECONDS
    recovering = False
    while not recovering or not _remote_shutdown_requested(services):
        try:
            if recovering:
                queue_item = queue.get_queue_item(item_id)
                if queue_item.queue_id != queue_id or queue_item.user_id != user_id:
                    return False
                current_sequence = queue_item.status_sequence or 0
                if queue_item.status == target and current_sequence == sequence + 1:
                    # A committed requeue still needs its normal handoff/wakeup.
                    return True
                if queue_item.status != "in_progress" or current_sequence != sequence or queue_item.device != device:
                    return False
            return (
                queue.transition_queue_item_if_status(
                    item_id,
                    target,
                    ("in_progress",),
                    queue_item=queue_item,
                    expected_status_sequence=sequence,
                    error_type=error_type,
                    error_message=error_message,
                    error_traceback="" if target == "failed" else None,
                )
                is not None
            )
        except SessionQueueItemNotFoundError:
            return False
        except Exception:
            if not recovering:
                services.logger.warning(
                    f"Remote Workers: could not confirm {target} settlement for item {item_id}; "
                    "reconciling persisted ownership before releasing the lane"
                )
            recovering = True
            # Reuse this bounded lane, not another scheduler or execution.
            # Do not hold the pool claim guard during database recovery.
            if not _remote_shutdown_requested(services):
                time.sleep(delay)
                delay = min(delay * 2, 2.0)
    return False


def _requeue(services: Any, queue_item: Any, settings: PoolSettings, reason: str) -> bool:
    item_id = int(queue_item.item_id)
    target = "waiting" if settings.mode == "Remote Only" else "pending"
    if _settle_remote_claim(services, queue_item, target):
        services.logger.warning(f"Remote Workers: returned local item {item_id} to {target}: {reason}")
        return True
    return False


def _is_remote_oom_error(errors: Any) -> bool:
    """Return True only for clear remote device-memory exhaustion failures."""
    try:
        detail = json.dumps(errors, ensure_ascii=False).casefold()
    except Exception:
        detail = str(errors).casefold()
    return "outofmemoryerror" in detail or "cuda out of memory" in detail or "would exceed allowed memory" in detail


def _fail_remote_oom(services: Any, queue_item: Any, worker: WorkerSpec, errors: Any) -> None:
    item_id = int(queue_item.item_id)
    if _status(services, item_id) not in {"in_progress", "waiting", "pending"}:
        return

    detail = json.dumps(errors, ensure_ascii=False)[:4000]
    services.session_queue.fail_queue_item(
        item_id=item_id,
        error_type="OutOfMemoryError",
        error_message=f"{worker.name} ran out of memory: {detail}",
        error_traceback="",
    )
    services.logger.warning(
        f"Remote Workers [{worker.name}]: remote item failed with an out-of-memory error; "
        f"marked local item {item_id} failed instead of requeueing it"
    )


def _event_item(queue_item: Any, invocation: Any) -> Any:
    item = queue_item.model_copy(deep=True)
    invocation_id = str(invocation.id)
    item.session.prepared_source_mapping.setdefault(invocation_id, invocation_id)
    return item


def _emit_started(services: Any, queue_item: Any, invocation: Any, worker: WorkerSpec) -> Any:
    item = _event_item(queue_item, invocation)
    services.events.emit_invocation_started(queue_item=item, invocation=invocation)
    services.events.emit_invocation_progress(
        queue_item=item,
        invocation=invocation,
        message=f"{worker.name} · Preparing",
        percentage=None,
        image=None,
    )
    return item


def _emit_progress(
    services: Any,
    queue_item: Any,
    invocation: Any,
    worker: WorkerSpec,
    *,
    message: str,
    percentage: float | None = None,
    image: Any = None,
    revision: int | None = None,
) -> None:
    safe = str(message or "Rendering").replace("\n", " ").strip()
    services.events.emit_invocation_progress(
        queue_item=queue_item,
        invocation=invocation,
        message=f"{worker.name} · {safe}",
        percentage=percentage,
        image=image,
        revision=revision,
    )


def _emit_result(
    services: Any,
    queue_item: Any,
    event_item: Any,
    invocation: Any,
    source_id: str,
    output: Any,
) -> None:
    synthetic_id = str(uuid.uuid4())
    synthetic = invocation.model_copy(update={"id": synthetic_id})
    source_id = str(source_id or invocation.id)

    # Keep the latest output at its source ID for destination-filtered history.
    # Preserve earlier outputs under synthetic result keys without adding them to
    # prepared_source_mapping, whose keys must exist in execution_graph.
    previous = queue_item.session.results.get(source_id)
    if previous is not None:
        queue_item.session.results[synthetic_id] = previous
    queue_item.session.results[source_id] = output

    # Map synthetic invocation IDs only on the event copy, not the persisted session.
    event_item.session.prepared_source_mapping[synthetic_id] = source_id
    event_item.session.results[synthetic_id] = output

    try:
        services.events.emit_invocation_started(queue_item=event_item, invocation=synthetic)
        services.events.emit_invocation_complete(queue_item=event_item, invocation=synthetic, output=output)
    except Exception as exc:
        services.logger.warning(
            f"Remote Workers: could not publish result notification for local item {queue_item.item_id}: {exc}"
        )


def _persist_remote_results(
    services: Any,
    queue_item: Any,
    worker: WorkerSpec,
    *,
    phase: str,
) -> bool:
    try:
        services.session_queue.save_queue_item_session(int(queue_item.item_id), queue_item.session)
    except Exception as exc:
        services.logger.warning(
            f"Remote Workers [{worker.name}]: could not persist imported result history "
            f"for item {queue_item.item_id} ({phase}): {exc}"
        )
        return False
    return True


def _capture_local_output_boards(graph: dict[str, Any]) -> dict[str, str]:
    """Keep visible output board assignments on the primary, indexed by source node."""
    boards: dict[str, str] = {}
    for node_id, node in graph["nodes"].items():
        if not isinstance(node, dict) or node.get("is_intermediate") is not False:
            continue
        board = node.get("board")
        value = board.get("board_id") or board.get("id") if isinstance(board, dict) else None
        if not isinstance(value, str) or not value.strip():
            value = node.get("board_id")
        if isinstance(value, str) and value.strip() and value.strip().lower() != "none":
            boards[node_id] = value.strip()
    return boards


def _build_remote_graph(
    queue_item: Any,
    settings: PoolSettings,
    services: Any,
) -> tuple[dict[str, Any], dict[str, str]]:
    from invokeai.app.invocations.remote_worker.model_transfer import enrich_model_identifier_hashes
    from invokeai.app.invocations.remote_worker.remote_nodes import (
        _disable_graph_cache,
        _strip_helper_nodes,
        _strip_remote_board_assignments,
    )

    try:
        dumped = queue_item.model_dump(mode="json")
        source_graph = dumped["session"]["graph"]
    except Exception as exc:
        raise RemoteInvokeError("Could not read executable graph from queue item") from exc

    if not isinstance(source_graph, dict) or not isinstance(source_graph.get("nodes"), dict):
        raise RemoteInvokeError("Queue item did not contain a usable executable graph")

    if _has_saved_workflow_call(source_graph["nodes"]):
        raise RemoteWorkerConfigurationError(_SAVED_WORKFLOW_REMOTE_ONLY_ERROR)

    remote_graph = deepcopy(source_graph)
    remote_graph["id"] = str(uuid.uuid4())

    output_boards = _capture_local_output_boards(source_graph) if settings.result_destination == "gallery" else {}
    _strip_helper_nodes(remote_graph)
    _strip_remote_board_assignments(remote_graph)
    _disable_graph_cache(remote_graph)
    enrich_model_identifier_hashes(remote_graph, services)

    return remote_graph, output_boards


def _build_context(services: Any, queue_item: Any, invocation: Any):
    item_id = int(queue_item.item_id)

    def canceled() -> bool:
        return _status(services, item_id) in {"canceled", "cancelled", "failed", "completed"}

    return build_invocation_context(
        services=services,
        data=InvocationContextData(
            queue_item=queue_item,
            invocation=invocation,
            source_invocation_id=invocation.id,
        ),
        is_canceled=canceled,
    )


def _cleanup_remote_inputs(
    client: Any,
    services: Any,
    settings: PoolSettings,
    image_names: Collection[str],
    video_names: Collection[str],
    *,
    reason: str,
) -> None:
    if settings.keep_remote_copies or (not image_names and not video_names):
        return

    from invokeai.app.invocations.remote_worker.remote_media import cleanup_remote_media

    cleanup_remote_media(
        client=client,
        image_names=list(dict.fromkeys(image_names)),
        video_names=list(dict.fromkeys(video_names)),
        services=services,
        reason=reason,
    )


def _cancel_if_owner_revoked(services: Any, queue_item: Any) -> bool:
    from invokeai.app.services.session_processor.session_processor_default import queue_owner_is_active

    if queue_owner_is_active(services, queue_item):
        return False
    services.logger.warning(f"Remote Workers: canceling item {queue_item.item_id}; owner is not authorized to execute")
    services.session_queue.cancel_queue_item(int(queue_item.item_id))
    return True


def _dispatch_remote(
    services: Any,
    queue_item: Any,
    invocation: Any,
    settings: PoolSettings,
    worker: WorkerSpec,
    *,
    idempotency_key: str | None = None,
) -> tuple[Any, int, dict[str, str], dict[str, str], dict[str, str]]:
    from invokeai.app.invocations.remote_worker.model_transfer import resolve_local_model_file
    from invokeai.app.invocations.remote_worker.remote_nodes import (
        _graph_media_references,
        _remote_model_matches_local,
        _transfer_missing_model_to_remote,
        _transfer_source_images_to_remote,
        _transfer_source_videos_to_remote,
    )

    context = _build_context(services, queue_item, invocation)
    graph, output_boards = _build_remote_graph(queue_item, settings, services)
    client = _authorized_remote_client(services, worker.url, str(queue_item.user_id))

    # Probe reachability/authentication before expensive preparation.
    client.get_current_item()

    missing_handler = None
    if settings.auto_transfer_missing_models:

        def missing_handler(identifier: dict[str, Any]) -> None:
            # Preserve the saved user preference, but classify a missing model
            # blocked by administrator policy just like a missing model with
            # the user transfer toggle off. Existing models never reach here.
            try:
                require_remote_model_transfer_enabled(services.configuration)
            except RemoteModelTransfersDisabledError as exc:
                name = identifier.get("name") or identifier.get("key") or "model"
                raise RemoteModelUnavailableError(f"Required model '{name}' is unavailable. {exc}") from exc
            _transfer_missing_model_to_remote(
                context=context,
                invocation=invocation,
                remote_client=client,
                remote_index=worker.slot,
                identifier=identifier,
                transfer_host=settings.model_transfer_host,
                timeout_seconds=settings.model_transfer_timeout_seconds,
            )

    local_models: dict[str, Any] = {}

    def model_match_validator(identifier: dict[str, Any], candidate: dict[str, Any]) -> bool:
        local_key = str(identifier.get("key") or "")
        model = local_models.get(local_key)
        if model is None:
            model = resolve_local_model_file(context._services, identifier)
            local_models[local_key] = model
        return _remote_model_matches_local(client, model, candidate)

    client.remap_model_identifiers(
        graph,
        missing_model_handler=missing_handler,
        model_match_validator=model_match_validator,
    )

    media_refs = _graph_media_references(graph)
    image_names = [ref[6:] for ref in media_refs if ref.startswith("image:")]
    video_names = [ref[6:] for ref in media_refs if ref.startswith("video:")]
    uploaded_images: dict[str, str] = {}
    uploaded_videos: dict[str, str] = {}

    try:
        if image_names:
            _transfer_source_images_to_remote(
                context=context,
                remote_client=client,
                graph=graph,
                image_names=image_names,
                remote_index=worker.slot,
                uploaded_to_primary=uploaded_images,
            )

        if video_names:
            _transfer_source_videos_to_remote(
                context=context,
                remote_client=client,
                graph=graph,
                video_names=video_names,
                remote_index=worker.slot,
                uploaded_to_primary=uploaded_videos,
            )

        if _cancel_if_owner_revoked(services, queue_item):
            raise RemoteInvokeError("Remote dispatch canceled before enqueue")
        if _remote_shutdown_requested(services) or _status(services, int(queue_item.item_id)) in {
            "canceled",
            "cancelled",
        }:
            raise RemoteInvokeError("Remote dispatch canceled before enqueue")

        origin = str(getattr(queue_item, "origin", "") or "invokeai")
        remote_item_id = client.enqueue_graph(
            graph=graph,
            queue_id="default",
            origin=f"{origin}:remote-worker:{worker.slot}",
            idempotency_key=idempotency_key,
            is_canceled=lambda: (
                _remote_shutdown_requested(services)
                or _status(services, int(queue_item.item_id)) != "in_progress"
                or _cancel_if_owner_revoked(services, queue_item)
            ),
        )
    except RemoteEnqueueUncertainError:
        # The worker may already be executing and still need these inputs.
        raise
    except Exception:
        _cleanup_remote_inputs(
            client,
            services,
            settings,
            uploaded_images,
            uploaded_videos,
            reason="remote dispatch failed before queueing",
        )
        raise

    return client, int(remote_item_id), output_boards, uploaded_images, uploaded_videos


def _completed_remote_session(item: Any) -> dict[str, Any] | None:
    """Accept only an identified completed queue item with its own readable session."""
    if not isinstance(item, dict):
        return None
    session = item.get("session")
    if (
        item.get("status") != "completed"
        or type(item.get("item_id")) is not int
        or item["item_id"] <= 0
        or any(
            not isinstance(item.get(key), str) or not item[key]
            for key in ("session_id", "user_id", "queue_id", "batch_id")
        )
        or not isinstance(session, dict)
        or session.get("id") != item["session_id"]
        or not isinstance(session.get("results"), dict)
    ):
        return None
    return session


def _verified_remote_sessions(
    root: dict[str, Any], client: Any, check_verification: Callable[[], None]
) -> dict[str, tuple[dict[str, Any], str | None]]:
    """Follow completed native call history, never the worker's unrelated queue history."""
    session = _completed_remote_session(root)
    if (
        session is None
        or root.get("parent_item_id") is not None
        or root.get("root_item_id") not in (None, root["item_id"])
    ):
        raise RemoteInvokeError("Could not verify the completed remote queue session")

    verified: dict[str, tuple[dict[str, Any], str | None]] = {root["session_id"]: (session, None)}
    visited = {root["item_id"]}
    pending: list[tuple[dict[str, Any], dict[str, Any], str | None, int]] = [(root, session, None, 0)]
    while pending:
        check_verification()
        parent, parent_session, primary_call, parent_depth = pending.pop()
        history = parent_session.get("workflow_call_history", [])
        graph = parent_session.get("graph", {})
        nodes = graph.get("nodes", {}) if isinstance(graph, dict) else {}
        if not isinstance(history, list):
            raise RemoteInvokeError("Invalid remote workflow call history")
        for call in history:
            check_verification()
            if not isinstance(call, dict) or call.get("status") != "completed":
                continue
            ids = call.get("child_item_ids", [])
            sessions = call.get("child_session_ids", [])
            completed_ids = call.get("completed_child_item_ids", [])
            source_id = call.get("source_call_node_id")
            call_id = call.get("id")
            depth = parent_depth + 1
            if not ids:
                # A legacy in-process child has no independently verifiable queue item.
                continue
            if (
                not isinstance(ids, list)
                or not isinstance(sessions, list)
                or len(ids) != len(sessions)
                or not isinstance(completed_ids, list)
                or len(completed_ids) != len(ids)
                or any(type(item_id) is not int for item_id in completed_ids)
                or not isinstance(source_id, str)
                or not source_id
                or not isinstance(nodes, dict)
                or source_id not in nodes
                or not isinstance(call_id, str)
                or not call_id
                or call.get("parent_session_id") != parent["session_id"]
                or call.get("depth") != depth
            ):
                raise RemoteInvokeError("Invalid completed remote workflow call relationship")
            completed_id_set = set(completed_ids)
            for child_id, child_session_id in zip(ids, sessions, strict=True):
                if (
                    type(child_id) is not int
                    or child_id <= 0
                    or child_id in visited
                    or child_id not in completed_id_set
                    or not isinstance(child_session_id, str)
                    or not child_session_id
                    or child_session_id in verified
                ):
                    raise RemoteInvokeError("Invalid completed remote child identity")
                check_verification()
                child = client.get_item(child_id, root["queue_id"])
                check_verification()
                child_session = _completed_remote_session(child)
                if (
                    child_session is None
                    or child.get("item_id") != child_id
                    or child.get("session_id") != child_session_id
                    or child.get("parent_item_id") != parent["item_id"]
                    or child.get("parent_session_id") != parent["session_id"]
                    or child.get("root_item_id") != root["item_id"]
                    or child.get("workflow_call_id") != call_id
                    or child.get("workflow_call_depth") != depth
                    or any(child.get(key) != root[key] for key in ("user_id", "queue_id", "batch_id"))
                ):
                    raise RemoteInvokeError("Could not verify a completed remote child workflow")
                visited.add(child_id)
                # Attribute a returned child output to the root call site, not a colliding child node ID.
                root_call = primary_call or source_id
                verified[child_session_id] = (child_session, root_call)
                pending.append((child, child_session, root_call, depth))
    return verified


def _remote_media_producers(session: dict[str, Any], media: str) -> dict[tuple[str, str], str]:
    """Index names by the prepared node that actually returned them in this session."""
    mapping = session.get("prepared_source_mapping", {})
    graph = session.get("graph", {})
    nodes = graph.get("nodes", {}) if isinstance(graph, dict) else {}
    results = session.get("results", {})
    if not isinstance(mapping, dict) or not isinstance(nodes, dict) or not isinstance(results, dict):
        return {}
    producers: dict[tuple[str, str], str] = {}
    for node_id, output in results.items():
        source_id = mapping.get(node_id, node_id)
        if isinstance(source_id, str) and source_id in nodes:
            for name in RemoteInvokeClient.media_names_from_output(output, media):
                producers[(node_id, name)] = source_id
    return producers


def _verified_media_source(
    name: str, dto: Any, producers: dict[str, dict[tuple[str, str], str]]
) -> tuple[str, str] | None:
    if not isinstance(dto, dict):
        return None
    session_id, node_id = dto.get("session_id"), dto.get("node_id")
    if not isinstance(session_id, str) or not isinstance(node_id, str):
        return None
    source_id = producers.get(session_id, {}).get((node_id, name))
    return (session_id, source_id) if source_id is not None else None


def _select_remote_media(
    names: list[str],
    get_dto: Callable[[str], dict[str, Any]],
    sessions: dict[str, tuple[dict[str, Any], str | None]],
    output_boards: dict[str, str],
    *,
    media: str,
    canvas: bool,
    check_canceled: Callable[[], None],
    input_names: Collection[str],
) -> list[tuple[str, str, str]]:
    """Select only verified generated outputs; input references are not new output media."""
    producers = {}
    for session_id, (session, _) in sessions.items():
        check_canceled()
        producers[session_id] = _remote_media_producers(session, media)
    selected: list[tuple[str, str, str]] = []
    last: tuple[str, str, str] | None = None
    transferred_inputs = set(input_names)
    root_names = set(names)
    # Gallery imports include unreturned child saves; Canvas retains its explicit
    # root result selection, including child media returned to the parent.
    candidates = dict.fromkeys(names)
    if not canvas:
        for session_id, (_, primary_call) in sessions.items():
            check_canceled()
            if primary_call is not None:
                candidates.update(dict.fromkeys(name for _, name in producers[session_id]))
    for name in candidates:
        check_canceled()
        # An explicitly transferred input is a reference, not a newly generated output.
        if name in transferred_inputs:
            continue
        dto = get_dto(name)
        check_canceled()
        provenance = _verified_media_source(name, dto, producers)
        if provenance is None:
            # Unreturned child results can contain references to pre-existing worker media.
            # They are not Gallery side effects; never download them. Root results and
            # purported outputs of verified sessions retain strict provenance validation.
            if (
                name not in root_names
                and isinstance(dto, dict)
                and "session_id" in dto
                and (dto["session_id"] is None or isinstance(dto["session_id"], str))
                and dto["session_id"] not in sessions
                and type(dto.get("is_intermediate")) is bool
            ):
                continue
            raise RemoteInvokeError(f"Cannot import unverified remote {media} output")
        session_id, source_id = provenance
        _, primary_call = sessions[session_id]
        # Only the primary graph's own producer can name a primary destination board.
        board_id = output_boards.get(source_id, "") if primary_call is None else ""
        candidate = (name, primary_call or source_id, board_id)
        if dto.get("is_intermediate") is False:
            selected.append(candidate)
        elif dto.get("is_intermediate") is True:
            last = candidate
        else:
            raise RemoteInvokeError(f"Cannot determine whether remote {media} output is intermediate")
    if canvas and not selected and last is not None:
        selected.append(last)
    return selected


class _RemoteImportCanceled(Exception):
    pass


def _check_import_canceled(services: Any, queue_item: Any) -> None:
    if _status(services, int(queue_item.item_id)) in {"canceled", "cancelled"}:
        raise _RemoteImportCanceled


def _import_completed(
    services: Any,
    queue_item: Any,
    invocation: Any,
    settings: PoolSettings,
    client: Any,
    completed_item: dict[str, Any],
    output_boards: dict[str, str],
    imported: tuple[list[Any], list[Any]] | None = None,
    input_images: dict[str, str] | None = None,
    input_videos: dict[str, str] | None = None,
) -> tuple[list[Any], list[Any]]:
    from invokeai.app.invocations.remote_worker.remote_media import save_local_image, save_local_video
    from invokeai.app.invocations.remote_worker.remote_nodes import restore_primary_input_metadata

    input_images = input_images or {}
    input_videos = input_videos or {}

    def check_canceled() -> None:
        _check_import_canceled(services, queue_item)

    check_canceled()
    canvas = settings.result_destination == "canvas"
    # Queue admission limits concurrent outstanding work, not the total number of
    # completed descendants. Bound verification by the configured remote timeout
    # instead of rejecting a valid workflow after an arbitrary child count.
    verification_deadline = time.monotonic() + settings.timeout_seconds

    def check_verification() -> None:
        check_canceled()
        if time.monotonic() >= verification_deadline:
            raise RemoteInvokeError("Timed out verifying completed remote workflow outputs")

    sessions = _verified_remote_sessions(completed_item, client, check_verification)
    images = _select_remote_media(
        client.extract_image_names(completed_item),
        client.get_image_dto,
        sessions,
        output_boards,
        media="image",
        canvas=canvas,
        check_canceled=check_verification,
        input_names=input_images,
    )
    videos = _select_remote_media(
        client.extract_video_names(completed_item),
        client.get_video_dto,
        sessions,
        output_boards,
        media="video",
        canvas=canvas,
        check_canceled=check_verification,
        input_names=input_videos,
    )

    if not images and not videos:
        raise RemoteInvokeError("Remote render completed without an importable image or video output")

    image_dtos, video_dtos = imported if imported is not None else ([], [])

    for remote_name, source_id, board_id in images:
        _check_import_canceled(services, queue_item)
        image_metadata = restore_primary_input_metadata(
            client.get_image_metadata(remote_name), input_images, input_videos
        )
        image = client.download_image(remote_name)
        _check_import_canceled(services, queue_item)
        image_dtos.append(
            save_local_image(
                services=services,
                queue_item=queue_item,
                invocation=invocation,
                image=image,
                metadata=image_metadata,
                board_id=board_id,
                result_destination=settings.result_destination,
                source_node_id=source_id,
            )
        )

    for remote_name, source_id, board_id in videos:
        _check_import_canceled(services, queue_item)
        video_metadata = restore_primary_input_metadata(
            client.get_video_metadata(remote_name), input_images, input_videos
        )
        video_dtos.append(
            save_local_video(
                services=services,
                queue_item=queue_item,
                invocation=invocation,
                client=client,
                remote_name=remote_name,
                check_canceled=lambda: _check_import_canceled(services, queue_item),
                metadata=video_metadata,
                board_id=board_id,
                result_destination=settings.result_destination,
                source_node_id=source_id,
            )
        )

    _check_import_canceled(services, queue_item)
    return image_dtos, video_dtos


def _cleanup_completed_remote_media(
    services: Any, settings: PoolSettings, client: Any, completed_item: dict[str, Any]
) -> None:
    """Delete only proven root-generated media; keep child and referenced media on the worker."""
    if settings.keep_remote_copies:
        return
    session = _completed_remote_session(completed_item)
    if (
        session is None
        or completed_item.get("parent_item_id") is not None
        or completed_item.get("root_item_id") not in (None, completed_item["item_id"])
    ):
        return

    from invokeai.app.invocations.remote_worker.remote_media import cleanup_remote_media

    def owned_names(names: list[str], get_dto: Any, media: str) -> list[str]:
        producers = {completed_item["session_id"]: _remote_media_producers(session, media)}
        owned: list[str] = []
        for name in names:
            try:
                dto = get_dto(name)
            except Exception as exc:
                services.logger.warning(f"Remote Workers: could not verify media session for {name}: {exc}")
                continue
            if _verified_media_source(name, dto, producers) is not None:
                owned.append(name)
        return owned

    cleanup_remote_media(
        client=client,
        image_names=owned_names(client.extract_image_names(completed_item), client.get_image_dto, "image"),
        video_names=owned_names(client.extract_video_names(completed_item), client.get_video_dto, "video"),
        services=services,
        reason="local completion confirmed",
    )


def _read_result_settlement_status(services: Any, item_id: int, worker: WorkerSpec) -> str:
    """Retry temporary status-read failures without repeating execution."""
    for attempt in range(3):
        status = _status(services, item_id)
        if status:
            return status
        if attempt < 2:
            time.sleep(0.25 * (attempt + 1))

    services.logger.error(
        f"Remote Workers [{worker.name}]: could not read settlement status "
        f"for item {item_id}; manual recovery may be required. "
        "Remote output cleanup skipped."
    )
    return ""


def _fail_imported_result_settlement(services: Any, queue_item: Any, worker: WorkerSpec, message: str) -> str:
    """Settle executed work without sending it back to another renderer."""
    item_id = int(queue_item.item_id)
    last_error: Exception | None = None

    for attempt in range(3):
        status = _status(services, item_id)

        if status and status != "in_progress":
            return "canceled" if status == "cancelled" else status

        if status == "in_progress":
            try:
                settled = services.session_queue.fail_queue_item(
                    item_id=item_id,
                    error_type="RemoteInvokeError",
                    error_message=message,
                    error_traceback="",
                )
                return str(settled.status)
            except Exception as exc:
                last_error = exc

        if attempt < 2:
            time.sleep(0.25 * (attempt + 1))

    # A database write may have committed before its caller
    # observed an exception. Check the persisted status again.
    status = _status(services, item_id)

    if status and status != "in_progress":
        return "canceled" if status == "cancelled" else status

    services.logger.error(
        f"Remote Workers [{worker.name}]: could not record result "
        f"settlement failure for item {item_id} after three attempts; "
        f"manual recovery required. Remote output cleanup skipped: "
        f"{last_error or 'Queue status unavailable'}"
    )
    return status


def _cancel_remote(
    client: Any,
    remote_item_id: int,
    services: Any,
    worker: WorkerSpec,
) -> dict[str, Any] | None:
    try:
        client.cancel_queue_item(remote_item_id, "default")
    except Exception as exc:
        services.logger.warning(f"Remote Workers [{worker.name}]: cancellation request failed: {exc}")

    for _ in range(61):
        try:
            item = client.get_item(remote_item_id, "default")
        except Exception:
            return None

        status = str(item.get("status") or "").lower()
        if status in {"completed", "canceled", "cancelled", "failed"}:
            if status in {"canceled", "cancelled"}:
                try:
                    client.delete_queue_item(remote_item_id, "default")
                except Exception as exc:
                    services.logger.warning(
                        f"Remote Workers [{worker.name}]: could not delete canceled remote queue item "
                        f"{remote_item_id}: {exc}"
                    )
            return item

        time.sleep(0.5)

    return None


def _acknowledge_remote_enqueue(
    services: Any,
    client: Any,
    worker: WorkerSpec,
    remote_item_id: int,
    idempotency_key: str,
) -> None:
    """Acknowledge confirmed admission independently of result settlement."""
    for attempt in range(3):
        try:
            client.acknowledge_enqueue(idempotency_key, "default")
            return
        except Exception as exc:
            if attempt == 2:
                services.logger.warning(
                    f"Remote Workers [{worker.name}]: could not acknowledge "
                    f"enqueue receipt for remote item {remote_item_id} "
                    f"after three attempts; dispatch key={idempotency_key}. "
                    f"Execution will continue, but receipt capacity may remain occupied: {exc}"
                )
                return

        time.sleep(0.25 * (attempt + 1))


def _run_remote_job(
    services: Any,
    queue_item: Any,
    settings: PoolSettings,
    worker: WorkerSpec,
) -> str:
    if _cancel_if_owner_revoked(services, queue_item):
        return "canceled"

    invocation = _helper_for_queue_item(queue_item)
    if invocation is None:
        raise RemoteInvokeError("Remote worker helper node was not found")

    idempotency_key = f"remote-worker:{uuid.uuid4().hex}"
    client, remote_item_id, output_boards, input_images, input_videos = _dispatch_remote(
        services,
        queue_item,
        invocation,
        settings,
        worker,
        idempotency_key=idempotency_key,
    )

    # Admission, not the first progress event, is the replay-safety boundary.
    # A remote may have executed a save before the first status poll returns.
    try:
        return _monitor_admitted_remote_job(
            services,
            queue_item,
            settings,
            worker,
            invocation,
            client,
            remote_item_id,
            output_boards,
            input_images,
            input_videos,
            idempotency_key,
        )
    except (RemoteExecutionFailedError, RemoteOutcomeUncertainError, RemoteOwnerRevokedError):
        raise
    except Exception as exc:
        # An exception at any post-admission boundary must never be interpreted
        # as an admission rejection (including HTTP errors during monitoring).
        raise RemoteOutcomeUncertainError(
            f"Remote item {remote_item_id} was accepted but its outcome could not be settled: {exc}. "
            "Check the worker before explicitly retrying."
        ) from exc


def _monitor_admitted_remote_job(
    services: Any,
    queue_item: Any,
    settings: PoolSettings,
    worker: WorkerSpec,
    invocation: Any,
    client: Any,
    remote_item_id: int,
    output_boards: dict[str, str],
    input_images: dict[str, str],
    input_videos: dict[str, str],
    idempotency_key: str,
) -> str:
    _acknowledge_remote_enqueue(services, client, worker, remote_item_id, idempotency_key)

    try:
        event_item = _emit_started(services, queue_item, invocation, worker)
    except Exception as exc:
        services.logger.warning(
            f"Remote Workers [{worker.name}]: could not publish start "
            f"notification for remote item {remote_item_id}: {exc}"
        )
        try:
            event_item = _event_item(queue_item, invocation)
        except Exception as context_exc:
            raise RemoteOutcomeUncertainError(
                f"Remote item {remote_item_id} was accepted, but its local "
                "event context could not be constructed. "
                "Check the worker before retrying."
            ) from context_exc

    def publish_render_progress(**kwargs: Any) -> None:
        try:
            _emit_progress(services, event_item, invocation, worker, **kwargs)
        except Exception as exc:
            services.logger.warning(
                f"Remote Workers [{worker.name}]: could not publish progress for remote item {remote_item_id}: {exc}"
            )

    services.logger.info(
        f"Remote Workers [{worker.name}]: local item {queue_item.item_id} -> remote item {remote_item_id}"
    )

    started = time.monotonic()
    last_signature: tuple[Any, Any, Any] | None = None
    last_network_log = 0.0

    while True:
        local_status = _status(services, int(queue_item.item_id))
        if local_status in {"canceled", "cancelled"}:
            remote_stopped = _cancel_remote(client, remote_item_id, services, worker)
            if remote_stopped:
                _cleanup_remote_inputs(
                    client,
                    services,
                    settings,
                    input_images,
                    input_videos,
                    reason="remote job canceled",
                )
            return "canceled"

        if time.monotonic() - started > settings.timeout_seconds:
            remote_stopped = _cancel_remote(client, remote_item_id, services, worker)
            if remote_stopped and str(remote_stopped.get("status") or "").lower() == "completed":
                # Completion won the cancellation race.
                # Import the existing result instead of regenerating it.
                item = remote_stopped
            else:
                if remote_stopped:
                    _cleanup_remote_inputs(
                        client,
                        services,
                        settings,
                        input_images,
                        input_videos,
                        reason="remote job timed out",
                    )
                else:
                    raise RemoteOutcomeUncertainError(
                        f"{worker.name} remote item {remote_item_id} timed out "
                        f"after {settings.timeout_seconds:g}s, but cancellation "
                        "could not be confirmed. Check the worker before retrying."
                    )
                raise RemoteExecutionFailedError(
                    f"{worker.name} remote item {remote_item_id} timed out after {settings.timeout_seconds:g}s. "
                    "Execution may have produced side effects; explicit retry required."
                )
        else:
            try:
                item = client.get_item(remote_item_id, "default")
            except Exception as exc:
                now = time.monotonic()
                if now - last_network_log >= 10:
                    services.logger.warning(
                        f"Remote Workers [{worker.name}]: temporarily unavailable while monitoring "
                        f"item {remote_item_id}; will retry: {exc}"
                    )
                    last_network_log = now
                time.sleep(settings.poll_interval_seconds)
                continue

        remote_status = str(item.get("status") or "").lower()

        if remote_status == "completed":

            def fail_completed_result(message: str) -> str:
                return _fail_imported_result_settlement(services, queue_item, worker, message)

            imported: tuple[list[Any], list[Any]] = ([], [])
            import_error: str | None = None
            try:
                if _cancel_if_owner_revoked(services, queue_item):
                    return "canceled"
                image_dtos, video_dtos = _import_completed(
                    services,
                    queue_item,
                    invocation,
                    settings,
                    client,
                    item,
                    output_boards,
                    imported,
                    input_images,
                    input_videos,
                )
            except _RemoteImportCanceled:
                return "canceled"
            except Exception as exc:
                import_error = (
                    f"Remote render completed but media import failed: {exc}. "
                    "Remote results and any successfully imported media were retained."
                )
                image_dtos, video_dtos = imported
                if not image_dtos and not video_dtos:
                    return fail_completed_result(import_error)
            finally:
                _cleanup_remote_inputs(
                    client,
                    services,
                    settings,
                    input_images,
                    input_videos,
                    reason="remote job completed",
                )

            if _status(services, int(queue_item.item_id)) in {"canceled", "cancelled"}:
                return "canceled"

            try:
                for dto in image_dtos:
                    if _status(services, int(queue_item.item_id)) in {"canceled", "cancelled"}:
                        return "canceled"
                    _emit_result(
                        services,
                        queue_item,
                        event_item,
                        invocation,
                        source_id=str(getattr(dto, "node_id", None) or invocation.id),
                        output=ImageOutput.build(dto),
                    )
                for dto in video_dtos:
                    if _status(services, int(queue_item.item_id)) in {"canceled", "cancelled"}:
                        return "canceled"
                    _emit_result(
                        services,
                        queue_item,
                        event_item,
                        invocation,
                        source_id=str(getattr(dto, "node_id", None) or invocation.id),
                        output=VideoOutput.build(dto),
                    )
            except Exception as exc:
                message = (
                    f"Remote media was imported but result construction failed: {exc}. "
                    "Remote output cleanup was skipped."
                )
                import_error = f"{import_error} {message}" if import_error else message

            item_id = int(queue_item.item_id)
            local_status = _read_result_settlement_status(services, item_id, worker)
            if local_status != "in_progress":
                return "canceled" if local_status == "cancelled" else local_status

            # Completion triggers a frontend history read; persist the results first.
            persisted = _persist_remote_results(services, queue_item, worker, phase="initial write")
            if not persisted and _status(services, item_id) == "in_progress":
                persisted = _persist_remote_results(services, queue_item, worker, phase="retry")

            local_status = _read_result_settlement_status(services, item_id, worker)
            if local_status != "in_progress":
                return "canceled" if local_status == "cancelled" else local_status
            if import_error is not None:
                if not persisted:
                    import_error += " Partial result history could not be saved."
                return fail_completed_result(import_error)

            if not persisted:
                return fail_completed_result(
                    "Remote media was imported but its result history could not be saved. "
                    "Remote output cleanup was skipped.",
                )

            try:
                _emit_progress(
                    services,
                    event_item,
                    invocation,
                    worker,
                    message="Complete",
                    percentage=1.0,
                )
            except Exception as exc:
                services.logger.warning(
                    f"Remote Workers [{worker.name}]: could not publish completion progress for item {item_id}: {exc}"
                )
            try:
                settled = services.session_queue.complete_queue_item(item_id)
            except Exception as exc:
                services.logger.warning(
                    f"Remote Workers [{worker.name}]: could not confirm local completion for item {item_id}: {exc}"
                )
                return fail_completed_result(
                    "Remote media was imported but local completion could not be confirmed. "
                    "Remote output cleanup was skipped.",
                )

            status = str(settled.status)
            if status == "cancelled":
                status = "canceled"
            if status == "completed":
                try:
                    _cleanup_completed_remote_media(services, settings, client, item)
                except Exception as exc:
                    services.logger.warning(f"Remote Workers [{worker.name}]: result cleanup failed: {exc}")
                try:
                    client.delete_queue_item(remote_item_id, "default")
                except Exception as exc:
                    services.logger.warning(
                        f"Remote Workers [{worker.name}]: imported result but could not delete "
                        f"remote queue item {remote_item_id}: {exc}"
                    )
            return status

        if remote_status in {"failed", "canceled", "cancelled"}:
            _cleanup_remote_inputs(
                client,
                services,
                settings,
                input_images,
                input_videos,
                reason=f"remote job ended with status {remote_status}",
            )
            errors = item.get("session", {}).get("errors", {}) if isinstance(item.get("session"), dict) else {}
            if remote_status == "failed" and _is_remote_oom_error(errors):
                _fail_remote_oom(services, queue_item, worker, errors)
            raise RemoteExecutionFailedError(
                f"{worker.name} remote item {remote_item_id} ended with status "
                f"'{remote_status}': {json.dumps(errors)[:2000]}. "
                "Execution may have produced side effects; explicit retry required."
            )

        if remote_status in {"in_progress", "running"}:
            try:
                preview = client.get_progress_preview(remote_item_id, "default")
            except Exception:
                preview = None

            if preview:
                signature = (
                    preview.get("revision"),
                    preview.get("percentage"),
                    preview.get("message"),
                )
                if signature != last_signature:
                    from invokeai.app.invocations.remote_worker.remote_media import progress_image_from_remote

                    try:
                        percentage = float(preview["percentage"]) if preview.get("percentage") is not None else None
                    except (TypeError, ValueError):
                        percentage = None

                    try:
                        revision = int(preview["revision"]) if preview.get("revision") is not None else None
                    except (TypeError, ValueError):
                        revision = None

                    publish_render_progress(
                        message=str(preview.get("message") or "Rendering"),
                        percentage=percentage,
                        image=progress_image_from_remote(preview),
                        revision=revision,
                    )
                    last_signature = signature
            elif last_signature is None:
                publish_render_progress(message="Rendering")

        time.sleep(settings.poll_interval_seconds)


class _RemoteWorkerPool:
    def __init__(self, services: Any, queue_id: str, user_id: str) -> None:
        self.services = services
        self.queue_id = queue_id
        self.user_id = user_id
        self._guard = threading.Lock()
        self._claim_guard = threading.Lock()
        self._stop_event = threading.Event()
        self._active_item_ids: set[int] = set()
        self._retry_turns: dict[int, int] = {}
        self._permanent_failures: dict[int, set[str]] = {}
        self._last_failure_prune: float | None = None
        self._lanes: dict[tuple[str, int], threading.Thread] = {}
        self._capacity_cache: dict[str, tuple[int, float]] = {}
        self._host_slots: dict[str, _RemoteHostSlots] = {}
        self._starting_workers: set[str] = set()
        # Startup and physical lane lifetimes reserve registry ownership.
        # Protected by _POOL_LOCK, not by _guard.
        self._starting = 0

    def _is_stopping(self) -> bool:
        return self._stop_event.is_set() or _remote_shutdown_requested(self.services)

    def _prune_lane_records_locked(self) -> None:
        """Called with _guard held; never remove a running lane."""
        for lane_key, thread in tuple(self._lanes.items()):
            if not thread.is_alive():
                del self._lanes[lane_key]
        live_keys = {key for key, _ in self._lanes}
        for key in tuple(self._host_slots):
            if key not in live_keys:
                del self._host_slots[key]
        now = time.monotonic()
        for key, (_, checked_at) in tuple(self._capacity_cache.items()):
            if key not in live_keys or now - checked_at >= _CAPACITY_CACHE_SECONDS:
                del self._capacity_cache[key]

    def _forget_lane_locked(self, lane_key: tuple[str, int], thread: threading.Thread) -> None:
        """Remove only the expected lane, never a concurrently started replacement."""
        if self._lanes.get(lane_key) is not thread:
            return
        del self._lanes[lane_key]
        if not any(key == lane_key[0] for key, _ in self._lanes):
            self._capacity_cache.pop(lane_key[0], None)
            self._host_slots.pop(lane_key[0], None)

    def _run_registered_lane(self, worker: WorkerSpec, lane_key: tuple[str, int]) -> None:
        # Lane deregistration precedes recovery publication. Keep the existing
        # registry reservation until that handoff and settlement have finished.
        with _POOL_LOCK:
            self._starting += 1
        rescan = False
        try:
            try:
                self._run_lane(worker)
            finally:
                _slot_lock(worker).leave_line()
        except _RemoteQueueRecoveryError as exc:
            rescan = True
            self.services.logger.warning(f"Remote Workers: {exc}; retrying eligible persisted roots")
        finally:
            try:
                with self._guard:
                    self._forget_lane_locked(lane_key, threading.current_thread())
                if rescan:
                    _request_pool_rescan(self.services)
            finally:
                with _POOL_LOCK:
                    self._starting -= 1
                _reclaim_idle_pool(self)

    def _pending_worker_ids(
        self, worker: WorkerSpec, excluded: set[int] | None = None, capacity_wait: bool = False
    ) -> list[int]:
        # Use persisted roots, not just the submission which happened to wake
        # this pool. That submission may be claimed or canceled before retry.
        priorities = _queue_root_priorities(
            self.services, queue_id=self.queue_id, user_id=self.user_id, statuses=("pending", "waiting")
        )
        return [
            item_id
            for item_id, _, _, _ in _iter_worker_candidates(
                self.services,
                queue_id=self.queue_id,
                user_id=self.user_id,
                worker=worker,
                excluded=excluded or set(),
                item_ids=_roots_needing_wakeup(self.services, priorities, _worker_key(worker.url), capacity_wait),
            )
        ]

    def _defer_pending_worker(
        self, worker: WorkerSpec, excluded: set[int] | None = None, *, capacity_wait: bool = False
    ) -> None:
        item_ids = self._pending_worker_ids(worker, excluded, capacity_wait)
        if capacity_wait:
            _defer_worker_lanes(item_ids, self.services, _worker_key(worker.url), capacity_wait=True)
        else:
            _defer_worker_lanes(item_ids, self.services, _worker_key(worker.url))

    def _yield_registered_lane(
        self, worker: WorkerSpec, excluded: set[int], *, retry_item_id: int | None = None
    ) -> None:
        # Serialize the pending snapshot and removal with ensure_workers().
        # Otherwise a concurrent submission can see this lane as live after
        # the snapshot and skip starting its own lane, stranding that job.
        current = threading.current_thread()
        worker_key = _worker_key(worker.url)
        try:
            with self._guard:
                item_ids = self._pending_worker_ids(worker, excluded)
                for lane_key, thread in tuple(self._lanes.items()):
                    if thread is current:
                        self._forget_lane_locked(lane_key, current)
                        break
        finally:
            if retry_item_id is not None:
                # A committed requeue needs its own deadline even if scanning
                # other roots failed. The caller still owns the active claim.
                _defer_worker_lanes([retry_item_id], self.services, worker_key, retry_delay=_ADMISSION_RETRY_SECONDS)
        if item_ids:
            _defer_worker_lanes(item_ids, self.services, worker_key)

    def ensure_workers(self, workers: tuple[WorkerSpec, ...]) -> None:
        with self._guard:
            self._prune_lane_records_locked()
        for worker in workers:
            if self._is_stopping():
                return
            result = self._ensure_worker(worker)
            if result != "ready" and not self._is_stopping():
                if result == "capacity":
                    self._defer_pending_worker(worker, capacity_wait=True)
                else:
                    self._defer_pending_worker(worker)

    def _ensure_worker(self, worker: WorkerSpec) -> Literal["ready", "retry", "capacity"]:
        """Distinguish physical permit contention from other startup retries."""
        key = _worker_key(worker.url)
        with self._guard:
            if self._is_stopping():
                return "ready"
            if key in self._starting_workers:
                return "retry"
            limit = _configured_global_capacity()
            if not any(url == key for url, _ in self._lanes) and (
                not _LANE_THREAD_BUDGET.available(limit) or not _capacity_turn_allows_start(self.services)
            ):
                return "capacity"
            cached = self._capacity_cache.get(key)
            self._starting_workers.add(key)

        try:
            if cached is None or time.monotonic() - cached[1] >= _CAPACITY_CACHE_SECONDS:
                capacity = _configured_remote_capacity(worker, self.user_id, self.services)
                cached = (capacity, time.monotonic())
            else:
                capacity = cached[0]
        except BaseException:
            with self._guard:
                self._starting_workers.discard(key)
            raise

        with self._guard:
            try:
                if self._is_stopping():
                    return "ready"
                self._capacity_cache[key] = cached
                # Share capacity across local users of the same remote URL.
                slots = _slot_lock(worker)
                slots.set_capacity(capacity)
                limit = _configured_global_capacity()
                for lane_number in range(min(capacity, limit)):
                    if self._is_stopping():
                        return "ready"
                    lane_key = (key, lane_number)
                    thread = self._lanes.get(lane_key)
                    if thread is not None and thread.is_alive():
                        continue
                    if not _capacity_turn_allows_start(self.services):
                        return "capacity"
                    thread = threading.Thread(
                        target=self._run_registered_lane,
                        args=(worker, lane_key),
                        daemon=True,
                        name=f"invokeai-remote-pool-{worker.name}-{lane_number + 1}",
                    )
                    self._lanes[lane_key] = thread
                    self._host_slots[key] = slots
                    try:
                        started = _LANE_THREAD_BUDGET.start(thread, _configured_global_capacity())
                    except Exception as exc:
                        self._forget_lane_locked(lane_key, thread)
                        self.services.logger.warning(f"Remote Workers: could not start worker lane: {exc}")
                        # The existing scheduler retries the persisted eligible roots.
                        return "retry"
                    if not started:
                        self._forget_lane_locked(lane_key, thread)
                        return "capacity"
                return "ready"
            finally:
                self._starting_workers.discard(key)
                if not any(url == key for url, _ in self._lanes):
                    self._capacity_cache.pop(key, None)
                    self._host_slots.pop(key, None)

    def _retire_idle_lane(self, worker: WorkerSpec, excluded: set[int] | None = None) -> bool:
        """Retire an idle lane without losing concurrent scheduling requests."""
        current = threading.current_thread()
        with self._guard:
            for lane_key, thread in self._lanes.items():
                if thread is not current:
                    continue
                if _has_eligible_item(
                    self.services,
                    queue_id=self.queue_id,
                    user_id=self.user_id,
                    worker=worker,
                    excluded=excluded,
                ):
                    return False
                self._forget_lane_locked(lane_key, current)
                return True
        return True

    def _prune_permanent_failures(self, *, force: bool = False) -> None:
        """Remove settled failure records with _claim_guard held."""
        if not self._permanent_failures:
            return

        now = time.monotonic()

        if (
            not force
            and self._last_failure_prune is not None
            and now - self._last_failure_prune < _POOL_HISTORY_PRUNE_SECONDS
        ):
            return

        self._last_failure_prune = now

        for item_id in tuple(self._permanent_failures):
            if item_id in self._active_item_ids:
                continue

            if _status(self.services, item_id) in {"completed", "failed", "canceled", "cancelled"}:
                self._permanent_failures.pop(item_id, None)

    def _excluded_for_worker(self, worker: WorkerSpec, excluded: set[int], *, include_active: bool = True) -> set[int]:
        """Called with _claim_guard held."""
        key = _worker_key(worker.url)
        result = excluded | {
            item_id for item_id, failed_workers in self._permanent_failures.items() if key in failed_workers
        }
        if include_active:
            result.update(self._active_item_ids)
        return result

    def _run_lane(self, worker: WorkerSpec) -> None:
        from invokeai.app.services.session_processor.session_processor_default import storage_maintenance_active

        excluded: set[int] = set()
        idle_checks = 0
        last_unavailable_log = 0.0
        local_preference_first_seen: float | None = None
        attempted = False
        # Accounts compete for a host only in multi-user mode, as in native dequeue.
        multiuser = bool(self.services.configuration.multiuser)

        while not self._is_stopping():
            # Offline and paused lanes must not keep authenticating for revoked owners.
            if not _remote_owner_is_active(self.services, self.user_id):
                _cancel_revoked_remote_only_items(self.services, self.queue_id, self.user_id)
                return
            if excluded:
                # Native fallback may settle after this lane releases ownership.
                # Keep live roots (including active native claims), but never
                # treat a failed cleanup read as proof that a root has settled.
                try:
                    live = _queue_root_priorities(
                        self.services,
                        queue_id=self.queue_id,
                        user_id=self.user_id,
                        statuses=("pending", "waiting", "in_progress"),
                    )
                except _RemoteQueueRecoveryError:
                    pass
                else:
                    excluded.intersection_update(live)
            lock = _slot_lock(worker)
            # Count claims before reading anything that decides this lane's job,
            # so a claim made meanwhile marks the choice stale.
            claims = lock.claim_count() if multiuser else 0
            with self._claim_guard:
                self._prune_permanent_failures(force=not attempted)
                worker_excluded = self._excluded_for_worker(worker, excluded, include_active=False)
                turns = dict(self._retry_turns)

            # Preserve the ready turn across a slow availability probe.
            probe_exclusions = _admission_retry_exclusions(self.services, worker)

            # Failure exclusions limit candidate selection, not safe lane retirement.
            # Preserve the local-preference grace and exclude failed roots from the wakeup scan.
            if (
                attempted
                and (
                    local_preference_first_seen is None
                    or time.monotonic() - local_preference_first_seen >= _LOCAL_PREFERENCE_GRACE_SECONDS
                )
                and _LANE_THREAD_BUDGET.should_yield(_configured_global_capacity())
            ):
                self._yield_registered_lane(worker, worker_excluded)
                return
            attempted = True

            head: list[tuple[int, int]] = []
            distributed: set[int] = set()
            ranking: dict[str, Any] = {}
            if multiuser:
                reservation, preference_seen = _local_worker_reservation(self.services, local_preference_first_seen)
                ranking = {
                    "head": head,
                    "turns": turns,
                    "local_reservation": reservation,
                    "distributed": distributed,
                }
            if not _has_eligible_item(
                self.services,
                queue_id=self.queue_id,
                user_id=self.user_id,
                worker=worker,
                excluded=worker_excluded | probe_exclusions,
                **ranking,
            ):
                lock.leave_line()
                local_preference_first_seen = None
                idle_checks += 1
                if idle_checks >= 4:
                    if self._retire_idle_lane(worker, worker_excluded):
                        return
                    idle_checks = 0
                time.sleep(0.25)
                continue

            idle_checks = 0
            if _queue_is_paused(self.services) or storage_maintenance_active(self.services):
                lock.leave_line()
                local_preference_first_seen = None
                time.sleep(0.25)
                continue

            priority, head_item_id = head[0] if head else (0, None)
            if multiuser:
                # Let the local preference expire while the lane waits or probes, but
                # never while it has only Remote Only work, or a later Distributed
                # job would find the grace period already spent.
                local_preference_first_seen = preference_seen if distributed else None
                lock.wait_in_line(
                    _SlotWaiter(self.user_id, priority, head_item_id, _takes_user_turns(self.services), claims)
                )
            if not lock.acquire(blocking=False):
                time.sleep(0.05)
                continue

            execution_acquired = False
            retry_delay = 0.0
            try:
                execution_acquired = _EXECUTION_SLOTS.acquire(_configured_global_capacity())
                if not execution_acquired:
                    retry_delay = 0.05
                    continue

                # An unreachable worker must not claim a row. A definitive
                # authorization rejection uses the normal guarded claim and
                # per-worker failure settlement, without executing the graph.
                probe_rejection: RemoteWorkerAuthenticationError | RemoteWorkerPolicyError | None = None
                try:
                    _authorized_remote_client(self.services, worker.url, self.user_id).get_current_item()
                except RemoteOwnerRevokedError:
                    _cancel_revoked_remote_only_items(self.services, self.queue_id, self.user_id)
                    return
                except RemoteWorkerAuthenticationError as exc:
                    probe_rejection = exc
                except Exception as exc:
                    cause = exc.__cause__ if type(exc) is RemoteInvokeError else exc
                    if isinstance(cause, RemoteWorkersDisabledError):
                        # Global disablement belongs to persisted-root policy recovery,
                        # not the failure history of an individual worker.
                        raise _RemoteQueueRecoveryError(
                            "Remote Workers were disabled during availability checking"
                        ) from None
                    if isinstance(cause, RemoteWorkerPolicyError):
                        probe_rejection = RemoteWorkerPolicyError(
                            "Worker connection rejected by the administrator's destination policy. "
                            "Check the approved worker URL and address policy."
                        )
                    elif isinstance(cause, HTTPError) and cause.code in {401, 403}:
                        # The client has already attempted its token refresh.
                        # Do not persist arbitrary authentication response text.
                        probe_rejection = RemoteWorkerAuthenticationError(
                            f"Worker rejected authentication or authorization (HTTP {cause.code}). "
                            "Check the worker credentials and permissions."
                        )
                    else:
                        now = time.monotonic()
                        if last_unavailable_log == 0.0 or now - last_unavailable_log >= 30.0:
                            self.services.logger.warning(
                                f"Remote Workers [{worker.name}]: unavailable; "
                                f"will retry while eligible work remains: {exc}"
                            )
                            last_unavailable_log = now
                        retry_delay = 2.0
                        continue

                # Availability may have been checked during Pause, revocation or shutdown.
                if self._is_stopping():
                    return
                if not _remote_owner_is_active(self.services, self.user_id):
                    _cancel_revoked_remote_only_items(self.services, self.queue_id, self.user_id)
                    return
                if _queue_is_paused(self.services):
                    local_preference_first_seen = None
                    continue

                local_reservation, local_preference_first_seen = _local_worker_reservation(
                    self.services, local_preference_first_seen
                )
                with self._claim_guard:
                    if self._is_stopping():
                        return
                    worker_excluded = self._excluded_for_worker(worker, excluded)
                    contested = multiuser and lock.is_contested(self.user_id)
                    if contested and head_item_id is None:
                        # A rival arrived during the probe, and this lane has no job
                        # ranked against it. Give the lease back and wait in line.
                        claimed = None
                    else:
                        claimed = _claim_for_worker(
                            self.services,
                            queue_id=self.queue_id,
                            user_id=self.user_id,
                            worker=worker,
                            excluded=worker_excluded | probe_exclusions,
                            local_reservation=local_reservation,
                            turns=self._retry_turns,
                            active_item_ids=self._active_item_ids,
                            expected_item_id=head_item_id if contested else None,
                        )
                    if claimed is not None:
                        self._active_item_ids.add(int(claimed[0].item_id))
                        lock.record_claim(self.user_id)
                if claimed is None:
                    if isinstance(probe_rejection, RemoteWorkerPolicyError):
                        # A URL revoked since the probe began cannot be claimed.
                        # Let persisted-root recovery settle it or wake authorized alternatives.
                        try:
                            _destination_policy().authorize(worker.url)
                        except RemoteWorkerPolicyError:
                            raise _RemoteQueueRecoveryError("Worker destination policy changed before claim") from None
                    retry_delay = 0.05
                    continue

                local_preference_first_seen = None
                queue_item, settings, job_worker = claimed
                retry_workers: set[str] = set()
                requeued = False
                retry_admission = False
                outcome = None
                try:
                    if probe_rejection is not None:
                        if _cancel_if_owner_revoked(self.services, queue_item):
                            continue
                        raise probe_rejection
                    outcome = _run_remote_job(
                        self.services,
                        queue_item,
                        settings,
                        job_worker,
                    )
                except RemoteOwnerRevokedError:
                    # Revocation is not a worker outage and must not trigger fallback.
                    self.services.session_queue.cancel_queue_item(int(queue_item.item_id))
                    continue
                except Exception as exc:
                    excluded.add(int(queue_item.item_id))
                    if isinstance(exc, (RemoteOutcomeUncertainError, RemoteExecutionFailedError)) or (
                        isinstance(exc, RemoteHTTPError) and exc.status_code == 409
                    ):
                        # Once admitted, a job may have performed side effects.
                        # Unknown enqueue conflicts are not safe admission retries either.
                        # Settle only the active claim; never requeue this graph.
                        self.services.logger.warning(
                            f"Remote Workers [{job_worker.name}]: automatic replay refused "
                            f"for local item {queue_item.item_id} on worker {job_worker.url}: {exc}"
                        )
                        _settle_remote_claim(
                            self.services,
                            queue_item,
                            "failed",
                            error_type=type(exc).__name__,
                            error_message=f"{job_worker.name}: {exc}",
                        )
                        continue
                    # Admission is known not to have happened here. Keep a wakeup
                    # for recoverable transport failures; unknown failures must
                    # not strand Remote Only roots after the last lane retires.
                    retryable_failure = not isinstance(exc, RemoteModelUnavailableError) and (
                        isinstance(exc, (RemoteQueueAdmissionRejectedError, RemoteModelTransferCapacityError))
                        or (isinstance(exc, RemoteHTTPError) and exc.status_code == 429)
                        or is_transient_remote_error(exc)
                    )

                    if settings.mode == "Remote Only" and not retryable_failure and not self._is_stopping():
                        item_id = int(queue_item.item_id)

                        with self._claim_guard:
                            failed_workers = self._permanent_failures.setdefault(item_id, set())
                            failed_workers.add(_worker_key(job_worker.url))

                            eligible_workers = {_worker_key(candidate.url) for candidate in settings.workers}
                            retry_workers = eligible_workers - failed_workers
                            exhausted = not retry_workers

                        if exhausted:
                            message = f"{job_worker.name}: {exc}"
                            if len(eligible_workers) > 1:
                                message = (
                                    f"All selected remote workers permanently rejected the job. Last failure: {message}"
                                )
                            if (
                                isinstance(exc, RemoteModelUnavailableError)
                                and not settings.auto_transfer_missing_models
                            ):
                                message += (
                                    ". Install the required model on the worker or enable permitted model transfers."
                                )

                            _settle_remote_claim(
                                self.services,
                                queue_item,
                                "failed",
                                error_type=type(exc).__name__,
                                error_message=message,
                            )
                            continue
                    elif settings.mode == "Remote Only" and retryable_failure and not self._is_stopping():
                        retry_admission = True
                        item_id = int(queue_item.item_id)
                        with self._claim_guard:
                            retry_workers = {_worker_key(candidate.url) for candidate in settings.workers}
                            retry_workers.discard(_worker_key(job_worker.url))
                            retry_workers.difference_update(self._permanent_failures.get(item_id, set()))

                    requeued = _requeue(
                        self.services,
                        queue_item,
                        settings,
                        f"{job_worker.name} could not complete it ({exc})",
                    )
                    if requeued and retry_admission:
                        # Retire this lane before scheduling another attempt. A
                        # live lane still excludes the item it just requeued.
                        return
                    # Leave the failed item available to other workers or Local
                    # fallback, but continue processing this lane's remaining work.
                    continue
                finally:
                    item_id = int(queue_item.item_id)
                    try:
                        if requeued and retry_admission:
                            # Publish the deadline before releasing active ownership;
                            # another GPU lane must not reclaim the waiting root early.
                            with self._claim_guard:
                                retry_excluded = self._excluded_for_worker(worker, excluded, include_active=False)
                            self._yield_registered_lane(worker, retry_excluded, retry_item_id=item_id)
                    finally:
                        with self._claim_guard:
                            self._active_item_ids.discard(item_id)
                            if outcome in {"completed", "failed", "canceled", "cancelled"}:
                                self._retry_turns.pop(item_id, None)
                            if item_id in excluded or item_id in self._permanent_failures:
                                if _status(self.services, item_id) in {"completed", "failed", "canceled", "cancelled"}:
                                    self._permanent_failures.pop(item_id, None)
                                    self._retry_turns.pop(item_id, None)
                                    excluded.discard(item_id)
                                elif _worker_key(job_worker.url) in self._permanent_failures.get(item_id, set()):
                                    # The pool owns this exclusion across lane retirement.
                                    excluded.discard(item_id)

                        if requeued:
                            for worker_key in sorted(retry_workers):
                                _defer_worker_lanes([item_id], self.services, worker_key)

                if outcome == "canceled":
                    continue
            finally:
                try:
                    if execution_acquired:
                        _EXECUTION_SLOTS.release()
                finally:
                    lock.release()
                if retry_delay:
                    self._stop_event.wait(retry_delay)


def _reclaim_idle_pool(pool: _RemoteWorkerPool) -> None:
    """Remove only an empty, unreserved pool that is still registered.

    Never wait for a capacity probe or queue claim while holding _POOL_LOCK.
    A startup reservation bridges lookup and ensure_workers(), so a concurrent
    submission cannot start work in an orphaned pool.
    """
    queue = getattr(pool.services, "session_queue", None)
    if queue is None:
        return
    key = (id(queue), pool.queue_id, pool.user_id)
    with _POOL_LOCK:
        if _POOLS.get(key) is not pool or pool._starting:
            return
        if not pool._guard.acquire(blocking=False):
            return
        try:
            pool._prune_lane_records_locked()
            # Registered lanes own their active IDs until their job is settled.
            # In particular, never reclaim a pool that still reports active work.
            if not pool._lanes and not pool._active_item_ids and not pool._starting_workers:
                if (pool._permanent_failures or pool._retry_turns) and key[0] in _SCHEDULERS:
                    # Deferred work may still need its failure history and turn.
                    return
                del _POOLS[key]
        finally:
            pool._guard.release()


def ensure_remote_worker_pool(services: Any, item_id: int, *, worker_key: str | None = None) -> bool:
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    if _remote_shutdown_requested(services):
        return False
    try:
        item = services.session_queue.get_queue_item(int(item_id))
    except SessionQueueItemNotFoundError:
        return False

    # A queued wakeup may arrive after its source item settles. In-progress
    # Distributed helpers may still wake lanes for other eligible roots.
    if item.status not in {"pending", "waiting", "in_progress"}:
        return False
    if worker_key is not None and item.status == "in_progress":
        return False
    # A resumed primary root must not wake or reserve a remote lane. Still
    # allow the native dispatch helper in an in-progress Distributed job to
    # wake workers for other fresh jobs in the queue.
    if item.status in {"pending", "waiting"} and _has_primary_execution_progress(item):
        return False
    settings = _settings_for_queue_item(item)
    if settings is None:
        return False
    if not settings.workers:
        # Preserve legacy empty-worker behavior and Distributed local fallback.
        # Fresh and safely requeued remote roots may have no remaining authorized worker.
        if settings.mode == "Remote Only" and item.status in {"pending", "waiting"}:
            helper = _helper_for_queue_item(item)
            submitted = _settings_from_helper(helper) if helper is not None else None
            saved_workflow_call = _has_saved_workflow_call(item.session.graph.nodes)
            disabled = False
            try:
                _destination_policy()
            except RemoteWorkersDisabledError:
                disabled = True
            if (
                submitted is not None
                and (submitted.workers or disabled or saved_workflow_call)
                and getattr(item, "root_item_id", None) in (None, item.item_id)
            ):
                transitioned = services.session_queue.transition_queue_item_if_status(
                    item.item_id,
                    "failed",
                    (item.status,),
                    error_type="RemoteWorkerConfigurationError",
                    error_message=(
                        "Remote Workers are disabled by the administrator."
                        if disabled
                        else _SAVED_WORKFLOW_REMOTE_ONLY_ERROR
                        if saved_workflow_call
                        else "All configured Remote Worker destinations are no longer authorized by the administrator."
                    ),
                    error_traceback="",
                    # Primary execution progress was rejected above. A remote
                    # admission retry can retain its start stamp; compare the
                    # observed sequence so a concurrent claim cannot be settled.
                    require_unstarted=getattr(item, "started_at", None) is None,
                    expected_status_sequence=getattr(item, "status_sequence", None) or 0,
                )
                if transitioned is None:
                    # Native dequeue may have parked this root after our read.
                    # Re-read and revalidate on a fresh bounded scheduler hint;
                    # never fail a newer claim or a resumed primary snapshot.
                    _enqueue_pool_requests([item.item_id], services, retry_delay=_DEFERRED_LANE_RETRY_SECONDS)
        return False

    if _cancel_if_owner_revoked(services, item):
        return False

    if worker_key is not None:
        # Re-read and re-authorize the persisted graph. A delayed request is
        # a scheduling hint, not authority to contact an old destination.
        workers = tuple(worker for worker in settings.workers if _worker_key(worker.url) == worker_key)
        if not workers:
            return False
        settings = replace(settings, workers=workers)

    # Park Remote Only roots during individual-item scheduling
    # instead of repeatedly hydrating every pending item in each lane.
    if (
        settings.mode == "Remote Only"
        and item.status == "pending"
        and getattr(item, "root_item_id", None) in (None, item.item_id)
    ):
        services.session_queue.transition_queue_item_if_status(item.item_id, "waiting", ("pending",), queue_item=item)

    key = (id(services.session_queue), str(item.queue_id), str(item.user_id))
    with _POOL_LOCK:
        if _remote_shutdown_requested(services):
            return False
        pool = _POOLS.get(key)
        if pool is None:
            pool = _RemoteWorkerPool(services, key[1], key[2])
            _POOLS[key] = pool
        pool._starting += 1

    try:
        pool.ensure_workers(settings.workers)
        return True
    except RemoteOwnerRevokedError:
        _cancel_if_owner_revoked(services, item)
        _cancel_revoked_remote_only_items(services, pool.queue_id, pool.user_id)
        return False
    finally:
        with _POOL_LOCK:
            pool._starting -= 1
        _reclaim_idle_pool(pool)


# The database remains the source of truth when submission bursts exceed the
# bounded in-memory wakeup queue. One asynchronous scheduler per queue service.
_MAX_PENDING_SCHEDULE_IDS = 1024
_MAX_ADMISSION_RETRIES = 1024
_DEFERRED_LANE_RETRY_SECONDS = 0.25
_ADMISSION_RETRY_SECONDS = 2.0
_ScheduleRequest = int | tuple[int, str]


@dataclass
class _CapacityWait:
    # None means the scheduler is currently servicing this turn.
    deadline: float | None
    retry_due: float | None = None


class _PoolScheduler:
    def __init__(self) -> None:
        # Immediate submissions, ordinary deadlines and capacity turns share
        # the existing bounded wakeup budget, in insertion order.
        self.pending: dict[_ScheduleRequest, float | None | _CapacityWait] = {}
        # Only unexpired eligibility fences need separate storage. Expired
        # fences become ordinary bounded wakeups (or a persisted-root rescan).
        self.admission_retries: dict[tuple[int, str], float] = {}
        self.rescan = False
        self.rescan_not_before = 0.0
        self.wakeup = threading.Condition(_POOL_LOCK)
        self.thread: threading.Thread | None = None
        self.start_retry_not_before = 0.0


_SCHEDULERS: dict[int, _PoolScheduler] = {}


def _capacity_turn_allows_start(services: Any) -> bool:
    """Keep physical starts behind the oldest capacity turn, not queue settlement."""
    queue = getattr(services, "session_queue", None)
    if queue is None:
        return True
    with _POOL_LOCK:
        state = _SCHEDULERS.get(id(queue))
        if state is None:
            return True
        head = next((value for value in state.pending.values() if isinstance(value, _CapacityWait)), None)
        # A turn with no deadline is currently being serviced by this queue's
        # single scheduler. Ordinary requests can revalidate, but cannot start
        # a new lane while an older turn awaits its poll.
        return head is None or head.deadline is None


def _admission_retry_exclusions(services: Any, worker: WorkerSpec) -> set[int]:
    queue = services.session_queue
    worker_key = _worker_key(worker.url)
    with _POOL_LOCK:
        state = _SCHEDULERS.get(id(queue))
        if state is None:
            return set()
        now = time.monotonic()
        return {
            item_id
            for (item_id, key), deadline in state.admission_retries.items()
            if key == worker_key and deadline > now
        }


def _schedule_item(services: Any, request: _ScheduleRequest) -> None:
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    item_id = request if isinstance(request, int) else request[0]
    worker_key = None if isinstance(request, int) else request[1]
    try:
        if worker_key is None:
            ensure_remote_worker_pool(services, item_id)
        else:
            ensure_remote_worker_pool(services, item_id, worker_key=worker_key)
    except SessionQueueItemNotFoundError:
        # Deletion may win after the initial lookup, too.
        return
    except Exception as exc:
        services.logger.warning(f"Remote Workers: could not schedule queue item {item_id}: {exc}")
        # A consumed hint is not settled by a failed read or scheduling attempt.
        # Keep its target and retry through the bounded scheduler, not a new thread.
        _enqueue_pool_requests([item_id], services, worker_key=worker_key, retry_delay=_DEFERRED_LANE_RETRY_SECONDS)


def _add_pool_request_locked(
    state: _PoolScheduler, request: _ScheduleRequest, due: float | None | _CapacityWait
) -> None:
    if request in state.admission_retries or (state.rescan and not isinstance(due, _CapacityWait)):
        return
    existing_due = state.pending.get(request)
    if isinstance(existing_due, _CapacityWait):
        # Preserve the established turn until it is serviced. A repeated
        # capacity denial updates that turn in place, not at the FIFO tail.
        if existing_due.deadline is None:
            if isinstance(due, _CapacityWait):
                existing_due.deadline = due.deadline
                existing_due.retry_due = None
            else:
                retry_due = due if due is not None else 0.0
                if existing_due.retry_due is None or retry_due < existing_due.retry_due:
                    existing_due.retry_due = retry_due
        return
    if (
        isinstance(due, _CapacityWait)
        or request not in state.pending
        or due is None
        or (existing_due is not None and due < existing_due)
    ):
        if state.rescan and request not in state.pending and len(state.pending) >= _MAX_PENDING_SCHEDULE_IDS:
            return
        if isinstance(due, _CapacityWait):
            state.pending.pop(request, None)
        state.pending[request] = due
    if len(state.pending) > _MAX_PENDING_SCHEDULE_IDS:
        # Overflow still recovers persisted roots, but must not discard an
        # older capacity turn in favor of the submission causing the rescan.
        state.pending = {key: value for key, value in state.pending.items() if isinstance(value, _CapacityWait)}
        while len(state.pending) > _MAX_PENDING_SCHEDULE_IDS:
            state.pending.pop(next(reversed(state.pending)))
        state.rescan = True
        state.rescan_not_before = (due.deadline if isinstance(due, _CapacityWait) else due) or 0.0


def _has_equivalent_wakeup_locked(state: _PoolScheduler, request: tuple[int, str], capacity_wait: bool) -> bool:
    """Whether deferring ``request`` again would leave the scheduler unchanged."""
    if request in state.admission_retries:
        return True
    due = state.pending.get(request)
    if isinstance(due, _CapacityWait):
        # A turn being serviced is discarded afterwards unless it is re-armed.
        return due.deadline is not None
    if not capacity_wait:
        return due is not None or state.rescan
    return request not in state.pending and state.rescan and len(state.pending) >= _MAX_PENDING_SCHEDULE_IDS


def _roots_needing_wakeup(services: Any, item_ids: Iterable[int], worker_key: str, capacity_wait: bool) -> list[int]:
    """Drop roots already queued, so a burst of submissions does not reread the whole backlog each time."""
    with _POOL_LOCK:
        state = _SCHEDULERS.get(id(services.session_queue))
        return [
            item_id
            for item_id in item_ids
            if state is None or not _has_equivalent_wakeup_locked(state, (item_id, worker_key), capacity_wait)
        ]


def _promote_expired_admission_retries_locked(state: _PoolScheduler, now: float) -> None:
    # Expiry grants eligibility, not priority. Keep recovery work in the
    # ordinary FIFO and use its persisted-root fallback on overflow.
    for request, deadline in tuple(state.admission_retries.items()):
        if deadline <= now:
            del state.admission_retries[request]
            _add_pool_request_locked(state, request, None)


def _prune_idle_pool_history(services: Any) -> None:
    """Supervise retained retry history without blocking a live claim or probing a worker."""
    with _POOL_LOCK:
        pools = [
            pool
            for key, pool in _POOLS.items()
            if key[0] == id(services.session_queue) and (pool._retry_turns or pool._permanent_failures)
        ]
    for pool in pools:
        if not pool._claim_guard.acquire(blocking=False):
            continue
        try:
            if pool._active_item_ids or not pool._guard.acquire(blocking=False):
                continue
            try:
                if pool._lanes or pool._starting_workers:
                    continue
            finally:
                pool._guard.release()
            if pool._retry_turns:
                roots = _queue_root_priorities(
                    services, queue_id=pool.queue_id, user_id=pool.user_id, statuses=("pending", "waiting")
                )
                for item_id in tuple(pool._retry_turns):
                    if item_id not in roots:
                        del pool._retry_turns[item_id]
            pool._prune_permanent_failures(force=True)
        except _RemoteQueueRecoveryError as exc:
            # A failed read is not evidence of settlement. Keep the history.
            services.logger.warning(f"Remote Workers: could not reconcile idle pool history: {exc}")
        finally:
            pool._claim_guard.release()
        _reclaim_idle_pool(pool)


def _run_pool_scheduler(services: Any, state: _PoolScheduler) -> None:
    key = id(services.session_queue)
    prune_at: float | None = None
    recovered_ids: Iterator[int] | None = None
    try:
        while True:
            delay = 0.0
            request = None
            capacity_wait = None
            scan = False
            with _POOL_LOCK:
                if _remote_shutdown_requested(services):
                    return
                now = time.monotonic()
                _promote_expired_admission_retries_locked(state, now)
                # Poll the oldest capacity turn when due. Between polls, process
                # ordinary work (including settlement) without stealing its permit.
                capacity_request = next(
                    ((key, value) for key, value in state.pending.items() if isinstance(value, _CapacityWait)),
                    None,
                )
                capacity_due = None if capacity_request is None else capacity_request[1].deadline
                if capacity_request is not None and capacity_due is not None and capacity_due <= now:
                    request, capacity_wait = capacity_request
                    capacity_wait.deadline = None
                elif recovered_ids is not None:
                    recovered_id = next(recovered_ids, None)
                    if recovered_id is None:
                        recovered_ids = None
                        continue
                    request = int(recovered_id)
                elif state.rescan and now >= state.rescan_not_before:
                    state.rescan = False
                    state.rescan_not_before = 0.0
                    state.pending = {
                        key: value for key, value in state.pending.items() if isinstance(value, _CapacityWait)
                    }
                    scan = True
                else:
                    # FIFO among ready ordinary requests; delayed work does
                    # not block settlement or the revalidation of fresh hints.
                    request = next(
                        (
                            key
                            for key, due in state.pending.items()
                            if not isinstance(due, _CapacityWait) and (due is None or due <= now)
                        ),
                        None,
                    )
                    if request is not None:
                        del state.pending[request]
                    else:
                        deadlines = [
                            due
                            for due in state.pending.values()
                            if due is not None and not isinstance(due, _CapacityWait)
                        ]
                        if capacity_due is not None:
                            deadlines.append(capacity_due)
                        if state.rescan:
                            deadlines.append(state.rescan_not_before)
                        deadlines.extend(state.admission_retries.values())
                        if not deadlines:
                            # Retire atomically with admission.
                            if _SCHEDULERS.get(key) is state:
                                del _SCHEDULERS[key]
                            return
                        delay = min(_DEFERRED_LANE_RETRY_SECONDS, min(deadlines) - now)

                if delay > 0:
                    if state.admission_retries:
                        delay = min(delay, min(state.admission_retries.values()) - now)
                    # Wait using the same lock as request admission. A new
                    # request or shutdown can wake us without a lost signal
                    # between deciding to sleep and releasing the lock.
                    state.wakeup.wait(timeout=delay)
                    continue
            try:
                # Use the existing scheduler's ready-work loop; no housekeeping
                # thread, extra timer wakeup or network probe is needed.
                if prune_at is None:
                    prune_at = now + _POOL_HISTORY_PRUNE_SECONDS
                elif now >= prune_at:
                    _prune_idle_pool_history(services)
                    prune_at = now + _POOL_HISTORY_PRUNE_SECONDS
                if not scan:
                    assert request is not None
                    _schedule_item(services, request)
                    continue

                try:
                    recovered_ids = iter(services.session_queue.get_recoverable_remote_worker_item_ids())
                except Exception as exc:
                    services.logger.warning(f"Remote Workers: could not rescan queued jobs: {exc}")
                    with _POOL_LOCK:
                        state.rescan = True
                        state.rescan_not_before = time.monotonic() + _DEFERRED_LANE_RETRY_SECONDS
            finally:
                if capacity_wait is not None:
                    with _POOL_LOCK:
                        if state.pending.get(request) is capacity_wait and capacity_wait.deadline is None:
                            del state.pending[request]
                            if capacity_wait.retry_due is not None:
                                _add_pool_request_locked(state, request, capacity_wait.retry_due)
    finally:
        with _POOL_LOCK:
            if _SCHEDULERS.get(key) is state:
                if _remote_shutdown_requested(services):
                    del _SCHEDULERS[key]
                else:
                    # Normal retirement removed this state above. An unexpected
                    # exit must leave its fences and recovery for native polling.
                    state.thread = None
                    state.rescan = True
                    state.rescan_not_before = time.monotonic() + _DEFERRED_LANE_RETRY_SECONDS
                    state.wakeup.notify_all()

            retained_pools = [
                pool
                for pool_key, pool in _POOLS.items()
                if pool_key[0] == key and (pool._permanent_failures or pool._retry_turns)
            ]

        # Recheck registry ownership and activity outside the global lock.
        for pool in retained_pools:
            _reclaim_idle_pool(pool)


def schedule_remote_worker_pools(item_ids: list[int], services: Any) -> bool:
    """Accept a bounded asynchronous wakeup, not a synchronous worker probe."""
    return _enqueue_pool_requests(item_ids, services)


def _defer_worker_lanes(
    item_ids: list[int],
    services: Any,
    worker_key: str,
    *,
    retry_delay: float | None = None,
    capacity_wait: bool = False,
) -> None:
    """Retry an authorized worker later using persisted queue roots."""
    _enqueue_pool_requests(
        item_ids,
        services,
        worker_key=worker_key,
        retry_delay=retry_delay,
        admission_retry=retry_delay is not None,
        capacity_wait=capacity_wait,
    )


def _request_pool_rescan(services: Any) -> None:
    """Recover a failed lane scan or claim without another submission or thread per lane."""
    queue = services.session_queue
    with _POOL_LOCK:
        if _remote_shutdown_requested(services):
            return
        state = _SCHEDULERS.get(id(queue))
        if state is None:
            state = _PoolScheduler()
            _SCHEDULERS[id(queue)] = state
        if not state.rescan:
            state.rescan = True
            state.rescan_not_before = time.monotonic() + _DEFERRED_LANE_RETRY_SECONDS
        _start_pool_scheduler_locked(services, state)


def _enqueue_pool_requests(
    item_ids: list[int],
    services: Any,
    *,
    worker_key: str | None = None,
    retry_delay: float | None = None,
    admission_retry: bool = False,
    capacity_wait: bool = False,
) -> bool:
    if not item_ids or _remote_shutdown_requested(services):
        return False

    queue = getattr(services, "session_queue", None)
    if queue is None:
        services.logger.warning("Remote Workers: cannot schedule pools without an initialized queue service")
        return False

    key = id(queue)
    with _POOL_LOCK:
        while not _remote_shutdown_requested(services):
            state = _SCHEDULERS.get(key)
            if state is None:
                state = _PoolScheduler()
                _SCHEDULERS[key] = state
            now = time.monotonic()
            if admission_retry:
                assert worker_key is not None and retry_delay is not None
                # A lane publishes one committed requeue while retaining its
                # active ownership. Never evict a live fence to make space.
                assert len(item_ids) == 1
                request = (int(item_ids[0]), worker_key)
                _promote_expired_admission_retries_locked(state, now)
                if request not in state.admission_retries and len(state.admission_retries) >= _MAX_ADMISSION_RETRIES:
                    _start_pool_scheduler_locked(services, state)
                    # Condition.wait releases _POOL_LOCK. At saturation only,
                    # the publishing lane retains ownership until space opens.
                    state.wakeup.wait(timeout=min(state.admission_retries.values()) - now)
                    continue
                state.admission_retries[request] = now + retry_delay
                if isinstance(state.pending.get(request), _CapacityWait):
                    del state.pending[request]
            else:
                delay = _DEFERRED_LANE_RETRY_SECONDS if retry_delay is None else retry_delay
                due = now + delay if worker_key is not None or retry_delay is not None else None
                for item_id in item_ids:
                    request = int(item_id) if worker_key is None else (int(item_id), worker_key)
                    _add_pool_request_locked(state, request, _CapacityWait(now + delay) if capacity_wait else due)
                    if state.rescan and not capacity_wait:
                        break
            return _start_pool_scheduler_locked(services, state)
        return False


def _start_pool_scheduler_locked(services: Any, state: _PoolScheduler) -> bool:
    """Start or wake the single scheduler with _POOL_LOCK held."""
    if state.thread is not None:
        state.wakeup.notify_all()
        return True
    if time.monotonic() < state.start_retry_not_before:
        return False
    # A transient thread-start failure must not require another submission.
    # No network work or sleep is performed on the submitting thread.
    for _ in range(2):
        thread = threading.Thread(
            target=_run_pool_scheduler,
            args=(services, state),
            daemon=True,
            name="invokeai-remote-pool-start",
        )
        state.thread = thread
        try:
            thread.start()
        except Exception as exc:
            state.thread = None
            services.logger.warning(f"Remote Workers: could not start pool scheduler: {exc}")
        else:
            return True
    # Preserve bounded wakeups and throttle attempts during resource exhaustion.
    state.start_retry_not_before = time.monotonic() + _DEFERRED_LANE_RETRY_SECONDS
    return False


def retry_remote_worker_scheduler(services: Any) -> None:
    """Recover retained wakeups during native queue polling without probing workers."""
    queue = getattr(services, "session_queue", None)
    if queue is None or _remote_shutdown_requested(services):
        return
    key = id(queue)
    # A newly admitted request starts its own scheduler. If its start fails after
    # this check, the next poll will recover the retained wakeup.
    if key not in _SCHEDULERS:
        return
    with _POOL_LOCK:
        if _remote_shutdown_requested(services):
            return
        state = _SCHEDULERS.get(key)
        if state is not None and state.thread is None:
            _start_pool_scheduler_locked(services, state)


def active_remote_item_ids(services: Any, user_id: str) -> set[int]:
    """Snapshot the owner's live remote claims, independently of persisted queue roots."""
    with _POOL_LOCK:
        pools = [pool for key, pool in _POOLS.items() if key[0] == id(services.session_queue) and key[2] == user_id]

    item_ids: set[int] = set()
    for pool in pools:
        with pool._claim_guard:
            item_ids.update(pool._active_item_ids)
    return item_ids


def stop_remote_worker_pools(services: Any) -> None:
    """Cancel this primary's active remote jobs before its services stop."""
    queue = services.session_queue
    with _POOL_LOCK:
        if getattr(queue, "_remote_worker_stopping", False) is True:
            return
        queue._remote_worker_stopping = True
        scheduler = _SCHEDULERS.pop(id(queue), None)
        if scheduler is not None:
            scheduler.pending.clear()
            scheduler.admission_retries.clear()
            scheduler.rescan = False
            scheduler.wakeup.notify_all()

        keys = [key for key in _POOLS if key[0] == id(queue)]
        pools = [_POOLS.pop(key) for key in keys]
        for pool in pools:
            pool._stop_event.set()

    if not pools and scheduler is None:
        return

    deadline = time.monotonic() + _REMOTE_SHUTDOWN_TIMEOUT_SECONDS

    for pool in pools:
        with pool._claim_guard:
            active_ids = tuple(pool._active_item_ids)

        for item_id in active_ids:
            try:
                queue.transition_queue_item_if_status(item_id, "canceled", ("in_progress",))
            except Exception as exc:
                services.logger.warning(f"Remote Workers: could not cancel item {item_id} during shutdown: {exc}")

    for pool in pools:
        remaining = max(0.0, deadline - time.monotonic())
        if not pool._guard.acquire(timeout=remaining):
            services.logger.warning("Remote Workers: pool startup did not finish before shutdown")
            continue

        try:
            threads = list(pool._lanes.values())
        finally:
            pool._guard.release()

        for thread in threads:
            if thread is threading.current_thread():
                continue
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                services.logger.warning(f"Remote Workers: {thread.name} did not finish before shutdown")

    if scheduler is not None and scheduler.thread is not None:
        thread = scheduler.thread
        if thread is not threading.current_thread():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                services.logger.warning("Remote Workers: pool scheduler did not finish before shutdown")
