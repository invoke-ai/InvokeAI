from __future__ import annotations

import json
import re
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Literal
from weakref import WeakSet, WeakValueDictionary

from invokeai.app.invocations.primitives import ImageOutput, VideoOutput
from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_ID as _AUTOMATIC_NODE_ID,
)
from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_TYPE as _AUTOMATIC_NODE_TYPE,
)
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteEnqueueUncertainError,
    RemoteHTTPError,
    RemoteInvokeError,
    RemoteModelUnavailableError,
    RemoteOutcomeUncertainError,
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


def _node_type(node: Any) -> str:
    if isinstance(node, dict):
        return str(node.get("type") or "")
    get_type = getattr(node, "get_type", None)
    if callable(get_type):
        try:
            return str(get_type())
        except Exception:
            pass
    return str(getattr(node, "type", "") or "")


def _helper_for_queue_item(queue_item: Any) -> Any | None:
    try:
        nodes = queue_item.session.graph.nodes
    except Exception:
        return None
    if not isinstance(nodes, dict):
        return None
    direct = nodes.get(_AUTOMATIC_NODE_ID)
    if direct is not None and _node_type(direct) == _AUTOMATIC_NODE_TYPE:
        return direct
    for node in nodes.values():
        if _node_type(node) == _AUTOMATIC_NODE_TYPE:
            return node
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


class RemoteWorkerConfigurationError(ValueError):
    """A submission has an invalid Remote Worker configuration."""


def _destination_policy() -> WorkerDestinationPolicy:
    from invokeai.app.services.config.config_default import get_config

    config = get_config()
    require_remote_workers_enabled(config)
    return WorkerDestinationPolicy(
        config.remote_worker_allowed_urls,
        config.remote_worker_hostname_addresses,
        mode=config.remote_worker_security_mode,
    )


def validate_remote_worker_batch(batch: Any) -> None:
    graph = batch.graph

    # Dispatch configuration is fixed for the entire submitted batch.
    for group in batch.data or []:
        for datum in group:
            node = graph.get_node(datum.node_path)
            if _node_type(node) == _AUTOMATIC_NODE_TYPE:
                raise RemoteWorkerConfigurationError(
                    "Batch parameters cannot modify the internal Remote Worker dispatch helper."
                )

    validate_remote_worker_graph(graph)


def validate_remote_worker_graph(graph: Any) -> None:
    """Validate fixed dispatch inputs and destinations for submissions and retries."""
    helpers = {node_id: node for node_id, node in graph.nodes.items() if _node_type(node) == _AUTOMATIC_NODE_TYPE}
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
    requested_host = str(_node_value(helper, "model_transfer_host", "") or "")
    if requested_host:
        from invokeai.app.services.config.config_default import get_config
        from invokeai.app.util.remote_worker_security import resolve_model_transfer_host

        try:
            resolve_model_transfer_host(requested_host, get_config().remote_worker_model_transfer_host)
        except RemoteWorkerPolicyError as exc:
            raise RemoteWorkerConfigurationError(str(exc)) from exc
    settings = _settings_from_helper(helper)
    mode = _node_value(helper, "dispatch_mode", "Distributed")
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


def _matching_worker(settings: PoolSettings, worker: WorkerSpec) -> WorkerSpec | None:
    key = _worker_key(worker.url)
    return next((candidate for candidate in settings.workers if _worker_key(candidate.url) == key), None)


class _RemoteHostSlots:
    """Share remote capacity leases across all users of this primary server.

    Reducing capacity leaves existing leases intact and delays new claims until
    enough jobs finish. The remote queue still arbitrates its own submissions.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._capacity = 1
        self._active = 0

    def set_capacity(self, capacity: int) -> None:
        with self._guard:
            self._capacity = max(1, min(_MAX_REMOTE_LANES, int(capacity)))

    def acquire(self, blocking: bool = False) -> bool:
        # Both callers are nonblocking polling loops. Do not hold a thread here;
        # a caller must be able to notice cancellation and worker changes.
        if blocking:
            raise ValueError("Remote host slots support only nonblocking acquisition")
        with self._guard:
            if self._active >= self._capacity:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._guard:
            if self._active < 1:
                raise RuntimeError("Remote host slot released without acquisition")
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


def _configured_remote_capacity(worker: WorkerSpec, user_id: str) -> int:
    """Ask the authenticated remote for its configured generation workers.

    A failed capacity probe falls back to one outstanding item per remote URL.
    """
    from invokeai.app.invocations.remote_worker.remote_nodes import _remote_client

    try:
        client = _remote_client(worker.url, user_id)
        # Use a short capacity probe to avoid delaying pool startup.
        client.request_timeout_seconds = 2.5
        return max(1, min(_MAX_REMOTE_LANES, client.get_generation_worker_capacity()))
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


def _queue_item_ids(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    statuses: tuple[str, ...],
) -> list[int]:
    if not statuses:
        return []
    return services.session_queue.get_root_queue_item_ids(queue_id, user_id, statuses)


def _status(services: Any, item_id: int) -> str:
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    try:
        return str(services.session_queue.get_queue_item(item_id).status or "").lower()
    except SessionQueueItemNotFoundError:
        # Deleted local items no longer need remote execution.
        return "canceled"
    except Exception:
        return ""


def _claim_for_worker(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    worker: WorkerSpec,
    excluded: set[int],
    local_reservation: int = 0,
) -> tuple[Any, PoolSettings, WorkerSpec] | None:
    if _queue_is_paused(services):
        return None
    queue = services.session_queue
    reserved = 0
    for item_id in _queue_item_ids(services, queue_id=queue_id, user_id=user_id, statuses=("pending", "waiting")):
        if item_id in excluded:
            continue
        try:
            candidate = queue.get_queue_item(item_id)
        except Exception:
            continue
        settings = _settings_for_queue_item(candidate)
        if settings is None:
            continue
        job_worker = _matching_worker(settings, worker)
        if job_worker is None:
            continue
        if settings.mode == "Distributed" and candidate.status != "pending":
            continue
        if settings.mode == "Remote Only" and candidate.status not in {"pending", "waiting"}:
            continue
        # Preserve the earliest eligible Distributed work for the idle Local GPUs.
        # Remote Only remains remote-only and never participates in this reservation.
        if settings.mode == "Distributed" and reserved < local_reservation:
            reserved += 1
            continue

        # Pause may have been requested while inspecting eligible items.
        if _queue_is_paused(services):
            return None

        # Only one execution lane can claim this pending or waiting item.
        claimed = queue.transition_queue_item_if_status(
            item_id,
            "in_progress",
            (candidate.status,),
            device=f"remote:{job_worker.name}",
            queue_item=candidate,
        )
        if claimed is not None:
            return claimed, settings, job_worker
    return None


def _has_eligible_item(
    services: Any,
    *,
    queue_id: str,
    user_id: str,
    worker: WorkerSpec,
    excluded: set[int] | None = None,
) -> bool:
    for item_id in _queue_item_ids(
        services,
        queue_id=queue_id,
        user_id=user_id,
        statuses=("pending", "waiting"),
    ):
        if excluded is not None and item_id in excluded:
            continue
        try:
            item = services.session_queue.get_queue_item(item_id)
        except Exception:
            continue
        settings = _settings_for_queue_item(item)
        if settings is not None and _matching_worker(settings, worker) is not None:
            return True
    return False


def _requeue(services: Any, item_id: int, settings: PoolSettings, reason: str) -> bool:
    target = "waiting" if settings.mode == "Remote Only" else "pending"
    transitioned = services.session_queue.transition_queue_item_if_status(item_id, target, ("in_progress",))
    if transitioned is not None:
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


def _capture_local_output_board(graph: dict[str, Any]) -> str | None:
    """Capture only board assignments from nodes that save visible output media."""
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        return None

    for node in nodes.values():
        if not isinstance(node, dict) or node.get("is_intermediate") is not False:
            continue

        board = node.get("board")
        if isinstance(board, dict):
            value = board.get("board_id") or board.get("id")
            if isinstance(value, str) and value.strip():
                return value.strip()

        value = node.get("board_id")
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _build_remote_graph(
    queue_item: Any,
    settings: PoolSettings,
    services: Any,
) -> tuple[dict[str, Any], str]:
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

    remote_graph = deepcopy(source_graph)
    remote_graph["id"] = str(uuid.uuid4())

    explicit_board = _capture_local_output_board(source_graph)
    _strip_helper_nodes(remote_graph)
    _strip_remote_board_assignments(remote_graph)
    _disable_graph_cache(remote_graph)
    enrich_model_identifier_hashes(remote_graph, services)

    board_id = explicit_board or settings.local_gallery_board_id.strip()
    if board_id.lower() == "none" or settings.result_destination == "canvas":
        board_id = ""

    return remote_graph, board_id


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
    image_names: list[str],
    video_names: list[str],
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
) -> tuple[Any, int, str, list[str], list[str]]:
    from invokeai.app.invocations.remote_worker.model_transfer import resolve_local_model_file
    from invokeai.app.invocations.remote_worker.remote_nodes import (
        _graph_media_references,
        _remote_client,
        _remote_model_matches_local,
        _transfer_missing_model_to_remote,
        _transfer_source_images_to_remote,
        _transfer_source_videos_to_remote,
    )

    context = _build_context(services, queue_item, invocation)
    graph, board_id = _build_remote_graph(queue_item, settings, services)
    client = _remote_client(worker.url, str(queue_item.user_id))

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
    uploaded_image_names: list[str] = []
    uploaded_video_names: list[str] = []

    try:
        if image_names:
            _transfer_source_images_to_remote(
                context=context,
                remote_client=client,
                graph=graph,
                image_names=image_names,
                remote_index=worker.slot,
                uploaded_names=uploaded_image_names,
            )

        if video_names:
            _transfer_source_videos_to_remote(
                context=context,
                remote_client=client,
                graph=graph,
                video_names=video_names,
                remote_index=worker.slot,
                uploaded_names=uploaded_video_names,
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
            uploaded_image_names,
            uploaded_video_names,
            reason="remote dispatch failed before queueing",
        )
        raise

    return client, int(remote_item_id), board_id, uploaded_image_names, uploaded_video_names


def _remote_media_source_ids(completed_item: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Map worker media names back to their original graph source node ids."""
    session = completed_item.get("session")
    if not isinstance(session, dict):
        return {}, {}

    results = session.get("results")
    if not isinstance(results, dict):
        return {}, {}

    raw_mapping = session.get("prepared_source_mapping")
    prepared_source_mapping = raw_mapping if isinstance(raw_mapping, dict) else {}
    image_sources: dict[str, str] = {}
    video_sources: dict[str, str] = {}

    for result_id, result in results.items():
        if not isinstance(result, dict):
            continue

        result_key = str(result_id)
        mapped = prepared_source_mapping.get(result_key)
        source_id = str(mapped) if isinstance(mapped, str) and mapped else result_key

        image = result.get("image")
        if isinstance(image, dict):
            image_name = image.get("image_name")
            if isinstance(image_name, str) and image_name:
                image_sources[image_name] = source_id

        images = result.get("images")
        if isinstance(images, list):
            for entry in images:
                if not isinstance(entry, dict):
                    continue
                image_name = entry.get("image_name")
                if isinstance(image_name, str) and image_name:
                    image_sources[image_name] = source_id

        video_candidates: list[Any] = [result.get("video")]
        videos = result.get("videos")
        if isinstance(videos, list):
            video_candidates.extend(videos)
        video_candidates.append(result)

        for entry in video_candidates:
            if not isinstance(entry, dict):
                continue
            video_name = entry.get("video_name")
            if isinstance(video_name, str) and video_name:
                video_sources[video_name] = source_id

    return image_sources, video_sources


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
    board_id: str,
    imported: tuple[list[Any], list[Any]] | None = None,
) -> tuple[list[Any], list[Any]]:
    from invokeai.app.invocations.remote_worker.remote_media import save_local_image, save_local_video

    _check_import_canceled(services, queue_item)
    image_source_ids, video_source_ids = _remote_media_source_ids(completed_item)
    all_images = client.extract_image_names(completed_item)
    all_videos = client.extract_video_names(completed_item)
    images = client.filter_gallery_image_names(all_images)
    videos = client.filter_gallery_video_names(all_videos)

    if settings.result_destination == "canvas":
        if not images and all_images:
            images = [all_images[-1]]
        if not videos and all_videos:
            videos = [all_videos[-1]]

    if not images and not videos:
        raise RemoteInvokeError("Remote render completed without an importable image or video output")

    image_dtos, video_dtos = imported if imported is not None else ([], [])

    for remote_name in images:
        _check_import_canceled(services, queue_item)
        image_metadata = client.get_image_metadata(remote_name)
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
                source_node_id=image_source_ids.get(remote_name),
            )
        )

    for remote_name in videos:
        _check_import_canceled(services, queue_item)
        video_metadata = client.get_video_metadata(remote_name)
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
                source_node_id=video_source_ids.get(remote_name),
            )
        )

    _check_import_canceled(services, queue_item)
    return image_dtos, video_dtos


def _cleanup_completed_remote_media(
    services: Any, settings: PoolSettings, client: Any, completed_item: dict[str, Any]
) -> None:
    """Delete only media attributed to the completed worker session."""
    if settings.keep_remote_copies:
        return
    session_id = completed_item.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        return

    from invokeai.app.invocations.remote_worker.remote_media import cleanup_remote_media

    def owned_names(names: list[str], get_dto: Any) -> list[str]:
        owned: list[str] = []
        for name in names:
            try:
                dto = get_dto(name)
            except Exception as exc:
                services.logger.warning(f"Remote Workers: could not verify media session for {name}: {exc}")
                continue
            if isinstance(dto, dict) and dto.get("session_id") == session_id:
                owned.append(name)
        return owned

    cleanup_remote_media(
        client=client,
        image_names=owned_names(client.extract_image_names(completed_item), client.get_image_dto),
        video_names=owned_names(client.extract_video_names(completed_item), client.get_video_dto),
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
    client, remote_item_id, board_id, input_image_names, input_video_names = _dispatch_remote(
        services,
        queue_item,
        invocation,
        settings,
        worker,
        idempotency_key=idempotency_key,
    )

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
                    input_image_names,
                    input_video_names,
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
                        input_image_names,
                        input_video_names,
                        reason="remote job timed out",
                    )
                else:
                    raise RemoteOutcomeUncertainError(
                        f"{worker.name} remote item {remote_item_id} timed out "
                        f"after {settings.timeout_seconds:g}s, but cancellation "
                        "could not be confirmed. Check the worker before retrying."
                    )
                raise RemoteInvokeError(
                    f"{worker.name} remote item {remote_item_id} timed out after {settings.timeout_seconds:g}s"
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
                    board_id,
                    imported,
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
                    input_image_names,
                    input_video_names,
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
                input_image_names,
                input_video_names,
                reason=f"remote job ended with status {remote_status}",
            )
            errors = item.get("session", {}).get("errors", {}) if isinstance(item.get("session"), dict) else {}
            if remote_status == "failed" and _is_remote_oom_error(errors):
                _fail_remote_oom(services, queue_item, worker, errors)
            raise RemoteInvokeError(
                f"{worker.name} remote item {remote_item_id} ended with status "
                f"'{remote_status}': {json.dumps(errors)[:2000]}"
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
        self._permanent_failures: dict[int, set[str]] = {}
        self._transient_handoffs: set[int] = set()
        self._last_failure_prune: float | None = None
        self._lanes: dict[tuple[str, int], threading.Thread] = {}
        self._capacity_cache: dict[str, tuple[int, float]] = {}
        self._host_slots: dict[str, _RemoteHostSlots] = {}
        # Protected by _POOL_LOCK, not by _guard (which may cover a network probe).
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
        try:
            self._run_lane(worker)
        finally:
            with self._guard:
                self._forget_lane_locked(lane_key, threading.current_thread())
            _reclaim_idle_pool(self)

    def _pending_worker_ids(self, worker: WorkerSpec, excluded: set[int] | None = None) -> list[int]:
        # Use persisted roots, not just the submission which happened to wake
        # this pool. That submission may be claimed or canceled before retry.
        item_ids = []
        for item_id in _queue_item_ids(
            self.services, queue_id=self.queue_id, user_id=self.user_id, statuses=("pending", "waiting")
        ):
            if excluded is not None and item_id in excluded:
                continue
            try:
                item = self.services.session_queue.get_queue_item(item_id)
            except Exception:
                continue
            settings = _settings_for_queue_item(item)
            if settings is None or _matching_worker(settings, worker) is None:
                continue
            if settings.mode == "Distributed" and item.status != "pending":
                continue
            item_ids.append(item_id)
        return item_ids

    def _defer_pending_worker(self, worker: WorkerSpec, excluded: set[int] | None = None) -> None:
        _defer_worker_lanes(self._pending_worker_ids(worker, excluded), self.services, _worker_key(worker.url))

    def _yield_registered_lane(self, worker: WorkerSpec, excluded: set[int]) -> None:
        # Serialize the pending snapshot and removal with ensure_workers().
        # Otherwise a concurrent submission can see this lane as live after
        # the snapshot and skip starting its own lane, stranding that job.
        current = threading.current_thread()
        with self._guard:
            item_ids = self._pending_worker_ids(worker, excluded)
            for lane_key, thread in tuple(self._lanes.items()):
                if thread is current:
                    self._forget_lane_locked(lane_key, current)
                    break
        _defer_worker_lanes(item_ids, self.services, _worker_key(worker.url))

    def ensure_workers(self, workers: tuple[WorkerSpec, ...]) -> None:
        deferred = []
        with self._guard:
            self._prune_lane_records_locked()
            for worker in workers:
                if self._is_stopping():
                    return
                key = _worker_key(worker.url)
                limit = _configured_global_capacity()
                # Do not probe new destinations repeatedly when no lane can
                # be started. An existing lane can still refresh its capacity.
                if not any(url == key for url, _ in self._lanes) and not _LANE_THREAD_BUDGET.available(limit):
                    deferred.append(worker)
                    continue
                now = time.monotonic()
                cached = self._capacity_cache.get(key)
                if cached is None or now - cached[1] >= _CAPACITY_CACHE_SECONDS:
                    capacity = _configured_remote_capacity(worker, self.user_id)
                    self._capacity_cache[key] = (capacity, now)
                else:
                    capacity = cached[0]

                if self._is_stopping():
                    return

                # Share capacity across local users of the same remote URL.
                slots = _slot_lock(worker)
                slots.set_capacity(capacity)
                for lane_number in range(min(capacity, limit)):
                    if self._is_stopping():
                        return
                    lane_key = (key, lane_number)
                    thread = self._lanes.get(lane_key)
                    if thread is not None and thread.is_alive():
                        continue

                    thread = threading.Thread(
                        target=self._run_registered_lane,
                        args=(worker, lane_key),
                        daemon=True,
                        name=f"invokeai-remote-pool-{worker.name}-{lane_number + 1}",
                    )
                    self._lanes[lane_key] = thread
                    # Keep the shared limiter alive across idle periods between
                    # jobs, including while the new thread has not started yet.
                    self._host_slots[key] = slots
                    try:
                        started = _LANE_THREAD_BUDGET.start(thread, _configured_global_capacity())
                    except Exception:
                        self._forget_lane_locked(lane_key, thread)
                        raise
                    if not started:
                        self._forget_lane_locked(lane_key, thread)
                        deferred.append(worker)
                        break

        # Avoid holding the pool's guard during database lookups or scheduler
        # admission. A newly claimed item is harmless: retry rechecks status.
        for worker in deferred:
            if not self._is_stopping():
                self._defer_pending_worker(worker)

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
        """Remove settled failure and handoff records with _claim_guard held."""
        if not self._permanent_failures and not self._transient_handoffs:
            return

        now = time.monotonic()

        if not force and self._last_failure_prune is not None and now - self._last_failure_prune < 5.0:
            return

        self._last_failure_prune = now

        for item_id in self._permanent_failures.keys() | self._transient_handoffs:
            if item_id in self._active_item_ids:
                continue

            if _status(self.services, item_id) in {"completed", "failed", "canceled", "cancelled"}:
                self._permanent_failures.pop(item_id, None)
                self._transient_handoffs.discard(item_id)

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
        excluded: set[int] = set()
        idle_checks = 0
        last_unavailable_log = 0.0
        local_preference_first_seen: float | None = None
        attempted = False
        blocked = False

        while not self._is_stopping():
            with self._claim_guard:
                self._prune_permanent_failures(force=not attempted)
                worker_excluded = self._excluded_for_worker(worker, excluded, include_active=False)

            # Let a deferred pool make progress at a safe job boundary. The
            # first pass always gets a chance to claim. Preserve the local
            # preference grace and per-lane failure exclusions during normal
            # execution; an unavailable or paused lane can still retire.
            if (
                attempted
                and (not worker_excluded or blocked)
                and (
                    local_preference_first_seen is None
                    or time.monotonic() - local_preference_first_seen >= _LOCAL_PREFERENCE_GRACE_SECONDS
                )
                and _LANE_THREAD_BUDGET.should_yield(_configured_global_capacity())
            ):
                self._yield_registered_lane(worker, worker_excluded)
                return
            attempted = True
            blocked = False

            if not _has_eligible_item(
                self.services,
                queue_id=self.queue_id,
                user_id=self.user_id,
                worker=worker,
                excluded=worker_excluded,
            ):
                local_preference_first_seen = None
                idle_checks += 1
                if idle_checks >= 4:
                    if self._retire_idle_lane(worker, worker_excluded):
                        return
                    idle_checks = 0
                time.sleep(0.25)
                continue

            idle_checks = 0
            if _queue_is_paused(self.services):
                blocked = True
                local_preference_first_seen = None
                time.sleep(0.25)
                continue

            lock = _slot_lock(worker)
            if not lock.acquire(blocking=False):
                blocked = True
                time.sleep(0.05)
                continue

            execution_acquired = False
            retry_delay = 0.0
            try:
                execution_acquired = _EXECUTION_SLOTS.acquire(_configured_global_capacity())
                if not execution_acquired:
                    blocked = True
                    retry_delay = 0.05
                    continue

                # Do not claim the real local row until this remote is reachable.
                try:
                    from invokeai.app.invocations.remote_worker.remote_nodes import _remote_client

                    _remote_client(worker.url, self.user_id).get_current_item()
                except Exception as exc:
                    now = time.monotonic()
                    if last_unavailable_log == 0.0 or now - last_unavailable_log >= 30.0:
                        self.services.logger.warning(
                            f"Remote Workers [{worker.name}]: unavailable; "
                            f"will retry while eligible work remains: {exc}"
                        )
                        last_unavailable_log = now
                    blocked = True
                    retry_delay = 2.0
                    continue

                # Availability may have been checked during Pause or shutdown.
                if self._is_stopping():
                    return
                if _queue_is_paused(self.services):
                    blocked = True
                    local_preference_first_seen = None
                    continue

                local_reservation, local_preference_first_seen = _local_worker_reservation(
                    self.services, local_preference_first_seen
                )
                with self._claim_guard:
                    if self._is_stopping():
                        return
                    worker_excluded = self._excluded_for_worker(worker, excluded)
                    claimed = _claim_for_worker(
                        self.services,
                        queue_id=self.queue_id,
                        user_id=self.user_id,
                        worker=worker,
                        excluded=worker_excluded,
                        local_reservation=local_reservation,
                    )
                    if claimed is not None:
                        self._active_item_ids.add(int(claimed[0].item_id))
                if claimed is None:
                    blocked = True
                    retry_delay = 0.05
                    continue

                local_preference_first_seen = None
                queue_item, settings, job_worker = claimed
                retry_workers: set[str] = set()
                requeued = False
                try:
                    outcome = _run_remote_job(
                        self.services,
                        queue_item,
                        settings,
                        job_worker,
                    )
                except Exception as exc:
                    excluded.add(int(queue_item.item_id))
                    if isinstance(exc, RemoteOutcomeUncertainError):
                        # Cancellation or queue clearing may prevent the local
                        # failure transition. Always report the uncertain outcome.
                        self.services.logger.warning(
                            f"Remote Workers [{job_worker.name}]: execution or cancellation "
                            f"could not be confirmed for local item {queue_item.item_id} "
                            f"on worker {job_worker.url}: {exc}"
                        )
                        self.services.session_queue.transition_queue_item_if_status(
                            int(queue_item.item_id),
                            "failed",
                            ("in_progress",),
                            error_type=type(exc).__name__,
                            error_message=f"{job_worker.name}: {exc}",
                            error_traceback="",
                        )
                        continue
                    permanent_failure = isinstance(exc, RemoteModelUnavailableError) or (
                        isinstance(exc, RemoteHTTPError) and exc.status_code == 422
                    )

                    if permanent_failure and settings.mode == "Remote Only":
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

                            self.services.session_queue.transition_queue_item_if_status(
                                item_id,
                                "failed",
                                ("in_progress",),
                                error_type=type(exc).__name__,
                                error_message=message,
                                error_traceback="",
                            )
                            continue
                    elif settings.mode == "Remote Only" and isinstance(exc, RemoteHTTPError) and exc.status_code == 429:
                        item_id = int(queue_item.item_id)
                        with self._claim_guard:
                            if item_id not in self._transient_handoffs:
                                retry_workers = {_worker_key(candidate.url) for candidate in settings.workers}
                                retry_workers.discard(_worker_key(job_worker.url))
                                retry_workers.difference_update(self._permanent_failures.get(item_id, set()))
                                if retry_workers:
                                    self._transient_handoffs.add(item_id)

                    requeued = _requeue(
                        self.services,
                        int(queue_item.item_id),
                        settings,
                        f"{job_worker.name} could not complete it ({exc})",
                    )
                    # Leave the failed item available to other workers or Local
                    # fallback, but continue processing this lane's remaining work.
                    continue
                finally:
                    with self._claim_guard:
                        item_id = int(queue_item.item_id)
                        self._active_item_ids.discard(item_id)
                        if item_id in self._permanent_failures or item_id in self._transient_handoffs:
                            if _status(self.services, item_id) in {"completed", "failed", "canceled", "cancelled"}:
                                self._permanent_failures.pop(item_id, None)
                                self._transient_handoffs.discard(item_id)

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
            if not pool._lanes and not pool._active_item_ids:
                if (pool._permanent_failures or pool._transient_handoffs) and key[0] in _SCHEDULERS:
                    # A deferred worker may still need this failure history.
                    return
                del _POOLS[key]
        finally:
            pool._guard.release()


def ensure_remote_worker_pool(services: Any, item_id: int, *, worker_key: str | None = None) -> bool:
    if _remote_shutdown_requested(services):
        return False
    try:
        item = services.session_queue.get_queue_item(int(item_id))
    except Exception:
        return False

    # A delayed request must not resurrect a completed, canceled or already
    # claimed job. The ordinary helper call still supports native dispatch.
    if worker_key is not None and item.status not in {"pending", "waiting"}:
        return False
    settings = _settings_for_queue_item(item)
    if settings is None:
        return False
    if not settings.workers:
        # Preserve legacy empty-worker behavior and Distributed local fallback.
        # Only unstarted Remote Only roots with previously configured workers are rejected here.
        if settings.mode == "Remote Only" and item.status in {"pending", "waiting"}:
            helper = _helper_for_queue_item(item)
            submitted = _settings_from_helper(helper) if helper is not None else None
            disabled = False
            try:
                _destination_policy()
            except RemoteWorkersDisabledError:
                disabled = True
            if (
                submitted is not None
                and (submitted.workers or disabled)
                and getattr(item, "root_item_id", None) in (None, item.item_id)
            ):
                services.session_queue.transition_queue_item_if_status(
                    item.item_id,
                    "failed",
                    ("pending", "waiting"),
                    error_type="RemoteWorkerConfigurationError",
                    error_message=(
                        "Remote Workers are disabled by the administrator."
                        if disabled
                        else "All configured Remote Worker destinations are no longer authorized by the administrator."
                    ),
                    error_traceback="",
                    require_unstarted=True,
                )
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
    finally:
        with _POOL_LOCK:
            pool._starting -= 1
        _reclaim_idle_pool(pool)


# The database remains the source of truth when submission bursts exceed the
# bounded in-memory wakeup queue. One asynchronous scheduler per queue service.
_MAX_PENDING_SCHEDULE_IDS = 1024
_DEFERRED_LANE_RETRY_SECONDS = 0.25
_ScheduleRequest = int | tuple[int, str]


class _PoolScheduler:
    def __init__(self) -> None:
        # None is an immediate submission. A float is a monotonic deadline.
        # Both forms share the existing bounded wakeup budget.
        self.pending: dict[_ScheduleRequest, float | None] = {}
        self.rescan = False
        self.rescan_not_before = 0.0
        self.wakeup = threading.Condition(_POOL_LOCK)
        self.thread: threading.Thread | None = None


_SCHEDULERS: dict[int, _PoolScheduler] = {}


def _schedule_item(services: Any, request: _ScheduleRequest) -> None:
    item_id = request if isinstance(request, int) else request[0]
    try:
        if isinstance(request, int):
            ensure_remote_worker_pool(services, item_id)
        else:
            ensure_remote_worker_pool(services, item_id, worker_key=request[1])
    except Exception as exc:
        services.logger.warning(f"Remote Workers: could not schedule queue item {item_id}: {exc}")


def _run_pool_scheduler(services: Any, state: _PoolScheduler) -> None:
    key = id(services.session_queue)
    try:
        while True:
            delay = 0.0
            request = None
            scan = False
            with _POOL_LOCK:
                if _remote_shutdown_requested(services):
                    return
                now = time.monotonic()
                if state.rescan:
                    if now < state.rescan_not_before:
                        delay = min(_DEFERRED_LANE_RETRY_SECONDS, state.rescan_not_before - now)
                    else:
                        state.rescan = False
                        state.rescan_not_before = 0.0
                        state.pending.clear()
                        scan = True
                elif state.pending:
                    # FIFO among ready requests. A delayed retry must not
                    # block a new submission behind it.
                    request = next(
                        (key for key, due in state.pending.items() if due is None or due <= now),
                        None,
                    )
                    if request is None:
                        delay = min(
                            _DEFERRED_LANE_RETRY_SECONDS,
                            min(due for due in state.pending.values() if due is not None) - now,
                        )
                    else:
                        del state.pending[request]
                else:
                    # Retire atomically with admission, so a concurrent wakeup
                    # cannot be appended to a scheduler that is about to exit.
                    if _SCHEDULERS.get(key) is state:
                        del _SCHEDULERS[key]
                    return

                if delay > 0:
                    # Wait using the same lock as request admission. A new
                    # request or shutdown can wake us without a lost signal
                    # between deciding to sleep and releasing the lock.
                    state.wakeup.wait(timeout=delay)
                    continue
            if not scan:
                assert request is not None
                _schedule_item(services, request)
                continue

            try:
                item_ids = services.session_queue.get_recoverable_remote_worker_item_ids()
            except Exception as exc:
                services.logger.warning(f"Remote Workers: could not rescan queued jobs: {exc}")
                with _POOL_LOCK:
                    state.rescan = True
                    state.rescan_not_before = time.monotonic() + _DEFERRED_LANE_RETRY_SECONDS
                continue
            for recovered_id in item_ids:
                if _remote_shutdown_requested(services):
                    return
                _schedule_item(services, int(recovered_id))
    finally:
        with _POOL_LOCK:
            if _SCHEDULERS.get(key) is state:
                del _SCHEDULERS[key]

            retained_pools = [
                pool
                for pool_key, pool in _POOLS.items()
                if pool_key[0] == key and (pool._permanent_failures or pool._transient_handoffs)
            ]

        # Recheck registry ownership and activity outside the global lock.
        for pool in retained_pools:
            _reclaim_idle_pool(pool)


def schedule_remote_worker_pools(item_ids: list[int], services: Any) -> None:
    """Coalesce asynchronous pool startup without dropping admitted queue work."""
    _enqueue_pool_requests(item_ids, services)


def _defer_worker_lanes(item_ids: list[int], services: Any, worker_key: str) -> None:
    """Retry an authorized worker later using persisted queue roots."""
    _enqueue_pool_requests(item_ids, services, worker_key=worker_key)


def _enqueue_pool_requests(item_ids: list[int], services: Any, *, worker_key: str | None = None) -> None:
    if not item_ids or _remote_shutdown_requested(services):
        return

    queue = getattr(services, "session_queue", None)
    if queue is None:
        services.logger.warning("Remote Workers: cannot schedule pools without an initialized queue service")
        return

    key = id(queue)
    with _POOL_LOCK:
        if _remote_shutdown_requested(services):
            return
        state = _SCHEDULERS.get(key)
        if state is None:
            state = _PoolScheduler()
            _SCHEDULERS[key] = state
        if not state.rescan:
            due = time.monotonic() + _DEFERRED_LANE_RETRY_SECONDS if worker_key is not None else None
            for item_id in item_ids:
                request = int(item_id) if worker_key is None else (int(item_id), worker_key)
                # Duplicate retry hints do not postpone an already queued retry.
                state.pending.setdefault(request, due)
                if len(state.pending) > _MAX_PENDING_SCHEDULE_IDS:
                    state.pending.clear()
                    state.rescan = True
                    # Recovery reads the full persisted graph and rechecks its
                    # destinations. Throttle repeated overflow during contention.
                    state.rescan_not_before = due if due is not None else 0.0
                    break
        if state.thread is not None:
            state.wakeup.notify()
            return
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
            # Preserve bounded pending work for the next scheduling wakeup.
            state.thread = None
            services.logger.warning(f"Remote Workers: could not start pool scheduler: {exc}")


def active_remote_item_ids(services: Any, user_id: str) -> set[int]:
    """Snapshot the owner's active remote items for this queue service."""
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
            scheduler.rescan = False
            scheduler.wakeup.notify()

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
