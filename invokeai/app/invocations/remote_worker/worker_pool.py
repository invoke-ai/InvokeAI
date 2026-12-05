from __future__ import annotations

import json
import re
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from invokeai.app.invocations.primitives import ImageOutput, VideoOutput
from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_ID as _AUTOMATIC_NODE_ID,
)
from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_TYPE as _AUTOMATIC_NODE_TYPE,
)
from invokeai.app.invocations.remote_worker.remote_client import RemoteInvokeError
from invokeai.app.services.shared.invocation_context import InvocationContextData, build_invocation_context

# A local worker that looks idle but cannot claim must not strand remote work.
_LOCAL_PREFERENCE_GRACE_SECONDS = 1.0

_POOL_LOCK = threading.Lock()
_POOLS: dict[tuple[int, str, str], "_RemoteWorkerPool"] = {}
_REMOTE_SHUTDOWN_TIMEOUT_SECONDS = 10.0
_SLOT_LOCKS_GUARD = threading.Lock()
_SLOT_LOCKS: dict[str, "_RemoteHostSlots"] = {}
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


def _split_urls(primary: str, additional: str) -> list[str]:
    raw: list[str] = []
    if primary.strip():
        raw.append(primary.strip())
    raw.extend(part.strip() for part in re.split(r"[,;\n\r]+", additional or "") if part.strip())

    seen: set[str] = set()
    result: list[str] = []
    for value in raw:
        normalized = value.rstrip("/")
        key = normalized.casefold()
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

    for helper in graph.nodes.values():
        if _node_type(helper) != _AUTOMATIC_NODE_TYPE:
            continue
        if _node_value(helper, "dispatch_mode") != "Remote Only":
            continue

        settings = _settings_from_helper(helper)
        if settings is None or not settings.workers:
            raise RemoteWorkerConfigurationError("Remote Only requires at least one enabled remote worker.")

        from invokeai.app.invocations.remote_worker.credential_vault import normalize_url

        for worker in settings.workers:
            try:
                normalize_url(worker.url)
            except ValueError as exc:
                raise RemoteWorkerConfigurationError("Remote Only requires valid HTTP or HTTPS worker URLs.") from exc


def _settings_for_queue_item(queue_item: Any) -> PoolSettings | None:
    helper = _helper_for_queue_item(queue_item)
    return _settings_from_helper(helper) if helper is not None else None


def _matching_worker(settings: PoolSettings, worker: WorkerSpec) -> WorkerSpec | None:
    return next(
        (candidate for candidate in settings.workers if candidate.url.casefold() == worker.url.casefold()), None
    )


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


def _slot_lock(worker: WorkerSpec) -> _RemoteHostSlots:
    """Return the same host limiter for every lane and primary user."""
    key = worker.url.rstrip("/").casefold()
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


def _park_remote_only_items(services: Any, queue_id: str, user_id: str) -> None:
    queue = services.session_queue
    for item_id in _queue_item_ids(services, queue_id=queue_id, user_id=user_id, statuses=("pending",)):
        try:
            item = queue.get_queue_item(item_id)
        except Exception:
            continue
        settings = _settings_for_queue_item(item)
        if settings is None or settings.mode != "Remote Only":
            continue
        # Park only items that are still pending.
        queue.transition_queue_item_if_status(item_id, "waiting", ("pending",), queue_item=item)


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


def _requeue(services: Any, item_id: int, settings: PoolSettings, reason: str) -> None:
    target = "waiting" if settings.mode == "Remote Only" else "pending"
    transitioned = services.session_queue.transition_queue_item_if_status(item_id, target, ("in_progress",))
    if transitioned is not None:
        services.logger.warning(f"Remote Workers: returned local item {item_id} to {target}: {reason}")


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

    services.events.emit_invocation_started(queue_item=event_item, invocation=synthetic)
    services.events.emit_invocation_complete(queue_item=event_item, invocation=synthetic, output=output)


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
        )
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

    image_dtos: list[Any] = []
    video_dtos: list[Any] = []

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
        video_bytes = client.download_video(remote_name)
        _check_import_canceled(services, queue_item)
        video_dtos.append(
            save_local_video(
                services=services,
                queue_item=queue_item,
                invocation=invocation,
                video_bytes=video_bytes,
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


def _fail_imported_result_settlement(services: Any, queue_item: Any, worker: WorkerSpec, message: str) -> str:
    """Do not requeue an already imported result just because its settlement failed."""
    item_id = int(queue_item.item_id)
    status = _status(services, item_id)
    if status != "in_progress":
        return "canceled" if status == "cancelled" else status
    try:
        settled = services.session_queue.fail_queue_item(
            item_id=item_id,
            error_type="RemoteInvokeError",
            error_message=message,
            error_traceback="",
        )
    except Exception as exc:
        # A failed database write must not send imported work back to another renderer.
        services.logger.error(
            f"Remote Workers [{worker.name}]: could not record result settlement failure for item {item_id}; "
            f"remote output cleanup skipped: {exc}"
        )
        status = _status(services, item_id)
        return "canceled" if status == "cancelled" else status
    return str(settled.status)


def _cancel_remote(
    client: Any,
    remote_item_id: int,
    services: Any,
    worker: WorkerSpec,
) -> bool:
    try:
        client.cancel_queue_item(remote_item_id, "default")
    except Exception as exc:
        services.logger.warning(f"Remote Workers [{worker.name}]: cancellation request failed: {exc}")

    for _ in range(61):
        try:
            item = client.get_item(remote_item_id, "default")
        except Exception:
            return False

        status = str(item.get("status") or "").lower()
        if status in {"completed", "canceled", "cancelled", "failed"}:
            if status != "failed":
                try:
                    client.delete_queue_item(remote_item_id, "default")
                except Exception as exc:
                    services.logger.warning(
                        f"Remote Workers [{worker.name}]: could not delete canceled remote queue item "
                        f"{remote_item_id}: {exc}"
                    )
            return True

        time.sleep(0.5)

    return False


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

    client, remote_item_id, board_id, input_image_names, input_video_names = _dispatch_remote(
        services,
        queue_item,
        invocation,
        settings,
        worker,
    )
    event_item = _emit_started(services, queue_item, invocation, worker)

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
            if remote_stopped:
                _cleanup_remote_inputs(
                    client,
                    services,
                    settings,
                    input_image_names,
                    input_video_names,
                    reason="remote job timed out",
                )
            raise RemoteInvokeError(
                f"{worker.name} remote item {remote_item_id} timed out after {settings.timeout_seconds:g}s"
            )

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
                )
            except _RemoteImportCanceled:
                return "canceled"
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

            item_id = int(queue_item.item_id)
            local_status = _status(services, item_id)
            if local_status != "in_progress":
                return "canceled" if local_status == "cancelled" else local_status

            # Completion triggers a frontend history read; persist the results first.
            persisted = _persist_remote_results(services, queue_item, worker, phase="initial write")
            if not persisted and _status(services, item_id) == "in_progress":
                persisted = _persist_remote_results(services, queue_item, worker, phase="retry")

            local_status = _status(services, item_id)
            if local_status != "in_progress":
                return "canceled" if local_status == "cancelled" else local_status
            if not persisted:
                return _fail_imported_result_settlement(
                    services,
                    queue_item,
                    worker,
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
                return _fail_imported_result_settlement(
                    services,
                    queue_item,
                    worker,
                    "Remote media was imported but local completion could not be confirmed. "
                    "Remote output cleanup was skipped.",
                )

            if settled.status == "completed":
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
            return str(settled.status)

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

                    _emit_progress(
                        services,
                        event_item,
                        invocation,
                        worker,
                        message=str(preview.get("message") or "Rendering"),
                        percentage=percentage,
                        image=progress_image_from_remote(preview),
                        revision=revision,
                    )
                    last_signature = signature
            elif last_signature is None:
                _emit_progress(
                    services,
                    event_item,
                    invocation,
                    worker,
                    message="Rendering",
                )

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
        self._lanes: dict[tuple[str, int], threading.Thread] = {}
        self._capacity_cache: dict[str, tuple[int, float]] = {}

    def _is_stopping(self) -> bool:
        return self._stop_event.is_set() or _remote_shutdown_requested(self.services)

    def ensure_workers(self, workers: tuple[WorkerSpec, ...]) -> None:
        with self._guard:
            for worker in workers:
                if self._is_stopping():
                    return
                key = worker.url.rstrip("/").casefold()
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
                _slot_lock(worker).set_capacity(capacity)
                for lane_number in range(capacity):
                    if self._is_stopping():
                        return
                    lane_key = (key, lane_number)
                    thread = self._lanes.get(lane_key)
                    if thread is not None and thread.is_alive():
                        continue

                    thread = threading.Thread(
                        target=self._run_lane,
                        args=(worker,),
                        daemon=True,
                        name=f"invokeai-remote-pool-{worker.name}-{lane_number + 1}",
                    )
                    self._lanes[lane_key] = thread
                    thread.start()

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
                del self._lanes[lane_key]
                return True
        return True

    def _run_lane(self, worker: WorkerSpec) -> None:
        excluded: set[int] = set()
        idle_checks = 0
        last_unavailable_log = 0.0
        local_preference_first_seen: float | None = None

        while not self._is_stopping():
            _park_remote_only_items(self.services, self.queue_id, self.user_id)

            if not _has_eligible_item(
                self.services,
                queue_id=self.queue_id,
                user_id=self.user_id,
                worker=worker,
                excluded=excluded,
            ):
                local_preference_first_seen = None
                idle_checks += 1
                if idle_checks >= 4:
                    if self._retire_idle_lane(worker, excluded):
                        return
                    idle_checks = 0
                time.sleep(0.25)
                continue

            idle_checks = 0
            if _queue_is_paused(self.services):
                local_preference_first_seen = None
                time.sleep(0.25)
                continue

            lock = _slot_lock(worker)
            if not lock.acquire(blocking=False):
                time.sleep(0.05)
                continue

            try:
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
                    time.sleep(2.0)
                    continue

                # Availability may have been checked during Pause or shutdown.
                if self._is_stopping():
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
                    claimed = _claim_for_worker(
                        self.services,
                        queue_id=self.queue_id,
                        user_id=self.user_id,
                        worker=worker,
                        excluded=excluded,
                        local_reservation=local_reservation,
                    )
                    if claimed is not None:
                        self._active_item_ids.add(int(claimed[0].item_id))
                if claimed is None:
                    time.sleep(0.05)
                    continue

                local_preference_first_seen = None
                queue_item, settings, job_worker = claimed
                try:
                    outcome = _run_remote_job(
                        self.services,
                        queue_item,
                        settings,
                        job_worker,
                    )
                except Exception as exc:
                    excluded.add(int(queue_item.item_id))
                    _requeue(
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
                        self._active_item_ids.discard(int(queue_item.item_id))

                if outcome == "canceled":
                    continue
            finally:
                lock.release()


def ensure_remote_worker_pool(services: Any, item_id: int) -> bool:
    if _remote_shutdown_requested(services):
        return False
    try:
        item = services.session_queue.get_queue_item(int(item_id))
    except Exception:
        return False

    settings = _settings_for_queue_item(item)
    if settings is None:
        return False

    key = (id(services.session_queue), str(item.queue_id), str(item.user_id))
    with _POOL_LOCK:
        if _remote_shutdown_requested(services):
            return False
        pool = _POOLS.get(key)
        if pool is None:
            pool = _RemoteWorkerPool(services, key[1], key[2])
            _POOLS[key] = pool

    pool.ensure_workers(settings.workers)
    return True


def schedule_remote_worker_pools(item_ids: list[int], services: Any) -> None:
    """Start remote execution lanes without blocking queue admission."""
    if not item_ids or _remote_shutdown_requested(services):
        return

    def start_pools() -> None:
        for item_id in item_ids:
            if _remote_shutdown_requested(services):
                return
            try:
                ensure_remote_worker_pool(services, int(item_id))
            except Exception as exc:
                services.logger.warning(f"Remote Workers: could not schedule queue item {item_id}: {exc}")

    try:
        threading.Thread(
            target=start_pools,
            daemon=True,
            name="invokeai-remote-pool-start",
        ).start()
    except Exception as exc:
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

        keys = [key for key in _POOLS if key[0] == id(queue)]
        pools = [_POOLS.pop(key) for key in keys]
        for pool in pools:
            pool._stop_event.set()

    if not pools:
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
