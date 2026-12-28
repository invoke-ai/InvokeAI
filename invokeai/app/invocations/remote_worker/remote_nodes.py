import json
import time
from itertools import count
from typing import TYPE_CHECKING, Any, Literal
from urllib.error import HTTPError
from uuid import uuid4

from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
    strip_automatic_remote_worker_nodes,
)
from invokeai.app.invocations.remote_worker.errors import (
    RemoteInvokeError,
    RemoteLocalPreparationError,
    RemoteRetryableError,
    is_transient_remote_error,
)
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.invocation_api import (
    BaseInvocation,
    BaseInvocationOutput,
    InputField,
    InvocationContext,
    OutputField,
    invocation,
    invocation_output,
)

if TYPE_CHECKING:
    from invokeai.app.invocations.remote_worker.remote_client import RemoteInvokeClient


_PREPARATION_CANCEL_POLL_INTERVAL = 0.25
_TRANSFER_ATTEMPT_SEQUENCE = count(1)


def _remote_client(remote_url: str, user_id: str = "") -> "RemoteInvokeClient":
    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig, RemoteInvokeClient

    return RemoteInvokeClient(RemoteConfig.from_url(base_url=remote_url, user_id=user_id))


def _emit_model_transfer_progress(
    *,
    transfer_id: int,
    transfer_attempt_id: str,
    claim_sequence: int,
    attempt_sequence: int,
    context: InvocationContext,
    invocation: Any,
    remote_index: int,
    model: Any,
    directory: bool,
    phase: str,
    job: dict[str, Any] | None = None,
    error: str = "",
) -> None:
    """Send model transfer progress to the queue item's owner."""
    queue_item = context._data.queue_item
    backend_item_id = int(getattr(queue_item, "item_id", 0) or 0)
    if backend_item_id < 1:
        return
    job = job or {}
    payload = {
        "backend_item_id": backend_item_id,
        "transfer_attempt_id": transfer_attempt_id,
        "claim_sequence": claim_sequence,
        "attempt_sequence": attempt_sequence,
        "remote_index": remote_index,
        "model_hash": model.hash,
        "name": model.name,
        "directory": directory,
        "phase": phase,
        "bytes": max(0, int(job.get("bytes") or 0)),
        "total_bytes": max(0, int(job.get("total_bytes") or 0)),
    }
    if error:
        payload["error"] = str(error)[:2048]

    try:
        from invokeai.app.invocations.remote_worker.model_transfer_state import (
            ModelTransferNotification,
            set_model_transfer_notification,
        )
        from invokeai.app.services.events.events_common import InvocationProgressEvent

        # Clear the proof before publishing settlement or retry; unregister also clears it on every exit.
        notification = (
            ModelTransferNotification(
                queue_id=queue_item.queue_id,
                user_id=queue_item.user_id,
                item_id=backend_item_id,
                claim_sequence=claim_sequence,
                attempt_id=transfer_attempt_id,
            )
            if phase in {"preparing", "waiting", "downloading", "installing", "verifying"}
            else None
        )
        set_model_transfer_notification(transfer_id, notification)
        source_id = queue_item.session.prepared_source_mapping.get(invocation.id, invocation.id)
        context._services.events.dispatch(
            InvocationProgressEvent(
                queue_id=queue_item.queue_id,
                item_id=queue_item.item_id,
                batch_id=queue_item.batch_id,
                origin=queue_item.origin,
                destination=queue_item.destination,
                user_id=queue_item.user_id,
                session_id=queue_item.session_id,
                invocation=invocation.get_event_invocation(),
                invocation_source_id=source_id,
                message="[[IRW_MODEL_TRANSFER]]" + json.dumps(payload, separators=(",", ":")),
                percentage=None,
            )
        )
    except Exception as exc:
        # A failed UI notification must never fail a model transfer.
        context.logger.debug(f"Could not emit remote model transfer progress: {exc}")


class RemoteModelTransferCancelled(CanceledException):
    """The local generation was canceled while preparing a worker model."""


def _remote_model_matches_local(
    remote_client: "RemoteInvokeClient",
    model: Any,
    candidate: dict[str, Any],
    expected_layout: tuple[str, str] | None = None,
) -> bool:
    """True only when a same-hash remote record also has a compatible on-disk layout."""
    from invokeai.app.invocations.remote_worker.model_transfer import model_layout_signature

    payload = candidate.get("model") if isinstance(candidate.get("model"), dict) else candidate
    if str(payload.get("hash") or "").strip() != model.hash:
        return False

    # A single model file has no subdirectory layout to validate; the content hash
    # already identifies its bytes.
    if model.path.is_file():
        return True

    key = str(payload.get("key") or "").strip()
    if not key:
        return False
    local_kind, local_signature = expected_layout or model_layout_signature(model.path)
    try:
        remote_layout = remote_client.get_model_layout(key)
    except RemoteInvokeError as exc:
        if "HTTP 404" in str(exc):
            return False
        raise
    return (
        str(remote_layout.get("kind") or "") == local_kind
        and str(remote_layout.get("signature") or "") == local_signature
    )


def _find_compatible_remote_model(remote_client: "RemoteInvokeClient", model: Any) -> dict[str, Any] | None:
    """Find a remote copy matching the model hash and, for directories, its on-disk layout."""
    from invokeai.app.invocations.remote_worker.model_transfer import model_layout_signature

    if model.path.is_file():
        return remote_client.get_model_by_hash(model.hash)

    expected_layout = model_layout_signature(model.path)
    for candidate in remote_client.list_models():
        payload = candidate.get("model") if isinstance(candidate.get("model"), dict) else candidate
        if str(payload.get("hash") or "").strip() != model.hash:
            continue
        if _remote_model_matches_local(remote_client, model, candidate, expected_layout):
            return candidate
    return None


def _transfer_missing_model_to_remote(
    *,
    context: InvocationContext,
    invocation: Any,
    remote_client: "RemoteInvokeClient",
    remote_index: int,
    identifier: dict[str, Any],
    transfer_host: str,
    timeout_seconds: int,
) -> None:
    """Transfer one missing model, observing native queue cancellation throughout preparation and installation."""
    from invokeai.app.invocations.remote_worker.diffusers_transfer import TemporaryDirectoryModelServer
    from invokeai.app.invocations.remote_worker.model_transfer import (
        ModelTransferError,
        TemporaryModelServer,
        _require_transfer_server_enabled,
        redact_transfer_error,
        resolve_local_model_file,
    )
    from invokeai.app.invocations.remote_worker.model_transfer_state import (
        another_generation_needs_model,
        register_model_transfer,
        unregister_model_transfer,
    )
    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteModelTransferCapacityError,
        RemoteModelUnavailableError,
    )

    try:
        _require_transfer_server_enabled()
        model = resolve_local_model_file(context._services, identifier)
    except ModelTransferError as exc:
        raise RemoteInvokeError(str(exc)) from exc

    existing = _find_compatible_remote_model(remote_client, model)
    if existing is not None:
        return

    transfer_id, transfer = register_model_transfer(remote_client.config.base_url, model.hash)
    transfer_attempt_id = uuid4().hex
    # The persisted claim version orders attempts across restarts; the local sequence orders models within a claim.
    claim_sequence = getattr(context._data.queue_item, "status_sequence", None) or 0
    attempt_sequence = next(_TRANSFER_ATTEMPT_SEQUENCE)
    is_directory = model.path.is_dir()
    job_id: int | None = None
    status = ""
    cancel_sent = False
    source_needed = False
    cancel_notified = False
    cancel_started: float | None = None
    cancel_error_logged = False
    lock_acquired = False
    transfer_url = ""
    next_preparation_poll: float | None = None

    def cancelled() -> bool:
        from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

        if transfer.cancel_requested.is_set():
            return True
        try:
            item = context._services.session_queue.get_queue_item(int(context._data.queue_item.item_id))
        except SessionQueueItemNotFoundError:
            is_cancelled = True
        except Exception:
            return False
        else:
            is_cancelled = str(getattr(item.status, "value", item.status)).lower() in {"canceled", "cancelled"}
        if is_cancelled:
            transfer.cancel_requested.set()
        return is_cancelled

    def notify_cancelled() -> None:
        nonlocal cancel_notified
        if cancel_notified:
            return
        cancel_notified = True
        _emit_model_transfer_progress(
            transfer_id=transfer_id,
            transfer_attempt_id=transfer_attempt_id,
            claim_sequence=claim_sequence,
            attempt_sequence=attempt_sequence,
            context=context,
            invocation=invocation,
            remote_index=remote_index,
            model=model,
            directory=is_directory,
            phase="cancelled",
        )

    def preparation_should_cancel() -> bool:
        nonlocal next_preparation_poll
        # Hashing checks cancellation for every chunk. Only poll the persisted
        # queue at intervals; the cancellation event and shared ownership remain live.
        if not transfer.cancel_requested.is_set():
            now = time.monotonic()
            if next_preparation_poll is not None and now < next_preparation_poll:
                return False
            next_preparation_poll = now + _PREPARATION_CANCEL_POLL_INTERVAL
        if not cancelled():
            return False
        notify_cancelled()
        return not another_generation_needs_model(transfer)

    def request_cancel() -> None:
        nonlocal cancel_sent, cancel_error_logged
        if job_id is None or cancel_sent:
            return
        try:
            remote_client.cancel_model_transfer(job_id)
        except Exception as exc:
            if not cancel_error_logged:
                context.logger.warning(
                    f"Remote #{remote_index}: model install job {job_id} cancellation request failed: "
                    f"{redact_transfer_error(str(exc), transfer_url)}"
                )
                cancel_error_logged = True
        else:
            cancel_sent = True

    def check_cancellation() -> None:
        nonlocal cancel_started
        if not cancelled():
            return
        notify_cancelled()
        if job_id is None:
            # Continue preparing a shared install if another generation still needs it.
            if another_generation_needs_model(transfer):
                return
            raise RemoteModelTransferCancelled("Remote model transfer cancelled")
        if status in {"completed", "error", "cancelled", "canceled", "failed"}:
            raise RemoteModelTransferCancelled("Remote model transfer cancelled")
        # Keep the shared install and transfer server alive for other waiting generations.
        if another_generation_needs_model(transfer):
            return
        if cancel_sent and source_needed:
            # Another primary is still downloading from this temporary server.
            # The normal transfer deadline still bounds its lifetime.
            cancel_started = None
            return
        if cancel_started is None:
            cancel_started = time.monotonic()
        # Do not interrupt InvokeAI while it moves/registers an already-downloaded model.
        if status in {"running", "installing"}:
            if time.monotonic() - cancel_started > 90:
                raise RemoteModelTransferCancelled("Remote model transfer cancelled during installation")
            return
        if not cancel_sent:
            request_cancel()
            if cancel_sent:
                cancel_started = time.monotonic()
        # A missing/unresponsive worker must not keep the primary server alive indefinitely.
        if time.monotonic() - cancel_started > 30:
            context.logger.warning(
                f"Remote #{remote_index}: model install job {job_id} cancellation could not be confirmed"
            )
            raise RemoteModelTransferCancelled("Remote model transfer cancellation not confirmed")

    def report_install_progress(job: dict[str, Any]) -> None:
        if cancelled() or status in {"error", "canceled", "cancelled"}:
            # The exception boundary below decides whether to retry or report a terminal result.
            return
        phase = {
            "waiting": "waiting",
            "downloading": "downloading",
            "downloads_done": "downloading",
            "running": "installing",
            "installing": "installing",
            "completed": "verifying",
        }.get(status, "waiting")
        _emit_model_transfer_progress(
            transfer_id=transfer_id,
            transfer_attempt_id=transfer_attempt_id,
            claim_sequence=claim_sequence,
            attempt_sequence=attempt_sequence,
            context=context,
            invocation=invocation,
            remote_index=remote_index,
            model=model,
            directory=is_directory,
            phase=phase,
            job=job,
        )

    try:
        while not lock_acquired:
            if cancelled():
                notify_cancelled()
                raise RemoteModelTransferCancelled("Remote model transfer cancelled")
            lock_acquired = transfer.shared_lock.acquire(timeout=0.25)
        check_cancellation()
        if _find_compatible_remote_model(remote_client, model) is not None:
            return
        check_cancellation()
        _emit_model_transfer_progress(
            transfer_id=transfer_id,
            transfer_attempt_id=transfer_attempt_id,
            claim_sequence=claim_sequence,
            attempt_sequence=attempt_sequence,
            context=context,
            invocation=invocation,
            remote_index=remote_index,
            model=model,
            directory=is_directory,
            phase="preparing",
        )
        from invokeai.app.services.config.config_default import get_config
        from invokeai.app.util.remote_worker_security import resolve_model_transfer_host

        transfer_host = resolve_model_transfer_host(transfer_host, get_config().remote_worker_model_transfer_host)
        server = (
            TemporaryDirectoryModelServer(
                path=model.path,
                remote_url=remote_client.config.base_url,
                advertise_host=transfer_host,
                should_cancel=preparation_should_cancel,
            )
            if is_directory
            else TemporaryModelServer(
                model=model, remote_url=remote_client.config.base_url, advertise_host=transfer_host
            )
        )
        with server:
            transfer_url = server.url
            check_cancellation()
            size = (
                sum(file.size for file in server.files)
                if isinstance(server, TemporaryDirectoryModelServer)
                else model.path.stat().st_size
            )
            context.logger.warning(
                f"Remote #{remote_index}: required model '{model.name}' is missing; "
                f"serving {model.path.name} ({size / (1024**3):.2f} GiB) directly from this InvokeAI host over the LAN"
            )
            context.logger.info(f"Remote #{remote_index}: temporary model transfer endpoint ready")
            if is_directory:
                assert isinstance(server, TemporaryDirectoryModelServer)
                manifest = server.manifest(name=model.name, model_hash=model.hash)
                manifest["kind"] = "directory"
            else:
                manifest = server.manifest(should_cancel=preparation_should_cancel)
            check_cancellation()
            job = remote_client.install_model_transfer(manifest)
            try:
                job_id = int(job.get("id"))
            except (TypeError, ValueError) as exc:
                raise RemoteInvokeError(f"Remote model installer returned no usable job id: {job}") from exc
            status = str(job.get("status") or "").lower()
            context.logger.info(
                f"Remote #{remote_index}: InvokeAI model install job {job_id} started for '{model.name}'"
            )

            started = time.monotonic()
            deadline = started + float(timeout_seconds)
            poll_failures = 0
            while True:
                check_cancellation()
                try:
                    job = remote_client.get_model_transfer_job(job_id)
                except RemoteInvokeError as exc:
                    if cancelled() and cancel_sent and "HTTP 404" in str(exc):
                        raise RemoteModelTransferCancelled("Remote model transfer cancelled") from exc
                    cause = exc.__cause__
                    if isinstance(cause, HTTPError) and cause.code == 404:
                        # The receiver may have restarted or evicted the handle.
                        # A new preparation checks for an installed model first.
                        raise RemoteRetryableError(
                            "Remote model transfer handle is no longer available; recheck the worker model."
                        ) from None
                    # This operation only polls receiver status, so a socket
                    # OSError without a specific errno is also retryable here.
                    transient = is_transient_remote_error(exc) or (type(cause) is OSError and cause.errno is None)
                    if not transient:
                        raise
                    poll_failures += 1
                    if poll_failures >= 3 or time.monotonic() >= deadline:
                        raise RemoteRetryableError(
                            "Remote model transfer polling interrupted; retry after reconnecting."
                        ) from None
                    # A brief loss of status polling need not destroy the
                    # temporary source used by other primaries. Retry reads
                    # only, within the existing transfer deadline.
                    time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
                    if time.monotonic() >= deadline:
                        raise RemoteRetryableError(
                            "Remote model transfer polling interrupted; retry after reconnecting."
                        ) from None
                    continue
                poll_failures = 0
                status = str(job.get("status") or "").lower()
                source_needed = job.get("source_needed") is True
                report_install_progress(job)
                check_cancellation()
                if status == "completed":
                    break
                if status in {"error", "canceled", "cancelled"}:
                    # Older receivers omit retryable. Treat unclassified terminal
                    # failures conservatively, without guessing from their text.
                    if status == "error" and job.get("retryable") is True:
                        raise RemoteRetryableError("Remote model download interrupted; retry model preparation.")
                    detail = job.get("error") or job.get("error_type") or "unknown installation error"
                    raise RemoteModelUnavailableError(
                        f"Remote model install job {job_id} ended with status '{status}': {detail}"
                    )
                if time.monotonic() >= deadline:
                    raise RemoteInvokeError(
                        f"Remote model install job {job_id} timed out after {timeout_seconds:g} seconds"
                    )
                time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
            context.logger.info(f"Remote #{remote_index}: model install job {job_id} completed with status {status}")

        check_cancellation()
        installed = _find_compatible_remote_model(remote_client, model)
        check_cancellation()
        if installed is None:
            raise RemoteModelUnavailableError(
                f"Remote #{remote_index}: '{model.name}' finished installing but hash {model.hash} "
                "was not found in the remote model manager"
            )
        _emit_model_transfer_progress(
            transfer_id=transfer_id,
            transfer_attempt_id=transfer_attempt_id,
            claim_sequence=claim_sequence,
            attempt_sequence=attempt_sequence,
            context=context,
            invocation=invocation,
            remote_index=remote_index,
            model=model,
            directory=is_directory,
            phase="completed",
        )
        remote_payload = installed.get("model") if isinstance(installed.get("model"), dict) else installed
        context.logger.info(
            f"Remote #{remote_index}: verified transferred model '{model.name}' by hash/layout; "
            f"remote key={remote_payload.get('key', 'unknown')}"
        )
    except RemoteModelTransferCancelled:
        notify_cancelled()
        raise
    except Exception as exc:
        detail = redact_transfer_error(str(exc), transfer_url)
        if cancelled():
            notify_cancelled()
            if detail != str(exc):
                raise RemoteModelTransferCancelled("Remote model transfer cancelled") from None
            raise RemoteModelTransferCancelled("Remote model transfer cancelled") from exc
        retrying = isinstance(exc, RemoteModelTransferCapacityError) or is_transient_remote_error(exc)
        _emit_model_transfer_progress(
            transfer_id=transfer_id,
            transfer_attempt_id=transfer_attempt_id,
            claim_sequence=claim_sequence,
            attempt_sequence=attempt_sequence,
            context=context,
            invocation=invocation,
            remote_index=remote_index,
            model=model,
            directory=is_directory,
            phase="retrying" if retrying else "failed",
            error="" if retrying else detail,
        )
        if detail != str(exc):
            # Preserve the terminal classification while dropping the original
            # exception chain, which may contain the transfer capability URL.
            if isinstance(exc, RemoteModelUnavailableError):
                raise RemoteModelUnavailableError(detail) from None
            if isinstance(exc, RemoteModelTransferCapacityError):
                raise RemoteModelTransferCapacityError(detail) from None
            if is_transient_remote_error(exc):
                raise RemoteRetryableError(detail) from None
            raise RemoteInvokeError(detail) from None
        if isinstance(exc, ModelTransferError):
            raise RemoteInvokeError(detail) from exc
        raise
    finally:
        try:
            # A timeout or failed poll can abandon an otherwise live request.
            # Detach it even if the generation was not explicitly cancelled.
            # Receiver-side cancellation preserves other requests and native installation.
            if status not in {"completed", "error", "cancelled", "canceled", "failed"}:
                request_cancel()
        finally:
            if lock_acquired:
                transfer.shared_lock.release()
            unregister_model_transfer(transfer_id)


def _strip_helper_nodes(graph: dict[str, Any]) -> None:
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        raise RemoteInvokeError("Current workflow graph does not contain a nodes object")

    strip_automatic_remote_worker_nodes(graph)
    if not nodes:
        raise RemoteInvokeError("Nothing remains after removing the internal Remote Worker dispatch helper.")


def _disable_graph_cache(graph: dict[str, Any]) -> None:
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        return
    for node in nodes.values():
        if isinstance(node, dict):
            node["use_cache"] = False


def _find_media_references(value: Any, found: set[str]) -> None:
    if isinstance(value, list):
        for item in value:
            _find_media_references(item, found)
        return
    if not isinstance(value, dict):
        return
    image_name = value.get("image_name")
    video_name = value.get("video_name")
    if isinstance(image_name, str) and image_name:
        found.add(f"image:{image_name}")
    if isinstance(video_name, str) and video_name:
        found.add(f"video:{video_name}")
    for child in value.values():
        _find_media_references(child, found)


def _graph_media_references(graph: dict[str, Any]) -> list[str]:
    found: set[str] = set()
    nodes = graph.get("nodes")
    if isinstance(nodes, dict):
        for node in nodes.values():
            _find_media_references(node, found)
    return sorted(found)


def _remap_media_names(value: Any, images: dict[str, str], videos: dict[str, str]) -> int:
    """Rewrite typed media references in nested fields, not unrelated strings."""
    changed = 0
    if isinstance(value, list):
        for entry in value:
            changed += _remap_media_names(entry, images, videos)
    elif isinstance(value, dict):
        for field, mapped in (("image_name", images), ("video_name", videos)):
            original = value.get(field)
            if isinstance(original, str) and original in mapped:
                value[field] = mapped[original]
                changed += 1
        for entry in value.values():
            changed += _remap_media_names(entry, images, videos)
    return changed


def restore_primary_input_metadata(metadata: str | None, images: dict[str, str], videos: dict[str, str]) -> str | None:
    """Translate only this dispatch's uploaded input names back to primary names."""
    if metadata is None or not (images or videos):
        return metadata
    # The client validates that metadata is a JSON object before returning it.
    value = json.loads(metadata)
    if not _remap_media_names(value, images, videos):
        return metadata
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _transfer_source_videos_to_remote(
    *,
    context: InvocationContext,
    remote_client: "RemoteInvokeClient",
    graph: dict[str, Any],
    video_names: list[str],
    remote_index: int,
    uploaded_to_primary: dict[str, str],
) -> None:
    """Copy every distinct local video once per worker before enqueueing the graph."""
    for local_name in video_names:
        try:
            # InvocationContext performs the authenticated queue owner's read-access check.
            local_path = context.videos.get_path(local_name)
        except Exception as exc:
            raise RemoteLocalPreparationError(
                f"Remote #{remote_index}: cannot read primary source video '{local_name}': {exc}"
            ) from exc
        try:
            remote_name = remote_client.upload_input_video(local_path)
            if remote_name in uploaded_to_primary and uploaded_to_primary[remote_name] != local_name:
                raise RemoteInvokeError("Worker returned the same upload name for distinct primary inputs")
            uploaded_to_primary[remote_name] = local_name
        except Exception as exc:
            raise RemoteInvokeError(
                f"Remote #{remote_index}: could not transfer source video '{local_name}': {exc}"
            ) from exc
        context.logger.debug(f"Remote #{remote_index}: transferred input video '{local_name}' -> '{remote_name}'")

    mapped = {primary: remote for remote, primary in uploaded_to_primary.items()}
    changed = _remap_media_names(graph.get("nodes", {}), {}, mapped)
    context.logger.info(
        f"Remote #{remote_index}: remapped {changed} video field(s) from {len(mapped)} transferred source video(s)"
    )


def _transfer_source_images_to_remote(
    *,
    context: InvocationContext,
    remote_client: "RemoteInvokeClient",
    graph: dict[str, Any],
    image_names: list[str],
    remote_index: int,
    uploaded_to_primary: dict[str, str],
) -> None:
    """Copy every distinct local image once per worker before enqueueing the graph."""
    for local_name in image_names:
        try:
            # InvocationContext checks access for the authenticated queue owner.
            local_image = context.images.get_pil(local_name)
        except Exception as exc:
            raise RemoteLocalPreparationError(
                f"Remote #{remote_index}: cannot read primary source image '{local_name}': {exc}"
            ) from exc
        try:
            remote_name = remote_client.upload_input_image(local_image)
            if remote_name in uploaded_to_primary and uploaded_to_primary[remote_name] != local_name:
                raise RemoteInvokeError("Worker returned the same upload name for distinct primary inputs")
            uploaded_to_primary[remote_name] = local_name
        except Exception as exc:
            raise RemoteInvokeError(
                f"Remote #{remote_index}: could not transfer source image '{local_name}': {exc}"
            ) from exc
        context.logger.debug(f"Remote #{remote_index}: transferred input image '{local_name}' -> '{remote_name}'")
    # Never change the local source graph; `graph` is a per-worker deepcopy.
    mapped = {primary: remote for remote, primary in uploaded_to_primary.items()}
    changed = _remap_media_names(graph.get("nodes", {}), mapped, {})
    context.logger.info(
        f"Remote #{remote_index}: remapped {changed} image field(s) from {len(mapped)} transferred source image(s)"
    )


def _strip_remote_board_assignments(graph: dict[str, Any]) -> None:
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        return
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        if isinstance(node.get("board"), dict):
            node["board"] = None
        if "board_id" in node and node.get("board_id") is not None:
            node["board_id"] = None


@invocation_output("irw_builtin_remote_worker_dispatch_output")
class RemoteWorkerDispatchOutput(BaseInvocationOutput):
    started: bool = OutputField(description="Whether scheduling was accepted by the backend Remote Worker pool.")


# The AAA prefix prioritizes this helper when ready node classes are selected
# alphabetically without an explicit ready order.
@invocation(
    AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
    title="Remote Workers - Built-in Worker Pool",
    tags=["remote", "invokeai", "worker", "parallel", "workflow"],
    category="Remote Invoke",
    version="1.0.0",
    use_cache=False,
)
class AAARemoteWorkerDispatchInvocation(BaseInvocation):
    """Internal helper that connects a normal InvokeAI queue item to the backend Remote Worker pool."""

    result_destination: Literal["gallery", "canvas"] = InputField(
        default="gallery",
        ui_hidden=True,
        description="Internal: captured InvokeAI result destination (Gallery or Canvas).",
    )
    local_gallery_board_id: str = InputField(
        default="",
        ui_hidden=True,
        description="Internal: Gallery board captured when this workflow was queued.",
    )
    remote_url: str = InputField(
        default="",
        ui_hidden=True,
        description="Internal: primary remote InvokeAI URL.",
    )
    additional_remote_urls: str = InputField(
        default="",
        ui_hidden=True,
        description="Internal: additional remote InvokeAI URLs.",
    )
    dispatch_mode: Literal["Distributed", "Remote Only"] = InputField(
        default="Distributed",
        ui_hidden=True,
        description="Internal automatic worker-pool mode.",
    )
    remote_worker_names: str = InputField(
        default="[]",
        ui_hidden=True,
        description="Internal JSON list of user-defined worker names aligned with the configured URLs.",
    )
    keep_remote_copies: bool = InputField(
        default=False,
        ui_hidden=True,
        description="Keep transferred inputs and returned media on remote workers.",
    )
    auto_transfer_missing_models: bool = InputField(
        default=True,
        ui_hidden=True,
        description="Transfer supported missing models to a worker before rendering.",
    )
    model_transfer_host: str = InputField(
        default="",
        ui_hidden=True,
        description="Optional primary LAN host used by workers during model transfer.",
    )
    model_transfer_timeout_seconds: int = InputField(
        default=7200,
        ge=60,
        le=86400,
        ui_hidden=True,
        description="Maximum time to wait for a remote model transfer/install job.",
    )
    collector_poll_interval_seconds: float = InputField(
        default=0.75,
        ge=0.25,
        le=30.0,
        ui_hidden=True,
        description="How often worker-pool lanes poll remote progress and status.",
    )
    collector_timeout_seconds: int = InputField(
        default=14400,
        ge=10,
        le=86400,
        ui_hidden=True,
        description="Maximum wait per remote queued/rendering phase.",
    )

    def invoke(self, context: InvocationContext) -> RemoteWorkerDispatchOutput:
        if self.dispatch_mode == "Remote Only":
            raise RemoteInvokeError("Remote Only items must be dispatched by the remote worker pool.")
        if not context._services.configuration.remote_workers_enabled:
            return RemoteWorkerDispatchOutput(started=False)

        from invokeai.app.invocations.remote_worker.worker_pool import schedule_remote_worker_pools

        item_id = int(context._data.queue_item.item_id)
        started = schedule_remote_worker_pools([item_id], context._services)

        return RemoteWorkerDispatchOutput(started=started)
