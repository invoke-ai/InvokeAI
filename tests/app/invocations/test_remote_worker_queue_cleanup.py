"""Remote Worker pool cleanup for successful, failed and canceled worker jobs."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from invokeai.app.invocations.remote_worker import remote_nodes, worker_pool
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteInvokeClient,
    RemoteInvokeError,
    RemoteModelTransferCapacityError,
    RemoteModelUnavailableError,
)
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError


def _single_item_transition(item):
    """Simulate a guarded transition for a single queue item."""

    def transition(item_id, status, expected, **kwargs):
        assert item_id == item.item_id
        if item.status not in expected:
            return None
        item.status = status
        return item

    return transition


def _pool_settings(*, mode, workers, auto_transfer_missing_models):
    """Common settings for queue cleanup scenarios."""
    return worker_pool.PoolSettings(
        mode=mode,
        workers=workers,
        result_destination="gallery",
        local_gallery_board_id="",
        keep_remote_copies=False,
        auto_transfer_missing_models=auto_transfer_missing_models,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.25,
        timeout_seconds=60,
    )


def test_delete_queue_item_uses_authenticated_transport_and_empty_response():
    client = object.__new__(RemoteInvokeClient)
    client._request = Mock(return_value=b"")
    client.delete_queue_item(42, "worker queue")
    client._request.assert_called_once_with("DELETE", "/api/v1/queue/worker%20queue/i/42")


def _enable_real_result_recording(env, monkeypatch):
    invocation = Mock()
    invocation.id = "dispatch"
    invocation.model_copy.side_effect = lambda **kwargs: SimpleNamespace(id=kwargs["update"]["id"])

    event_item = SimpleNamespace(
        session=SimpleNamespace(
            prepared_source_mapping={},
            results={},
        )
    )

    env.services.events = SimpleNamespace(
        emit_invocation_started=Mock(),
        emit_invocation_complete=Mock(),
    )

    monkeypatch.setattr(worker_pool, "_helper_for_queue_item", lambda _: invocation)
    monkeypatch.setattr(worker_pool, "_emit_started", lambda *_args: event_item)
    monkeypatch.setattr(worker_pool, "_emit_result", env.real_emit_result)


@pytest.fixture
def pool_environment(monkeypatch, tmp_path):
    client = Mock()
    client.get_item.return_value = {"status": "completed"}
    client.delete_queue_item = Mock()

    queue_item = SimpleNamespace(
        item_id=321,
        user_id="user-1",
        session=SimpleNamespace(prepared_source_mapping={}, results={}),
    )
    invocation = SimpleNamespace(id="dispatch")
    persistence_order: list[str] = []

    def complete(*_args, **_kwargs):
        persistence_order.append("complete")
        return SimpleNamespace(status="completed")

    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=False, outputs_path=tmp_path),
        session_queue=SimpleNamespace(
            cancel_queue_item=Mock(),
            complete_queue_item=Mock(side_effect=complete),
            fail_queue_item=Mock(),
            save_queue_item_session=Mock(side_effect=lambda *_args, **_kwargs: persistence_order.append("persist")),
        ),
        logger=SimpleNamespace(info=Mock(), warning=Mock(), error=Mock(), debug=Mock()),
    )
    settings = _pool_settings(
        mode="Distributed",
        workers=(),
        auto_transfer_missing_models=False,
    )
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 2", slot=2)
    local_status = ["in_progress"]

    monkeypatch.setattr(worker_pool, "_helper_for_queue_item", lambda _item: invocation)
    real_dispatch = worker_pool._dispatch_remote
    dispatch = Mock(return_value=(client, 42, {}, {"input.png": "local.png"}, {"input.mp4": "local.mp4"}))
    monkeypatch.setattr(worker_pool, "_dispatch_remote", dispatch)
    monkeypatch.setattr(worker_pool, "_emit_started", lambda *_args, **_kwargs: queue_item)
    monkeypatch.setattr(worker_pool, "_emit_progress", lambda *_args, **_kwargs: None)
    real_emit_result = worker_pool._emit_result
    monkeypatch.setattr(worker_pool, "_emit_result", lambda *_args, **_kwargs: None)
    real_importer = worker_pool._import_completed
    importer = Mock(return_value=([], []))
    monkeypatch.setattr(worker_pool, "_import_completed", importer)
    services.session_queue.get_queue_item = Mock(side_effect=lambda _item_id: SimpleNamespace(status=local_status[0]))

    def run():
        return worker_pool._run_remote_job(
            services,
            queue_item,
            settings,
            worker,
        )

    return SimpleNamespace(
        run=run,
        dispatch=dispatch,
        real_dispatch=real_dispatch,
        client=client,
        importer=importer,
        real_importer=real_importer,
        real_emit_result=real_emit_result,
        local_status=local_status,
        persistence_order=persistence_order,
        queue_item=queue_item,
        services=services,
        settings=settings,
        worker=worker,
    )


def test_worker_lane_retries_unavailable_worker_while_eligible_work_remains(monkeypatch):
    eligibility = iter([True, False, False, False, False])
    services = SimpleNamespace(
        logger=SimpleNamespace(warning=Mock()),
        configuration=SimpleNamespace(multiuser=False),
        session_queue=SimpleNamespace(),
    )
    pool = worker_pool._RemoteWorkerPool(services, "default", "user-1")
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)
    client = Mock()
    client.get_current_item.side_effect = RuntimeError("offline")
    lock = Mock()
    lock.acquire.return_value = True
    claim = Mock()

    monkeypatch.setattr(
        worker_pool,
        "_has_eligible_item",
        lambda *_args, **_kwargs: next(eligibility),
    )
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda _worker: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args, **_kwargs: client)
    monkeypatch.setattr(worker_pool, "_claim_for_worker", claim)
    monkeypatch.setattr(worker_pool.time, "sleep", lambda _seconds: None)

    pool._run_lane(worker)

    client.get_current_item.assert_called_once()
    claim.assert_not_called()
    lock.release.assert_called_once()
    assert "will retry while eligible work remains" in services.logger.warning.call_args.args[0]


def test_success_imports_then_deletes_exact_remote_queue_item(pool_environment, monkeypatch):
    env = pool_environment
    monkeypatch.setattr(
        worker_pool, "_cleanup_completed_remote_media", lambda *_args: env.persistence_order.append("cleanup")
    )
    env.client.delete_queue_item.side_effect = lambda *_args: env.persistence_order.append("delete")
    assert env.run() == "completed"
    env.importer.assert_called_once()
    env.client.delete_queue_item.assert_called_once_with(42, "default")
    env.services.session_queue.complete_queue_item.assert_called_once_with(321)
    env.services.session_queue.save_queue_item_session.assert_called_once_with(321, env.queue_item.session)
    assert env.persistence_order == ["persist", "complete", "cleanup", "delete"]


def test_history_retry_precedes_completion(pool_environment):
    env = pool_environment

    def persist(*_args):
        env.persistence_order.append("persist")
        if env.persistence_order == ["persist"]:
            raise RuntimeError("history write failed")

    env.services.session_queue.save_queue_item_session.side_effect = persist

    assert env.run() == "completed"
    assert env.persistence_order == ["persist", "persist", "complete"]


def test_result_history_persistence_failure_preserves_worker_results(pool_environment, monkeypatch):
    env = pool_environment
    queue = env.services.session_queue
    queue.save_queue_item_session.side_effect = RuntimeError("history write failed")
    queue.fail_queue_item.return_value = SimpleNamespace(status="failed")
    progress = Mock()
    cleanup = Mock()
    monkeypatch.setattr(worker_pool, "_emit_progress", progress)
    monkeypatch.setattr(worker_pool, "_cleanup_completed_remote_media", cleanup)

    assert env.run() == "failed"

    queue.complete_queue_item.assert_not_called()
    assert queue.save_queue_item_session.call_count == 2
    queue.fail_queue_item.assert_called_once()
    assert queue.fail_queue_item.call_args.kwargs["item_id"] == 321
    assert "result history" in queue.fail_queue_item.call_args.kwargs["error_message"]
    progress.assert_not_called()
    cleanup.assert_not_called()
    env.client.delete_queue_item.assert_not_called()
    assert env.services.logger.warning.call_count == 2
    assert all("history write failed" in call.args[0] for call in env.services.logger.warning.call_args_list)


def test_result_settlement_failure_leaves_unsettled_item_and_worker_results(pool_environment):
    env = pool_environment
    queue = env.services.session_queue
    queue.save_queue_item_session.side_effect = RuntimeError("history write failed")
    queue.fail_queue_item.side_effect = RuntimeError("database unavailable")

    assert env.run() == "in_progress"
    queue.complete_queue_item.assert_not_called()
    assert queue.fail_queue_item.call_count == 3
    env.client.delete_queue_item.assert_not_called()
    env.services.logger.error.assert_called_once()
    assert "manual recovery required" in env.services.logger.error.call_args.args[0]


def test_completion_progress_failure_does_not_fail_imported_result(pool_environment, monkeypatch):
    env = pool_environment
    progress = Mock(side_effect=RuntimeError("progress unavailable"))
    cleanup = Mock()
    monkeypatch.setattr(worker_pool, "_emit_progress", progress)
    monkeypatch.setattr(worker_pool, "_cleanup_completed_remote_media", cleanup)

    assert env.run() == "completed"
    env.services.session_queue.save_queue_item_session.assert_called_once()
    env.services.session_queue.complete_queue_item.assert_called_once_with(321)
    env.services.session_queue.fail_queue_item.assert_not_called()
    progress.assert_called_once()
    cleanup.assert_called_once()
    env.client.delete_queue_item.assert_called_once_with(42, "default")


def test_completion_write_failure_preserves_worker_results(pool_environment, monkeypatch):
    env = pool_environment
    queue = env.services.session_queue
    queue.complete_queue_item.side_effect = RuntimeError("completion write failed")
    queue.fail_queue_item.return_value = SimpleNamespace(status="failed")
    cleanup = Mock()
    monkeypatch.setattr(worker_pool, "_cleanup_completed_remote_media", cleanup)

    assert env.run() == "failed"
    queue.fail_queue_item.assert_called_once()
    cleanup.assert_not_called()
    env.client.delete_queue_item.assert_not_called()


def _completed_media_item(results):
    return {
        "item_id": 42,
        "status": "completed",
        "session_id": "worker-session",
        "user_id": "worker-owner",
        "queue_id": "default",
        "batch_id": "worker-batch",
        "session": {
            "id": "worker-session",
            "graph": {"nodes": {node: {} for node in results}},
            "results": results,
        },
    }


@pytest.mark.parametrize("media", ["image", "video"])
def test_completed_media_cleanup_checks_session_provenance(pool_environment, media):
    env = pool_environment
    client = env.client
    client.extract_image_names.return_value = []
    client.extract_video_names.return_value = []
    names = ["owned", "old", "unknown", "wrong-producer", "unavailable"]
    getattr(client, f"extract_{media}_names").return_value = names
    getattr(client, f"get_{media}_dto").side_effect = [
        {"session_id": "worker-session", "node_id": "owned"},
        {"session_id": "other-session", "node_id": "old"},
        {},
        {"session_id": "worker-session", "node_id": "owned"},
        RuntimeError("lookup failed"),
    ]
    completed = _completed_media_item({name: {media: {f"{media}_name": name}} for name in names})
    worker_pool._cleanup_completed_remote_media(env.services, env.settings, client, completed)

    getattr(client, f"delete_{media}").assert_called_once_with("owned")
    env.services.logger.warning.assert_called_once()


@pytest.mark.parametrize(("keep", "session_id"), [(True, "worker-session"), (False, None), (False, "")])
def test_completed_media_cleanup_skips_retained_or_unidentified_results(pool_environment, keep, session_id):
    from dataclasses import replace

    env = pool_environment
    settings = replace(env.settings, keep_remote_copies=keep)
    worker_pool._cleanup_completed_remote_media(env.services, settings, env.client, {"session_id": session_id})

    env.client.get_image_dto.assert_not_called()
    env.client.get_video_dto.assert_not_called()
    env.client.delete_image.assert_not_called()
    env.client.delete_video.assert_not_called()


def test_cancellation_after_history_write_failure_preserves_worker_results(pool_environment):
    env = pool_environment
    queue = env.services.session_queue

    def persist(*_args):
        env.local_status[0] = "canceled"
        raise RuntimeError("history write failed")

    queue.save_queue_item_session.side_effect = persist

    assert env.run() == "canceled"
    queue.save_queue_item_session.assert_called_once()
    queue.fail_queue_item.assert_not_called()
    queue.complete_queue_item.assert_not_called()
    env.client.delete_queue_item.assert_not_called()


def test_cleanup_exception_does_not_change_committed_completion(pool_environment, monkeypatch):
    env = pool_environment
    cleanup = Mock(side_effect=RuntimeError("cleanup unavailable"))
    monkeypatch.setattr(worker_pool, "_cleanup_completed_remote_media", cleanup)

    assert env.run() == "completed"
    env.services.session_queue.complete_queue_item.assert_called_once_with(321)
    env.services.session_queue.fail_queue_item.assert_not_called()
    env.services.logger.warning.assert_called_once()


def test_emit_result_persists_remote_output_under_real_source_id():
    queue_session = SimpleNamespace(prepared_source_mapping={}, results={})
    event_session = SimpleNamespace(prepared_source_mapping={}, results={})
    queue_item = SimpleNamespace(session=queue_session)
    event_item = SimpleNamespace(session=event_session)
    synthetic_invocation = SimpleNamespace(id="synthetic")
    invocation = Mock()
    invocation.id = "dispatch"
    invocation.model_copy.return_value = synthetic_invocation
    output = object()
    services = SimpleNamespace(events=SimpleNamespace(emit_invocation_started=Mock(), emit_invocation_complete=Mock()))

    worker_pool._emit_result(
        services,
        queue_item,
        event_item,
        invocation,
        source_id="canvas_output",
        output=output,
    )

    assert queue_session.results == {"canvas_output": output}
    assert queue_session.prepared_source_mapping == {}

    event_id = next(iter(event_session.results))
    assert event_session.results[event_id] is output
    assert event_session.prepared_source_mapping[event_id] == "canvas_output"


def test_emit_result_keeps_multiple_outputs_without_fake_prepared_nodes():
    first = object()
    second = object()
    queue_session = SimpleNamespace(prepared_source_mapping={}, results={})
    event_session = SimpleNamespace(prepared_source_mapping={}, results={})
    queue_item = SimpleNamespace(session=queue_session)
    event_item = SimpleNamespace(session=event_session)
    invocation = Mock()
    invocation.id = "dispatch"
    invocation.model_copy.side_effect = lambda **kwargs: SimpleNamespace(id=kwargs["update"]["id"])
    services = SimpleNamespace(events=SimpleNamespace(emit_invocation_started=Mock(), emit_invocation_complete=Mock()))

    worker_pool._emit_result(
        services,
        queue_item,
        event_item,
        invocation,
        source_id="canvas_output",
        output=first,
    )
    worker_pool._emit_result(
        services,
        queue_item,
        event_item,
        invocation,
        source_id="canvas_output",
        output=second,
    )

    assert queue_session.results["canvas_output"] is second
    assert first in queue_session.results.values()
    assert queue_session.prepared_source_mapping == {}


def test_completed_remote_job_cleans_transferred_inputs(pool_environment, monkeypatch):
    env = pool_environment
    cleanup = Mock()
    monkeypatch.setattr(worker_pool, "_cleanup_remote_inputs", cleanup)

    assert env.run() == "completed"

    cleanup.assert_called_once_with(
        env.client,
        env.services,
        env.settings,
        {"input.png": "local.png"},
        {"input.mp4": "local.mp4"},
        reason="remote job completed",
    )


def test_cleanup_remote_inputs_deletes_each_transferred_input_once(pool_environment):
    env = pool_environment

    worker_pool._cleanup_remote_inputs(
        env.client,
        env.services,
        env.settings,
        ["input.png", "input.png"],
        ["input.mp4", "input.mp4"],
        reason="test cleanup",
    )

    env.client.delete_image.assert_called_once_with("input.png")
    env.client.delete_video.assert_called_once_with("input.mp4")


def test_cleanup_remote_inputs_preserves_inputs_when_keep_copies_enabled(pool_environment):
    from dataclasses import replace

    env = pool_environment
    env.settings = replace(env.settings, keep_remote_copies=True)

    worker_pool._cleanup_remote_inputs(
        env.client,
        env.services,
        env.settings,
        ["input.png"],
        ["input.mp4"],
        reason="test preserve",
    )

    env.client.delete_image.assert_not_called()
    env.client.delete_video.assert_not_called()


@pytest.mark.parametrize("settlement", ["failed", "canceled", "unsettled"])
def test_failed_import_keeps_remote_queue_record(pool_environment, settlement):
    env = pool_environment
    queue = env.services.session_queue
    env.importer.side_effect = RuntimeError("disk full")

    def settle(**_kwargs):
        env.persistence_order.append("settle")
        if settlement == "unsettled":
            raise RuntimeError("database unavailable")
        return SimpleNamespace(status=settlement)

    queue.fail_queue_item.side_effect = settle

    env.client.acknowledge_enqueue.side_effect = lambda *_args: env.persistence_order.append("acknowledge")

    expected = "in_progress" if settlement == "unsettled" else settlement
    assert env.run() == expected

    env.client.delete_queue_item.assert_not_called()
    queue.complete_queue_item.assert_not_called()
    assert queue.fail_queue_item.call_count == (3 if settlement == "unsettled" else 1)

    failure = queue.fail_queue_item.call_args.kwargs
    assert failure["item_id"] == env.queue_item.item_id
    assert "disk full" in failure["error_message"]

    key = env.dispatch.call_args.kwargs["idempotency_key"]
    env.client.acknowledge_enqueue.assert_called_once_with(key, "default")
    assert env.persistence_order == ["acknowledge"] + ["settle"] * (3 if settlement == "unsettled" else 1)


def test_failed_worker_item_keeps_remote_queue_record(pool_environment):
    env = pool_environment
    env.client.get_item.return_value = {"status": "failed", "session": {"errors": {"node": "oops"}}}
    with pytest.raises(RemoteInvokeError, match="failed"):
        env.run()
    env.importer.assert_not_called()
    env.client.delete_queue_item.assert_not_called()
    env.services.session_queue.fail_queue_item.assert_not_called()


def test_remote_oom_marks_local_item_failed_instead_of_requeueing(pool_environment):
    env = pool_environment
    env.client.get_item.return_value = {
        "status": "failed",
        "session": {
            "errors": {
                "node": (
                    "OutOfMemoryError: Allocation on device 0 would exceed allowed memory. "
                    "Free (according to CUDA): 32.50 MiB"
                )
            }
        },
    }

    with pytest.raises(RemoteInvokeError, match="OutOfMemoryError"):
        env.run()

    env.services.session_queue.fail_queue_item.assert_called_once()
    call = env.services.session_queue.fail_queue_item.call_args.kwargs
    assert call["item_id"] == 321
    assert call["error_type"] == "OutOfMemoryError"
    assert "Remote 2 ran out of memory" in call["error_message"]
    env.importer.assert_not_called()


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ({"node": "torch.OutOfMemoryError: device allocation failed"}, True),
        ({"node": "CUDA out of memory. Tried to allocate 1.00 GiB"}, True),
        ({"node": "Allocation on device 0 would exceed allowed memory."}, True),
        ({"node": "worker disconnected"}, False),
        ({"node": "model not found"}, False),
    ],
)
def test_remote_oom_detection_is_narrow(errors, expected):
    assert worker_pool._is_remote_oom_error(errors) is expected


def test_queue_delete_error_does_not_change_completed_result(pool_environment):
    env = pool_environment
    env.client.delete_queue_item.side_effect = RuntimeError("worker disconnected")
    assert env.run() == "completed"
    env.services.logger.warning.assert_called_once()
    assert "worker disconnected" in env.services.logger.warning.call_args.args[0]


@pytest.mark.parametrize("deleted", [False, True])
def test_native_queue_cancellation_cancels_remote_job(pool_environment, monkeypatch, deleted):
    env = pool_environment
    if deleted:
        env.services.session_queue.get_queue_item.side_effect = SessionQueueItemNotFoundError("Queue item deleted")
    else:
        env.local_status[0] = "canceled"
    cancel = Mock()
    monkeypatch.setattr(worker_pool, "_cancel_remote", cancel)

    assert env.run() == "canceled"
    cancel.assert_called_once_with(env.client, 42, env.services, env.worker)
    env.importer.assert_not_called()


def test_temporary_queue_lookup_failure_does_not_signal_cancellation():
    queue = SimpleNamespace(get_queue_item=Mock(side_effect=RuntimeError("database unavailable")))
    services = SimpleNamespace(session_queue=queue)
    assert worker_pool._status(services, 321) == ""


def test_cancellation_during_import_does_not_publish_completion(pool_environment, monkeypatch):
    env = pool_environment
    result = Mock()
    progress = Mock()
    monkeypatch.setattr(worker_pool, "_emit_result", result)
    monkeypatch.setattr(worker_pool, "_emit_progress", progress)

    def import_then_cancel(*_args):
        env.local_status[0] = "canceled"
        return [SimpleNamespace(node_id="image")], []

    env.importer.side_effect = import_then_cancel

    assert env.run() == "canceled"
    result.assert_not_called()
    progress.assert_not_called()
    env.services.session_queue.save_queue_item_session.assert_not_called()
    env.services.session_queue.complete_queue_item.assert_not_called()


@pytest.mark.parametrize("owner", [None, SimpleNamespace(is_active=False), RuntimeError("database unavailable")])
def test_revoked_owner_cannot_dispatch_remote_job(pool_environment, monkeypatch, owner):
    from invokeai.app.services.session_processor import session_processor_default

    env = pool_environment
    env.services.configuration.multiuser = True
    lookup = Mock(return_value=owner)
    if isinstance(owner, Exception):
        lookup.side_effect = owner
        monkeypatch.setattr(session_processor_default, "OWNER_LOOKUP_ATTEMPTS", 1)
    env.services.users = SimpleNamespace(get=lookup)
    dispatch = Mock()
    monkeypatch.setattr(worker_pool, "_dispatch_remote", dispatch)

    assert env.run() == "canceled"
    env.services.session_queue.cancel_queue_item.assert_called_once_with(321)
    dispatch.assert_not_called()


def test_owner_revoked_before_result_import(pool_environment):
    env = pool_environment
    env.services.configuration.multiuser = True
    env.services.users = SimpleNamespace(get=Mock(side_effect=[SimpleNamespace(is_active=True), None]))

    assert env.run() == "canceled"
    env.services.session_queue.cancel_queue_item.assert_called_once_with(321)
    env.importer.assert_not_called()
    env.services.session_queue.complete_queue_item.assert_not_called()


@pytest.mark.parametrize("is_active", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("read_fails", [False, True])
def test_account_event_cancels_only_revoked_owners_remote_items(
    pool_environment, monkeypatch, is_active, enabled, read_fails
):
    from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor

    env = pool_environment
    services = env.services
    services.configuration.multiuser = True
    services.users = SimpleNamespace(get=Mock(return_value=SimpleNamespace(is_active=is_active)))
    queue = services.session_queue
    services.configuration.remote_workers_enabled = enabled
    queue.remote_worker_runtime_used = True
    queue.get_recoverable_remote_worker_item_ids = Mock(
        return_value=[], side_effect=RuntimeError("queue unavailable") if read_fails else None
    )
    owned = worker_pool._RemoteWorkerPool(services, "default", "user-1")
    other = worker_pool._RemoteWorkerPool(services, "default", "user-2")
    unrelated = worker_pool._RemoteWorkerPool(SimpleNamespace(session_queue=object()), "default", "user-1")
    owned._active_item_ids = {321}
    other._active_item_ids = {322}
    unrelated._active_item_ids = {323}
    monkeypatch.setattr(
        worker_pool,
        "_POOLS",
        {
            (id(queue), "default", "user-1"): owned,
            (id(queue), "default", "user-2"): other,
            (id(unrelated.services.session_queue), "default", "user-1"): unrelated,
        },
    )
    processor = SimpleNamespace(_workers=[], _invoker=SimpleNamespace(services=services))
    event = ("user_access_changed", SimpleNamespace(user_id="user-1", is_active=False))

    asyncio.run(DefaultSessionProcessor._on_user_access_changed(processor, event))

    if is_active:
        queue.cancel_queue_item.assert_not_called()
    else:
        queue.cancel_queue_item.assert_called_once_with(321)


def test_completion_returns_the_status_that_won_the_race(pool_environment):
    env = pool_environment
    env.services.session_queue.complete_queue_item.side_effect = None
    env.services.session_queue.complete_queue_item.return_value = SimpleNamespace(status="canceled")

    assert env.run() == "canceled"
    env.services.session_queue.save_queue_item_session.assert_called_once()
    env.client.delete_queue_item.assert_not_called()


def test_cancel_remote_deletes_confirmed_canceled_worker_item(monkeypatch):
    client = Mock()
    client.get_item.return_value = {"status": "canceled"}
    services = SimpleNamespace(logger=SimpleNamespace(warning=Mock()))
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)

    worker_pool._cancel_remote(client, 42, services, worker)

    client.cancel_queue_item.assert_called_once_with(42, "default")
    client.delete_queue_item.assert_called_once_with(42, "default")


def test_worker_lane_waits_for_resume_and_finishes_active_job(monkeypatch, pool_environment):
    env = pool_environment
    state = SimpleNamespace(is_started=False)
    env.services.session_processor = SimpleNamespace(get_status=lambda: state)
    pool = worker_pool._RemoteWorkerPool(env.services, "default", "user-1")
    remaining = [env.queue_item, SimpleNamespace(item_id=322)]
    rendered = []
    renamed = worker_pool.WorkerSpec(url=env.worker.url, name="Renamed worker", slot=2)
    client = Mock()
    lock = Mock()
    lock.acquire.return_value = True

    def claim(*_args, **_kwargs):
        assert state.is_started
        item = remaining.pop(0)
        return item, env.settings, env.worker if item.item_id == 321 else renamed

    def run_job(_services, item, _settings, job_worker):
        rendered.append((item.item_id, job_worker))
        # Simulate Pause during an active render; the next claim must wait.
        state.is_started = False
        return "completed"

    pauses = []

    def sleep(_seconds):
        if remaining and not state.is_started:
            pauses.append(len(rendered))
            assert client.get_current_item.call_count == len(rendered)
            state.is_started = True

    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: bool(remaining))
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda _worker: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: client)
    monkeypatch.setattr(worker_pool, "_claim_for_worker", claim)
    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    monkeypatch.setattr(worker_pool.time, "sleep", sleep)

    pool._run_lane(env.worker)

    assert pauses == [0, 1]
    assert rendered == [(321, env.worker), (322, renamed)]
    assert lock.release.call_count == 2


def test_worker_lane_rechecks_pause_after_availability_request(monkeypatch, pool_environment):
    env = pool_environment
    state = SimpleNamespace(is_started=True)
    env.services.session_processor = SimpleNamespace(get_status=lambda: state)
    pool = worker_pool._RemoteWorkerPool(env.services, "default", "user-1")
    client = Mock()
    lock = Mock()
    lock.acquire.return_value = True
    claim = Mock()
    eligible = [True]

    def probe():
        state.is_started = False
        eligible[0] = False

    client.get_current_item.side_effect = probe
    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: eligible[0])
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda _worker: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: client)
    monkeypatch.setattr(worker_pool, "_claim_for_worker", claim)
    monkeypatch.setattr(worker_pool.time, "sleep", lambda _seconds: None)

    pool._run_lane(env.worker)

    client.get_current_item.assert_called_once()
    claim.assert_not_called()
    lock.release.assert_called_once()


def test_idle_lane_retirement_preserves_newly_eligible_work(monkeypatch, pool_environment):
    import threading

    env = pool_environment
    pool = worker_pool._RemoteWorkerPool(env.services, "default", "system")
    lane_key = (env.worker.url.rstrip("/").casefold(), 0)
    pool._lanes[lane_key] = threading.current_thread()

    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: True)

    assert pool._retire_idle_lane(env.worker) is False
    assert lane_key in pool._lanes

    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: False)

    assert pool._retire_idle_lane(env.worker) is True
    assert lane_key not in pool._lanes


@pytest.mark.parametrize("started", [False, True])
def test_distributed_helper_reports_pool_scheduling_result(monkeypatch, started):
    schedule = Mock(return_value=started)
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    invocation = remote_nodes.AAARemoteWorkerDispatchInvocation(
        id="dispatch", dispatch_mode="Distributed", remote_url="http://worker.test"
    )
    context = Mock()
    context._services.configuration.remote_workers_enabled = True
    context._data.queue_item.item_id = 42

    assert invocation.invoke(context).started is started
    schedule.assert_called_once_with([42], context._services)


def test_disabled_distributed_helper_continues_locally_without_scheduling(monkeypatch):
    schedule = Mock(side_effect=AssertionError("Disabled Remote Workers must not start a scheduler"))
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    invocation = remote_nodes.AAARemoteWorkerDispatchInvocation(
        id="dispatch", dispatch_mode="Distributed", remote_url="http://worker.test"
    )
    context = Mock()
    context._services.configuration.remote_workers_enabled = False
    assert invocation.invoke(context).started is False
    schedule.assert_not_called()


def test_remote_only_helper_refuses_native_execution(monkeypatch):
    schedule = Mock()
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

    invocation = remote_nodes.AAARemoteWorkerDispatchInvocation(
        id="dispatch",
        dispatch_mode="Remote Only",
        remote_url="http://worker.test",
    )

    with pytest.raises(RemoteInvokeError, match="must be dispatched by the remote worker pool"):
        invocation.invoke(Mock())

    schedule.assert_not_called()


def test_shutdown_cancels_only_items_owned_by_this_primary(monkeypatch):
    queue = SimpleNamespace(transition_queue_item_if_status=Mock())
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    other_queue = SimpleNamespace(transition_queue_item_if_status=Mock())
    other_services = SimpleNamespace(session_queue=other_queue, logger=Mock())

    pool = worker_pool._RemoteWorkerPool(services, "default", "alice")
    second_pool = worker_pool._RemoteWorkerPool(services, "default", "bob")
    other_pool = worker_pool._RemoteWorkerPool(other_services, "default", "alice")

    pool._active_item_ids.add(101)
    second_pool._active_item_ids.add(102)
    other_pool._active_item_ids.add(201)

    other_key = (id(other_queue), "default", "alice")

    monkeypatch.setattr(
        worker_pool,
        "_POOLS",
        {
            (id(queue), "default", "alice"): pool,
            (id(queue), "default", "bob"): second_pool,
            other_key: other_pool,
        },
    )

    worker_pool.stop_remote_worker_pools(services)

    assert queue.transition_queue_item_if_status.call_count == 2
    queue.transition_queue_item_if_status.assert_any_call(101, "canceled", ("in_progress",))
    queue.transition_queue_item_if_status.assert_any_call(102, "canceled", ("in_progress",))

    other_queue.transition_queue_item_if_status.assert_not_called()

    assert pool._stop_event.is_set()
    assert second_pool._stop_event.is_set()
    assert not other_pool._stop_event.is_set()
    assert worker_pool._POOLS == {other_key: other_pool}

    # Repeated shutdown must not cancel the same items again.
    worker_pool.stop_remote_worker_pools(services)
    assert queue.transition_queue_item_if_status.call_count == 2


def test_shutdown_prevents_new_pool_scheduling(monkeypatch):
    queue = SimpleNamespace(
        _remote_worker_stopping=True,
        get_queue_item=Mock(),
    )
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    thread = Mock()

    monkeypatch.setattr(worker_pool.threading, "Thread", thread)

    assert worker_pool.ensure_remote_worker_pool(services, 101) is False
    worker_pool.schedule_remote_worker_pools([101, 102], services)

    queue.get_queue_item.assert_not_called()
    thread.assert_not_called()


def test_shutdown_during_availability_probe_prevents_claim(monkeypatch):
    queue = SimpleNamespace(_remote_worker_stopping=False)
    services = SimpleNamespace(session_queue=queue, logger=Mock(), configuration=SimpleNamespace(multiuser=False))
    pool = worker_pool._RemoteWorkerPool(services, "default", "alice")
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)

    client = Mock()
    lock = Mock()
    lock.acquire.return_value = True
    claim = Mock()

    def probe():
        queue._remote_worker_stopping = True

    client.get_current_item.side_effect = probe

    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: client)
    monkeypatch.setattr(worker_pool, "_claim_for_worker", claim)

    pool._run_lane(worker)

    client.get_current_item.assert_called_once()
    claim.assert_not_called()
    lock.release.assert_called_once()


def test_shutdown_uses_one_shared_thread_wait_deadline(monkeypatch):
    queue = SimpleNamespace(transition_queue_item_if_status=Mock())
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    pool = worker_pool._RemoteWorkerPool(services, "default", "alice")

    first = Mock()
    second = Mock()
    first.name = "remote-lane-1"
    second.name = "remote-lane-2"
    first.is_alive.return_value = True
    second.is_alive.return_value = True

    pool._lanes[("http://worker.test", 0)] = first
    pool._lanes[("http://worker.test", 1)] = second

    monkeypatch.setattr(worker_pool, "_POOLS", {(id(queue), "default", "alice"): pool})
    monkeypatch.setattr(worker_pool, "_REMOTE_SHUTDOWN_TIMEOUT_SECONDS", 10.0)

    clock = [100.0]
    monkeypatch.setattr(worker_pool.time, "monotonic", lambda: clock[0])

    def consume_deadline(timeout):
        clock[0] += timeout

    first.join.side_effect = consume_deadline

    worker_pool.stop_remote_worker_pools(services)

    first.join.assert_called_once_with(timeout=10.0)
    second.join.assert_called_once_with(timeout=0.0)
    assert services.logger.warning.call_count == 2


def test_shutdown_cancels_a_running_remote_job(monkeypatch, pool_environment):
    import threading

    env = pool_environment
    services = env.services
    queue = services.session_queue
    pool = worker_pool._RemoteWorkerPool(services, "default", "alice")
    polling = threading.Event()

    def remote_status(*_args):
        polling.set()
        return {"status": "canceled" if env.local_status[0] == "canceled" else "in_progress"}

    def cancel_local(item_id, status, expected):
        assert item_id == 321
        assert expected == ("in_progress",)
        env.local_status[0] = status

    env.client.get_item.side_effect = remote_status
    env.client.get_progress_preview.return_value = None
    queue.transition_queue_item_if_status = Mock(side_effect=cancel_local)

    lock = Mock()
    lock.acquire.return_value = True
    cleanup = Mock()

    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_args: (0, None))
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: env.client)
    monkeypatch.setattr(
        worker_pool,
        "_claim_for_worker",
        Mock(return_value=(env.queue_item, env.settings, env.worker)),
    )
    monkeypatch.setattr(worker_pool, "_cleanup_remote_inputs", cleanup)
    monkeypatch.setattr(
        worker_pool,
        "_POOLS",
        {(id(queue), "default", "alice"): pool},
    )

    lane = threading.Thread(target=pool._run_lane, args=(env.worker,), daemon=True)
    pool._lanes[(env.worker.url, 0)] = lane
    lane.start()

    try:
        assert polling.wait(timeout=5)
        assert pool._active_item_ids == {321}

        worker_pool.stop_remote_worker_pools(services)

        assert not lane.is_alive()
        assert not pool._active_item_ids
        assert env.local_status[0] == "canceled"
        env.client.cancel_queue_item.assert_called_once_with(42, "default")
        env.client.delete_queue_item.assert_called_once_with(42, "default")
        env.importer.assert_not_called()
        queue.complete_queue_item.assert_not_called()
        cleanup.assert_called_once()
        lock.release.assert_called_once()
    finally:
        env.local_status[0] = "canceled"
        pool._stop_event.set()
        lane.join(timeout=5)


@pytest.mark.parametrize(
    ("mode", "error_class", "alternative", "cancelled", "expected_status"),
    [
        ("Distributed", RemoteInvokeError, False, False, "pending"),
        ("Remote Only", RemoteInvokeError, False, False, "failed"),
        ("Remote Only", RemoteModelUnavailableError, False, False, "failed"),
        ("Remote Only", RemoteModelUnavailableError, True, False, "waiting"),
        ("Distributed", RemoteModelUnavailableError, False, False, "pending"),
        ("Remote Only", RemoteModelUnavailableError, False, True, "canceled"),
    ],
)
def test_worker_lane_continues_after_job_failure(
    monkeypatch, pool_environment, mode, error_class, alternative, cancelled, expected_status
):
    import threading
    from dataclasses import replace

    env = pool_environment
    workers = (env.worker,)
    if alternative:
        workers += (worker_pool.WorkerSpec(url="http://other-worker.test", name="Remote 3", slot=3),)
    settings = replace(env.settings, mode=mode, workers=workers)
    pool = worker_pool._RemoteWorkerPool(env.services, "default", "user-1")

    items = {
        321: SimpleNamespace(item_id=321, status="pending"),
        322: SimpleNamespace(item_id=322, status="pending"),
        323: SimpleNamespace(item_id=323, status="pending"),
    }

    queue = env.services.session_queue
    queue.get_queue_item = Mock(side_effect=items.__getitem__)

    def transition(item_id, status, expected, **_kwargs):
        item = items[item_id]
        if item.status not in expected:
            return None
        item.status = status
        return item

    queue.transition_queue_item_if_status = Mock(side_effect=transition)

    def item_ids(*_args, statuses, **_kwargs):
        return {item_id: 0 for item_id, item in items.items() if item.status in statuses}

    attempted = []

    def run_job(_services, item, *_args):
        attempted.append(item.item_id)
        if item.item_id == 321:
            if cancelled:
                item.status = "canceled"
            raise error_class("Simulated job failure")
        item.status = "completed"
        return "completed"

    lock = Mock()
    lock.acquire.return_value = True

    monkeypatch.setattr(worker_pool, "_queue_root_priorities", item_ids)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _item: settings)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_args: (0, None))
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: env.client)
    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        assert len(sleeps) < 20, "Lane failed to retire"

    monkeypatch.setattr(worker_pool.time, "sleep", sleep)

    lane_key = (env.worker.url.rstrip("/").casefold(), 0)
    pool._lanes[lane_key] = threading.current_thread()

    pool._run_lane(env.worker)

    assert attempted == [321, 322, 323]
    assert items[321].status == expected_status
    if expected_status == "failed":
        queue.transition_queue_item_if_status.assert_any_call(
            321,
            "failed",
            ("in_progress",),
            queue_item=items[321],
            expected_status_sequence=0,
            error_type=error_class.__name__,
            error_message=(
                f"{env.worker.name}: Simulated job failure"
                + (
                    ". Install the required model on the worker or enable permitted model transfers."
                    if error_class is RemoteModelUnavailableError
                    else ""
                )
            ),
            error_traceback="",
        )
    assert items[322].status == "completed"
    assert items[323].status == "completed"
    assert not pool._active_item_ids
    assert lane_key not in pool._lanes
    assert lock.release.call_count == 3

    # Only retryable failures remain eligible for another lane.
    assert worker_pool._has_eligible_item(
        env.services,
        queue_id="default",
        user_id="user-1",
        worker=env.worker,
    ) == (expected_status in {"pending", "waiting"})


@pytest.mark.parametrize("cleanup_read_fails", [False, True])
def test_continuous_distributed_fallback_prunes_only_settled_exclusions(
    pool_environment, monkeypatch, cleanup_read_fails
):
    from dataclasses import replace

    env = pool_environment
    instance = worker_pool._RemoteWorkerPool(env.services, "default", "user-1")
    settings = replace(env.settings, mode="Distributed", workers=(env.worker,))
    items = {i: SimpleNamespace(item_id=i, status="pending", status_sequence=0) for i in (1, 2)}
    queue = env.services.session_queue
    attempts = []
    observed = []
    failed_reads = []

    def get_item(item_id):
        if item_id not in items:
            raise SessionQueueItemNotFoundError(str(item_id))
        return items[item_id]

    def transition(item_id, status, expected, **kwargs):
        item = get_item(item_id)
        sequence = kwargs.get("expected_status_sequence", item.status_sequence)
        if item.status not in expected or item.status_sequence != sequence:
            return None
        item.status = status
        item.status_sequence += 1
        return item

    def priorities(_services, *, queue_id, user_id, statuses):
        assert (queue_id, user_id) == ("default", "user-1")
        if cleanup_read_fails and attempts == [1, 2, 3] and "in_progress" in statuses:
            failed_reads.append(True)
            raise worker_pool._RemoteQueueRecoveryError("Simulated cleanup read failure")
        return {item_id: 0 for item_id, item in items.items() if item.status in statuses}

    queue.get_queue_item = get_item
    queue.transition_queue_item_if_status = transition
    monkeypatch.setattr(worker_pool, "_queue_root_priorities", priorities)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_: (0, None))
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: env.client)
    env.client.get_current_item.return_value = None
    lock = Mock()
    lock.acquire.return_value = True
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_: lock)

    original = instance._excluded_for_worker

    def observe(worker, excluded, **kwargs):
        result = original(worker, excluded, **kwargs)
        observed.append(set(result))
        return result

    monkeypatch.setattr(instance, "_excluded_for_worker", observe)

    def run(_services, item, *_args):
        item_id = item.item_id
        attempts.append(item_id)
        if item_id == 2:
            assert transition(1, "in_progress", ("pending",)) is not None
        if item_id == 3:
            # A still-live fallback must remain excluded even if it temporarily
            # disappears from the pending/waiting discovery projection.
            assert transition(1, "pending", ("in_progress",)) is not None
        if item_id > 2:
            previous = item_id - 1
            assert transition(previous, "in_progress", ("pending",)) is not None
            assert transition(previous, "completed", ("in_progress",)) is not None
            if previous % 2 == 0:
                del items[previous]
        if item_id == 20:
            assert transition(item_id, "completed", ("in_progress",)) is not None
            instance._stop_event.set()
            return "completed"
        if item_id >= 2:
            items[item_id + 1] = SimpleNamespace(item_id=item_id + 1, status="pending", status_sequence=0)
        raise RemoteModelUnavailableError("Simulated pre-admission fallback")

    monkeypatch.setattr(worker_pool, "_run_remote_job", run)
    instance._run_lane(env.worker)

    assert attempts == list(range(1, 21))
    assert items[1].status == "pending"
    assert all(1 in excluded for excluded in observed[2:])
    assert observed[-1] == {1, 19}
    assert not instance._active_item_ids
    if cleanup_read_fails:
        assert failed_reads
        assert {1, 2, 3} in observed
    else:
        assert all(len(excluded) <= 2 for excluded in observed)


@pytest.mark.parametrize("admin_enabled", [False, True])
def test_dispatch_missing_model_respects_admin_transfer_permission(monkeypatch, admin_enabled):
    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig

    identifier = {"key": "local-key", "name": "Missing model", "base": "sdxl", "type": "main", "hash": "blake3:test"}
    graph = {"nodes": {"loader": {"model": identifier}}}
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)
    client = RemoteInvokeClient(RemoteConfig(base_url=worker.url))
    monkeypatch.setattr(client, "get_current_item", Mock(return_value=None))
    monkeypatch.setattr(client, "list_models", Mock(return_value=[]))
    services = SimpleNamespace(
        configuration=SimpleNamespace(
            multiuser=False,
            remote_workers_enabled=True,
            remote_worker_auto_transfer_enabled=admin_enabled,
        )
    )
    item = SimpleNamespace(item_id=1, user_id="user-1")
    settings = _pool_settings(
        mode="Remote Only",
        workers=(worker,),
        auto_transfer_missing_models=True,
    )
    monkeypatch.setattr(worker_pool, "_build_context", lambda *_: SimpleNamespace(_services=services))
    monkeypatch.setattr(worker_pool, "_build_remote_graph", lambda *_: (graph, {}))
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: client)
    transfer = Mock(side_effect=RemoteInvokeError("transfer reached"))
    monkeypatch.setattr(remote_nodes, "_transfer_missing_model_to_remote", transfer)

    if admin_enabled:
        with pytest.raises(RemoteInvokeError, match="transfer reached"):
            worker_pool._dispatch_remote(services, item, object(), settings, worker)
        transfer.assert_called_once()
    else:
        with pytest.raises(RemoteModelUnavailableError, match="disabled by the administrator") as error:
            worker_pool._dispatch_remote(services, item, object(), settings, worker)
        assert "Missing model" in str(error.value)
        transfer.assert_not_called()


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
@pytest.mark.parametrize("local_outcome", ["active", "canceled", "cleared"])
def test_unresolved_enqueue_preserves_inputs_and_prevents_fallback(monkeypatch, mode, local_outcome):
    import json

    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig
    from invokeai.app.services.session_queue.session_queue_common import (
        SessionQueueItemNotFoundError,
    )

    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)
    alternative = worker_pool.WorkerSpec(url="http://other-worker.test", name="Remote 2", slot=2)

    settings = _pool_settings(
        mode=mode,
        workers=(worker, alternative),
        auto_transfer_missing_models=False,
    )

    item = SimpleNamespace(
        item_id=321,
        user_id="user-1",
        origin="invokeai",
        status="pending" if mode == "Distributed" else "waiting",
    )

    transition = _single_item_transition(item)

    def fail(item_id, **kwargs):
        return transition(item_id, "failed", ("in_progress",))

    queue = SimpleNamespace(
        get_queue_item=Mock(return_value=item),
        transition_queue_item_if_status=Mock(side_effect=transition),
        fail_queue_item=Mock(side_effect=fail),
    )

    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=False),
        session_queue=queue,
        logger=SimpleNamespace(info=Mock(), warning=Mock(), error=Mock(), debug=Mock()),
    )

    client = RemoteInvokeClient(RemoteConfig(base_url=worker.url, user_id="user-1"))

    post_attempts = []
    receipt_lookups = []

    def request_raw(method, path, body=None, **kwargs):
        if method == "GET" and path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": false}'

        if method == "POST" and path.endswith("/enqueue_batch"):
            post_attempts.append(body)

            if local_outcome != "active":
                item.status = "canceled"

                if local_outcome == "cleared":
                    queue.get_queue_item.side_effect = SessionQueueItemNotFoundError("Queue item deleted")

            raise RemoteInvokeError("Simulated lost enqueue response")

        if method == "GET" and "/enqueue_batch/receipt" in path:
            assert post_attempts, "Receipt lookup preceded enqueue"
            receipt_lookups.append(path)

            if local_outcome != "active":
                raise _enqueue_edge_http_error(404, "Enqueue receipt not found")

            raise RemoteInvokeError("Worker unreachable during recovery")

        raise AssertionError(f"Unexpected request: {method} {path}")

    monkeypatch.setattr(client, "_request_raw", request_raw)
    monkeypatch.setattr(client, "get_current_item", Mock(return_value=None))
    monkeypatch.setattr(client, "remap_model_identifiers", Mock(return_value=[]))
    monkeypatch.setattr(client, "delete_image", Mock())
    monkeypatch.setattr(client, "delete_video", Mock())

    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: client)
    monkeypatch.setattr(
        remote_nodes,
        "_graph_media_references",
        lambda *_args: ["image:source.png", "video:source.mp4"],
    )

    def upload_image(**kwargs):
        kwargs["uploaded_to_primary"]["remote-input.png"] = "source.png"

    def upload_video(**kwargs):
        kwargs["uploaded_to_primary"]["remote-input.mp4"] = "source.mp4"

    monkeypatch.setattr(remote_nodes, "_transfer_source_images_to_remote", upload_image)
    monkeypatch.setattr(remote_nodes, "_transfer_source_videos_to_remote", upload_video)

    monkeypatch.setattr(
        worker_pool,
        "_build_context",
        lambda *_args: SimpleNamespace(_services=services),
    )
    monkeypatch.setattr(
        worker_pool,
        "_build_remote_graph",
        lambda *_args: ({"nodes": {}, "edges": []}, {}),
    )
    monkeypatch.setattr(
        worker_pool,
        "_helper_for_queue_item",
        lambda *_args: SimpleNamespace(id="dispatch"),
    )
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda *_args: settings)
    monkeypatch.setattr(worker_pool, "_cancel_if_owner_revoked", lambda *_args: False)

    def item_ids(*args, statuses, **kwargs):
        return {item.item_id: 0} if item.status in statuses else {}

    monkeypatch.setattr(worker_pool, "_queue_root_priorities", item_ids)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_args: (0, None))

    lock = Mock()
    lock.acquire.return_value = True
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_args: None)

    pool = worker_pool._RemoteWorkerPool(services, "default", "user-1")
    pool._run_lane(worker)

    assert post_attempts, "The remote enqueue must actually be attempted"

    assert (
        client.delete_image.called,
        client.delete_video.called,
        item.status,
    ) == (
        False,
        False,
        "failed" if local_outcome == "active" else "canceled",
    )

    assert len(post_attempts) == 1

    if local_outcome != "active":
        assert len(receipt_lookups) >= 2

        key = json.loads(post_attempts[0])["batch"]["idempotency_key"]

        diagnostics = "\\n".join(
            str(call.args[0])
            for logger in (services.logger.warning, services.logger.error)
            for call in logger.call_args_list
        )

        assert key in diagnostics
        assert worker.url in diagnostics
        assert str(item.item_id) in diagnostics

    assert not worker_pool._has_eligible_item(
        services,
        queue_id="default",
        user_id="user-1",
        worker=alternative,
    )

    assert not pool._active_item_ids
    lock.release.assert_called_once()


@pytest.mark.parametrize("ack_failure", [False, True])
def test_enqueue_receipt_acknowledgement_does_not_invalidate_execution(pool_environment, ack_failure):
    env = pool_environment

    def acknowledge(*args, **kwargs):
        env.persistence_order.append("acknowledge")
        if ack_failure:
            raise RemoteInvokeError("Acknowledgement response lost")

    env.client.acknowledge_enqueue.side_effect = acknowledge
    env.client.delete_queue_item.side_effect = lambda *_args: env.persistence_order.append("delete")

    assert env.run() == "completed"

    key = env.dispatch.call_args.kwargs["idempotency_key"]
    assert key.startswith("remote-worker:")
    attempts = 3 if ack_failure else 1
    assert env.client.acknowledge_enqueue.call_count == attempts
    assert all(call.args == (key, "default") for call in env.client.acknowledge_enqueue.call_args_list)
    env.services.session_queue.complete_queue_item.assert_called_once()
    env.services.session_queue.fail_queue_item.assert_not_called()

    assert env.persistence_order == ["acknowledge"] * attempts + [
        "persist",
        "complete",
        "delete",
    ]

    if ack_failure:
        assert any(
            "receipt capacity may remain occupied" in call.args[0]
            for call in env.services.logger.warning.call_args_list
        )


def test_unsettled_local_result_retains_remote_results_after_admission_ack(
    pool_environment,
):
    env = pool_environment
    queue = env.services.session_queue

    queue.complete_queue_item.side_effect = RuntimeError("Completion write failed")
    queue.fail_queue_item.side_effect = RuntimeError("Database unavailable")

    assert env.run() == "in_progress"
    assert queue.fail_queue_item.call_count == 3
    env.services.logger.error.assert_called_once()
    assert "manual recovery required" in env.services.logger.error.call_args.args[0]

    env.client.acknowledge_enqueue.assert_called_once()
    env.client.delete_queue_item.assert_not_called()


@pytest.fixture
def enqueue_edge_transport(monkeypatch):
    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig

    def build(*responses):
        client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test", user_id="user-1"))
        transport = Mock(
            side_effect=[
                b'{"multiuser_enabled": false}',
                *responses,
            ]
        )
        monkeypatch.setattr(client, "_request_raw", transport)
        return client, transport

    return build


def _enqueue_edge_http_error(status, detail):
    import json
    from io import BytesIO
    from urllib.error import HTTPError

    return HTTPError(
        "/api/v1/queue/default/enqueue_batch",
        status,
        detail,
        {},
        BytesIO(json.dumps({"detail": detail}).encode("utf-8")),
    )


@pytest.mark.parametrize(
    ("status", "detail"),
    [(404, "Not Found"), (405, "Method Not Allowed")],
)
def test_enqueue_edge_legacy_worker_does_not_replay(enqueue_edge_transport, status, detail):
    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteEnqueueUncertainError,
    )

    client, transport = enqueue_edge_transport(
        RemoteInvokeError("Enqueue response lost"),
        _enqueue_edge_http_error(status, detail),
    )

    with pytest.raises(RemoteEnqueueUncertainError):
        client.enqueue_graph({"nodes": {}, "edges": []})

    assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST", "GET"]


@pytest.mark.parametrize(
    "invalid_response",
    [
        RuntimeError("unexpected transport failure after POST"),
        b'{"item_ids":',
        b'{"requested":1,"enqueued":1,"item_ids":[]}',
    ],
)
def test_enqueue_edge_recovers_malformed_response(enqueue_edge_transport, invalid_response):
    client, transport = enqueue_edge_transport(
        invalid_response,
        b'{"batch_id":"accepted","requested":1,"enqueued":1,"item_ids":[42]}',
    )

    assert client.enqueue_graph({"nodes": {}, "edges": []}) == 42

    assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST", "GET"]


@pytest.mark.parametrize("status", [400, 422, 429])
def test_enqueue_edge_confirmed_rejection_does_not_replay(enqueue_edge_transport, status):
    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteHTTPError,
    )

    client, transport = enqueue_edge_transport(
        _enqueue_edge_http_error(status, "Submission rejected"),
    )

    with pytest.raises(RemoteHTTPError) as error:
        client.enqueue_graph({"nodes": {}, "edges": []})

    assert error.value.status_code == status
    assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST"]


def test_initial_maintenance_rejection_is_retryable(enqueue_edge_transport):
    from invokeai.app.invocations.remote_worker.remote_client import RemoteQueueAdmissionRejectedError

    client, transport = enqueue_edge_transport(
        _enqueue_edge_http_error(409, "Image storage maintenance is active"),
    )
    with pytest.raises(RemoteQueueAdmissionRejectedError):
        client.enqueue_graph({"nodes": {}, "edges": []})
    assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST"]


def test_maintenance_rejection_after_lost_response_is_uncertain(enqueue_edge_transport):
    from invokeai.app.invocations.remote_worker.remote_client import RemoteEnqueueUncertainError

    client, transport = enqueue_edge_transport(
        RemoteInvokeError("Initial response lost"),
        _enqueue_edge_http_error(404, "Enqueue receipt not found"),
        _enqueue_edge_http_error(409, "Image storage maintenance is active"),
    )
    with pytest.raises(RemoteEnqueueUncertainError):
        client.enqueue_graph({"nodes": {}, "edges": []})
    assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST", "GET", "POST"]


@pytest.mark.parametrize("eventually_accepted", [False, True])
def test_enqueue_edge_cancellation_prevents_replay(enqueue_edge_transport, eventually_accepted):
    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteEnqueueUncertainError,
    )

    final_response = (
        b'{"batch_id":"accepted","requested":1,"enqueued":1,"item_ids":[42]}'
        if eventually_accepted
        else _enqueue_edge_http_error(404, "Enqueue receipt not found")
    )

    client, transport = enqueue_edge_transport(
        RemoteInvokeError("Enqueue response lost"),
        _enqueue_edge_http_error(404, "Enqueue receipt not found"),
        final_response,
        _enqueue_edge_http_error(404, "Enqueue receipt not found"),
    )

    graph = {"nodes": {}, "edges": []}

    if eventually_accepted:
        assert client.enqueue_graph(graph, is_canceled=lambda: True) == 42
    else:
        with pytest.raises(RemoteEnqueueUncertainError):
            client.enqueue_graph(graph, is_canceled=lambda: True)

    expected_methods = ["GET", "POST", "GET", "GET"]

    if not eventually_accepted:
        expected_methods.append("GET")

    assert [call.args[0] for call in transport.call_args_list] == expected_methods


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
@pytest.mark.parametrize("outcome", ["timeout-uncertain", "timeout-confirmed", "failed", "canceled", "unexpected"])
def test_admitted_remote_job_never_falls_back(pool_environment, monkeypatch, mode, outcome):
    from dataclasses import replace
    from itertools import count

    env = pool_environment
    item = env.queue_item

    alternative = worker_pool.WorkerSpec(
        url="http://other-worker.test",
        name="Remote 3",
        slot=3,
    )

    settings = replace(
        env.settings,
        mode=mode,
        workers=(env.worker, alternative),
        timeout_seconds=1 if outcome.startswith("timeout") else 60,
    )

    item.status = "pending" if mode == "Distributed" else "waiting"
    queue = env.services.session_queue
    queue.get_queue_item = Mock(return_value=item)

    transition = _single_item_transition(item)

    queue.transition_queue_item_if_status = Mock(side_effect=transition)
    queue.fail_queue_item.side_effect = lambda item_id, **kwargs: transition(item_id, "failed", ("in_progress",))

    def item_ids(*args, statuses, **kwargs):
        return {item.item_id: 0} if item.status in statuses else {}

    monkeypatch.setattr(worker_pool, "_queue_root_priorities", item_ids)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda *_args: settings)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_args: (0, None))
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: env.client)

    lock = Mock()
    lock.acquire.return_value = True
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)

    ticks = count(step=2)
    monkeypatch.setattr(
        worker_pool,
        "time",
        SimpleNamespace(
            monotonic=lambda: next(ticks),
            sleep=Mock(),
        ),
    )

    cancel = Mock(return_value={"status": "canceled"} if outcome == "timeout-confirmed" else None)
    monkeypatch.setattr(worker_pool, "_cancel_remote", cancel)
    if outcome in {"failed", "canceled"}:
        # The worker has already saved an image before failing or being canceled.
        env.client.get_item.return_value = {
            "status": outcome,
            "session": {
                "results": {"save": {"image": {"image_name": "saved-before-failure.png"}}},
                "errors": {"later-node": "execution failed"} if outcome == "failed" else {},
            },
        }
    if outcome == "unexpected":
        # Force a post-admission exception whose type normally permits fallback.
        from invokeai.app.invocations.remote_worker.remote_client import RemoteHTTPError

        monkeypatch.setattr(
            worker_pool,
            "_acknowledge_remote_enqueue",
            Mock(side_effect=RemoteHTTPError(422, "/enqueue_batch", "post-admission failure")),
        )

    pool = worker_pool._RemoteWorkerPool(env.services, "default", "user-1")
    pool._run_lane(env.worker)

    if outcome.startswith("timeout"):
        cancel.assert_called_once_with(env.client, 42, env.services, env.worker)
    else:
        cancel.assert_not_called()

    if outcome in {"timeout-uncertain", "unexpected"}:
        env.client.delete_image.assert_not_called()
        env.client.delete_video.assert_not_called()
    else:
        env.client.delete_image.assert_called_once_with("input.png")
        env.client.delete_video.assert_called_once_with("input.mp4")
    if outcome != "unexpected":
        env.client.acknowledge_enqueue.assert_called_once()
    env.client.delete_queue_item.assert_not_called()
    env.importer.assert_not_called()
    env.services.session_queue.complete_queue_item.assert_not_called()
    env.dispatch.assert_called_once()

    assert item.status == "failed"
    assert not any(
        call.args[1] in {"pending", "waiting"} for call in queue.transition_queue_item_if_status.call_args_list
    )

    assert not worker_pool._has_eligible_item(
        env.services,
        queue_id="default",
        user_id="user-1",
        worker=alternative,
    )

    assert not pool._active_item_ids
    lock.release.assert_called_once()


@pytest.mark.parametrize("during_replay", [False, True])
def test_enqueue_conflict_does_not_adopt_unrelated_receipt(enqueue_edge_transport, during_replay):
    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteEnqueueUncertainError,
        RemoteHTTPError,
    )

    conflict = _enqueue_edge_http_error(409, "Idempotency key was used with a different payload")

    unrelated_receipt = b'{"batch_id":"other-batch","requested":1,"enqueued":1,"item_ids":[99]}'

    if during_replay:
        client, transport = enqueue_edge_transport(
            RemoteInvokeError("Initial response lost"),
            _enqueue_edge_http_error(404, "Enqueue receipt not found"),
            conflict,
            unrelated_receipt,
        )

        with pytest.raises(RemoteEnqueueUncertainError):
            client.enqueue_graph({"nodes": {}, "edges": []})

        assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST", "GET", "POST"]

    else:
        client, transport = enqueue_edge_transport(
            conflict,
            unrelated_receipt,
        )

        with pytest.raises(RemoteHTTPError) as error:
            client.enqueue_graph({"nodes": {}, "edges": []})

        assert error.value.status_code == 409

        assert [call.args[0] for call in transport.call_args_list] == ["GET", "POST"]


@pytest.mark.parametrize("event_phase", ["started", "progress"])
def test_remote_event_failure_does_not_interrupt_execution(pool_environment, monkeypatch, event_phase):
    env = pool_environment

    failure = Mock(side_effect=RuntimeError("Event publication unavailable"))

    monkeypatch.setattr(
        worker_pool,
        "_event_item",
        lambda *_args: env.queue_item,
    )

    if event_phase == "started":
        monkeypatch.setattr(worker_pool, "_emit_started", failure)
    else:
        monkeypatch.setattr(worker_pool, "_emit_progress", failure)
        env.client.get_progress_preview.return_value = None
        env.client.get_item.side_effect = [
            {"status": "in_progress"},
            {"status": "completed"},
        ]

    assert env.run() == "completed"

    assert failure.called
    env.importer.assert_called_once()
    env.services.session_queue.complete_queue_item.assert_called_once()
    env.services.session_queue.fail_queue_item.assert_not_called()
    env.client.acknowledge_enqueue.assert_called_once()
    env.client.delete_queue_item.assert_called_once_with(42, "default")


@pytest.mark.parametrize("failed_media", ["image", "video"])
def test_partial_remote_import_does_not_regenerate(pool_environment, monkeypatch, failed_media):
    env = pool_environment
    client = env.client
    queue = env.services.session_queue

    env.queue_item.project_id = "project-1"

    saved_image = SimpleNamespace(
        image_name="primary-first.png",
        node_id="first-output",
        width=64,
        height=64,
    )

    env.services.images = SimpleNamespace(
        create=Mock(return_value=saved_image),
        delete=Mock(),
    )
    env.services.videos = SimpleNamespace(
        create=Mock(),
        delete=Mock(),
    )

    client.extract_image_names.return_value = ["first.png", "second.png"] if failed_media == "image" else ["first.png"]
    client.extract_video_names.return_value = ["second.mp4"] if failed_media == "video" else []
    client.get_item.return_value = _completed_media_item(
        {
            "first-output": {"image": {"image_name": "first.png"}},
            "second-output": {"image": {"image_name": "second.png"}, "video": {"video_name": "second.mp4"}},
        }
    )
    client.get_image_dto.side_effect = lambda name: {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "first-output" if name == "first.png" else "second-output",
    }
    client.get_video_dto.return_value = {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "second-output",
    }

    client.get_image_metadata.return_value = None
    client.get_video_metadata.return_value = None

    if failed_media == "image":
        client.download_image.side_effect = [
            object(),
            RemoteInvokeError("Second image download failed"),
        ]
    else:
        client.download_image.return_value = object()
        client.download_video.side_effect = RemoteInvokeError("Video download failed")

    monkeypatch.setattr(worker_pool, "_import_completed", env.real_importer)

    _enable_real_result_recording(env, monkeypatch)

    queue.fail_queue_item.return_value = SimpleNamespace(status="failed")

    # A successfully saved output must not be followed by an
    # automatic retry of the entire generation.
    assert env.run() == "failed"

    env.services.images.create.assert_called_once()
    env.services.images.delete.assert_not_called()
    env.services.videos.create.assert_not_called()

    queue.fail_queue_item.assert_called_once()
    queue.complete_queue_item.assert_not_called()

    # Preserve the successfully imported output in queue history.
    result = env.queue_item.session.results["first-output"]
    assert result.image.image_name == "primary-first.png"
    assert result.width == 64
    assert result.height == 64

    queue.save_queue_item_session.assert_called_once_with(env.queue_item.item_id, env.queue_item.session)

    # Keep the completed worker record and its original outputs.
    client.delete_queue_item.assert_not_called()


def test_cancel_after_first_media_save(pool_environment, monkeypatch):
    env = pool_environment
    client = env.client
    queue = env.services.session_queue
    env.queue_item.project_id = "project-1"

    def save_then_cancel(**_kwargs):
        env.local_status[0] = "canceled"
        return SimpleNamespace(
            image_name="primary-first.png",
            node_id="first-output",
            width=64,
            height=64,
        )

    env.services.images = SimpleNamespace(
        create=Mock(side_effect=save_then_cancel),
        delete=Mock(),
    )

    client.extract_image_names.return_value = ["first.png", "second.png"]
    client.extract_video_names.return_value = ["third.mp4"]
    client.get_item.return_value = _completed_media_item(
        {
            "first-output": {"image": {"image_name": "first.png"}},
            "second-output": {"image": {"image_name": "second.png"}},
            "third-output": {"video": {"video_name": "third.mp4"}},
        }
    )
    client.get_image_dto.side_effect = lambda name: {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "first-output" if name == "first.png" else "second-output",
    }
    client.get_video_dto.return_value = {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "third-output",
    }
    client.get_image_metadata.return_value = None
    client.download_image.return_value = object()

    result = Mock()

    monkeypatch.setattr(worker_pool, "_import_completed", env.real_importer)
    monkeypatch.setattr(worker_pool, "_emit_result", result)

    assert env.run() == "canceled"

    env.services.images.create.assert_called_once()
    env.services.images.delete.assert_not_called()
    client.download_image.assert_called_once_with("first.png")
    client.download_video.assert_not_called()

    result.assert_not_called()
    queue.save_queue_item_session.assert_not_called()
    queue.complete_queue_item.assert_not_called()
    queue.fail_queue_item.assert_not_called()

    client.delete_queue_item.assert_not_called()
    key = env.dispatch.call_args.kwargs["idempotency_key"]
    client.acknowledge_enqueue.assert_called_once_with(key, "default")

    deleted_images = [call.args[0] for call in client.delete_image.call_args_list]
    assert "first.png" not in deleted_images
    assert "second.png" not in deleted_images


@pytest.mark.parametrize(
    "notification",
    ["emit_invocation_started", "emit_invocation_complete"],
)
def test_result_notification_failure_preserves_completion(pool_environment, monkeypatch, notification):
    env = pool_environment
    queue = env.services.session_queue

    _enable_real_result_recording(env, monkeypatch)

    failed_event = getattr(env.services.events, notification)
    failed_event.side_effect = RuntimeError("Result notification unavailable")

    env.importer.return_value = (
        [
            SimpleNamespace(
                image_name="primary.png",
                node_id="output",
                width=64,
                height=64,
            )
        ],
        [],
    )

    assert env.run() == "completed"

    failed_event.assert_called_once()

    result = env.queue_item.session.results["output"]
    assert result.image.image_name == "primary.png"

    queue.save_queue_item_session.assert_called_once()
    queue.complete_queue_item.assert_called_once()
    queue.fail_queue_item.assert_not_called()

    assert env.persistence_order == ["persist", "complete"]

    env.client.acknowledge_enqueue.assert_called_once()
    env.client.delete_queue_item.assert_called_once_with(42, "default")


def test_cancel_remote_preserves_completed_worker_record(pool_environment):
    env = pool_environment
    env.client.get_item.return_value = {"status": "completed"}

    assert worker_pool._cancel_remote(env.client, 42, env.services, env.worker)

    env.client.cancel_queue_item.assert_called_once_with(42, "default")
    env.client.delete_queue_item.assert_not_called()


def test_timeout_race_imports_completed_worker_result(pool_environment, monkeypatch):
    env = pool_environment
    queue = env.services.session_queue

    expired = env.settings.timeout_seconds + 1.0
    clock = iter([0.0, expired])

    monkeypatch.setattr(
        worker_pool,
        "time",
        SimpleNamespace(
            monotonic=lambda: next(clock, expired),
            sleep=Mock(),
        ),
    )

    env.client.get_item.return_value = {"status": "completed"}

    def delete_after_settlement(*_args):
        env.persistence_order.append("delete")

    env.client.delete_queue_item.side_effect = delete_after_settlement

    assert env.run() == "completed"

    env.importer.assert_called_once()
    queue.save_queue_item_session.assert_called_once()
    queue.complete_queue_item.assert_called_once()
    queue.fail_queue_item.assert_not_called()

    env.client.acknowledge_enqueue.assert_called_once()
    env.client.delete_queue_item.assert_called_once_with(42, "default")
    assert env.persistence_order == ["persist", "complete", "delete"]


@pytest.mark.parametrize("media", ["image", "video"])
def test_result_construction_failure_prevents_regeneration(pool_environment, monkeypatch, media):
    env = pool_environment
    queue = env.services.session_queue

    dto = SimpleNamespace(node_id="output")

    if media == "image":
        env.importer.return_value = ([dto], [])
        output_type = worker_pool.ImageOutput
    else:
        env.importer.return_value = ([], [dto])
        output_type = worker_pool.VideoOutput

    build = Mock(side_effect=RuntimeError("Output construction failed"))
    monkeypatch.setattr(output_type, "build", build)

    queue.fail_queue_item.return_value = SimpleNamespace(status="failed")

    cleanup = Mock()
    monkeypatch.setattr(worker_pool, "_cleanup_completed_remote_media", cleanup)

    assert env.run() == "failed"

    build.assert_called_once_with(dto)
    queue.fail_queue_item.assert_called_once()
    queue.complete_queue_item.assert_not_called()

    failure = queue.fail_queue_item.call_args.kwargs
    assert "Output construction failed" in failure["error_message"]

    cleanup.assert_not_called()
    env.client.delete_queue_item.assert_not_called()
    env.client.acknowledge_enqueue.assert_called_once()


@pytest.mark.parametrize(
    "mode, first_outcome, second_outcome",
    [
        ("Remote Only", "missing_model", "missing_model"),
        ("Remote Only", "missing_model", "success"),
        ("Remote Only", "transient", "missing_model"),
        ("Distributed", "missing_model", "missing_model"),
        ("Remote Only", "graph", "graph"),
        ("Remote Only", "missing_model", "graph"),
        ("Remote Only", "graph", "success"),
        ("Remote Only", "rate_limited", "graph"),
        ("Distributed", "graph", "graph"),
        ("Remote Only", "missing_model", "canceled"),
        ("Remote Only", "missing_model", "deleted"),
    ],
)
def test_remote_only_worker_exhaustion(pool_environment, monkeypatch, mode, first_outcome, second_outcome):
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker.remote_client import RemoteHTTPError

    env = pool_environment
    monkeypatch.setattr(worker_pool, "_defer_worker_lanes", Mock())
    services = env.services
    queue = services.session_queue
    item = env.queue_item

    first = env.worker
    second = worker_pool.WorkerSpec(
        url="http://other-worker.test",
        name="Alternative worker",
        slot=3,
    )

    settings = replace(
        env.settings,
        mode=mode,
        workers=(first, second),
        auto_transfer_missing_models=False,
    )

    item.status = "waiting" if mode == "Remote Only" else "pending"
    queue.get_queue_item = Mock(return_value=item)

    transition = _single_item_transition(item)

    queue.transition_queue_item_if_status = Mock(side_effect=transition)

    def item_ids(*_args, statuses, **_kwargs):
        return {item.item_id: 0} if item.status in statuses else {}

    monkeypatch.setattr(worker_pool, "_queue_root_priorities", item_ids)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(
        worker_pool,
        "_local_worker_reservation",
        lambda *_args: (0, None),
    )

    lock = Mock()
    lock.acquire.return_value = True

    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: env.client)
    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_args: None)

    attempted = []

    def run_job(_services, candidate, _settings, worker):
        attempted.append(worker.url)
        outcome = first_outcome if worker.url == first.url else second_outcome

        if outcome == "missing_model":
            raise RemoteModelUnavailableError(f"Required model unavailable on {worker.name}")

        if outcome == "graph":
            raise RemoteHTTPError(
                422,
                "/api/v1/queue/default/enqueue_batch",
                '{"detail":[{"loc":["body","batch","graph"],"msg":"Invalid graph"}]}',
            )

        if attempted.count(worker.url) == 1:
            if outcome == "transient":
                raise RemoteInvokeError("Temporary connection failure") from TimeoutError("Worker unavailable")
            if outcome == "rate_limited":
                raise RemoteHTTPError(
                    429,
                    "/api/v1/queue/default/enqueue_batch",
                    "Receipt allowance exhausted",
                )

        candidate.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    pool = worker_pool._RemoteWorkerPool(services, "default", "user-1")

    # One permanently failed worker must not prevent
    # another selected worker from claiming the job.
    pool._run_lane(first)

    expected_waiting = "waiting" if mode == "Remote Only" else "pending"
    assert item.status == expected_waiting
    assert attempted == [first.url]

    if mode == "Remote Only" and first_outcome in {"missing_model", "graph"}:
        alias = replace(
            first,
            url=first.url.rstrip("/") + "/",
            name="Another GPU lane",
        )

        assert worker_pool._worker_key(alias.url) == worker_pool._worker_key(first.url)

        pool._run_lane(alias)

        assert attempted == [first.url]
        assert item.status == "waiting"

    if second_outcome in {"canceled", "deleted"}:
        from invokeai.app.services.session_queue.session_queue_common import (
            SessionQueueItemNotFoundError,
        )

        assert item.item_id in pool._permanent_failures

        item.status = "canceled"

        if second_outcome == "deleted":
            queue.get_queue_item.side_effect = SessionQueueItemNotFoundError("Queue item deleted")

        pool._run_lane(second)

        assert attempted == [first.url]
        assert not pool._active_item_ids
        assert not pool._permanent_failures
        return

    pool._run_lane(second)

    assert attempted == [first.url, second.url]
    assert not pool._active_item_ids

    if mode == "Distributed":
        assert item.status == "pending"
        assert not pool._permanent_failures

    elif first_outcome in {"transient", "rate_limited"}:
        assert item.status == "waiting"

        pool._run_lane(first)

        assert attempted == [first.url, second.url, first.url]
        assert item.status == "completed"
        assert not pool._permanent_failures

    elif second_outcome in {"missing_model", "graph"}:
        assert item.status == "failed"
        assert not pool._permanent_failures

    else:
        assert item.status == "completed"
        assert not pool._permanent_failures


@pytest.fixture
def alternate_worker_environment(pool_environment, monkeypatch):
    from dataclasses import replace

    env = pool_environment
    services = env.services
    queue = services.session_queue
    item = env.queue_item

    first = env.worker
    second = worker_pool.WorkerSpec(
        url="http://alternate-worker.test",
        name="Alternate worker",
        slot=3,
    )

    settings = replace(
        env.settings,
        mode="Remote Only",
        workers=(first, second),
    )

    item.status = "waiting"
    queue.get_queue_item = Mock(return_value=item)

    transition = _single_item_transition(item)

    queue.transition_queue_item_if_status = Mock(side_effect=transition)

    def item_ids(_queue_id, _user_id, statuses):
        return {item.item_id: 0} if item.status in statuses else {}

    queue.get_root_queue_item_priorities = Mock(side_effect=item_ids)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(
        worker_pool,
        "_local_worker_reservation",
        lambda *_args: (0, None),
    )

    lock = Mock()
    lock.acquire.return_value = True

    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: env.client)
    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_args: None)

    instance = worker_pool._RemoteWorkerPool(services, "default", "user-1")

    return SimpleNamespace(
        services=services,
        queue=queue,
        item=item,
        first=first,
        second=second,
        settings=settings,
        instance=instance,
    )


@pytest.mark.parametrize("failure_boundary", ["roots", "item", "claim"])
def test_failed_last_lane_recovers_without_new_submission(alternate_worker_environment, monkeypatch, failure_boundary):
    import threading
    from dataclasses import replace

    env = alternate_worker_environment
    env.item.queue_id = "default"
    settings = replace(env.settings, workers=(env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(worker_pool, "_configured_remote_capacity", lambda *_: 1)
    monkeypatch.setattr(worker_pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)

    original_scan = env.queue.get_root_queue_item_priorities.side_effect
    original_transition = env.queue.transition_queue_item_if_status.side_effect
    failures_remaining = 5 if failure_boundary == "item" else 1

    def scan(*args):
        nonlocal failures_remaining
        if failure_boundary == "roots" and failures_remaining:
            failures_remaining -= 1
            raise RuntimeError("temporary root lookup failure")
        return original_scan(*args)

    def read_item(_item_id):
        nonlocal failures_remaining
        # Initial scheduling reads must succeed so the last lane, not the
        # scheduler's existing individual-hint retry, encounters the outage.
        if (
            failure_boundary == "item"
            and failures_remaining
            and threading.current_thread().name == f"invokeai-remote-pool-{env.first.name}-1"
        ):
            failures_remaining -= 1
            raise RuntimeError("temporary queue item lookup failure")
        return env.item

    def transition(item_id, status, expected, **kwargs):
        nonlocal failures_remaining
        if failure_boundary == "claim" and status == "in_progress" and failures_remaining:
            failures_remaining -= 1
            raise RuntimeError("temporary claim write failure before commit")
        return original_transition(item_id, status, expected, **kwargs)

    env.queue.get_root_queue_item_priorities.side_effect = scan
    env.queue.get_queue_item.side_effect = read_item
    env.queue.transition_queue_item_if_status.side_effect = transition
    env.queue.get_recoverable_remote_worker_item_ids = Mock(
        side_effect=lambda: [env.item.item_id] if env.item.status == "waiting" else []
    )
    ran = threading.Event()
    calls = []

    def run_job(_services, candidate, _settings, worker):
        calls.append((candidate.item_id, worker))
        candidate.status = "completed"
        ran.set()
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    try:
        assert worker_pool.schedule_remote_worker_pools([env.item.item_id], env.services)
        assert ran.wait(5), "Parked job did not recover after the last lane failed"
        assert failures_remaining == 0
        assert calls == [(env.item.item_id, env.first)]
        assert env.item.status == "completed"
        env.queue.get_recoverable_remote_worker_item_ids.assert_called()
    finally:
        worker_pool.stop_remote_worker_pools(env.services)


@pytest.mark.parametrize("outcome", ["admission", "capacity", "model", "uncertain", "conflict"])
@pytest.mark.parametrize("committed", [False, True])
def test_lane_reconciles_failed_settlement_before_releasing_claim(
    alternate_worker_environment, monkeypatch, outcome, committed
):
    from copy import copy
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteHTTPError,
        RemoteOutcomeUncertainError,
        RemoteQueueAdmissionRejectedError,
    )

    env = alternate_worker_environment
    instance = env.instance
    item = env.item
    item.queue_id = "default"
    item.device = None
    item.status_sequence = 0
    settings = replace(env.settings, workers=(env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    start_scheduler = Mock(side_effect=[True])
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", start_scheduler)
    monkeypatch.setattr(worker_pool, "_ADMISSION_RETRY_SECONDS", 0)
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    # Fail deterministically instead of hanging if recovery never settles.
    sleeps = Mock(side_effect=[None] * 20)
    monkeypatch.setattr(worker_pool.time, "sleep", sleeps)
    retryable = outcome in {"admission", "capacity"}
    target = "waiting" if retryable else "failed"
    error = {
        "admission": RemoteQueueAdmissionRejectedError("Queue full"),
        "capacity": RemoteModelTransferCapacityError("Too many simultaneous model transfer requests"),
        "model": RemoteModelUnavailableError("Missing model"),
        "uncertain": RemoteOutcomeUncertainError("Remote outcome unknown"),
        "conflict": RemoteHTTPError(409, "/enqueue_batch", "Unknown conflict"),
    }[outcome]
    settlement_attempts = []
    reads_after_error = []
    lost_response = False

    def read(_item_id):
        if lost_response and not reads_after_error:
            # A transient read failure must not cause the lane to abandon its claim.
            assert item.item_id in instance._active_item_ids
            reads_after_error.append(True)
            raise RuntimeError("Temporary settlement read failure")
        return copy(item)

    def transition(item_id, status, expected, **kwargs):
        nonlocal lost_response
        assert item_id == item.item_id
        if item.status not in expected or kwargs["expected_status_sequence"] != item.status_sequence:
            return None
        if status == target:
            assert item.item_id in instance._active_item_ids
            settlement_attempts.append(kwargs["expected_status_sequence"])
            if not lost_response and not committed:
                lost_response = True
                raise RuntimeError("Write failed before commit")
        item.status = status
        item.status_sequence += 1
        if status == "in_progress":
            item.device = kwargs["device"]
        candidate = kwargs["queue_item"]
        candidate.status = item.status
        candidate.status_sequence = item.status_sequence
        candidate.device = item.device
        if status == target and not lost_response:
            # Include mutation of the caller's snapshot before the exception.
            lost_response = True
            raise RuntimeError("Write committed but acknowledgement lost")
        return candidate

    env.queue.get_queue_item.side_effect = read
    env.queue.transition_queue_item_if_status.side_effect = transition
    attempts = []

    def run_job(_services, candidate, _settings, worker):
        attempts.append((candidate.item_id, worker))
        if len(attempts) == 1:
            raise error
        assert retryable, "An uncertain or terminal failure must not replay"
        item.status = "completed"
        item.status_sequence += 1
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    instance._run_lane(env.first)
    assert lost_response and reads_after_error == [True]
    assert settlement_attempts == ([1] if committed else [1, 1])
    assert item.status == target
    assert item.status_sequence == 2
    assert attempts == [(item.item_id, env.first)]
    assert not instance._active_item_ids

    if retryable:
        scheduler = worker_pool._SCHEDULERS[id(env.queue)]
        assert list(scheduler.admission_retries) == [(item.item_id, worker_pool._worker_key(env.first.url))]
        start_scheduler.assert_called_once_with(env.services, scheduler)
        # Consume the actual scheduler wakeup, without creating a background thread.
        monkeypatch.setattr(instance, "ensure_workers", lambda workers: instance._run_lane(workers[0]))
        worker_pool._run_pool_scheduler(env.services, scheduler)
        assert item.status == "completed"
        assert attempts == [(item.item_id, env.first)] * 2
    else:
        start_scheduler.assert_not_called()
        instance._run_lane(env.first)
        assert attempts == [(item.item_id, env.first)]
    assert not worker_pool._SCHEDULERS
    assert not instance._active_item_ids
    assert not instance._permanent_failures


@pytest.mark.parametrize("boundary", ["eligible", "claim", "defer"])
@pytest.mark.parametrize("deleted", [False, True])
def test_queue_item_scan_distinguishes_missing_items_from_read_failures(
    alternate_worker_environment, boundary, deleted
):
    env = alternate_worker_environment
    error = SessionQueueItemNotFoundError("Queue item deleted") if deleted else RuntimeError("queue unavailable")
    env.queue.get_queue_item.side_effect = error

    def scan():
        if boundary == "eligible":
            return worker_pool._has_eligible_item(env.services, queue_id="default", user_id="user-1", worker=env.first)
        if boundary == "claim":
            return worker_pool._claim_for_worker(
                env.services, queue_id="default", user_id="user-1", worker=env.first, excluded=set()
            )
        return env.instance._pending_worker_ids(env.first)

    if deleted:
        assert scan() == {"eligible": False, "claim": None, "defer": []}[boundary]
    else:
        with pytest.raises(
            worker_pool._RemoteQueueRecoveryError, match=f"Could not read remote queue item {env.item.item_id}"
        ) as exc:
            scan()
        assert exc.value.__cause__ is error
    env.queue.transition_queue_item_if_status.assert_not_called()


def test_unknown_enqueue_conflict_is_not_requeued(alternate_worker_environment, monkeypatch):
    from invokeai.app.invocations.remote_worker.remote_client import RemoteHTTPError

    env = alternate_worker_environment
    run_job = Mock(side_effect=RemoteHTTPError(409, "/api/v1/queue/default/enqueue_batch", "Idempotency conflict"))
    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    env.instance._run_lane(env.first)
    env.instance._run_lane(env.second)
    assert env.item.status == "failed"
    run_job.assert_called_once()


def test_permanent_failure_wakes_retired_alternate(alternate_worker_environment, monkeypatch):
    import threading

    env = alternate_worker_environment
    instance = env.instance

    second_key = worker_pool._worker_key(env.second.url)
    lane_key = (second_key, 0)

    wake = Mock()
    monkeypatch.setattr(worker_pool, "_defer_worker_lanes", wake)

    retired = []

    def run_job(_services, candidate, _settings, worker):
        assert worker == env.first
        assert candidate.status == "in_progress"

        # Simulate the alternate lane checking for work while
        # the first worker owns the only available item.
        instance._lanes[lane_key] = threading.current_thread()

        retired.append(instance._retire_idle_lane(env.second))

        raise RemoteModelUnavailableError("Required model unavailable")

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    instance._run_lane(env.first)

    assert retired == [True]
    assert lane_key not in instance._lanes
    assert env.item.status == "waiting"
    assert not instance._active_item_ids

    # Requeued work must wake the eligible alternate worker.
    wake.assert_called_once_with(
        [env.item.item_id],
        env.services,
        second_key,
    )


def test_active_item_cannot_be_reclaimed_during_requeue(
    alternate_worker_environment,
):
    env = alternate_worker_environment
    instance = env.instance

    # Reproduce the interval between the database transition
    # to waiting and the previous lane releasing active ownership.
    instance._active_item_ids.add(env.item.item_id)

    with instance._claim_guard:
        excluded = instance._excluded_for_worker(env.second, set())

        claimed = worker_pool._claim_for_worker(
            env.services,
            queue_id="default",
            user_id="user-1",
            worker=env.second,
            excluded=excluded,
        )

    assert claimed is None
    assert env.item.status == "waiting"
    env.queue.transition_queue_item_if_status.assert_not_called()


@pytest.mark.parametrize("alternate_succeeds", [True, False])
@pytest.mark.parametrize("transient_first", [False, True])
def test_concurrent_worker_failure_handoff(
    alternate_worker_environment, monkeypatch, alternate_succeeds, transient_first
):
    import threading

    from invokeai.app.invocations.remote_worker.remote_client import RemoteHTTPError

    env = alternate_worker_environment
    instance = env.instance
    item = env.item

    item.queue_id = "default"
    item.root_item_id = None

    key = (id(env.queue), "default", "user-1")

    monkeypatch.setattr(worker_pool, "_POOLS", {key: instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(
        worker_pool,
        "_LANE_THREAD_BUDGET",
        worker_pool._LaneThreadBudget(),
    )
    monkeypatch.setattr(
        worker_pool,
        "_EXECUTION_SLOTS",
        worker_pool._RemoteExecutionSlots(),
    )
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 2)
    monkeypatch.setattr(worker_pool, "_configured_remote_capacity", lambda *_: 1)
    monkeypatch.setattr(worker_pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)
    # Keep same-worker retries pending while checking the faster alternate handoff.
    monkeypatch.setattr(worker_pool, "_ADMISSION_RETRY_SECONDS", 60.0)

    first_started = threading.Event()
    release_first = threading.Event()
    first_finished = threading.Event()

    alternate_retired = threading.Event()
    alternate_started = threading.Event()
    release_alternate = threading.Event()
    alternate_finished = threading.Event()

    attempted = []
    lane_threads = []
    scheduler_threads = []
    alternate_threads = []
    observed_failures = []
    observed_pool = []

    original_lane = worker_pool._RemoteWorkerPool._run_registered_lane
    original_scheduler = worker_pool._run_pool_scheduler

    def observe_lane(pool, worker, lane_key):
        thread = threading.current_thread()
        lane_threads.append(thread)

        if worker == env.second:
            alternate_threads.append(thread)
            ordinal = len(alternate_threads)

        try:
            original_lane(pool, worker, lane_key)
        finally:
            if worker == env.first:
                first_finished.set()
            elif ordinal == 1:
                alternate_retired.set()
            else:
                alternate_finished.set()

    def observe_scheduler(services, state):
        scheduler_threads.append(threading.current_thread())
        original_scheduler(services, state)

    monkeypatch.setattr(worker_pool._RemoteWorkerPool, "_run_registered_lane", observe_lane)
    monkeypatch.setattr(worker_pool, "_run_pool_scheduler", observe_scheduler)

    def run_job(_services, candidate, _settings, worker):
        attempted.append(worker.url)

        if worker == env.first:
            first_started.set()

            if not release_first.wait(5):
                raise RuntimeError("First worker was not released")

            if transient_first:
                raise RemoteHTTPError(
                    429,
                    "/api/v1/queue/default/enqueue_batch",
                    "First worker temporarily unavailable",
                )

            raise RemoteModelUnavailableError("Required model unavailable on first worker")

        with worker_pool._POOL_LOCK:
            active_pool = worker_pool._POOLS[key]

        with active_pool._claim_guard:
            observed_failures.append(set(active_pool._permanent_failures.get(item.item_id, set())))

        observed_pool.append(active_pool)

        alternate_started.set()

        if not release_alternate.wait(5):
            raise RuntimeError("Alternate worker was not released")

        if not alternate_succeeds:
            if transient_first:
                raise RemoteHTTPError(
                    429,
                    "/api/v1/queue/default/enqueue_batch",
                    "Alternate worker temporarily unavailable",
                )

            raise RemoteModelUnavailableError("Required model unavailable on alternate worker")

        candidate.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    try:
        instance.ensure_workers((env.first,))
        assert first_started.wait(5)
        assert item.status == "in_progress"

        # The alternate has no available work and retires.
        instance.ensure_workers((env.second,))
        assert alternate_retired.wait(5)

        # First worker fails after the alternate has retired.
        release_first.set()

        # The real deferred scheduler must restart the alternate.
        assert alternate_started.wait(5)
        assert first_finished.wait(5)

        active_pool = observed_pool[0]

        with active_pool._claim_guard:
            assert active_pool._active_item_ids == {item.item_id}

        expected_failures = set() if transient_first else {worker_pool._worker_key(env.first.url)}
        assert observed_failures == [expected_failures]

        with worker_pool._POOL_LOCK:
            assert worker_pool._POOLS.get(key) is active_pool

        release_alternate.set()
        assert alternate_finished.wait(5)

        expected = "completed" if alternate_succeeds else "waiting" if transient_first else "failed"

        assert item.status == expected
        assert attempted == [env.first.url, env.second.url]
        assert not instance._active_item_ids
        assert not active_pool._active_item_ids
        assert not active_pool._permanent_failures

        if transient_first:
            with worker_pool._POOL_LOCK:
                pending = worker_pool._SCHEDULERS[id(env.queue)].admission_retries
                assert (item.item_id, worker_pool._worker_key(env.first.url)) in pending
                if not alternate_succeeds:
                    assert (item.item_id, worker_pool._worker_key(env.second.url)) in pending

        assert len(alternate_threads) == 2

    finally:
        release_first.set()
        release_alternate.set()

        worker_pool.stop_remote_worker_pools(env.services)

        for thread in lane_threads + scheduler_threads:
            thread.join(timeout=5)

    assert not any(thread.is_alive() for thread in lane_threads + scheduler_threads)
    assert not worker_pool._POOLS
    assert not worker_pool._SCHEDULERS


def test_temporary_settlement_failure_recovers_without_regeneration(pool_environment, monkeypatch):
    env = pool_environment
    queue = env.services.session_queue

    dispatch = Mock(
        return_value=(
            env.client,
            42,
            {},
            {"input.png": "local.png"},
            {"input.mp4": "local.mp4"},
        )
    )

    monkeypatch.setattr(worker_pool, "_dispatch_remote", dispatch)
    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_args: None)

    queue.complete_queue_item.side_effect = RuntimeError("Completion write failed")

    def fail_after_recovery(**kwargs):
        if queue.fail_queue_item.call_count == 1:
            raise RuntimeError("Database temporarily unavailable")

        env.local_status[0] = "failed"
        return SimpleNamespace(status="failed")

    queue.fail_queue_item.side_effect = fail_after_recovery

    assert env.run() == "failed"

    assert env.local_status[0] == "failed"
    assert queue.fail_queue_item.call_count == 2

    dispatch.assert_called_once()
    env.importer.assert_called_once()

    env.client.delete_queue_item.assert_not_called()


@pytest.mark.parametrize("terminal_status", ["canceled", "completed", "failed"])
def test_settlement_retry_preserves_terminal_status(pool_environment, monkeypatch, terminal_status):
    env = pool_environment
    queue = env.services.session_queue

    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_: None)

    queue.complete_queue_item.side_effect = RuntimeError("Completion write failed")

    def fail_then_settle(**kwargs):
        env.local_status[0] = terminal_status
        raise RuntimeError("Settlement response unavailable")

    queue.fail_queue_item.side_effect = fail_then_settle

    assert env.run() == terminal_status

    queue.fail_queue_item.assert_called_once()
    env.dispatch.assert_called_once()
    env.importer.assert_called_once()
    env.client.delete_queue_item.assert_not_called()


def test_temporary_settlement_status_read_failure(pool_environment, monkeypatch):
    env = pool_environment
    queue = env.services.session_queue

    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_: None)

    imported = False
    post_import_reads = 0

    def import_result(*args, **kwargs):
        nonlocal imported
        imported = True
        return [], []

    def read_item(_item_id):
        nonlocal post_import_reads

        if imported:
            post_import_reads += 1

            if post_import_reads in {2, 3}:
                raise RuntimeError("Database temporarily unavailable")

        return SimpleNamespace(status=env.local_status[0])

    env.importer.side_effect = import_result
    queue.get_queue_item.side_effect = read_item

    assert env.run() == "completed"

    env.dispatch.assert_called_once()
    env.importer.assert_called_once()
    queue.complete_queue_item.assert_called_once()
    queue.fail_queue_item.assert_not_called()
    env.client.delete_queue_item.assert_called_once_with(42, "default")


def test_receipt_acknowledged_before_media_import(pool_environment):
    env = pool_environment
    observed = []

    def import_result(*args, **kwargs):
        observed.append(env.client.acknowledge_enqueue.call_count)
        return [], []

    env.importer.side_effect = import_result

    assert env.run() == "completed"
    assert observed == [1]

    key = env.dispatch.call_args.kwargs["idempotency_key"]
    env.client.acknowledge_enqueue.assert_called_once_with(key, "default")

    env.dispatch.assert_called_once()
    env.importer.assert_called_once()


def test_receipt_acknowledgement_recovers_from_temporary_failure(pool_environment, monkeypatch):
    env = pool_environment

    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_: None)

    env.client.acknowledge_enqueue.side_effect = [
        RemoteInvokeError("Temporary connection failure"),
        RemoteInvokeError("Acknowledgement response lost"),
        None,
    ]

    assert env.run() == "completed"

    key = env.dispatch.call_args.kwargs["idempotency_key"]

    assert env.client.acknowledge_enqueue.call_count == 3
    assert all(call.args == (key, "default") for call in env.client.acknowledge_enqueue.call_args_list)

    env.dispatch.assert_called_once()
    env.importer.assert_called_once()
    env.services.session_queue.complete_queue_item.assert_called_once()
    env.services.session_queue.fail_queue_item.assert_not_called()


@pytest.mark.parametrize("queue_full", [False, True])
def test_transient_rejection_wakes_retired_alternate(alternate_worker_environment, monkeypatch, queue_full):
    import threading

    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteHTTPError,
        RemoteQueueAdmissionRejectedError,
    )

    env = alternate_worker_environment
    instance = env.instance

    second_key = worker_pool._worker_key(env.second.url)
    lane_key = (second_key, 0)

    wake = Mock()
    monkeypatch.setattr(worker_pool, "_defer_worker_lanes", wake)

    retired = []

    def run_job(_services, candidate, _settings, worker):
        assert worker == env.first
        assert candidate.status == "in_progress"

        instance._lanes[lane_key] = threading.current_thread()
        retired.append(instance._retire_idle_lane(env.second))

        if queue_full:
            raise RemoteQueueAdmissionRejectedError("Remote queue did not accept the graph")

        raise RemoteHTTPError(
            429,
            "/api/v1/queue/default/enqueue_batch",
            "Remote queue temporarily unavailable",
        )

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    instance._run_lane(env.first)

    assert retired == [True]
    assert lane_key not in instance._lanes
    assert env.item.status == "waiting"
    assert not instance._active_item_ids
    assert not instance._permanent_failures

    assert wake.call_args_list == [
        call(
            [env.item.item_id],
            env.services,
            worker_pool._worker_key(env.first.url),
            retry_delay=worker_pool._ADMISSION_RETRY_SECONDS,
        ),
        call([env.item.item_id], env.services, second_key),
    ]


@pytest.mark.parametrize(
    ("failure", "probe_seconds"),
    [
        ("capacity", 0.0),
        ("lost_handle", 0.0),
        ("transport", 0.0),
        pytest.param("capacity", 1.95, id="slow-probe"),
    ],
)
@pytest.mark.parametrize("rescan", [False, True])
def test_new_job_runs_during_another_jobs_worker_backoff(
    alternate_worker_environment, pool_environment, monkeypatch, failure, probe_seconds, rescan
):
    from copy import copy
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker.errors import RemoteRetryableError

    env = alternate_worker_environment
    first = env.item
    first.queue_id = "default"
    first.status_sequence = 0
    second = copy(first)
    second.item_id += 1
    second.status = "waiting"
    items = {first.item_id: first, second.item_id: second}
    visible = [first.item_id]
    settings = replace(env.settings, workers=(env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): env.instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    clock = [100.0]
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    env.queue.get_queue_item.side_effect = lambda item_id: items[item_id]
    env.queue.get_root_queue_item_priorities.side_effect = lambda _q, _u, statuses: {
        item_id: 0 for item_id in visible if items[item_id].status in statuses
    }
    env.queue.get_recoverable_remote_worker_item_ids = Mock(
        side_effect=lambda: [item_id for item_id in visible if items[item_id].status == "waiting"]
    )

    def transition(item_id, status, expected, **kwargs):
        item = items[item_id]
        if item.status not in expected or kwargs.get("expected_status_sequence") != item.status_sequence:
            return None
        item.status = status
        item.status_sequence += 1
        return item

    env.queue.transition_queue_item_if_status.side_effect = transition
    attempts = []

    def run_job(_services, item, _settings, _worker):
        attempts.append(item.item_id)
        if item is first and attempts.count(first.item_id) == 1:
            if failure == "capacity":
                raise RemoteModelTransferCapacityError("Transfer capacity exhausted")
            if failure == "lost_handle":
                raise RemoteRetryableError("Transfer handle disappeared after receiver restart")
            raise RemoteInvokeError("Temporary transfer failure") from TimeoutError("Polling timed out")
        item.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    env.instance._run_lane(env.first)
    assert first.status == "waiting"
    assert attempts == [first.item_id]
    scheduler = worker_pool._SCHEDULERS[id(env.queue)]
    key = (first.item_id, worker_pool._worker_key(env.first.url))
    deadline = scheduler.admission_retries[key]
    assert deadline > clock[0]
    # A replacement pool must not lose the deadline, even if ordinary hints
    # are discarded for a full persisted-root rescan.
    worker_pool._reclaim_idle_pool(env.instance)
    if rescan:
        worker_pool._request_pool_rescan(env.services)
    clock[0] += 0.25
    visible.append(second.item_id)

    if probe_seconds:

        def probe():
            clock[0] += probe_seconds
            return None

        pool_environment.client.get_current_item.side_effect = probe

    monkeypatch.setattr(
        worker_pool._RemoteWorkerPool, "ensure_workers", lambda pool, workers: pool._run_lane(workers[0])
    )
    worker_pool.schedule_remote_worker_pools([second.item_id], env.services)

    def wait_for_deadline(timeout):
        assert second.status == "completed"
        assert first.status == "waiting"
        assert attempts == [first.item_id, second.item_id]
        assert scheduler.admission_retries[key] == deadline
        assert timeout > 0
        clock[0] = deadline

    # Drain real scheduler requests. Both ordinary submission and persisted
    # rescan must let the new job run before the admission retry is due.
    monkeypatch.setattr(scheduler.wakeup, "wait", wait_for_deadline)
    worker_pool._run_pool_scheduler(env.services, scheduler)
    assert first.status == "completed"
    assert attempts == [first.item_id, second.item_id, first.item_id]
    assert not worker_pool._SCHEDULERS


def test_ready_job_runs_between_repeated_pre_admission_retries(alternate_worker_environment, monkeypatch):
    from copy import copy
    from dataclasses import replace

    env = alternate_worker_environment
    first = env.item
    first.queue_id = "default"
    first.status_sequence = 0
    first.created_at = 100.0
    first.started_at = None
    first.device = None

    second = copy(first)
    second.item_id += 1

    third = copy(first)
    third.item_id += 2

    items = {item.item_id: item for item in (first, second, third)}
    settings = replace(env.settings, workers=(env.first,))

    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(
        worker_pool,
        "_POOLS",
        {(id(env.queue), "default", "user-1"): env.instance},
    )
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(
        worker_pool,
        "_LANE_THREAD_BUDGET",
        worker_pool._LaneThreadBudget(),
    )
    monkeypatch.setattr(
        worker_pool,
        "_EXECUTION_SLOTS",
        worker_pool._RemoteExecutionSlots(),
    )
    monkeypatch.setattr(
        worker_pool,
        "_start_pool_scheduler_locked",
        Mock(return_value=True),
    )

    clock = [100.0]
    monkeypatch.setattr(
        worker_pool,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()),
    )

    env.queue.get_queue_item.side_effect = lambda item_id: items[item_id]

    def ordered_roots(_queue_id, _user_id, statuses):
        return {item_id: 0 for item_id, item in sorted(items.items()) if item.status in statuses}

    env.queue.get_root_queue_item_priorities.side_effect = ordered_roots

    env.queue.get_recoverable_remote_worker_item_ids = Mock(
        side_effect=lambda: [item_id for item_id, item in items.items() if item.status == "waiting"]
    )

    def transition(item_id, status, expected, **kwargs):
        item = items[item_id]
        if item.status not in expected or kwargs.get("expected_status_sequence") != item.status_sequence:
            return None
        item.status = status
        item.status_sequence += 1
        if status == "in_progress":
            item.started_at = clock[0]
            item.device = kwargs["device"]
        return item

    env.queue.transition_queue_item_if_status.side_effect = transition

    attempts = []

    def run_job(_services, item, _settings, _worker):
        attempts.append(item.item_id)

        if item.item_id != third.item_id and attempts.count(item.item_id) <= 2:
            clock[0] += 2.1
            raise RemoteInvokeError("Temporary transfer polling failure") from TimeoutError("Polling timed out")

        item.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    try:
        env.instance._run_lane(env.first)
        scheduler = worker_pool._SCHEDULERS[id(env.queue)]

        monkeypatch.setattr(
            worker_pool._RemoteWorkerPool,
            "ensure_workers",
            lambda pool, workers: pool._run_lane(workers[0]),
        )

        def advance_clock(timeout):
            clock[0] += timeout

        monkeypatch.setattr(scheduler.wakeup, "wait", advance_clock)

        worker_pool._run_pool_scheduler(env.services, scheduler)

        assert all(item.status == "completed" for item in items.values())
        assert attempts[:3] == list(items), f"Ready job lost its turn. Full claim sequence: {attempts}"
    finally:
        worker_pool.stop_remote_worker_pools(env.services)


def test_worker_reconsidered_after_expired_retry_and_failed_handoff(alternate_worker_environment, monkeypatch):
    import threading

    env = alternate_worker_environment
    instance = env.instance
    item = env.item
    item.queue_id = "default"
    item.root_item_id = None

    monkeypatch.setattr(
        worker_pool,
        "_POOLS",
        {(id(env.queue), "default", "user-1"): instance},
    )
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(
        worker_pool,
        "_LANE_THREAD_BUDGET",
        worker_pool._LaneThreadBudget(),
    )
    monkeypatch.setattr(
        worker_pool,
        "_EXECUTION_SLOTS",
        worker_pool._RemoteExecutionSlots(),
    )
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 2)
    monkeypatch.setattr(worker_pool, "_configured_remote_capacity", lambda *_: 1)
    monkeypatch.setattr(worker_pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(worker_pool, "_ADMISSION_RETRY_SECONDS", 2.0)

    clock = [100.0]
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=worker_pool.time.sleep))
    started_threads: set[threading.Thread] = set()
    original_start = threading.Thread.start

    def capture_start(thread):
        original_start(thread)
        if thread.name.startswith("invokeai-remote-pool-"):
            started_threads.add(thread)

    monkeypatch.setattr(threading.Thread, "start", capture_start)

    original_start_scheduler = worker_pool._start_pool_scheduler_locked

    def start_or_wake(services, state):
        # Deferred startup and capacity polls advance virtual time, not wall time.
        # Admission fences are advanced explicitly by the test below.
        deadlines = (
            value.deadline if isinstance(value, worker_pool._CapacityWait) else value
            for value in state.pending.values()
        )
        due = min((deadline for deadline in deadlines if deadline is not None), default=clock[0])
        clock[0] = max(clock[0], due)
        return original_start_scheduler(services, state)

    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", start_or_wake)

    alternate_started = threading.Event()
    original_wakeup_consumed = threading.Event()
    release_alternate = threading.Event()
    alternate_offline = threading.Event()
    completed = threading.Event()

    first_client = Mock()
    second_client = Mock()

    def probe_alternate():
        if alternate_offline.is_set():
            raise RemoteInvokeError("Alternate worker disconnected") from TimeoutError("Worker offline")
        return None

    second_client.get_current_item.side_effect = probe_alternate

    monkeypatch.setattr(
        worker_pool,
        "_authorized_remote_client",
        lambda _services, url, _user_id: (first_client if url == env.first.url else second_client),
    )

    first_key = worker_pool._worker_key(env.first.url)
    original_ensure = worker_pool.ensure_remote_worker_pool

    def observe_wakeup(services, item_id, *, worker_key=None):
        result = original_ensure(services, item_id, worker_key=worker_key)
        if worker_key == first_key and alternate_started.is_set() and item.status == "in_progress":
            original_wakeup_consumed.set()
        return result

    monkeypatch.setattr(worker_pool, "ensure_remote_worker_pool", observe_wakeup)

    attempts = []

    def run_job(_services, candidate, _settings, worker):
        attempts.append(worker.url)

        if worker == env.first:
            if attempts.count(worker.url) == 1:
                raise RemoteModelTransferCapacityError("Temporary transfer capacity rejection")

            candidate.status = "completed"
            completed.set()
            return "completed"

        alternate_started.set()

        if not release_alternate.wait(10):
            raise RuntimeError("Alternate worker was not released")

        alternate_offline.set()

        raise RemoteInvokeError("Alternate transfer polling failed") from TimeoutError("Worker disconnected")

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    try:
        instance.ensure_workers((env.first,))

        assert alternate_started.wait(5), "Initial alternate-worker handoff did not occur"

        # The alternate holds the root before the original retry expires,
        # regardless of how long the runner took to start either thread.
        with worker_pool._POOL_LOCK:
            state = worker_pool._SCHEDULERS[id(env.queue)]
            request = (item.item_id, first_key)
            deadline = state.admission_retries[request]
            assert clock[0] < deadline
            assert item.status == "in_progress"
            clock[0] = deadline
            state.wakeup.notify_all()

        assert original_wakeup_consumed.wait(5), "Did not reproduce retry expiry during alternate ownership"

        assert item.status == "in_progress"
        assert attempts == [env.first.url, env.second.url]

        release_alternate.set()

        assert completed.wait(5), f"Original worker was not reconsidered. Status: {item.status}; attempts: {attempts}"

        assert item.status == "completed"
        assert attempts == [env.first.url, env.second.url, env.first.url]

    finally:
        release_alternate.set()
        worker_pool.stop_remote_worker_pools(env.services)
        # A retired lane is no longer in the pool's lane registry, but its
        # thread must still finish before the fixture restores the clock.
        for thread in tuple(started_threads):
            thread.join(timeout=5)
            assert not thread.is_alive(), f"{thread.name} did not stop"


@pytest.mark.parametrize("mode", ["Remote Only", "Distributed"])
@pytest.mark.parametrize("rejection", ["capacity", "storage", "untrusted"])
def test_model_transfer_rejection_settles_or_retries_without_submission(
    alternate_worker_environment, monkeypatch, mode, rejection
):
    import io
    import json
    import urllib.error
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig

    env = alternate_worker_environment
    instance = env.instance
    item = env.item
    item.queue_id = "default"
    item.status = "waiting" if mode == "Remote Only" else "pending"
    settings = replace(env.settings, mode=mode, workers=(env.first,), auto_transfer_missing_models=True)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    start_scheduler = Mock(side_effect=[True])
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", start_scheduler)
    clock = [100.0]
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    temporary = rejection == "capacity"
    reason = {
        "capacity": "Too many simultaneous model transfer requests",
        "storage": "Insufficient free disk space for model transfer staging and installation",
        "untrusted": (
            "Authorization: Bearer synthetic-bearer; password=synthetic-password; http://primary/other-capability"
        ),
    }[rejection]
    client = RemoteInvokeClient(RemoteConfig(base_url=env.first.url))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    capacity_available = False

    def submit(*_args, **_kwargs):
        if not capacity_available:
            raise urllib.error.HTTPError(
                env.first.url, 422, "Rejected", {}, io.BytesIO(json.dumps({"detail": reason}).encode())
            )
        return b'{"id":7,"status":"completed"}'

    raw = Mock(side_effect=submit)
    monkeypatch.setattr(client, "_request_raw", raw)
    attempts = []

    def run_job(_services, candidate, _settings, worker):
        attempts.append(worker)
        client.install_model_transfer({"kind": "file"})
        candidate.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    instance._run_lane(env.first)
    assert attempts == [env.first]
    raw.assert_called_once()
    assert not instance._active_item_ids
    if mode == "Distributed":
        assert item.status == "pending"
        start_scheduler.assert_not_called()
    elif not temporary:
        assert item.status == "failed"
        message = env.queue.transition_queue_item_if_status.call_args.kwargs["error_message"]
        if rejection == "untrusted":
            assert message == f"{env.first.name}: Model transfer rejected (HTTP 422)."
        else:
            assert reason in message
        start_scheduler.assert_not_called()
    else:
        assert item.status == "waiting"
        scheduler = worker_pool._SCHEDULERS[id(env.queue)]
        key = (item.item_id, worker_pool._worker_key(env.first.url))
        due = clock[0] + worker_pool._ADMISSION_RETRY_SECONDS
        assert scheduler.admission_retries == {key: due}
        start_scheduler.assert_called_once_with(env.services, scheduler)
        assert due > clock[0]
        # Capacity becomes available, with no new scheduling request. Drain
        # the already queued retry at its real backoff deadline.
        capacity_available = True
        clock[0] = due
        monkeypatch.setattr(instance, "ensure_workers", lambda workers: instance._run_lane(workers[0]))
        worker_pool._run_pool_scheduler(env.services, scheduler)
        assert item.status == "completed"
        assert attempts == [env.first, env.first]
        assert raw.call_count == 2
    if rejection == "untrusted":
        for secret in ("synthetic-bearer", "synthetic-password", "other-capability"):
            assert secret not in str(env.queue.transition_queue_item_if_status.call_args_list)
            assert secret not in str(env.services.logger.warning.call_args_list)
    assert not worker_pool._SCHEDULERS
    assert not instance._active_item_ids
    assert not instance._permanent_failures


@pytest.mark.parametrize("rejection", ["capacity", "receiver_interrupted", "transport"])
@pytest.mark.parametrize("final_status", ["completed", "failed"])
def test_model_transfer_retry_waits_do_not_emit_failure_before_settlement(
    alternate_worker_environment,
    remote_transfer_enabled,
    remote_sender_transfer_registry,
    monkeypatch,
    tmp_path,
    final_status,
    rejection,
):
    import io
    import json
    import urllib.error
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker import model_transfer
    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig

    env = alternate_worker_environment
    item = env.item
    item.queue_id = "default"
    item.status_sequence = 0
    transition = env.queue.transition_queue_item_if_status.side_effect

    def transition_with_sequence(item_id, status, expected, **kwargs):
        assert kwargs.get("expected_status_sequence") == item.status_sequence
        claimed = transition(item_id, status, expected, **kwargs)
        if claimed is not None:
            item.status_sequence += 1
        return claimed

    env.queue.transition_queue_item_if_status.side_effect = transition_with_sequence
    settings = replace(env.settings, workers=(env.first,), auto_transfer_missing_models=True)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): env.instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
    clock = [100.0]
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    monkeypatch.setattr(remote_nodes, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"weights")
    model = SimpleNamespace(path=source, hash="hash", name="model")
    context = SimpleNamespace(
        _data=SimpleNamespace(queue_item=item), _services=env.services, logger=env.services.logger
    )
    monkeypatch.setattr(model_transfer, "resolve_local_model_file", lambda *_: model)
    monkeypatch.setattr(model_transfer, "_bind_transfer_server", lambda _: Mock(server_port=40000))
    monkeypatch.setattr(model_transfer, "_route_local_ip", lambda _: "127.0.0.1")
    progress = Mock()
    monkeypatch.setattr(remote_nodes, "_emit_model_transfer_progress", progress)
    installed = False
    monkeypatch.setattr(
        remote_nodes, "_find_compatible_remote_model", lambda *_: {"key": "installed"} if installed else None
    )
    client = RemoteInvokeClient(RemoteConfig(base_url=env.first.url))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    monkeypatch.setattr(client, "get_current_item", Mock(return_value=None))
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: client)
    submissions = []
    waiting_times = []

    def submit(*_args, **_kwargs):
        nonlocal installed
        submissions.append(item.status)
        if len(submissions) <= 3:
            if rejection == "receiver_interrupted":
                return b'{"id":7,"status":"downloading"}'
            if rejection == "transport":
                raise urllib.error.HTTPError(env.first.url, 503, "Unavailable", {}, io.BytesIO(b"temporary outage"))
            reason = "Too many simultaneous model transfer requests"
        elif final_status == "failed":
            if rejection == "receiver_interrupted":
                return b'{"id":7,"status":"downloading"}'
            reason = "Insufficient free disk space for model transfer staging and installation"
        else:
            installed = True
            return b'{"id":7,"status":"completed"}'
        raise urllib.error.HTTPError(
            env.first.url, 422, "Rejected", {}, io.BytesIO(json.dumps({"detail": reason}).encode())
        )

    def poll(_job_id):
        if rejection == "receiver_interrupted" and not installed:
            return {"status": "error", "retryable": len(submissions) <= 3, "error": "download failed"}
        return {"status": "completed"}

    monkeypatch.setattr(client, "_request_raw", Mock(side_effect=submit))
    monkeypatch.setattr(client, "get_model_transfer_job", Mock(side_effect=poll))

    def run_job(_services, candidate, job_settings, worker):
        remote_nodes._transfer_missing_model_to_remote(
            context=context,
            invocation=object(),
            remote_client=client,
            remote_index=worker.slot,
            identifier={"key": "key"},
            transfer_host=job_settings.model_transfer_host,
            timeout_seconds=60,
        )
        candidate.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

    def phases():
        return [event.kwargs["phase"] for event in progress.call_args_list]

    try:
        env.instance._run_lane(env.first)
        monkeypatch.setattr(
            worker_pool._RemoteWorkerPool, "ensure_workers", lambda pool, workers: pool._run_lane(workers[0])
        )
        assert item.status == "waiting"
        scheduler = worker_pool._SCHEDULERS[id(env.queue)]
        key = (item.item_id, worker_pool._worker_key(env.first.url))
        due = scheduler.admission_retries[key]
        assert due is not None and due > clock[0]
        clock[0] = due

        def advance_wait(timeout):
            assert item.status == "waiting"
            assert len(waiting_times) < 32, "Scheduler never recovered"
            waiting_times.append(timeout)
            clock[0] += timeout

        monkeypatch.setattr(scheduler.wakeup, "wait", advance_wait)
        worker_pool._run_pool_scheduler(env.services, scheduler)
        assert item.status == final_status
        assert submissions == ["in_progress"] * 4
        assert not worker_pool._SCHEDULERS
        assert not env.instance._active_item_ids
        # Three recoverable transfer failures must not be presented as terminal errors.
        assert phases().count("failed") == (1 if final_status == "failed" else 0), phases()
        assert phases().count("retrying") == 3, phases()
        assert phases()[-1] == final_status
        attempts = {call.kwargs["transfer_attempt_id"] for call in progress.call_args_list}
        assert len(attempts) == 4
        preparing = [call.kwargs for call in progress.call_args_list if call.kwargs["phase"] == "preparing"]
        orders = [(event["claim_sequence"], event["attempt_sequence"]) for event in preparing]
        assert [claim for claim, _ in orders] == [1, 3, 5, 7]
        assert orders == sorted(set(orders)) and len(orders) == 4
        order_by_attempt = dict(zip((event["transfer_attempt_id"] for event in preparing), orders, strict=True))
        assert all(
            (call.kwargs["claim_sequence"], call.kwargs["attempt_sequence"])
            == order_by_attempt[call.kwargs["transfer_attempt_id"]]
            for call in progress.call_args_list
        )
        assert all(
            not call.kwargs.get("error") for call in progress.call_args_list if call.kwargs["phase"] == "retrying"
        )
    finally:
        worker_pool.stop_remote_worker_pools(env.services)


@pytest.mark.parametrize("failure", ["capacity", "retryable", "wrapped_timeout"])
def test_post_admission_failure_does_not_allow_replay(pool_environment, monkeypatch, failure):
    from invokeai.app.invocations.remote_worker.errors import RemoteRetryableError
    from invokeai.app.invocations.remote_worker.remote_client import RemoteOutcomeUncertainError

    env = pool_environment
    errors = {
        "capacity": RemoteModelTransferCapacityError("Too many simultaneous model transfer requests"),
        "retryable": RemoteRetryableError("Interrupted response"),
        "wrapped_timeout": RemoteInvokeError("Worker temporarily offline"),
    }
    errors["wrapped_timeout"].__cause__ = TimeoutError("offline")
    monitor = Mock(side_effect=errors[failure])
    monkeypatch.setattr(worker_pool, "_monitor_admitted_remote_job", monitor)
    with pytest.raises(RemoteOutcomeUncertainError, match="accepted but its outcome could not be settled"):
        env.run()
    env.dispatch.assert_called_once()
    monitor.assert_called_once()


def test_remote_only_worker_reconnects_without_another_submission(
    alternate_worker_environment, pool_environment, monkeypatch
):
    from dataclasses import replace

    env = alternate_worker_environment
    settings = replace(env.settings, workers=(env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    statuses = []

    def probe():
        statuses.append(env.item.status)
        if len(statuses) <= 32:
            raise RemoteInvokeError("Worker temporarily offline")
        return None

    pool_environment.client.get_current_item.side_effect = probe
    wait = Mock(return_value=False)
    monkeypatch.setattr(env.instance._stop_event, "wait", wait)

    def run_job(_services, item, _settings, _worker):
        assert item.status == "in_progress"
        item.status = "completed"
        return "completed"

    run = Mock(side_effect=run_job)
    monkeypatch.setattr(worker_pool, "_run_remote_job", run)
    env.instance._run_lane(env.first)

    assert statuses == ["waiting"] * 33
    assert env.item.status == "completed"
    run.assert_called_once()
    assert wait.call_args_list == [call(2.0)] * 32
    assert not env.instance._active_item_ids


@pytest.mark.parametrize(
    ("failure", "terminal_reason"),
    [
        ("disconnect_before_transfer", None),
        ("receiver_restart", None),
        ("receiver_restart_missing_model", None),
        ("polling_timeouts", None),
        ("receiver_download_interrupted", None),
        ("receiver_hash_failure", "Hash/size verification failed"),
        ("installer_error", "installation failed"),
        ("local_file_error", "Cannot read source file"),
        ("receiver_forbidden", "Worker rejected the request"),
        ("verification_error", "finished installing"),
        ("revoked_host", "Model Transfer Host is not authorized"),
        ("revoked_host_already_installed", None),
    ],
)
def test_remote_only_pre_admission_failure_has_recovery_or_terminal_outcome(
    alternate_worker_environment,
    pool_environment,
    remote_transfer_enabled,
    remote_sender_transfer_registry,
    remote_receiver_job_registry,
    monkeypatch,
    tmp_path,
    failure,
    terminal_reason,
):
    import urllib.error
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker import model_transfer

    env = alternate_worker_environment
    instance = env.instance
    item = env.item
    item.queue_id = "default"
    settings = replace(
        env.settings,
        workers=(env.first,),
        auto_transfer_missing_models=True,
        model_transfer_host="old.example.test" if failure.startswith("revoked_host") else "",
    )
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    start_scheduler = Mock(return_value=True)
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", start_scheduler)
    clock = [100.0]

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    monkeypatch.setattr(remote_nodes, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=advance))
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"weights")
    model = SimpleNamespace(path=source, hash="hash", name="model")
    context = SimpleNamespace(
        _data=SimpleNamespace(queue_item=item),
        _services=env.services,
        logger=env.services.logger,
    )
    monkeypatch.setattr(model_transfer, "resolve_local_model_file", lambda *_: model)
    monkeypatch.setattr(remote_nodes, "_emit_model_transfer_progress", Mock())
    model_available = failure == "revoked_host_already_installed"
    monkeypatch.setattr(
        remote_nodes,
        "_find_compatible_remote_model",
        lambda *_: {"key": "installed"} if model_available else None,
    )

    class Server:
        url = "http://primary/token/model.safetensors"

        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def manifest(self, **_kwargs):
            return {"kind": "file"}

    monkeypatch.setattr(model_transfer, "TemporaryModelServer", Server)
    client = pool_environment.client
    client.config.base_url = env.first.url
    client.get_current_item.return_value = None
    client.install_model_transfer.return_value = {"id": 14, "status": "downloading"}

    attempts = []
    if failure in {"receiver_download_interrupted", "receiver_hash_failure"}:
        import hashlib
        import threading

        from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver

        payload = source.read_bytes()
        file = receiver.DirectoryFile(source.name, len(payload), hashlib.sha256(payload).hexdigest())
        installer = Mock()
        installer.wait_for_job.return_value = SimpleNamespace(
            status="completed", config_out=SimpleNamespace(hash=model.hash, key="installed")
        )
        receiver_services = SimpleNamespace(
            configuration=SimpleNamespace(models_path=tmp_path),
            model_manager=SimpleNamespace(install=installer),
            logger=Mock(),
        )
        session = Mock()

        def download(*_args, **_kwargs):
            if failure == "receiver_download_interrupted" and len(attempts) == 1:
                raise TimeoutError("Temporary source interruption")
            data = b"x" * len(payload) if failure == "receiver_hash_failure" else payload
            return _http_response(data, len(data))

        session.open.side_effect = download
        monkeypatch.setattr(receiver, "_directory_download_session", lambda *_: session)
        monkeypatch.setattr(receiver, "_transfer_destination", lambda *_: SimpleNamespace(base_url=Server.url))
        monkeypatch.setattr(receiver.time, "sleep", lambda *_: None)

        def submit(_manifest):
            job_id = 14 if len(attempts) == 1 else 16
            receiver._JOBS[job_id] = {"id": job_id, "status": "waiting"}
            receiver._CANCEL_EVENTS[job_id] = threading.Event()
            receiver._ACTIVE_HASHES[model.hash] = job_id
            if job_id == 14:
                receiver._JOBS[15] = {"_source_id": job_id}
            return receiver.get_directory_install_job(job_id)

        client.install_model_transfer.side_effect = submit

    def poll(_job_id):
        nonlocal model_available
        if failure in {"receiver_download_interrupted", "receiver_hash_failure"}:
            receiver._run_install(
                _job_id, (Server.url, model.name, model.hash, [file], file.size), receiver_services, kind="file"
            )
            job = receiver.get_directory_install_job(_job_id)
            if _job_id == 14:
                assert job["status"] == "error"
                assert job["retryable"] is (failure == "receiver_download_interrupted")
                follower = receiver.get_directory_install_job(15)
                assert follower["status"] == job["status"]
                assert follower["retryable"] is job["retryable"]
                assert session.open.call_count == 3
                installer.heuristic_import.assert_not_called()
            else:
                assert job["status"] == "completed"
                assert session.open.call_count == 4
                installer.heuristic_import.assert_called_once()
                model_available = True
            assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
            return job
        if failure == "receiver_restart_missing_model" and len(attempts) == 2:
            model_available = True
            return {"status": "completed"}
        if failure.startswith("receiver_restart"):
            raise RemoteInvokeError("Remote transfer returned HTTP 404") from urllib.error.HTTPError(
                env.first.url, 404, "Not Found", {}, None
            )
        if failure == "polling_timeouts":
            raise RemoteInvokeError("Remote transfer polling timed out") from TimeoutError("offline")
        if failure == "installer_error":
            return {"status": "error", "error": "installation failed"}
        return {"status": "completed"}

    client.get_model_transfer_job.side_effect = poll

    def run_job(_services, candidate, job_settings, worker):
        attempts.append(worker)
        if failure == "disconnect_before_transfer" and len(attempts) == 1:
            raise RemoteInvokeError("Worker disconnected before admission") from TimeoutError("offline")
        if failure == "local_file_error":
            raise RemoteInvokeError("Cannot read source file") from PermissionError("File access denied")
        if failure == "receiver_forbidden":
            raise RemoteInvokeError("Worker rejected the request") from urllib.error.HTTPError(
                env.first.url, 403, "Forbidden", {}, None
            )
        remote_nodes._transfer_missing_model_to_remote(
            context=context,
            invocation=object(),
            remote_client=client,
            remote_index=worker.slot,
            identifier={"key": "key"},
            transfer_host=job_settings.model_transfer_host,
            timeout_seconds=60,
        )
        candidate.status = "completed"
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    try:
        instance._run_lane(env.first)
        assert attempts == [env.first]
        assert not instance._active_item_ids
        if failure == "revoked_host_already_installed":
            assert item.status == "completed"
            client.install_model_transfer.assert_not_called()
            assert not worker_pool._SCHEDULERS
        elif terminal_reason is not None:
            assert item.status == "failed", "Permanent failure left the job waiting"
            assert terminal_reason in env.queue.transition_queue_item_if_status.call_args.kwargs["error_message"]
            assert not worker_pool._SCHEDULERS
        else:
            assert item.status == "waiting"
            scheduler = worker_pool._SCHEDULERS.get(id(env.queue))
            assert scheduler is not None, "Waiting job has no scheduled recovery"
            key = (item.item_id, worker_pool._worker_key(env.first.url))
            assert key in scheduler.admission_retries
            due = scheduler.admission_retries[key]
            assert due is not None and due > clock[0]
            # The next lane must wait if the worker is still temporarily
            # offline, then recheck model availability without a new submission.
            model_available = failure not in {"receiver_restart_missing_model", "receiver_download_interrupted"}
            retry_probes = []

            def probe():
                retry_probes.append(item.status)
                if len(retry_probes) == 1:
                    raise RemoteInvokeError("Worker temporarily offline") from TimeoutError("offline")
                return None

            client.get_current_item.side_effect = probe
            wait = Mock(return_value=False)
            monkeypatch.setattr(instance._stop_event, "wait", wait)
            clock[0] = due
            monkeypatch.setattr(instance, "ensure_workers", lambda workers: instance._run_lane(workers[0]))
            worker_pool._run_pool_scheduler(env.services, scheduler)
            assert item.status == "completed"
            assert attempts == [env.first, env.first]
            assert retry_probes == ["waiting", "waiting"]
            wait.assert_called_once_with(2.0)
            expected_installs = {
                "disconnect_before_transfer": 0,
                "receiver_restart_missing_model": 2,
                "receiver_download_interrupted": 2,
            }.get(failure, 1)
            assert client.install_model_transfer.call_count == expected_installs
        assert not instance._active_item_ids
    finally:
        worker_pool.stop_remote_worker_pools(env.services)


def _http_response(data: bytes, declared_length: int):
    """Exercise HTTPResponse's real short-body handling without network access."""
    import http.client
    import io

    socket = Mock()
    socket.makefile.return_value = io.BytesIO(
        f"HTTP/1.1 200 OK\r\nContent-Length: {declared_length}\r\n\r\n".encode() + data
    )
    response = http.client.HTTPResponse(socket)
    response.begin()
    return response


@pytest.mark.parametrize("phase", ["model_list", "image", "video"])
def test_remote_only_recovers_interrupted_preparation_without_submission(
    alternate_worker_environment, pool_environment, monkeypatch, tmp_path, phase
):
    import json
    import threading
    from dataclasses import replace

    from PIL import Image

    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig, _read_response

    env = alternate_worker_environment
    item = env.item
    item.queue_id = "default"
    settings = replace(env.settings, workers=(env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(worker_pool, "_configured_remote_capacity", lambda *_: 1)
    monkeypatch.setattr(worker_pool, "_ADMISSION_RETRY_SECONDS", 0.01)
    client = RemoteInvokeClient(RemoteConfig(base_url=env.first.url))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: client)
    monkeypatch.setattr(worker_pool, "_dispatch_remote", pool_environment.real_dispatch)
    video = tmp_path / "source.mp4"
    video.write_bytes(b"test video bytes")
    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _: Image.new("RGB", (2, 2))),
        videos=SimpleNamespace(get_path=lambda _: video),
        logger=Mock(),
    )
    monkeypatch.setattr(worker_pool, "_build_context", lambda *_: context)

    extension = "png" if phase == "image" else "mp4"

    def build_graph(*_args):
        node = {} if phase == "model_list" else {f"{phase}_name": f"source.{extension}"}
        return {"nodes": {"input": node}, "edges": []}, {}

    monkeypatch.setattr(worker_pool, "_build_remote_graph", build_graph)
    attempts = []
    admitted = []
    done = threading.Event()

    def request(_method, path, **kwargs):
        if path.endswith("/current"):
            return b"null"
        if path.endswith("/enqueue_batch"):
            admitted.append(json.loads(kwargs["body"]))
            return b'{"item_ids":[42]}'
        if path == "/api/v2/models/":
            if phase != "model_list":
                return b"[]"
            attempts.append(path)
            if len(attempts) == 1:
                with _http_response(b"[", 2) as response:
                    return _read_response(response, 1024)
            return b"[]"
        assert f"/api/v1/{phase}s/upload?" in path
        attempts.append(path)
        if len(attempts) == 1:
            # Match the real client's network-error wrapper; the production
            # media helper wraps it again before the lane handles the failure.
            raise RemoteInvokeError("Remote InvokeAI HTTP request timed out") from TimeoutError("offline")
        return json.dumps({f"{phase}_name": f"remote.{extension}"}).encode()

    monkeypatch.setattr(client, "_request_raw", request)

    def complete(_services, candidate, *_args):
        candidate.status = "completed"
        done.set()
        return "completed"

    monkeypatch.setattr(worker_pool, "_monitor_admitted_remote_job", complete)
    try:
        assert worker_pool.schedule_remote_worker_pools([item.item_id], env.services)
        assert done.wait(5), "Interrupted preparation did not resume through the real scheduler thread"
        assert item.status == "completed"
        assert len(attempts) == 2
        assert len(admitted) == 1
        if phase != "model_list":
            name = admitted[0]["batch"]["graph"]["nodes"]["input"][f"{phase}_name"]
            assert name.startswith("remote.")
        transitions = [args.args[1] for args in env.queue.transition_queue_item_if_status.call_args_list]
        assert transitions == ["in_progress", "waiting", "in_progress"]
    finally:
        worker_pool.stop_remote_worker_pools(env.services)


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("alternate", [False, True])
def test_permanent_availability_rejection_settles_or_wakes_alternate(
    alternate_worker_environment, monkeypatch, status, alternate
):
    import io
    import urllib.error
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig, RemoteCredentials

    env = alternate_worker_environment
    item = env.item
    item.queue_id = "default"
    settings = replace(env.settings, workers=(env.first, env.second) if alternate else (env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): env.instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    clock = [100.0]
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    client = RemoteInvokeClient(RemoteConfig(base_url=env.first.url))
    client._auth_checked = True
    client._multiuser = status == 401
    client._token = "expired" if status == 401 else ""
    monkeypatch.setattr(client, "_load_credentials", lambda: RemoteCredentials("test@example.test", "test-password"))
    calls = []

    def reject(_method, path, **_kwargs):
        calls.append(path)
        raise urllib.error.HTTPError(
            env.first.url, status, "Rejected", {}, io.BytesIO(b'{"detail":"synthetic-secret"}')
        )

    monkeypatch.setattr(client, "_request_raw", reject)
    other = Mock()
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda url, *_: client if url == env.first.url else other)

    def run(_services, candidate, _settings, worker):
        assert worker == env.second
        candidate.status = "completed"
        return "completed"

    execute = Mock(side_effect=run)
    monkeypatch.setattr(worker_pool, "_run_remote_job", execute)
    try:
        env.instance._run_lane(env.first)
        execute.assert_not_called()
        expected = ["/api/v1/queue/default/current"]
        if status == 401:
            # A cached JWT rejection is not terminal until the attempted
            # re-login also fails.
            expected.append("/api/v1/auth/login")
        assert calls == expected
        assert "synthetic-secret" not in str(env.queue.transition_queue_item_if_status.call_args_list)
        assert "synthetic-secret" not in str(env.services.logger.warning.call_args_list)
        if not alternate:
            assert item.status == "failed"
            assert f"HTTP {status}" in env.queue.transition_queue_item_if_status.call_args.kwargs["error_message"]
            assert not worker_pool._SCHEDULERS
        else:
            assert item.status == "waiting"
            scheduler = worker_pool._SCHEDULERS[id(env.queue)]
            key = (item.item_id, worker_pool._worker_key(env.second.url))
            assert set(scheduler.pending) == {key}
            clock[0] = scheduler.pending[key]
            monkeypatch.setattr(env.instance, "ensure_workers", lambda workers: env.instance._run_lane(workers[0]))
            worker_pool._run_pool_scheduler(env.services, scheduler)
            assert item.status == "completed"
            execute.assert_called_once()
        assert not env.instance._active_item_ids
        assert not env.instance._permanent_failures
    finally:
        worker_pool.stop_remote_worker_pools(env.services)


def test_remote_retry_classifier_preserves_only_transport_failures():
    import http.client
    import ssl
    from urllib.error import HTTPError, URLError

    from invokeai.app.invocations.remote_worker.errors import (
        RemoteLocalPreparationError,
        RemoteRetryableError,
        is_transient_remote_error,
    )
    from invokeai.app.invocations.remote_worker.remote_client import RemoteOutcomeUncertainError

    def wrap(error, kind=RemoteInvokeError):
        result = kind("wrapped failure")
        result.__cause__ = error
        return result

    for error in (
        TimeoutError(),
        ConnectionResetError(),
        URLError(ConnectionRefusedError()),
        HTTPError("http://worker.test", 503, "Unavailable", {}, None),
        http.client.IncompleteRead(b"partial", 20),
        RemoteRetryableError("Interrupted response"),
    ):
        assert is_transient_remote_error(wrap(wrap(error)))
    for error in (
        PermissionError(),
        URLError(ssl.SSLCertVerificationError("certificate rejected")),
        HTTPError("http://worker.test", 403, "Forbidden", {}, None),
        wrap(TimeoutError(), RemoteModelUnavailableError),
        wrap(TimeoutError(), RemoteLocalPreparationError),
        wrap(TimeoutError(), RemoteOutcomeUncertainError),
    ):
        assert not is_transient_remote_error(wrap(wrap(error)))
    cycle = RemoteInvokeError("Cyclic cause")
    cycle.__cause__ = cycle
    assert not is_transient_remote_error(cycle)


def test_response_size_violation_remains_permanent():
    from invokeai.app.invocations.remote_worker.errors import is_transient_remote_error
    from invokeai.app.invocations.remote_worker.remote_client import _read_response

    with _http_response(b"[]", 100) as response:
        with pytest.raises(RemoteInvokeError, match="size limit") as caught:
            _read_response(response, 20)
    assert not is_transient_remote_error(caught.value)


@pytest.mark.parametrize(
    "outcome", ["failed", "alternate", "canceled", "owner_revoked", "dns_recovery", "disabled", "url_revoked"]
)
def test_peer_policy_rejection_settles_or_recovers(alternate_worker_environment, monkeypatch, outcome):
    import io
    import socket
    from dataclasses import replace

    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig
    from invokeai.app.services.config import config_default

    env = alternate_worker_environment
    item = env.item
    item.queue_id = "default"
    settings = replace(env.settings, workers=(env.first, env.second) if outcome == "alternate" else (env.first,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: settings)
    monkeypatch.setattr(worker_pool, "_POOLS", {(id(env.queue), "default", "user-1"): env.instance})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    clock = [100.0]
    monkeypatch.setattr(worker_pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    wait = Mock()

    def wait_for_retry(seconds):
        assert outcome == "dns_recovery" and wait.call_count <= 32, "Unexpected availability retry"
        assert seconds == 2.0
        return False

    wait.side_effect = wait_for_retry
    monkeypatch.setattr(env.instance._stop_event, "wait", wait)

    approved_address = "192.168.10.20"
    config = SimpleNamespace(
        remote_workers_enabled=outcome != "disabled",
        remote_worker_allowed_urls=[env.first.url, env.second.url],
        remote_worker_hostname_addresses={
            "worker.test": [approved_address],
            "alternate-worker.test": ["192.168.10.21"],
        },
        remote_worker_security_mode="restricted",
        remote_worker_max_concurrent_lanes=1,
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    client = RemoteInvokeClient(RemoteConfig(base_url=env.first.url))
    client._auth_checked = True
    other = Mock()
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda url, *_: client if url == env.first.url else other)

    # Run the actual approved HTTP transport and client error wrapping. Only DNS
    # answers and the socket are substituted, so no real host is contacted.
    probes = []

    def resolve(host, port, **_kwargs):
        assert host == "worker.test"
        probes.append(item.status)
        if outcome == "dns_recovery" and len(probes) <= 32:
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary DNS failure")
        if outcome == "url_revoked":
            # The transport has authorized the URL, but policy changes before
            # the lane can claim a root for that destination.
            config.remote_worker_allowed_urls = [env.second.url]
            monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: replace(settings, workers=()))
        address = approved_address if outcome == "dns_recovery" else "192.168.10.99"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    sock = Mock()
    sock.getpeername.return_value = (approved_address, 80)
    sock.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nnull")
    connect = Mock(return_value=sock)
    monkeypatch.setattr(socket, "socket", connect)

    owner = SimpleNamespace(is_active=True)
    if outcome == "owner_revoked":
        env.services.configuration.multiuser = True
        env.services.users = SimpleNamespace(get=Mock(return_value=owner))
        env.queue.cancel_queue_item.side_effect = lambda _: setattr(item, "status", "canceled")
    transition = env.queue.transition_queue_item_if_status.side_effect

    def guarded_transition(item_id, status, expected, **kwargs):
        if outcome == "canceled" and status == "failed":
            # Native cancellation wins before the conditional failure write.
            item.status = "canceled"
        result = transition(item_id, status, expected, **kwargs)
        if outcome == "owner_revoked" and status == "in_progress":
            owner.is_active = False
        return result

    env.queue.transition_queue_item_if_status.side_effect = guarded_transition

    def run(_services, candidate, _settings, worker):
        assert worker == (env.second if outcome == "alternate" else env.first)
        candidate.status = "completed"
        return "completed"

    execute = Mock(side_effect=run)
    monkeypatch.setattr(worker_pool, "_run_remote_job", execute)
    try:
        if outcome in {"disabled", "url_revoked"}:
            # Policy can change after eligibility was read. The registered
            # lane must retire before the persisted-root rescan.
            env.instance._run_registered_lane(env.first, (worker_pool._worker_key(env.first.url), 1))
            assert item.status == "waiting"
            scheduler = worker_pool._SCHEDULERS[id(env.queue)]
            assert scheduler.rescan
            env.queue.transition_queue_item_if_status.assert_not_called()
            execute.assert_not_called()
            assert probes == (["waiting"] if outcome == "url_revoked" else [])
            connect.assert_not_called()

            # Process the retained rescan with the updated policy. The persisted
            # root's configuration error, not an authentication failure, wins.
            item.session.graph = SimpleNamespace(nodes={})
            monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _: replace(settings, workers=()))
            monkeypatch.setattr(worker_pool, "_settings_from_helper", lambda _: settings)
            env.queue.get_recoverable_remote_worker_item_ids = Mock(return_value=[item.item_id])
            clock[0] = scheduler.rescan_not_before
            worker_pool._run_pool_scheduler(env.services, scheduler)
            assert item.status == "failed"
            error = env.queue.transition_queue_item_if_status.call_args.kwargs
            assert error["error_type"] == "RemoteWorkerConfigurationError"
            reason = "disabled" if outcome == "disabled" else "no longer authorized"
            assert reason in error["error_message"]
            assert not worker_pool._SCHEDULERS
        else:
            env.instance._run_lane(env.first)
            if outcome == "dns_recovery":
                assert probes == ["waiting"] * 33
                assert wait.call_args_list == [call(2.0)] * 32
                connect.assert_called_once()
                sock.connect.assert_called_once_with((approved_address, 80))
                execute.assert_called_once()
                assert item.status == "completed"
            else:
                assert probes == ["waiting"]
                connect.assert_not_called()
                execute.assert_not_called()
                if outcome == "alternate":
                    assert item.status == "waiting"
                    scheduler = worker_pool._SCHEDULERS[id(env.queue)]
                    key = (item.item_id, worker_pool._worker_key(env.second.url))
                    assert set(scheduler.pending) == {key}
                    clock[0] = scheduler.pending[key]
                    monkeypatch.setattr(
                        env.instance, "ensure_workers", lambda workers: env.instance._run_lane(workers[0])
                    )
                    worker_pool._run_pool_scheduler(env.services, scheduler)
                    execute.assert_called_once()
                    assert item.status == "completed"
                elif outcome == "failed":
                    assert item.status == "failed"
                    error = env.queue.transition_queue_item_if_status.call_args.kwargs
                    assert error["error_type"] == "RemoteWorkerPolicyError"
                    assert "administrator's destination policy" in error["error_message"]
                else:
                    assert item.status == "canceled"
                    if outcome == "owner_revoked":
                        env.queue.cancel_queue_item.assert_called_once_with(item.item_id)
            assert not worker_pool._SCHEDULERS
        assert not env.instance._active_item_ids
        assert not env.instance._permanent_failures
    finally:
        worker_pool.stop_remote_worker_pools(env.services)
