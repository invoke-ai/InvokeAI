"""Remote Worker pool cleanup for successful, failed and canceled worker jobs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import remote_nodes, worker_pool
from invokeai.app.invocations.remote_worker.remote_client import RemoteInvokeClient, RemoteInvokeError


def test_delete_queue_item_uses_authenticated_transport_and_empty_response():
    client = object.__new__(RemoteInvokeClient)
    client._request = Mock(return_value=b"")
    client.delete_queue_item(42, "worker queue")
    client._request.assert_called_once_with("DELETE", "/api/v1/queue/worker%20queue/i/42")


@pytest.fixture
def pool_environment(monkeypatch):
    client = Mock()
    client.get_item.return_value = {"status": "completed"}
    client.delete_queue_item = Mock()

    queue_item = SimpleNamespace(
        item_id=321,
        session=SimpleNamespace(prepared_source_mapping={}, results={}),
    )
    invocation = SimpleNamespace(id="dispatch")
    persistence_order: list[str] = []
    services = SimpleNamespace(
        session_queue=SimpleNamespace(
            complete_queue_item=Mock(side_effect=lambda *_args, **_kwargs: persistence_order.append("complete")),
            fail_queue_item=Mock(),
            save_queue_item_session=Mock(side_effect=lambda *_args, **_kwargs: persistence_order.append("persist")),
        ),
        logger=SimpleNamespace(info=Mock(), warning=Mock(), error=Mock(), debug=Mock()),
    )
    settings = worker_pool.PoolSettings(
        mode="Distributed",
        workers=(),
        result_destination="gallery",
        local_gallery_board_id="",
        keep_remote_copies=False,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.25,
        timeout_seconds=60,
    )
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 2", slot=2)
    local_status = ["in_progress"]

    monkeypatch.setattr(worker_pool, "_helper_for_queue_item", lambda _item: invocation)
    monkeypatch.setattr(
        worker_pool,
        "_dispatch_remote",
        lambda *_args, **_kwargs: (client, 42, "my-board", ["input.png"], ["input.mp4"]),
    )
    monkeypatch.setattr(worker_pool, "_emit_started", lambda *_args, **_kwargs: queue_item)
    monkeypatch.setattr(worker_pool, "_emit_progress", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(worker_pool, "_emit_result", lambda *_args, **_kwargs: None)
    importer = Mock(return_value=([], []))
    monkeypatch.setattr(worker_pool, "_import_completed", importer)
    monkeypatch.setattr(worker_pool, "_status", lambda *_args, **_kwargs: local_status[0])

    def run():
        return worker_pool._run_remote_job(
            services,
            queue_item,
            settings,
            worker,
        )

    return SimpleNamespace(
        run=run,
        client=client,
        importer=importer,
        local_status=local_status,
        persistence_order=persistence_order,
        queue_item=queue_item,
        services=services,
        settings=settings,
        worker=worker,
    )


def test_worker_lane_retries_unavailable_worker_while_eligible_work_remains(monkeypatch):
    eligibility = iter([True, False, False, False, False])
    services = SimpleNamespace(logger=SimpleNamespace(warning=Mock()))
    pool = worker_pool._RemoteWorkerPool(services, "default", "user-1")
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)
    client = Mock()
    client.get_current_item.side_effect = RuntimeError("offline")
    lock = Mock()
    lock.acquire.return_value = True
    claim = Mock()

    monkeypatch.setattr(worker_pool, "_park_remote_only_items", lambda *_args, **_kwargs: None)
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


def test_success_imports_then_deletes_exact_remote_queue_item(pool_environment):
    env = pool_environment
    assert env.run() == "completed"
    env.importer.assert_called_once()
    env.client.delete_queue_item.assert_called_once_with(42, "default")
    env.services.session_queue.complete_queue_item.assert_called_once_with(321)
    assert env.services.session_queue.save_queue_item_session.call_count == 2
    assert env.services.session_queue.save_queue_item_session.call_args_list[0].args == (321, env.queue_item.session)
    assert env.services.session_queue.save_queue_item_session.call_args_list[1].args == (321, env.queue_item.session)
    assert env.persistence_order == ["persist", "complete", "persist"]


def test_result_history_persistence_failure_does_not_uncomplete_remote_item(pool_environment):
    env = pool_environment
    env.services.session_queue.save_queue_item_session.side_effect = RuntimeError("history write failed")

    assert env.run() == "completed"

    env.services.session_queue.complete_queue_item.assert_called_once_with(321)
    assert env.services.session_queue.save_queue_item_session.call_count == 2
    assert env.services.logger.warning.call_count == 2
    assert all("history write failed" in call.args[0] for call in env.services.logger.warning.call_args_list)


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


def test_remote_media_source_ids_follow_remote_prepared_source_mapping():
    image_sources, video_sources = worker_pool._remote_media_source_ids(
        {
            "session": {
                "prepared_source_mapping": {
                    "image-exec": "canvas_output",
                    "video-exec": "video_output",
                },
                "results": {
                    "image-exec": {"image": {"image_name": "remote.png"}},
                    "video-exec": {"video": {"video_name": "remote.mp4"}},
                },
            }
        }
    )

    assert image_sources == {"remote.png": "canvas_output"}
    assert video_sources == {"remote.mp4": "video_output"}


def test_completed_remote_job_cleans_transferred_inputs(pool_environment, monkeypatch):
    env = pool_environment
    cleanup = Mock()
    monkeypatch.setattr(worker_pool, "_cleanup_remote_inputs", cleanup)

    assert env.run() == "completed"

    cleanup.assert_called_once_with(
        env.client,
        env.services,
        env.settings,
        ["input.png"],
        ["input.mp4"],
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
    env = pool_environment
    env.settings = worker_pool.PoolSettings(
        mode=env.settings.mode,
        workers=env.settings.workers,
        result_destination=env.settings.result_destination,
        local_gallery_board_id=env.settings.local_gallery_board_id,
        keep_remote_copies=True,
        auto_transfer_missing_models=env.settings.auto_transfer_missing_models,
        model_transfer_host=env.settings.model_transfer_host,
        model_transfer_timeout_seconds=env.settings.model_transfer_timeout_seconds,
        poll_interval_seconds=env.settings.poll_interval_seconds,
        timeout_seconds=env.settings.timeout_seconds,
    )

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


def test_failed_import_keeps_remote_queue_record(pool_environment):
    env = pool_environment
    env.importer.side_effect = RuntimeError("disk full")
    with pytest.raises(RuntimeError, match="disk full"):
        env.run()
    env.client.delete_queue_item.assert_not_called()
    env.services.session_queue.complete_queue_item.assert_not_called()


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


def test_native_queue_cancellation_cancels_remote_job(pool_environment, monkeypatch):
    env = pool_environment
    env.local_status[0] = "canceled"
    cancel = Mock()
    monkeypatch.setattr(worker_pool, "_cancel_remote", cancel)

    assert env.run() == "canceled"
    cancel.assert_called_once_with(env.client, 42, env.services, env.worker)
    env.importer.assert_not_called()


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
    client = Mock()
    lock = Mock()
    lock.acquire.return_value = True

    def claim(*_args, **_kwargs):
        assert state.is_started
        return remaining.pop(0), env.settings

    def run_job(_services, item, *_args, **_kwargs):
        rendered.append(item.item_id)
        # Simulate Pause during an active render; the next claim must wait.
        state.is_started = False
        return "completed"

    pauses = []

    def sleep(_seconds):
        if remaining and not state.is_started:
            pauses.append(len(rendered))
            assert client.get_current_item.call_count == len(rendered)
            state.is_started = True

    monkeypatch.setattr(worker_pool, "_park_remote_only_items", lambda *_args: None)
    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: bool(remaining))
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda _worker: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: client)
    monkeypatch.setattr(worker_pool, "_claim_for_worker", claim)
    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    monkeypatch.setattr(worker_pool.time, "sleep", sleep)

    pool._run_lane(env.worker)

    assert pauses == [0, 1]
    assert rendered == [321, 322]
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
    monkeypatch.setattr(worker_pool, "_park_remote_only_items", lambda *_args: None)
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


def test_remote_only_helper_refuses_native_execution(monkeypatch):
    ensure = Mock()
    monkeypatch.setattr(worker_pool, "ensure_remote_worker_pool", ensure)

    invocation = remote_nodes.AAARemoteWorkerDispatchInvocation(
        id="dispatch",
        dispatch_mode="Remote Only",
        remote_url="http://worker.test",
    )

    with pytest.raises(RemoteInvokeError, match="must be dispatched by the remote worker pool"):
        invocation.invoke(Mock())

    ensure.assert_not_called()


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
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    pool = worker_pool._RemoteWorkerPool(services, "default", "alice")
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)

    client = Mock()
    lock = Mock()
    lock.acquire.return_value = True
    claim = Mock()

    def probe():
        queue._remote_worker_stopping = True

    client.get_current_item.side_effect = probe

    monkeypatch.setattr(worker_pool, "_park_remote_only_items", lambda *_args: None)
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

    monkeypatch.setattr(worker_pool, "_park_remote_only_items", lambda *_args: None)
    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_args: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_args: (0, None))
    monkeypatch.setattr(worker_pool, "_slot_lock", lambda *_args: lock)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_args: env.client)
    monkeypatch.setattr(
        worker_pool,
        "_claim_for_worker",
        Mock(return_value=(env.queue_item, env.settings)),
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
    ("mode", "requeued_status"),
    [("Distributed", "pending"), ("Remote Only", "waiting")],
)
def test_worker_lane_continues_after_job_failure(monkeypatch, pool_environment, mode, requeued_status):
    import threading
    from dataclasses import replace

    env = pool_environment
    settings = replace(env.settings, mode=mode, workers=(env.worker,))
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
        return [item_id for item_id, item in items.items() if item.status in statuses]

    attempted = []

    def run_job(_services, item, *_args):
        attempted.append(item.item_id)
        if item.item_id == 321:
            raise RemoteInvokeError("Simulated job failure")
        item.status = "completed"
        return "completed"

    lock = Mock()
    lock.acquire.return_value = True

    monkeypatch.setattr(worker_pool, "_queue_item_ids", item_ids)
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _item: settings)
    monkeypatch.setattr(worker_pool, "_park_remote_only_items", lambda *_args: None)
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
    assert items[321].status == requeued_status
    assert items[322].status == "completed"
    assert items[323].status == "completed"
    assert not pool._active_item_ids
    assert lane_key not in pool._lanes
    assert lock.release.call_count == 3

    # The failed item is excluded only from the lane that attempted it.
    assert worker_pool._has_eligible_item(
        env.services,
        queue_id="default",
        user_id="user-1",
        worker=env.worker,
    )
