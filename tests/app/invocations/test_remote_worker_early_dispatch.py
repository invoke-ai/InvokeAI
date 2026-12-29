"""Queue-time scheduling for automatic Remote Worker dispatch."""

from types import SimpleNamespace
from unittest.mock import Mock

from invokeai.app.invocations.remote_worker import early_dispatch, worker_pool


def test_schedule_automatic_remote_dispatches_schedules_all_enqueued_items(monkeypatch):
    schedule = Mock()
    services = object()
    helper = SimpleNamespace(get_type=lambda: early_dispatch.AUTOMATIC_REMOTE_WORKER_NODE_TYPE)
    batch = SimpleNamespace(graph=SimpleNamespace(nodes={early_dispatch.AUTOMATIC_REMOTE_WORKER_NODE_ID: helper}))
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

    scheduled = early_dispatch.schedule_automatic_remote_dispatches(
        batch=batch,
        item_ids=[11, 12],
        services=services,
    )

    assert scheduled is True
    schedule.assert_called_once_with([11, 12], services)


def test_schedule_automatic_remote_dispatches_ignores_normal_batches(monkeypatch):
    schedule = Mock()
    services = object()
    batch = SimpleNamespace(graph=SimpleNamespace(nodes={}))
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

    scheduled = early_dispatch.schedule_automatic_remote_dispatches(
        batch=batch,
        item_ids=[11],
        services=services,
    )

    assert scheduled is False
    schedule.assert_not_called()


def _priority_claim_environment(monkeypatch, modes):
    """A small queue with real per-item settings and atomic-claim style semantics."""
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)
    items = {
        index: SimpleNamespace(item_id=index, status="pending", mode=mode) for index, mode in enumerate(modes, start=1)
    }
    queue = SimpleNamespace(
        get_root_queue_item_priorities=Mock(return_value=dict.fromkeys(items, 0)),
        get_queue_item=Mock(side_effect=items.__getitem__),
        transition_queue_item_if_status=Mock(side_effect=lambda item_id, *_args, **_kwargs: items[item_id]),
    )
    services = SimpleNamespace(session_queue=queue)

    def settings_for(item):
        return SimpleNamespace(mode=item.mode, workers=(worker,))

    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", settings_for)
    return services, worker, queue, items


def test_distributed_reserves_first_two_items_for_idle_local_gpus(monkeypatch):
    services, worker, queue, items = _priority_claim_environment(
        monkeypatch, ["Distributed", "Distributed", "Distributed", "Distributed"]
    )
    claimed = worker_pool._claim_for_worker(
        services, queue_id="default", user_id="user", worker=worker, excluded=set(), local_reservation=2
    )
    assert claimed[0] is items[3]
    queue.transition_queue_item_if_status.assert_called_once()
    assert queue.transition_queue_item_if_status.call_args.args[:3] == (3, "in_progress", ("pending",))


def test_retry_rotation_preserves_native_reservation(monkeypatch):
    services, worker, queue, items = _priority_claim_environment(
        monkeypatch, ["Distributed", "Distributed", "Distributed"]
    )
    # Item 1 has already had a remote turn, but remains first in native
    # insertion order. Reserve it for Local rather than reserving item 2.
    turns = {1: 3}
    claimed = worker_pool._claim_for_worker(
        services, queue_id="default", user_id="user", worker=worker, excluded=set(), local_reservation=1, turns=turns
    )
    assert claimed[0] is items[2]
    assert queue.transition_queue_item_if_status.call_args.args[:3] == (2, "in_progress", ("pending",))


def test_distributed_claims_first_job_without_idle_local_gpu(monkeypatch):
    services, worker, queue, items = _priority_claim_environment(monkeypatch, ["Distributed", "Distributed"])
    claimed = worker_pool._claim_for_worker(
        services, queue_id="default", user_id="user", worker=worker, excluded=set(), local_reservation=0
    )
    assert claimed[0] is items[1]


def test_remote_claim_uses_worker_identity_from_submitted_job(monkeypatch):
    services, lane_worker, queue, items = _priority_claim_environment(monkeypatch, ["Distributed"])
    job_worker = worker_pool.WorkerSpec(url=lane_worker.url, name="Renamed worker", slot=2)
    settings = SimpleNamespace(mode="Distributed", workers=(job_worker,))
    monkeypatch.setattr(worker_pool, "_settings_for_queue_item", lambda _item: settings)

    claimed = worker_pool._claim_for_worker(
        services, queue_id="default", user_id="user", worker=lane_worker, excluded=set()
    )

    assert claimed == (items[1], settings, job_worker)
    assert queue.transition_queue_item_if_status.call_args.kwargs["device"] == "remote:Renamed worker"


def test_distributed_waits_if_all_pending_items_are_reserved_for_local(monkeypatch):
    services, worker, queue, _items = _priority_claim_environment(monkeypatch, ["Distributed", "Distributed"])
    assert (
        worker_pool._claim_for_worker(
            services, queue_id="default", user_id="user", worker=worker, excluded=set(), local_reservation=2
        )
        is None
    )
    queue.transition_queue_item_if_status.assert_not_called()


def test_remote_only_ignores_local_gpu_reservation(monkeypatch):
    services, worker, queue, items = _priority_claim_environment(monkeypatch, ["Distributed", "Remote Only"])
    claimed = worker_pool._claim_for_worker(
        services, queue_id="default", user_id="user", worker=worker, excluded=set(), local_reservation=2
    )
    assert claimed[0] is items[2]
    queue.transition_queue_item_if_status.assert_called_once()


def test_local_reservation_expires_and_does_not_block_busy_local_gpus(monkeypatch):
    clock = iter([10.0, 10.5, 11.1])
    monkeypatch.setattr(worker_pool.time, "monotonic", lambda: next(clock))
    services = SimpleNamespace(session_processor=SimpleNamespace(get_available_local_worker_count=lambda: 2))
    count, first = worker_pool._local_worker_reservation(services, None)
    assert (count, first) == (2, 10.0)
    assert worker_pool._local_worker_reservation(services, first) == (2, first)
    assert worker_pool._local_worker_reservation(services, first) == (0, first)
    services.session_processor.get_available_local_worker_count = lambda: 0
    assert worker_pool._local_worker_reservation(services, first) == (0, None)


def test_local_priority_ignores_paused_or_lent_gpu_workers(monkeypatch):
    from threading import Event

    from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor

    processor = object.__new__(DefaultSessionProcessor)
    processor._resume_event = Event()
    processor._stop_event = Event()
    processor._resume_event.set()
    processor._invoker = SimpleNamespace(services=SimpleNamespace(image_moves=None))
    processor._workers = [
        SimpleNamespace(queue_item=None, thread=SimpleNamespace(is_alive=lambda: True), device="cuda:0"),
        SimpleNamespace(queue_item=None, thread=SimpleNamespace(is_alive=lambda: True), device="cuda:1"),
    ]

    import invokeai.app.services.session_processor.session_processor_default as processor_module

    monkeypatch.setattr(processor_module.GENERATION_DEVICE_POOL, "is_lent", lambda dev: dev == "cuda:1")
    assert processor.get_available_local_worker_count() == 1
    processor._workers[0].queue_item = SimpleNamespace(item_id=42)
    assert processor.get_available_local_worker_count() == 0
    processor._workers[0].queue_item = None
    processor._resume_event.clear()
    assert processor.get_available_local_worker_count() == 0


def test_remote_claim_respects_pause_and_resume_in_both_modes(monkeypatch):
    from threading import Event

    from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor

    for mode, status in (("Distributed", "pending"), ("Remote Only", "pending"), ("Remote Only", "waiting")):
        services, worker, queue, items = _priority_claim_environment(monkeypatch, [mode])
        items[1].status = status
        processor = object.__new__(DefaultSessionProcessor)
        processor._resume_event = Event()
        processor._workers = []
        services.session_processor = processor
        processor.pause()

        assert (
            worker_pool._claim_for_worker(services, queue_id="default", user_id="user", worker=worker, excluded=set())
            is None
        )
        queue.transition_queue_item_if_status.assert_not_called()

        processor.resume()
        claimed = worker_pool._claim_for_worker(
            services, queue_id="default", user_id="user", worker=worker, excluded=set()
        )
        assert claimed is not None
        assert claimed[0] is items[1]
        queue.transition_queue_item_if_status.assert_called_once()


def test_remote_claim_rechecks_pause_after_reading_candidate(monkeypatch):
    services, worker, queue, items = _priority_claim_environment(monkeypatch, ["Distributed"])
    state = SimpleNamespace(is_started=True)
    services.session_processor = SimpleNamespace(get_status=lambda: state)

    def read_candidate(item_id):
        state.is_started = False
        return items[item_id]

    queue.get_queue_item.side_effect = read_candidate
    assert (
        worker_pool._claim_for_worker(services, queue_id="default", user_id="user", worker=worker, excluded=set())
        is None
    )
    queue.transition_queue_item_if_status.assert_not_called()
