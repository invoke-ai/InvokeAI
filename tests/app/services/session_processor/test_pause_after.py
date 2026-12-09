"""Pause after a batch: the processor pauses once, when the marked batch has nothing pending, running or waiting, and a
bulk cancel of its pending items clears the marker instead. Two workers run on faked GPUs against a real queue."""

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import torch

from invokeai.app.services.events.events_common import QueueProcessorStatusChangedEvent
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_processor import session_processor_default as processor_module
from invokeai.app.services.session_processor.session_processor_common import PauseAfterBatchFinishedError
from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor
from invokeai.app.services.session_processor.workflow_call_runtime import WorkflowCallQueueLifecycle
from invokeai.app.services.session_queue.session_queue_common import Batch
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph
from invokeai.backend.util.device_pool import GENERATION_DEVICE_POOL
from invokeai.backend.util.devices import TorchDevice
from tests.test_nodes import PromptTestInvocation

_TIMEOUT = 30


class _Run:
    def __init__(self, processor: DefaultSessionProcessor, queue: SessionQueue, log: list[Any]) -> None:
        self.processor, self.queue, self.log = processor, queue, log
        # Each batch's items run until their batch's gate opens.
        self.gates: dict[str, threading.Event] = {}

    def enqueue(self, batch_id: str, runs: int) -> None:
        graph = Graph()
        graph.add_node(PromptTestInvocation(id="prompt", prompt="test"))
        self.gates[batch_id] = threading.Event()
        self.queue._enqueue_batch("default", Batch(graph=graph, runs=runs, batch_id=batch_id), False, "system")

    def claims(self) -> list[str]:
        return [entry[1] for entry in self.log if isinstance(entry, tuple)]

    def status_events(self) -> list[QueueProcessorStatusChangedEvent]:
        return [entry for entry in self.log if isinstance(entry, QueueProcessorStatusChangedEvent)]

    def statuses(self, batch_id: str) -> list[str]:
        items = self.queue.list_all_queue_items("default")
        return sorted(item.status for item in items if item.batch_id == batch_id)


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


@pytest.fixture
def run(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, mock_sqlite_database: Database
) -> Iterator[Callable[[], _Run]]:
    GENERATION_DEVICE_POOL.reset()
    monkeypatch.setattr(processor_module, "register_events", lambda *_args: None)
    monkeypatch.setattr(processor_module, "disable_conv_benchmark_empty_cache", lambda: None)
    monkeypatch.setattr(
        TorchDevice, "get_generation_devices", lambda _setting: [torch.device(f"cuda:{i}") for i in (0, 1)]
    )
    monkeypatch.setattr(TorchDevice, "flush_deferred_empty_cache", classmethod(lambda cls: None))
    monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: None))
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)

    log: list[Any] = []
    monkeypatch.setattr(mock_invoker.services.events, "dispatch", log.append)
    queue = SessionQueue(mock_sqlite_database)
    queue.start(mock_invoker)
    dequeue = queue.dequeue

    def logged_dequeue(device: str | None = None):
        item = dequeue(device=device)
        if item is not None:
            log.append(("claim", item.batch_id))
        return item

    monkeypatch.setattr(queue, "dequeue", logged_dequeue)
    processor = DefaultSessionProcessor(polling_interval=1)
    mock_invoker.services.session_queue = queue
    mock_invoker.services.session_processor = processor
    state = _Run(processor, queue, log)

    def run_item(_lifecycle: WorkflowCallQueueLifecycle, item: Any) -> None:
        assert state.gates[item.batch_id].wait(_TIMEOUT)
        queue.complete_queue_item(item.item_id)

    monkeypatch.setattr(WorkflowCallQueueLifecycle, "run_queue_item", run_item)

    def start() -> _Run:
        processor.start(mock_invoker)
        return state

    try:
        yield start
    finally:
        for gate in state.gates.values():
            gate.set()
        if hasattr(processor, "_stop_event"):
            processor.stop()
        GENERATION_DEVICE_POOL.reset()


def test_pause_after_pauses_once_when_the_marked_batch_drains_with_two_workers(run: Callable[[], _Run]) -> None:
    r = run()
    r.enqueue("marked", runs=2)
    r.enqueue("later", runs=3)
    r.processor._poll_now()
    _until(lambda: r.claims() == ["marked", "marked"])

    status = r.processor.set_pause_after("default", "marked")
    assert status.pause_after_batch_id == "marked"
    r.gates["marked"].set()
    _until(lambda: not r.processor.get_status().is_started)

    paused = [i for i, event in enumerate(r.log) if getattr(event, "is_started", True) is False]
    assert len(paused) == 1
    assert "claim" not in [entry[0] for entry in r.log[paused[0] :] if isinstance(entry, tuple)]
    assert r.status_events()[-1].pause_after is False and r.processor.get_status().pause_after_batch_id is None
    assert r.statuses("later").count("pending") >= 2
    with pytest.raises(PauseAfterBatchFinishedError):
        r.processor.set_pause_after("default", "marked")


def test_a_bulk_cancel_of_the_marked_batchs_queue_clears_the_marker_and_a_single_cancel_does_not(
    run: Callable[[], _Run],
) -> None:
    r = run()
    r.enqueue("marked", runs=4)
    r.processor._poll_now()
    _until(lambda: r.claims() == ["marked", "marked"])
    r.processor.set_pause_after("default", "marked")
    pending = [i.item_id for i in r.queue.list_all_queue_items("default") if i.status == "pending"]

    r.queue.cancel_queue_item(pending[0])
    assert r.processor.get_status().pause_after_batch_id == "marked"

    with r.processor.bulk_removal("default"):
        r.queue.cancel_by_batch_ids("default", ["marked"], include_in_progress=False)
    assert r.processor.get_status().pause_after_batch_id is None
    r.gates["marked"].set()
    _until(lambda: r.statuses("marked") == ["canceled", "canceled", "completed", "completed"])

    assert r.processor.get_status().is_started
    assert [(e.is_started, e.pause_after) for e in r.status_events()] == [(True, True), (True, False)]


def test_pause_and_resume_announce_only_changes_to_the_queue(run: Callable[[], _Run]) -> None:
    r = run()

    r.processor.pause()
    r.processor.pause()
    r.processor.resume()
    r.processor.resume()

    assert [(e.queue_id, e.is_started) for e in r.status_events()] == [("default", False), ("default", True)]


def test_an_unrelated_bulk_cancel_while_the_marked_batchs_last_item_finishes_keeps_the_marker(
    run: Callable[[], _Run],
) -> None:
    r = run()
    r.enqueue("marked", runs=1)
    r.enqueue("other", runs=3)
    r.processor._poll_now()
    _until(lambda: sorted(r.claims()) == ["marked", "other"])
    r.enqueue("later", runs=3)
    r.processor.set_pause_after("default", "marked")

    with r.processor.bulk_removal("default"):
        r.gates["marked"].set()
        _until(lambda: r.statuses("marked") == ["completed"])
        r.queue.cancel_by_batch_ids("default", ["other"], include_in_progress=False)

    _until(lambda: not r.processor.get_status().is_started)
    assert r.processor.get_status().pause_after_batch_id is None
    assert "later" not in r.claims()
    assert [(e.is_started, e.pause_after) for e in r.status_events()] == [(True, True), (False, False)]


def test_a_worker_check_inside_a_removal_of_the_marked_batchs_queue_waits_and_does_not_pause(
    run: Callable[[], _Run],
) -> None:
    r = run()
    r.enqueue("busy", runs=2)
    r.enqueue("marked", runs=2)
    r.processor._poll_now()
    _until(lambda: r.claims() == ["busy", "busy"])
    r.processor.set_pause_after("default", "marked")

    def check() -> None:
        r.processor._pause_if_marked_batch_done(r.processor._stop_event, r.processor._resume_event)

    worker = threading.Thread(target=check)
    with r.processor.bulk_removal("default"):
        r.queue.cancel_by_batch_ids("default", ["marked"], include_in_progress=False)
        worker.start()
        worker.join(0.2)
        assert worker.is_alive()
    worker.join(_TIMEOUT)

    assert r.processor.get_status().is_started
    assert r.processor.get_status().pause_after_batch_id is None
    assert [(e.is_started, e.pause_after) for e in r.status_events()] == [(True, True), (True, False)]


def test_resume_still_resumes_when_the_marked_batch_cannot_be_read(
    run: Callable[[], _Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run()
    r.enqueue("marked", runs=2)
    r.processor.pause()
    r.processor.set_pause_after("default", "marked")

    def unreadable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(r.queue, "get_batch_status", unreadable)
    status = r.processor.resume()

    assert status.is_started and status.pause_after_batch_id == "marked"
