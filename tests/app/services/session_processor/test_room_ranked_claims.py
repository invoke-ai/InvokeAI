"""An idle worker leaves the next queue item to an idle GPU with clearly more room, once.

Another process (an LLM server, say) can hold most of one GPU's VRAM; a session claimed there only partly fits while a
roomier GPU sits idle. These drive the real worker loop (`_process`) against the real device pool, with the queue,
runner, and room measurement faked.
"""

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from threading import BoundedSemaphore, Event
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.app.services.session_processor import session_processor_default as processor_module
from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor, _SessionWorker
from invokeai.backend.util.device_pool import GENERATION_DEVICE_POOL
from invokeai.backend.util.devices import TorchDevice

GPU0 = torch.device("cuda:0")
GPU1 = torch.device("cuda:1")
GPU2 = torch.device("cuda:2")
GiB = 2**30
# 24 GiB total: the margin is max(2 GiB, 2.4 GiB) = 2.4 GiB.
_TOTAL = 24 * GiB
# Far above any deadline, so a pass that ends early was woken, not timed out.
_POLLING_INTERVAL_S = 60
_DEADLINE_S = 10


class _ObservedPollEvent(Event):
    def __init__(self) -> None:
        super().__init__()
        self.waiting = Event()
        self.entered = 0
        self.wakeups: list[bool] = []
        # When set, the next wake returns only once this event is set too.
        self.hold: Optional[Event] = None

    def wait(self, timeout: float | None = None) -> bool:
        self.entered += 1
        self.waiting.set()
        signaled = super().wait(timeout)
        hold, self.hold = self.hold, None
        if hold is not None:
            assert hold.wait(_DEADLINE_S)
        self.wakeups.append(signaled)
        return signaled


class _Queue:
    def __init__(self, items: int) -> None:
        self._lock = threading.Lock()
        self._items = items
        self.claims: list[Optional[str]] = []
        self.pending_error: Optional[Exception] = None

    def add(self) -> None:
        with self._lock:
            self._items += 1

    def has_pending_queue_items(self) -> bool:
        if self.pending_error is not None:
            raise self.pending_error
        with self._lock:
            return self._items > 0

    def dequeue(self, device=None):
        with self._lock:
            if self._items == 0:
                return None
            self._items -= 1
            self.claims.append(device)
            return SimpleNamespace(item_id=len(self.claims), session_id="s", queue_id="default")

    def get_queue_item(self, item_id: int):
        return SimpleNamespace(item_id=item_id, status="in_progress")


class _Harness:
    def __init__(self, queue: _Queue, polling_interval: float) -> None:
        self.queue = queue
        self.stop_event = Event()
        self.ran = Event()
        self.processor = DefaultSessionProcessor()
        self.processor._invoker = SimpleNamespace(  # type: ignore[attr-defined]
            services=SimpleNamespace(
                session_queue=queue,
                logger=MagicMock(),
                image_moves=None,
                configuration=SimpleNamespace(multiuser=False, clear_vram_after_session=False),
            )
        )
        self.processor._polling_interval = polling_interval  # type: ignore[assignment]
        self.processor._thread_semaphore = BoundedSemaphore(3)
        self.parked = Event()  # holds threads that stand in for workers which never reach their loop

    def _runner(self) -> MagicMock:
        runner = MagicMock()
        runner.workflow_call_queue_lifecycle.run_queue_item.side_effect = lambda _item: self.ran.set()
        return runner

    def run_worker(self, device: torch.device, resume_event: Event) -> _SessionWorker:
        """A worker running the real loop; it stays in its first pass until `resume_event` is set."""
        worker = _SessionWorker(device=device, runner=self._runner())
        self.processor._workers.append(worker)
        worker.thread = threading.Thread(
            target=self.processor._process,
            kwargs={"worker": worker, "stop_event": self.stop_event, "resume_event": resume_event},
            daemon=True,
        )
        return worker

    def idle_peer(self, device: torch.device) -> _SessionWorker:
        """An idle worker whose thread is alive but never claims (stuck, or not yet polling)."""
        worker = _SessionWorker(device=device, runner=self._runner())
        self.processor._workers.append(worker)
        worker.thread = threading.Thread(target=self.parked.wait, daemon=True)
        worker.thread.start()
        return worker

    def logged(self, level: str) -> list[str]:
        return [call.args[0] for call in getattr(self.processor._invoker.services.logger, level).call_args_list]  # type: ignore[attr-defined]

    def stood_aside(self) -> list[str]:
        return [message for message in self.logged("debug") if "leaves the next queue item" in message]

    def stop(self) -> None:
        self.stop_event.set()
        self.parked.set()
        for worker in self.processor._workers:
            worker.poll_now_event.set()
        for worker in self.processor._workers:
            assert worker.thread is not None
            if worker.thread.ident is not None:
                worker.thread.join(timeout=30)
                assert not worker.thread.is_alive()


def _wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _DEADLINE_S
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.001)


def _resumed() -> Event:
    event = Event()
    event.set()
    return event


@pytest.fixture(autouse=True)
def pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(processor_module, "ThreadEvent", _ObservedPollEvent)
    GENERATION_DEVICE_POOL.reset()
    GENERATION_DEVICE_POOL.set_generation_devices([GPU0, GPU1, GPU2])
    # The worker pins torch to its GPU before its first run; there is no real second GPU here.
    with patch.object(processor_module.torch.cuda, "set_device"):
        try:
            yield
        finally:
            TorchDevice.clear_session_device()
            GENERATION_DEVICE_POOL.reset()


@dataclass
class _Gpus:
    """Per-device driver-free and process-reserved VRAM, in bytes, which the test fills; measurements are recorded."""

    free: dict[str, int] = field(default_factory=dict)
    reserved: dict[str, int] = field(default_factory=dict)
    total: int = _TOTAL
    integrated: set[str] = field(default_factory=set)
    error: Optional[Exception] = None
    measured: list[str] = field(default_factory=list)


@pytest.fixture
def gpus(monkeypatch: pytest.MonkeyPatch) -> _Gpus:
    gpus = _Gpus()

    def cuda_mem_get_info(device: torch.device) -> tuple[int, int]:
        gpus.measured.append(str(device))
        if gpus.error is not None:
            raise gpus.error
        return gpus.free[str(device)], gpus.total

    monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", cuda_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: gpus.reserved.get(str(device), 0))
    # As ROCm reports an AMD APU; any other answer is unknown (None), which ranks as a discrete GPU.
    monkeypatch.setattr(
        processor_module, "device_is_integrated", lambda device: True if str(device) in gpus.integrated else None
    )
    return gpus


def test_worker_on_a_crowded_gpu_leaves_the_item_to_a_roomier_idle_gpu(gpus: _Gpus) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    roomy_resume = _ObservedPollEvent()
    crowded = harness.run_worker(GPU0, _resumed())
    roomy = harness.run_worker(GPU1, roomy_resume)
    try:
        roomy.thread.start()  # type: ignore[union-attr]
        # Held at its first pass, after clearing its own poll event, so a wake from the crowded worker sticks.
        assert roomy_resume.waiting.wait(_DEADLINE_S)
        crowded.thread.start()  # type: ignore[union-attr]
        assert crowded.poll_now_event.waiting.wait(_DEADLINE_S)  # type: ignore[attr-defined]
        assert harness.queue.claims == []
        assert roomy.poll_now_event.is_set()  # the crowded worker woke the roomy one

        roomy_resume.set()
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:1"]
        assert harness.stood_aside() == [
            "cuda:0 leaves the next queue item to cuda:1: 4.0 GiB of room here, 20.0 GiB there"
        ]
    finally:
        harness.stop()


def test_worker_that_stood_aside_claims_the_next_item_as_soon_as_the_roomier_gpu_claims(gpus: _Gpus) -> None:
    # The bystander has as little room as the crowded GPU, so nobody stands aside for it.
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB, "cuda:2": 4 * GiB})
    harness = _Harness(_Queue(items=2), _POLLING_INTERVAL_S)
    roomy_resume = _ObservedPollEvent()
    crowded = harness.run_worker(GPU0, _resumed())
    roomy = harness.run_worker(GPU1, roomy_resume)
    bystander = harness.idle_peer(GPU2)
    # The roomy GPU stays busy with its item, so only the crowded worker can claim the second.
    roomy.runner.workflow_call_queue_lifecycle.run_queue_item.side_effect = lambda _item: harness.parked.wait()
    try:
        roomy.thread.start()  # type: ignore[union-attr]
        assert roomy_resume.waiting.wait(_DEADLINE_S)
        crowded.thread.start()  # type: ignore[union-attr]
        assert crowded.poll_now_event.waiting.wait(_DEADLINE_S)  # type: ignore[attr-defined]
        assert harness.queue.claims == []

        roomy_resume.set()
        # The polling interval outlasts this wait: only the roomy worker's claim can wake the crowded one.
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:1", "cuda:0"]
        assert crowded.poll_now_event.wakeups[0] is True  # type: ignore[attr-defined]
        assert not bystander.poll_now_event.is_set()  # a claim wakes only the worker that stood aside for it
    finally:
        harness.stop()


def test_room_difference_within_the_margin_claims_without_standing_aside(gpus: _Gpus) -> None:
    # 2.3 GiB more room: above the 2 GiB floor, below 10% of the 24 GiB device.
    gpus.free.update({"cuda:0": 10 * GiB, "cuda:1": int(12.3 * GiB)})
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    worker = harness.run_worker(GPU0, _resumed())
    peer = harness.idle_peer(GPU1)
    own_event_set_during_run: list[bool] = []

    def run(_item: object) -> None:
        own_event_set_during_run.append(worker.poll_now_event.is_set())
        harness.ran.set()

    worker.runner.workflow_call_queue_lifecycle.run_queue_item.side_effect = run
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:0"]
        assert worker.poll_now_event.wakeups == []  # type: ignore[attr-defined]
        assert sorted(gpus.measured) == ["cuda:0", "cuda:1"]
        assert harness.stood_aside() == []
        # A claim wakes neither the claimer (a failed item's pause would be cut short) nor an uninvolved peer.
        assert own_event_set_during_run == [False]
        assert not peer.poll_now_event.is_set()
    finally:
        harness.stop()


def test_small_gpu_keeps_the_two_gib_floor(gpus: _Gpus) -> None:
    # 10% of 8 GiB is 0.8 GiB; the 1.5 GiB difference is still under the 2 GiB floor.
    gpus.total = 8 * GiB
    gpus.free.update({"cuda:0": 2 * GiB, "cuda:1": int(3.5 * GiB)})
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    worker = harness.run_worker(GPU0, _resumed())
    harness.idle_peer(GPU1)
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:0"]
        assert harness.stood_aside() == []
    finally:
        harness.stop()


def test_memory_this_process_reserves_counts_as_room(gpus: _Gpus) -> None:
    # The warm GPU has 2 GiB free but holds 10 GiB itself (cached models, allocator cache): 12 GiB of room each.
    gpus.free.update({"cuda:0": 2 * GiB, "cuda:1": 12 * GiB})
    gpus.reserved["cuda:0"] = 10 * GiB
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    worker = harness.run_worker(GPU0, _resumed())
    harness.idle_peer(GPU1)
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:0"]
        assert harness.stood_aside() == []
    finally:
        harness.stop()


def test_worker_claims_on_its_next_pass_when_the_roomier_gpu_never_claims(gpus: _Gpus) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    # A short poll: the stuck peer never claims and nothing else wakes this worker.
    harness = _Harness(_Queue(items=1), polling_interval=0.01)
    worker = harness.run_worker(GPU0, _resumed())
    harness.idle_peer(GPU1)
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:0"]
        assert len(harness.stood_aside()) == 1
        assert worker.poll_now_event.wakeups[0] is False  # type: ignore[attr-defined]  # timed out, not woken
    finally:
        harness.stop()


def test_worker_stands_aside_again_for_a_later_item(gpus: _Gpus) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    # A short poll: the stuck peer never claims, so each stand-aside times out and the next pass claims.
    harness = _Harness(_Queue(items=1), polling_interval=0.01)
    harness.run_worker(GPU0, _resumed())
    harness.idle_peer(GPU1)
    try:
        harness.processor._workers[0].thread.start()  # type: ignore[union-attr]
        _wait_until(lambda: harness.queue.claims == ["cuda:0"])
        assert len(harness.stood_aside()) == 1

        harness.queue.add()
        _wait_until(lambda: harness.queue.claims == ["cuda:0", "cuda:0"])
        assert len(harness.stood_aside()) == 2
    finally:
        harness.stop()


def test_unrelated_wake_after_standing_aside_ranks_again(gpus: _Gpus) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    roomy_resume = _ObservedPollEvent()
    crowded = harness.run_worker(GPU0, _resumed())
    roomy = harness.run_worker(GPU1, roomy_resume)
    roomy.runner.workflow_call_queue_lifecycle.run_queue_item.side_effect = lambda _item: harness.ran.set()
    poll = crowded.poll_now_event
    try:
        roomy.thread.start()  # type: ignore[union-attr]
        assert roomy_resume.waiting.wait(_DEADLINE_S)  # still measuring, as far as the crowded worker can tell
        crowded.thread.start()  # type: ignore[union-attr]
        _wait_until(lambda: poll.entered == 1)  # type: ignore[attr-defined]

        harness.processor._poll_now()  # an enqueue, completion, or borrow release elsewhere
        _wait_until(lambda: poll.entered == 2)  # type: ignore[attr-defined]
        assert harness.queue.claims == []
        assert len(harness.stood_aside()) == 2

        roomy_resume.set()
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:1"]
    finally:
        harness.stop()


def test_empty_queue_never_measures_room(gpus: _Gpus) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    harness = _Harness(_Queue(items=0), _POLLING_INTERVAL_S)
    first = harness.run_worker(GPU0, _resumed())
    second = harness.run_worker(GPU1, _resumed())
    try:
        first.thread.start()  # type: ignore[union-attr]
        second.thread.start()  # type: ignore[union-attr]
        assert first.poll_now_event.waiting.wait(_DEADLINE_S)  # type: ignore[attr-defined]
        assert second.poll_now_event.waiting.wait(_DEADLINE_S)  # type: ignore[attr-defined]
        assert gpus.measured == []
    finally:
        harness.stop()


@pytest.mark.parametrize("failure", ["measurement", "pending check"])
def test_failed_ranking_claims_on_this_gpu_without_a_processor_error(gpus: _Gpus, failure: str) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    queue = _Queue(items=1)
    if failure == "measurement":
        gpus.error = RuntimeError("driver unavailable")
    else:
        queue.pending_error = RuntimeError("database is locked")
    harness = _Harness(queue, _POLLING_INTERVAL_S)
    worker = harness.run_worker(GPU0, _resumed())
    harness.idle_peer(GPU1)
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:0"]
        assert worker.poll_now_event.wakeups == []  # type: ignore[attr-defined]  # first pass
        assert harness.logged("error") == []
        assert any("could not rank idle GPUs" in message for message in harness.logged("debug"))
    finally:
        harness.stop()


@pytest.mark.parametrize("peer_state", ["busy", "lent", "dead", "integrated"])
def test_peer_that_cannot_claim_or_compare_is_not_stood_aside_for(gpus: _Gpus, peer_state: str) -> None:
    gpus.free.update({"cuda:0": 4 * GiB, "cuda:1": 20 * GiB})
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    worker = harness.run_worker(GPU0, _resumed())
    peer = harness.idle_peer(GPU1)
    if peer_state == "busy":
        peer.queue_item = SimpleNamespace(item_id=99)  # type: ignore[assignment]
    elif peer_state == "lent":
        assert GENERATION_DEVICE_POOL.try_borrow(exclude=GPU0) == GPU1
    elif peer_state == "dead":
        peer.thread = threading.Thread(target=lambda: None)
        peer.thread.start()
        peer.thread.join()
    else:
        gpus.integrated.add("cuda:1")
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:0"]
        assert "cuda:1" not in gpus.measured
        assert harness.stood_aside() == []
    finally:
        harness.stop()


def test_items_pass_down_a_chain_of_workers_that_stood_aside(gpus: _Gpus) -> None:
    # A stands aside for B while C is busy; B then stands aside for C once C is idle.
    gpus.free.update({"cuda:0": 2 * GiB, "cuda:1": 10 * GiB, "cuda:2": 22 * GiB})
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    c_resume = _ObservedPollEvent()
    c_resume.set()
    a = harness.run_worker(GPU0, _resumed())
    b = harness.run_worker(GPU1, _resumed())
    c = harness.run_worker(GPU2, c_resume)
    c_first_run, c_finish_first = Event(), Event()

    def c_run(_item: object) -> None:
        if not c_first_run.is_set():
            c_first_run.set()
            assert c_finish_first.wait(_DEADLINE_S)
        else:
            harness.parked.wait()  # busy with the chain's first item, so only B or A can take the second

    c.runner.workflow_call_queue_lifecycle.run_queue_item.side_effect = c_run
    b_poll, a_poll = b.poll_now_event, a.poll_now_event
    b_hold = Event()
    try:
        c.thread.start()  # type: ignore[union-attr]
        assert c_first_run.wait(_DEADLINE_S)  # C claimed the warm-up item and is busy
        a.thread.start()  # type: ignore[union-attr]
        b.thread.start()  # type: ignore[union-attr]
        _wait_until(lambda: a_poll.entered == 1 and b_poll.entered == 1)  # type: ignore[attr-defined]

        b_poll.hold = b_hold  # type: ignore[attr-defined]  # B, woken by A, ranks only once C is idle
        harness.queue.add()
        harness.queue.add()
        a_poll.set()
        _wait_until(lambda: a_poll.entered == 2)  # type: ignore[attr-defined]
        assert a.stood_aside_for is b

        c_resume.clear()
        c_finish_first.set()
        _wait_until(lambda: c_resume.entered == 2)  # C idle, held before its next pass
        b_hold.set()
        _wait_until(lambda: b_poll.entered == 2)  # type: ignore[attr-defined]
        assert b.stood_aside_for is c
        assert harness.queue.claims == ["cuda:2"]

        c_resume.set()
        # The polling interval outlasts this wait: only claims wake B, then A.
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:2", "cuda:2", "cuda:1"]
        assert harness.stood_aside() == [
            "cuda:0 leaves the next queue item to cuda:1: 2.0 GiB of room here, 10.0 GiB there",
            "cuda:1 leaves the next queue item to cuda:2: 10.0 GiB of room here, 22.0 GiB there",
        ]
    finally:
        b_hold.set()
        c_finish_first.set()
        c_resume.set()
        harness.stop()


def test_of_two_workers_that_stood_aside_for_one_gpu_the_roomier_takes_the_next_item(gpus: _Gpus) -> None:
    gpus.free.update({"cuda:0": 2 * GiB, "cuda:1": 10 * GiB, "cuda:2": 22 * GiB})
    harness = _Harness(_Queue(items=2), _POLLING_INTERVAL_S)
    c_resume = _ObservedPollEvent()
    a = harness.run_worker(GPU0, _resumed())
    b = harness.run_worker(GPU1, _resumed())
    c = harness.run_worker(GPU2, c_resume)
    c.runner.workflow_call_queue_lifecycle.run_queue_item.side_effect = lambda _item: harness.parked.wait()
    try:
        c.thread.start()  # type: ignore[union-attr]
        assert c_resume.waiting.wait(_DEADLINE_S)
        a.thread.start()  # type: ignore[union-attr]
        b.thread.start()  # type: ignore[union-attr]
        assert a.poll_now_event.waiting.wait(_DEADLINE_S)  # type: ignore[attr-defined]
        assert b.poll_now_event.waiting.wait(_DEADLINE_S)  # type: ignore[attr-defined]
        assert a.stood_aside_for is c and b.stood_aside_for is c

        c_resume.set()
        # C's claim wakes both; they rank again, so the crowded A leaves item 2 to B.
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["cuda:2", "cuda:1"]
    finally:
        harness.stop()


def test_xpu_workers_claim_without_ranking(gpus: _Gpus, monkeypatch: pytest.MonkeyPatch) -> None:
    # XPU's last-resort free figure ignores other processes, so its room would only say which card is bigger.
    xpu_measured: list[str] = []
    monkeypatch.setattr(TorchDevice, "xpu_mem_get_info", lambda device: xpu_measured.append(str(device)) or (0, 0))
    monkeypatch.setattr(torch.xpu, "set_device", lambda _device: None, raising=False)
    harness = _Harness(_Queue(items=1), _POLLING_INTERVAL_S)
    worker = harness.run_worker(torch.device("xpu:0"), _resumed())
    harness.idle_peer(torch.device("xpu:1"))
    try:
        worker.thread.start()  # type: ignore[union-attr]
        assert harness.ran.wait(_DEADLINE_S)
        assert harness.queue.claims == ["xpu:0"]
        assert xpu_measured == [] and gpus.measured == []
        assert harness.stood_aside() == []
    finally:
        harness.stop()
