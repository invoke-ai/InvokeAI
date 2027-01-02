"""The calibration store and service on a temporary root, with a real SQLite queue."""

import asyncio
import hashlib
import json
import logging
import os
import stat
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.math import AddInvocation
from invokeai.app.invocations.model import (
    ModelIdentifierField,
    ModelIdentifierInvocation,
    SeamlessModeInvocation,
    VAELoaderInvocation,
)
from invokeai.app.invocations.primitives import BooleanInvocation
from invokeai.app.invocations.sd.sdxl import SDXLModelLoaderInvocation
from invokeai.app.invocations.vae.latents_to_image import LatentsToImageInvocation
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records import UnknownModelException
from invokeai.app.services.session_queue.session_queue_common import (
    Batch,
    BatchDatum,
    EnqueueIdempotencyConflictError,
    SessionQueueItem,
)
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Edge, EdgeConnection, Graph
from invokeai.app.services.working_memory_calibration import working_memory_calibration_store
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import (
    CALIBRATION_ORIGIN_PREFIX,
    CalibrationDeviceClass,
    CalibrationGraphError,
    CalibrationModelChangedError,
    CalibrationQueueFullError,
    CalibrationRunNotFoundError,
    CalibrationStoreError,
    CalibrationStoreUnusableError,
    WorkingMemoryCalibrationPlannedDecode,
    WorkingMemoryCalibrationRequest,
    WorkingMemoryCalibrationRunCreated,
    WorkingMemoryCalibrationStatus,
    calibration_run_id,
    graph_model_identifiers,
)
from invokeai.app.services.working_memory_calibration.working_memory_calibration_default import (
    DeviceMemory,
    WorkingMemoryCalibrationService,
)
from invokeai.app.services.working_memory_calibration.working_memory_calibration_store import CalibrationStore
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.util import sd_vae_precision, vae_working_memory
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.vae_working_memory import VAE_SD_SPEC
from invokeai.backend.working_memory import platform as platform_module
from invokeai.backend.working_memory.probe import CounterDelta
from tests.fixtures.sqlite_database import sqlite_cursor
from tests.fixtures.working_memory_calibration import (
    GPU_CLASS,
    GPU_VAE_DTYPES,
    OTHER_CLASS,
    HeldEnqueue,
    calibration_service,
    measured_window,
)


@pytest.fixture
def queue(mock_invoker: Invoker, mock_sqlite_database: Database) -> SessionQueue:
    queue = SessionQueue(mock_sqlite_database)
    mock_invoker.services.session_queue = queue
    model_manager = MagicMock()
    model_manager.store.get_model.side_effect = lambda key: SimpleNamespace(key=key, hash=f"blake3:{key}")
    mock_invoker.services.model_manager = model_manager
    queue.start(mock_invoker)
    return queue


def _service(root: Path, invoker: Invoker, **kwargs) -> WorkingMemoryCalibrationService:
    service = calibration_service(root, **kwargs)
    service.start(invoker)
    return service


def _request(
    values: tuple[int, ...] = (1,), *, key: Optional[str] = None, b: int = 2, graph_id: Optional[str] = None
) -> WorkingMemoryCalibrationRequest:
    # Without an id the graph gets a fresh one, as a client that sends none does.
    graph = Graph() if graph_id is None else Graph(id=graph_id)
    graph.add_node(AddInvocation(id="add", a=1, b=b))
    data = [[BatchDatum(node_path="add", field_name="a", items=list(values))]] if len(values) > 1 else None
    return WorkingMemoryCalibrationRequest(graph_models={}, graph=graph, data=data, idempotency_key=key)


def _create(
    service: WorkingMemoryCalibrationService,
    model_key: str = "model-a",
    values: tuple[int, ...] = (1,),
    *,
    key: Optional[str] = None,
):
    return asyncio.run(service.create_run(model_key, _request(values, key=key), "system"))


def _calibration_item_ids(queue: SessionQueue) -> list[int]:
    return sorted(queue.get_queue_item_ids("default", origin_prefix=CALIBRATION_ORIGIN_PREFIX).item_ids)


def _counter(baseline: int) -> CounterDelta:
    return CounterDelta(baseline=baseline, peak=baseline, offset=0, delta=0)


def _refuse_writes(source: str, target: str) -> None:
    raise OSError("disk full")


async def _dequeued(queue: SessionQueue) -> SessionQueueItem:
    """The next item, once the queue has one: what the session processor claims as soon as an enqueue commits."""
    deadline = time.monotonic() + 10
    while (item := queue.dequeue()) is None:
        assert time.monotonic() < deadline, "nothing was enqueued"
        await asyncio.sleep(0.01)
    return item


def _store_path(root: Path, device_class_id: str = GPU_CLASS.id) -> Path:
    return root / "working_memory" / f"{device_class_id}.json"


def _run_status(status: WorkingMemoryCalibrationStatus, run_id: str):
    return next(run for device_class in status.device_classes for run in device_class.runs if run.run_id == run_id)


def test_runs_and_points_round_trip_through_a_fresh_service(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    service.record_windows(
        created.run_id,
        [
            measured_window(created.run_id, created.item_ids[0]),
            measured_window(created.run_id, created.item_ids[0], reasons=("partial_residency",)),
            measured_window(created.run_id, created.item_ids[0], reasons=("spill",)),
        ],
    )

    status = _service(tmp_path, mock_invoker).get_status()

    assert status.available and status.current_device_class_id == GPU_CLASS.id
    [device_class] = status.device_classes
    assert device_class.usable and device_class.is_current
    assert device_class.device_class == CalibrationDeviceClass.of(GPU_CLASS)
    assert device_class.device_class is not None and device_class.device_class.id == GPU_CLASS.id
    [run] = device_class.runs
    assert (run.run_id, run.model_key, run.model_hash, run.point_count) == (
        created.run_id,
        "model-a",
        "blake3:model-a",
        3,
    )
    assert run.item_ids == created.item_ids
    assert {(count.valid, count.fit_eligible): count.count for count in device_class.point_counts} == {
        (True, True): 1,
        (True, False): 1,
        (False, False): 1,
    }
    [env] = device_class.envs
    assert env.id == run.env_id == status.current_env_id
    assert env.hard["setting.attention_backend"] == str(mock_invoker.services.configuration.attention_backend)
    assert env.hard_matches_current and env.soft_matches_current and env.point_count == 3


def test_a_failed_write_keeps_the_previous_file_and_leaves_no_staging_file(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    before = _store_path(tmp_path).read_bytes()

    def refuse(source: str, target: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(CalibrationStoreError, match="disk full"):
        service.record_windows(created.run_id, [measured_window(created.run_id)])
    monkeypatch.undo()

    assert _store_path(tmp_path).read_bytes() == before
    assert sorted(path.name for path in (tmp_path / "working_memory").iterdir()) == [
        f"{GPU_CLASS.id}.json",
        f"{GPU_CLASS.id}.json.lock",
    ]


def test_a_replace_refused_by_another_processes_handle_is_retried(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a scanner or indexer holding the file open makes the replace fail with PermissionError for a moment."""
    monkeypatch.setattr(working_memory_calibration_store, "REPLACE_RETRY_S", 0)
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    real_replace = os.replace
    refusals = [PermissionError("in use"), PermissionError("in use")]

    def busy_then_free(source: str, target: str) -> None:
        if refusals:
            raise refusals.pop()
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", busy_then_free)
    service.record_windows(created.run_id, [measured_window(created.run_id)])
    assert refusals == []
    assert len(json.loads(_store_path(tmp_path).read_bytes())["points"]) == 1

    def always_busy(source: str, target: str) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", always_busy)
    before = _store_path(tmp_path).read_bytes()
    with pytest.raises(CalibrationStoreError, match="in use"):
        service.record_windows(created.run_id, [measured_window(created.run_id)])
    monkeypatch.undo()
    assert _store_path(tmp_path).read_bytes() == before
    assert not any(path.name.endswith(".tmp") for path in (tmp_path / "working_memory").iterdir())


def test_two_services_sharing_a_root_keep_each_others_writes(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    # Two instances stand for two processes: separate process locks, so only the OS file lock serializes them.
    first, second = _service(tmp_path, mock_invoker), _service(tmp_path, mock_invoker)
    created = _create(first)
    writes_each = 15

    def write(service: WorkingMemoryCalibrationService, offset: int) -> None:
        for index in range(writes_each):
            service.record_windows(created.run_id, [measured_window(created.run_id, node_id=f"n{offset + index}")])

    threads = [
        threading.Thread(target=write, args=(service, offset)) for service, offset in ((first, 0), (second, 100))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    stored = json.loads(_store_path(tmp_path).read_bytes())
    assert sorted(point["node_id"] for point in stored["points"]) == sorted(
        [f"n{index}" for index in range(writes_each)] + [f"n{100 + index}" for index in range(writes_each)]
    )


def _with_extra(field: str):
    def mutate(valid: dict) -> bytes:
        target = valid["runs"][0] if field == "run" else valid["points"][0]
        target["added_by_a_newer_writer"] = True
        return json.dumps(valid).encode()

    return mutate


@pytest.mark.parametrize(
    "mutate",
    [
        lambda valid: json.dumps({**valid, "schema_version": 2, "future": []}).encode(),
        lambda valid: b'{"schema_version": 1, "device_class": "truncated',
        lambda valid: json.dumps({**valid, "device_class": OTHER_CLASS.model_dump()}).encode(),
        lambda valid: json.dumps({**valid, "device_class": {**valid["device_class"], "total_mib": 1}}).encode(),
        _with_extra("run"),
        _with_extra("point"),
    ],
    ids=[
        "newer-schema",
        "invalid-json",
        "other-device-class",
        "edited-device-class",
        "extra-run-field",
        "extra-point-field",
    ],
)
def test_a_file_this_version_cannot_read_is_reported_and_never_written(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, mutate
) -> None:
    """One policy for every store model: an unknown field makes the file unusable rather than being dropped on the
    next rewrite."""
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    service.record_windows(created.run_id, [measured_window(created.run_id)])
    path = _store_path(tmp_path)
    content = mutate(json.loads(path.read_bytes()))
    path.write_bytes(content)
    item_ids = queue.get_queue_item_ids("default").item_ids

    status = service.get_status()
    [device_class] = status.device_classes
    assert not device_class.usable and device_class.problem and device_class.runs == []
    assert not status.available and "cannot be written" in (status.unavailable_reason or "")
    with pytest.raises(CalibrationStoreUnusableError):
        _create(service)
    with pytest.raises(CalibrationStoreUnusableError):
        service.reset_all()
    with pytest.raises(CalibrationStoreUnusableError):
        service.reset_model("model-a")
    service.record_windows(created.run_id, [measured_window(created.run_id)])

    assert path.read_bytes() == content
    assert service.export() == content
    # The failed create enqueued nothing.
    assert queue.get_queue_item_ids("default").item_ids == item_ids


def test_resets_remove_runs_points_and_unused_environments(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    run_a1, run_a2, run_b = _create(service, "model-a"), _create(service, "model-a"), _create(service, "model-b")
    for run in (run_a1, run_a2, run_b):
        service.record_windows(
            run.run_id, [measured_window(run.run_id, model_key="transformer"), measured_window(run.run_id)]
        )
    # A window of model-a measured inside model-b's run.
    service.record_windows(run_b.run_id, [measured_window(run_b.run_id, model_key="model-a")])

    removed = service.reset_run(run_a1.run_id)
    assert (removed.runs_removed, removed.points_removed) == (1, 2)

    removed = service.reset_model("model-a")
    assert (removed.runs_removed, removed.points_removed) == (1, 3)
    [device_class] = service.get_status().device_classes
    assert [run.run_id for run in device_class.runs] == [run_b.run_id]
    assert device_class.runs[0].point_count == 2

    removed = service.reset_all()
    assert (removed.runs_removed, removed.points_removed) == (1, 2)
    stored = json.loads(_store_path(tmp_path).read_bytes())
    assert (stored["runs"], stored["points"], stored["envs"]) == ([], [], [])
    assert stored["device_class"]["id"] == GPU_CLASS.id
    # Runs without a retry key can never be started again, so no reset keeps their ids.
    assert stored["removed_run_ids"] == []


def test_windows_of_a_reset_run_are_dropped(tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    service.reset_run(created.run_id)

    service.record_windows(created.run_id, [measured_window(created.run_id)])

    assert json.loads(_store_path(tmp_path).read_bytes())["points"] == []


def test_run_status_follows_its_items_retries_and_observations(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service, values=(1, 2))
    first, second = created.item_ids

    assert _run_status(service.get_status(), created.run_id).status == "running"

    for _ in range(2):
        item = queue.dequeue()
        assert item is not None
        assert service.admit(item, created.run_id) is None
        if item.item_id == first:
            queue.complete_queue_item(item.item_id)
        else:
            queue.fail_queue_item(item.item_id, "ValueError", "out of memory", "traceback")
        service.observe(item, created.run_id)
    run = _run_status(service.get_status(), created.run_id)
    assert (run.status, run.error) == ("failed", "out of memory")

    # The retry stands in for the failed item.
    queue.retry_items_by_id("default", [second])
    run = _run_status(service.get_status(), created.run_id)
    retry = max(run.item_ids)
    assert retry not in (first, second) and run.status == "running"
    retried = queue.dequeue()
    assert retried is not None and retried.item_id == retry
    assert service.admit(retried, created.run_id) is None
    queue.cancel_queue_item(retry)
    service.observe(retried, created.run_id)
    assert _run_status(service.get_status(), created.run_id).status == "canceled"

    # Only a valid point measured something: a canceled operation's own window does not make the run partial.
    service.record_windows(created.run_id, [measured_window(created.run_id, retry, reasons=("canceled",))])
    assert _run_status(service.get_status(), created.run_id).status == "canceled"
    service.record_windows(created.run_id, [measured_window(created.run_id, first)])
    assert _run_status(service.get_status(), created.run_id).status == "partial"

    # Pruned from the queue, the items keep the status the runner saw.
    queue.retry_items_by_id("default", [retry])
    rerun = queue.dequeue()
    assert rerun is not None
    assert service.admit(rerun, created.run_id) is None
    queue.complete_queue_item(rerun.item_id)
    service.observe(rerun, created.run_id)
    queue.delete_queue_items_by_id([first, second, retry, rerun.item_id])
    run = _run_status(service.get_status(), created.run_id)
    assert run.status == "completed"
    assert run.item_ids == sorted([first, second, retry, rerun.item_id])


def test_an_item_gone_from_the_queue_while_running_counts_as_canceled(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """The process died mid-item, so the runner never recorded an outcome; then the queue history was pruned."""
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    item = queue.dequeue()
    assert item is not None and service.admit(item, created.run_id) is None
    assert _run_status(service.get_status(), created.run_id).status == "running"

    queue.delete_queue_items_by_id([item.item_id])

    assert _run_status(service.get_status(), created.run_id).status == "canceled"


def test_status_reports_machines_that_cannot_calibrate(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    import torch

    service = _service(tmp_path, mock_invoker, devices=lambda: [torch.device("cuda:0"), torch.device("cuda:1")])
    status = service.get_status()
    assert not status.available and "single generation device" in (status.unavailable_reason or "")
    assert status.current_device_class_id is None and status.device_classes == []

    service = _service(tmp_path, mock_invoker, devices=lambda: [torch.device("cpu")])
    assert "GPU memory" in (service.get_status().unavailable_reason or "")


def test_a_request_reusing_a_key_mid_enqueue_is_refused_without_taking_the_other_run(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two requests share a retry key with different graphs. The second commits while the first is still enqueuing:
    the first is refused and removes only the run it recorded."""
    service = _service(tmp_path, mock_invoker)
    held = HeldEnqueue(monkeypatch)

    async def race():
        first = asyncio.create_task(service.create_run("model-a", _request(key="shared", b=2), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        second = await service.create_run("model-a", _request(key="shared", b=5), "system")
        held.release.set()
        with pytest.raises(EnqueueIdempotencyConflictError):
            await first
        return second

    second = asyncio.run(race())

    [item_id] = second.item_ids
    assert _calibration_item_ids(queue) == [item_id]
    [run] = service.get_status().device_classes[0].runs
    assert (run.run_id, run.item_ids) == (second.run_id, [item_id])
    item = queue.dequeue()
    assert item is not None and service.admit(item, second.run_id) is None


def test_a_request_canceled_while_enqueuing_keeps_the_run_of_the_items_it_enqueued(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client went away while the enqueue ran in its worker thread, which committed afterwards."""
    service = _service(tmp_path, mock_invoker)
    held = HeldEnqueue(monkeypatch)

    async def cancel_then_retry():
        creating = asyncio.create_task(service.create_run("model-a", _request(key="flaky-connection"), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        creating.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creating
        held.release.set()
        item = await _dequeued(queue)
        refusal = await asyncio.to_thread(service.admit, item, calibration_run_id(item.origin))
        # The client retries the lost request.
        retry = await service.create_run("model-a", _request(key="flaky-connection"), "system")
        return item, refusal, retry

    item, refusal, retry = asyncio.run(cancel_then_retry())

    assert refusal is None
    assert (retry.run_id, retry.item_ids) == (calibration_run_id(item.origin), [item.item_id])
    assert _calibration_item_ids(queue) == [item.item_id]
    [run] = service.get_status().device_classes[0].runs
    assert (run.run_id, run.item_ids, run.status) == (retry.run_id, [item.item_id], "running")


def _collect_receipt(queue: SessionQueue, database: Database, key: str) -> None:
    """The client acknowledged the key, the retention passed, and an admission collected the receipt."""
    queue.acknowledge_enqueue("default", key, "system")
    with sqlite_cursor(database) as cursor:
        cursor.execute(
            "UPDATE session_queue_enqueue_receipts SET acknowledged_at = '2000-01-01' WHERE idempotency_key = ?;",
            (key,),
        )
    collect = Batch(graph=_request().graph, origin="canvas", idempotency_key=f"collects-{key}")
    asyncio.run(queue.enqueue_batch("default", collect, False, "system"))
    assert queue.get_enqueue_receipt("default", key, "system") is None


@pytest.mark.parametrize(
    ("other_model", "other_values"), [("model-b", (1, 2)), ("model-a", (1, 3))], ids=["another-model", "other-data"]
)
def test_a_retry_key_names_one_request_across_models_batch_data_and_receipt_expiry(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    other_model: str,
    other_values: tuple[int, ...],
) -> None:
    service = _service(tmp_path, mock_invoker)
    first = _create(service, "model-a", (1, 2), key="calibrate")

    # The same key for another model or other batch data is another request, which the key's receipt refuses.
    with pytest.raises(EnqueueIdempotencyConflictError):
        _create(service, other_model, other_values, key="calibrate")
    assert [run.run_id for run in service.get_status().device_classes[0].runs] == [first.run_id]

    _collect_receipt(queue, mock_sqlite_database, "calibrate")

    # A late repeat of the first request still answers with its run and enqueues nothing.
    assert _create(service, "model-a", (1, 2), key="calibrate") == first
    assert _calibration_item_ids(queue) == first.item_ids
    # The other request now starts a run of its own.
    other = _create(service, other_model, other_values, key="calibrate")
    runs = {run.run_id: run for run in service.get_status().device_classes[0].runs}
    assert other.run_id != first.run_id and runs.keys() == {first.run_id, other.run_id}
    assert (runs[first.run_id].model_key, runs[first.run_id].item_ids) == ("model-a", first.item_ids)
    assert (runs[other.run_id].model_key, runs[other.run_id].item_ids) == (other_model, other.item_ids)
    assert _calibration_item_ids(queue) == sorted(first.item_ids + other.item_ids)


def test_a_batch_the_queue_cannot_take_whole_starts_no_run(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """A run with only some of its cases would measure only some of them, so it gets all of its items or none."""
    service = _service(tmp_path, mock_invoker)
    mock_invoker.services.configuration.max_queue_size = 1

    with pytest.raises(CalibrationQueueFullError, match="all 2 items"):
        _create(service, values=(1, 2), key="two-sizes")

    assert queue.get_queue_item_ids("default").item_ids == []
    assert service.get_status().device_classes[0].runs == []
    # The refusal left the key unused: with room for both items, the same request starts the run.
    mock_invoker.services.configuration.max_queue_size = 2
    created = _create(service, values=(1, 2), key="two-sizes")
    assert len(created.item_ids) == 2 and _calibration_item_ids(queue) == created.item_ids


def test_a_request_canceled_while_enqueuing_into_a_queue_that_filled_up_leaves_no_run(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The creation goes on after the cancellation, finds no room left, and removes the run it recorded."""
    service = _service(tmp_path, mock_invoker)
    held = HeldEnqueue(monkeypatch)
    mock_invoker.services.configuration.max_queue_size = 1

    async def cancel_fill_then_repeat():
        creating = asyncio.create_task(service.create_run("model-a", _request(key="lost"), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        creating.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creating
        # Another run takes the last place while the canceled one waits between survey and admission.
        other = await service.create_run("model-b", _request(), "system")
        held.release.set()
        # A repeat waits for the creation still in flight, then finds no room either.
        with pytest.raises(CalibrationQueueFullError):
            await service.create_run("model-a", _request(key="lost"), "system")
        return other

    other = asyncio.run(cancel_fill_then_repeat())

    assert [run.run_id for run in service.get_status().device_classes[0].runs] == [other.run_id]
    assert _calibration_item_ids(queue) == other.item_ids


def test_an_enqueue_that_raised_after_its_commit_answers_with_the_queued_items(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue announces a batch after committing it: a failed announcement leaves the batch queued."""
    service = _service(tmp_path, mock_invoker)

    def announce(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the event bus is gone")

    monkeypatch.setattr(mock_invoker.services.events, "emit_batch_enqueued", announce)
    created = _create(service)

    [item_id] = created.item_ids
    assert _calibration_item_ids(queue) == [item_id]
    [run] = service.get_status().device_classes[0].runs
    assert (run.run_id, run.item_ids) == (created.run_id, [item_id])
    item = queue.dequeue()
    assert item is not None and service.admit(item, created.run_id) is None


def test_a_repeat_of_a_request_waits_for_the_attempt_in_flight(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path, mock_invoker)
    held = HeldEnqueue(monkeypatch)

    async def repeat_while_in_flight():
        first = asyncio.create_task(service.create_run("model-a", _request(key="slow"), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        repeat = asyncio.create_task(service.create_run("model-a", _request(key="slow"), "system"))
        # Half a second, as `tests/fixtures/races.waiting` gives a change that must wait.
        done, _ = await asyncio.wait({repeat}, timeout=0.5)
        held.release.set()
        return bool(done), await first, await repeat

    repeat_finished_early, first, repeat = asyncio.run(repeat_while_in_flight())

    assert not repeat_finished_early, "the repeat did not wait for the attempt in flight"
    assert repeat == first and _calibration_item_ids(queue) == first.item_ids


def _create_while_recording_fails(
    service: WorkingMemoryCalibrationService, monkeypatch: pytest.MonkeyPatch, request: WorkingMemoryCalibrationRequest
) -> WorkingMemoryCalibrationRunCreated:
    """Create a run whose store starts refusing writes once the run is recorded: recording its items fails."""
    held = HeldEnqueue(monkeypatch)
    replace = os.replace

    async def create():
        creating = asyncio.create_task(service.create_run("model-a", request, "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        monkeypatch.setattr(os, "replace", _refuse_writes)
        held.release.set()
        try:
            return await creating
        finally:
            monkeypatch.setattr(os, "replace", replace)

    return asyncio.run(create())


def test_a_request_without_a_key_answers_with_its_queued_items_when_the_store_fails_to_record_them(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The items run all the same; sending the request again would queue the batch a second time."""
    service = _service(tmp_path, mock_invoker)

    with caplog.at_level(logging.WARNING):
        created = _create_while_recording_fails(service, monkeypatch, _request())

    [item_id] = created.item_ids
    assert _calibration_item_ids(queue) == [item_id]
    assert any(record.levelno == logging.WARNING and created.run_id in record.getMessage() for record in caplog.records)
    [run] = service.get_status().device_classes[0].runs
    assert (run.run_id, run.item_ids, run.status) == (created.run_id, [item_id], "running")


def test_a_repeat_answers_with_every_item_the_keys_receipt_names(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One of the unrecorded items left the queue meanwhile. The receipt still names it, so the run cannot read as
    completed once the others have run."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request((1, 2, 3), key="three-sizes"))
    queued = _calibration_item_ids(queue)
    queue.delete_queue_items_by_id(queued[:1])

    repeat = _create(service, values=(1, 2, 3), key="three-sizes")

    assert len(queued) == 3 and repeat.item_ids == queued
    assert _calibration_item_ids(queue) == queued[1:]
    [stored] = json.loads(_store_path(tmp_path).read_bytes())["runs"]
    assert stored["queue_item_ids"] == queued


def test_a_repeat_takes_over_the_queued_items_once_the_keys_receipt_is_collected(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enqueuing the batch again would queue it a second time."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request(key="unrecorded"))
    [item_id] = _calibration_item_ids(queue)
    _collect_receipt(queue, mock_sqlite_database, "unrecorded")

    repeat = _create(service, key="unrecorded")

    assert repeat.item_ids == [item_id] and _calibration_item_ids(queue) == [item_id]
    [stored] = json.loads(_store_path(tmp_path).read_bytes())["runs"]
    assert (stored["run_id"], stored["queue_item_ids"]) == (repeat.run_id, [item_id])


def test_a_failed_enqueue_answers_with_its_own_error_when_the_queue_cannot_be_read(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether anything of the run was queued cannot be told then, so the run is kept."""
    service = _service(tmp_path, mock_invoker)

    def unreadable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the database is gone")

    async def failing_enqueue(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the connection dropped")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "enqueue_batch", failing_enqueue)
        patch.setattr(queue, "get_queue_item_ids", unreadable)
        with pytest.raises(RuntimeError, match="the connection dropped"):
            _create(service, key="unknown-outcome")

    [run] = service.get_status().device_classes[0].runs
    assert run.model_key == "model-a"


def test_requests_that_differ_only_in_their_graph_id_are_one_request(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """A client that sends no graph id gets a fresh one with each request."""
    service = _service(tmp_path, mock_invoker)

    def create(graph_id: Optional[str]):
        return asyncio.run(service.create_run("model-a", _request(key="one-request", graph_id=graph_id), "system"))

    first = create(None)
    assert create("chosen-by-the-client") == first
    assert _calibration_item_ids(queue) == first.item_ids


def _attempt_request(
    attempt_id: str | None, key: str | None = "retry", attempt_steps: int | None = 1
) -> WorkingMemoryCalibrationRequest:
    steps = attempt_steps if attempt_id is not None else None
    return WorkingMemoryCalibrationRequest.model_validate(
        {**_request().model_dump(), "attempt_id": attempt_id, "attempt_steps": steps, "idempotency_key": key}
    )


def test_a_runs_attempt_is_stored_and_returned_and_a_run_without_one_writes_none(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    with_attempt = asyncio.run(service.create_run("model-a", _attempt_request("attempt-1"), "system"))
    without = asyncio.run(service.create_run("model-a", _attempt_request(None, None), "system"))

    runs = {run["run_id"]: run for run in json.loads(_store_path(tmp_path).read_bytes())["runs"]}
    assert (runs[with_attempt.run_id]["attempt_id"], runs[with_attempt.run_id]["attempt_steps"]) == ("attempt-1", 1)
    # Absent rather than null: a version that forbids unknown fields still reads a run without one.
    assert "attempt_id" not in runs[without.run_id] and "attempt_steps" not in runs[without.run_id]
    status = {run.run_id: (run.attempt_id, run.attempt_steps) for run in service.get_status().device_classes[0].runs}
    assert status == {with_attempt.run_id: ("attempt-1", 1), without.run_id: (None, None)}
    summary = {run.run_id: (run.attempt_id, run.attempt_steps) for run in service.get_model_summary("model-a").runs}
    assert summary == status


def test_a_retry_key_names_one_run_per_attempt(tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue) -> None:
    """The run id derives from the attempt too, so a key reused under another attempt never returns the first
    attempt's run: the queue refuses the different batch, and the attempt's own run is discarded."""
    service = _service(tmp_path, mock_invoker)

    request = _attempt_request("a")
    first = asyncio.run(service.create_run("model-a", request, "system"))
    replay = asyncio.run(service.create_run("model-a", request.model_copy(deep=True), "system"))
    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(service.create_run("model-a", _attempt_request("b"), "system"))

    assert replay.run_id == first.run_id and replay.item_ids == first.item_ids
    assert [run.run_id for run in service.get_status().device_classes[0].runs] == [first.run_id]
    # Once the first attempt finished, the other one may start.
    for item_id in first.item_ids:
        queue.complete_queue_item(item_id)
    assert asyncio.run(service.create_run("model-a", _attempt_request("b", "other-key"), "system")).run_id not in {
        first.run_id
    }


def test_runs_stored_before_attempts_and_soft_facts_existed_still_load(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    path = _store_path(tmp_path)
    stored = json.loads(path.read_bytes())
    assert all("attempt_id" not in run for run in stored["runs"])
    assert [run["soft"] for run in stored["runs"]] == [stored["envs"][0]["soft"]]
    for run in stored["runs"]:
        del run["soft"]
    path.write_bytes(json.dumps(stored).encode())

    [run] = _service(tmp_path, mock_invoker).get_status().device_classes[0].runs

    assert (run.run_id, run.attempt_id) == (created.run_id, None)
    # Rewritten by a later change, the run stays without the field it never had.
    service.record_windows(created.run_id, [measured_window(created.run_id)])
    assert "soft" not in json.loads(path.read_bytes())["runs"][0]


@pytest.mark.parametrize("attempt_id", ["", "x" * 65, "has space", "slash/no"])
def test_an_attempt_id_outside_its_alphabet_or_length_is_rejected(attempt_id: str) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="add", a=1, b=2))
    with pytest.raises(ValueError):
        WorkingMemoryCalibrationRequest(graph_models={}, graph=graph, attempt_id=attempt_id, attempt_steps=1)


@pytest.mark.parametrize(
    ("platform", "hip", "method", "verified"),
    [
        ("win32", None, "windows-d3dkmt", True),
        ("linux", None, "nvml", True),
        ("linux", "6.4.0", "fdinfo", False),
    ],
)
def test_status_and_summary_say_whether_this_gpus_measurement_is_verified(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    monkeypatch: pytest.MonkeyPatch,
    platform,
    hip,
    method,
    verified,
) -> None:
    import sys

    import torch

    service = _service(tmp_path, mock_invoker)
    _create(service)
    # A file of a class no generation device here belongs to.
    _service(tmp_path, mock_invoker, device_class=OTHER_CLASS)._store.change(
        OTHER_CLASS.id, lambda file: (True, None), create=CalibrationDeviceClass.of(OTHER_CLASS)
    )
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(sys, "platform", platform)

    classes = {entry.device_class_id: entry for entry in service.get_status().device_classes}
    summary = service.get_model_summary("model-a")

    current = classes[GPU_CLASS.id]
    assert (current.measurement_method, current.measurement_verified) == (method, verified)
    assert (classes[OTHER_CLASS.id].measurement_method, classes[OTHER_CLASS.id].measurement_verified) == (None, None)
    assert (summary.measurement_method, summary.measurement_verified) == (method, verified)
    assert service.get_model_summary("model-a", OTHER_CLASS.id).measurement_verified is None


def test_a_model_reset_removes_its_points_that_a_write_in_flight_brings(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window of model-a measured in model-b's run reaches the store only after model-a was reset."""
    service = _service(tmp_path, mock_invoker)
    run_b = _create(service, "model-b")
    entered, release = threading.Event(), threading.Event()
    change = CalibrationStore.change

    def held(self: CalibrationStore, *args, **kwargs):
        if threading.current_thread() is writer:
            entered.set()
            assert release.wait(timeout=10)
        return change(self, *args, **kwargs)

    monkeypatch.setattr(CalibrationStore, "change", held)
    windows = [measured_window(run_b.run_id, model_key="model-a"), measured_window(run_b.run_id)]
    writer = threading.Thread(target=service.record_windows, args=(run_b.run_id, windows))
    writer.start()
    assert entered.wait(timeout=10)
    service.reset_model("model-a")
    release.set()
    writer.join(timeout=30)

    assert not writer.is_alive()
    assert [point["model_key"] for point in json.loads(_store_path(tmp_path).read_bytes())["points"]] == ["vae-key"]


def test_a_model_reset_by_another_process_keeps_out_the_points_a_node_measured_before_it(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """Two service instances stand for two processes sharing the root."""
    service, other = _service(tmp_path, mock_invoker), _service(tmp_path, mock_invoker)
    run_b = _create(service, "model-b")
    node_start = service.model_reset_epochs(run_b.run_id)

    other.reset_model("model-a")
    windows = [measured_window(run_b.run_id, model_key="model-a"), measured_window(run_b.run_id)]
    service.record_windows(run_b.run_id, windows, node_start)
    # A node that starts after the reset keeps its points of the model.
    service.record_windows(run_b.run_id, [measured_window(run_b.run_id, model_key="model-a")])

    points = json.loads(_store_path(tmp_path).read_bytes())["points"]
    assert [point["model_key"] for point in points] == ["vae-key", "model-a"]


def test_a_model_reset_also_keeps_out_the_points_of_its_submodels_a_node_measured_before_it(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """The reset removes the windows of `<key>:vae` with the model's (`measured_models`), so the fence drops them."""
    service = _service(tmp_path, mock_invoker)
    run_b = _create(service, "model-b")
    node_start = service.model_reset_epochs(run_b.run_id)

    service.reset_model("model-a")
    windows = [measured_window(run_b.run_id, model_key="model-a:vae"), measured_window(run_b.run_id)]
    service.record_windows(run_b.run_id, windows, node_start)

    points = json.loads(_store_path(tmp_path).read_bytes())["points"]
    assert [point["model_key"] for point in points] == ["vae-key"]


def test_a_retry_stands_in_for_its_item_before_the_runner_starts_it(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """The failed item was pruned from the queue, then its retry canceled before it ran: the run did not fail."""
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    [item_id] = created.item_ids
    item = queue.dequeue()
    assert item is not None and service.admit(item, created.run_id) is None
    queue.fail_queue_item(item_id, "ValueError", "out of memory", "traceback")
    service.observe(item, created.run_id)
    queue.retry_items_by_id("default", [item_id])
    [retry] = [queued for queued in _calibration_item_ids(queue) if queued != item_id]

    queue.prune("default")
    queue.cancel_queue_item(retry)

    run = _run_status(service.get_status(), created.run_id)
    assert (run.status, run.error, run.item_ids) == ("canceled", None, [item_id, retry])


def test_a_repeat_records_the_queued_items_of_a_model_removed_meanwhile(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key's receipt names the items; only a new request needs the model."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request(key="model-removed"))
    [item_id] = _calibration_item_ids(queue)

    def removed(key: str) -> None:
        raise UnknownModelException(key)

    mock_invoker.services.model_manager.store.get_model.side_effect = removed
    repeat = _create(service, key="model-removed")

    assert repeat.item_ids == [item_id] and _calibration_item_ids(queue) == [item_id]
    [stored] = json.loads(_store_path(tmp_path).read_bytes())["runs"]
    assert (stored["run_id"], stored["queue_item_ids"]) == (repeat.run_id, [item_id])
    with pytest.raises(UnknownModelException):
        _create(service, key="another-request")


@pytest.mark.parametrize("receipt", ["retained", "collected"])
@pytest.mark.parametrize("reset", ["run", "model", "all"])
def test_a_reset_run_cannot_be_started_again_by_its_retry_key(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    reset: str,
    receipt: str,
) -> None:
    """Its items stay queued and fail at admission; repeating the request neither revives the run nor enqueues."""
    service = _service(tmp_path, mock_invoker)
    created = _create(service, key="reset-me")
    if reset == "run":
        service.reset_run(created.run_id)
    elif reset == "model":
        service.reset_model("model-a")
    else:
        service.reset_all()
    if receipt == "collected":
        _collect_receipt(queue, mock_sqlite_database, "reset-me")

    with pytest.raises(CalibrationRunNotFoundError, match="reset"):
        _create(service, key="reset-me")
    # Nor on a GPU of another class, whose file would otherwise take the run.
    with pytest.raises(CalibrationRunNotFoundError, match="reset"):
        _create(_service(tmp_path, mock_invoker, device_class=OTHER_CLASS), key="reset-me")

    assert _calibration_item_ids(queue) == created.item_ids
    assert service.get_status().device_classes[0].runs == []
    item = queue.dequeue()
    assert item is not None and item.item_id in created.item_ids
    assert "does not exist" in (service.admit(item, created.run_id) or "")


def _read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD)


@pytest.mark.parametrize("unwritable", ["root-is-a-file", "read-only-lock-file"])
def test_a_store_that_cannot_be_written_makes_calibration_unavailable(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, unwritable: str
) -> None:
    """The status says so, and a run cannot start: the two agree."""
    if unwritable == "root-is-a-file":
        root = tmp_path / "root"
        root.write_bytes(b"")
        service = _service(root, mock_invoker)
    else:
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("root writes read-only files")
        service = _service(tmp_path, mock_invoker)
        _create(service)
        lock = _store_path(tmp_path).with_name(f"{GPU_CLASS.id}.json.lock")
        _read_only(lock)
    try:
        status = service.get_status()

        assert not status.available and "cannot be written" in (status.unavailable_reason or "")
        with pytest.raises(CalibrationStoreError):
            _create(service, key="refused")
    finally:
        if unwritable != "root-is-a-file":
            os.chmod(lock, stat.S_IREAD | stat.S_IWRITE)


def test_a_repeat_enqueues_nothing_once_the_items_of_an_uncertain_admission_are_gone(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The items were queued but not recorded (a 503); the client acknowledged the key, the queue collected the
    receipt and the items left the queue before the runner saw them. Enqueuing again would run the batch twice."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request(key="uncertain"))
    [item_id] = _calibration_item_ids(queue)
    _collect_receipt(queue, mock_sqlite_database, "uncertain")
    queue.delete_queue_items_by_id([item_id])

    repeat = _create(service, key="uncertain")

    assert repeat.item_ids == [] and _calibration_item_ids(queue) == []
    [run] = service.get_status().device_classes[0].runs
    assert (run.run_id, run.status) == (repeat.run_id, "canceled")


def test_a_run_lists_the_item_its_retry_came_from(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run never recorded the item (its store failed, without a key), the runner never saw it, and the queue
    deleted it: only its retry still names it."""
    service = _service(tmp_path, mock_invoker)
    created = _create_while_recording_fails(service, monkeypatch, _request())
    [item_id] = created.item_ids
    item = queue.dequeue()
    assert item is not None
    queue.fail_queue_item(item_id, "ValueError", "out of memory", "traceback")
    queue.retry_items_by_id("default", [item_id])
    queue.delete_queue_items_by_id([item_id])
    [retry] = _calibration_item_ids(queue)

    run = _run_status(service.get_status(), created.run_id)

    assert run.item_ids == [item_id, retry]


def test_a_failed_replay_of_the_keys_receipt_keeps_the_runs_mark(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first attempt queued the batch and could not record its items, which were pruned. A repeat's read of the
    receipt raises: that attempt queued nothing, but the first may have."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request(key="replayed"))
    queue.delete_queue_items_by_id(_calibration_item_ids(queue))

    def failing_replay(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the connection dropped")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "replay_enqueue", failing_replay)
        with pytest.raises(RuntimeError):
            _create(service, key="replayed")
    _collect_receipt(queue, mock_sqlite_database, "replayed")

    repeat = _create(service, key="replayed")

    assert repeat.item_ids == [] and _calibration_item_ids(queue) == []


def test_a_receipt_the_queue_collects_once_a_repeat_read_it_does_not_let_the_batch_in_again(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The repeat reads the key's receipt, and the queue collects it before the repeat is done with it. Enqueuing
    again to replay the receipt would find none, and admit the batch a second time."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request(key="collected-meanwhile"))
    queued = _calibration_item_ids(queue)
    collected: list[str] = []

    def collected_after(read: Callable[..., object]) -> Callable[..., object]:
        def reading(*args: object, **kwargs: object) -> object:
            answer = read(*args, **kwargs)
            if answer is not None and not collected:
                collected.append(read.__name__)
                _collect_receipt(queue, mock_sqlite_database, "collected-meanwhile")
            return answer

        return reading

    for name in ("get_enqueue_receipt", "replay_enqueue"):
        monkeypatch.setattr(queue, name, collected_after(getattr(queue, name)))

    repeat = _create(service, key="collected-meanwhile")

    assert collected and repeat.item_ids == queued and _calibration_item_ids(queue) == queued


def test_a_found_run_whose_enqueue_found_no_room_is_enqueued_by_a_later_repeat(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    mock_sqlite_database: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run recorded without its items and without the mark (as a store written before the mark existed has it),
    with nothing queued: the repeat that marks it and finds the queue full clears the mark again."""
    service = _service(tmp_path, mock_invoker)
    with pytest.raises(CalibrationStoreError):
        _create_while_recording_fails(service, monkeypatch, _request((1, 2), key="unmarked"))
    queue.delete_queue_items_by_id(_calibration_item_ids(queue))
    _collect_receipt(queue, mock_sqlite_database, "unmarked")
    path = _store_path(tmp_path)
    stored = json.loads(path.read_bytes())
    del stored["runs"][0]["enqueue_attempted"]
    path.write_bytes(json.dumps(stored).encode())

    mock_invoker.services.configuration.max_queue_size = 1
    with pytest.raises(CalibrationQueueFullError):
        _create(service, values=(1, 2), key="unmarked")
    mock_invoker.services.configuration.max_queue_size = 10
    repeat = _create(service, values=(1, 2), key="unmarked")

    assert len(repeat.item_ids) == 2 and _calibration_item_ids(queue) == repeat.item_ids


def _in_thread(work) -> tuple[threading.Thread, list]:
    """Starts `work` on a thread of its own; the list receives what it returned or raised."""
    outcome: list = []

    def run() -> None:
        try:
            outcome.append(work())
        except BaseException as error:  # noqa: BLE001 - returned to the test
            outcome.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def test_a_repeat_from_another_process_waits_for_the_attempt_that_is_enqueuing(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first process recorded and marked the run and is enqueuing it. Two service instances on one root stand for
    two processes: they share nothing in memory, only the root's files and the database."""
    first, second = _service(tmp_path, mock_invoker), _service(tmp_path, mock_invoker)
    held = HeldEnqueue(monkeypatch)
    creating, created = _in_thread(lambda: _create(first, key="two-processes"))
    assert held.entered.wait(timeout=10)

    repeating, repeated = _in_thread(lambda: _create(second, key="two-processes"))
    repeating.join(timeout=0.5)
    waited = repeating.is_alive()
    held.release.set()
    creating.join(timeout=30)
    repeating.join(timeout=30)

    assert waited, f"the repeat did not wait for the attempt in flight; it answered {repeated!r}"
    assert repeated == created and len(created[0].item_ids) == 1
    assert _calibration_item_ids(queue) == created[0].item_ids


def test_a_request_from_another_process_cannot_prepare_while_the_first_attempt_records_the_run(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepared side by side, both attempts would enqueue: the one resuming after the queue collected the other's
    receipt queues the batch again, and its items replace the other's."""
    first, second = _service(tmp_path, mock_invoker), _service(tmp_path, mock_invoker)
    first_store = first._store
    entered, release = threading.Event(), threading.Event()
    change = CalibrationStore.change

    def held(self: CalibrationStore, *args, **kwargs):
        # The first change of the first process's store records the run.
        if self is first_store and not entered.is_set():
            entered.set()
            assert release.wait(timeout=10)
        return change(self, *args, **kwargs)

    monkeypatch.setattr(CalibrationStore, "change", held)
    creating, created = _in_thread(lambda: _create(first, key="side-by-side"))
    assert entered.wait(timeout=10)

    repeating, repeated = _in_thread(lambda: _create(second, key="side-by-side"))
    repeating.join(timeout=0.5)
    waited = repeating.is_alive()
    release.set()
    creating.join(timeout=30)
    repeating.join(timeout=30)

    assert waited, f"the other request prepared while the first recorded the run; it answered {repeated!r}"
    assert repeated == created and len(created[0].item_ids) == 1
    assert _calibration_item_ids(queue) == created[0].item_ids
    [stored] = json.loads(_store_path(tmp_path).read_bytes())["runs"]
    assert stored["queue_item_ids"] == created[0].item_ids


@pytest.mark.parametrize(
    ("afterwards", "outcome"),
    [
        ("completed-then-pruned", "completed"),
        ("failed-then-pruned", "failed"),
        ("cleared", "canceled"),
        ("failed-in-queue", "failed"),
    ],
)
def test_the_final_observation_follows_what_the_runner_saw_the_queue_settle(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, afterwards: str, outcome: str
) -> None:
    """The queue settled the item, which the runner saw, and pruned it before the runner's last record; or Clear Queue
    removed it before the queue settled it; or its row still exists and has the last word."""
    service = _service(tmp_path, mock_invoker)
    created = _create(service)
    item = queue.dequeue()
    assert item is not None and service.admit(item, created.run_id) is None
    finished = None
    if afterwards == "completed-then-pruned":
        finished = queue.complete_queue_item(item.item_id)
        queue.prune("default")
    elif afterwards == "failed-then-pruned":
        finished = queue.fail_queue_item(item.item_id, "ValueError", "decode failed", "traceback")
        queue.prune("default")
    elif afterwards == "cleared":
        queue.clear("default")
    else:
        queue.fail_queue_item(item.item_id, "RuntimeError", "the session ended badly", "traceback")

    service.observe(item, created.run_id, finished=finished)

    run = _run_status(service.get_status(), created.run_id)
    assert run.status == outcome
    if outcome == "failed":
        assert run.error in ("decode failed", "the session ended badly")


def test_repeats_in_one_process_leave_one_worker_waiting_for_the_file_lock(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other repeats wait on the event loop: a burst would otherwise hold a worker thread each, polling the lock."""
    service = _service(tmp_path, mock_invoker)
    held = HeldEnqueue(monkeypatch)
    count = threading.Lock()
    inside, most = [0], [0]
    creation_lock = service._store.creation_lock

    @contextmanager
    def counted(run_id: str):
        with count:
            inside[0] += 1
            most[0] = max(most[0], inside[0])
        try:
            with creation_lock(run_id):
                yield
        finally:
            with count:
                inside[0] -= 1

    monkeypatch.setattr(service._store, "creation_lock", counted)

    async def burst():
        first = asyncio.create_task(service.create_run("model-a", _request(key="burst"), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        repeats = [
            asyncio.create_task(service.create_run("model-a", _request(key="burst"), "system")) for _ in range(8)
        ]
        # Half a second, as `tests/fixtures/races.waiting` gives a change that must wait.
        await asyncio.wait(repeats, timeout=0.5)
        most_while_held = most[0]
        held.release.set()
        return most_while_held, await first, await asyncio.gather(*repeats)

    most_while_held, first, repeats = asyncio.run(burst())

    assert most_while_held == 1
    assert all(repeat == first for repeat in repeats) and _calibration_item_ids(queue) == first.item_ids


def test_an_attempts_creation_lock_never_waits_for_its_runs_creation_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A creation of an attempt's run holds the attempts' lock and then its run's: whatever the run's id, the second
    must not wait for the first. 2048 ids land on every one of the run ids' 256 lock files."""
    monkeypatch.setattr(working_memory_calibration_store, "LOCK_TIMEOUT_S", 0.2)
    store = CalibrationStore(tmp_path)

    with store.attempts_lock():
        for n in range(2048):
            with store.creation_lock(f"run-{n}"):
                pass


def test_a_model_reset_covers_its_submodels_windows(tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue) -> None:
    """A submodel's window carries its cache key (`<model>:vae`): it is the model's, both for what a reset removes and
    for what a write in flight may no longer bring."""
    service = _service(tmp_path, mock_invoker)
    run_b = _create(service, "model-b")
    service.record_windows(run_b.run_id, [measured_window(run_b.run_id, model_key="model-a:vae")])
    node_start = service.model_reset_epochs(run_b.run_id)

    removed = service.reset_model("model-a")
    service.record_windows(
        run_b.run_id,
        [measured_window(run_b.run_id, model_key="model-a:text_encoder"), measured_window(run_b.run_id)],
        node_start,
    )

    assert removed.points_removed == 1
    points = json.loads(_store_path(tmp_path).read_bytes())["points"]
    assert [point["model_key"] for point in points] == ["vae-key"]


def test_a_model_reset_preserves_distinct_records_with_cache_shaped_keys(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    run = _create(service, "model-b")
    role_shaped_key = "studio:as_text_llm"
    qwen_shaped_key = "studio:text_encoder:float32"
    service.record_windows(
        run.run_id,
        [
            measured_window(run.run_id, node_id="role_shaped", model_key=role_shaped_key),
            measured_window(run.run_id, node_id="qwen_shaped", model_key=qwen_shaped_key),
            measured_window(run.run_id, node_id="other", model_key="studio:vae"),
        ],
    )

    assert service.reset_model("studio").points_removed == 1
    assert service.reset_model(role_shaped_key).points_removed == 1
    assert service.reset_model(qwen_shaped_key).points_removed == 1


ANIMA_LLLITE_GRAPHS = (
    Path(__file__).parents[4]
    / "invokeai"
    / "frontend"
    / "web"
    / "src"
    / "features"
    / "generation"
    / "core"
    / "__snapshots__"
    / "animaLLLiteCanvasGraphs.json"
)


def test_the_models_a_compiled_graph_names_are_found_where_the_client_finds_them() -> None:
    """A graph the frontend's canvas compiler wrote: the main model, its encoder and VAE in the loader's fields and again in
    the metadata node's, and three ControlNet-LLLite adapters, beside image fields that name no model. The frontend's
    `compiledModelIdentities` test reads the same graph and expects the same keys."""
    graph = Graph.model_validate(json.loads(ANIMA_LLLITE_GRAPHS.read_text(encoding="utf-8"))["inpaint_three_adapters"])

    assert sorted({identifier.key for identifier in graph_model_identifiers(graph)}) == [
        "anima-model",
        "depth",
        "pose",
        "qwen-vae",
        "qwen3",
        "sketch",
    ]


def test_a_repeat_stating_other_identities_than_its_run_recorded_is_refused(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, mock_sqlite_database: Database
) -> None:
    """The run id does not derive from graph_models. A repeat of a keyed request whose run lost its items, recompiled
    after model-b's variant changed, names the same run and passes the check against the record; its item would fail
    at admission on what the run recorded. It is refused at once, and a repeat stating what the run recorded is not."""
    record = SimpleNamespace(
        key="model-b",
        name="Model B",
        hash="blake3:b",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.Main,
        format="diffusers",
        variant="dev",
    )
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: (
        record if key == "model-b" else SimpleNamespace(key=key, hash=f"blake3:{key}")
    )
    service = _service(tmp_path, mock_invoker)

    def compiled() -> WorkingMemoryCalibrationRequest:
        named = ModelIdentifierField(
            key="model-b", hash=record.hash, name=record.name, base=record.base, type=record.type
        )
        graph = Graph()
        graph.add_node(SDXLModelLoaderInvocation(id="loader", model=named))
        identity = {
            "hash": record.hash,
            "base": "sdxl",
            "type": "main",
            "format": record.format,
            "variant": record.variant,
        }
        return WorkingMemoryCalibrationRequest(graph=graph, graph_models={"model-b": identity}, idempotency_key="lost")

    first = asyncio.run(service.create_run("model-a", compiled(), "system"))
    # Its items left the queue unseen, and the run lost them and its mark, as a store written before the mark has it.
    queue.delete_queue_items_by_id(first.item_ids)
    _collect_receipt(queue, mock_sqlite_database, "lost")
    path = _store_path(tmp_path)
    stored = json.loads(path.read_bytes())
    stored["runs"][0].update(queue_item_ids=[], enqueue_attempted=False)
    path.write_bytes(json.dumps(stored).encode())

    record.variant = "klein_9b"
    with pytest.raises(CalibrationModelChangedError) as refused:
        asyncio.run(service.create_run("model-a", compiled(), "system"))

    assert str(refused.value) == "Model B changed after this calibration was planned (variant). Calibrate again."
    assert _calibration_item_ids(queue) == []
    record.variant = "dev"
    repeat = asyncio.run(service.create_run("model-a", compiled(), "system"))
    assert repeat.run_id == first.run_id and _calibration_item_ids(queue) == repeat.item_ids != []


def _planned_request(
    vae_key: str, dtype: str, *, standalone_vae: Optional[str] = None, send_planned: bool = True
) -> WorkingMemoryCalibrationRequest:
    """A two-item run whose case was planned for an SD decode in `dtype` with the VAE `vae_key`. Its `l2i` decodes with
    the main model `vae_key`, or with the standalone VAE `standalone_vae` when given. `send_planned=False` leaves
    `planned_decode` out, as a client before the field queued it."""
    named = ModelIdentifierField(
        key=vae_key, hash=f"blake3:{vae_key}", name=vae_key, base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    graph = Graph()
    graph.add_node(AddInvocation(id="add", a=1, b=2))
    graph.add_node(SDXLModelLoaderInvocation(id="loader", model=named))
    graph.add_node(LatentsToImageInvocation(id="l2i", fp32=dtype == "fp32"))
    identity = {"hash": named.hash, "base": "sdxl", "type": "main", "format": None, "variant": None}
    graph_models = {vae_key: identity}
    decoder = "loader"
    if standalone_vae is not None:
        vae = ModelIdentifierField(
            key=standalone_vae,
            hash=f"blake3:{standalone_vae}",
            name=standalone_vae,
            base=BaseModelType.StableDiffusionXL,
            type=ModelType.VAE,
        )
        graph.add_node(VAELoaderInvocation(id="vae", vae_model=vae))
        graph_models[standalone_vae] = {**identity, "hash": vae.hash, "type": "vae"}
        decoder = "vae"
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id=decoder, field="vae"), destination=EdgeConnection(node_id="l2i", field="vae")
        )
    )
    data = [[BatchDatum(node_path="add", field_name="a", items=[1, 2])]]
    sent = {"vae_key": vae_key, "dtype": dtype} if send_planned else None
    return WorkingMemoryCalibrationRequest(graph_models=graph_models, graph=graph, data=data, planned_decode=sent)


@pytest.fixture
def decode_service(tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch):
    """A service on a GPU with bf16 that reads the SD decode rule as the server does (`vae_dtypes` not injected), and an
    empty float16-unsafe memo."""
    monkeypatch.setattr(sd_vae_precision, "_float16_unsafe", {})
    monkeypatch.setattr(sd_vae_precision, "float16_fallback_dtype", lambda device: torch.bfloat16)
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: SimpleNamespace(
        key=key,
        hash=f"blake3:{key}",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.VAE if key == "standalone" else ModelType.Main,
        format=None,
        variant=None,
    )
    # What the loaders' dtype rules read from a CUDA device, which this machine need not have.
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", classmethod(lambda cls, device=None: torch.float16))
    monkeypatch.setattr(
        TorchDevice,
        "dtype_avoiding_float16",
        classmethod(lambda cls, dtype, device: torch.bfloat16 if dtype == torch.float16 else dtype),
    )
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device=None: torch.bfloat16))
    return _service(tmp_path, mock_invoker, vae_dtypes=None)


def _admit_both(service: WorkingMemoryCalibrationService, queue: SessionQueue, request) -> list[Optional[str]]:
    created = asyncio.run(service.create_run("sdxl", request, "system"))
    first, second = (queue.dequeue(), queue.dequeue())
    assert first is not None and second is not None
    return [service.admit(first, created.run_id), service.admit(second, created.run_id)]


def test_a_run_planned_for_fp16_is_refused_once_its_vae_overflowed_and_decodes_in_bf16(
    decode_service, queue: SessionQueue
) -> None:
    """The case was sized for fp16. Once a calibration's own decode flagged the VAE (`Float16OverflowDuringCalibration`
    marks the memo), the rest of the run would decode in bf16, about three times the reservation on MIOpen under
    Windows: its items fail at admission, as for a changed model, and the client plans again."""
    created = asyncio.run(decode_service.create_run("sdxl", _planned_request("vae", "fp16"), "system"))
    first, second = queue.dequeue(), queue.dequeue()
    assert first is not None and second is not None
    assert decode_service.admit(first, created.run_id) is None

    sd_vae_precision._float16_unsafe["vae"] = None
    refusal = decode_service.admit(second, created.run_id)

    assert refusal is not None and "Plan the calibration again" in refusal and "bf16" in refusal
    queue.complete_queue_item(first.item_id)
    decode_service.observe(first, created.run_id)
    # As the session processor settles a refused item.
    queue.fail_queue_item(second.item_id, "WorkingMemoryCalibrationError", refusal, refusal)
    decode_service.observe(second, created.run_id)
    assert _run_status(decode_service.get_status(), created.run_id).error_code == "model_changed"


def test_a_run_planned_for_fp16_is_refused_after_a_switch_to_bfloat16_and_a_restart(
    decode_service, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queue items outlive the server: `sd_vae_half_precision: bfloat16` set meanwhile makes the plain case decode in
    bf16, against a plan sized for fp16."""
    config = InvokeAIAppConfig(sd_vae_half_precision="bfloat16")
    monkeypatch.setattr(sd_vae_precision, "get_config", lambda: config)

    refusals = _admit_both(decode_service, queue, _planned_request("vae", "fp16"))

    assert all(refusal is not None and "bf16" in refusal for refusal in refusals)


def test_a_run_planned_in_the_dtype_its_vae_decodes_in_runs(decode_service, queue: SessionQueue) -> None:
    sd_vae_precision._float16_unsafe["vae"] = None

    assert _admit_both(decode_service, queue, _planned_request("vae", "bf16")) == [None, None]


@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_a_queued_run_whose_vae_moved_to_the_cpu_is_refused(
    decode_service, queue: SessionQueue, mock_invoker: Invoker, dtype: str
) -> None:
    """`cpu_only` set on the standalone VAE while the run waits: the loader decodes on the CPU, in fp32 whatever the
    case asks, and no window measures it. An fp32 case's dtype is unchanged, so the device alone refuses it."""
    store = mock_invoker.services.model_manager.store
    record = store.get_model("standalone")
    record.cpu_only = False
    registered = store.get_model.side_effect
    store.get_model.side_effect = lambda key: record if key == "standalone" else registered(key)
    request = _planned_request("sdxl", dtype, standalone_vae="standalone")
    created = asyncio.run(decode_service.create_run("sdxl", request, "system"))
    first, second = queue.dequeue(), queue.dequeue()
    assert first is not None and second is not None
    assert decode_service.admit(first, created.run_id) is None

    record.cpu_only = True
    refusal = decode_service.admit(second, created.run_id)

    assert refusal is not None and "cpu_only" in refusal and "Plan the calibration again" in refusal
    queue.complete_queue_item(first.item_id)
    decode_service.observe(first, created.run_id)
    queue.fail_queue_item(second.item_id, "WorkingMemoryCalibrationError", refusal, refusal)
    decode_service.observe(second, created.run_id)
    assert _run_status(decode_service.get_status(), created.run_id).error_code == "model_changed"


def test_a_flagged_main_model_does_not_block_a_run_that_decodes_with_another_vae(
    decode_service, queue: SessionQueue
) -> None:
    """The memo is keyed by the VAE the case decodes with, not by every model its graph names."""
    sd_vae_precision._float16_unsafe["sdxl"] = None

    assert _admit_both(decode_service, queue, _planned_request("fixed-vae", "fp16")) == [None, None]


def test_an_fp32_case_is_never_stale(decode_service, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    config = InvokeAIAppConfig(sd_vae_half_precision="bfloat16")
    monkeypatch.setattr(sd_vae_precision, "get_config", lambda: config)
    sd_vae_precision._float16_unsafe["vae"] = None

    assert _admit_both(decode_service, queue, _planned_request("vae", "fp32")) == [None, None]


def test_a_run_is_checked_against_the_vae_that_feeds_its_decoder_not_one_the_graph_merely_names(
    decode_service, queue: SessionQueue
) -> None:
    """The default VAE changed between the plan and the compiled graph: the plan named the main model's own VAE in fp16,
    and the graph decodes with a standalone VAE flagged float16-unsafe, which runs in bf16."""
    sd_vae_precision._float16_unsafe["standalone"] = None
    stale = _planned_request("sdxl", "fp16", standalone_vae="standalone")

    refusals = _admit_both(decode_service, queue, stale)

    assert all(
        refusal is not None and "Plan the calibration again" in refusal and "standalone" in refusal
        for refusal in refusals
    )
    assert _admit_both(decode_service, queue, _planned_request("sdxl", "bf16", standalone_vae="standalone")) == [
        None,
        None,
    ]


def test_a_queued_run_without_a_planned_decode_is_refused_when_it_decodes_with_an_sd_vae(
    decode_service, queue: SessionQueue
) -> None:
    """A case queued before the plan sent its dtype has none to compare, whichever VAE decodes."""
    sd_vae_precision._float16_unsafe["standalone"] = None

    refusals = _admit_both(
        decode_service, queue, _planned_request("sdxl", "fp16", standalone_vae="standalone", send_planned=False)
    )

    assert all(refusal is not None and "Plan the calibration again" in refusal for refusal in refusals)


def test_a_graph_that_decodes_in_another_dtype_than_planned_is_refused(decode_service, queue: SessionQueue) -> None:
    """The node's own `fp32` counts: a case planned for fp32 whose node does not ask for it decodes in fp16."""
    request = _planned_request("sdxl", "fp32")
    request.graph.nodes["l2i"].fp32 = False

    assert all(refusal is not None for refusal in _admit_both(decode_service, queue, request))


def _feed(request: WorkingMemoryCalibrationRequest, source: str, destination: str, field: str, node) -> None:
    """Adds `node` to the request's graph and connects its output `source` to `destination.field` by an edge."""
    request.graph.add_node(node)
    request.graph.add_edge(
        Edge(
            source=EdgeConnection(node_id=node.id, field=source),
            destination=EdgeConnection(node_id=destination, field=field),
        )
    )


def test_a_decoder_whose_fp32_arrives_by_edge_is_refused(decode_service, queue: SessionQueue) -> None:
    """The node's own `fp32` is False, but a Boolean node feeds True at run time: the graph decodes in fp32, which the
    fp16 plan did not size for."""
    request = _planned_request("sdxl", "fp16")
    _feed(request, "value", "l2i", "fp32", BooleanInvocation(id="flag", value=True))

    refusals = _admit_both(decode_service, queue, request)

    assert all(refusal is not None and "Plan the calibration again" in refusal for refusal in refusals)


@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_a_vae_loader_whose_model_arrives_by_edge_is_refused_as_an_unknown_source(
    decode_service, queue: SessionQueue, mock_invoker: Invoker, dtype: str
) -> None:
    """Which VAE decodes is not known, so neither is its dtype nor its device: an fp32 decode's dtype is known, but the
    VAE may be `cpu_only`, where no window measures it. The item is refused with the plan-again message, not failed by
    an exception while it is read."""
    store = mock_invoker.services.model_manager.store
    record = store.get_model("standalone")
    record.cpu_only = True
    registered = store.get_model.side_effect
    store.get_model.side_effect = lambda key: record if key == "standalone" else registered(key)
    request = _planned_request("sdxl", dtype, standalone_vae="standalone")
    _feed(
        request,
        "model",
        "vae",
        "vae_model",
        ModelIdentifierInvocation(id="chosen", model=request.graph.nodes["vae"].vae_model),
    )

    refusals = _admit_both(decode_service, queue, request)

    assert all(refusal is not None and "Plan the calibration again" in refusal for refusal in refusals)


def test_the_vae_behind_an_apply_seamless_node_is_the_one_that_is_checked(decode_service, queue: SessionQueue) -> None:
    """Apply Seamless passes the VAE on: the flagged main model's VAE decodes in bf16 against a plan for fp16."""
    sd_vae_precision._float16_unsafe["sdxl"] = None
    request = _planned_request("sdxl", "fp16")
    request.graph.add_node(SeamlessModeInvocation(id="seamless"))
    request.graph.edges = [e for e in request.graph.edges if e.destination.node_id != "l2i"]
    request.graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="loader", field="vae"),
            destination=EdgeConnection(node_id="seamless", field="vae"),
        )
    )
    request.graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="seamless", field="vae"),
            destination=EdgeConnection(node_id="l2i", field="vae"),
        )
    )

    refusals = _admit_both(decode_service, queue, request)

    assert all(refusal is not None and "bf16" in refusal for refusal in refusals)


def test_a_run_without_a_planned_decode_is_stored_without_the_field(
    decode_service, queue: SessionQueue, tmp_path
) -> None:
    """A version that forbids unknown fields reads the file after a downgrade: the key is written only when set."""
    plain = _create(decode_service)
    planned = asyncio.run(decode_service.create_run("sdxl", _planned_request("vae", "fp16"), "system"))

    runs = {run["run_id"]: run for run in json.loads(_store_path(tmp_path).read_bytes())["runs"]}

    assert "planned_decode" not in runs[plain.run_id]
    assert runs[planned.run_id]["planned_decode"] == {"vae_key": "vae", "dtype": "fp16"}


def test_the_service_plans_and_admits_a_flagged_vae_in_the_dtype_its_gpu_can_run(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a GPU before Ampere the fallback of a flagged VAE is float32. The plan reads the same rule admission checks
    (`sd_vae_run_dtype`), so what it plans is admitted, whichever dtype that is."""
    model = SimpleNamespace(
        key="sdxl",
        name="SDXL",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.Main,
        hash="blake3:sdxl",
        format=None,
        variant=None,
    )
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: model
    mock_invoker.services.model_manager.store.all_models.return_value = [model]
    monkeypatch.setattr(sd_vae_precision, "_float16_unsafe", {"sdxl": None})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    # What the loaders' dtype rules read from a CUDA device, which this machine need not have.
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", classmethod(lambda cls, device=None: torch.float16))
    monkeypatch.setattr(
        TorchDevice,
        "dtype_avoiding_float16",
        classmethod(lambda cls, dtype, device: torch.bfloat16 if dtype == torch.float16 else dtype),
    )
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device=None: torch.bfloat16))
    service = _service(
        tmp_path,
        mock_invoker,
        vae_dtypes=None,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: 1000 * height * width,
    )

    plan = service.get_plan("sdxl")
    case = plan.cases[0]
    request = _planned_request("sdxl", case.planned_decode.dtype)

    assert {case.line for case in plan.cases} == {"decode_fp32"}
    assert case.planned_decode.dtype == "fp32"
    assert _admit_both(service, queue, request) == [None, None]


@pytest.mark.parametrize("force_tiled", [False, True])
def test_the_sd_decode_query_fits_a_decode_where_the_plan_would_size_a_case(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, force_tiled: bool
) -> None:
    """The plan's largest case fits and the next size of its grid does not; a tiled decode always does."""
    model = SimpleNamespace(
        key="sdxl",
        name="sdxl",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.Main,
        hash="blake3:sdxl",
        format=None,
        variant=None,
    )
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: model
    mock_invoker.services.model_manager.store.all_models.return_value = [model]
    mock_invoker.services.configuration.force_tiled_decode = False
    service = _service(
        tmp_path,
        mock_invoker,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: 3000 * height * width,
        tiled_decode_reservation=lambda height, width, tile, dtype, device: 3000 * tile * tile,
    )
    largest = max(case.width for case in service.get_plan("sdxl").cases if case.line == "decode_fp16")
    mock_invoker.services.configuration.force_tiled_decode = force_tiled

    def query(width: int, height: int, tiled: bool = False):
        return service.get_sd_decode("sdxl", width=width, height=height, fp32=False, tiled=tiled, tile_size=0)

    assert query(largest, largest).fits_budget
    assert query(largest + 64, largest + 64).fits_budget is force_tiled
    assert query(largest + 64, largest + 64, tiled=True).fits_budget
    assert query(largest, largest).dtype == "fp16"
    assert service.get_sd_decode("sdxl", width=64, height=64, fp32=True, tiled=False, tile_size=0).dtype == "fp32"


def _sd_query_service(
    root: Path, invoker: Invoker, *, capacity_gib: Optional[int] = None, floor_gib: int = 0
) -> WorkingMemoryCalibrationService:
    """A service on the 24 GB card asked about SDXL decodes at 3000 bytes per pixel of the pass, with the whole card for
    its cache unless `capacity_gib` says less."""
    invoker.services.model_manager.store.get_model.side_effect = lambda key: SimpleNamespace(
        key=key, hash=f"blake3:{key}", base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    invoker.services.configuration.force_tiled_decode = False
    capacity = GPU_CLASS.total_mib * 2**20 if capacity_gib is None else capacity_gib * 2**30
    return _service(
        root,
        invoker,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: 3000 * height * width,
        tiled_decode_reservation=lambda height, width, tile, dtype, device: 3000 * tile * tile,
        device_memory=lambda device: DeviceMemory(capacity, 0, floor_gib * 2**30),
    )


def _sd_fits(service: WorkingMemoryCalibrationService, side: int, tiled: bool = False, tile_size: int = 0) -> bool:
    return service.get_sd_decode(
        "sdxl", width=side, height=side, fp32=False, tiled=tiled, tile_size=tile_size
    ).fits_budget


@pytest.mark.parametrize("forced", [False, True], ids=["the node tiles", "force_tiled_decode"])
def test_the_sd_decode_query_prices_the_pass_that_runs(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, forced: bool
) -> None:
    """11 GiB of capacity leaves a decode 10 GiB beside its VAE. With headroom a 1024 pass takes 4.4 GiB and a 1600
    pass 10.7 GiB."""
    service = _sd_query_service(tmp_path, mock_invoker, capacity_gib=11)
    assert not _sd_fits(service, 1600)
    mock_invoker.services.configuration.force_tiled_decode = forced
    tiled = not forced

    # In the VAE's own tile (1024) or a smaller one.
    assert _sd_fits(service, 1600, tiled)
    assert _sd_fits(service, 1600, tiled, tile_size=512)
    # A tile that covers the image: one pass over all of it.
    assert not _sd_fits(service, 1600, tiled, tile_size=1600)
    # A tile larger than the budget holds.
    assert not _sd_fits(service, 4096, tiled, tile_size=2048)


def test_the_sd_decode_query_counts_the_capacity_and_the_working_memory_floor(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """A 1600 pass takes 10.7 GiB with headroom: within 0.9 of the card less the VAE (20.6 GiB), not within an 11 GiB
    cache less the VAE. A floor of 21 GiB, `device_working_mem_gb`, is above that budget whatever the size."""
    assert _sd_fits(_sd_query_service(tmp_path / "whole", mock_invoker), 1600)
    assert not _sd_fits(_sd_query_service(tmp_path / "cache", mock_invoker, capacity_gib=11), 1600)
    assert not _sd_fits(_sd_query_service(tmp_path / "floor", mock_invoker, floor_gib=21), 64)


def test_the_sd_decode_query_reads_the_store_as_it_is_now(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """A window that found 12 GiB outside torch leaves a cache of 12 GiB: a 1856 decode, 14.4 GiB with headroom, fits
    before it was recorded and not after."""
    service = _sd_query_service(tmp_path, mock_invoker)
    assert _sd_fits(service, 1856)
    run_id = _create(service).run_id
    window = measured_window(run_id, estimator=VAE_SD_SPEC.id, version=VAE_SD_SPEC.version)
    outside = {"driver": _counter(13 * 2**30), "reserved": _counter(2**30)}
    service.record_windows(run_id, [window.model_copy(update=outside)])

    assert not _sd_fits(service, 1856)


@pytest.mark.parametrize(
    "setting, overflowed, fp32, dtype, fallback",
    [
        ("float16", False, False, "fp16", False),
        ("float16", True, False, "bf16", True),
        ("float16", True, True, "fp32", False),
        ("bfloat16", False, False, "bf16", False),
        ("bfloat16", True, False, "bf16", False),
    ],
    ids=[
        "configured",
        "after an overflow",
        "fp32 asked of an overflowed VAE",
        "bfloat16 configured",
        "bfloat16 configured, overflowed before",
    ],
)
def test_the_sd_decode_query_says_when_the_dtype_is_a_float16_fallback(
    decode_service,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    overflowed: bool,
    fp32: bool,
    dtype: str,
    fallback: bool,
) -> None:
    config = InvokeAIAppConfig(sd_vae_half_precision=setting)
    monkeypatch.setattr(sd_vae_precision, "get_config", lambda: config)
    if overflowed:
        sd_vae_precision._float16_unsafe["vae"] = None

    answer = decode_service.get_sd_decode("vae", width=64, height=64, fp32=fp32, tiled=False, tile_size=0)

    assert (answer.dtype, answer.float16_fallback) == (dtype, fallback)


def test_the_fallback_of_a_gpu_without_bf16_is_fp32(decode_service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sd_vae_precision, "float16_fallback_dtype", lambda device: torch.float32)
    sd_vae_precision._float16_unsafe["vae"] = None

    answer = decode_service.get_sd_decode("vae", width=64, height=64, fp32=False, tiled=False, tile_size=0)

    assert (answer.dtype, answer.float16_fallback) == ("fp32", True)


@pytest.mark.parametrize(
    "size, tile_size, priced_tile",
    [(1024, 8, 32), (1000, 1000, 992)],
    ids=["below the smallest tile", "snapped under the image"],
)
def test_the_sd_decode_query_prices_the_tile_the_node_runs_for_its_tile_size(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, size: int, tile_size: int, priced_tile: int
) -> None:
    priced: list[int] = []
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: SimpleNamespace(
        key=key, base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    mock_invoker.services.configuration.force_tiled_decode = False
    service = _service(
        tmp_path,
        mock_invoker,
        tiled_decode_reservation=lambda height, width, tile, dtype, device: priced.append(tile) or 2**30,
    )

    service.get_sd_decode("sdxl", width=size, height=size, fp32=False, tiled=True, tile_size=tile_size)

    assert priced == [priced_tile]


@pytest.mark.parametrize(
    "capacity_gib, size, tile_size, own_tile, fits",
    [
        # 3.35 GiB with the VAE's own 512 tile. Before an overflow the tile is not known: 1024 covers the image, one
        # pass, 10.43 GiB.
        (5.0, 1024, 0, 512, True),
        (5.0, 1024, 0, None, False),
        # A tile_size of 8 runs 32: 2.62 GiB, where 512 takes 3.35.
        (3.7, 1024, 8, None, True),
        (3.7, 1024, 512, None, False),
        # A tile_size of 1000 runs 992, which tiles a 1000 image: 10.014 GiB, over the 9.977 of one pass.
        (10.995, 1000, 1000, None, False),
    ],
    ids=["own tile 512", "own tile unknown", "tile_size 8", "tile_size 512", "tile_size under the image"],
)
def test_the_sd_decode_query_prices_a_bf16_tiled_decode_on_the_shipped_lines(
    tmp_path: Path,
    mock_invoker: Invoker,
    queue: SessionQueue,
    monkeypatch: pytest.MonkeyPatch,
    capacity_gib: float,
    size: int,
    tile_size: int,
    own_tile: Optional[int],
    fits: bool,
) -> None:
    """MIOpen under Windows with expandable segments. The capacity leaves a decode 1 GiB less, for its VAE; the figures
    are reservations with calibration headroom."""
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(platform_module, "_host_os", lambda: "windows")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(vae_working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    monkeypatch.setattr(sd_vae_precision, "_float16_unsafe", {} if own_tile is None else {"sdxl": own_tile})
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: SimpleNamespace(
        key=key, base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    mock_invoker.services.configuration.force_tiled_decode = True
    service = _service(
        tmp_path,
        mock_invoker,
        vae_dtypes=replace(GPU_VAE_DTYPES, sd_decode_dtype=lambda key: "bf16"),
        device_memory=lambda device: DeviceMemory(int(capacity_gib * 2**30), 0),
    )

    answer = service.get_sd_decode("sdxl", width=size, height=size, fp32=False, tiled=False, tile_size=tile_size)

    assert answer.fits_budget is fits


def test_the_sd_decode_query_refuses_a_vae_on_the_cpu_for_the_reason_admission_gives(
    decode_service, queue: SessionQueue, mock_invoker: Invoker
) -> None:
    store = mock_invoker.services.model_manager.store
    record = store.get_model("standalone")
    record.cpu_only = True
    registered = store.get_model.side_effect
    store.get_model.side_effect = lambda key: record if key == "standalone" else registered(key)

    with pytest.raises(CalibrationGraphError, match="runs on the CPU") as refused:
        decode_service.get_sd_decode("standalone", width=64, height=64, fp32=False, tiled=False, tile_size=0)
    admission = _admit_both(decode_service, queue, _planned_request("sdxl", "fp16", standalone_vae="standalone"))

    reason = str(refused.value).removeprefix("This decode cannot be measured: ").removesuffix(".")
    assert all(reason in refusal for refusal in admission)


def test_a_planned_decode_refuses_unknown_fields_like_the_other_store_models() -> None:
    with pytest.raises(ValueError, match="extra"):
        WorkingMemoryCalibrationPlannedDecode(vae_key="vae", dtype="fp16", note="x")  # type: ignore[call-arg]


def test_admission_reads_the_decode_rule_the_plan_reads(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    """Both go through the service's `vae_dtypes`: a rule that says bf16 for the VAE refuses a case planned for fp16,
    and never one planned for fp32."""
    mock_invoker.services.model_manager.store.get_model.side_effect = lambda key: SimpleNamespace(
        key=key,
        hash=f"blake3:{key}",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.Main,
        format=None,
        variant=None,
    )
    service = _service(tmp_path, mock_invoker, vae_dtypes=replace(GPU_VAE_DTYPES, sd_decode_dtype=lambda key: "bf16"))

    fp16 = _admit_both(service, queue, _planned_request("vae", "fp16"))
    fp32 = _admit_both(service, queue, _planned_request("vae", "fp32"))

    assert all(refusal is not None for refusal in fp16) and fp32 == [None, None]


def _pre_intermediate_only_run_id(queue: SessionQueue, item_id: int, model_key: str, key: str) -> str:
    """The run id the service derived before `Graph.intermediate_only` existed: its graph dump had no such key."""
    graph = queue.get_queue_item(item_id).session.graph.model_dump(mode="json", exclude={"id"})
    del graph["intermediate_only"]
    fingerprint = {"model_key": model_key, "graph": graph, "data": None}
    digest = hashlib.sha256(
        json.dumps(fingerprint, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    namespace = uuid.UUID("3c1f6a52-8d0e-4b6f-9a57-2f0d5c8e41b3")
    return str(uuid.uuid5(namespace, f"system\x00{key}\x00{digest}"))


def test_a_run_started_before_intermediate_only_is_found_again_after_its_receipt_is_collected(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue, mock_sqlite_database: Database
) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service, key="old-run")

    assert created.run_id == _pre_intermediate_only_run_id(queue, created.item_ids[0], "model-a", "old-run")

    _collect_receipt(queue, mock_sqlite_database, "old-run")

    assert _create(service, key="old-run") == created
    assert _calibration_item_ids(queue) == created.item_ids
    assert [run.run_id for run in service.get_status().device_classes[0].runs] == [created.run_id]


def test_a_request_with_intermediate_only_is_another_run(
    tmp_path: Path, mock_invoker: Invoker, queue: SessionQueue
) -> None:
    service = _service(tmp_path, mock_invoker)
    created = _create(service, key="flag")
    flagged = _request(key="flag", graph_id=None)
    flagged.graph.intermediate_only = True

    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(service.create_run("model-a", flagged, "system"))
    assert _calibration_item_ids(queue) == created.item_ids
