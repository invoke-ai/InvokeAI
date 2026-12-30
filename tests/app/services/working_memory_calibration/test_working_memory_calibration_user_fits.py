"""User fits from the calibration store: what estimates read after a session start, and the per-model summary."""

import asyncio
import builtins
import datetime
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from invokeai.app.invocations.math import AddInvocation
from invokeai.app.invocations.metadata import CoreMetadataInvocation
from invokeai.app.invocations.model import LoRACollectionLoader, LoRAField, ModelIdentifierField
from invokeai.app.invocations.sd.sdxl import SDXLModelLoaderInvocation
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records import UnknownModelException
from invokeai.app.services.model_records.missing_models import is_model_missing
from invokeai.app.services.session_queue.session_queue_common import Batch, BatchDatum
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import DatabaseUnavailableError
from invokeai.app.services.shared.database.queries.session_queue import SessionQueueQueries
from invokeai.app.services.shared.graph import Graph
from invokeai.app.services.working_memory_calibration import (
    working_memory_calibration_default as calibration_default,
)
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import (
    CalibrationAttemptBusyError,
    CalibrationAttemptConflictError,
    CalibrationAttemptInterleavedError,
    CalibrationModelChangedError,
    CalibrationStoreError,
    CalibrationStoreLockTimeoutError,
    WorkingMemoryCalibrationRequest,
)
from invokeai.app.services.working_memory_calibration.working_memory_calibration_default import (
    _ATTEMPTS_LOCK,
    ATTEMPT_IDLE_GRACE,
    DeviceMemory,
    SettingValue,
    WorkingMemoryCalibrationService,
)
from invokeai.app.services.working_memory_calibration.working_memory_calibration_plan import VaeDtypes
from invokeai.app.services.working_memory_calibration.working_memory_calibration_store import CalibrationStore
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    Flux2VariantType,
    ModelFormat,
    ModelType,
    ModelVariantType,
)
from invokeai.backend.util.vae_working_memory import VAE_FLUX2_SPEC, VAE_SD_SPEC, VAE_STRIPS_SPEC
from invokeai.backend.working_memory.coefficients import shipped_coefficients
from invokeai.backend.working_memory.fingerprint import DeviceClass, Environment
from invokeai.backend.working_memory.platform import platform_for
from invokeai.backend.working_memory.probe import CounterDelta, MeasuredWindow
from invokeai.backend.working_memory.spec import EstimatorSpec
from invokeai.backend.z_image.denoise_working_memory import Z_IMAGE_DENOISE_SPEC
from tests.fixtures.working_memory_calibration import (
    GPU,
    GPU_CLASS,
    OTHER_CLASS,
    HeldEnqueue,
    calibration_service,
    fake_environment,
    measured_window,
)

MIB = 2**20
PLATFORM = platform_for(GPU)


def _features(side: int, **extra: object) -> dict:
    return {
        "operation": "decode",
        "height": side,
        "width": side,
        "tile": None,
        "batch_size": 1,
        "dtype": "fp16",
        "vae_class": "AutoencoderKL",
        "upcast_weight_bytes": 0,
        "score_matrix_bytes": 0,
        **extra,
    }


def _window(run_id: str, side: int, demand: int, **update: object) -> MeasuredWindow:
    window = measured_window(
        run_id, model_key="model-a:vae", estimator=VAE_STRIPS_SPEC.id, version=VAE_STRIPS_SPEC.version
    )
    return window.model_copy(update={"features": _features(side), "demand_bytes": demand, **update})


def _on_the_line(run_id: str, sides: tuple[int, ...] = (512, 768, 1024)) -> list[MeasuredWindow]:
    """Windows on 900 B/px + 400 MiB, which the user line prices at 945 B/px + 420 MiB."""
    return [_window(run_id, side, 900 * side**2 + 400 * MIB) for side in sides]


def _user_bytes(side: int) -> int:
    return 945 * side**2 + 420 * MIB


def _estimate(side: int = 1024) -> int:
    return VAE_STRIPS_SPEC.estimate(_features(side), GPU).reservation_bytes


def _shipped(side: int = 1024) -> int:
    return VAE_STRIPS_SPEC.evaluate(_features(side), shipped_coefficients(VAE_STRIPS_SPEC, PLATFORM)).reservation_bytes


MODELS = {
    key: SimpleNamespace(
        key=key, name=key.upper(), hash=None, base=BaseModelType.StableDiffusionXL, type=ModelType.Main
    )
    for key in ("model-a", "model-b", "model-c")
}
"""Installed SDXL main models: on this GPU their decode runs in strips, priced on vae.strips' fp16 and fp32 lines."""


def _get_model(key: str) -> SimpleNamespace:
    if key not in MODELS:
        raise UnknownModelException(key)
    return MODELS[key]


@pytest.fixture
def queue(mock_invoker: Invoker, mock_sqlite_database: Database) -> SessionQueue:
    queue = SessionQueue(mock_sqlite_database)
    mock_invoker.services.session_queue = queue
    model_manager = MagicMock()
    model_manager.store.get_model.side_effect = _get_model
    model_manager.store.search_by_attr.return_value = list(MODELS.values())
    mock_invoker.services.model_manager = model_manager
    queue.start(mock_invoker)
    return queue


@pytest.fixture
def started(mock_invoker: Invoker, queue: SessionQueue) -> Iterator:
    """Start services on a root; each is stopped after the test, which unregisters its user-fit provider."""
    services: list[WorkingMemoryCalibrationService] = []

    def start(root: Path, **kwargs) -> WorkingMemoryCalibrationService:
        service = calibration_service(root, **kwargs)
        service.start(mock_invoker)
        # The queue's retries reach the latest one, as they reach the server's.
        mock_invoker.services.working_memory_calibration = service
        services.append(service)
        return service

    yield start
    for service in services:
        service.stop(mock_invoker)


def _create(
    service: WorkingMemoryCalibrationService,
    model_key: str = "model-a",
    *,
    running: bool = False,
    attempt_id: str | None = None,
    attempt_steps: int | None = None,
) -> str:
    """A run of `model_key`; finished (its item completed) unless `running`, so the fits take its windows."""
    graph = Graph()
    graph.add_node(AddInvocation(id="add", a=1, b=2))
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=graph, attempt_id=attempt_id, attempt_steps=attempt_steps
    )
    created = asyncio.run(service.create_run(model_key, request, "system"))
    if not running:
        _finish(service, created.item_ids)
    return created.run_id


def _finish(service: WorkingMemoryCalibrationService, item_ids: list[int]) -> None:
    for item_id in item_ids:
        service._services.session_queue.complete_queue_item(item_id)


def _environment(hard: Mapping[str, str] | None = None, soft: Mapping[str, str] | None = None):
    def environment_for(device, settings: Mapping[str, SettingValue]) -> Environment:
        env = fake_environment(device, settings)
        return Environment(hard={**env.hard, **(hard or {})}, soft={**env.soft, **(soft or {})})

    return environment_for


def test_estimates_read_a_calibration_from_the_next_session_start_on_and_drop_it_on_reset(
    tmp_path: Path, started
) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(run_id, _on_the_line(run_id))

    assert _estimate() == _shipped()
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024) and _estimate(256) == _user_bytes(256)

    # A reset takes effect at once, not at the next session start.
    service.reset_model("model-a")
    assert _estimate() == _shipped()


def test_a_plan_is_priced_with_the_store_as_it_is_now(tmp_path: Path, started) -> None:
    def reservation(estimator: str, height: int, width: int, dtype: str, device) -> int:
        return VAE_STRIPS_SPEC.estimate(_features(height, dtype=dtype), device).reservation_bytes

    def largest_fp16(service: WorkingMemoryCalibrationService) -> int:
        return max(case.width for case in service.get_plan("model-c").cases if case.line == "decode_fp16")

    service = started(tmp_path, untiled_decode_reservation=reservation)
    shipped = largest_fp16(service)
    run_id = _create(service)
    # Steeper than the shipped line, so the largest size that decodes untiled shrinks.
    service.record_windows(run_id, [_window(run_id, side, 8000 * side**2) for side in (512, 1024)])

    assert largest_fp16(service) < shipped


CARD_16GB = DeviceClass(vendor="amd", name="AMD Radeon RX 9060 XT", total_mib=16304, backend="hip", arch="gfx1200")
# Driver and torch-reserved baselines of real windows on that card (rows 0, 9, 15 and 16 of one 18-window UI attempt):
# what the process held outside torch grew from 722 MiB at the first decode to 2628 MiB at the last sizes.
RX9060XT_BASELINES = [
    (7777943552, 7021264896),
    (7608401920, 7063207936),
    (4718526464, 1962934272),
    (4718526464, 1969225728),
]


def _baseline(value: int) -> CounterDelta:
    return CounterDelta(baseline=value, peak=value, offset=0, delta=0)


def test_a_fresh_servers_plan_sizes_for_the_outside_use_its_stored_windows_recorded(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh server reads 300 MiB outside torch where the stored decode windows recorded 2755592192 bytes, so the
    cache can give 16304 MiB less those: 14340390912 bytes, below 0.9 of the card (15386384793). A calibration lock
    moves every other model out first, so only the VAE stays beside the decode: less 1 GiB for it, a reservation (1.5x
    the estimate) may take 13266649088. fp16 at 3000 B/px: 1664px needs 12460032000, 1728px 13436928000. fp32 at 6000
    B/px: 1152px needs 11943936000, 1216px 13307904000. The reading alone would have allowed 1728px and 1216px."""
    per_pixel = {"fp16": 3000, "fp32": 6000}
    idle = DeviceMemory(capacity_bytes=(16304 - 300) * MIB, outside_torch_bytes=300 * MIB)
    service = started(
        tmp_path,
        device_class=CARD_16GB,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: per_pixel[dtype] * height * width,
        device_memory=lambda device: idle,
    )
    run_id = _create(service)
    decode = measured_window(run_id, estimator=VAE_STRIPS_SPEC.id, version=VAE_STRIPS_SPEC.version)
    windows = [
        decode.model_copy(update={"driver": _baseline(driver), "reserved": _baseline(reserved)})
        for driver, reserved in RX9060XT_BASELINES
    ]
    # An invalid window says nothing about what a decode finds.
    invalid = {"driver": _baseline(16 * 2**30), "valid": False, "fit_eligible": False, "reasons": ["oom"]}
    windows.append(windows[2].model_copy(update=invalid))
    # Nor does a Z-Image forward's, whose estimator no user calibration moves, however much it found outside torch.
    forward = measured_window(
        run_id, model_key="transformer-key", estimator=Z_IMAGE_DENOISE_SPEC.id, version=Z_IMAGE_DENOISE_SPEC.version
    )
    windows.append(forward.model_copy(update={"driver": _baseline(12 * 2**30), "reserved": _baseline(2**30)}))
    service.record_windows(run_id, windows)
    reads: list[str] = []
    real_read = CalibrationStore.read
    monkeypatch.setattr(
        CalibrationStore, "read", lambda store, class_id: reads.append(class_id) or real_read(store, class_id)
    )

    plan = service.get_plan("model-c")

    assert [(case.line, case.width) for case in plan.cases] == [
        ("decode_fp16", 832),
        ("decode_fp16", 1152),
        ("decode_fp16", 1664),
        ("decode_fp32", 576),
        ("decode_fp32", 768),
        ("decode_fp32", 1152),
    ]
    # The plan sizes from the store its refresh read, and reads it no second time.
    assert reads == [CARD_16GB.id]


def test_a_first_calibration_sizes_for_the_reading_alone(tmp_path: Path, started) -> None:
    """No stored window yet: 300 MiB outside, so 16004 MiB, above 0.9 of the card; the pretile share decides."""
    per_pixel = {"fp16": 3000, "fp32": 6000}
    idle = DeviceMemory(capacity_bytes=(16304 - 300) * MIB, outside_torch_bytes=300 * MIB)
    service = started(
        tmp_path,
        device_class=CARD_16GB,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: per_pixel[dtype] * height * width,
        device_memory=lambda device: idle,
    )

    plan = service.get_plan("model-c")

    assert [case.width for case in plan.cases] == [832, 1216, 1728, 576, 832, 1216]


def test_an_unchanged_store_is_not_read_again_and_estimates_touch_no_file(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(run_id, _on_the_line(run_id))
    reads: list[str] = []
    real_read = CalibrationStore.read
    monkeypatch.setattr(
        CalibrationStore, "read", lambda store, class_id: reads.append(class_id) or real_read(store, class_id)
    )

    service.refresh_user_fits()
    service.refresh_user_fits()
    assert len(reads) == 1

    def no_io(*args, **kwargs):
        raise AssertionError("file access on the estimate path")

    monkeypatch.setattr(os, "stat", no_io)
    monkeypatch.setattr(builtins, "open", no_io)
    monkeypatch.setattr(Path, "stat", no_io)
    monkeypatch.setattr(CalibrationStore, "read", no_io)
    assert [_estimate(side) for side in (512, 1024)] == [_user_bytes(512), _user_bytes(1024)]


def test_a_hard_environment_change_falls_back_to_shipped_and_a_soft_one_keeps_the_fit(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(run_id, _on_the_line(run_id))
    service.stop(mock_invoker)

    soft = started(tmp_path, environment_for=_environment(soft={"driver": "2.0"}))
    soft.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)
    [line] = soft.get_model_summary("model-a").lines
    assert (line.state, line.changed_facts) == ("stale", ["driver"])
    soft.stop(mock_invoker)

    hard = started(tmp_path, environment_for=_environment(hard={"torch": "2.8"}))
    hard.refresh_user_fits()
    assert _estimate() == _shipped()
    [line] = hard.get_model_summary("model-a").lines
    assert (line.state, line.changed_facts) == ("unusable", ["torch"])


def test_the_summary_shows_per_line_what_was_measured_and_what_estimates_make_of_it(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    windows = _on_the_line(run_id) + [
        _window(run_id, 1024, 900 * 1024**2 + 300 * MIB),
        _window(run_id, 1024, 9 * 10**9, valid=False, fit_eligible=False, reasons=["oom"]),
        _window(run_id, 2048, 9 * 10**9, features=_features(2048, tile=512)),
    ]
    service.record_windows(run_id, windows)
    other = _create(service, "model-b")
    service.record_windows(other, [_window(other, 256, 900 * 256**2 + 400 * MIB, model_key="model-b:vae")])

    summary = service.get_model_summary("model-a")

    assert summary.excluded_windows == 2
    assert [(run.run_id, run.status, run.point_count) for run in summary.runs] == [(run_id, "completed", 6)]
    [line] = summary.lines
    assert (line.estimator, line.line, line.carrier, line.state) == (
        "vae.strips",
        "decode_fp16",
        "vae.strips",
        "in_use",
    )
    # The line is fitted on every model's windows of it, and shows them: model-b's 256px window widens the range.
    assert (line.measured_range.min_pixels, line.measured_range.max_pixels) == (256**2, 1024**2)  # type: ignore[union-attr]
    assert [(size.width, size.windows, size.measured_bytes) for size in line.sizes] == [
        (256, 1, 900 * 256**2 + 400 * MIB),
        (512, 1, 900 * 512**2 + 400 * MIB),
        (768, 1, 900 * 768**2 + 400 * MIB),
        (1024, 2, 900 * 1024**2 + 400 * MIB),
    ]
    assert [size.shipped_bytes for size in line.sizes] == [_shipped(side) for side in (256, 512, 768, 1024)]
    assert [size.user_bytes for size in line.sizes] == [_user_bytes(side) for side in (256, 512, 768, 1024)]
    assert line.own_windows == 4
    assert _measured_by(line) == [("model-a", "MODEL-A", 4), ("model-b", "MODEL-B", 1)]


def _measured_by(line) -> list[tuple[str, str | None, int]]:
    return [(entry.model_key, entry.name, entry.windows) for entry in line.measured_by]


def test_a_model_never_calibrated_sees_the_line_its_decode_shares_with_another_models(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    run_id = _create(service, "model-a")
    service.record_windows(run_id, _on_the_line(run_id))

    summary = service.get_model_summary("model-b")

    assert summary.runs == [] and summary.excluded_windows == 0
    # Only the fp16 line has windows; model-b's fp32 decode line has none and is not shown.
    [line] = summary.lines
    assert (line.line, line.state, line.own_windows) == ("decode_fp16", "in_use", 0)
    assert _measured_by(line) == [("model-a", "MODEL-A", 3)]
    assert [size.user_bytes for size in line.sizes] == [_user_bytes(side) for side in (512, 768, 1024)]


def test_after_a_reset_a_shared_line_stays_carried_by_the_other_models_windows(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    run_a = _create(service, "model-a")
    service.record_windows(run_a, _on_the_line(run_a))
    run_b = _create(service, "model-b")
    service.record_windows(
        run_b, [_window(run_b, side, 900 * side**2 + 400 * MIB, model_key="model-b:vae") for side in (512, 1024)]
    )

    service.reset_model("model-a")

    [line] = service.get_model_summary("model-a").lines
    assert (line.state, line.own_windows) == ("in_use", 0)
    assert _measured_by(line) == [("model-b", "MODEL-B", 2)]
    assert _estimate() == _user_bytes(1024)


def test_resetting_a_model_removes_every_window_the_summary_attributes_to_it(tmp_path: Path, started) -> None:
    """Model A's VAE measured inside model B's run counts for A, as a submodel key (`model-a:vae`)."""
    service = started(tmp_path)
    run_b = _create(service, "model-b")
    service.record_windows(run_b, _on_the_line(run_b))
    [line] = service.get_model_summary("model-a").lines
    assert line.own_windows == 3

    removed = service.reset_model("model-a")

    assert (removed.runs_removed, removed.points_removed) == (0, 3)
    assert service.get_model_summary("model-a").lines == []


def test_recalibrating_under_new_soft_facts_clears_stale(tmp_path: Path, started, mock_invoker: Invoker) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(run_id, _on_the_line(run_id))
    service.stop(mock_invoker)

    updated = started(tmp_path, environment_for=_environment(soft={"driver": "2.0"}))
    [line] = updated.get_model_summary("model-a").lines
    assert (line.state, line.changed_facts) == ("stale", ["driver"])

    rerun = _create(updated)
    updated.record_windows(rerun, _on_the_line(rerun, sides=(512, 1024)))

    [line] = updated.get_model_summary("model-a").lines
    assert (line.state, line.changed_facts) == ("in_use", [])
    # The older windows of the same hard environment still feed the line.
    assert line.own_windows == 5


def test_a_run_still_running_feeds_no_fit_until_the_queue_finishes_it(tmp_path: Path, started) -> None:
    """Whoever refreshes meanwhile (a plan, another item, a reset): a running attempt's windows move no estimate.
    The summary shows what the run measured so far, and the user estimates estimates really read."""
    service = started(tmp_path)
    graph = Graph()
    graph.add_node(AddInvocation(id="add", a=1, b=2))
    created = asyncio.run(
        service.create_run("model-a", WorkingMemoryCalibrationRequest(graph_models={}, graph=graph), "system")
    )
    service.record_windows(created.run_id, _on_the_line(created.run_id))

    service.refresh_user_fits()
    assert _estimate() == _shipped()
    [line] = service.get_model_summary("model-a").lines
    assert (line.state, line.own_windows, [size.windows for size in line.sizes]) == ("insufficient", 3, [1, 1, 1])
    assert line.measured_range is None and {size.user_bytes for size in line.sizes} == {None}
    assert "still measuring" in (line.problem or "")

    # Finished in the queue only: the file is unchanged, and the next refresh still notices.
    _finish(service, created.item_ids)
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)
    [line] = service.get_model_summary("model-a").lines
    assert line.state == "in_use"


def test_a_failed_run_feeds_no_fit_while_its_retry_waits_in_the_queue(tmp_path: Path, started) -> None:
    """A retry is a new item of the run's origin, which the run's record does not name until the runner admits it:
    queued behind other work, it must hold the failed run's windows back from the moment it is queued, and release
    them once it is canceled."""
    service = started(tmp_path)
    created = asyncio.run(
        service.create_run("model-a", WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph()), "system")
    )
    service.record_windows(created.run_id, _on_the_line(created.run_id))
    queue = service._services.session_queue
    [item_id] = created.item_ids
    queue.fail_queue_item(item_id, "OutOfMemoryError", "out of memory", "")
    # Failed with valid windows: the partial run feeds the fit, as every finished run does.
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)

    [retried] = queue.retry_items_by_id("default", [item_id]).retried_items
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    [line] = service.get_model_summary("model-a").lines
    assert line.state == "insufficient" and "still measuring" in (line.problem or "")

    queue.cancel_queue_item(retried.item_id)
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)


def test_an_attempt_feeds_no_fit_until_every_run_of_it_finished_and_another_finished_attempt_does(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    service = started(tmp_path)
    finished_attempt = _create(service, attempt_id="earlier", attempt_steps=1)
    service.record_windows(finished_attempt, _on_the_line(finished_attempt))
    # The running attempt measures a steeper line: were its finished first step used, estimates would move.
    first = _create(service, attempt_id="current", attempt_steps=2)
    service.record_windows(first, [_window(first, side, 3000 * side**2) for side in (512, 1024)])
    second = asyncio.run(
        service.create_run(
            "model-a",
            WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph(), attempt_id="current", attempt_steps=2),
            "system",
        )
    )

    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)

    _finish(service, second.item_ids)
    service.refresh_user_fits()
    assert _estimate() > _user_bytes(1024)


def _add_graph() -> Graph:
    graph = Graph()
    graph.add_node(AddInvocation(id="add", a=1, b=2))
    return graph


def test_an_attempt_stopped_before_it_queued_every_run_never_feeds_a_fit_and_the_summary_says_so(
    tmp_path: Path, started
) -> None:
    """Two of three planned runs, finished, whose windows alone span enough sizes to fit a line: Stop ended the attempt
    before its last step was queued, so it feeds nothing, then or later."""
    service = started(tmp_path)
    queued = [_create(service, attempt_id="stopped", attempt_steps=3) for _ in range(2)]
    for run_id in queued:
        service.record_windows(run_id, _on_the_line(run_id))

    service.refresh_user_fits()

    assert _estimate() == _shipped()
    summary = service.get_model_summary("model-a")
    assert {(run.run_id, run.attempt_steps, run.held_back) for run in summary.runs} == {
        (run_id, 3, "aborted_attempt") for run_id in queued
    }
    [line] = summary.lines
    assert line.state == "insufficient"
    assert "A stopped or interrupted calibration measured this line" in (line.problem or "")
    assert {(size.counted, size.excluded_reason) for size in line.sizes} == {(False, "aborted_attempt")}
    assert summary.excluded_windows == 6


def test_an_attempt_feeds_once_it_queued_every_planned_run_and_all_finished(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    first = _create(service, attempt_id="whole", attempt_steps=2)
    service.record_windows(first, _on_the_line(first))
    # The first step finished before the second was posted: a prefix, which feeds nothing yet.
    service.refresh_user_fits()
    assert _estimate() == _shipped()

    graph = _add_graph()
    request = WorkingMemoryCalibrationRequest(graph_models={}, graph=graph, attempt_id="whole", attempt_steps=2)
    second = asyncio.run(service.create_run("model-a", request, "system"))
    service.refresh_user_fits()
    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"running"}

    _finish(service, second.item_ids)
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {None}


def _idle(monkeypatch: pytest.MonkeyPatch, by: datetime.timedelta = ATTEMPT_IDLE_GRACE) -> None:
    """Let the service's clock run on by `by` and a second, as if the client went away between two steps."""
    clock = calibration_default._now
    monkeypatch.setattr(calibration_default, "_now", lambda: clock() + by + datetime.timedelta(seconds=1))


def _queue_attempt(service: WorkingMemoryCalibrationService, attempt_id: str, steps: int) -> list:
    """Every run of the attempt queued, as the client posts them; the first measures the line."""
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id=attempt_id, attempt_steps=steps
    )
    created = [asyncio.run(service.create_run("model-a", request, "system")) for _ in range(steps)]
    service.record_windows(created[0].run_id, _on_the_line(created[0].run_id))
    _finish(service, created[0].item_ids)
    return created


def test_an_attempt_stopped_after_it_queued_every_run_never_feeds_a_fit(tmp_path: Path, started) -> None:
    """Stop cancels the items the queue still holds: the attempt has all its runs, and still was aborted."""
    service = started(tmp_path)
    _, stopped = _queue_attempt(service, "stopped-late", 2)

    service._services.session_queue.cancel_queue_item(stopped.item_ids[0])
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}


def test_a_step_stopped_after_it_measured_a_size_aborts_its_attempt(tmp_path: Path, started) -> None:
    """Stop while a step runs: its measurement is recorded, then its item is canceled, so the run ends `partial`."""
    service = started(tmp_path)
    _, stopped = _queue_attempt(service, "stopped-mid-step", 2)
    queue = service._services.session_queue
    item = queue.get_queue_item(stopped.item_ids[0])
    assert service.admit(item, stopped.run_id) is None
    service.record_windows(stopped.run_id, [_window(stopped.run_id, 1536, 900 * 1536**2 + 400 * MIB)])
    queue.cancel_queue_item(item.item_id)
    service.observe(item, stopped.run_id)
    service.refresh_user_fits()

    summary = service.get_model_summary("model-a")
    assert {run.status for run in summary.runs} == {"completed", "partial"}
    assert _estimate() == _shipped()
    assert {run.held_back for run in summary.runs} == {"aborted_attempt"}


def test_a_cleared_queue_aborts_the_attempt_whose_step_it_removed(tmp_path: Path, started) -> None:
    """Clear Queue deletes the waiting step's row before the runner saw it: the queue no longer knows it."""
    service = started(tmp_path)
    _queue_attempt(service, "cleared", 2)

    service._services.session_queue.clear("default")
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}


def test_an_attempt_whose_largest_step_failed_still_feeds_a_fit(tmp_path: Path, started) -> None:
    """An out-of-memory error at the largest size ends a run, not the attempt: the finished sizes count."""
    service = started(tmp_path)
    _, largest = _queue_attempt(service, "oom-at-the-top", 2)

    service._services.session_queue.fail_queue_item(largest.item_ids[0], "OutOfMemoryError", "out of memory", "")
    service.refresh_user_fits()

    assert _estimate() == _user_bytes(1024)
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {None}


def test_a_canceled_run_whose_retry_completed_no_longer_aborts_its_attempt(tmp_path: Path, started) -> None:
    """A run's outcome is that of its items' latest retries (`derive_run_status`), as the runner admitted them."""
    service = started(tmp_path)
    _, stopped = _queue_attempt(service, "resumed", 2)
    queue = service._services.session_queue
    queue.cancel_queue_item(stopped.item_ids[0])
    service.refresh_user_fits()
    assert _estimate() == _shipped()

    [retried] = queue.retry_items_by_id("default", stopped.item_ids).retried_items
    retry = queue.get_queue_item(retried.item_id)
    assert service.admit(retry, stopped.run_id) is None
    queue.complete_queue_item(retry.item_id)
    service.observe(retry, stopped.run_id)
    service.refresh_user_fits()

    assert _estimate() == _user_bytes(1024)


def test_a_retry_of_a_failed_step_canceled_before_it_ran_aborts_its_attempt(tmp_path: Path, started) -> None:
    """Out of memory at the largest size, a retry, then Stop while the retry waits: the runner never saw the retry,
    which the store recorded as the queue committed it, and the run's status is canceled. The fit agrees."""
    service = started(tmp_path)
    _, largest = _queue_attempt(service, "retried-then-stopped", 2)
    queue = service._services.session_queue
    queue.fail_queue_item(largest.item_ids[0], "OutOfMemoryError", "out of memory", "")
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)

    [retried] = queue.retry_items_by_id("default", largest.item_ids).retried_items
    queue.cancel_queue_item(retried.item_id)
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    summary = service.get_model_summary("model-a")
    assert {run.run_id: run.status for run in summary.runs}[largest.run_id] == "canceled"
    assert {run.held_back for run in summary.runs} == {"aborted_attempt"}


def test_a_retry_of_a_judged_failed_step_cleared_before_the_next_refresh_aborts_its_attempt(
    tmp_path: Path, started
) -> None:
    """The failed step was judged (its outcome read from the queue, the attempt feeding the fit), then retried, and a
    queue clear deleted the retry's row before anything refreshed: no read of the queue finds the retry any more. The
    store recorded it as the queue committed it, so the attempt is aborted and its measurements leave the fit."""
    service = started(tmp_path)
    _, largest = _queue_attempt(service, "retried-then-cleared", 2)
    queue = service._services.session_queue
    queue.fail_queue_item(largest.item_ids[0], "OutOfMemoryError", "out of memory", "")
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)

    [retried] = queue.retry_items_by_id("default", largest.item_ids).retried_items
    queue.clear("default")
    service.refresh_user_fits()

    assert queue.get_queue_item_ids("default").item_ids == []
    assert _estimate() == _shipped()
    summary = service.get_model_summary("model-a")
    assert {run.held_back for run in summary.runs} == {"aborted_attempt"}
    sizes = {(size.counted, size.excluded_reason) for line in summary.lines for size in line.sizes}
    assert sizes == {(False, "aborted_attempt")}


def test_a_queue_item_id_that_now_names_another_item_is_not_taken_for_the_runs(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """A recreated or restored database numbers its items anew while the store stays: the stopped step's id now names
    a finished generation, which says nothing about the step."""
    service = started(tmp_path)
    _, stopped = _queue_attempt(service, "renumbered", 2)
    queue = service._services.session_queue
    queue.cancel_queue_item(stopped.item_ids[0])
    queue.delete_queue_item(stopped.item_ids[0])
    generation = asyncio.run(queue.enqueue_batch("default", Batch(graph=_add_graph(), origin="canvas"), prepend=False))
    [other] = generation.item_ids
    queue.complete_queue_item(other)
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    [renumbered] = [run for run in stored["runs"] if run["run_id"] == stopped.run_id]
    renumbered["queue_item_ids"] = [other]
    path.write_text(json.dumps(stored))

    started(tmp_path).refresh_user_fits()

    assert _estimate() == _shipped()


def test_a_step_with_a_failed_and_a_canceled_item_aborts_its_attempt(tmp_path: Path, started) -> None:
    """A step whose batch data makes two items: one ran out of memory, Stop canceled the other. The run shows as
    failed, yet its attempt was stopped."""
    service = started(tmp_path)
    first = _create(service, attempt_id="two-items", attempt_steps=2)
    service.record_windows(first, _on_the_line(first))
    data = [[BatchDatum(node_path="add", field_name="a", items=[1, 2])]]
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), data=data, attempt_id="two-items", attempt_steps=2
    )
    second = asyncio.run(service.create_run("model-a", request, "system"))
    queue = service._services.session_queue
    failed, stopped = second.item_ids
    queue.fail_queue_item(failed, "OutOfMemoryError", "out of memory", "")
    queue.cancel_queue_item(stopped)
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    summary = service.get_model_summary("model-a")
    assert {run.run_id: run.status for run in summary.runs}[second.run_id] == "failed"
    assert {run.held_back for run in summary.runs} == {"aborted_attempt"}


def _stored(tmp_path: Path) -> dict:
    return json.loads(next((tmp_path / "working_memory").glob("*.json")).read_bytes())


def test_removing_a_run_of_a_complete_attempt_discards_only_its_own_measurements(tmp_path: Path, started) -> None:
    """The attempt queued all three runs: removing one leaves the other two judged as part of a complete attempt."""
    service = started(tmp_path)
    _, *rest = _queue_attempt(service, "complete", 3)
    for created in rest:
        _finish(service, created.item_ids)
    service.record_windows(rest[1].run_id, [_window(rest[1].run_id, 2048, 8000 * 2048**2)])
    assert "removed_attempt_steps" not in _stored(tmp_path)

    removed = service.reset_run(rest[1].run_id)

    assert (removed.runs_removed, removed.points_removed) == (1, 1)
    assert _estimate() == _user_bytes(1024)
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {None}
    assert _stored(tmp_path)["removed_attempt_steps"] == [
        {"user_id": "system", "attempt_id": "complete", "removed": 1, "aborted": False, "attempt_steps": 3}
    ]


def test_each_reset_forgets_what_the_service_kept_of_the_runs_it_removed(tmp_path: Path, started) -> None:
    """The service keeps, for the runs it judged, which file holds each and the outcomes of their items it read from
    the queue, retries included. Those last as long as the runs: calibrating and resetting again and again leaves
    nothing behind."""
    service = started(tmp_path)
    queue = service._services.session_queue
    items: dict[str, set[int]] = {}
    for index, model_key in enumerate(("model-a", "model-a", "model-b", "model-c")):
        request = WorkingMemoryCalibrationRequest(
            graph_models={}, graph=_add_graph(), attempt_id=f"attempt-{index}", attempt_steps=1
        )
        created = asyncio.run(service.create_run(model_key, request, "system"))
        items[created.run_id] = set(created.item_ids)
        if index != 1:
            _finish(service, created.item_ids)
            continue
        # Out of memory, then a retry that completed: the store records the retry beside the item it retried.
        [item] = created.item_ids
        queue.fail_queue_item(item, "OutOfMemoryError", "out of memory", "")
        [retried] = queue.retry_items_by_id("default", [item]).retried_items
        queue.complete_queue_item(retried.item_id)
        items[created.run_id].add(retried.item_id)
    service.refresh_user_fits()

    def kept() -> tuple[set[tuple[str, int]], set[str]]:
        return set(service._item_outcomes), set(service._run_files)

    def of(*ids: str) -> tuple[set[tuple[str, int]], set[str]]:
        return {(run_id, item_id) for run_id in ids for item_id in items[run_id]}, set(ids)

    first, retried_run, third, fourth = items
    assert len(items[retried_run]) == 2 and kept() == of(*items)
    service.reset_run(retried_run)
    assert kept() == of(first, third, fourth)
    service.reset_model("model-b")
    assert kept() == of(first, fourth)
    service.reset_all()
    assert kept() == (set(), set())


def test_every_judgement_of_item_outcomes_holds_the_lock_removals_hold(tmp_path: Path, started, monkeypatch) -> None:
    """A removal drops its runs' outcomes under the fits' lock, in the same hold as its store change. Every other
    judgement of the store's items (the summary, a new attempt's check of an attempt between its steps, a retry's
    check of it, a reset's hold reasons) reads the queue under it too: none can write back an outcome of a run a
    removal just dropped, or find one dropped between checking and reading it."""
    service = started(tmp_path)
    queue = service._services.session_queue
    script = _failed(service, None)
    settled = _create(service, attempt_id="settled", attempt_steps=1)
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="between-steps", attempt_steps=2
    )
    _finish(service, asyncio.run(service.create_run("model-b", request, "other-admin")).item_ids)
    read_by_id = queue.get_queue_item_summaries_by_ids
    held: dict[str, list[bool]] = {}
    phase = ""

    def read_noting_the_lock(*args, **kwargs):
        held.setdefault(phase, []).append(service._fits_lock.locked())
        return read_by_id(*args, **kwargs)

    monkeypatch.setattr(queue, "get_queue_item_summaries_by_ids", read_noting_the_lock)
    phase = "summary"
    service._item_outcomes.clear()
    service.get_model_summary("model-a")
    phase = "attempt check"
    service._item_outcomes.clear()
    with pytest.raises(CalibrationAttemptBusyError):
        _create(service, attempt_id="next", attempt_steps=1)
    phase = "retry check"
    service._item_outcomes.clear()
    with pytest.raises(CalibrationAttemptBusyError):
        queue.retry_items_by_id("default", script.item_ids)
    phase = "reset"
    service._item_outcomes.clear()
    service.reset_run(settled)

    assert held == {"summary": [True], "attempt check": [True], "retry check": [True], "reset": [True]}


def _renumber(tmp_path: Path, run_id: str, item_ids: list[int]) -> None:
    """Record `item_ids` as the run's items, as a store kept beside a recreated database that numbered them anew."""
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    [run] = [run for run in stored["runs"] if run["run_id"] == run_id]
    run["queue_item_ids"] = item_ids
    path.write_text(json.dumps(stored))


def _off_the_line(run_id: str) -> list[MeasuredWindow]:
    return [_window(run_id, side, 1800 * side**2 + 400 * MIB) for side in (512, 768, 1024)]


def test_a_new_attempt_whose_item_id_an_old_run_recorded_counts_when_judged_after_the_old_run(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """A restored database gave the new attempt's item the id an old, finished attempt recorded. The old run is judged
    while the new one runs: its id now names another run's item, so its own item is gone. That says nothing about the
    new run, which feeds the fit once it finished."""
    service = started(tmp_path)
    old = _create(service, attempt_id="old", attempt_steps=1)
    service.record_windows(old, _off_the_line(old))
    request = WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph(), attempt_id="new", attempt_steps=1)
    new = asyncio.run(service.create_run("model-a", request, "system"))
    service.stop(mock_invoker)
    _renumber(tmp_path, old, new.item_ids)
    service = started(tmp_path)

    service.refresh_user_fits()
    assert {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}[new.run_id] == "running"
    service.record_windows(new.run_id, _on_the_line(new.run_id))
    _finish(service, new.item_ids)
    service.refresh_user_fits()

    held = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert held == {old: "aborted_attempt", new.run_id: None}
    assert _estimate() == _user_bytes(1024)


def test_an_old_run_whose_item_id_a_new_attempt_took_is_not_judged_by_the_new_item(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """As above, with both runs settled and judged in one refresh: the old run's own item is gone (canceled), however
    the new run's item with its id ended, so the old attempt never feeds the fit."""
    service = started(tmp_path)
    queue = service._services.session_queue
    old_created = asyncio.run(
        service.create_run(
            "model-a",
            WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph(), attempt_id="old", attempt_steps=1),
            "system",
        )
    )
    old = old_created.run_id
    service.record_windows(old, _off_the_line(old))
    _finish(service, old_created.item_ids)
    for item_id in old_created.item_ids:
        queue.delete_queue_item(item_id)
    new = _create(service, attempt_id="new", attempt_steps=1)
    service.record_windows(new, _on_the_line(new))
    service.stop(mock_invoker)
    _renumber(tmp_path, old, _stored_run(tmp_path, new)["queue_item_ids"])
    service = started(tmp_path)

    service.refresh_user_fits()

    held = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert held == {old: "aborted_attempt", new: None}
    assert _estimate() == _user_bytes(1024)


def test_removing_a_canceled_run_keeps_its_attempt_aborted(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    _, stopped = _queue_attempt(service, "stopped-then-removed", 2)
    service._services.session_queue.cancel_queue_item(stopped.item_ids[0])

    service.reset_run(stopped.run_id)

    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}


def test_a_reset_while_an_attempt_runs_discards_the_attempt(tmp_path: Path, started) -> None:
    """The model's runs are removed while the attempt's second step waits: the first step's measurements go with
    the reset, and the attempt, which can no longer measure every size it planned, never feeds a fit."""
    service = started(tmp_path)
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="reset-while-running", attempt_steps=3
    )
    first = asyncio.run(service.create_run("model-a", request, "system"))
    _finish(service, first.item_ids)
    second = asyncio.run(service.create_run("model-a", request, "system"))

    service.reset_model("model-a")
    third = asyncio.run(service.create_run("model-a", request, "system"))
    service.record_windows(third.run_id, _on_the_line(third.run_id))
    _finish(service, [*second.item_ids, *third.item_ids])
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    assert [run.held_back for run in service.get_model_summary("model-a").runs] == ["aborted_attempt"]


def test_a_finished_attempts_removal_record_is_dropped_once_none_of_its_runs_is_left(tmp_path: Path, started) -> None:
    """Nothing is left that the record could judge, and no later step of the finished attempt will come."""
    service = started(tmp_path)
    for created in _queue_attempt(service, "finished", 2)[1:]:
        _finish(service, created.item_ids)
    service.reset_run(service.get_model_summary("model-a").runs[0].run_id)
    assert [record["attempt_id"] for record in _stored(tmp_path)["removed_attempt_steps"]] == ["finished"]

    service.reset_model("model-a")

    assert "removed_attempt_steps" not in _stored(tmp_path)


@pytest.mark.parametrize("reset", ["run", "all"])
def test_a_later_run_of_an_attempt_a_reset_removed_while_it_ran_must_plan_the_same_steps(
    tmp_path: Path, started, reset: str
) -> None:
    """The reset left no run of the attempt, yet its later steps may still come: they must plan its count."""
    service = started(tmp_path)
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="still-posting", attempt_steps=2
    )
    waiting = asyncio.run(service.create_run("model-a", request, "system"))

    if reset == "run":
        service.reset_run(waiting.run_id)
    else:
        service.reset_all()

    assert _stored(tmp_path)["removed_attempt_steps"] == [
        {"user_id": "system", "attempt_id": "still-posting", "removed": 1, "aborted": True, "attempt_steps": 2}
    ]
    other_count = request.model_copy(update={"attempt_steps": 3})
    with pytest.raises(CalibrationAttemptConflictError):
        asyncio.run(service.create_run("model-a", other_count, "system"))
    asyncio.run(service.create_run("model-a", request, "system"))


def test_a_run_whose_items_were_never_recorded_aborts_its_attempt(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """An enqueue that raised, a lookup of its items that raised too: the run is stored with no items, and the queue
    holds none with its origin. It measured nothing, and the attempt cannot have measured every size."""
    service = started(tmp_path)
    _, lost = _queue_attempt(service, "items-lost", 2)
    service._services.session_queue.delete_queue_item(lost.item_ids[0])
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    [run] = [run for run in stored["runs"] if run["run_id"] == lost.run_id]
    run["queue_item_ids"] = []
    path.write_text(json.dumps(stored))

    started(tmp_path).refresh_user_fits()

    assert _estimate() == _shipped()


def _retry_held_after_its_check(
    monkeypatch: pytest.MonkeyPatch, service: WorkingMemoryCalibrationService, item_ids: list[int], retried: list[int]
) -> Callable[[], None]:
    """Retry `item_ids` in another thread, held once the store checked and counted it (`retries_starting`), as a retry
    whose commit is slow. The function returned lets it commit, the first time it is called, and waits for its end;
    `retried` then holds the retries' ids."""
    queue = service._services.session_queue
    checked, release = threading.Event(), threading.Event()
    starting = service.retries_starting

    def checked_then_held(sources):
        in_flight = starting(sources)
        checked.set()
        assert release.wait(10)
        return in_flight

    monkeypatch.setattr(service, "retries_starting", checked_then_held)
    retrying = threading.Thread(
        target=lambda: retried.extend(
            item.item_id for item in queue.retry_items_by_id("default", item_ids).retried_items
        )
    )
    retrying.start()
    assert checked.wait(10)

    def commit() -> None:
        if not release.is_set():
            release.set()
            retrying.join(10)
            assert not retrying.is_alive()

    return commit


def test_a_retry_committed_during_a_refresh_holds_its_attempt_back(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stopped step's retry was checked and counted before the refresh took the fits' lock, which the check takes
    too, and commits after the refresh read the queue for running items. The refresh judges the store it read: the
    count keeps the attempt out, so it feeds nothing, and no read by id can find the step ended canceled while its
    retry is queued. The next refresh finds the retry running, and the attempt feeds once it completed."""
    service = started(tmp_path)
    _, stopped = _queue_attempt(service, "retried-during-a-refresh", 2)
    queue = service._services.session_queue
    queue.cancel_queue_item(stopped.item_ids[0])
    read_running = queue.get_unfinished_origins
    retries: list[int] = []
    commit = _retry_held_after_its_check(monkeypatch, service, stopped.item_ids, retries)

    def read_then_commit(*args, **kwargs):
        origins = read_running(*args, **kwargs)
        commit()
        return origins

    monkeypatch.setattr(queue, "get_unfinished_origins", read_then_commit)
    service.refresh_user_fits()

    assert retries and _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"running"}

    retry = queue.get_queue_item(retries[0])
    assert service.admit(retry, stopped.run_id) is None
    queue.complete_queue_item(retry.item_id)
    service.observe(retry, stopped.run_id)
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)


def _settle_as_the_runner(service: WorkingMemoryCalibrationService, run_id: str, item_ids: list[int], status: str):
    """Run each item as the session runner would: admitted, finished in the queue, and observed."""
    queue = service._services.session_queue
    for item_id in item_ids:
        item = queue.get_queue_item(item_id)
        assert service.admit(item, run_id) is None
        if status == "completed":
            queue.complete_queue_item(item_id)
        else:
            queue.fail_queue_item(item_id, "OutOfMemoryError", "out of memory", "")
        service.observe(item, run_id)


def _failed_largest_step(service: WorkingMemoryCalibrationService, attempt_id: str):
    """A two-step attempt whose first step measured the line and whose largest step ran out of memory, as the runner
    saw them: complete, it feeds the fit."""
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id=attempt_id, attempt_steps=2
    )
    first, largest = (asyncio.run(service.create_run("model-a", request, "system")) for _ in range(2))
    _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    _settle_as_the_runner(service, largest.run_id, largest.item_ids, "failed")
    return largest


def test_a_retry_canceled_and_pruned_before_any_refresh_still_aborts_its_attempt_also_after_a_restart(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """Out of memory at the largest size, which the runner saw; a retry; Stop; then a prune removes every finished row
    before anything refreshed, and the server restarts. Nothing but the store knows the retry, which it recorded as the
    queue committed it: canceled."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "retried-then-pruned")
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)

    [retried] = queue.retry_items_by_id("default", largest.item_ids).retried_items
    queue.cancel_queue_item(retried.item_id)
    queue.prune("default")
    service.stop(mock_invoker)
    restarted = started(tmp_path)
    restarted.refresh_user_fits()

    assert _estimate() == _shipped()
    assert {run.held_back for run in restarted.get_model_summary("model-a").runs} == {"aborted_attempt"}


def _stored_run(tmp_path: Path, run_id: str) -> dict:
    [run] = [run for run in _stored(tmp_path)["runs"] if run["run_id"] == run_id]
    return run


def _refuse_the_record(monkeypatch: pytest.MonkeyPatch, service: WorkingMemoryCalibrationService, refusals: list):
    """Let the store refuse the count-down of a retry's record with each error of `refusals`, one per try."""
    change = service._store.change

    def refuse_the_record(device_class_id, apply, **kwargs):
        if refusals and getattr(apply, "func", None) is calibration_default._record_committed_retries:
            raise refusals.pop(0)
        return change(device_class_id, apply, **kwargs)

    monkeypatch.setattr(service._store, "change", refuse_the_record)


@pytest.mark.parametrize(
    "refusals",
    [
        [CalibrationStoreError("Cannot write the file")],
        [CalibrationStoreLockTimeoutError("Timed out waiting for the lock")] * 2,
    ],
    ids=["unwritable", "lock-timed-out-twice"],
)
def test_a_retry_the_store_could_not_record_keeps_its_attempt_out(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, refusals: list
) -> None:
    """The queue committed the retry, and recording it failed (a server stopped there leaves the same store). The
    retry is canceled and pruned unseen: no record names it, so the count left over keeps the attempt out."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "record-failed")
    _refuse_the_record(monkeypatch, service, list(refusals))

    [retried] = queue.retry_items_by_id("default", largest.item_ids).retried_items
    queue.cancel_queue_item(retried.item_id)
    queue.prune("default")
    service.refresh_user_fits()

    assert "Could not record the retries of calibration runs" in caplog.text
    run = _stored_run(tmp_path, largest.run_id)
    assert (run["retries_in_flight"], sorted(run["observed"])) == (1, [str(largest.item_ids[0])])
    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}


def test_a_record_whose_lock_timed_out_once_is_tried_again(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process held the file's lock past the timeout once: a count left over for that would keep a healthy
    attempt out for good."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "lock-timed-out-once")
    _refuse_the_record(monkeypatch, service, [CalibrationStoreLockTimeoutError("Timed out waiting for the lock")])

    [retried] = queue.retry_items_by_id("default", largest.item_ids).retried_items
    _settle_as_the_runner(service, largest.run_id, [retried.item_id], "completed")
    service.refresh_user_fits()

    run = _stored_run(tmp_path, largest.run_id)
    assert "retries_in_flight" not in run and str(retried.item_id) in run["observed"]
    assert _estimate() == _user_bytes(1024)


def test_a_retry_the_full_queue_had_no_room_for_leaves_no_count(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "queue-full")
    monkeypatch.setattr(service._services.configuration, "max_queue_size", 1)
    asyncio.run(queue.enqueue_batch("default", Batch(graph=_add_graph(), origin="canvas"), prepend=False))

    assert queue.retry_items_by_id("default", largest.item_ids).retried_items == []

    service.refresh_user_fits()
    assert "retries_in_flight" not in _stored_run(tmp_path, largest.run_id)
    assert _estimate() == _user_bytes(1024)


def test_a_retry_that_failed_before_its_insertions_ended_rolled_back_and_leaves_no_count(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "rolled-back")
    before = queue.get_queue_item_ids("default").item_ids

    def refuse(*args, **kwargs):
        raise OSError("disk I/O error")

    insert_item = SessionQueueQueries.insert_item
    monkeypatch.setattr(SessionQueueQueries, "insert_item", refuse)
    with pytest.raises(OSError):
        queue.retry_items_by_id("default", largest.item_ids)
    monkeypatch.setattr(SessionQueueQueries, "insert_item", insert_item)
    service.refresh_user_fits()

    assert queue.get_queue_item_ids("default").item_ids == before
    run = _stored_run(tmp_path, largest.run_id)
    assert "retries_in_flight" not in run and sorted(run["observed"]) == [str(largest.item_ids[0])]
    assert _estimate() == _user_bytes(1024)


def test_a_retry_whose_commit_failed_after_its_insertions_keeps_its_count(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The connection to MySQL or MariaDB is lost at the commit, which the server carried out: the retry exists, and
    nobody can say so. It is canceled and pruned unseen; the count left over keeps the attempt out."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "commit-lost")
    before = set(queue.get_queue_item_ids("default").item_ids)
    run = queue._queries.run

    def commit_then_lose_the_connection(work, *, read_only: bool = False):
        result = run(work, read_only=read_only)
        if work.__name__ == "admit":
            raise DatabaseUnavailableError("Lost connection to server during query")
        return result

    monkeypatch.setattr(queue._queries, "run", commit_then_lose_the_connection)
    with pytest.raises(DatabaseUnavailableError):
        queue.retry_items_by_id("default", largest.item_ids)
    monkeypatch.setattr(queue._queries, "run", run)
    [retry] = set(queue.get_queue_item_ids("default").item_ids) - before
    queue.cancel_queue_item(retry)
    queue.prune("default")
    service.refresh_user_fits()

    assert "failed at its commit, which may have committed" in caplog.text
    stored = _stored_run(tmp_path, largest.run_id)
    assert (stored["retries_in_flight"], sorted(stored["observed"])) == (1, [str(largest.item_ids[0])])
    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}


def test_a_store_that_cannot_count_a_retry_refuses_it(tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the count, a retry the store then failed to record could go unnoticed: the queue retries nothing."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "count-refused")
    before = queue.get_queue_item_ids("default").item_ids

    def refuse(*args, **kwargs):
        raise CalibrationStoreError("Timed out waiting for the lock")

    monkeypatch.setattr(service._store, "change", refuse)
    with pytest.raises(CalibrationStoreError):
        queue.retry_items_by_id("default", largest.item_ids)

    assert queue.get_queue_item_ids("default").item_ids == before


def test_a_retry_of_an_unrelated_item_that_reuses_a_recorded_id_is_not_the_runs(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """A recreated database gave the id the run recorded to a canvas item, which fails and is retried: its row's
    origin says it is not the run's, and its retry is not recorded."""
    service = started(tmp_path)
    queue = service._services.session_queue
    created = asyncio.run(
        service.create_run("model-a", WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph()), "system")
    )
    [canvas] = asyncio.run(
        queue.enqueue_batch("default", Batch(graph=_add_graph(), origin="canvas"), prepend=False)
    ).item_ids
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    stored["runs"][0]["queue_item_ids"] = [canvas]
    path.write_text(json.dumps(stored))
    service = started(tmp_path)
    queue.fail_queue_item(canvas, "OutOfMemoryError", "out of memory", "")

    assert queue.retry_items_by_id("default", [canvas]).retried_items

    assert _stored(tmp_path)["runs"][0]["observed"] == {}
    assert created.item_ids


def test_a_retry_of_a_retry_is_recorded_on_its_run_standing_for_the_item_it_all_started_from(
    tmp_path: Path, started
) -> None:
    """Out of memory at the largest size; its retry R1 is canceled, and retried as R2, which is canceled too; a prune
    removes every row before anything refreshed. The queue links R2 to the item it all started from, and so does the
    store."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "retried-twice")
    [first_retry] = queue.retry_items_by_id("default", largest.item_ids).retried_items
    queue.cancel_queue_item(first_retry.item_id)
    [second_retry] = queue.retry_items_by_id("default", [first_retry.item_id]).retried_items
    queue.cancel_queue_item(second_retry.item_id)
    queue.prune("default")

    service.refresh_user_fits()

    [run] = [run for run in _stored(tmp_path)["runs"] if run["run_id"] == largest.run_id]
    assert {int(key): value["retried_from_item_id"] for key, value in run["observed"].items()} == {
        largest.item_ids[0]: None,
        first_retry.item_id: largest.item_ids[0],
        second_retry.item_id: largest.item_ids[0],
    }
    assert "retries_in_flight" not in run
    assert _estimate() == _shipped()


def test_each_retry_of_a_calibration_item_is_recorded_on_its_run_as_the_queue_commits_it(
    tmp_path: Path, started
) -> None:
    """Items of two runs and a generation, retried in one call: each retry becomes an item of its own run, pending,
    standing for the item it retried, and no count is left. The generation's retry leaves the store as it is."""
    service = started(tmp_path)
    queue = service._services.session_queue
    created = [
        asyncio.run(
            service.create_run(model, WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph()), "system")
        )
        for model in ("model-a", "model-b")
    ]
    [generation] = asyncio.run(
        queue.enqueue_batch("default", Batch(graph=_add_graph(), origin="canvas"), prepend=False)
    ).item_ids
    item_ids = [run.item_ids[0] for run in created] + [generation]
    for item_id in item_ids:
        queue.fail_queue_item(item_id, "OutOfMemoryError", "out of memory", "")

    retried = {
        retry.source_item_id: retry.item_id for retry in queue.retry_items_by_id("default", item_ids).retried_items
    }

    assert len(retried) == 3
    for run in created:
        [item_id] = run.item_ids
        stored = _stored_run(tmp_path, run.run_id)
        assert "retries_in_flight" not in stored
        assert {key: {**value, "observed_at": None} for key, value in stored["observed"].items()} == {
            str(retried[item_id]): {
                "status": "pending",
                "error_message": None,
                "retried_from_item_id": item_id,
                "observed_at": None,
            }
        }


def test_a_retry_the_runner_settled_before_it_was_recorded_keeps_what_the_runner_saw(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Out of memory at the largest size; the runner takes the retry and completes it between the queue's commit and
    the store's record of it. The record must not turn it back into a pending item, which, once pruned, would read
    canceled and abort the attempt."""
    service = started(tmp_path)
    queue = service._services.session_queue
    largest = _failed_largest_step(service, "settled-first")
    committed = service.retries_committed

    def run_it_first(in_flight, retried) -> None:
        retried = list(retried)
        _settle_as_the_runner(service, largest.run_id, [retry.item_id for retry in retried], "completed")
        committed(in_flight, retried)

    monkeypatch.setattr(service, "retries_committed", run_it_first)
    queue.retry_items_by_id("default", largest.item_ids)
    queue.prune("default")
    service.refresh_user_fits()

    assert _estimate() == _user_bytes(1024)


@pytest.mark.parametrize("reset", ["run", "model", "all"])
def test_a_retry_queued_as_a_reset_takes_the_files_lock_still_stops_the_attempt(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, reset: str
) -> None:
    """The failed step's retry is queued by the time the reset reads the queue, under the file's lock: the reset finds
    the attempt running and stops it for good. Resetting the model is what the UI does. The retry was checked before
    the reset took the fits' lock, which its check takes too, and commits while the reset holds it."""
    service = started(tmp_path)
    queue = service._services.session_queue
    _, failed = _queue_attempt(service, "retried-while-reset", 2)
    queue.fail_queue_item(failed.item_ids[0], "OutOfMemoryError", "out of memory", "")
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)
    change = service._store.change
    retried: list[int] = []
    commit = _retry_held_after_its_check(monkeypatch, service, failed.item_ids, retried)

    def retry_then_change(*args, **kwargs):
        commit()
        return change(*args, **kwargs)

    monkeypatch.setattr(service._store, "change", retry_then_change)
    if reset == "run":
        service.reset_run(failed.run_id)
    elif reset == "model":
        service.reset_model("model-a")
    else:
        service.reset_all()

    assert retried and _estimate() == _shipped()
    assert _stored(tmp_path).get("removed_attempt_steps") == [
        {
            "user_id": "system",
            "attempt_id": "retried-while-reset",
            "removed": 1 if reset == "run" else 2,
            "aborted": True,
            "attempt_steps": 2,
        }
    ]


def test_two_owners_attempts_with_one_id_are_two_incomplete_attempts(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each owner posts one of two planned steps under the same attempt id: neither attempt queued both, so neither
    feeds a fit; and each owner's count is its own."""
    service = started(tmp_path)
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="shared-id", attempt_steps=2
    )
    for owner in ("system", "other-admin"):
        created = asyncio.run(service.create_run("model-a", request, owner))
        service.record_windows(created.run_id, _on_the_line(created.run_id))
        _finish(service, created.item_ids)
        # The other owner's attempt may start once this one went idle between its steps.
        _idle(monkeypatch)

    service.refresh_user_fits()

    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}
    asyncio.run(service.create_run("model-a", request.model_copy(update={"attempt_steps": 3}), "third-admin"))


@pytest.mark.parametrize(
    "change, refusal",
    [
        ("hash", "MODEL-A changed after this calibration was planned (hash). Calibrate again."),
        ("base", "MODEL-A changed after this calibration was planned (base). Calibrate again."),
        ("removed", "Model model-a was removed after this calibration was planned. Calibrate again."),
        ("format", "MODEL-A changed after this calibration was planned (format). Calibrate again."),
        ("variant", "MODEL-A changed after this calibration was planned (variant). Calibrate again."),
    ],
)
def test_an_item_whose_model_changed_after_planning_fails_at_admission_with_its_code(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, change: str, refusal: str
) -> None:
    """The record changed while the calibration waited in the queue: the item would measure another model than the
    run was planned with, so it fails before any node runs, and the run's status says why in a code."""
    service = started(tmp_path)
    queue = service._services.session_queue
    created = asyncio.run(
        service.create_run("model-a", WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph()), "system")
    )
    if change == "removed":
        monkeypatch.delitem(MODELS, "model-a")
    elif change == "hash":
        monkeypatch.setattr(MODELS["model-a"], "hash", "blake3:reinstalled")
    elif change == "base":
        monkeypatch.setattr(MODELS["model-a"], "base", BaseModelType.StableDiffusion1)
    else:
        # A model without a format or variant passes as it is (every other test); one set since does not.
        monkeypatch.setattr(
            MODELS["model-a"], change, "gguf_quantized" if change == "format" else "klein_9b", raising=False
        )
    item = queue.get_queue_item(created.item_ids[0])

    assert service.admit(item, created.run_id) == refusal

    # As the runner fails it, and records what the queue then holds.
    queue.fail_queue_item(item.item_id, "WorkingMemoryCalibrationError", refusal, refusal)
    service.observe(item, created.run_id)
    [run] = service.get_status().device_classes[0].runs
    assert (run.status, run.error, run.error_code) == ("failed", refusal, "model_changed")


def test_a_model_changed_between_steps_aborts_its_attempt(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 1 measured the model; then it was reinstalled (a new hash) while steps 2 and 3 waited, and they fail at
    admission. Unlike an out-of-memory failure, that interrupts the attempt: step 1's windows feed no fit."""
    service = started(tmp_path)
    queue = service._services.session_queue
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="reinstalled", attempt_steps=3
    )
    first, *later = [asyncio.run(service.create_run("model-a", request, "system")) for _ in range(3)]
    _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    monkeypatch.setattr(MODELS["model-a"], "hash", "blake3:reinstalled")

    for step in later:
        item = queue.get_queue_item(step.item_ids[0])
        refusal = service.admit(item, step.run_id)
        assert refusal == "MODEL-A changed after this calibration was planned (hash). Calibrate again."
        queue.fail_queue_item(item.item_id, "WorkingMemoryCalibrationError", refusal, refusal)
    service.refresh_user_fits()

    assert _estimate() == _shipped()
    assert {run.held_back for run in service.get_model_summary("model-a").runs} == {"aborted_attempt"}


def test_a_later_step_that_would_measure_another_version_of_the_model_is_refused(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client posts each step once the last one finished. The model was reinstalled in between: the next step
    would measure another model than the first did, so it is refused, and the attempt, short of a step, never feeds."""
    service = started(tmp_path)
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="posted-late", attempt_steps=2
    )
    first = asyncio.run(service.create_run("model-a", request, "system"))
    _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    monkeypatch.setattr(MODELS["model-a"], "hash", "blake3:reinstalled")

    with pytest.raises(CalibrationModelChangedError) as refused:
        asyncio.run(service.create_run("model-a", request, "system"))

    assert str(refused.value) == "MODEL-A changed after this calibration was planned (hash). Calibrate again."
    assert _estimate() == _shipped()
    # Another attempt of the model as it is now measures it afresh.
    other = request.model_copy(update={"attempt_id": "afresh", "attempt_steps": 1})
    asyncio.run(service.create_run("model-a", other, "system"))


def _compiled_naming_model_b(field: str = "loader", **fields: Any) -> WorkingMemoryCalibrationRequest:
    """A request whose graph names model-b as a client compiles it now, over its record: in the graph's identifier, as
    a loader's model or as a LoRA in a collection, and in graph_models."""
    record = MODELS["model-b"]
    named = ModelIdentifierField(key="model-b", hash=record.hash, name="MODEL-B", base=record.base, type=record.type)
    graph = _add_graph()
    if field == "loader":
        graph.add_node(SDXLModelLoaderInvocation(id="loader", model=named))
    else:
        graph.add_node(LoRACollectionLoader(id="loras", loras=[LoRAField(lora=named, weight=1.0)]))
    compiled = {
        "hash": record.hash,
        "base": record.base.value,
        "type": record.type.value,
        "format": getattr(record, "format", None),
        "variant": getattr(record, "variant", None),
    }
    return WorkingMemoryCalibrationRequest(graph=graph, graph_models={"model-b": compiled}, **fields)


def _planned_model_b(monkeypatch: pytest.MonkeyPatch) -> None:
    """model-b as installed when the client compiles: a variant, a diffusers folder."""
    monkeypatch.setattr(MODELS["model-b"], "hash", "blake3:planned")
    monkeypatch.setattr(MODELS["model-b"], "variant", "dev", raising=False)
    monkeypatch.setattr(MODELS["model-b"], "format", "diffusers", raising=False)


_CHANGED_FACTS = {
    "hash": "blake3:reinstalled",
    "base": BaseModelType.StableDiffusion1,
    "type": ModelType.LoRA,
    "format": "gguf_quantized",
    "variant": "klein_9b",
}
"""What an administrator's edit or reinstall changes model-b's record to, per fact."""


@pytest.mark.parametrize("fact", list(_CHANGED_FACTS))
def test_a_model_that_changed_between_compiling_the_graph_and_posting_it_is_refused(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, fact: str
) -> None:
    """The client compiled the graph over model-b's record, which changed before the request arrived: the run would
    measure another configuration than the one compiled, so it is refused and nothing is queued or recorded."""
    service = started(tmp_path)
    _planned_model_b(monkeypatch)
    request = _compiled_naming_model_b()
    monkeypatch.setattr(MODELS["model-b"], fact, _CHANGED_FACTS[fact])

    with pytest.raises(CalibrationModelChangedError) as refused:
        asyncio.run(service.create_run("model-a", request, "system"))

    assert str(refused.value) == f"MODEL-B changed after this calibration was planned ({fact}). Calibrate again."
    assert service._services.session_queue.get_queue_item_ids("default").item_ids == []
    assert [run for device_class in service.get_status().device_classes for run in device_class.runs] == []


def test_a_graph_compiled_over_the_records_as_they_are_is_accepted_and_records_what_was_compiled(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model without a variant compiles to null, which a record that still has none matches."""
    service = started(tmp_path)
    monkeypatch.setattr(MODELS["model-b"], "hash", "blake3:planned")
    monkeypatch.setattr(MODELS["model-b"], "format", "checkpoint", raising=False)

    created = asyncio.run(service.create_run("model-a", _compiled_naming_model_b(), "system"))

    [run] = _stored(tmp_path)["runs"]
    assert run["run_id"] == created.run_id
    assert run["graph_models"] == {
        "model-b": {"hash": "blake3:planned", "base": "sdxl", "type": "main", "format": "checkpoint", "variant": None}
    }


def test_a_model_only_an_untyped_field_names_is_stated_and_compared(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A metadata node's extra field holds a model as a plain mapping, which a client cannot tell from a typed model
    field in the graph's JSON: it counts as a model the graph names."""
    service = started(tmp_path)
    _planned_model_b(monkeypatch)
    graph = _add_graph()
    named = {"key": "model-b", "hash": "blake3:planned", "name": "MODEL-B", "base": "sdxl", "type": "main"}
    graph.add_node(CoreMetadataInvocation(id="metadata", t5_encoder=named))
    compiled = {"hash": "blake3:planned", "base": "sdxl", "type": "main", "format": "diffusers", "variant": "dev"}

    with pytest.raises(ValidationError, match="the graph names model-b, which graph_models lacks"):
        WorkingMemoryCalibrationRequest(graph=graph, graph_models={})
    request = WorkingMemoryCalibrationRequest(graph=graph, graph_models={"model-b": compiled})
    monkeypatch.setattr(MODELS["model-b"], "variant", "klein_9b")

    with pytest.raises(CalibrationModelChangedError, match=r"\(variant\)"):
        asyncio.run(service.create_run("model-a", request, "system"))


@pytest.mark.parametrize("change", ["variant", "format"])
def test_an_item_whose_component_model_changed_variant_or_format_fails_at_admission(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """The graph's identifiers carry no variant or format: the run recorded them for model-b as it was compiled."""
    service = started(tmp_path)
    _planned_model_b(monkeypatch)
    created = asyncio.run(service.create_run("model-a", _compiled_naming_model_b(), "system"))
    monkeypatch.setattr(MODELS["model-b"], change, _CHANGED_FACTS[change])
    item = service._services.session_queue.get_queue_item(created.item_ids[0])

    assert service.admit(item, created.run_id) == (
        f"MODEL-B changed after this calibration was planned ({change}). Calibrate again."
    )


def test_a_component_recorded_without_a_hash_is_admitted_on_the_rest_of_its_identity(
    tmp_path: Path, started, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs stored before graph_models recorded hashes: their items are admitted while the rest of the identity holds,
    and refused once it changed."""
    service = started(tmp_path)
    _planned_model_b(monkeypatch)
    created = asyncio.run(service.create_run("model-a", _compiled_naming_model_b(), "system"))
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    del stored["runs"][0]["graph_models"]["model-b"]["hash"]
    path.write_text(json.dumps(stored))
    restarted = started(tmp_path)
    item = restarted._services.session_queue.get_queue_item(created.item_ids[0])

    assert restarted.admit(item, created.run_id) is None
    monkeypatch.setattr(MODELS["model-b"], "variant", "klein_9b")
    assert restarted.admit(item, created.run_id) == (
        "MODEL-B changed after this calibration was planned (variant). Calibrate again."
    )


def test_a_later_step_whose_model_changed_variant_is_refused(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 1 measured model-a as FLUX.2 [dev]; the record now says Klein 9B: step 2 would measure another model."""
    service = started(tmp_path)
    monkeypatch.setattr(MODELS["model-a"], "variant", "dev", raising=False)
    request = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="variant-changed", attempt_steps=2
    )
    first = asyncio.run(service.create_run("model-a", request, "system"))
    _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    monkeypatch.setattr(MODELS["model-a"], "variant", "klein_9b")

    with pytest.raises(CalibrationModelChangedError, match=r"\(variant\)"):
        asyncio.run(service.create_run("model-a", request, "system"))


@pytest.mark.parametrize("field", ["loader", "lora-collection"])
def test_an_item_whose_component_model_changed_after_planning_fails_at_admission(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """The run calibrates model-a, and its graph loads model-b too, which was reinstalled while the item waited."""
    service = started(tmp_path)
    monkeypatch.setattr(MODELS["model-b"], "hash", "blake3:planned")
    created = asyncio.run(service.create_run("model-a", _compiled_naming_model_b(field), "system"))
    monkeypatch.setattr(MODELS["model-b"], "hash", "blake3:reinstalled")
    queue = service._services.session_queue
    item = queue.get_queue_item(created.item_ids[0])

    refusal = service.admit(item, created.run_id)

    assert refusal == "MODEL-B changed after this calibration was planned (hash). Calibrate again."
    queue.fail_queue_item(item.item_id, "WorkingMemoryCalibrationError", refusal, refusal)
    [run] = service.get_status().device_classes[0].runs
    assert (run.status, run.error_code) == ("failed", "model_changed")


def _step(service: WorkingMemoryCalibrationService, attempt_id: Optional[str], owner: str = "system"):
    """One step of a two-step attempt (or a run without one), queued and run to completion by the runner."""
    request = WorkingMemoryCalibrationRequest(
        graph=_add_graph(), graph_models={}, attempt_id=attempt_id, attempt_steps=2 if attempt_id is not None else None
    )
    created = asyncio.run(service.create_run("model-a", request, owner))
    _settle_as_the_runner(service, created.run_id, created.item_ids, "completed")
    return created


def test_a_calibration_between_two_steps_of_an_attempt_refuses_its_next_step(tmp_path: Path, started) -> None:
    """The reviewer's sequence: A's first step finishes, another calibration (an API client's run without an attempt,
    which no attempt blocks) runs to completion, and A's next step is refused: it would measure the GPU after that
    calibration. A stays short and never feeds."""
    service = started(tmp_path)
    first = _step(service, "tab-a")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    _step(service, None)

    with pytest.raises(CalibrationAttemptInterleavedError) as refused:
        asyncio.run(
            service.create_run(
                "model-a",
                WorkingMemoryCalibrationRequest(
                    graph_models={}, graph=_add_graph(), attempt_id="tab-a", attempt_steps=2
                ),
                "system",
            )
        )

    assert (refused.value.code, str(refused.value)) == (
        "calibration_interleaved",
        "Another calibration ran on this GPU after this calibration started, so its measurements can no longer be "
        "combined. Calibrate again.",
    )
    service.refresh_user_fits()
    assert _estimate() == _shipped()
    runs = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert runs[first.run_id] == "aborted_attempt"


@pytest.mark.parametrize("other_status", ["completed", "running"])
def test_a_retry_after_another_attempt_started_is_refused(tmp_path: Path, started, other_status: str) -> None:
    service = started(tmp_path)
    queue = service._services.session_queue
    request_a = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="tab-a", attempt_steps=2
    )
    failed = asyncio.run(service.create_run("model-a", request_a, "system"))
    _settle_as_the_runner(service, failed.run_id, failed.item_ids, "failed")

    request_b = WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id="tab-b", attempt_steps=2
    )
    other = asyncio.run(service.create_run("model-a", request_b, "system"))
    if other_status == "completed":
        _settle_as_the_runner(service, other.run_id, other.item_ids, "completed")

    before = queue.get_queue_item_ids("default").item_ids
    with pytest.raises(CalibrationAttemptInterleavedError):
        queue.retry_items_by_id("default", failed.item_ids)

    assert queue.get_queue_item_ids("default").item_ids == before
    failed_record = _stored_run(tmp_path, failed.run_id)
    assert failed_record.get("retries_in_flight", 0) == 0


def _failed(
    service: WorkingMemoryCalibrationService,
    attempt_id: Optional[str],
    owner: str = "system",
    steps: int = 2,
    *,
    model_key: str = "model-a",
):
    """One run (a step of an attempt, or a run without one) whose item ran out of memory, as the runner saw it."""
    request = WorkingMemoryCalibrationRequest(
        graph_models={},
        graph=_add_graph(),
        attempt_id=attempt_id,
        attempt_steps=steps if attempt_id is not None else None,
    )
    created = asyncio.run(service.create_run(model_key, request, owner))
    _settle_as_the_runner(service, created.run_id, created.item_ids, "failed")
    return created


def _unchanged_by_a_refused_retry(tmp_path: Path, queue: SessionQueue, before: list[int], *runs) -> None:
    assert queue.get_queue_item_ids("default").item_ids == before
    for created in runs:
        assert "retries_in_flight" not in _stored_run(tmp_path, created.run_id)


@pytest.mark.parametrize("between", ["running", "between steps"])
def test_a_retry_of_a_run_without_an_attempt_between_another_attempts_steps_is_refused(
    tmp_path: Path, started, between: str
) -> None:
    """A script's run failed before A started. Retrying it while A runs, or is between its steps, would measure
    between A's steps without cutting A off as a new run would: refused, also for A's own owner. Once A finished, the
    retry is admitted."""
    service = started(tmp_path)
    queue = service._services.session_queue
    script = _failed(service, None)
    first = asyncio.run(service.create_run("model-a", _steps("tab-a", 2), "system"))
    if between == "between steps":
        _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    before = queue.get_queue_item_ids("default").item_ids

    with pytest.raises(CalibrationAttemptBusyError) as refused:
        queue.retry_items_by_id("default", script.item_ids)

    assert refused.value.code == "calibration_running"
    _unchanged_by_a_refused_retry(tmp_path, queue, before, script, first)
    if between == "running":
        _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    _step(service, "tab-a")
    assert [retry.source_item_id for retry in queue.retry_items_by_id("default", script.item_ids).retried_items] == (
        script.item_ids
    )


@pytest.mark.parametrize("first", ["the script's retry", "the attempt's retry"])
def test_a_script_retry_between_a_failed_last_step_and_its_retry(tmp_path: Path, started, first: str) -> None:
    """A script's run failed; then A ran, its first step measured the line and its last step ran out of memory. A is
    complete, so not open: the script's run may be retried, and its retry measures the GPU after A's steps. A's last
    step's retry would then measure after it: refused, and A feeds only what it measured before. Retried first, A's
    step runs while the script's retry is refused; once it finished, the script's run may be retried."""
    service = started(tmp_path)
    queue = service._services.session_queue
    script = _failed(service, None)
    largest = _failed_largest_step(service, "tab-a")

    if first == "the script's retry":
        [script_retry] = queue.retry_items_by_id("default", script.item_ids).retried_items
        before = queue.get_queue_item_ids("default").item_ids
        with pytest.raises(CalibrationAttemptInterleavedError) as refused:
            queue.retry_items_by_id("default", largest.item_ids)
        assert refused.value.code == "calibration_interleaved"
        _unchanged_by_a_refused_retry(tmp_path, queue, before, largest)
        _settle_as_the_runner(service, script.run_id, [script_retry.item_id], "completed")
    else:
        [step_retry] = queue.retry_items_by_id("default", largest.item_ids).retried_items
        before = queue.get_queue_item_ids("default").item_ids
        with pytest.raises(CalibrationAttemptBusyError):
            queue.retry_items_by_id("default", script.item_ids)
        _unchanged_by_a_refused_retry(tmp_path, queue, before, script)
        _settle_as_the_runner(service, largest.run_id, [step_retry.item_id], "failed")
        assert len(queue.retry_items_by_id("default", script.item_ids).retried_items) == 1
    service.refresh_user_fits()

    assert _estimate() == _user_bytes(1024)
    assert {run.held_back for run in service.get_model_summary("model-a").runs if run.run_id != script.run_id} == {None}


def test_a_script_retry_past_an_idle_attempts_grace_refuses_its_next_step(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's client went away after its first step. Past `ATTEMPT_IDLE_GRACE` a script's run may be retried; A's next
    step, posted after all, would measure after the retry: refused, as after a script's new run, and A never feeds."""
    service = started(tmp_path)
    queue = service._services.session_queue
    script = _failed(service, None)
    first = _step(service, "tab-a")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    _idle(monkeypatch)

    assert len(queue.retry_items_by_id("default", script.item_ids).retried_items) == 1
    assert "retried_at" in _stored_run(tmp_path, script.run_id)
    with pytest.raises(CalibrationAttemptInterleavedError):
        _step(service, "tab-a")
    service.refresh_user_fits()
    runs = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert runs[first.run_id] == "aborted_attempt"


def test_a_retry_while_another_attempt_runs_is_refused_though_it_started_before_on_the_clock(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wall clock stepped back before B was created: A's first step looks created after B, so nothing cut A off.
    B's item still waits in the queue, and A's retry would measure around it: refused as B runs (`_attempt_blocks`)."""
    service = started(tmp_path)
    queue = service._services.session_queue
    failed = _failed(service, "tab-a")
    clock = calibration_default._now
    monkeypatch.setattr(calibration_default, "_now", lambda: clock() - datetime.timedelta(hours=1))
    running = asyncio.run(service.create_run("model-a", _steps("tab-b", 2), "system"))
    monkeypatch.setattr(calibration_default, "_now", clock)
    before = queue.get_queue_item_ids("default").item_ids

    with pytest.raises(CalibrationAttemptBusyError) as refused:
        queue.retry_items_by_id("default", failed.item_ids)

    assert str(refused.value) == (
        "Another calibration is still running on this GPU, and this item would measure in the middle of it. Retry it "
        "once that calibration has finished, or stop it."
    )
    _unchanged_by_a_refused_retry(tmp_path, queue, before, failed, running)


def test_a_retry_count_left_over_blocks_neither_a_retry_nor_another_attempt(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's retry was committed and its record failed: the count stays on A's run for good, keeping A out of every
    fit. It must not hold the device class too: A's item can be retried again, and another administrator's attempt
    may start once nothing of A runs."""
    service = started(tmp_path)
    queue = service._services.session_queue
    failed = _failed(service, "tab-a", steps=1)
    _refuse_the_record(monkeypatch, service, [CalibrationStoreError("Cannot write the file")])
    [lost] = queue.retry_items_by_id("default", failed.item_ids).retried_items
    queue.cancel_queue_item(lost.item_id)
    assert _stored_run(tmp_path, failed.run_id)["retries_in_flight"] == 1

    [again] = queue.retry_items_by_id("default", failed.item_ids).retried_items
    queue.cancel_queue_item(again.item_id)
    _step(service, "tab-b", "other-admin")

    assert _stored_run(tmp_path, failed.run_id)["retries_in_flight"] == 1
    service.refresh_user_fits()
    held = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert held[failed.run_id] == "aborted_attempt"


@pytest.mark.parametrize("order", ["script first", "attempt first"])
def test_a_bulk_retry_is_refused_when_any_of_its_runs_is_cut_off(tmp_path: Path, started, order: str) -> None:
    """The script's run, before A, may be retried on its own; A's step was cut off by a later run. Retried together,
    in either order, the queue retries neither."""
    service = started(tmp_path)
    queue = service._services.session_queue
    script = _failed(service, None)
    cut_off = _failed(service, "tab-a")
    _step(service, None)
    item_ids = script.item_ids + cut_off.item_ids
    before = queue.get_queue_item_ids("default").item_ids

    with pytest.raises(CalibrationAttemptInterleavedError):
        queue.retry_items_by_id("default", item_ids if order == "script first" else item_ids[::-1])

    _unchanged_by_a_refused_retry(tmp_path, queue, before, script, cut_off)
    assert len(queue.retry_items_by_id("default", script.item_ids).retried_items) == 1


@pytest.mark.parametrize("failure", ["refused", "unexpected"])
def test_a_retry_refused_on_one_device_class_counts_nothing_on_another(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A bulk retry of runs on two device classes' files: the first file counted its run before the second refused
    (a cut-off attempt) or failed (any error): the first count is taken back, and nothing is retried."""
    counted_class, failing_class = sorted([GPU_CLASS, OTHER_CLASS], key=lambda device_class: device_class.id)
    counted_service = started(tmp_path, device_class=counted_class)
    counted = _failed(counted_service, "tab-a")
    failing_service = started(tmp_path, device_class=failing_class)
    failing = _failed(failing_service, "tab-b")
    if failure == "refused":
        _step(failing_service, None)
    else:
        change = failing_service._store.change

        def fail_on_the_second_file(device_class_id, apply, **kwargs):
            if device_class_id == failing_class.id:
                raise RuntimeError("unexpected")
            return change(device_class_id, apply, **kwargs)

        monkeypatch.setattr(failing_service._store, "change", fail_on_the_second_file)
    queue = failing_service._services.session_queue
    before = queue.get_queue_item_ids("default").item_ids

    with pytest.raises(CalibrationAttemptInterleavedError if failure == "refused" else RuntimeError):
        queue.retry_items_by_id("default", counted.item_ids + failing.item_ids)

    _unchanged_by_a_refused_retry(tmp_path, queue, before)
    for device_class in (counted_class, failing_class):
        stored = json.loads((tmp_path / "working_memory" / f"{device_class.id}.json").read_bytes())
        assert [run.get("retries_in_flight", 0) for run in stored["runs"]] == [0] * len(stored["runs"])


@pytest.mark.parametrize("b_starts", ["at the check", "at the commit"])
def test_no_attempt_starts_between_a_retrys_check_and_its_commit(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, b_starts: str
) -> None:
    """A's one-step attempt failed, and nothing runs: its retry passes the check. Before the queue commits it, another
    administrator starts B, whose check would find nothing running yet: inside the check, or once it returned, as the
    queue begins the commit (`admit`). The retry holds the attempts' lock from its check through its commit: B waits
    for it, then finds A's retry queued and is refused. Were the lock given back after the check, B would start at the
    commit and A's retry would commit after it, between B's steps."""
    service = started(tmp_path)
    queue = service._services.session_queue
    failed = _failed(service, "tab-a", steps=1)
    lock = service._file_lock
    arrived = threading.Event()

    @asynccontextmanager
    async def watched(name: str, os_lock):
        if name == _ATTEMPTS_LOCK:
            arrived.set()
        async with lock(name, os_lock):
            yield

    monkeypatch.setattr(service, "_file_lock", watched)
    outcome: list = []

    def start_b() -> None:
        try:
            outcome.append(asyncio.run(service.create_run("model-a", _steps("tab-b", 2), "other-admin")))
        except Exception as error:
            outcome.append(error)

    other = threading.Thread(target=start_b)

    def b_starts_now() -> None:
        other.start()
        assert arrived.wait(10)
        # Time for B to pass the retry, were nothing to hold it.
        other.join(timeout=0.5)

    if b_starts == "at the check":
        checked = service.retries_starting

        def checked_then_b_starts(sources):
            in_flight = checked(sources)
            b_starts_now()
            return in_flight

        monkeypatch.setattr(service, "retries_starting", checked_then_b_starts)
    else:
        run = queue._queries.run

        def b_starts_then_commit(work, *, read_only: bool = False):
            # The retry's commit; B's own enqueue, once B started, runs a work of that name too.
            if work.__name__ == "admit" and other.ident is None:
                b_starts_now()
            return run(work, read_only=read_only)

        monkeypatch.setattr(queue._queries, "run", b_starts_then_commit)
    [retried] = queue.retry_items_by_id("default", failed.item_ids).retried_items
    other.join(timeout=10)

    [refused] = outcome
    assert isinstance(refused, CalibrationAttemptBusyError), refused
    assert sorted(queue.get_queue_item_ids("default").item_ids) == sorted(failed.item_ids + [retried.item_id])
    assert [run.attempt_id for run in service.get_status().device_classes[0].runs] == ["tab-a"]


def test_another_attempt_waits_while_one_is_between_its_steps(tmp_path: Path, started, monkeypatch) -> None:
    """A's first step finished a moment ago, and its client is about to post the next: B, another administrator's,
    is refused, A's next step is not, and once A finished B may start."""
    service = started(tmp_path)
    _step(service, "tab-a")

    with pytest.raises(CalibrationAttemptBusyError):
        _step(service, "tab-b", "other-admin")
    _step(service, "tab-a")
    _step(service, "tab-b", "other-admin")


def test_an_attempt_idle_past_the_grace_blocks_nothing_and_cannot_go_on_after_another_ran(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's client went away after its first step. Past `ATTEMPT_IDLE_GRACE` B may run; A's next step, posted after
    all, is refused, and A never feeds."""
    service = started(tmp_path)
    first = _step(service, "tab-a")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    _idle(monkeypatch, ATTEMPT_IDLE_GRACE - datetime.timedelta(seconds=2))
    with pytest.raises(CalibrationAttemptBusyError):
        _step(service, "tab-b", "other-admin")
    _idle(monkeypatch, datetime.timedelta(seconds=2))

    _step(service, "tab-b", "other-admin")
    with pytest.raises(CalibrationAttemptInterleavedError):
        _step(service, "tab-a")
    service.refresh_user_fits()
    runs = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert runs[first.run_id] == "aborted_attempt"


def test_the_idle_wait_counts_from_the_last_observation_not_the_run_s_creation(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long step: created long ago, it finished a moment ago. A is open."""
    service = started(tmp_path)
    request = WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph(), attempt_id="tab-a", attempt_steps=2)
    created = asyncio.run(service.create_run("model-a", request, "system"))
    _idle(monkeypatch)
    _settle_as_the_runner(service, created.run_id, created.item_ids, "completed")

    with pytest.raises(CalibrationAttemptBusyError):
        _step(service, "tab-b", "other-admin")


def test_an_attempt_whose_steps_another_calibration_ran_between_never_feeds(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """A store that holds such an attempt all the same (its later step posted past the refusal, say by a build without
    it): complete, every step finished, and still aborted."""
    service = started(tmp_path)
    first, _ = _step(service, "tab-a"), _step(service, "tab-a")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    other = _step(service, None)
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    start = datetime.datetime(2026, 10, 27, 12, tzinfo=datetime.timezone.utc)
    # The plain run between the attempt's two steps.
    for run, offset in zip(
        sorted(stored["runs"], key=lambda run: (run["run_id"] == other.run_id, run["created_at"])),
        (0, 10, 5),
        strict=True,
    ):
        run["created_at"] = (start + datetime.timedelta(seconds=offset)).isoformat()
    path.write_text(json.dumps(stored))

    reread = started(tmp_path)
    reread.refresh_user_fits()

    assert _estimate() == _shipped()
    held = {run.run_id: run.held_back for run in reread.get_model_summary("model-a").runs}
    assert held[first.run_id] == "aborted_attempt"


def test_an_attempt_a_script_was_retried_between_the_steps_of_never_feeds(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """A store that holds such an attempt all the same: the script's run was created before A, and its retry began
    between A's two steps (`retried_at`). Complete, every step finished, and still aborted."""
    service = started(tmp_path)
    script = _failed(service, None)
    first, second = _step(service, "tab-a"), _step(service, "tab-a")
    service.record_windows(first.run_id, _on_the_line(first.run_id))
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    start = datetime.datetime(2026, 10, 27, 12, tzinfo=datetime.timezone.utc)
    offsets = {script.run_id: 0, first.run_id: 10, second.run_id: 20}
    for run in stored["runs"]:
        run["created_at"] = (start + datetime.timedelta(seconds=offsets[run["run_id"]])).isoformat()
        if run["run_id"] == script.run_id:
            run["retried_at"] = (start + datetime.timedelta(seconds=15)).isoformat()
    path.write_text(json.dumps(stored))

    reread = started(tmp_path)
    reread.refresh_user_fits()

    assert _estimate() == _shipped()
    held = {run.run_id: run.held_back for run in reread.get_model_summary("model-a").runs}
    assert held[first.run_id] == "aborted_attempt"


def test_another_attempt_started_as_the_next_step_of_one_is_posted_is_refused(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's first step finished; A's client posts the next step as another tab starts B. A's step is held inside its
    enqueue, recorded and not yet queued, while B reaches the attempts' lock: B is refused, A's step is queued."""
    service = started(tmp_path)
    _step(service, "tab-a")
    held = HeldEnqueue(monkeypatch)
    lock = service._file_lock
    arrived = asyncio.Event()

    @asynccontextmanager
    async def watched(name: str, os_lock):
        if name == _ATTEMPTS_LOCK and held.entered.is_set():
            arrived.set()
        async with lock(name, os_lock):
            yield

    monkeypatch.setattr(service, "_file_lock", watched)

    def request(attempt_id: str) -> WorkingMemoryCalibrationRequest:
        return WorkingMemoryCalibrationRequest(
            graph_models={}, graph=_add_graph(), attempt_id=attempt_id, attempt_steps=2
        )

    async def both() -> list:
        step = asyncio.create_task(service.create_run("model-a", request("tab-a"), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        other = asyncio.create_task(service.create_run("model-a", request("tab-b"), "system"))
        await asyncio.wait_for(arrived.wait(), 10)
        held.release.set()
        return await asyncio.gather(step, other, return_exceptions=True)

    created, refused = asyncio.run(both())

    assert isinstance(refused, CalibrationAttemptBusyError), refused
    assert [run.attempt_id for run in service.get_status().device_classes[0].runs] == ["tab-a", "tab-a"]
    assert created.item_ids


def _steps(attempt_id: str, steps: int) -> WorkingMemoryCalibrationRequest:
    return WorkingMemoryCalibrationRequest(
        graph_models={}, graph=_add_graph(), attempt_id=attempt_id, attempt_steps=steps
    )


def test_an_owners_new_attempt_replaces_its_own_attempt_that_stopped_between_steps(tmp_path: Path, started) -> None:
    """The submission stopped after step 2 of 3 (a full queue, a lost connection): the summary shows it aborted, and
    its owner's Retry starts a new attempt at once. The old one stays short, and a late step of it is refused."""
    service = started(tmp_path)
    stopped = [asyncio.run(service.create_run("model-a", _steps("first-try", 3), "system")) for _ in range(2)]
    for created in stopped:
        _settle_as_the_runner(service, created.run_id, created.item_ids, "completed")
        service.record_windows(created.run_id, _on_the_line(created.run_id))

    retry = asyncio.run(service.create_run("model-a", _steps("second-try", 1), "system"))
    _settle_as_the_runner(service, retry.run_id, retry.item_ids, "completed")

    with pytest.raises(CalibrationAttemptInterleavedError):
        asyncio.run(service.create_run("model-a", _steps("first-try", 3), "system"))
    service.refresh_user_fits()
    held = {run.run_id: run.held_back for run in service.get_model_summary("model-a").runs}
    assert [held[created.run_id] for created in stopped] == ["aborted_attempt", "aborted_attempt"]
    assert held[retry.run_id] is None


def test_another_owners_attempt_between_its_steps_is_said_to_be_between_its_steps(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    _step(service, "tab-a")

    with pytest.raises(CalibrationAttemptBusyError) as refused:
        _step(service, "tab-b", "other-admin")

    assert str(refused.value) == (
        "Another calibration on this GPU is between its steps. Try again in a moment, or once it has finished."
    )


def test_an_attempt_stopped_between_its_steps_blocks_no_other_owner(tmp_path: Path, started) -> None:
    """Stop canceled the item of step 2 of 3: the attempt is aborted, and another administrator may start at once."""
    service = started(tmp_path)
    queue = service._services.session_queue
    first = asyncio.run(service.create_run("model-a", _steps("stopped", 3), "system"))
    _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    second = asyncio.run(service.create_run("model-a", _steps("stopped", 3), "system"))
    queue.cancel_queue_item(second.item_ids[0])

    _step(service, "tab-b", "other-admin")


def test_an_attempt_a_reset_stopped_blocks_no_other_owner(tmp_path: Path, started) -> None:
    """A reset removed step 2 of 3 between the steps: the attempt can no longer measure every size, so it is aborted."""
    service = started(tmp_path)
    for _ in range(2):
        created = asyncio.run(service.create_run("model-a", _steps("reset", 3), "system"))
        _settle_as_the_runner(service, created.run_id, created.item_ids, "completed")
    service.reset_run(created.run_id)

    _step(service, "tab-b", "other-admin")


def test_an_attempt_another_run_cut_off_blocks_no_other_owner(tmp_path: Path, started) -> None:
    """A script's run without an attempt ran after A's first step: A cannot go on, so it holds nothing open."""
    service = started(tmp_path)
    _step(service, "tab-a")
    _step(service, None)

    _step(service, "tab-b", "other-admin")


@pytest.mark.parametrize("change", ["variant", "format", "hash"])
def test_a_later_step_whose_component_model_changed_is_refused(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """The graph loads model-b too, which changed between the steps. The later step compiles over the record as it is
    now, so its creation finds the graph current, and the attempt refuses it: it would measure another version of
    model-b than the first step did."""
    service = started(tmp_path)
    _planned_model_b(monkeypatch)
    request = _compiled_naming_model_b(attempt_id="component", attempt_steps=2)
    first = asyncio.run(service.create_run("model-a", request, "system"))
    _settle_as_the_runner(service, first.run_id, first.item_ids, "completed")
    monkeypatch.setattr(MODELS["model-b"], change, _CHANGED_FACTS[change])
    later = _compiled_naming_model_b(attempt_id="component", attempt_steps=2)

    with pytest.raises(CalibrationModelChangedError) as refused:
        asyncio.run(service.create_run("model-a", later, "system"))

    assert str(refused.value) == f"MODEL-B changed after this calibration was planned ({change}). Calibrate again."


def test_a_bulk_retry_of_generations_touches_no_store_file(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thousand failed generations retried at once: a retry carries its source's origin, no calibration's."""
    service = started(tmp_path)
    queue = service._services.session_queue
    asyncio.run(
        service.create_run("model-a", WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph()), "system")
    )
    data = [[BatchDatum(node_path="add", field_name="a", items=list(range(1000)))]]
    generations = asyncio.run(
        queue.enqueue_batch("default", Batch(graph=_add_graph(), data=data, origin="canvas"), prepend=False)
    ).item_ids
    for generation in generations:
        queue.fail_queue_item(generation, "OutOfMemoryError", "out of memory", "")
    touched: list[str] = []
    for name in ("read", "change"):
        method = getattr(service._store, name)

        def noted(device_class_id, *args, _method=method, **kwargs):
            touched.append(device_class_id)
            return _method(device_class_id, *args, **kwargs)

        monkeypatch.setattr(service._store, name, noted)

    retried = queue.retry_items_by_id("default", generations).retried_items

    assert len(retried) == 1000 and touched == []


def test_one_step_attempts_started_at_once_queue_only_the_first(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-step attempt held inside its enqueue is complete, and its item not queued yet: neither running nor open,
    it would let another administrator's attempt through. Only the attempts' lock keeps that one out until the item is
    queued, and then it is running."""
    service = started(tmp_path)
    queue = service._services.session_queue
    held = HeldEnqueue(monkeypatch)

    async def both() -> list:
        first = asyncio.create_task(service.create_run("model-a", _steps("tab-a", 1), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        second = asyncio.create_task(service.create_run("model-a", _steps("tab-b", 1), "other-admin"))
        # Time for the second creation to pass the first, were nothing to hold it.
        await asyncio.wait({second}, timeout=0.5)
        held.release.set()
        return await asyncio.gather(first, second, return_exceptions=True)

    created, refused = asyncio.run(both())

    assert isinstance(refused, CalibrationAttemptBusyError), refused
    assert queue.get_queue_item_ids("default").item_ids == created.item_ids


def test_two_attempts_started_at_once_queue_only_the_first(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two clients start attempts together. The first is held inside its enqueue, its run recorded, its items not yet
    queued; the second reaches the attempts' lock meanwhile and waits there. Once the first has queued its items the
    second finds them running and is refused, and nothing of it is queued."""
    service = started(tmp_path)
    queue = service._services.session_queue
    held = HeldEnqueue(monkeypatch)
    lock = service._file_lock
    arrived: list[asyncio.Event] = []

    @asynccontextmanager
    async def watched(name: str, os_lock):
        if name == _ATTEMPTS_LOCK and held.entered.is_set():
            arrived[0].set()
        async with lock(name, os_lock):
            yield

    monkeypatch.setattr(service, "_file_lock", watched)

    def request(attempt_id: str) -> WorkingMemoryCalibrationRequest:
        return WorkingMemoryCalibrationRequest(
            graph_models={}, graph=_add_graph(), attempt_id=attempt_id, attempt_steps=2
        )

    async def both() -> list:
        arrived.append(asyncio.Event())
        first = asyncio.create_task(service.create_run("model-a", request("first-tab"), "system"))
        assert await asyncio.to_thread(held.entered.wait, 10)
        second = asyncio.create_task(service.create_run("model-a", request("second-tab"), "system"))
        # A ceiling, not a wait: the second creation reaches the lock at once.
        await asyncio.wait_for(arrived[0].wait(), 10)
        held.release.set()
        return await asyncio.gather(first, second, return_exceptions=True)

    created, refused = asyncio.run(both())

    assert isinstance(refused, CalibrationAttemptBusyError), refused
    assert queue.get_queue_item_ids("default").item_ids == created.item_ids
    assert [run.attempt_id for run in service.get_status().device_classes[0].runs] == ["first-tab"]


def test_a_development_builds_removal_records_read_as_each_owners(
    tmp_path: Path, started, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Development builds kept what resets removed by attempt id alone. Such a record reads as the record of each owner
    whose runs carry the id: each owner's attempt queued one step, lost the other to a reset, and is complete. A record
    no stored run carries any more is dropped."""
    service = started(tmp_path)
    request = WorkingMemoryCalibrationRequest(graph_models={}, graph=_add_graph(), attempt_id="before", attempt_steps=2)
    for owner in ("system", "other-admin"):
        created = asyncio.run(service.create_run("model-a", request, owner))
        service.record_windows(created.run_id, _on_the_line(created.run_id))
        _finish(service, created.item_ids)
        _idle(monkeypatch)
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    stored["removed_attempt_steps"] = {
        "before": {"removed": 1, "aborted": False, "attempt_steps": 2},
        "forgotten": {"removed": 1, "aborted": True, "attempt_steps": 3},
    }
    path.write_text(json.dumps(stored))

    reread = started(tmp_path)
    reread.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)

    # Any write stores them per owner; a reset of another model removes nothing of theirs.
    reread.reset_model("model-b")
    assert _stored(tmp_path)["removed_attempt_steps"] == [
        {"user_id": owner, "attempt_id": "before", "removed": 1, "aborted": False, "attempt_steps": 2}
        for owner in ("other-admin", "system")
    ]


def test_an_attempt_stored_before_attempt_steps_is_judged_on_the_runs_it_recorded(
    tmp_path: Path, started, mock_invoker: Invoker
) -> None:
    """Only development builds stored such runs; their attempt feeds once its recorded runs finished, as it did then."""
    service = started(tmp_path)
    run_id = _create(service, attempt_id="before", attempt_steps=2)
    service.record_windows(run_id, _on_the_line(run_id))
    service.stop(mock_invoker)
    path = next((tmp_path / "working_memory").glob("*.json"))
    stored = json.loads(path.read_bytes())
    del stored["runs"][0]["attempt_steps"]
    path.write_text(json.dumps(stored))

    started(tmp_path).refresh_user_fits()

    assert _estimate() == _user_bytes(1024)


def test_a_line_measured_at_one_size_is_insufficient(tmp_path: Path, started) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(run_id, _on_the_line(run_id, sides=(1024,)))

    [line] = service.get_model_summary("model-a").lines

    assert line.state == "insufficient" and "measure more sizes" in (line.problem or "")
    assert line.measured_range is None and [size.user_bytes for size in line.sizes] == [None]


def test_a_stopped_service_no_longer_feeds_estimates(tmp_path: Path, started, mock_invoker: Invoker) -> None:
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(run_id, _on_the_line(run_id))
    service.refresh_user_fits()

    service.stop(mock_invoker)

    assert _estimate() == _shipped()


def _forward(run_id: str, image_tokens: int) -> MeasuredWindow:
    """A plain Z-Image forward's window of model-a's transformer, on a token line its estimator's line admits."""
    features = {"image_tokens": image_tokens, "text_tokens": 512, "tokens": image_tokens + 512, "dtype": "bf16",
                "control_blocks": 0, "has_attention_mask": False, "regional_bias_bytes": 0, "score_matrix_bytes": 0,
                "lora_count": 0, "dequant_transient_bytes": 0, "fp8_cast_transient_bytes": 0}  # fmt: skip
    window = measured_window(
        run_id, model_key="model-a:transformer", estimator="denoise.z_image", version=Z_IMAGE_DENOISE_SPEC.version
    )
    return window.model_copy(update={"features": features, "demand_bytes": 5000 * image_tokens})


def test_denoise_windows_are_kept_but_feed_no_user_line_and_count_as_fitting_none(tmp_path: Path, started) -> None:
    """The Z-Image denoise is not user-calibrated: its windows stay in the store, the summary shows no line for them
    and counts them among the model's windows that fit none, and its estimates stay shipped while the decode's move."""
    service = started(tmp_path)
    run_id = _create(service)
    forwards = [_forward(run_id, image) for image in (1024, 4096, 16384)]
    service.record_windows(run_id, _on_the_line(run_id) + forwards)

    summary = service.get_model_summary("model-a")

    assert [(line.estimator, line.line) for line in summary.lines] == [("vae.strips", "decode_fp16")]
    assert summary.excluded_windows == len(forwards)
    assert [run.point_count for run in summary.runs] == [6]
    service.refresh_user_fits()
    assert _estimate() == _user_bytes(1024)
    features = forwards[1].features
    shipped = shipped_coefficients(Z_IMAGE_DENOISE_SPEC, PLATFORM)
    assert Z_IMAGE_DENOISE_SPEC.estimate(features, GPU) == Z_IMAGE_DENOISE_SPEC.evaluate(features, shipped)


def _install_flux2(monkeypatch: pytest.MonkeyPatch, key: str = "flux2") -> None:
    model = SimpleNamespace(
        key=key, name=key.upper(), hash=None, base=BaseModelType.Flux2, type=ModelType.Main, format="checkpoint"
    )
    monkeypatch.setitem(MODELS, key, model)


def _decode_window(run_id: str, spec, side: int, demand: int, model_key: str = "flux2:vae", dtype: str = "bf16"):
    features = {"operation": "decode", "height": side, "width": side, "tile": None, "batch_size": 1, "dtype": dtype,
                "score_matrix_bytes": 0, "vae_class": "AutoencoderKL"}  # fmt: skip
    window = measured_window(run_id, model_key=model_key, estimator=spec.id, version=spec.version)
    return window.model_copy(update={"features": features, "demand_bytes": demand})


def test_windows_of_the_whole_pass_price_no_line_of_a_flux2_decode_that_runs_in_strips(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FLUX.2 model calibrated before its decode ran in strips has windows on vae.flux2. They measure an estimator
    its decode no longer prices with: the line shows them, but with no range and no estimates, and calibrating again
    adds the line the decode uses."""
    _install_flux2(monkeypatch)
    service = started(tmp_path)
    whole_pass = _create(service, "flux2")
    service.record_windows(
        whole_pass,
        [_decode_window(whole_pass, VAE_FLUX2_SPEC, side, 4100 * side**2 + 300 * MIB) for side in (512, 768, 1024)],
    )

    [old] = service.get_model_summary("flux2").lines

    assert (old.estimator, old.line, old.state) == ("vae.flux2", "decode_bf16", "unusable")
    assert old.problem is not None and "vae.flux2" in old.problem
    assert old.changed_facts == [] and old.measured_range is None and old.slope_bytes_per_pixel is None
    assert [(size.measured_bytes, size.shipped_bytes, size.user_bytes) for size in old.sizes] == [
        (4100 * side**2 + 300 * MIB, None, None) for side in (512, 768, 1024)
    ]

    strips = _create(service, "flux2")
    service.record_windows(
        strips,
        [_decode_window(strips, VAE_STRIPS_SPEC, side, 900 * side**2 + 240 * MIB) for side in (1024, 1408, 2048)],
    )

    lines = {line.estimator: line for line in service.get_model_summary("flux2").lines}

    assert lines["vae.flux2"].state == "unusable"
    assert lines["vae.strips"].state == "in_use" and lines["vae.strips"].measured_range is not None
    assert all(size.user_bytes is not None for size in lines["vae.strips"].sizes)


def test_with_vae_strips_off_the_summary_prices_a_flux2_decode_on_the_whole_pass(
    tmp_path: Path, started, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FLUX.2 main model with no VAE installed, whose decoder is unknown: its windows of the whole pass feed the line
    in use, and those of the strips are of an estimator the decode no longer reads."""
    mock_invoker.services.configuration.vae_strips = False
    _install_flux2(monkeypatch)
    service = started(tmp_path)
    run_id = _create(service, "flux2")
    service.record_windows(
        run_id,
        [
            _decode_window(run_id, spec, side, demand * side**2 + 300 * MIB)
            for spec, demand in ((VAE_FLUX2_SPEC, 4100), (VAE_STRIPS_SPEC, 900))
            for side in (512, 1024, 2048)
        ],
    )

    lines = {line.estimator: line.state for line in service.get_model_summary("flux2").lines}

    assert lines == {"vae.flux2": "in_use", "vae.strips": "unusable"}


@pytest.mark.parametrize("key", ["vae", "pipe"], ids=["standalone-vae", "pipeline-own-vae"])
@pytest.mark.parametrize(
    "base, vae_class, variant, spec, dtype",
    [
        (BaseModelType.Flux2, "AutoencoderKLFlux2", Flux2VariantType.Klein4B, VAE_FLUX2_SPEC, "bf16"),
        # An SD-family VAE: its loader takes the class from `config.json`, and its decode prices another estimator.
        (BaseModelType.StableDiffusionXL, "AutoencoderKL", ModelVariantType.Normal, VAE_SD_SPEC, "fp16"),
    ],
    ids=["flux2", "sdxl"],
)
def test_with_vae_strips_off_a_vae_whose_files_are_gone_stays_on_the_whole_pass(
    tmp_path: Path,
    started,
    mock_invoker: Invoker,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    base: BaseModelType,
    vae_class: str,
    variant: Flux2VariantType | ModelVariantType,
    spec: EstimatorSpec,
    dtype: str,
) -> None:
    """The setting turns the strips off for every decode, whether or not the files of the VAE that decodes are on disk:
    the plan and the summary say the same before they are removed, while they are gone and once they are back."""
    models_dir = tmp_path / "models"
    for folder in (models_dir / "vae", models_dir / "pipe" / "vae"):
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"_class_name": vae_class}))
    (models_dir / "pipe" / "model_index.json").write_text(json.dumps({"vae": ["diffusers", vae_class]}))
    common = {"hash": None, "base": base, "format": ModelFormat.Diffusers}
    pipe = SimpleNamespace(key="pipe", name="PIPE", type=ModelType.Main, path="pipe", variant=variant, **common)
    vae = SimpleNamespace(key="vae", name="VAE", type=ModelType.VAE, path="vae", cpu_only=False, **common)
    # The standalone VAE is calibrated through the pipeline; the pipeline decodes with its own.
    installed = [pipe, vae] if key == "vae" else [pipe]
    for model in installed:
        monkeypatch.setitem(MODELS, model.key, model)
    mock_invoker.services.model_manager.store.search_by_attr.return_value = installed
    mock_invoker.services.configuration.models_dir = models_dir
    mock_invoker.services.configuration.vae_strips = False
    service = started(
        tmp_path,
        is_model_missing=is_model_missing,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: 1000 * height * width,
    )
    run_id = _create(service, key)
    service.record_windows(
        run_id,
        [
            _decode_window(run_id, measured, side, demand * side**2 + 300 * MIB, f"{key}:vae", dtype)
            for measured, demand in ((spec, 4100), (VAE_STRIPS_SPEC, 900))
            for side in (512, 1024, 2048)
        ],
    )

    def seen() -> tuple[list[str], int, dict[str, str]]:
        plan = service.get_plan(key)
        lines = {line.estimator: line.state for line in service.get_model_summary(key).lines}
        return plan.estimators, max(case.width for case in plan.cases), lines

    installed_answer = seen()
    (models_dir / key).rename(models_dir / "removed")
    removed_answer = seen()
    (models_dir / "removed").rename(models_dir / key)

    estimators, _, lines = installed_answer
    assert (estimators, lines) == ([spec.id], {spec.id: "in_use", "vae.strips": "unusable"})
    assert removed_answer == installed_answer
    assert seen() == installed_answer


def test_a_whole_pass_line_stays_unpriced_once_the_decode_runs_in_another_dtype(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the VAE now in fp32, no line the decode prices on shares the old bf16 line's dtype. It is still one of an
    estimator the decode no longer reads."""
    _install_flux2(monkeypatch)
    service = started(tmp_path, vae_dtypes=VaeDtypes(standalone_flux="fp32", z_image_pipeline="fp32"))
    run_id = _create(service, "flux2")
    service.record_windows(
        run_id,
        [_decode_window(run_id, VAE_FLUX2_SPEC, side, 4100 * side**2 + 300 * MIB) for side in (512, 768, 1024)],
    )

    [line] = service.get_model_summary("flux2").lines

    assert (line.estimator, line.line, line.state) == ("vae.flux2", "decode_bf16", "unusable")
    assert line.measured_range is None and [size.user_bytes for size in line.sizes] == [None] * 3


def test_a_recalibration_in_another_dtype_leaves_the_old_dtypes_lines_historical(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FLUX.2 VAE recalibrated after it moved from bf16 to fp32 measured the strips' fp32 line. The bf16 lines, of the
    whole pass and of the strips, are measurements of a dtype its decode no longer runs in: they stay listed, unusable
    with their reasons, and `decode_lines` names the dtype the decode runs in now."""
    _install_flux2(monkeypatch)
    service = started(tmp_path, vae_dtypes=VaeDtypes(standalone_flux="fp32", z_image_pipeline="fp32"))
    old = _create(service, "flux2")
    service.record_windows(
        old,
        [_decode_window(old, VAE_FLUX2_SPEC, side, 4100 * side**2 + 300 * MIB) for side in (512, 768, 1024)]
        + [_decode_window(old, VAE_STRIPS_SPEC, side, 900 * side**2 + 240 * MIB) for side in (1024, 1408, 2048)],
    )
    new = _create(service, "flux2")
    service.record_windows(
        new,
        [
            _decode_window(new, VAE_STRIPS_SPEC, side, 1800 * side**2 + 240 * MIB, dtype="fp32")
            for side in (1024, 1408, 2048)
        ],
    )

    summary = service.get_model_summary("flux2")

    lines = {(line.estimator, line.line): line for line in summary.lines}
    assert {key: line.state for key, line in lines.items()} == {
        ("vae.flux2", "decode_bf16"): "unusable",
        ("vae.strips", "decode_bf16"): "unusable",
        ("vae.strips", "decode_fp32"): "in_use",
    }
    assert "vae.flux2" in (lines["vae.flux2", "decode_bf16"].problem or "")
    assert "bf16" in (lines["vae.strips", "decode_bf16"].problem or "") and "dtype" not in (
        lines["vae.strips", "decode_bf16"].problem or ""
    )
    assert lines["vae.strips", "decode_bf16"].measured_range is None
    assert lines["vae.strips", "decode_fp32"].measured_range is not None
    assert summary.decode_lines == ["decode_fp32"]


def test_a_decode_that_still_runs_in_both_precisions_keeps_both_lines_priced(tmp_path: Path, started) -> None:
    """An SD model casts its VAE to fp16 or fp32 by the `vaePrecision` setting: a calibration of one dtype leaves the
    other dtype's line priced, not historical."""
    service = started(tmp_path)
    run_id = _create(service)
    service.record_windows(
        run_id,
        _on_the_line(run_id)
        + [
            _window(run_id, side, 1800 * side**2 + 400 * MIB, features=_features(side, dtype="fp32"))
            for side in (512, 768, 1024)
        ],
    )

    summary = service.get_model_summary("model-a")

    assert {line.line: line.state for line in summary.lines} == {"decode_fp16": "in_use", "decode_fp32": "in_use"}
    assert summary.decode_lines == ["decode_fp16", "decode_fp32"]


def test_a_flux2_vae_of_other_layers_counts_the_whole_pass_windows_as_its_own_line(
    tmp_path: Path, started, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config.json names GELU, so the VAE decodes the whole pass: windows on vae.flux2 are the line its decode
    prices with, where a stock VAE dismisses them as an estimator it no longer reads."""
    models_dir = tmp_path / "models"
    layers = {"gelu": "gelu", "stock": "silu", "pipe-gelu": "gelu", "pipe-stock": "silu"}
    for name, act_fn in layers.items():
        pipeline = name.startswith("pipe-")
        folder = models_dir / name
        (folder / "vae" if pipeline else folder).mkdir(parents=True)
        (folder / "vae" / "config.json" if pipeline else folder / "config.json").write_text(
            json.dumps({"_class_name": "AutoencoderKLFlux2", "act_fn": act_fn})
        )
        if pipeline:
            (folder / "model_index.json").write_text(json.dumps({"vae": ["diffusers", "AutoencoderKLFlux2"]}))
        monkeypatch.setitem(
            MODELS,
            name,
            SimpleNamespace(
                key=name,
                name=name.upper(),
                hash=None,
                base=BaseModelType.Flux2,
                type=ModelType.Main if pipeline else ModelType.VAE,
                format=ModelFormat.Diffusers,
                path=name,
            ),  # fmt: skip
        )
    # A [dev] GGUF with no default VAE has no fitting component source (the pipelines are no [dev] models) and no
    # standalone encoder to borrow one: it decodes with the first VAE Generate fills in, the GELU one before the stock.
    monkeypatch.setitem(
        MODELS,
        "gguf",
        SimpleNamespace(
            key="gguf",
            name="GGUF",
            hash=None,
            base=BaseModelType.Flux2,
            type=ModelType.Main,
            format="gguf_quantized",
            path="gguf",
        ),
    )
    monkeypatch.setattr(mock_invoker.services.configuration, "models_dir", models_dir)
    mock_invoker.services.model_manager.store.search_by_attr.return_value = list(MODELS.values())
    service = started(tmp_path)
    states = {}
    for key in (*layers, "gguf"):
        run_id = _create(service, key)
        service.record_windows(
            run_id,
            [
                _decode_window(run_id, VAE_FLUX2_SPEC, side, 4100 * side**2 + 300 * MIB, f"{key}:vae")
                for side in (512, 768, 1024)
            ],
        )
        summary = service.get_model_summary(key)
        [line] = summary.lines
        states[key] = (line.estimator, line.state, summary.decode_lines)

    assert states == {
        "gelu": ("vae.flux2", "in_use", ["decode_bf16"]),
        "stock": ("vae.flux2", "unusable", ["decode_bf16"]),
        "pipe-gelu": ("vae.flux2", "in_use", ["decode_bf16"]),
        "pipe-stock": ("vae.flux2", "unusable", ["decode_bf16"]),
        "gguf": ("vae.flux2", "in_use", ["decode_bf16"]),
    }


def test_an_sd_model_whose_vae_runs_the_whole_pass_counts_the_whole_pass_windows_as_its_own_line(
    tmp_path: Path, started, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny autoencoder, or layers the strips do not run, decode the whole pass whatever the base: windows on vae.sd
    are the line the decode prices with, where a stock VAE dismisses them as an estimator it no longer reads, and a
    model decodes with its default VAE before its own."""
    models_dir = tmp_path / "models"
    vaes = {"tiny": "AutoencoderTiny", "stock": "AutoencoderKL"}
    for name, vae_class in vaes.items():
        for folder in (models_dir / f"pipe-{name}" / "vae", models_dir / f"vae-{name}"):
            folder.mkdir(parents=True)
            # A stock AutoencoderKL config.json names its four widths: with none, diffusers builds one level of 64.
            widths = {"block_out_channels": [128, 256, 512, 512]} if vae_class == "AutoencoderKL" else {}
            (folder / "config.json").write_text(json.dumps({"_class_name": vae_class, **widths}))
        (models_dir / f"pipe-{name}" / "model_index.json").write_text(json.dumps({"vae": ["diffusers", vae_class]}))
        for key, type_ in ((f"pipe-{name}", ModelType.Main), (f"vae-{name}", ModelType.VAE)):
            monkeypatch.setitem(
                MODELS,
                key,
                SimpleNamespace(
                    key=key,
                    name=key.upper(),
                    hash=None,
                    base=BaseModelType.StableDiffusionXL,
                    type=type_,
                    format=ModelFormat.Diffusers,
                    path=key,
                ),  # fmt: skip
            )
    # A stock pipeline whose default VAE is the tiny one decodes whole.
    monkeypatch.setitem(
        MODELS,
        "stock-with-tiny-default",
        SimpleNamespace(
            key="stock-with-tiny-default",
            name="STOCK-WITH-TINY-DEFAULT",
            hash=None,
            base=BaseModelType.StableDiffusionXL,
            type=ModelType.Main,
            format=ModelFormat.Diffusers,
            path="pipe-stock",
            default_settings=SimpleNamespace(vae="vae-tiny"),
        ),
    )
    monkeypatch.setattr(mock_invoker.services.configuration, "models_dir", models_dir)
    mock_invoker.services.model_manager.store.search_by_attr.return_value = list(MODELS.values())
    service = started(tmp_path)
    states = {}
    for key in ("pipe-tiny", "pipe-stock", "vae-tiny", "vae-stock", "stock-with-tiny-default"):
        run_id = _create(service, key)
        service.record_windows(
            run_id,
            [
                _window(run_id, side, 2900 * side**2 + 300 * MIB, estimator=VAE_SD_SPEC.id, version=VAE_SD_SPEC.version)
                for side in (512, 768, 1024)
            ],
        )
        summary = service.get_model_summary(key)
        [line] = summary.lines
        states[key] = (line.estimator, line.state, summary.decode_lines)

    both = ["decode_fp16", "decode_fp32"]
    assert states == {
        "pipe-tiny": ("vae.sd", "in_use", both),
        "pipe-stock": ("vae.sd", "unusable", both),
        "vae-tiny": ("vae.sd", "in_use", both),
        "vae-stock": ("vae.sd", "unusable", both),
        "stock-with-tiny-default": ("vae.sd", "in_use", both),
    }


@pytest.mark.parametrize("spec", [VAE_FLUX2_SPEC, VAE_STRIPS_SPEC], ids=["whole pass", "strips"])
def test_the_lines_of_a_gpu_that_is_not_here_keep_their_range_and_estimates(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch, spec
) -> None:
    """What a decode prices with on a GPU that is not in the machine is not known. Its stored lines are shown as
    measured, whichever estimator they are of, and say that no such GPU is present."""
    _install_flux2(monkeypatch)
    facts = {"os": "windows", "cuda": "13.0", "torch": "2.13", "allocator_backend": "native"}
    service = started(tmp_path, environment_for=_environment(facts))
    run_id = _create(service, "flux2")
    service.record_windows(
        run_id, [_decode_window(run_id, spec, side, 900 * side**2 + 240 * MIB) for side in (1024, 1408, 2048)]
    )

    with_another_gpu = started(tmp_path, device_class=OTHER_CLASS)
    summary = with_another_gpu.get_model_summary("flux2", GPU_CLASS.id)
    [line] = summary.lines
    assert summary.current_env_id is None and summary.decode_lines == []

    assert (line.estimator, line.state, line.problem) == (
        spec.id,
        "unusable",
        "No generation device of this class is present.",
    )
    assert line.measured_range is not None and line.slope_bytes_per_pixel is not None
    assert all(size.shipped_bytes is not None and size.user_bytes is not None for size in line.sizes)


def test_a_flux2_model_never_calibrated_sees_the_strips_line_another_flux2_model_measured(
    tmp_path: Path, started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lines a model's decode prices on follow the platform of the GPU present: on CUDA a FLUX.2 decode prices on
    vae.strips, so the line another FLUX.2 model measured there is its own to show."""
    for key in ("flux2", "flux2-b"):
        _install_flux2(monkeypatch, key)
    service = started(tmp_path)
    run_id = _create(service, "flux2-b")
    service.record_windows(
        run_id,
        [
            _decode_window(run_id, VAE_STRIPS_SPEC, side, 900 * side**2 + 240 * MIB, "flux2-b:vae")
            for side in (1024, 1408, 2048)
        ],
    )

    [line] = service.get_model_summary("flux2").lines

    assert (line.estimator, line.line, line.state, line.own_windows) == ("vae.strips", "decode_bf16", "in_use", 0)
    assert _measured_by(line) == [("flux2-b", "FLUX2-B", 3)]


def test_a_decode_on_a_cpu_only_vae_prices_with_no_line_a_gpu_calibration_measured(
    tmp_path: Path, started, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A VAE decodes on its compute device. On the GPU the strips line a FLUX.2 model measured is also the line of a
    Diffusers Ideogram 4 pipeline whose default VAE that is. Once the VAE is set to run on the CPU (`cpu_only`), the
    pipeline sees no line, and the FLUX.2 model, which decodes with its only VAE, no longer prices with its own."""
    _install_flux2(monkeypatch, "flux2-b")
    vae = SimpleNamespace(
        key="vae",
        name="VAE",
        hash=None,
        base=BaseModelType.Flux2,
        type=ModelType.VAE,
        format=ModelFormat.Diffusers,
        path="vae",
        cpu_only=False,
    )
    monkeypatch.setitem(MODELS, "vae", vae)
    monkeypatch.setitem(
        MODELS,
        "ideogram",
        SimpleNamespace(
            key="ideogram",
            name="IDEOGRAM",
            hash=None,
            base=BaseModelType.Ideogram4,
            type=ModelType.Main,
            format=ModelFormat.Diffusers,
            path="ideogram",
            default_settings=SimpleNamespace(vae="vae", components=None),
        ),
    )
    mock_invoker.services.model_manager.store.search_by_attr.return_value = list(MODELS.values())
    service = started(tmp_path)
    run_id = _create(service, "flux2-b")
    service.record_windows(
        run_id,
        [
            _decode_window(run_id, VAE_STRIPS_SPEC, side, 900 * side**2 + 240 * MIB, "flux2-b:vae")
            for side in (1024, 1408, 2048)
        ],
    )

    on_gpu = {key: service.get_model_summary(key) for key in ("ideogram", "flux2-b")}
    vae.cpu_only = True
    on_cpu = {key: service.get_model_summary(key) for key in ("ideogram", "flux2-b")}

    def state(summary) -> tuple[list[tuple[str, str, str, int, str | None]], list[str]]:
        lines = [(line.estimator, line.line, line.state, line.own_windows, line.problem) for line in summary.lines]
        return lines, summary.decode_lines

    assert state(on_gpu["ideogram"]) == ([("vae.strips", "decode_bf16", "in_use", 0, None)], ["decode_bf16"])
    assert state(on_gpu["flux2-b"]) == ([("vae.strips", "decode_bf16", "in_use", 3, None)], ["decode_bf16"])
    assert state(on_cpu["ideogram"]) == ([], [])
    cpu = "This model decodes with a VAE that runs on the CPU (cpu_only): no GPU line prices its decode."
    assert state(on_cpu["flux2-b"]) == ([("vae.strips", "decode_bf16", "unusable", 3, cpu)], [])
    # The reason as a flag, for a UI that says it in the user's language.
    assert {key: summary.decodes_on_cpu for key, summary in on_gpu.items()} == {"ideogram": False, "flux2-b": False}
    assert {key: summary.decodes_on_cpu for key, summary in on_cpu.items()} == {"ideogram": True, "flux2-b": True}


@pytest.mark.parametrize(
    "base, vae_base, dtype",
    [
        (BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion1, "fp16"),
        (BaseModelType.StableDiffusionXL, BaseModelType.StableDiffusionXL, "fp16"),
        (BaseModelType.StableDiffusion3, BaseModelType.StableDiffusion3, "fp16"),
        (BaseModelType.Flux, BaseModelType.Flux, "bf16"),
        (BaseModelType.ZImage, BaseModelType.Flux, "bf16"),
    ],
    ids=["sd1", "sdxl", "sd3", "flux1", "z-image"],
)
def test_a_cpu_only_default_vae_of_any_base_says_why_its_strips_line_goes_unused(
    tmp_path: Path,
    started,
    mock_invoker: Invoker,
    monkeypatch: pytest.MonkeyPatch,
    base: BaseModelType,
    vae_base: BaseModelType,
    dtype: str,
) -> None:
    vae = SimpleNamespace(
        key="vae",
        name="VAE",
        hash=None,
        base=vae_base,
        type=ModelType.VAE,
        format=ModelFormat.Checkpoint,
        path="vae",
        cpu_only=False,
    )
    monkeypatch.setitem(MODELS, "vae", vae)
    monkeypatch.setitem(
        MODELS,
        "main",
        SimpleNamespace(
            key="main",
            name="MAIN",
            hash=None,
            base=base,
            type=ModelType.Main,
            format=ModelFormat.Checkpoint,
            path="main",
            default_settings=SimpleNamespace(vae="vae", components=None),
        ),
    )
    mock_invoker.services.model_manager.store.search_by_attr.return_value = list(MODELS.values())
    service = started(tmp_path)
    run_id = _create(service, "main")
    service.record_windows(
        run_id,
        [
            _decode_window(run_id, VAE_STRIPS_SPEC, side, 900 * side**2 + 240 * MIB, "main:vae", dtype)
            for side in (1024, 1408, 2048)
        ],
    )

    def state() -> list[tuple]:
        summaries = [service.get_model_summary(key) for key in ("main", "vae")]
        return [(s.decodes_on_cpu, [(line.line, line.state, line.problem) for line in s.lines]) for s in summaries]

    on_gpu = state()
    vae.cpu_only = True
    on_cpu = state()

    line = f"decode_{dtype}"
    cpu = "This model decodes with a VAE that runs on the CPU (cpu_only): no GPU line prices its decode."
    assert [(flag, [entry for entry in lines if entry[0] == line]) for flag, lines in on_gpu] == [
        (False, [(line, "in_use", None)]),
        (False, [(line, "in_use", None)]),
    ]
    # The VAE was never calibrated itself: it shows no line of its own, and says where it decodes all the same.
    assert on_cpu == [(True, [(line, "unusable", cpu)]), (True, [])]
