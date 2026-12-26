"""Calibration runs against the fake server: the calibrate route instead of enqueue_batch, refusals per case or for
the run, and the store of every server lifetime saved into the run."""

import json
from pathlib import Path

import psutil
import pytest

import scripts.family_e2e.__main__ as cli
from scripts.family_e2e import calibration, runner, server
from scripts.family_e2e.__main__ import main
from scripts.family_e2e.calibration import PROBE_REASON, CalibrationError
from scripts.family_e2e.records import Record, load_records, load_run_info, remaining_steps, write_run_info
from tests.family_e2e.test_flow import (
    FOREIGN_PID,
    MODEL,
    FakeGpu,
    crash_during_first_measure,
    isolated_runner,  # noqa: F401 - fixture
    setup,  # noqa: F401 - fixture
)

DEVICE_CLASS_ID = "0123456789abcdef"


def _export(request: dict, work_dir: Path) -> dict:
    graph = {
        "id": "fake-graph",
        "nodes": {
            "loader": {"id": "loader", "type": "fake_loader", "is_intermediate": True, "model": MODEL},
            "output": {"id": "output", "type": "fake_l2i", "is_intermediate": False, "width": 64, "height": 48},
        },
        "edges": [],
    }
    batch = {"graph": graph, "data": [], "origin": "test", "destination": "test"}
    return {"version": 1, "cases": [{"id": request["cases"][0]["id"], "batch": batch, "components": {}}]}


def _store(run_dir: Path, path: str) -> dict:
    return json.loads((run_dir / path).read_text())


def test_a_calibration_run_measures_every_step_once_and_saves_every_lifetimes_store(
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path, _ = setup
    gpu = FakeGpu()

    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)
    crash_during_first_measure(monkeypatch, manifest_path, run_dir)
    assert runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export) == 0

    records = load_records(run_dir)
    # The second server warms up again and repeats the crashed measure. Foreign load spoils that one, and it is kept:
    # the server keeps every window it measured.
    assert [(r.kind, r.rep, r.attempt) for r in records] == [
        ("warmup", 0, 1),
        ("measure", 0, 1),
        ("warmup", 0, 2),
        ("measure", 0, 2),
        ("measure", 1, 1),
    ]
    crashed, spoiled = records.pop(1), records.pop(2)
    assert crashed.status == "error" and crashed.calibration is None
    assert spoiled.invalid_reasons == [f"foreign GPU load: pid {FOREIGN_PID} (?) 2048 MiB", PROBE_REASON]
    for record in records:
        assert record.status == "completed", record.error
        # The probe alone makes time and VRAM invalid; the residency is known.
        assert record.invalid_reasons == [PROBE_REASON]
        assert (record.valid_timing, record.valid_memory, record.valid_psnr) == (False, False, True)
        assert (run_dir / record.image_path).is_file()

    info = load_run_info(run_dir)
    assert [(e.lifetime, e.source, e.device_class_id) for e in info.calibration_exports] == [
        (1, "store_file", DEVICE_CLASS_ID),
        (2, "api", DEVICE_CLASS_ID),
    ]
    first, second = info.calibration_exports
    assert first.status is None
    assert json.loads((run_dir / second.status).read_text())["current_device_class_id"] == DEVICE_CLASS_ID
    # Each lifetime's store holds the runs its server created; the crashed one's item never ran a node.
    first_store, second_store = _store(run_dir, first.export), _store(run_dir, second.export)
    assert [run["run_id"] for run in first_store["runs"]] == ["run-1", "run-2"]
    # Every step states the graph's model as the config the case was compiled from has it.
    compiled = {"hash": "blake3:fakehash", "base": "fake", "type": "main", "format": "checkpoint", "variant": "normal"}
    assert [run["graph_models"] for run in first_store["runs"] + second_store["runs"]] == [{"fake-model": compiled}] * (
        len(first_store["runs"]) + len(second_store["runs"])
    )
    assert [p["queue_item_id"] for p in first_store["points"]] == [records[0].queue_item_id]
    later = [records[1], spoiled, records[2]]
    assert [run["run_id"] for run in second_store["runs"]] == [r.calibration.run_id for r in later]
    assert [p["queue_item_id"] for p in second_store["points"]] == [r.queue_item_id for r in later]

    # A runner killed before the last measure: the resumed run's server saves its own store.
    lines = (run_dir / "records.jsonl").read_text().splitlines(keepends=True)
    (run_dir / "records.jsonl").write_text("".join(lines[:4]))
    write_run_info(run_dir, info.model_copy(update={"status": "running"}))
    assert runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export) == 0

    resumed = load_records(run_dir)
    assert [(r.kind, r.rep, r.attempt) for r in resumed[4:]] == [("warmup", 0, 3), ("measure", 1, 1)]
    assert remaining_steps(info.plan, resumed) == []
    third = load_run_info(run_dir).calibration_exports[-1]
    assert (third.lifetime, third.source) == (3, "api")
    assert [p["queue_item_id"] for p in _store(run_dir, third.export)["points"]] == [
        r.queue_item_id for r in resumed[4:]
    ]


def _refuse(manifest_path: Path, at: int | None, status: str, detail: str) -> None:
    refusal = {"at": at, "status": status, "detail": detail}
    (manifest_path.parent / "code" / "calibration-refused").write_text(json.dumps(refusal))


def test_a_refused_case_gets_an_error_record_and_the_run_goes_on(
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
) -> None:
    manifest_path, _ = setup
    _refuse(manifest_path, 2, "422 Unprocessable Entity", "Node n1 calls a saved workflow.")
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)

    # The case's error record fails the report, and the run completes.
    assert runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export) == 1

    records = load_records(run_dir)
    assert [(r.kind, r.rep, r.status) for r in records] == [
        ("warmup", 0, "completed"),
        ("measure", 0, "error"),
        ("measure", 1, "completed"),
    ]
    assert "-> 422: " in records[1].error and "saved workflow" in records[1].error
    info = load_run_info(run_dir)
    assert info.status == "completed"
    [export] = info.calibration_exports
    assert export.source == "api"
    assert [p["queue_item_id"] for p in _store(run_dir, export.export)["points"]] == [
        records[0].queue_item_id,
        records[2].queue_item_id,
    ]


@pytest.mark.parametrize(
    "status, detail",
    [
        ("403 Forbidden", "Admin access required"),
        ("409 Conflict", "Calibration runs on a single generation device, and this machine generates on 2."),
        ("429 Too Many Requests", "Too many unacknowledged idempotency keys"),
    ],
)
def test_a_refusal_that_concerns_every_case_fails_the_run_and_keeps_its_windows(
    status: str,
    detail: str,
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
) -> None:
    manifest_path, _ = setup
    _refuse(manifest_path, 2, status, detail)
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)

    with pytest.raises(CalibrationError, match=rf"refused the calibration run: POST .* -> {status[:3]}: "):
        runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)

    records = load_records(run_dir)
    assert [(r.kind, r.status) for r in records] == [("warmup", "completed")]
    info = load_run_info(run_dir)
    assert info.status == "failed"
    # The scratch root's store is copied before the root goes: the warm-up's windows are kept.
    [export] = info.calibration_exports
    assert export.source == "store_file"
    assert [p["queue_item_id"] for p in _store(run_dir, export.export)["points"]] == [records[0].queue_item_id]


def test_a_store_neither_the_export_nor_the_copy_saves_stays_in_its_scratch_root(
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
) -> None:
    manifest_path, _ = setup
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)
    # A file where the run's calibration/ directory goes: the export's write and the copy's both raise.
    (run_dir / "calibration").write_text("")

    with pytest.raises(runner.RunnerError, match="kept the scratch root"):
        runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)

    info = load_run_info(run_dir)
    assert (info.status, info.calibration_exports) == ("failed", [])
    # The only copy of the lifetime's windows: the scratch root is not deleted.
    root = runner.scratch_root(manifest_path.parent / "data", info.run_id, runner.DEFAULT_ARM)
    store_file = root / "databases" / "working_memory" / f"{DEVICE_CLASS_ID}.json"
    kept = store_file.read_bytes()
    item_ids = [r.queue_item_id for r in load_records(run_dir)]
    assert [p["queue_item_id"] for p in json.loads(kept)["points"]] == item_ids

    # A resume that cannot save the kept store either refuses before a new server's root replaces it.
    write_run_info(run_dir, info.model_copy(update={"status": "running"}))
    with pytest.raises(runner.RunnerError, match="not resuming"):
        runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)
    assert store_file.read_bytes() == kept

    # With the cause fixed, the resume saves the kept store first, then removes the root.
    (run_dir / "calibration").unlink()
    write_run_info(run_dir, load_run_info(run_dir).model_copy(update={"status": "running"}))
    assert runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export) == 0

    [export] = load_run_info(run_dir).calibration_exports
    assert (export.lifetime, export.source) == (1, "store_file")
    assert (run_dir / export.export).read_bytes() == kept
    assert not root.exists()


def test_a_stop_whose_store_cannot_be_saved_ends_stopped_and_keeps_the_root(
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    manifest_path, _ = setup
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)
    (run_dir / "calibration").write_text("")

    def stopped(*args, **kwargs):
        # A Ctrl-C, or the SIGTERM `__main__` turns into one, while the runner saves the export.
        raise KeyboardInterrupt

    monkeypatch.setattr(calibration, "fetch_exports", stopped)

    with pytest.raises(KeyboardInterrupt):
        runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)

    info = load_run_info(run_dir)
    assert info.status == "stopped"
    assert "could not save the calibration store" in caplog.text and "kept the scratch root" in caplog.text
    root = runner.scratch_root(manifest_path.parent / "data", info.run_id, runner.DEFAULT_ARM)
    assert (root / "databases" / "working_memory" / f"{DEVICE_CLASS_ID}.json").is_file()


@pytest.mark.parametrize("save", ["works", "fails"])
def test_a_runner_that_finds_the_run_stopped_saves_its_store_and_keeps_the_stop(
    save: str,
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path, data_dir = setup
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)
    if save == "fails":
        # A file where the run's calibration/ directory goes: the copy raises, as on a full disk.
        (run_dir / "calibration").write_text("")
    store = runner._Session.store

    def store_then_stop(session: runner._Session, record: Record) -> None:
        store(session, record)
        # `stop` marks the run after the first record, and its kill has not reached the runner yet.
        runner.finish_run(run_dir, "stopped")

    monkeypatch.setattr(runner._Session, "store", store_then_stop)
    with pytest.raises(runner.RunStopped):
        runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)

    records = load_records(run_dir)
    assert [(r.kind, r.rep) for r in records] == [("warmup", 0)]
    info = load_run_info(run_dir)
    # The store is recorded, or kept with its root, without undoing the stop.
    assert info.status == "stopped"
    assert not (run_dir / "report.html").exists()
    root = data_dir / "scratch-roots" / f"{run_dir.name}-default"
    if save == "works":
        [export] = info.calibration_exports
        assert (export.lifetime, export.source) == (1, "store_file")
        assert [p["queue_item_id"] for p in _store(run_dir, export.export)["points"]] == [records[0].queue_item_id]
        assert not root.exists()
    else:
        assert info.calibration_exports == []
        kept = json.loads((root / "databases" / "working_memory" / f"{DEVICE_CLASS_ID}.json").read_text())
        assert [p["queue_item_id"] for p in kept["points"]] == [records[0].queue_item_id]


def test_a_server_that_cannot_calibrate_fails_the_run_before_any_step(
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
) -> None:
    manifest_path, _ = setup
    reason = "Calibration measures GPU memory, and this machine generates on cpu."
    (manifest_path.parent / "code" / "calibration-unavailable").write_text(reason)
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)

    with pytest.raises(CalibrationError, match=f"the server cannot calibrate: {reason}"):
        runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)

    assert load_records(run_dir) == []
    info = load_run_info(run_dir)
    assert (info.status, info.calibration_exports) == ("failed", [])


@pytest.mark.parametrize(
    ("failure", "ending"),
    [
        ("survives the kill", "completes"),
        ("kill refused", "completes"),
        ("survives the kill", "stop"),
        ("survives the kill", "interrupt"),
        ("survives the kill", "second interrupt"),
    ],
)
def test_a_server_that_may_outlive_its_kill_keeps_its_scratch_root_and_store_until_stop_ends_it(
    failure: str,
    ending: str,
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A server stuck in the GPU driver outlives the kill; another user's refuses it. Either may still write its store.
    # The run ends after its steps; or `stop` marks it after the first step, whose kill misses the runner; or a Ctrl-C
    # comes there, and with "second interrupt" another one during the wait for the server's exit.
    manifest_path, data_dir = setup
    gpu = FakeGpu()
    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)
    store = runner._Session.store
    launched: server.ServerProcess | None = None
    identities = {}

    def fail_stop(process: server.ServerProcess) -> None:
        nonlocal launched
        launched = process
        identities["server_launcher"] = runner.process_identity(process.process.pid)
        identities["server"] = runner.process_identity(process.pid)
        if ending == "second interrupt":
            raise KeyboardInterrupt
        raise server.TerminationError(failure, [identities["server"]])

    def fail_kill(identity: list[float] | None) -> bool:
        if identity is None:
            return False
        if failure == "kill refused":
            raise psutil.AccessDenied(int(identity[0]))
        return True

    def store_then_end(session: runner._Session, record: Record) -> None:
        store(session, record)
        if ending == "stop":
            runner.finish_run(run_dir, "stopped")
        elif ending in ("interrupt", "second interrupt"):
            raise KeyboardInterrupt

    raised = {"completes": runner.RunnerError, "stop": runner.RunStopped}.get(ending, KeyboardInterrupt)
    try:
        with monkeypatch.context() as m:
            # Simulate both failed OS kills at their boundaries. The heartbeat, survivor checks and
            # later CLI stop still act on the real server, whose process and job we keep until cleanup.
            m.setattr(server.ServerProcess, "stop", fail_stop)
            m.setattr(runner, "kill_identified", fail_kill)
            m.setattr(runner._Session, "store", store_then_end)
            with pytest.raises(raised):
                runner.run(run_dir, gpu_factory=lambda _: gpu.gpu(), export=_export)
        assert launched is not None

        info = load_run_info(run_dir)
        # A stop or an interrupt stays a stop; the kept root is logged.
        assert info.status == ("failed" if ending == "completes" else "stopped")
        assert ending == "completes" or "may still run after its kill" in caplog.text
        # What names the server for `stop` and `resume`.
        heartbeat = runner.read_heartbeat(run_dir)
        for role in runner.SERVER_ROLES:
            assert runner.same_process(heartbeat[role], identities[role]), (heartbeat[role], identities[role])
            assert runner.is_alive(heartbeat[role]), (role, heartbeat[role], launched.end_status())
        # The store the export saved while the server ran, if it got that far; the root that holds the store stays,
        # and nothing is copied from it.
        exported = ["api"] if ending == "completes" else []
        assert [e.source for e in info.calibration_exports] == exported
        root = runner.scratch_root(data_dir, info.run_id, runner.DEFAULT_ARM)
        store_file = root / "databases" / "working_memory" / f"{DEVICE_CLASS_ID}.json"
        assert store_file.is_file()

        # A later `stop` kills the server, then saves the store and removes the root. This process is the runner.
        kill_recorded = cli.kill_recorded
        monkeypatch.setattr(
            cli, "kill_recorded", lambda processes: kill_recorded([p for p in processes if p[0] != "runner"])
        )
        assert main(["stop", str(run_dir)]) == 0
        assert not any(runner.is_alive(heartbeat[role]) for role in runner.SERVER_ROLES)
        assert not root.exists()
        assert [e.source for e in load_run_info(run_dir).calibration_exports] == [*exported, "store_file"]
    finally:
        if launched is not None:
            launched.stop()
