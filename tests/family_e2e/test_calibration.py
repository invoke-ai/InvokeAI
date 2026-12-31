"""Calibration runs against the fake server: the calibrate route instead of enqueue_batch, refusals per case or for
the run, and the store of every server lifetime saved into the run."""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import psutil
import pytest
import torch
import yaml

import scripts.family_e2e.__main__ as cli
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records import UnknownModelException
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import (
    CalibrationGraphError,
    WorkingMemoryCalibrationRequest,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.util import sd_vae_precision
from invokeai.backend.util.devices import TorchDevice
from scripts.family_e2e import calibration, runner, server
from scripts.family_e2e.__main__ import main
from scripts.family_e2e.calibration import PROBE_REASON, CalibrationError
from scripts.family_e2e.client import ApiError, InvokeClient
from scripts.family_e2e.records import (
    ModelIdentity,
    Record,
    load_records,
    load_run_info,
    remaining_steps,
    write_run_info,
)
from tests.family_e2e.test_flow import (
    FOREIGN_PID,
    MODEL,
    FakeGpu,
    crash_during_first_measure,
    isolated_runner,  # noqa: F401 - fixture
    setup,  # noqa: F401 - fixture
)
from tests.fixtures.working_memory_calibration import calibration_service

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

    with pytest.raises(CalibrationError, match=rf"refused the calibration step: POST .* -> {status[:3]}: "):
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
            assert heartbeat[role] == identities[role]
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


class _ServiceClient:
    """The routes `calibration.submit` calls, answered by a real calibration service: the SD decode query, and the
    request validated as the calibrate route validates it, and the run queued."""

    def __init__(self, service) -> None:
        self.service, self.posted = service, []

    def get(self, path: str, **params) -> dict:
        model_key = path.split("/")[-3]
        assert path == calibration.SD_DECODE_PATH.format(key=model_key)
        try:
            return self.service.get_sd_decode(model_key, **params).model_dump(mode="json")
        except (UnknownModelException, CalibrationGraphError) as error:
            # As the route answers them.
            status = 404 if isinstance(error, UnknownModelException) else 422
            raise ApiError(f"GET {path} -> {status}: {error}", status) from error

    def post(self, path: str, body: dict) -> dict:
        model_key = path.split("/")[-3]
        request = WorkingMemoryCalibrationRequest.model_validate(body)
        self.posted.append(request)
        return asyncio.run(self.service.create_run(model_key, request, "system")).model_dump(mode="json")


def _model_field(key: str, type: str) -> dict:
    return {"key": key, "hash": f"blake3:{key}", "name": key, "base": "sdxl", "type": type}


def _edge(source: str, destination: str) -> dict:
    return {"source": {"node_id": source, "field": "vae"}, "destination": {"node_id": destination, "field": "vae"}}


def _reservation(estimator: str, height: int, width: int, dtype: str, device: torch.device) -> int:
    """About MIOpen under Windows: bf16 takes three times what fp16 does. On the 24 GB test card a calibration measures
    1856x1856 in fp16 and not in bf16, and 1024x1024 in either."""
    return 3000 * height * width * {"fp16": 1, "bf16": 3, "fp32": 4}[dtype]


@dataclass
class _Sdxl:
    """A calibration service with SDXL main models and a standalone VAE, on a CUDA device with bf16 unless `fallback`
    says what a device without it falls back to."""

    client: _ServiceClient
    queue: SessionQueue

    records: dict

    def submit(
        self,
        vae: str,
        fp32: bool = False,
        size: tuple[int, int] = (1024, 1024),
        noise=None,
        l2i: dict | None = None,
        second_vae: str | None = None,
    ):
        """Submits a graph decoding with the model's own VAE (`sdxl`) or the standalone one behind a seamless node, for
        a case of `size`, its noise `noise` where given and its decode node with the fields `l2i`; `second_vae` adds a
        second decode node with that standalone VAE. Returns the queue item and the run."""
        nodes = {
            "loader": {"id": "loader", "type": "sdxl_model_loader", "model": _model_field("sdxl", "main")},
            "l2i": {"id": "l2i", "type": "l2i", "fp32": fp32, **(l2i or {})},
        }
        if noise is not None:
            nodes["noise"] = {"id": "noise", "type": "noise", "width": noise[0], "height": noise[1]}
        edges = [_edge("loader", "l2i")]
        keys = ["sdxl"]
        if vae != "sdxl":
            nodes["vae"] = {"id": "vae", "type": "vae_loader", "vae_model": _model_field(vae, "vae")}
            nodes["seamless"] = {"id": "seamless", "type": "seamless"}
            edges = [_edge("vae", "seamless"), _edge("seamless", "l2i")]
            keys.append(vae)
        if second_vae is not None:
            nodes["vae-2"] = {"id": "vae-2", "type": "vae_loader", "vae_model": _model_field(second_vae, "vae")}
            nodes["l2i-2"] = {"id": "l2i-2", "type": "l2i", "fp32": False}
            edges.append(_edge("vae-2", "l2i-2"))
            keys.append(second_vae)
        batch = {"graph": {"id": "graph", "nodes": nodes, "edges": edges}}
        models = [
            ModelIdentity(
                key=key,
                name=key,
                base="sdxl",
                type="vae" if key.endswith("vae") else "main",
                format=None,
                variant=None,
                hash=f"blake3:{key}",
                source=None,
            )
            for key in keys
        ]
        item_id, submission = calibration.submit(self.client, "sdxl", batch, models, size)
        item = self.queue.dequeue()
        assert item is not None and item.item_id == item_id
        return item, submission.run_id

    def admit(self, submitted) -> str | None:
        return self.client.service.admit(*submitted)


@pytest.fixture
def sdxl(tmp_path: Path, mock_invoker: Invoker, mock_sqlite_database: Database, monkeypatch: pytest.MonkeyPatch):
    def build(setting: str = "float16", fallback: torch.dtype = torch.bfloat16, force_tiled: bool = False) -> _Sdxl:
        config = InvokeAIAppConfig(sd_vae_half_precision=setting)
        monkeypatch.setattr(sd_vae_precision, "get_config", lambda: config)
        monkeypatch.setattr(sd_vae_precision, "_float16_unsafe", {})
        monkeypatch.setattr(sd_vae_precision, "float16_fallback_dtype", lambda device: fallback)
        # What the loaders' dtype rules read from a CUDA device, which this machine need not have.
        monkeypatch.setattr(TorchDevice, "choose_torch_dtype", classmethod(lambda cls, device=None: torch.float16))
        monkeypatch.setattr(TorchDevice, "dtype_avoiding_float16", classmethod(lambda cls, dtype, device: dtype))
        monkeypatch.setattr(
            TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device=None: torch.bfloat16)
        )
        mock_invoker.services.configuration.force_tiled_decode = force_tiled
        queue = SessionQueue(mock_sqlite_database)
        mock_invoker.services.session_queue = queue
        records = {
            key: SimpleNamespace(
                key=key,
                name=key,
                hash=f"blake3:{key}",
                base=BaseModelType.StableDiffusionXL,
                type=ModelType.VAE if key == "fixed-vae" else ModelType.Main,
                format=None,
                variant=None,
                path=key,
            )
            for key in ("sdxl", "sdxl-b", "fixed-vae")
        }
        model_manager = MagicMock()

        def get_model(key: str) -> SimpleNamespace:
            if key not in records:
                raise UnknownModelException(key)
            return records[key]

        model_manager.store.get_model.side_effect = get_model
        model_manager.store.all_models.return_value = list(records.values())
        mock_invoker.services.model_manager = model_manager
        queue.start(mock_invoker)
        service = calibration_service(
            tmp_path,
            vae_dtypes=None,
            untiled_decode_reservation=_reservation,
            # A tiled pass costs its tile.
            tiled_decode_reservation=lambda height, width, tile, dtype, device: _reservation(
                "vae.sd", tile, tile, dtype, device
            ),
        )
        service.start(mock_invoker)
        return _Sdxl(_ServiceClient(service), queue, records)

    return build


@pytest.mark.parametrize("vae", ["sdxl", "fixed-vae"])
@pytest.mark.parametrize(
    "setting, fp32, planned",
    [("float16", False, "fp16"), ("float16", True, "fp32"), ("bfloat16", False, "bf16")],
)
def test_a_submitted_sd_decode_passes_the_servers_admission(
    vae: str, setting: str, fp32: bool, planned: str, sdxl
) -> None:
    server = sdxl(setting)

    submitted = server.submit(vae, fp32)

    assert server.client.posted[0].planned_decode.dtype == planned
    assert server.admit(submitted) is None
    # The stale-plan check stays: once the VAE that feeds the decode overflowed in float16, the same request is stale.
    sd_vae_precision._float16_unsafe[vae] = None
    assert (server.admit(submitted) is None) == (planned != "fp16")


@pytest.mark.parametrize("vae", ["sdxl", "fixed-vae"])
@pytest.mark.parametrize("force_tiled", [False, True], ids=["planned", "forced tiling, so no plan cases"])
@pytest.mark.parametrize(
    "setting, fallback, overflowed, decodes_in",
    [("float16", torch.bfloat16, True, "bf16"), ("bfloat16", torch.float32, False, "fp32")],
    ids=["overflowed in float16", "a device without bf16"],
)
def test_the_submitted_dtype_is_the_one_the_server_decodes_in(
    vae: str, force_tiled: bool, setting: str, fallback: torch.dtype, overflowed: bool, decodes_in: str, sdxl
) -> None:
    """The setting alone would give fp16 for an overflowed VAE, and bf16 where `bfloat16` decodes in fp32."""
    server = sdxl(setting, fallback, force_tiled)
    if overflowed:
        sd_vae_precision._float16_unsafe[vae] = None

    warmup = server.submit(vae)
    measure = server.submit(vae)

    assert [r.planned_decode.dtype for r in server.client.posted] == [decodes_in] * 2
    assert server.admit(warmup) is None and server.admit(measure) is None


@pytest.mark.parametrize(
    "size, noise",
    [((1856, 1856), None), ((512, 512), (1856, 1856))],
    ids=["the case's size", "noise a canvas graph scaled up"],
)
def test_a_decode_too_large_for_the_dtype_its_vae_decodes_in_now_is_not_submitted(
    size: tuple[int, int], noise: tuple[int, int] | None, sdxl
) -> None:
    server = sdxl()
    server.submit("sdxl", size=size, noise=noise)
    sd_vae_precision._float16_unsafe["sdxl"] = None

    with pytest.raises(calibration.CaseRefused, match="overflowed in float16 .* 1856x1856 decode in bf16 does not fit"):
        server.submit("sdxl", size=size, noise=noise)

    assert len(server.client.posted) == 1


@pytest.mark.parametrize("side, fp32", [(2560, False), (1856, True)], ids=["fp16", "fp32"])
def test_a_decode_over_the_budget_in_the_configured_dtype_is_submitted(side: int, fp32: bool, sdxl) -> None:
    """No VAE left the dtype the settings ask for: the size is the manifest's choice, and the case runs as it did."""
    server = sdxl()
    query = server.client.service.get_sd_decode("sdxl", width=side, height=side, fp32=fp32, tiled=False, tile_size=0)
    assert not query.fits_budget

    submitted = server.submit("sdxl", fp32, size=(side, side))

    assert server.admit(submitted) is None


@pytest.mark.parametrize("tile_size, submitted", [(0, True), (2048, False)], ids=["the VAE's tile", "a covering tile"])
def test_a_tiled_decode_after_an_overflow_is_held_to_the_pass_that_runs(tile_size: int, submitted: bool, sdxl) -> None:
    server = sdxl()
    sd_vae_precision._float16_unsafe["sdxl"] = None
    l2i = {"tiled": True, "tile_size": tile_size}

    if not submitted:
        with pytest.raises(calibration.CaseRefused, match="does not fit"):
            server.submit("sdxl", size=(1856, 1856), l2i=l2i)
        return
    item = server.submit("sdxl", size=(1856, 1856), l2i=l2i)

    assert server.client.posted[0].planned_decode.dtype == "bf16"
    assert server.admit(item) is None


def test_every_decode_node_is_held_to_the_budget(sdxl) -> None:
    """The second decode's VAE overflowed; the first one's did not."""
    server = sdxl()
    sd_vae_precision._float16_unsafe["fixed-vae"] = None

    with pytest.raises(calibration.CaseRefused, match="the VAE fixed-vae overflowed"):
        server.submit("sdxl", size=(1856, 1856), second_vae="fixed-vae")

    assert server.client.posted == []


@pytest.mark.parametrize("vae, status", [("gone-vae", 404), ("fixed-vae", 422)], ids=["removed", "moved to the CPU"])
def test_a_case_whose_query_the_server_refuses_is_refused_and_not_submitted(vae: str, status: int, sdxl) -> None:
    server = sdxl()
    server.records["fixed-vae"].cpu_only = True

    with pytest.raises(calibration.CaseRefused, match=rf"refused the calibration step: GET .* -> {status}: "):
        server.submit(vae)

    assert server.client.posted == []


def _sd_case(case_id: str, model: str, side: int) -> dict:
    return {"id": case_id, "model": model, "mode": "txt2img", "steps": 4, "sizes": [[side, side]]}


@pytest.mark.parametrize("side, later", [(1856, "not submitted"), (1024, "completed")])
def test_after_a_warmup_overflowed_every_later_step_goes_by_what_the_vae_decodes_in_now(
    side: int,
    later: str,
    setup: tuple[Path, Path],  # noqa: F811 - fixture
    isolated_runner: None,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
    sdxl,
) -> None:
    """Models A, B, A share a standalone VAE, which overflows in B's warm-up. B's measures and A's next warm-up go in
    bf16, and a case that no longer fits in it is not submitted."""
    manifest_path, _ = setup
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["families"][0]["cases"] = [
        _sd_case("a", "sdxl", 1024),
        _sd_case("b", "sdxl-b", side),
        _sd_case("a-again", "sdxl", 1024),
    ]
    manifest_path.write_text(yaml.safe_dump(manifest))
    records = [
        {**_model_field(key, type), "format": None, "variant": None, "path": key, "source": None}
        for key, type in (("sdxl", "main"), ("sdxl-b", "main"), ("fixed-vae", "vae"))
    ]
    (manifest_path.parent / "code" / "models.json").write_text(json.dumps(records))
    server = sdxl()
    admissions: list[tuple[str, str, str | None]] = []
    get, post = InvokeClient.get, InvokeClient.post

    def routed_get(invoke_client: InvokeClient, path: str, **params):
        if path.endswith("/working_memory/sd_decode"):
            return server.client.get(path, **params)
        return get(invoke_client, path, **params)

    def routed_post(invoke_client: InvokeClient, path: str, body=None):
        """The real service takes and admits the run; the fake server then runs, or fails, its item."""
        if not path.endswith("/working_memory/calibrate"):
            return post(invoke_client, path, body)
        model_key = path.split("/")[-3]
        # The fake server's output node is no invocation the real service knows.
        nodes = {node_id: node for node_id, node in body["graph"]["nodes"].items() if node_id != "output"}
        created = server.client.post(path, {**body, "graph": {**body["graph"], "nodes": nodes}})
        item = server.queue.dequeue()
        refusal = server.client.service.admit(item, created["run_id"])
        dtype = body["planned_decode"]["dtype"]
        admissions.append((model_key, dtype, refusal))
        # B's VAE overflows in the first decode B runs.
        overflows = model_key == "sdxl-b" and dtype == "fp16"
        if overflows:
            sd_vae_precision._float16_unsafe["fixed-vae"] = None
        if refusal is not None or overflows:
            (manifest_path.parent / "code" / "fail-next-item").write_text(refusal or "float16 overflow")
        server.queue.complete_queue_item(item.item_id)
        return post(invoke_client, path, body)

    monkeypatch.setattr(InvokeClient, "get", routed_get)
    monkeypatch.setattr(InvokeClient, "post", routed_post)

    def export(request: dict, work_dir: Path) -> dict:
        cases = []
        for case in request["cases"]:
            nodes = {
                "loader": {
                    "id": "loader",
                    "type": "sdxl_model_loader",
                    "model": _model_field(case["model_key"], "main"),
                },
                "vae": {"id": "vae", "type": "vae_loader", "vae_model": _model_field("fixed-vae", "vae")},
                "noise": {"id": "noise", "type": "noise", "width": case["width"], "height": case["height"]},
                "l2i": {"id": "l2i", "type": "l2i", "fp32": False, "is_intermediate": True},
                "output": {"id": "output", "type": "fake_l2i", "is_intermediate": False, "width": 64, "height": 48},
            }
            for node_id in ("loader", "vae", "noise"):
                nodes[node_id]["is_intermediate"] = True
            graph = {"id": "graph", "nodes": nodes, "edges": [_edge("vae", "l2i")]}
            cases.append({"id": case["id"], "batch": {"graph": graph, "data": []}, "components": {}})
        return {"version": 1, "cases": cases}

    run_dir = runner.new_run(manifest_path, [], [], calibrate=True)
    assert runner.run(run_dir, gpu_factory=lambda _: FakeGpu().gpu(), export=export) == 1

    outcomes = [
        (r.case_id, r.kind, "not submitted" if (r.error or "").startswith("not submitted") else r.status)
        for r in load_records(run_dir)
    ]
    assert outcomes == [
        ("a", "warmup", "completed"),
        ("a", "measure", "completed"),
        ("a", "measure", "completed"),
        ("b", "warmup", "failed"),
        ("b", "measure", later),
        ("b", "measure", later),
        ("a-again", "warmup", "completed"),
        ("a-again", "measure", "completed"),
        ("a-again", "measure", "completed"),
    ]
    # The server refused none of them: each was sent in the dtype its VAE decodes in then.
    assert all(refusal is None for _, _, refusal in admissions)
    assert [dtype for key, dtype, _ in admissions if key == "sdxl"] == ["fp16"] * 3 + ["bf16"] * 3
