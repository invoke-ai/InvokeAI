"""Calibration runs: each step goes through the server's working-memory calibrate route instead of enqueue_batch.

The server measures every model operation of such a queue item with its working-memory probe and keeps the windows in
its calibration store, one file per device class under `<db_dir>/working_memory/` of the scratch root. The scratch root
goes at the end of each server lifetime, so every lifetime saves its store into the run's `calibration/` first: the
export route's bytes and the status while the server still runs, or the store file itself when the server died or was
stopped. `scripts/working_memory/build_shipped.py` turns the exports into shipped working-memory data.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from scripts.family_e2e.client import ApiError, InvokeClient
from scripts.family_e2e.records import (
    CalibrationExport,
    CalibrationSubmission,
    ModelIdentity,
    RunInfo,
    write_bytes_atomic,
    write_run_info,
)
from scripts.family_e2e.server import SCRATCH_PATHS

CALIBRATION_DIR = "calibration"
STATUS_PATH = "/api/v2/models/working_memory/status"
EXPORT_PATH = "/api/v2/models/working_memory/export"
PLAN_PATH = "/api/v2/models/i/{key}/working_memory/plan"
RUNTIME_CONFIG_PATH = "/api/v1/app/runtime_config"
# The nodes an SD1/SDXL VAE comes from, with the field that names its model; `seamless` passes it on.
VAE_SOURCES = {"vae_loader": "vae_model", "main_model_loader": "model", "sdxl_model_loader": "model"}
# The store's directory under the root's db_dir (invokeai/app/api/dependencies.py) and its file names
# (working_memory_calibration_store.py). Copied, not imported: the tool must not import invokeai, which imports torch.
STORE_DIR = "working_memory"
STORE_FILE = re.compile(r"^[0-9a-f]{16}\.json$")
PROBE_REASON = "calibration run: the probe synchronizes and empties the allocator cache around every model operation"


CASE_REFUSALS = (404, 422)
"""Calibrate refusals that concern one case (an unknown model, a graph the run cannot measure); the step gets an error
record and the run goes on. Any other error response would refuse every later step too."""


class CalibrationError(RuntimeError):
    """The server cannot run a calibration run, or refused one."""


class CaseRefused(CalibrationError):
    """The server refused one case's calibration run (`CASE_REFUSALS`)."""


def check_available(client: InvokeClient) -> None:
    status = client.get(STATUS_PATH)
    if not status.get("available"):
        raise CalibrationError(f"the server cannot calibrate: {status.get('unavailable_reason')}")


Plans = dict[str, dict[str, Any]]
"""The calibration plan of each model asked for one, by model key. It holds what the server's VAEs decoded in then: drop a
model's plan once one of its items did not complete, since its VAE may have overflowed in float16."""


def _half_dtype(client: InvokeClient, model_key: str, vae_key: str, plans: Plans) -> str:
    """The dtype the VAE `vae_key` decodes in when the node does not ask for fp32.

    From the model's calibration plan, which names what the server runs (the setting, a VAE that overflowed in float16,
    a device without bf16). The plan names only the model's own or default VAE, and nothing when it is unsupported: then
    the server's `sd_vae_half_precision` alone decides here.
    """
    if (plan := plans.get(model_key)) is None:
        plan = plans[model_key] = client.get(PLAN_PATH.format(key=quote(model_key, safe="")))
    measured = {
        decode["dtype"]
        for case in plan["cases"]
        if (decode := case.get("planned_decode")) and decode["vae_key"] == vae_key
    }
    if measured:
        # With the dtypes no case measures (`decode_<dtype>: ...`), every dtype the VAE decodes in: fp32 alone where the
        # half precision is fp32 itself.
        dtypes = measured | {note.split(":")[0].removeprefix("decode_") for note in plan["not_covered"]}
        return next((dtype for dtype in ("bf16", "fp16") if dtype in dtypes), "fp32")
    setting = client.get(RUNTIME_CONFIG_PATH)["config"]["sd_vae_half_precision"]
    return "bf16" if setting == "bfloat16" else "fp16"


def planned_decode(client: InvokeClient, model_key: str, graph: dict[str, Any], plans: Plans) -> dict[str, str] | None:
    """The `planned_decode` of a graph with an SD1/SDXL decode node (`l2i`): the VAE that feeds it and the dtype it
    decodes in. The server refuses such a run without it, and once its VAE would decode in another dtype.

    None for a graph without an `l2i`, or whose VAE comes from a node this does not know: the server says why it
    refuses.
    """
    nodes = graph["nodes"]
    sources = {
        edge["destination"]["node_id"]: edge["source"]["node_id"]
        for edge in graph["edges"]
        if edge["destination"]["field"] == "vae"
    }
    for node_id, node in nodes.items():
        if node["type"] != "l2i":
            continue
        source = sources.get(node_id)
        while source is not None and nodes[source]["type"] == "seamless":
            source = sources.get(source)
        if source is None or (field := VAE_SOURCES.get(nodes[source]["type"])) is None:
            return None
        vae_key = nodes[source][field]["key"]
        dtype = "fp32" if node.get("fp32") else _half_dtype(client, model_key, vae_key, plans)
        return {"vae_key": vae_key, "dtype": dtype}
    return None


def submit(
    client: InvokeClient, model_key: str, batch: dict[str, Any], models: Iterable[ModelIdentity], plans: Plans
) -> tuple[int, CalibrationSubmission]:
    """Starts a calibration run of the batch's graph and data; returns its one queue item and the run.

    `models` are the graph's models as the configs it was compiled from have them (`RunInfo.case_models`): the server
    refuses the run when a model's record differs from that now, so the graph measures what was compiled.
    `plans` holds the server's plans asked for so far (`Plans`); pass one mapping per server lifetime.
    A refusal raises `CaseRefused` for a `CASE_REFUSALS` status and CalibrationError for any other error response.
    Each server lifetime has a fresh queue and store and the tool submits each attempt once, so it sends no retry key.
    """
    graph_models = {
        model.key: {
            "hash": model.hash,
            "base": model.base,
            "type": model.type,
            "format": model.format,
            "variant": model.variant,
        }
        for model in models
    }
    body: dict[str, Any] = {"graph": batch["graph"], "graph_models": graph_models}
    if batch.get("data"):
        body["data"] = batch["data"]
    try:
        if decode := planned_decode(client, model_key, batch["graph"], plans):
            body["planned_decode"] = decode
        created = client.post(f"/api/v2/models/i/{quote(model_key, safe='')}/working_memory/calibrate", body)
    except ApiError as e:
        refused = CaseRefused if e.status_code in CASE_REFUSALS else CalibrationError
        raise refused(f"the server refused the calibration run: {e}") from e
    if len(created["item_ids"]) != 1:
        raise CalibrationError(f"expected one queue item from the calibration run, got {len(created['item_ids'])}")
    submission = CalibrationSubmission(run_id=created["run_id"], device_class_id=created["device_class_id"])
    return created["item_ids"][0], submission


Stores = list[tuple[str, bytes]]
"""(device class id, store bytes) per saved store."""


def save(run_dir: Path, info: RunInfo, stores: Stores, status: bytes | None) -> list[CalibrationExport]:
    """Writes one lifetime's stores into the run's `calibration/` and lists them in `info`, which it writes to run.json.
    Stores from the export routes come with the status; store files copied from a scratch root come without one. Hold
    the run lock with `info` read under it: `runner.save_calibration` does."""
    source: Literal["api", "store_file"] = "store_file" if status is None else "api"
    lifetime = max((e.lifetime for e in info.calibration_exports), default=0) + 1
    (run_dir / CALIBRATION_DIR).mkdir(exist_ok=True)
    status_path = None
    if status is not None:
        status_path = f"{CALIBRATION_DIR}/{info.run_id}-{lifetime}-status.json"
        write_bytes_atomic(run_dir / status_path, status)
    saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    exports = []
    for device_class_id, raw in stores:
        path = f"{CALIBRATION_DIR}/{info.run_id}-{lifetime}-{device_class_id}.json"
        write_bytes_atomic(run_dir / path, raw)
        exports.append(
            CalibrationExport(
                lifetime=lifetime,
                device_class_id=device_class_id,
                export=path,
                status=status_path,
                source=source,
                saved_at=saved_at,
            )
        )
    info.calibration_exports.extend(exports)
    write_run_info(run_dir, info)
    return exports


def fetch_exports(client: InvokeClient, device_class_ids: Iterable[str]) -> tuple[Stores, bytes]:
    """The store of every device class the lifetime's runs were created for, and the status, from the export routes."""
    stores = [
        (device_class_id, client.get_bytes(EXPORT_PATH, device_class_id=device_class_id))
        for device_class_id in sorted(set(device_class_ids))
    ]
    return stores, client.get_bytes(STATUS_PATH)


def read_store_files(scratch_root: Path) -> Stores:
    """The store files of a scratch root whose server is gone; none when it has none."""
    store_dir = scratch_root / SCRATCH_PATHS["db_dir"] / STORE_DIR
    files = sorted(p for p in store_dir.glob("*.json") if STORE_FILE.match(p.name)) if store_dir.is_dir() else []
    return [(path.stem, path.read_bytes()) for path in files]
