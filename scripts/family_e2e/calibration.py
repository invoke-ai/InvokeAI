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
SD_DECODE_PATH = "/api/v2/models/i/{key}/working_memory/sd_decode"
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
    """One case is not measured: the server refused its calibration run or the query before it (`CASE_REFUSALS`), or the
    runner did not submit it (`planned_decode`)."""


def check_available(client: InvokeClient) -> None:
    status = client.get(STATUS_PATH)
    if not status.get("available"):
        raise CalibrationError(f"the server cannot calibrate: {status.get('unavailable_reason')}")


def planned_decode(client: InvokeClient, graph: dict[str, Any], size: tuple[int, int]) -> dict[str, str] | None:
    """The `planned_decode` of a graph with an SD1/SDXL decode node (`l2i`): the VAE that feeds it and the dtype it
    decodes in. The server refuses such a run without it, and once its VAE would decode in another dtype.

    The server is asked for the dtype each time: a VAE that overflows in float16 decodes in its fallback from then on,
    which can need several times the memory. Raises `CaseRefused` for a decode in that fallback whose pass at its size is
    over a calibration plan's decode budget; a decode in the configured dtype is submitted whatever its size, which the
    manifest's author chose for it. The decode has the size of the graph's noise, which a canvas graph may scale up, else
    `size`, the case's (width, height).

    None for a graph without an `l2i`, or whose VAE comes from a node this does not know: the server says why it
    refuses.
    """
    nodes = graph["nodes"]
    sources = {
        edge["destination"]["node_id"]: edge["source"]["node_id"]
        for edge in graph["edges"]
        if edge["destination"]["field"] == "vae"
    }
    width, height = next(((n["width"], n["height"]) for n in nodes.values() if n["type"] == "noise"), size)
    planned = None
    for node_id, node in nodes.items():
        if node["type"] != "l2i":
            continue
        source = sources.get(node_id)
        while source is not None and nodes[source]["type"] == "seamless":
            source = sources.get(source)
        if source is None or (field := VAE_SOURCES.get(nodes[source]["type"])) is None:
            return None
        vae_key = nodes[source][field]["key"]
        decode = client.get(
            SD_DECODE_PATH.format(key=quote(vae_key, safe="")),
            width=width,
            height=height,
            fp32=bool(node.get("fp32")),
            tiled=bool(node.get("tiled")),
            tile_size=node.get("tile_size") or 0,
        )
        if decode["float16_fallback"] and not decode["fits_budget"]:
            raise CaseRefused(
                f"not submitted: the VAE {vae_key} overflowed in float16 and decodes in {decode['dtype']} now, and a "
                f"{width}x{height} decode in {decode['dtype']} does not fit the GPU memory a calibration can use here"
            )
        planned = planned or {"vae_key": vae_key, "dtype": decode["dtype"]}
    return planned


def submit(
    client: InvokeClient,
    model_key: str,
    batch: dict[str, Any],
    models: Iterable[ModelIdentity],
    size: tuple[int, int],
) -> tuple[int, CalibrationSubmission]:
    """Starts a calibration run of the batch's graph and data; returns its one queue item and the run.

    `models` are the graph's models as the configs it was compiled from have them (`RunInfo.case_models`): the server
    refuses the run when a model's record differs from that now, so the graph measures what was compiled.
    `size` is the case's (width, height) (`planned_decode`).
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
        if decode := planned_decode(client, batch["graph"], size):
            body["planned_decode"] = decode
        created = client.post(f"/api/v2/models/i/{quote(model_key, safe='')}/working_memory/calibrate", body)
    except ApiError as e:
        refused = CaseRefused if e.status_code in CASE_REFUSALS else CalibrationError
        raise refused(f"the server refused the calibration step: {e}") from e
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
