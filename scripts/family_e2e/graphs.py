"""Graphs for the cases: the exporter request, the web exporter call, and the runner's batch policy.

The web exporter builds each case's batch with the real frontend graph builders (contract 1 in
`.scratch/agents/family-e2e/contract.md`). The runner then disables the invocation cache on every node, so repeated
runs really execute, and hashes the result so a frontend graph change shows up against the reference.
"""

from __future__ import annotations

import copy
import hashlib
import ipaddress
import json
import logging
import shutil
import subprocess
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.family_e2e.client import UploadedImage
from scripts.family_e2e.manifest import TOOL_CHECKOUT, ResolvedCase
from scripts.family_e2e.server import TerminationError, spawn_in_job, terminate

logger = logging.getLogger("family_e2e")

EXPORT_VERSION = 2
WEB_DIR = TOOL_CHECKOUT / "invokeai" / "frontend" / "web"
EXPORT_TIMEOUT_S = 600
EXPORT_REQUEST_FILE = "export-request.json"
"""In the exporter's work directory; holds every model config of the server, paths included."""
IDEOGRAM4_DENOISE = "ideogram4_denoise"
# The step count of each Ideogram 4 sampler preset (PRESETS in invokeai/backend/ideogram4/sampler_configs.py). The tool
# imports no invokeai code, which would pull in torch; a test keeps the two in step.
IDEOGRAM4_PRESET_STEPS = {"V4_QUALITY_48": 48, "V4_DEFAULT_20": 20, "V4_TURBO_12": 12}
# Hosts that name a machine only on its own network.
LOCAL_HOST_SUFFIXES = (".local", ".localhost")


class ExportError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedGraph:
    batch: dict[str, Any]
    """The `batch` body for enqueue_batch."""
    graph_hash: str
    model_keys: frozenset[str]
    """Keys of every model the graph names (main model, components, LoRAs, control models; `graph_model_keys`)."""
    components: dict[str, str]
    """The exporter's resolved component choice, for provenance."""
    step_counts: dict[str, int]
    """The denoise step count of each node that states the one it runs (`denoise_step_counts`), by node id."""


def flag_missing_models(models: list[dict[str, Any]], missing: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The model list with `is_missing` set on registered models whose files are gone, as Generate reads the library.

    The exporter then skips them as default components like Generate does.
    """
    missing_keys = {model["key"] for model in missing}
    return [{**model, "is_missing": True} if model["key"] in missing_keys else model for model in models]


def build_export_request(
    cases: list[ResolvedCase],
    models: list[dict[str, Any]],
    capabilities: Any,
    uploads: dict[str, dict[tuple[str, bool], UploadedImage]],
) -> dict[str, Any]:
    """`uploads` maps each case key's (manifest input path, used at the case size) to the uploaded image."""
    request_cases = []
    for case in cases:
        spec = case.spec
        images = uploads[case.case_key]
        request_cases.append(
            {
                "id": case.case_key,
                "mode": spec.mode,
                "model_key": spec.model,
                "components": spec.components,
                "width": case.width,
                "height": case.height,
                "steps": spec.steps,
                "seed": case.seed,
                "positive_prompt": case.prompt,
                "negative_prompt": case.negative_prompt,
                "loras": [{"key": lora.key, "weight": lora.weight} for lora in spec.loras],
                "reference_images": [
                    {"image_name": image.name, "width": image.width, "height": image.height}
                    for image in (images[(path, False)] for path in spec.reference_images)
                ],
                "init_image": (
                    None
                    if spec.init_image is None
                    else {"image_name": images[(spec.init_image.path, True)].name, "strength": spec.init_image.strength}
                ),
                "control": [
                    {
                        "model_key": c.model,
                        "image_name": images[(c.image, True)].name,
                        "weight": c.weight,
                        "begin": c.begin,
                        "end": c.end,
                    }
                    for c in spec.control
                ],
                "settings": spec.settings,
            }
        )
    return {"version": EXPORT_VERSION, "models": models, "capabilities": capabilities, "cases": request_cases}


def run_pnpm_exporter(request: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Runs `pnpm graphs:export` in the tool checkout's web package. Per-case errors stay in the response."""
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        raise ExportError("pnpm is not on PATH; the graph exporter runs with pnpm from invokeai/frontend/web")
    work_dir.mkdir(parents=True, exist_ok=True)
    # Absolute: pnpm runs the exporter from the web package directory.
    request_path = (work_dir / EXPORT_REQUEST_FILE).resolve()
    response_path = (work_dir / "export-response.json").resolve()
    request_path.write_text(json.dumps(request), encoding="utf-8")
    response_path.unlink(missing_ok=True)
    # pnpm is a shim (pnpm.cmd on Windows) around node: a timeout must kill the whole tree, not just the shim.
    process, job = spawn_in_job(
        [pnpm, "graphs:export", str(request_path), str(response_path)],
        cwd=WEB_DIR,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = process.communicate(timeout=EXPORT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise ExportError(f"pnpm graphs:export did not finish within {EXPORT_TIMEOUT_S}s") from None
    finally:
        # A finished communicate() has reaped pnpm already; children it left behind still hold its group's id.
        try:
            terminate(process, job)
        except TerminationError as e:
            # A lingering exporter process touches no scratch root; what pnpm answered stands.
            logger.warning("the graph exporter's processes did not all exit: %s", e)
    if process.returncode != 0 or not response_path.is_file():
        output = (stderr or stdout).decode("utf-8", errors="replace")
        raise ExportError(f"pnpm graphs:export exited with {process.returncode}:\n{output[-4000:]}")
    response = json.loads(response_path.read_text(encoding="utf-8"))
    if response.get("version") != EXPORT_VERSION:
        raise ExportError(f"exporter answered version {response.get('version')!r}, expected {EXPORT_VERSION}")
    return response


def model_identifiers(value: Any) -> Iterator[dict[str, Any]]:
    """Every model config anywhere in a value: a mapping with a string key, a base and a type, such as a graph's
    ModelIdentifierField {"key", "hash", "name", "base", "type", ...} or an export request's model list.

    The web builders put the model's whole config in a graph's identifiers, path and source included. Broad on
    purpose: the bundle scrubs every config this finds. `graph_model_keys` is the server's narrower reading.
    """
    if isinstance(value, dict):
        if isinstance(value.get("key"), str) and "base" in value and "type" in value:
            yield value
        for item in value.values():
            yield from model_identifiers(item)
    elif isinstance(value, list):
        for item in value:
            yield from model_identifiers(item)


def graph_model_keys(graph: dict[str, Any]) -> frozenset[str]:
    """The keys of the models a graph names, as the server finds them (`graph_model_identifiers`): a mapping in a
    node's field, or nested in one, with a string key, hash, name, base and type, without looking inside it. The
    calibrate route takes the identity of exactly these models."""
    keys: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if all(isinstance(value.get(fact), str) for fact in ("key", "hash", "name", "base", "type")):
                keys.add(value["key"])
            else:
                for item in value.values():
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for node in graph["nodes"].values():
        for value in node.values():
            visit(value)
    return frozenset(keys)


def is_public_url(value: object) -> bool:
    """An http(s) URL of a public host, without the places a download token would hide: credentials, `;params`,
    query or fragment."""
    if not isinstance(value, str) or ";" in value:
        return False
    try:
        parts = urllib.parse.urlsplit(value)
        host = parts.hostname
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or parts.query or parts.fragment or "@" in parts.netloc:
        return False
    return is_public_host(host)


def is_public_host(host: str | None) -> bool:
    """A host anyone can reach: no private, loopback or link-local address, and no name of the local network."""
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        # A single label (localhost, a LAN machine's name) resolves only on its own network.
        return "." in host and not host.endswith(LOCAL_HOST_SUFFIXES)


def shareable_source(config: dict[str, Any]) -> str | None:
    """A model config's source when it names the model on any machine: an HF repo id or a public URL."""
    source, source_type = config.get("source"), config.get("source_type")
    if source_type == "hf_repo_id" or (source_type == "url" and is_public_url(source)):
        return source if isinstance(source, str) else None
    return None


def denoise_step_counts(graph: dict[str, Any]) -> dict[str, int]:
    """The number of steps each node of the graph runs over its whole schedule, by node id, where the node states it.

    That is its `steps` or `num_steps` field. An Ideogram 4 denoise node without `steps` runs its sampler preset's
    count instead. A node that denoises a window of its schedule (`denoising_start` above 0 or `denoising_end` below 1,
    as img2img or an SDXL refiner hand-over does) runs a part of it that each family cuts differently: it states none.
    """
    counts: dict[str, int] = {}
    for node_id, node in graph["nodes"].items():
        if node.get("denoising_start", 0) > 0 or node.get("denoising_end", 1) < 1:
            continue
        steps = node.get("steps", node.get("num_steps"))
        if steps is None and node.get("type") == IDEOGRAM4_DENOISE:
            steps = IDEOGRAM4_PRESET_STEPS.get(node.get("sampler_preset"))
        if type(steps) is int and steps > 0:
            counts[node_id] = steps
    return counts


def _replace_strings(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        return replacements.get(value, value)
    if isinstance(value, dict):
        return {k: _replace_strings(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_strings(v, replacements) for v in value]
    return value


def prepare_batch(batch: dict[str, Any], components: dict[str, str], input_ids: dict[str, str]) -> PreparedGraph:
    """Applies the runner policy to an exported batch and hashes it.

    `input_ids` maps uploaded image names to a stable identity of the input file. Upload names differ on every
    server start, so the hash covers the input's identity instead.
    """
    batch = copy.deepcopy(batch)
    for node in batch["graph"]["nodes"].values():
        node["use_cache"] = False
    batch["runs"] = 1
    hashed = _replace_strings({"graph": batch["graph"], "data": batch.get("data")}, input_ids)
    canonical = json.dumps(hashed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return PreparedGraph(
        batch=batch,
        graph_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        model_keys=graph_model_keys(batch["graph"]),
        components=components,
        step_counts=denoise_step_counts(batch["graph"]),
    )


def output_image_name(graph: dict[str, Any], session: dict[str, Any]) -> str:
    """The image of the graph's one non-intermediate node that produced an image."""
    mapping = session.get("source_prepared_mapping") or {}
    results = session.get("results") or {}
    names = []
    for node_id, node in graph["nodes"].items():
        # The server's default: a node without the field is not intermediate.
        if node.get("is_intermediate", False):
            continue
        for prepared_id in mapping.get(node_id, []):
            image = (results.get(prepared_id) or {}).get("image")
            if isinstance(image, dict) and isinstance(image.get("image_name"), str):
                names.append(image["image_name"])
    if len(names) != 1:
        raise ValueError(f"expected one output image from the graph's non-intermediate nodes, found {len(names)}")
    return names[0]
