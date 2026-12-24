"""Invoke's loopback API, portable workflow conversion and create-only import."""

import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import NAMESPACE_URL, uuid5

if __package__:
    from invokeai.app.util.transfer import transfer_archive
else:
    import transfer_archive

WORKFLOWS = "/api/v1/workflows/"
PROJECTS = "/api/v1/projects/"
MODELS = "/api/v2/models/"
MAX_RESPONSE = 128 * 1024 * 1024  # A project can carry two 32 MiB documents.
POLL_SECONDS = 1
INSTALL_TIMEOUT = 3600
MAX_CALLED_WORKFLOWS = 256


class InstallPendingError(RuntimeError):
    """Invoke might still need the staged files."""


class _Rejected(RuntimeError):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Invoke refused the request (HTTP {status}).")


class Client:
    def __init__(self, port: int):
        self.port = port
        self.user_id = "system"
        self.is_admin = True
        self._headers = {"Content-Type": "application/json"}

    def login(self, identifier: str, password: str) -> None:
        result = self.post("/api/v1/auth/login", {"identifier": identifier, "password": password})
        user, token = result["user"], result["token"]
        if not all(isinstance(x, str) and x for x in (user["user_id"], token)) or not isinstance(
            user["is_admin"], bool
        ):
            raise ValueError("Invalid sign-in response from Invoke.")
        self.user_id = user["user_id"]
        self.is_admin = user["is_admin"]
        self._headers["Authorization"] = "Bearer " + token

    def get(self, path: str):
        return self._request("GET", path, None)

    def post(self, path: str, data: dict):
        return self._request("POST", path, json.dumps(data, allow_nan=False, ensure_ascii=False).encode())

    def _request(self, method: str, path: str, body: bytes | None):
        # Send credentials directly to loopback. Never follow redirects or environment proxies.
        try:
            with closing(HTTPConnection("127.0.0.1", self.port, timeout=150)) as connection:
                connection.request(method, path, body, self._headers)
                response = connection.getresponse()
                if not 200 <= response.status < 300:
                    raise _Rejected(response.status)
                if token := response.headers.get("X-Refreshed-Token"):
                    self._headers["Authorization"] = "Bearer " + token
                payload = response.read(MAX_RESPONSE + 1)
        except (HTTPException, ValueError):
            raise RuntimeError("Invalid HTTP response from Invoke.") from None
        if len(payload) > MAX_RESPONSE:
            raise ValueError("Invoke response exceeds 128 MiB.")
        try:
            return json.loads(payload)
        except (ValueError, RecursionError):
            raise ValueError("Invalid JSON response from Invoke.") from None


def _mine_or_shared(client: Client, row: dict) -> bool:
    return row["is_public"] is True or row["user_id"] == client.user_id


def _library(client: Client) -> dict[str, dict]:
    records = {}
    # A regular account's unfiltered list omits other accounts' public entries.
    for query in ("", "&is_public=true") if not client.is_admin else ("",):
        page = client.get(WORKFLOWS + "?categories=user" + query)
        for row in page["items"]:
            wid = row["workflow_id"]
            if row["category"] == "user" and not wid.startswith("default_"):
                records[wid] = row
    return records


def _project_graphs(client: Client, project_id: str):
    # The transfer tool only reads workflows, so it is safe to accept any canvas version here.
    query = urlencode({"max_document_schema_version": 4, "max_canvas_schema_version": (1 << 63) - 1})
    record = client.get(PROJECTS + quote(project_id, safe="") + "?" + query)
    data = record["data"]
    if data.get("documentSchemaVersion", 1) in (1, 2):
        doc = data.get("projectGraph")
        entries = [{"document": doc, "source": doc}] if doc else []
    elif data["documentSchemaVersion"] in (3, 4):
        entries = data["workflows"]["entries"]
    else:
        raise ValueError("Unsupported project version")
    for entry in entries:
        doc = entry["document"]
        source = entry.get("source") or {}
        if (
            not doc.get("nodes")
            or source.get("libraryWorkflowId", "").startswith("default_")
            or doc.get("meta", {}).get("category") == "default"
        ):
            continue
        if doc.get("version") != 2 or not doc.get("id"):
            raise ValueError(f"Unsupported workflow in project {record['name']}.")
        source_id = f"project:{quote(project_id, safe='')}:{doc['id']}"
        yield (
            {
                "name": doc.get("name", ""),
                "kind": "workflow",
                "origin": "Project / " + record["name"],
                "project_id": project_id,
                "source_id": source_id,
                "revision": record["revision"],
            },
            doc,
        )


def _portable(doc: dict) -> dict:
    # Mirror webv2's workflowJson.ts; never copy a project, editor identity or library write target.
    nodes = []
    for node in doc["nodes"]:
        data = {**node["data"], "id": node["id"]}
        if "callSavedWorkflowFieldsFrom" in data:
            raise ValueError(f"Reopen {doc['name']} and finish its saved workflow selection before exporting.")
        data.pop("callSavedWorkflowStatus", None)
        if node["type"] != "invocation":
            data["isOpen"] = True
        if node["type"] == "connector":
            data["type"] = "connector"
        nodes.append({"type": node["type"], "id": node["id"], "data": data, "position": node["position"]})
    return {
        **{field: doc.get(field, "") for field in ("name", "description", "notes", "tags", "author", "contact")},
        "version": doc.get("workflowVersion", "1.0.0"),
        "nodes": nodes,
        "edges": doc["edges"],
        "form": doc["form"],
        "exposedFields": [],
        "meta": {"category": "user", "version": "3.0.0"},
    }


def models_directory(client: Client, *, for_staging: bool = False) -> Path:
    directory = Path(client.get(MODELS + "models_dir"))
    if not directory.is_absolute() or not directory.is_dir() or (for_staging and directory == directory.parent):
        raise ValueError("Run this tool on the Invoke host with access to its models directory.")
    return directory


def _model_files(client: Client) -> Iterator[dict]:
    directory = models_directory(client)
    for model in client.get(MODELS)["models"]:
        if model["format"] == "external_api" or model["base"] == "external":
            continue
        relative = Path(model["path"])
        path = directory / relative
        try:
            if not relative.is_absolute() and (not relative.parts or relative.anchor or path.resolve() != path):
                continue
            if path.is_symlink() or not (
                path.is_dir() or path.is_file() and path.suffix in transfer_archive.WEIGHT_SUFFIXES
            ):
                continue
        except (OSError, RuntimeError):
            continue
        yield {
            "kind": "model",
            "path": path,
            "size": model["file_size"],
            "roles": model.get("roles", []),
            **{k: model[k] for k in transfer_archive.MODEL_IDENTIFIER_FIELDS},
        }


def catalog(client: Client, report: Callable[[str], None]) -> list[dict]:
    report("Reading saved workflows...")
    items = [
        {
            "kind": "workflow",
            "name": row["name"],
            "origin": "My library" if row["user_id"] == client.user_id else "Shared",
            "source_id": wid,
            "revision": row["revision"],
        }
        for wid, row in _library(client).items()
        if _mine_or_shared(client, row)
    ]
    for project in client.get(PROJECTS):
        report("Reading project / " + project["name"])
        try:
            choices = [summary for summary, _ in _project_graphs(client, project["project_id"])]
            items.extend(choices)
        except (ValueError, TypeError, KeyError, AttributeError, _Rejected) as error:
            report(f"Skipped unreadable project {project['name']} ({error}).")
    if client.is_admin:
        report("Reading installed models...")
        try:
            items.extend(_model_files(client))
        except (OSError, ValueError, _Rejected) as error:
            report(f"Cannot list local models ({error}).")
    else:
        report("Only administrators can transfer models.")
    return items


def _library_body(client: Client, wid: str, revision: int, category: str) -> dict:
    row = client.get(WORKFLOWS + "i/" + quote(wid, safe=""))
    workflow = row["workflow"]
    if (
        row["revision"] != revision
        or workflow["id"] != wid
        or workflow["meta"]["category"] != category
        or (category == "user" and not _mine_or_shared(client, row))
    ):
        raise ValueError("A workflow changed. Select it again.")
    workflow.pop("id")
    return workflow


def _workflow_item(item: dict, workflow: dict) -> dict:
    return {k: item[k] for k in transfer_archive.WORKFLOW_FIELDS} | {"workflow": workflow}


def prepare_export(client: Client, items: list[dict], report: Callable[[str], None] | None = None) -> list[dict]:
    output = []
    projects: dict[str, dict] = {}
    workflow_bytes = 0

    def add_workflow(item: dict, workflow: dict) -> None:
        nonlocal workflow_bytes
        workflow_bytes += len(transfer_archive.encode_json(workflow))
        transfer_archive.check_workflow_bytes(workflow_bytes)
        output.append(_workflow_item(item, workflow))

    for item in items:
        if item["kind"] == "model":
            if not client.is_admin:
                raise ValueError("Only administrators can export models.")
            output.append(item)
        elif "project_id" in item:
            projects.setdefault(item["project_id"], {})[item["source_id"]] = item
        else:
            workflow = _library_body(client, item["source_id"], item["revision"], "user")
            add_workflow(item, workflow)
    for project_id, chosen in projects.items():
        for summary, doc in _project_graphs(client, project_id):
            if chosen.get(summary["source_id"]) == summary:
                item = chosen.pop(summary["source_id"])
                try:
                    workflow = _portable(doc)
                except (ValueError, KeyError, TypeError) as error:
                    if report is None:
                        raise
                    report(f"Skipped project workflow {summary['name']} ({error}).")
                    continue
                add_workflow(item, workflow)
        if chosen:
            raise ValueError("A project changed. Select its workflows again.")
    return output


def _identifiers(value, known: dict) -> Iterator[dict]:
    if isinstance(value, list):
        for child in value:
            yield from _identifiers(child, known)
    elif isinstance(value, dict):
        key = value.get("key")
        # A partial identifier is meaningful only when its key names a known model.
        if isinstance(key, str) and (
            all(isinstance(value.get(field), str) for field in transfer_archive.MODEL_IDENTIFIER_FIELDS)
            or (key in known and value.keys() <= {*transfer_archive.MODEL_IDENTIFIER_FIELDS, "submodel_type"})
        ):
            yield value
        else:
            for child in value.values():
                yield from _identifiers(child, known)


def _connected_inputs(workflow: dict) -> set[tuple[str, str]]:
    # Only an invocation can supply a value. Consume each outgoing edge once, even in connector cycles.
    if not workflow["edges"]:
        return set()
    kinds = {node["id"]: node["type"] for node in workflow["nodes"]}
    outgoing = defaultdict(list)
    for edge in workflow["edges"]:
        if edge.get("type") == "default":
            outgoing[edge["source"]].append(edge)
    pending = [source for source in outgoing if kinds.get(source) == "invocation"]
    connected = set()
    while pending:
        source = pending.pop()
        for edge in outgoing.pop(source, ()):
            if kinds[source] == "connector" and edge.get("sourceHandle") != "out":
                continue
            target, handle = edge["target"], edge.get("targetHandle")
            if kinds.get(target) == "connector":
                if handle == "in" and isinstance(edge.get("sourceHandle"), str):
                    pending.append(target)
            elif isinstance(handle, str):
                connected.add((target, handle))
    return connected


def _is_workflow_input(data: dict, name: str) -> bool:
    if data.get("type") != "call_saved_workflow":
        return False
    if name == "workflow_id":
        return True
    prefix = "saved_workflow_input::"
    child, _, field = name.removeprefix(prefix).rpartition("::")
    templates = data.get("dynamicInputTemplates")
    if name.startswith(prefix) and child and field == "workflow_id" and isinstance(templates, dict):
        match templates.get(name):
            case {"type": {"name": "SavedWorkflowField"}}:
                return True
    return False


def _dependencies(workflow: dict, known: dict | None = None) -> tuple[list[dict], list[dict]]:
    connected = _connected_inputs(workflow)
    references, calls = [], []
    for node in workflow["nodes"]:
        if node["type"] != "invocation":
            continue
        data = node["data"]
        for name, field in data.get("inputs", {}).items():
            if (node["id"], name) in connected:
                continue
            if not isinstance(field, dict):
                raise ValueError("Invalid workflow input.")
            value = field.get("value")
            if _is_workflow_input(data, name):
                if isinstance(value, str) and value:
                    calls.append(field)
            elif known is not None:
                references.extend(_identifiers(value, known))
    return references, calls


def _signature(model: dict) -> tuple:
    return model.get("hash"), model.get("base"), model.get("type")


def _model_types(model: dict) -> set[str]:
    return {model["type"], *(role["type"] for role in model.get("roles", []))}


def _index_models(models) -> dict:
    by_hash = defaultdict(dict)
    for model in models:
        if model["hash"]:
            for model_type in _model_types(model):
                by_hash[model["hash"], model["base"], model_type][model["key"]] = model
    return by_hash


def has_nested_workflows(prepared: list[dict]) -> bool:
    workflows = {item["source_id"]: item["workflow"] for item in prepared if item["kind"] == "workflow"}
    return any(
        field["value"] not in workflows and not field["value"].startswith("default_")
        for workflow in workflows.values()
        for field in _dependencies(workflow)[1]
    )


def related_items(
    client: Client,
    prepared: list[dict],
    catalog: list[dict],
    report: Callable[[str], None],
    *,
    include_workflows: bool,
    include_models: bool,
) -> list[dict]:
    """Follow direct calls once per saved identity, exporting only the categories requested."""
    include_models = include_models and client.is_admin
    if not (include_workflows or include_models):
        return []
    models = {m["key"]: m for m in catalog if include_models and m["kind"] == "model"}
    by_hash = _index_models(models.values())
    library = {w["source_id"]: w for w in catalog if w["kind"] == "workflow" and "project_id" not in w}
    selected = {m["key"] for m in prepared if m["kind"] == "model"}
    seen = {w["source_id"] for w in prepared if w["kind"] == "workflow"}
    pending, found = {}, set()
    extra = []
    workflow_bytes = 0

    def visit(workflow: dict) -> None:
        refs, calls = _dependencies(workflow, models if include_models else None)
        for call in calls:
            if len(pending) > MAX_CALLED_WORKFLOWS:
                break
            wid = call["value"]
            if len(wid) > 255:
                report("Cannot inspect a called workflow with an invalid ID.")
                continue
            if wid not in seen and (include_models or not wid.startswith("default_")):
                pending[wid] = None
        for ref in refs:
            model = models.get(ref["key"])
            if model is None:
                candidates = by_hash.get(_signature(ref), {})
                model = next(iter(candidates.values())) if len(candidates) == 1 else None
            if (
                model is None
                or ref.get("hash", model["hash"]) != model["hash"]
                or ref.get("base", model["base"]) != model["base"]
                or ref.get("type", model["type"]) not in _model_types(model)
            ):
                report(f"Cannot uniquely match model {ref.get('name', ref['key'])} in {workflow['name']}.")
            else:
                # A hash match may repair a former key. The ZIP carries no role metadata to resolve it later.
                ref["key"] = model["key"]
                found.add(model["key"])

    for item in prepared:
        if item["kind"] == "workflow":
            visit(item["workflow"])
            # Model key repairs can change the encoded size after the manual selection was checked.
            workflow_bytes += len(transfer_archive.encode_json(item["workflow"]))
            transfer_archive.check_workflow_bytes(workflow_bytes)
    defaults = None
    for _ in range(MAX_CALLED_WORKFLOWS):
        if not pending:
            break
        wid, _ = pending.popitem()
        seen.add(wid)
        bundled = wid.startswith("default_")
        try:
            if bundled and defaults is None:
                defaults = {r["workflow_id"]: r for r in client.get(WORKFLOWS + "?categories=default")["items"]}
            summary = (defaults if bundled else library).get(wid)
            if summary is None:
                report(f"Cannot inspect unavailable called workflow {wid}.")
                continue
            workflow = _library_body(client, wid, summary["revision"], "default" if bundled else "user")
            visit(workflow)
            if include_workflows and not bundled:
                workflow_bytes += len(transfer_archive.encode_json(workflow))
                if workflow_bytes > transfer_archive.MAX_WORKFLOW_BYTES:
                    report(
                        f"Stopped adding called workflows at the {transfer_archive.WORKFLOW_LIMIT} limit. "
                        "Some dependencies may be missing."
                    )
                    if not include_models:
                        break
                    include_workflows = False
                    continue
                extra.append(_workflow_item(summary, workflow))
            else:
                report(
                    f"Checked {summary['name']} for models. The called workflow itself must be available separately."
                )
        except (ValueError, KeyError, AttributeError, TypeError, _Rejected) as error:
            report(f"Cannot inspect called workflow {wid} ({error}).")
    else:
        if pending:
            report(f"Stopped after {MAX_CALLED_WORKFLOWS} called workflows. Some dependencies may be missing.")
    extra.extend(model for key, model in models.items() if key in found and key not in selected)
    return extra


def _workflow_id(client: Client, source_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"invoke-transfer:workflow:{client.user_id}:{source_id}"))


def _raise_model_identity_conflict(source: dict, actual: dict) -> None:
    raise ValueError(
        f"Model identity conflict for {source.get('name', actual['name'])}. Check the installed model in Invoke."
    )


def _check_model(source: dict, actual: dict) -> None:
    expected, found = source["hash"], actual["hash"]
    # Invoke's hash setting can differ across installations. A random hash is a per-registration ID.
    comparable = not expected.startswith("random:") and expected.partition(":")[0] == found.partition(":")[0]
    if (
        actual["base"] != source["base"]
        or source["type"] not in _model_types(actual)
        or (comparable and expected != found)
    ):
        _raise_model_identity_conflict(source, actual)


def _check_model_reference(reference: dict, actual: dict, *, allow_unknown_type: bool = False) -> None:
    if "base" in reference and (not isinstance(reference["base"], str) or reference["base"] != actual["base"]):
        _raise_model_identity_conflict(reference, actual)
    if "type" in reference and (
        not isinstance(reference["type"], str)
        or (reference["type"] not in _model_types(actual) and not allow_unknown_type)
    ):
        _raise_model_identity_conflict(reference, actual)


@dataclass
class ImportPlan:
    messages: list[str]
    installs: list[tuple[dict, str]]
    posts: list[dict]


def _plan_models(client: Client, selected: dict, manifest: dict, references: list[dict], plan: ImportPlan) -> None:
    existing = {model["key"]: model for model in client.get(MODELS)["models"]}
    missing = {model["key"] for model in client.get(MODELS + "missing")["models"]}
    by_hash = _index_models(model for key, model in existing.items() if key not in missing)

    def transfer_key(model: dict) -> str:
        return str(uuid5(NAMESPACE_URL, "invoke-transfer:model:" + json.dumps(model["files"], sort_keys=True)))

    def by_signature(model: dict) -> dict | None:
        matches = by_hash[_signature(model)]
        if len(matches) > 1:
            raise ValueError(f"Multiple installed models match {model['name']}. Resolve the ambiguity in Invoke.")
        return next(iter(matches.values()), None)

    transfer_keys = {}
    for source_key, model in manifest.items():
        key = transfer_keys[source_key] = transfer_key(model)
        if key in existing and key not in missing:
            for model_type in _model_types(existing[key]):
                by_hash[model["hash"], model["base"], model_type][key] = existing[key]

    # Exact transfer IDs let same-content aliases resolve despite different filenames.
    names = {(m["name"].casefold(), m["base"], m["type"]) for m in existing.values()}
    destinations = {}
    install_keys = set()
    for model in selected.values():
        key = transfer_keys[model["key"]]
        target = existing.get(key) or by_signature(model)
        if target:
            if target["key"] in missing:
                raise ValueError(f"Files for {model['name']} are missing in Invoke. Repair the record first.")
            _check_model(model, target)
            plan.messages.append(f"{model['name']}: Reuse model {target['name']} ({target['key']}).")
        else:
            name = model["name"].casefold(), model["base"], model["type"]
            if name in names:
                raise ValueError(f"A different or missing model in Invoke already uses the name {model['name']}.")
            names.add(name)
            plan.messages.append(f"Install model {model['name']}.")
            target = {**model, "key": key}
            plan.installs.append((model, key))
            install_keys.add(key)
            existing[key] = target
            by_hash[_signature(model)][key] = target
        destinations[model["key"]] = target

    for ref in references:
        source = manifest.get(ref["key"])
        if source and "hash" in ref and ref["hash"] != source["hash"]:
            raise ValueError(f"Workflow and selected model disagree on the hash of {ref.get('name', ref['key'])}.")
        target = destinations.get(ref["key"])
        if target is None and source:
            key = transfer_keys[source["key"]]
            if key in existing and key in missing:
                raise ValueError(f"Files for {source['name']} are missing in Invoke. Repair the record first.")
            target = existing.get(key) or by_signature(source)
        elif target is None:
            target = by_signature(ref)
        if target:
            _check_model(source or ref, target)
            _check_model_reference(ref, target, allow_unknown_type=target["key"] in install_keys)
            ref.update({key: target[key] for key in ("key", "name", "hash") if key in ref})
        elif ref["key"] in existing:
            raise ValueError(
                f"Model {ref.get('name', ref['key'])} refers to a missing or conflicting model key in Invoke."
            )
        else:
            plan.messages.append(f"Check model {ref.get('name', ref['key'])}: no matching model selected or installed.")


def plan_import(client: Client, items: list[dict], manifest: list[dict] | None = None) -> ImportPlan:
    """Resolve every reference and conflict before submitting any installation or creation."""
    models = {item["key"]: item for item in items if item["kind"] == "model"}
    if models and not client.is_admin:
        raise ValueError("Only administrators can import models.")
    manifest_models = {
        item["key"]: item for item in (items if manifest is None else manifest) if item["kind"] == "model"
    } | models
    workflows = {item["source_id"]: deepcopy(item["workflow"]) for item in items if item["kind"] == "workflow"}
    plan = ImportPlan([], [], [])
    library = _library(client) if workflows else {}
    references = []
    for workflow in workflows.values():
        refs, calls = _dependencies(workflow, manifest_models)
        references.extend(refs)
        omitted = set()
        for field in calls:
            child = field["value"]
            if child.startswith("default_"):
                continue
            destination = _workflow_id(client, child)
            field["value"] = destination
            if child in workflows or child in omitted:
                continue
            omitted.add(child)
            copy = library.get(destination)
            if copy is None:
                plan.messages.append(f"Check {workflow['name']}: called workflow {child} was not selected.")
            elif copy["user_id"] != client.user_id:
                raise ValueError(f"Called workflow ID {destination} belongs to another account.")
            else:
                plan.messages.append(
                    f"{workflow['name']} will use the existing library copy {copy['name']} "
                    f"({destination}, revision {copy['revision']}). Its contents are unverified."
                )

    if models or references:
        _plan_models(client, models, manifest_models, references, plan)
    if workflows:
        sample = library.values() or client.get(WORKFLOWS + "?categories=default&per_page=1")["items"]
        if any("revision" not in row for row in sample):
            raise ValueError("Upgrade Invoke before importing workflows. This server lacks workflow revisions.")
    for source_id, workflow in workflows.items():
        wid = _workflow_id(client, source_id)
        if wid in library:
            if library[wid]["user_id"] != client.user_id:
                raise ValueError(f"Workflow ID {wid} belongs to another account.")
            row = client.get(WORKFLOWS + "i/" + wid)
            if row["user_id"] != client.user_id or row["workflow"] != {"form": None, **workflow, "id": wid}:
                raise ValueError(f"An earlier import of {workflow['name']} differs. No workflows will be overwritten.")
            plan.messages.append(f"Already imported {workflow['name']}.")
        else:
            plan.messages.append(f"Create library copy of {workflow['name']}.")
            plan.posts.append({"workflow_id": wid, "workflow": workflow})
    return plan


def _install(client: Client, model: dict, key: str) -> dict:
    path = model["path"]
    if not path.is_absolute() or not path.exists():
        raise ValueError("The staged model is unavailable.")
    query = urlencode({"source": str(path), "inplace": "false"})
    deadline = time.monotonic() + INSTALL_TIMEOUT
    job = None
    try:
        config = {"key": key, "name": model["name"], "base": model["base"], "type": model["type"]}
        job = client.post(MODELS + "install?" + query, config)
        while True:
            if Path(job["local_path"]) != path:
                raise RuntimeError("The installer job changed.")
            if job["status"] in ("completed", "error", "cancelled"):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError
            time.sleep(POLL_SECONDS)
            job = client.get(MODELS + "install/" + str(int(job["id"])))
    except (Exception, KeyboardInterrupt) as error:
        if job is None and isinstance(error, _Rejected) and 400 <= error.status < 500:
            raise
        raise InstallPendingError(f"Could not confirm installation of {model['name']}.") from error

    if job["status"] != "completed":
        raise RuntimeError(f"Invoke could not install {model['name']} ({job.get('error_reason') or job['status']}).")
    actual = job["config_out"]
    if actual["key"] != key:
        raise RuntimeError(f"Unexpected model key for {model['name']}. Check the installation in Invoke.")
    _check_model(model, actual)
    return actual


def apply_import(
    client: Client,
    items: list[dict],
    plan: ImportPlan,
    report: Callable[[str], None],
    manifest: list[dict] | None = None,
) -> None:
    current = plan_import(client, items, manifest)
    if current != plan:
        raise ValueError("The destination changed. Review the import again.")
    installed = {}
    for model, key in current.installs:
        report(f"Installing {model['name']}...")
        installed[key] = _install(client, model, key)
        report(f"Installed {model['name']}.")
    for post in current.posts:
        workflow = post["workflow"]
        if installed:
            refs, _ = _dependencies(workflow, installed)
            for ref in refs:
                if actual := installed.get(ref["key"]):
                    _check_model_reference(ref, actual)
                    ref.update({k: actual[k] for k in ("hash", "name") if k in ref})
    for post in current.posts:
        workflow = post["workflow"]
        result = client.post(WORKFLOWS, post)
        if result["workflow_id"] != post["workflow_id"]:
            raise RuntimeError("This Invoke version does not support reserved workflow IDs. Check the created copy.")
        report(f"Saved {workflow['name']}.")
