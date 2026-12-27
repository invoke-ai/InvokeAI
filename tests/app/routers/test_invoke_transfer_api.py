"""Exercise the external tool against Invoke routes, real account storage and a tiny local model."""

import hashlib
import json
import re
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
from invokeai.app.util.transfer import __main__ as transfer_tui
from invokeai.app.util.transfer import transfer_archive
from invokeai.app.util.transfer import transfer_invoke as transfer
from tests.app.routers.conftest import _auth
from tests.app.routers.test_workflows_multiuser import WORKFLOW_BODY, create_workflow
from tests.backend.model_manager.load.state_dicts import flux3_pup_int8_convrot_keys
from tests.backend.model_manager.load.state_dicts.utils import write_header_only_safetensors


@pytest.fixture
def invoke(client: TestClient, admin_token: str, monkeypatch, mock_invoker, tmp_path):
    class Connection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 9090 and timeout > 0

        def request(self, method, path, body, headers):
            response = client.request(method, path, content=body, headers=headers, follow_redirects=False)
            self.response = SimpleNamespace(
                status=response.status_code, headers=response.headers, read=BytesIO(response.content).read
            )

        def getresponse(self):
            return self.response

        def close(self):
            pass

    monkeypatch.setattr(transfer, "HTTPConnection", Connection)
    mock_invoker.services.workflow_thumbnails.get_url.return_value = None
    mock_invoker.services.configuration.models_dir = tmp_path
    mock_invoker.services.model_manager.store.search_by_attr.return_value = []
    mock_invoker.services.model_manager.store.all_models.return_value = []
    api = transfer.Client(9090)
    api.login("admin@test.com", "TestPass123")
    return api


def _node(value):
    return {
        "id": "node",
        "type": "invocation",
        "position": {"x": 0, "y": 0},
        "data": {
            "type": "call_saved_workflow",
            "inputs": {"workflow_id": {"name": "workflow_id", "value": value}},
            "callSavedWorkflowStatus": "ready",
        },
    }


def test_transfer_respects_private_boundaries_and_preserves_project_call_on_retry(
    invoke, client, admin_token, user1_token, user2_token, monkeypatch
):
    schema_source = (
        Path(__file__).resolve().parents[3] / "invokeai/frontend/web/src/workbench/projects/documentSchemaVersion.ts"
    )
    schema_match = re.search(
        r"PROJECT_SPLIT_DOCUMENT_SCHEMA_VERSION = (\d+)", schema_source.read_text(encoding="utf-8")
    )
    assert schema_match is not None, "PROJECT_SPLIT_DOCUMENT_SCHEMA_VERSION must be a numeric constant"
    schema_version = int(schema_match.group(1))
    shared = create_workflow(client, user1_token, {**WORKFLOW_BODY, "name": "Public"})
    create_workflow(client, user1_token, {**WORKFLOW_BODY, "name": "Private"})
    assert client.patch(
        f"/api/v1/workflows/i/{shared}/is_public", json={"is_public": True}, headers=_auth(user1_token)
    ).is_success
    doc = {
        "id": "editor-copy",
        "name": "My edits",
        "version": 2,
        "workflowVersion": "1.2.3",
        "nodes": [_node(shared)],
        "edges": [],
        "form": {
            "rootElementId": "root",
            "elements": {"root": {"id": "root", "type": "container", "data": {"layout": "column", "children": []}}},
        },
    }
    entries = [
        {"document": doc, "source": {"libraryWorkflowId": shared}},
        {"document": {**doc, "id": "example"}, "source": {"libraryWorkflowId": "default_example"}},
        {"document": {**doc, "id": "blank", "nodes": []}},
    ]
    pending = _node("")
    pending["data"]["callSavedWorkflowFieldsFrom"] = {"workflow_id": "selection"}
    entries.append({"document": {**doc, "id": "pending", "name": "Pending edits", "nodes": [pending]}})
    data = {
        "workflows": {"entries": entries},
        "documentSchemaVersion": schema_version,
        "canvas": {"private": "secret"},
    }
    project = client.post(
        "/api/v1/projects/",
        json={
            "name": "Current",
            "data": data,
            "minimum_document_schema_version": schema_version,
            "max_document_schema_version": schema_version,
            "minimum_canvas_schema_version": 9,
            "max_canvas_schema_version": 9,
        },
        headers=_auth(admin_token),
    )
    assert project.is_success, project.text
    old = {"name": "Legacy", "data": {"projectGraph": {**doc, "name": "Older"}}}
    assert client.post("/api/v1/projects/", json=old, headers=_auth(admin_token)).is_success
    visitor = transfer.Client(9090)
    visitor.login("user2@test.com", "TestPass123")
    assert [(item["name"], item["origin"]) for item in transfer.catalog(visitor, print)] == [("Public", "Shared")]
    owner = transfer.Client(9090)
    owner.login("user1@test.com", "TestPass123")
    assert {item["origin"] for item in transfer.catalog(owner, print)} == {"My library"}
    choices = transfer.catalog(invoke, print)
    assert sorted(item["name"] for item in choices) == ["My edits", "Older", "Pending edits", "Public"], (
        f"Check that _project_graphs supports document schema version {schema_version}"
    )
    selected = [item for item in choices if item["name"] != "Older"]
    with pytest.raises(ValueError, match="Reopen Pending edits"):
        transfer.prepare_export(invoke, selected)
    warnings = []
    items = transfer.prepare_export(invoke, selected, warnings.append)
    assert (
        len(warnings) == 1 and "Pending edits" in warnings[0] and "finish its saved workflow selection" in warnings[0]
    )
    graph = next(item for item in items if item["name"] == "My edits")["workflow"]
    assert "secret" not in str(items) and "libraryWorkflowId" not in str(items)
    assert graph["version"] == "1.2.3" and "id" not in graph and graph["form"] == doc["form"]
    assert graph["nodes"][0]["data"]["id"] == "node"
    assert "callSavedWorkflowStatus" not in graph["nodes"][0]["data"]
    with monkeypatch.context() as limits:
        limits.setattr(transfer_archive, "MAX_WORKFLOW_BYTES", len(json.dumps(graph, separators=(",", ":")).encode()))
        with pytest.raises(ValueError, match="transfer limit"):
            transfer.prepare_export(invoke, selected, warnings.append)

    def mine():
        rows = invoke.get("/api/v1/workflows/?categories=user")["items"]
        return {row["name"]: row for row in rows if row["user_id"] == invoke.user_id}

    plan = transfer.plan_import(invoke, items)
    assert not mine()
    transfer.apply_import(invoke, items, plan, print)
    transfer.apply_import(invoke, items, transfer.plan_import(invoke, items), print)
    records = mine()
    assert records.keys() == {"My edits", "Public"}
    assert all(not row["is_public"] and row["revision"] == 1 for row in records.values())
    assert records["Public"]["workflow_id"] != shared
    url = "/api/v1/workflows/i/" + records["My edits"]["workflow_id"]
    imported = invoke.get(url)["workflow"]
    assert imported["nodes"][0]["data"]["inputs"]["workflow_id"]["value"] == records["Public"]["workflow_id"]
    imported["notes"] = "New destination edits"
    assert client.patch(url, json={"workflow": imported}, headers=_auth(admin_token)).is_success
    with pytest.raises(ValueError, match="differs"):
        transfer.plan_import(invoke, items)
    assert invoke.get(url)["workflow"] == imported
    assert client.patch(
        f"/api/v1/workflows/i/{shared}/is_public", json={"is_public": False}, headers=_auth(user1_token)
    ).is_success
    with pytest.raises(ValueError, match="changed"):
        transfer.prepare_export(invoke, choices)


@pytest.fixture
def installer_api(invoke, mock_invoker, mm2_installer, mm2_app_config, monkeypatch):
    mock_invoker.services.model_manager = SimpleNamespace(install=mm2_installer, store=mm2_installer.record_store)
    mock_invoker.services.configuration.models_dir = mm2_app_config.models_path
    mock_invoker.services.model_images = SimpleNamespace(get_url=lambda key: None)
    monkeypatch.setattr(transfer, "POLL_SECONDS", 0.001)
    return invoke


def test_import_installs_and_relinks_nested_model_reuses_on_retry_and_refuses_missing_record(
    installer_api, mm2_app_config, embedding_file
):
    invoke = installer_api
    payload = embedding_file.read_bytes()
    identifier = {"key": "old", "hash": "random:old", "name": "Embedding", "type": "embedding", "base": "sd-1"}
    model = {
        **identifier,
        "kind": "model",
        "path": embedding_file,
        "files": {embedding_file.name: hashlib.sha256(payload).hexdigest()},
        "size": len(payload),
    }
    node = _node("")
    node["data"] = {"type": "custom", "inputs": {"collection": {"value": [{"model": identifier}]}}}
    workflow = WorkflowWithoutID.model_validate({**WORKFLOW_BODY, "nodes": [node]}).model_dump(mode="json")
    items = [{"kind": "workflow", "source_id": "original", "name": workflow["name"], "workflow": workflow}, model]
    plan = transfer.plan_import(invoke, items)
    assert embedding_file.exists()
    with pytest.raises(ValueError, match="conflict"):
        transfer.plan_import(invoke, [model, {**model, "name": "Other", "key": "other", "type": "main"}])
    transfer.apply_import(invoke, items, plan, print)
    with pytest.raises(ValueError, match="changed"):
        transfer.apply_import(invoke, items, plan, print)
    retry = transfer.plan_import(invoke, items)
    assert not retry.posts and not retry.installs
    transfer.apply_import(invoke, items, retry, print)
    choices = transfer.catalog(invoke, print)
    assert len(choices) == 2
    installed = next(item for item in choices if item["kind"] == "model")
    assert installed["path"].read_bytes() == payload
    assert installed["path"].is_relative_to(mm2_app_config.models_path)
    assert installed["key"] != "old" and installed["hash"] != "random:old"
    imported = transfer.prepare_export(invoke, [item for item in choices if item["kind"] == "workflow"])[0]
    actual = imported["workflow"]["nodes"][0]["data"]["inputs"]["collection"]["value"][0]["model"]
    assert actual == {key: installed[key] for key in identifier}
    assert identifier["key"] == "old"
    reference = {**model, "hash": installed["hash"], "files": {"other.safetensors": "f" * 64}}
    assert not transfer.plan_import(invoke, [reference]).installs
    with pytest.raises(ValueError, match="conflict"):
        transfer.plan_import(invoke, [{**model, "hash": "blake3:" + "0" * 64}])
    installed["path"].unlink()
    with pytest.raises(ValueError, match="missing"):
        transfer.plan_import(invoke, items)


def test_workflow_only_import_resolves_unselected_model_aliases_from_manifest(
    installer_api, embedding_file, user2_token, tmp_path, monkeypatch, capsys
):
    payload = embedding_file.read_bytes()
    models = []
    for key, name, model_payload, model_hash in (
        ("original", "Embedding", payload, "random:source"),
        ("copy", "Embedding copy", payload, "random:source"),
        ("unrelated", "Unrelated", b"unrelated", "random:other"),
    ):
        path = tmp_path / f"{key}.safetensors"
        path.write_bytes(model_payload)
        models.append(
            {
                "kind": "model",
                "name": name,
                "key": key,
                "hash": model_hash,
                "base": "sd-1",
                "type": "embedding",
                "path": path,
                "files": {path.name: hashlib.sha256(model_payload).hexdigest()},
                "size": len(model_payload),
            }
        )
    identifier = {key: models[1][key] for key in transfer_archive.MODEL_IDENTIFIER_FIELDS}
    node = _node("")
    node["data"] = {"type": "embedding_loader", "inputs": {"model": {"value": identifier}}}
    workflow = WorkflowWithoutID.model_validate({**WORKFLOW_BODY, "nodes": [node]}).model_dump(mode="json")
    workflow_item = {
        "kind": "workflow",
        "source_id": "with-model",
        "name": workflow["name"],
        "origin": "Shared",
        "workflow": workflow,
    }
    archive = tmp_path / "transfer.zip"
    transfer_archive.write_archive(archive, [workflow_item, *models], print)

    admin_items = transfer_archive.read_archive(archive)
    stage = tmp_path / "stage"
    stage.mkdir()
    selected_models = [item for item in admin_items if item.get("key") in {"original", "copy"}]
    transfer_archive.stage_archive(archive, selected_models, stage, print)
    plan = transfer.plan_import(installer_api, selected_models)
    assert len(plan.installs) == 1
    assert any(message.startswith("Embedding copy: Reuse model Embedding (") for message in plan.messages)
    transfer.apply_import(installer_api, selected_models, plan, print)
    alias_plan = transfer.plan_import(installer_api, [selected_models[1]], manifest=admin_items)
    assert not alias_plan.installs
    [installed] = installer_api.get("/api/v2/models/")["models"]
    capsys.readouterr()

    def import_as_non_admin(*answers):
        responses = iter(answers)
        monkeypatch.setattr(sys, "argv", ["invoke-transfer"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(responses))
        monkeypatch.setattr(transfer_tui.getpass, "getpass", lambda prompt: "TestPass123")
        return transfer_tui.main()

    assert import_as_non_admin("i", "", "user2@test.com", str(archive), "1", "", "yes") == 0
    output = capsys.readouterr().out
    assert all(message not in output for message in ("Model data to transfer", "Installing", "Verifying"))
    visitor = transfer.Client(9090)
    visitor.login("user2@test.com", "TestPass123")
    [record] = visitor.get("/api/v1/workflows/?categories=user")["items"]
    copied = visitor.get("/api/v1/workflows/i/" + record["workflow_id"])["workflow"]
    reference = copied["nodes"][0]["data"]["inputs"]["model"]["value"]
    assert reference["key"] == installed["key"]
    assert reference["hash"] == installed["hash"]

    assert import_as_non_admin("i", "", "user2@test.com", str(archive), "1", "") == 0
    assert "Everything selected is already present" in capsys.readouterr().out

    bad_manifest = transfer_archive.read_archive(archive)
    next(item for item in bad_manifest if item["kind"] == "model" and item["key"] == "original")["type"] = "main"
    bad_workflow = next(item for item in bad_manifest if item["kind"] == "workflow")
    bad_workflow["workflow"]["nodes"][0]["data"]["inputs"]["model"]["value"]["key"] = "original"
    with pytest.raises(ValueError, match="identity conflict"):
        transfer.plan_import(visitor, [bad_workflow], manifest=bad_manifest)


@pytest.mark.parametrize("problem", [KeyboardInterrupt(), TimeoutError()])
def test_unanswered_model_submission_signals_that_staging_must_survive(invoke, tmp_path: Path, monkeypatch, problem):
    def interrupted(*args, **kwargs):
        raise problem

    monkeypatch.setattr(invoke, "post", interrupted)
    staged = tmp_path / "model.safetensors"
    staged.write_bytes(b"data")
    item = {
        "kind": "model",
        "key": "key",
        "hash": "hash",
        "name": "M",
        "base": "sd-1",
        "type": "main",
        "path": staged,
        "files": {staged.name: "0" * 64},
        "size": 4,
    }
    with pytest.raises(transfer.InstallPendingError):
        transfer.apply_import(invoke, [item], transfer.plan_import(invoke, [item]), print)


def test_related_models_use_direct_inputs_and_accessible_nested_workflows_only(
    invoke, client, admin_token, user1_token
):
    parent = "b3b0bb93-707c-4144-8311-a011b994dd4a"
    model = {"key": "weights", "name": "Same", "hash": "digest", "base": "any", "type": "text_llm"}
    cat = [
        {**model, "kind": "model", "roles": [{"type": "qwen3_5_encoder"}]},
        *[{**model, "kind": "model", "key": key, "hash": key} for key in ("direct", "private", "stale", "manual")],
    ]
    hidden = _node("")
    hidden["data"]["inputs"]["model"] = {"value": {"key": "private"}}
    private = create_workflow(client, user1_token, {**WORKFLOW_BODY, "name": "Secret", "nodes": [hidden]})
    loop = _node(parent)
    role = {**model, "key": "former-key", "type": "qwen3_5_encoder"}
    loop["data"]["inputs"]["layers"] = {"value": [{"lora": role}, {"lora": role}, {"lora": {"key": "manual"}}]}
    nested = create_workflow(client, admin_token, {**WORKFLOW_BODY, "name": "Child", "nodes": [loop]})
    call = _node(nested)
    call["data"]["inputs"].update(
        {
            "model": {"value": {"key": "direct", "base": "any"}},
            "connected": {"value": {"key": "stale"}},
            "gone": {"value": {**model, "key": "gone", "hash": "missing"}},
        }
    )
    workflow = {
        **WORKFLOW_BODY,
        "name": "Parent",
        "nodes": [call, {**_node(private), "id": "private"}, {**_node("unavailable"), "id": "missing"}],
        "edges": [{"target": "node", "targetHandle": "connected", "source": "private", "type": "default"}],
    }
    assert client.post(
        "/api/v1/workflows/",
        headers=_auth(admin_token),
        json={
            "workflow_id": parent,
            "workflow": workflow,
        },
    ).is_success
    catalog = transfer.catalog(invoke, print) + cat
    prepared = transfer.prepare_export(invoke, [item for item in catalog if item["name"] == "Parent"]) + [cat[-1]]
    warnings = []
    related = transfer.related_items(
        invoke, prepared, catalog, warnings.append, include_workflows=False, include_models=True
    )
    assert {item["key"] for item in related} == {"weights", "direct"}
    assert all(item["kind"] == "model" for item in related)
    assert [item["name"] for item in prepared] == ["Parent", "Same"]
    assert any("Child" in warning for warning in warnings)
    assert any("Same" in warning for warning in warnings)
    assert all("Secret" not in warning for warning in warnings)

    # Role metadata stays out of the archive, so the portable call must already name the installed model.
    both = transfer.related_items(invoke, prepared, catalog, print, include_workflows=True, include_models=True)
    assert {item["source_id"] for item in both if item["kind"] == "workflow"} == {nested}
    assert {item["key"] for item in both if item["kind"] == "model"} == {"weights", "direct"}
    child = next(item for item in both if item["kind"] == "workflow")
    layers = child["workflow"]["nodes"][0]["data"]["inputs"]["layers"]["value"]
    assert layers[0]["lora"] == {**role, "key": "weights"}
    original = invoke.get("/api/v1/workflows/i/" + nested)["workflow"]
    assert original["nodes"][0]["data"]["inputs"]["layers"]["value"][0]["lora"] == role


def test_nested_library_transfer_rewrites_each_call_by_identity_and_reuses_prior_copies(
    invoke, client, user1_token, user2_token, monkeypatch
):
    source = transfer.Client(9090)
    source.login("user1@test.com", "TestPass123")
    target = transfer.Client(9090)
    target.login("user2@test.com", "TestPass123")
    ids = [str(uuid4()) for _ in range(3)]
    # A cycle, a repeated child and a bundled reference, all under the same user-visible name.
    for index, calls in enumerate([[ids[1], ids[1]], [ids[2]], [ids[0], "default_example"]]):
        nodes = [{**_node(wid), "id": str(i)} for i, wid in enumerate(calls)]
        source.post(
            "/api/v1/workflows/",
            {"workflow_id": ids[index], "workflow": {**WORKFLOW_BODY, "nodes": nodes, "notes": str(index)}},
        )
    catalog = transfer.catalog(source, print)
    parent = transfer.prepare_export(source, [row for row in catalog if row["source_id"] == ids[0]])
    assert transfer.has_nested_workflows(parent)
    related = transfer.related_items(source, parent, catalog, print, include_models=False, include_workflows=True)
    assert {row["source_id"] for row in related} == set(ids[1:]) and len(related) == 2
    batch = parent + related
    assert not transfer.has_nested_workflows(batch)
    plan = transfer.plan_import(target, batch)
    transfer.apply_import(target, batch, plan, print)
    copies = transfer.prepare_export(target, transfer.catalog(target, print))
    assert len(copies) == 3
    by_index = {int(item["workflow"]["notes"]): item for item in copies}
    mapped = [by_index[i]["source_id"] for i in range(3)]
    assert not set(ids).intersection(mapped)
    for i, expected in enumerate([[mapped[1], mapped[1]], [mapped[2]], [mapped[0], "default_example"]]):
        nodes = by_index[i]["workflow"]["nodes"]
        assert [node["data"]["inputs"]["workflow_id"]["value"] for node in nodes] == expected
    assert not transfer.plan_import(target, batch).posts
    before = transfer.plan_import(target, parent)
    url = "/api/v1/workflows/i/" + mapped[1]
    edited = {**target.get(url)["workflow"], "name": "Edited child"}
    assert client.patch(url, json={"workflow": edited}, headers=_auth(user2_token)).is_success
    warnings = [line for line in transfer.plan_import(target, parent).messages if mapped[1] in line]
    assert len(warnings) == 1
    assert all(detail in warnings[0] for detail in ("Edited child", "revision 2", "unverified"))
    with pytest.raises(ValueError, match="changed"):
        transfer.apply_import(target, parent, before, print)
    with pytest.raises(ValueError, match="differs"):
        transfer.plan_import(target, batch)
    assert target.get(url)["workflow"] == edited
    monkeypatch.setattr(transfer, "MAX_CALLED_WORKFLOWS", 1)
    warnings = []
    limited = transfer.related_items(
        source, parent, catalog, warnings.append, include_workflows=True, include_models=False
    )
    assert [item["source_id"] for item in limited] == [ids[1]]
    assert any("Stopped" in line for line in warnings)


def test_omitted_call_cannot_bind_to_another_owners_shared_copy(invoke, client, user1_token):
    child = {"kind": "workflow", "source_id": "child", "workflow": WORKFLOW_BODY}
    reserved = transfer.plan_import(invoke, [child]).posts[0]["workflow_id"]
    assert client.post(
        "/api/v1/workflows/", headers=_auth(user1_token), json={"workflow_id": reserved, "workflow": WORKFLOW_BODY}
    ).is_success
    assert client.patch(
        f"/api/v1/workflows/i/{reserved}/is_public", headers=_auth(user1_token), json={"is_public": True}
    ).is_success
    parent = {"kind": "workflow", "source_id": "parent", "workflow": {**WORKFLOW_BODY, "nodes": [_node("child")]}}
    with pytest.raises(ValueError, match="another account"):
        transfer.plan_import(invoke, [parent])


def test_ambiguous_encoder_installs_as_selected_and_reuses_only_verified_roles(installer_api, tmp_path):
    path = write_header_only_safetensors(
        tmp_path / "encoder.safetensors",
        flux3_pup_int8_convrot_keys.state_dict_keys,
        flux3_pup_int8_convrot_keys.markers,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    model = {
        "kind": "model",
        "name": "Qwen3.5",
        "key": "old",
        "base": "any",
        "type": "qwen3_5_encoder",
        "hash": "sha256:" + digest,
        "files": {path.name: digest},
        "path": path,
    }

    def workflow_item(reference, source_id):
        node = _node("")
        node["data"] = {"type": "model_loader", "inputs": {"model": {"value": reference}}}
        workflow = {**WORKFLOW_BODY, "name": source_id, "nodes": [node]}
        return {"kind": "workflow", "source_id": source_id, "name": source_id, "workflow": workflow}

    pending_workflow = workflow_item({"key": "old", "type": "text_llm"}, "pending")
    assert len(transfer.plan_import(installer_api, [model, pending_workflow]).installs) == 1

    duplicate = {**model, "key": "copy", "name": "Copy", "files": {"copy.safetensors": digest}}
    plan = transfer.plan_import(installer_api, [model, duplicate])
    assert len(plan.installs) == 1
    transfer.apply_import(installer_api, [model, duplicate], plan, print)
    [installed] = transfer.catalog(installer_api, print)
    assert installed["type"] == "qwen3_5_encoder"
    assert installed["hash"] != model["hash"]
    assert not transfer.plan_import(installer_api, [model]).installs
    assert not transfer.plan_import(installer_api, [model, duplicate]).installs
    assert not transfer.plan_import(installer_api, [duplicate, model]).installs
    alternate = {
        **model,
        "key": "text",
        "type": "text_llm",
        "hash": installed["hash"],
        "files": {"other.safetensors": "f" * 64},
    }
    assert not transfer.plan_import(installer_api, [model, alternate]).installs
    exact_role = {**alternate, "key": "text-copy", "files": model["files"]}
    assert not transfer.plan_import(installer_api, [exact_role, alternate]).installs

    def plan_reference(reference):
        workflow = workflow_item(reference, "reference")
        return transfer.plan_import(installer_api, [workflow], manifest=[workflow, model])

    for reference in (
        {"key": "old", "hash": model["hash"], "name": model["name"], "base": "wrong", "type": "text_llm"},
        {"key": "old", "type": "unsupported"},
        {"key": "old", "type": 7},
    ):
        with pytest.raises(ValueError, match="identity conflict"):
            plan_reference(reference)
    role_plan = plan_reference({"key": "old", "type": "text_llm"})
    role_reference = role_plan.posts[0]["workflow"]["nodes"][0]["data"]["inputs"]["model"]["value"]
    assert role_reference["key"] == installed["key"]
    with pytest.raises(ValueError, match="conflict"):
        transfer.plan_import(installer_api, [{**model, "type": "main"}])


def test_dynamic_saved_workflow_override_moves_the_active_grandchild_and_its_model(invoke, client, admin_token):
    def save(name, nodes):
        return create_workflow(client, admin_token, {**WORKFLOW_BODY, "name": name, "nodes": nodes})

    base = save("Base", [])
    child = save("Child", [_node(base)])
    model = {"kind": "model", "name": "Model", "key": "m", "base": "any", "type": "main", "hash": "hash"}
    loader = _node("")
    loader["data"] = {"type": "load", "inputs": {"model": {"value": {"key": "m"}}}}
    active = save("Active", [loader])
    ordinary = save("Unrelated", [])
    node = _node(child)
    override = "saved_workflow_input::node::workflow_id"
    string = "saved_workflow_input::text::workflow_id"
    invalid = "saved_workflow_input::::workflow_id"
    node["data"]["dynamicInputTemplates"] = {
        override: {"type": {"name": "SavedWorkflowField"}},
        string: {"type": {"name": "StringField"}},
        invalid: {"type": {"name": "SavedWorkflowField"}},
    }
    for name, value in ((override, active), (string, ordinary), (invalid, ordinary)):
        node["data"]["inputs"][name] = {"name": name, "value": value}
    parent = save("Parent", [node])
    catalog = transfer.catalog(invoke, print) + [model]
    prepared = transfer.prepare_export(
        invoke, [row for row in catalog if row.get("source_id") in (parent, child, base)]
    )
    assert transfer.has_nested_workflows(prepared)
    extra = transfer.related_items(invoke, prepared, catalog, print, include_workflows=True, include_models=True)
    assert {item["name"] for item in extra} == {"Active", "Model"}
    batch = prepared + [item for item in extra if item["kind"] == "workflow"]
    plan = transfer.plan_import(invoke, batch)
    transfer.apply_import(invoke, batch, plan, print)
    copies = {post["workflow"]["name"]: post["workflow_id"] for post in plan.posts}
    inputs = invoke.get("/api/v1/workflows/i/" + copies["Parent"])["workflow"]["nodes"][0]["data"]["inputs"]
    assert inputs[override]["value"] == copies["Active"]
    assert inputs[string]["value"] == inputs[invalid]["value"] == ordinary


@pytest.mark.parametrize("feed", ["dangling", "cycle", "fed"])
def test_only_fed_connector_chains_hide_literal_calls_and_models(invoke, client, admin_token, feed):
    child = create_workflow(client, admin_token, WORKFLOW_BODY)
    model = {"kind": "model", "name": "Model", "key": "m", "base": "any", "type": "main", "hash": "hash"}
    node = _node(child)
    node["data"]["inputs"]["model"] = {"value": {"key": "m"}}
    connectors = [{"id": name, "type": "connector", "data": {}} for name in ("a", "b")]

    def edge(source, target, handle):
        return {"type": "default", "source": source, "sourceHandle": "out", "target": target, "targetHandle": handle}

    edges = [edge("a", "b", "in"), edge("b", "node", "workflow_id"), edge("b", "node", "model")]
    if feed != "dangling":
        edges.append(edge("source" if feed == "fed" else "b", "a", "in"))
    nodes = [{**_node(""), "id": "source"}, *connectors, node]
    parent = {"kind": "workflow", "source_id": "parent", "workflow": {**WORKFLOW_BODY, "nodes": nodes, "edges": edges}}
    catalog = transfer.catalog(invoke, print) + [model]
    extra = transfer.related_items(invoke, [parent], catalog, print, include_workflows=True, include_models=True)
    assert {item["name"] for item in extra} == (set() if feed == "fed" else {WORKFLOW_BODY["name"], "Model"})
    plan = transfer.plan_import(invoke, [parent])
    inputs = plan.posts[0]["workflow"]["nodes"][-1]["data"]["inputs"]
    assert (inputs["workflow_id"]["value"] == child) == (feed == "fed")


def test_nested_workflow_budget_includes_selected_utf8_and_repaired_keys(invoke, client, admin_token, monkeypatch):
    model = {"name": "Weights", "key": "longer-key", "base": "any", "type": "main", "hash": "hash"}
    loader = _node("")
    loader["data"]["inputs"]["model"] = {"value": {"key": "other"}}
    leaf = create_workflow(client, admin_token, {**WORKFLOW_BODY, "name": "Leaf", "nodes": [loader]})
    child = create_workflow(client, admin_token, {**WORKFLOW_BODY, "name": "Child", "nodes": [_node(leaf)]})
    node = _node(child)
    node["data"]["inputs"]["model"] = {"value": {**model, "key": "m"}}
    create_workflow(client, admin_token, {**WORKFLOW_BODY, "name": "雪", "nodes": [node]})
    catalog = transfer.catalog(invoke, print)
    selected = [item for item in catalog if item["source_id"] != leaf]
    manual = transfer.prepare_export(invoke, selected)
    size = sum(len(json.dumps(item["workflow"], ensure_ascii=False, separators=(",", ":")).encode()) for item in manual)
    monkeypatch.setattr(transfer_archive, "MAX_WORKFLOW_BYTES", size - 1)
    with pytest.raises(ValueError, match="transfer limit"):
        transfer.prepare_export(invoke, selected)
    monkeypatch.setattr(transfer_archive, "MAX_WORKFLOW_BYTES", size)
    assert transfer.prepare_export(invoke, selected) == manual
    parent = [item for item in manual if item["name"] == "雪"]
    catalog.extend(
        [
            {**model, "kind": "model"},
            {**model, "kind": "model", "key": "other", "name": "Leaf model", "hash": "other"},
        ]
    )
    warnings = []
    extra = transfer.related_items(
        invoke,
        parent,
        catalog,
        warnings.append,
        include_workflows=True,
        include_models=True,
    )
    assert {item["name"] for item in extra} == {"Weights", "Leaf model"}
    assert any("limit" in line for line in warnings)
