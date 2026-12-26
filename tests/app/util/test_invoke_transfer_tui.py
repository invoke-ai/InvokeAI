"""Drive the terminal prompts without touching an Invoke installation."""

import subprocess
import sys
import zipapp
from pathlib import Path
from types import SimpleNamespace

import pytest

from invokeai.app.util.transfer import __main__ as tui


def test_zipapp_starts_outside_invoke_with_only_the_standard_library(tmp_path: Path):
    tool = tmp_path / "invoke-transfer.pyz"
    zipapp.create_archive(Path(tui.__file__).parent, tool)
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(tool)],
        input="q\n",
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert "Export to ZIP" in result.stdout and "Import from ZIP" in result.stdout


def answer(monkeypatch, *lines):
    monkeypatch.setattr(sys, "argv", ["invoke-transfer"])
    lines = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))


def test_selection_across_pages_and_search_is_explicit_and_terminal_safe(monkeypatch, capsys):
    rows = [
        {"kind": "workflow", "name": f"Item {n}\x1b[2J", "origin": "Private\nproject", "source_id": str(n)}
        for n in range(32)
    ]
    rows[-1]["origin"] = "Shared"
    answer(monkeypatch, "4,1000000000000-1000000000002", "1-3", "n", "/shared", "all", "/", "2", "")

    assert tui.select_items(rows) == [rows[0], rows[2], rows[-1]]
    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "Private\nproject" not in output


def test_same_named_workflows_can_be_selected_by_id(monkeypatch):
    rows = [
        {"kind": "workflow", "name": "", "origin": "Shared", "source_id": f"source-{name}"}
        for name in ("first", "second")
    ]
    answer(monkeypatch, "/second", "all", "")

    assert tui.select_items(rows) == [rows[1]]


def _model(source):
    source.write_bytes(b"model")
    return {
        "kind": "model",
        "name": source.stem,
        "base": "sd-1",
        "type": "main",
        "key": source.stem,
        "hash": "blake3:" + source.stem,
        "path": source,
        "size": source.stat().st_size,
    }


@pytest.mark.parametrize("confirmation", ["", "yes"])
def test_export_shows_local_model_path_and_requires_confirmation(tmp_path, monkeypatch, capsys, confirmation):
    destination = tmp_path / "transfer.zip"
    client = SimpleNamespace(
        get=lambda path: {"multiuser_enabled": False, "setup_required": False}, user_id="system", is_admin=True
    )
    monkeypatch.setattr(tui.transfer_invoke, "Client", lambda port: client)
    source = tmp_path / "first.safetensors"
    rows = [_model(source), _model(tmp_path / "other.safetensors")]
    monkeypatch.setattr(tui.transfer_invoke, "catalog", lambda client, report: rows)
    answer(monkeypatch, "e", "", str(destination), "1", "", confirmation)

    assert tui.main() == 0
    assert str(source) in capsys.readouterr().out
    if confirmation:
        [item] = tui.transfer_archive.read_archive(destination)
        assert list(item["files"]) == [source.name]
    else:
        assert not destination.exists()


def test_export_preflights_invalid_items_before_confirmation_and_creates_no_empty_zip(tmp_path, monkeypatch, capsys):
    destination = tmp_path / "transfer.zip"
    workflow = {"kind": "workflow", "name": "Broken", "origin": "Shared", "source_id": "broken", "revision": 1}
    invalid_path = tmp_path / "vae"
    invalid_path.mkdir()
    (invalid_path / "pytorch_model.bin").write_bytes(b"weights")
    invalid = {**_model(tmp_path / "placeholder.safetensors"), "path": invalid_path, "name": "VAE"}

    def get(path):
        if path == "/api/v1/auth/status":
            return {"multiuser_enabled": False, "setup_required": False}
        return {
            "workflow": {
                "id": "broken",
                "name": "Broken",
                "nodes": "not a list",
                "meta": {"category": "user"},
            },
            "revision": 1,
            "is_public": True,
            "user_id": "system",
        }

    client = SimpleNamespace(get=get, user_id="system", is_admin=True)
    monkeypatch.setattr(tui.transfer_invoke, "Client", lambda port: client)
    monkeypatch.setattr(tui.transfer_invoke, "catalog", lambda client, report: [invalid, workflow])
    answer(monkeypatch, "e", "", str(destination), "1-2", "")

    assert tui.main() == 0
    output = capsys.readouterr().out
    assert "Cannot export VAE" in output and "Cannot export Broken" in output
    assert "No valid items to export" in output
    assert not destination.exists()


def test_export_rejects_zip_inside_any_selected_model_before_confirmation(tmp_path, monkeypatch, capsys):
    containing = tmp_path / "pipeline"
    containing.mkdir()
    (containing / "weights.safetensors").write_bytes(b"weights")
    model = {**_model(tmp_path / "placeholder.safetensors"), "name": "pipeline", "path": containing}
    valid = _model(tmp_path / "valid.safetensors")
    destination = containing / "transfer.zip"
    client = SimpleNamespace(
        get=lambda path: {"multiuser_enabled": False, "setup_required": False}, user_id="system", is_admin=True
    )
    monkeypatch.setattr(tui.transfer_invoke, "Client", lambda port: client)
    monkeypatch.setattr(tui.transfer_invoke, "catalog", lambda client, report: [model, valid])
    answer(monkeypatch, "e", "", str(destination), "1-2", "")

    assert tui.main() != 0
    output = capsys.readouterr().out
    assert "Choose a ZIP path outside the model" in output
    assert not destination.exists()


def _destination(tmp_path, monkeypatch, existing):
    models = tmp_path / "models"
    models.mkdir()
    responses = {
        "/api/v1/auth/status": {"multiuser_enabled": False, "setup_required": False},
        "/api/v2/models/": {"models": [existing]},
        "/api/v2/models/missing": {"models": []},
        "/api/v2/models/models_dir": str(models),
    }
    client = SimpleNamespace(get=responses.__getitem__, user_id="system", is_admin=True)
    monkeypatch.setattr(tui.transfer_invoke, "Client", lambda port: client)
    return models


def test_already_installed_model_needs_no_confirmation_or_staging(tmp_path, monkeypatch, capsys):
    existing = _model(tmp_path / "existing.safetensors")
    _destination(tmp_path, monkeypatch, existing)
    archive = tmp_path / "transfer.zip"
    tui.transfer_archive.write_archive(archive, [existing], print)
    answer(monkeypatch, "i", "", str(archive), "all", "")

    assert tui.main() == 0
    output = capsys.readouterr().out
    assert "already present" in output
    assert "Verifying" not in output


@pytest.mark.parametrize("pending", [True, False])
def test_only_new_install_staged_and_only_unsettled_install_retained(tmp_path, monkeypatch, capsys, pending):
    existing = _model(tmp_path / "existing.safetensors")
    models = _destination(tmp_path, monkeypatch, existing)
    source = tmp_path / "model.safetensors"
    archive = tmp_path / "transfer.zip"
    tui.transfer_archive.write_archive(archive, [_model(source), existing], print)
    staged = []

    def apply(client, items, plan, report, manifest=None):
        assert "path" not in items[1]
        [(model, _)] = plan.installs
        path = model["path"]
        assert path.is_relative_to(tmp_path.resolve()) and not path.is_relative_to(models.resolve())
        assert path.read_bytes() == b"model"
        staged.append(path)
        if pending:
            raise tui.transfer_invoke.InstallPendingError("Still running")
        raise ValueError("Install failed\x1b[2J")

    monkeypatch.setattr(tui.transfer_invoke, "apply_import", apply)
    answer(monkeypatch, "i", "9091", str(archive), "all", "", "yes")

    assert tui.main() != 0
    assert staged[0].exists() is pending
    assert source.read_bytes() == b"model"
    output = capsys.readouterr()
    assert "\x1b" not in output.out + output.err
    if pending:
        assert staged[0].relative_to(tmp_path.resolve()).parts[0] in output.out + output.err


def test_do_not_prompt_for_credentials_on_unrecognized_server(monkeypatch, capsys):
    client = SimpleNamespace(get=lambda path: {"setup_required": False, "multiuser_enabled": "yes"})
    monkeypatch.setattr(tui.transfer_invoke, "Client", lambda port: client)
    answer(monkeypatch, "e", "4455")

    assert tui.main() != 0
    assert "Unrecognized Invoke server" in capsys.readouterr().out


# None means no such prompt, because all calls are already selected or the account cannot export models.
@pytest.mark.parametrize(
    ("nested", "models", "confirm", "bad_related"),
    [
        ("", "", "yes", False),
        ("y", "", "yes", False),
        ("", "yes", "yes", False),
        ("yes", "yes", "yes", False),
        ("yes", None, "yes", False),
        (None, "", "yes", False),
        ("y", "y", "", False),
        ("yes", "yes", "yes", True),
    ],
)
def test_workflow_and_model_discovery_are_independent(
    tmp_path, monkeypatch, capsys, nested, models, confirm, bad_related
):
    archive = tmp_path / "transfer.zip"
    manual = _model(tmp_path / "manual.safetensors")
    used = _model(tmp_path / "used.safetensors")
    if bad_related:
        used_path = tmp_path / "used-vae"
        used_path.mkdir()
        (used_path / "pytorch_model.bin").write_bytes(b"weights")
        used["path"] = used_path
    unrelated = _model(tmp_path / "unrelated.safetensors")
    identifier = {key: used[key] for key in ("key", "hash", "name", "base", "type")}
    catalog = [
        {"kind": "workflow", "name": name, "origin": "Shared", "source_id": name, "revision": 1}
        for name in ("parent", "child", "leaf")
    ]
    if models is not None:
        catalog.extend([manual, used, unrelated])

    def get(path):
        if path == "/api/v1/auth/status":
            return {"multiuser_enabled": False, "setup_required": False}
        name = path.rsplit("/", 1)[-1]
        if name != "parent" and nested == "" and not models:
            pytest.fail("Declining both options must not fetch a called workflow")
        node_type, field, value = {
            "parent": ("call_saved_workflow", "workflow_id", "child"),
            "child": ("call_saved_workflow", "workflow_id", "leaf"),
            "leaf": ("model_loader", "model", identifier),
        }[name]
        node = {"type": node_type, "inputs": {field: {"name": field, "value": value}}}
        workflow = {
            **dict.fromkeys(("author", "contact", "description", "notes", "tags"), ""),
            "id": name,
            "name": name,
            "version": "1.0.0",
            "exposedFields": [],
            "nodes": [{"id": "n", "type": "invocation", "data": node}],
            "edges": [],
            "meta": {"category": "user", "version": "3.0.0"},
        }
        return {"workflow": workflow, "revision": 1, "workflow_id": name, "is_public": True, "user_id": "system"}

    client = SimpleNamespace(get=get, user_id="system", is_admin=models is not None)
    monkeypatch.setattr(tui.transfer_invoke, "Client", lambda port: client)
    monkeypatch.setattr(tui.transfer_invoke, "catalog", lambda client, report: catalog)
    selection = "1-3" if nested is None else "1"
    if models is not None:
        selection += ",4"
    choices = [choice for choice in (nested, models) if choice is not None]
    answer(monkeypatch, "e", "", str(archive), selection, "", *choices, confirm)

    assert tui.main() == 0
    expected = {"parent"}
    if nested != "":
        expected.update(("child", "leaf"))
    if models is not None:
        expected.add("manual")
    if models and not bad_related:
        expected.add("used")
    if confirm:
        names = {item["name"] for item in tui.transfer_archive.read_archive(archive)}
        assert names == expected
    else:
        assert not archive.exists()
    output = capsys.readouterr().out
    review = output.split("Review export")[-1]
    assert ("Workflow  leaf" in review) == ("leaf" in expected)
    assert (str(used["path"]) in review) == ("used" in expected)
    assert str(unrelated["path"]) not in review
    if bad_related:
        assert "Cannot export used" in output
