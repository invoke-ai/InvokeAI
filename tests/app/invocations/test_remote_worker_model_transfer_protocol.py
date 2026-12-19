"""File and directory transfers share one guarded receiver and job lifecycle."""

import hashlib
import io
import json
import threading
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
from invokeai.app.invocations.remote_worker.model_transfer import (
    LocalModelFile,
    ModelTransferError,
    TemporaryModelServer,
)
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteConfig,
    RemoteInvokeClient,
    RemoteInvokeError,
    RemoteModelUnavailableError,
)


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(receiver, "_JOBS", {})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})
    monkeypatch.setattr(receiver, "_NEXT_JOB_ID", 0)


def config(tmp_path):
    return SimpleNamespace(
        models_path=tmp_path,
        remote_worker_auto_transfer_enabled=True,
        remote_workers_enabled=True,
        remote_worker_allowed_transfer_hosts=["127.0.0.1"],
        remote_worker_hostname_addresses={},
        remote_worker_security_mode="restricted",
        allow_private_download_urls=False,
    )


@pytest.mark.parametrize(
    "kind, corrupt, mismatch",
    [("file", False, False), ("directory", False, False), ("file", True, False), ("file", False, True)],
)
def test_guarded_receiver_installs_correct_path(tmp_path, registry, kind, corrupt, mismatch, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "model.safetensors"
    payload = b"test model bytes"
    file.write_bytes(payload)
    model = LocalModelFile(file, "Example", "model-hash")
    installer = Mock()
    received = []

    def import_model(path, *, config, inplace):
        path = Path(path)
        assert not inplace
        assert config.name == "Example"
        assert path.is_file() if kind == "file" else path.is_dir()
        received.append(path)
        actual = path if kind == "file" else path / file.name
        assert actual.read_bytes() == payload
        return object()

    installer.heuristic_import.side_effect = import_model
    installer.wait_for_job.return_value = SimpleNamespace(
        status="completed",
        config_out=SimpleNamespace(hash="different-hash" if mismatch else model.hash, key="installed"),
    )
    services = SimpleNamespace(
        configuration=config(tmp_path), model_manager=SimpleNamespace(install=installer), logger=Mock()
    )
    server = (
        TemporaryModelServer(model, "http://127.0.0.1:9090", advertise_host="127.0.0.1")
        if kind == "file"
        else receiver.TemporaryDirectoryModelServer(source, "http://127.0.0.1:9090", advertise_host="127.0.0.1")
    )
    with server:
        if kind == "file":
            manifest = server.manifest()
        else:
            manifest = server.manifest(name=model.name, model_hash=model.hash)
            manifest["kind"] = kind
        assert manifest["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
        if corrupt:
            manifest["files"][0]["sha256"] = "0" * 64
            monkeypatch.setattr(receiver.time, "sleep", lambda *_: None)
        job_id = 1
        receiver._JOBS[job_id] = {"status": "waiting", "bytes": 0}
        receiver._CANCEL_EVENTS[job_id] = threading.Event()
        receiver._ACTIVE_HASHES[model.hash] = job_id
        receiver._run_install(job_id, receiver._validated_manifest(manifest), services, kind=kind)
    if corrupt:
        assert receiver._JOBS[job_id]["status"] == "error"
        assert "Hash/size verification failed" in receiver._JOBS[job_id]["error"]
        installer.heuristic_import.assert_not_called()
    elif mismatch:
        assert receiver._JOBS[job_id]["status"] == "error"
        assert "Installed model hash differs from primary" in receiver._JOBS[job_id]["error"]
        assert "Check model key installed" in receiver._JOBS[job_id]["error"]
        assert "not been automatically removed" in receiver._JOBS[job_id]["error"]
        installer.heuristic_import.assert_called_once()
        assert not received[0].exists()
        assert "model_key" not in receiver._JOBS[job_id]
    else:
        assert receiver._JOBS[job_id]["status"] == "completed", receiver._JOBS[job_id]
        assert receiver._JOBS[job_id]["model_key"] == "installed"
        assert installer.heuristic_import.call_count == 1
        assert not received[0].exists()
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS


def test_single_file_hashing_can_cancel(tmp_path):
    file = tmp_path / "model.gguf"
    file.write_bytes(b"weights")
    with TemporaryModelServer(LocalModelFile(file, "Model", "hash"), "http://127.0.0.1:9090", "127.0.0.1") as server:
        with pytest.raises(ModelTransferError, match="preparation cancelled"):
            server.manifest(should_cancel=lambda: True)


@pytest.mark.parametrize("paths", [[], ["a.gguf", "b.gguf"], ["nested/a.gguf"], ["CON.gguf"], ["bad?.gguf"]])
def test_invalid_single_file_manifest_rejected_before_thread(tmp_path, registry, monkeypatch, paths):
    thread = Mock()
    monkeypatch.setattr(receiver.threading, "Thread", thread)
    manifest = {
        "kind": "file",
        "base_url": "http://127.0.0.1:49152/" + "A" * 43,
        "name": "Model",
        "model_hash": "hash",
        "files": [{"path": path, "size": 1, "sha256": "a" * 64} for path in paths],
    }
    with pytest.raises(ValueError):
        receiver.start_directory_install(manifest, SimpleNamespace(configuration=config(tmp_path)))
    thread.assert_not_called()
    assert not receiver._JOBS


def test_single_file_submission_passes_kind_to_shared_job(tmp_path, registry, monkeypatch):
    thread = Mock()
    monkeypatch.setattr(receiver.threading, "Thread", thread)
    manifest = {
        "kind": "file",
        "base_url": "http://127.0.0.1:49152/" + "A" * 43,
        "name": "Model",
        "model_hash": "hash",
        "files": [{"path": "model.gguf", "size": 1, "sha256": "a" * 64}],
    }
    job = receiver.start_directory_install(manifest, SimpleNamespace(configuration=config(tmp_path)))
    assert job["kind"] == "file"
    assert thread.call_args.kwargs["target"] is receiver._run_install
    assert thread.call_args.kwargs["kwargs"] == {"kind": "file"}
    thread.return_value.start.assert_called_once_with()
    manifest["kind"] = "directory"
    with pytest.raises(ValueError, match="incompatible model transfer"):
        receiver.start_directory_install(manifest, SimpleNamespace(configuration=config(tmp_path)))
    assert thread.call_count == 1


def test_client_uses_secured_submission_and_existing_job_endpoints(monkeypatch):
    client = object.__new__(RemoteInvokeClient)
    request_json = Mock(return_value={"id": 7})
    request = Mock()
    monkeypatch.setattr(client, "_request_json", request_json)
    monkeypatch.setattr(client, "_request", request)
    manifest = {"kind": "file"}
    assert client.install_model_transfer(manifest) == {"id": 7}
    request_json.assert_called_once_with("POST", "/api/v1/remote_workers/models/transfer", payload=manifest)
    client.get_model_transfer_job(7)
    request_json.assert_called_with("GET", "/api/v1/remote_workers/diffusers/install/7")
    client.cancel_model_transfer(7)
    request.assert_called_once_with("DELETE", "/api/v1/remote_workers/diffusers/install/7")
    request_json.reset_mock()
    request_json.side_effect = RemoteInvokeError("HTTP 404")
    with pytest.raises(RemoteInvokeError, match="HTTP 404"):
        client.install_model_transfer(manifest)
    request_json.assert_called_once_with("POST", "/api/v1/remote_workers/models/transfer", payload=manifest)


@pytest.fixture(autouse=True)
def _enable_remote_worker_sender_for_existing_tests(monkeypatch):
    from invokeai.app.services.config import config_default

    config = config_default.DefaultInvokeAIAppConfig(
        remote_worker_auto_transfer_enabled=True, remote_workers_enabled=True
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)


@pytest.mark.parametrize(
    ("status", "detail", "expected_message"),
    [
        (403, {"code": "remote_worker_model_transfers_disabled"}, "Model transfers are disabled on this worker"),
        (403, {"code": "remote_workers_disabled"}, "Remote Workers are disabled on this worker"),
        (403, "Admin privileges required", "Installing models requires a worker administrator"),
        (403, {"code": "unrecognized"}, None),
        (503, {"code": "remote_worker_model_transfers_disabled"}, None),
        (403, None, None),
    ],
)
def test_transfer_submission_classifies_explicit_receiver_denials(monkeypatch, status, detail, expected_message):
    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test"))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    body = json.dumps({"detail": detail}).encode() if detail is not None else b"not JSON"
    error = urllib.error.HTTPError(client.config.base_url, status, "Rejected", {}, io.BytesIO(body))
    raw = Mock(side_effect=error)
    monkeypatch.setattr(client, "_request_raw", raw)

    with pytest.raises(RemoteInvokeError) as caught:
        client.install_model_transfer({"kind": "file"})

    if expected_message is not None:
        assert isinstance(caught.value, RemoteModelUnavailableError)
        assert expected_message in str(caught.value)
        assert "HTTP 403" not in str(caught.value)
    else:
        assert type(caught.value) is RemoteInvokeError
        assert f"HTTP {status}" in str(caught.value)
    assert raw.call_count == 1
    assert error.fp.closed


def test_admin_denial_on_other_endpoint_is_not_missing_model(monkeypatch):
    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test"))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    error = urllib.error.HTTPError(
        client.config.base_url, 403, "Forbidden", {}, io.BytesIO(b'{"detail":"Admin privileges required"}')
    )
    monkeypatch.setattr(client, "_request_raw", Mock(side_effect=error))
    with pytest.raises(RemoteInvokeError, match="HTTP 403") as caught:
        client.get_current_item()
    assert type(caught.value) is RemoteInvokeError
