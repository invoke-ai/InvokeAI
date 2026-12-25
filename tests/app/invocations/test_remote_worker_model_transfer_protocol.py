"""File and directory transfers share one guarded receiver and job lifecycle."""

import hashlib
import io
import json
import threading
import traceback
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
    RemoteModelTransferCapacityError,
    RemoteModelUnavailableError,
)

pytestmark = pytest.mark.usefixtures("remote_transfer_enabled")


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
def test_guarded_receiver_installs_correct_path(
    tmp_path, remote_receiver_job_registry, kind, corrupt, mismatch, monkeypatch
):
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
def test_invalid_single_file_manifest_rejected_before_thread(
    tmp_path, remote_receiver_job_registry, monkeypatch, paths
):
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


def test_single_file_submission_passes_kind_to_shared_job(tmp_path, remote_receiver_job_registry, monkeypatch):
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


@pytest.mark.parametrize("job_id", [7, (1 << 127) + 123])
def test_client_uses_secured_submission_and_existing_job_endpoints(monkeypatch, job_id):
    client = object.__new__(RemoteInvokeClient)
    request_json = Mock(return_value=json.loads(json.dumps({"id": job_id})))
    request = Mock()
    monkeypatch.setattr(client, "_request_json", request_json)
    monkeypatch.setattr(client, "_request", request)
    manifest = {"kind": "file"}
    job = client.install_model_transfer(manifest)
    assert job == {"id": job_id}
    assert int(job["id"]) == job_id
    request_json.assert_called_once_with("POST", "/api/v1/remote_workers/models/transfer", payload=manifest)
    client.get_model_transfer_job(int(job["id"]))
    request_json.assert_called_with("GET", f"/api/v1/remote_workers/diffusers/install/{job_id}")
    client.cancel_model_transfer(int(job["id"]))
    request.assert_called_once_with("DELETE", f"/api/v1/remote_workers/diffusers/install/{job_id}")
    request_json.reset_mock()
    request_json.side_effect = RemoteInvokeError("HTTP 404")
    with pytest.raises(RemoteInvokeError, match="HTTP 404"):
        client.install_model_transfer(manifest)
    request_json.assert_called_once_with("POST", "/api/v1/remote_workers/models/transfer", payload=manifest)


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


@pytest.mark.parametrize(
    ("detail", "expected_error", "message"),
    [
        ("Too many simultaneous model transfer requests", RemoteModelTransferCapacityError, "Too many simultaneous"),
        ("Too many simultaneous directory transfers", RemoteModelTransferCapacityError, "Too many simultaneous"),
        (
            "Previous transfer cancellation is still being cleaned up; retry shortly",
            RemoteModelTransferCapacityError,
            "Previous transfer cancellation",
        ),
        ("Aggregate model transfer size limit exceeded", RemoteModelTransferCapacityError, "Aggregate model transfer"),
        (
            "Insufficient free disk space while other model transfers reserve storage",
            RemoteModelTransferCapacityError,
            "other model transfers reserve storage",
        ),
        (
            "Insufficient free disk space for model transfer staging and installation",
            RemoteModelUnavailableError,
            "Insufficient free disk space",
        ),
        ("Invalid model file hash", RemoteModelUnavailableError, "Invalid model file hash"),
        (
            "Invalid temporary model transfer port or token path.",
            RemoteModelUnavailableError,
            "Invalid temporary model transfer port or token path",
        ),
        (
            "Remote Worker destination is not authorized by the administrator.",
            RemoteModelUnavailableError,
            "not authorized by the administrator",
        ),
        (
            "Remote Worker destination is not authorized in Trusted LAN mode.",
            RemoteModelUnavailableError,
            "not authorized in Trusted LAN mode",
        ),
        ("Model exceeds transfer size limit", RemoteModelUnavailableError, "Model exceeds transfer size limit"),
        (
            "An incompatible model transfer is already active",
            RemoteModelUnavailableError,
            "incompatible model transfer",
        ),
        (
            "Could not determine available model transfer storage",
            RemoteModelUnavailableError,
            "Could not determine available model transfer storage",
        ),
        (
            "Invalid manifest: Too many simultaneous model transfer requests",
            RemoteModelUnavailableError,
            "HTTP 422",
        ),
        (
            [{"input": "secret-transfer-capability", "msg": "Invalid manifest"}],
            RemoteModelUnavailableError,
            "HTTP 422",
        ),
        (None, RemoteModelUnavailableError, "HTTP 422"),
    ],
)
def test_transfer_validation_rejection_preserves_retry_classification(monkeypatch, detail, expected_error, message):
    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test"))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    body = json.dumps({"detail": detail}).encode() if detail is not None else b"not JSON"
    error = urllib.error.HTTPError(client.config.base_url, 422, "Rejected", {}, io.BytesIO(body))
    raw = Mock(side_effect=error)
    monkeypatch.setattr(client, "_request_raw", raw)

    with pytest.raises(expected_error, match=message) as caught:
        client.install_model_transfer({"kind": "file"})

    assert type(caught.value) is expected_error
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert "secret-transfer-capability" not in str(caught.value)
    if expected_error is RemoteModelTransferCapacityError:
        assert str(caught.value) == detail
    # Do not loop on submission or retain the source server for a capacity wait.
    raw.assert_called_once()
    assert error.fp.closed


@pytest.mark.parametrize(
    "prefix",
    ["Rejected", "Too many simultaneous model transfer requests", "Invalid model file hash"],
)
def test_transfer_rejection_does_not_expose_untrusted_diagnostics(monkeypatch, prefix):
    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test"))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    secrets = ("synthetic-bearer", "synthetic-password", "synthetic-other-capability")
    diagnostic = f"{prefix}; Authorization: Bearer {secrets[0]}; password={secrets[1]}; http://primary/{secrets[2]}"
    body = json.dumps({"detail": diagnostic}).encode()
    # The HTTP reason itself can also be untrusted. It must not appear in the
    # formatted traceback of the sanitized exception.
    error = urllib.error.HTTPError(client.config.base_url, 422, diagnostic, {}, io.BytesIO(body))
    raw = Mock(side_effect=error)
    monkeypatch.setattr(client, "_request_raw", raw)

    with pytest.raises(RemoteModelUnavailableError) as caught:
        client.install_model_transfer({"kind": "file"})

    assert type(caught.value) is RemoteModelUnavailableError
    assert str(caught.value) == "Model transfer rejected (HTTP 422)."
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    formatted = "".join(traceback.format_exception(caught.value))
    assert all(secret not in formatted for secret in secrets)
    raw.assert_called_once()
    assert error.fp.closed


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("GET", "/api/v1/remote_workers/diffusers/install/7", 422),
        ("POST", "/api/v1/remote_workers/models/transfer", 503),
    ],
)
def test_capacity_reason_is_not_retryable_outside_transfer_admission(monkeypatch, method, path, status):
    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test"))
    monkeypatch.setattr(client, "_ensure_auth_mode", Mock())
    body = b'{"detail":"Too many simultaneous model transfer requests"}'
    error = urllib.error.HTTPError(client.config.base_url, status, "Rejected", {}, io.BytesIO(body))
    monkeypatch.setattr(client, "_request_raw", Mock(side_effect=error))
    with pytest.raises(RemoteInvokeError, match=f"HTTP {status}") as caught:
        client._request(method, path)
    assert type(caught.value) is RemoteInvokeError
