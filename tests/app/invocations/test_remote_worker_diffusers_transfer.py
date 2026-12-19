"""Safety and integrity checks for directory-based remote-worker model transfer."""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path

import pytest

from invokeai.app.invocations.remote_worker.diffusers_transfer import (
    DirectoryFile,
    _safe_path,
    _validate_transferable_model_files,
    _validated_manifest,
    inventory_directory,
)
from invokeai.app.invocations.remote_worker.model_transfer import ModelTransferError


def test_rejects_unsafe_relative_paths() -> None:
    for path in (
        "../other",
        "/absolute",
        "a//b",
        "a/./b",
        "a/../b",
        "C:/model",
        "a\\b",
        "a/CON:",
    ):
        with pytest.raises(ValueError):
            _safe_path(path)


def test_directory_inventory_preserves_subfolders_and_hashes(tmp_path: Path) -> None:
    root = tmp_path / "model"
    (root / "unet").mkdir(parents=True)
    (root / "model_index.json").write_bytes(b"{}")
    (root / "unet" / "weights.safetensors").write_bytes(b"weights")

    files = inventory_directory(root)
    assert {file.path for file in files} == {"model_index.json", "unet/weights.safetensors"}
    weights = next(file for file in files if file.path == "unet/weights.safetensors")
    assert weights.size == 7
    assert weights.sha256 == hashlib.sha256(b"weights").hexdigest()


def test_directory_inventory_can_cancel_during_large_file_hashing(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "weights.safetensors").write_bytes(b"x" * (2 * 1024 * 1024 + 1))

    calls = 0

    def should_cancel() -> bool:
        nonlocal calls
        calls += 1
        # One directory-walk check, one per-file check, then the first hash
        # chunk is allowed. Cancel before hashing the second chunk.
        return calls >= 4

    with pytest.raises(ModelTransferError, match="preparation cancelled"):
        inventory_directory(root, should_cancel)


def test_directory_inventory_refuses_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "model_index.json").write_bytes(b"{}")
    link = root / "outside"
    try:
        link.symlink_to(root / "model_index.json")
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ModelTransferError):
        inventory_directory(root)


def test_receiver_rejects_manifest_path_traversal() -> None:
    for path in (
        "../outside",
        "a/../../outside",
        "/absolute",
        "C:/evil",
        "a\\b",
        "a//b",
    ):
        manifest = {
            "base_url": "http://127.0.0.1:9999/token",
            "name": "Test",
            "model_hash": "model-hash",
            "files": [{"path": path, "size": 1, "sha256": hashlib.sha256(b"x").hexdigest()}],
        }
        with pytest.raises(ValueError):
            _validated_manifest(manifest)


@pytest.mark.parametrize(
    "paths",
    [
        ["model_index.json", "unet/diffusion_pytorch_model.safetensors"],
        ["text_encoder_2/model.safetensors", "tokenizer_2/tokenizer.json"],
        ["text_encoder_2/config.json", "tokenizer_2/tokenizer.json"],
        ["encoder/weights.gguf"],
        ["subfolder/modular_model_index.json"],
    ],
)
def test_accepts_pipeline_or_standalone_component(paths: list[str]) -> None:
    _validate_transferable_model_files([DirectoryFile(path, 123, "ignored") for path in paths])


@pytest.mark.parametrize(
    "files",
    [
        [DirectoryFile("tokenizer_2/tokenizer.json", 100, "ignored")],
        [DirectoryFile("tokenizer_2/tokenizer_config.json", 100, "ignored")],
        [DirectoryFile("text_encoder_2/model.safetensors", 0, "ignored")],
        [DirectoryFile("text_encoder_2/config.json", 0, "ignored")],
    ],
)
def test_rejects_incomplete_local_model(files: list[DirectoryFile]) -> None:
    with pytest.raises(ModelTransferError, match="Repair or reinstall"):
        _validate_transferable_model_files(files)


def test_private_directory_transfer_is_rejected_by_default(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
    from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
    from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError

    manifest = {
        "base_url": "http://127.0.0.1:49152/" + "A" * 43,
        "name": "Test",
        "model_hash": "model-hash",
        "files": [{"path": "model_index.json", "size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}],
    }

    services = SimpleNamespace(
        configuration=DefaultInvokeAIAppConfig(
            allow_private_download_urls=True, remote_worker_auto_transfer_enabled=True, remote_workers_enabled=True
        )
    )
    thread = Mock()
    monkeypatch.setattr(receiver.threading, "Thread", thread)

    with pytest.raises(RemoteWorkerPolicyError, match="not authorized"):
        receiver.start_directory_install(manifest, services)

    thread.assert_not_called()


def test_directory_download_uses_approved_socket_guard():
    from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
    from invokeai.app.util.remote_worker_security import TransferSourcePolicy
    from invokeai.app.util.remote_worker_transport import ApprovedHTTPHandler, ApprovedHTTPSHandler

    destination = TransferSourcePolicy(["127.0.0.1"], {}).authorize("http://127.0.0.1:49152/" + "A" * 43)
    with closing(receiver._directory_download_session(destination)) as session:
        assert any(isinstance(handler, ApprovedHTTPHandler) for handler in session.handlers)
        assert any(isinstance(handler, ApprovedHTTPSHandler) for handler in session.handlers)
        assert not session.addheaders or all(name.lower() != "authorization" for name, _ in session.addheaders)


def test_allowed_lan_directory_download_resumes_partial_file(tmp_path, monkeypatch):
    import threading

    from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver

    source = tmp_path / "source"
    source.mkdir()
    payload = b'{"test": true}'
    (source / "model_index.json").write_bytes(payload)

    file = DirectoryFile(
        "model_index.json",
        len(payload),
        hashlib.sha256(payload).hexdigest(),
    )

    destination = tmp_path / "destination" / file.path
    destination.parent.mkdir()
    part = destination.with_name(destination.name + ".part")
    part.write_bytes(payload[:4])

    monkeypatch.setattr(receiver, "_JOBS", {1: {"bytes": 0}})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {1: threading.Event()})

    from invokeai.app.util.remote_worker_security import TransferSourcePolicy

    with receiver.TemporaryDirectoryModelServer(source, "http://127.0.0.1:9090", advertise_host="127.0.0.1") as server:
        approved = TransferSourcePolicy(["127.0.0.1"], {}).authorize(server.url)
        with closing(receiver._directory_download_session(approved)) as session:
            receiver._download_file(server.url, file, destination, 1, 0, session=session)

    assert destination.read_bytes() == payload
    assert not part.exists()
    assert receiver._JOBS[1]["bytes"] == len(payload)


def test_directory_download_does_not_follow_redirects(tmp_path, monkeypatch):
    import threading
    from unittest.mock import MagicMock, Mock

    from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver

    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {1: threading.Event()})
    monkeypatch.setattr(receiver.time, "sleep", lambda *_args: None)

    response = MagicMock()
    response.status = 302
    response.headers = {"Location": "http://127.0.0.1/private"}
    response.__enter__.return_value = response

    session = Mock()
    session.open.return_value = response

    file = DirectoryFile("model_index.json", 2, hashlib.sha256(b"{}").hexdigest())
    destination = tmp_path / file.path

    with pytest.raises(RuntimeError, match="Unexpected HTTP status 302"):
        receiver._download_file(
            "https://example.com/token",
            file,
            destination,
            1,
            0,
            session=session,
        )

    assert session.open.call_count == 3
    assert all(
        call.args[0].full_url == "https://example.com/token/model_index.json" for call in session.open.call_args_list
    )
    response.read.assert_not_called()
    assert not destination.exists()


@pytest.fixture(autouse=True)
def _enable_remote_worker_sender_for_existing_tests(monkeypatch):
    from invokeai.app.services.config import config_default

    config = config_default.DefaultInvokeAIAppConfig(
        remote_worker_auto_transfer_enabled=True, remote_workers_enabled=True
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
