"""Master switch tests at the outbound and inbound network boundaries."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
from invokeai.app.invocations.remote_worker import model_transfer as sender
from invokeai.app.invocations.remote_worker import remote_client
from invokeai.app.services.config import config_default
from invokeai.app.util.remote_worker_security import RemoteWorkersDisabledError

URL = "http://192.168.1.100:9090"


@pytest.fixture
def disabled(monkeypatch):
    config = config_default.DefaultInvokeAIAppConfig(
        remote_workers_enabled=False,
        remote_worker_security_mode="trusted_lan",
        remote_worker_allowed_urls=[URL],
        remote_worker_allowed_transfer_hosts=["192.168.1.100"],
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    return config


@pytest.mark.parametrize("path", ["/api/v1/auth/status", "/api/v1/remote_workers/capacity"])
def test_client_disabled_before_opener(disabled, monkeypatch, path):
    opener = Mock(side_effect=AssertionError("Unexpected network access"))
    monkeypatch.setattr(remote_client.urllib.request, "build_opener", opener)
    client = remote_client.RemoteInvokeClient(remote_client.RemoteConfig.from_url(URL))
    with pytest.raises(remote_client.RemoteInvokeError, match="disabled by the administrator"):
        client._request_raw("GET", path)
    opener.assert_not_called()


def test_route_disabled_before_dns(disabled, monkeypatch):
    resolve = Mock(side_effect=AssertionError("Unexpected DNS"))
    monkeypatch.setattr(sender.socket, "getaddrinfo", resolve)
    with pytest.raises(sender.ModelTransferError, match="disabled by the administrator"):
        sender._route_local_ip(URL)
    resolve.assert_not_called()


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("host", ["", "192.168.1.200"])
def test_sender_disabled_before_inventory_or_bind(disabled, monkeypatch, tmp_path, directory, host):
    inventory = Mock(side_effect=AssertionError("Unexpected inventory"))
    snapshot = Mock(side_effect=AssertionError("Unexpected file access"))
    bind = Mock(side_effect=AssertionError("Unexpected bind"))
    monkeypatch.setattr(receiver, "inventory_directory", inventory)
    monkeypatch.setattr(sender, "_snapshot_transfer_file", snapshot)
    monkeypatch.setattr(sender, "_bind_transfer_server", bind)
    monkeypatch.setattr(receiver, "_bind_transfer_server", bind)
    transfer = (
        receiver.TemporaryDirectoryModelServer(tmp_path, URL, host)
        if directory
        else sender.TemporaryModelServer(sender.LocalModelFile(tmp_path / "model.gguf", "Model", "hash"), URL, host)
    )
    with pytest.raises(sender.ModelTransferError, match="disabled by the administrator"), transfer:
        pytest.fail("Disabled transfer started")
    inventory.assert_not_called()
    snapshot.assert_not_called()
    bind.assert_not_called()


def manifest(kind):
    return {
        "kind": kind,
        "base_url": "http://192.168.1.100:49152/" + "A" * 43,
        "name": "Model",
        "model_hash": "hash",
        "files": [{"path": "model.gguf", "size": 1, "sha256": "a" * 64}],
    }


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_receiver_disabled_before_job_creation(disabled, monkeypatch, kind):
    monkeypatch.setattr(receiver, "_JOBS", {})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})
    start = Mock(side_effect=AssertionError("Unexpected transfer thread"))
    monkeypatch.setattr(receiver.threading, "Thread", start)
    with pytest.raises(RemoteWorkersDisabledError, match="disabled by the administrator"):
        receiver.start_directory_install(manifest(kind), SimpleNamespace(configuration=disabled))
    assert not receiver._JOBS and not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    start.assert_not_called()


def test_receiver_rechecks_before_download(disabled, monkeypatch, tmp_path):
    monkeypatch.setattr(receiver, "_JOBS", {1: {"status": "waiting"}})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {"hash": 1})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {1: threading.Event()})
    session = Mock(side_effect=AssertionError("Unexpected download"))
    monkeypatch.setattr(receiver, "_directory_download_session", session)
    config = SimpleNamespace(models_path=tmp_path, remote_workers_enabled=False)
    receiver._run_install(
        1,
        receiver._validated_manifest(manifest("file")),
        SimpleNamespace(configuration=config, logger=Mock()),
        kind="file",
    )
    assert receiver._JOBS[1]["status"] == "error"
    assert "disabled by the administrator" in receiver._JOBS[1]["error"]
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    session.assert_not_called()


@pytest.fixture
def transfers_disabled(disabled):
    disabled.remote_workers_enabled = True
    assert disabled.remote_worker_auto_transfer_enabled is False
    return disabled


def test_transfer_opt_in_requires_both_administrator_switches(disabled):
    from invokeai.app.util.remote_worker_security import (
        RemoteModelTransfersDisabledError,
        require_remote_model_transfer_enabled,
    )

    disabled.remote_worker_auto_transfer_enabled = True
    with pytest.raises(RemoteWorkersDisabledError):
        require_remote_model_transfer_enabled(disabled)
    disabled.remote_workers_enabled = True
    require_remote_model_transfer_enabled(disabled)
    disabled.remote_worker_auto_transfer_enabled = False
    with pytest.raises(RemoteModelTransfersDisabledError, match="disabled by the administrator"):
        require_remote_model_transfer_enabled(disabled)
    with pytest.raises(RemoteModelTransfersDisabledError):
        require_remote_model_transfer_enabled(SimpleNamespace(remote_workers_enabled=True))


@pytest.mark.parametrize("path", ["/api/v1/remote_workers/models/transfer"])
def test_transfer_submission_blocked_before_network(transfers_disabled, monkeypatch, path):
    opener = Mock(side_effect=AssertionError("Unexpected network access"))
    monkeypatch.setattr(remote_client.urllib.request, "build_opener", opener)
    client = remote_client.RemoteInvokeClient(remote_client.RemoteConfig.from_url(URL))
    with pytest.raises(remote_client.RemoteInvokeError, match="Automatic Remote Worker model transfers are disabled"):
        client._request_raw("POST", path)
    opener.assert_not_called()


def test_non_transfer_request_remains_available(transfers_disabled, monkeypatch):
    from unittest.mock import MagicMock

    opener = MagicMock()
    opener.open.return_value.__enter__.return_value.read.side_effect = [b"{}", b""]
    monkeypatch.setattr(remote_client.urllib.request, "build_opener", Mock(return_value=opener))
    client = remote_client.RemoteInvokeClient(remote_client.RemoteConfig.from_url(URL))
    assert client._request_raw("GET", "/api/v1/remote_workers/capacity") == b"{}"
    opener.open.assert_called_once()


def test_missing_model_handler_rejects_before_file_lookup(transfers_disabled, monkeypatch):
    from invokeai.app.invocations.remote_worker import model_transfer_state
    from invokeai.app.invocations.remote_worker import remote_nodes as nodes

    resolve = Mock(side_effect=AssertionError("Unexpected local model access"))
    register = Mock(side_effect=AssertionError("Unexpected transfer registration"))
    monkeypatch.setattr(sender, "resolve_local_model_file", resolve)
    monkeypatch.setattr(model_transfer_state, "register_model_transfer", register)
    with pytest.raises(remote_client.RemoteInvokeError, match="Automatic Remote Worker model transfers are disabled"):
        nodes._transfer_missing_model_to_remote(
            context=Mock(),
            invocation=Mock(),
            remote_client=Mock(),
            remote_index=1,
            identifier={"key": "model"},
            transfer_host="",
            timeout_seconds=60,
        )
    resolve.assert_not_called()
    register.assert_not_called()


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("host", ["", "192.168.1.200"])
def test_transfer_switch_blocks_sender(transfers_disabled, monkeypatch, tmp_path, directory, host):
    inventory = Mock(side_effect=AssertionError("Unexpected inventory"))
    snapshot = Mock(side_effect=AssertionError("Unexpected file access"))
    bind = Mock(side_effect=AssertionError("Unexpected bind"))
    monkeypatch.setattr(receiver, "inventory_directory", inventory)
    monkeypatch.setattr(sender, "_snapshot_transfer_file", snapshot)
    monkeypatch.setattr(sender, "_bind_transfer_server", bind)
    monkeypatch.setattr(receiver, "_bind_transfer_server", bind)
    transfer = (
        receiver.TemporaryDirectoryModelServer(tmp_path, URL, host)
        if directory
        else sender.TemporaryModelServer(sender.LocalModelFile(tmp_path / "model.gguf", "Model", "hash"), URL, host)
    )
    with (
        pytest.raises(sender.ModelTransferError, match="Automatic Remote Worker model transfers are disabled"),
        transfer,
    ):
        pytest.fail("Disabled transfer started")
    inventory.assert_not_called()
    snapshot.assert_not_called()
    bind.assert_not_called()


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_transfer_switch_blocks_receiver(transfers_disabled, monkeypatch, kind):
    from invokeai.app.util.remote_worker_security import RemoteModelTransfersDisabledError

    monkeypatch.setattr(receiver, "_JOBS", {})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})
    start = Mock(side_effect=AssertionError("Unexpected transfer thread"))
    monkeypatch.setattr(receiver.threading, "Thread", start)
    with pytest.raises(RemoteModelTransfersDisabledError, match="disabled by the administrator"):
        receiver.start_directory_install(manifest(kind), SimpleNamespace(configuration=transfers_disabled))
    assert not receiver._JOBS and not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    start.assert_not_called()


def test_receiver_rechecks_transfer_switch_before_download(transfers_disabled, monkeypatch, tmp_path):
    monkeypatch.setattr(receiver, "_JOBS", {1: {"status": "waiting"}})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {"hash": 1})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {1: threading.Event()})
    session = Mock(side_effect=AssertionError("Unexpected download"))
    monkeypatch.setattr(receiver, "_directory_download_session", session)
    config = SimpleNamespace(
        models_path=tmp_path, remote_workers_enabled=True, remote_worker_auto_transfer_enabled=False
    )
    receiver._run_install(
        1,
        receiver._validated_manifest(manifest("file")),
        SimpleNamespace(configuration=config, logger=Mock()),
        kind="file",
    )
    assert receiver._JOBS[1]["status"] == "error"
    assert "Automatic Remote Worker model transfers are disabled" in receiver._JOBS[1]["error"]
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    session.assert_not_called()
