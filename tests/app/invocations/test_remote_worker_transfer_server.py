from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer, model_transfer


@pytest.mark.parametrize("directory", [False, True])
def test_transfer_host_resolution_failure_does_not_start_http_server(monkeypatch, tmp_path, directory):
    source = tmp_path / "model"
    module = diffusers_transfer if directory else model_transfer
    if directory:
        source.mkdir()
        (source / "model_index.json").write_text("{}", encoding="utf-8")
        transfer = diffusers_transfer.TemporaryDirectoryModelServer(source, "http://worker:9090")
    else:
        source.write_bytes(b"model")
        model = model_transfer.LocalModelFile(path=source, name="model", hash="hash")
        transfer = model_transfer.TemporaryModelServer(model, "http://worker:9090")

    http_server = Mock()
    monkeypatch.setattr(module, "_bind_transfer_server", http_server)
    monkeypatch.setattr(module, "_route_local_ip", Mock(side_effect=model_transfer.ModelTransferError("No LAN route")))
    with pytest.raises(model_transfer.ModelTransferError, match="No LAN route"), transfer:
        pytest.fail("Transfer entered despite failed host resolution")

    http_server.assert_not_called()


@pytest.fixture(autouse=True)
def _enable_remote_worker_sender_for_existing_tests(monkeypatch):
    from invokeai.app.services.config import config_default

    config = config_default.DefaultInvokeAIAppConfig(
        remote_worker_auto_transfer_enabled=True, remote_workers_enabled=True
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
