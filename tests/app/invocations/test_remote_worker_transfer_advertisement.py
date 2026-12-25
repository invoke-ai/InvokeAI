import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from pydantic import ValidationError

from invokeai.app.invocations.remote_worker import model_transfer
from invokeai.app.services.config import config_default
from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, resolve_model_transfer_host


@pytest.mark.parametrize(
    "requested,configured,expected",
    [
        ("", "", ""),
        ("", "192.168.1.100", "192.168.1.100"),
        ("192.168.1.100", "192.168.1.100", "192.168.1.100"),
        ("PRIMARY.example", "primary.example", "primary.example"),
    ],
)
def test_transfer_host_resolution(requested, configured, expected):
    assert resolve_model_transfer_host(requested, configured) == expected


@pytest.mark.parametrize("requested", ["192.168.1.101", "other.example"])
def test_transfer_host_rejects_unapproved_override(requested):
    with pytest.raises(RemoteWorkerPolicyError, match="not authorized"):
        resolve_model_transfer_host(requested, "192.168.1.100")
    with pytest.raises(RemoteWorkerPolicyError, match="not authorized"):
        resolve_model_transfer_host(requested, "")


@pytest.mark.parametrize(
    "host",
    [
        "http://primary.example",
        "primary.example:9090",
        "user@primary.example",
        "primary.example/path",
        "127.1",
        "0.0.0.0",
        "169.254.1.1",
        "::1",
    ],
)
def test_invalid_transfer_host_rejected_in_config(host):
    with pytest.raises(ValidationError):
        DefaultInvokeAIAppConfig(remote_workers_enabled=True, remote_worker_model_transfer_host=host)


def test_transfer_host_configuration_normalizes_hostname():
    config = DefaultInvokeAIAppConfig(remote_workers_enabled=True, remote_worker_model_transfer_host="PRIMARY.example")
    assert config.remote_worker_model_transfer_host == "primary.example"


def _route_config(monkeypatch, mode):
    config = SimpleNamespace(
        remote_worker_auto_transfer_enabled=True,
        remote_workers_enabled=True,
        remote_worker_allowed_urls=["http://worker.example:9090"] if mode == "restricted" else [],
        remote_worker_hostname_addresses={"worker.example": ["192.168.1.101"]} if mode == "restricted" else {},
        remote_worker_security_mode=mode,
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)


def _answer(address):
    return (socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP, "", (address, 9090))


@pytest.mark.parametrize("mode", ["restricted", "trusted_lan"])
def test_route_uses_only_validated_numeric_address(monkeypatch, mode):
    _route_config(monkeypatch, mode)
    resolve = Mock(return_value=[_answer("192.168.1.101")])
    sock = MagicMock()
    sock.__enter__.return_value = sock
    sock.getsockname.return_value = ("192.168.1.100", 12345)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    assert model_transfer._route_local_ip("http://worker.example:9090") == "192.168.1.100"
    resolve.assert_called_once_with("worker.example", 9090, socket.AF_INET, socket.SOCK_DGRAM)
    sock.connect.assert_called_once_with(("192.168.1.101", 9090))


@pytest.mark.parametrize("mode,denied", [("restricted", "192.168.1.102"), ("trusted_lan", "169.254.169.254")])
def test_route_rejects_mixed_dns_answers_before_socket(monkeypatch, mode, denied):
    _route_config(monkeypatch, mode)
    monkeypatch.setattr(socket, "getaddrinfo", Mock(return_value=[_answer("192.168.1.101"), _answer(denied)]))
    create = Mock()
    monkeypatch.setattr(socket, "socket", create)
    with pytest.raises(model_transfer.ModelTransferError, match="authorized"):
        model_transfer._route_local_ip("http://worker.example:9090")
    create.assert_not_called()


def test_route_rejects_unapproved_worker_before_dns(monkeypatch):
    _route_config(monkeypatch, "restricted")
    resolve = Mock()
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    with pytest.raises(model_transfer.ModelTransferError, match="authorized"):
        model_transfer._route_local_ip("http://other.example:9090")
    resolve.assert_not_called()
