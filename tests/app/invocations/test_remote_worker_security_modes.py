import socket
from unittest.mock import Mock

import pytest

from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, WorkerDestinationPolicy
from invokeai.app.util.remote_worker_transport import _connect_approved


def _lan():
    return WorkerDestinationPolicy([], {}, mode="trusted_lan")


@pytest.mark.parametrize(
    "url", ["http://10.0.0.1:9090", "http://172.16.1.2", "https://192.168.1.100/Invoke", "http://[fd00::1]:9090"]
)
def test_trusted_lan_allows_private_literals(url):
    destination = _lan().authorize(url)
    destination.check_peer(destination.host, destination.port)


@pytest.mark.parametrize(
    "url",
    [
        "http://8.8.8.8",
        "http://127.0.0.1",
        "http://169.254.169.254",
        "http://100.64.0.1",
        "http://192.0.2.1",
        "http://[2001:4860::8888]",
        "http://[::ffff:127.0.0.1]",
    ],
)
def test_trusted_lan_denies_non_lan_literals(url):
    with pytest.raises(RemoteWorkerPolicyError):
        _lan().authorize(url)


def test_trusted_lan_with_allowlist_does_not_grant_other_addresses():
    policy = WorkerDestinationPolicy(["http://192.168.1.10:9090"], {}, mode="trusted_lan")
    policy.authorize("http://192.168.1.10:9090")
    with pytest.raises(RemoteWorkerPolicyError):
        policy.authorize("http://192.168.1.11:9090")


def test_explicit_hostname_pins_still_required_with_allowlist():
    with pytest.raises(RemoteWorkerPolicyError):
        WorkerDestinationPolicy(["http://worker.example"], {}, mode="trusted_lan")


def test_trusted_lan_provisional_hostname_admission_does_not_resolve(monkeypatch):
    resolver = Mock(side_effect=AssertionError("Unexpected DNS lookup"))
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    _lan().authorize("http://worker.local:9090")
    resolver.assert_not_called()


def _answer(address, port=9090):
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, port))


def test_trusted_lan_validates_dns_before_connecting(monkeypatch):
    destination = _lan().authorize("http://worker.local:9090")
    resolver = Mock(return_value=[_answer("192.168.1.10"), _answer("8.8.8.8")])
    factory = Mock(side_effect=AssertionError("Unexpected socket creation"))
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    monkeypatch.setattr(socket, "socket", factory)
    with pytest.raises(RemoteWorkerPolicyError):
        _connect_approved(destination, ("worker.local", 9090))
    factory.assert_not_called()


def test_trusted_lan_connects_numeric_address_and_checks_peer(monkeypatch):
    destination = _lan().authorize("http://worker.local:9090")
    resolver = Mock(return_value=[_answer("192.168.1.10")])
    sock = Mock()
    sock.getpeername.return_value = ("192.168.1.10", 9090)
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    assert _connect_approved(destination, ("worker.local", 9090)) is sock
    sock.connect.assert_called_once_with(("192.168.1.10", 9090))
    assert resolver.call_count == 1


def test_trusted_lan_rejects_different_connected_peer(monkeypatch):
    destination = _lan().authorize("http://worker.local:9090")
    sock = Mock()
    sock.getpeername.return_value = ("192.168.1.11", 9090)
    monkeypatch.setattr(socket, "getaddrinfo", Mock(return_value=[_answer("192.168.1.10")]))
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    with pytest.raises(RemoteWorkerPolicyError, match="differs"):
        _connect_approved(destination, ("worker.local", 9090))
    sock.close.assert_called_once()


def test_trusted_lan_optional_hostname_pins_are_enforced():
    destination = WorkerDestinationPolicy([], {"worker.local": ["192.168.1.10"]}, mode="trusted_lan").authorize(
        "http://worker.local:9090"
    )
    destination.check_peer("192.168.1.10", 9090)
    with pytest.raises(RemoteWorkerPolicyError):
        destination.check_peer("192.168.1.11", 9090)
