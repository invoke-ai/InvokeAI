import socket

import pytest
from pydantic import ValidationError

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, WorkerDestinationPolicy


def test_empty_allowlist_denies_worker():
    with pytest.raises(RemoteWorkerPolicyError):
        WorkerDestinationPolicy([], {}).authorize("http://192.168.1.100:9090")


def test_exact_worker_url_and_peer():
    policy = WorkerDestinationPolicy(["http://192.168.1.100:9090/Invoke/"], {})
    worker = policy.authorize("http://192.168.1.100:9090/Invoke")
    assert worker.base_url == "http://192.168.1.100:9090/Invoke"
    worker.check_peer("192.168.1.100", 9090)
    worker.check_peer("::ffff:192.168.1.100", 9090)
    for address, port in [("192.168.1.101", 9090), ("192.168.1.100", 9091)]:
        with pytest.raises(RemoteWorkerPolicyError):
            worker.check_peer(address, port)


@pytest.mark.parametrize(
    "url",
    [
        "https://192.168.1.100:9090/Invoke",
        "http://192.168.1.101:9090/Invoke",
        "http://192.168.1.100:9091/Invoke",
        "http://192.168.1.100:9090/invoke",
        "http://192.168.1.100:9090/Invoke/other",
        "http://192.168.1.100:9090/",
    ],
)
def test_allowlist_does_not_authorize_other_origins_or_base_paths(url):
    policy = WorkerDestinationPolicy(["http://192.168.1.100:9090/Invoke"], {})
    with pytest.raises(RemoteWorkerPolicyError):
        policy.authorize(url)


def test_hostname_pins_and_default_port_without_dns(monkeypatch):
    def unexpected_resolution(*args, **kwargs):
        pytest.fail("Destination policy must not resolve DNS")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_resolution)
    policy = WorkerDestinationPolicy(
        ["https://Worker.Example/Invoke"], {"WORKER.EXAMPLE": ["192.168.1.101", "192.168.1.102"]}
    )
    worker = policy.authorize("https://worker.example:443/Invoke/")
    assert worker.base_url == "https://worker.example/Invoke"
    worker.check_peer("192.168.1.101", 443)
    worker.check_peer("192.168.1.102", 443)
    with pytest.raises(RemoteWorkerPolicyError):
        worker.check_peer("192.168.1.103", 443)


def test_hostname_without_pins_is_rejected():
    with pytest.raises(RemoteWorkerPolicyError):
        WorkerDestinationPolicy(["http://worker.example:9090"], {})


def test_ipv6_literal():
    worker = WorkerDestinationPolicy(["http://[fd00::1]:9090"], {}).authorize("http://[fd00:0::1]:9090/")
    assert worker.base_url == "http://[fd00::1]:9090"
    worker.check_peer("fd00::1", 9090)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://192.168.1.100",
        "http://user@192.168.1.100",
        "http://192.168.1.100?",
        "http://192.168.1.100#",
        "http://192.168.1.100:0",
        "http://192.168.1.100:65536",
        "http://192.168.1.100:",
        "http://192.168.1.100/a/../b",
        "http://192.168.1.100/a/%2e%2e/b",
        "http://192.168.1.100/a//b",
        "http://192.168.1.100/a\\b",
        "http://192.168.1.100/a\nb",
        "http://169.254.169.254",
        "http://0.0.0.0",
        "http://224.0.0.1",
        "http://[::1]extra",
        "http://2130706433",
    ],
)
def test_invalid_worker_configuration_is_rejected(url):
    with pytest.raises(RemoteWorkerPolicyError):
        WorkerDestinationPolicy([url], {})


@pytest.mark.parametrize("addresses", [[], ["worker.example"], ["169.254.169.254"], ["fe80::1%eth0"]])
def test_invalid_hostname_pins_are_rejected(addresses):
    with pytest.raises(RemoteWorkerPolicyError):
        WorkerDestinationPolicy(["https://worker.example"], {"worker.example": addresses})


def test_config_accepts_approved_worker():
    config = InvokeAIAppConfig(
        remote_worker_allowed_urls=["https://worker.example"],
        remote_worker_hostname_addresses={"worker.example": ["192.168.1.100"]},
        remote_worker_max_concurrent_lanes=4,
    )
    policy = WorkerDestinationPolicy(config.remote_worker_allowed_urls, config.remote_worker_hostname_addresses)
    policy.authorize("https://worker.example").check_peer("192.168.1.100", 443)


@pytest.mark.parametrize(
    "overrides",
    [
        {"remote_worker_allowed_urls": ["http://worker.example"]},
        {"remote_worker_allowed_urls": ["http://192.168.1.100:0"]},
        {"remote_worker_max_concurrent_lanes": 0},
    ],
)
def test_config_rejects_invalid_worker_policy(overrides):
    with pytest.raises(ValidationError):
        InvokeAIAppConfig(remote_workers_enabled=True, **overrides)
