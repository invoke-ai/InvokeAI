import pytest
from pydantic import ValidationError

from invokeai.app.services.config.config_default import (
    CONFIG_SCHEMA_VERSION,
    DefaultInvokeAIAppConfig,
    load_config_from_root,
)
from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, WorkerDestinationPolicy


def test_config_merge_rejects_incompatible_hostname_pins_before_mutation():
    config = DefaultInvokeAIAppConfig(
        remote_workers_enabled=True,
        remote_worker_allowed_urls=["https://worker.example/Invoke"],
        remote_worker_hostname_addresses={"worker.example": ["192.168.1.100"]},
    )
    incoming = DefaultInvokeAIAppConfig(
        remote_worker_hostname_addresses={"other.example": ["192.168.1.101"]},
        remote_worker_max_concurrent_lanes=2,
    )
    original = config.model_dump()
    with pytest.raises(RemoteWorkerPolicyError, match="explicit address pins"):
        config.update_config(incoming)
    assert config.model_dump() == original


def test_yaml_worker_policy_loads_with_valid_environment_override(monkeypatch, tmp_path):
    monkeypatch.delenv("INVOKEAI_REMOTE_WORKER_ALLOWED_URLS", raising=False)
    monkeypatch.setenv(
        "INVOKEAI_REMOTE_WORKER_HOSTNAME_ADDRESSES",
        '{"worker.example": ["192.168.1.101"]}',
    )
    (tmp_path / "invokeai.yaml").write_text(
        f"schema_version: {CONFIG_SCHEMA_VERSION}\n"
        "remote_workers_enabled: true\n"
        "remote_worker_allowed_urls:\n"
        "  - https://worker.example/Invoke\n"
        "remote_worker_hostname_addresses:\n"
        "  worker.example: [192.168.1.100]\n",
        encoding="utf-8",
    )
    config = load_config_from_root(tmp_path)
    destination = WorkerDestinationPolicy(
        config.remote_worker_allowed_urls, config.remote_worker_hostname_addresses
    ).authorize("https://worker.example/Invoke")
    destination.check_peer("192.168.1.101", 443)
    with pytest.raises(RemoteWorkerPolicyError, match="not authorized"):
        destination.check_peer("192.168.1.100", 443)


def test_yaml_worker_policy_rejects_incompatible_environment_override(monkeypatch, tmp_path):
    monkeypatch.delenv("INVOKEAI_REMOTE_WORKER_ALLOWED_URLS", raising=False)
    monkeypatch.setenv(
        "INVOKEAI_REMOTE_WORKER_HOSTNAME_ADDRESSES",
        '{"other.example": ["192.168.1.101"]}',
    )
    (tmp_path / "invokeai.yaml").write_text(
        f"schema_version: {CONFIG_SCHEMA_VERSION}\n"
        "remote_workers_enabled: true\n"
        "remote_worker_allowed_urls:\n"
        "  - https://worker.example/Invoke\n"
        "remote_worker_hostname_addresses:\n"
        "  worker.example: [192.168.1.100]\n",
        encoding="utf-8",
    )
    with pytest.raises(RemoteWorkerPolicyError, match="explicit address pins"):
        load_config_from_root(tmp_path)


@pytest.mark.parametrize("multiuser", [False, True])
def test_remote_worker_security_mode_independent_of_login(multiuser):
    config = DefaultInvokeAIAppConfig(multiuser=multiuser)
    assert config.remote_worker_security_mode == "restricted"
    incoming = DefaultInvokeAIAppConfig(remote_worker_security_mode="trusted_lan")
    config.update_config(incoming)
    assert config.remote_worker_security_mode == "trusted_lan"
    assert config.multiuser == multiuser


def test_trusted_lan_mode_loaded_from_yaml(monkeypatch, tmp_path):
    monkeypatch.delenv("INVOKEAI_REMOTE_WORKER_SECURITY_MODE", raising=False)
    (tmp_path / "invokeai.yaml").write_text(
        f"schema_version: {CONFIG_SCHEMA_VERSION}\nremote_worker_security_mode: trusted_lan\n",
        encoding="utf-8",
    )
    assert load_config_from_root(tmp_path).remote_worker_security_mode == "trusted_lan"


def test_transfer_source_hosts_validate_effective_config_before_mutation():
    config = DefaultInvokeAIAppConfig(
        remote_workers_enabled=True,
        remote_worker_allowed_transfer_hosts=["primary.example"],
        remote_worker_hostname_addresses={"primary.example": ["192.168.1.10"]},
    )
    incoming = DefaultInvokeAIAppConfig(remote_worker_hostname_addresses={})
    with pytest.raises(RemoteWorkerPolicyError):
        config.update_config(incoming)
    assert config.remote_worker_hostname_addresses == {"primary.example": ["192.168.1.10"]}


def test_transfer_source_hosts_load_from_yaml(tmp_path):
    (tmp_path / "invokeai.yaml").write_text(
        f"schema_version: {CONFIG_SCHEMA_VERSION}\nremote_worker_allowed_transfer_hosts: [192.168.1.10]\n",
        encoding="utf-8",
    )
    assert load_config_from_root(tmp_path).remote_worker_allowed_transfer_hosts == ["192.168.1.10"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"remote_worker_allowed_urls": ["https://worker.example"]},
        {"remote_worker_allowed_transfer_hosts": ["primary.example"]},
        {"remote_worker_model_transfer_host": "http://primary.example"},
    ],
)
def test_disabled_policy_does_not_block_native_updates_or_allow_invalid_activation(overrides):
    config = DefaultInvokeAIAppConfig(remote_workers_enabled=False, **overrides)
    config.update_config({"max_queue_history": 23})
    assert config.max_queue_history == 23
    original = config.model_dump()
    original_fields = config.model_fields_set.copy()
    with pytest.raises(RemoteWorkerPolicyError):
        config.update_config({"remote_workers_enabled": True, "max_queue_history": 24})
    assert config.model_dump() == original
    assert config.model_fields_set == original_fields
    with pytest.raises(ValidationError):
        DefaultInvokeAIAppConfig(remote_workers_enabled=True, **overrides)


def test_policy_is_validated_and_normalized_when_enabling_with_effective_updates():
    config = DefaultInvokeAIAppConfig(
        remote_worker_allowed_urls=["https://worker.example"],
        remote_worker_model_transfer_host="PRIMARY.example",
    )
    assert config.remote_worker_model_transfer_host == "PRIMARY.example"
    config.update_config(
        {
            "remote_workers_enabled": True,
            "remote_worker_hostname_addresses": {"worker.example": ["192.168.1.100"]},
        }
    )
    assert config.remote_workers_enabled
    assert config.remote_worker_model_transfer_host == "primary.example"
    WorkerDestinationPolicy(config.remote_worker_allowed_urls, config.remote_worker_hostname_addresses).authorize(
        "https://worker.example"
    ).check_peer("192.168.1.100", 443)


def test_disabled_environment_override_preserves_dormant_file_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("INVOKEAI_REMOTE_WORKERS_ENABLED", "false")
    path = tmp_path / "invokeai.yaml"
    original = (
        f"schema_version: {CONFIG_SCHEMA_VERSION}\n"
        "remote_workers_enabled: true\n"
        "remote_worker_allowed_urls: [https://worker.example]\n"
        "remote_worker_model_transfer_host: http://primary.example\n"
    )
    path.write_text(original, encoding="utf-8")
    config = load_config_from_root(tmp_path)
    assert not config.remote_workers_enabled
    assert config.remote_worker_allowed_urls == ["https://worker.example"]
    assert config.remote_worker_model_transfer_host == "http://primary.example"
    assert path.read_text(encoding="utf-8") == original
    monkeypatch.delenv("INVOKEAI_REMOTE_WORKERS_ENABLED")
    with pytest.raises(RuntimeError, match="explicit address pins"):
        load_config_from_root(tmp_path)
