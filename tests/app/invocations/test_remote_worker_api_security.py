from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from invokeai.app.api.routers import remote_workers as api
from invokeai.app.invocations.remote_worker import credential_vault, remote_client
from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig


@pytest.fixture
def worker_config(monkeypatch, tmp_path):
    config = DefaultInvokeAIAppConfig(multiuser=False, remote_worker_allowed_urls=["http://192.168.1.100:9090/Invoke"])
    monkeypatch.setattr(api, "get_config", lambda: config)
    monkeypatch.setattr(credential_vault, "_vault_path", lambda: tmp_path / "credentials.enc")
    return config


@pytest.mark.parametrize("separator", [",", ";", "\n", "\r\n"])
def test_settings_reject_unapproved_destination_without_overwriting_saved_settings(worker_config, separator):
    owner = SimpleNamespace(user_id="alice")
    approved = "http://192.168.1.100:9090/Invoke"
    original = api.RemoteWorkersSettings(enabled=True, workerUrls=approved)
    assert api.put_remote_worker_settings(owner, original) == original

    invalid = api.RemoteWorkersSettings(enabled=True, workerUrls=approved + separator + "http://192.168.1.101:9090")
    with pytest.raises(HTTPException, match="not authorized") as error:
        api.put_remote_worker_settings(owner, invalid)
    assert error.value.status_code == 422
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == original.model_dump()
    )


def test_settings_can_remove_previously_approved_worker(worker_config):
    owner = SimpleNamespace(user_id="alice")
    original = api.RemoteWorkersSettings(enabled=True, workerUrls="http://192.168.1.100:9090/Invoke")
    api.put_remote_worker_settings(owner, original)
    worker_config.remote_worker_allowed_urls = []

    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == original.model_dump()
    )
    cleared = api.RemoteWorkersSettings()
    assert api.put_remote_worker_settings(owner, cleared) == cleared
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == cleared.model_dump()
    )


def test_status_rejects_unapproved_worker_before_creating_client(monkeypatch, worker_config):
    def unexpected_client(*args, **kwargs):
        pytest.fail("Unapproved worker must not create a network client")

    monkeypatch.setattr(remote_client, "RemoteInvokeClient", unexpected_client)
    with pytest.raises(HTTPException, match="not authorized") as error:
        api.get_remote_worker_status(SimpleNamespace(user_id="alice"), "http://192.168.1.101:9090")
    assert error.value.status_code == 422
    assert error.value.detail["code"] == "remote_worker_not_authorized"


def test_status_probes_approved_worker_as_current_user(monkeypatch, worker_config):
    def client(config, request_timeout_seconds):
        assert config.user_id == "alice"
        assert config.base_url == "http://192.168.1.100:9090/Invoke"
        assert request_timeout_seconds == 2.5
        return SimpleNamespace(get_current_item=lambda: None)

    monkeypatch.setattr(remote_client, "RemoteInvokeClient", client)
    status = api.get_remote_worker_status(SimpleNamespace(user_id="alice"), "http://192.168.1.100:9090/Invoke")
    assert status.status == "online"


def test_credentials_reject_unapproved_destination_without_writing_vault(monkeypatch, worker_config):
    def unexpected_save(*args, **kwargs):
        pytest.fail("Unapproved worker must not save credentials")

    monkeypatch.setattr(credential_vault, "save_credentials", unexpected_save)
    body = api.RemoteWorkerCredentialRequest(
        url="http://192.168.1.101:9090", email="alice@example.com", password="test-password"
    )
    with pytest.raises(HTTPException, match="not authorized") as error:
        api.put_remote_worker_credentials(SimpleNamespace(user_id="alice"), body)
    assert error.value.status_code == 422


def test_revoked_worker_credentials_remain_readable_and_deletable_by_owner(worker_config):
    alice = SimpleNamespace(user_id="alice")
    bob = SimpleNamespace(user_id="bob")
    url = "http://192.168.1.100:9090/Invoke"
    body = api.RemoteWorkerCredentialRequest(url=url, email="alice@example.com", password="test-password")
    assert api.put_remote_worker_credentials(alice, body).model_dump() == {
        "saved": True,
        "email": "alice@example.com",
    }
    assert not api.get_remote_worker_credentials_status(bob, url).saved
    worker_config.remote_worker_allowed_urls = []

    with pytest.raises(HTTPException, match="not authorized"):
        api.put_remote_worker_credentials(alice, body)
    assert api.get_remote_worker_credentials_status(alice, url).saved
    api.remove_remote_worker_credentials(bob, url)
    assert api.get_remote_worker_credentials_status(alice, url).saved
    assert not api.remove_remote_worker_credentials(alice, url).saved
    assert not api.get_remote_worker_credentials_status(alice, url).saved


def test_trusted_lan_settings_accept_private_worker_without_allowlist(worker_config):
    worker_config.remote_worker_allowed_urls = []
    worker_config.remote_worker_security_mode = "trusted_lan"
    owner = SimpleNamespace(user_id="alice")
    settings = api.RemoteWorkersSettings(enabled=True, workerUrls="http://192.168.1.101:9090")
    assert api.put_remote_worker_settings(owner, settings) == settings
    public = api.RemoteWorkersSettings(enabled=True, workerUrls="http://8.8.8.8:9090")
    with pytest.raises(HTTPException):
        api.put_remote_worker_settings(owner, public)
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == settings.model_dump()
    )


@pytest.mark.parametrize("mode", ["restricted", "trusted_lan"])
def test_settings_reject_unapproved_transfer_host(worker_config, mode):
    worker_config.remote_worker_security_mode = mode
    worker_config.remote_workers_enabled = True
    worker_config.remote_worker_auto_transfer_enabled = True
    owner = SimpleNamespace(user_id="alice")
    original = api.RemoteWorkersSettings(enabled=True, workerUrls="http://192.168.1.100:9090/Invoke")
    api.put_remote_worker_settings(owner, original)
    override = original.model_copy(update={"model_transfer_host": "192.168.1.200"})
    with pytest.raises(HTTPException) as error:
        api.put_remote_worker_settings(owner, override)
    assert error.value.status_code == 422
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == original.model_dump()
    )
    worker_config.remote_worker_model_transfer_host = "192.168.1.200"
    assert api.put_remote_worker_settings(owner, override) == override


@pytest.mark.parametrize("enabled", [False, True])
def test_settings_discard_obsolete_host_when_transfers_disabled(worker_config, enabled):
    owner = SimpleNamespace(user_id="alice")
    worker_config.remote_workers_enabled = True
    worker_config.remote_worker_auto_transfer_enabled = True
    worker_config.remote_worker_model_transfer_host = "192.168.1.200"
    original = api.RemoteWorkersSettings(
        enabled=True,
        workerUrls="http://192.168.1.100:9090/Invoke",
        modelTransferHost="192.168.1.200",
    )
    assert api.put_remote_worker_settings(owner, original) == original

    worker_config.remote_worker_auto_transfer_enabled = False
    worker_config.remote_worker_model_transfer_host = ""
    read = api.get_remote_worker_settings(owner)
    assert read.model_transfer_host == ""
    assert read.auto_transfer_missing_models is True
    assert credential_vault.get_saved_settings(owner.user_id)["modelTransferHost"] == original.model_transfer_host

    # A client that has not refreshed its settings still sends the old override.
    stale = original.model_copy(update={"enabled": enabled})
    expected = stale.model_copy(update={"model_transfer_host": ""})
    assert api.put_remote_worker_settings(owner, stale) == expected
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == expected.model_dump()
    )
    worker_config.remote_worker_auto_transfer_enabled = True
    assert api.get_remote_worker_settings(owner).model_transfer_host == ""

    # Disabling transfer validation does not disable the worker destination policy.
    worker_config.remote_worker_auto_transfer_enabled = False
    denied = stale.model_copy(update={"worker_urls": "http://192.168.1.101:9090"})
    with pytest.raises(HTTPException) as error:
        api.put_remote_worker_settings(owner, denied)
    assert error.value.status_code == 422
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == expected.model_dump()
    )


def test_settings_can_disable_and_repair_both_revoked_destinations(worker_config):
    owner = SimpleNamespace(user_id="alice")
    old_url = "http://192.168.1.100:9090/Invoke"
    new_url = "http://192.168.1.101:9090/Invoke"
    old_host = "192.168.1.200"
    new_host = "192.168.1.201"
    worker_config.remote_workers_enabled = True
    worker_config.remote_worker_auto_transfer_enabled = True
    worker_config.remote_worker_model_transfer_host = old_host
    original = api.RemoteWorkersSettings(enabled=True, workerUrls=old_url, modelTransferHost=old_host)
    assert api.put_remote_worker_settings(owner, original) == original

    worker_config.remote_worker_allowed_urls = [new_url]
    worker_config.remote_worker_model_transfer_host = new_host
    # Neither partially repaired configuration is authorized for execution.
    for patch in ({"worker_urls": new_url}, {"model_transfer_host": new_host}):
        with pytest.raises(HTTPException) as error:
            api.put_remote_worker_settings(owner, original.model_copy(update=patch))
        assert error.value.status_code == 422

    disabled = original.model_copy(update={"enabled": False})
    assert api.put_remote_worker_settings(owner, disabled) == disabled
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == disabled.model_dump()
    )
    # Retaining an inactive historical preference must not authorize a new one,
    # nor let another account adopt those revoked addresses.
    for account, body in (
        (owner, original),
        (owner, disabled.model_copy(update={"worker_urls": "http://192.168.1.102:9090"})),
        (owner, disabled.model_copy(update={"model_transfer_host": "192.168.1.202"})),
        (SimpleNamespace(user_id="bob"), disabled),
    ):
        with pytest.raises(HTTPException) as error:
            api.put_remote_worker_settings(account, body)
        assert error.value.status_code == 422
    assert not credential_vault.get_saved_settings("bob")

    repaired = original.model_copy(update={"worker_urls": new_url, "model_transfer_host": new_host})
    assert api.put_remote_worker_settings(owner, repaired) == repaired
    assert (
        api.get_remote_worker_settings(owner).model_dump(exclude={"admin_auto_transfer_enabled"})
        == repaired.model_dump()
    )
