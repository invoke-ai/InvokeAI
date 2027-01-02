"""Resource and account isolation regression tests for worker status probes."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from invokeai.app.api.routers import remote_workers as api
from invokeai.app.invocations.remote_worker import credential_vault
from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy


def key(user="alice", host="192.168.1.10"):
    url = f"http://{host}:9090"
    return user, url, WorkerDestinationPolicy([url], {}).authorize(url)


def online():
    return api.RemoteWorkerAvailability(status="online")


def assert_busy(budget, probe_key):
    check = Mock(side_effect=AssertionError("Overloaded probe started"))
    with pytest.raises(HTTPException) as error:
        budget.probe(probe_key, check)
    assert error.value.status_code == 429
    assert error.value.headers == {"Retry-After": "2"}
    check.assert_not_called()


def test_probe_budget_is_global_and_per_account(monkeypatch):
    monkeypatch.setattr(api, "_STATUS_PROBE_LIMIT", 2)
    monkeypatch.setattr(api, "_STATUS_PROBE_ACCOUNT_LIMIT", 1)
    budget = api._StatusProbeBudget()
    release = threading.Event()
    alice_started = threading.Event()
    bob_started = threading.Event()

    def block(started):
        started.set()
        assert release.wait(5)
        return online()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(budget.probe, key(), lambda: block(alice_started))
        try:
            assert alice_started.wait(5)
            assert_busy(budget, key())
            assert_busy(budget, key(host="192.168.1.11"))
            second = pool.submit(budget.probe, key(user="bob"), lambda: block(bob_started))
            assert bob_started.wait(5)
            assert_busy(budget, key(user="charlie"))
        finally:
            release.set()
        assert first.result(timeout=5).status == "online"
        assert second.result(timeout=5).status == "online"
    assert not budget.active
    assert budget.probe(key(user="charlie"), online).status == "online"


def test_probe_cache_is_account_scoped_and_expires(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: now[0]))
    budget = api._StatusProbeBudget()
    check = Mock(return_value=online())
    budget.probe(key(), check)
    budget.probe(key(), check)
    assert check.call_count == 1
    budget.probe(key(user="bob"), check)
    assert check.call_count == 2
    now[0] += api._STATUS_CACHE_TTL
    budget.probe(key(), check)
    assert check.call_count == 3


def test_probe_cache_is_bounded_and_failure_releases_capacity(monkeypatch):
    monkeypatch.setattr(api, "_STATUS_CACHE_LIMIT", 2)
    budget = api._StatusProbeBudget()
    for user in ("alice", "bob", "charlie"):
        budget.probe(key(user=user), online)
    assert len(budget.cache) == 2
    assert key() not in budget.cache
    with pytest.raises(RuntimeError, match="failed"):
        budget.probe(key(), Mock(side_effect=RuntimeError("failed")))
    assert not budget.active
    assert budget.probe(key(), online).status == "online"


def test_credential_invalidation_cannot_cache_old_inflight_result():
    budget = api._StatusProbeBudget()
    budget.probe(key(user="bob"), online)

    def check():
        budget.invalidate("alice")
        assert_busy(budget, key())
        return online()

    budget.probe(key(), check)
    assert key() not in budget.cache
    assert key(user="bob") in budget.cache
    replacement = Mock(return_value=api.RemoteWorkerAvailability(status="login_required"))
    assert budget.probe(key(), replacement).status == "login_required"
    replacement.assert_called_once()


@pytest.fixture
def status_api(monkeypatch):
    config = DefaultInvokeAIAppConfig(
        multiuser=False, remote_workers_enabled=True, remote_worker_allowed_urls=[key()[1]]
    )
    budget = api._StatusProbeBudget()
    monkeypatch.setattr(api, "get_config", lambda: config)
    monkeypatch.setattr(api, "_status_probes", budget)
    check = Mock(return_value=online())
    monkeypatch.setattr(api, "_probe_remote_worker", check)
    return config, budget, check


def test_status_reauthorizes_before_cache_hit(status_api):
    config, _, check = status_api
    owner = SimpleNamespace(user_id="alice")
    assert api.get_remote_worker_status(owner, key()[1]).status == "online"
    assert api.get_remote_worker_status(owner, key()[1]).status == "online"
    check.assert_called_once_with(owner, key()[1])
    config.remote_worker_allowed_urls = []
    with pytest.raises(HTTPException) as error:
        api.get_remote_worker_status(owner, key()[1])
    assert error.value.status_code == 422
    check.assert_called_once()


@pytest.mark.parametrize("operation", ["save", "delete"])
def test_credential_mutations_invalidate_only_owner(status_api, monkeypatch, operation):
    _, budget, _ = status_api
    owner = SimpleNamespace(user_id="alice")
    budget.probe(key(), online)
    budget.probe(key(user="bob"), online)
    monkeypatch.setattr(credential_vault, "save_credentials", Mock())
    monkeypatch.setattr(credential_vault, "delete_credentials", Mock())
    monkeypatch.setattr(credential_vault, "get_saved_credentials", Mock(return_value=None))
    if operation == "save":
        api.put_remote_worker_credentials(
            owner,
            api.RemoteWorkerCredentialRequest(
                url=key()[1],
                email="alice@example.test",
                password="test-password",
            ),
        )
    else:
        api.remove_remote_worker_credentials(owner, key()[1])
    assert key() not in budget.cache
    assert key(user="bob") in budget.cache
