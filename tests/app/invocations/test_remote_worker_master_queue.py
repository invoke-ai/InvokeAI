"""Master switch enforcement outside the HTTP router."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool
from invokeai.app.services.config import config_default

URL = "http://192.168.1.100:9090"


@pytest.fixture
def config(monkeypatch):
    config = config_default.DefaultInvokeAIAppConfig(
        remote_workers_enabled=False,
        remote_worker_security_mode="trusted_lan",
        remote_worker_allowed_urls=[URL],
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    return config


def graph(mode, url=URL):
    return SimpleNamespace(
        nodes={"helper": SimpleNamespace(type=pool._AUTOMATIC_NODE_TYPE, dispatch_mode=mode, remote_url=url)}, edges=[]
    )


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
@pytest.mark.parametrize("url", [URL, ""])
def test_disabled_rejects_helper_even_with_no_destination(config, mode, url):
    with pytest.raises(pool.RemoteWorkerConfigurationError, match="disabled by the administrator"):
        pool.validate_remote_worker_graph(graph(mode, url))


def test_disabled_allows_ordinary_graph(config):
    pool.validate_remote_worker_graph(SimpleNamespace(nodes={}, edges=[]))


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_explicit_enable_allows_approved_graph(config, mode):
    config.remote_workers_enabled = True
    pool.validate_remote_worker_graph(graph(mode))


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_disabled_persisted_job_retains_mode_without_workers(config, mode):
    item = SimpleNamespace(session=SimpleNamespace(graph=graph(mode)))
    settings = pool._settings_for_queue_item(item)
    assert settings.mode == mode
    assert settings.workers == ()


@pytest.mark.parametrize("url", [URL, ""])
@pytest.mark.parametrize("status", ["pending", "waiting"])
def test_disabled_unstarted_remote_only_recovery(config, monkeypatch, url, status):
    item = SimpleNamespace(
        item_id=7, root_item_id=None, status=status, session=SimpleNamespace(graph=graph("Remote Only", url))
    )
    queue = SimpleNamespace(get_queue_item=Mock(return_value=item), transition_queue_item_if_status=Mock())
    create_pool = Mock(side_effect=AssertionError("Disabled feature must not create a pool"))
    monkeypatch.setattr(pool, "_RemoteWorkerPool", create_pool)
    assert not pool.ensure_remote_worker_pool(SimpleNamespace(session_queue=queue), 7)
    queue.transition_queue_item_if_status.assert_called_once_with(
        7,
        "failed",
        (status,),
        error_type="RemoteWorkerConfigurationError",
        error_message="Remote Workers are disabled by the administrator.",
        error_traceback="",
        require_unstarted=True,
        expected_status_sequence=0,
    )
    create_pool.assert_not_called()


def test_revoked_requeued_remote_root_uses_observed_sequence(config, monkeypatch):
    config.remote_workers_enabled = True
    config.remote_worker_security_mode = "restricted"
    config.remote_worker_allowed_urls = ["http://192.168.1.101:9090"]
    item = SimpleNamespace(
        item_id=7,
        root_item_id=None,
        status="waiting",
        status_sequence=3,
        started_at="2026-12-23T00:00:00",
        device="remote:Remote 1",
        session=SimpleNamespace(graph=graph("Remote Only")),
    )
    queue = SimpleNamespace(get_queue_item=Mock(return_value=item), transition_queue_item_if_status=Mock())
    create_pool = Mock(side_effect=AssertionError("Revoked destination must not create a pool"))
    monkeypatch.setattr(pool, "_RemoteWorkerPool", create_pool)
    assert not pool.ensure_remote_worker_pool(SimpleNamespace(session_queue=queue), 7)
    queue.transition_queue_item_if_status.assert_called_once_with(
        7,
        "failed",
        ("waiting",),
        error_type="RemoteWorkerConfigurationError",
        error_message="All configured Remote Worker destinations are no longer authorized by the administrator.",
        error_traceback="",
        require_unstarted=False,
        expected_status_sequence=3,
    )
    create_pool.assert_not_called()


def test_disabled_distributed_recovery_creates_no_pool(config, monkeypatch):
    item = SimpleNamespace(item_id=7, status="pending", session=SimpleNamespace(graph=graph("Distributed")))
    queue = SimpleNamespace(get_queue_item=Mock(return_value=item), transition_queue_item_if_status=Mock())
    create_pool = Mock(side_effect=AssertionError("Disabled feature must not create a pool"))
    monkeypatch.setattr(pool, "_RemoteWorkerPool", create_pool)
    assert not pool.ensure_remote_worker_pool(SimpleNamespace(session_queue=queue), 7)
    queue.transition_queue_item_if_status.assert_not_called()
    create_pool.assert_not_called()
