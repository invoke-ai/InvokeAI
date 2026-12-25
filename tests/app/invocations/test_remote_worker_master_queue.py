"""Master switch enforcement outside the HTTP router."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool
from invokeai.app.services.config import config_default
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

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


@pytest.mark.parametrize("saved_workflow", [False, True])
@pytest.mark.parametrize("winner", ["parked", "claimed", "resumed", "canceled", "deleted"])
def test_invalid_remote_root_recovery_revalidates_after_missed_transition(config, monkeypatch, saved_workflow, winner):
    config.remote_workers_enabled = True
    config.remote_worker_security_mode = "restricted"
    config.remote_worker_allowed_urls = ["http://192.168.1.101:9090"]
    remote_graph = graph("Remote Only")
    if saved_workflow:
        remote_graph.nodes["call"] = SimpleNamespace(type="call_saved_workflow")
    item = SimpleNamespace(
        item_id=7,
        root_item_id=None,
        status="pending",
        status_sequence=0,
        started_at=None,
        device=None,
        session=SimpleNamespace(graph=remote_graph),
    )
    deleted = False

    def read_item(_item_id):
        if deleted:
            raise SessionQueueItemNotFoundError("Queue item deleted")
        return copy(item)

    def transition(item_id, status, expected, **kwargs):
        nonlocal deleted
        assert item_id == item.item_id
        assert status == "failed"
        if item.status_sequence == 0:
            # A native transition wins between the scheduler's read and CAS.
            item.status_sequence += 1
            if winner == "parked":
                item.status = "waiting"
            elif winner == "claimed":
                item.status = "in_progress"
                item.device = "remote:Other worker"
            elif winner == "resumed":
                item.started_at = "2026-12-25T00:00:00"
                item.device = "cuda:0"
            elif winner == "canceled":
                item.status = "canceled"
            else:
                deleted = True
        if item.status not in expected or item.status_sequence != kwargs["expected_status_sequence"] or deleted:
            return None
        item.status = status
        item.status_sequence += 1
        return copy(item)

    queue = SimpleNamespace(
        get_queue_item=Mock(side_effect=read_item),
        transition_queue_item_if_status=Mock(side_effect=transition),
    )
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    create_pool = Mock(side_effect=AssertionError("Invalid or resumed root must not create a pool"))
    monkeypatch.setattr(pool, "_RemoteWorkerPool", create_pool)
    monkeypatch.setattr(pool, "_POOLS", {})
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0)
    # Run the real scheduler deterministically rather than racing a test thread.
    # A second retry would be unexpected in these single-race cases. Fail
    # instead of allowing an accidental infinite scheduler loop in the test.
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", Mock(side_effect=[True]))

    assert not pool.ensure_remote_worker_pool(services, item.item_id)
    scheduler = pool._SCHEDULERS[id(queue)]
    assert list(scheduler.pending) == [item.item_id]
    pool._run_pool_scheduler(services, scheduler)

    assert queue.get_queue_item.call_count == 2
    assert not pool._SCHEDULERS
    create_pool.assert_not_called()
    if winner == "parked":
        assert item.status == "failed"
        assert queue.transition_queue_item_if_status.call_count == 2
        retry = queue.transition_queue_item_if_status.call_args
        assert retry.args == (item.item_id, "failed", ("waiting",))
        assert retry.kwargs["expected_status_sequence"] == 1
        assert retry.kwargs["error_message"] == (
            pool._SAVED_WORKFLOW_REMOTE_ONLY_ERROR
            if saved_workflow
            else "All configured Remote Worker destinations are no longer authorized by the administrator."
        )
    else:
        queue.transition_queue_item_if_status.assert_called_once()
        expected_status = {
            "claimed": "in_progress",
            "resumed": "pending",
            "canceled": "canceled",
            "deleted": "pending",
        }
        assert item.status == expected_status[winner]
