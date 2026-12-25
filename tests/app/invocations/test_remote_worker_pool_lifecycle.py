"""Reclaim retired lane records without disturbing live or replacement lanes."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool


@pytest.fixture
def instance(monkeypatch):
    monkeypatch.setattr(pool, "_SLOT_LOCKS", {})
    return pool._RemoteWorkerPool(SimpleNamespace(logger=Mock()), "default", "alice")


def test_prune_dead_lanes_and_unreferenced_capacity(instance, monkeypatch):
    monkeypatch.setattr(pool.time, "monotonic", lambda: 100.0)
    live = Mock()
    live.is_alive.return_value = True
    dead = Mock()
    dead.is_alive.return_value = False
    instance._lanes = {("live", 0): live, ("dead", 0): dead, ("live", 1): dead}
    instance._capacity_cache = {"live": (2, 99.0), "dead": (1, 99.0), "orphan": (1, 99.0)}
    instance.ensure_workers(())
    assert instance._lanes == {("live", 0): live}
    assert instance._capacity_cache == {"live": (2, 99.0)}


def test_expired_capacity_removed_without_retiring_live_lane(instance, monkeypatch):
    monkeypatch.setattr(pool.time, "monotonic", lambda: 100.0)
    live = Mock()
    live.is_alive.return_value = True
    instance._lanes = {("live", 0): live}
    instance._capacity_cache = {"live": (2, 100.0 - pool._CAPACITY_CACHE_SECONDS)}
    instance.ensure_workers(())
    assert instance._lanes == {("live", 0): live}
    assert not instance._capacity_cache


def test_last_idle_lane_releases_capacity_record(instance, monkeypatch):
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    key = pool._worker_key(worker.url)
    current = threading.current_thread()
    sibling = Mock()
    instance._lanes = {(key, 0): current, (key, 1): sibling}
    instance._capacity_cache = {key: (2, 100.0)}
    monkeypatch.setattr(pool, "_has_eligible_item", lambda *_, **__: False)
    assert instance._retire_idle_lane(worker)
    assert instance._capacity_cache == {key: (2, 100.0)}
    instance._lanes[(key, 1)] = current
    assert instance._retire_idle_lane(worker)
    assert not instance._lanes
    assert not instance._capacity_cache


def test_registered_lane_cleanup_on_exception(instance, monkeypatch):
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    key = (pool._worker_key(worker.url), 0)
    instance._lanes[key] = threading.current_thread()
    instance._capacity_cache[key[0]] = (1, 100.0)
    monkeypatch.setattr(instance, "_run_lane", Mock(side_effect=RuntimeError("lane failed")))
    with pytest.raises(RuntimeError, match="lane failed"):
        instance._run_registered_lane(worker, key)
    assert not instance._lanes
    assert not instance._capacity_cache


def test_stale_lane_cleanup_cannot_remove_replacement(instance, monkeypatch):
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    key = (pool._worker_key(worker.url), 0)
    replacement = Mock()
    instance._lanes[key] = replacement
    instance._capacity_cache[key[0]] = (1, 100.0)
    monkeypatch.setattr(instance, "_run_lane", Mock())
    instance._run_registered_lane(worker, key)
    assert instance._lanes == {key: replacement}
    assert instance._capacity_cache == {key[0]: (1, 100.0)}


def test_failed_thread_start_releases_lane_record(instance, monkeypatch):
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    monkeypatch.setattr(pool, "_configured_remote_capacity", lambda *_: 1)
    thread = Mock()
    thread.start.side_effect = RuntimeError("thread start failed")
    monkeypatch.setattr(pool.threading, "Thread", Mock(return_value=thread))
    defer = Mock()
    monkeypatch.setattr(instance, "_defer_pending_worker", defer)
    instance.ensure_workers((worker,))
    defer.assert_called_once_with(worker)
    assert not instance._starting_workers
    assert not instance._lanes
    assert not instance._capacity_cache


def test_failed_probe_releases_startup_reservation(instance, monkeypatch):
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    monkeypatch.setattr(pool, "_LANE_THREAD_BUDGET", pool._LaneThreadBudget())
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 1)
    probe = Mock(side_effect=pool.RemoteOwnerRevokedError("revoked"))
    monkeypatch.setattr(pool, "_configured_remote_capacity", probe)
    for _ in range(2):
        with pytest.raises(pool.RemoteOwnerRevokedError, match="revoked"):
            instance.ensure_workers((worker,))
        assert not instance._starting_workers and not instance._lanes
    assert probe.call_count == 2
