"""Regression tests for process-wide remote execution capacity."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import remote_nodes, worker_pool


def test_execution_capacity_reduction_preserves_existing_leases():
    slots = worker_pool._RemoteExecutionSlots()
    assert slots.acquire(2)
    assert slots.acquire(2)
    assert not slots.acquire(2)
    assert not slots.acquire(1)
    slots.release()
    assert not slots.acquire(1)
    slots.release()
    assert slots.acquire(1)
    slots.release()
    with pytest.raises(RuntimeError, match="without acquisition"):
        slots.release()


@pytest.fixture
def lanes(monkeypatch):
    slots = worker_pool._RemoteExecutionSlots()
    monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", slots)
    monkeypatch.setattr(worker_pool, "_SLOT_LOCKS", {})
    monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(worker_pool, "_has_eligible_item", lambda *_, **__: True)
    monkeypatch.setattr(worker_pool, "_queue_is_paused", lambda *_: False)
    monkeypatch.setattr(worker_pool, "_local_worker_reservation", lambda *_: (0, None))
    services = SimpleNamespace(
        logger=Mock(),
        configuration=SimpleNamespace(multiuser=False),
        session_queue=SimpleNamespace(),
    )
    pools = {
        "alice": worker_pool._RemoteWorkerPool(services, "default", "alice"),
        "bob": worker_pool._RemoteWorkerPool(services, "default", "bob"),
    }
    for pool in pools.values():
        monkeypatch.setattr(pool, "_is_stopping", pool._stop_event.is_set)
    workers = {
        "alice": worker_pool.WorkerSpec("http://192.168.1.10:9090", "A", 1),
        "bob": worker_pool.WorkerSpec("http://192.168.1.11:9090", "B", 1),
    }
    probe = Mock()
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: SimpleNamespace(get_current_item=probe))
    claims = Mock(
        side_effect=lambda *_, **kw: (
            SimpleNamespace(item_id=1 if kw["user_id"] == "alice" else 2),
            SimpleNamespace(mode="Remote Only"),
            kw["worker"],
        )
    )
    monkeypatch.setattr(worker_pool, "_claim_for_worker", claims)
    requeue = Mock()
    monkeypatch.setattr(worker_pool, "_requeue", requeue)
    return slots, pools, workers, probe, claims, requeue


def test_different_workers_and_users_share_one_execution_limit(lanes, monkeypatch):
    slots, pools, workers, probe, claims, _ = lanes
    entered = threading.Event()
    release = threading.Event()
    denied = threading.Event()
    original_acquire = slots.acquire

    def acquire(limit):
        result = original_acquire(limit)
        if not result:
            denied.set()
        return result

    monkeypatch.setattr(slots, "acquire", acquire)

    def run_job(_services, item, _settings, _worker):
        if item.item_id == 1:
            entered.set()
            assert release.wait(10)
            pools["alice"]._stop_event.set()
        else:
            pools["bob"]._stop_event.set()
        return "completed"

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    with ThreadPoolExecutor(max_workers=2) as executor:
        alice = executor.submit(pools["alice"]._run_lane, workers["alice"])
        try:
            assert entered.wait(5)
            bob = executor.submit(pools["bob"]._run_lane, workers["bob"])
            assert denied.wait(5)
            assert probe.call_count == 1
            assert claims.call_count == 1
            release.set()
            alice.result(timeout=5)
            bob.result(timeout=5)
        finally:
            release.set()
            for pool in pools.values():
                pool._stop_event.set()

    assert probe.call_count == 2
    assert claims.call_count == 2
    assert slots.acquire(1)
    slots.release()


@pytest.mark.parametrize("outcome", ["completed", "canceled", "error", "offline", "shutdown", "no_claim"])
def test_lane_releases_global_and_host_leases(lanes, monkeypatch, outcome):
    slots, pools, workers, probe, claims, requeue = lanes
    pool = pools["alice"]
    worker = workers["alice"]

    def stop():
        pool._stop_event.set()

    def run_job(*_):
        stop()
        if outcome == "error":
            raise RuntimeError("render failed")
        return outcome

    monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
    if outcome in {"offline", "shutdown"}:

        def finish_probe():
            stop()
            if outcome == "offline":
                raise RuntimeError("offline")

        probe.side_effect = finish_probe
    if outcome == "no_claim":

        def no_claim(*_, **__):
            stop()
            return None

        claims.side_effect = no_claim

    pool._run_lane(worker)
    assert not pool._active_item_ids
    assert slots.acquire(1)
    slots.release()
    host = worker_pool._slot_lock(worker)
    assert host.acquire(blocking=False)
    host.release()
    assert requeue.call_count == (1 if outcome == "error" else 0)
    if outcome in {"offline", "shutdown"}:
        claims.assert_not_called()
