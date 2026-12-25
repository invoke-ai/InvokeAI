"""Regression tests for aggregate remote model transfer storage admission."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(receiver, "_JOBS", {})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})
    monkeypatch.setattr(receiver, "_NEXT_JOB_ID", 0)
    monkeypatch.setattr(receiver, "_MIN_FREE_BYTES", 10)
    monkeypatch.setattr(receiver, "_transfer_destination", Mock())
    usage = Mock(return_value=SimpleNamespace(free=100))
    monkeypatch.setattr(receiver.shutil, "disk_usage", usage)
    # Mock only the receiver's module-level threading reference, not the real
    # threading module used by the concurrent admission test.
    factory = Mock()
    monkeypatch.setattr(receiver, "threading", SimpleNamespace(Thread=factory, Event=threading.Event))
    services = SimpleNamespace(configuration=SimpleNamespace(models_path=tmp_path), logger=Mock())
    return services, usage, factory


def request(model_hash="hash", size=30, kind="file"):
    return {
        "kind": kind,
        "base_url": "http://192.168.1.10:49152/" + "A" * 43,
        "name": "Model",
        "model_hash": model_hash,
        "files": [{"path": "model.safetensors", "size": size, "sha256": hashlib.sha256(b"x").hexdigest()}],
    }


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_storage_requires_staging_copy_and_headroom(storage, kind):
    services, usage, factory = storage
    usage.return_value.free = 69
    with pytest.raises(ValueError, match="^Insufficient free disk space for model transfer staging and installation$"):
        receiver.start_directory_install(request(kind=kind), services)
    assert not receiver._JOBS and not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    factory.assert_not_called()
    usage.return_value.free = 70
    assert receiver.start_directory_install(request(kind=kind), services)["status"] == "waiting"
    usage.assert_called_with(services.configuration.models_path)


def test_concurrent_admission_cannot_overcommit(storage):
    services, _, factory = storage
    barrier = threading.Barrier(2)

    def submit(model_hash):
        barrier.wait(timeout=5)
        try:
            return receiver.start_directory_install(request(model_hash), services)["status"]
        except ValueError as exc:
            assert "Insufficient free disk space" in str(exc)
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(submit, ["one", "two"])) == ["rejected", "waiting"]
    assert len(receiver._ACTIVE_HASHES) == len(receiver._CANCEL_EVENTS) == len(receiver._JOBS) == 1
    factory.assert_called_once()


def test_shared_install_does_not_consume_second_reservation(storage):
    services, usage, factory = storage
    first = receiver.start_directory_install(request(), services)
    usage.return_value.free = 0
    second = receiver.start_directory_install(request(), services)
    assert second["id"] != first["id"]
    assert second == {**first, "id": second["id"]}
    usage.assert_called_once()
    factory.assert_called_once()
    assert len(receiver._ACTIVE_HASHES) == len(receiver._CANCEL_EVENTS) == 1


def test_cancelled_job_retains_reservation_until_cleanup(storage):
    services, _, factory = storage
    first = receiver.start_directory_install(request(), services)
    receiver.cancel_directory_install_job(first["id"])
    with pytest.raises(ValueError, match="Insufficient free disk space"):
        receiver.start_directory_install(request("other"), services)
    # Exercise actual receiver cancellation/finally cleanup. No network I/O.
    kwargs = factory.call_args.kwargs
    kwargs["target"](*kwargs["args"], **kwargs["kwargs"])
    assert receiver.get_directory_install_job(first["id"])["status"] == "cancelled"
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    assert receiver.start_directory_install(request("other"), services)["status"] == "waiting"


def test_terminal_status_alone_does_not_release_reservation(storage):
    services, _, _ = storage
    first = receiver.start_directory_install(request(), services)
    receiver._set_job(first["id"], status="completed")
    with pytest.raises(ValueError, match="Insufficient free disk space"):
        receiver.start_directory_install(request("other"), services)


def test_failed_thread_start_releases_storage(storage):
    services, _, factory = storage
    factory.return_value.start.side_effect = RuntimeError("startup failed")
    assert receiver.start_directory_install(request(), services)["status"] == "error"
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    factory.return_value.start.side_effect = None
    assert receiver.start_directory_install(request("other"), services)["status"] == "waiting"


def test_disk_usage_error_rejects_before_registering_job(storage):
    services, usage, factory = storage
    usage.side_effect = OSError("internal filesystem details")
    with pytest.raises(ValueError, match="Could not determine available model transfer storage"):
        receiver.start_directory_install(request(), services)
    assert not receiver._JOBS and not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    factory.assert_not_called()


def test_aggregate_payload_ceiling_independent_of_disk_space(storage, monkeypatch):
    services, usage, factory = storage
    monkeypatch.setattr(receiver, "_MAX_BYTES", 50)
    usage.return_value.free = 1000
    receiver.start_directory_install(request(), services)
    with pytest.raises(ValueError, match="Aggregate model transfer size limit"):
        receiver.start_directory_install(request("other"), services)
    factory.assert_called_once()


def test_shared_requests_are_bounded_without_evicting_live_jobs(storage, monkeypatch):
    services, _, factory = storage
    monkeypatch.setattr(receiver, "_MAX_JOB_RECORDS", 3)
    clock = [1000.0]
    monkeypatch.setattr(receiver, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    source, first, second = [receiver.start_directory_install(request(), services)["id"] for _ in range(3)]
    with pytest.raises(ValueError, match="Too many simultaneous model transfer requests"):
        receiver.start_directory_install(request(), services)
    assert all(receiver.get_directory_install_job(job)["status"] == "waiting" for job in (source, first, second))
    receiver.cancel_directory_install_job(first)
    with pytest.raises(ValueError, match="Too many simultaneous model transfer requests"):
        receiver.start_directory_install(request(), services)
    assert receiver.get_directory_install_job(first)["status"] == "cancelled"
    clock[0] += receiver._TERMINAL_JOB_RETENTION_SECONDS
    third = receiver.start_directory_install(request(), services)["id"]
    assert third not in {source, first, second}
    assert receiver.get_directory_install_job(first) is None
    assert all(receiver.get_directory_install_job(job)["status"] == "waiting" for job in (source, second, third))
    factory.assert_called_once()


def test_shared_terminal_results_survive_registry_pressure(storage, monkeypatch):
    services, _, _ = storage
    monkeypatch.setattr(receiver, "_MAX_JOB_RECORDS", 2)
    clock = [1000.0]
    monkeypatch.setattr(receiver, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    source, follower = [receiver.start_directory_install(request(), services)["id"] for _ in range(2)]
    with receiver._JOB_LOCK:
        receiver._JOBS[source].update(status="completed", model_key="installed")
        receiver._finish_job_locked(source, "hash")
    with pytest.raises(ValueError, match="Too many simultaneous model transfer requests"):
        receiver.start_directory_install(request("other"), services)
    assert receiver.get_directory_install_job(follower)["model_key"] == "installed"
    assert receiver.get_directory_install_job(source)["status"] == "completed"
    clock[0] += receiver._TERMINAL_JOB_RETENTION_SECONDS
    receiver.start_directory_install(request("other"), services)
    assert len(receiver._JOBS) == 2
    assert not receiver.get_directory_install_job(source)
    assert receiver.get_directory_install_job(follower)["status"] == "completed"


def test_thread_start_failure_settles_concurrent_follower(storage):
    services, _, factory = storage
    followers = []

    def fail_after_join():
        followers.append(receiver.start_directory_install(request(), services)["id"])
        raise RuntimeError("startup failed")

    factory.return_value.start.side_effect = fail_after_join
    first = receiver.start_directory_install(request(), services)
    [follower] = followers
    assert follower != first["id"]
    assert first["status"] == "error"
    assert receiver.get_directory_install_job(follower) == {**first, "id": follower}
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS


def test_storage_pressure_is_rechecked_after_other_reservation_releases(storage):
    services, usage, factory = storage
    first = receiver.start_directory_install(request(), services)
    with pytest.raises(ValueError, match="^Insufficient free disk space while other model transfers reserve storage$"):
        receiver.start_directory_install(request("other"), services)
    factory.assert_called_once()
    with receiver._JOB_LOCK:
        receiver._JOBS[first["id"]].update(status="completed")
        receiver._finish_job_locked(first["id"], "hash")
    # A finished installation may still have consumed the available storage.
    # Once no reservations remain, a genuine shortage becomes terminal.
    usage.return_value.free = 69
    with pytest.raises(ValueError, match="^Insufficient free disk space for model transfer staging and installation$"):
        receiver.start_directory_install(request("other"), services)
    usage.return_value.free = 70
    assert receiver.start_directory_install(request("other"), services)["status"] == "waiting"
    assert factory.call_count == 2


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_stale_transfer_handles_cannot_affect_new_receiver_jobs(storage, monkeypatch, kind):
    services, _, factory = storage
    monkeypatch.setattr(receiver, "_JOB_ID_NAMESPACE", 1 << 95)
    source, follower = [receiver.start_directory_install(request(kind=kind), services)["id"] for _ in range(2)]
    assert source != follower
    assert source > 2**53 and follower > 2**53

    # Simulate a fresh receiver process: all live records are gone and the
    # sequence starts again, but the startup namespace is different.
    monkeypatch.setattr(receiver, "_JOBS", {})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})
    monkeypatch.setattr(receiver, "_NEXT_JOB_ID", 0)
    monkeypatch.setattr(receiver, "_JOB_ID_NAMESPACE", (1 << 95) + 1)
    new_source, new_follower = [
        receiver.start_directory_install(request("other", kind=kind), services)["id"] for _ in range(2)
    ]
    assert len({source, follower, new_source, new_follower}) == 4
    assert factory.call_count == 2  # One physical download per receiver.
    event = receiver._CANCEL_EVENTS[new_source]
    before = {job: receiver.get_directory_install_job(job) for job in (new_source, new_follower)}
    # Legacy sequential handles must not alias new jobs, either.
    for stale in (source, follower, 1, 2):
        assert receiver.get_directory_install_job(stale) is None
        assert receiver.cancel_directory_install_job(stale) is None
    assert not event.is_set()
    assert receiver._ACTIVE_HASHES == {"other": new_source}
    assert {job: receiver.get_directory_install_job(job) for job in before} == before

    # Current handles still support independent cancellation and physical
    # transfer cancellation once every logical request has been canceled.
    assert receiver.cancel_directory_install_job(new_follower)["status"] == "cancelled"
    assert not event.is_set()
    assert receiver.get_directory_install_job(new_source)["status"] == "waiting"
    receiver.cancel_directory_install_job(new_source)
    assert event.is_set()


def test_transfer_handle_sequence_never_wraps(storage, monkeypatch):
    services, _, factory = storage
    monkeypatch.setattr(receiver, "_NEXT_JOB_ID", receiver._JOB_ID_SEQUENCE_LIMIT - 2)
    last = receiver.start_directory_install(request(), services)["id"]
    assert last == (receiver._JOB_ID_NAMESPACE << 32) | (receiver._JOB_ID_SEQUENCE_LIMIT - 1)
    before = dict(receiver._JOBS)
    with pytest.raises(ValueError, match="Model transfer job identifier space exhausted"):
        receiver.start_directory_install(request(), services)
    assert receiver._JOBS == before
    assert receiver._ACTIVE_HASHES == {"hash": last}
    assert not receiver._CANCEL_EVENTS[last].is_set()
    factory.assert_called_once()
