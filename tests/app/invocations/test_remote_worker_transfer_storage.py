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
    with pytest.raises(ValueError, match="Insufficient free disk space"):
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
    assert receiver.start_directory_install(request(), services) == first
    usage.assert_called_once()
    factory.assert_called_once()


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
