"""Receiver resource and staging-path regression tests."""

import hashlib
import io
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(receiver, "_JOBS", {})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})
    monkeypatch.setattr(receiver, "_NEXT_JOB_ID", 0)


def manifest(paths):
    return {
        "kind": "directory",
        "base_url": "http://192.168.1.10:49152/" + "A" * 43,
        "name": "Model",
        "model_hash": "hash",
        "files": [{"path": path, "size": 1, "sha256": hashlib.sha256(b"x").hexdigest()} for path in paths],
    }


@pytest.mark.parametrize(
    "paths",
    [
        ["weights", "weights/config.json"],
        ["weights/config.json", "WEIGHTS"],
        ["weights", "weights.part"],
        ["weights.PART", "weights"],
        ["weights", "weights.part/config.json"],
        ["sub/weights", "SUB/WEIGHTS.PART/config.json"],
    ],
)
def test_manifest_rejects_conflicting_staging_paths(paths):
    with pytest.raises(ValueError, match="Conflicting model staging paths"):
        receiver._validated_manifest(manifest(paths))


def test_manifest_allows_independent_paths_and_shared_directories():
    paths = ["model_index.json", "unet/weights", "unet/config.json", "tokenizer/vocab.part"]
    validated = receiver._validated_manifest(manifest(paths))
    assert [file.path for file in validated[3]] == paths
    assert validated[4] == len(paths)


def test_oversized_response_never_writes_beyond_declared_size(tmp_path, registry, monkeypatch):
    receiver._JOBS[1] = {"bytes": 0}
    receiver._CANCEL_EVENTS[1] = threading.Event()
    monkeypatch.setattr(receiver.time, "sleep", lambda *_: None)
    session = Mock()

    def open_response(*args, **kwargs):
        response = io.BytesIO(b"oversized data")
        response.status = 200
        response.headers = {}
        return response

    session.open.side_effect = open_response
    file = receiver.DirectoryFile("weights", 1, hashlib.sha256(b"x").hexdigest())
    dest = tmp_path / file.path
    with pytest.raises(RuntimeError, match="Oversized model file"):
        receiver._download_file("http://192.168.1.10:49152/token", file, dest, 1, 0, session=session)
    assert not dest.exists()
    assert dest.with_name(dest.name + ".part").stat().st_size <= file.size
    assert receiver._JOBS[1]["bytes"] == 0
    assert session.open.call_count == 3


@pytest.mark.parametrize("failure", ["constructor", "start"])
def test_failed_thread_start_releases_reservation(registry, monkeypatch, failure, tmp_path):
    monkeypatch.setattr(receiver, "_transfer_destination", Mock())
    factory = Mock()
    monkeypatch.setattr(receiver.threading, "Thread", factory)
    error = RuntimeError("secret token must not be logged")
    if failure == "constructor":
        factory.side_effect = error
    else:
        factory.return_value.start.side_effect = error
    services = SimpleNamespace(configuration=SimpleNamespace(models_path=tmp_path), logger=Mock())
    monkeypatch.setattr(receiver.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * 1024**4))
    request = manifest(["model.safetensors"])

    job = receiver.start_directory_install(request, services)

    assert job["status"] == "error"
    assert job["error"] == "Could not start model transfer job"
    assert receiver.get_directory_install_job(job["id"]) == job
    assert receiver.cancel_directory_install_job(job["id"]) == job
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    assert "secret token" not in str(services.logger.error.call_args)

    factory.side_effect = None
    factory.return_value.start.side_effect = None
    retry = receiver.start_directory_install(request, services)
    assert retry["id"] != job["id"]
    assert retry["status"] == "waiting"
    assert receiver._ACTIVE_HASHES == {"hash": retry["id"]}
    assert retry["id"] in receiver._CANCEL_EVENTS
