"""Focused regression coverage for Remote Worker model-transfer cancellation."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
from invokeai.app.invocations.remote_worker import model_transfer_state as transfer_state
from invokeai.app.invocations.remote_worker import remote_nodes as nodes
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError


@pytest.fixture
def transfer_registry(monkeypatch):
    monkeypatch.setattr(transfer_state, "_TRANSFER_TASKS", {})
    monkeypatch.setattr(transfer_state, "_TRANSFER_SEQUENCE", 0)


def test_other_generation_keeps_shared_directory_alive(transfer_registry):
    first_id, first = transfer_state.register_model_transfer("http://worker", "hash")
    second_id, second = transfer_state.register_model_transfer("http://worker", "hash")
    first.cancel_requested.set()
    assert transfer_state.another_generation_needs_model(first)
    second.cancel_requested.set()
    assert not transfer_state.another_generation_needs_model(first)
    transfer_state.unregister_model_transfer(first_id)
    transfer_state.unregister_model_transfer(second_id)


def test_other_generation_keeps_shared_preparation_alive(transfer_registry):
    first_id, first = transfer_state.register_model_transfer("http://worker", "hash")
    second_id, second = transfer_state.register_model_transfer("http://worker", "hash")
    first.cancel_requested.set()

    assert not (first.cancel_requested.is_set() and not transfer_state.another_generation_needs_model(first))

    second.cancel_requested.set()
    assert first.cancel_requested.is_set() and not transfer_state.another_generation_needs_model(first)

    transfer_state.unregister_model_transfer(first_id)
    transfer_state.unregister_model_transfer(second_id)


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("deleted", [False, True])
def test_native_queue_cancellation_stops_worker_install(transfer_registry, monkeypatch, tmp_path, directory, deleted):
    source = tmp_path / ("directory_model" if directory else "model.safetensors")
    if directory:
        source.mkdir()
        (source / "model_index.json").write_text("{}")
    else:
        source.write_bytes(b"checkpoint")

    model = SimpleNamespace(path=source, hash="hash", name="model")
    queue_item = SimpleNamespace(item_id=298108, user_id="alice", origin="webv2:queue", status="in_progress")

    def get_queue_item(_item_id):
        if deleted and queue_item.status == "canceled":
            raise SessionQueueItemNotFoundError("Queue item deleted")
        return queue_item

    services = SimpleNamespace(session_queue=SimpleNamespace(get_queue_item=get_queue_item))
    context = SimpleNamespace(
        _data=SimpleNamespace(queue_item=queue_item),
        _services=services,
        logger=SimpleNamespace(warning=lambda *args: None, info=lambda *args: None, debug=lambda *args: None),
    )
    events = Mock()

    monkeypatch.setattr(nodes, "resolve_local_model_file", lambda *_: model)
    monkeypatch.setattr(nodes, "_emit_model_transfer_progress", events)

    class TempServer:
        url = "http://primary/token/model.safetensors"

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def manifest(self, **kwargs):
            return {"kind": "file", "name": "model"}

    class TempDirectoryServer(TempServer):
        def __init__(self, **kwargs):
            self.files = [SimpleNamespace(size=0)]

        def manifest(self, **kwargs):
            return {"name": "model"}

    monkeypatch.setattr(nodes, "TemporaryModelServer", TempServer)
    monkeypatch.setattr(nodes, "TemporaryDirectoryModelServer", TempDirectoryServer)

    class Client:
        config = SimpleNamespace(base_url="http://worker")

        def __init__(self):
            self.deleted = []
            self.polls = 0

        def get_model_by_hash(self, _):
            return None

        def list_models(self):
            return []

        def install_model_transfer(self, manifest):
            assert manifest["kind"] == ("directory" if directory else "file")
            return {"id": 14, "status": "downloading"}

        def get_model_transfer_job(self, _):
            self.polls += 1
            if self.polls == 1:
                queue_item.status = "canceled"
            return {"status": "cancelled" if self.deleted else "downloading"}

        def cancel_model_transfer(self, job_id):
            self.deleted.append(("DELETE", f"/api/v1/remote_workers/diffusers/install/{job_id}"))

    client = Client()
    with pytest.raises(nodes.RemoteModelTransferCancelled):
        nodes._transfer_missing_model_to_remote(
            context=context,
            invocation=object(),
            remote_client=client,
            remote_index=2,
            identifier={"key": "key"},
            transfer_host="",
            timeout_seconds=60,
        )

    path = "/api/v1/remote_workers/diffusers/install/14"
    assert client.deleted == [("DELETE", path)]
    assert events.call_args.kwargs["phase"] == "cancelled"
    assert events.call_count >= 2
    attempt_ids = {call.kwargs["transfer_attempt_id"] for call in events.call_args_list}
    assert len(attempt_ids) == 1
    assert len(next(iter(attempt_ids))) == 32
    assert transfer_state._TRANSFER_TASKS == {}


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("stage", ["enqueue", "poll"])
def test_transfer_failure_redacts_token(transfer_registry, monkeypatch, tmp_path, directory, stage):
    source = tmp_path / "model"
    if directory:
        source.mkdir()
    else:
        source.write_bytes(b"weights")
    model = SimpleNamespace(path=source, hash="hash", name="model")
    item = SimpleNamespace(item_id=1, status="in_progress")
    context = SimpleNamespace(
        _data=SimpleNamespace(queue_item=item),
        _services=SimpleNamespace(session_queue=SimpleNamespace(get_queue_item=lambda _: item)),
        logger=Mock(),
    )
    token = "secret-transfer-token"
    url = f"http://primary/{token}"
    if not directory:
        url += "/model.safetensors"
    detail = f"HTTP 403 for {url}; request path /{token}"
    progress = Mock()
    monkeypatch.setattr(nodes, "resolve_local_model_file", lambda *_: model)
    monkeypatch.setattr(nodes, "_find_compatible_remote_model", lambda *_: None)
    monkeypatch.setattr(nodes, "_emit_model_transfer_progress", progress)

    class Server:
        def __init__(self, **kwargs):
            self.url = url
            self.files = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def manifest(self, **_kwargs):
            return {"base_url": self.url}

    class DirectoryServer(Server):
        pass

    monkeypatch.setattr(nodes, "TemporaryModelServer", Server)
    monkeypatch.setattr(nodes, "TemporaryDirectoryModelServer", DirectoryServer)
    client = Mock(config=SimpleNamespace(base_url="http://worker"))
    install = client.install_model_transfer
    poll = client.get_model_transfer_job
    if stage == "enqueue":
        install.side_effect = nodes.RemoteInvokeError(detail)
    else:
        install.return_value = {"id": 14, "status": "downloading"}
        poll.return_value = {"status": "error", "error": detail}

    with pytest.raises(nodes.RemoteInvokeError, match="HTTP 403") as caught:
        nodes._transfer_missing_model_to_remote(
            context=context,
            invocation=object(),
            remote_client=client,
            remote_index=2,
            identifier={"key": "key"},
            transfer_host="",
            timeout_seconds=60,
        )

    assert token not in str(caught.value)
    assert caught.value.__suppress_context__
    assert caught.value.__cause__ is None
    assert token not in str(context.logger.mock_calls)
    errors = [call.kwargs["error"] for call in progress.call_args_list if call.kwargs.get("error")]
    assert errors
    assert all(token not in error and "HTTP 403" in error for error in errors)
    assert progress.call_count >= 2
    attempt_ids = {call.kwargs["transfer_attempt_id"] for call in progress.call_args_list}
    assert len(attempt_ids) == 1
    assert len(next(iter(attempt_ids))) == 32
    assert transfer_state._TRANSFER_TASKS == {}


def test_receiver_install_error_redacts_token(monkeypatch, tmp_path):
    job_id = 12
    token = "A" * 43
    base_url = f"http://primary:49152/{token}"
    monkeypatch.setattr(receiver, "_JOBS", {job_id: {"status": "waiting"}})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {job_id: threading.Event()})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {"hash": job_id})
    monkeypatch.setattr(
        receiver,
        "_download_file",
        Mock(side_effect=RuntimeError(f"HTTP 403 for {base_url}/model_index.json")),
    )
    services = SimpleNamespace(
        configuration=SimpleNamespace(
            models_path=tmp_path,
            allow_private_download_urls=False,
            remote_worker_auto_transfer_enabled=True,
            remote_workers_enabled=True,
            remote_worker_allowed_transfer_hosts=["primary"],
            remote_worker_hostname_addresses={"primary": ["192.168.1.100"]},
            remote_worker_security_mode="restricted",
        ),
        logger=Mock(),
    )
    files = [receiver.DirectoryFile("model_index.json", 1, "hash")]

    receiver._run_install(job_id, (base_url, "model", "hash", files, 1), services)

    job = receiver.get_directory_install_job(job_id)
    assert job["status"] == "error"
    assert "HTTP 403" in job["error"]
    assert token not in job["error"]
    assert token not in str(services.logger.mock_calls)


def test_receiver_cancel_signals_only_live_job(monkeypatch):
    monkeypatch.setattr(
        receiver, "_JOBS", {12: {"id": 12, "status": "downloading"}, 13: {"id": 13, "status": "completed"}}
    )
    events = {12: threading.Event(), 13: threading.Event()}
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", events)
    assert receiver.cancel_directory_install_job(12)["status"] == "downloading"
    assert events[12].is_set()
    assert receiver.cancel_directory_install_job(13)["status"] == "completed"
    assert not events[13].is_set()
    assert receiver.cancel_directory_install_job(999) is None


def test_receiver_cancel_tolerates_cleanup_window_without_event(monkeypatch):
    monkeypatch.setattr(receiver, "_JOBS", {12: {"id": 12, "status": "downloading"}})
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {})

    assert receiver.cancel_directory_install_job(12) == {"id": 12, "status": "downloading"}


def test_receiver_cancelled_job_finalization_releases_state_atomically(monkeypatch):
    job_id = 12
    model_hash = "hash"
    event = threading.Event()
    event.set()
    monkeypatch.setattr(
        receiver,
        "_JOBS",
        {job_id: {"id": job_id, "status": "waiting", "bytes": 0, "total_bytes": 1, "error": None}},
    )
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {job_id: event})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {model_hash: job_id})

    services = SimpleNamespace(logger=SimpleNamespace(error=lambda *_args, **_kwargs: None))
    manifest = ("http://worker/token", "model", model_hash, [], 1)

    receiver._run_install(job_id, manifest, services)

    assert receiver._JOBS[job_id]["status"] == "cancelled"
    assert model_hash not in receiver._ACTIVE_HASHES
    assert job_id not in receiver._CANCEL_EVENTS
    assert receiver.cancel_directory_install_job(job_id)["status"] == "cancelled"


def test_receiver_refuses_to_reuse_cancelling_install(monkeypatch):
    monkeypatch.setattr(receiver, "_JOBS", {12: {"id": 12, "status": "downloading"}})
    monkeypatch.setattr(receiver, "_ACTIVE_HASHES", {"hash": 12})
    event = threading.Event()
    event.set()
    monkeypatch.setattr(receiver, "_CANCEL_EVENTS", {12: event})
    monkeypatch.setattr(
        receiver, "_validated_manifest", lambda _: ("http://worker:49152/" + "A" * 43, "model", "hash", [], 1)
    )
    with pytest.raises(ValueError, match="cancellation is still being cleaned up"):
        receiver.start_directory_install(
            {},
            SimpleNamespace(
                configuration=SimpleNamespace(
                    allow_private_download_urls=False,
                    remote_worker_auto_transfer_enabled=True,
                    remote_workers_enabled=True,
                    remote_worker_allowed_transfer_hosts=["worker"],
                    remote_worker_hostname_addresses={"worker": ["192.168.1.101"]},
                    remote_worker_security_mode="restricted",
                )
            ),
        )


@pytest.fixture(autouse=True)
def _enable_automatic_transfer_for_existing_outbound_tests(monkeypatch):
    from invokeai.app.services.config import config_default

    config = config_default.DefaultInvokeAIAppConfig(
        remote_workers_enabled=True, remote_worker_auto_transfer_enabled=True
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
