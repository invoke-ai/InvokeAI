"""Focused regression coverage for Remote Worker model-transfer cancellation."""

import hashlib
import io
import json
import threading
import urllib.error
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
from invokeai.app.invocations.remote_worker import model_transfer as sender
from invokeai.app.invocations.remote_worker import model_transfer_state as transfer_state
from invokeai.app.invocations.remote_worker import remote_nodes as nodes
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteConfig,
    RemoteInvokeClient,
    RemoteModelUnavailableError,
)
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

pytestmark = pytest.mark.usefixtures("remote_transfer_enabled")


@pytest.mark.parametrize("directory", [False, True], ids=["file", "directory"])
@pytest.mark.parametrize(
    "scenario",
    [
        "fast",
        "elapsed",
        "persisted",
        "deleted",
        "event",
        "before_install",
        "shared",
        "shared_cancelled",
        "lookup_error",
    ],
)
def test_model_transfer_preparation_bounds_queue_reads(
    remote_sender_transfer_registry, monkeypatch, tmp_path, directory, scenario
):
    """Bound persisted reads while preserving live cancellation during real model preparation."""
    payload = b"checkpoint" * (8 * 1024 * 1024 // len(b"checkpoint"))
    # Exactly eight MiB, so the file path performs eight reads and one EOF check.
    payload = payload.ljust(8 * 1024 * 1024, b"\0")
    source = tmp_path / ("directory_model" if directory else "model.safetensors")
    expected_files = {"model.safetensors": payload}
    if directory:
        source.mkdir()
        expected_files["model_index.json"] = b"{}"
        for name, data in expected_files.items():
            (source / name).write_bytes(data)
    else:
        source.write_bytes(payload)

    model = SimpleNamespace(path=source, hash="hash", name="model")
    queue_item = SimpleNamespace(item_id=298108, user_id="alice", origin="webv2:queue", status="in_progress")
    clock = [0.0]
    poll_times = []
    checks = []
    preparing = False
    follower_id = None
    follower = None

    def read_queue_item(item_id):
        assert item_id == queue_item.item_id
        if preparing:
            poll_times.append(clock[0])
            if scenario == "lookup_error" and len(poll_times) == 1:
                raise RuntimeError("temporary queue read failure")
        if scenario == "deleted" and queue_item.status == "canceled":
            raise SessionQueueItemNotFoundError("Queue item deleted")
        return queue_item

    get_queue_item = Mock(side_effect=read_queue_item)
    context = SimpleNamespace(
        _data=SimpleNamespace(queue_item=queue_item),
        _services=SimpleNamespace(session_queue=SimpleNamespace(get_queue_item=get_queue_item)),
        logger=Mock(),
    )
    # Control time independently of runner speed; the hashing and file I/O remain real.
    monkeypatch.setattr(nodes, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=Mock()))
    monkeypatch.setattr(sender, "resolve_local_model_file", lambda *_: model)
    events = Mock()
    monkeypatch.setattr(nodes, "_emit_model_transfer_progress", events)
    monkeypatch.setattr(nodes, "_find_compatible_remote_model", Mock(side_effect=[None, None, {"key": "installed"}]))
    for module in (sender, receiver):
        monkeypatch.setattr(module, "_bind_transfer_server", lambda _: Mock(server_port=40000))
        monkeypatch.setattr(module, "_route_local_ip", lambda _: "127.0.0.1")

    original_manifest = sender.TemporaryModelServer.manifest
    original_inventory = receiver.inventory_directory

    def observe(should_cancel):
        nonlocal follower_id, follower
        check_number = len(checks) + 1
        if scenario in {"elapsed", "persisted", "deleted", "lookup_error"}:
            clock[0] = (check_number - 1) * 0.125
        if check_number == 2:
            if scenario in {"persisted", "deleted", "lookup_error"}:
                queue_item.status = "canceled"
            if scenario in {"event", "shared", "shared_cancelled"}:
                task = next(iter(transfer_state._TRANSFER_TASKS.values()))
                if scenario in {"shared", "shared_cancelled"}:
                    follower_id, follower = transfer_state.register_model_transfer("http://worker", model.hash)
                    assert follower.shared_lock is task.shared_lock
                task.cancel_requested.set()
        if check_number == 3 and scenario == "shared_cancelled":
            assert follower is not None
            follower.cancel_requested.set()
        result = should_cancel()
        checks.append(result)
        return result

    def measured_preparation(operation, should_cancel):
        nonlocal preparing
        preparing = True
        try:
            result = operation(lambda: observe(should_cancel))
        finally:
            preparing = False
        if scenario == "before_install":
            queue_item.status = "canceled"
        return result

    def measured_manifest(server, *, should_cancel):
        return measured_preparation(lambda callback: original_manifest(server, should_cancel=callback), should_cancel)

    def measured_inventory(path, should_cancel):
        return measured_preparation(lambda callback: original_inventory(path, callback), should_cancel)

    monkeypatch.setattr(sender.TemporaryModelServer, "manifest", measured_manifest)
    monkeypatch.setattr(receiver, "inventory_directory", measured_inventory)
    client = Mock()
    client.config.base_url = "http://worker"
    client.install_model_transfer.return_value = {"id": 14, "status": "downloading"}
    client.get_model_transfer_job.return_value = {"status": "completed"}

    def transfer():
        nodes._transfer_missing_model_to_remote(
            context=context,
            invocation=object(),
            remote_client=client,
            remote_index=2,
            identifier={"key": "key"},
            transfer_host="",
            timeout_seconds=120,
        )

    try:
        if scenario in {"fast", "elapsed"}:
            transfer()
        else:
            with pytest.raises(nodes.RemoteModelTransferCancelled):
                transfer()
            assert sum(call.kwargs["phase"] == "cancelled" for call in events.call_args_list) == 1
        # The source registration is released without removing another generation's request.
        assert set(transfer_state._TRANSFER_TASKS) == ({follower_id} if follower_id is not None else set())
        if follower is not None:
            assert follower.cancel_requested.is_set() == (scenario == "shared_cancelled")
            assert not follower.shared_lock.locked()
    finally:
        if follower_id is not None:
            transfer_state.unregister_model_transfer(follower_id)

    client.cancel_model_transfer.assert_not_called()
    if scenario in {"fast", "elapsed", "shared"}:
        client.install_model_transfer.assert_called_once()
        manifest = client.install_model_transfer.call_args.args[0]
        assert manifest["kind"] == ("directory" if directory else "file")
        assert {entry["path"]: (entry["size"], entry["sha256"]) for entry in manifest["files"]} == {
            name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in expected_files.items()
        }
    else:
        client.install_model_transfer.assert_not_called()

    assert transfer_state._TRANSFER_TASKS == {}
    if scenario == "elapsed":
        # One read per 250 ms, even across directory entries and EOF checks.
        assert len(checks) >= 9
        assert poll_times == [index * 0.125 for index in range(0, len(checks), 2)]
        assert not any(checks)
    elif scenario in {"persisted", "deleted", "lookup_error"}:
        assert checks == [False, False, True]
        assert poll_times == [0.0, 0.25]
    elif scenario == "event":
        assert checks == [False, True]
        assert poll_times == [0.0]
    elif scenario == "shared_cancelled":
        assert checks == [False, False, True]
        assert poll_times == [0.0]
    else:
        assert len(checks) >= 9
        assert not any(checks)
        assert poll_times == [0.0], f"Preparation loaded the full queue item {len(poll_times)} times"


def test_other_generation_keeps_shared_directory_alive(remote_sender_transfer_registry):
    first_id, first = transfer_state.register_model_transfer("http://worker", "hash")
    second_id, second = transfer_state.register_model_transfer("http://worker", "hash")
    first.cancel_requested.set()
    assert transfer_state.another_generation_needs_model(first)
    second.cancel_requested.set()
    assert not transfer_state.another_generation_needs_model(first)
    transfer_state.unregister_model_transfer(first_id)
    transfer_state.unregister_model_transfer(second_id)


def test_other_generation_keeps_shared_preparation_alive(remote_sender_transfer_registry):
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
@pytest.mark.parametrize("shared", [False, True])
def test_native_queue_cancellation_respects_worker_install_ownership(
    remote_sender_transfer_registry, monkeypatch, tmp_path, directory, deleted, shared
):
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
    clock = [0.0]

    def sleep(seconds):
        clock[0] += 20 * seconds

    monkeypatch.setattr(nodes, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(sender, "resolve_local_model_file", lambda *_: model)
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

    monkeypatch.setattr(sender, "TemporaryModelServer", TempServer)
    monkeypatch.setattr(receiver, "TemporaryDirectoryModelServer", TempDirectoryServer)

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
            if shared and self.deleted:
                if self.polls < 5:
                    return {"status": "downloading", "source_needed": True}
                return {"status": "completed"}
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
            timeout_seconds=120,
        )

    if shared:
        # A source owner must not exit on the ordinary 30-second cancellation deadline.
        assert client.polls == 5
        assert clock[0] > 30
    else:
        assert client.polls == 2
    path = "/api/v1/remote_workers/diffusers/install/14"
    assert client.deleted == [("DELETE", path)]
    assert events.call_args.kwargs["phase"] == "cancelled"
    assert events.call_count >= 2
    attempt_ids = {call.kwargs["transfer_attempt_id"] for call in events.call_args_list}
    assert len(attempt_ids) == 1
    assert len(next(iter(attempt_ids))) == 32
    assert transfer_state._TRANSFER_TASKS == {}


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("stage", ["enqueue", "poll", "terminal_rejection", "untrusted_rejection"])
def test_transfer_failure_redacts_token(remote_sender_transfer_registry, monkeypatch, tmp_path, directory, stage):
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
    monkeypatch.setattr(sender, "resolve_local_model_file", lambda *_: model)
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

    monkeypatch.setattr(sender, "TemporaryModelServer", Server)
    monkeypatch.setattr(receiver, "TemporaryDirectoryModelServer", DirectoryServer)
    client = Mock(config=SimpleNamespace(base_url="http://worker"))
    install = client.install_model_transfer
    poll = client.get_model_transfer_job
    if stage == "enqueue":
        install.side_effect = nodes.RemoteInvokeError(detail)
    elif stage == "terminal_rejection":
        install.side_effect = RemoteModelUnavailableError(detail)
    elif stage == "untrusted_rejection":
        detail += (
            "; Authorization: Bearer synthetic-bearer; password=synthetic-password; http://primary/other-capability"
        )
        real_client = RemoteInvokeClient(RemoteConfig(base_url="http://worker"))
        monkeypatch.setattr(real_client, "_ensure_auth_mode", Mock())
        error = urllib.error.HTTPError(
            real_client.config.base_url, 422, detail, {}, io.BytesIO(json.dumps({"detail": detail}).encode())
        )
        monkeypatch.setattr(real_client, "_request_raw", Mock(side_effect=error))
        install.side_effect = real_client.install_model_transfer
    else:
        install.return_value = {"id": 14, "status": "downloading"}
        poll.return_value = {"status": "error", "error": detail}

    terminal = stage in {"terminal_rejection", "untrusted_rejection"}
    expected_error = RemoteModelUnavailableError if terminal else nodes.RemoteInvokeError
    expected_message = "HTTP 422" if stage == "untrusted_rejection" else "HTTP 403"
    with pytest.raises(expected_error, match=expected_message) as caught:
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
    assert all(token not in error and expected_message in error for error in errors)
    if stage == "untrusted_rejection":
        assert str(caught.value) == "Model transfer rejected (HTTP 422)."
        assert errors == [str(caught.value)]
        for secret in ("synthetic-bearer", "synthetic-password", "other-capability"):
            assert secret not in str(caught.value)
            assert secret not in str(context.logger.mock_calls)
            assert all(secret not in error for error in errors)
    assert progress.call_count >= 2
    attempt_ids = {call.kwargs["transfer_attempt_id"] for call in progress.call_args_list}
    assert len(attempt_ids) == 1
    assert len(next(iter(attempt_ids))) == 32
    assert transfer_state._TRANSFER_TASKS == {}
    client.cancel_model_transfer.assert_not_called()


@pytest.mark.parametrize("failure", ["poll", "timeout", "cleanup", "source-recovered", "source-timeout"])
def test_abandoned_transfer_releases_only_its_request(
    remote_sender_transfer_registry, remote_receiver_job_registry, monkeypatch, tmp_path, failure
):
    source = tmp_path / "model.safetensors"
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
    clock = [0.0]

    def sleep(_seconds):
        clock[0] += _seconds if failure == "source-recovered" else 61

    monkeypatch.setattr(nodes, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(sender, "resolve_local_model_file", lambda *_: model)
    monkeypatch.setattr(nodes, "_find_compatible_remote_model", lambda *_: None)
    monkeypatch.setattr(nodes, "_emit_model_transfer_progress", Mock())

    server_open = False

    class Server:
        def __init__(self, **kwargs):
            self.url = url

        def __enter__(self):
            nonlocal server_open
            server_open = True
            return self

        def __exit__(self, *_args):
            nonlocal server_open
            server_open = False

        def manifest(self, **_kwargs):
            return {"base_url": self.url}

    monkeypatch.setattr(sender, "TemporaryModelServer", Server)
    # The receiver has one physical download and two independent primary requests.
    source_id, follower_id = 1, 2
    event = threading.Event()
    receiver._JOBS.update(
        {
            source_id: {"id": source_id, "status": "downloading"},
            follower_id: {"_source_id": source_id},
        }
    )
    receiver._ACTIVE_HASHES["hash"] = source_id
    receiver._CANCEL_EVENTS[source_id] = event
    client = Mock(config=SimpleNamespace(base_url="http://worker"))
    source_request = failure.startswith("source-")
    request_id = source_id if source_request else follower_id
    client.install_model_transfer.return_value = receiver.get_directory_install_job(request_id)
    if failure == "source-recovered":
        error = nodes.RemoteInvokeError("Temporary poll failure")
        error.__cause__ = OSError("connection interrupted")

        def poll(_job_id):
            assert server_open
            if client.get_model_transfer_job.call_count == 1:
                raise error
            with receiver._JOB_LOCK:
                receiver._JOBS[source_id].update(status="completed", model_key="installed")
                receiver._finish_job_locked(source_id, "hash")
            return receiver.get_directory_install_job(source_id)

        client.get_model_transfer_job.side_effect = poll
        monkeypatch.setattr(
            nodes,
            "_find_compatible_remote_model",
            lambda *_: {"key": "installed"} if client.get_model_transfer_job.call_count >= 2 else None,
        )
    elif failure in {"timeout", "source-timeout"}:
        client.get_model_transfer_job.side_effect = receiver.get_directory_install_job
        expected = "timed out"
    else:
        client.get_model_transfer_job.side_effect = nodes.RemoteInvokeError("Poll failed")
        expected = "Poll failed"
    if failure == "cleanup":
        client.cancel_model_transfer.side_effect = RuntimeError(f"Cancellation failed for {url}")
    else:
        client.cancel_model_transfer.side_effect = receiver.cancel_directory_install_job

    def transfer():
        nodes._transfer_missing_model_to_remote(
            context=context,
            invocation=object(),
            remote_client=client,
            remote_index=2,
            identifier={"key": "key"},
            transfer_host="",
            timeout_seconds=60,
        )

    if failure == "source-recovered":
        transfer()
        assert client.get_model_transfer_job.call_count == 2
        assert not server_open
        client.cancel_model_transfer.assert_not_called()
        assert receiver.get_directory_install_job(follower_id)["status"] == "completed"
        assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
        assert transfer_state._TRANSFER_TASKS == {}
        return

    with pytest.raises(nodes.RemoteInvokeError, match=expected):
        transfer()

    client.cancel_model_transfer.assert_called_once_with(request_id)
    assert receiver.get_directory_install_job(source_id)["status"] == "downloading"
    assert not event.is_set()
    assert transfer_state._TRANSFER_TASKS == {}
    if failure == "source-timeout":
        # The expired source cannot keep serving indefinitely. The receiver's
        # ordinary download failure path publishes an error to all dependents.
        assert not server_open
        assert receiver.get_directory_install_job(source_id)["source_needed"] is True
        monkeypatch.setattr(receiver, "_transfer_destination", lambda *_: SimpleNamespace(base_url=url))
        monkeypatch.setattr(receiver, "_directory_download_session", Mock())
        monkeypatch.setattr(receiver, "_download_file", Mock(side_effect=RuntimeError("Download failed")))
        services = SimpleNamespace(configuration=SimpleNamespace(models_path=tmp_path), logger=Mock())
        manifest = (url, "model", "hash", [receiver.DirectoryFile("model.safetensors", 7, "hash")], 7)
        receiver._run_install(source_id, manifest, services, kind="file")
        assert receiver.get_directory_install_job(follower_id)["status"] == "error"
        assert "Download failed" in receiver.get_directory_install_job(follower_id)["error"]
        assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    elif failure == "cleanup":
        assert token not in str(context.logger.mock_calls)
        assert "Cancellation failed" in str(context.logger.warning.call_args)
    else:
        assert receiver.get_directory_install_job(follower_id)["status"] == "cancelled"
        receiver.cancel_directory_install_job(source_id)
        assert event.is_set()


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


@pytest.mark.parametrize("kind", ["file", "directory"])
@pytest.mark.parametrize("cancel_order", ["follower", "source", "both"])
def test_independent_primaries_cancel_only_their_own_transfer_request(
    remote_receiver_job_registry, monkeypatch, tmp_path, kind, cancel_order
):
    downloading = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    sources = []
    installer = Mock()
    installer.wait_for_job.return_value = SimpleNamespace(
        status="completed", config_out=SimpleNamespace(hash="hash", key="installed-model")
    )
    services = SimpleNamespace(
        configuration=SimpleNamespace(
            models_path=tmp_path,
            remote_workers_enabled=True,
            remote_worker_auto_transfer_enabled=True,
            remote_worker_allowed_transfer_hosts=["192.168.1.10", "192.168.1.11"],
            remote_worker_hostname_addresses={},
            remote_worker_security_mode="restricted",
        ),
        model_manager=SimpleNamespace(install=installer),
        logger=Mock(),
    )
    monkeypatch.setattr(receiver.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * 1024**4))
    monkeypatch.setattr(receiver, "_directory_download_session", lambda _: Mock())

    def download(base_url, file, dest, job_id, completed_bytes, *, session):
        sources.append(base_url)
        downloading.set()
        if not release.wait(5):
            raise TimeoutError("Test did not release the download")
        dest.write_bytes(b"model")

    run_install = receiver._run_install

    def run_and_signal(*args, **kwargs):
        try:
            run_install(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(receiver, "_download_file", download)
    monkeypatch.setattr(receiver, "_run_install", run_and_signal)

    def manifest(host, token):
        return {
            "kind": kind,
            "base_url": f"http://{host}:49152/" + token * 43,
            "name": "model",
            "model_hash": "hash",
            "files": [{"path": "model.safetensors", "size": 5, "sha256": "a" * 64}],
        }

    source = receiver.start_directory_install(manifest("192.168.1.10", "A"), services)
    source_id = source["id"]
    try:
        assert downloading.wait(5)
        follower = receiver.start_directory_install(manifest("192.168.1.11", "B"), services)
        follower_id = follower["id"]
        assert follower_id != source_id
        assert follower["status"] == "downloading"
        if cancel_order in {"source", "both"}:
            result = receiver.cancel_directory_install_job(source_id)
            assert result["source_needed"] is True
            assert receiver.get_directory_install_job(follower_id)["status"] == "downloading"
        if cancel_order in {"follower", "both"}:
            result = receiver.cancel_directory_install_job(follower_id)
            assert result["status"] == "cancelled"
            assert receiver.cancel_directory_install_job(follower_id) == result
        assert receiver._CANCEL_EVENTS[source_id].is_set() == (cancel_order == "both")
    finally:
        release.set()
        assert finished.wait(5)

    assert len(sources) == 1
    assert "192.168.1.10" in sources[0]
    assert not receiver._ACTIVE_HASHES and not receiver._CANCEL_EVENTS
    source = receiver.get_directory_install_job(source_id)
    follower = receiver.get_directory_install_job(follower_id)
    assert source["status"] == ("cancelled" if cancel_order == "both" else "completed")
    assert follower["status"] == ("completed" if cancel_order == "source" else "cancelled")
    assert "source_needed" not in source
    assert not any(key.startswith("_") for key in source | follower)
    if cancel_order == "both":
        installer.heuristic_import.assert_not_called()
    else:
        installer.heuristic_import.assert_called_once()
        assert source["model_key"] == "installed-model"
        if cancel_order == "source":
            assert follower["model_key"] == "installed-model"
