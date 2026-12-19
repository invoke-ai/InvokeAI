import os
import socket
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer, model_transfer


@pytest.fixture(params=[False, True], ids=["file", "directory"])
def transfer(tmp_path, request):
    root = tmp_path / "source"
    root.mkdir()
    folder = root / "nested"
    folder.mkdir()
    file = folder / "weights.safetensors"
    file.write_bytes(b"0123456789")
    if request.param:
        server = diffusers_transfer.TemporaryDirectoryModelServer(root, "http://127.0.0.1:9090", "127.0.0.1")
    else:
        server = model_transfer.TemporaryModelServer(
            model_transfer.LocalModelFile(file, "Model", "hash"), "http://127.0.0.1:9090", "127.0.0.1"
        )
    with server:
        url = server.url + "/nested/weights.safetensors" if request.param else server.url
        yield server, url, file


@pytest.fixture
def opener():
    return build_opener(ProxyHandler({}))


def test_range_and_head_still_work(transfer, opener):
    _, url, _ = transfer
    with opener.open(Request(url, method="HEAD"), timeout=3) as response:
        assert response.headers["Content-Length"] == "10"
        assert response.read() == b""
    with opener.open(Request(url, headers={"Range": "bytes=3-5"}), timeout=3) as response:
        assert response.status == 206
        assert response.read() == b"345"
    with pytest.raises(HTTPError) as error:
        opener.open(url + "wrong", timeout=3)
    assert error.value.code == 404
    error.value.close()


def test_replaced_file_cannot_be_served(transfer, opener):
    _, url, file = transfer
    file.rename(file.with_suffix(".original"))
    file.write_bytes(b"ABCDEFGHIJ")
    for method in ("GET", "HEAD"):
        with pytest.raises(HTTPError) as error:
            opener.open(Request(url, method=method), timeout=3)
        assert error.value.code == 404
        error.value.close()


def test_replacement_between_snapshot_and_open_is_rejected(transfer, opener, monkeypatch):
    _, url, file = transfer
    real_open = os.open
    replaced = False

    def racing_open(path, flags, *args, **kwargs):
        nonlocal replaced
        if Path(path) == file and not replaced:
            replaced = True
            file.rename(file.with_suffix(".original"))
            file.write_bytes(b"ABCDEFGHIJ")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(model_transfer.os, "open", racing_open)
    with pytest.raises(HTTPError) as error:
        opener.open(url, timeout=3)
    assert replaced
    assert error.value.code == 404
    error.value.close()


def test_modified_file_cannot_be_served(transfer, opener):
    _, url, file = transfer
    old = file.stat()
    file.write_bytes(b"ABCDEFGHIJ")
    os.utime(file, ns=(old.st_atime_ns, old.st_mtime_ns + 2_000_000_000))
    with pytest.raises(HTTPError) as error:
        opener.open(url, timeout=3)
    assert error.value.code == 404
    error.value.close()


def test_parent_symlink_substitution_is_rejected(transfer, opener):
    _, url, file = transfer
    original = file.parent
    moved = original.with_name("moved")
    original.rename(moved)
    try:
        original.symlink_to(moved, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlink creation unavailable")
    with pytest.raises(HTTPError) as error:
        opener.open(url, timeout=3)
    assert error.value.code == 404
    error.value.close()


def test_connection_limit_and_shutdown(transfer):
    server, url, _ = transfer
    httpd = server._server
    parsed = urlsplit(url)
    address = (parsed.hostname, parsed.port)
    clients = []
    try:
        for _ in range(httpd.max_connections):
            connection = socket.create_connection(address, timeout=3)
            clients.append(connection)
            connection.sendall(b"GET / HTTP/1.1\r\n")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with httpd._connections_lock:
                if len(httpd._connections) == httpd.max_connections:
                    break
            time.sleep(0.01)
        else:
            pytest.fail("Expected bounded active handlers")
        with socket.create_connection(address, timeout=3) as extra:
            try:
                assert extra.recv(1) == b""
            except ConnectionResetError:
                pass
        server.__exit__(None, None, None)
        for connection in clients:
            try:
                assert connection.recv(1) == b""
            except ConnectionResetError:
                pass
        with pytest.raises(OSError):
            socket.create_connection(address, timeout=1)
    finally:
        for connection in clients:
            connection.close()


@pytest.mark.parametrize("directory", [False, True])
def test_thread_start_failure_closes_bound_server(tmp_path, monkeypatch, directory):
    from unittest.mock import Mock

    source = tmp_path / "source"
    source.mkdir()
    file = source / "model.safetensors"
    file.write_bytes(b"model")
    if directory:
        module = diffusers_transfer
        transfer = module.TemporaryDirectoryModelServer(source, "http://worker", "127.0.0.1")
    else:
        module = model_transfer
        transfer = module.TemporaryModelServer(
            model_transfer.LocalModelFile(file, "Model", "hash"), "http://worker", "127.0.0.1"
        )
    server = Mock()
    thread = Mock()
    thread.return_value.start.side_effect = RuntimeError("thread start failed")
    monkeypatch.setattr(module, "_bind_transfer_server", lambda _: server)
    monkeypatch.setattr(module.threading, "Thread", thread)
    with pytest.raises(RuntimeError, match="thread start failed"):
        transfer.__enter__()
    server.server_close.assert_called_once_with()
    assert transfer._server is None and transfer._thread is None


@pytest.mark.parametrize("platform", ["nt", "posix"])
def test_identity_uses_platform_stable_timestamp(monkeypatch, platform):
    from types import SimpleNamespace

    monkeypatch.setattr(model_transfer, "os", SimpleNamespace(name=platform))

    metadata = {
        "st_mode": 0o100600,
        "st_dev": 100,
        "st_ino": 200,
        "st_size": 4096,
        "st_mtime_ns": 300,
        "st_ctime_ns": 400,
        "st_birthtime_ns": 500,
    }

    expected = model_transfer._identity(SimpleNamespace(**metadata))

    changed_ctime = model_transfer._identity(SimpleNamespace(**(metadata | {"st_ctime_ns": 401})))

    assert (changed_ctime == expected) == (platform == "nt")

    fields = ["st_dev", "st_ino", "st_size", "st_mtime_ns"]
    if platform == "nt":
        fields.append("st_birthtime_ns")

    for field in fields:
        changed = model_transfer._identity(SimpleNamespace(**(metadata | {field: metadata[field] + 1})))
        assert changed != expected


@pytest.fixture(autouse=True)
def _enable_remote_worker_sender_for_existing_tests(monkeypatch):
    from invokeai.app.services.config import config_default

    config = config_default.DefaultInvokeAIAppConfig(
        remote_worker_auto_transfer_enabled=True, remote_workers_enabled=True
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)
