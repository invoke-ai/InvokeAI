from __future__ import annotations

import errno
import hashlib
import ipaddress
import mimetypes
import os
import secrets
import socket
import stat
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO


class ModelTransferError(RuntimeError):
    """Raised when a local model cannot be exposed safely to a remote worker."""


def redact_transfer_error(message: str, transfer_url: str) -> str:
    """Remove the transfer URL's secret path segment from an error message."""
    token = urllib.parse.urlsplit(transfer_url).path.lstrip("/").split("/", 1)[0]
    return message.replace(token, "[redacted]") if token else message


@dataclass(frozen=True)
class LocalModelFile:
    path: Path
    name: str
    hash: str


def model_layout_signature(path: Path) -> tuple[str, str]:
    """Return the model kind and a directory layout signature independent of its absolute path.

    The directory signature hashes sorted relative file paths, not file contents.
    It supplements the model hash by detecting differences in file layout.
    """
    if path.is_file():
        return "file", ""
    if not path.is_dir():
        raise ModelTransferError(f"Model path is not a file or directory: {path}")

    digest = hashlib.sha256()
    for child in sorted((entry for entry in path.rglob("*") if entry.is_file()), key=lambda entry: entry.as_posix()):
        relative = child.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
    return "directory", digest.hexdigest()


def _check_submitted_model_hash(identifier: dict[str, Any], model_hash: str) -> None:
    submitted = str(identifier.get("hash") or "").strip()
    if submitted and submitted != model_hash:
        raise ModelTransferError(
            "Submitted model hash does not match the registered local model. "
            "Refresh the model selection before invoking again."
        )


def resolve_local_model_file(services: Any, identifier: dict[str, Any]) -> LocalModelFile:
    """Resolve a graph model identifier to a file or directory on this InvokeAI install."""
    key = str(identifier.get("key") or "").strip()
    if not key:
        raise ModelTransferError("Model identifier has no local model key")

    try:
        config = services.model_manager.store.get_model(key)
    except Exception as exc:
        raise ModelTransferError(f"Could not read local model record {key}: {exc}") from exc

    config_path = getattr(config, "path", None)
    if not config_path:
        raise ModelTransferError(
            f"Local model '{getattr(config, 'name', identifier.get('name', key))}' has no filesystem path"
        )

    model_path = Path(str(config_path))
    if not model_path.is_absolute():
        model_path = Path(services.configuration.models_path) / model_path
    model_path = model_path.resolve()

    if not model_path.exists():
        raise ModelTransferError(f"Local model file does not exist: {model_path}")
    if not model_path.is_file() and not model_path.is_dir():
        raise ModelTransferError(f"Local model path is not a file or directory: {model_path}")

    model_hash = str(getattr(config, "hash", "") or "").strip()
    if not model_hash:
        raise ModelTransferError(
            f"Local model '{getattr(config, 'name', model_path.name)}' has no recorded model hash; "
            "cannot verify a remote transfer safely"
        )

    _check_submitted_model_hash(identifier, model_hash)
    return LocalModelFile(
        path=model_path,
        name=str(getattr(config, "name", None) or identifier.get("name") or model_path.stem),
        hash=model_hash,
    )


def enrich_model_identifier_hashes(graph: dict[str, Any], services: Any) -> int:
    """Fill missing hashes and reject conflicts with available local model records."""
    changed = 0

    def visit(value: Any) -> None:
        nonlocal changed
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        if not isinstance(value, dict):
            return

        if all(field in value for field in ("key", "name", "base", "type")):
            key = str(value.get("key") or "")
            if key:
                try:
                    config = services.model_manager.store.get_model(key)
                except Exception:
                    # Preserve existing handling of unavailable local records.
                    # The transfer resolver still requires a registered model.
                    pass
                else:
                    model_hash = str(getattr(config, "hash", "") or "").strip()
                    _check_submitted_model_hash(value, model_hash)
                    if model_hash and not str(value.get("hash") or "").strip():
                        value["hash"] = model_hash
                        changed += 1

        for item in value.values():
            visit(item)

    visit(graph.get("nodes"))
    return changed


def _require_transfer_server_enabled() -> None:
    """Reject disabled transfers before model exposure or network access."""
    from invokeai.app.services.config.config_default import get_config
    from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, require_remote_model_transfer_enabled

    try:
        require_remote_model_transfer_enabled(get_config())
    except RemoteWorkerPolicyError as exc:
        raise ModelTransferError(str(exc)) from exc


def _route_local_ip(remote_url: str) -> str:
    """Resolve once and determine the IPv4 route only to an authorized worker."""
    from invokeai.app.services.config.config_default import get_config
    from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, WorkerDestinationPolicy

    _require_transfer_server_enabled()
    config = get_config()
    try:
        destination = WorkerDestinationPolicy(
            config.remote_worker_allowed_urls,
            config.remote_worker_hostname_addresses,
            mode=config.remote_worker_security_mode,
        ).authorize(remote_url)
        answers = socket.getaddrinfo(destination.host, destination.port, socket.AF_INET, socket.SOCK_DGRAM)
        targets = []
        for family, _, _, _, sockaddr in answers:
            destination.check_peer(sockaddr[0], sockaddr[1])
            if family != socket.AF_INET:
                raise RemoteWorkerPolicyError("Invalid IPv4 model transfer route.")
            targets.append((str(ipaddress.IPv4Address(sockaddr[0])), destination.port))
        if not targets:
            raise ModelTransferError("No authorized IPv4 route to Remote Worker.")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(targets[0])
            local_ip = ipaddress.IPv4Address(sock.getsockname()[0])
        if (
            local_ip.is_loopback
            or local_ip.is_unspecified
            or local_ip.is_link_local
            or local_ip.is_multicast
            or local_ip.is_reserved
        ):
            raise ModelTransferError(
                "Automatic LAN detection failed. Ask the administrator to configure Model Transfer Host."
            )
        return str(local_ip)
    except (OSError, ValueError) as exc:
        raise ModelTransferError("Could not determine an authorized IPv4 model transfer route.") from exc


@dataclass(frozen=True)
class TransferFileIdentity:
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


def _reject_link(info: os.stat_result) -> None:
    # Windows junctions and other reparse points are not necessarily symlinks.
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ModelTransferError("Model transfer path contains a symlink or reparse point")


def _identity(info: os.stat_result) -> TransferFileIdentity:
    if not stat.S_ISREG(info.st_mode) or not info.st_ino:
        raise ModelTransferError("Model transfer requires a regular file with a stable identity")
    # Windows path and descriptor stat calls can report different ctime
    # values for the same unchanged file. Use its stable creation timestamp
    # instead, while retaining metadata change detection on POSIX.
    identity_time_ns = info.st_birthtime_ns if os.name == "nt" else info.st_ctime_ns
    return TransferFileIdentity(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, identity_time_ns)


def _snapshot_transfer_file(path: Path) -> TransferFileIdentity:
    """Record an eligible file identity, including checks of its parent paths."""
    path = path.absolute()
    for parent in reversed(path.parents):
        info = parent.lstat()
        _reject_link(info)
        if not stat.S_ISDIR(info.st_mode):
            raise ModelTransferError("Invalid model transfer parent directory")
    info = path.lstat()
    _reject_link(info)
    return _identity(info)


def _open_transfer_file(path: Path, expected: TransferFileIdentity) -> BinaryIO:
    """Verify the opened descriptor, not merely the path used to open it."""
    if _snapshot_transfer_file(path) != expected:
        raise ModelTransferError("Model transfer file changed after inventory")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if _identity(os.fstat(fd)) != expected or _snapshot_transfer_file(path) != expected:
            raise ModelTransferError("Model transfer file changed while opening")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


class _TransferHTTPServer(ThreadingHTTPServer):
    """Bound handler threads and revoke accepted sockets when the context closes."""

    daemon_threads = True
    request_queue_size = 8
    max_connections = 4
    connection_timeout = 30.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._closing = False
        super().__init__(*args, **kwargs)

    def get_request(self):
        request, address = super().get_request()
        try:
            request.settimeout(self.connection_timeout)
        except BaseException:
            request.close()
            raise
        return request, address

    def process_request(self, request, client_address):
        with self._connections_lock:
            accepted = not self._closing and len(self._connections) < self.max_connections
            if accepted:
                self._connections.add(request)
        if not accepted:
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._connections_lock:
                self._connections.discard(request)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connections_lock:
                self._connections.discard(request)

    def _stop_connections(self) -> None:
        with self._connections_lock:
            self._closing = True
            connections = tuple(self._connections)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def shutdown(self) -> None:
        self._stop_connections()
        super().shutdown()

    def server_close(self) -> None:
        self._stop_connections()
        super().server_close()

    def handle_error(self, request, client_address):
        # Do not expose secret URLs, request content or filesystem paths in tracebacks.
        return


def _bind_transfer_server(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    """Bind within the receiver's temporary transfer port range on every platform."""
    from invokeai.app.util.remote_worker_security import TRANSFER_PORT_MAX, TRANSFER_PORT_MIN

    last_error = None
    for _ in range(32):
        port = TRANSFER_PORT_MIN + secrets.randbelow(TRANSFER_PORT_MAX - TRANSFER_PORT_MIN + 1)
        try:
            return _TransferHTTPServer(("0.0.0.0", port), handler)
        except OSError as exc:
            if exc.errno not in {errno.EADDRINUSE, errno.EACCES} and getattr(exc, "winerror", None) not in {
                10013,
                10048,
            }:
                raise
            last_error = exc
    raise ModelTransferError("Could not bind a temporary model transfer port.") from last_error


class TemporaryModelServer:
    """Serve exactly one model file on a random-token URL for the life of this context."""

    def __init__(self, model: LocalModelFile, remote_url: str, advertise_host: str = "") -> None:
        self.model = model
        self._identity: TransferFileIdentity | None = None
        self.remote_url = remote_url
        self.advertise_host = advertise_host.strip()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        token = secrets.token_urlsafe(32)
        self._request_path = f"/{token}/{urllib.parse.quote(model.path.name, safe='')}"
        self.url = ""

    def __enter__(self) -> "TemporaryModelServer":
        _require_transfer_server_enabled()
        file_path = self.model.path
        identity = _snapshot_transfer_file(file_path)
        self._identity = identity
        request_path = self._request_path
        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"

        class Handler(BaseHTTPRequestHandler):
            server_version = "InvokeAIRemoteWorkerModelTransfer/0.10"

            def log_message(self, _format: str, *args: Any) -> None:
                return

            def _match(self) -> bool:
                return urllib.parse.urlsplit(self.path).path == request_path

            def _range(self, size: int) -> tuple[int, int] | None:
                header = self.headers.get("Range", "").strip()
                if not header:
                    return None
                if not header.startswith("bytes=") or "," in header:
                    return None
                value = header[6:]
                start_text, _, end_text = value.partition("-")
                try:
                    if start_text:
                        start = int(start_text)
                        end = int(end_text) if end_text else size - 1
                    else:
                        suffix = int(end_text)
                        start = max(0, size - suffix)
                        end = size - 1
                except ValueError:
                    return None
                if start < 0 or start >= size or end < start:
                    return None
                return start, min(end, size - 1)

            def _send_headers(self, size: int) -> tuple[int, int] | None:
                byte_range = self._range(size)
                if self.headers.get("Range") and byte_range is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return None
                if byte_range is None:
                    start, end = 0, size - 1
                    self.send_response(200)
                else:
                    start, end = byte_range
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(max(0, end - start + 1)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-store")
                self.send_header(
                    "Content-Disposition", "attachment; filename*=UTF-8''" + urllib.parse.quote(file_path.name, safe="")
                )
                self.end_headers()
                return start, end

            def _serve(self, send_body: bool) -> None:
                if not self._match():
                    self.send_error(404)
                    return
                try:
                    stream = _open_transfer_file(file_path, identity)
                except (OSError, ModelTransferError):
                    self.send_error(404)
                    return
                with stream:
                    selected = self._send_headers(identity.size)
                    if selected is None or not send_body:
                        return
                    start, end = selected
                    remaining = end - start + 1
                    stream.seek(start)
                    while remaining > 0:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except OSError:
                            break
                        remaining -= len(chunk)

            def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                self._serve(False)

            def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                self._serve(True)

        host = self.advertise_host or _route_local_ip(self.remote_url)
        if "://" in host:
            host = urllib.parse.urlsplit(host).hostname or host
        host = host.strip("[]")
        server = _bind_transfer_server(Handler)
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever,
            name="invokeai-remote-worker-model-transfer",
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            server.server_close()
            self._server = None
            self._thread = None
            raise

        self.url = f"http://{host}:{server.server_port}{self._request_path}"
        return self

    def manifest(self, *, should_cancel: Callable[[], bool] | None = None) -> dict[str, Any]:
        """Describe exactly the file exposed by this token, with a streaming digest."""
        if not self.url or self._server is None or self._identity is None:
            raise ModelTransferError("Model transfer server is not running")
        digest = hashlib.sha256()
        size = 0
        with _open_transfer_file(self.model.path, self._identity) as source:
            while True:
                if should_cancel is not None and should_cancel():
                    raise ModelTransferError("Model file preparation cancelled")
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                digest.update(chunk)
            if _identity(os.fstat(source.fileno())) != self._identity:
                raise ModelTransferError("Model transfer file changed during preparation")
        return {
            "kind": "file",
            "base_url": self.url.rsplit("/", 1)[0],
            "name": self.model.name,
            "model_hash": self.model.hash,
            "files": [{"path": self.model.path.name, "size": size, "sha256": digest.hexdigest()}],
        }

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._server = None
        self._thread = None
