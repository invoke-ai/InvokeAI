"""Authenticated, manifest-based LAN transfer of local model directories.

The primary serves files from a short-lived, random-token HTTP endpoint. The
remote InvokeAI process stages and verifies every file before asking its normal
model installer to register the directory.
"""

from __future__ import annotations

import hashlib
import http.client
import mimetypes
import os
import secrets
import shutil
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, OpenerDirector, ProxyHandler, Request, build_opener

from invokeai.app.invocations.remote_worker.errors import is_transient_transport_error
from invokeai.app.invocations.remote_worker.model_transfer import (
    ModelTransferError,
    TransferFileIdentity,
    _bind_transfer_server,
    _identity,
    _open_transfer_file,
    _reject_link,
    _route_local_ip,
    _snapshot_transfer_file,
    redact_transfer_error,
)
from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, TransferSourcePolicy, WorkerDestination
from invokeai.app.util.remote_worker_transport import ApprovedHTTPHandler, ApprovedHTTPSHandler

_MAX_FILES = 8192
_MAX_BYTES = 2 * 1024**4
# Keep some free space for filesystem overhead and unrelated server activity.
_MIN_FREE_BYTES = 1024**3
_CHUNK = 1024 * 1024
_JOB_LOCK = threading.Lock()
_JOBS: dict[int, dict[str, Any]] = {}
_CANCEL_EVENTS: dict[int, threading.Event] = {}
_ACTIVE_HASHES: dict[str, int] = {}
# Handles are opaque integers, not queue item IDs. A fresh 95-bit random
# namespace on receiver startup separates this process from earlier receivers,
# including legacy small sequential IDs. The low 32 bits never repeat within
# this namespace, even after terminal job records have been evicted.
_JOB_ID_NAMESPACE = (1 << 95) | secrets.randbits(95)
_JOB_ID_SEQUENCE_LIMIT = 1 << 32
_NEXT_JOB_ID = 0
_MAX_JOB_RECORDS = 256
_TERMINAL_JOB_RETENTION_SECONDS = 120.0


def _sha256_file(
    path: Path,
    should_cancel: Callable[[], bool] | None = None,
    *,
    identity: TransferFileIdentity | None = None,
) -> str:
    digest = hashlib.sha256()
    with _open_transfer_file(path, identity) if identity is not None else path.open("rb") as handle:
        while True:
            if should_cancel is not None and should_cancel():
                raise ModelTransferError("Model directory preparation cancelled")
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
        if identity is not None and _identity(os.fstat(handle.fileno())) != identity:
            raise ModelTransferError("Model transfer file changed during preparation")
    return digest.hexdigest()


def _safe_path(text: str) -> PurePosixPath:
    if not text or len(text) > 1024 or "\\" in text or ":" in text or "\x00" in text:
        raise ValueError("Invalid model file path")
    if any(ord(char) < 32 for char in text):
        raise ValueError("Control character in model file path")
    if any(char in text for char in '<>"|?*') or any(PureWindowsPath(part).is_reserved() for part in text.split("/")):
        raise ValueError("Unsafe model file path")
    path = PurePosixPath(text)
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} or part.endswith((" ", ".")) for part in text.split("/"))
        or path.as_posix() != text
    ):
        raise ValueError("Unsafe model file path")
    return path


@dataclass(frozen=True)
class DirectoryFile:
    path: str
    size: int
    sha256: str
    identity: TransferFileIdentity | None = field(default=None, repr=False, compare=False)


def inventory_directory(
    root: Path,
    should_cancel: Callable[[], bool] | None = None,
) -> list[DirectoryFile]:
    """Inventory only regular files, refusing symlinks and case-fold collisions."""
    if root.is_symlink() or not root.is_dir():
        raise ModelTransferError("Source must be a real model directory")
    _reject_link(root.lstat())
    children: list[Path] = []
    for child in root.rglob("*"):
        if should_cancel is not None and should_cancel():
            raise ModelTransferError("Model directory preparation cancelled")
        children.append(child)
    children.sort()

    files: list[DirectoryFile] = []
    total = 0
    names: set[str] = set()
    for child in children:
        if should_cancel is not None and should_cancel():
            raise ModelTransferError("Model directory preparation cancelled")
        _reject_link(child.lstat())
        if child.is_symlink():
            raise ModelTransferError(f"Model contains a symlink: {child}")
        if child.is_dir():
            continue
        if not child.is_file():
            raise ModelTransferError(f"Model contains a non-file entry: {child}")
        relative = child.relative_to(root).as_posix()
        try:
            _safe_path(relative)
        except ValueError as exc:
            raise ModelTransferError(f"Unsafe model path: {relative}") from exc
        folded = relative.casefold()
        if folded in names:
            raise ModelTransferError(f"Case-insensitive duplicate model file: {relative}")
        names.add(folded)
        identity = _snapshot_transfer_file(child)
        size = identity.size
        total += size
        if len(files) >= _MAX_FILES or total > _MAX_BYTES:
            raise ModelTransferError("Model directory exceeds transfer limits")
        files.append(DirectoryFile(relative, size, _sha256_file(child, should_cancel, identity=identity), identity))
    if not files:
        raise ModelTransferError("Model directory has no files")
    return files


# Match the filename/configuration signals accepted by InvokeAI's model probe.
# This is an early, deliberately conservative diagnostic, not a replacement for
# the model installer: a file passing this check may still be invalid or incomplete.
_MODEL_WEIGHT_SUFFIXES = frozenset({".bin", ".ckpt", ".gguf", ".onnx", ".pt", ".pth", ".safetensors"})
_MODEL_CONFIG_NAMES = frozenset({"config.json", "model_index.json", "modular_model_index.json"})


def _validate_transferable_model_files(files: list[DirectoryFile]) -> None:
    """Require at least one non-empty weight or supported configuration file."""
    if any(
        file.size > 0
        and (
            PurePosixPath(file.path).suffix.lower() in _MODEL_WEIGHT_SUFFIXES
            or PurePosixPath(file.path).name.lower() in _MODEL_CONFIG_NAMES
        )
        for file in files
    ):
        return
    raise ModelTransferError(
        "Local model directory appears incomplete: no non-empty model weights or supported model "
        "configuration files were found, including in subdirectories. Repair or reinstall the model "
        "on the primary InvokeAI instance before retrying remote transfer."
    )


class TemporaryDirectoryModelServer:
    """Expose only inventoried files at unguessable URLs for a transfer's lifetime."""

    def __init__(
        self,
        path: Path,
        remote_url: str,
        advertise_host: str = "",
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.path = path
        self.remote_url = remote_url
        self.advertise_host = advertise_host.strip()
        self.should_cancel = should_cancel
        self.files: list[DirectoryFile] = []
        self.url = ""
        self._token = secrets.token_urlsafe(32)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "TemporaryDirectoryModelServer":
        from invokeai.app.invocations.remote_worker.model_transfer import _require_transfer_server_enabled

        _require_transfer_server_enabled()
        self.files = inventory_directory(self.path, self.should_cancel)
        _validate_transferable_model_files(self.files)
        file_paths = {
            f"/{self._token}/{urllib.parse.quote(item.path, safe='/')}": (self.path / item.path, item.identity)
            for item in self.files
        }

        class Handler(BaseHTTPRequestHandler):
            server_version = "InvokeAIRemoteWorkerDirectoryTransfer/1.0"

            def log_message(self, _format: str, *args: Any) -> None:
                return

            def _headers(self, file_path: Path, size: int) -> tuple[int, int] | None:
                if size == 0:
                    if self.headers.get("Range"):
                        self.send_error(416)
                        return None
                    start, end, code = 0, -1, 200
                else:
                    start, end, code = 0, size - 1, 200
                    header = self.headers.get("Range", "")
                    if header:
                        if not header.startswith("bytes=") or "," in header:
                            self.send_error(416)
                            return None
                        begin, sep, finish = header[6:].partition("-")
                        if not sep or not begin.isdigit() or (finish and not finish.isdigit()):
                            self.send_error(416)
                            return None
                        start = int(begin)
                        end = int(finish) if finish else size - 1
                        if start >= size or end < start:
                            self.send_error(416)
                            return None
                        end = min(end, size - 1)
                        code = 206
                self.send_response(code)
                self.send_header("Content-Type", mimetypes.guess_type(file_path.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-store")
                if code == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                return start, end

            def _serve(self, send_body: bool) -> None:
                selected_file = file_paths.get(urllib.parse.urlsplit(self.path).path)
                if selected_file is None:
                    self.send_error(404)
                    return
                file_path, identity = selected_file
                if identity is None:
                    self.send_error(404)
                    return
                try:
                    source = _open_transfer_file(file_path, identity)
                except (OSError, ModelTransferError):
                    self.send_error(404)
                    return
                with source:
                    selected = self._headers(file_path, identity.size)
                    if selected is None or not send_body:
                        return
                    start, end = selected
                    source.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = source.read(min(_CHUNK, remaining))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except OSError:
                            break
                        remaining -= len(chunk)

            def do_HEAD(self) -> None:  # noqa: N802
                self._serve(False)

            def do_GET(self) -> None:  # noqa: N802
                self._serve(True)

        host = self.advertise_host or _route_local_ip(self.remote_url)
        if "://" in host:
            host = urllib.parse.urlsplit(host).hostname or host
        host = host.strip("[]")
        server = _bind_transfer_server(Handler)
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True, name="invokeai-directory-transfer")
        try:
            self._thread.start()
        except BaseException:
            server.server_close()
            self._server = None
            self._thread = None
            raise
        self.url = f"http://{host}:{server.server_port}/{self._token}"
        return self

    def manifest(self, *, name: str, model_hash: str) -> dict[str, Any]:
        return {
            "base_url": self.url,
            "name": name,
            "model_hash": model_hash,
            "files": [{"path": file.path, "size": file.size, "sha256": file.sha256} for file in self.files],
        }

    def __exit__(self, _exc_type: Any, _exc: Any, _traceback: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._server = None
        self._thread = None


def _validated_manifest(manifest: dict[str, Any]) -> tuple[str, str, str, list[DirectoryFile], int]:
    base_url = manifest.get("base_url")
    name = manifest.get("name")
    model_hash = manifest.get("model_hash")
    raw_files = manifest.get("files")
    if not isinstance(base_url, str) or len(base_url) > 2048:
        raise ValueError("Invalid model transfer URL")
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Invalid model transfer host")
    if parsed.query or parsed.fragment or not parsed.path.strip("/"):
        raise ValueError("Invalid model transfer URL path")
    if not isinstance(name, str) or not name.strip() or len(name) > 256:
        raise ValueError("Invalid model name")
    if not isinstance(model_hash, str) or not model_hash or len(model_hash) > 256:
        raise ValueError("Invalid model hash")
    if not isinstance(raw_files, list) or not 0 < len(raw_files) <= _MAX_FILES:
        raise ValueError("Invalid model file count")
    files = []
    names: set[str] = set()
    total = 0
    for entry in raw_files:
        if not isinstance(entry, dict):
            raise ValueError("Invalid model file")
        path = _safe_path(entry.get("path")) if isinstance(entry.get("path"), str) else None
        size, digest = entry.get("size"), entry.get("sha256")
        if path is None or type(size) is not int or size < 0 or size > _MAX_BYTES:
            raise ValueError("Invalid model file size or path")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid model file hash")
        if path.as_posix().casefold() in names:
            raise ValueError("Duplicate model path")
        names.add(path.as_posix().casefold())
        total += size
        if total > _MAX_BYTES:
            raise ValueError("Model exceeds transfer size limit")
        files.append(DirectoryFile(path.as_posix(), size, digest))
    # A download uses a sibling .part file until verification succeeds.
    # Reject manifests where files, partial files, or parent directories
    # would occupy the same path, regardless of download order or case.
    partial_names = {path + ".part" for path in names}
    if names & partial_names:
        raise ValueError("Conflicting model staging paths")
    occupied = names | partial_names
    for path in occupied:
        parent, sep, _ = path.rpartition("/")
        while sep:
            if parent in occupied:
                raise ValueError("Conflicting model staging paths")
            parent, sep, _ = parent.rpartition("/")
    return base_url.rstrip("/"), name.strip(), model_hash, files, total


def _set_job(job_id: int, **updates: Any) -> None:
    with _JOB_LOCK:
        _JOBS[job_id].update(updates)


def _has_followers_locked(job_id: int) -> bool:
    return any(job.get("_source_id") == job_id for job in _JOBS.values())


def _job_snapshot_locked(job_id: int) -> dict[str, Any]:
    source_id = _JOBS[job_id].get("_source_id", job_id)
    source = _JOBS[source_id]
    snapshot = {key: value for key, value in source.items() if not key.startswith("_")}
    snapshot["id"] = job_id
    if source_id == job_id and source.get("_source_cancelled") and _has_followers_locked(job_id):
        # The original primary still supplies the bytes, even after its own generation is cancelled.
        snapshot["source_needed"] = True
    return snapshot


def get_directory_install_job(job_id: int) -> dict[str, Any] | None:
    with _JOB_LOCK:
        return _job_snapshot_locked(job_id) if job_id in _JOBS else None


class DirectoryTransferCancelled(Exception):
    """The owner no longer needs this temporary model download."""


def _check_cancel(job_id: int) -> None:
    if _CANCEL_EVENTS[job_id].is_set():
        raise DirectoryTransferCancelled()


def cancel_directory_install_job(job_id: int) -> dict[str, Any] | None:
    """Cancel this request, stopping the shared download only when nobody needs it."""
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        snapshot = _job_snapshot_locked(job_id)
        if snapshot["status"] in {"completed", "cancelled", "error"}:
            return snapshot
        source_id = job.get("_source_id", job_id)
        cancel_event = _CANCEL_EVENTS.get(source_id)
        if cancel_event is None:
            return snapshot
        source = _JOBS[source_id]
        if source_id == job_id:
            source["_source_cancelled"] = True
        else:
            # Detach this request without changing the source job or other requests.
            snapshot.update(status="cancelled", error=None)
            _JOBS[job_id] = {**snapshot, "_terminal_at": time.monotonic()}
        if source.get("_source_cancelled") and not _has_followers_locked(source_id):
            cancel_event.set()
        return _job_snapshot_locked(job_id)


def _finish_job_locked(job_id: int, model_hash: str) -> None:
    # Materialize terminal results for followers before releasing the source reservation.
    terminal_at = time.monotonic()
    for request_id, job in list(_JOBS.items()):
        if job.get("_source_id") == job_id:
            _JOBS[request_id] = {**_job_snapshot_locked(request_id), "_terminal_at": terminal_at}
    _JOBS[job_id].pop("_source_cancelled", None)
    _JOBS[job_id]["_terminal_at"] = terminal_at
    if _ACTIVE_HASHES.get(model_hash) == job_id:
        _ACTIVE_HASHES.pop(model_hash, None)
    _CANCEL_EVENTS.pop(job_id, None)


def _reserve_job_id_locked() -> int:
    global _NEXT_JOB_ID
    if _NEXT_JOB_ID >= _JOB_ID_SEQUENCE_LIMIT - 1:
        # Never wrap into a handle that a primary may still be holding.
        raise ValueError("Model transfer job identifier space exhausted")
    if len(_JOBS) >= _MAX_JOB_RECORDS:
        expired_before = time.monotonic() - _TERMINAL_JOB_RETENTION_SECONDS
        for old_id, job in list(_JOBS.items()):
            # Protect active work and freshly published results, including
            # detached followers. Apply backpressure rather than lose a result
            # before a primary has a chance to poll it.
            if (
                old_id not in _CANCEL_EVENTS
                and "_source_id" not in job
                and job.get("_terminal_at", float("inf")) <= expired_before
            ):
                _JOBS.pop(old_id)
                if len(_JOBS) < _MAX_JOB_RECORDS:
                    break
        if len(_JOBS) >= _MAX_JOB_RECORDS:
            raise ValueError("Too many simultaneous model transfer requests")
    _NEXT_JOB_ID += 1
    return (_JOB_ID_NAMESPACE << 32) | _NEXT_JOB_ID


def _transfer_destination(base_url: str, config: Any) -> WorkerDestination:
    from invokeai.app.util.remote_worker_security import require_remote_model_transfer_enabled

    require_remote_model_transfer_enabled(config)
    return TransferSourcePolicy(
        config.remote_worker_allowed_transfer_hosts,
        config.remote_worker_hostname_addresses,
        mode=config.remote_worker_security_mode,
    ).authorize(base_url)


class _NoTransferRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _directory_download_session(destination: WorkerDestination) -> OpenerDirector:
    """Stream only from the approved token path, with no proxies or redirects."""
    return build_opener(
        ProxyHandler({}),
        ApprovedHTTPHandler(destination),
        ApprovedHTTPSHandler(destination),
        _NoTransferRedirect(),
    )


class DirectoryDownloadInterrupted(RuntimeError):
    """A receiver download exhausted its immediate network retries."""


def _download_file(
    base_url: str,
    file: DirectoryFile,
    dest: Path,
    job_id: int,
    completed_bytes: int,
    *,
    session: OpenerDirector,
) -> None:
    url = f"{base_url}/{urllib.parse.quote(file.path, safe='/')}"
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        _check_cancel(job_id)
        offset = part.stat().st_size if part.exists() else 0
        if offset > file.size:
            part.unlink()
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            try:
                response = session.open(Request(url, headers=headers, method="GET"), timeout=60)
            except HTTPError as exc:
                # Close the error body and never follow a redirect.
                exc.close()
                if is_transient_transport_error(exc):
                    raise DirectoryDownloadInterrupted("Model download interrupted by the source server.") from None
                raise ValueError(f"Unexpected HTTP status {exc.code} for {file.path}") from exc
            except (OSError, http.client.HTTPException) as exc:
                if is_transient_transport_error(exc):
                    raise DirectoryDownloadInterrupted("Model download connection interrupted.") from None
                raise
            with response:
                if response.status not in {200, 206}:
                    raise ValueError(f"Unexpected HTTP status {response.status} for {file.path}")
                if offset and response.status != 206:
                    part.unlink(missing_ok=True)
                    offset = 0
                if offset and response.headers.get("Content-Range", "").split("-", 1)[0] != f"bytes {offset}":
                    raise ValueError(f"Bad resumed response for {file.path}")
                length = getattr(response, "length", None)
                received = 0
                with part.open("ab" if offset else "wb") as target:
                    while True:
                        _check_cancel(job_id)
                        try:
                            chunk = response.read(_CHUNK)
                        except (OSError, http.client.HTTPException) as exc:
                            if is_transient_transport_error(exc):
                                raise DirectoryDownloadInterrupted("Model download connection interrupted.") from None
                            raise
                        if not chunk:
                            break
                        _check_cancel(job_id)
                        # Enforce the declared limit before consuming disk space.
                        if target.tell() + len(chunk) > file.size:
                            raise ValueError(f"Oversized model file: {file.path}")
                        target.write(chunk)
                        received += len(chunk)
                        _set_job(job_id, bytes=completed_bytes + target.tell())
                if type(length) is int and received < length:
                    raise DirectoryDownloadInterrupted("Model download response was incomplete.")
            _check_cancel(job_id)
            if part.stat().st_size != file.size or _sha256_file(part) != file.sha256:
                part.unlink(missing_ok=True)
                raise ValueError(f"Hash/size verification failed: {file.path}")
            part.replace(dest)
            return
        except RemoteWorkerPolicyError:
            raise
        except DirectoryDownloadInterrupted:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(f"Download failed for {file.path}: {exc}") from exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Download failed for {file.path}")


def _run_install(
    job_id: int,
    manifest: tuple[str, str, str, list[DirectoryFile], int],
    services: Any,
    *,
    kind: str = "directory",
) -> None:
    base_url, name, model_hash, files, _total = manifest
    was_cancelled = False
    try:
        _check_cancel(job_id)
        _set_job(job_id, status="downloading")
        models_path = Path(services.configuration.models_path)
        destination = _transfer_destination(base_url, services.configuration)
        base_url = destination.base_url
        with (
            closing(_directory_download_session(destination)) as session,
            tempfile.TemporaryDirectory(prefix="tmpinstall_irw_", dir=models_path) as scratch,
        ):
            model_path = Path(scratch) / "model"
            model_path.mkdir()
            completed_bytes = 0
            for file in files:
                _check_cancel(job_id)
                _download_file(
                    base_url,
                    file,
                    model_path.joinpath(*PurePosixPath(file.path).parts),
                    job_id,
                    completed_bytes,
                    session=session,
                )
                completed_bytes += file.size
                _set_job(job_id, bytes=completed_bytes)
            _check_cancel(job_id)
            _set_job(job_id, status="installing")
            from invokeai.app.services.model_records.model_records_base import ModelRecordChanges

            installer = services.model_manager.install
            install_path = model_path / files[0].path if kind == "file" else model_path
            install_job = installer.heuristic_import(
                str(install_path), config=ModelRecordChanges(name=name), inplace=False
            )
            # Do not interrupt the native installer mid-move: it must finish before
            # the temporary directory can be safely removed.
            result = installer.wait_for_job(install_job)
            if str(getattr(result.status, "value", result.status)) != "completed":
                raise RuntimeError(result.error or f"Model installer ended with status {result.status}")
            config = result.config_out
            installed_hash = str(getattr(config, "hash", "") or "")
            if installed_hash != model_hash:
                raise RuntimeError(
                    f"Installed model hash differs from primary: expected {model_hash}, got {installed_hash or 'none'}. "
                    f"Check model key {getattr(config, 'key', '') or 'unknown'} in the worker's Model Manager. "
                    "The installed model has not been automatically removed."
                )
            _set_job(job_id, status="completed", model_key=str(getattr(config, "key", "")))
    except DirectoryTransferCancelled:
        was_cancelled = True
    except Exception as exc:
        detail = redact_transfer_error(str(exc), base_url)
        services.logger.error(f"Remote directory transfer job {job_id}: {detail}")
        # Additive status field; older primaries ignore it. Only the download
        # I/O boundary can mark a failure retryable, never installation or hashing.
        _set_job(job_id, status="error", error=detail, retryable=isinstance(exc, DirectoryDownloadInterrupted))
    finally:
        with _JOB_LOCK:
            if was_cancelled:
                # Publish the terminal state before releasing the cancel event/hash
                # lease so another request can never observe a live status with no
                # cancellation handle.
                _JOBS[job_id].update(status="cancelled", error=None)
            _finish_job_locked(job_id, model_hash)


def _check_storage_budget(models_path: Path, incoming_bytes: int) -> None:
    """Check admission under _JOB_LOCK, including jobs still cleaning up.

    Charge the full declared payload twice (staging plus a potential native
    installer copy). Do not subtract progress: retries, partial cleanup and
    installer moves can change physical usage without updating progress.
    This is intentionally conservative and does not reserve OS disk blocks.
    """
    active_bytes = sum(_JOBS[job_id]["total_bytes"] for job_id in _ACTIVE_HASHES.values())
    payload_bytes = active_bytes + incoming_bytes
    if payload_bytes > _MAX_BYTES:
        raise ValueError("Aggregate model transfer size limit exceeded")
    required = 2 * payload_bytes + _MIN_FREE_BYTES
    try:
        free_bytes = shutil.disk_usage(models_path).free
    except OSError as exc:
        raise ValueError("Could not determine available model transfer storage") from exc
    if free_bytes < required:
        if active_bytes:
            # Other reservations may release staging space on completion.
            # Recheck admission after they settle; a standalone shortage
            # remains an actionable failure rather than an endless retry.
            raise ValueError("Insufficient free disk space while other model transfers reserve storage")
        raise ValueError("Insufficient free disk space for model transfer staging and installation")


def start_directory_install(manifest: dict[str, Any], services: Any) -> dict[str, Any]:
    """Schedule the complete transfer; never block an API request on a large download."""
    kind = manifest.get("kind", "directory")
    if kind not in ("file", "directory"):
        raise ValueError("Invalid model transfer kind")
    validated = _validated_manifest(manifest)
    if kind == "file":
        files = validated[3]
        if len(files) != 1 or "/" in files[0].path or files[0].size <= 0:
            raise ValueError("Single-file transfers require exactly one non-empty top-level file")
    # Check the source before creating a job or starting a download thread.
    _transfer_destination(validated[0], services.configuration)
    model_hash = validated[2]
    with _JOB_LOCK:
        active_id = _ACTIVE_HASHES.get(model_hash)
        if active_id is not None:
            if _CANCEL_EVENTS[active_id].is_set():
                raise ValueError("Previous transfer cancellation is still being cleaned up; retry shortly")
            if _JOBS[active_id].get("kind", "directory") != kind:
                raise ValueError("An incompatible model transfer is already active")
            job_id = _reserve_job_id_locked()
            _JOBS[job_id] = {"_source_id": active_id}
            return _job_snapshot_locked(job_id)
        if len(_ACTIVE_HASHES) >= 8:
            raise ValueError("Too many simultaneous directory transfers")
        # Serialize the free-space check and job registration. Existing shared
        # transfers were returned above, so they consume no second reservation.
        _check_storage_budget(Path(services.configuration.models_path), validated[4])
        job_id = _reserve_job_id_locked()
        _JOBS[job_id] = {
            "id": job_id,
            "kind": kind,
            "status": "waiting",
            "bytes": 0,
            "total_bytes": validated[4],
            "error": None,
        }
        _CANCEL_EVENTS[job_id] = threading.Event()
        _ACTIVE_HASHES[model_hash] = job_id
    try:
        threading.Thread(
            target=_run_install,
            args=(job_id, validated, services),
            kwargs={"kind": kind},
            daemon=True,
            name=f"irw-model-transfer-{job_id}",
        ).start()
    except Exception:
        # Concurrent followers may already be polling. Publish the same terminal
        # error to every live request, then release the reservation.
        # Do not put exception details (potentially including secrets) in it.
        with _JOB_LOCK:
            _JOBS[job_id].update(status="error", error="Could not start model transfer job")
            _finish_job_locked(job_id, model_hash)
        services.logger.error(f"Remote model transfer job {job_id}: could not start transfer thread")
    return get_directory_install_job(job_id) or {"id": job_id, "status": "waiting"}
