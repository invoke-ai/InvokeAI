"""Tests for download acceleration: multipart Range downloads, fallback, cancellation, and stream-hashing."""

import io
import re
import threading
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import pytest
import requests
from pydantic.networks import AnyHttpUrl
from requests.adapters import BaseAdapter

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.download import (
    DownloadJob,
    DownloadJobStatus,
    DownloadQueueService,
    download_default,
    in_progress_path,
)
from invokeai.app.services.model_install.model_install_common import ModelInstallJob, URLModelSource
from invokeai.app.services.model_install.model_install_default import ModelInstallService
from invokeai.app.services.model_records.model_records_base import ModelRecordChanges
from invokeai.backend.model_hash.model_hash import ModelHash


class _RangeAdapter(BaseAdapter):
    """Thread-safe requests adapter that serves a byte payload with optional HTTP Range support."""

    def __init__(
        self,
        payload: bytes,
        *,
        advertise_ranges: bool = True,
        honor_ranges: bool = True,
        etag: Optional[str] = '"etag-v1"',
        chunk_gate: Optional[threading.Event] = None,
        on_range_chunk: Optional[threading.Event] = None,
        concurrency_barrier: Optional[threading.Barrier] = None,
    ) -> None:
        super().__init__()
        self.payload = payload
        self.advertise_ranges = advertise_ranges
        self.honor_ranges = honor_ranges
        self.etag = etag
        self.chunk_gate = chunk_gate
        self.on_range_chunk = on_range_chunk
        self.concurrency_barrier = concurrency_barrier
        self._lock = threading.Lock()
        self.requests_seen: list[dict[str, Any]] = []

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: Any = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> requests.Response:
        range_header = request.headers.get("Range")
        with self._lock:
            self.requests_seen.append(
                {
                    "url": request.url,
                    "range": range_header,
                    "if_range": request.headers.get("If-Range"),
                    "authorization": request.headers.get("Authorization"),
                }
            )

        resp = requests.Response()
        resp.url = request.url or ""
        resp.request = request
        if self.etag:
            resp.headers["ETag"] = self.etag
        if self.advertise_ranges:
            resp.headers["Accept-Ranges"] = "bytes"

        if range_header and self.honor_ranges:
            if self.concurrency_barrier is not None:
                self.concurrency_barrier.wait(timeout=5)
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", range_header)
            assert match is not None, f"Unexpected Range header: {range_header}"
            start, end = int(match.group(1)), int(match.group(2))
            body = self.payload[start : end + 1]
            resp.status_code = 206
            resp.reason = "Partial Content"
            resp.headers["Content-Range"] = f"bytes {start}-{end}/{len(self.payload)}"
            resp.headers["Content-Length"] = str(len(body))
            if self.chunk_gate is not None:
                resp.raw = _GatedStream(body, self.chunk_gate, self.on_range_chunk)
            else:
                resp.raw = io.BytesIO(body)
        else:
            resp.status_code = 200
            resp.reason = "OK"
            resp.headers["Content-Length"] = str(len(self.payload))
            resp.raw = io.BytesIO(self.payload)

        return resp

    def close(self) -> None:
        pass


class _GatedStream(io.RawIOBase):
    """Yields one small slice, signals `on_first_read`, then blocks on `gate` before yielding the rest."""

    def __init__(self, data: bytes, gate: threading.Event, on_first_read: Optional[threading.Event]) -> None:
        self._data = data
        self._pos = 0
        self._gate = gate
        self._on_first_read = on_first_read
        self._first = True

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._data):
            return b""
        if self._first:
            self._first = False
            n = min(512, len(self._data) - self._pos) if size < 0 else min(size, 512, len(self._data) - self._pos)
            chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            if self._on_first_read is not None:
                self._on_first_read.set()
            return chunk
        self._gate.wait(timeout=5)
        end = len(self._data) if size < 0 else min(len(self._data), self._pos + size)
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk


def _make_session(adapter: BaseAdapter) -> requests.Session:
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_range_download_concurrent_exact_bytes_and_monotonic_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = bytes((i * 31 + 7) % 256 for i in range(64 * 1024 + 137))
    barrier = threading.Barrier(4)
    adapter = _RangeAdapter(payload, advertise_ranges=True, honor_ranges=True, concurrency_barrier=barrier)
    session = _make_session(adapter)

    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 4)
    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 2048)

    progress_bytes: list[int] = []
    dest = tmp_path / "large.safetensors"

    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(
            source=AnyHttpUrl("https://example.com/large.safetensors"),
            dest=dest,
            access_token="secret-token",
            on_progress=lambda j: progress_bytes.append(j.bytes),
        )
        queue.join()
    finally:
        queue.stop()

    assert job.status == DownloadJobStatus.COMPLETED
    assert job.download_path == dest
    assert dest.read_bytes() == payload
    assert job.bytes == len(payload)
    assert job.total_bytes == len(payload)
    assert job.computed_hash is None
    assert not in_progress_path(dest).exists()

    # 1 initial GET + 4 concurrent Range GETs (barrier proves all 4 ran concurrently)
    range_reqs = [r for r in adapter.requests_seen if r["range"] is not None]
    assert len(range_reqs) == 4
    assert all(r["if_range"] == '"etag-v1"' for r in range_reqs)
    assert all(r["authorization"] == "Bearer secret-token" for r in range_reqs)

    # Progress must be monotonically increasing and reach total_bytes
    assert progress_bytes, "expected at least one progress callback"
    assert progress_bytes == sorted(progress_bytes)
    assert progress_bytes[-1] == len(payload)


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_fallback_to_single_stream_when_server_returns_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = bytes((i * 17 + 3) % 256 for i in range(32 * 1024))
    adapter = _RangeAdapter(payload, advertise_ranges=True, honor_ranges=False)
    session = _make_session(adapter)

    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 4)
    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 4096)

    dest = tmp_path / "fallback.safetensors"

    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/fallback.safetensors"), dest=dest)
        queue.join()
    finally:
        queue.stop()

    assert job.status == DownloadJobStatus.COMPLETED
    assert dest.read_bytes() == payload
    assert job.bytes == len(payload)
    assert not in_progress_path(dest).exists()
    # Fallback went through the fresh single-stream loop, so stream-hashing populated computed_hash.
    assert job.computed_hash == ModelHash(algorithm="blake3_single").hash(dest)


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_cancellation_stops_workers_and_cleans_up_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"x" * (32 * 1024)
    chunk_gate = threading.Event()
    first_chunk_delivered = threading.Event()
    adapter = _RangeAdapter(
        payload,
        advertise_ranges=True,
        honor_ranges=True,
        chunk_gate=chunk_gate,
        on_range_chunk=first_chunk_delivered,
    )
    session = _make_session(adapter)

    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 4)
    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 1024)

    dest = tmp_path / "cancelled.safetensors"

    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/cancelled.safetensors"), dest=dest)
        assert first_chunk_delivered.wait(timeout=5), "range worker did not start delivering chunks"
        queue.cancel_job(job)
        chunk_gate.set()
        queue.join()
    finally:
        chunk_gate.set()
        queue.stop()

    assert job.status == DownloadJobStatus.CANCELLED
    assert not dest.exists()
    assert not in_progress_path(dest).exists()


@pytest.mark.timeout(timeout=10, method="thread")
def test_single_stream_fresh_download_computes_exact_blake3_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = bytes((i * 13 + 5) % 256 for i in range(12 * 1024 + 99))
    adapter = _RangeAdapter(payload, advertise_ranges=False)
    session = _make_session(adapter)

    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 4096)

    dest = tmp_path / "single.safetensors"

    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/single.safetensors"), dest=dest)
        queue.join()
    finally:
        queue.stop()

    assert job.status == DownloadJobStatus.COMPLETED
    assert dest.read_bytes() == payload
    expected_hash = ModelHash(algorithm="blake3_single").hash(dest)
    assert job.computed_hash == expected_hash
    # Must stay excluded from serialized DTOs / OpenAPI schema.
    assert "computed_hash" not in job.model_dump()


@pytest.mark.parametrize("hashing_algorithm", ["blake3_single", "blake3_multi"])
def test_model_install_service_reuses_precomputed_download_hash(tmp_path: Path, hashing_algorithm: str) -> None:
    model_file = tmp_path / "downloaded.safetensors"
    model_file.write_bytes(b"fake-model-bytes")
    precomputed = ModelHash(algorithm="blake3_single").hash(model_file)

    app_config = InvokeAIAppConfig(models_dir=tmp_path / "models", hashing_algorithm=hashing_algorithm)  # type: ignore[arg-type]
    service = ModelInstallService(
        app_config=app_config,
        record_store=MagicMock(),
        download_queue=MagicMock(),
    )

    part = DownloadJob(
        source=AnyHttpUrl("https://example.com/downloaded.safetensors"),
        dest=model_file,
        download_path=model_file,
        status=DownloadJobStatus.COMPLETED,
    )
    part.computed_hash = precomputed

    install_job = ModelInstallJob(
        id=1,
        source=URLModelSource(url=AnyHttpUrl("https://example.com/downloaded.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=model_file,
        download_parts={part},
    )

    # _precomputed_download_hash should pick up the stream hash
    assert service._precomputed_download_hash(install_job) == precomputed

    # Probing with precomputed_hash must NOT invoke ModelHash.hash on disk
    with patch.object(ModelHash, "hash", side_effect=AssertionError("ModelHash.hash should not be called")):
        config = service._probe(
            model_file,
            install_job.config_in,
            precomputed_hash=service._precomputed_download_hash(install_job),
        )

    assert config.hash == precomputed


def test_model_install_service_respects_explicit_hash_override_and_non_blake3_algorithm(tmp_path: Path) -> None:
    model_file = tmp_path / "downloaded.safetensors"
    model_file.write_bytes(b"fake-model-bytes")
    precomputed = ModelHash(algorithm="blake3_single").hash(model_file)

    part = DownloadJob(
        source=AnyHttpUrl("https://example.com/downloaded.safetensors"),
        dest=model_file,
        download_path=model_file,
        status=DownloadJobStatus.COMPLETED,
    )
    part.computed_hash = precomputed

    # Non-blake3 algorithm must not reuse blake3 computed_hash
    sha_config = InvokeAIAppConfig(models_dir=tmp_path / "models_sha", hashing_algorithm="sha256")
    sha_service = ModelInstallService(
        app_config=sha_config,
        record_store=MagicMock(),
        download_queue=MagicMock(),
    )
    job_sha = ModelInstallJob(
        id=1,
        source=URLModelSource(url=AnyHttpUrl("https://example.com/downloaded.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=model_file,
        download_parts={part},
    )
    assert sha_service._precomputed_download_hash(job_sha) is None

    # Explicit config_in.hash must take precedence over computed_hash
    b3_config = InvokeAIAppConfig(models_dir=tmp_path / "models_b3", hashing_algorithm="blake3_single")
    b3_service = ModelInstallService(
        app_config=b3_config,
        record_store=MagicMock(),
        download_queue=MagicMock(),
    )
    job_override = ModelInstallJob(
        id=2,
        source=URLModelSource(url=AnyHttpUrl("https://example.com/downloaded.safetensors")),
        config_in=ModelRecordChanges(hash="custom:1234"),
        local_path=model_file,
        download_parts={part},
    )
    assert b3_service._precomputed_download_hash(job_override) is None


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_worker_error_aborts_siblings_and_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"z" * (32 * 1024)
    sibling_started = threading.Event()
    fail_now = threading.Event()
    sibling_reads = 0
    reads_lock = threading.Lock()

    class _ErrorAfterStartAdapter(BaseAdapter):
        def send(
            self,
            request: requests.PreparedRequest,
            stream: bool = False,
            timeout: Any = None,
            verify: Any = True,
            cert: Any = None,
            proxies: Any = None,
        ) -> requests.Response:
            nonlocal sibling_reads
            range_header = request.headers.get("Range")
            resp = requests.Response()
            resp.url = request.url or ""
            resp.request = request
            resp.headers["Accept-Ranges"] = "bytes"
            resp.headers["ETag"] = '"v1"'

            if not range_header:
                resp.status_code = 200
                resp.reason = "OK"
                resp.headers["Content-Length"] = str(len(payload))
                resp.raw = io.BytesIO(payload)
                return resp

            match = re.fullmatch(r"bytes=(\d+)-(\d+)", range_header)
            assert match is not None
            start, end = int(match.group(1)), int(match.group(2))
            if start > 0:
                assert sibling_started.wait(timeout=5)
                fail_now.set()
                raise requests.ConnectionError("simulated range failure")

            body = payload[start : end + 1]
            resp.status_code = 206
            resp.reason = "Partial Content"
            resp.headers["Content-Range"] = f"bytes {start}-{end}/{len(payload)}"
            resp.headers["Content-Length"] = str(len(body))

            class _CountingStream(io.RawIOBase):
                def __init__(self) -> None:
                    self._pos = 0

                def readable(self) -> bool:
                    return True

                def read(self, size: int = -1) -> bytes:
                    nonlocal sibling_reads
                    if self._pos >= len(body):
                        return b""
                    if self._pos == 0:
                        sibling_started.set()
                        assert fail_now.wait(timeout=5)
                    n = min(512, len(body) - self._pos) if size < 0 else min(size, 512, len(body) - self._pos)
                    chunk = body[self._pos : self._pos + n]
                    self._pos += len(chunk)
                    with reads_lock:
                        sibling_reads += 1
                    return chunk

            resp.raw = _CountingStream()
            return resp

        def close(self) -> None:
            pass

    session = _make_session(_ErrorAfterStartAdapter())
    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 2)
    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 512)

    dest = tmp_path / "errored.safetensors"
    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/errored.safetensors"), dest=dest)
        queue.join()
    finally:
        queue.stop()

    assert job.status == DownloadJobStatus.ERROR
    assert job.bytes == 0
    assert not dest.exists()
    assert not in_progress_path(dest).exists()
    # Sibling stream had 16 KiB / 512 = 32 chunks; abort_event should stop it after at most a couple reads.
    assert sibling_reads < 16


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_mismatched_content_range_errors_without_corrupting_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"a" * (32 * 1024)

    class _BadContentRangeAdapter(_RangeAdapter):
        def send(
            self,
            request: requests.PreparedRequest,
            stream: bool = False,
            timeout: Any = None,
            verify: Any = True,
            cert: Any = None,
            proxies: Any = None,
        ) -> requests.Response:
            resp = super().send(request, stream=stream, timeout=timeout, verify=verify, cert=cert, proxies=proxies)
            if resp.status_code == 206:
                # Report wrong total size in Content-Range
                resp.headers["Content-Range"] = f"bytes 0-{len(payload) // 4 - 1}/{len(payload) + 999}"
            return resp

    session = _make_session(_BadContentRangeAdapter(payload))
    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 4)

    dest = tmp_path / "bad_range.safetensors"
    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/bad_range.safetensors"), dest=dest)
        queue.join()
    finally:
        queue.stop()

    assert job.status == DownloadJobStatus.ERROR
    assert job.bytes == 0
    assert not dest.exists()
    assert not in_progress_path(dest).exists()


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_if_range_fallback_refreshes_metadata_and_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_payload = b"1" * (16 * 1024)
    v2_payload = bytes((i * 29 + 11) % 256 for i in range(24 * 1024 + 55))

    class _ChangedRevisionAdapter(BaseAdapter):
        def __init__(self) -> None:
            super().__init__()
            self._lock = threading.Lock()
            self._initial_served = False

        def send(
            self,
            request: requests.PreparedRequest,
            stream: bool = False,
            timeout: Any = None,
            verify: Any = True,
            cert: Any = None,
            proxies: Any = None,
        ) -> requests.Response:
            resp = requests.Response()
            resp.url = request.url or ""
            resp.request = request
            resp.status_code = 200
            resp.reason = "OK"

            with self._lock:
                is_initial = not self._initial_served and "Range" not in request.headers
                if is_initial:
                    self._initial_served = True

            if is_initial:
                resp.headers["Accept-Ranges"] = "bytes"
                resp.headers["ETag"] = '"v1"'
                resp.headers["Content-Length"] = str(len(v1_payload))
                resp.raw = io.BytesIO(v1_payload)
            else:
                # Both Range requests (If-Range mismatch -> 200) and the fallback single-stream GET see v2.
                resp.headers["ETag"] = '"v2"'
                resp.headers["Content-Type"] = "application/octet-stream"
                resp.headers["Content-Length"] = str(len(v2_payload))
                resp.raw = io.BytesIO(v2_payload)
            return resp

        def close(self) -> None:
            pass

    session = _make_session(_ChangedRevisionAdapter())
    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 4)
    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 4096)

    dest = tmp_path / "changed.safetensors"
    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/changed.safetensors"), dest=dest)
        queue.join()
    finally:
        queue.stop()

    assert job.status == DownloadJobStatus.COMPLETED
    assert dest.read_bytes() == v2_payload
    assert job.etag == '"v2"'
    assert job.total_bytes == len(v2_payload)
    assert job.expected_total_bytes == len(v2_payload)
    assert job.bytes == len(v2_payload)
    assert job.computed_hash == ModelHash(algorithm="blake3_single").hash(dest)


@pytest.mark.timeout(timeout=10, method="thread")
def test_multipart_pause_cleans_up_sparse_partial_and_resumed_download_skips_stream_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = bytes((i * 7 + 1) % 256 for i in range(32 * 1024))
    chunk_gate = threading.Event()
    first_chunk_delivered = threading.Event()
    adapter = _RangeAdapter(
        payload,
        advertise_ranges=True,
        honor_ranges=True,
        chunk_gate=chunk_gate,
        on_range_chunk=first_chunk_delivered,
    )
    session = _make_session(adapter)

    monkeypatch.setattr(download_default, "MULTIPART_MIN_BYTES", 8 * 1024)
    monkeypatch.setattr(download_default, "MULTIPART_CONNECTIONS", 4)
    monkeypatch.setattr(download_default, "DOWNLOAD_CHUNK_SIZE", 1024)

    dest = tmp_path / "paused.safetensors"
    queue = DownloadQueueService(requests_session=session, requests_session_is_trusted=True)
    queue.start()
    try:
        job = queue.download(source=AnyHttpUrl("https://example.com/paused.safetensors"), dest=dest)
        assert first_chunk_delivered.wait(timeout=5)
        queue.pause_job(job)
        chunk_gate.set()
        queue.join()
    finally:
        chunk_gate.set()
        queue.stop()

    assert job.status == DownloadJobStatus.PAUSED
    assert job.bytes == 0
    assert not dest.exists()
    assert not in_progress_path(dest).exists()

    # Verify a resumed single-stream download (resume_from > 0) does NOT populate computed_hash.
    resumed_dest = tmp_path / "resumed.safetensors"
    partial_prefix = payload[:4096]
    in_progress_path(resumed_dest).write_bytes(partial_prefix)

    class _ResumeAdapter(BaseAdapter):
        def send(
            self,
            request: requests.PreparedRequest,
            stream: bool = False,
            timeout: Any = None,
            verify: Any = True,
            cert: Any = None,
            proxies: Any = None,
        ) -> requests.Response:
            assert request.headers.get("Range") == f"bytes={len(partial_prefix)}-"
            remainder = payload[len(partial_prefix) :]
            resp = requests.Response()
            resp.url = request.url or ""
            resp.request = request
            resp.status_code = 206
            resp.reason = "Partial Content"
            resp.headers["Content-Range"] = f"bytes {len(partial_prefix)}-{len(payload) - 1}/{len(payload)}"
            resp.headers["Content-Length"] = str(len(remainder))
            resp.headers["ETag"] = '"v1"'
            resp.raw = io.BytesIO(remainder)
            return resp

        def close(self) -> None:
            pass

    resume_queue = DownloadQueueService(
        requests_session=_make_session(_ResumeAdapter()), requests_session_is_trusted=True
    )
    resume_queue.start()
    try:
        resumed_job = DownloadJob(
            source=AnyHttpUrl("https://example.com/resumed.safetensors"),
            dest=resumed_dest,
            etag='"v1"',
        )
        resume_queue.submit_download_job(resumed_job)
        resume_queue.join()
    finally:
        resume_queue.stop()

    assert resumed_job.status == DownloadJobStatus.COMPLETED
    assert resumed_dest.read_bytes() == payload
    assert resumed_job.computed_hash is None
