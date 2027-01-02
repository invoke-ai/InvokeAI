"""Direct HTTP connections constrained to an approved Remote Worker destination."""

from __future__ import annotations

import ipaddress
import socket
import threading
import time
from functools import partial
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPHandler, HTTPSHandler

from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, WorkerDestination


class RequestDeadline:
    """Enforce an HTTP deadline across connection and response processing.

    Synchronous DNS resolution cannot be interrupted by the socket watchdog.
    The remaining deadline is checked immediately after resolution.
    """

    def __init__(self, timeout: float):
        self._deadline = time.monotonic() + timeout
        self._guard = threading.Lock()
        self._socket: socket.socket | None = None
        self._timer = threading.Timer(timeout, self._interrupt)
        self._timer.daemon = True

    def remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Remote Worker HTTP request deadline exceeded.")
        return remaining

    def attach(self, sock: socket.socket) -> None:
        # Retain a duplicate so shutdown also works after TLS wrapping
        # or when urllib transfers socket ownership to the response.
        with self._guard:
            self.remaining()
            duplicate = sock.dup()
            if self._socket is not None:
                self._socket.close()
            self._socket = duplicate

    def _interrupt(self) -> None:
        with self._guard:
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def __enter__(self) -> RequestDeadline:
        self._timer.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        with self._guard:
            expired = time.monotonic() >= self._deadline
            self._timer.cancel()

            if self._socket is not None:
                self._socket.close()
                self._socket = None

        self._timer.join()

        if expired:
            raise TimeoutError("Remote Worker HTTP request deadline exceeded.") from exc_value


def check_request_url(destination: WorkerDestination, url: str) -> None:
    """Keep requests and redirects inside the approved origin and base path."""
    try:
        parsed = urlsplit(url)
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise RemoteWorkerPolicyError("Invalid Remote Worker request URL.") from exc
    if (
        parsed.scheme != destination.scheme
        or parsed.hostname != destination.host
        or port != destination.port
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
        or "\\" in url
    ):
        raise RemoteWorkerPolicyError("Remote Worker request origin is not authorized.")
    path = parsed.path
    if destination.base_path and not path.startswith(destination.base_path + "/"):
        raise RemoteWorkerPolicyError("Remote Worker request is outside the approved base path.")
    # Reject ambiguous path traversal, including nested percent encoding. Query values
    # are not decoded here: the API legitimately accepts encoded model source URLs.
    decoded = unquote(path)
    if (
        "%" in decoded
        or "\\" in decoded
        or any(part in {".", ".."} for part in decoded.split("/"))
        or any(ord(c) < 32 or ord(c) == 127 for c in decoded)
        or (destination.base_path and not decoded.startswith(destination.base_path + "/"))
    ):
        raise RemoteWorkerPolicyError("Invalid Remote Worker request path.")


def _connect_approved(
    destination,
    address,
    timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
    source_address=None,
    *,
    deadline: RequestDeadline | None = None,
):
    host, port = address
    if host.lower() != destination.host or port != destination.port:
        raise RemoteWorkerPolicyError("Remote Worker connection origin is not authorized.")
    # Resolve once, then validate every answer before opening any connection.
    # AI_NUMERICHOST also prevents interpretation of numeric literals as DNS names.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        flags = 0
    else:
        flags = socket.AI_NUMERICHOST
    answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP, flags=flags)
    if deadline is not None:
        deadline.remaining()

    candidates = []
    for family, socktype, proto, _, sockaddr in answers:
        destination.check_peer(sockaddr[0], sockaddr[1])
        ip = ipaddress.ip_address(sockaddr[0])
        if family == socket.AF_INET and ip.version == 4:
            target = (str(ip), port)
        elif family == socket.AF_INET6 and ip.version == 6 and not sockaddr[3]:
            target = (str(ip), port, 0, 0)
        else:
            raise RemoteWorkerPolicyError("Invalid Remote Worker connection address.")
        candidates.append((family, socktype, proto, target))
    if not candidates:
        raise OSError("Remote Worker hostname has no usable addresses.")

    last_error = None
    for family, socktype, proto, target in candidates:
        sock = socket.socket(family, socktype, proto)
        try:
            if deadline is not None:
                remaining = deadline.remaining()
                if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not None:
                    remaining = min(remaining, timeout)
                sock.settimeout(remaining)
            elif timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address is not None:
                sock.bind(source_address)
            # Numeric sockaddr: no second DNS lookup of the original hostname.
            sock.connect(target)
            peer = sock.getpeername()
            destination.check_peer(peer[0], peer[1])
            if ipaddress.ip_address(peer[0]) != ipaddress.ip_address(target[0]):
                raise RemoteWorkerPolicyError("Remote Worker connected peer differs from the validated address.")
            if deadline is not None:
                deadline.attach(sock)

            return sock
        except OSError as exc:
            sock.close()
            last_error = exc
        except BaseException:
            sock.close()
            raise
    assert last_error is not None
    raise last_error


class _ApprovedConnectionHandler:
    def __init__(
        self,
        destination: WorkerDestination,
        deadline: RequestDeadline | None = None,
    ):
        self.destination = destination
        self.deadline = deadline
        super().__init__()

    def do_open(self, http_class, req, **kwargs):
        check_request_url(self.destination, req.full_url)

        def connection_factory(host, **connection_kwargs):
            connection = http_class(host, **connection_kwargs)
            # Preserve the original hostname for HTTP Host, HTTPS SNI and TLS verification.
            connection._create_connection = partial(
                _connect_approved,
                self.destination,
                deadline=self.deadline,
            )
            return connection

        return super().do_open(connection_factory, req, **kwargs)


class ApprovedHTTPHandler(_ApprovedConnectionHandler, HTTPHandler):
    pass


class ApprovedHTTPSHandler(_ApprovedConnectionHandler, HTTPSHandler):
    pass
