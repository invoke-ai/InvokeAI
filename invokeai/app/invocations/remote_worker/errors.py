"""Remote Worker errors shared with passive invocation and API boundaries."""

import errno
import socket
import ssl
from http.client import IncompleteRead, RemoteDisconnected
from urllib.error import HTTPError, URLError


class RemoteInvokeError(RuntimeError):
    """Raised when communication with the remote InvokeAI worker fails."""


class RemoteWorkerConfigurationError(ValueError):
    """A submission has an invalid Remote Worker configuration."""


class RemoteRetryableError(RemoteInvokeError):
    """A pre-admission operation was interrupted and may be safely retried."""


class RemoteWorkerAuthenticationError(RemoteInvokeError):
    """A worker needs an explicit authentication or authorization repair."""


class RemoteLocalPreparationError(RemoteInvokeError):
    """A primary-side file or encoding failure, not a remote outage."""


def is_transient_transport_error(error: BaseException | None) -> bool:
    """Classify errors from network I/O, never local file operations or error text."""
    # HTTPError is a URLError too. Evaluate its explicit status first.
    if isinstance(error, HTTPError):
        return error.code in {408, 429, 500, 502, 503, 504}
    if isinstance(error, URLError):
        # urllib wraps the actual socket/TLS failure in reason, not __cause__.
        error = error.reason
    if isinstance(error, ssl.SSLError):
        return isinstance(error, ssl.SSLEOFError)
    if isinstance(error, (TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected, socket.gaierror)):
        return True
    return isinstance(error, OSError) and error.errno in {
        errno.ENETDOWN,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
        errno.ETIMEDOUT,
    }


def is_transient_remote_error(error: Exception) -> bool:
    """Preserve retryability through generic RemoteInvokeError wrappers only.

    Callers must establish that graph admission is not uncertain before retrying.
    Explicit permanent or uncertain subclasses are never traversed.
    """
    cause: BaseException | None = error
    seen: set[int] = set()
    while type(cause) is RemoteInvokeError:
        if id(cause) in seen:
            return False
        seen.add(id(cause))
        cause = cause.__cause__
    return isinstance(cause, RemoteRetryableError) or (bool(seen) and is_transient_transport_error(cause))
