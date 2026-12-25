"""Administrator-approved Remote Worker destinations, independent of network I/O."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
RemoteWorkerSecurityMode = Literal["restricted", "trusted_lan"]
_LAN_NETWORKS = tuple(
    ipaddress.ip_network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


def _is_lan_address(address: IPAddress) -> bool:
    return any(address in network for network in _LAN_NETWORKS)


_AUTHORITY = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(?::[0-9]+)?")
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_BASE_PATH = re.compile(r"(?:/[A-Za-z0-9._~-]+)*")
_NUMERIC_HOST = re.compile(r"(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*")


def vault_path_for_root(root: Path) -> Path:
    """Locate persisted Remote Workers data without initializing the credential vault."""
    return root / "remote_workers" / "credentials.enc"


class RemoteWorkerPolicyError(ValueError):
    """A Remote Worker destination is invalid or not authorized."""


class RemoteWorkersDisabledError(RemoteWorkerPolicyError):
    """The administrator has disabled Remote Workers on this instance."""


def require_remote_workers_enabled(config: object) -> None:
    """Fail closed independently of user settings, authentication and LAN policy."""
    if getattr(config, "remote_workers_enabled", False) is not True:
        raise RemoteWorkersDisabledError("Remote Workers are disabled by the administrator.")


class RemoteModelTransfersDisabledError(RemoteWorkerPolicyError):
    """The administrator has not enabled automatic Remote Worker model transfers."""


def require_remote_model_transfer_enabled(config: object) -> None:
    """Both administrator switches are required; user preferences cannot grant access."""
    require_remote_workers_enabled(config)
    if getattr(config, "remote_worker_auto_transfer_enabled", False) is not True:
        raise RemoteModelTransfersDisabledError(
            "Automatic Remote Worker model transfers are disabled by the administrator. "
            "Install the required model on the worker or ask the administrator to enable model transfers."
        )


def _address(value: str) -> IPAddress:
    if "%" in value:
        raise RemoteWorkerPolicyError("Scoped IP addresses are not supported for Remote Workers.")
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise RemoteWorkerPolicyError("Remote Worker address pins must be IP literals.") from exc
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if address.is_unspecified or address.is_multicast or address.is_link_local or address.is_reserved:
        raise RemoteWorkerPolicyError("Remote Worker address is not an eligible unicast address.")
    return address


def _hostname(value: str) -> str:
    host = value.lower()
    if len(host) > 253 or not all(_LABEL.fullmatch(label) for label in host.split(".")):
        raise RemoteWorkerPolicyError("Invalid Remote Worker hostname.")
    if _NUMERIC_HOST.fullmatch(host) or host.rsplit(".", 1)[-1].isdigit():
        raise RemoteWorkerPolicyError("Use canonical IP literals, not alternate numeric hostnames.")
    return host


def _parse_url(value: str) -> tuple[str, str, int, str, IPAddress | None]:
    url = value.strip()
    if not url or not url.isascii() or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise RemoteWorkerPolicyError("Invalid Remote Worker URL.")
    if any(c in url for c in "\\%?#@"):
        raise RemoteWorkerPolicyError("Worker URLs cannot contain credentials, escapes, queries or fragments.")
    try:
        parsed = urlsplit(url)
        port = parsed.port
        host = parsed.hostname
    except ValueError as exc:
        raise RemoteWorkerPolicyError("Invalid Remote Worker URL.") from exc
    if parsed.scheme not in {"http", "https"} or not host or not _AUTHORITY.fullmatch(parsed.netloc):
        raise RemoteWorkerPolicyError("Remote Workers require an HTTP or HTTPS base URL.")
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    if not 1 <= port <= 65535:
        raise RemoteWorkerPolicyError("Invalid Remote Worker port.")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        address = _address(host)
        host = str(literal)
    else:
        address = None
        host = _hostname(host)

    path = parsed.path.removesuffix("/")
    if not _BASE_PATH.fullmatch(path) or any(part in {".", ".."} for part in path.split("/")):
        raise RemoteWorkerPolicyError("Invalid Remote Worker base path.")
    return parsed.scheme, host, port, path, address


@dataclass(frozen=True)
class WorkerDestination:
    scheme: str
    host: str
    port: int
    base_path: str
    addresses: frozenset[IPAddress]
    trusted_lan: bool = False

    @property
    def base_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        default_port = 443 if self.scheme == "https" else 80
        authority = host if self.port == default_port else f"{host}:{self.port}"
        return f"{self.scheme}://{authority}{self.base_path}"

    def check_peer(self, address: str, port: int) -> None:
        """Require an exact administrator-approved address and port."""
        peer = _address(address)
        if self.trusted_lan:
            allowed = _is_lan_address(peer) and (not self.addresses or peer in self.addresses)
        else:
            allowed = peer in self.addresses
        if port != self.port or not allowed:
            raise RemoteWorkerPolicyError("Remote Worker peer address or port is not authorized.")


def canonical_worker_url(url: str) -> str:
    """Canonical identity for a worker base URL, without granting authorization."""
    scheme, host, port, path, literal = _parse_url(url)
    addresses = frozenset({literal}) if literal is not None else frozenset()
    return WorkerDestination(scheme, host, port, path, addresses).base_url


class WorkerDestinationPolicy:
    """Restricted by default; an administrator can explicitly trust private LAN destinations.

    An explicit nonempty allowlist always takes precedence. With an empty allowlist,
    trusted_lan permits RFC 1918 IPv4 and unique-local IPv6 only. Hostname admission
    is provisional: the transport must validate every DNS answer and connected peer.
    Neither construction nor authorization performs DNS or opens sockets.
    """

    def __init__(
        self,
        allowed_urls: Sequence[str],
        hostname_addresses: Mapping[str, Sequence[str]],
        *,
        mode: RemoteWorkerSecurityMode = "restricted",
    ) -> None:
        if mode not in {"restricted", "trusted_lan"}:
            raise RemoteWorkerPolicyError("Invalid Remote Worker security mode.")
        self._allow_lan = mode == "trusted_lan" and not allowed_urls
        pins: dict[str, frozenset[IPAddress]] = {}
        for name, addresses in hostname_addresses.items():
            host = _hostname(name)
            if host in pins or not addresses:
                raise RemoteWorkerPolicyError("Each hostname must have one non-empty set of address pins.")
            pins[host] = frozenset(_address(address) for address in addresses)

        self._pins = pins
        self._destinations: dict[tuple[str, str, int, str], WorkerDestination] = {}
        for url in allowed_urls:
            scheme, host, port, path, literal = _parse_url(url)
            addresses = frozenset({literal}) if literal is not None else pins.get(host)
            if not addresses:
                raise RemoteWorkerPolicyError("Approved Remote Worker hostnames require explicit address pins.")
            self._destinations[(scheme, host, port, path)] = WorkerDestination(scheme, host, port, path, addresses)

    def authorize(self, url: str) -> WorkerDestination:
        scheme, host, port, path, literal = _parse_url(url)
        destination = self._destinations.get((scheme, host, port, path))
        if destination is not None:
            return destination
        if not self._allow_lan:
            raise RemoteWorkerPolicyError("Remote Worker destination is not authorized by the administrator.")
        addresses = frozenset({literal}) if literal is not None else self._pins.get(host, frozenset())
        if any(not _is_lan_address(address) for address in addresses):
            raise RemoteWorkerPolicyError("Remote Worker destination is not authorized in Trusted LAN mode.")
        return WorkerDestination(scheme, host, port, path, addresses, trusted_lan=True)


# Keep temporary transfer endpoints separate from the ordinary InvokeAI API.
TRANSFER_PORT_MIN = 32768
TRANSFER_PORT_MAX = 65535
_TRANSFER_TOKEN_PATH = re.compile(r"/[A-Za-z0-9_-]{43}")


def _transfer_origin(host: str) -> str:
    # Hosts are bare IP literals or DNS names, never URLs or host:port strings.
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        authority = _hostname(host)
    else:
        _address(host)
        authority = f"[{literal}]" if literal.version == 6 else str(literal)
    return f"http://{authority}:{TRANSFER_PORT_MIN}"


class TransferSourcePolicy:
    """Authorize temporary transfer origins independently of ordinary downloads.

    A populated source allowlist overrides Trusted LAN discovery. The temporary
    token path is checked separately, and each connection must enforce peer pins.
    """

    def __init__(
        self,
        allowed_hosts: Sequence[str],
        hostname_addresses: Mapping[str, Sequence[str]],
        *,
        mode: RemoteWorkerSecurityMode = "restricted",
    ) -> None:
        self._policy = WorkerDestinationPolicy(
            [_transfer_origin(host) for host in allowed_hosts], hostname_addresses, mode=mode
        )

    def authorize(self, base_url: str) -> WorkerDestination:
        scheme, host, port, path, _ = _parse_url(base_url)
        if not TRANSFER_PORT_MIN <= port <= TRANSFER_PORT_MAX or not _TRANSFER_TOKEN_PATH.fullmatch(path):
            raise RemoteWorkerPolicyError("Invalid temporary model transfer port or token path.")
        # Authorize the host with the same address policy as worker connections,
        # then narrow the result to the actual scheme, port and token path.
        approved = self._policy.authorize(_transfer_origin(host))
        return WorkerDestination(scheme, host, port, path, approved.addresses, approved.trusted_lan)


def canonical_model_transfer_host(value: str) -> str:
    """Validate an administrator-selected bare IPv4 address or hostname."""
    host = value.strip()
    if not host:
        return ""
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        return _hostname(host)
    if not isinstance(literal, ipaddress.IPv4Address):
        raise RemoteWorkerPolicyError("Model Transfer Host requires an IPv4 address or hostname.")
    return str(_address(host))


def resolve_model_transfer_host(requested: str, configured: str) -> str:
    """An empty override uses the administrator's host or automatic routing."""
    approved = canonical_model_transfer_host(configured)
    candidate = canonical_model_transfer_host(requested)
    if candidate and candidate != approved:
        raise RemoteWorkerPolicyError("Model Transfer Host is not authorized by the administrator.")
    return approved
