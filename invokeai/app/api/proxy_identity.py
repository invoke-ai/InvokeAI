"""Sign-in through a trusted authentication proxy (Authelia, authentik, oauth2-proxy, ...).

The proxy tells InvokeAI who the person is in HTTP headers. Anyone who can reach the server directly could send the same
headers, so they count only when the TCP peer is one of `proxy_auth_trusted_networks`; the identity of such a request is
placed in the ASGI scope (`proxy_identity_of`), and the headers themselves never reach the application.
"""

import ipaddress
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from email.header import decode_header, make_header
from typing import TYPE_CHECKING, Any, Awaitable, Callable, MutableMapping, Optional, Union

from invokeai.app.services.users.users_common import (
    PROXY_PROVIDER,
    ExternalIdentity,
    UserDTO,
    emails_equal_ignoring_ascii_case,
    trim_identity_value,
    validate_email_with_special_domains,
)
from invokeai.backend.util.logging import InvokeAILogger

if TYPE_CHECKING:
    from invokeai.app.services.config.config_default import InvokeAIAppConfig
    from invokeai.app.services.users.users_base import UserServiceBase

logger = InvokeAILogger.get_logger()

PROXY_IDENTITY_SCOPE_KEY = "invokeai.proxy_identity"

MAX_HEADER_VALUE_LENGTH = 255
_ENCODED_WORD_RE = re.compile(r"=\?[^?\s]+\?[bBqQ]\?[^?\s]*\?=")
# Remembering untrusted peers only stops a log flood; it must not grow with the number of addresses that ever connected.
MAX_WARNED_PEERS = 256

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]
IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]


@dataclass(frozen=True)
class ProxyIdentity:
    subject: str  # the key header's value: user header (ID mode) or email header (email mode)
    email: Optional[str]  # the email header's value, raw (in email mode equal to subject)
    name: Optional[str]  # the name header's value
    by_email: bool  # email mode


def proxy_identity_of(scope: Scope) -> Optional[ProxyIdentity]:
    """The identity the proxy vouched for on this request, or None."""
    identity = scope.get(PROXY_IDENTITY_SCOPE_KEY)
    return identity if isinstance(identity, ProxyIdentity) else None


def _normalized_email(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    try:
        return validate_email_with_special_domains(raw)
    except ValueError:
        return None


def external_identity_of(identity: ProxyIdentity) -> ExternalIdentity:
    """The identity as the users service takes it.

    In email mode an email that does not validate leaves `email` None with the raw value as the subject: such an
    identity names no account, and the caller refuses it (`email_missing`).
    """
    if identity.by_email:
        email = _normalized_email(identity.subject)
        return ExternalIdentity(
            provider=PROXY_PROVIDER,
            subject=email or identity.subject,
            email=email,
            email_verified=True,
            name=identity.name,
            by_email=True,
        )
    return ExternalIdentity(
        provider=PROXY_PROVIDER,
        subject=identity.subject,
        email=_normalized_email(identity.email),
        email_verified=True,
        name=identity.name,
    )


def proxy_identity_names_account(
    identity: ProxyIdentity, *, user_id: str | None, email: str | None, users: "UserServiceBase"
) -> bool:
    """Whether the proxy says this request is the account `user_id` with `email`; `user_id` is None for an account that
    does not exist yet, which an identity named by id can never be."""
    external = external_identity_of(identity)
    if external.by_email:
        return (
            external.email is not None and email is not None and emails_equal_ignoring_ascii_case(external.email, email)
        )
    return user_id is not None and users.identity_owner(PROXY_PROVIDER, external.subject) == user_id


def proxy_identity_names_user(identity: ProxyIdentity, user: UserDTO, users: "UserServiceBase") -> bool:
    """Whether the proxy says this request is `user`: the binding between a held token and the proxy's identity."""
    return proxy_identity_names_account(identity, user_id=user.user_id, email=user.email, users=users)


class ProxyAuthConfigError(ValueError):
    """The proxy sign-in settings are enabled but unusable."""


def is_proxy_auth_enabled(config: "InvokeAIAppConfig") -> bool:
    return bool(config.proxy_auth_user_header or config.proxy_auth_email_header)


def check_proxy_auth_config(config: "InvokeAIAppConfig") -> None:
    """Refuse a configuration that would let proxy sign-in run unprotected, and log the mode once.

    This is not a field validator: `update_config` validates partial values, so the combination can only be judged
    on the finished config.
    """
    if not is_proxy_auth_enabled(config):
        return
    if not config.proxy_auth_trusted_networks:
        raise ProxyAuthConfigError(
            "Proxy sign-in is enabled (proxy_auth_user_header / proxy_auth_email_header) but "
            "proxy_auth_trusted_networks is empty. List the address of your authentication proxy as InvokeAI sees it, "
            "for example proxy_auth_trusted_networks: ['172.18.0.5'], or remove the proxy_auth_* header settings. "
            "List the proxy alone, not the network it runs in: every address listed can sign in as anyone."
        )
    if not config.multiuser:
        raise ProxyAuthConfigError(
            "Proxy sign-in requires multiuser mode, but multiuser is false. Set multiuser: true, or remove the "
            "proxy_auth_* header settings."
        )
    mode = "ID" if config.proxy_auth_user_header else "email"
    headers = ", ".join(
        f"{label}={name}"
        for label, name in (
            ("user", config.proxy_auth_user_header),
            ("email", config.proxy_auth_email_header),
            ("name", config.proxy_auth_name_header),
        )
        if name
    )
    logger.info(
        f"Proxy sign-in enabled ({mode} mode): headers {headers}; "
        f"trusted networks {', '.join(config.proxy_auth_trusted_networks)}"
    )


class _BadValue(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason


class _InvalidProxyHeader(Exception):
    """The trusted proxy sent a header the request cannot be trusted with."""

    def __init__(self, header: bytes, reason: str) -> None:
        super().__init__(reason)
        self.header = header
        self.reason = reason


def _decode_value(raw: bytes, *, decode_words: bool) -> str:
    """The header's text. `decode_words` additionally resolves RFC 2047 encoded-words, which Tailscale uses for
    names that are not ASCII; key headers are compared as sent."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _BadValue("is not valid UTF-8") from None
    # Encoded-words are ASCII by construction: a value with other characters is plain text that merely contains "=?".
    if decode_words and text.isascii() and "=?" in text:
        try:
            text = str(make_header(decode_header(text)))
            # The decoder passes an encoded-word it cannot decode (bad base64) through unchanged or as nothing.
            if _ENCODED_WORD_RE.search(text) or not text.strip():
                raise ValueError
        except Exception:
            raise _BadValue("holds an undecodable encoded-word") from None
    text = trim_identity_value(text)
    if len(text) > MAX_HEADER_VALUE_LENGTH:
        raise _BadValue(f"is longer than {MAX_HEADER_VALUE_LENGTH} characters")
    if any(unicodedata.category(c) == "Cc" for c in text):
        raise _BadValue("contains a control character")
    return text


class ProxyIdentityMiddleware:
    """Reads the identity headers of a trusted proxy into the scope and removes them from every request.

    Must wrap uvicorn's own `ProxyHeadersMiddleware`, never sit inside it: that one rewrites `scope["client"]` from
    `X-Forwarded-For`, and whoever can set that header would then pick the peer this middleware trusts. Outside it,
    `scope["client"]` is the real TCP peer.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        user_header: Optional[str],
        email_header: Optional[str],
        name_header: Optional[str],
        trusted_networks: list[str],
    ) -> None:
        self.app = app
        self._user = user_header.lower().encode("latin-1") if user_header else None
        self._email = email_header.lower().encode("latin-1") if email_header else None
        self._name = name_header.lower().encode("latin-1") if name_header else None
        self._configured = {h for h in (self._user, self._email, self._name) if h is not None}
        self._by_email = self._user is None
        self._networks: list[IPNetwork] = [ipaddress.ip_network(n, strict=False) for n in trusted_networks]
        self._name_decoded_leniently = self._name is not None and self._name not in (self._user, self._email)
        self._warned: OrderedDict[str, None] = OrderedDict()
        self._reported: OrderedDict[tuple[bytes, str], None] = OrderedDict()

    @classmethod
    def from_config(cls, app: ASGIApp, config: "InvokeAIAppConfig") -> "ProxyIdentityMiddleware":
        return cls(
            app,
            user_header=config.proxy_auth_user_header,
            email_header=config.proxy_auth_email_header,
            name_header=config.proxy_auth_name_header,
            trusted_networks=config.proxy_auth_trusted_networks,
        )

    def _is_trusted(self, client: Any) -> bool:
        if not client:
            return False
        try:
            address = ipaddress.ip_address(client[0])
        except ValueError:
            return False
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        return any(address in network for network in self._networks)

    def _report_once(self, header: bytes, reason: str, outcome: str) -> None:
        """Log a misbehaving header once per header and reason: a proxy repeats it on every request. The value is
        never logged."""
        key = (header, reason)
        if key in self._reported:
            return
        self._reported[key] = None
        if len(self._reported) > MAX_WARNED_PEERS:
            self._reported.popitem(last=False)
        logger.warning(
            f"The authentication proxy's header '{header.decode('latin-1')}' {reason}; {outcome}. "
            "This is logged once per header and reason."
        )

    def _warn_once(self, client: Any) -> None:
        peer = str(client[0]) if client else "unknown"
        if peer in self._warned:
            return
        self._warned[peer] = None
        if len(self._warned) > MAX_WARNED_PEERS:
            self._warned.popitem(last=False)
        logger.warning(
            f"Ignored proxy sign-in headers from {peer}, which is not in proxy_auth_trusted_networks. "
            "If this is your authentication proxy, add its address there."
        )

    def _read_identity(self, headers: list[tuple[bytes, bytes]]) -> Optional[ProxyIdentity]:
        values: dict[bytes, list[bytes]] = {}
        for name, value in headers:
            if name in self._configured:
                values.setdefault(name, []).append(value)

        decoded: dict[bytes, Optional[str]] = {}
        for name, occurrences in values.items():
            if len(occurrences) > 1:
                raise _InvalidProxyHeader(name, "was sent more than once")
            # A display name is cosmetic: a bad one is dropped rather than locking the person out.
            lenient = name == self._name and self._name_decoded_leniently
            try:
                value = _decode_value(occurrences[0], decode_words=lenient)
                # Spaces of any kind alone name nobody.
                decoded[name] = value if value.strip() else None
            except _BadValue as e:
                if not lenient:
                    raise _InvalidProxyHeader(name, e.reason) from None
                self._report_once(name, e.reason, "the value is ignored")
                decoded[name] = None

        def get(name: Optional[bytes]) -> Optional[str]:
            return decoded.get(name) if name is not None else None

        email = get(self._email)
        subject = email if self._by_email else get(self._user)
        if subject is None:
            return None
        return ProxyIdentity(subject=subject, email=email, name=get(self._name), by_email=self._by_email)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = list(scope.get("headers", ()))
        had_identity_headers = any(name in self._configured for name, _ in headers)
        # The scope is changed in place (the header list is replaced, never edited): uvicorn's access log reads the
        # `client` that `ProxyHeadersMiddleware` rewrites further in, and a copy of the scope would hide that from it.
        scope["headers"] = [(n, v) for n, v in headers if n not in self._configured]
        # A client must not be able to plant an identity of its own in the scope.
        scope.pop(PROXY_IDENTITY_SCOPE_KEY, None)

        if had_identity_headers:
            client = scope.get("client")
            if self._is_trusted(client):
                try:
                    identity = self._read_identity(headers)
                except _InvalidProxyHeader as e:
                    self._report_once(e.header, e.reason, "the request is refused")
                    await self._refuse(scope, send)
                    return
                if identity is not None:
                    scope[PROXY_IDENTITY_SCOPE_KEY] = identity
            else:
                self._warn_once(client)

        await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(scope: Scope, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b"Bad Request: invalid proxy sign-in headers"
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
