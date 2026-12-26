"""Native OpenID Connect sign-in (authorization code flow with PKCE).

`OidcService` talks to one identity provider: discovery, signing keys, the authorization URL, the code exchange and the
verification of the ID token. It holds the verified identities between the callback and the session exchange
(`TicketStore`). The routes that drive it live in `invokeai/app/api/routers/oidc_auth.py`.
"""

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from http.cookiejar import DefaultCookiePolicy
from typing import TYPE_CHECKING, Any, Callable, Generic, TypeVar
from urllib.parse import quote, urlsplit

import jwt
import requests
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from invokeai.app.services.config.config_default import is_loopback_host
from invokeai.app.services.users.users_common import (
    ExternalIdentity,
    trim_identity_value,
    validate_email_with_special_domains,
)
from invokeai.backend.util.logging import InvokeAILogger

if TYPE_CHECKING:
    from invokeai.app.services.config.config_default import InvokeAIAppConfig
    from invokeai.app.services.invoker import Invoker

logger = InvokeAILogger.get_logger()

CALLBACK_PATH = "/api/v1/auth/oidc/callback"

DISCOVERY_TTL_SECONDS = 3600
JWKS_REFETCH_COOLDOWN_SECONDS = 60
# A failed fetch is remembered this long, so a provider that is down is not asked again by every request.
FETCH_FAILURE_TTL_SECONDS = 15
# The previous metadata or keys keep serving while a refresh fails, up to this age.
STALE_LIMIT_SECONDS = 24 * 3600
CLOCK_LEEWAY_SECONDS = 60
TICKET_LIFETIME_SECONDS = 300
MAX_TICKETS = 256
# (connect, read) of every single socket operation, and the deadline for a whole request including its body: the
# provider is a third party this server waits on while the person's browser waits on it.
REQUEST_TIMEOUT = (5, 5)
REQUEST_DEADLINE_SECONDS = 20
# How long a caller waits for a fetch another request is making. Each waiter holds a threadpool thread, so this is
# shorter than the deadline of the fetch itself.
FETCH_WAIT_SECONDS = 5
# `_read_limited` checks the deadline between chunks: small chunks keep a slow trickle from overshooting it by much.
READ_CHUNK_BYTES = 4096
MAX_RESPONSE_BYTES = 1024 * 1024
MIN_RSA_KEY_BITS = 2048
MAX_SUBJECT_LENGTH = 255

SUPPORTED_ALGORITHMS = ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512")
_EC_CURVES = {"ES256": "secp256r1", "ES384": "secp384r1", "ES512": "secp521r1"}

OidcErrorCode = str  # "unavailable", "token_exchange_failed" or "invalid_id_token"


class OidcError(Exception):
    """A step of the sign-in failed. `code` is the `oidc_error` the browser is sent back with."""

    def __init__(self, code: OidcErrorCode, detail: str) -> None:
        super().__init__(detail)
        self.code = code


class OidcConfigError(ValueError):
    """The OpenID Connect settings are enabled but unusable."""


@dataclass(frozen=True)
class CookieSpec:
    name: str
    path: str
    secure: bool


def _cookie_spec(config: "InvokeAIAppConfig", name: str, route: str) -> CookieSpec:
    if urlsplit(config.oidc_redirect_url or "").scheme == "https":
        # `__Host-` makes the browser accept the cookie only as Secure, with Path=/ and no Domain, and refuse one a
        # sibling subdomain tries to set.
        return CookieSpec(f"__Host-{name}", "/", True)
    return CookieSpec(name, (config.base_url or "") + route, False)


def flow_cookie(config: "InvokeAIAppConfig") -> CookieSpec:
    """The cookie that carries a sign-in in flight from `/start` to `/callback`."""
    return _cookie_spec(config, "invokeai_oidc_flow", "/api/v1/auth/oidc")


def ticket_cookie(config: "InvokeAIAppConfig") -> CookieSpec:
    """The cookie that carries the handle of the verified identity from `/callback` to the session exchange."""
    return _cookie_spec(config, "invokeai_oidc_ticket", "/api/v1/auth/external")


def is_oidc_enabled(config: "InvokeAIAppConfig") -> bool:
    return bool(config.oidc_issuer)


def oidc_root_url(config: "InvokeAIAppConfig") -> str:
    """Where the callback sends the browser back: the origin of the redirect URL plus `base_url` and `/`."""
    if config.oidc_redirect_url is None:
        raise OidcConfigError("oidc_redirect_url is not set")
    parts = urlsplit(config.oidc_redirect_url)
    return f"{parts.scheme}://{parts.netloc}{config.base_url or ''}/"


def expected_redirect_path(config: "InvokeAIAppConfig") -> str:
    return (config.base_url or "") + CALLBACK_PATH


def check_oidc_config(config: "InvokeAIAppConfig") -> None:
    """Refuse a half-configured or inconsistent setup, and log that OpenID Connect is on.

    Not a field validator: `update_config` validates partial values, so the combination can only be judged on the
    finished config.
    """
    required = {
        "oidc_issuer": config.oidc_issuer,
        "oidc_client_id": config.oidc_client_id,
        "oidc_redirect_url": config.oidc_redirect_url,
    }
    if not any((*required.values(), config.oidc_client_secret)):
        return
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise OidcConfigError(
            f"OpenID Connect sign-in is partly configured: {', '.join(missing)} must be set as well. "
            "Set oidc_issuer, oidc_client_id and oidc_redirect_url together, or remove the oidc_* settings."
        )
    if not config.multiuser:
        raise OidcConfigError(
            "OpenID Connect sign-in requires multiuser mode, but multiuser is false. Set multiuser: true, or remove "
            "the oidc_* settings."
        )
    path = urlsplit(config.oidc_redirect_url or "").path
    expected = expected_redirect_path(config)
    if path != expected:
        message = (
            f"oidc_redirect_url must have the path '{expected}' (its path is '{path or '/'}'): that is where InvokeAI "
            "receives the provider's response."
        )
        prefix = path.removesuffix(CALLBACK_PATH)
        if prefix != path and prefix:
            message += (
                f" The path ends with '{CALLBACK_PATH}' but has the prefix '{prefix}': if InvokeAI is served under "
                f"'{prefix}', set base_url to '{prefix}'."
            )
        raise OidcConfigError(message)
    logger.info(f"OpenID Connect sign-in enabled with {config.oidc_issuer}; redirect URL {config.oidc_redirect_url}")


@dataclass(frozen=True)
class AuthorizationRequest:
    url: str
    state: str
    nonce: str
    code_verifier: str


@dataclass(frozen=True)
class _Metadata:
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    userinfo_endpoint: str | None
    algorithms: tuple[str, ...]
    token_auth_methods: tuple[str, ...]


@dataclass(frozen=True)
class TicketClaim:
    """A ticket taken out of the store: nobody else can use it until it is put back."""

    handle: str
    identity: ExternalIdentity
    expires: float


class TicketStore:
    """Verified identities waiting for the session exchange: in memory, bounded, safe to use from the threadpool."""

    def __init__(
        self,
        *,
        lifetime: float = TICKET_LIFETIME_SECONDS,
        capacity: int = MAX_TICKETS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lifetime = lifetime
        self._capacity = capacity
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[ExternalIdentity, float]] = OrderedDict()

    def add(self, identity: ExternalIdentity) -> str:
        handle = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            self._drop_expired(now)
            self._make_room()
            self._entries[handle] = (identity, now + self._lifetime)
        return handle

    def claim(self, handle: str) -> TicketClaim | None:
        """Take the ticket out of the store. Of any number of concurrent callers, at most one gets it."""
        with self._lock:
            entry = self._entries.pop(handle, None)
        if entry is None or entry[1] <= self._clock():
            return None
        return TicketClaim(handle, entry[0], entry[1])

    def restore(self, claim: TicketClaim) -> None:
        """Put a claimed ticket back with its original expiry, for a refusal the person can still act on."""
        now = self._clock()
        if claim.expires <= now:
            return
        with self._lock:
            self._drop_expired(now)
            self._make_room()
            self._entries[claim.handle] = (claim.identity, claim.expires)

    def _make_room(self) -> None:
        while len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)

    def _drop_expired(self, now: float) -> None:
        # A restored entry sits behind newer ones with a later expiry, so the order is not the expiry order.
        for handle in [h for h, (_, expires) in self._entries.items() if expires <= now]:
            del self._entries[handle]


def _pkce_challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


def _is_acceptable_url(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    parts = urlsplit(url)
    if not parts.hostname or parts.scheme not in ("http", "https"):
        return False
    return parts.scheme == "https" or is_loopback_host(parts.hostname)


def _string_list(value: Any) -> list[str] | None:
    return value if isinstance(value, list) and all(isinstance(item, str) for item in value) else None


T = TypeVar("T")


class _Fetched(Generic[T]):
    """One thing fetched from the provider (its metadata, its keys) and kept for `ttl` seconds.

    - Single flight: one caller fetches, the others wait for its result instead of fetching themselves, and no lock is
      held while the request runs, so callers that need other cached data are never blocked behind it.
    - A failure is remembered for `FETCH_FAILURE_TTL_SECONDS`: a provider that is down answers every caller at once.
    - While a refresh fails, the previous value keeps serving for up to `STALE_LIMIT_SECONDS`.
    """

    def __init__(self, name: str, fetch: Callable[[], T], clock: Callable[[], float], ttl: float) -> None:
        self._name = name
        self._fetch = fetch
        self._clock = clock
        self._ttl = ttl
        self._lock = threading.Lock()
        self._value: T | None = None
        self._fetched_at = float("-inf")
        self._attempted_at = float("-inf")
        self._failure: OidcError | None = None
        self._failed_at = float("-inf")
        self._flight: threading.Event | None = None

    def get(self) -> T:
        return self._obtain(cooldown=None)

    def refresh(self, cooldown: float) -> T:
        """Fetch again unless a fetch was attempted less than `cooldown` seconds ago."""
        return self._obtain(cooldown=cooldown)

    def _obtain(self, *, cooldown: float | None) -> T:
        deadline = time.monotonic() + REQUEST_DEADLINE_SECONDS
        while True:
            with self._lock:
                now = self._clock()
                flight = self._flight
                if flight is None:
                    if cooldown is None:
                        if self._value is not None and now - self._fetched_at < self._ttl:
                            return self._value
                        if self._failure is not None and now - self._failed_at < FETCH_FAILURE_TTL_SECONDS:
                            return self._served_or_raise(now, self._failure)
                    elif now - self._attempted_at < cooldown:
                        return self._served_or_raise(now, self._failure)
                    self._flight = threading.Event()
                    self._attempted_at = now
                    break
            if not flight.wait(max(0.0, min(FETCH_WAIT_SECONDS, deadline - time.monotonic()))):
                with self._lock:
                    timeout = OidcError("unavailable", f"Timed out waiting for the provider's {self._name}")
                    return self._served_or_raise(self._clock(), timeout)
        return self._lead()

    def _lead(self) -> T:
        flight = self._flight
        assert flight is not None
        try:
            value = self._fetch()
        except OidcError as e:
            with self._lock:
                self._failure, self._failed_at = e, self._clock()
                if self._value is not None and self._failed_at - self._fetched_at < STALE_LIMIT_SECONDS:
                    # Once per failed fetch, not once per request that is answered from the old value meanwhile.
                    logger.warning(
                        f"The OpenID Connect provider's {self._name} could not be refreshed ({e}); using the old one"
                    )
                return self._served_or_raise(self._failed_at, e)
        else:
            with self._lock:
                self._value, self._fetched_at, self._failure = value, self._clock(), None
            return value
        finally:
            with self._lock:
                self._flight = None
            flight.set()

    def _served_or_raise(self, now: float, failure: OidcError | None) -> T:
        if self._value is not None and now - self._fetched_at < STALE_LIMIT_SECONDS:
            return self._value
        if failure is None:
            raise OidcError("unavailable", f"The provider's {self._name} is not available")
        raise OidcError(failure.code, str(failure))


@dataclass(frozen=True)
class _SigningKey:
    jwk: jwt.PyJWK
    algorithm: str | None  # the JWK's `alg`
    operations: tuple[str, ...] | None  # the JWK's `key_ops`


class OidcService:
    """The OpenID Connect relying party for one provider.

    `session` is the HTTP client for every request to the provider; tests inject one that serves the provider
    in-process. The service closes it in `stop()`. `monotonic` times the caches.
    """

    def __init__(
        self,
        config: "InvokeAIAppConfig",
        *,
        session: requests.Session | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (config.oidc_issuer and config.oidc_client_id and config.oidc_redirect_url):
            raise OidcConfigError("oidc_issuer, oidc_client_id and oidc_redirect_url must all be set")
        self._issuer = config.oidc_issuer
        self._client_id = config.oidc_client_id
        self._client_secret = config.oidc_client_secret
        self._redirect_url = config.oidc_redirect_url
        self._scopes = list(config.oidc_scopes)
        self._session = session or requests.Session()
        # One session serves every person who signs in: whatever cookies the provider sets must not reach another.
        self._session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
        self.tickets = TicketStore(clock=monotonic)
        self._discovery = _Fetched("discovery document", self._fetch_metadata, monotonic, DISCOVERY_TTL_SECONDS)
        self._keys = _Fetched("signing keys", self._fetch_keys, monotonic, DISCOVERY_TTL_SECONDS)

    def stop(self, invoker: "Invoker | None" = None) -> None:
        self._session.close()

    # --- HTTP -----------------------------------------------------------------------------------------------

    def _request(self, method: str, url: str, error_code: OidcErrorCode, **kwargs: Any) -> dict[str, Any]:
        """A JSON object from the provider. A transport failure or an unusable answer raises `OidcError`."""
        deadline = time.monotonic() + REQUEST_DEADLINE_SECONDS
        try:
            with self._session.request(
                method, url, timeout=REQUEST_TIMEOUT, allow_redirects=False, stream=True, **kwargs
            ) as response:
                body = self._read_limited(response, deadline)
                status = response.status_code
        except requests.RequestException as e:
            raise OidcError("unavailable", f"{method} {url} failed: {type(e).__name__}") from e
        if status != 200:
            raise OidcError(error_code, f"{method} {url} answered {status}")
        try:
            data = json.loads(body)
        except ValueError as e:
            raise OidcError(error_code, f"{url} did not answer with JSON") from e
        if not isinstance(data, dict):
            raise OidcError(error_code, f"{url} did not answer with a JSON object")
        return data

    @staticmethod
    def _read_limited(response: requests.Response, deadline: float) -> bytes:
        body = bytearray()
        for chunk in response.iter_content(chunk_size=READ_CHUNK_BYTES):
            body.extend(chunk)
            if len(body) > MAX_RESPONSE_BYTES:
                raise requests.RequestException("response too large")
            if time.monotonic() > deadline:
                raise requests.RequestException("response too slow")
        return bytes(body)

    # --- discovery and keys ---------------------------------------------------------------------------------

    def _fetch_metadata(self) -> _Metadata:
        url = f"{self._issuer.rstrip('/')}/.well-known/openid-configuration"
        doc = self._request("GET", url, "unavailable")
        if doc.get("issuer") != self._issuer:
            raise OidcError("unavailable", "The provider's discovery document names a different issuer")
        endpoints: dict[str, str] = {}
        for name in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            value = doc.get(name)
            if not _is_acceptable_url(value):
                raise OidcError("unavailable", f"The provider's discovery document has no usable {name}")
            endpoints[name] = value
        userinfo = doc.get("userinfo_endpoint")
        announced = _string_list(doc.get("id_token_signing_alg_values_supported"))
        algorithms = ("RS256",) if announced is None else tuple(a for a in SUPPORTED_ALGORITHMS if a in announced)
        methods = _string_list(doc.get("token_endpoint_auth_methods_supported"))
        return _Metadata(
            authorization_endpoint=endpoints["authorization_endpoint"],
            token_endpoint=endpoints["token_endpoint"],
            jwks_uri=endpoints["jwks_uri"],
            userinfo_endpoint=userinfo if _is_acceptable_url(userinfo) else None,
            algorithms=algorithms,
            # The default of the specification when the provider does not say.
            token_auth_methods=tuple(methods) if methods is not None else ("client_secret_basic",),
        )

    def _fetch_keys(self) -> tuple[_SigningKey, ...]:
        doc = self._request("GET", self._discovery.get().jwks_uri, "unavailable")
        items = doc.get("keys")
        keys: list[_SigningKey] = []
        skipped = 0
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                jwk = jwt.PyJWK.from_dict(item)
            except Exception:  # a key of a type this service does not use, or a malformed one
                skipped += 1
                continue
            operations = item.get("key_ops")
            keys.append(
                _SigningKey(
                    jwk=jwk,
                    algorithm=item.get("alg") if isinstance(item.get("alg"), str) else None,
                    operations=tuple(operations) if isinstance(operations, list) else None,
                )
            )
        if skipped:
            logger.warning(f"Skipped {skipped} key(s) of the OpenID Connect provider's key set that could not be read")
        if not keys:
            raise OidcError("invalid_id_token", "The provider's key set has no usable key")
        return tuple(keys)

    @staticmethod
    def _fits(key: _SigningKey, algorithm: str) -> bool:
        if key.jwk.public_key_use not in (None, "sig"):
            return False
        if key.algorithm is not None and key.algorithm != algorithm:
            return False
        if key.operations is not None and "verify" not in key.operations:
            return False
        material = key.jwk.key
        if algorithm.startswith("ES"):
            return isinstance(material, ec.EllipticCurvePublicKey) and material.curve.name == _EC_CURVES[algorithm]
        return isinstance(material, rsa.RSAPublicKey) and material.key_size >= MIN_RSA_KEY_BITS

    def _signing_key(self, kid: str | None, algorithm: str) -> Any:
        key = self._pick(self._keys.get(), kid, algorithm)
        if key is None and kid is not None:
            # An unknown kid may mean the provider rotated its keys; look again, but not for every forged token.
            key = self._pick(self._keys.refresh(JWKS_REFETCH_COOLDOWN_SECONDS), kid, algorithm)
        if key is None:
            raise OidcError("invalid_id_token", "No key of the provider verifies this token")
        return key.jwk.key

    def _pick(self, keys: tuple[_SigningKey, ...], kid: str | None, algorithm: str) -> _SigningKey | None:
        usable = [k for k in keys if self._fits(k, algorithm)]
        if kid is not None:
            matching = [k for k in usable if k.jwk.key_id == kid]
            return matching[0] if len(matching) == 1 else None
        return usable[0] if len(usable) == 1 else None

    # --- the flow -------------------------------------------------------------------------------------------

    def begin(self) -> AuthorizationRequest:
        """The authorization request for a new sign-in. Raises `OidcError("unavailable")` without discovery."""
        metadata = self._discovery.get()
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        params = {
            "response_type": "code",
            "client_id": self._client_id,
            "redirect_uri": self._redirect_url,
            "scope": " ".join(self._scopes),
            "state": state,
            "nonce": nonce,
            "code_challenge": _pkce_challenge(verifier),
            "code_challenge_method": "S256",
        }
        query = "&".join(f"{name}={quote(value, safe='')}" for name, value in params.items())
        separator = "&" if urlsplit(metadata.authorization_endpoint).query else "?"
        return AuthorizationRequest(f"{metadata.authorization_endpoint}{separator}{query}", state, nonce, verifier)

    def complete(self, code: str, *, nonce: str, code_verifier: str) -> ExternalIdentity:
        """Exchange the authorization code and verify the ID token. Raises `OidcError`."""
        metadata = self._discovery.get()
        tokens = self._exchange_code(metadata, code, code_verifier)
        id_token = tokens.get("id_token")
        if not isinstance(id_token, str):
            raise OidcError("token_exchange_failed", "The token response has no ID token")
        claims = self._verify_id_token(metadata, id_token, nonce)
        access_token = tokens.get("access_token")
        return self._identity(metadata, claims, access_token if isinstance(access_token, str) else None)

    def _exchange_code(self, metadata: _Metadata, code: str, code_verifier: str) -> dict[str, Any]:
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._redirect_url,
            "code_verifier": code_verifier,
        }
        kwargs: dict[str, Any] = {}
        if self._client_secret is None:
            form["client_id"] = self._client_id
        elif "client_secret_basic" in metadata.token_auth_methods or "client_secret_post" not in (
            metadata.token_auth_methods
        ):
            # RFC 6749 2.3.1: the credentials are form-urlencoded before they are Basic-encoded.
            kwargs["auth"] = (quote(self._client_id, safe=""), quote(self._client_secret, safe=""))
        else:
            form["client_id"] = self._client_id
            form["client_secret"] = self._client_secret
        tokens = self._request(
            "POST",
            metadata.token_endpoint,
            "token_exchange_failed",
            data=form,
            headers={"Accept": "application/json"},
            **kwargs,
        )
        token_type = tokens.get("token_type")
        if not isinstance(token_type, str) or token_type.lower() != "bearer":
            raise OidcError("token_exchange_failed", "The token response is not a bearer token response")
        return tokens

    def _verify_id_token(self, metadata: _Metadata, id_token: str, nonce: str) -> dict[str, Any]:
        def invalid(reason: str) -> OidcError:
            return OidcError("invalid_id_token", reason)

        try:
            header = jwt.get_unverified_header(id_token)
        except jwt.PyJWTError as e:
            raise invalid("The ID token is malformed") from e
        algorithm = header.get("alg")
        if algorithm not in metadata.algorithms:
            raise invalid(f"The ID token is signed with the algorithm {algorithm!r}, which the provider did not offer")
        kid = header.get("kid")
        key = self._signing_key(kid if isinstance(kid, str) else None, algorithm)
        try:
            claims = jwt.decode(
                id_token,
                key,
                algorithms=[algorithm],
                audience=self._client_id,
                issuer=self._issuer,
                leeway=CLOCK_LEEWAY_SECONDS,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as e:
            raise invalid(f"The ID token is not valid: {e}") from e

        received_nonce = claims.get("nonce")
        if not isinstance(received_nonce, str) or not hmac.compare_digest(
            received_nonce.encode("utf-8"), nonce.encode("utf-8")
        ):
            raise invalid("The ID token's nonce does not match this sign-in")
        audience = claims["aud"]
        authorized_party = claims.get("azp")
        if authorized_party is not None and authorized_party != self._client_id:
            raise invalid("The ID token was issued to another client")
        if isinstance(audience, list) and len(audience) > 1 and authorized_party is None:
            raise invalid("The ID token has several audiences and no authorized party")
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject.strip() or len(subject) > MAX_SUBJECT_LENGTH:
            raise invalid("The ID token has no usable subject")
        return claims

    # --- identity -------------------------------------------------------------------------------------------

    def _identity(self, metadata: _Metadata, claims: dict[str, Any], access_token: str | None) -> ExternalIdentity:
        subject: str = claims["sub"]
        info: dict[str, Any] | None = None
        # The login name is asked for too: without it, an existing account named after it would go unnoticed.
        if (
            metadata.userinfo_endpoint is not None
            and access_token is not None
            and (not claims.get("email") or self._first_value([claims.get("preferred_username")]) is None)
        ):
            info = self._userinfo(metadata.userinfo_endpoint, access_token, subject)

        # The verified flag belongs to the email it was sent with: both come from the same source.
        email_source = claims if claims.get("email") or info is None else info
        email = self._normalized_email(email_source.get("email"))
        sources = (claims, info or {})
        return ExternalIdentity(
            provider=self._issuer,
            # As sent: OpenID Connect compares `sub` code point by code point.
            subject=subject,
            email=email,
            email_verified=email is not None and email_source.get("email_verified") is True,
            name=self._first_value(source.get(c) for source in sources for c in ("name", "preferred_username")),
            login_name=self._first_value(source.get("preferred_username") for source in sources),
        )

    @staticmethod
    def _first_value(values: Iterable[Any]) -> str | None:
        """The first claim that names something, without surrounding spaces and tabs. Spaces of any kind alone name
        nobody."""
        return next((trim_identity_value(v) for v in values if isinstance(v, str) and v.strip()), None)

    def _userinfo(self, endpoint: str, access_token: str, subject: str) -> dict[str, Any] | None:
        try:
            info = self._request("GET", endpoint, "unavailable", headers={"Authorization": f"Bearer {access_token}"})
        except OidcError as e:
            logger.warning(f"OpenID Connect userinfo request failed; signing in with the ID token's claims: {e}")
            return None
        if info.get("sub") != subject:
            logger.warning("Ignored the userinfo response: its subject is not the ID token's")
            return None
        return info

    @staticmethod
    def _normalized_email(raw: Any) -> str | None:
        if not isinstance(raw, str):
            return None
        try:
            return validate_email_with_special_domains(trim_identity_value(raw))
        except ValueError:
            return None
