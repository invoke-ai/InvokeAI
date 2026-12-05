"""An OpenID Connect provider that runs inside the test process.

`FakeOidcProvider.session()` is a `requests.Session` whose transport serves discovery, the key set, the token endpoint
and userinfo for `FakeOidcProvider.issuer`, so the service under test runs its real request code and verifies tokens
signed with real keys. Nothing listens on a socket.
"""

import io
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlsplit

import jwt
import requests
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from requests.adapters import BaseAdapter

ISSUER = "https://idp.example"
CLIENT_ID = "invokeai"
CLIENT_SECRET = "s3cret"

_keys: dict[str, Any] = {}


def _private_key(kind: str) -> Any:
    """Key generation is slow; one key of each kind serves the whole process (its public part is what is served)."""
    if kind not in _keys:
        _keys[kind] = (
            rsa.generate_private_key(public_exponent=65537, key_size=1024 if kind == "rsa-small" else 2048)
            if kind.startswith("rsa")
            else ec.generate_private_key(ec.SECP256R1())
        )
    return _keys[kind]


@dataclass
class SigningKey:
    kid: str
    private: Any
    algorithm: str
    jwk_overrides: dict[str, Any] = field(default_factory=dict)  # members of the served JWK; None drops one

    def jwk(self) -> dict[str, Any]:
        algorithm = jwt.get_algorithm_by_name(self.algorithm)
        data = json.loads(algorithm.to_jwk(self.private.public_key()))
        data = {**data, "kid": self.kid, "use": "sig", "alg": self.algorithm, **self.jwk_overrides}
        return {name: value for name, value in data.items() if value is not None}


def rsa_key(kid: str = "rsa-1", variant: str = "rsa", **jwk: Any) -> SigningKey:
    """`variant` picks one of the shared keys ("rsa", "rsa2", "rsa-small" with 1024 bits); `jwk` overrides the served JWK."""
    return SigningKey(kid, _private_key(variant), "RS256", jwk)


def ec_key(kid: str = "ec-1") -> SigningKey:
    return SigningKey(kid, _private_key("ec256"), "ES256")


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    form: dict[str, str]


@dataclass
class FakeOidcProvider:
    issuer: str = ISSUER
    keys: list[SigningKey] = field(default_factory=lambda: [rsa_key()])
    discovery_overrides: dict[str, Any] = field(default_factory=dict)
    discovery_status: int = 200
    token_status: int = 200
    token_body: dict[str, Any] = field(default_factory=dict)
    userinfo_body: dict[str, Any] | None = None
    userinfo_status: int = 200
    jwks_status: int = 200
    requests_seen: list[RecordedRequest] = field(default_factory=list)
    gates: dict[str, threading.Event] = field(default_factory=dict)  # a request for the path waits until it is set

    def count(self, path: str) -> int:
        return sum(1 for r in self.requests_seen if r.path == path)

    def last(self, path: str) -> RecordedRequest:
        return [r for r in self.requests_seen if r.path == path][-1]

    # --- tokens -------------------------------------------------------------------------------------------

    def id_token(
        self,
        nonce: str,
        /,
        *,
        key: SigningKey | None = None,
        algorithm: str | None = None,
        signing_key: Any = None,
        headers: dict[str, Any] | None = None,
        **claims: Any,
    ) -> str:
        """A signed ID token with valid standard claims; `claims` override them (a value of None drops the claim)."""
        key = key or self.keys[0]
        now = int(time.time())
        body: dict[str, Any] = {
            "iss": self.issuer,
            "sub": "user-1",
            "aud": CLIENT_ID,
            "exp": now + 600,
            "iat": now,
            "nonce": nonce,
            "email": "alice@example.com",
            "email_verified": True,
            "name": "Alice",
        }
        body.update(claims)
        body = {name: value for name, value in body.items() if value is not None}
        header = {"kid": key.kid, **(headers or {})}
        header = {name: value for name, value in header.items() if value is not None}
        return jwt.encode(body, signing_key or key.private, algorithm=algorithm or key.algorithm, headers=header)

    def respond_with(self, id_token: str, **extra: Any) -> None:
        self.token_body = {"access_token": "access-1", "token_type": "Bearer", "id_token": id_token, **extra}

    # --- the transport ------------------------------------------------------------------------------------

    def discovery_document(self) -> dict[str, Any]:
        document = {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/authorize",
            "token_endpoint": f"{self.issuer}/token",
            "jwks_uri": f"{self.issuer}/jwks",
            "userinfo_endpoint": f"{self.issuer}/userinfo",
            "id_token_signing_alg_values_supported": ["RS256", "ES256"],
            "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post"],
        }
        document.update(self.discovery_overrides)
        return {name: value for name, value in document.items() if value is not None}

    def _answer(self, request: requests.PreparedRequest) -> tuple[int, Any]:
        path = urlsplit(request.url or "").path
        body = request.body.decode() if isinstance(request.body, bytes) else (request.body or "")
        form = {name: values[0] for name, values in parse_qs(body).items()}
        self.requests_seen.append(
            RecordedRequest(request.method or "", path, dict(request.headers), form),
        )
        if path in self.gates:
            self.gates[path].wait(timeout=10)
        if path == "/.well-known/openid-configuration":
            return self.discovery_status, self.discovery_document()
        if path == "/jwks":
            return self.jwks_status, {"keys": [key.jwk() for key in self.keys]}
        if path == "/token":
            return self.token_status, self.token_body
        if path == "/userinfo":
            return (self.userinfo_status, self.userinfo_body) if self.userinfo_body is not None else (404, {})
        return 404, {}

    def session(self) -> requests.Session:
        session = requests.Session()
        session.mount(self.issuer, _Transport(self))
        return session


class _Transport(BaseAdapter):
    def __init__(self, provider: FakeOidcProvider) -> None:
        super().__init__()
        self._provider = provider

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        status, document = self._provider._answer(request)
        response = requests.Response()
        response.status_code = status
        response.url = request.url or ""
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(document).encode()
        response._content_consumed = True
        response.raw = io.BytesIO()
        response.request = request
        return response

    def close(self) -> None:
        pass


class UnreachableProvider(BaseAdapter):
    """A transport that cannot connect."""

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        raise requests.ConnectionError("connection refused")

    def close(self) -> None:
        pass
