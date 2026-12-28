"""Sign-in with OpenID Connect end to end: the real app and routes against an in-process provider."""

import base64
import hashlib
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.proxy_identity import ProxyIdentityMiddleware
from invokeai.app.api_app import app
from invokeai.app.services.auth import token_service
from invokeai.app.services.auth.oidc import OidcService
from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret, verify_token
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.queries.user_identities import UserIdentityQueries
from invokeai.app.services.users import users_default
from invokeai.app.services.users.users_common import (
    PROXY_PROVIDER,
    ExternalIdentity,
    UserCreateRequest,
    UserUpdateRequest,
)
from tests.fixtures.fake_oidc_provider import ISSUER, FakeOidcProvider

BASE = "https://invoke.example"
REDIRECT = f"{BASE}/api/v1/auth/oidc/callback"
# With an https redirect URL (see `Env.configure`) the cookies are host-locked.
OIDC_FLOW_COOKIE = "__Host-invokeai_oidc_flow"
OIDC_TICKET_COOKIE = "__Host-invokeai_oidc_ticket"


class _Deps(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


@pytest.fixture(autouse=True, scope="module")
def jwt_secret() -> None:
    set_jwt_secret("test-secret-key-for-unit-tests-only-do-not-use-in-production")


@pytest.fixture(autouse=True, scope="module")
def root(invokeai_root_dir: Path) -> None:
    os.environ["INVOKEAI_ROOT"] = invokeai_root_dir.as_posix()


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Env:
    def __init__(self, invoker: Invoker, idp: FakeOidcProvider, clock: Clock) -> None:
        self.invoker = invoker
        self.idp = idp
        self.clock = clock
        self.config = invoker.services.configuration
        self.users = invoker.services.users
        self.client = TestClient(app, base_url=BASE)

    def configure(
        self, *, auto_create: bool = False, base_url: str | None = None, name: str | None = "Authelia"
    ) -> None:
        c = self.config
        c.multiuser = True
        c.base_url = base_url
        c.oidc_issuer = ISSUER
        c.oidc_client_id = "invokeai"
        c.oidc_client_secret = "s3cret"
        c.oidc_redirect_url = f"{BASE}{base_url or ''}/api/v1/auth/oidc/callback"
        c.oidc_display_name = name
        c.oidc_auto_create = auto_create
        service = OidcService(c, session=self.idp.session(), monotonic=self.clock)
        self.invoker.services.oidc = service

    def proxied(self, *, by_email: bool = False) -> TestClient:
        """A client whose requests reach the app through a trusted proxy; the identity is in `x-auth-user` (or, by
        email, in `x-auth-email`)."""
        c = self.config
        if by_email:
            c.proxy_auth_email_header = "x-auth-email"
        else:
            c.proxy_auth_user_header = "x-auth-user"
        c.proxy_auth_trusted_networks = ["127.0.0.1"]
        middleware = ProxyIdentityMiddleware(
            app,
            user_header=None if by_email else "x-auth-user",
            email_header="x-auth-email" if by_email else None,
            name_header=None,
            trusted_networks=["127.0.0.1"],
        )
        return TestClient(middleware, client=("127.0.0.1", 50000), base_url=BASE)

    def account(self, email: str, password: str | None = "UserPass123", admin: bool = False) -> Any:
        return self.users.create(UserCreateRequest(email=email, password=password, is_admin=admin))

    def start(self, client: TestClient | None = None) -> Any:
        return (client or self.client).get("/api/v1/auth/oidc/start", follow_redirects=False)

    def sign_in(self, client: TestClient | None = None, **claims: Any) -> Any:
        """Start, let the provider answer with an ID token carrying `claims`, and return the callback's response."""
        client = client or self.client
        query = authorization_query(self.start(client))
        self.idp.respond_with(self.idp.id_token(query["nonce"], **claims))
        return client.get(
            "/api/v1/auth/oidc/callback", params={"code": "code-1", "state": query["state"]}, follow_redirects=False
        )


@pytest.fixture
def idp() -> FakeOidcProvider:
    return FakeOidcProvider()


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, idp: FakeOidcProvider) -> Env:
    deps = _Deps(mock_invoker)
    for target in (
        "invokeai.app.api.routers.auth",
        "invokeai.app.api.routers.external_auth",
        "invokeai.app.api.routers.oidc_auth",
        "invokeai.app.api.auth_dependencies",
        "invokeai.app.api_app",
        "invokeai.app.api.routers.app_info",
    ):
        monkeypatch.setattr(f"{target}.ApiDependencies", deps)
    mock_invoker.services.events.emit_user_access_changed = MagicMock()
    environment = Env(mock_invoker, idp, Clock())
    environment.configure()
    yield environment
    if mock_invoker.services.oidc is not None:
        mock_invoker.services.oidc.stop()
    mock_invoker.services.oidc = None


def authorization_query(response: Any) -> dict[str, str]:
    assert response.status_code == 302, response.text
    return {name: values[0] for name, values in parse_qs(urlsplit(response.headers["location"]).query).items()}


def cookie_lines(response: Any, name: str) -> list[str]:
    return [line for line in response.headers.get_list("set-cookie") if line.startswith(f"{name}=")]


def cookie_attributes(line: str) -> dict[str, str | bool]:
    parts = [p.strip() for p in line.split(";")]
    return {
        **{p.split("=", 1)[0].lower(): p.split("=", 1)[1] for p in parts[1:] if "=" in p},
        **{p.lower(): True for p in parts[1:] if "=" not in p},
    }


def cookie_value(line: str) -> str:
    return line.split(";", 1)[0].split("=", 1)[1]


def login_error(response: Any) -> str:
    assert response.status_code == 302
    assert response.headers["cache-control"] == "no-store"
    location = response.headers["location"]
    assert location.startswith(f"{BASE}/#/login?oidc_error="), location
    return location.split("oidc_error=", 1)[1]


def exchange(client: TestClient, source: str = "oidc", **kwargs: Any) -> Any:
    return client.post("/api/v1/auth/external/session", json={"source": source}, **kwargs)


def refusal(response: Any) -> dict[str, Any]:
    assert response.status_code == 403, response.text
    return response.json()["detail"]


# --- the redirect to the provider ---------------------------------------------------------------------------------


def test_start_redirects_to_the_provider_with_pkce(env: Env) -> None:
    response = env.start()
    query = authorization_query(response)
    location = urlsplit(response.headers["location"])

    assert f"{location.scheme}://{location.netloc}{location.path}" == f"{ISSUER}/authorize"
    assert response.headers["cache-control"] == "no-store"
    assert query["response_type"] == "code"
    assert query["client_id"] == "invokeai"
    assert query["redirect_uri"] == REDIRECT
    assert query["code_challenge_method"] == "S256"

    flow = token_service.verify_oidc_flow_token(cookie_value(cookie_lines(response, OIDC_FLOW_COOKIE)[0]))
    assert flow is not None
    assert (flow.state, flow.nonce) == (query["state"], query["nonce"])
    challenge = base64.urlsafe_b64encode(hashlib.sha256(flow.code_verifier.encode()).digest()).rstrip(b"=")
    assert query["code_challenge"] == challenge.decode()


def test_start_sets_a_scoped_flow_cookie(env: Env) -> None:
    attributes = cookie_attributes(cookie_lines(env.start(), OIDC_FLOW_COOKIE)[0])
    assert attributes["path"] == "/"
    assert "domain" not in attributes
    assert attributes["max-age"] == "600"
    assert attributes["samesite"].lower() == "lax"
    assert attributes["httponly"] is True
    assert attributes["secure"] is True


def test_cookies_of_a_plain_loopback_http_redirect_url_have_plain_names_and_scoped_paths(env: Env) -> None:
    env.config.base_url = "/invoke"
    env.config.oidc_redirect_url = "http://localhost:9090/invoke/api/v1/auth/oidc/callback"
    client = TestClient(app, base_url="http://localhost:9090")
    start = env.start(client)
    assert cookie_lines(start, OIDC_FLOW_COOKIE) == []
    attributes = cookie_attributes(cookie_lines(start, "invokeai_oidc_flow")[0])
    assert "secure" not in attributes
    assert attributes["path"] == "/invoke/api/v1/auth/oidc"

    query = authorization_query(start)
    env.idp.respond_with(env.idp.id_token(query["nonce"]))
    flow = cookie_value(cookie_lines(start, "invokeai_oidc_flow")[0])
    response = client.get(
        "/api/v1/auth/oidc/callback",
        params={"code": "c", "state": query["state"]},
        headers={"cookie": f"invokeai_oidc_flow={flow}"},
        follow_redirects=False,
    )
    ticket = cookie_attributes(cookie_lines(response, "invokeai_oidc_ticket")[0])
    assert "secure" not in ticket
    assert ticket["path"] == "/invoke/api/v1/auth/external"
    assert {cookie_attributes(line)["path"] for line in cookie_lines(response, "invokeai_oidc_flow")} == {
        "/invoke/api/v1/auth/oidc"
    }


def test_start_accepts_no_return_target(env: Env) -> None:
    response = env.client.get(
        "/api/v1/auth/oidc/start", params={"return_to": "https://evil.example"}, follow_redirects=False
    )
    assert response.headers["location"].startswith(f"{ISSUER}/authorize?")
    assert "evil" not in response.headers["location"]


def test_start_without_discovery_returns_to_the_login_page(env: Env, idp: FakeOidcProvider) -> None:
    idp.discovery_status = 503
    response = env.start()
    assert login_error(response) == "unavailable"
    assert not any(cookie_attributes(line).get("max-age") != "0" for line in cookie_lines(response, OIDC_FLOW_COOKIE))


# --- the callback -------------------------------------------------------------------------------------------------


def test_callback_success_leaves_a_ticket_and_returns_to_the_login_page(env: Env) -> None:
    response = env.sign_in()

    assert response.status_code == 302
    assert response.headers["location"] == f"{BASE}/#/login?oidc=complete"
    assert response.headers["cache-control"] == "no-store"
    ticket = cookie_lines(response, OIDC_TICKET_COOKIE)
    assert len(ticket) == 1
    attributes = cookie_attributes(ticket[0])
    assert attributes["path"] == "/"
    assert "domain" not in attributes
    assert attributes["max-age"] == "300"
    assert attributes["samesite"].lower() == "lax"
    assert attributes["httponly"] is True
    assert attributes["secure"] is True
    assert len(cookie_value(ticket[0])) >= 43
    flow = cookie_lines(response, OIDC_FLOW_COOKIE)
    assert [cookie_attributes(line)["max-age"] for line in flow] == ["0"]
    assert env.idp.last("/token").form["code"] == "code-1"


def test_wrong_state_is_refused(env: Env) -> None:
    query = authorization_query(env.start())
    env.idp.respond_with(env.idp.id_token(query["nonce"]))
    response = env.client.get(
        "/api/v1/auth/oidc/callback", params={"code": "c", "state": "forged"}, follow_redirects=False
    )
    assert login_error(response) == "state_mismatch"
    assert env.idp.count("/token") == 0
    assert cookie_lines(response, OIDC_FLOW_COOKIE) == []  # not this sign-in's answer: the one in progress stays
    assert cookie_lines(response, OIDC_TICKET_COOKIE) == []


def test_a_stray_link_does_not_end_the_sign_in_in_progress(env: Env) -> None:
    query = authorization_query(env.start())
    stray = env.client.get("/api/v1/auth/oidc/callback", params={"state": "x"}, follow_redirects=False)
    assert login_error(stray) == "state_mismatch"
    assert cookie_lines(stray, OIDC_FLOW_COOKIE) == []

    env.idp.respond_with(env.idp.id_token(query["nonce"]))
    response = env.client.get(
        "/api/v1/auth/oidc/callback", params={"code": "c", "state": query["state"]}, follow_redirects=False
    )
    assert response.headers["location"].endswith("#/login?oidc=complete")


def test_missing_state_is_refused(env: Env) -> None:
    env.start()
    response = env.client.get("/api/v1/auth/oidc/callback", params={"code": "c"}, follow_redirects=False)
    assert login_error(response) == "state_mismatch"


def test_callback_without_a_flow_cookie_is_expired(env: Env) -> None:
    response = TestClient(app, base_url=BASE).get(
        "/api/v1/auth/oidc/callback", params={"code": "c", "state": "s"}, follow_redirects=False
    )
    assert login_error(response) == "expired"
    assert env.idp.count("/token") == 0


def test_an_expired_flow_cookie_is_expired(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import timedelta

    monkeypatch.setattr(token_service, "OIDC_FLOW_LIFETIME", timedelta(seconds=-5))
    query = authorization_query(env.start())
    response = env.client.get(
        "/api/v1/auth/oidc/callback", params={"code": "c", "state": query["state"]}, follow_redirects=False
    )
    assert login_error(response) == "expired"


def test_provider_error_is_denied(env: Env) -> None:
    query = authorization_query(env.start())
    response = env.client.get(
        "/api/v1/auth/oidc/callback",
        params={"error": "access_denied", "state": query["state"]},
        follow_redirects=False,
    )
    assert login_error(response) == "denied"
    assert env.idp.count("/token") == 0


@pytest.mark.parametrize("params", [{"error": "access_denied"}, {"error": "access_denied", "state": "forged"}])
def test_an_error_parameter_without_the_right_state_is_not_the_providers_answer(env: Env, params: dict) -> None:
    authorization_query(env.start())
    response = env.client.get("/api/v1/auth/oidc/callback", params=params, follow_redirects=False)
    assert login_error(response) == "state_mismatch"


def test_the_providers_error_is_logged_without_line_breaks(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    query = authorization_query(env.start())
    with caplog.at_level(logging.INFO):
        env.client.get(
            "/api/v1/auth/oidc/callback",
            params={"error": "x'\r\n[ERROR] forged line\x1b[31m", "state": query["state"]},
            follow_redirects=False,
        )
    logged = [r.getMessage() for r in caplog.records if "forged line" in r.getMessage()]
    assert len(logged) == 1
    assert not any(c in logged[0] for c in "\r\n\x1b")


def test_failed_token_exchange(env: Env) -> None:
    query = authorization_query(env.start())
    env.idp.token_status, env.idp.token_body = 400, {"error": "invalid_grant"}
    response = env.client.get(
        "/api/v1/auth/oidc/callback", params={"code": "c", "state": query["state"]}, follow_redirects=False
    )
    assert login_error(response) == "token_exchange_failed"
    assert cookie_lines(response, OIDC_TICKET_COOKIE) == []


def test_invalid_id_token(env: Env) -> None:
    response = env.sign_in(nonce="not-the-nonce")
    assert login_error(response) == "invalid_id_token"
    assert cookie_lines(response, OIDC_TICKET_COOKIE) == []


def test_the_flow_cookie_is_single_purpose(env: Env) -> None:
    """The callback does not accept an access token as its flow cookie, and an access token's holder gains nothing."""
    access = create_access_token(TokenData(user_id="u", email="a@example.com", is_admin=True))
    response = TestClient(app, base_url=BASE).get(
        "/api/v1/auth/oidc/callback",
        params={"code": "c", "state": "s"},
        headers={"cookie": f"{OIDC_FLOW_COOKIE}={access}"},
        follow_redirects=False,
    )
    assert login_error(response) == "expired"


def test_the_flow_cookie_is_not_an_access_token(env: Env) -> None:
    flow = cookie_value(cookie_lines(env.start(), OIDC_FLOW_COOKIE)[0])
    assert verify_token(flow) is None
    env.account("admin@example.com", admin=True)
    assert env.client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {flow}"}).status_code == 401


def test_base_url_moves_the_redirect_target_but_not_the_host_locked_cookies(env: Env) -> None:
    env.configure(base_url="/invoke")
    start = env.start()
    assert cookie_attributes(cookie_lines(start, OIDC_FLOW_COOKIE)[0])["path"] == "/"

    query = authorization_query(start)
    env.idp.respond_with(env.idp.id_token(query["nonce"]))
    response = env.client.get(
        "/api/v1/auth/oidc/callback", params={"code": "c", "state": query["state"]}, follow_redirects=False
    )
    assert response.headers["location"] == f"{BASE}/invoke/#/login?oidc=complete"
    assert cookie_attributes(cookie_lines(response, OIDC_TICKET_COOKIE)[0])["path"] == "/"


def test_routes_are_404_when_oidc_is_off(env: Env) -> None:
    env.invoker.services.oidc = None
    assert env.client.get("/api/v1/auth/oidc/start", follow_redirects=False).status_code == 404
    assert env.client.get("/api/v1/auth/oidc/callback", follow_redirects=False).status_code == 404


# --- the session exchange -----------------------------------------------------------------------------------------


def test_linking_keeps_the_ticket_until_it_succeeds(env: Env) -> None:
    env.account("admin@example.com", admin=True)
    alice = env.account("alice@example.com")
    env.sign_in(sub="alice-sub", email="alice@example.com")

    detail = refusal(exchange(env.client))
    assert detail["code"] == "not_linked"
    assert detail["can_link"] is True
    assert detail["identity"]["provider"] == ISSUER
    assert detail["identity"]["subject"] == "alice-sub"

    wrong = env.client.post(
        "/api/v1/auth/external/link",
        json={"source": "oidc", "identifier": "alice@example.com", "password": "Wrong1234"},
    )
    assert wrong.status_code == 401
    assert wrong.json()["detail"]["code"] == "invalid_credentials"
    assert refusal(exchange(env.client))["code"] == "not_linked"  # the ticket survived both refusals

    ticket = env.client.cookies.get(OIDC_TICKET_COOKIE, path="/")
    linked = env.client.post(
        "/api/v1/auth/external/link",
        json={"source": "oidc", "identifier": "alice@example.com", "password": "UserPass123"},
    )
    assert linked.status_code == 200, linked.text
    assert linked.json()["user"]["user_id"] == alice.user_id
    assert verify_token(linked.json()["token"]) is not None
    assert [cookie_attributes(line)["max-age"] for line in cookie_lines(linked, OIDC_TICKET_COOKIE)] == ["0"]

    # The ticket is used up, also for a client that still holds the cookie.
    stale = exchange(TestClient(app, base_url=BASE), headers={"cookie": f"{OIDC_TICKET_COOKIE}={ticket}"})
    assert (stale.status_code, stale.json()["detail"]["code"]) == (401, "no_identity")

    # The identity is linked now: the next sign-in goes straight through.
    env.sign_in(sub="alice-sub", email="alice@example.com")
    again = exchange(env.client)
    assert again.status_code == 200
    assert again.json()["user"]["user_id"] == alice.user_id


def test_session_exchange_without_a_ticket_or_proxy_is_no_identity(env: Env) -> None:
    env.account("admin@example.com", admin=True)
    response = exchange(env.client)
    assert (response.status_code, response.json()["detail"]["code"]) == (401, "no_identity")
    assert "provider" in response.json()["detail"]["message"]


def test_setup_is_required_before_oidc_sign_in(env: Env) -> None:
    env.sign_in()
    response = exchange(env.client)
    assert (response.status_code, response.json()["detail"]["code"]) == (409, "setup_required")

    env.account("admin@example.com", admin=True)  # the ticket was not used up by the refusal
    assert refusal(exchange(env.client))["code"] == "not_linked"


def test_an_expired_ticket_is_no_identity(env: Env) -> None:
    env.account("admin@example.com", admin=True)
    env.sign_in()
    env.clock.now += 301
    response = exchange(env.client)
    assert (response.status_code, response.json()["detail"]["code"]) == (401, "no_identity")


def test_auto_create_gives_no_username_for_a_name_that_is_taken_or_not_a_username(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.users.create(UserCreateRequest(username="Newcomer"))
    env.sign_in(sub="taken", email="a@example.com", name="NEWCOMER")
    taken = exchange(env.client).json()["user"]
    env.sign_in(sub="invalid", email="b@example.com", name="b@example.com")
    invalid = exchange(env.client).json()["user"]

    assert (taken["email"], taken["username"]) == ("a@example.com", None)
    assert (invalid["email"], invalid["username"]) == ("b@example.com", None)


def test_auto_create_without_an_email_makes_a_username_only_account_from_a_usable_name(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="no-email", email=None, email_verified=None, name="Newcomer")

    response = exchange(env.client)

    assert response.status_code == 200, response.text
    user = response.json()["user"]
    assert (user["email"], user["username"], user["has_password"], user["is_admin"]) == (None, "Newcomer", False, False)
    env.sign_in(sub="no-email", email=None, email_verified=None, name=None)
    assert exchange(env.client).json()["user"]["user_id"] == user["user_id"]


def test_auto_create_without_an_email_or_a_usable_name_is_refused_naming_the_provider(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="nothing", email=None, email_verified=None, name=None)

    detail = refusal(exchange(env.client))

    assert (detail["code"], detail["can_link"]) == ("no_identifier", True)
    assert "sign-in provider" in detail["message"] and "proxy" not in detail["message"]
    assert len(env.users.list_users()) == 2  # `system` and the administrator


def test_auto_create_makes_a_passwordless_non_admin_account(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="new-sub", email="New@Example.com", name="Newcomer")

    response = exchange(env.client)
    assert response.status_code == 200, response.text
    user = response.json()["user"]
    assert (user["email"], user["username"], user["is_admin"]) == ("New@example.com", "Newcomer", False)
    assert env.users.get_by_email("New@example.com") is not None
    assert env.users.verify_credentials("New@example.com", "") is None

    env.sign_in(sub="new-sub", email="New@Example.com")
    assert exchange(env.client).json()["user"]["user_id"] == user["user_id"]


def test_auto_create_needs_a_verified_email(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="new-sub", email="new@example.com", email_verified=False)

    assert refusal(exchange(env.client))["code"] == "email_unverified"
    assert env.users.get_by_email("new@example.com") is None
    assert refusal(exchange(env.client))["code"] == "email_unverified"  # still held


def test_without_auto_create_no_account_is_made(env: Env) -> None:
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="new-sub", email="new@example.com")

    assert refusal(exchange(env.client))["code"] == "not_linked"
    assert env.users.get_by_email("new@example.com") is None


def test_an_oidc_ticket_signs_in_only_as_the_account_the_proxy_names(env: Env) -> None:
    """With both configured, the proxy's identity of the request still has to name the account being signed in."""
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    alice = env.account("alice@example.com")
    for provider, subject in ((ISSUER, "alice-sub"), (PROXY_PROVIDER, "alice-proxy")):
        env.users.link_external(
            ExternalIdentity(provider=provider, subject=subject), "alice@example.com", "UserPass123"
        )

    env.sign_in(client, sub="alice-sub")
    mismatch = exchange(client, headers={"x-auth-user": "somebody-else"})
    assert (mismatch.status_code, mismatch.json()["detail"]["code"]) == (403, "identity_mismatch")

    env.sign_in(client, sub="alice-sub")
    match = exchange(client, headers={"x-auth-user": "alice-proxy"})
    assert match.status_code == 200, match.text
    assert match.json()["user"]["user_id"] == alice.user_id


def link_proxy_identity(env: Env, email: str, subject: str) -> None:
    env.users.link_external(ExternalIdentity(provider=PROXY_PROVIDER, subject=subject), email, "UserPass123")


# --- the identity source ------------------------------------------------------------------------------------------


def test_a_ticket_left_in_the_browser_is_not_the_proxys_identity(env: Env) -> None:
    """A shared browser: Mallory's sign-in was refused and left its ticket. Bob's proxy exchange and link must use
    Bob's identity, never hers."""
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    bob = env.account("bob@example.com")
    link_proxy_identity(env, "bob@example.com", "bob-proxy")
    env.sign_in(client, sub="mallory-sub", email="mallory@example.com")
    assert refusal(exchange(client))["code"] == "not_linked"  # her attempt, and the ticket stays

    exchanged = exchange(client, "proxy", headers={"x-auth-user": "bob-proxy"})
    assert exchanged.status_code == 200, exchanged.text
    assert exchanged.json()["user"]["user_id"] == bob.user_id

    linked = client.post(
        "/api/v1/auth/external/link",
        json={"source": "proxy", "identifier": "bob@example.com", "password": "UserPass123"},
        headers={"x-auth-user": "bob-proxy"},
    )
    assert linked.status_code == 200, linked.text
    assert env.users.identity_owner(ISSUER, "mallory-sub") is None
    assert [i.provider for i in env.users.list_identities(bob.user_id)] == [PROXY_PROVIDER]


def test_the_default_source_is_the_proxy(env: Env) -> None:
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    bob = env.account("bob@example.com")
    link_proxy_identity(env, "bob@example.com", "bob-proxy")
    env.sign_in(client, sub="mallory-sub", email="mallory@example.com")

    response = client.post("/api/v1/auth/external/session", json={}, headers={"x-auth-user": "bob-proxy"})
    assert response.status_code == 200, response.text
    assert response.json()["user"]["user_id"] == bob.user_id


def test_the_oidc_source_never_falls_back_to_the_proxy(env: Env) -> None:
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    env.account("bob@example.com")
    link_proxy_identity(env, "bob@example.com", "bob-proxy")

    for response in (
        exchange(client, "oidc", headers={"x-auth-user": "bob-proxy"}),
        client.post(
            "/api/v1/auth/external/link",
            json={"source": "oidc", "identifier": "bob@example.com", "password": "UserPass123"},
            headers={"x-auth-user": "bob-proxy"},
        ),
    ):
        assert (response.status_code, response.json()["detail"]["code"]) == (401, "no_identity")


def test_a_proxy_exchange_leaves_the_ticket_alone(env: Env) -> None:
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    env.account("bob@example.com")
    link_proxy_identity(env, "bob@example.com", "bob-proxy")
    env.sign_in(client, sub="mallory-sub", email="mallory@example.com")

    proxied = exchange(client, "proxy", headers={"x-auth-user": "bob-proxy"})
    assert proxied.status_code == 200
    assert cookie_lines(proxied, OIDC_TICKET_COOKIE) == []
    assert refusal(exchange(client))["code"] == "not_linked"  # still there for the OIDC source


def test_an_unknown_source_is_rejected(env: Env) -> None:
    assert env.client.post("/api/v1/auth/external/session", json={"source": "other"}).status_code == 422


def test_password_login_and_logout_clear_the_ticket_cookie(env: Env) -> None:
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="x-sub")

    login = env.client.post("/api/v1/auth/login", json={"identifier": "admin@example.com", "password": "UserPass123"})
    assert login.status_code == 200
    assert [cookie_attributes(line)["max-age"] for line in cookie_lines(login, OIDC_TICKET_COOKIE)] == ["0"]
    assert cookie_attributes(cookie_lines(login, OIDC_TICKET_COOKIE)[0])["path"] == "/"

    logout = env.client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {login.json()['token']}"})
    assert logout.status_code == 200
    assert [cookie_attributes(line)["max-age"] for line in cookie_lines(logout, OIDC_TICKET_COOKIE)] == ["0"]


def test_login_does_not_touch_the_ticket_cookie_without_oidc(env: Env) -> None:
    env.invoker.services.oidc = None
    env.config.oidc_issuer = None
    env.config.oidc_redirect_url = None
    env.account("admin@example.com", admin=True)
    login = env.client.post("/api/v1/auth/login", json={"identifier": "admin@example.com", "password": "UserPass123"})
    assert login.status_code == 200
    assert not any("oidc" in line for line in login.headers.get_list("set-cookie"))


# --- no writes before the binding is checked ----------------------------------------------------------------------


def test_a_refused_link_writes_nothing(env: Env) -> None:
    """The proxy names Bob, the credentials are Alice's: 403, and the identity is not linked nor a login recorded."""
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    alice = env.account("alice@example.com")
    env.account("bob@example.com")
    link_proxy_identity(env, "bob@example.com", "bob-proxy")
    logged_in_before = env.users.get(alice.user_id).last_login_at
    env.sign_in(client, sub="oidc-x", email="x@example.com")

    response = client.post(
        "/api/v1/auth/external/link",
        json={"source": "oidc", "identifier": "alice@example.com", "password": "UserPass123"},
        headers={"x-auth-user": "bob-proxy"},
    )
    assert (response.status_code, response.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert env.users.identity_owner(ISSUER, "oidc-x") is None
    assert env.users.get(alice.user_id).last_login_at == logged_in_before


def test_a_refused_sign_in_with_auto_create_makes_no_account(env: Env) -> None:
    env.configure(auto_create=True)
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    env.account("bob@example.com")
    link_proxy_identity(env, "bob@example.com", "bob-proxy")
    env.sign_in(client, sub="new-sub", email="new@example.com")

    response = exchange(client, headers={"x-auth-user": "bob-proxy"})
    assert (response.status_code, response.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert env.users.get_by_email("new@example.com") is None
    assert env.users.identity_owner(ISSUER, "new-sub") is None


def test_a_refused_sign_in_to_a_linked_account_records_no_login(env: Env) -> None:
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    alice = env.account("alice@example.com")
    env.users.link_external(ExternalIdentity(provider=ISSUER, subject="alice-sub"), "alice@example.com", "UserPass123")
    logged_in_before = env.users.get(alice.user_id).last_login_at
    env.sign_in(client, sub="alice-sub")

    response = exchange(client, headers={"x-auth-user": "somebody-else"})
    assert (response.status_code, response.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert env.users.get(alice.user_id).last_login_at == logged_in_before


def test_auto_create_under_a_proxy_named_by_email_needs_the_same_email(env: Env) -> None:
    env.configure(auto_create=True)
    client = env.proxied(by_email=True)
    env.account("admin@example.com", admin=True)

    env.sign_in(client, sub="new-sub", email="new@example.com")
    mismatch = exchange(client, headers={"x-auth-email": "somebody@example.com"})
    assert (mismatch.status_code, mismatch.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert env.users.get_by_email("new@example.com") is None

    env.sign_in(client, sub="new-sub", email="new@example.com")
    match = exchange(client, headers={"x-auth-email": "New@Example.com"})
    assert match.status_code == 200, match.text
    assert match.json()["user"]["email"] == "new@example.com"


@pytest.mark.parametrize("by_email", [False, True])
def test_auto_create_of_a_username_only_account_under_a_proxy_is_a_mismatch(env: Env, by_email: bool) -> None:
    """An account with no email is named by neither proxy mode, so a proxy in front of the sign-in refuses it."""
    env.configure(auto_create=True)
    client = env.proxied(by_email=by_email)
    env.account("admin@example.com", admin=True)
    headers = {"x-auth-email": "somebody@example.com"} if by_email else {"x-auth-user": "somebody"}

    env.sign_in(client, sub="no-email", email=None, email_verified=None, name="Newcomer")
    mismatch = exchange(client, headers=headers)

    assert (mismatch.status_code, mismatch.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert env.users.get_by_username("Newcomer") is None


def test_the_link_form_takes_a_username_in_any_case(env: Env) -> None:
    env.account("admin@example.com", admin=True)
    pat = env.users.create(UserCreateRequest(username="Pat", password="PatPass12345"))
    env.sign_in(sub="pat-sub", email=None, email_verified=None, name=None)
    assert refusal(exchange(env.client))["code"] == "not_linked"

    wrong = env.client.post(
        "/api/v1/auth/external/link", json={"source": "oidc", "identifier": "pat", "password": "WrongPass123"}
    )
    linked = env.client.post(
        "/api/v1/auth/external/link", json={"source": "oidc", "identifier": "pat", "password": "PatPass12345"}
    )

    assert wrong.status_code == 401
    assert linked.status_code == 200, linked.text
    assert linked.json()["user"]["user_id"] == pat.user_id


def test_a_ticket_refused_for_a_mismatch_is_dropped(env: Env) -> None:
    client = env.proxied()
    env.account("admin@example.com", admin=True)
    env.account("alice@example.com")
    env.users.link_external(ExternalIdentity(provider=ISSUER, subject="alice-sub"), "alice@example.com", "UserPass123")
    env.sign_in(client, sub="alice-sub")
    assert exchange(client, headers={"x-auth-user": "somebody-else"}).status_code == 403

    again = exchange(client, headers={"x-auth-user": "somebody-else"})
    assert (again.status_code, again.json()["detail"]["code"]) == (401, "no_identity")


# --- one ticket, one session --------------------------------------------------------------------------------------


def test_concurrent_exchanges_of_one_ticket_mint_one_session(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.account("admin@example.com", admin=True)
    alice = env.account("alice@example.com")
    env.users.link_external(ExternalIdentity(provider=ISSUER, subject="alice-sub"), "alice@example.com", "UserPass123")
    env.sign_in(sub="alice-sub")
    ticket = env.client.cookies.get(OIDC_TICKET_COOKIE, path="/")

    original = env.users.sign_in_external

    def slow(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.3)  # long enough for the other request to arrive while this one holds the ticket
        return original(*args, **kwargs)

    monkeypatch.setattr(env.users, "sign_in_external", slow)
    results: list[Any] = []

    def go() -> None:
        results.append(exchange(TestClient(app, base_url=BASE), headers={"cookie": f"{OIDC_TICKET_COOKIE}={ticket}"}))

    threads = [threading.Thread(target=go) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert sorted(r.status_code for r in results) == [200, 401]
    winner = next(r for r in results if r.status_code == 200)
    assert winner.json()["user"]["user_id"] == alice.user_id


def test_a_ticket_survives_a_failure_that_is_not_the_persons(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.account("admin@example.com", admin=True)
    env.sign_in(sub="x-sub")
    original = env.users.sign_in_external
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return original(*args, **kwargs)

    monkeypatch.setattr(env.users, "sign_in_external", flaky)
    with pytest.raises(RuntimeError):
        exchange(env.client)
    assert refusal(exchange(env.client))["code"] == "not_linked"


def test_a_ticket_survives_a_failing_session_start(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.account("admin@example.com", admin=True)
    env.account("alice@example.com")
    env.users.link_external(ExternalIdentity(provider=ISSUER, subject="alice-sub"), "alice@example.com", "UserPass123")
    env.sign_in(sub="alice-sub")

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("signing failed")

    with monkeypatch.context() as patch:
        patch.setattr("invokeai.app.api.routers.external_auth.mint_session", broken)
        with pytest.raises(RuntimeError):
            exchange(env.client)
    assert exchange(env.client).status_code == 200


# --- /auth/status and user creation ---------------------------------------------------------------------------------


def test_status_announces_oidc_without_configuration_details(env: Env) -> None:
    body = env.client.get("/api/v1/auth/status").json()
    assert body["oidc_enabled"] is True
    assert body["oidc_display_name"] == "Authelia"
    serialized = str(body)
    for private in (ISSUER, "invokeai", "s3cret", REDIRECT):
        assert private not in serialized


def test_status_without_oidc(env: Env) -> None:
    env.config.oidc_issuer = None
    env.config.oidc_display_name = "Authelia"
    body = env.client.get("/api/v1/auth/status").json()
    assert body["oidc_enabled"] is False
    assert body["oidc_display_name"] is None


def test_oidc_alone_still_requires_a_password_for_new_accounts(env: Env) -> None:
    # An OIDC identity is linked with the account's password and cannot be typed in by an administrator, so an
    # account created without one could never sign in.
    env.account("admin@example.com", admin=True)
    token = env.client.post(
        "/api/v1/auth/login", json={"identifier": "admin@example.com", "password": "UserPass123"}
    ).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    refused = env.client.post("/api/v1/auth/users", json={"email": "p@example.com"}, headers=headers)
    assert refused.status_code == 400


# --- what changes while an exchange or a link is in flight ------------------------------------------------------


def _once(monkeypatch: pytest.MonkeyPatch, target: Any, name: str, change: Callable[[], object]) -> None:
    """`change` commits right after the next call of `target.name` has read what it reads."""
    real = getattr(target, name)

    def read_then_change(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        monkeypatch.setattr(target, name, real)
        change()
        return found

    monkeypatch.setattr(target, name, read_then_change)


def _linked(env: Env) -> Any:
    env.account("admin@example.com", admin=True)
    person = env.account("alice@example.com")
    env.users.link_identity(person.user_id, ISSUER, "user-1")
    env.sign_in()
    return person


def test_a_password_reset_during_an_exchange_leaves_its_session_dead(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    person = _linked(env)
    # The second look at the link comes after the account was read.
    _once(
        monkeypatch,
        env.users,
        "identity_owner",
        lambda: env.users.update(person.user_id, UserUpdateRequest(password="ResetPass123")),
    )

    response = exchange(env.client)

    assert response.status_code == 200, response.text
    token = response.json()["token"]
    env.client.cookies.clear()
    assert env.client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_an_unlink_during_an_exchange_does_not_sign_the_identity_in(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    person = _linked(env)
    identity_id = env.users.list_identities(person.user_id)[0].identity_id
    _once(
        monkeypatch,
        UserIdentityQueries,
        "get_by_subject",
        lambda: env.users.unlink_identity(person.user_id, identity_id),
    )

    response = exchange(env.client)

    assert refusal(response)["code"] == "not_linked"


@pytest.mark.parametrize(
    ("change", "status", "code"),
    [
        (UserUpdateRequest(password="AnotherPass123"), 401, "invalid_credentials"),
        (UserUpdateRequest(is_active=False), 403, "inactive"),
    ],
    ids=["password-reset", "deactivated"],
)
def test_an_account_changed_during_the_password_check_is_not_linked(
    env: Env, monkeypatch: pytest.MonkeyPatch, change: UserUpdateRequest, status: int, code: str
) -> None:
    env.account("admin@example.com", admin=True)
    person = env.account("alice@example.com")
    env.sign_in()
    _once(monkeypatch, users_default, "verify_password", lambda: env.users.update(person.user_id, change))

    response = env.client.post(
        "/api/v1/auth/external/link",
        json={"source": "oidc", "identifier": "alice@example.com", "password": "UserPass123"},
    )

    assert (response.status_code, response.json()["detail"]["code"]) == (status, code), response.text
    assert env.users.list_identities(person.user_id) == []


def _identity_of_the_token() -> ExternalIdentity:
    """What the provider's default claims say, for another request of the same person."""
    return ExternalIdentity(
        provider=ISSUER, subject="user-1", email="alice@example.com", email_verified=True, name="Alice"
    )


def test_a_first_exchange_that_loses_to_another_of_the_same_person_resolves_to_that_account(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.sign_in()
    winner: list[Any] = []
    _once(
        monkeypatch,
        UserIdentityQueries,
        "get_by_subject",
        lambda: winner.append(env.users.sign_in_external(_identity_of_the_token(), auto_create=True)),
    )

    response = exchange(env.client)

    assert response.status_code == 200, response.text
    assert response.json()["user"]["user_id"] == winner[0].user_id


def test_a_first_exchange_overtaken_by_a_link_signs_in_to_the_linked_account(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    person = env.account("person@example.com")
    env.sign_in()
    _once(
        monkeypatch,
        UserIdentityQueries,
        "get_by_subject",
        lambda: env.users.link_external(_identity_of_the_token(), "person@example.com", "UserPass123"),
    )

    response = exchange(env.client)

    assert response.status_code == 200, response.text
    assert response.json()["user"]["user_id"] == person.user_id
    assert env.users.get_by_email("alice@example.com") is None


def test_the_retry_after_a_lost_first_exchange_checks_the_proxy_again(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.account("other@example.com")
    client = env.proxied(by_email=True)
    env.sign_in(client)
    _once(
        monkeypatch,
        UserIdentityQueries,
        "get_by_subject",
        lambda: env.users.sign_in_external(_identity_of_the_token(), auto_create=True),
    )

    response = exchange(client, headers={"x-auth-email": "other@example.com"})

    assert refusal(response)["code"] == "identity_mismatch"
    assert env.users.identity_owner(ISSUER, "user-1") is not None  # the other exchange did run


@pytest.mark.parametrize(
    ("username", "claims"),
    [
        ("alice", {"name": "Alice Liddell", "preferred_username": "alice"}),
        ("Alice Liddell", {"name": "Alice Liddell"}),
        ("user-1", {"name": "Alice Liddell"}),
    ],
    ids=["by-login-name", "by-name", "by-subject"],
)
def test_a_name_of_an_existing_password_account_is_username_conflict_until_linked(
    env: Env, username: str, claims: dict[str, str]
) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    existing = env.users.create(UserCreateRequest(username=username, password="UserPass123"))
    env.sign_in(**claims)

    detail = refusal(exchange(env.client))

    assert (detail["code"], detail["can_link"]) == ("username_conflict", True)
    assert env.users.get_by_email("alice@example.com") is None
    linked = env.client.post(
        "/api/v1/auth/external/link", json={"source": "oidc", "identifier": username, "password": "UserPass123"}
    )
    assert linked.status_code == 200, linked.text
    assert linked.json()["user"]["user_id"] == existing.user_id


@pytest.mark.parametrize("auto_create", [False, True], ids=["link-only", "auto-create"])
def test_a_subject_with_a_trailing_space_is_another_identity(env: Env, auto_create: bool) -> None:
    env.configure(auto_create=auto_create)
    env.account("admin@example.com", admin=True)
    linked = env.account("victim@example.com")
    env.users.link_identity(linked.user_id, ISSUER, "user-1")
    env.sign_in(sub="user-1 ", email="other@example.com", name="Other")

    response = exchange(env.client)

    if auto_create:
        assert response.status_code == 200, response.text
        assert response.json()["user"]["user_id"] != linked.user_id
    else:
        assert refusal(response)["code"] == "not_linked"


def test_a_login_name_only_userinfo_carries_still_finds_the_password_account(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    env.users.create(UserCreateRequest(username="alice", password="UserPass123"))
    env.idp.userinfo_body = {"sub": "user-1", "preferred_username": "alice"}
    env.sign_in(name="Alice Liddell")

    detail = refusal(exchange(env.client))

    assert detail["code"] == "username_conflict"
    assert detail["identity"]["login_name"] == "alice"
    assert env.users.get_by_email("alice@example.com") is None


def test_one_person_can_use_the_proxy_and_oidc_on_one_account(env: Env) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    person = env.users.create(UserCreateRequest(username="alice", password="UserPass123"))
    env.users.link_identity(person.user_id, PROXY_PROVIDER, "proxy-alice")
    env.sign_in(name="Alice")

    assert refusal(exchange(env.client))["code"] == "username_conflict"
    linked = env.client.post(
        "/api/v1/auth/external/link", json={"source": "oidc", "identifier": "alice", "password": "UserPass123"}
    )
    assert linked.status_code == 200, linked.text
    assert {i.provider for i in env.users.list_identities(person.user_id)} == {PROXY_PROVIDER, ISSUER}
    env.sign_in(name="Alice")
    again = exchange(env.client)
    assert again.status_code == 200, again.text
    assert again.json()["user"]["user_id"] == person.user_id


@pytest.mark.parametrize("linked", [True, False], ids=["already-linked", "without-password"])
def test_a_login_name_held_by_an_account_of_the_providers_or_without_a_password_is_no_conflict(
    env: Env, linked: bool
) -> None:
    env.configure(auto_create=True)
    env.account("admin@example.com", admin=True)
    holder = env.users.create(UserCreateRequest(username="alice", password="UserPass123" if linked else None))
    if linked:
        env.users.link_identity(holder.user_id, ISSUER, "somebody-else")
    env.sign_in(name="Alice Liddell", preferred_username="alice")

    response = exchange(env.client)

    assert response.status_code == 200, response.text
    assert response.json()["user"]["user_id"] != holder.user_id
