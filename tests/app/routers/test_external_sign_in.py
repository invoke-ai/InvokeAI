"""Sign-in through a trusted auth proxy, end to end: the real app behind the real `ProxyIdentityMiddleware`."""

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.proxy_identity import ProxyIdentityMiddleware
from invokeai.app.api_app import _identify_video_upload_user, app
from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.users.users_common import PROXY_PROVIDER, UserCreateRequest, UserUpdateRequest

TRUSTED = ("127.0.0.1", 50000)
STRANGER = ("203.0.113.5", 50000)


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


class Env:
    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker
        self.users = invoker.services.users
        self.config = invoker.services.configuration
        self.events = invoker.services.events

    def configure(self, mode: str, auto_create: bool = True) -> None:
        c = self.config
        c.multiuser = True
        c.proxy_auth_user_header = "x-auth-user" if mode in ("id", "same") else None
        # "same": one header is both the ID and the email, as Tailscale's Tailscale-User-Login is.
        c.proxy_auth_email_header = "x-auth-user" if mode == "same" else "x-auth-email"
        c.proxy_auth_name_header = "x-auth-name"
        c.proxy_auth_trusted_networks = ["127.0.0.1"]
        c.proxy_auth_auto_create = auto_create
        c.proxy_auth_logout_url = "/oauth2/sign_out"

    def client(self, peer: tuple[str, int] = TRUSTED, base_url: str = "http://testserver") -> TestClient:
        c = self.config
        wrapped = ProxyIdentityMiddleware(
            app,
            user_header=c.proxy_auth_user_header,
            email_header=c.proxy_auth_email_header,
            name_header=c.proxy_auth_name_header,
            trusted_networks=c.proxy_auth_trusted_networks,
        )
        return TestClient(wrapped, client=peer, base_url=base_url)

    def account(self, email: str, password: str | None = "UserPass123", admin: bool = False) -> Any:
        return self.users.create(UserCreateRequest(email=email, password=password, is_admin=admin))

    def login_token(self, email: str, password: str = "UserPass123") -> str:
        r = TestClient(app).post("/api/v1/auth/login", json={"identifier": email, "password": password})
        assert r.status_code == 200, r.text
        return r.json()["token"]


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> Env:
    deps = _Deps(mock_invoker)
    for target in (
        "invokeai.app.api.routers.auth",
        "invokeai.app.api.routers.external_auth",
        "invokeai.app.api.auth_dependencies",
        "invokeai.app.api_app",
        "invokeai.app.api.routers.images",
        "invokeai.app.api.routers._access",
    ):
        monkeypatch.setattr(f"{target}.ApiDependencies", deps)
    mock_invoker.services.events.emit_user_access_changed = MagicMock()
    return Env(mock_invoker)


def id_headers(subject: str, email: str | None = None, name: str | None = None) -> dict[str, str]:
    headers = {"x-auth-user": subject}
    if email:
        headers["x-auth-email"] = email
    if name:
        headers["x-auth-name"] = name
    return headers


def session(client: TestClient, headers: dict[str, str]) -> Any:
    return client.post("/api/v1/auth/external/session", json={}, headers=headers)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def refusal(response: Any) -> dict[str, Any]:
    assert response.status_code == 403, response.text
    return response.json()["detail"]


# --- the session exchange ---------------------------------------------------------------------------------------


def test_a_request_without_identity_is_401_no_identity(env: Env) -> None:
    env.configure("id")
    client = env.client()
    env.account("admin@example.com", admin=True)
    r = session(client, {})
    assert (r.status_code, r.json()["detail"]["code"]) == (401, "no_identity")


def test_setup_required_is_409(env: Env) -> None:
    env.configure("id")
    r = session(env.client(), id_headers("alice"))
    assert (r.status_code, r.json()["detail"]["code"]) == (409, "setup_required")


def test_id_mode_creates_an_account_without_password_and_signs_in(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    client = env.client()
    r = session(client, id_headers("alice", "Alice@Example.com", "Alice"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["user"]["email"] == "Alice@example.com"
    assert body["user"]["username"] == "Alice"
    assert body["user"]["has_password"] is False and body["user"]["is_admin"] is False
    assert r.cookies.get("invokeai_media_token") == body["token"]
    assert client.get("/api/v1/auth/me", headers={**bearer(body["token"]), **id_headers("alice")}).status_code == 200
    # The same identity signs in to the same account.
    again = session(client, id_headers("alice")).json()
    assert again["user"]["user_id"] == body["user"]["user_id"]
    (identity,) = env.users.list_identities(body["user"]["user_id"])
    assert (identity.provider, identity.subject) == (PROXY_PROVIDER, "alice")


def test_untrusted_peer_headers_are_ignored(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    r = session(env.client(STRANGER), id_headers("alice", "a@example.com"))
    assert (r.status_code, r.json()["detail"]["code"]) == (401, "no_identity")


def test_without_auto_create_an_unknown_identity_can_link(env: Env) -> None:
    env.configure("id", auto_create=False)
    env.account("admin@example.com", admin=True)
    detail = refusal(session(env.client(), id_headers("alice", "a@example.com", "Alice")))
    assert detail["code"] == "not_linked" and detail["can_link"] is True
    assert detail["identity"] == {
        "provider": "proxy",
        "subject": "alice",
        "email": "a@example.com",
        "name": "Alice",
    }
    assert isinstance(detail["message"], str)


def test_id_mode_without_email_or_a_usable_name_is_refused_and_conflicting_email_is_email_conflict(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    env.account("taken@example.com")
    client = env.client()
    detail = refusal(session(client, id_headers("bob")))
    assert (detail["code"], detail["can_link"]) == ("no_identifier", True)
    assert "no valid email address" in detail["message"]
    detail = refusal(session(client, id_headers("bob", name="not@a-username")))
    assert detail["code"] == "no_identifier"
    detail = refusal(session(client, id_headers("carol", "TAKEN@example.com")))
    assert (detail["code"], detail["can_link"]) == ("email_conflict", True)


def test_id_mode_without_email_signs_in_by_a_free_name_and_not_by_a_taken_one(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    client = env.client()
    user = session(client, id_headers("bob", name="Bob")).json()["user"]
    assert (user["username"], user["email"], user["has_password"]) == ("Bob", None, False)
    assert session(client, id_headers("bob")).json()["user"]["user_id"] == user["user_id"]
    assert refusal(session(client, id_headers("rob", name="BOB")))["code"] == "no_identifier"


def test_inactive_account_is_refused_without_a_way_to_link(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    client = env.client()
    uid = session(client, id_headers("alice", "a@example.com")).json()["user"]["user_id"]
    env.users.update(uid, UserUpdateRequest(is_active=False))
    detail = refusal(session(client, id_headers("alice")))
    assert (detail["code"], detail["can_link"]) == ("inactive", False)


def test_email_mode_signs_in_by_email_ignoring_ascii_case(env: Env) -> None:
    env.configure("email")
    env.account("admin@example.com", admin=True)
    person = env.account("Person@example.com")
    r = session(env.client(), {"x-auth-email": "PERSON@example.com"})
    assert r.status_code == 200, r.text
    assert r.json()["user"]["user_id"] == person.user_id
    assert env.users.list_identities(person.user_id) == []


def test_email_mode_creates_or_refuses_by_auto_create_and_refuses_invalid_emails(env: Env) -> None:
    env.configure("email")
    env.account("admin@example.com", admin=True)
    created = session(env.client(), {"x-auth-email": "new@example.com", "x-auth-name": "New"})
    assert created.status_code == 200 and created.json()["user"]["has_password"] is False
    detail = refusal(session(env.client(), {"x-auth-email": "not an email"}))
    assert (detail["code"], detail["can_link"], detail["identity"]["subject"]) == (
        "email_missing",
        False,
        "not an email",
    )
    env.configure("email", auto_create=False)
    detail = refusal(session(env.client(), {"x-auth-email": "other@example.com"}))
    assert (detail["code"], detail["can_link"]) == ("no_account", False)


def test_cross_site_requests_and_non_json_bodies_are_refused(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    client = env.client()
    for header in ("cross-site", "same-site"):
        r = session(client, {**id_headers("alice", "a@example.com"), "Sec-Fetch-Site": header})
        assert (r.status_code, r.json()["detail"]["code"]) == (403, "cross_site")
    for header in ("same-origin", "none"):
        assert session(client, {**id_headers("alice", "a@example.com"), "Sec-Fetch-Site": header}).status_code == 200
    r = client.post(
        "/api/v1/auth/external/session", content="{}", headers={**id_headers("alice"), "Content-Type": "text/plain"}
    )
    assert r.status_code == 422
    r = client.post(
        "/api/v1/auth/external/link",
        json={"identifier": "a@example.com", "password": "x"},
        headers={**id_headers("alice"), "Sec-Fetch-Site": "cross-site"},
    )
    assert (r.status_code, r.json()["detail"]["code"]) == (403, "cross_site")


# --- linking ---------------------------------------------------------------------------------------------------


def test_link_flow(env: Env) -> None:
    env.configure("id", auto_create=False)
    env.account("admin@example.com", admin=True)
    owner = env.account("owner@example.com", "OwnerPass123")
    client = env.client()
    headers = id_headers("alice", "alice@example.com")

    def link(email: str, password: str, h: dict[str, str] = headers) -> Any:
        return client.post("/api/v1/auth/external/link", json={"identifier": email, "password": password}, headers=h)

    assert link("owner@example.com", "x").json()["detail"]["code"] == "invalid_credentials"
    assert link("owner@example.com", "x").status_code == 401
    unknown = link("nobody@example.com", "x")
    assert (unknown.status_code, unknown.json()["detail"]["code"]) == (401, "invalid_credentials")
    no_identity = client.post("/api/v1/auth/external/link", json={"identifier": "owner@example.com", "password": "x"})
    assert (no_identity.status_code, no_identity.json()["detail"]["code"]) == (401, "no_identity")

    ok = link("owner@example.com", "OwnerPass123")
    assert ok.status_code == 200, ok.text
    assert ok.json()["user"]["user_id"] == owner.user_id
    assert session(client, headers).json()["user"]["user_id"] == owner.user_id
    # Linking again is idempotent, and another account cannot take the identity.
    assert link("owner@example.com", "OwnerPass123").status_code == 200
    env.account("second@example.com", "SecondPass123")
    r = link("second@example.com", "SecondPass123")
    assert (r.status_code, r.json()["detail"]["code"]) == (409, "already_linked")

    env.users.update(owner.user_id, UserUpdateRequest(is_active=False))
    r = link("owner@example.com", "OwnerPass123", id_headers("bob"))
    assert (r.status_code, r.json()["detail"]["code"]) == (403, "inactive")


def test_link_by_username_ignores_its_case_and_checks_the_password(env: Env) -> None:
    env.configure("id", auto_create=False)
    env.account("admin@example.com", admin=True)
    pat = env.users.create(UserCreateRequest(username="Pat", password="PatPass12345"))
    client = env.client()
    headers = id_headers("alice")

    def link(identifier: str, password: str) -> Any:
        return client.post(
            "/api/v1/auth/external/link", json={"identifier": identifier, "password": password}, headers=headers
        )

    wrong = link("pat", "WrongPass123")
    assert (wrong.status_code, wrong.json()["detail"]["code"]) == (401, "invalid_credentials")
    assert env.users.identity_owner(PROXY_PROVIDER, "alice") is None
    ok = link("pat", "PatPass12345")
    assert ok.status_code == 200, ok.text
    assert ok.json()["user"]["user_id"] == pat.user_id
    assert env.users.identity_owner(PROXY_PROVIDER, "alice") == pat.user_id


def test_an_id_taken_by_a_username_only_account_names_its_username(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    client = env.client()
    created = session(client, id_headers("bob", name="Bob")).json()["user"]
    assert created["email"] is None
    other = env.account("other@example.com")
    admin_token = env.login_token("admin@example.com", "AdminPass123")

    r = TestClient(app).post(
        f"/api/v1/auth/users/{other.user_id}/identities", json={"subject": "bob"}, headers=bearer(admin_token)
    )

    assert (r.status_code, r.json()["detail"]) == (409, "This ID is already linked to Bob")


def test_email_mode_has_nothing_to_link(env: Env) -> None:
    env.configure("email")
    env.account("admin@example.com", admin=True, password="AdminPass123")
    r = env.client().post(
        "/api/v1/auth/external/link",
        json={"identifier": "admin@example.com", "password": "AdminPass123"},
        headers={"x-auth-email": "someone@example.com"},
    )
    assert (r.status_code, r.json()["detail"]["code"]) == (400, "not_linkable")


# --- the binding of tokens to the proxy's identity --------------------------------------------------------------


def test_a_token_counts_only_for_the_account_the_identity_names(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    a = env.account("a@example.com")
    b = env.account("b@example.com")
    env.users.link_identity(a.user_id, PROXY_PROVIDER, "id-a")
    env.users.link_identity(b.user_id, PROXY_PROVIDER, "id-b")
    token_a = env.login_token("a@example.com")
    client = env.client()

    assert client.get("/api/v1/auth/me", headers={**bearer(token_a), **id_headers("id-a")}).status_code == 200
    assert client.get("/api/v1/auth/me", headers={**bearer(token_a), **id_headers("id-b")}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={**bearer(token_a), **id_headers("unlinked")}).status_code == 401
    # No identity, or one from an untrusted peer: nothing changes.
    assert client.get("/api/v1/auth/me", headers=bearer(token_a)).status_code == 200
    assert (
        env.client(STRANGER).get("/api/v1/auth/me", headers={**bearer(token_a), **id_headers("id-b")}).status_code
        == 200
    )
    # Media routes bind too: 404 means authentication passed.
    media = "/api/v1/images/i/missing.png/full"
    assert client.get(media, headers={**bearer(token_a), **id_headers("id-b")}).status_code == 401
    assert client.get(media, headers={**bearer(token_a), **id_headers("id-a")}).status_code != 401
    # `CurrentUserOrDefault` serves most routes (boards, images, gallery, ...); this one stands for them.
    default_route = "/api/v1/app/patchmatch_status"
    assert client.get(default_route, headers={**bearer(token_a), **id_headers("id-a")}).status_code == 200
    assert client.get(default_route, headers={**bearer(token_a), **id_headers("id-b")}).status_code == 401


def test_email_mode_binding_ignores_ascii_case(env: Env) -> None:
    env.configure("email")
    env.account("admin@example.com", admin=True)
    env.account("Person@example.com")
    token = env.login_token("Person@example.com")
    client = env.client()
    assert (
        client.get("/api/v1/auth/me", headers={**bearer(token), "x-auth-email": "PERSON@example.com"}).status_code
        == 200
    )
    assert (
        client.get("/api/v1/auth/me", headers={**bearer(token), "x-auth-email": "other@example.com"}).status_code == 401
    )


def test_login_checks_the_binding(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    a = env.account("a@example.com")
    b = env.account("b@example.com")
    env.users.link_identity(a.user_id, PROXY_PROVIDER, "id-a")
    env.users.link_identity(b.user_id, PROXY_PROVIDER, "id-b")
    client = env.client()
    creds = {"identifier": "a@example.com", "password": "UserPass123"}
    r = client.post("/api/v1/auth/login", json=creds, headers=id_headers("id-b"))
    assert (r.status_code, r.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert client.post("/api/v1/auth/login", json=creds, headers=id_headers("id-a")).status_code == 200
    assert client.post("/api/v1/auth/login", json=creds).status_code == 200


def test_socket_connect_and_video_upload_gate_apply_the_binding(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    a = env.account("a@example.com")
    env.users.link_identity(a.user_id, PROXY_PROVIDER, "id-a")
    token = create_access_token(TokenData(user_id=a.user_id, email=a.email, is_admin=False))

    def scope(subject: str) -> dict[str, Any]:
        from invokeai.app.api.proxy_identity import PROXY_IDENTITY_SCOPE_KEY, ProxyIdentity

        return {
            "headers": [(b"authorization", f"Bearer {token}".encode())],
            PROXY_IDENTITY_SCOPE_KEY: ProxyIdentity(subject, None, None, False),
        }

    assert _identify_video_upload_user(scope("id-a")) == (True, a.user_id)  # type: ignore[arg-type]
    assert _identify_video_upload_user(scope("id-b")) == (False, None)  # type: ignore[arg-type]

    import asyncio
    from unittest.mock import AsyncMock

    from fastapi import FastAPI

    from invokeai.app.api.sockets import SocketIO

    socketio = SocketIO(FastAPI())
    socketio._sio.enter_room = AsyncMock()

    async def connect(subject: str) -> bool:
        return await socketio._handle_connect(f"sid-{subject}", {"asgi.scope": scope(subject)}, {"token": token})

    assert asyncio.run(connect("id-a")) is True
    assert asyncio.run(connect("id-b")) is False


# --- setup, status ---------------------------------------------------------------------------------------------


def test_status_exposes_only_what_the_login_screen_needs(env: Env) -> None:
    env.configure("id")
    client = env.client()
    body = client.get("/api/v1/auth/status", headers=id_headers("alice", "a@example.com", "Alice")).json()
    assert body["proxy_auth_enabled"] is True and body["proxy_logout_url"] == "/oauth2/sign_out"
    assert body["setup_identity"] == {
        "subject": "alice",
        "email": "a@example.com",
        "name": "Alice",
        "by_email": False,
    }
    assert client.get("/api/v1/auth/status").json()["setup_identity"] is None
    assert "x-auth-user" not in str(body)
    env.account("admin@example.com", admin=True)
    assert client.get("/api/v1/auth/status", headers=id_headers("alice")).json()["setup_identity"] is None
    env.config.proxy_auth_user_header = None
    env.config.proxy_auth_email_header = None
    plain = TestClient(app).get("/api/v1/auth/status").json()
    assert (plain["proxy_auth_enabled"], plain["proxy_logout_url"]) == (False, None)


def test_setup_in_id_mode_links_the_identity_to_the_administrator(env: Env) -> None:
    env.configure("id")
    client = env.client()
    r = client.post(
        "/api/v1/auth/setup",
        json={"email": "boss@example.com", "password": "BossPass123"},
        headers=id_headers("boss-id"),
    )
    assert r.status_code == 200, r.text
    assert env.users.identity_owner(PROXY_PROVIDER, "boss-id") == r.json()["user"]["user_id"]
    assert session(client, id_headers("boss-id")).json()["user"]["is_admin"] is True


def test_setup_in_email_mode_requires_the_proxys_email(env: Env) -> None:
    env.configure("email")
    client = env.client()
    body = {"email": "boss@example.com", "password": "BossPass123"}
    r = client.post("/api/v1/auth/setup", json=body, headers={"x-auth-email": "other@example.com"})
    assert (r.status_code, r.json()["detail"]["code"]) == (403, "identity_mismatch")
    assert client.post("/api/v1/auth/setup", json=body, headers={"x-auth-email": "Boss@example.com"}).status_code == 200


def test_setup_without_proxy_identity_is_unchanged(env: Env) -> None:
    env.configure("id")
    r = TestClient(app).post("/api/v1/auth/setup", json={"email": "boss@example.com", "password": "BossPass123"})
    assert r.status_code == 200


# --- administration --------------------------------------------------------------------------------------------


def test_admin_identity_routes_and_unlink_ends_sessions(env: Env) -> None:
    env.configure("id")
    admin = env.account("admin@example.com", "AdminPass123", admin=True)
    person = env.account("person@example.com")
    admin_h = bearer(env.login_token("admin@example.com", "AdminPass123"))
    person_token = env.login_token("person@example.com")
    client = TestClient(app)
    base = f"/api/v1/auth/users/{person.user_id}/identities"

    assert client.get(base, headers=admin_h).json() == []
    assert client.post(base, json={"subject": "  "}, headers=admin_h).status_code == 400
    assert client.post("/api/v1/auth/users/nope/identities", json={"subject": "x"}, headers=admin_h).status_code == 404
    assert (
        client.post("/api/v1/auth/users/system/identities", json={"subject": "x"}, headers=admin_h).status_code == 400
    )
    created = client.post(base, json={"subject": " pid "}, headers=admin_h)
    assert created.status_code == 201 and created.json()["subject"] == "pid"
    assert (
        client.post(
            f"/api/v1/auth/users/{admin.user_id}/identities", json={"subject": "pid"}, headers=admin_h
        ).status_code
        == 409
    )
    assert client.get(base, headers=bearer(person_token)).status_code == 403
    own = client.get("/api/v1/auth/me/identities", headers=bearer(person_token))
    assert [i["subject"] for i in own.json()] == ["pid"]

    identity_id = created.json()["identity_id"]
    assert client.delete(f"{base}/missing", headers=admin_h).status_code == 404
    emitted = env.events.emit_user_access_changed
    r = client.delete(f"{base}/{identity_id}", headers=admin_h)
    assert r.status_code == 204
    emitted.assert_called_once()
    assert emitted.call_args.kwargs["user_id"] == person.user_id
    assert emitted.call_args.kwargs["token_epoch"] == env.users.get(person.user_id).token_epoch  # type: ignore[union-attr]
    assert client.get("/api/v1/auth/me", headers=bearer(person_token)).status_code == 401


def test_email_change_by_admin_and_for_oneself(env: Env) -> None:
    env.configure("id")
    admin = env.account("admin@example.com", "AdminPass123", admin=True)
    person = env.account("person@example.com")
    client = TestClient(app)
    admin_token = env.login_token("admin@example.com", "AdminPass123")
    person_token = env.login_token("person@example.com")
    emitted = env.events.emit_user_access_changed

    r = client.patch(
        f"/api/v1/auth/users/{person.user_id}", json={"email": "moved@example.com"}, headers=bearer(admin_token)
    )
    assert r.status_code == 200 and r.json()["email"] == "moved@example.com"
    emitted.assert_called_once()
    assert client.get("/api/v1/auth/me", headers=bearer(person_token)).status_code == 401
    assert (
        client.patch(
            f"/api/v1/auth/users/{person.user_id}", json={"email": "admin@example.com"}, headers=bearer(admin_token)
        ).status_code
        == 400
    )
    assert (
        client.patch(
            "/api/v1/auth/users/system", json={"email": "x@example.com"}, headers=bearer(admin_token)
        ).status_code
        == 400
    )

    r = client.patch(
        f"/api/v1/auth/users/{admin.user_id}", json={"email": "root@example.com"}, headers=bearer(admin_token)
    )
    assert r.status_code == 200
    replacement = r.headers["X-Refreshed-Token"]
    assert client.get("/api/v1/auth/me", headers=bearer(replacement)).json()["email"] == "root@example.com"
    assert client.get("/api/v1/auth/me", headers=bearer(admin_token)).status_code == 401


def test_a_user_without_password_can_be_created_only_with_proxy_sign_in(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    headers = bearer(env.login_token("admin@example.com", "AdminPass123"))
    client = TestClient(app)
    r = client.post("/api/v1/auth/users", json={"email": "nopass@example.com"}, headers=headers)
    assert r.status_code == 201 and r.json()["has_password"] is False
    env.config.proxy_auth_user_header = None
    env.config.proxy_auth_email_header = None
    assert client.post("/api/v1/auth/users", json={"email": "nopass2@example.com"}, headers=headers).status_code == 400
    assert (
        client.post(
            "/api/v1/auth/users", json={"email": "pass@example.com", "password": "PassPass123"}, headers=headers
        ).status_code
        == 201
    )


def test_password_change_of_an_account_without_password_is_a_clear_400(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    client = env.client()
    token = session(client, id_headers("alice", "a@example.com")).json()["token"]
    r = client.patch(
        "/api/v1/auth/me",
        json={"current_password": "x", "new_password": "NewPass123"},
        headers={**bearer(token), **id_headers("alice")},
    )
    assert r.status_code == 400
    assert "has no password" in r.json()["detail"]


def test_openapi_declares_the_refusal_models() -> None:
    schema = TestClient(app).get("/openapi.json").json()
    session_op = schema["paths"]["/api/v1/auth/external/session"]["post"]["responses"]
    assert {"200", "401", "403", "409"} <= set(session_op)
    assert "ExternalSignInRefusal" in str(session_op["403"])
    link_op = schema["paths"]["/api/v1/auth/external/link"]["post"]["responses"]
    assert {"200", "400", "401", "403", "409"} <= set(link_op)
    assert "IdentityMismatchResponse" in str(schema["paths"]["/api/v1/auth/login"]["post"]["responses"]["403"])


# --- review fixes --------------------------------------------------------------------------------------------


def _accounts(env: Env) -> int:
    return len(env.users.list_users())


@pytest.mark.parametrize("change", [{"email": "person@example.org"}, {"email": None}])
def test_a_user_cannot_change_or_clear_their_own_email_in_email_mode_and_is_told_to_ask_an_administrator(
    env: Env, change: dict[str, Any]
) -> None:
    env.configure("email")
    env.account("admin@example.com", "AdminPass123", admin=True)
    person = env.users.create(UserCreateRequest(username="Per", email="person@example.com", password="UserPass123"))
    client = env.client()
    proxy = {"x-auth-email": "person@example.com"}
    token = session(client, proxy).json()["token"]

    r = client.patch(
        "/api/v1/auth/me", json={**change, "current_password": "UserPass123"}, headers={**bearer(token), **proxy}
    )

    assert r.status_code == 409
    assert "Ask an administrator" in r.json()["detail"] and "invoke-usermod" not in r.json()["detail"]
    assert env.users.get(person.user_id).email == "person@example.com"  # type: ignore[union-attr]
    # A change the proxy still names (case only) goes through, with the replacement token.
    ok = client.patch(
        "/api/v1/auth/me",
        json={"email": "Person@example.com", "current_password": "UserPass123"},
        headers={**bearer(token), **proxy},
    )
    assert ok.status_code == 200 and "x-refreshed-token" in ok.headers


def test_own_email_change_in_email_mode_is_refused_when_the_proxy_would_no_longer_name_the_account(env: Env) -> None:
    env.configure("email")
    admin = env.account("admin@example.com", "AdminPass123", admin=True)
    client = env.client()
    proxy = {"x-auth-email": "admin@example.com"}
    token = session(client, proxy).json()["token"]
    before = _accounts(env)

    r = client.patch(
        f"/api/v1/auth/users/{admin.user_id}", json={"email": "admin@example.org"}, headers={**bearer(token), **proxy}
    )
    assert r.status_code == 409
    assert r.json()["detail"].startswith("Single sign-on identifies you by this email")
    assert "invoke-usermod --new-email" in r.json()["detail"] and "`" not in r.json()["detail"]
    assert env.users.get(admin.user_id).email == "admin@example.com"  # type: ignore[union-attr]
    assert _accounts(env) == before
    assert client.get("/api/v1/auth/me", headers={**bearer(token), **proxy}).status_code == 200
    # Another account's email is not the caller's: the proxy's identity does not bind it.
    person = env.account("person@example.com")
    moved = client.patch(
        f"/api/v1/auth/users/{person.user_id}", json={"email": "moved@example.com"}, headers={**bearer(token), **proxy}
    )
    assert moved.status_code == 200
    assert env.users.get(person.user_id).email == "moved@example.com"  # type: ignore[union-attr]
    # A change the proxy still names (case only) goes through.
    ok = client.patch(
        f"/api/v1/auth/users/{admin.user_id}", json={"email": "Admin@example.com"}, headers={**bearer(token), **proxy}
    )
    assert ok.status_code == 200


def test_unlinking_the_identity_one_signs_in_with_is_refused(env: Env) -> None:
    env.configure("id")
    admin = env.account("admin@example.com", "AdminPass123", admin=True)
    other = env.account("other@example.com", "OtherPass123", admin=True)
    env.users.link_identity(admin.user_id, PROXY_PROVIDER, "adminid")
    client = env.client()
    proxy = {"x-auth-user": "adminid", "x-auth-email": "boss@example.com"}
    token = session(client, proxy).json()["token"]
    identity_id = env.users.list_identities(admin.user_id)[0].identity_id
    before = _accounts(env)

    r = client.delete(
        f"/api/v1/auth/users/{admin.user_id}/identities/{identity_id}", headers={**bearer(token), **proxy}
    )
    assert r.status_code == 409
    assert r.json()["detail"].startswith("You are signed in with this identity.")
    assert "invoke-usermod --unlink-identity" in r.json()["detail"] and "`" not in r.json()["detail"]
    assert [i.identity_id for i in env.users.list_identities(admin.user_id)] == [identity_id]
    assert _accounts(env) == before
    assert session(client, proxy).json()["user"]["user_id"] == admin.user_id
    # Another administrator can remove it.
    other_token = env.login_token("other@example.com", "OtherPass123")
    r = client.delete(f"/api/v1/auth/users/{admin.user_id}/identities/{identity_id}", headers=bearer(other_token))
    assert r.status_code == 204
    assert env.users.list_identities(admin.user_id) == []
    assert other.user_id != admin.user_id


def test_identity_route_errors_come_from_the_service(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    owner = env.account("owner@example.com")
    second = env.account("second@example.com")
    headers = bearer(env.login_token("admin@example.com", "AdminPass123"))
    client = TestClient(app)
    assert (
        client.post(
            f"/api/v1/auth/users/{owner.user_id}/identities", json={"subject": "x"}, headers=headers
        ).status_code
        == 201
    )
    r = client.post(f"/api/v1/auth/users/{second.user_id}/identities", json={"subject": "x"}, headers=headers)
    assert r.status_code == 409 and "owner@example.com" in r.json()["detail"]
    assert client.post("/api/v1/auth/users/nope/identities", json={"subject": "y"}, headers=headers).status_code == 404
    assert client.delete(f"/api/v1/auth/users/{owner.user_id}/identities/nope", headers=headers).status_code == 404
    assert client.delete("/api/v1/auth/users/nope/identities/nope", headers=headers).status_code == 404


def test_only_a_real_sign_in_is_recorded(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    a = env.account("a@example.com")
    b = env.account("b@example.com")
    env.users.link_identity(a.user_id, PROXY_PROVIDER, "id-a")
    env.users.link_identity(b.user_id, PROXY_PROVIDER, "id-b")
    client = env.client()
    creds = {"email": "a@example.com", "password": "UserPass123"}

    assert (
        client.post("/api/v1/auth/login", json={**creds, "password": "wrong"}, headers=id_headers("id-a")).status_code
        == 401
    )
    assert client.post("/api/v1/auth/login", json=creds, headers=id_headers("id-b")).status_code == 403
    assert env.users.get(a.user_id).last_login_at is None  # type: ignore[union-attr]
    assert client.post("/api/v1/auth/login", json=creds, headers=id_headers("id-a")).status_code == 200
    first = env.users.get(a.user_id).last_login_at  # type: ignore[union-attr]
    assert first is not None
    # Confirming the current password is not a sign-in.
    token = env.login_token("b@example.com")
    before = env.users.get(b.user_id).last_login_at  # type: ignore[union-attr]
    r = client.patch(
        "/api/v1/auth/me",
        json={"current_password": "UserPass123", "new_password": "NewPass12345"},
        headers={**bearer(token), **id_headers("id-b")},
    )
    assert r.status_code == 200
    assert env.users.get(b.user_id).last_login_at == before  # type: ignore[union-attr]


def test_one_header_as_id_and_email_like_tailscale(env: Env) -> None:
    env.configure("same")
    admin = env.account("admin@example.com", admin=True)
    client = env.client()
    created = session(client, {"x-auth-user": "alice@example.com"})
    assert created.status_code == 200 and created.json()["user"]["email"] == "alice@example.com"
    # A login name that is no email, and no name to use: refused for lack of an identifier; an administrator can link it.
    detail = refusal(session(client, {"x-auth-user": "bob@github"}))
    assert detail["code"] == "no_identifier" and detail["can_link"] is True
    person = env.account("bob@example.com")
    admin_token = env.login_token("admin@example.com", "UserPass123")
    r = TestClient(app).post(
        f"/api/v1/auth/users/{person.user_id}/identities", json={"subject": "bob@github"}, headers=bearer(admin_token)
    )
    assert r.status_code == 201
    assert session(client, {"x-auth-user": "bob@github"}).json()["user"]["user_id"] == person.user_id
    assert admin.user_id


@pytest.mark.parametrize("path", ["session", "link"])
def test_a_body_without_content_type_mints_nothing(env: Env, path: str) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    before = _accounts(env)
    client = env.client()
    body = b'{"email": "admin@example.com", "password": "AdminPass123"}' if path == "link" else b"{}"
    r = client.post(f"/api/v1/auth/external/{path}", content=body, headers=id_headers("alice", "a@example.com"))
    assert r.status_code == 422
    assert _accounts(env) == before


@pytest.mark.parametrize("path", ["session", "link"])
@pytest.mark.parametrize(
    ("allow_origins", "base_url", "origin", "refused"),
    [
        # CORS admits every origin: only the request's own origin (host, port and scheme) may call.
        (["*"], "http://testserver", "https://evil.example", True),
        (["*"], "http://testserver", "null", True),
        (["*"], "http://testserver", "http://testserver.evil", True),
        (["*"], "http://testserver", "http://TESTSERVER", False),
        (["*"], "http://testserver", "https://testserver", True),
        (["*"], "https://testserver", "https://testserver", False),
        (["*"], "https://testserver", "http://testserver", True),
        # CORS admits nobody: the preflight already refuses a foreign origin, and a proxy that rewrites Host must
        # not make every sign-in fail.
        ([], "http://testserver", "http://invoke.lan:8080", False),
        ([], "http://testserver", "https://evil.example", False),
        ([], "http://testserver", "https://testserver", False),
        # An admitted origin that is not this host is refused; one that is this host passes.
        (["https://app.example"], "http://testserver", "https://app.example", True),
        (["https://app.example"], "http://testserver", "https://other.example", False),
    ],
)
def test_origin_is_compared_with_host_only_for_origins_cors_admits(
    env: Env,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    allow_origins: list[str],
    base_url: str,
    origin: str,
    refused: bool,
) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    monkeypatch.setattr(env.config, "allow_origins", allow_origins)
    payload = {"email": "admin@example.com", "password": "AdminPass123"} if path == "link" else {}
    r = env.client(base_url=base_url).post(
        f"/api/v1/auth/external/{path}",
        json=payload,
        headers={**id_headers("alice", "a@example.com"), "Origin": origin},
    )
    if refused:
        assert (r.status_code, r.json()["detail"]["code"]) == (403, "cross_site")
    else:
        assert r.status_code != 403


@pytest.mark.parametrize("path", ["session", "link"])
def test_requests_without_origin_and_fetch_metadata_pass_and_fetch_metadata_decides_alone(
    env: Env, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    monkeypatch.setattr(env.config, "allow_origins", ["*"])
    payload = {"email": "admin@example.com", "password": "AdminPass123"} if path == "link" else {}
    client = env.client()

    def post(**extra: str) -> Any:
        return client.post(
            f"/api/v1/auth/external/{path}", json=payload, headers={**id_headers("alice", "a@example.com"), **extra}
        )

    assert post().status_code != 403
    assert post(**{"Sec-Fetch-Site": "same-origin", "Origin": "https://evil.example"}).status_code != 403
    assert post(**{"Sec-Fetch-Site": "cross-site", "Origin": "http://testserver"}).status_code == 403


def test_linking_an_id_by_hand_keeps_its_unicode_spaces(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", "AdminPass123", admin=True)
    person = env.account("person@example.com")
    admin_token = env.login_token("admin@example.com", "AdminPass123")

    r = TestClient(app).post(
        f"/api/v1/auth/users/{person.user_id}/identities",
        json={"subject": " \talice\u00a0 "},
        headers=bearer(admin_token),
    )

    assert r.status_code == 201, r.text
    assert r.json()["subject"] == "alice\u00a0"
    assert env.users.identity_owner(PROXY_PROVIDER, "alice") is None


def test_an_id_that_names_an_existing_password_account_is_username_conflict(env: Env) -> None:
    env.configure("id")
    env.account("admin@example.com", admin=True)
    env.users.create(UserCreateRequest(username="Alice", password="UserPass123"))

    detail = refusal(session(env.client(), id_headers("alice", "a@example.com")))

    assert (detail["code"], detail["can_link"]) == ("username_conflict", True)
    assert "username" in detail["message"]
