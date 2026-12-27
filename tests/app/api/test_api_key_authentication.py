"""API-key service registration and separation from existing JWT authentication."""

import asyncio
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from PIL import Image
from starlette.types import Message, Receive, Scope, Send

from invokeai.app.api.auth_dependencies import (
    ApiKeyPrincipal,
    get_current_user,
    get_session_user,
    resolve_api_key_user,
)
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.extract_metadata import ExtractedMetadata
from invokeai.app.api.routers import videos
from invokeai.app.api.routers.auth import _run_api_key_management
from invokeai.app.api.sockets import SocketIO
from invokeai.app.api_app import (
    RequestBodyLimitASGIMiddleware,
    VideoUploadLimitASGIMiddleware,
    _identify_video_upload_user_async,
    app,
)
from invokeai.app.services.auth import api_key_service, token_service
from invokeai.app.services.auth.api_key_service import ApiKeyService
from invokeai.app.services.auth.api_key_utils import generate_api_key, hash_api_key
from invokeai.app.services.auth.token_service import TokenData, create_access_token, verify_token
from invokeai.app.services.files.files_disk import DiskFileService
from invokeai.app.services.fonts.fonts_default import FontService
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.names.names_default import SimpleNameService
from invokeai.app.services.session_queue.session_queue_common import Batch
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.errors import DatabaseError, DatabaseUnavailableError
from invokeai.app.services.shared.graph import Graph
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.users.users_common import UserCreateRequest, UserDTO, UserUpdateRequest
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.videos.videos_default import VideoService
from invokeai.app.util.video_ingest import MediaProbe
from tests.fixtures.database import capture_statements
from tests.test_nodes import PromptTestInvocation


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> tuple[InvocationServices, UserDTO, UserDTO]:
    services = mock_invoker.services
    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    monkeypatch.setattr(token_service, "_jwt_secret", "test-secret-key-for-api-key-authentication-only")
    services.configuration.multiuser = True
    services.configuration.api_keys_enabled = True
    admin = services.users.create(UserCreateRequest(username="Admin", password="TestPassword123", is_admin=True))
    account = services.users.create(UserCreateRequest(username="Alice", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, account.user_id, True, actor_token_epoch=admin.token_epoch)
    return services, admin, account


def _session_token(account: UserDTO) -> str:
    return create_access_token(
        TokenData(
            user_id=account.user_id,
            email=account.email,
            is_admin=account.is_admin,
            token_epoch=account.token_epoch,
        )
    )


def _credentials(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def test_registered_service_resolves_only_the_live_account(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    assert isinstance(services.api_keys, ApiKeyService)
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    principal = resolve_api_key_user(created.secret)
    assert principal == ApiKeyPrincipal(account.user_id, account.email, account.is_admin, account.token_epoch)
    assert not isinstance(principal, TokenData)
    assert created.secret not in repr(principal)
    assert verify_token(created.secret) is None


@pytest.mark.parametrize("is_admin", [False, True])
def test_key_and_jwt_resolve_the_same_live_authorization(
    context: tuple[InvocationServices, UserDTO, UserDTO], is_admin: bool
) -> None:
    services, _, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    jwt = _session_token(account)
    services.users.update(account.user_id, UserUpdateRequest(is_admin=is_admin))
    principal = resolve_api_key_user(created.secret)
    session = get_current_user(_credentials(jwt))
    assert principal is not None
    assert principal.user_id == session.user_id == account.user_id
    assert principal.email == session.email
    assert principal.token_epoch == session.token_epoch
    assert principal.is_admin == session.is_admin == is_admin


@pytest.mark.parametrize("setting", ["api_keys_enabled", "multiuser"])
def test_disabled_key_resolution_does_not_query_database(
    context: tuple[InvocationServices, UserDTO, UserDTO], setting: str
) -> None:
    services, _, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    setattr(services.configuration, setting, False)
    with capture_statements(services.database) as statements:
        assert resolve_api_key_user(created.secret) is None
    assert not statements


def test_non_key_bearer_is_not_sent_to_key_service(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    jwt = _session_token(account)
    with capture_statements(services.database) as statements:
        assert resolve_api_key_user(jwt) is None
        assert resolve_api_key_user("not-a-credential") is None
        assert resolve_api_key_user("invk_invalid") is None
    assert not statements
    assert get_current_user(_credentials(jwt)).user_id == account.user_id


def test_unknown_or_revoked_key_cannot_resolve_account(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    assert resolve_api_key_user(generate_api_key()) is None
    assert services.api_keys.revoke(
        account.user_id, account.user_id, created.metadata.key_id, actor_token_epoch=account.token_epoch
    )
    assert resolve_api_key_user(created.secret) is None


def test_session_dependency_does_not_accept_api_key(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    assert resolve_api_key_user(created.secret) is not None
    with pytest.raises(HTTPException) as raised:
        get_session_user(_credentials(created.secret))
    assert raised.value.status_code == 401
    assert get_session_user(_credentials(_session_token(account))).user_id == account.user_id


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_username_password_and_api_key_share_identity_and_board_permissions(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, admin, account = context
    client = TestClient(app)
    login = client.post("/api/v1/auth/login", json={"identifier": account.username, "password": "TestPassword123"})
    assert login.status_code == 200
    jwt = login.json()["token"]
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    for token in (jwt, created.secret):
        identity = client.get("/api/v1/auth/me", headers=_headers(token))
        assert identity.status_code == 200
        assert identity.json()["user_id"] == account.user_id
    board = client.post("/api/v1/boards/", params={"board_name": "Automation"}, headers=_headers(created.secret))
    assert board.status_code == 201
    assert "X-Refreshed-Token" not in board.headers
    path = f"/api/v1/boards/{board.json()['board_id']}"
    assert client.get(path, headers=_headers(jwt)).status_code == 200
    assert client.get(path, headers=_headers(created.secret)).status_code == 200
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Automation", 1, actor_token_epoch=other.token_epoch)
    for token in (_session_token(other), other_key.secret):
        assert client.get(path, headers=_headers(token)).status_code == 403


def test_general_admin_route_uses_live_role_for_both_credentials(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch
) -> None:
    services, _, account = context
    monkeypatch.setattr("invokeai.app.api.routers.app_info.get_config", lambda: services.configuration)
    client = TestClient(app)
    jwt = _session_token(account)
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    for is_admin, expected in ((False, 403), (True, 200), (False, 403)):
        services.users.update(account.user_id, UserUpdateRequest(is_admin=is_admin))
        for token in (jwt, created.secret):
            assert client.get("/api/v1/app/runtime_config", headers=_headers(token)).status_code == expected


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("POST", "/api/v1/auth/logout", None),
        ("POST", "/api/v1/auth/media-cookie", None),
        ("PATCH", "/api/v1/auth/me", {"username": "Changed", "current_password": "TestPassword123"}),
        ("GET", "/api/v1/auth/generate-password", None),
        ("GET", "/api/v1/auth/users", None),
        ("POST", "/api/v1/auth/users", {"username": "NewUser", "password": "TestPassword123"}),
        ("GET", "/api/v1/auth/users/{id}", None),
        ("PATCH", "/api/v1/auth/users/{id}", {"is_admin": True}),
        ("DELETE", "/api/v1/auth/users/{id}", None),
        ("GET", "/api/v1/auth/single-user-work", None),
        ("POST", "/api/v1/auth/single-user-work/transfer", None),
    ],
)
def test_even_admin_api_keys_cannot_use_session_management_routes(
    context: tuple[InvocationServices, UserDTO, UserDTO], method: str, path: str, body: dict | None
) -> None:
    services, admin, account = context
    services.api_keys.set_permission(admin.user_id, admin.user_id, True, actor_token_epoch=admin.token_epoch)
    created = services.api_keys.create(admin.user_id, "Automation", 1, actor_token_epoch=admin.token_epoch)
    client = TestClient(app)
    response = client.request(
        method, path.replace("{id}", account.user_id), headers=_headers(created.secret), json=body
    )
    assert response.status_code == 401
    assert "X-Refreshed-Token" not in response.headers
    assert "set-cookie" not in response.headers
    metadata = services.api_keys.list_keys(admin.user_id, admin.user_id, actor_token_epoch=admin.token_epoch)
    assert metadata[0].last_used_at is None


def test_disabled_keys_do_not_disable_existing_jwt_requests(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    services.configuration.api_keys_enabled = False
    client = TestClient(app)
    assert client.get("/api/v1/auth/me", headers=_headers(created.secret)).status_code == 401
    assert client.get("/api/v1/auth/me", headers=_headers(_session_token(account))).status_code == 200


@pytest.mark.parametrize("key_first", [False, True])
def test_duplicate_authorization_headers_rejected(
    context: tuple[InvocationServices, UserDTO, UserDTO], key_first: bool
) -> None:
    services, _, account = context
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    jwt = _session_token(account)
    tokens = (key, jwt) if key_first else (jwt, key)
    client = TestClient(app)
    response = client.get("/api/v1/auth/me", headers=[("Authorization", f"Bearer {token}") for token in tokens])
    assert response.status_code == 401


@pytest.mark.parametrize("kind", ["different-jwts", "different-keys", "identical", "comma-keys", "comma-jwts"])
def test_ambiguous_credentials_never_authenticate_or_refresh(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    services, admin, account = context
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    other_key = services.api_keys.create(other.user_id, "Automation", 1, actor_token_epoch=other.token_epoch).secret
    jwt = _session_token(account)
    other_jwt = _session_token(other)
    if kind == "different-jwts":
        tokens = (jwt, other_jwt)
    elif kind == "identical":
        tokens = (jwt, jwt)
    elif kind == "comma-jwts":
        tokens = (jwt, other_jwt)
    else:
        tokens = (key, other_key)
    headers = [("Authorization", f"Bearer {token}") for token in tokens]
    if kind.startswith("comma-"):
        headers = [("Authorization", ", ".join(value for _, value in headers))]

    def unexpected_verification(token: str) -> TokenData | None:
        pytest.fail("Ambiguous credentials reached verification")

    monkeypatch.setattr(token_service, "verify_token", unexpected_verification)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.verify_token", unexpected_verification)
    monkeypatch.setattr(services.api_keys, "authenticate", unexpected_verification)
    client = TestClient(app)
    response = client.post("/api/v1/boards/", params={"board_name": "Rejected"}, headers=headers)
    assert response.status_code == 401
    assert "X-Refreshed-Token" not in response.headers
    assert "set-cookie" not in response.headers
    assert all(token not in response.text for token in tokens)
    middleware = _upload_middleware()
    response = TestClient(middleware).post("/api/v1/videos/upload", headers=headers, content=b"x")
    assert response.status_code == 401
    assert middleware._active == 0
    assert middleware._active_by_user == {}


@pytest.mark.parametrize(
    ("error_type", "expected_status", "retry_after", "detail"),
    [
        (DatabaseUnavailableError, 503, "1", "The database is busy; try again"),
        (DatabaseError, 500, None, "Authentication unavailable"),
    ],
)
def test_api_key_database_failure_is_unavailable_not_a_jwt_fallback(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error_type: type[DatabaseError],
    expected_status: int,
    retry_after: str | None,
    detail: str,
) -> None:
    services, _, account = context
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    digest = hash_api_key(key)
    assert digest is not None

    def unavailable(token: str) -> None:
        try:
            raise RuntimeError(f"Synthetic driver diagnostic: {token} {digest}")
        except RuntimeError as cause:
            raise error_type(f"Synthetic database diagnostic: {token} {digest}") from cause

    monkeypatch.setattr(services.api_keys, "authenticate", unavailable)
    with pytest.raises(HTTPException) as caught:
        get_current_user(HTTPAuthorizationCredentials(scheme="Bearer", credentials=key))
    assert caught.value.status_code == expected_status
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None

    client = TestClient(app)
    response = client.get("/api/v1/auth/me", headers=_headers(key))
    assert response.status_code == expected_status
    assert response.json()["detail"] == detail
    assert response.headers.get("Retry-After") == retry_after
    assert "X-Refreshed-Token" not in response.headers
    assert "set-cookie" not in response.headers
    assert client.get("/api/v1/auth/me", headers=_headers(_session_token(account))).status_code == 200

    middleware = _upload_middleware()
    upload = TestClient(middleware).post("/api/v1/videos/upload", headers=_headers(key), content=b"x")
    assert upload.status_code == expected_status
    assert upload.json()["detail"] == detail
    assert upload.headers.get("Retry-After") == retry_after
    assert upload.headers.get("connection") == "close"
    assert middleware._active == 0 and middleware._active_by_user == {}
    assert "Authentication database" in caplog.text
    for secret in (key, digest):
        assert secret not in response.text
        assert secret not in upload.text
        assert secret not in str(caught.value)
        assert secret not in caplog.text


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_media_bearer_keys_share_jwt_permissions_and_never_fall_back_to_cookie(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str
) -> None:
    services, admin, account = context
    services.image_records.save(
        image_name="private-image",
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=100,
        height=100,
        has_workflow=False,
        user_id=account.user_id,
    )
    media = tmp_path / "media.png"
    media.write_bytes(b"media")
    monkeypatch.setattr(services.images, "get_served_path", lambda *args, **kwargs: str(media))
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Automation", 1, actor_token_epoch=other.token_epoch)
    client = TestClient(app)
    path = f"/api/v1/images/i/private-image/{suffix}"
    jwt = _session_token(account)
    for token in (jwt, key.secret):
        response = client.get(path, headers=_headers(token))
        assert response.status_code == 200
        assert response.content == b"media"
        assert response.headers["cache-control"] == "private, no-store"
    for token in (_session_token(other), other_key.secret):
        assert client.get(path, headers=_headers(token)).status_code == 403
    assert client.get(path, params={"api_key": key.secret}).status_code == 401
    client.cookies.set("invokeai_media_token", key.secret)
    assert client.get(path).status_code == 401
    client.cookies.clear()
    client.cookies.set("invokeai_media_token", jwt)
    assert client.get(path).status_code == 200
    # An explicit unusable header must not be interpreted as no header.
    for header in ("", "Bearer", "Basic dGVzdDp0ZXN0", "NotBearer invalid"):
        response = client.get(path, headers={"Authorization": header})
        assert response.status_code == 401
        if header:
            assert header not in response.text
    assert client.get(path).status_code == 200
    assert services.api_keys.revoke(
        account.user_id, account.user_id, key.metadata.key_id, actor_token_epoch=account.token_epoch
    )
    assert client.get(path, headers=_headers(key.secret)).status_code == 401
    assert client.get(path, headers=_headers(other_key.secret)).status_code == 403
    client.cookies.clear()
    client.cookies.set("invokeai_media_token", other_key.secret)
    assert client.get(path).status_code == 401

    # Header ambiguity and explicit-header precedence are intentional security
    # hardening, independent of whether account API keys are enabled.
    services.configuration.api_keys_enabled = False
    client.cookies.clear()
    client.cookies.set("invokeai_media_token", jwt)
    assert client.get(path).status_code == 200
    assert client.get(path, headers=_headers(jwt)).status_code == 200
    for header in ("", "Bearer", "Basic dGVzdDp0ZXN0", "NotBearer invalid"):
        assert client.get(path, headers={"Authorization": header}).status_code == 401
    duplicate = [("Authorization", f"Bearer {jwt}"), ("Authorization", f"Bearer {_session_token(other)}")]
    joined = [("Authorization", ", ".join(value for _, value in duplicate))]
    for headers in (duplicate, joined):
        assert client.get(path, headers=headers).status_code == 401
        assert client.get("/api/v1/auth/me", headers=headers).status_code == 401
    assert client.get(path).status_code == 200


def _upload_middleware() -> VideoUploadLimitASGIMiddleware:
    application = FastAPI()

    @application.post("/api/v1/videos/upload")
    async def upload() -> Response:
        return Response(status_code=204)

    return VideoUploadLimitASGIMiddleware(
        application,
        max_body_bytes=16,
        max_concurrent=2,
        max_concurrent_per_user=1,
        identify_user=_identify_video_upload_user_async,
    )


def test_upload_keys_and_jwts_share_account_capacity(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, admin, account = context
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    second = services.api_keys.create(
        account.user_id, "Second automation", 1, actor_token_epoch=account.token_epoch
    ).secret
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Automation", 1, actor_token_epoch=other.token_epoch).secret
    middleware = _upload_middleware()
    client = TestClient(middleware)
    path = "/api/v1/videos/upload"
    jwt = _session_token(account)
    for token in (jwt, key, second):
        assert client.post(path, headers=_headers(token), content=b"x").status_code == 204
        assert client.post(path, headers=_headers(token), content=b"x" * 17).status_code == 413
    middleware._active = 1
    middleware._active_by_user[account.user_id] = 1
    for token in (jwt, key, second):
        assert client.post(path, headers=_headers(token), content=b"x").status_code == 429
    assert client.post(path, headers=_headers(other_key), content=b"x").status_code == 204
    assert middleware._active == 1
    assert middleware._active_by_user == {account.user_id: 1}


@pytest.mark.parametrize("state", ["revoked", "disabled", "unknown", "ambiguous", "unavailable", "permanent-failure"])
def test_upload_gate_fails_closed_before_capacity_or_body_processing(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    services, _, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    headers = [("Authorization", f"Bearer {created.secret}")]
    if state == "revoked":
        assert services.api_keys.revoke(
            account.user_id, account.user_id, created.metadata.key_id, actor_token_epoch=account.token_epoch
        )
    elif state == "disabled":
        services.configuration.api_keys_enabled = False
    elif state == "unknown":
        headers = [("Authorization", f"Bearer {generate_api_key()}")]
    elif state == "ambiguous":
        headers.append(("Authorization", f"Bearer {_session_token(account)}"))
    else:

        def unavailable(token: str) -> None:
            if state == "unavailable":
                raise DatabaseUnavailableError("Synthetic database outage")
            raise DatabaseError("Synthetic non-transient failure")

        monkeypatch.setattr(services.api_keys, "authenticate", unavailable)
    middleware = _upload_middleware()
    received = 0

    async def observe_receive(scope: Scope, receive: Receive, send: Send) -> None:
        async def counted_receive() -> Message:
            nonlocal received
            received += 1
            return await receive()

        await middleware(scope, counted_receive, send)

    response = TestClient(observe_receive).post("/api/v1/videos/upload", headers=headers, content=b"x" * 17)
    assert response.status_code == {"unavailable": 503, "permanent-failure": 500}.get(state, 401)
    assert response.headers.get("Retry-After") == ("1" if state == "unavailable" else None)
    assert received == 0
    assert response.headers.get("connection") == "close"
    assert created.secret not in response.text
    assert middleware._active == 0
    assert middleware._active_by_user == {}


@pytest.mark.parametrize("header_format", ["Bearer {}", "bearer {}", "BEARER {}", "bEaReR {}", "Bearer  {}"])
def test_api_key_never_reaches_jwt_refresh_even_on_successful_mutation(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch, header_format: str
) -> None:
    services, _, account = context
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    calls: list[str] = []
    original = token_service.verify_token

    def record(token: str) -> TokenData | None:
        calls.append(token)
        return original(token)

    monkeypatch.setattr(token_service, "verify_token", record)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.verify_token", record)
    client = TestClient(app)
    headers = {"Authorization": header_format.format(key)}
    identity = client.get("/api/v1/auth/me", headers=headers)
    assert identity.status_code == 200
    assert identity.json()["user_id"] == account.user_id
    response = client.post("/api/v1/boards/", params={"board_name": "Key board"}, headers=headers)
    assert response.status_code == 201
    assert response.json()["user_id"] == account.user_id
    assert "X-Refreshed-Token" not in response.headers
    upload = TestClient(_upload_middleware()).post("/api/v1/videos/upload", headers=headers, content=b"x")
    assert upload.status_code == 204
    assert calls == []

    jwt = _session_token(account)
    response = client.post(
        "/api/v1/boards/", params={"board_name": "JWT board"}, headers={"Authorization": header_format.format(jwt)}
    )
    assert response.status_code == 201
    assert response.json()["user_id"] == account.user_id
    assert "X-Refreshed-Token" in response.headers
    assert calls and all(token == jwt for token in calls)


@pytest.mark.parametrize("multiuser", [True, False])
@pytest.mark.parametrize("header_format", ["Bearer {}", "bearer {}", "BEARER {}", "bEaReR {}", "Bearer  {}"])
def test_api_key_cannot_open_socket_session(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    monkeypatch: pytest.MonkeyPatch,
    multiuser: bool,
    header_format: str,
) -> None:
    services, _, account = context
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    jwt = _session_token(account)
    services.configuration.multiuser = multiuser

    def unexpected_verification(token: str) -> TokenData | None:
        pytest.fail("An explicit API-key socket attempt reached JWT verification")

    monkeypatch.setattr("invokeai.app.api.sockets.verify_token", unexpected_verification)

    async def reject_keys() -> None:
        socketio = SocketIO(FastAPI())
        header = {"HTTP_AUTHORIZATION": header_format.format(key)}
        assert await socketio._handle_connect("key-client", {}, {"token": key}) is False
        assert await socketio._handle_connect("header-client", header, None) is False
        assert await socketio._handle_connect("conflicting-payload", header, {"token": jwt}) is False
        jwt_header = {"HTTP_AUTHORIZATION": f"Bearer {jwt}"}
        assert await socketio._handle_connect("conflicting-header", jwt_header, {"token": key}) is False
        combined_header = {"HTTP_AUTHORIZATION": f"Bearer {jwt}, Bearer {key}"}
        assert await socketio._handle_connect("combined-header", combined_header, None) is False
        assert not socketio._socket_users

    asyncio.run(reject_keys())


@pytest.mark.parametrize("state", ["permission", "password", "deactivate", "delete", "disabled"])
def test_http_key_lifecycle_rejection_preserves_other_accounts(
    context: tuple[InvocationServices, UserDTO, UserDTO], state: str
) -> None:
    services, admin, account = context
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Automation", 1, actor_token_epoch=other.token_epoch).secret
    client = TestClient(app)
    path = "/api/v1/auth/me"
    assert client.get(path, headers=_headers(created.secret)).status_code == 200
    if state == "permission":
        services.api_keys.set_permission(admin.user_id, account.user_id, False, actor_token_epoch=admin.token_epoch)
        services.api_keys.set_permission(admin.user_id, account.user_id, True, actor_token_epoch=admin.token_epoch)
    elif state == "password":
        services.users.update(account.user_id, UserUpdateRequest(password="NewPassword123"))
    elif state == "deactivate":
        services.users.update(account.user_id, UserUpdateRequest(is_active=False))
        services.users.update(account.user_id, UserUpdateRequest(is_active=True))
    elif state == "delete":
        services.users.delete(account.user_id)
    else:
        services.configuration.api_keys_enabled = False
    response = client.get(path, headers=_headers(created.secret))
    assert response.status_code == 401
    assert created.secret not in response.text
    assert "X-Refreshed-Token" not in response.headers
    assert client.get(path, headers=_headers(_session_token(other))).status_code == 200
    expected = 401 if state == "disabled" else 200
    assert client.get(path, headers=_headers(other_key)).status_code == expected
    if state == "disabled":
        services.configuration.api_keys_enabled = True
        assert client.get(path, headers=_headers(created.secret)).status_code == 200
        assert client.get(path, headers=_headers(other_key)).status_code == 200


def test_explicit_api_key_does_not_become_system_access_in_single_user_mode(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch).secret
    services.configuration.multiuser = False
    client = TestClient(app)
    headers = _headers(key)
    assert client.get("/api/v1/auth/me", headers=headers).status_code == 401
    assert client.get("/api/v1/images/i/absent/full", headers=headers).status_code == 401
    assert client.post("/api/v1/auth/media-cookie", headers=headers).status_code == 401
    assert client.post("/api/v1/auth/media-cookie").status_code == 200
    rejected = client.post("/api/v1/boards/", params={"board_name": "Rejected"}, headers=headers)
    assert rejected.status_code == 401
    anonymous = client.post("/api/v1/boards/", params={"board_name": "Anonymous"})
    assert anonymous.status_code == 201
    assert anonymous.json()["user_id"] == "system"
    upload_client = TestClient(_upload_middleware())
    assert upload_client.post("/api/v1/videos/upload", headers=headers, content=b"x").status_code == 401
    assert upload_client.post("/api/v1/videos/upload", content=b"x").status_code == 204

    async def reject_key() -> None:
        socketio = SocketIO(FastAPI())
        assert await socketio._handle_connect("key-client", {}, {"token": key}) is False
        assert not socketio._socket_users

    asyncio.run(reject_key())


def test_api_key_enqueue_receipt_and_queue_item_use_the_existing_account_scope(
    context: tuple[InvocationServices, UserDTO, UserDTO], mock_invoker: Invoker
) -> None:
    services, admin, account = context
    queue = SessionQueue(services.database)
    services.session_queue = queue
    queue.start(mock_invoker)
    created = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Automation", 1, actor_token_epoch=other.token_epoch).secret
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt="private generation prompt"))
    batch = Batch(graph=graph, idempotency_key="api-key-enqueue-test")
    client = TestClient(app)
    response = client.post(
        "/api/v1/queue/default/enqueue_batch",
        headers=_headers(created.secret),
        json={"batch": batch.model_dump(mode="json"), "prepend": False},
    )
    assert response.status_code == 200, response.text
    assert response.json()["enqueued"] == 1
    item_id = response.json()["item_ids"][0]
    assert queue.get_queue_item(item_id).user_id == account.user_id
    assert "X-Refreshed-Token" not in response.headers
    receipt_path = "/api/v1/queue/default/enqueue_batch/receipt"
    params = {"idempotency_key": batch.idempotency_key}
    jwt = _session_token(account)
    jwt_receipt = client.get(receipt_path, headers=_headers(jwt), params=params)
    key_receipt = client.get(receipt_path, headers=_headers(created.secret), params=params)
    assert jwt_receipt.status_code == key_receipt.status_code == 200
    assert jwt_receipt.json() == key_receipt.json()
    assert key_receipt.json()["item_ids"] == [item_id]
    for token in (_session_token(other), other_key):
        assert client.get(receipt_path, headers=_headers(token), params=params).status_code == 404
    item_path = f"/api/v1/queue/default/i/{item_id}"
    owner_jwt = client.get(item_path, headers=_headers(jwt))
    owner_key = client.get(item_path, headers=_headers(created.secret))
    assert owner_jwt.status_code == owner_key.status_code == 200
    assert owner_jwt.json() == owner_key.json()
    for token in (_session_token(other), other_key):
        item = client.get(item_path, headers=_headers(token))
        assert item.status_code == 200
        assert item.json()["user_id"] == "redacted"
        assert "private generation prompt" not in item.text


_VIDEO_BYTES = b"synthetic video bytes for authentication tests"


@pytest.fixture
def upload_storage(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    mock_invoker: Invoker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Real application services; only video format/codec I/O is stubbed."""
    services, _, _ = context
    services.files = DiskFileService(tmp_path / "files", max_file_size=1024)
    services.names = SimpleNameService()
    services.urls = LocalUrlService()
    services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    services.video_files.start(mock_invoker)
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    font_service = FontService(services.database, fonts_dir=tmp_path / "fonts", storage_dir=tmp_path / "uploaded-fonts")
    services.fonts = font_service
    # Keep real multipart parsing, gallery records, authorization and disk storage.
    # No actual codec or FFmpeg process is needed to prove who owns the uploaded file.
    monkeypatch.setattr(videos, "_is_mp4_file", lambda path: True)
    monkeypatch.setattr(videos, "probe_media_streams", lambda path: MediaProbe(video_codec="h264", audio_codec=None))
    monkeypatch.setattr(videos, "probe_video_with_codec", lambda path: (48, 32, 1.0, 8.0, "h264"))
    monkeypatch.setattr(
        videos, "extract_representative_video_frame", lambda *args, **kwargs: Image.new("RGB", (48, 32))
    )
    monkeypatch.setattr(
        videos, "extract_metadata_from_video", lambda *args, **kwargs: ExtractedMetadata(None, None, None)
    )
    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.read_mp4_tags", lambda *args, **kwargs: {})
    try:
        yield
    finally:
        font_service.stop()


def _video_upload(client: TestClient, token: str, board_id: str | None = None):
    params = {"video_category": "general", "is_intermediate": "false"}
    if board_id is not None:
        params["board_id"] = board_id
    return client.post(
        "/api/v1/videos/upload",
        params=params,
        headers=_headers(token),
        files={"file": ("clip.mp4", _VIDEO_BYTES, "video/mp4")},
    )


@pytest.mark.parametrize("kind", ["video", "file", "font", "project"])
def test_production_upload_routes_reauthenticate_after_admission(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    upload_storage: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Revoke after the real ingress lease, before downstream route authentication."""
    services, admin, account = context
    key = services.api_keys.create(account.user_id, "Control", 1, actor_token_epoch=account.token_epoch)
    revoked = services.api_keys.create(
        account.user_id, "Revoked during admission", 1, actor_token_epoch=account.token_epoch
    )
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Other account", 1, actor_token_epoch=other.token_epoch)
    client = TestClient(app)
    claims: list[RequestBodyLimitASGIMiddleware] = []
    original_claim = RequestBodyLimitASGIMiddleware._claim_capacity
    revoke_on_claim = False

    def claim(middleware: RequestBodyLimitASGIMiddleware, per_user_key: str | None) -> None:
        assert per_user_key == account.user_id
        original_claim(middleware, per_user_key)
        claims.append(middleware)
        assert middleware._active_by_user[account.user_id] == 1
        if revoke_on_claim:
            assert services.api_keys.revoke(
                account.user_id, account.user_id, revoked.metadata.key_id, actor_token_epoch=account.token_epoch
            )

    monkeypatch.setattr(RequestBodyLimitASGIMiddleware, "_claim_capacity", claim)

    def upload(token: str):
        if kind == "video":
            return _video_upload(client, token)
        if kind == "file":
            return client.post(
                "/api/v1/files/upload", headers=_headers(token), files={"file": ("notes.txt", b"hello", "text/plain")}
            )
        if kind == "font":
            data = (
                Path(__file__).parents[3] / "invokeai" / "assets" / "fonts" / "inter" / "Inter-Regular.ttf"
            ).read_bytes()
            return client.post(
                "/api/v1/fonts", headers=_headers(token), files={"file": ("Inter-Regular.ttf", data, "font/ttf")}
            )
        return client.post("/api/v1/projects/", headers=_headers(token), json={"name": "Project", "data": {}})

    # Positive control through the very same production route and middleware.
    accepted = upload(key.secret)
    assert accepted.status_code == (200 if kind == "font" else 201), accepted.text
    assert "X-Refreshed-Token" not in accepted.headers
    assert len(claims) == 1
    middleware = claims[0]
    assert middleware._active == 0 and middleware._active_by_user == {}
    payload = accepted.json()
    jwt = _session_token(account)
    if kind == "video":
        name = payload["video_name"]
        assert services.video_records.get_user_id(name) == account.user_id
        assert Path(services.videos.get_path(name)).read_bytes() == _VIDEO_BYTES
        path = f"/api/v1/videos/i/{name}"
    elif kind == "file":
        path = f"/api/v1/files/i/{payload['file_id']}"
    elif kind == "font":
        assert payload["created"] is True
        assert services.fonts.list(user_id=account.user_id)[1] == 1
        path = f"/api/v1/fonts/{payload['font']['id']}"
    else:
        path = f"/api/v1/projects/{payload['project_id']}"
        assert any(
            project.project_id == payload["project_id"] for project in services.project_records.list(account.user_id)
        )
    assert client.get(path, headers=_headers(jwt)).status_code == 200
    assert client.get(path, headers=_headers(other_key.secret)).status_code in (403, 404)

    def persisted() -> tuple[Any, ...]:
        return (
            {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()},
            services.video_records.get_many(is_admin=True).items,
            services.fonts.list(user_id=account.user_id),
            services.project_records.list(account.user_id),
        )

    before = persisted()
    revoke_on_claim = True
    rejected = upload(revoked.secret)
    assert rejected.status_code == 401, rejected.text
    assert "X-Refreshed-Token" not in rejected.headers
    assert claims == [middleware, middleware]
    assert middleware._active == 0 and middleware._active_by_user == {}
    assert persisted() == before
    assert client.get("/api/v1/auth/me", headers=_headers(revoked.secret)).status_code == 401
    assert client.get(path, headers=_headers(key.secret)).status_code == 200


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_video_media_keys_share_jwt_range_and_board_access(
    context: tuple[InvocationServices, UserDTO, UserDTO], upload_storage: None, suffix: str
) -> None:
    services, admin, account = context
    key = services.api_keys.create(account.user_id, "Video owner", 1, actor_token_epoch=account.token_epoch)
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Other account", 1, actor_token_epoch=other.token_epoch)
    client = TestClient(app)
    board = client.post("/api/v1/boards/", params={"board_name": "Video board"}, headers=_headers(key.secret))
    assert board.status_code == 201
    board_id = board.json()["board_id"]
    uploaded = _video_upload(client, key.secret, board_id)
    assert uploaded.status_code == 201, uploaded.text
    name = uploaded.json()["video_name"]
    assert uploaded.json()["board_id"] == board_id
    assert services.video_records.get_user_id(name) == account.user_id
    path = f"/api/v1/videos/i/{name}/{suffix}"
    expected = 206 if suffix == "full" else 200
    range_headers = {"Range": "bytes=2-5"} if suffix == "full" else {}
    jwt = _session_token(account)
    other_jwt = _session_token(other)

    def read(token: str):
        return client.get(path, headers={**_headers(token), **range_headers})

    owner_jwt = read(jwt)
    owner_key = read(key.secret)
    assert owner_jwt.status_code == owner_key.status_code == expected
    assert owner_jwt.content == owner_key.content
    assert owner_key.headers["cache-control"] == "private, no-store"
    if suffix == "full":
        assert owner_key.content == _VIDEO_BYTES[2:6]
        assert owner_key.headers["content-range"] == f"bytes 2-5/{len(_VIDEO_BYTES)}"
    else:
        assert owner_key.content == Path(services.videos.get_path(name, thumbnail=True)).read_bytes()
        assert owner_key.headers["content-type"] == "image/webp"
    for token in (other_jwt, other_key.secret):
        assert read(token).status_code == 403
    for visibility, status_code in (("shared", expected), ("private", 403)):
        changed = client.patch(
            f"/api/v1/boards/{board_id}", json={"board_visibility": visibility}, headers=_headers(jwt)
        )
        assert changed.status_code == 201
        for token in (other_jwt, other_key.secret):
            result = read(token)
            assert result.status_code == status_code
            if status_code == expected:
                assert result.content == owner_key.content
    assert services.api_keys.revoke(
        account.user_id, account.user_id, key.metadata.key_id, actor_token_epoch=account.token_epoch
    )
    assert read(key.secret).status_code == 401
    assert read(jwt).status_code == expected


def test_admin_permission_routes_grant_withdraw_and_regrant(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, admin, account = context
    client = TestClient(app)
    headers = _headers(_session_token(admin))
    path = f"/api/v1/auth/users/{account.user_id}/api-key-permission"
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    other_path = f"/api/v1/auth/users/{other.user_id}/api-key-permission"
    denied = client.get(other_path, headers=headers)
    assert denied.status_code == 200
    assert denied.json() == {"user_id": other.user_id, "allowed": False}
    assert denied.headers["Cache-Control"] == "no-store"
    granted = client.put(other_path, headers=headers, json={"allowed": True})
    assert granted.status_code == 200
    assert granted.json() == {"user_id": other.user_id, "allowed": True}
    assert granted.headers["Cache-Control"] == "no-store"
    key = services.api_keys.create(account.user_id, "Existing", 1, actor_token_epoch=account.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Other", 1, actor_token_epoch=other.token_epoch)
    assert client.get(path, headers=headers).json() == {"user_id": account.user_id, "allowed": True}
    for allowed in (False, False, True):
        changed = client.put(path, headers=headers, json={"allowed": allowed})
        assert changed.status_code == 200
        assert changed.json() == {"user_id": account.user_id, "allowed": allowed}
        assert client.get(path, headers=headers).json() == changed.json()
        assert client.get("/api/v1/auth/me", headers=_headers(key.secret)).status_code == 401
        assert client.get("/api/v1/auth/me", headers=_headers(other_key.secret)).status_code == 200
    new_key = services.api_keys.create(account.user_id, "Replacement", 1, actor_token_epoch=account.token_epoch)
    assert client.get("/api/v1/auth/me", headers=_headers(new_key.secret)).status_code == 200
    assert client.get("/api/v1/auth/me", headers=_headers(_session_token(account))).status_code == 200


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_admin_permission_routes_require_admin_session_and_real_target(
    context: tuple[InvocationServices, UserDTO, UserDTO], method: str
) -> None:
    services, admin, account = context
    services.api_keys.set_permission(admin.user_id, admin.user_id, True, actor_token_epoch=admin.token_epoch)
    admin_key = services.api_keys.create(admin.user_id, "Admin automation", 1, actor_token_epoch=admin.token_epoch)
    key = services.api_keys.create(account.user_id, "Automation", 1, actor_token_epoch=account.token_epoch)
    client = TestClient(app)
    path = f"/api/v1/auth/users/{account.user_id}/api-key-permission"
    kwargs = {"json": {"allowed": False}} if method == "PUT" else {}
    for headers, expected in (
        ({}, 401),
        (_headers(key.secret), 401),
        (_headers(admin_key.secret), 401),
        (_headers(_session_token(account)), 403),
    ):
        result = client.request(method, path, headers=headers, **kwargs)
        assert result.status_code == expected, result.text
        assert "X-Refreshed-Token" not in result.headers
    headers = _headers(_session_token(admin))
    for target in ("system", "missing-account"):
        result = client.request(method, f"/api/v1/auth/users/{target}/api-key-permission", headers=headers, **kwargs)
        assert result.status_code == 404
    assert services.api_keys.get_permission(account.user_id, account.user_id, actor_token_epoch=account.token_epoch)
    for owner, created in ((admin, admin_key), (account, key)):
        metadata = services.api_keys.list_keys(owner.user_id, owner.user_id, actor_token_epoch=owner.token_epoch)
        assert metadata == [created.metadata]


@pytest.mark.parametrize("setting", ["api_keys_enabled", "multiuser"])
@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_admin_permission_routes_require_enabled_multiuser_feature(
    context: tuple[InvocationServices, UserDTO, UserDTO], setting: str, method: str
) -> None:
    services, admin, account = context
    setattr(services.configuration, setting, False)
    client = TestClient(app)
    kwargs = {"json": {"allowed": False}} if method == "PUT" else {}
    result = client.request(
        method,
        f"/api/v1/auth/users/{account.user_id}/api-key-permission",
        headers=_headers(_session_token(admin)),
        **kwargs,
    )
    assert result.status_code == 403
    setattr(services.configuration, setting, True)
    assert services.api_keys.get_permission(account.user_id, account.user_id, actor_token_epoch=account.token_epoch)


@pytest.mark.parametrize(
    "body", [{}, {"allowed": "false"}, {"allowed": 1}, {"allowed": None}, {"allowed": False, "extra": True}]
)
def test_admin_permission_update_requires_explicit_boolean(
    context: tuple[InvocationServices, UserDTO, UserDTO], body: dict[str, Any]
) -> None:
    services, admin, account = context
    result = TestClient(app).put(
        f"/api/v1/auth/users/{account.user_id}/api-key-permission", headers=_headers(_session_token(admin)), json=body
    )
    assert result.status_code == 422
    assert services.api_keys.get_permission(account.user_id, account.user_id, actor_token_epoch=account.token_epoch)


@pytest.mark.parametrize("change", ["password", "demotion"])
@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_admin_permission_routes_recheck_session_and_role_inside_transaction(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch, change: str, method: str
) -> None:
    services, admin, _ = context
    services.users.create(UserCreateRequest(username="SecondAdmin", password="TestPassword123", is_admin=True))
    services.api_keys.set_permission(admin.user_id, admin.user_id, True, actor_token_epoch=admin.token_epoch)
    name = "get_permission" if method == "GET" else "set_permission"
    original = getattr(services.api_keys, name)
    calls = []

    def changed_before_transaction(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["actor_token_epoch"])
        update = (
            UserUpdateRequest(password="AnotherPassword123")
            if change == "password"
            else UserUpdateRequest(is_admin=False)
        )
        services.users.update(admin.user_id, update)
        return original(*args, **kwargs)

    kwargs = {"json": {"allowed": False}} if method == "PUT" else {}
    with monkeypatch.context() as patch:
        patch.setattr(services.api_keys, name, changed_before_transaction)
        result = TestClient(app).request(
            method,
            f"/api/v1/auth/users/{admin.user_id}/api-key-permission",
            headers=_headers(_session_token(admin)),
            **kwargs,
        )
    assert calls == [admin.token_epoch]
    assert result.status_code == (401 if change == "password" else 403), result.text
    assert "X-Refreshed-Token" not in result.headers
    live = services.users.get(admin.user_id)
    assert live is not None
    assert services.api_keys.get_permission(live.user_id, live.user_id, actor_token_epoch=live.token_epoch)


@pytest.mark.parametrize("method", ["GET", "PUT"])
@pytest.mark.parametrize("error_type, expected", [(DatabaseUnavailableError, 503), (DatabaseError, 500)])
def test_admin_permission_routes_sanitize_database_failures(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    method: str,
    error_type: type[DatabaseError],
    expected: int,
) -> None:
    services, admin, account = context
    marker = "sensitive-database-diagnostic"

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error_type(marker)

    with pytest.raises(HTTPException) as caught:
        _run_api_key_management(fail)
    assert caught.value.status_code == expected
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert marker not in str(caught.value)

    name = "get_permission" if method == "GET" else "set_permission"
    monkeypatch.setattr(services.api_keys, name, fail)
    kwargs = {"json": {"allowed": False}} if method == "PUT" else {}
    result = TestClient(app).request(
        method,
        f"/api/v1/auth/users/{account.user_id}/api-key-permission",
        headers=_headers(_session_token(admin)),
        **kwargs,
    )
    assert result.status_code == expected
    assert result.headers.get("Retry-After") == ("1" if expected == 503 else None)
    assert marker not in result.text and marker not in caplog.text
    assert "X-Refreshed-Token" not in result.headers


_MY_KEYS = "/api/v1/auth/me/api-keys"
_MY_PERMISSION = "/api/v1/auth/me/api-key-permission"
_CREATE_KEY_BODY = {"name": "Automation", "lifetime_days": 1}
_KEY_METADATA_FIELDS = {
    "key_id",
    "user_id",
    "name",
    "key_prefix",
    "created_at",
    "expires_at",
    "last_used_at",
    "revoked_at",
}


def test_personal_key_management_lifecycle(context: tuple[InvocationServices, UserDTO, UserDTO]) -> None:
    services, admin, account = context
    client = TestClient(app)
    headers = _headers(_session_token(account))
    assert client.get(_MY_PERMISSION, headers=headers).json() == {"user_id": account.user_id, "allowed": True}
    assert client.get(_MY_KEYS, headers=headers).json() == []
    created = client.post(_MY_KEYS, headers=headers, json=_CREATE_KEY_BODY)
    assert created.status_code == 201, created.text
    assert created.headers["Cache-Control"] == "no-store"
    data = created.json()
    assert set(data) == {"metadata", "secret"}
    metadata = data["metadata"]
    assert set(metadata) == _KEY_METADATA_FIELDS | {"status"}
    assert metadata["user_id"] == account.user_id and metadata["name"] == "Automation"
    secret = data["secret"]
    digest = hash_api_key(secret)
    assert digest is not None and digest not in created.text
    assert metadata["key_prefix"] == secret[:12]
    assert metadata["status"] == "active"
    assert client.get("/api/v1/auth/me", headers=_headers(secret)).json()["user_id"] == account.user_id
    listing = client.get(_MY_KEYS, headers=headers)
    assert listing.status_code == 200 and listing.headers["Cache-Control"] == "no-store"
    assert len(listing.json()) == 1 and set(listing.json()[0]) == _KEY_METADATA_FIELDS | {"status"}
    assert listing.json()[0]["last_used_at"] is not None
    assert secret not in listing.text and digest not in listing.text
    path = f"{_MY_KEYS}/{metadata['key_id']}"
    revoked = client.delete(path, headers=headers)
    assert revoked.status_code == 204 and revoked.content == b""
    assert revoked.headers["Cache-Control"] == "no-store"
    assert client.get("/api/v1/auth/me", headers=_headers(secret)).status_code == 401
    after = client.get(_MY_KEYS, headers=headers).json()[0]
    assert after["revoked_at"] is not None
    assert after["status"] == "revoked"
    assert client.delete(path, headers=headers).status_code == 404
    assert client.get(_MY_KEYS, headers=headers).json()[0] == after
    services.api_keys.set_permission(admin.user_id, account.user_id, False, actor_token_epoch=admin.token_epoch)
    assert client.get(_MY_PERMISSION, headers=headers).json()["allowed"] is False
    assert client.post(_MY_KEYS, headers=headers, json=_CREATE_KEY_BODY).status_code == 403
    assert client.get(_MY_KEYS, headers=headers).json() == [after]


def test_personal_key_management_admin_oversight_and_isolation(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, admin, account = context
    client = TestClient(app)
    alice_headers = _headers(_session_token(account))
    admin_headers = _headers(_session_token(admin))
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    key = services.api_keys.create(account.user_id, "Alice", 1, actor_token_epoch=account.token_epoch)
    other_key = services.api_keys.create(other.user_id, "Bob", 1, actor_token_epoch=other.token_epoch)
    target = f"/api/v1/auth/users/{other.user_id}/api-keys"
    assert client.get(target, headers=alice_headers).status_code == 403
    assert client.delete(f"{target}/{other_key.metadata.key_id}", headers=alice_headers).status_code == 403
    assert client.delete(f"{_MY_KEYS}/{other_key.metadata.key_id}", headers=alice_headers).status_code == 404
    result = client.get(target, headers=admin_headers)
    assert result.status_code == 200 and result.headers["Cache-Control"] == "no-store"
    assert [item["key_id"] for item in result.json()] == [other_key.metadata.key_id]
    assert set(result.json()[0]) == _KEY_METADATA_FIELDS | {"status"}
    assert result.json()[0]["status"] == "active"
    assert other_key.secret not in result.text and hash_api_key(other_key.secret) not in result.text
    assert client.delete(f"{target}/{key.metadata.key_id}", headers=admin_headers).status_code == 404
    assert client.post(target, headers=admin_headers, json=_CREATE_KEY_BODY).status_code == 405
    assert client.post(_MY_KEYS, headers=admin_headers, json=_CREATE_KEY_BODY).status_code == 403
    assert client.delete(f"{target}/{other_key.metadata.key_id}", headers=admin_headers).status_code == 204
    assert services.api_keys.authenticate(other_key.secret) is None
    assert services.api_keys.authenticate(key.secret) is not None
    for target_id in ("system", "missing-account"):
        target = f"/api/v1/auth/users/{target_id}/api-keys"
        assert client.get(target, headers=admin_headers).status_code == 404
        assert client.delete(f"{target}/{key.metadata.key_id}", headers=admin_headers).status_code == 404


_PERSONAL_MANAGEMENT_CASES = [
    ("GET", "me/api-key-permission", "get_permission"),
    ("GET", "me/api-keys", "list_keys"),
    ("POST", "me/api-keys", "create"),
    ("DELETE", "me/api-keys/{key_id}", "revoke"),
    ("DELETE", "me/api-keys/{key_id}/history", "remove_history"),
    ("GET", "users/{user_id}/api-keys", "list_keys"),
    ("DELETE", "users/{user_id}/api-keys/{key_id}", "revoke"),
    ("DELETE", "users/{user_id}/api-keys/{key_id}/history", "remove_history"),
]


@pytest.mark.parametrize("method, suffix, operation", _PERSONAL_MANAGEMENT_CASES)
def test_personal_key_management_requires_session(
    context: tuple[InvocationServices, UserDTO, UserDTO], method: str, suffix: str, operation: str
) -> None:
    services, admin, account = context
    services.api_keys.set_permission(admin.user_id, admin.user_id, True, actor_token_epoch=admin.token_epoch)
    key = services.api_keys.create(account.user_id, "Alice", 1, actor_token_epoch=account.token_epoch)
    admin_key = services.api_keys.create(admin.user_id, "Admin", 1, actor_token_epoch=admin.token_epoch)
    path = "/api/v1/auth/" + suffix.format(user_id=account.user_id, key_id=key.metadata.key_id)
    kwargs = {"json": _CREATE_KEY_BODY} if method == "POST" else {}
    client = TestClient(app)
    for headers in ({}, _headers(key.secret), _headers(admin_key.secret)):
        result = client.request(method, path, headers=headers, **kwargs)
        assert result.status_code == 401, result.text
        assert "X-Refreshed-Token" not in result.headers and "Set-Cookie" not in result.headers
    assert services.api_keys.list_keys(account.user_id, account.user_id, actor_token_epoch=account.token_epoch) == [
        key.metadata
    ]
    assert services.api_keys.list_keys(admin.user_id, admin.user_id, actor_token_epoch=admin.token_epoch) == [
        admin_key.metadata
    ]


@pytest.mark.parametrize("method, suffix, operation", _PERSONAL_MANAGEMENT_CASES)
@pytest.mark.parametrize("setting", ["api_keys_enabled", "multiuser"])
def test_personal_key_management_disabled(
    context: tuple[InvocationServices, UserDTO, UserDTO], method: str, suffix: str, operation: str, setting: str
) -> None:
    services, admin, account = context
    key = services.api_keys.create(account.user_id, "Alice", 1, actor_token_epoch=account.token_epoch)
    actor = admin if suffix.startswith("users/") else account
    path = "/api/v1/auth/" + suffix.format(user_id=account.user_id, key_id=key.metadata.key_id)
    kwargs = {"json": _CREATE_KEY_BODY} if method == "POST" else {}
    setattr(services.configuration, setting, False)
    result = TestClient(app).request(method, path, headers=_headers(_session_token(actor)), **kwargs)
    assert result.status_code == 403, result.text
    setattr(services.configuration, setting, True)
    assert services.api_keys.list_keys(account.user_id, account.user_id, actor_token_epoch=account.token_epoch) == [
        key.metadata
    ]


@pytest.mark.parametrize("method, suffix, operation", _PERSONAL_MANAGEMENT_CASES)
def test_personal_key_management_rechecks_epoch_after_http_auth(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    suffix: str,
    operation: str,
) -> None:
    services, admin, account = context
    key = services.api_keys.create(account.user_id, "Alice", 1, actor_token_epoch=account.token_epoch)
    actor = admin if suffix.startswith("users/") else account
    path = "/api/v1/auth/" + suffix.format(user_id=account.user_id, key_id=key.metadata.key_id)
    kwargs = {"json": _CREATE_KEY_BODY} if method == "POST" else {}
    original = getattr(services.api_keys, operation)
    calls = []

    def rotate(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["actor_token_epoch"])
        services.users.update(actor.user_id, UserUpdateRequest(password="NewPassword123"))
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(services.api_keys, operation, rotate)
        result = TestClient(app).request(method, path, headers=_headers(_session_token(actor)), **kwargs)
    assert calls == [actor.token_epoch]
    assert result.status_code == 401 and "X-Refreshed-Token" not in result.headers
    key = replace(key, metadata=replace(key.metadata, is_current=actor.user_id != account.user_id))
    live = services.users.get(account.user_id)
    assert live is not None
    assert services.api_keys.list_keys(account.user_id, account.user_id, actor_token_epoch=live.token_epoch) == [
        key.metadata
    ]


@pytest.mark.parametrize("operation", ["list_keys", "revoke", "remove_history"])
def test_personal_key_management_admin_self_target_rechecks_role(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    services, admin, _ = context
    services.users.create(UserCreateRequest(username="SecondAdmin", password="TestPassword123", is_admin=True))
    services.api_keys.set_permission(admin.user_id, admin.user_id, True, actor_token_epoch=admin.token_epoch)
    key = services.api_keys.create(admin.user_id, "Admin", 1, actor_token_epoch=admin.token_epoch)
    path = f"/api/v1/auth/users/{admin.user_id}/api-keys"
    method = "GET" if operation == "list_keys" else "DELETE"
    if method == "DELETE":
        path += f"/{key.metadata.key_id}"
    if operation == "remove_history":
        path += "/history"
    original = getattr(services.api_keys, operation)

    def demote(*args: Any, **kwargs: Any) -> Any:
        services.users.update(admin.user_id, UserUpdateRequest(is_admin=False))
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(services.api_keys, operation, demote)
        result = TestClient(app).request(method, path, headers=_headers(_session_token(admin)))
    assert result.status_code == 403
    assert services.api_keys.list_keys(admin.user_id, admin.user_id, actor_token_epoch=admin.token_epoch) == [
        key.metadata
    ]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"name": "", "lifetime_days": 1},
        {"name": 1, "lifetime_days": 1},
        {"name": "x" * 129, "lifetime_days": 1},
        {"name": "Key", "lifetime_days": True},
        {"name": "Key", "lifetime_days": "1"},
        {"name": "Key", "lifetime_days": 0},
        {"name": "Key", "lifetime_days": 366},
        {**_CREATE_KEY_BODY, "user_id": "other"},
    ],
)
def test_personal_key_management_rejects_invalid_creation_body(
    context: tuple[InvocationServices, UserDTO, UserDTO], body: dict[str, Any]
) -> None:
    services, _, account = context
    result = TestClient(app).post(_MY_KEYS, headers=_headers(_session_token(account)), json=body)
    assert result.status_code == 422, result.text
    assert services.api_keys.list_keys(account.user_id, account.user_id, actor_token_epoch=account.token_epoch) == []


def test_personal_key_management_service_validation_and_limits(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, _, account = context
    client = TestClient(app)
    headers = _headers(_session_token(account))
    services.configuration.api_keys_max_lifetime_days = 2
    for body in ({"name": " ", "lifetime_days": 1}, {"name": "Key", "lifetime_days": 3}):
        assert client.post(_MY_KEYS, headers=headers, json=body).status_code == 400
    assert client.get(_MY_KEYS, headers=headers).json() == []
    for i in range(20):
        services.api_keys.create(account.user_id, f"Key {i}", 1, actor_token_epoch=account.token_epoch)
    assert client.post(_MY_KEYS, headers=headers, json=_CREATE_KEY_BODY).status_code == 409
    assert len(client.get(_MY_KEYS, headers=headers).json()) == 20


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1", "offset=101"])
def test_personal_key_management_rejects_invalid_pagination(
    context: tuple[InvocationServices, UserDTO, UserDTO], query: str
) -> None:
    _, admin, account = context
    client = TestClient(app)
    assert client.get(f"{_MY_KEYS}?{query}", headers=_headers(_session_token(account))).status_code == 422
    path = f"/api/v1/auth/users/{account.user_id}/api-keys?{query}"
    assert client.get(path, headers=_headers(_session_token(admin))).status_code == 422


def test_personal_key_management_pagination(context: tuple[InvocationServices, UserDTO, UserDTO]) -> None:
    services, admin, account = context
    for i in range(3):
        services.api_keys.create(account.user_id, f"Key {i}", 1, actor_token_epoch=account.token_epoch)
    client = TestClient(app)
    headers = _headers(_session_token(account))
    all_keys = client.get(_MY_KEYS, headers=headers).json()
    assert len(all_keys) == 3
    assert client.get(f"{_MY_KEYS}?limit=1&offset=1", headers=headers).json() == all_keys[1:2]
    path = f"/api/v1/auth/users/{account.user_id}/api-keys?limit=1&offset=1"
    assert client.get(path, headers=_headers(_session_token(admin))).json() == all_keys[1:2]


def test_personal_key_management_creation_rate_limit(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch
) -> None:
    services, admin, account = context
    monkeypatch.setattr(api_key_service, "MAX_API_KEY_CREATIONS_PER_MINUTE", 1)
    client = TestClient(app)
    headers = _headers(_session_token(account))
    first = client.post(_MY_KEYS, headers=headers, json=_CREATE_KEY_BODY)
    assert first.status_code == 201
    assert client.delete(f"{_MY_KEYS}/{first.json()['metadata']['key_id']}", headers=headers).status_code == 204
    limited = client.post(_MY_KEYS, headers=headers, json=_CREATE_KEY_BODY)
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "60"
    assert limited.headers["Cache-Control"] == "no-store"
    assert "secret" not in limited.json() and "X-Refreshed-Token" not in limited.headers
    assert len(client.get(_MY_KEYS, headers=headers).json()) == 1
    services.api_keys.set_permission(admin.user_id, admin.user_id, True, actor_token_epoch=admin.token_epoch)
    assert client.post(_MY_KEYS, headers=_headers(_session_token(admin)), json=_CREATE_KEY_BODY).status_code == 201


def test_personal_key_management_effective_status(
    context: tuple[InvocationServices, UserDTO, UserDTO], monkeypatch: pytest.MonkeyPatch
) -> None:
    services, admin, account = context
    # Issue an already-expired key using a controlled service clock; the real HTTP clock remains unchanged.
    past = datetime.now(timezone.utc) - timedelta(days=2)

    class PastClock:
        @staticmethod
        def now(tz: Any) -> datetime:
            return past

    with monkeypatch.context() as patch:
        patch.setattr(api_key_service, "datetime", PastClock)
        expired = services.api_keys.create(account.user_id, "Expired", 1, actor_token_epoch=account.token_epoch)
    previous = services.api_keys.create(account.user_id, "Old epoch", 1, actor_token_epoch=account.token_epoch)
    revoked = services.api_keys.create(account.user_id, "Revoked", 1, actor_token_epoch=account.token_epoch)
    assert services.api_keys.revoke(
        account.user_id, account.user_id, revoked.metadata.key_id, actor_token_epoch=account.token_epoch
    )
    live = services.users.update(account.user_id, UserUpdateRequest(password="NewPassword123"))
    active = services.api_keys.create(live.user_id, "Current", 1, actor_token_epoch=live.token_epoch)
    expected = {
        expired.metadata.key_id: "expired",
        previous.metadata.key_id: "invalidated",
        revoked.metadata.key_id: "revoked",
        active.metadata.key_id: "active",
    }
    client = TestClient(app)
    own = client.get(_MY_KEYS, headers=_headers(_session_token(live)))
    oversight = client.get(f"/api/v1/auth/users/{live.user_id}/api-keys", headers=_headers(_session_token(admin)))
    for response in (own, oversight):
        assert response.status_code == 200
        assert {item["key_id"]: item["status"] for item in response.json()} == expected
        assert all(set(item) == _KEY_METADATA_FIELDS | {"status"} for item in response.json())
        assert previous.secret not in response.text and active.secret not in response.text
    for key in (expired, previous, revoked):
        assert client.get("/api/v1/auth/me", headers=_headers(key.secret)).status_code == 401
    assert client.get("/api/v1/auth/me", headers=_headers(active.secret)).status_code == 200


def test_personal_key_management_creation_failure_redacts_secret_and_digest(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    services, _, account = context
    original = services.api_keys.create(account.user_id, "Existing", 1, actor_token_epoch=account.token_epoch)
    digest = hash_api_key(original.secret)
    assert digest is not None
    monkeypatch.setattr(api_key_service, "generate_api_key", lambda: original.secret)
    client = TestClient(app)
    headers = _headers(_session_token(account))
    result = client.post(_MY_KEYS, headers=headers, json=_CREATE_KEY_BODY)
    assert result.status_code == 500
    assert result.headers["Cache-Control"] == "no-store"
    assert result.headers.get("Retry-After") is None
    assert "X-Refreshed-Token" not in result.headers
    assert original.secret not in result.text + caplog.text
    assert digest not in result.text + caplog.text
    listed = client.get(_MY_KEYS, headers=headers)
    assert len(listed.json()) == 1
    assert listed.json()[0]["key_id"] == original.metadata.key_id
    assert original.secret not in listed.text and digest not in listed.text


@pytest.mark.parametrize("multiuser", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_api_key_capabilities_respect_auth_mode(
    context: tuple[InvocationServices, UserDTO, UserDTO], multiuser: bool, enabled: bool
) -> None:
    services, _, _ = context
    services.configuration.multiuser = multiuser
    services.configuration.api_keys_enabled = enabled
    services.configuration.api_keys_max_lifetime_days = 37

    response = TestClient(app).get("/api/v1/auth/status")

    assert response.status_code == 200
    body = response.json()
    assert body["multiuser_enabled"] is multiuser
    assert body["api_keys_enabled"] is (multiuser and enabled)
    assert body["api_keys_max_lifetime_days"] == 37
    assert body["setup_required"] is False


@pytest.mark.parametrize("admin", [False, True])
def test_api_key_management_missing_revocation_is_not_cacheable(
    context: tuple[InvocationServices, UserDTO, UserDTO], admin: bool
) -> None:
    _, administrator, account = context
    actor = administrator if admin else account
    path = f"/api/v1/auth/users/{account.user_id}/api-keys" if admin else _MY_KEYS
    response = TestClient(app).delete(f"{path}/missing-key", headers=_headers(_session_token(actor)))

    assert response.status_code == 404
    assert response.headers["Cache-Control"] == "no-store"


def test_api_key_management_openapi_error_contracts() -> None:
    paths = app.openapi()["paths"]
    operations = (
        ("get", "/users/{user_id}/api-key-permission", {"404"}),
        ("put", "/users/{user_id}/api-key-permission", {"404"}),
        ("get", "/me/api-key-permission", set()),
        ("get", "/me/api-keys", set()),
        ("post", "/me/api-keys", {"400", "409", "429"}),
        ("delete", "/me/api-keys/{key_id}", {"404"}),
        ("delete", "/me/api-keys/{key_id}/history", {"404", "409"}),
        ("get", "/users/{user_id}/api-keys", {"404"}),
        ("delete", "/users/{user_id}/api-keys/{key_id}", {"404"}),
        ("delete", "/users/{user_id}/api-keys/{key_id}/history", {"404", "409"}),
    )
    for method, path, extra_errors in operations:
        responses = paths[f"/api/v1/auth{path}"][method]["responses"]
        for code in {"401", "403", "500", "503"} | extra_errors:
            assert responses[code]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/ApiKeyManagementErrorResponse"
            }
        assert responses["503"]["headers"]["Retry-After"]["schema"]["type"] == "string"
        if method == "post":
            assert responses["429"]["headers"]["Retry-After"]["schema"]["type"] == "string"


@pytest.mark.parametrize("admin_removal", [False, True])
def test_history_removal_hides_only_selected_inactive_key(
    context: tuple[InvocationServices, UserDTO, UserDTO], admin_removal: bool
) -> None:
    services, admin, account = context
    client = TestClient(app)
    own_headers = _headers(_session_token(account))
    admin_headers = _headers(_session_token(admin))
    admin_path = f"/api/v1/auth/users/{account.user_id}/api-keys"
    path, headers = (admin_path, admin_headers) if admin_removal else (_MY_KEYS, own_headers)
    kept = services.api_keys.create(account.user_id, "Keep", 1, actor_token_epoch=account.token_epoch)
    removed = services.api_keys.create(account.user_id, "Remove", 1, actor_token_epoch=account.token_epoch)
    key_id = removed.metadata.key_id
    url = f"{path}/{key_id}/history"
    response = client.delete(url, headers=headers)
    assert response.status_code == 409 and response.headers["Cache-Control"] == "no-store"
    assert services.api_keys.authenticate(removed.secret) is not None
    assert client.delete(f"{path}/{key_id}", headers=headers).status_code == 204
    response = client.delete(url, headers=headers)
    assert response.status_code == 204 and response.content == b""
    assert response.headers["Cache-Control"] == "no-store"
    for listing, auth in ((_MY_KEYS, own_headers), (admin_path, admin_headers)):
        response = client.get(listing, headers=auth)
        assert response.status_code == 200
        assert [item["key_id"] for item in response.json()] == [kept.metadata.key_id]
    assert services.api_keys.authenticate(removed.secret) is None
    assert services.api_keys.authenticate(kept.secret) is not None
    response = client.delete(url, headers=headers)
    assert response.status_code == 404 and response.headers["Cache-Control"] == "no-store"


def test_history_removal_cannot_cross_accounts(
    context: tuple[InvocationServices, UserDTO, UserDTO],
) -> None:
    services, admin, account = context
    other = services.users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    services.api_keys.set_permission(admin.user_id, other.user_id, True, actor_token_epoch=admin.token_epoch)
    key = services.api_keys.create(other.user_id, "Bob", 1, actor_token_epoch=other.token_epoch)
    key_id = key.metadata.key_id
    assert services.api_keys.revoke(other.user_id, other.user_id, key_id, actor_token_epoch=other.token_epoch)
    client = TestClient(app)
    own_headers = _headers(_session_token(account))
    admin_headers = _headers(_session_token(admin))
    other_path = f"/api/v1/auth/users/{other.user_id}/api-keys"
    assert client.delete(f"{_MY_KEYS}/{key_id}/history", headers=own_headers).status_code == 404
    assert client.delete(f"{other_path}/{key_id}/history", headers=own_headers).status_code == 403
    wrong_path = f"/api/v1/auth/users/{account.user_id}/api-keys/{key_id}/history"
    assert client.delete(wrong_path, headers=admin_headers).status_code == 404
    assert [item["key_id"] for item in client.get(other_path, headers=admin_headers).json()] == [key_id]


@pytest.mark.parametrize("admin_removal", [False, True])
@pytest.mark.parametrize("error_type, expected", [(DatabaseUnavailableError, 503), (DatabaseError, 500)])
def test_history_removal_sanitizes_database_failure(
    context: tuple[InvocationServices, UserDTO, UserDTO],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    admin_removal: bool,
    error_type: type[DatabaseError],
    expected: int,
) -> None:
    services, admin, account = context
    marker = "sensitive-history-removal-diagnostic"

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error_type(marker)

    monkeypatch.setattr(services.api_keys, "remove_history", fail)
    path = f"/api/v1/auth/users/{account.user_id}/api-keys" if admin_removal else _MY_KEYS
    actor = admin if admin_removal else account
    response = TestClient(app).delete(f"{path}/key/history", headers=_headers(_session_token(actor)))
    assert response.status_code == expected
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers.get("Retry-After") == ("1" if expected == 503 else None)
    assert marker not in response.text and marker not in caplog.text
    assert "X-Refreshed-Token" not in response.headers
