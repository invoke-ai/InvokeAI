"""Integration tests for authentication router endpoints."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import set_jwt_secret
from invokeai.app.services.fonts.fonts_common import FontScope
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import UniqueViolation
from invokeai.app.services.shared.database.queries.fonts import UploadedFont
from invokeai.app.services.shared.database.queries.users import UserQueries
from invokeai.app.services.shared.database.schema.session_queue import session_queue as session_queue_table
from invokeai.app.services.style_preset_records.style_preset_records_common import (
    PresetData,
    PresetType,
    StylePresetWithoutId,
)
from invokeai.app.services.style_preset_records.style_preset_records_default import StylePresetRecordsStorage
from invokeai.app.services.users import users_default
from invokeai.app.services.users.users_common import (
    SYSTEM_USER_ID,
    SYSTEM_USER_PROTECTED_DETAIL,
    UserCreateRequest,
    UserUpdateRequest,
)
from invokeai.app.services.wildcard_records.wildcard_records_common import WildcardWithoutId


@pytest.fixture(autouse=True, scope="module")
def setup_jwt_secret():
    """Set up JWT secret for all tests in this module."""
    # Use a test secret key
    set_jwt_secret("test-secret-key-for-unit-tests-only-do-not-use-in-production")


@pytest.fixture(autouse=True, scope="module")
def client(invokeai_root_dir: Path) -> TestClient:
    """Create a test client for the FastAPI app."""
    os.environ["INVOKEAI_ROOT"] = invokeai_root_dir.as_posix()
    return TestClient(app)


@pytest.fixture(autouse=True)
def enable_multiuser_for_auth_tests(mock_invoker: Invoker) -> None:
    """Enable multiuser mode for auth tests.

    Auth tests need multiuser mode enabled since the login/setup endpoints
    return 403 when multiuser is disabled.
    """
    mock_invoker.services.configuration.multiuser = True


class MockApiDependencies(ApiDependencies):
    """Mock API dependencies for testing."""

    invoker: Invoker

    def __init__(self, invoker) -> None:
        self.invoker = invoker


def setup_test_user(mock_invoker: Invoker, email: str = "test@example.com", password: str = "TestPass123") -> str:
    """Helper to create a test user and return user_id."""
    user_service = mock_invoker.services.users
    user_data = UserCreateRequest(
        email=email,
        username="Test User",
        password=password,
        is_admin=False,
    )
    user = user_service.create(user_data)
    return user.user_id


def setup_test_admin(mock_invoker: Invoker, email: str = "admin@example.com", password: str = "AdminPass123") -> str:
    """Helper to create a test admin user and return user_id."""
    user_service = mock_invoker.services.users
    user_data = UserCreateRequest(
        email=email,
        username="Admin User",
        password=password,
        is_admin=True,
    )
    user = user_service.create(user_data)
    return user.user_id


def test_login_success(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test successful login with valid credentials."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    # Create a test user
    setup_test_user(mock_invoker, "test@example.com", "TestPass123")

    # Attempt login
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "test@example.com",
            "password": "TestPass123",
            "remember_me": False,
        },
    )

    assert response.status_code == 200
    json_response = response.json()
    assert "token" in json_response
    assert "user" in json_response
    assert "expires_in" in json_response
    assert json_response["user"]["email"] == "test@example.com"
    assert json_response["user"]["is_admin"] is False
    assert response.cookies.get("invokeai_media_token") == json_response["token"]
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "Path=/api/v1" in response.headers["set-cookie"]


def test_login_with_remember_me(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test login with remember_me flag sets longer expiration."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    setup_test_user(mock_invoker, "test2@example.com", "TestPass123")

    # Login with remember_me=True
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "test2@example.com",
            "password": "TestPass123",
            "remember_me": True,
        },
    )

    assert response.status_code == 200
    json_response = response.json()
    # Remember me should give 7 days = 604800 seconds
    assert json_response["expires_in"] == 604800


def test_login_invalid_password(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test login fails with invalid password."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    setup_test_user(mock_invoker, "test3@example.com", "TestPass123")

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "test3@example.com",
            "password": "WrongPassword",
            "remember_me": False,
        },
    )

    assert response.status_code == 401
    assert "Incorrect username, email or password" in response.json()["detail"]


def test_login_nonexistent_user(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test login fails with nonexistent user."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "nonexistent@example.com",
            "password": "TestPass123",
            "remember_me": False,
        },
    )

    assert response.status_code == 401
    assert "Incorrect username, email or password" in response.json()["detail"]


def test_login_inactive_user(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test login fails with inactive user."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    user_id = setup_test_user(mock_invoker, "inactive@example.com", "TestPass123")

    # Deactivate the user
    user_service = mock_invoker.services.users
    from invokeai.app.services.users.users_common import UserUpdateRequest

    user_service.update(user_id, UserUpdateRequest(is_active=False))

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "inactive@example.com",
            "password": "TestPass123",
            "remember_me": False,
        },
    )

    assert response.status_code == 403
    assert "disabled" in response.json()["detail"]


def test_logout(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test logout endpoint."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    setup_test_user(mock_invoker, "test4@example.com", "TestPass123")

    # Login first to get token
    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "test4@example.com",
            "password": "TestPass123",
            "remember_me": False,
        },
    )
    token = login_response.json()["token"]

    # Logout with token
    response = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200
    assert response.json()["success"] is True


def test_logout_without_token(client: TestClient) -> None:
    """Test logout fails without authentication token."""
    response = client.post("/api/v1/auth/logout")

    assert response.status_code == 401


def test_get_current_user_info(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test getting current user info with valid token."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    setup_test_user(mock_invoker, "test5@example.com", "TestPass123")

    # Login to get token
    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "test5@example.com",
            "password": "TestPass123",
            "remember_me": False,
        },
    )
    token = login_response.json()["token"]

    # Get user info
    response = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200
    json_response = response.json()
    assert json_response["email"] == "test5@example.com"
    assert json_response["username"] == "Test User"
    assert json_response["is_admin"] is False


def test_get_current_user_info_without_token(client: TestClient) -> None:
    """Test getting user info fails without token."""
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_get_current_user_info_invalid_token(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test getting user info fails with invalid token."""
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer invalid_token"})

    assert response.status_code == 401


def test_setup_admin_first_time(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test setting up first admin user."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.post(
        "/api/v1/auth/setup",
        json={
            "email": "admin@example.com",
            "username": "Admin User",
            "password": "AdminPass123",
        },
    )

    assert response.status_code == 200
    json_response = response.json()
    assert json_response["success"] is True
    assert json_response["user"]["email"] == "admin@example.com"
    assert json_response["user"]["is_admin"] is True


def test_delete_user_emits_revocation_when_font_cleanup_fails(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    """A cleanup failure cannot leave the deleted user's live sessions authorized."""
    dependencies = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", dependencies)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", dependencies)

    setup_test_admin(mock_invoker, "delete-admin@example.com", "AdminPass123")
    deleted_user_id = setup_test_user(mock_invoker, "delete-target@example.com", "TestPass123")
    admin_token = client.post(
        "/api/v1/auth/login",
        json={"email": "delete-admin@example.com", "password": "AdminPass123", "remember_me": False},
    ).json()["token"]

    fonts = MagicMock()
    fonts.prepare_user_cleanup.return_value = ()
    fonts.cleanup_user.side_effect = OSError("storage unavailable")
    mock_invoker.services.fonts = fonts
    events = mock_invoker.services.events
    events.emit_user_access_changed = MagicMock()

    response = client.delete(
        f"/api/v1/auth/users/{deleted_user_id}", headers={"Authorization": f"Bearer {admin_token}"}
    )

    assert response.status_code == 204
    assert mock_invoker.services.users.get(deleted_user_id) is None
    events.emit_user_access_changed.assert_called_once_with(user_id=deleted_user_id, is_admin=False, is_active=False)
    fonts.prepare_user_cleanup.assert_called_once_with(deleted_user_id)
    fonts.cleanup_user.assert_called_once_with(deleted_user_id, ())


def test_setup_admin_already_exists(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test setup fails when admin already exists."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    # Create first admin
    setup_test_admin(mock_invoker, "admin1@example.com", "AdminPass123")

    # Try to setup another admin
    response = client.post(
        "/api/v1/auth/setup",
        json={
            "email": "admin2@example.com",
            "username": "Second Admin",
            "password": "AdminPass123",
        },
    )

    assert response.status_code == 400
    assert "already configured" in response.json()["detail"]


def test_setup_admin_weak_password(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test setup fails with weak password when strict password checking is enabled."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
    mock_invoker.services.configuration.strict_password_checking = True

    response = client.post(
        "/api/v1/auth/setup",
        json={
            "email": "admin3@example.com",
            "username": "Admin User",
            "password": "weak",
        },
    )

    assert response.status_code == 400
    assert "Password" in response.json()["detail"]


def test_setup_admin_weak_password_non_strict(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test setup succeeds with weak password when strict password checking is disabled (the default)."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
    mock_invoker.services.configuration.strict_password_checking = False

    response = client.post(
        "/api/v1/auth/setup",
        json={
            "email": "admin3b@example.com",
            "username": "Admin User",
            "password": "weak",
        },
    )

    assert response.status_code == 200
    json_response = response.json()
    assert json_response["success"] is True


def test_admin_user_token_has_admin_flag(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Test that admin user login returns token with admin flag."""
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    setup_test_admin(mock_invoker, "admin4@example.com", "AdminPass123")

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "admin4@example.com",
            "password": "AdminPass123",
            "remember_me": False,
        },
    )

    assert response.status_code == 200
    json_response = response.json()
    assert json_response["user"]["is_admin"] is True


class TestRefreshMediaCookie:
    """POST /api/v1/auth/media-cookie — self-healing for sessions that hold a valid
    JWT but no media cookie (session predates the cookie, or the cookie was cleared).
    Without it, every API call works but <video> requests 401 and the player renders
    black (PR #9163 functional testing)."""

    def _login(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient, email: str) -> str:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        # The media-cookie route authenticates via CurrentUserOrDefault, which reads
        # ApiDependencies from the auth_dependencies module.
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
        setup_test_user(mock_invoker, email, "TestPass123")
        response = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "TestPass123", "remember_me": False},
        )
        assert response.status_code == 200
        return response.json()["token"]

    def test_reissues_cookie_from_bearer_token(
        self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient
    ) -> None:
        token = self._login(monkeypatch, mock_invoker, client, "mediacookie@example.com")

        # Simulate the stale-session state: valid JWT in hand, no cookie in the jar.
        client.cookies.clear()

        response = client.post("/api/v1/auth/media-cookie", headers={"Authorization": f"Bearer {token}"})

        assert response.status_code == 200
        assert response.json()["success"] is True
        assert response.cookies.get("invokeai_media_token") == token
        set_cookie = response.headers["set-cookie"]
        assert "HttpOnly" in set_cookie
        assert "Path=/api/v1" in set_cookie
        # Cookie must not outlive the token: max-age is clamped to the remaining
        # validity (1-day login here, minus the instants since).
        max_age = int(set_cookie.split("Max-Age=")[1].split(";")[0])
        assert 0 < max_age <= 24 * 3600

    def test_requires_bearer_token(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
        client.cookies.clear()
        response = client.post("/api/v1/auth/media-cookie")
        assert response.status_code == 401

    def test_rejects_invalid_token(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
        response = client.post("/api/v1/auth/media-cookie", headers={"Authorization": "Bearer not-a-jwt"})
        assert response.status_code == 401
        assert response.cookies.get("invokeai_media_token") is None

    def test_rejects_deactivated_user(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
        """A still-valid token for a since-deactivated user must not mint a cookie —
        the cookie grants media access, so it needs the same live-user check as
        get_current_user."""
        from invokeai.app.services.users.users_common import UserUpdateRequest

        token = self._login(monkeypatch, mock_invoker, client, "deactivated@example.com")
        user = mock_invoker.services.users.get_by_email("deactivated@example.com")
        mock_invoker.services.users.update(user.user_id, UserUpdateRequest(is_active=False))
        client.cookies.clear()

        response = client.post("/api/v1/auth/media-cookie", headers={"Authorization": f"Bearer {token}"})

        assert response.status_code == 401
        assert response.cookies.get("invokeai_media_token") is None

    def test_single_user_mode_is_a_successful_noop(
        self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient
    ) -> None:
        """In single-user mode media routes don't require auth; the frontend may
        still call this on load, so it must succeed without setting a cookie."""
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
        mock_invoker.services.configuration.multiuser = False
        client.cookies.clear()

        response = client.post("/api/v1/auth/media-cookie")

        assert response.status_code == 200
        assert response.json()["success"] is True
        assert response.cookies.get("invokeai_media_token") is None


class TestMediaCookieBehindSubPathProxy:
    """The media cookie must be scoped to the *public* path when the app is served
    under a reverse-proxy sub-path — browsers match cookie paths against the URL
    they requested, so a cookie scoped to `/api/v1` is never sent to
    `/invoke/api/v1/videos/...`."""

    BASE_PATH = "/invoke"

    def _proxied_client(self, preserve: bool) -> TestClient:
        from invokeai.app.api_app import SubPathASGIMiddleware

        wrapped = SubPathASGIMiddleware(app, self.BASE_PATH)
        root = f"http://testserver{self.BASE_PATH}" if preserve else "http://testserver"
        return TestClient(wrapped, base_url=root)

    def _login(self, client: TestClient, email: str) -> tuple[str, Any]:
        response = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "TestPass123", "remember_me": False},
        )
        assert response.status_code == 200
        return response.json()["token"], response

    @pytest.mark.parametrize("preserve", [True, False], ids=["preserve", "strip"])
    def test_login_scopes_cookie_to_public_prefix(
        self, preserve: bool, monkeypatch: Any, mock_invoker: Invoker
    ) -> None:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        setup_test_user(mock_invoker, f"proxy-login-{preserve}@example.com", "TestPass123")
        client = self._proxied_client(preserve)

        _token, response = self._login(client, f"proxy-login-{preserve}@example.com")

        assert f"Path={self.BASE_PATH}/api/v1" in response.headers["set-cookie"]

    @pytest.mark.parametrize("preserve", [True, False], ids=["preserve", "strip"])
    def test_media_cookie_endpoint_scopes_cookie_to_public_prefix(
        self, preserve: bool, monkeypatch: Any, mock_invoker: Invoker
    ) -> None:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
        setup_test_user(mock_invoker, f"proxy-media-{preserve}@example.com", "TestPass123")
        client = self._proxied_client(preserve)
        token, _ = self._login(client, f"proxy-media-{preserve}@example.com")
        client.cookies.clear()

        response = client.post("/api/v1/auth/media-cookie", headers={"Authorization": f"Bearer {token}"})

        assert response.status_code == 200
        assert f"Path={self.BASE_PATH}/api/v1" in response.headers["set-cookie"]

    @pytest.mark.parametrize("preserve", [True, False], ids=["preserve", "strip"])
    def test_logout_deletes_cookie_at_public_prefix_without_reminting(
        self, preserve: bool, monkeypatch: Any, mock_invoker: Invoker
    ) -> None:
        """Logout must delete the cookie at the prefixed path, and the sliding-window
        middleware must not mint a replacement token/cookie for the proxied logout URL."""
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
        setup_test_user(mock_invoker, f"proxy-logout-{preserve}@example.com", "TestPass123")
        client = self._proxied_client(preserve)
        token, _ = self._login(client, f"proxy-logout-{preserve}@example.com")

        response = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})

        assert response.status_code == 200
        assert "X-Refreshed-Token" not in response.headers
        set_cookies = response.headers.get_list("set-cookie")
        assert len(set_cookies) == 1
        assert 'invokeai_media_token=""' in set_cookies[0]
        assert f"Path={self.BASE_PATH}/api/v1" in set_cookies[0]


def _add_project(invoker: Invoker, user_id: str) -> None:
    invoker.services.project_records.create(user_id, "Project", {})


def _add_wildcard(invoker: Invoker, user_id: str) -> None:
    invoker.services.wildcard_records.create(WildcardWithoutId(name="colors", values=["red"]), user_id)


def _add_template(invoker: Invoker, user_id: str, *, is_public: bool = False) -> None:
    template = StylePresetWithoutId(
        name="Template",
        preset_data=PresetData(positive_prompt="a {prompt}", negative_prompt=""),
        type=PresetType.User,
        is_public=is_public,
    )
    StylePresetRecordsStorage(invoker.services.database).create(template, user_id)


def _add_font(invoker: Invoker, owner_id: str | None) -> None:
    font_id = f"font_{uuid4().hex}"
    invoker.services.database.queries.fonts.insert_upload(
        UploadedFont(
            id=font_id,
            owner_id=owner_id,
            scope=FontScope.PRIVATE if owner_id else FontScope.SHARED,
            filename="Font.ttf",
            storage_path=f"{font_id}.ttf",
            family="Font",
            label="Font Regular",
            style="normal",
            weight=400,
            content_hash="0" * 64,
            byte_size=1,
            axes=(),
            instances=(),
        )
    )


def _add_board(invoker: Invoker, user_id: str) -> None:
    invoker.services.board_records.save("Board", user_id)


class TestSingleUserWorkStatus:
    @pytest.fixture(autouse=True)
    def _dependencies(self, monkeypatch: Any, mock_invoker: Invoker) -> None:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

    @pytest.mark.parametrize(
        "add_work",
        [
            _add_project,
            _add_wildcard,
            _add_template,
            _add_font,
            _add_board,
        ],
        ids=["project", "wildcard", "template", "private_font", "board"],
    )
    def test_reported_during_setup_when_system_owns_private_work(
        self, add_work: Callable[[Invoker, str], None], mock_invoker: Invoker, client: TestClient
    ) -> None:
        add_work(mock_invoker, SYSTEM_USER_ID)

        status = client.get("/api/v1/auth/status").json()

        assert status["setup_required"] is True
        assert status["has_single_user_work"] is True

    def test_not_reported_for_content_every_account_sees_or_another_account_owns(
        self, mock_invoker: Invoker, client: TestClient
    ) -> None:
        # Bundled templates and a shared font upload stay with `system`, for every account.
        StylePresetRecordsStorage(mock_invoker.services.database).start(mock_invoker)
        _add_font(mock_invoker, None)
        _add_project(mock_invoker, setup_test_user(mock_invoker, "status-user@example.com"))

        status = client.get("/api/v1/auth/status").json()

        assert status["setup_required"] is True
        assert status["has_single_user_work"] is False

    def test_not_reported_once_an_administrator_exists(self, mock_invoker: Invoker, client: TestClient) -> None:
        _add_project(mock_invoker, SYSTEM_USER_ID)
        setup_test_admin(mock_invoker, "status-admin@example.com")

        status = client.get("/api/v1/auth/status").json()

        assert status["setup_required"] is False
        assert status["has_single_user_work"] is False


class TestSingleUserWorkTransfer:
    @pytest.fixture(autouse=True)
    def _dependencies(self, monkeypatch: Any, mock_invoker: Invoker) -> None:
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    def _token(self, client: TestClient, email: str, password: str) -> dict[str, str]:
        response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        return {"Authorization": f"Bearer {response.json()['token']}"}

    def test_setup_gives_the_first_administrator_the_earlier_work(
        self, mock_invoker: Invoker, client: TestClient
    ) -> None:
        _add_project(mock_invoker, SYSTEM_USER_ID)

        response = client.post("/api/v1/auth/setup", json={"email": "first@example.com", "password": "AdminPass123"})

        assert response.status_code == 200
        admin_id = response.json()["user"]["user_id"]
        assert len(mock_invoker.services.project_records.list(admin_id)) == 1
        status = client.get("/api/v1/auth/status").json()
        assert status["has_single_user_work"] is False

    def test_an_administrator_sees_and_takes_what_system_owns(self, mock_invoker: Invoker, client: TestClient) -> None:
        setup_test_admin(mock_invoker, "taker@example.com")
        _add_project(mock_invoker, SYSTEM_USER_ID)
        _add_wildcard(mock_invoker, SYSTEM_USER_ID)
        headers = self._token(client, "taker@example.com", "AdminPass123")

        pending = client.get("/api/v1/auth/single-user-work", headers=headers)
        moved = client.post("/api/v1/auth/single-user-work/transfer", headers=headers)
        again = client.post("/api/v1/auth/single-user-work/transfer", headers=headers)

        assert pending.status_code == moved.status_code == again.status_code == 200
        assert (pending.json()["projects"], pending.json()["wildcards"]) == (1, 1)
        assert moved.json() == {"moved": pending.json(), "skipped": dict.fromkeys(moved.json()["skipped"], 0)}
        assert not any(again.json()["moved"].values())
        assert not any(client.get("/api/v1/auth/single-user-work", headers=headers).json().values())

    def test_a_transfer_that_loses_a_race_moves_nothing_and_reports_a_conflict(
        self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient
    ) -> None:
        setup_test_admin(mock_invoker, "racer@example.com")
        _add_project(mock_invoker, SYSTEM_USER_ID)
        headers = self._token(client, "racer@example.com", "AdminPass123")

        def collide(*_: Any, **__: Any) -> None:
            raise UniqueViolation("wildcards")

        monkeypatch.setattr(UserQueries, "transfer_work", collide)
        response = client.post("/api/v1/auth/single-user-work/transfer", headers=headers)

        assert response.status_code == 409
        assert len(mock_invoker.services.project_records.list(SYSTEM_USER_ID)) == 1

    def test_a_transfer_while_a_job_of_systems_runs_moves_nothing(
        self, mock_invoker: Invoker, client: TestClient
    ) -> None:
        setup_test_admin(mock_invoker, "waiter@example.com")
        _add_project(mock_invoker, SYSTEM_USER_ID)
        with mock_invoker.services.database.begin(write=True) as conn:
            conn.execute(
                insert(session_queue_table),
                {
                    "batch_id": "batch",
                    "queue_id": "default",
                    "session_id": "running",
                    "session": "{}",
                    "status": "in_progress",
                    "user_id": SYSTEM_USER_ID,
                },
            )
        headers = self._token(client, "waiter@example.com", "AdminPass123")

        response = client.post("/api/v1/auth/single-user-work/transfer", headers=headers)

        assert response.status_code == 409
        assert "still running" in response.json()["detail"]
        assert len(mock_invoker.services.project_records.list(SYSTEM_USER_ID)) == 1

    def test_other_accounts_neither_see_nor_take_it(self, mock_invoker: Invoker, client: TestClient) -> None:
        setup_test_admin(mock_invoker, "owner-admin@example.com")
        setup_test_user(mock_invoker, "plain@example.com", "TestPass123")
        _add_project(mock_invoker, SYSTEM_USER_ID)
        headers = self._token(client, "plain@example.com", "TestPass123")

        for request in (
            lambda h: client.get("/api/v1/auth/single-user-work", headers=h),
            lambda h: client.post("/api/v1/auth/single-user-work/transfer", headers=h),
        ):
            assert request(headers).status_code == 403
            assert request({}).status_code == 401
        assert len(mock_invoker.services.project_records.list(SYSTEM_USER_ID)) == 1


# --- Username or email ----------------------------------------------------------------------------------------------


@pytest.fixture
def auth_api(monkeypatch: Any, mock_invoker: Invoker) -> Invoker:
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    return mock_invoker


def _sign_in(client: TestClient, **identity: str) -> Any:
    return client.post("/api/v1/auth/login", json={**identity, "password": "TestPass123", "remember_me": False})


def _admin_headers(client: TestClient, invoker: Invoker) -> dict[str, str]:
    setup_test_admin(invoker, "admin@example.com", "AdminPass123")
    response = client.post(
        "/api/v1/auth/login", json={"identifier": "admin@example.com", "password": "AdminPass123", "remember_me": False}
    )
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_login_by_username_ignoring_case_by_email_or_through_the_legacy_email_field(
    auth_api: Invoker, client: TestClient
) -> None:
    auth_api.services.users.create(
        UserCreateRequest(username="Pat Lee", email="pat@example.com", password="TestPass123")
    )
    auth_api.services.users.create(UserCreateRequest(username="Solo", password="TestPass123"))

    for identity in (
        {"identifier": "Pat Lee"},
        {"identifier": "pat lee"},
        {"identifier": "pat@example.com"},
        {"email": "pat@example.com"},
        # A client that predates usernames sends only `email`; it can reach a username through it too.
        {"email": "PAT LEE"},
    ):
        response = _sign_in(client, **identity)
        assert response.status_code == 200, identity
        assert response.json()["user"]["username"] == "Pat Lee"
    solo = _sign_in(client, identifier="solo")
    assert solo.status_code == 200
    assert solo.json()["user"]["email"] is None
    # The token works, for an account with no email.
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {solo.json()['token']}"})
    assert me.status_code == 200 and me.json()["username"] == "Solo"


def test_a_failed_login_says_the_same_whether_or_not_the_account_exists(auth_api: Invoker, client: TestClient) -> None:
    auth_api.services.users.create(UserCreateRequest(username="Pat", email="pat@example.com", password="TestPass123"))

    failures = [
        client.post("/api/v1/auth/login", json={"identifier": identifier, "password": "Wrong123456"})
        for identifier in ("Pat", "pat@example.com", "nobody", "nobody@example.com", "not an email@")
    ]

    assert {response.status_code for response in failures} == {401}
    assert {response.text for response in failures} == {failures[0].text}
    assert failures[0].json()["detail"] == "Incorrect username, email or password"


@pytest.mark.parametrize("body", [{"password": "TestPass123"}, {"identifier": "  ", "password": "TestPass123"}])
def test_a_login_names_a_non_blank_identifier(auth_api: Invoker, client: TestClient, body: dict[str, str]) -> None:
    response = client.post("/api/v1/auth/login", json=body)

    assert response.status_code == 422


def test_the_openapi_schema_requires_the_identifier_of_a_login() -> None:
    schema = app.openapi()["components"]["schemas"]["LoginRequest"]

    assert "identifier" in schema["required"]
    assert "email" not in schema["properties"]


def test_setup_takes_a_username_alone(auth_api: Invoker, client: TestClient) -> None:
    refused = client.post("/api/v1/auth/setup", json={"password": "AdminPass123"})
    response = client.post("/api/v1/auth/setup", json={"username": "Root", "password": "AdminPass123"})

    assert refused.status_code == 400
    assert response.status_code == 200
    assert response.json()["user"]["username"] == "Root"
    assert response.json()["user"]["email"] is None


def test_an_administrator_creates_accounts_with_a_username_an_email_or_both(
    auth_api: Invoker, client: TestClient
) -> None:
    headers = _admin_headers(client, auth_api)

    created = [
        client.post("/api/v1/auth/users", json={**identity, "password": "TestPass123"}, headers=headers)
        for identity in ({"username": "Solo"}, {"email": "mail@example.com"}, {"username": "Both", "email": "b@x.com"})
    ]
    refused = client.post("/api/v1/auth/users", json={"password": "TestPass123"}, headers=headers)
    blank = client.post("/api/v1/auth/users", json={"username": " ", "password": "TestPass123"}, headers=headers)

    assert [response.status_code for response in created] == [201, 201, 201]
    assert created[0].json()["email"] is None
    assert created[1].json()["username"] is None
    assert (refused.status_code, blank.status_code) == (400, 400)
    assert "username or an email" in refused.json()["detail"]


def test_creating_an_account_with_a_taken_username_or_email_is_refused_like_a_taken_email_always_was(
    auth_api: Invoker, client: TestClient
) -> None:
    headers = _admin_headers(client, auth_api)
    client.post(
        "/api/v1/auth/users", json={"username": "Pat", "email": "pat@x.com", "password": "TestPass123"}, headers=headers
    )

    same_name = client.post("/api/v1/auth/users", json={"username": "PAT", "password": "TestPass123"}, headers=headers)
    same_email = client.post(
        "/api/v1/auth/users", json={"email": "pat@x.com", "password": "TestPass123"}, headers=headers
    )

    assert (same_name.status_code, same_email.status_code) == (400, 400)
    assert "already exists" in same_name.json()["detail"] and "already exists" in same_email.json()["detail"]


@pytest.mark.parametrize(
    ("username", "message"),
    [("a@b", "cannot contain @"), ("x" * 65, "at most 64"), ("bad\nname", "control"), ("Admin\u200b", "invisible")],
)
def test_a_username_that_is_not_one_is_refused_with_its_reason(
    auth_api: Invoker, client: TestClient, username: str, message: str
) -> None:
    headers = _admin_headers(client, auth_api)

    created = client.post("/api/v1/auth/users", json={"username": username, "password": "TestPass123"}, headers=headers)
    setup = client.post("/api/v1/auth/setup", json={"username": username, "password": "TestPass123"})
    patched = client.patch("/api/v1/auth/me", json={"username": username}, headers=headers)

    assert (created.status_code, setup.status_code, patched.status_code) == (422, 422, 422)
    for refused in (created, setup, patched):
        reason = refused.json()["detail"][0]["msg"]
        assert message in reason and not reason.startswith("Value error")
    assert [user["email"] for user in client.get("/api/v1/auth/users", headers=headers).json()] == ["admin@example.com"]


def test_a_malformed_email_is_a_422_with_its_reason(auth_api: Invoker, client: TestClient) -> None:
    headers = _admin_headers(client, auth_api)

    created = client.post(
        "/api/v1/auth/users", json={"email": "no-at-sign", "password": "TestPass123"}, headers=headers
    )

    assert created.status_code == 422
    assert not created.json()["detail"][0]["msg"].startswith("Value error")


@pytest.mark.parametrize("lone", ["\ud800", "ab\udfffc"])
def test_no_auth_endpoint_fails_with_a_server_error_on_a_lone_surrogate(
    auth_api: Invoker, client: TestClient, lone: str
) -> None:
    headers = _admin_headers(client, auth_api)
    auth_api.services.users.create(UserCreateRequest(username="Pat", password="TestPass123"))
    pat = {"Authorization": f"Bearer {_sign_in(client, identifier='Pat').json()['token']}"}
    requests = [
        ("post", "/api/v1/auth/login", {"identifier": lone, "password": "TestPass123"}, None),
        ("post", "/api/v1/auth/login", {"identifier": "Pat", "password": lone}, None),
        # A key: a missing field echoes the whole body in the error.
        ("post", "/api/v1/auth/login", {lone: 1, "password": "TestPass123"}, None),
        ("post", "/api/v1/auth/setup", {"username": lone, "password": "TestPass123"}, None),
        ("post", "/api/v1/auth/setup", {"username": "Root", "password": lone}, None),
        ("post", "/api/v1/auth/users", {"username": lone, "password": "TestPass123"}, headers),
        ("post", "/api/v1/auth/users", {"email": lone, "password": "TestPass123"}, headers),
        ("post", "/api/v1/auth/users", {"username": "New", "password": lone}, headers),
        ("patch", "/api/v1/auth/me", {"username": lone}, pat),
        ("patch", "/api/v1/auth/me", {"email": lone}, pat),
        ("patch", "/api/v1/auth/me", {"current_password": lone, "new_password": "NewPass12345"}, pat),
        ("patch", "/api/v1/auth/me", {"current_password": "TestPass123", "new_password": lone}, pat),
    ]

    for method, url, body, request_headers in requests:
        # The body is built by hand: a client library would refuse to encode it.
        response = client.request(
            method,
            url,
            content=json.dumps(body, ensure_ascii=True),
            headers={"Content-Type": "application/json", **(request_headers or {})},
        )
        assert response.status_code == 422, (url, body)


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("post", "/api/v1/auth/setup", {"username": "Root", "password": "TestPass123", "display_name": "Root"}),
        ("post", "/api/v1/auth/users", {"username": "New", "password": "TestPass123", "display_name": "New"}),
        ("patch", "/api/v1/auth/me", {"display_name": "New"}),
        ("patch", "/api/v1/auth/users/ADMIN", {"display_name": "New"}),
    ],
)
def test_a_body_that_still_sends_display_name_is_refused_naming_the_field(
    auth_api: Invoker, client: TestClient, method: str, url: str, body: dict[str, str]
) -> None:
    headers = _admin_headers(client, auth_api)
    admin = auth_api.services.users.get_by_email("admin@example.com")
    assert admin is not None

    response = client.request(method, url.replace("ADMIN", admin.user_id), json=body, headers=headers)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "display_name"


def test_the_system_account_keeps_its_username_and_email_through_the_admin_api(
    auth_api: Invoker, client: TestClient
) -> None:
    headers = _admin_headers(client, auth_api)

    for body in ({"username": "Renamed"}, {"username": None}, {"email": "x@example.com"}, {"email": None}):
        response = client.patch(f"/api/v1/auth/users/{SYSTEM_USER_ID}", json=body, headers=headers)
        assert response.status_code == 400, body
        assert response.json()["detail"] == SYSTEM_USER_PROTECTED_DETAIL
    system = auth_api.services.users.get(SYSTEM_USER_ID)
    assert system is not None and system.username == "System"


def test_an_administrator_changes_and_clears_identifiers_but_not_the_last_one(
    auth_api: Invoker, client: TestClient
) -> None:
    headers = _admin_headers(client, auth_api)
    user = auth_api.services.users.create(
        UserCreateRequest(username="Pat", email="pat@example.com", password="TestPass123")
    )
    other = auth_api.services.users.create(UserCreateRequest(username="Taken", password="TestPass123"))
    url = f"/api/v1/auth/users/{user.user_id}"

    # A field left out stays.
    assert client.patch(url, json={"is_active": True}, headers=headers).json()["username"] == "Pat"
    cleared = client.patch(url, json={"email": None}, headers=headers)
    assert cleared.status_code == 200
    assert (cleared.json()["username"], cleared.json()["email"]) == ("Pat", None)
    assert client.patch(url, json={"username": None}, headers=headers).status_code == 400
    assert client.patch(url, json={"username": "TAKEN"}, headers=headers).status_code == 400
    renamed = client.patch(url, json={"username": "Patricia", "email": "new@example.com"}, headers=headers)
    assert (renamed.json()["username"], renamed.json()["email"]) == ("Patricia", "new@example.com")
    assert client.patch(url, json={"email": None, "username": None}, headers=headers).status_code == 400
    assert (
        client.patch(
            f"/api/v1/auth/users/{other.user_id}", json={"email": "new@example.com"}, headers=headers
        ).status_code
        == 400
    )
    assert _sign_in(client, identifier="patricia").status_code == 200


def test_a_user_changes_their_own_username_and_email_with_the_password_and_keeps_one_of_them(
    auth_api: Invoker, client: TestClient, mock_sqlite_database: Database
) -> None:
    auth_api.services.users.create(UserCreateRequest(username="Pat", password="TestPass123"))
    auth_api.services.users.create(UserCreateRequest(username="Taken", password="TestPass123"))
    token = _sign_in(client, identifier="Pat").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    right = {"current_password": "TestPass123"}
    # A login recorded since this moment would be a password check done as a sign-in.
    long_ago = datetime(2020, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    pat_id = client.get("/api/v1/auth/me", headers=headers).json()["user_id"]
    mock_sqlite_database.queries.users.record_login(pat_id, long_ago)

    def patch(body: dict[str, Any]) -> Any:
        return client.patch("/api/v1/auth/me", json=body, headers=headers)

    # Without the password, or with a wrong one, nothing changes.
    assert patch({"username": "Patricia"}).status_code == 400
    assert "Current password is required" in patch({"username": "Patricia"}).json()["detail"]
    wrong = patch({"username": "Patricia", "current_password": "WrongPass123"})
    assert (wrong.status_code, wrong.json()["detail"]) == (400, "Current password is incorrect")
    assert patch({"username": "taken", **right}).status_code == 400
    assert patch({"username": None, **right}).status_code == 400
    changed = patch({"username": "Patricia", "email": "pat@example.com", **right})
    assert (changed.json()["username"], changed.json()["email"]) == ("Patricia", "pat@example.com")
    # A new email ends the account's sessions; the response carries the caller's replacement token.
    headers["Authorization"] = f"Bearer {changed.headers['x-refreshed-token']}"
    # Sending the stored value again is no change, so it needs no password; so is a different case of nothing at all.
    assert patch({"username": "Patricia", "email": "pat@example.com"}).status_code == 200
    assert patch({}).status_code == 200
    # Clearing the email is a change.
    assert patch({"email": None}).status_code == 400
    cleared = patch({"email": None, **right})
    assert cleared.json()["email"] is None
    headers["Authorization"] = f"Bearer {cleared.headers['x-refreshed-token']}"
    # Checking the password recorded no login.
    me = client.get("/api/v1/auth/me", headers=headers).json()
    assert datetime.fromisoformat(me["last_login_at"]) == long_ago
    # Changing the password still needs it, and signs in again with whichever identifier the account has.
    assert patch({"new_password": "NewPass12345"}).status_code == 400
    assert patch({"new_password": "NewPass12345", **right}).status_code == 200
    assert (
        client.post("/api/v1/auth/login", json={"identifier": "patricia", "password": "NewPass12345"}).status_code
        == 200
    )


def _reset_during_the_password_check(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, user_id: str, password: str
) -> None:
    """An administrator's reset commits while the (slow) check of the old password runs."""
    real = users_default.verify_password

    def check_then_reset(candidate: str, password_hash: str) -> bool:
        matches = real(candidate, password_hash)
        monkeypatch.setattr(users_default, "verify_password", real)
        mock_invoker.services.users.update(user_id, UserUpdateRequest(password=password))
        return matches

    monkeypatch.setattr(users_default, "verify_password", check_then_reset)


def test_a_password_reset_during_a_login_leaves_the_old_password_no_session(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient
) -> None:
    deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", deps)
    user_id = setup_test_user(mock_invoker)
    _reset_during_the_password_check(monkeypatch, mock_invoker, user_id, "ResetPass123")

    response = client.post("/api/v1/auth/login", json={"identifier": "test@example.com", "password": "TestPass123"})

    assert response.status_code == 200, response.text
    token = response.json()["token"]
    client.cookies.clear()
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


@pytest.mark.parametrize(
    "change",
    [{"username": "Renamed"}, {"email": "moved@example.com"}, {"new_password": "StolenPass123"}],
    ids=["username", "email", "password"],
)
def test_a_password_reset_during_a_profile_change_refuses_the_change(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient, change: dict[str, str]
) -> None:
    deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", deps)
    mock_invoker.services.events.emit_user_access_changed = MagicMock()
    user_id = setup_test_user(mock_invoker)
    token = client.post(
        "/api/v1/auth/login", json={"identifier": "test@example.com", "password": "TestPass123"}
    ).json()["token"]
    client.cookies.clear()
    _reset_during_the_password_check(monkeypatch, mock_invoker, user_id, "ResetPass123")

    response = client.patch(
        "/api/v1/auth/me",
        json={**change, "current_password": "TestPass123"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 400, response.text
    assert "X-Refreshed-Token" not in response.headers
    users = mock_invoker.services.users
    after = users.get(user_id)
    assert after is not None and (after.username, after.email) == ("Test User", "test@example.com")
    assert users.verify_password(user_id, "ResetPass123")


def _admin_with_token(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient) -> tuple[str, str]:
    deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", deps)
    mock_invoker.services.events.emit_user_access_changed = MagicMock()
    admin_id = setup_test_admin(mock_invoker)
    token = client.post(
        "/api/v1/auth/login", json={"identifier": "admin@example.com", "password": "AdminPass123"}
    ).json()["token"]
    client.cookies.clear()
    return admin_id, token


def test_a_reset_that_commits_before_an_admins_own_change_leaves_the_old_token_nothing(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient
) -> None:
    """The request passed authentication, then the reset committed: resending the unchanged email must not answer with
    a token of the new epoch."""
    admin_id, token = _admin_with_token(monkeypatch, mock_invoker, client)
    users = mock_invoker.services.users
    real = users.update

    def reset_then_update(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(users, "update", real)
        real(admin_id, UserUpdateRequest(password="ResetPass123"))
        return real(*args, **kwargs)

    monkeypatch.setattr(users, "update", reset_then_update)

    response = client.patch(
        f"/api/v1/auth/users/{admin_id}",
        json={"email": "admin@example.com"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 400, response.text
    assert "X-Refreshed-Token" not in response.headers
    assert "set-cookie" not in response.headers


def test_a_reset_during_an_admins_own_password_change_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient
) -> None:
    admin_id, token = _admin_with_token(monkeypatch, mock_invoker, client)
    _reset_during_the_password_hash(monkeypatch, mock_invoker, admin_id, "ResetPass123")

    response = client.patch(
        f"/api/v1/auth/users/{admin_id}",
        json={"password": "StolenPass123"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 400, response.text
    assert "X-Refreshed-Token" not in response.headers
    assert mock_invoker.services.users.verify_password(admin_id, "ResetPass123")


def test_a_reset_during_the_hashing_of_a_new_password_refuses_the_profile_change(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient
) -> None:
    """Past the check of the current password and past the first look at the account: only the check under the row's
    lock can see this reset."""
    admin_id, token = _admin_with_token(monkeypatch, mock_invoker, client)
    _reset_during_the_password_hash(monkeypatch, mock_invoker, admin_id, "ResetPass123")

    response = client.patch(
        "/api/v1/auth/me",
        json={"current_password": "AdminPass123", "new_password": "StolenPass123"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 400, response.text
    assert "X-Refreshed-Token" not in response.headers
    assert mock_invoker.services.users.verify_password(admin_id, "ResetPass123")


def _reset_during_the_password_hash(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, user_id: str, password: str
) -> None:
    """A reset commits while the (slow) hashing of the request's new password runs."""
    real = users_default.hash_password

    def reset_then_hash(candidate: str) -> str:
        monkeypatch.setattr(users_default, "hash_password", real)
        mock_invoker.services.users.update(user_id, UserUpdateRequest(password=password))
        return real(candidate)

    monkeypatch.setattr(users_default, "hash_password", reset_then_hash)
