"""Security tests for multiuser authentication system.

This module tests various security aspects including:
- SQL injection prevention
- Authorization bypass attempts
- Session security
- Input validation
"""

from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData, create_access_token, verify_token
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.users.users_common import UserCreateRequest


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, invokeai_root_dir) -> TestClient:
    monkeypatch.setenv("INVOKEAI_ROOT", invokeai_root_dir.as_posix())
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
        display_name="Test User",
        password=password,
        is_admin=False,
    )
    user = user_service.create(user_data)
    return user.user_id


class TestSQLInjectionPrevention:
    """Tests to ensure SQL injection attacks are prevented."""

    def test_login_sql_injection_in_email(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient):
        """Test that SQL injection in email field is prevented."""
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

        # Create a legitimate user first
        setup_test_user(mock_invoker, "legitimate@example.com", "TestPass123")

        # Try SQL injection in email field
        sql_injection_attempts = [
            "' OR '1'='1",
            "admin' --",
            "' OR 1=1 --",
            "'; DROP TABLE users; --",
            "' UNION SELECT * FROM users --",
        ]

        for injection_attempt in sql_injection_attempts:
            response = client.post(
                "/api/v1/auth/login",
                json={
                    "email": injection_attempt,
                    "password": "TestPass123",
                    "remember_me": False,
                },
            )

            # Should return 401 (invalid credentials) or 422 (validation error)
            # Both are acceptable - the important thing is no SQL injection occurs
            assert response.status_code in [401, 422], f"SQL injection attempt should be rejected: {injection_attempt}"

    def test_login_sql_injection_in_password(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient):
        """Test that SQL injection in password field is prevented."""
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

        # Create a legitimate user
        setup_test_user(mock_invoker, "test@example.com", "TestPass123")

        # Try SQL injection in password field
        sql_injection_attempts = [
            "' OR '1'='1",
            "anything' OR '1'='1' --",
            "' OR 1=1; DROP TABLE users; --",
        ]

        for injection_attempt in sql_injection_attempts:
            response = client.post(
                "/api/v1/auth/login",
                json={
                    "email": "test@example.com",
                    "password": injection_attempt,
                    "remember_me": False,
                },
            )

            # Should fail authentication
            assert response.status_code == 401, f"SQL injection attempt should be rejected: {injection_attempt}"

    def test_user_service_sql_injection_in_email(self, mock_invoker: Invoker):
        """Test that user service prevents SQL injection in email lookups."""
        user_service = mock_invoker.services.users

        # Create a test user
        setup_test_user(mock_invoker, "test@example.com", "TestPass123")

        # Try SQL injection in get_by_email
        sql_injection_attempts = [
            "test@example.com' OR '1'='1",
            "' OR 1=1 --",
            "test@example.com'; DROP TABLE users; --",
        ]

        for injection_attempt in sql_injection_attempts:
            # Should return None (not found), not raise an error or return wrong user
            user = user_service.get_by_email(injection_attempt)
            assert user is None, f"SQL injection should not return a user: {injection_attempt}"


class TestAuthorizationBypass:
    """Tests to ensure authorization cannot be bypassed."""

    def test_cannot_access_protected_endpoint_with_invalid_token(
        self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient
    ):
        """Test that invalid tokens are rejected."""
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

        invalid_tokens = [
            "invalid_token",
            "Bearer invalid_token",
            "",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.invalid.signature",
        ]

        for token in invalid_tokens:
            response = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})

            assert response.status_code == 401, f"Invalid token should be rejected: {token}"

    def test_cannot_forge_admin_token(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient):
        """Test that admin privileges cannot be forged by modifying tokens."""
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

        # Create a regular user and login
        setup_test_user(mock_invoker, "regular@example.com", "TestPass123")

        login_response = client.post(
            "/api/v1/auth/login",
            json={
                "email": "regular@example.com",
                "password": "TestPass123",
                "remember_me": False,
            },
        )

        token = login_response.json()["token"]

        regular = verify_token(token)
        assert regular is not None and not regular.is_admin
        admin = create_access_token(regular.model_copy(update={"is_admin": True}))
        header, _, signature = token.split(".")
        modified_token = f"{header}.{admin.split('.')[1]}.{signature}"
        response = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {modified_token}"})
        assert response.status_code == 401


def test_expired_token_is_rejected_for_an_active_user(monkeypatch, mock_invoker: Invoker, client: TestClient):
    deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", deps)
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", deps)
    data = TokenData(user_id=setup_test_user(mock_invoker), email="test@example.com", is_admin=False)
    valid = create_access_token(data)
    expired = create_access_token(data, expires_delta=timedelta(minutes=-1))

    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {valid}"}).status_code == 200
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


class TestInputValidation:
    """Tests for input validation and sanitization."""

    def test_email_validation_on_login(self, monkeypatch: Any, mock_invoker: Invoker, client: TestClient):
        """Test that email validation is enforced on login."""
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", MockApiDependencies(mock_invoker))

        # Invalid email formats should be rejected by pydantic validation
        invalid_emails = [
            "not_an_email",
            "@example.com",
            "user@",
            "user @example.com",  # space in email
            "../../../etc/passwd",  # path traversal attempt
        ]

        for invalid_email in invalid_emails:
            response = client.post(
                "/api/v1/auth/login",
                json={
                    "email": invalid_email,
                    "password": "TestPass123",
                    "remember_me": False,
                },
            )

            # Should return 422 (validation error) or 401 (invalid credentials)
            assert response.status_code in [401, 422], f"Invalid email should be rejected: {invalid_email}"

    @pytest.mark.parametrize(
        "display_name",
        [
            "<script>alert('xss')</script>",
            "'; alert('xss'); //",
            "<img src=x onerror=alert('xss')>",
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32",
            "user/../../../secret",
        ],
    )
    def test_user_display_name_round_trips_as_literal_text(self, mock_invoker: Invoker, display_name: str):
        users = mock_invoker.services.users
        created = users.create(
            UserCreateRequest(email="literal@example.com", display_name=display_name, password="TestPass123")
        )
        assert created.display_name == display_name
        stored = users.get(created.user_id)
        assert stored is not None
        assert stored.display_name == display_name
