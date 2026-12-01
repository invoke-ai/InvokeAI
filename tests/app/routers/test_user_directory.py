"""Finding other accounts to share with, by part of a name or by exact email."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers import app_info
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret
from invokeai.app.services.config.config_default import load_config_from_root
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> TestClient:
    set_jwt_secret("test-secret-key-for-unit-tests-only-do-not-use-in-production")
    mock_invoker.services.configuration.multiuser = True
    deps = MockApiDependencies(mock_invoker)
    for module in ("auth_dependencies", "routers.auth"):
        monkeypatch.setattr(f"invokeai.app.api.{module}.ApiDependencies", deps)
    return TestClient(app)


def _user(invoker: Invoker, email: str, display_name: str | None = None, is_admin: bool = False) -> str:
    request = UserCreateRequest(email=email, display_name=display_name, password="pw", is_admin=is_admin)
    return invoker.services.users.create(request, strict_password_checking=False).user_id


def _headers(user_id: str, email: str, is_admin: bool = False) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {create_access_token(TokenData(user_id=user_id, email=email, is_admin=is_admin))}"
    }


def _search(client: TestClient, headers: dict[str, str], q: str, **params: Any) -> dict[str, Any]:
    response = client.get("/api/v1/auth/directory", params={"q": q, **params}, headers=headers)
    assert response.status_code == 200
    return response.json()


@pytest.fixture
def me(mock_invoker: Invoker) -> dict[str, str]:
    return _headers(_user(mock_invoker, "me.searcher@test.com", "Sam Searcher"), "me.searcher@test.com")


def test_search_matches_part_of_a_name_or_email_ignoring_case_and_skips_the_caller_and_inactive(
    client: TestClient, mock_invoker: Invoker, me: dict[str, str]
) -> None:
    zed = _user(mock_invoker, "zed@test.com", "Zed Searcher")
    ann = _user(mock_invoker, "searcher.ann@test.com")
    gone = _user(mock_invoker, "gone.searcher@test.com", "Gone Searcher")
    mock_invoker.services.users.update(gone, UserUpdateRequest(is_active=False))

    result = _search(client, me, "  SEARCHER ")

    assert result["exact_email_only"] is False
    assert result["users"] == [
        {"user_id": ann, "display_name": "searcher.ann@test.com", "email": "searcher.ann@test.com", "is_active": True},
        {"user_id": zed, "display_name": "Zed Searcher", "email": "zed@test.com", "is_active": True},
    ]
    assert [user["user_id"] for user in _search(client, me, "searcher", limit=1)["users"]] == [ann]


def test_search_needs_two_characters_and_takes_wildcards_literally(
    client: TestClient, mock_invoker: Invoker, me: dict[str, str]
) -> None:
    sure = _user(mock_invoker, "sure@test.com", "100% Sure")
    _user(mock_invoker, "thousand@test.com", "1000 Sure")

    assert _search(client, me, " s ")["users"] == []
    assert [user["user_id"] for user in _search(client, me, "0%")["users"]] == [sure]
    assert _search(client, me, "__")["users"] == []


def test_search_never_finds_the_system_account(client: TestClient, me: dict[str, str]) -> None:
    assert _search(client, me, "system")["users"] == []


def test_search_bounds_the_limit(client: TestClient, me: dict[str, str]) -> None:
    for limit in (0, 21):
        response = client.get("/api/v1/auth/directory", params={"q": "ab", "limit": limit}, headers=me)
        assert response.status_code == 422


def test_exact_email_mode_finds_only_an_exact_active_email_of_another_account(
    client: TestClient, mock_invoker: Invoker, me: dict[str, str]
) -> None:
    mock_invoker.services.configuration.user_directory_search = False
    pat = _user(mock_invoker, "pat@test.com", "Pat")
    gone = _user(mock_invoker, "gone@test.com")
    mock_invoker.services.users.update(gone, UserUpdateRequest(is_active=False))

    result = _search(client, me, " PAT@test.com ")

    assert result == {
        "exact_email_only": True,
        "users": [{"user_id": pat, "display_name": "Pat", "email": "pat@test.com", "is_active": True}],
    }
    for q in ("pat@test.co", "pat", "Pat", "%@test.com", "gone@test.com", "me.searcher@test.com"):
        assert _search(client, me, q)["users"] == [], q


def test_single_user_mode_has_no_one_to_find(client: TestClient, mock_invoker: Invoker) -> None:
    _user(mock_invoker, "pat@test.com", "Pat")
    mock_invoker.services.configuration.multiuser = False

    assert _search(client, {}, "pat")["users"] == []


def test_turning_search_off_in_the_runtime_config_takes_effect_at_once(
    client: TestClient, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, me: dict[str, str]
) -> None:
    runtime_config = load_config_from_root(tmp_path)
    runtime_config.multiuser = True
    monkeypatch.setattr(mock_invoker.services, "configuration", runtime_config)
    monkeypatch.setattr(app_info, "get_config", lambda: runtime_config)
    admin = _headers(_user(mock_invoker, "admin@test.com", "Admin Person", is_admin=True), "admin@test.com", True)
    _user(mock_invoker, "pat@test.com", "Pat Person")
    assert len(_search(client, me, "person")["users"]) == 2

    response = client.patch("/api/v1/app/runtime_config", json={"user_directory_search": False}, headers=admin)

    assert response.status_code == 200
    assert _search(client, me, "person") == {"exact_email_only": True, "users": []}
    assert [user["email"] for user in _search(client, me, "pat@test.com")["users"]] == ["pat@test.com"]
    assert (
        client.patch("/api/v1/app/runtime_config", json={"user_directory_search": None}, headers=admin).status_code
        == 422
    )
