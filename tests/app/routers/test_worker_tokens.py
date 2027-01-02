"""Worker tokens over HTTP: who manages them, and exactly which routes their holder reaches."""

import asyncio
import re
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, routing
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from PIL import Image

from invokeai.app.api import auth_dependencies
from invokeai.app.api.sockets import SocketIO
from invokeai.app.api_app import _identify_video_upload_user, app
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.users.users_common import UserUpdateRequest
from tests.app.routers.conftest import MockApiDependencies, _auth, _create_user, _login

TOKENS = "/api/v1/worker_tokens/"
SELF = ("GET", "/api/v1/worker_tokens/self")
VIDEO_UPLOAD = ("POST", "/api/v1/videos/upload")

# Every route that takes a `remote_invoke` token, besides `SELF`. Adding one here opens it to other machines.
REMOTE_INVOKE_ROUTES = {
    ("POST", "/api/v1/queue/{queue_id}/enqueue_batch"),
    ("GET", "/api/v1/queue/{queue_id}/enqueue_batch/receipt"),
    ("POST", "/api/v1/queue/{queue_id}/enqueue_batch/acknowledge"),
    ("GET", "/api/v1/queue/{queue_id}/i/{item_id}"),
    ("DELETE", "/api/v1/queue/{queue_id}/i/{item_id}"),
    ("PUT", "/api/v1/queue/{queue_id}/i/{item_id}/cancel"),
    ("GET", "/api/v1/queue/{queue_id}/current"),
    ("GET", "/api/v1/queue/{queue_id}/previews"),
    ("POST", "/api/v1/images/upload"),
    ("GET", "/api/v1/images/i/{image_name}"),
    ("DELETE", "/api/v1/images/i/{image_name}"),
    ("GET", "/api/v1/images/i/{image_name}/metadata"),
    ("GET", "/api/v1/images/i/{image_name}/full"),
    ("HEAD", "/api/v1/images/i/{image_name}/full"),
    VIDEO_UPLOAD,
    ("GET", "/api/v1/videos/i/{video_name}"),
    ("DELETE", "/api/v1/videos/i/{video_name}"),
    ("GET", "/api/v1/videos/i/{video_name}/metadata"),
    ("GET", "/api/v1/videos/i/{video_name}/full"),
    ("HEAD", "/api/v1/videos/i/{video_name}/full"),
    ("GET", "/api/v2/models/"),
    ("GET", "/api/v2/models/i/{key}"),
    ("GET", "/api/v2/models/get_by_hash"),
}

AUTH_DEPENDENCIES = {
    auth_dependencies.get_current_user,
    auth_dependencies.get_current_user_or_default,
    auth_dependencies.get_current_media_user_or_default,
    auth_dependencies.get_current_user_or_remote_invoke,
    auth_dependencies.get_current_media_user_or_remote_invoke,
    auth_dependencies.get_current_worker_token,
}


def _authenticated_routes() -> set[tuple[str, str]]:
    """Every (method, path) of the app that asks for a credential at all; the others ignore any."""

    def authenticates(dependant: Any) -> bool:
        return dependant.call in AUTH_DEPENDENCIES or any(authenticates(sub) for sub in dependant.dependencies)

    routes = {
        (method, context.path)
        for context in routing.iter_route_contexts(app.routes)
        if isinstance(context.route, APIRoute) and authenticates(context.route.dependant)
        for method in context.route.methods
    }
    # A collapse means the traversal stopped seeing the app, which would make the tests below pass on nothing.
    assert len(routes) > 150
    assert routes >= REMOTE_INVOKE_ROUTES | {SELF}
    return routes


@pytest.fixture
def remote_workers(mock_invoker: Invoker, admin_token: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_invoker.services.configuration.remote_workers_enabled = True
    mock_invoker.services.session_queue = MagicMock()
    monkeypatch.setattr("invokeai.app.api.routers.session_queue.ApiDependencies", MockApiDependencies(mock_invoker))


def _create_token(client: TestClient, admin_token: str, **body: Any) -> dict[str, Any]:
    response = client.post(TOKENS, json=body, headers=_auth(admin_token))
    assert response.status_code == 201, response.text
    return response.json()


def _remote_token(client: TestClient, admin_token: str, user_id: str) -> str:
    return _create_token(client, admin_token, name="main", purpose="remote_invoke", user_id=user_id)["token"]


def _lean_token(client: TestClient, admin_token: str) -> str:
    return _create_token(client, admin_token, name="lean", purpose="lean_worker")["token"]


def _user_id(mock_invoker: Invoker, email: str) -> str:
    user = mock_invoker.services.users.get_by_email(email)
    assert user is not None
    return user.user_id


def _refusal(client: TestClient, url: str, token: str) -> tuple[int, str]:
    response = client.get(url, headers=_auth(token))
    return response.status_code, response.json()["detail"]["code"]


def _statuses(token: str) -> dict[tuple[str, str], int]:
    client = TestClient(app, raise_server_exceptions=False)
    statuses: dict[tuple[str, str], int] = {}
    for method, path in _authenticated_routes():
        url = re.sub(r"\{[^}]*\}", "1", path)
        statuses[(method, path)] = client.request(method, url, headers=_auth(token)).status_code
    return statuses


def test_a_remote_invoke_token_passes_only_the_listed_routes(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")

    statuses = _statuses(_remote_token(client, admin_token, user_id))

    allowed = REMOTE_INVOKE_ROUTES | {SELF}
    assert {route for route, status in statuses.items() if status != 401} == allowed
    assert {route for route in allowed if statuses[route] == 403} == set()


def test_a_lean_worker_token_passes_only_self(client: TestClient, admin_token: str, remote_workers: None) -> None:
    token = _lean_token(client, admin_token)
    statuses = _statuses(token)
    assert _refusal(client, "/api/v1/images/i/1", token) == (403, "worker_token_wrong_purpose")

    # The routes of Remote Invoke tell it that it is the wrong kind of token; the video-upload gate, which answers
    # before the route, cannot.
    wrong_purpose = REMOTE_INVOKE_ROUTES - {VIDEO_UPLOAD}
    assert {route for route, status in statuses.items() if status != 401} == wrong_purpose | {SELF}
    assert {statuses[route] for route in wrong_purpose} == {403}
    assert statuses[SELF] == 200


def _png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "PNG")
    return buffer.getvalue()


def _upload(client: TestClient, token: str) -> str:
    response = client.post(
        "/api/v1/images/upload?image_category=general&is_intermediate=false",
        files={"file": ("a.png", _png(), "image/png")},
        headers=_auth(token),
    )
    assert response.status_code == 201, response.text
    return response.json()["image_name"]


def test_a_remote_invoke_token_acts_for_its_account_only(
    client: TestClient,
    admin_token: str,
    user1_token: str,
    remote_workers: None,
    mock_invoker: Invoker,
    real_images: DiskImageFileStorage,
) -> None:
    user1_id = _user_id(mock_invoker, "user1@test.com")
    _create_user(mock_invoker, "user2@test.com", "User Two")
    token = _remote_token(client, admin_token, user1_id)
    foreign = _upload(client, _login(client, "user2@test.com"))

    own = _upload(client, token)

    record = mock_invoker.services.image_records.get_user_id(own)
    assert record == user1_id
    assert client.get(f"/api/v1/images/i/{own}", headers=_auth(token)).status_code == 200
    assert client.get(f"/api/v1/images/i/{foreign}", headers=_auth(token)).status_code == 403
    assert client.delete(f"/api/v1/images/i/{foreign}", headers=_auth(token)).status_code == 403


def test_a_worker_token_follows_its_account(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    users = mock_invoker.services.users
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")
    token = _remote_token(client, admin_token, user_id)

    def status() -> int:
        checked = client.get(SELF[1], headers=_auth(token)).status_code
        used = client.get("/api/v1/queue/default/previews", headers=_auth(token)).status_code
        assert checked == used
        return used

    assert status() == 200
    users.update(user_id, UserUpdateRequest(password="AnotherPass456"))
    assert status() == 200
    users.update(user_id, UserUpdateRequest(is_active=False))
    assert status() == 401
    assert _refusal(client, SELF[1], token) == (401, "worker_token_account_unavailable")
    users.update(user_id, UserUpdateRequest(is_active=True))
    assert status() == 200
    users.update(user_id, UserUpdateRequest(is_admin=True))
    assert status() == 403
    assert _refusal(client, SELF[1], token) == (403, "worker_token_account_is_admin")
    users.update(user_id, UserUpdateRequest(is_admin=False))
    assert status() == 200
    users.delete(user_id)
    assert status() == 401
    assert _refusal(client, SELF[1], token) == (401, "worker_token_invalid")
    assert client.get(TOKENS, headers=_auth(admin_token)).json() == []


def test_revoking_ends_a_token(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")
    created = _create_token(client, admin_token, name="main", purpose="remote_invoke", user_id=user_id)
    url = f"{TOKENS}i/{created['worker_token']['id']}"

    assert client.delete(url, headers=_auth(admin_token)).status_code == 204

    assert _refusal(client, SELF[1], created["token"]) == (401, "worker_token_invalid")
    assert client.get("/api/v1/queue/default/previews", headers=_auth(created["token"])).status_code == 401
    assert client.delete(url, headers=_auth(admin_token)).status_code == 404


def test_the_switch_disables_management_and_every_token(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")
    created = _create_token(client, admin_token, name="main", purpose="remote_invoke", user_id=user_id)
    token = created["token"]
    mock_invoker.services.configuration.remote_workers_enabled = False

    for method, url, headers in [
        ("GET", TOKENS, _auth(admin_token)),
        ("POST", TOKENS, _auth(admin_token)),
        ("DELETE", f"{TOKENS}i/{created['worker_token']['id']}", _auth(admin_token)),
        ("GET", SELF[1], _auth(token)),
        ("GET", SELF[1], {}),
    ]:
        response = client.request(method, url, headers=headers)
        assert response.status_code == 403, (method, url)
        assert response.json()["detail"]["code"] == "remote_workers_disabled"
    assert _refusal(client, "/api/v1/queue/default/previews", token) == (403, "remote_workers_disabled")
    # The switch is part of honoring a token, not of the router that has the `self` route today.
    other = FastAPI()

    @other.get("/elsewhere")
    def elsewhere(worker_token: auth_dependencies.CurrentWorkerToken) -> None:
        pass

    assert _refusal(TestClient(other), "/elsewhere", token) == (403, "remote_workers_disabled")
    assert client.get("/api/v1/queue/default/status", headers=_auth(token)).status_code == 401
    assert client.post(VIDEO_UPLOAD[1], headers=_auth(token)).status_code == 401


def test_a_worker_token_is_not_a_session(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")
    token = _remote_token(client, admin_token, user_id)

    response = client.post(
        "/api/v1/queue/default/enqueue_batch/acknowledge", json={"idempotency_key": "k"}, headers=_auth(token)
    )
    assert "x-refreshed-token" not in response.headers

    # Nor does it count as the media cookie.
    client.cookies.set(auth_dependencies.MEDIA_TOKEN_COOKIE, token)
    assert client.get("/api/v1/images/i/some.png/full").status_code == 401
    client.cookies.clear()

    socket = SocketIO(FastAPI())
    assert asyncio.run(socket._handle_connect("sid", environ={}, auth={"token": token})) is False


def test_the_upload_gate_counts_a_video_against_the_tokens_account(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")
    headers = [(b"authorization", f"Bearer {_remote_token(client, admin_token, user_id)}".encode())]

    def identify(path: str) -> tuple[bool, str | None]:
        return _identify_video_upload_user({"type": "http", "path": path, "headers": headers})

    assert identify(VIDEO_UPLOAD[1]) == (True, user_id)
    proxied = {"type": "http", "root_path": "/invoke", "path": f"/invoke{VIDEO_UPLOAD[1]}", "headers": headers}
    assert _identify_video_upload_user(proxied) == (True, user_id)
    for other in ("/api/v1/files/upload", "/api/v1/fonts", "/api/v1/projects/"):
        assert identify(other) == (False, None)
    assert identify("/api/v1/recall/video/default/initial-video/upload") == (False, None)
    mock_invoker.services.users.update(user_id, UserUpdateRequest(is_admin=True))
    assert identify(VIDEO_UPLOAD[1]) == (False, None)


def test_creating_returns_the_secret_once_and_stores_only_its_hash(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    response = client.post(TOKENS, json={"name": "  Box  ", "purpose": "lean_worker"}, headers=_auth(admin_token))

    assert response.status_code == 201
    assert response.headers["cache-control"] == "no-store"
    token = response.json()["token"]
    assert token.startswith("invoke_worker_")
    assert response.json()["worker_token"]["name"] == "Box"
    assert response.json()["worker_token"]["user_id"] is None

    listed = client.get(TOKENS, headers=_auth(admin_token))
    assert listed.json() == [response.json()["worker_token"]]
    assert token not in listed.text
    with mock_invoker.services.database.begin(write=False) as conn:
        rows = conn.exec_driver_sql("SELECT * FROM worker_tokens").all()
    assert token.removeprefix("invoke_worker_") not in repr(rows)


def test_creating_checks_purpose_name_and_account(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    inactive = _create_user(mock_invoker, "gone@test.com", "Gone")
    mock_invoker.services.users.update(inactive, UserUpdateRequest(is_active=False))

    def status(**body: Any) -> int:
        return client.post(TOKENS, json={"name": "x", **body}, headers=_auth(admin_token)).status_code

    assert status(purpose="remote_invoke") == 422
    assert status(purpose="lean_worker", user_id=inactive) == 422
    assert status(purpose="other") == 422
    assert status(purpose="lean_worker", name="   ") == 422
    assert status(purpose="lean_worker", name="n" * 101) == 422
    assert status(purpose="remote_invoke", user_id="nobody") == 404
    assert status(purpose="remote_invoke", user_id="") == 422
    assert status(purpose="remote_invoke", user_id="u" * 65) == 422
    surrogate = client.post(
        TOKENS,
        content=b'{"name": "x", "purpose": "remote_invoke", "user_id": "\\ud800"}',
        headers={**_auth(admin_token), "Content-Type": "application/json"},
    )
    assert surrogate.status_code == 422
    assert status(purpose="remote_invoke", user_id="system") == 409
    assert status(purpose="remote_invoke", user_id=inactive) == 409
    assert status(purpose="remote_invoke", user_id=_user_id(mock_invoker, "admin@test.com")) == 409
    assert client.get(TOKENS, headers=_auth(admin_token)).json() == []


def test_only_administrators_manage_tokens(
    client: TestClient, admin_token: str, user1_token: str, remote_workers: None
) -> None:
    for method, url in [("GET", TOKENS), ("POST", TOKENS), ("DELETE", f"{TOKENS}i/x")]:
        assert client.request(method, url, headers=_auth(user1_token)).status_code == 403
        assert client.request(method, url).status_code == 401
    anonymous = client.get(SELF[1])
    assert (anonymous.status_code, anonymous.json()["detail"]["code"]) == (401, "worker_token_invalid")
    assert _refusal(client, SELF[1], user1_token) == (401, "worker_token_invalid")
    assert _refusal(client, SELF[1], "invoke_worker_unknown") == (401, "worker_token_invalid")


def test_single_user_mode_has_lean_worker_tokens_only(
    client: TestClient, admin_token: str, remote_workers: None, mock_invoker: Invoker
) -> None:
    user_id = _create_user(mock_invoker, "remote@test.com", "Remote")
    mock_invoker.services.configuration.multiuser = False

    refused = client.post(TOKENS, json={"name": "x", "purpose": "remote_invoke", "user_id": user_id})
    created = client.post(TOKENS, json={"name": "x", "purpose": "lean_worker"})

    assert refused.status_code == 409
    assert created.status_code == 201
    assert client.get(SELF[1], headers=_auth(created.json()["token"])).status_code == 200
    assert client.get(SELF[1]).status_code == 401
