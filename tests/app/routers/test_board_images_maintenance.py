from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.auth_dependencies import get_current_user_or_default
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_items.board_items_default import BoardItemsOutcome
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.errors import LockTimeoutError


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker) -> None:
        self.invoker = invoker


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


IMAGE_MUTATIONS = [
    ("post", "/api/v1/board_images/", {"image_name": "image.png"}),
    ("delete", "/api/v1/board_images/", {"image_name": "image.png"}),
    ("post", "/api/v1/board_images/batch", {"image_names": ["image.png"]}),
    ("post", "/api/v1/board_images/batch/delete", {"image_names": ["image.png"]}),
]


_MOVE = "Not authorized to move this image"
_ACCESS = "Not authorized to access this image"


def _during_maintenance(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> None:
    mock_deps = MockApiDependencies(mock_invoker)
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = True
    modules = ("routers.board_images", "routers.boards", "routers._access", "routers.image_move_maintenance")
    for module in (*modules, "auth_dependencies"):
        monkeypatch.setattr(f"invokeai.app.api.{module}.ApiDependencies", mock_deps)


def _with_destination(method: str, path: str, json_body: dict, board_id: str) -> dict:
    return {**json_body, "board_id": board_id} if method == "post" and not path.endswith("/delete") else json_body


@pytest.mark.parametrize(("method", "path", "json_body"), IMAGE_MUTATIONS)
def test_board_image_mutations_are_blocked_during_image_move_maintenance(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    method: str,
    path: str,
    json_body: dict,
) -> None:
    _during_maintenance(monkeypatch, mock_invoker)
    source = mock_invoker.services.board_records.save("Source", "system").board_id
    destination = mock_invoker.services.board_records.save("Destination", "system").board_id
    mock_invoker.services.image_records.save(
        image_name="image.png",
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=8,
        height=8,
        has_workflow=False,
        user_id="system",
    )
    mock_invoker.services.board_image_records.add_image_to_board(source, "image.png")

    response = client.request(method, path, json=_with_destination(method, path, json_body, destination))

    assert response.status_code == 409
    assert response.json()["detail"] == "Image storage maintenance is active"
    assert mock_invoker.services.board_image_records.get_board_for_image("image.png") == source


@pytest.mark.parametrize(("method", "path", "json_body"), IMAGE_MUTATIONS)
def test_a_failure_to_decide_comes_before_image_move_maintenance(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    method: str,
    path: str,
    json_body: dict,
) -> None:
    _during_maintenance(monkeypatch, mock_invoker)
    outcome = BoardItemsOutcome([], [], {"image.png": LockTimeoutError("database is locked")}, {}, [])
    board_items = MagicMock()
    board_items.add.return_value = outcome
    board_items.remove.return_value = outcome
    monkeypatch.setattr(mock_invoker.services, "board_items", board_items)

    board_id = mock_invoker.services.board_records.save("Board", "system").board_id

    response = client.request(method, path, json=_with_destination(method, path, json_body, board_id))

    assert response.status_code == 503


def test_board_image_mutation_checks_access_before_image_move_maintenance(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
) -> None:
    _during_maintenance(monkeypatch, mock_invoker)
    board_id = mock_invoker.services.board_records.save("Board", "system").board_id

    async def current_user_override() -> TokenData:
        return TokenData(user_id="request-user", email="request-user@example.com", is_admin=False)

    app.dependency_overrides[get_current_user_or_default] = current_user_override
    try:
        response = client.post("/api/v1/board_images/", json={"board_id": board_id, "image_name": "image.png"})

        # Another account's restricted board: the refusal comes before the maintenance answer.
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "board_unreadable"
    finally:
        app.dependency_overrides.pop(get_current_user_or_default, None)


@pytest.mark.parametrize(
    ("method", "path", "json_body", "refused"),
    [
        ("post", "/api/v1/board_images/", {"image_name": "theirs.png"}, _MOVE),
        ("post", "/api/v1/board_images/batch", {"image_names": ["mine.png", "theirs.png"]}, _MOVE),
        ("delete", "/api/v1/board_images/", {"image_name": "theirs.png"}, _ACCESS),
        ("post", "/api/v1/board_images/batch/delete", {"image_names": ["mine.png", "theirs.png"]}, _ACCESS),
        ("post", "/api/v1/board_images/batch/delete", {"image_names": ["mine.png"]}, None),
    ],
    ids=["add", "add-batch", "remove", "remove-batch", "remove-own"],
)
def test_a_refusal_about_an_image_comes_before_image_move_maintenance(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    method: str,
    path: str,
    json_body: dict,
    refused: str | None,
) -> None:
    _during_maintenance(monkeypatch, mock_invoker)
    # The caller owns one board and one image on it; another account's image is on another account's board.
    mine = mock_invoker.services.board_records.save("Mine", "request-user").board_id
    theirs = mock_invoker.services.board_records.save("Theirs", "other-user").board_id
    for name, owner, board in (("mine.png", "request-user", mine), ("theirs.png", "other-user", theirs)):
        mock_invoker.services.image_records.save(
            image_name=name,
            image_origin=ResourceOrigin.INTERNAL,
            image_category=ImageCategory.GENERAL,
            width=8,
            height=8,
            has_workflow=False,
            user_id=owner,
        )
        mock_invoker.services.board_image_records.add_image_to_board(board, name)

    async def current_user_override() -> TokenData:
        return TokenData(user_id="request-user", email="request-user@example.com", is_admin=False)

    json_body = _with_destination(method, path, json_body, mine)
    app.dependency_overrides[get_current_user_or_default] = current_user_override
    try:
        response = client.request(method, path, json=json_body)
    finally:
        app.dependency_overrides.pop(get_current_user_or_default, None)

    assert response.status_code == (403 if refused else 409)
    assert response.json()["detail"] == (refused or "Image storage maintenance is active")
    assert mock_invoker.services.board_image_records.get_board_for_image("mine.png") == mine


def test_delete_board_with_images_is_blocked_during_image_move_maintenance(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
) -> None:
    _during_maintenance(monkeypatch, mock_invoker)
    mock_invoker.services.images.delete_many = MagicMock()
    board_id = mock_invoker.services.board_records.save("Board", "system").board_id

    response = client.delete(f"/api/v1/boards/{board_id}?include_images=true")

    assert response.status_code == 409
    assert response.json()["detail"] == "Image storage maintenance is active"
    mock_invoker.services.images.delete_many.assert_not_called()
