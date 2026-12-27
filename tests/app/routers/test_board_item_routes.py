"""How the board item routes answer what `board_items` reports, and that each single route reaches it with the right
kind, board and caller. The rules and the writes are tested in `tests/app/services/board_items`."""

from collections.abc import Iterable
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.auth_dependencies import get_current_user_or_default
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import (
    BoardAccessDeniedError,
    BoardAction,
    GeneralAccess,
    ItemAccessDeniedError,
    ItemAction,
)
from invokeai.app.services.board_items.board_items_default import BoardItemsOutcome
from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardRecordNotFoundException
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.errors import LockTimeoutError
from tests.app.routers.conftest import MockApiDependencies


@pytest.fixture(autouse=True)
def dependencies(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> None:
    # The default single-user identity is an admin.
    deps = MockApiDependencies(mock_invoker)
    for module in ("auth_dependencies", "routers._access", "routers.board_images", "routers.videos"):
        monkeypatch.setattr(f"invokeai.app.api.{module}.ApiDependencies", deps)
    monkeypatch.setattr("invokeai.app.api.routers.image_move_maintenance.ApiDependencies", deps)


@pytest.fixture
def board_id(mock_invoker: Invoker) -> str:
    return mock_invoker.services.board_records.save("Board", "system").board_id


def _report(
    monkeypatch: pytest.MonkeyPatch,
    invoker: Invoker,
    *,
    done: Iterable[str] = (),
    vanished: Iterable[str] = (),
    failed: dict[str, Exception] | None = None,
    refused: dict[str, Exception] | None = None,
    affected_boards: Iterable[str] = (),
) -> None:
    outcome = BoardItemsOutcome(list(done), list(vanished), failed or {}, refused or {}, list(affected_boards))
    board_items = MagicMock()
    board_items.add.return_value = outcome
    board_items.remove.return_value = outcome
    monkeypatch.setattr(invoker.services, "board_items", board_items)


# (method, path, body without the board, response key of the done names)
SINGLE_ROUTES = {
    "add image": ("POST", "/api/v1/board_images/", {"image_name": "item"}, "added_images"),
    "remove image": ("DELETE", "/api/v1/board_images/", {"image_name": "item"}, "removed_images"),
    "add video": ("POST", "/api/v1/videos/board", {"video_name": "item"}, "added_videos"),
    "remove video": ("DELETE", "/api/v1/videos/board", {"video_name": "item"}, "removed_videos"),
}
FAILED_DETAIL = {
    "add image": "Failed to add image to board",
    "remove image": "Failed to remove image from board",
    "add video": "Failed to add video to board",
    "remove video": "Failed to remove video from board",
}
ITEM_REFUSED_DETAIL = {
    "add image": "Not authorized to move this image",
    "remove image": "Not authorized to access this image",
    "add video": "Not authorized to move this video",
    "remove video": "Not authorized to access this video",
}


def _call(client: TestClient, route: str, board_id: str) -> Any:
    method, path, body, _ = SINGLE_ROUTES[route]
    if route.startswith("add"):
        body = {**body, "board_id": board_id}
    return client.request(method, path, json=body)


def _save_item(invoker: Invoker, kind: str, owner: str) -> None:
    record: dict[str, Any] = {"width": 8, "height": 8, "has_workflow": False, "user_id": owner}
    if kind == "image":
        invoker.services.image_records.save(
            image_name="item", image_origin=ResourceOrigin.INTERNAL, image_category=ImageCategory.GENERAL, **record
        )
    else:
        invoker.services.video_records.save(
            video_name="item",
            video_origin=ResourceOrigin.INTERNAL,
            video_category=ImageCategory.GENERAL,
            duration=1.0,
            fps=8.0,
            is_intermediate=False,
            **record,
        )


@pytest.mark.parametrize("route", SINGLE_ROUTES)
@pytest.mark.parametrize("caller", ["owner", "stranger", "admin"])
def test_a_single_route_changes_what_is_stored_for_who_may(
    mock_invoker: Invoker, client: TestClient, route: str, caller: str
) -> None:
    services = mock_invoker.services
    change, kind = route.split()
    board_id = services.board_records.save("Board", "owner").board_id
    # Anyone may add to the board, so a stranger's refusal is about the item.
    services.board_records.update(board_id, BoardChanges(general_access=GeneralAccess.Contributor))
    _save_item(mock_invoker, kind, "owner")
    memberships = services.database.queries.board_images if kind == "image" else services.database.queries.board_videos
    if change == "remove":
        memberships.add(board_id, "item")
    allowed = caller != "stranger"

    async def current_user() -> TokenData:
        return TokenData(user_id=caller, email=f"{caller}@test.com", is_admin=caller == "admin")

    app.dependency_overrides[get_current_user_or_default] = current_user
    try:
        response = _call(client, route, board_id)
    finally:
        app.dependency_overrides.pop(get_current_user_or_default, None)

    if allowed:
        assert response.status_code in (200, 201)
        assert response.json()[SINGLE_ROUTES[route][3]] == ["item"]
        assert response.json()["affected_boards"] == ([board_id, "none"] if change == "add" else ["none", board_id])
    else:
        assert (response.status_code, response.json()["detail"]) == (403, ITEM_REFUSED_DETAIL[route])
    assert memberships.board_of("item") == (board_id if (change == "add") == allowed else None)


# A removal refuses only the item: a board that is gone takes nobody's right to their own item away.
@pytest.mark.parametrize("route", ["add image", "add video"])
@pytest.mark.parametrize(
    ("refusal", "status", "detail"),
    [
        (BoardRecordNotFoundException(), 404, "Board not found"),
        (
            BoardAccessDeniedError("board", BoardAction.Read),
            403,
            {"code": "board_unreadable", "message": "Not authorized to access this board"},
        ),
        (
            BoardAccessDeniedError("board", BoardAction.AddMedia),
            403,
            {"code": "board_action_denied", "message": "Not authorized to change this board"},
        ),
    ],
    ids=["missing board", "unreadable board", "board action"],
)
def test_a_single_add_route_answers_a_refusal_about_the_board(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    board_id: str,
    route: str,
    refusal: Exception,
    status: int,
    detail: object,
) -> None:
    _report(monkeypatch, mock_invoker, refused={"item": refusal})

    response = _call(client, route, board_id)

    assert response.status_code == status
    assert response.json()["detail"] == detail


@pytest.mark.parametrize("route", SINGLE_ROUTES)
@pytest.mark.parametrize(
    ("error", "status"),
    [(RuntimeError("disk I/O error"), 500), (LockTimeoutError("database is locked"), 503)],
    ids=["storage error", "busy database"],
)
def test_a_single_route_answers_a_failed_name(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    board_id: str,
    route: str,
    error: Exception,
    status: int,
) -> None:
    _report(monkeypatch, mock_invoker, failed={"item": error})

    response = _call(client, route, board_id)

    assert response.status_code == status
    if status == 500:
        assert response.json()["detail"] == FAILED_DETAIL[route]


@pytest.mark.parametrize("route", ["add image", "add video"])
def test_adding_a_missing_item_is_a_server_error(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient, board_id: str, route: str
) -> None:
    _report(monkeypatch, mock_invoker, vanished=["item"])

    response = _call(client, route, board_id)

    assert response.status_code == 500
    assert response.json()["detail"] == FAILED_DETAIL[route]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("DELETE", "/api/v1/board_images/", {"image_name": "gone.png"}),
        ("POST", "/api/v1/board_images/batch/delete", {"image_names": ["gone.png"]}),
    ],
    ids=["single", "batch"],
)
def test_removing_a_missing_image_reports_nothing(client: TestClient, method: str, path: str, body: dict) -> None:
    response = client.request(method, path, json=body)

    assert response.status_code == 201
    assert response.json() == {"removed_images": [], "failed_images": [], "affected_boards": []}


@pytest.mark.parametrize(
    ("path", "status", "names_field", "done_field", "failed_field"),
    [
        ("/api/v1/board_images/batch", 201, "image_names", "added_images", "failed_images"),
        ("/api/v1/videos/board/batch", 200, "video_names", "added_videos", "failed_videos"),
    ],
    ids=["images", "videos"],
)
def test_a_batch_add_fails_names_the_destination_refused_and_skips_refused_items(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    board_id: str,
    path: str,
    status: int,
    names_field: str,
    done_field: str,
    failed_field: str,
) -> None:
    _report(
        monkeypatch,
        mock_invoker,
        done=["done"],
        vanished=["gone"],
        failed={"broken": RuntimeError()},
        refused={
            "foreign": ItemAccessDeniedError("foreign", ItemAction.Edit),
            "revoked": BoardAccessDeniedError(board_id, BoardAction.AddMedia),
            "deleted": BoardRecordNotFoundException(),
        },
        affected_boards=[board_id, "none"],
    )

    response = client.post(path, json={"board_id": board_id, names_field: ["any"]})

    assert response.status_code == status
    body = response.json()
    assert body[done_field] == ["done"]
    assert sorted(body[failed_field]) == ["broken", "deleted", "revoked"]
    assert body["affected_boards"] == [board_id, "none"]


@pytest.mark.parametrize(
    ("path", "status", "names_field", "done_field", "failed_field"),
    [
        ("/api/v1/board_images/batch/delete", 201, "image_names", "removed_images", "failed_images"),
        ("/api/v1/videos/board/batch/delete", 200, "video_names", "removed_videos", "failed_videos"),
    ],
    ids=["images", "videos"],
)
def test_a_batch_remove_lists_failed_names_and_skips_refused_ones(
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
    path: str,
    status: int,
    names_field: str,
    done_field: str,
    failed_field: str,
) -> None:
    _report(
        monkeypatch,
        mock_invoker,
        done=["done"],
        vanished=["gone"],
        failed={"broken": RuntimeError()},
        refused={"foreign": ItemAccessDeniedError("foreign", ItemAction.RemoveFromBoard)},
        affected_boards=["none", "board-p"],
    )

    response = client.post(path, json={names_field: ["any"]})

    assert response.status_code == status
    assert response.json() == {
        done_field: ["done"],
        failed_field: ["broken"],
        "affected_boards": ["none", "board-p"],
    }
