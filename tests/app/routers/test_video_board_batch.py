"""The video board batch routes over real storage and the real access rules."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from invokeai.app.api.auth_dependencies import get_current_user_or_default
from invokeai.app.api.routers._limits import MAX_VIDEO_BATCH_SIZE
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.schema.boards import board_members
from invokeai.app.services.shared.database.schema.users import users
from tests.app.routers.conftest import MockApiDependencies

ADD = "/api/v1/videos/board/batch"
REMOVE = "/api/v1/videos/board/batch/delete"
# Bob owns the board; editor, contributor and viewer hold that role on it. The videos are named after their owner.
USERS = ("alice", "bob", "editor", "contributor", "viewer", "stranger")
VIDEOS = ("alice.mp4", "contributor.mp4", "editor.mp4")


class Boards:
    def __init__(self, invoker: Invoker) -> None:
        self.services = invoker.services
        with self.services.database.begin(write=True) as conn:
            conn.execute(
                insert(users),
                [{"user_id": name, "email": f"{name}@test.com", "password_hash": "-"} for name in USERS],
            )
        self.shared = self.services.board_records.save("Shared", "bob").board_id
        with self.services.database.begin(write=True) as conn:
            for role in ("editor", "contributor", "viewer"):
                conn.execute(insert(board_members).values(board_id=self.shared, user_id=role, role=role))
        for name in VIDEOS:
            self.services.video_records.save(
                video_name=name,
                video_origin=ResourceOrigin.INTERNAL,
                video_category=ImageCategory.GENERAL,
                width=8,
                height=8,
                duration=1.0,
                fps=8.0,
                has_workflow=False,
                is_intermediate=False,
                user_id=name.removesuffix(".mp4"),
            )

    def put(self, *names: str) -> None:
        for name in names:
            self.services.database.queries.board_videos.add(self.shared, name)

    def stored(self) -> dict[str, str | None]:
        return {name: self.services.database.queries.board_videos.board_of(name) for name in VIDEOS}


@pytest.fixture
def boards(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> Boards:
    deps = MockApiDependencies(mock_invoker)
    for module in ("auth_dependencies", "routers._access", "routers.videos"):
        monkeypatch.setattr(f"invokeai.app.api.{module}.ApiDependencies", deps)
    return Boards(mock_invoker)


@pytest.fixture
def post(client: TestClient) -> Iterator[Any]:
    def as_user(user_id: str, path: str, body: dict[str, Any]) -> Any:
        async def current_user() -> TokenData:
            return TokenData(user_id=user_id, email=f"{user_id}@test.com", is_admin=False)

        app.dependency_overrides[get_current_user_or_default] = current_user
        return client.post(path, json=body)

    yield as_user
    app.dependency_overrides.pop(get_current_user_or_default, None)


def test_a_batch_add_moves_the_callers_videos_and_skips_the_rest(boards: Boards, post: Any) -> None:
    response = post(
        "contributor", ADD, {"board_id": boards.shared, "video_names": ["alice.mp4", "gone.mp4", "contributor.mp4"]}
    )

    assert response.status_code == 200
    assert response.json() == {
        "added_videos": ["contributor.mp4"],
        "failed_videos": [],
        "affected_boards": [boards.shared, "none"],
    }
    assert boards.stored() == {"alice.mp4": None, "contributor.mp4": boards.shared, "editor.mp4": None}


@pytest.mark.parametrize(
    ("caller", "board", "status", "code"),
    [
        ("stranger", "shared", 403, "board_unreadable"),
        ("viewer", "shared", 403, "board_action_denied"),
        ("bob", "missing", 404, None),
    ],
)
def test_a_batch_add_to_a_refused_destination_is_refused_whole(
    boards: Boards, post: Any, caller: str, board: str, status: int, code: str | None
) -> None:
    board_id = boards.shared if board == "shared" else board

    # No name in the request exists: the answer is about the destination alone.
    response = post(caller, ADD, {"board_id": board_id, "video_names": ["gone.mp4"]})

    assert response.status_code == status
    detail = response.json()["detail"]
    assert (detail["code"] if code else detail) == (code or "Board not found")


@pytest.mark.parametrize(
    ("caller", "removed"),
    [
        ("alice", ["alice.mp4"]),
        ("bob", ["alice.mp4", "contributor.mp4", "editor.mp4"]),
        ("editor", ["alice.mp4", "contributor.mp4", "editor.mp4"]),
        ("contributor", ["contributor.mp4"]),
        ("stranger", []),
    ],
    ids=["item owner", "board owner", "manager", "contributor", "stranger"],
)
def test_a_batch_remove_takes_off_what_the_caller_may_and_skips_the_rest(
    boards: Boards, post: Any, caller: str, removed: list[str]
) -> None:
    boards.put(*VIDEOS)

    response = post(caller, REMOVE, {"video_names": ["alice.mp4", "gone.mp4", "contributor.mp4", "editor.mp4"]})

    assert response.status_code == 200
    assert response.json() == {
        "removed_videos": removed,
        "failed_videos": [],
        "affected_boards": ["none", boards.shared] if removed else [],
    }
    assert boards.stored() == {name: None if name in removed else boards.shared for name in VIDEOS}


@pytest.mark.parametrize(
    "others",
    [[f"gone-{index}.mp4" for index in range(MAX_VIDEO_BATCH_SIZE)], ["x" * 256]],
    ids=["one name too many", "a name of 256 characters"],
)
@pytest.mark.parametrize("path", [ADD, REMOVE])
def test_a_batch_over_the_limit_changes_nothing(boards: Boards, post: Any, path: str, others: list[str]) -> None:
    # Without the limit this caller's video would move.
    if path == REMOVE:
        boards.put("contributor.mp4")
    before = boards.stored()

    response = post("contributor", path, {"board_id": boards.shared, "video_names": ["contributor.mp4", *others]})

    assert boards.stored() == before
    assert response.status_code == 422
