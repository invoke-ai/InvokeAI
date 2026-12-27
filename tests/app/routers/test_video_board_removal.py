"""DELETE /v1/videos/board on real storage."""

from typing import Any

import pytest
from fastapi import HTTPException

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers.videos import remove_video_from_board
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.queries.board_videos import BoardVideoQueries

ADMIN = TokenData(user_id="admin", email="admin@test.com", is_admin=True)
ALICE = TokenData(user_id="alice", email="alice@test.com", is_admin=False)
# Manages board A only: neither the video nor board B is theirs.
BOB = TokenData(user_id="bob", email="bob@test.com", is_admin=False)
VIDEO = "clip.mp4"


@pytest.fixture
def boards(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker) -> tuple[str, str]:
    """Alice's video on Bob's board A; board B is Alice's own."""
    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    services = mock_invoker.services
    services.video_records.save(
        video_name=VIDEO,
        video_origin=ResourceOrigin.INTERNAL,
        video_category=ImageCategory.GENERAL,
        width=10,
        height=10,
        duration=1.0,
        fps=8.0,
        has_workflow=False,
        is_intermediate=False,
        user_id=ALICE.user_id,
    )
    a = services.board_records.save("A", BOB.user_id).board_id
    b = services.board_records.save("B", ALICE.user_id).board_id
    services.board_video_records.add_video_to_board(a, VIDEO)
    return a, b


def test_video_is_taken_off_its_board(mock_invoker: Invoker, boards: tuple[str, str]) -> None:
    a, _ = boards

    result = remove_video_from_board(current_user=BOB, video_name=VIDEO)

    assert mock_invoker.services.board_video_records.get_board_for_video(VIDEO) is None
    assert result.removed_videos == [VIDEO]
    assert sorted(result.affected_boards) == sorted([a, "none"])


def test_video_on_no_board_is_reported_removed(mock_invoker: Invoker, boards: tuple[str, str]) -> None:
    remove_video_from_board(current_user=ALICE, video_name=VIDEO)

    result = remove_video_from_board(current_user=ALICE, video_name=VIDEO)

    assert result.removed_videos == [VIDEO]
    assert result.affected_boards == ["none"]


def test_missing_video_is_not_reported_removed_to_an_admin(boards: tuple[str, str]) -> None:
    result = remove_video_from_board(current_user=ADMIN, video_name="missing.mp4")

    assert result.removed_videos == []
    assert result.affected_boards == []


@pytest.mark.parametrize(
    ("user", "video_name", "status", "detail"),
    [
        (ALICE, "missing.mp4", 404, "Video not found"),
        (
            TokenData(user_id="eve", email="eve@test.com", is_admin=False),
            VIDEO,
            403,
            "Not authorized to access this video",
        ),
    ],
    ids=["missing", "not-theirs"],
)
def test_a_missing_video_is_not_found_and_a_foreign_one_refused(
    boards: tuple[str, str], user: TokenData, video_name: str, status: int, detail: str
) -> None:
    with pytest.raises(HTTPException) as refused:
        remove_video_from_board(current_user=user, video_name=video_name)

    assert (refused.value.status_code, refused.value.detail) == (status, detail)


def test_storage_error_is_a_server_error(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, boards: tuple[str, str]
) -> None:
    def fail(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("database is unreadable")

    monkeypatch.setattr(BoardVideoQueries, "remove", fail)

    with pytest.raises(HTTPException) as failed:
        remove_video_from_board(current_user=BOB, video_name=VIDEO)

    assert failed.value.status_code == 500
