import asyncio
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from sqlalchemy import insert

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.boards import board_members
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.mcp.auth import MCP_USER_SCOPE_KEY
from invokeai.mcp.server import create_mcp_server


@pytest.fixture
def mock_sqlite_database(database: Database) -> Database:
    return database


@pytest.fixture
def services(mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch) -> InvocationServices:
    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    mock_invoker.services.urls = LocalUrlService()
    return mock_invoker.services


def _ctx(user: str) -> Any:
    token = TokenData(user_id=user, email=f"{user}@mcp.test", is_admin=user == "admin")
    request = SimpleNamespace(scope={"state": {MCP_USER_SCOPE_KEY: token}})
    return Context(request_context=SimpleNamespace(request=request))


def _call(tool: str, user: str, **args: Any) -> Any:
    return asyncio.run(create_mcp_server().call_tool(tool, args, context=_ctx(user))).structured_content


def test_boards_page_by_name_with_archive_opt_in(services: InvocationServices) -> None:
    for name in ("B", "A", "C"):
        board = services.board_records.save(name, "alice")
    services.board_records.update(board.board_id, BoardChanges(archived=True))
    services.board_records.save("Private", "bob")

    first = _call("list_boards", "alice", limit=1)
    assert [item["name"] for item in first["items"]] == ["A"]
    assert first["has_more"]
    last = _call("list_boards", "alice", limit=1, offset=1)
    assert [item["name"] for item in last["items"]] == ["B"]
    assert not last["has_more"]
    assert _call("list_boards", "alice", offset=2)["items"] == []
    archived = _call("list_boards", "alice", offset=2, include_archived=True)["items"]
    assert len(archived) == 1 and archived[0]["archived"] and archived[0]["name"] == "C"


def _image(services: InvocationServices, name: str, owner: str, board: str | None = None, **kwargs: Any) -> None:
    services.image_records.save(
        name, ResourceOrigin.INTERNAL, ImageCategory.GENERAL, 64, 32, has_workflow=True, user_id=owner, **kwargs
    )
    if board:
        services.board_image_records.add_image_to_board(board, name)


def test_shared_board_permissions_counts_and_project_visibility(services: InvocationServices) -> None:
    with services.database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [{"user_id": user, "email": f"{user}@mcp.test", "password_hash": "test"} for user in ("alice", "bob")],
        )
    project = services.project_records.create("alice", "Inbox", {})
    board = services.board_records.save("Shared", "alice", project.project_id).board_id
    with services.database.begin(write=True) as conn:
        conn.execute(insert(board_members).values(board_id=board, user_id="bob", role="viewer"))
    _image(services, "public.png", "alice", board)
    _image(services, "hidden.png", "alice", board, is_intermediate=True)
    services.video_records.save(
        "clip.mp4",
        ResourceOrigin.EXTERNAL,
        ImageCategory.USER,
        64,
        32,
        duration=1.5,
        fps=8,
        has_workflow=False,
        user_id="alice",
    )
    services.board_video_records.add_video_to_board(board, "clip.mp4")

    assert _call("list_boards", "bob")["items"] == [
        {
            "board_id": board,
            "name": "Shared",
            "project_id": None,
            "archived": False,
            "can_read": True,
            "can_add_media": False,
            "image_count": 1,
            "video_count": 1,
            "asset_count": 0,
            "asset_video_count": 1,
        }
    ]
    for user in ("alice", "admin"):
        inbox, shared = _call("list_boards", user)["items"]
        assert inbox["project_id"] == shared["project_id"] == project.project_id
        assert shared["can_add_media"]
    services.board_records.update(board, BoardChanges(general_access=GeneralAccess.Contributor))
    assert _call("list_boards", "bob")["items"][0]["can_add_media"]
    videos = _call("search_gallery", "bob", board_id=board, media_kind="video")
    assert videos["total"] == 1
    clip = videos["items"][0]
    assert clip["name"] == "clip.mp4" and clip["duration"] == 1.5 and clip["board_id"] == board


def test_gallery_scope_and_revocation(services: InvocationServices) -> None:
    board = services.board_records.save("Shared", "alice").board_id
    services.board_records.update(board, BoardChanges(general_access=GeneralAccess.Viewer))
    _image(services, "shared.png", "alice", board)
    _image(services, "private.png", "alice")
    _image(services, "own.png", "bob")
    _image(services, "draft.png", "alice", board, is_intermediate=True)
    services.image_records.save(
        "canvas.png", ResourceOrigin.INTERNAL, ImageCategory.OTHER, 64, 32, has_workflow=False, user_id="alice"
    )

    def names(user: str, **filters: Any) -> set[str]:
        page = _call("search_gallery", user, **filters)
        assert page["total"] == len(page["items"])
        return {item["name"] for item in page["items"]}

    assert names("bob") == names("bob", board_id="none") == {"own.png"}
    assert names("admin") == {"shared.png", "private.png", "own.png"}
    assert names("admin", board_id="none") == {"private.png", "own.png"}
    assert names("bob", board_id="all") == {"shared.png", "own.png"}
    assert names("bob", board_id=board) == {"shared.png"}
    services.board_records.update(board, BoardChanges(archived=True))
    assert names("bob", board_id="all") == {"own.png"}
    assert names("bob", board_id=board) == {"shared.png"}
    services.board_records.update(board, BoardChanges(archived=False, general_access=GeneralAccess.Restricted))
    assert names("bob", board_id="all") == {"own.png"}
    assert _call("list_boards", "bob")["items"] == []
    for unavailable in (board, "missing"):
        with pytest.raises(ToolError, match="Board not available"):
            _call("search_gallery", "bob", board_id=unavailable)
    assert names("admin", board_id=board) == {"shared.png"}


def test_filters_apply_before_pagination_without_returning_metadata(services: InvocationServices) -> None:
    for day, prompt in enumerate(("cat", "cat", "cat", "dog", "cat", "cat"), start=1):
        _image(
            services,
            f"{day}.png",
            "alice",
            metadata=f'{{"prompt":"{prompt}"}}',
            starred=day != 5,
            created_at=datetime(2026, 5, day, 20),
        )
    filters = {
        "search_term": "CAT",
        "starred": True,
        "created_from": "2026-05-02",
        "created_to": "2026-05-05",
        "limit": 1,
    }
    page = _call("search_gallery", "alice", **filters)
    assert page["total"] == 2
    assert _call("search_gallery", "alice", starred=False, created_to="9999-12-31")["total"] == 1
    (first,) = page["items"]
    assert first == {
        "kind": "image",
        "name": "3.png",
        "width": 64,
        "height": 32,
        "starred": True,
        "created_at": "2026-05-03 20:00:00.000",
    }
    assert _call("search_gallery", "alice", **filters, offset=1)["items"][0]["name"] == "2.png"
    assert _call("search_gallery", "alice", **filters, offset=2) == {"offset": 2, "limit": 1, "total": 2, "items": []}


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("list_boards", {"include_archived": 1}),
        ("list_boards", {"offset": -1}),
        ("list_boards", {"limit": 101}),
        ("search_gallery", {"offset": 2**31}),
        ("search_gallery", {"limit": True}),
        ("search_gallery", {"limit": -1}),
        ("search_gallery", {"media_kind": "audio"}),
        ("search_gallery", {"board_id": ""}),
        ("search_gallery", {"search_term": "a" * 4001}),
        ("search_gallery", {"starred": 1}),
        ("search_gallery", {"created_from": "2026-02-29"}),
        ("search_gallery", {"created_from": 0}),
        ("search_gallery", {"created_to": "2026-01-01T00:00:00"}),
        ("search_gallery", {"created_to": "2026-01-01", "created_from": "2026-01-02"}),
    ],
)
def test_invalid_filters_fail_before_storage(tool: str, args: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(ApiDependencies, "invoker", raising=False)
    with pytest.raises(ToolError, match=next(iter(args))) as exc:
        _call(tool, "alice", **args)
    assert not isinstance(exc.value, UnexpectedToolError)


def test_direct_tools_require_identity_and_reject_unbounded_pages() -> None:
    from invokeai.mcp.gallery import list_boards, search_gallery

    for tool in (list_boards, search_gallery):
        with pytest.raises(PermissionError):
            tool(Context(request_context=SimpleNamespace(request=None)))
        with pytest.raises(ValueError, match="limit"):
            tool(_ctx("alice"), limit=-1)
