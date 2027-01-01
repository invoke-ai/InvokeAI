"""Read-only board and gallery discovery for authenticated MCP clients."""

from datetime import date
from typing import Annotated, Any

from fastapi import HTTPException
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BeforeValidator, Field, StrictBool, validate_call
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._limits import MAX_SEARCH_TEXT_LENGTH
from invokeai.app.api.routers.gallery import list_gallery_items
from invokeai.app.services.board_access.board_access_common import BoardAction
from invokeai.app.services.board_records.board_records_common import BoardRecordOrderBy
from invokeai.app.services.gallery.gallery_base import GalleryMediaKind
from invokeai.app.services.image_records.image_records_common import ASSETS_CATEGORIES, IMAGE_CATEGORIES
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.mcp.auth import require_mcp_user


def _calendar_day(value: object) -> date:
    # Pydantic also accepts Unix timestamps and midnight datetimes as dates.
    if type(value) is date:
        return value
    if isinstance(value, str):
        day = date.fromisoformat(value)
        if day.isoformat() == value:
            return day
    raise ValueError("Expected YYYY-MM-DD")


CalendarDay = Annotated[date, BeforeValidator(_calendar_day)]
Offset = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]
Limit = Annotated[int, Field(strict=True, ge=1, le=100)]
_ITEM_FIELDS = {"kind", "name", "width", "height", "starred", "board_id", "created_at", "duration"}


@validate_call
def list_boards(
    ctx: Context[Any, Request], include_archived: StrictBool = False, offset: Offset = 0, limit: Limit = 20
) -> dict[str, Any]:
    """List readable boards by name. Project IDs are visible only to owners and administrators."""
    user = require_mcp_user(ctx)
    # The board service reports the page length as total. Read one extra board to detect the next page.
    page = ApiDependencies.invoker.services.boards.get_many(
        user_id=user.user_id,
        is_admin=user.is_admin,
        order_by=BoardRecordOrderBy.Name,
        direction=SQLiteDirection.Ascending,
        offset=offset,
        limit=limit + 1,
        include_archived=include_archived,
    )
    return {
        "offset": offset,
        "limit": limit,
        "has_more": len(page.items) > limit,
        "items": [
            {
                "board_id": board.board_id,
                "name": board.board_name,
                "project_id": board.project_id,
                "archived": board.archived,
                "image_count": board.image_count,
                "video_count": board.video_count,
                "asset_count": board.asset_count,
                "asset_video_count": board.asset_video_count,
                "can_read": BoardAction.Read in board.allowed_actions,
                "can_add_media": BoardAction.AddMedia in board.allowed_actions,
            }
            for board in page.items[:limit]
        ],
    }


@validate_call
def search_gallery(
    ctx: Context[Any, Request],
    board_id: Annotated[str, Field(min_length=1, max_length=255)] | None = None,
    media_kind: GalleryMediaKind | None = None,
    search_term: Annotated[str, Field(max_length=MAX_SEARCH_TEXT_LENGTH)] | None = None,
    created_from: CalendarDay | None = None,
    created_to: CalendarDay | None = None,
    starred: StrictBool | None = None,
    offset: Offset = 0,
    limit: Limit = 20,
) -> dict[str, Any]:
    """Search final images and videos newest first. Dates are inclusive. Search matches metadata and timestamps.

    Omit board_id for your media (all media for administrators). Use "none" for unboarded media, "all" for
    unboarded media plus all readable active boards, or a specific readable board ID.
    """
    user = require_mcp_user(ctx)
    if created_from and created_to and created_from > created_to:
        raise ToolError("created_from must not be after created_to")
    try:
        page = list_gallery_items(
            current_user=user,
            origin=None,
            categories=IMAGE_CATEGORIES + ASSETS_CATEGORIES,
            is_intermediate=False,
            board_id=board_id,
            offset=offset,
            limit=limit,
            order_dir=SQLiteDirection.Descending,
            starred_first=False,
            starred=starred,
            search_term=search_term,
            media_kind=media_kind,
            created_from=created_from,
            # The gallery uses the next day as an exclusive bound. date.max has no next day.
            created_to=None if created_to == date.max else created_to,
        )
    except HTTPException as error:
        if error.status_code in (403, 404):
            raise ToolError("Board not available") from error
        raise
    return {
        "offset": offset,
        "limit": limit,
        "total": page.total,
        "items": [item.model_dump(mode="json", include=_ITEM_FIELDS) for item in page.items],
    }
