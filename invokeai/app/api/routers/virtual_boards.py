from fastapi import HTTPException, Path, Query
from fastapi.routing import APIRouter

from invokeai.app.api.auth_dependencies import CurrentUserOrDefault
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._limits import MAX_SEARCH_TEXT_LENGTH
from invokeai.app.api.routers.gallery import MediaKindQuery
from invokeai.app.services.gallery.gallery_base import GalleryMediaKind
from invokeai.app.services.gallery.gallery_common import GalleryItemNamesResult
from invokeai.app.services.image_records.image_records_common import ImageCategory, ImageNamesResult
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.app.services.virtual_boards.virtual_boards_common import VirtualSubBoardDTO

virtual_boards_router = APIRouter(prefix="/v1/virtual_boards", tags=["virtual_boards"])


@virtual_boards_router.get(
    "/by_date",
    operation_id="list_virtual_boards_by_date",
    response_model=list[VirtualSubBoardDTO],
)
def list_virtual_boards_by_date(
    current_user: CurrentUserOrDefault,
) -> list[VirtualSubBoardDTO]:
    """Gets a list of virtual sub-boards grouped by date. Covers both images and videos."""
    try:
        return ApiDependencies.invoker.services.gallery.get_dates(
            user_id=current_user.user_id,
            is_admin=current_user.is_admin,
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to get virtual boards by date")


@virtual_boards_router.get(
    "/by_date/{date}/image_names",
    operation_id="list_virtual_board_image_names_by_date",
    response_model=ImageNamesResult,
    deprecated=True,
)
def list_virtual_board_image_names_by_date(
    current_user: CurrentUserOrDefault,
    date: str = Path(description="The ISO date string, e.g. '2026-03-18'"),
    starred_first: bool = Query(default=True, description="Whether to sort starred images first"),
    order_dir: SQLiteDirection = Query(default=SQLiteDirection.Descending, description="The sort direction"),
    categories: list[ImageCategory] | None = Query(default=None, description="The categories of images to include"),
    search_term: str | None = Query(
        default=None, description="Search term to filter images", max_length=MAX_SEARCH_TEXT_LENGTH
    ),
) -> ImageNamesResult:
    """Gets ordered image names for a specific date. Image-only.

    Deprecated: use `GET /v1/gallery/item_names?created_date=<date>`, which covers images and
    videos in one ordered list.
    """
    try:
        return ApiDependencies.invoker.services.image_records.get_image_names_by_date(
            date=date,
            starred_first=starred_first,
            order_dir=order_dir,
            categories=categories,
            search_term=search_term,
            user_id=current_user.user_id,
            is_admin=current_user.is_admin,
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to get image names for date")


@virtual_boards_router.get(
    "/by_date/{date}/item_names",
    operation_id="list_virtual_board_item_names_by_date",
    response_model=GalleryItemNamesResult,
    deprecated=True,
)
def list_virtual_board_item_names_by_date(
    current_user: CurrentUserOrDefault,
    date: str = Path(description="The ISO date string, e.g. '2026-03-18'"),
    starred_first: bool = Query(default=True, description="Whether to sort starred items first"),
    starred: bool | None = Query(
        default=None,
        description="Filter by starred state: true for starred items only, false for unstarred only. Omit to include both.",
    ),
    order_dir: SQLiteDirection = Query(default=SQLiteDirection.Descending, description="The sort direction"),
    categories: list[ImageCategory] | None = Query(default=None, description="The categories of items to include"),
    search_term: str | None = Query(
        default=None, description="Search term to filter items", max_length=MAX_SEARCH_TEXT_LENGTH
    ),
    media_kind: GalleryMediaKind | None = MediaKindQuery,
) -> GalleryItemNamesResult:
    """Gets ordered polymorphic (image + video) item refs for a specific date.

    Deprecated: use `GET /v1/gallery/item_names?created_date=<date>`, which returns the same
    order as a flat name list instead of one model per item.
    """
    try:
        return ApiDependencies.invoker.services.gallery.list_item_names(
            starred_first=starred_first,
            order_dir=order_dir,
            categories=categories,
            is_intermediate=False,
            search_term=search_term,
            user_id=current_user.user_id,
            is_admin=current_user.is_admin,
            created_date=date,
            starred=starred,
            media_kind=media_kind,
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to get gallery item names for date")
