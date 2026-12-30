from collections.abc import Callable

from fastapi import Body, HTTPException
from fastapi.routing import APIRouter

from invokeai.app.api.auth_dependencies import CurrentUserOrDefault
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._access import (
    assert_board_write_access as _assert_board_write_access,
)
from invokeai.app.api.routers._access import board_item_refusal, board_viewer
from invokeai.app.api.routers._limits import MAX_IMAGE_BATCH_SIZE
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.api.routers.images import ImageName
from invokeai.app.services.board_access.board_access_common import ItemAccessDeniedError
from invokeai.app.services.board_items.board_items_default import BoardItemsOutcome
from invokeai.app.services.images.images_common import AddImagesToBoardResult, RemoveImagesFromBoardResult

board_images_router = APIRouter(prefix="/v1/board_images", tags=["boards"])

_ADD_REFUSED = "Not authorized to move this image"
_REMOVE_REFUSED = "Not authorized to access this image"


def _assert_no_maintenance(check: Callable[[], BoardItemsOutcome], item_refused: str) -> None:
    """Raises 409 during image storage maintenance, but only for a request that would otherwise be carried out:
    a refusal, or a failure to decide, comes first. `check` is the change with `check_only`."""
    try:
        assert_image_move_maintenance_inactive()
    except HTTPException:
        outcome = check()
        for error in outcome.refused.values():
            raise board_item_refusal(error, item_refused)
        for error in outcome.failed.values():
            raise error
        raise


@board_images_router.post(
    "/",
    operation_id="add_image_to_board",
    responses={
        201: {"description": "The image was added to a board successfully"},
    },
    status_code=201,
    response_model=AddImagesToBoardResult,
)
def add_image_to_board(
    current_user: CurrentUserOrDefault,
    board_id: str = Body(description="The id of the board to add to"),
    image_name: str = Body(description="The name of the image to add"),
) -> AddImagesToBoardResult:
    """Creates a board_image"""
    board_items = ApiDependencies.invoker.services.board_items
    viewer = board_viewer(current_user)
    _assert_no_maintenance(
        lambda: board_items.add("image", [image_name], board_id, viewer, check_only=True), _ADD_REFUSED
    )
    outcome = board_items.add("image", [image_name], board_id, viewer)
    for error in outcome.refused.values():
        raise board_item_refusal(error, _ADD_REFUSED)
    if not outcome.done:
        raise HTTPException(status_code=500, detail="Failed to add image to board") from outcome.failed.get(image_name)
    return AddImagesToBoardResult(
        added_images=outcome.done,
        # Single-image route: a failure here is a 500, never a partial success.
        failed_images=[],
        affected_boards=outcome.affected_boards,
    )


@board_images_router.delete(
    "/",
    operation_id="remove_image_from_board",
    responses={
        201: {"description": "The image was removed from the board successfully"},
    },
    status_code=201,
    response_model=RemoveImagesFromBoardResult,
)
def remove_image_from_board(
    current_user: CurrentUserOrDefault,
    image_name: str = Body(description="The name of the image to remove", embed=True),
) -> RemoveImagesFromBoardResult:
    """Removes an image from its board, if it had one"""
    try:
        board_items = ApiDependencies.invoker.services.board_items
        viewer = board_viewer(current_user)
        _assert_no_maintenance(
            lambda: board_items.remove("image", [image_name], viewer, check_only=True), _REMOVE_REFUSED
        )
        outcome = board_items.remove("image", [image_name], viewer)
        for error in outcome.refused.values():
            raise board_item_refusal(error, _REMOVE_REFUSED)
        for error in outcome.failed.values():
            raise error
        # A name that vanished is in neither list; the client's refetches surface the deletion.
        return RemoveImagesFromBoardResult(
            removed_images=outcome.done,
            failed_images=[],
            affected_boards=outcome.affected_boards,
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to remove image from board")


@board_images_router.post(
    "/batch",
    operation_id="add_images_to_board",
    responses={
        201: {"description": "Images were added to board successfully"},
    },
    status_code=201,
    response_model=AddImagesToBoardResult,
)
def add_images_to_board(
    current_user: CurrentUserOrDefault,
    board_id: str = Body(description="The id of the board to add to"),
    image_names: list[ImageName] = Body(
        description="The names of the images to add", embed=True, max_length=MAX_IMAGE_BATCH_SIZE
    ),
) -> AddImagesToBoardResult:
    """Adds a list of images to a board"""
    # A board the caller may not add to refuses the whole request.
    _assert_board_write_access(board_id, current_user)
    board_items = ApiDependencies.invoker.services.board_items
    viewer = board_viewer(current_user)
    _assert_no_maintenance(
        lambda: board_items.add("image", image_names, board_id, viewer, check_only=True), _ADD_REFUSED
    )
    outcome = board_items.add("image", image_names, board_id, viewer)
    # A refused image is that name's own problem: a skip, as in the other batch routes, so that one foreign name
    # does not cost the caller the rest. A destination that refuses mid-batch (access revoked, board deleted) is the
    # request's problem: skipped, it would answer 201 with empty lists, which the client reads as success.
    destination_refused = [
        name for name, error in outcome.refused.items() if not isinstance(error, ItemAccessDeniedError)
    ]
    return AddImagesToBoardResult(
        added_images=outcome.done,
        failed_images=[*destination_refused, *outcome.failed],
        affected_boards=outcome.affected_boards,
    )


@board_images_router.post(
    "/batch/delete",
    operation_id="remove_images_from_board",
    responses={
        201: {"description": "Images were removed from board successfully"},
    },
    status_code=201,
    response_model=RemoveImagesFromBoardResult,
)
def remove_images_from_board(
    current_user: CurrentUserOrDefault,
    image_names: list[ImageName] = Body(
        description="The names of the images to remove", embed=True, max_length=MAX_IMAGE_BATCH_SIZE
    ),
) -> RemoveImagesFromBoardResult:
    """Removes a list of images from their board, if they had one"""
    board_items = ApiDependencies.invoker.services.board_items
    viewer = board_viewer(current_user)
    _assert_no_maintenance(lambda: board_items.remove("image", image_names, viewer, check_only=True), _REMOVE_REFUSED)
    outcome = board_items.remove("image", image_names, viewer)
    # Refused names are skipped, for the same reason as in add_images_to_board.
    return RemoveImagesFromBoardResult(
        removed_images=outcome.done,
        failed_images=list(outcome.failed),
        affected_boards=outcome.affected_boards,
    )
