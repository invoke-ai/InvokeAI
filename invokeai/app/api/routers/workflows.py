import asyncio
import io
import math
import traceback
from typing import Optional

from fastapi import APIRouter, Body, File, HTTPException, Path, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from invokeai.app.api.auth_dependencies import CurrentUserOrDefault
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._limits import MAX_SEARCH_TEXT_LENGTH
from invokeai.app.services.shared.pagination import MAX_PAGE_SIZE, PaginatedResults, SQLiteDirection
from invokeai.app.services.shared.workflow_call_compatibility import get_workflow_call_compatibility
from invokeai.app.services.workflow_records.workflow_records_common import (
    Workflow,
    WorkflowAccessDeniedError,
    WorkflowCategory,
    WorkflowIdConflictError,
    WorkflowImmutableError,
    WorkflowNotFoundError,
    WorkflowRecordDTO,
    WorkflowRecordListItemWithThumbnailDTO,
    WorkflowRecordOrderBy,
    WorkflowRecordWithThumbnailDTO,
    WorkflowRevisionConflictError,
    WorkflowWithoutID,
)
from invokeai.app.services.workflow_thumbnails.workflow_thumbnails_common import WorkflowThumbnailFileNotFoundException

IMAGE_MAX_AGE = 31536000
workflows_router = APIRouter(prefix="/v1/workflows", tags=["workflows"])


def get_readable_workflow(workflow_id: str, current_user: CurrentUserOrDefault) -> WorkflowRecordDTO:
    """The workflow, if the caller may read it: bundled, their own, shared, or any for an admin."""
    try:
        workflow = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    config = ApiDependencies.invoker.services.configuration
    if config.multiuser:
        is_default = workflow.workflow.meta.category is WorkflowCategory.Default
        is_owner = workflow.user_id == current_user.user_id
        if not (is_default or is_owner or workflow.is_public or current_user.is_admin):
            raise HTTPException(status_code=403, detail="Not authorized to access this workflow")
    return workflow


@workflows_router.get(
    "/i/{workflow_id}",
    operation_id="get_workflow",
    responses={
        200: {"model": WorkflowRecordWithThumbnailDTO},
    },
)
def get_workflow(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to get"),
) -> WorkflowRecordWithThumbnailDTO:
    """Gets a workflow"""
    workflow = get_readable_workflow(workflow_id, current_user)
    thumbnail_url = ApiDependencies.invoker.services.workflow_thumbnails.get_url(
        workflow_id, category=workflow.workflow.meta.category
    )
    compatibility = get_workflow_call_compatibility(
        workflow=workflow.workflow.model_dump(),
        workflow_id=workflow.workflow_id,
        services=ApiDependencies.invoker.services,
        user_id=current_user.user_id,
        maximum_children=ApiDependencies.invoker.services.configuration.max_queue_size,
    )
    return WorkflowRecordWithThumbnailDTO(
        thumbnail_url=thumbnail_url,
        call_saved_workflow_compatibility=compatibility,
        **workflow.model_dump(),
    )


@workflows_router.patch(
    "/i/{workflow_id}",
    operation_id="update_workflow",
    responses={
        200: {"model": WorkflowRecordDTO},
        400: {"description": "The body's workflow id does not match the URL, or the update is malformed"},
        403: {"description": "The workflow is bundled or belongs to another account"},
        404: {"description": "The workflow does not exist"},
        409: {"description": "The workflow's content revision no longer matches `expected_revision`"},
    },
)
def update_workflow(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to update"),
    workflow: Workflow = Body(description="The updated workflow", embed=True),
    expected_revision: Optional[int] = Body(
        default=None,
        embed=True,
        description="The content revision the client last observed; when set, a different stored revision refuses "
        "the write with 409 instead of overwriting newer content.",
    ),
) -> WorkflowRecordDTO:
    """Updates a workflow's content and advances its revision."""
    if workflow.id != workflow_id:
        raise HTTPException(status_code=400, detail="The workflow id in the body does not match the URL")

    try:
        existing = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    if existing.workflow.meta.category is WorkflowCategory.Default:
        raise HTTPException(status_code=403, detail="Bundled workflows cannot be modified")
    config = ApiDependencies.invoker.services.configuration
    if config.multiuser:
        if not current_user.is_admin and existing.user_id != current_user.user_id:
            raise HTTPException(status_code=403, detail="Not authorized to update this workflow")
    user_id = None if current_user.is_admin else current_user.user_id
    try:
        updated = ApiDependencies.invoker.services.workflow_records.update(
            workflow=workflow, user_id=user_id, expected_revision=expected_revision
        )
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")
    except WorkflowImmutableError:
        raise HTTPException(status_code=403, detail="Bundled workflows cannot be modified")
    except WorkflowAccessDeniedError:
        raise HTTPException(status_code=403, detail="Not authorized to update this workflow")
    except WorkflowRevisionConflictError as e:
        raise HTTPException(
            status_code=409,
            detail={
                "message": str(e),
                "reason": "revision-conflict",
                "current_revision": e.current_revision,
                "expected_revision": e.expected_revision,
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ApiDependencies.invoker.services.events.emit_workflow_updated(
        workflow_id=updated.workflow_id,
        user_id=updated.user_id,
        old_is_public=existing.is_public,
        new_is_public=updated.is_public,
    )
    return updated


@workflows_router.delete(
    "/i/{workflow_id}",
    operation_id="delete_workflow",
)
def delete_workflow(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to delete"),
) -> None:
    """Deletes a workflow"""
    try:
        existing = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    if existing.workflow.meta.category is WorkflowCategory.Default:
        raise HTTPException(status_code=403, detail="Bundled workflows cannot be deleted")
    config = ApiDependencies.invoker.services.configuration
    if config.multiuser:
        if not current_user.is_admin and existing.user_id != current_user.user_id:
            raise HTTPException(status_code=403, detail="Not authorized to delete this workflow")
    try:
        ApiDependencies.invoker.services.workflow_thumbnails.delete(workflow_id)
    except WorkflowThumbnailFileNotFoundException:
        # It's OK if the workflow has no thumbnail file. We can still delete the workflow.
        pass
    user_id = None if current_user.is_admin else current_user.user_id
    try:
        ApiDependencies.invoker.services.workflow_records.delete(workflow_id, user_id=user_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")
    except WorkflowImmutableError:
        raise HTTPException(status_code=403, detail="Bundled workflows cannot be deleted")
    except WorkflowAccessDeniedError:
        raise HTTPException(status_code=403, detail="Not authorized to delete this workflow")
    ApiDependencies.invoker.services.events.emit_workflow_deleted(
        workflow_id=existing.workflow_id,
        user_id=existing.user_id,
        is_public=existing.is_public,
    )


@workflows_router.post(
    "/",
    operation_id="create_workflow",
    responses={
        200: {"model": WorkflowRecordDTO},
        400: {"description": "The workflow or the reserved id is malformed"},
        409: {"description": "The reserved id already names a different workflow"},
    },
)
def create_workflow(
    current_user: CurrentUserOrDefault,
    workflow: WorkflowWithoutID = Body(description="The workflow to create", embed=True),
    workflow_id: Optional[str] = Body(
        default=None,
        embed=True,
        max_length=255,
        description="A client-reserved UUID for the new record. Retrying the same creation with the same id returns "
        "the record already created for it; another owner's record or different content under that id is a 409.",
    ),
) -> WorkflowRecordDTO:
    """Creates a workflow"""
    # In single-user mode, workflows are owned by 'system' and shared by default so all legacy/single-user
    # workflows remain visible. In multiuser mode, workflows are private to the creator by default.
    config = ApiDependencies.invoker.services.configuration
    is_public = not config.multiuser
    # A retried creation that finds its record already made emits no second event: the first write emitted one.
    is_retry = False
    if workflow_id is not None:
        try:
            ApiDependencies.invoker.services.workflow_records.get(workflow_id)
            is_retry = True
        except WorkflowNotFoundError:
            pass
    try:
        created = ApiDependencies.invoker.services.workflow_records.create(
            workflow=workflow, user_id=current_user.user_id, is_public=is_public, workflow_id=workflow_id
        )
    except WorkflowIdConflictError:
        raise HTTPException(
            status_code=409, detail={"message": "The workflow id is already in use", "reason": "id-conflict"}
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not is_retry:
        ApiDependencies.invoker.services.events.emit_workflow_created(
            workflow_id=created.workflow_id,
            user_id=created.user_id,
            is_public=created.is_public,
        )
    return created


@workflows_router.get(
    "/",
    operation_id="list_workflows",
    responses={
        200: {"model": PaginatedResults[WorkflowRecordListItemWithThumbnailDTO]},
    },
)
def list_workflows(
    current_user: CurrentUserOrDefault,
    page: int = Query(default=0, ge=0, description="The page to get"),
    per_page: Optional[int] = Query(
        default=None, ge=0, le=MAX_PAGE_SIZE, description="The number of workflows per page; all of them when omitted"
    ),
    order_by: WorkflowRecordOrderBy = Query(
        default=WorkflowRecordOrderBy.Name, description="The attribute to order by"
    ),
    direction: SQLiteDirection = Query(default=SQLiteDirection.Ascending, description="The direction to order by"),
    categories: Optional[list[WorkflowCategory]] = Query(default=None, description="The categories of workflow to get"),
    tags: Optional[list[str]] = Query(default=None, description="The tags of workflow to get"),
    query: Optional[str] = Query(
        default=None,
        description="The text to query by (matches name and description)",
        max_length=MAX_SEARCH_TEXT_LENGTH,
    ),
    has_been_opened: Optional[bool] = Query(default=None, description="Whether to include/exclude recent workflows"),
    is_public: Optional[bool] = Query(default=None, description="Filter by public/shared status"),
    is_callable: Optional[bool] = Query(
        default=None,
        alias="callable",
        description="Filter by whether workflows are callable by call_saved_workflow",
    ),
) -> PaginatedResults[WorkflowRecordListItemWithThumbnailDTO]:
    """Gets a page of workflows"""
    config = ApiDependencies.invoker.services.configuration

    # In multiuser mode, scope user-category workflows to the current user unless fetching shared workflows.
    # Admins skip the user_id filter so they can see and manage all workflows including system-owned ones.
    user_id_filter: Optional[str] = None
    if config.multiuser and not current_user.is_admin:
        has_user_category = not categories or WorkflowCategory.User in categories
        if has_user_category and is_public is not True:
            user_id_filter = current_user.user_id

    workflows_with_thumbnails: list[WorkflowRecordListItemWithThumbnailDTO] = []
    workflows = ApiDependencies.invoker.services.workflow_records.get_many(
        order_by=order_by,
        direction=direction,
        page=page,
        per_page=None if is_callable is not None else per_page,
        query=query,
        categories=categories,
        tags=tags,
        has_been_opened=has_been_opened,
        user_id=user_id_filter,
        is_public=is_public,
    )
    skipped_missing_workflows = 0
    for workflow in workflows.items:
        try:
            full_workflow = ApiDependencies.invoker.services.workflow_records.get(workflow.workflow_id)
        except WorkflowNotFoundError:
            skipped_missing_workflows += 1
            continue
        compatibility = get_workflow_call_compatibility(
            workflow=full_workflow.workflow.model_dump(),
            workflow_id=full_workflow.workflow_id,
            services=ApiDependencies.invoker.services,
            user_id=current_user.user_id,
            maximum_children=ApiDependencies.invoker.services.configuration.max_queue_size,
            resolve_generator_items=False,
        )
        if is_callable is not None and compatibility.is_callable != is_callable:
            continue
        workflows_with_thumbnails.append(
            WorkflowRecordListItemWithThumbnailDTO(
                thumbnail_url=ApiDependencies.invoker.services.workflow_thumbnails.get_url(
                    workflow.workflow_id, category=workflow.category
                ),
                call_saved_workflow_compatibility=compatibility,
                **workflow.model_dump(),
            )
        )

    if is_callable is not None:
        total = len(workflows_with_thumbnails)
        if per_page:
            start = page * per_page
            end = start + per_page
            page_items = workflows_with_thumbnails[start:end]
            pages = math.ceil(total / per_page)
        else:
            page_items = workflows_with_thumbnails
            pages = 1
        return PaginatedResults[WorkflowRecordListItemWithThumbnailDTO](
            items=page_items,
            total=total,
            page=page,
            pages=pages,
            per_page=per_page if per_page else total,
        )

    return PaginatedResults[WorkflowRecordListItemWithThumbnailDTO](
        items=workflows_with_thumbnails,
        total=max(len(workflows_with_thumbnails), workflows.total - skipped_missing_workflows),
        page=workflows.page,
        pages=workflows.pages,
        per_page=workflows.per_page,
    )


@workflows_router.put(
    "/i/{workflow_id}/thumbnail",
    operation_id="set_workflow_thumbnail",
    responses={
        200: {"model": WorkflowRecordDTO},
    },
)
async def set_workflow_thumbnail(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to update"),
    image: UploadFile = File(description="The image file to upload"),
):
    """Sets a workflow's thumbnail image"""
    try:
        existing = await asyncio.to_thread(ApiDependencies.invoker.services.workflow_records.get, workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    config = ApiDependencies.invoker.services.configuration
    if config.multiuser and not current_user.is_admin and existing.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Not authorized to update this workflow")

    if not image.content_type or not image.content_type.startswith("image"):
        raise HTTPException(status_code=415, detail="Not an image")

    contents = await image.read()
    try:
        pil_image = await asyncio.to_thread(Image.open, io.BytesIO(contents))

    except Exception:
        ApiDependencies.invoker.services.logger.error(traceback.format_exc())
        raise HTTPException(status_code=415, detail="Failed to read image")

    try:
        await asyncio.to_thread(ApiDependencies.invoker.services.workflow_thumbnails.save, workflow_id, pil_image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@workflows_router.delete(
    "/i/{workflow_id}/thumbnail",
    operation_id="delete_workflow_thumbnail",
    responses={
        200: {"model": WorkflowRecordDTO},
    },
)
def delete_workflow_thumbnail(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to update"),
):
    """Removes a workflow's thumbnail image"""
    try:
        existing = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    config = ApiDependencies.invoker.services.configuration
    if config.multiuser and not current_user.is_admin and existing.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Not authorized to update this workflow")

    try:
        ApiDependencies.invoker.services.workflow_thumbnails.delete(workflow_id)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


@workflows_router.get(
    "/i/{workflow_id}/thumbnail",
    operation_id="get_workflow_thumbnail",
    responses={
        200: {
            "description": "The workflow thumbnail was fetched successfully",
        },
        400: {"description": "Bad request"},
        404: {"description": "The workflow thumbnail could not be found"},
    },
    status_code=200,
)
def get_workflow_thumbnail(
    workflow_id: str = Path(description="The id of the workflow thumbnail to get"),
) -> FileResponse:
    """Gets a workflow's thumbnail image.

    This endpoint is intentionally unauthenticated because browsers load images
    via <img src> tags which cannot send Bearer tokens. Workflow IDs are UUIDs,
    providing security through unguessability.
    """
    try:
        path = ApiDependencies.invoker.services.workflow_thumbnails.get_path(workflow_id)

        response = FileResponse(
            path,
            media_type="image/png",
            filename=workflow_id + ".png",
            content_disposition_type="inline",
        )
        response.headers["Cache-Control"] = f"max-age={IMAGE_MAX_AGE}"
        return response
    except Exception:
        raise HTTPException(status_code=404)


@workflows_router.patch(
    "/i/{workflow_id}/is_public",
    operation_id="update_workflow_is_public",
    responses={
        200: {"model": WorkflowRecordDTO},
    },
)
def update_workflow_is_public(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to update"),
    is_public: bool = Body(description="Whether the workflow should be shared publicly", embed=True),
) -> WorkflowRecordDTO:
    """Updates whether a workflow is shared publicly"""
    try:
        existing = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    config = ApiDependencies.invoker.services.configuration
    if config.multiuser and not current_user.is_admin and existing.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Not authorized to update this workflow")

    user_id = None if current_user.is_admin else current_user.user_id
    updated = ApiDependencies.invoker.services.workflow_records.update_is_public(
        workflow_id=workflow_id, is_public=is_public, user_id=user_id
    )
    ApiDependencies.invoker.services.events.emit_workflow_updated(
        workflow_id=updated.workflow_id,
        user_id=updated.user_id,
        old_is_public=existing.is_public,
        new_is_public=updated.is_public,
    )
    return updated


@workflows_router.get("/tags", operation_id="get_all_tags")
def get_all_tags(
    current_user: CurrentUserOrDefault,
    categories: Optional[list[WorkflowCategory]] = Query(default=None, description="The categories to include"),
    is_public: Optional[bool] = Query(default=None, description="Filter by public/shared status"),
) -> list[str]:
    """Gets all unique tags from workflows"""
    config = ApiDependencies.invoker.services.configuration
    user_id_filter: Optional[str] = None
    if config.multiuser and not current_user.is_admin:
        has_user_category = not categories or WorkflowCategory.User in categories
        if has_user_category and is_public is not True:
            user_id_filter = current_user.user_id

    return ApiDependencies.invoker.services.workflow_records.get_all_tags(
        categories=categories, user_id=user_id_filter, is_public=is_public
    )


@workflows_router.get("/counts_by_tag", operation_id="get_counts_by_tag")
def get_counts_by_tag(
    current_user: CurrentUserOrDefault,
    tags: list[str] = Query(description="The tags to get counts for"),
    categories: Optional[list[WorkflowCategory]] = Query(default=None, description="The categories to include"),
    has_been_opened: Optional[bool] = Query(default=None, description="Whether to include/exclude recent workflows"),
    is_public: Optional[bool] = Query(default=None, description="Filter by public/shared status"),
) -> dict[str, int]:
    """Counts workflows by tag"""
    config = ApiDependencies.invoker.services.configuration
    user_id_filter: Optional[str] = None
    if config.multiuser and not current_user.is_admin:
        has_user_category = not categories or WorkflowCategory.User in categories
        if has_user_category and is_public is not True:
            user_id_filter = current_user.user_id

    return ApiDependencies.invoker.services.workflow_records.counts_by_tag(
        tags=tags, categories=categories, has_been_opened=has_been_opened, user_id=user_id_filter, is_public=is_public
    )


@workflows_router.get("/counts_by_category", operation_id="counts_by_category")
def counts_by_category(
    current_user: CurrentUserOrDefault,
    categories: list[WorkflowCategory] = Query(description="The categories to include"),
    has_been_opened: Optional[bool] = Query(default=None, description="Whether to include/exclude recent workflows"),
    is_public: Optional[bool] = Query(default=None, description="Filter by public/shared status"),
) -> dict[str, int]:
    """Counts workflows by category"""
    config = ApiDependencies.invoker.services.configuration
    user_id_filter: Optional[str] = None
    if config.multiuser and not current_user.is_admin:
        has_user_category = WorkflowCategory.User in categories
        if has_user_category and is_public is not True:
            user_id_filter = current_user.user_id

    return ApiDependencies.invoker.services.workflow_records.counts_by_category(
        categories=categories, has_been_opened=has_been_opened, user_id=user_id_filter, is_public=is_public
    )


@workflows_router.put(
    "/i/{workflow_id}/opened_at",
    operation_id="update_opened_at",
)
def update_opened_at(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to update"),
) -> None:
    """Updates the opened_at field of a workflow"""
    try:
        existing = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    config = ApiDependencies.invoker.services.configuration
    if config.multiuser and not current_user.is_admin and existing.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Not authorized to update this workflow")

    user_id = None if current_user.is_admin else current_user.user_id
    ApiDependencies.invoker.services.workflow_records.update_opened_at(workflow_id, user_id=user_id)


@workflows_router.put(
    "/i/{workflow_id}/last_run_at",
    operation_id="update_workflow_last_run_at",
    status_code=204,
)
def update_workflow_last_run_at(
    current_user: CurrentUserOrDefault,
    workflow_id: str = Path(description="The workflow to update"),
) -> None:
    """Updates the last_run_at field of a workflow"""
    try:
        existing = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        raise HTTPException(status_code=404, detail="Workflow not found")

    config = ApiDependencies.invoker.services.configuration
    if config.multiuser and not current_user.is_admin and existing.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Not authorized to update this workflow")

    user_id = None if current_user.is_admin else current_user.user_id
    ApiDependencies.invoker.services.workflow_records.update_last_run_at(workflow_id, user_id=user_id)
