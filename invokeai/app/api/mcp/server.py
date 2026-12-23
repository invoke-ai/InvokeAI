"""The MCP endpoint: registers the functions in `tools` with an MCP server and serves it over streamable HTTP."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any, Literal, Optional

import anyio
from fastapi import HTTPException
from mcp.server.fastmcp import Context, FastMCP, Image
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import ToolAnnotations
from pydantic import ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from invokeai.app.api.auth_dependencies import get_current_user_or_default, security
from invokeai.app.api.mcp import tools
from invokeai.app.api.routers._limits import MAX_IMAGE_BATCH_SIZE, MAX_SEARCH_TEXT_LENGTH
from invokeai.app.api.routers.recall_parameters import (
    ControlNetRecallParameter,
    IPAdapterRecallParameter,
    LoRARecallParameter,
    RecallParameter,
    ReferenceImageRecallParameter,
)
from invokeai.app.api.routers.video_recall import VideoRecallParameter
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_records.board_records_common import BOARD_NAME_MAX_LENGTH
from invokeai.app.services.gallery.gallery_base import GalleryMediaKind
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

# Where the endpoint leaves the authenticated user for the tools; the SDK hands tools the request that carried them.
USER_SCOPE_KEY = "invokeai.mcp_user"


# The image recall models nested in the REST request accept unknown keys; an assistant's misnamed key must fail here
# rather than be dropped. (The video models already forbid them.)
class LoRAParameter(LoRARecallParameter):
    model_config = ConfigDict(extra="forbid")


class ControlLayerParameter(ControlNetRecallParameter):
    model_config = ConfigDict(extra="forbid")


class IPAdapterParameter(IPAdapterRecallParameter):
    model_config = ConfigDict(extra="forbid")


class ReferenceImageParameter(ReferenceImageRecallParameter):
    model_config = ConfigDict(extra="forbid")


def _described(field: str) -> Any:
    return Field(None, description=RecallParameter.model_fields[field].description)


class ImageParameters(RecallParameter):
    __doc__ = RecallParameter.__doc__

    loras: Optional[list[LoRAParameter]] = _described("loras")
    control_layers: Optional[list[ControlLayerParameter]] = _described("control_layers")
    ip_adapters: Optional[list[IPAdapterParameter]] = _described("ip_adapters")
    reference_images: Optional[list[ReferenceImageParameter]] = _described("reference_images")


INSTRUCTIONS = """\
InvokeAI generates images and videos with locally installed models.
- Read the invokeai://models resource or call list_models to see what is installed; a model's default_settings hold \
the steps, CFG and size its installer recommends.
- generate_image / generate_video apply parameters to the user's most recently focused InvokeAI editor tab and \
queue a generation from it, always to the gallery (never the canvas), so the result is a gallery image or video. They \
need an open editor tab; run_workflow queues a saved workflow without one. Find a workflow with list_workflows, \
then read its fields with get_workflow: each field's override is the key run_workflow's field_overrides takes.
- Settings you leave out keep the panel's current values, such as an earlier negative prompt or LoRA. effective shows \
them, adjusted does not. Send "" to clear a prompt, or strict to reset the rest of the image settings. \
For video, strict clears the LoRAs, frames, references and source clips you leave out: pass it to generate_video unless \
the user wants those already in their Video panel, which would otherwise shape the result.
- They generate with whatever the tab could apply and return requested (what you asked for), effective (the \
settings the first queued item runs with, read from its graph: the expanded prompt, the real seed; seeds lists each \
item's seed when a batch differs only by seed; computed_at_run_time names settings a node computes as it runs) \
and adjusted (what was dropped or changed, such as a snapped size or frame count, or a LoRA that does not fit). \
Compare them and tell the user what differs. They refuse, generating nothing, only when the main model or a \
requested image or video cannot be used. denoise_strength and control_layers are canvas-only and \
always refused.
- Settings go inside parameters, never at the top level: generate_image({"parameters": {"model": "<name or key>", \
"positive_prompt": "a red fox", "steps": 25, "seed": 1234}}). Every tool refuses arguments it does not take.
- Every queueing tool returns queue item ids: pass one to wait_for_result, then show results with get_image. A \
generate_* call that returns status "unconfirmed" may still be queued: call wait_for_result with its invoke_id before \
generating again.
- Boards (the gallery's folders): list_boards, search_gallery (images and videos by metadata text such as the \
prompt, board, starred, kind or date), search_gallery_by_content (by what they show, ranked by similarity), list_projects, create_board, update_board (rename, archive, cover image, general_access, move between the \
Library and a project), delete_board, and for media move_to_board, set_starred and delete_media. general_access is \
the role every other account gets: restricted, viewer or contributor; only a board's owner can change it. Ask the \
user before delete_media, and before delete_board, especially with delete_media, which deletes the owner's items on \
the board for good (and everyone's, for an admin deleting another user's board).
- To refine, read an image's parameters with get_image_parameters and generate again with the changes."""


# Image and video names for the media tools: one batch, as the routes cap theirs.
MediaNames = Annotated[
    list[Annotated[str, Field(min_length=1, max_length=255)]], Field(max_length=MAX_IMAGE_BATCH_SIZE)
]


def _user(ctx: Context) -> TokenData:
    request = ctx.request_context.request
    assert request is not None, "MCP tools are served over HTTP only"
    return request.scope[USER_SCOPE_KEY]


def create_mcp_server(targets: tools.InvokeTargets) -> FastMCP:
    """The MCP server; `targets` finds the editor tab a generate_* request is sent to."""
    # FastMCP's constructor calls logging.basicConfig, which would add a handler to the root logger and lower its
    # level, so every library's INFO messages would print. Keep the root logger as InvokeAI configured it.
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        mcp = FastMCP("InvokeAI", instructions=INSTRUCTIONS)
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)

    @mcp.tool()
    async def list_models(
        model_type: Optional[ModelType] = None, base: Optional[BaseModelType] = None
    ) -> list[dict[str, Any]]:
        """List installed models (name, key, base, type, format, description, default settings, trigger phrases).

        Filter by model_type (e.g. "main", "lora", "vae") and/or base architecture (e.g. "sdxl", "flux")."""
        return await anyio.to_thread.run_sync(tools.list_models, model_type, base)

    @mcp.tool()
    async def get_image_parameters(image_name: str, ctx: Context) -> dict[str, Any]:
        """The generation parameters recorded in a gallery image's metadata."""
        return await anyio.to_thread.run_sync(tools.get_image_parameters, _user(ctx), image_name)

    @mcp.tool()
    async def set_image_parameters(parameters: ImageParameters, ctx: Context, strict: bool = False) -> dict[str, Any]:
        """Apply parameters to the Generate panel of the user's open InvokeAI tabs, without generating.

        Models are given by name or key. With strict, parameters not given are reset. Unknown models are reported under
        `unresolved` and left unchanged."""
        return await anyio.to_thread.run_sync(tools.set_image_parameters, _user(ctx), parameters, strict)

    @mcp.tool()
    async def set_video_parameters(
        parameters: VideoRecallParameter,
        ctx: Context,
        mode: Literal["recall", "remix"] = "recall",
        strict: bool = False,
    ) -> dict[str, Any]:
        """Apply parameters to the Video panel of the user's open InvokeAI tabs, without generating.

        `remix` applies everything except the seed. With strict, LoRAs and media not given are cleared."""
        return await anyio.to_thread.run_sync(tools.set_video_parameters, _user(ctx), parameters, mode, strict)

    @mcp.tool()
    async def generate_image(
        ctx: Context,
        parameters: Optional[ImageParameters] = None,
        strict: bool = False,
        destination: Annotated[Optional[str], Field(min_length=1, max_length=255)] = None,
    ) -> dict[str, Any]:
        """Apply parameters (as set_image_parameters) and queue an image generation from the user's InvokeAI tab.

        Uses the most recently focused editor tab. Omit parameters to generate again with the panel's current
        settings. Generates with what the tab could apply and returns invoke_id, the queued item_ids (pass one to
        wait_for_result), requested, effective (the settings the queued graph runs with) and adjusted (what was dropped
        or changed). Refuses
        only when the model or a requested image cannot be used, or for the canvas-only denoise_strength and
        control_layers. Returns status "unconfirmed" when the tab has not reported in time: it may still queue, so call
        wait_for_result(invoke_id=...) before generating again. Fails when no editor tab is open.

        destination: where the results go. Omit it for the Gallery's auto-add board. A board_id from list_boards puts
        them on that board (refused unless you may add media to it); "none" leaves them on no board. "canvas" stages
        them on the user's Canvas for the user to accept onto a layer: staged images are not gallery items, so
        wait_for_result reports the job's status but lists no outputs to read."""
        return await tools.generate_image(_user(ctx), targets, parameters or ImageParameters(), strict, destination)

    @mcp.tool()
    async def generate_video(
        ctx: Context,
        parameters: Optional[VideoRecallParameter] = None,
        mode: Literal["recall", "remix"] = "recall",
        strict: bool = False,
    ) -> dict[str, Any]:
        """Apply parameters (as set_video_parameters) and queue a video generation from the user's InvokeAI tab.

        Uses the most recently focused editor tab. Refuses only when the model or a requested image or video cannot be
        used. Returns like generate_image.

        Pass strict unless the user wants the LoRAs, frames, references and source clips already in their Video panel:
        without it, any you leave out are used, and show only in effective, once the job is queued."""
        return await tools.generate_video(_user(ctx), targets, parameters or VideoRecallParameter(), mode, strict)

    @mcp.tool()
    async def list_workflows(
        ctx: Context, query: Annotated[Optional[str], Field(max_length=MAX_SEARCH_TEXT_LENGTH)] = None
    ) -> list[dict[str, Any]]:
        """List the saved workflows you may run (your own, bundled and shared ones), optionally matching query
        against name and description."""
        return await anyio.to_thread.run_sync(tools.list_workflows, _user(ctx), query)

    @mcp.tool()
    async def get_workflow(workflow_id: str, ctx: Context) -> dict[str, Any]:
        """A saved workflow's description and the fields its form exposes: each field's override key for
        run_workflow, label, node and current value. needs_workflow_editor is present when it cannot run here."""
        return await anyio.to_thread.run_sync(tools.get_workflow, _user(ctx), workflow_id)

    @mcp.tool()
    async def run_workflow(
        workflow_id: str, ctx: Context, field_overrides: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Queue a saved workflow without a browser tab. Returns the queued item_ids.

        field_overrides maps a field's override key from get_workflow ("<node_id>.<field_name>", a field the
        workflow's form exposes) to a value: an image is {"image_name": "..."}, a model its name or key. Workflows
        with batch or generator nodes need the workflow editor."""
        return await tools.run_workflow(_user(ctx), workflow_id, field_overrides or {})

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def list_boards(
        ctx: Context,
        query: Annotated[Optional[str], Field(max_length=BOARD_NAME_MAX_LENGTH)] = None,
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        """List the boards you can open (your own and those shared with you), by name; query matches part of the
        name. Each has its id, owner, general_access, archived state and image and video counts; admin_override
        marks a board only your admin rights let you change."""
        return await anyio.to_thread.run_sync(tools.list_boards, _user(ctx), query, include_archived)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def search_gallery(
        ctx: Context,
        search_term: Annotated[Optional[str], Field(max_length=MAX_SEARCH_TEXT_LENGTH)] = None,
        board_id: Optional[str] = None,
        starred: Optional[bool] = None,
        media_kind: Optional[GalleryMediaKind] = None,
        created_from: Optional[date] = None,
        created_to: Optional[date] = None,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=100)] = 50,
    ) -> dict[str, Any]:
        """Find gallery images and videos you can see, newest first (an admin's searches without a board, and with
        "none", cover every account's items). search_term matches text in the items' metadata (prompts and other
        recorded settings), as the gallery's search box does, not what the pictures show: use
        search_gallery_by_content to find items by their visual content. Without board_id it searches your own items; board_id narrows to one board you can open, "all" adds every board
        shared with you, and "none" means your items on no board.
        Dates are YYYY-MM-DD, inclusive. Returns total and a page of items; show one with get_image."""
        return await anyio.to_thread.run_sync(
            tools.search_gallery,
            _user(ctx),
            search_term,
            board_id,
            starred,
            media_kind,
            created_from,
            created_to,
            offset,
            limit,
        )

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def search_gallery_by_content(
        ctx: Context,
        query: Annotated[Optional[str], Field(min_length=1, max_length=500)] = None,
        image_name: Optional[str] = None,
        video_name: Optional[str] = None,
        board_id: Optional[str] = None,
        media_kind: Optional[GalleryMediaKind] = None,
        created_date: Optional[date] = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        """Find gallery images and videos by what they show (semantic search with the image index), given exactly one
        of: query (a text description), image_name or video_name (items that look like it; the item itself ranks
        first). Results are ranked by similarity, most similar first, with each item's score: there are always
        results, even when nothing in the gallery matches, so judge the scores and look at items with get_image
        before treating them as matches. board_id narrows to one board ("none": items on no board), created_date to
        one day (YYYY-MM-DD). Needs the image index enabled in InvokeAI, and for query a model with a text encoder.
        The first text query after a restart loads the text encoder and can take a while."""
        return await tools.search_gallery_by_content(
            _user(ctx), query, image_name, video_name, board_id, media_kind, created_date, limit
        )

    @mcp.tool()
    async def create_board(
        name: Annotated[str, Field(min_length=1, max_length=BOARD_NAME_MAX_LENGTH)],
        ctx: Context,
        project_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a board you own, in the Library or in one of your projects. It starts restricted (only you)."""
        return await anyio.to_thread.run_sync(tools.create_board, _user(ctx), name, project_id)

    @mcp.tool()
    async def update_board(
        board_id: str,
        ctx: Context,
        name: Annotated[Optional[str], Field(min_length=1, max_length=BOARD_NAME_MAX_LENGTH)] = None,
        archived: Optional[bool] = None,
        cover_image_name: Optional[str] = None,
        general_access: Optional[GeneralAccess] = None,
        project_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Change a board: rename it, archive or unarchive it, set its cover image, set general_access (the role
        every other account gets: restricted, viewer or contributor), or move it: project_id is one of your projects
        (list_projects) or "library". Renaming, archiving and the cover need edit rights; general_access and moving
        need the owner. Give only what changes."""
        return await anyio.to_thread.run_sync(
            tools.update_board, _user(ctx), board_id, name, archived, cover_image_name, general_access, project_id
        )

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def list_projects(ctx: Context) -> list[dict[str, Any]]:
        """List your projects (id, name, inbox board): where create_board and update_board can put a board."""
        return await anyio.to_thread.run_sync(tools.list_projects, _user(ctx))

    @mcp.tool()
    async def move_to_board(
        board_id: str,
        ctx: Context,
        image_names: Optional[MediaNames] = None,
        video_names: Optional[MediaNames] = None,
    ) -> dict[str, Any]:
        """Move your images and videos onto a board you can add to, or with board_id "none" off their board. Returns
        per kind what moved (done) and what did not (not_done: refused, missing or failed)."""
        return await anyio.to_thread.run_sync(
            tools.move_to_board, _user(ctx), board_id, image_names or [], video_names or []
        )

    @mcp.tool()
    async def set_starred(
        starred: bool,
        ctx: Context,
        image_names: Optional[MediaNames] = None,
        video_names: Optional[MediaNames] = None,
    ) -> dict[str, Any]:
        """Star (starred true) or unstar images and videos. Returns per kind done and not_done."""
        return await anyio.to_thread.run_sync(
            tools.set_starred, _user(ctx), starred, image_names or [], video_names or []
        )

    @mcp.tool(annotations=ToolAnnotations(destructiveHint=True))
    async def delete_media(
        ctx: Context,
        image_names: Optional[MediaNames] = None,
        video_names: Optional[MediaNames] = None,
    ) -> dict[str, Any]:
        """Permanently delete images and videos you may delete. Confirm with the user first. Returns per kind what was
        deleted (done) and what was not (not_done)."""
        return await anyio.to_thread.run_sync(tools.delete_media, _user(ctx), image_names or [], video_names or [])

    @mcp.tool(annotations=ToolAnnotations(destructiveHint=True))
    async def delete_board(board_id: str, ctx: Context, delete_media: bool = False) -> dict[str, Any]:
        """Delete a board you own (an admin: any board). Its images and videos stay, on no board, unless delete_media
        is true: then the owner's own items on it are deleted permanently, and other users' contributions stay, on no
        board. An admin deleting someone else's board (admin_override in list_boards) deletes everyone's items on it.
        Confirm with the user first."""
        return await anyio.to_thread.run_sync(tools.delete_board, _user(ctx), board_id, delete_media)

    @mcp.tool()
    async def wait_for_result(
        ctx: Context, item_id: Optional[int] = None, invoke_id: Optional[str] = None, timeout_s: float = 60
    ) -> dict[str, Any]:
        """Wait (up to timeout_s, at most 60) for a queue item to finish. Pass item_id, or the invoke_id a generate_*
        call returned (it first waits for the editor tab to queue that request, then lists the items it queued).

        Returns its status (pending, in_progress, waiting, completed, failed, canceled, or deleted; not_queued for an
        invoke_id your queue holds no item for yet, or whose items were cleared; a tab that lost its connection may
        still queue it after reconnecting, so check again before generating again), the error of a failed item, and
        the image and video names a completed one produced. Call again while it is still running."""
        return await tools.wait_for_result(_user(ctx), item_id, timeout_s, invoke_id)

    @mcp.tool()
    async def get_image(image_name: str, ctx: Context, max_size: int = 1024) -> Image:
        """Show a gallery image, scaled to fit max_size pixels (64 to 2048)."""
        data = await anyio.to_thread.run_sync(tools.get_image_preview, _user(ctx), image_name, max_size)
        return Image(data=data, format="jpeg")

    @mcp.resource("invokeai://models", mime_type="application/json")
    async def models_resource() -> str:
        """Every installed model, with its recommended default settings."""
        return json.dumps(await anyio.to_thread.run_sync(tools.list_models), default=str)

    @mcp.resource("invokeai://models/{key}", mime_type="application/json")
    async def model_resource(key: str) -> str:
        """One installed model's full record: default settings, trigger phrases, source, format."""
        return json.dumps(await anyio.to_thread.run_sync(tools.get_model, key), default=str)

    _forbid_unknown_arguments(mcp)
    return mcp


def _forbid_unknown_arguments(mcp: FastMCP) -> None:
    """Make every tool refuse arguments it does not take, and say so in its schema. FastMCP's argument models ignore
    them, so a flattened call (`{"positive_prompt": ...}` for `{"parameters": {...}}`) would run with none of them."""
    # FastMCP offers no public hook for this; its tool manager holds the registered tools.
    for tool in mcp._tool_manager.list_tools():
        model = tool.fn_metadata.arg_model
        tool.fn_metadata.arg_model = type(model.__name__, (model,), {"model_config": ConfigDict(extra="forbid")})
        tool.parameters = tool.fn_metadata.arg_model.model_json_schema(by_alias=True)


class McpEndpoint:
    """ASGI endpoint at `/api/v1/mcp`. Authenticates each request as the REST API does, then hands it to the MCP server."""

    def __init__(self, server: FastMCP) -> None:
        self._server = server
        self._manager: StreamableHTTPSessionManager | None = None

    @asynccontextmanager
    async def run(self) -> AsyncIterator[None]:
        """Serve requests for the duration of the app's lifespan. A session manager runs once, so each run makes one."""
        # Stateless: no session survives a request, so a session can never be reused by another credential.
        manager = StreamableHTTPSessionManager(app=self._server._mcp_server, json_response=True, stateless=True)
        async with manager.run():
            self._manager = manager
            try:
                yield
            finally:
                self._manager = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        # MCP clients are not browsers. Refusing every browser request shuts out cross-site and DNS-rebinding
        # pages, which could otherwise drive an unauthenticated single-user server.
        if "origin" in Headers(scope=scope):
            await JSONResponse({"detail": "Browser requests are not accepted"}, status_code=403)(scope, receive, send)
            return
        try:
            credentials = await security(Request(scope))
            user = await run_in_threadpool(get_current_user_or_default, credentials)
        except HTTPException as e:
            response = JSONResponse(
                {"detail": e.detail}, status_code=e.status_code, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return
        if self._manager is None:
            await JSONResponse({"detail": "The MCP server is not running"}, status_code=503)(scope, receive, send)
            return
        scope[USER_SCOPE_KEY] = user
        await self._manager.handle_request(scope, receive, send)
