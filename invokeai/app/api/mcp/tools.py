"""What MCP clients (and, later, the in-app assistant) can do: plain functions of the authenticated user.

Each function enforces the same authorization as the REST route it mirrors, by calling the route's own helpers.
Synchronous functions do blocking database and file work; async callers run them in a worker thread.
"""

import io
import uuid
from collections.abc import Callable
from datetime import date
from typing import Any, Literal, Optional, Protocol

import anyio
from fastapi import HTTPException
from PIL import Image

from invokeai.app.api.auth_dependencies import resolve_authorized_user
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers import board_images as board_image_routes
from invokeai.app.api.routers import boards as board_routes
from invokeai.app.api.routers import gallery as gallery_routes
from invokeai.app.api.routers import image_map as image_map_routes
from invokeai.app.api.routers import images as image_routes
from invokeai.app.api.routers import projects as project_routes
from invokeai.app.api.routers import videos as video_routes
from invokeai.app.api.routers._access import assert_board_write_access, assert_image_read_access
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.api.routers.recall_parameters import RecallParameter, apply_recall_parameters
from invokeai.app.api.routers.session_queue import get_queue_item_for_mutation
from invokeai.app.api.routers.video_recall import MODEL_SLOTS, VideoRecallParameter, apply_video_recall_parameters
from invokeai.app.api.routers.workflows import get_readable_workflow
from invokeai.app.invocations.baseinvocation import InvocationRegistry
from invokeai.app.invocations.call_saved_workflow import CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardRecordOrderBy
from invokeai.app.services.boards.boards_common import BoardDTO
from invokeai.app.services.gallery.gallery_base import GalleryMediaKind
from invokeai.app.services.image_records.image_records_common import ImageRecordNotFoundException
from invokeai.app.services.model_records.model_records_base import UnknownModelException
from invokeai.app.services.session_queue.session_queue_common import Batch, SessionQueueItemNotFoundError
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.app.services.shared.workflow_graph_builder import (
    apply_workflow_inputs_to_workflow,
    build_graph_from_workflow,
    get_exposed_workflow_input_names,
)
from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowRecordOrderBy, WorkflowWithoutID
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

QUEUE_ID = "default"
MCP_ORIGIN = "mcp"
TERMINAL_STATUSES = ("completed", "failed", "canceled")

# How long a generate_* call waits for the browser tab to report, and how often it looks.
ENQUEUE_TIMEOUT_S = 30.0
POLL_INTERVAL_S = 0.25
# A single wait stays short so it never holds up server shutdown; the caller waits again.
MAX_WAIT_S = 60.0
# How long after receiving a request the tab may still queue it (webv2 `INVOKE_DEADLINE_MS`).
TAB_DEADLINE_S = 25.0


class InvokeTargets(Protocol):
    """The browser tabs that queue requested generations (implemented by `SocketIO`)."""

    def invoke_target_sid(self, user_id: str) -> Optional[str]: ...

    async def confirm_invoke_target(self, user_id: str) -> Optional[str]: ...

    def expect_invoke(self, user_id: str, invoke_id: str) -> None: ...

    def invoke_outcome(self, user_id: str, invoke_id: str) -> Optional[dict[str, Any]]: ...

    def forget_invoke(self, user_id: str, invoke_id: str) -> None: ...


class McpToolError(Exception):
    """A request the tool cannot carry out, with a message for the model."""


def _services():
    return ApiDependencies.invoker.services


def list_models(model_type: Optional[ModelType] = None, base: Optional[BaseModelType] = None) -> list[dict[str, Any]]:
    """Installed models, with the defaults each model's record carries."""
    configs = _services().model_manager.store.search_by_attr(model_type=model_type, base_model=base)
    return [
        {
            "name": config.name,
            "key": config.key,
            "base": config.base,
            "type": config.type,
            "format": config.format,
            "description": config.description,
            "default_settings": getattr(config, "default_settings", None),
            "trigger_phrases": getattr(config, "trigger_phrases", None),
        }
        for config in configs
    ]


def get_model(key: str) -> dict[str, Any]:
    """One installed model's whole record."""
    return _services().model_manager.store.get_model(key).model_dump(mode="json")


def get_image_parameters(user: TokenData, image_name: str) -> dict[str, Any]:
    """The generation metadata recorded with an image the user may view."""
    assert_image_read_access(image_name, user)
    metadata = _services().images.get_metadata(image_name)
    return metadata.model_dump() if metadata else {}


def set_image_parameters(
    user: TokenData,
    parameters: RecallParameter,
    strict: bool = False,
    invoke_id: Optional[str] = None,
    destination: Optional[str] = None,
) -> dict[str, Any]:
    """Apply parameters to the user's Generate panel; with `invoke_id` the panel also queues a generation, its results
    going to `destination` when given (see `generate_image`).

    Names that do not resolve are listed under `unresolved`; with `invoke_id` they refuse the request instead."""
    return apply_recall_parameters(
        QUEUE_ID, parameters, user, strict=strict, invoke_id=invoke_id, invoke_destination=destination
    )


def set_video_parameters(
    user: TokenData,
    parameters: VideoRecallParameter,
    mode: Literal["recall", "remix"] = "recall",
    strict: bool = False,
    invoke_id: Optional[str] = None,
) -> dict[str, Any]:
    """Apply parameters to the user's Video panel; with `invoke_id` the panel also queues a generation."""
    return apply_video_recall_parameters(QUEUE_ID, parameters, mode, strict, user, invoke_id).model_dump(mode="json")


def reauthorize(user: TokenData) -> TokenData:
    """The user as the database now has it (a demotion applies at once); fails once the account is deactivated or its
    sessions are revoked."""
    if not _services().configuration.multiuser:
        return user
    record = resolve_authorized_user(user)
    if record is None:
        raise McpToolError("The account is no longer authorized; sign in again.")
    return TokenData(
        user_id=record.user_id,
        email=record.email,
        is_admin=record.is_admin,
        remember_me=user.remember_me,
        token_epoch=record.token_epoch,
    )


def find_invoked_items(user: TokenData, invoke_id: str) -> list[int]:
    """The user's queue items the tab queued for `invoke_id` (origin `...:q:<invoke id>`), in queue order."""
    return _services().session_queue.get_queue_item_ids_by_origin_suffix(QUEUE_ID, user.user_id, f":q:{invoke_id}")


# What a tab reports when it does not queue a requested generation.
INVOKE_FAILURES = {
    "not_applied": "the requested model or media could not be used, so it did not generate",
    "invalid": "the panel's settings cannot generate; the tab's Invoke button shows why",
    "disconnected": "the tab is not connected to the server",
    "busy": "the tab was still preparing another generation",
    "project_changed": "another project was opened, or the project was closed, before it could queue",
    "account_changed": "the tab signed in as another account",
    "not_submitted": "the tab could not prepare the generation (for example, the prompt could not be expanded); it "
    "shows why",
    "enqueue_failed": "the server refused the generation",
    "no_tab": "the editor tab closed",
    "failed": "the tab hit an error; it shows the error",
    "expired": f"the editor tab did not get to it within {TAB_DEADLINE_S:.0f}s",
    "cancelled": "the generation was cancelled in the editor before the server accepted it",
}


# The model-valued metadata keys, by kind, and what a request names each by. A video record uses the request's names.
_MODEL_KEYS = {
    "image": {"model": "model", "vae": "vae_model", "refiner_model": "refiner_model"},
    "video": {slot: slot for slot in MODEL_SLOTS},
}
# Reading every item of a large batch would cost seconds; their seeds past these are left out.
MAX_EFFECTIVE_ITEMS = 50


def _model_ref(value: Any) -> tuple[Optional[str], set[str]]:
    """A recorded model's name, and every identifier a request may have named it by."""
    if not isinstance(value, dict):
        return None, set()
    return value.get("name"), {str(value[part]) for part in ("name", "key") if value.get(part)}


def _medium_name(value: Any) -> Any:
    if isinstance(value, dict):
        return value.get("image_name") or value.get("video_name")
    return value


def _reference_image_name(reference: Any) -> Optional[str]:
    # As webv2's getEffectiveReferenceImage: the crop when there is one, else the original.
    config = reference.get("config") if isinstance(reference, dict) else None
    image = config.get("image") if isinstance(config, dict) else None
    if not isinstance(image, dict):
        return None
    for part in ("crop", "original"):
        chosen = image.get(part)
        if isinstance(chosen, dict) and isinstance(chosen.get("image"), dict) and chosen["image"].get("image_name"):
            return chosen["image"]["image_name"]
    return None


# Node types whose output is the literal value they hold; any other edge source computes its value at run time.
_LITERAL_NODES = {"integer", "float", "string", "boolean", "image", "video"}


def _recorded_metadata(item_id: int) -> Optional[tuple[dict[str, Any], list[str]]]:
    """The `core_metadata` node of a queued item's graph with the literal values its edges carry (seed, expanded
    prompts), and the fields whose value is only known at run time (left out of the record)."""
    graph = _services().session_queue.get_queue_item(item_id).session.graph
    nodes = [node for node in graph.nodes.values() if node.get_type() == "core_metadata"]
    if len(nodes) > 1:
        raise ValueError("graph has several metadata nodes")
    if not nodes:
        return None
    node = nodes[0]
    recorded = node.model_dump(mode="json")
    fed = {edge.destination.node_id for edge in graph.edges}
    incoming: dict[str, list[Any]] = {}
    for edge in graph.edges:
        if edge.destination.node_id == node.id:
            incoming.setdefault(edge.destination.field, []).append(edge)
    computed: list[str] = []
    for field, edges in incoming.items():
        source = graph.nodes.get(edges[0].source.node_id)
        values = source.model_dump(mode="json") if source is not None else {}
        # A literal holds its value only when nothing feeds it; a field fed twice has no single value.
        literal = source is not None and source.get_type() in _LITERAL_NODES and source.id not in fed
        if len(edges) == 1 and literal and edges[0].source.field in values:
            recorded[field] = values[edges[0].source.field]
        else:
            recorded.pop(field, None)
            computed.append(field)
    return recorded, computed


def _effective(kind: Literal["image", "video"], recorded: dict[str, Any], fields: set[str]) -> dict[str, Any]:
    """The recorded settings under the recall API's names; aliases (under `_aliases`) list each model's identifiers."""
    effective: dict[str, Any] = {}
    aliases: dict[str, set[str]] = {}
    for recorded_key, request_key in _MODEL_KEYS[kind].items():
        if recorded.get(recorded_key) is not None:
            effective[request_key], aliases[request_key] = _model_ref(recorded[recorded_key])
    if isinstance(recorded.get("loras"), list):
        effective["loras"] = [
            {"model": _model_ref(lora.get("model"))[0], "weight": lora.get("weight")}
            for lora in recorded["loras"]
            if isinstance(lora, dict)
        ]
    if isinstance(recorded.get("ref_images"), list):
        effective["reference_images"] = [_reference_image_name(reference) for reference in recorded["ref_images"]]
    if isinstance(recorded.get("minimax_h3_references"), list):
        effective["minimax_h3_references"] = [_medium_name(ref) for ref in recorded["minimax_h3_references"]]
    for key, value in recorded.items():
        if key in fields and key not in effective and value is not None:
            effective[key] = _medium_name(value)
    effective["_aliases"] = aliases
    return effective


def read_effective(kind: Literal["image", "video"], item_ids: list[int], fields: set[str]) -> dict[str, Any]:
    """What the queued items will generate with, read from their graphs: the first-queued item's settings, and every
    item's seed when items differ only by seed; else each item's settings. Both lists align with `item_ids`, with
    null for an item deleted meanwhile."""
    per_item: list[Optional[dict[str, Any]]] = []
    deleted: set[int] = set()
    computed: list[str] = []
    try:
        for index, item_id in enumerate(item_ids[:MAX_EFFECTIVE_ITEMS]):
            try:
                read = _recorded_metadata(item_id)
            except SessionQueueItemNotFoundError:
                deleted.add(index)
                per_item.append(None)
                continue
            if read is not None and len(deleted) == len(per_item):
                computed = read[1]
            per_item.append(_effective(kind, read[0], fields) if read is not None else None)
    except Exception as error:
        # The generation is queued either way; the caller still needs its invoke id and item ids.
        return {"effective": None, "effective_error": f"{type(error).__name__}: {error}"}
    remaining = [item for index, item in enumerate(per_item) if index not in deleted]
    if not remaining or remaining[0] is None:
        return {"effective": None}
    unseeded = [{k: v for k, v in item.items() if k != "seed"} if item else None for item in remaining]
    result: dict[str, Any] = {"effective": remaining[0]}
    if not all(item == unseeded[0] for item in unseeded):
        result["effective_per_item"] = per_item
    elif len(per_item) > 1:
        result["seeds"] = [item.get("seed") if item else None for item in per_item]
    if computed:
        result["computed_at_run_time"] = computed
    return result


def _differences(requested: dict[str, Any], effective: dict[str, Any]) -> list[dict[str, str]]:
    """The requested single values the generation used differently (snapped sizes and frame counts, clamped steps, a
    model the tab fell back from)."""
    aliases = effective.get("_aliases", {})
    return [
        {"field": field, "reason": f"requested {value!r}, used {effective.get(field)!r}"}
        for field, value in requested.items()
        if isinstance(value, (bool, int, float, str))
        and field in effective
        and effective[field] != value
        and str(value) not in aliases.get(field, set())
    ]


def _without_aliases(effective: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    return None if effective is None else {k: v for k, v in effective.items() if k != "_aliases"}


async def _generate(
    user: TokenData,
    targets: InvokeTargets,
    kind: Literal["image", "video"],
    parameters: RecallParameter | VideoRecallParameter,
    apply: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    requested = parameters.model_dump(mode="json", exclude_none=True)
    registered = targets.invoke_target_sid(user.user_id) is not None
    if registered and await targets.confirm_invoke_target(user.user_id) is None:
        raise McpToolError(
            "The InvokeAI editor tab did not answer: it may have been closed, be asleep in the background, or have been "
            "loaded before the server was updated. Ask the user to open or click into the editor tab, or reload it if "
            "that does not help; or use run_workflow to queue a saved workflow without one."
        )
    if not registered:
        raise McpToolError(
            "No InvokeAI editor tab is open for this account, and generate_image/generate_video queue through one. "
            "Ask the user to open the InvokeAI editor, or use run_workflow to queue a saved workflow without one."
        )
    invoke_id = f"mcp-{uuid.uuid4()}"
    targets.expect_invoke(user.user_id, invoke_id)
    try:
        applied = await anyio.to_thread.run_sync(apply, invoke_id)
        with anyio.move_on_after(ENQUEUE_TIMEOUT_S):
            while (outcome := targets.invoke_outcome(user.user_id, invoke_id)) is None:
                await anyio.sleep(POLL_INTERVAL_S)
                user = await anyio.to_thread.run_sync(reauthorize, user)
    finally:
        targets.forget_invoke(user.user_id, invoke_id)
    # Names the server could not find among the models it does not refuse without (a LoRA, a component model).
    adjusted = [
        {"field": field, "reason": "not found on the server"}
        for field in [*applied.get("unresolved", []), *applied.get("skipped", [])]
    ]
    if outcome is None or "item_ids" in outcome:
        # The queue is the record of what the tab queued; its report only says when to look.
        item_ids = await anyio.to_thread.run_sync(find_invoked_items, user, invoke_id)
        if not item_ids:
            detail = (
                f"The editor tab has not reported queueing this generation within {ENQUEUE_TIMEOUT_S:.0f}s. "
                f"It may still queue it. Call wait_for_result(invoke_id='{invoke_id}') to check before generating "
                "again."
            )
            if targets.invoke_target_sid(user.user_id) is None:
                # Not "nothing queued": a tab that lost its connection can still queue it once it reconnects.
                detail += (
                    " No InvokeAI editor tab is open for this account now, so it was most likely closed: unless it "
                    "reconnects, nothing will queue. Ask the user to open the editor, or use run_workflow."
                )
            return {"invoke_id": invoke_id, "status": "unconfirmed", "detail": detail, "requested": requested}
        # Read from the queued graphs: what will run, after the tab expanded prompts, drew seeds and saved drafts.
        read = await anyio.to_thread.run_sync(read_effective, kind, item_ids, set(type(parameters).model_fields))
        if outcome is not None:
            adjusted += [
                # A tab loaded before destinations existed queues to its default destination instead.
                {"field": "destination", "reason": "ignored: the editor tab is out of date; ask the user to reload it"}
                if skip.get("field") == "invoke_destination"
                else skip
                for skip in outcome.get("adjusted") or []
            ]
        if read["effective"] is not None:
            adjusted += _differences(requested, read["effective"])
        read["effective"] = _without_aliases(read["effective"])
        if "effective_per_item" in read:
            read["effective_per_item"] = [_without_aliases(item) for item in read["effective_per_item"]]
        return {"invoke_id": invoke_id, "item_ids": item_ids, "requested": requested, **read, "adjusted": adjusted}
    reason = INVOKE_FAILURES.get(outcome["reason"], outcome["reason"])
    error = f"The InvokeAI tab did not queue the generation: {reason}."
    if outcome.get("skipped"):
        error += " Not usable: " + "; ".join(f"{skip['field']} ({skip['reason']})" for skip in outcome["skipped"])
    raise McpToolError(error)


async def generate_image(
    user: TokenData,
    targets: InvokeTargets,
    parameters: RecallParameter,
    strict: bool = False,
    destination: Optional[str] = None,
) -> dict[str, Any]:
    """Apply parameters and queue a generation from the user's editor tab; returns the queued item ids.

    `destination`: `"canvas"` stages the results on the Canvas, a board id puts them on that board, `"none"` leaves
    them on no board; by default they go to the Gallery's auto-add board."""
    if destination not in (None, "canvas", "none"):
        # The tab's own move onto the board checks again; this refuses before anything is queued.
        await anyio.to_thread.run_sync(assert_board_write_access, destination, user)
    return await _generate(
        user,
        targets,
        "image",
        parameters,
        lambda invoke_id: set_image_parameters(user, parameters, strict, invoke_id, destination),
    )


async def generate_video(
    user: TokenData,
    targets: InvokeTargets,
    parameters: VideoRecallParameter,
    mode: Literal["recall", "remix"] = "recall",
    strict: bool = False,
) -> dict[str, Any]:
    """Apply video parameters and queue a generation from the user's editor tab; returns the item ids."""
    return await _generate(
        user,
        targets,
        "video",
        parameters,
        lambda invoke_id: set_video_parameters(user, parameters, mode, strict, invoke_id),
    )


def list_workflows(user: TokenData, query: Optional[str] = None) -> list[dict[str, Any]]:
    """The saved workflows the user may read, by name: as the workflow library, their own, the bundled ones and those
    shared with them (an admin: all)."""
    services = _services()

    def page(**scope: Any) -> list[Any]:
        return services.workflow_records.get_many(
            order_by=WorkflowRecordOrderBy.Name,
            direction=SQLiteDirection.Ascending,
            categories=None,
            query=query,
            **scope,
        ).items

    if services.configuration.multiuser and not user.is_admin:
        records = page(user_id=user.user_id) + page(is_public=True)
    else:
        records = page()
    unique = {record.workflow_id: record for record in records}
    return [
        {
            "workflow_id": record.workflow_id,
            "name": record.name,
            "description": record.description,
            "category": record.category,
            "tags": record.tags,
            "is_public": record.is_public,
        }
        for record in sorted(unique.values(), key=lambda record: record.name.lower())
    ]


def _workflow_fields(workflow: dict[str, Any]) -> tuple[dict[str, tuple[str, str, Any]], set[tuple[str, str]]]:
    """The fields the workflow's form exposes that its nodes still have, in form order, by override key
    (`node_id.field_name`) with the node id, field name and invocation field; and the inputs an edge feeds."""
    exposed = get_exposed_workflow_input_names(workflow)
    node_types = {
        node.get("id"): (node.get("data") or {}).get("type") for node in workflow["nodes"] if isinstance(node, dict)
    }
    # Form order first, then the older exposedFields list; `exposed` says which of the two is in force.
    form = workflow.get("form") or {}
    elements = form.get("elements") if isinstance(form.get("elements"), dict) else {}
    identifiers = [
        element["data"]["fieldIdentifier"]
        for element in elements.values()
        if isinstance(element, dict)
        and element.get("type") == "node-field"
        and isinstance(element.get("data"), dict)
        and isinstance(element["data"].get("fieldIdentifier"), dict)
    ] + list(workflow.get("exposedFields") or [])
    fields: dict[str, tuple[str, str, Any]] = {}
    for identifier in identifiers:
        node_id, field_name = identifier.get("nodeId"), identifier.get("fieldName")
        key = f"{node_id}.{field_name}"
        if f"{CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX}{node_id}::{field_name}" not in exposed or key in fields:
            continue
        invocation = InvocationRegistry.get_invocation_for_type(node_types.get(node_id) or "")
        field = invocation.model_fields.get(field_name) if invocation is not None else None
        if field is not None:
            fields[key] = (node_id, field_name, field)
    connected = {(edge.get("target"), edge.get("targetHandle")) for edge in workflow["edges"] if isinstance(edge, dict)}
    return fields, connected


def get_workflow(user: TokenData, workflow_id: str) -> dict[str, Any]:
    """A readable workflow's description and the fields run_workflow can override, keyed as its overrides."""
    workflow = get_readable_workflow(workflow_id, user).workflow.model_dump()
    nodes = {node.get("id"): node.get("data") or {} for node in workflow.get("nodes", []) if isinstance(node, dict)}
    fields, connected = _workflow_fields(workflow)
    listed = []
    for key, (node_id, field_name, _) in fields.items():
        if (node_id, field_name) in connected:
            continue
        node = nodes.get(node_id, {})
        field = (node.get("inputs") or {}).get(field_name) or {}
        listed.append(
            {
                "override": key,
                "label": field.get("label") or field_name,
                "node": node.get("label") or node.get("type"),
                "description": field.get("description") or None,
                "value": field.get("value"),
            }
        )
    generators = sorted({node["data"]["type"] for node in workflow.get("nodes", []) if _is_generator_node(node)})
    return {
        "workflow_id": workflow_id,
        "name": workflow.get("name"),
        "description": workflow.get("description"),
        "notes": workflow.get("notes") or None,
        "fields": listed,
        **({"needs_workflow_editor": f"uses {', '.join(generators)}"} if generators else {}),
    }


def _board(user: TokenData, board: BoardDTO) -> dict[str, Any]:
    return {
        "board_id": board.board_id,
        "name": board.board_name,
        "owner": board.owner_username,
        "is_mine": board.user_id == user.user_id,
        "general_access": board.general_access,
        "archived": board.archived,
        "project_id": board.project_id,
        "image_count": board.image_count,
        "video_count": board.video_count,
        "cover_image_name": board.cover_image_name,
        **({"admin_override": True} if board.admin_override else {}),
    }


# Boards and the gallery go through their REST routes, which make every access decision; the routes' query bounds are
# not applied to a direct call, so the MCP tool signatures carry them.
def list_boards(user: TokenData, query: Optional[str] = None, include_archived: bool = False) -> list[dict[str, Any]]:
    """The boards the user may open (their own and those shared with them; an admin: all), by name."""
    boards = board_routes.list_boards(
        current_user=user,
        order_by=BoardRecordOrderBy.Name,
        direction=SQLiteDirection.Ascending,
        all=True,
        offset=None,
        limit=None,
        include_archived=include_archived,
    )
    assert isinstance(boards, list)
    needle = query.casefold() if query else None
    return [_board(user, board) for board in boards if needle is None or needle in board.board_name.casefold()]


def search_gallery(
    user: TokenData,
    search_term: Optional[str] = None,
    board_id: Optional[str] = None,
    starred: Optional[bool] = None,
    media_kind: Optional[GalleryMediaKind] = None,
    created_from: Optional[date] = None,
    created_to: Optional[date] = None,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    """A page of the gallery items the user may see, newest first."""
    page = gallery_routes.list_gallery_items(
        current_user=user,
        origin=None,
        categories=None,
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
        created_to=created_to,
    )
    fields = ("kind", "name", "width", "height", "starred", "board_id", "created_at", "duration")
    return {
        "total": page.total,
        "offset": offset,
        "items": [
            {field: value for field in fields if (value := getattr(item, field)) is not None} for item in page.items
        ],
    }


_ITEM_FIELDS = ("kind", "name", "width", "height", "starred", "board_id", "created_at", "duration")


def _item(kind: str, name: str) -> Optional[dict[str, Any]]:
    """One gallery item as search_gallery lists it, or None once it is gone."""
    services = _services()
    try:
        if kind == "video":
            record: Any = services.video_records.get(name)
            board_id = services.board_video_records.get_board_for_video(name)
        else:
            record = services.image_records.get(name)
            board_id = services.board_image_records.get_board_for_image(name)
    except (ImageRecordNotFoundException, VideoRecordNotFoundException):
        return None  # deleted since it was ranked
    values = {"kind": kind, "name": name, "board_id": board_id, **record.model_dump()}
    return {field: values[field] for field in _ITEM_FIELDS if values.get(field) is not None}


async def search_gallery_by_content(
    user: TokenData,
    query: Optional[str] = None,
    image_name: Optional[str] = None,
    video_name: Optional[str] = None,
    board_id: Optional[str] = None,
    media_kind: Optional[GalleryMediaKind] = None,
    created_date: Optional[date] = None,
    limit: int = 20,
) -> dict[str, Any]:
    """The items most similar to a text or a gallery item, through the image map's search route (its scoping and
    errors), with each item's gallery fields and similarity score."""
    found = await image_map_routes.search_image_map(
        current_user=user,
        q=query,
        image_name=image_name,
        video_name=video_name,
        limit=limit,
        include_videos=media_kind is None,
        media_kind=media_kind,
        board_id=board_id,
        created_date=created_date,
    )

    def described() -> list[dict[str, Any]]:
        items = []
        for result in found.results:
            item = _item(result.kind, result.image_name)
            if item is not None:
                items.append({**item, "score": round(result.score, 4)})
        return items

    return {"items": await anyio.to_thread.run_sync(described)}


def create_board(user: TokenData, name: str, project_id: Optional[str] = None) -> dict[str, Any]:
    return _board(user, board_routes.create_board(current_user=user, board_name=name, project_id=project_id))


# What update_board's `project_id` takes to move a board out of its project.
LIBRARY = "library"


def list_projects(user: TokenData) -> list[dict[str, Any]]:
    """The user's projects: where a board can be created or moved."""
    return [
        {"project_id": project.project_id, "name": project.name, "inbox_board_id": project.board_id}
        for project in project_routes.list_projects(current_user=user)
    ]


def update_board(
    user: TokenData,
    board_id: str,
    name: Optional[str] = None,
    archived: Optional[bool] = None,
    cover_image_name: Optional[str] = None,
    general_access: Optional[GeneralAccess] = None,
    project_id: Optional[str] = None,
) -> dict[str, Any]:
    """Change a board through the update route, which checks the role each changed field takes. `project_id` moves
    it into one of the owner's projects, or with LIBRARY to the Library."""
    fields = {
        "board_name": name,
        "archived": archived,
        "cover_image_name": cover_image_name,
        "general_access": general_access,
    }
    given: dict[str, Any] = {field: value for field, value in fields.items() if value is not None}
    if project_id is not None:
        # The change's explicit null is the Library; leaving the field out keeps the board where it is.
        given["project_id"] = None if project_id == LIBRARY else project_id
    if not given:
        raise McpToolError(
            "Nothing to change: give a new name, archived, cover_image_name, general_access or project_id."
        )
    changes = BoardChanges(**given)
    return _board(user, board_routes.update_board(current_user=user, board_id=board_id, changes=changes))


def delete_board(user: TokenData, board_id: str, delete_media: bool = False) -> dict[str, Any]:
    """Delete a board; its media becomes uncategorized, or with `delete_media` is deleted for good."""
    result = board_routes.delete_board(current_user=user, board_id=board_id, include_images=delete_media)
    return result.model_dump()


def _outcome(requested: list[str], done: list[str]) -> dict[str, list[str]]:
    """What a batch route did, and every requested name it did not (refused, missing or failed)."""
    done_set = set(done)
    return {"done": list(done), "not_done": [name for name in dict.fromkeys(requested) if name not in done_set]}


def move_to_board(user: TokenData, board_id: str, image_names: list[str], video_names: list[str]) -> dict[str, Any]:
    """Move media onto a board, or with board_id "none" off its board, through the board routes."""
    result: dict[str, Any] = {}
    if image_names:
        if board_id == "none":
            removed = board_image_routes.remove_images_from_board(current_user=user, image_names=image_names)
            result["images"] = _outcome(image_names, removed.removed_images)
        else:
            added = board_image_routes.add_images_to_board(
                current_user=user, board_id=board_id, image_names=image_names
            )
            result["images"] = _outcome(image_names, added.added_images)
    if video_names:
        moved: list[str] = []
        for video_name in dict.fromkeys(video_names):
            try:
                if board_id == "none":
                    video_routes.remove_video_from_board(current_user=user, video_name=video_name)
                else:
                    video_routes.add_video_to_board(
                        current_user=user, arg=video_routes.VideoBoardArg(board_id=board_id, video_name=video_name)
                    )
            except HTTPException:
                continue  # As the image batch: a refused or missing name is reported, the rest still move.
            moved.append(video_name)
        result["videos"] = _outcome(video_names, moved)
    return result


def set_starred(user: TokenData, starred: bool, image_names: list[str], video_names: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if image_names:
        if starred:
            done = image_routes.star_images_in_list(current_user=user, image_names=image_names).starred_images
        else:
            done = image_routes.unstar_images_in_list(current_user=user, image_names=image_names).unstarred_images
        result["images"] = _outcome(image_names, done)
    if video_names:
        batch = video_routes.VideoNamesBatch(video_names=video_names)
        if starred:
            done = video_routes.star_videos_in_list(current_user=user, batch=batch).starred_videos
        else:
            done = video_routes.unstar_videos_in_list(current_user=user, batch=batch).unstarred_videos
        result["videos"] = _outcome(video_names, done)
    return result


def delete_media(user: TokenData, image_names: list[str], video_names: list[str]) -> dict[str, Any]:
    """Delete images and videos for good, through the delete routes (each name the caller may delete)."""
    result: dict[str, Any] = {}
    if image_names:
        deleted = image_routes.delete_images_from_list(current_user=user, image_names=image_names).deleted_images
        result["images"] = _outcome(image_names, deleted)
    if video_names:
        batch = video_routes.VideoNamesBatch(video_names=video_names)
        result["videos"] = _outcome(
            video_names, video_routes.delete_videos_from_list(current_user=user, batch=batch).deleted_videos
        )
    return result


def _is_generator_node(node: Any) -> bool:
    data = node.get("data") if isinstance(node, dict) else None
    return isinstance(data, dict) and isinstance(data.get("type"), str) and data["type"].endswith("_generator")


def _model_identifier(path: str, value: Any, field_extra: dict[str, Any]) -> Any:
    """A model override as the node takes it: a name or key (or a record holding just the key) becomes the
    installed model's full identifier, of a type and base the field takes."""
    reference = value.get("key") if isinstance(value, dict) and "hash" not in value else value
    if not isinstance(reference, str):
        return value

    def plain(value: Any) -> str:
        return str(getattr(value, "value", value))  # an enum's value; the field metadata may hold either

    extra_types, extra_bases = field_extra.get("ui_model_type"), field_extra.get("ui_model_base")
    types = {plain(v) for v in extra_types} if isinstance(extra_types, (list, tuple)) else None
    bases = {plain(v) for v in extra_bases} if isinstance(extra_bases, (list, tuple)) else None

    def fits(config: Any) -> bool:
        return (types is None or plain(config.type) in types) and (bases is None or plain(config.base) in bases)

    takes = f" This field takes {'/'.join(sorted(types or ['any']))} models" + (
        f" for {', '.join(sorted(bases))}." if bases else "."
    )
    store = _services().model_manager.store
    try:
        by_key = store.get_model(reference)
    except UnknownModelException:
        by_key = None
    if by_key is not None:
        if not fits(by_key):
            raise McpToolError(f"Field override '{path}': model '{reference}' does not fit.{takes}")
        return ModelIdentifierField.from_config(by_key).model_dump()
    matches = [config for config in store.search_by_attr(model_name=reference) if fits(config)]
    if len(matches) != 1:
        found = "no installed model that fits" if not matches else f"{len(matches)} models; give one of their keys"
        raise McpToolError(f"Field override '{path}': '{reference}' names {found}.{takes} list_models lists them.")
    return ModelIdentifierField.from_config(matches[0]).model_dump()


def build_workflow_batch(user: TokenData, workflow_id: str, field_overrides: dict[str, Any]) -> Batch:
    """A batch running a saved workflow the user may read, with `node_id.field` overrides written into its exposed
    inputs, so the workflow saved with each output shows them."""
    record = get_readable_workflow(workflow_id, user)
    workflow = record.workflow.model_dump()
    # The editor expands generator nodes into batch data before queueing.
    generators = sorted({node["data"]["type"] for node in workflow.get("nodes", []) if _is_generator_node(node)})
    if generators:
        raise McpToolError(
            f"Workflow '{workflow_id}' cannot run outside the workflow editor: it uses {', '.join(generators)}"
        )
    fields, connected = _workflow_fields(workflow)
    inputs: dict[str, Any] = {}
    for path, value in field_overrides.items():
        node_id, _, field_name = path.rpartition(".")
        if not node_id or not field_name:
            raise McpToolError(f"Field override '{path}' must be '<node_id>.<field_name>'")
        if path not in fields:
            raise McpToolError(
                f"Field override '{path}' is not a field this workflow exposes; get_workflow lists them."
            )
        if (node_id, field_name) in connected:
            raise McpToolError(f"Field override '{path}' cannot be set: the field takes its value from another node.")
        field = fields[path][2]
        if "ModelIdentifierField" in repr(field.annotation):
            value = _model_identifier(path, value, field.json_schema_extra or {})
        inputs[f"{CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX}{node_id}::{field_name}"] = value
    try:
        apply_workflow_inputs_to_workflow(workflow, inputs)
        graph = build_graph_from_workflow(workflow, require_workflow_return=False)
    except ValueError as e:
        raise McpToolError(f"Workflow '{workflow_id}' cannot be queued: {e}") from e
    return Batch(
        graph=graph,
        origin=MCP_ORIGIN,
        workflow=WorkflowWithoutID(**{k: v for k, v in workflow.items() if k != "id"}),
    )


async def run_workflow(user: TokenData, workflow_id: str, field_overrides: dict[str, Any]) -> dict[str, Any]:
    """Queue a saved workflow without the browser, through the same service the enqueue route uses."""
    batch = await anyio.to_thread.run_sync(build_workflow_batch, user, workflow_id, field_overrides)
    await anyio.to_thread.run_sync(assert_image_move_maintenance_inactive)
    result = await _services().session_queue.enqueue_batch(
        queue_id=QUEUE_ID, batch=batch, prepend=False, user_id=user.user_id
    )
    return {"item_ids": result.item_ids, "batch_id": result.batch.batch_id}


def _output_names(graph: Any, results: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Non-intermediate images and videos in a session's results, in order, without duplicates; not the media its
    graph names as inputs, which a node may only pass through. (A cached output, saved by an earlier session, stays.)"""
    services = _services()

    def collect(value: Any, images: dict[str, None], videos: dict[str, None]) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("image_name"), str):
                images[value["image_name"]] = None
            elif isinstance(value.get("video_name"), str):
                videos[value["video_name"]] = None
            else:
                for child in value.values():
                    collect(child, images, videos)
        elif isinstance(value, list):
            for child in value:
                collect(child, images, videos)

    images: dict[str, None] = {}
    videos: dict[str, None] = {}
    for output in results.values():
        collect(output.model_dump() if hasattr(output, "model_dump") else output, images, videos)
    input_images: dict[str, None] = {}
    input_videos: dict[str, None] = {}
    collect(graph.model_dump(), input_images, input_videos)

    def final(names: dict[str, None], inputs: dict[str, None], get: Callable[[str], Any]) -> list[str]:
        kept = []
        for name in names:
            if name in inputs:
                continue
            try:
                if not get(name).is_intermediate:
                    kept.append(name)
            except Exception:
                continue  # deleted since
        return kept

    return (
        final(images, input_images, services.image_records.get),
        final(videos, input_videos, services.video_records.get),
    )


def get_queue_item_result(user: TokenData, item_id: int) -> dict[str, Any]:
    """A queue item the user owns (or any, for an admin): its status, error, and output media once finished."""
    item = get_queue_item_for_mutation(QUEUE_ID, item_id, user)
    result: dict[str, Any] = {"item_id": item_id, "status": item.status}
    if item.status == "failed":
        result["error"] = {"type": item.error_type, "message": item.error_message}
    if item.status == "completed":
        result["images"], result["videos"] = _output_names(item.session.graph, item.session.results)
    return result


def _status(item_id: int) -> Optional[str]:
    summaries = _services().session_queue.get_queue_item_summaries_by_ids(QUEUE_ID, [item_id])
    return summaries[0].status if summaries else None


async def wait_for_result(
    user: TokenData, item_id: Optional[int] = None, timeout_s: float = 60.0, invoke_id: Optional[str] = None
) -> dict[str, Any]:
    """Wait for a queue item to finish, up to `timeout_s` (at most 60); returns its last-seen state.

    With `invoke_id` (from generate_*) instead of `item_id`, first waits for the tab to queue that request, then for
    its newest item; the result lists every item it queued, in queue order."""
    if (item_id is None) == (invoke_id is None):
        raise McpToolError("Pass exactly one of item_id and invoke_id.")
    timeout_s = max(0.0, min(timeout_s, MAX_WAIT_S))
    deadline = anyio.current_time() + timeout_s
    item_ids: list[int] = []
    if invoke_id is not None:
        # One complete lookup whatever the timeout, so a zero or short wait still finds queued items.
        item_ids = await anyio.to_thread.run_sync(find_invoked_items, user, invoke_id)
        with anyio.move_on_after(max(0.0, deadline - anyio.current_time())):
            while not item_ids:
                await anyio.sleep(POLL_INTERVAL_S)
                user = await anyio.to_thread.run_sync(reauthorize, user)
                item_ids = await anyio.to_thread.run_sync(find_invoked_items, user, invoke_id)
        item_id = item_ids[-1] if item_ids else None
    if invoke_id is not None and item_id is None:
        return {
            "invoke_id": invoke_id,
            "status": "not_queued",
            "detail": "Not queued yet, or its items were cleared. If the editor tab lost its connection it may still "
            f"queue it after reconnecting; check again with wait_for_result(invoke_id='{invoke_id}') before "
            "generating again.",
        }
    assert item_id is not None
    result = await _wait_for_item(user, item_id, deadline)
    return {**result, "invoke_id": invoke_id, "item_ids": item_ids} if invoke_id is not None else result


def _read_result(user: TokenData, item_id: int) -> Optional[dict[str, Any]]:
    """The item's result, or None once it no longer exists."""
    try:
        return get_queue_item_result(user, item_id)
    except SessionQueueItemNotFoundError:
        return None
    except HTTPException as e:
        if e.status_code != 404:
            raise
        return None


async def _wait_for_item(user: TokenData, item_id: int, deadline: float) -> dict[str, Any]:
    result = await anyio.to_thread.run_sync(_read_result, user, item_id)
    if result is None:
        return {"item_id": item_id, "status": "deleted"}
    status: Optional[str] = result["status"]
    with anyio.move_on_after(max(0.0, deadline - anyio.current_time())):
        while status not in TERMINAL_STATUSES and status is not None:
            await anyio.sleep(POLL_INTERVAL_S)
            user = await anyio.to_thread.run_sync(reauthorize, user)
            status = await anyio.to_thread.run_sync(_status, item_id)
    if status is None:
        return {"item_id": item_id, "status": "deleted"}
    if status != result["status"]:
        result = await anyio.to_thread.run_sync(_read_result, user, item_id)
    return result if result is not None else {"item_id": item_id, "status": "deleted"}


# Transparent areas show on this grey: black would hide dark subjects and white light ones.
PREVIEW_BACKGROUND = (128, 128, 128)


def get_image_preview(user: TokenData, image_name: str, max_size: int = 1024) -> bytes:
    """A JPEG of an image the user may view, scaled to fit `max_size` (64..2048) pixels."""
    assert_image_read_access(image_name, user)
    max_size = max(64, min(max_size, 2048))
    # The image service caches the image it returns, so scale a converted copy, never the image itself.
    image = _services().images.get_pil_image(image_name)
    if image.mode.startswith("I"):
        # 16-bit greyscale (Pillow opens 16-bit PNGs as I or I;16, and cannot thumbnail I;16): scale to 8 bits.
        image = image.convert("I").point(lambda value: value / 256).convert("L")
    if "A" in image.getbands() or image.mode == "P":
        rgba = image.convert("RGBA")
        preview = Image.new("RGB", rgba.size, PREVIEW_BACKGROUND)
        preview.paste(rgba, mask=rgba.getchannel("A"))
    else:
        preview = image.convert("RGB")
    preview.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()
