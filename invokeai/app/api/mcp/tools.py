"""What MCP clients (and, later, the in-app assistant) can do: plain functions of the authenticated user.

Each function enforces the same authorization as the REST route it mirrors, by calling the route's own helpers.
Synchronous functions do blocking database and file work; async callers run them in a worker thread.
"""

import io
import uuid
from collections.abc import Callable
from typing import Any, Literal, Optional, Protocol

import anyio
from fastapi import HTTPException
from PIL import Image

from invokeai.app.api.auth_dependencies import resolve_authorized_user
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._access import assert_image_read_access
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.api.routers.recall_parameters import RecallParameter, apply_recall_parameters
from invokeai.app.api.routers.session_queue import get_queue_item_for_mutation
from invokeai.app.api.routers.video_recall import VideoRecallParameter, apply_video_recall_parameters
from invokeai.app.api.routers.workflows import get_readable_workflow
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.session_queue.session_queue_common import Batch, BatchDatum, SessionQueueItemNotFoundError
from invokeai.app.services.shared.workflow_graph_builder import build_graph_from_workflow
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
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
    user: TokenData, parameters: RecallParameter, strict: bool = False, invoke_id: Optional[str] = None
) -> dict[str, Any]:
    """Apply parameters to the user's Generate panel; with `invoke_id` the panel also queues a generation.

    Names that do not resolve are listed under `unresolved`; with `invoke_id` they refuse the request instead."""
    return apply_recall_parameters(QUEUE_ID, parameters, user, strict=strict, invoke_id=invoke_id)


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


# The model-valued recall keys, by kind: what the request names a model by in each.
_MODEL_KEYS = {"image": {"model": "model", "vae": "vae_model"}, "video": {"model": "model", "vae": "vae"}}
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
    if targets.invoke_target_sid(user.user_id) is None:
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
            return {
                "invoke_id": invoke_id,
                "status": "unconfirmed",
                "detail": f"The editor tab has not reported queueing this generation within {ENQUEUE_TIMEOUT_S:.0f}s. "
                f"It may still queue it. Call wait_for_result(invoke_id='{invoke_id}') to check before generating "
                "again.",
                "requested": requested,
            }
        # Read from the queued graphs: what will run, after the tab expanded prompts, drew seeds and saved drafts.
        read = await anyio.to_thread.run_sync(read_effective, kind, item_ids, set(type(parameters).model_fields))
        if outcome is not None:
            adjusted += outcome.get("adjusted") or []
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
    user: TokenData, targets: InvokeTargets, parameters: RecallParameter, strict: bool = False
) -> dict[str, Any]:
    """Apply parameters and queue a generation from the user's editor tab; returns the queued item ids."""
    return await _generate(
        user, targets, "image", parameters, lambda invoke_id: set_image_parameters(user, parameters, strict, invoke_id)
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


def _is_generator_node(node: Any) -> bool:
    data = node.get("data") if isinstance(node, dict) else None
    return isinstance(data, dict) and isinstance(data.get("type"), str) and data["type"].endswith("_generator")


def build_workflow_batch(user: TokenData, workflow_id: str, field_overrides: dict[str, Any]) -> Batch:
    """A batch running a saved workflow the user may read; `node_id.field` overrides become batch data."""
    record = get_readable_workflow(workflow_id, user)
    workflow = record.workflow.model_dump()
    # The editor expands generator nodes into batch data before queueing.
    generators = sorted({node["data"]["type"] for node in workflow.get("nodes", []) if _is_generator_node(node)})
    if generators:
        raise McpToolError(
            f"Workflow '{workflow_id}' cannot run outside the workflow editor: it uses {', '.join(generators)}"
        )
    try:
        graph = build_graph_from_workflow(workflow, require_workflow_return=False)
    except ValueError as e:
        raise McpToolError(f"Workflow '{workflow_id}' cannot run outside the workflow editor: {e}") from e
    data: list[list[BatchDatum]] = []
    for path, value in field_overrides.items():
        node_id, _, field_name = path.rpartition(".")
        if not node_id or not field_name:
            raise McpToolError(f"Field override '{path}' must be '<node_id>.<field_name>'")
        data.append([BatchDatum(node_path=node_id, field_name=field_name, items=[value])])
    return Batch(
        graph=graph,
        data=data or None,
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


def _output_names(results: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Non-intermediate images and videos in a session's results, in order, without duplicates."""
    services = _services()
    images: dict[str, None] = {}
    videos: dict[str, None] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("image_name"), str):
                images[value["image_name"]] = None
            elif isinstance(value.get("video_name"), str):
                videos[value["video_name"]] = None
            else:
                for child in value.values():
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for output in results.values():
        visit(output.model_dump() if hasattr(output, "model_dump") else output)

    def final(names: dict[str, None], get: Callable[[str], Any]) -> list[str]:
        kept = []
        for name in names:
            try:
                if not get(name).is_intermediate:
                    kept.append(name)
            except Exception:
                continue  # deleted since
        return kept

    return final(images, services.image_records.get), final(videos, services.video_records.get)


def get_queue_item_result(user: TokenData, item_id: int) -> dict[str, Any]:
    """A queue item the user owns (or any, for an admin): its status, error, and output media once finished."""
    item = get_queue_item_for_mutation(QUEUE_ID, item_id, user)
    result: dict[str, Any] = {"item_id": item_id, "status": item.status}
    if item.status == "failed":
        result["error"] = {"type": item.error_type, "message": item.error_message}
    if item.status == "completed":
        result["images"], result["videos"] = _output_names(item.session.results)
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
