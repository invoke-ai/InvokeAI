"""Submission receipt tools for MCP clients."""

import asyncio
import hashlib
import json
import math
import secrets
from collections.abc import Mapping
from fractions import Fraction
from functools import cache
from math import gcd
from typing import Annotated, Any

from fastapi import HTTPException
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.invocations.baseinvocation import Classification, InvocationRegistry
from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
from invokeai.app.invocations.fields import WithBoard
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.session_queue.session_queue_common import (
    DEFAULT_QUEUE_ID,
    Batch,
    EnqueueBatchReceipt,
    EnqueueBatchResult,
    EnqueueIdempotencyConflictError,
    EnqueueReceiptLimitError,
    TooManySessionsError,
)
from invokeai.app.services.shared.workflow_graph_builder import build_graph_from_workflow
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
from invokeai.app.util.misc import SEED_MAX
from invokeai.mcp.auth import require_mcp_user
from invokeai.mcp.catalog import (
    WorkflowRevision,
    _check_media_inputs,
    _model_inputs,
    _schema_value_matches,
    _workflow_parameters,
    _workflow_seed_parameters,
    require_workflow_revision,
    writable_board,
)
from invokeai.mcp.model_inputs import ModelInputs

_ACCEPTED_SEED_MODES = frozenset({"fixed", "random"})
_RECEIPT_LIMIT_TOOL_ERROR = (
    "Submission receipt capacity is full. After recording an accepted response, call acknowledge_submission for its "
    "key, then retry. If the limit persists, acknowledged receipts may count toward capacity until their seven-day "
    "retention expires."
)


def _request_fingerprint(workflow_id: str, revision: str, parameters: Mapping[str, Any]) -> str:
    try:
        canonical_request = json.dumps(
            {"workflow_id": workflow_id, "revision": revision, "parameters": parameters},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        return hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
    except (TypeError, ValueError) as error:
        raise ToolError("parameters must contain only finite JSON values and valid Unicode") from error


def _random_seed(schema: Mapping[str, Any]) -> int:
    if "const" in schema:
        constant = schema["const"]
        if isinstance(constant, int) and not isinstance(constant, bool) and _schema_value_matches(schema, constant, {}):
            return constant
        raise ToolError("Random seed mode has no valid seed values")
    enum = schema.get("enum")
    if isinstance(enum, list):
        allowed = [value for value in enum if isinstance(value, int) and not isinstance(value, bool)]
        allowed = [value for value in allowed if _schema_value_matches(schema, value, {})]
        if not allowed:
            raise ToolError("Random seed mode has no valid seed values")
        return allowed[secrets.randbelow(len(allowed))]

    minimum = schema.get("minimum", 0)
    maximum = schema.get("maximum", SEED_MAX)
    lower = max(0, math.ceil(minimum) if isinstance(minimum, (int, float)) else 0)
    upper = min(SEED_MAX, math.floor(maximum) if isinstance(maximum, (int, float)) else SEED_MAX)
    exclusive_minimum = schema.get("exclusiveMinimum")
    exclusive_maximum = schema.get("exclusiveMaximum")
    if isinstance(exclusive_minimum, (int, float)):
        lower = max(lower, math.floor(exclusive_minimum) + 1)
    if isinstance(exclusive_maximum, (int, float)):
        upper = min(upper, math.ceil(exclusive_maximum) - 1)

    multiple_of = schema.get("multipleOf", 1)
    if not isinstance(multiple_of, (int, float)) or multiple_of <= 0:
        raise ToolError("Random seed mode has no valid seed values")
    fraction = Fraction(str(multiple_of))
    step = fraction.numerator // gcd(fraction.numerator, fraction.denominator)
    first = ((lower + step - 1) // step) * step
    count = (upper - first) // step + 1
    if count <= 0:
        raise ToolError("Random seed mode has no valid seed values")
    seed = first + secrets.randbelow(count) * step
    if not _schema_value_matches(schema, seed, {}):
        raise ToolError("Random seed mode has no valid seed values")
    return seed


def _reject_unsupported_nodes(workflow: WorkflowWithoutID) -> None:
    for node in workflow.nodes:
        if node.get("type") != "invocation":
            continue
        data = node.get("data")
        node_type = data.get("type") if isinstance(data, Mapping) else None
        if not isinstance(node_type, str):
            continue
        invocation_class = InvocationRegistry.get_invocation_for_type(node_type)
        if (
            invocation_class is not None
            and invocation_class.UIConfig.category == "batch"
            and invocation_class.UIConfig.classification == Classification.Special
        ):
            raise ToolError("Batch and generator nodes are not supported by submit_workflow")


def _apply_parameters(
    workflow: WorkflowWithoutID, parameters: Mapping[str, Any]
) -> tuple[ModelInputs, list[dict[str, Any]]]:
    models = _model_inputs(workflow)
    described_parameters = _workflow_parameters(workflow, models)
    by_name = {parameter["name"]: parameter for parameter in described_parameters}
    unknown_parameters = parameters.keys() - by_name.keys()
    if unknown_parameters:
        raise ToolError(f"Unknown workflow parameter: {sorted(unknown_parameters)[0]}")

    model_values = models.resolve(described_parameters, parameters)
    all_parameters = dict(by_name)
    all_parameters.update((parameter["name"], parameter) for parameter in models.fields.values())
    for parameter in _workflow_seed_parameters(models):
        all_parameters.setdefault(parameter["name"], parameter)
    valid_defaults = {
        name: parameter["input_schema"]["default"]
        for name, parameter in all_parameters.items()
        if "default" in parameter["input_schema"]
        and _schema_value_matches(parameter["input_schema"], parameter["input_schema"]["default"], {})
    }
    for parameter in all_parameters.values():
        if "model_filters" in parameter or "media_kind" in parameter:
            continue
        mode = parameter.get("seed_mode", "fixed")
        if mode not in _ACCEPTED_SEED_MODES:
            raise ToolError("Increment and decrement seed modes are not supported by submit_workflow")
        if (
            parameter["name"] in by_name
            and parameter["required"]
            and parameter["name"] not in parameters
            and parameter["name"] not in valid_defaults
        ):
            raise ToolError(f"Missing required workflow parameter: {parameter['name']}")
        if parameter["name"] in parameters and not _schema_value_matches(
            parameter["input_schema"], parameters[parameter["name"]], {}
        ):
            raise ToolError(f"Invalid value for workflow parameter: {parameter['name']}")

    nodes_by_id = {node["id"]: node for node in workflow.nodes if isinstance(node.get("id"), str)}
    for parameter in all_parameters.values():
        name = parameter["name"]
        seed_mode = parameter.get("seed_mode")
        if name in model_values:
            value = model_values[name]
        elif name in parameters:
            value = parameters[name]
        elif seed_mode == "random":
            value = _random_seed(parameter["input_schema"])
        elif name in valid_defaults:
            value = valid_defaults[name]
        else:
            continue

        node = nodes_by_id[parameter["node_id"]]
        data = node["data"]
        if not isinstance(data, dict):
            raise ToolError("Workflow parameter target is invalid")
        inputs = data.setdefault("inputs", {})
        if not isinstance(inputs, dict):
            raise ToolError("Workflow parameter target is invalid")
        instance = inputs.get(parameter["field_name"])
        if not isinstance(instance, dict):
            instance = {}
            inputs[parameter["field_name"]] = instance
        instance["value"] = value
    return models, described_parameters


def _prepare_submission(
    token: TokenData,
    workflow_id: str,
    revision: str,
    parameters: Mapping[str, Any],
    idempotency_key: str,
) -> tuple[str, EnqueueBatchReceipt | Batch]:
    request_fingerprint = _request_fingerprint(workflow_id, revision, parameters)
    services = ApiDependencies.invoker.services
    try:
        receipt = services.session_queue.get_enqueue_receipt(
            queue_id=DEFAULT_QUEUE_ID,
            idempotency_key=idempotency_key,
            user_id=token.user_id,
            request_fingerprint=request_fingerprint,
        )
    except EnqueueIdempotencyConflictError as error:
        raise ToolError("This idempotency key was already used for a different request") from error
    if receipt is not None:
        return request_fingerprint, receipt

    try:
        stored = require_workflow_revision(workflow_id, revision)
        workflow = WorkflowWithoutID.model_validate(stored.model_dump(exclude={"id"}))
        _reject_unsupported_nodes(workflow)
        models, exposed = _apply_parameters(workflow, parameters)
        _check_media_inputs(models, exposed, token, parameters)
        graph = build_graph_from_workflow(workflow.model_dump(mode="python"), workflow_mode="root")
        if not graph.nodes or len(graph.nodes) != sum(node.get("type") == "invocation" for node in workflow.nodes):
            raise ValueError("Workflow compiled to an empty graph or dropped an invocation")
        graph.validate_self()
    except (ValueError, KeyError, TypeError) as error:
        raise ToolError("Workflow graph is invalid or cannot be submitted") from error

    @cache
    def can_write_board(board_id: str) -> bool:
        return writable_board(token, board_id) is not None

    # MCP has no auto-add board. Calls carry the Auto sentinel until the child graph is built.
    for node in graph.nodes.values():
        if isinstance(node, WithBoard) and node.board is not None and not can_write_board(node.board.board_id):
            node.board = None
        if isinstance(node, CallSavedWorkflowInvocation):
            for name, value in node.workflow_inputs.items():
                if not name.endswith("::board") or not isinstance(value, Mapping):
                    continue
                board_id = value.get("board_id")
                if isinstance(board_id, str) and not can_write_board(board_id):
                    node.workflow_inputs[name] = "auto"
                    # The runner skips obsolete literals only when they match the queued document.
                    models.nodes[node.id]["inputs"][name]["value"] = "auto"

    return request_fingerprint, Batch(
        graph=graph,
        workflow=workflow,
        runs=1,
        data=None,
        idempotency_key=idempotency_key,
    )


def _accepted(batch_id: str, item_ids: list[int], requested: int, enqueued: int) -> dict[str, Any]:
    return {
        "status": "accepted",
        "batch_id": batch_id,
        "item_ids": item_ids,
        "requested": requested,
        "enqueued": enqueued,
    }


async def submit_workflow(
    ctx: Context[Any, Request],
    workflow_id: Annotated[str, Field(min_length=1, description="The workflow to submit.")],
    revision: WorkflowRevision,
    parameters: Annotated[
        dict[str, Any], Field(description="Values keyed by the exact parameter names returned by describe_workflow.")
    ],
    idempotency_key: Annotated[
        str,
        Field(
            min_length=1,
            max_length=255,
            description="Use a new key for each run. Reuse it only to retry the identical request.",
        ),
    ],
) -> dict[str, Any]:
    """Submit one run of a public or built-in workflow.

    Review describe_workflow first. Board viewers may see outputs. Workflows that call external providers
    may send prompts and images to those providers and incur charges.
    Record the accepted batch and item IDs, then immediately call acknowledge_submission with the same key.
    """
    token = require_mcp_user(ctx)
    if not isinstance(revision, str):
        raise ToolError("Use the revision returned by describe_workflow")
    if not isinstance(parameters, Mapping) or any(not isinstance(key, str) for key in parameters):
        raise ToolError("parameters must be an object with string keys")
    try:
        request_fingerprint, prepared = await asyncio.to_thread(
            _prepare_submission, token, workflow_id, revision, parameters, idempotency_key
        )
    except ToolError:
        raise
    except EnqueueReceiptLimitError as error:
        raise ToolError(_RECEIPT_LIMIT_TOOL_ERROR) from error
    except (EnqueueIdempotencyConflictError, TooManySessionsError) as error:
        raise ToolError("The queue cannot accept this submission right now; retry later") from error

    if isinstance(prepared, EnqueueBatchReceipt):
        return _accepted(prepared.batch_id, prepared.item_ids, prepared.requested, prepared.enqueued)

    try:
        await asyncio.to_thread(assert_image_move_maintenance_inactive)
    except HTTPException as error:
        if error.status_code == 409:
            raise ToolError("Image storage maintenance is active") from error
        raise

    try:
        result: EnqueueBatchResult = await ApiDependencies.invoker.services.session_queue.enqueue_batch(
            DEFAULT_QUEUE_ID,
            prepared,
            prepend=False,
            user_id=token.user_id,
            request_fingerprint=request_fingerprint,
        )
    except EnqueueIdempotencyConflictError as error:
        raise ToolError("This idempotency key was already used for a different request") from error
    except EnqueueReceiptLimitError as error:
        raise ToolError(_RECEIPT_LIMIT_TOOL_ERROR) from error
    except TooManySessionsError as error:
        raise ToolError("The queue cannot accept this submission right now; retry later") from error
    if result.enqueued == 0:
        raise ToolError("The queue is full; retry this request later")
    return _accepted(result.batch.batch_id, result.item_ids, result.requested, result.enqueued)


def acknowledge_submission(
    ctx: Context[Any, Request],
    idempotency_key: Annotated[
        str, Field(min_length=1, max_length=255, description="The key used in the accepted submit_workflow request.")
    ],
) -> dict[str, str]:
    """Acknowledge a submission immediately after recording its accepted batch and item IDs. Do not wait for results."""
    token = require_mcp_user(ctx)
    ApiDependencies.invoker.services.session_queue.acknowledge_enqueue(
        queue_id=DEFAULT_QUEUE_ID,
        idempotency_key=idempotency_key,
        user_id=token.user_id,
    )
    return {"status": "acknowledged"}
