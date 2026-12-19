import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from pydantic import ValidationError
from sqlalchemy import insert, select

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_queue.session_queue_common import (
    DEFAULT_QUEUE_ID,
    Batch,
    EnqueueBatchResult,
    TooManySessionsError,
)
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.session_queue import session_queue_enqueue_receipts
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.graph import Graph
from invokeai.app.services.workflow_records.workflow_records_common import (
    Workflow,
    WorkflowCategory,
    WorkflowMeta,
    WorkflowRecordDTO,
    WorkflowWithoutID,
)
from invokeai.mcp.auth import MCP_USER_SCOPE_KEY
from tests.fixtures.database import capture_statements

_WORKFLOW_ID = "3fc66a9c-b113-4224-bd38-72ac01edf4a4"


def _ctx(user_id: str, *, is_admin: bool = False) -> Any:
    token = TokenData(user_id=user_id, email=f"{user_id}@mcp.test", is_admin=is_admin)
    return SimpleNamespace(
        request_context=SimpleNamespace(request=SimpleNamespace(scope={"state": {MCP_USER_SCOPE_KEY: token}}))
    )


def _workflow_node(node_id: str, node_type: str, inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": node_id,
        "type": "invocation",
        "position": {"x": 0, "y": 0},
        "data": {
            "id": node_id,
            "type": node_type,
            "version": "1.0.0",
            "nodePack": "invokeai",
            "label": "",
            "notes": "",
            "isOpen": True,
            "isIntermediate": False,
            "useCache": True,
            "dynamicInputTemplates": {},
            "inputs": inputs,
        },
    }


def _submission_workflow(
    *,
    nodes: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    exposed_fields: list[dict[str, str]] | None = None,
    category: WorkflowCategory = WorkflowCategory.User,
    form: dict[str, Any] | None = None,
) -> WorkflowWithoutID:
    return WorkflowWithoutID(
        name="Submission workflow",
        author="",
        description="",
        version="1.0.0",
        contact="",
        tags="",
        notes="",
        exposedFields=exposed_fields or [],
        meta=WorkflowMeta(version="3.0.0", category=category),
        nodes=nodes or [_workflow_node("add-1", "add", {"a": {"value": 2}, "b": {"value": 3}})],
        edges=edges or [],
        form=form,
    )


def _seed_workflow(seed_mode: str | None, seed: int = 42, *, exposed: bool = True) -> WorkflowWithoutID:
    seed_input = {"value": seed, **({"seedMode": seed_mode} if seed_mode is not None else {})}
    return _submission_workflow(
        nodes=[_workflow_node("noise-1", "noise", {"seed": seed_input})],
        exposed_fields=[{"nodeId": "noise-1", "fieldName": "seed"}] if exposed else [],
    )


def _narrowed_seed_form() -> dict[str, Any]:
    return {
        "rootElementId": "root",
        "elements": {
            "root": {"id": "root", "type": "container", "data": {"children": ["seed"]}},
            "seed": {
                "id": "seed",
                "type": "node-field",
                "data": {
                    "fieldIdentifier": {"nodeId": "noise-1", "fieldName": "seed"},
                    "settings": {"type": "integer-field-config", "component": "number-input", "min": 10},
                },
            },
        },
    }


@pytest.fixture
def mock_sqlite_database(database: Database) -> Database:
    """Use the same migrated database for the queue, workflow library and board services."""
    return database


@pytest.fixture
def services(mock_services: InvocationServices, monkeypatch: pytest.MonkeyPatch) -> InvocationServices:
    database = mock_services.database
    with database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [
                {"user_id": user, "email": f"{user}@mcp.test", "password_hash": "test"}
                for user in ("workflow-owner", "submission-owner", "submission-other")
            ],
        )
    invoker = cast(Invoker, SimpleNamespace(services=mock_services))
    queue = SessionQueue(database)
    queue.start(invoker)
    mock_services.session_queue = queue
    monkeypatch.setattr(ApiDependencies, "invoker", invoker, raising=False)
    return mock_services


def _save_workflow(
    services: InvocationServices,
    workflow: WorkflowWithoutID | None = None,
    *,
    user_id: str = "workflow-owner",
    is_public: bool = True,
) -> WorkflowRecordDTO:
    return services.workflow_records.create(
        workflow or _submission_workflow(), user_id=user_id, is_public=is_public, workflow_id=_WORKFLOW_ID
    )


def _queued_graph(services: InvocationServices) -> Graph:
    [item] = services.session_queue.list_all_queue_items(DEFAULT_QUEUE_ID)
    return item.session.graph


def _assert_no_submission(services: InvocationServices, user_id: str = "submission-owner") -> None:
    queue = services.session_queue
    assert queue.get_queue_item_ids(DEFAULT_QUEUE_ID).item_ids == []
    assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "mcp-submit-key", user_id) is None


def _call_submit(
    *,
    ctx: Any | None = None,
    workflow_id: str = _WORKFLOW_ID,
    revision: int = 1,
    idempotency_key: str = "mcp-submit-key",
    parameters: dict[str, Any] | None = None,
) -> Any:
    from invokeai.mcp.submission import submit_workflow

    return asyncio.run(
        submit_workflow(
            ctx=ctx or _ctx("submission-owner"),
            workflow_id=workflow_id,
            revision=revision,
            idempotency_key=idempotency_key,
            parameters={} if parameters is None else parameters,
        )
    )


@pytest.fixture
def server_without_services(monkeypatch: pytest.MonkeyPatch) -> Any:
    from invokeai.mcp.server import create_mcp_server

    monkeypatch.delattr(ApiDependencies, "invoker", raising=False)
    return create_mcp_server()


@pytest.mark.timeout(15)
def test_submit_workflow_accepts_a_valid_request_through_registered_tool(services: InvocationServices) -> None:
    from invokeai.mcp.server import create_mcp_server

    _save_workflow(services)

    result = asyncio.run(
        create_mcp_server().call_tool(
            "submit_workflow",
            {
                "workflow_id": _WORKFLOW_ID,
                "revision": 1,
                "parameters": {},
                "idempotency_key": "mcp-submit-key",
            },
            context=_ctx("submission-owner"),
        )
    )

    accepted = result.structured_content
    queue = services.session_queue
    [item] = queue.list_all_queue_items(DEFAULT_QUEUE_ID)
    assert accepted == {
        "status": "accepted",
        "batch_id": item.batch_id,
        "item_ids": [item.item_id],
        "requested": 1,
        "enqueued": 1,
    }
    assert item.user_id == "submission-owner"
    assert item.priority == 0
    assert item.field_values == []
    assert item.workflow == _submission_workflow()
    receipt = queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "mcp-submit-key", "submission-owner")
    assert receipt is not None
    assert receipt.batch_id == item.batch_id
    assert receipt.item_ids == [item.item_id]


def test_described_schema_default_replaces_invalid_saved_value_when_omitted(
    services: InvocationServices,
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    workflow = _submission_workflow(
        nodes=[_workflow_node("noise-1", "noise", {"seed": {"value": -1}})],
        exposed_fields=[{"nodeId": "noise-1", "fieldName": "seed"}],
    )
    _save_workflow(services, workflow)

    description = describe_workflow(ctx=_ctx("submission-owner"), workflow_id=_WORKFLOW_ID)
    seed_parameter = description["parameters"][0]
    assert seed_parameter["input_schema"]["default"] == 0

    _call_submit()

    assert _queued_graph(services).nodes["noise-1"].seed == seed_parameter["input_schema"]["default"]


def test_submission_accepts_union_array_values_and_rejects_invalid_items(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.invocations.baseinvocation import InvocationRegistry
    from invokeai.app.invocations.flux.flux_denoise import FluxDenoiseInvocation
    from invokeai.mcp.submission import _apply_parameters

    monkeypatch.setattr(
        InvocationRegistry,
        "get_invocation_for_type",
        classmethod(lambda _cls, invocation_type: FluxDenoiseInvocation if invocation_type == "flux_denoise" else None),
    )
    workflow = _submission_workflow(
        nodes=[_workflow_node("denoise", "flux_denoise", {"cfg_scale": {"value": [2.0, 3.0]}})],
        exposed_fields=[{"nodeId": "denoise", "fieldName": "cfg_scale"}],
    )

    _apply_parameters(workflow, {})
    assert workflow.nodes[0]["data"]["inputs"]["cfg_scale"]["value"] == [2.0, 3.0]

    _apply_parameters(workflow, {"denoise::cfg_scale": [4.0, 5.0]})
    assert workflow.nodes[0]["data"]["inputs"]["cfg_scale"]["value"] == [4.0, 5.0]

    with pytest.raises(ToolError, match="Invalid value for workflow parameter: denoise::cfg_scale"):
        _apply_parameters(workflow, {"denoise::cfg_scale": [6.0, "invalid"]})

    assert workflow.nodes[0]["data"]["inputs"]["cfg_scale"]["value"] == [4.0, 5.0]


def test_omitted_narrowed_input_cannot_enqueue_invalid_saved_or_invocation_default(
    services: InvocationServices,
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    workflow = _submission_workflow(
        nodes=[_workflow_node("noise-1", "noise", {"seed": {"value": 5}})],
        form=_narrowed_seed_form(),
    )
    _save_workflow(services, workflow)
    description = describe_workflow(ctx=_ctx("submission-owner"), workflow_id=_WORKFLOW_ID)
    seed_parameter = description["parameters"][0]

    assert seed_parameter["input_schema"]["minimum"] == 10
    assert "default" not in seed_parameter["input_schema"]
    assert seed_parameter["required"] is True
    with pytest.raises(ToolError, match="Missing required workflow parameter: noise-1::seed"):
        _call_submit()
    _assert_no_submission(services)

    _call_submit(parameters={"noise-1::seed": 10})
    assert _queued_graph(services).nodes["noise-1"].seed == 10


def test_omitted_narrowed_random_seed_is_generated_once_and_replayed(
    services: InvocationServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.mcp import submission
    from invokeai.mcp.catalog import describe_workflow

    workflow = _submission_workflow(
        nodes=[_workflow_node("noise-1", "noise", {"seed": {"value": 5, "seedMode": "random"}})],
        form=_narrowed_seed_form(),
    )
    _save_workflow(services, workflow)
    draws: list[int] = []

    def draw_seed(upper: int) -> int:
        draws.append(upper)
        return 2

    monkeypatch.setattr(submission.secrets, "randbelow", draw_seed)
    description = describe_workflow(ctx=_ctx("submission-owner"), workflow_id=_WORKFLOW_ID)
    seed_parameter = description["parameters"][0]

    assert seed_parameter["input_schema"]["minimum"] == 10
    assert "default" not in seed_parameter["input_schema"]
    assert seed_parameter["required"] is False
    first = _call_submit()
    services.workflow_records.update_is_public(_WORKFLOW_ID, False)
    replay = _call_submit()

    assert first == replay
    assert _queued_graph(services).nodes["noise-1"].seed == 12
    assert draws == [4294967286]


def test_submit_resolves_public_workflow_output_boards_for_the_caller(services: InvocationServices) -> None:
    boards = services.board_records
    private = boards.save("Private", "workflow-owner").board_id
    shared = boards.save("Shared", "workflow-owner").board_id
    boards.update(shared, BoardChanges(general_access=GeneralAccess.Viewer))
    own = boards.save("Own", "submission-owner").board_id
    destinations = {"private": private, "shared": shared, "repeat": shared, "own": own, "missing": "deleted"}
    workflow = _submission_workflow(
        nodes=[
            _workflow_node(name, "blank_image", {"board": {"value": {"board_id": board_id}}})
            for name, board_id in destinations.items()
        ]
    )
    _save_workflow(services, workflow)
    queue = services.session_queue

    with capture_statements(services.database) as statements:
        accepted = _call_submit()
    [item] = queue.list_all_queue_items(DEFAULT_QUEUE_ID)
    nodes = item.session.graph.nodes
    assert nodes["private"].board is None
    assert nodes["shared"].board is nodes["repeat"].board is None
    assert nodes["own"].board.board_id == own
    assert nodes["missing"].board is None
    assert item.workflow == workflow
    assert services.workflow_records.get(_WORKFLOW_ID).workflow.nodes == workflow.nodes
    board_reads = [sql for sql, _ in statements if sql.startswith("SELECT") and "boards" in sql]
    assert 0 < len(board_reads) <= len(set(destinations.values()))

    boards.update(shared, BoardChanges(general_access=GeneralAccess.Contributor))
    with capture_statements(services.database) as replay_statements:
        assert _call_submit() == accepted
    assert not any("boards" in sql for sql, _ in replay_statements)
    assert _queued_graph(services).nodes["shared"].board is None

    new = _call_submit(idempotency_key="new-submission")
    new_nodes = queue.get_queue_item(new["item_ids"][0]).session.graph.nodes
    assert new_nodes["shared"].board.board_id == new_nodes["repeat"].board.board_id == shared

    admin = _call_submit(ctx=_ctx("system", is_admin=True))
    admin_nodes = queue.get_queue_item(admin["item_ids"][0]).session.graph.nodes
    assert admin_nodes["private"].board.board_id == private
    assert admin_nodes["missing"].board is None


def test_submit_preserves_saved_call_dynamic_literals_in_accepted_graph(services: InvocationServices) -> None:
    dynamic_input = "saved_workflow_input::child-prompt::value"
    child_board = "saved_workflow_input::child-image::board"
    workflow = _submission_workflow(
        nodes=[
            _workflow_node(
                "call-1",
                "call_saved_workflow",
                {
                    "workflow_id": {"value": "child-workflow"},
                    dynamic_input: {"value": "the stored prompt"},
                    child_board: {"value": {"board_id": "child-board"}},
                },
            )
        ]
    )
    _save_workflow(services, workflow)

    result = _call_submit()

    assert result["status"] == "accepted"
    assert _queued_graph(services).nodes["call-1"].workflow_inputs == {
        dynamic_input: "the stored prompt",
        child_board: {"board_id": "child-board"},
    }


def test_submit_rejects_explicit_saved_workflow_selector_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.invocations.baseinvocation import InvocationRegistry
    from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
    from invokeai.mcp.submission import _apply_parameters

    monkeypatch.setattr(
        InvocationRegistry,
        "get_invocation_for_type",
        classmethod(
            lambda _cls, invocation_type: CallSavedWorkflowInvocation
            if invocation_type == "call_saved_workflow"
            else None
        ),
    )
    workflow = _submission_workflow(
        nodes=[_workflow_node("call", "call_saved_workflow", {"workflow_id": {"value": "child-workflow"}})],
        exposed_fields=[{"nodeId": "call", "fieldName": "workflow_id"}],
    )

    with pytest.raises(ToolError, match="Unknown workflow parameter: call::workflow_id"):
        _apply_parameters(workflow, {"call::workflow_id": "another-child"})


@pytest.mark.parametrize(("form_step", "accepted", "rejected"), [(5, 64, 65), (16, 16, 8)])
def test_submit_applies_only_compatible_form_steps_to_union_numeric_inputs(
    monkeypatch: pytest.MonkeyPatch, form_step: int, accepted: int, rejected: int
) -> None:
    from invokeai.app.invocations.baseinvocation import InvocationRegistry
    from invokeai.app.invocations.crop_latents import CropLatentsCoreInvocation
    from invokeai.mcp.submission import _apply_parameters

    monkeypatch.setattr(
        InvocationRegistry,
        "get_invocation_for_type",
        classmethod(
            lambda _cls, invocation_type: CropLatentsCoreInvocation if invocation_type == "crop_latents" else None
        ),
    )
    workflow = _submission_workflow(
        nodes=[_workflow_node("crop", "crop_latents", {"width": {"value": 40}})],
        form={
            "rootElementId": "root",
            "elements": {
                "root": {"id": "root", "type": "container", "data": {"children": ["width"]}},
                "width": {
                    "id": "width",
                    "type": "node-field",
                    "data": {
                        "fieldIdentifier": {"nodeId": "crop", "fieldName": "width"},
                        "settings": {
                            "type": "integer-field-config",
                            "component": "number-input",
                            "step": form_step,
                        },
                    },
                },
            },
        },
    )

    with pytest.raises(ToolError, match="Invalid value for workflow parameter: crop::width"):
        _apply_parameters(workflow, {"crop::width": rejected})

    _apply_parameters(workflow, {"crop::width": accepted})
    assert workflow.nodes[0]["data"]["inputs"]["width"]["value"] == accepted


def test_submit_rejects_synthetic_null_for_required_input_any(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import BaseModel

    from invokeai.app.invocations.baseinvocation import InvocationRegistry
    from invokeai.app.invocations.fields import Input, InputField
    from invokeai.mcp.submission import _apply_parameters

    class _InputAnyInvocation(BaseModel):
        required: int | None = InputField(input=Input.Any)
        optional: str | None = InputField(default=None, input=Input.Any)
        union: int | str = InputField(default=1, input=Input.Any)

    monkeypatch.setattr(
        InvocationRegistry,
        "get_invocation_for_type",
        classmethod(lambda _cls, invocation_type: _InputAnyInvocation if invocation_type == "input_any" else None),
    )
    workflow = _submission_workflow(
        nodes=[
            _workflow_node(
                "node",
                "input_any",
                {"required": {"value": None}, "optional": {"value": None}, "union": {"value": 1}},
            )
        ],
        exposed_fields=[
            {"nodeId": "node", "fieldName": "required"},
            {"nodeId": "node", "fieldName": "optional"},
            {"nodeId": "node", "fieldName": "union"},
        ],
    )

    with pytest.raises(ToolError, match="Missing required workflow parameter: node::required"):
        _apply_parameters(workflow, {})

    with pytest.raises(ToolError, match="Invalid value for workflow parameter: node::required"):
        _apply_parameters(workflow, {"node::required": None})

    _apply_parameters(workflow, {"node::required": 2, "node::optional": None, "node::union": "text"})
    assert workflow.nodes[0]["data"]["inputs"]["required"]["value"] == 2
    assert workflow.nodes[0]["data"]["inputs"]["optional"]["value"] is None
    assert workflow.nodes[0]["data"]["inputs"]["union"]["value"] == "text"


def test_submit_workflow_schema_requires_identity_revision_and_bounded_key(server_without_services: Any) -> None:
    tool = next(tool for tool in asyncio.run(server_without_services.list_tools()) if tool.name == "submit_workflow")
    schema = tool.input_schema
    properties = schema["properties"]

    assert {"workflow_id", "revision", "parameters", "idempotency_key"}.issubset(schema["required"])
    assert properties["revision"]["type"] == "integer"
    assert properties["revision"]["exclusiveMinimum"] == 0
    assert properties["parameters"]["type"] == "object"
    assert properties["idempotency_key"]["minLength"] == 1
    assert properties["idempotency_key"]["maxLength"] == 255


@pytest.mark.parametrize("revision", [True, 0, -1])
def test_submit_workflow_schema_rejects_bool_and_nonpositive_revision(
    server_without_services: Any, revision: Any
) -> None:
    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            server_without_services.call_tool(
                "submit_workflow",
                {
                    "workflow_id": _WORKFLOW_ID,
                    "revision": revision,
                    "parameters": {},
                    "idempotency_key": "submission-key",
                },
                context=_ctx("submission-owner"),
            )
        )
    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"add-1::b": 4}, "Unknown workflow parameter"),
        ({"add-1::a": True}, "Invalid value for workflow parameter"),
    ],
)
def test_submit_workflow_rejects_unknown_or_invalid_exposed_parameters_before_enqueue(
    services: InvocationServices, parameters: dict[str, Any], message: str
) -> None:
    workflow = _submission_workflow(exposed_fields=[{"nodeId": "add-1", "fieldName": "a"}])
    _save_workflow(services, workflow)

    with pytest.raises(ToolError, match=message):
        _call_submit(parameters=parameters)

    _assert_no_submission(services)


def test_submit_workflow_replays_reordered_parameters_after_edit_and_unpublish(
    services: InvocationServices,
) -> None:
    workflow = _submission_workflow(
        exposed_fields=[{"nodeId": "add-1", "fieldName": "a"}, {"nodeId": "add-1", "fieldName": "b"}]
    )
    record = _save_workflow(services, workflow)
    first = _call_submit(parameters={"add-1::a": 6, "add-1::b": 7})
    records = services.workflow_records
    assert records.get(_WORKFLOW_ID).workflow.nodes == workflow.nodes
    records.update(record.workflow.model_copy(update={"name": "Edited"}))
    records.update_is_public(_WORKFLOW_ID, False)

    with capture_statements(services.database) as statements:
        replay = _call_submit(parameters={"add-1::b": 7, "add-1::a": 6})

    assert replay == first
    assert not any("workflow_library" in sql for sql, _ in statements)
    added = _queued_graph(services).nodes["add-1"]
    assert (added.a, added.b) == (6, 7)
    with pytest.raises(ToolError, match="not available"):
        _call_submit(idempotency_key="new-key")


def test_submit_remains_accepted_if_workflow_is_unpublished_after_authorized_read(
    services: InvocationServices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_workflow(services)
    queue = services.session_queue
    enqueue_batch = queue.enqueue_batch

    async def unpublish_then_enqueue(*args: Any, **kwargs: Any) -> EnqueueBatchResult:
        services.workflow_records.update_is_public(_WORKFLOW_ID, False)
        return await enqueue_batch(*args, **kwargs)

    monkeypatch.setattr(queue, "enqueue_batch", unpublish_then_enqueue)
    result = _call_submit()

    assert result["status"] == "accepted"
    assert not services.workflow_records.get(_WORKFLOW_ID).is_public
    assert queue.get_queue_item_ids(DEFAULT_QUEUE_ID).item_ids == result["item_ids"]


def test_image_move_maintenance_blocks_new_submissions_but_allows_replay(
    services: InvocationServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_workflow(services)
    first = _call_submit()
    monkeypatch.setattr(services, "image_moves", SimpleNamespace(is_maintenance_active=lambda: True))

    with pytest.raises(ToolError, match="Image storage maintenance is active"):
        _call_submit(idempotency_key="new-key")
    assert _call_submit() == first
    queue = services.session_queue
    assert queue.get_queue_item_ids(DEFAULT_QUEUE_ID).item_ids == first["item_ids"]
    assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "new-key", "submission-owner") is None


@pytest.mark.parametrize(
    ("value", "message"),
    [(float("nan"), "finite JSON values"), ("\ud800", "valid Unicode")],
    ids=["nonfinite", "invalid-unicode"],
)
def test_submit_workflow_rejects_invalid_parameters_before_receipt_lookup(
    monkeypatch: pytest.MonkeyPatch, value: Any, message: str
) -> None:
    monkeypatch.delattr(ApiDependencies, "invoker", raising=False)
    with pytest.raises(ToolError, match=message):
        _call_submit(parameters={"add-1::a": value})


def test_submit_workflow_rejects_invalid_unicode_in_idempotency_key_before_receipt_lookup(
    server_without_services: Any,
) -> None:
    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            server_without_services.call_tool(
                "submit_workflow",
                {
                    "workflow_id": _WORKFLOW_ID,
                    "revision": 1,
                    "parameters": {},
                    "idempotency_key": "\ud800",
                },
                context=_ctx("submission-owner"),
            )
        )

    assert not isinstance(exc_info.value, UnexpectedToolError)


@pytest.mark.parametrize(
    "changes",
    [{"parameters": {"add-1::a": 7}}, {"workflow_id": "missing-workflow"}, {"revision": 2}],
    ids=["parameter", "workflow", "revision"],
)
def test_submit_workflow_conflicting_key_fails_before_workflow_lookup(
    services: InvocationServices, changes: dict[str, Any]
) -> None:
    workflow = _submission_workflow(exposed_fields=[{"nodeId": "add-1", "fieldName": "a"}])
    _save_workflow(services, workflow)
    request = {"parameters": {"add-1::a": 6}}
    first = _call_submit(**request)
    services.workflow_records.update_is_public(_WORKFLOW_ID, False)

    with capture_statements(services.database) as statements:
        with pytest.raises(ToolError, match="different request"):
            _call_submit(**(request | changes))

    assert not any("workflow_library" in sql for sql, _ in statements)
    assert _call_submit(**request) == first
    assert _queued_graph(services).nodes["add-1"].a == 6


@pytest.mark.parametrize(
    ("request_user", "is_admin", "workflow_user"),
    [
        ("workflow-owner", False, "workflow-owner"),
        ("submission-other", True, "workflow-owner"),
        ("submission-owner", False, "system"),
    ],
)
def test_submit_workflow_denies_private_workflows_even_to_owner_or_admin(
    services: InvocationServices, request_user: str, is_admin: bool, workflow_user: str
) -> None:
    _save_workflow(services, is_public=False, user_id=workflow_user)

    with pytest.raises(ToolError, match="not available"):
        _call_submit(ctx=_ctx(request_user, is_admin=is_admin))

    _assert_no_submission(services, request_user)


def test_submit_workflow_allows_private_bundled_workflow(services: InvocationServices) -> None:
    workflow = Workflow(id="default_submission", **_submission_workflow(category=WorkflowCategory.Default).model_dump())
    services.database.queries.workflows.insert(
        workflow_id=workflow.id,
        workflow=workflow.model_dump_json(),
        name=workflow.name,
        user_id="system",
        is_public=False,
    )

    result = _call_submit(workflow_id=workflow.id)

    assert result["status"] == "accepted"
    assert services.session_queue.get_queue_item(result["item_ids"][0]).user_id == "submission-owner"


def test_submit_workflow_rejects_stale_revision_before_enqueue(services: InvocationServices) -> None:
    record = _save_workflow(services)
    updated = services.workflow_records.update(record.workflow.model_copy(update={"name": "Updated"}))

    with pytest.raises(ToolError, match="revision is stale"):
        _call_submit(revision=record.revision)

    _assert_no_submission(services)
    assert _call_submit(revision=updated.revision)["status"] == "accepted"


@pytest.mark.parametrize(
    ("node_type", "inputs"),
    [
        ("range", {"start": {"value": 1}, "stop": {"value": 4}, "step": {"value": 1}}),
        (
            "random_range",
            {"low": {"value": 1}, "high": {"value": 8}, "size": {"value": 2}, "seed": {"value": 5}},
        ),
    ],
)
def test_submit_workflow_accepts_collection_invocations_through_registered_tool(
    services: InvocationServices, node_type: str, inputs: dict[str, Any]
) -> None:
    from invokeai.mcp.server import create_mcp_server

    workflow = _submission_workflow(nodes=[_workflow_node(f"{node_type}-1", node_type, inputs)])
    _save_workflow(services, workflow)

    result = asyncio.run(
        create_mcp_server().call_tool(
            "submit_workflow",
            {
                "workflow_id": _WORKFLOW_ID,
                "revision": 1,
                "parameters": {},
                "idempotency_key": "mcp-collection-key",
            },
            context=_ctx("submission-owner"),
        )
    )

    accepted = result.structured_content
    [item] = services.session_queue.list_all_queue_items(DEFAULT_QUEUE_ID)
    assert accepted["status"] == "accepted"
    assert accepted["requested"] == accepted["enqueued"] == 1
    assert accepted["item_ids"] == [item.item_id]
    assert item.field_values == []
    assert set(item.session.graph.nodes) == {f"{node_type}-1"}
    assert item.session.graph.nodes[f"{node_type}-1"].get_type() == node_type


def test_submit_keeps_saved_lora_collections_but_rejects_caller_model_fields(
    services: InvocationServices,
) -> None:
    saved_loras = [
        {
            "lora": {"key": "saved-lora", "hash": "hash", "name": "Saved LoRA", "base": "flux3", "type": "lora"},
            "weight": 0.75,
        }
    ]
    workflow = _submission_workflow(
        nodes=[_workflow_node("lora-loader", "flux3_lora_collection_loader", {"loras": {"value": saved_loras}})],
        exposed_fields=[{"nodeId": "lora-loader", "fieldName": "loras"}],
    )
    _save_workflow(services, workflow)

    with pytest.raises(ToolError, match="Unknown workflow parameter: lora-loader::loras"):
        _call_submit(parameters={"lora-loader::loras": [{"lora": {"key": "caller-lora"}, "weight": 1.0}]})

    _assert_no_submission(services)

    _call_submit()

    accepted_graph = _queued_graph(services)
    assert accepted_graph.nodes["lora-loader"].loras[0].lora.key == "saved-lora"
    assert accepted_graph.nodes["lora-loader"].loras[0].weight == 0.75


@pytest.mark.parametrize(
    "node",
    [
        _workflow_node("image-batch-1", "image_batch", {}),
        _workflow_node(
            "string-generator-1",
            "string_generator",
            {"generator": {"value": {"type": "string_generator_dynamic_prompts_random", "input": "{a|b}"}}},
        ),
        _workflow_node(
            "image-generator-1",
            "image_generator",
            {"generator": {"value": {"type": "image_generator_images_from_board", "board_id": "board-id"}}},
        ),
    ],
    ids=["disconnected-special-batch", "dynamic-prompt-generator", "board-image-generator"],
)
def test_submit_workflow_rejects_batch_and_generator_nodes_before_enqueue(
    services: InvocationServices, node: dict[str, Any]
) -> None:
    _save_workflow(services, _submission_workflow(nodes=[node]))

    with pytest.raises(ToolError, match="Batch and generator nodes"):
        _call_submit()

    _assert_no_submission(services)


def test_submit_rejects_registered_async_batch_generators_even_when_disconnected(
    services: InvocationServices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invokeai.app.invocations.baseinvocation import Classification, InvocationRegistry

    async_generator = SimpleNamespace(UIConfig=SimpleNamespace(category="batch", classification=Classification.Special))
    monkeypatch.setattr(
        InvocationRegistry,
        "get_invocation_for_type",
        classmethod(lambda _cls, invocation_type: async_generator if invocation_type == "async_prompt" else None),
    )
    _save_workflow(
        services,
        _submission_workflow(nodes=[_workflow_node("async-generator", "async_prompt", {})]),
    )

    with pytest.raises(ToolError, match="Batch and generator nodes"):
        _call_submit()

    _assert_no_submission(services)


def test_submit_does_not_reject_registered_invocations_by_type_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.invocations.baseinvocation import Classification, InvocationRegistry
    from invokeai.mcp.submission import _reject_unsupported_nodes

    ordinary = SimpleNamespace(UIConfig=SimpleNamespace(category="math", classification=Classification.Stable))
    monkeypatch.setattr(
        InvocationRegistry,
        "get_invocation_for_type",
        classmethod(
            lambda _cls, invocation_type: ordinary if invocation_type in {"custom_batch", "custom_generator"} else None
        ),
    )

    _reject_unsupported_nodes(
        _submission_workflow(
            nodes=[
                _workflow_node("batch-named", "custom_batch", {}),
                _workflow_node("generator-named", "custom_generator", {}),
            ]
        )
    )


@pytest.mark.parametrize(
    ("output_handle", "expose_seed", "expected_error"),
    [
        ("out", True, None),
        ("stale", False, "Increment and decrement seed modes are not supported"),
    ],
    ids=["resolved", "stale-output-hidden-seed"],
)
def test_submit_uses_resolved_connector_edges_for_seed_policy(
    services: InvocationServices, output_handle: str, expose_seed: bool, expected_error: str | None
) -> None:
    workflow = _submission_workflow(
        nodes=[
            _workflow_node("seed-source", "integer", {"value": {"value": 81}}),
            {"id": "connector", "type": "connector", "data": {"id": "connector", "type": "connector"}},
            _workflow_node("noise-1", "noise", {"seed": {"value": 42, "seedMode": "increment"}}),
        ],
        edges=[
            {
                "id": "into-connector",
                "type": "default",
                "source": "seed-source",
                "sourceHandle": "value",
                "target": "connector",
                "targetHandle": "in",
            },
            {
                "id": "out-of-connector",
                "type": "default",
                "source": "connector",
                "sourceHandle": output_handle,
                "target": "noise-1",
                "targetHandle": "seed",
            },
        ],
        exposed_fields=[{"nodeId": "noise-1", "fieldName": "seed"}] if expose_seed else [],
    )
    _save_workflow(services, workflow)

    if expected_error is not None:
        with pytest.raises(ToolError, match=expected_error):
            _call_submit()

        _assert_no_submission(services)
        return

    _call_submit()

    graph = _queued_graph(services)
    assert [(edge.source.node_id, edge.destination.node_id, edge.destination.field) for edge in graph.edges] == [
        ("seed-source", "noise-1", "seed")
    ]


def test_submit_rejects_duplicate_noise_ids_with_hidden_advancing_seed_before_enqueue(
    services: InvocationServices,
) -> None:
    workflow = _submission_workflow(
        nodes=[
            _workflow_node("noise-1", "noise", {"seed": {"value": 42, "seedMode": "fixed"}}),
            _workflow_node("noise-1", "noise", {"seed": {"value": 43, "seedMode": "increment"}}),
        ]
    )
    _save_workflow(services, workflow)

    with pytest.raises(ToolError, match="Workflow graph is invalid"):
        _call_submit()

    _assert_no_submission(services)


@pytest.mark.parametrize("malformed_kind", ["workflow", "edge"], ids=["pydantic", "key-error"])
def test_submit_maps_malformed_stored_workflows_to_safe_tool_errors(
    services: InvocationServices, monkeypatch: pytest.MonkeyPatch, malformed_kind: str
) -> None:
    from invokeai.mcp.server import create_mcp_server

    workflow = _submission_workflow()
    if malformed_kind == "workflow":
        record = _save_workflow(services, workflow)
        malformed_workflow = workflow.model_dump(exclude={"id"})
        malformed_workflow["name"] = {"private": "stored-data"}
        malformed = SimpleNamespace(
            meta=workflow.meta,
            model_dump=lambda **_: malformed_workflow,
        )
        monkeypatch.setattr(
            services.workflow_records, "get", lambda _: record.model_copy(update={"workflow": malformed})
        )
    else:
        workflow.nodes = [
            _workflow_node("outer-target", "add", {"a": {"value": 1}, "b": {"value": 2}})
            | {"data": {**_workflow_node("inner-target", "add", {"a": {"value": 1}, "b": {"value": 2}})["data"]}}
        ]
        workflow.edges = [
            {
                "id": "edge-to-malformed-node",
                "type": "default",
                "source": "outer-target",
                "sourceHandle": "value",
                "target": "outer-target",
                "targetHandle": "a",
            }
        ]
        _save_workflow(services, workflow)

    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            create_mcp_server().call_tool(
                "submit_workflow",
                {
                    "workflow_id": _WORKFLOW_ID,
                    "revision": 1,
                    "parameters": {},
                    "idempotency_key": "mcp-submit-key",
                },
                context=_ctx("submission-owner"),
            )
        )

    assert "Workflow graph is invalid" in str(exc_info.value)
    assert not isinstance(exc_info.value, UnexpectedToolError)
    assert "private" not in str(exc_info.value)
    assert "stored-data" not in str(exc_info.value)
    _assert_no_submission(services)


@pytest.mark.parametrize(
    ("mode", "parameters", "expected_seed"),
    [
        (None, {}, 42),
        ("fixed", {"noise-1::seed": 73}, 73),
        ("random", {"noise-1::seed": 73}, 73),
    ],
)
def test_submit_workflow_uses_fixed_and_explicit_random_seed_values(
    services: InvocationServices,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
    parameters: dict[str, Any],
    expected_seed: int,
) -> None:
    from invokeai.mcp import submission

    _save_workflow(services, _seed_workflow(mode))
    monkeypatch.setattr(submission.secrets, "randbelow", lambda _: pytest.fail("Unexpected random seed draw"))
    _call_submit(parameters=parameters)

    assert _queued_graph(services).nodes["noise-1"].seed == expected_seed


@pytest.mark.parametrize("exposed", [True, False], ids=["exposed", "hidden"])
def test_submit_workflow_draws_random_seed_once_and_replays_without_redrawing(
    services: InvocationServices,
    monkeypatch: pytest.MonkeyPatch,
    exposed: bool,
) -> None:
    from invokeai.mcp import submission

    _save_workflow(services, _seed_workflow("random", exposed=exposed))
    draws: list[int] = []

    def draw_seed(upper: int) -> int:
        draws.append(upper)
        return 123456

    monkeypatch.setattr(submission.secrets, "randbelow", draw_seed)
    first = _call_submit()
    services.workflow_records.update_is_public(_WORKFLOW_ID, False)
    replay = _call_submit()

    assert first == replay
    assert _queued_graph(services).nodes["noise-1"].seed == 123456
    assert draws == [4294967296]
    stored = services.workflow_records.get(_WORKFLOW_ID).workflow
    assert stored.nodes[0]["data"]["inputs"]["seed"]["value"] == 42


def test_submit_workflow_keeps_connected_seed_graph_driven(services: InvocationServices) -> None:
    workflow = _submission_workflow(
        nodes=[
            _workflow_node("seed-source", "integer", {"value": {"value": 81}}),
            _workflow_node("noise-1", "noise", {"seed": {"value": 42, "seedMode": "increment"}}),
        ],
        edges=[
            {
                "id": "seed-edge",
                "type": "default",
                "source": "seed-source",
                "sourceHandle": "value",
                "target": "noise-1",
                "targetHandle": "seed",
            }
        ],
        exposed_fields=[{"nodeId": "noise-1", "fieldName": "seed"}],
    )
    _save_workflow(services, workflow)

    with pytest.raises(ToolError, match="Unknown workflow parameter"):
        _call_submit(parameters={"noise-1::seed": 17})

    _call_submit()

    graph = _queued_graph(services)
    assert [(edge.source.node_id, edge.destination.node_id, edge.destination.field) for edge in graph.edges] == [
        ("seed-source", "noise-1", "seed")
    ]


@pytest.mark.parametrize(
    ("mode", "parameters"),
    [
        ("increment", {}),
        ("decrement", {}),
        ("increment", {"noise-1::seed": 3}),
        ("decrement", {"noise-1::seed": 3}),
    ],
)
def test_submit_workflow_rejects_advancing_seed_modes_before_enqueue(
    services: InvocationServices, mode: str, parameters: dict[str, Any]
) -> None:
    _save_workflow(services, _seed_workflow(mode))

    with pytest.raises(ToolError, match="Increment and decrement seed modes"):
        _call_submit(parameters=parameters)

    _assert_no_submission(services)


def test_submit_workflow_rejects_advancing_seed_mode_when_seed_is_not_exposed(
    services: InvocationServices,
) -> None:
    _save_workflow(services, _seed_workflow("increment", exposed=False))

    with pytest.raises(ToolError, match="Increment and decrement seed modes"):
        _call_submit()

    _assert_no_submission(services)


def test_submit_workflow_leaves_zero_item_queue_admission_retryable(services: InvocationServices) -> None:
    _save_workflow(services)
    services.configuration.max_queue_size = 1
    queue = services.session_queue
    first = _call_submit(idempotency_key="fill-queue")

    for _ in range(2):
        with pytest.raises(ToolError, match="queue is full; retry"):
            _call_submit()
        assert queue.get_queue_item_ids(DEFAULT_QUEUE_ID).item_ids == first["item_ids"]
        assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "mcp-submit-key", "submission-owner") is None

    queue.complete_queue_item(first["item_ids"][0])
    accepted = _call_submit()
    assert accepted["status"] == "accepted"
    assert accepted["item_ids"] != first["item_ids"]
    assert _call_submit() == accepted
    assert queue.get_queue_item(accepted["item_ids"][0]).status == "pending"


def test_submit_workflow_translates_queue_admission_errors_safely(
    services: InvocationServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_workflow(services)

    async def refuse_batch(*args: Any, **kwargs: Any) -> None:
        raise TooManySessionsError("private queue limit detail")

    monkeypatch.setattr(services.session_queue, "enqueue_batch", refuse_batch)
    with pytest.raises(ToolError, match="queue cannot accept this submission") as exc_info:
        _call_submit()

    assert not isinstance(exc_info.value, UnexpectedToolError)
    assert "private queue limit detail" not in str(exc_info.value)
    _assert_no_submission(services)


@pytest.mark.timeout(15)
def test_submit_workflow_receipts_are_caller_scoped(services: InvocationServices) -> None:
    _save_workflow(services)
    queue = services.session_queue
    first = _call_submit()
    other = _call_submit(ctx=_ctx("submission-other"))

    assert first["batch_id"] != other["batch_id"]
    assert first["item_ids"] != other["item_ids"]
    assert _call_submit() == first
    assert _call_submit(ctx=_ctx("submission-other")) == other
    assert len(queue.list_all_queue_items(DEFAULT_QUEUE_ID)) == 2
    for caller, accepted in (("submission-owner", first), ("submission-other", other)):
        receipt = queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "mcp-submit-key", caller)
        assert receipt is not None
        assert receipt.item_ids == accepted["item_ids"]
        assert queue.get_queue_item(receipt.item_ids[0]).user_id == caller


@pytest.mark.timeout(15)
def test_system_receipt_quota_recovers_after_explicit_acknowledgement(
    services: InvocationServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.mcp.server import create_mcp_server

    _save_workflow(services)
    queue = services.session_queue
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPTS_PER_OWNER", 1
    )
    ctx = _ctx("system", is_admin=True)
    first = _call_submit(ctx=ctx, idempotency_key="system-first")

    with pytest.raises(ToolError, match="Submission receipt capacity is full") as exc_info:
        _call_submit(ctx=ctx, idempotency_key="system-second")

    assert not isinstance(exc_info.value, UnexpectedToolError)
    assert "too many unacknowledged" not in str(exc_info.value).lower()
    assert "acknowledge_submission" in str(exc_info.value)
    assert "seven-day retention expires" in str(exc_info.value)
    assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "system-first", "system") is not None
    assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "system-second", "system") is None
    assert len(queue.list_all_queue_items(DEFAULT_QUEUE_ID)) == 1
    assert _call_submit(ctx=ctx, idempotency_key="system-first") == first

    acknowledgement = asyncio.run(
        create_mcp_server().call_tool(
            "acknowledge_submission",
            {"idempotency_key": "system-first"},
            context=ctx,
        )
    )
    assert acknowledgement.structured_content == {"status": "acknowledged"}
    assert _call_submit(ctx=ctx, idempotency_key="system-first") == first
    assert len(queue.list_all_queue_items(DEFAULT_QUEUE_ID)) == 1

    second = _call_submit(ctx=ctx, idempotency_key="system-second")

    assert second["status"] == "accepted"
    assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "system-first", "system") is not None
    assert queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "system-second", "system") is not None
    assert len(queue.list_all_queue_items(DEFAULT_QUEUE_ID)) == 2


def test_acknowledge_submission_schema_and_registered_tool_reject_invalid_keys(
    server_without_services: Any,
) -> None:
    tool = next(
        tool for tool in asyncio.run(server_without_services.list_tools()) if tool.name == "acknowledge_submission"
    )
    key_schema = tool.input_schema["properties"]["idempotency_key"]

    assert key_schema["minLength"] == 1
    assert key_schema["maxLength"] == 255

    for idempotency_key in ("", "x" * 256):
        with pytest.raises(ToolError) as exc_info:
            asyncio.run(
                server_without_services.call_tool(
                    "acknowledge_submission",
                    {"idempotency_key": idempotency_key},
                    context=_ctx("submission-owner"),
                )
            )
        assert not isinstance(exc_info.value, UnexpectedToolError)
        assert isinstance(exc_info.value.__cause__, ValidationError)


def test_acknowledge_submission_fails_closed_without_identity(server_without_services: Any) -> None:
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))

    with pytest.raises(UnexpectedToolError) as exc_info:
        asyncio.run(
            server_without_services.call_tool(
                "acknowledge_submission", {"idempotency_key": "submission-key"}, context=ctx
            )
        )

    assert isinstance(exc_info.value.__cause__, PermissionError)


def test_acknowledge_submission_rejects_invalid_unicode_key_before_queue_access(
    server_without_services: Any,
) -> None:
    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            server_without_services.call_tool(
                "acknowledge_submission",
                {"idempotency_key": "\ud800"},
                context=_ctx("submission-owner"),
            )
        )

    assert not isinstance(exc_info.value, UnexpectedToolError)


def test_acknowledge_submission_is_owner_scoped_and_idempotent(
    services: InvocationServices, database: Database
) -> None:
    from invokeai.mcp.submission import acknowledge_submission

    _save_workflow(services)
    queue = services.session_queue
    _call_submit(idempotency_key="submission-key")
    asyncio.run(
        queue.enqueue_batch(
            "other-queue",
            Batch(graph=Graph(), idempotency_key="submission-key"),
            prepend=False,
            user_id="submission-owner",
        )
    )

    assert acknowledge_submission(_ctx("submission-other"), "submission-key") == {"status": "acknowledged"}
    with database.begin(write=False) as conn:
        acknowledged_at = conn.execute(
            select(session_queue_enqueue_receipts.c.acknowledged_at).where(
                session_queue_enqueue_receipts.c.user_id == "submission-owner",
                session_queue_enqueue_receipts.c.queue_id == DEFAULT_QUEUE_ID,
                session_queue_enqueue_receipts.c.idempotency_key == "submission-key",
            )
        ).scalar_one()
    assert acknowledged_at is None

    assert acknowledge_submission(_ctx("submission-owner"), "submission-key") == {"status": "acknowledged"}
    assert acknowledge_submission(_ctx("submission-owner"), "submission-key") == {"status": "acknowledged"}
    with database.begin(write=False) as conn:
        receipts = conn.execute(
            select(session_queue_enqueue_receipts.c.queue_id, session_queue_enqueue_receipts.c.acknowledged_at).where(
                session_queue_enqueue_receipts.c.user_id == "submission-owner",
                session_queue_enqueue_receipts.c.idempotency_key == "submission-key",
            )
        ).all()
    acknowledged_by_queue = dict(receipts)
    assert acknowledged_by_queue[DEFAULT_QUEUE_ID] is not None
    assert acknowledged_by_queue["other-queue"] is None
