import asyncio
import logging
from pathlib import Path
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
from invokeai.app.services.model_records import ModelRecordServiceSQL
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
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.mcp.auth import MCP_USER_SCOPE_KEY
from invokeai.mcp.catalog import workflow_revision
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
    revision: str | None = None,
    idempotency_key: str = "mcp-submit-key",
    parameters: dict[str, Any] | None = None,
) -> Any:
    from invokeai.mcp.submission import submit_workflow

    if revision is None:
        revision = workflow_revision(ApiDependencies.invoker.services.workflow_records.get(workflow_id))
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

    record = _save_workflow(services)

    result = asyncio.run(
        create_mcp_server().call_tool(
            "submit_workflow",
            {
                "workflow_id": _WORKFLOW_ID,
                "revision": workflow_revision(record),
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


def test_wan_guidance_only_accepts_null_when_the_queue_preserves_it(services: InvocationServices) -> None:
    field = "guidance_scale_low_noise"
    workflow = _submission_workflow(
        nodes=[
            _workflow_node("video", "wan_video_denoise", {field: {"value": None}}),
            _workflow_node("image", "wan_denoise", {field: {"value": 1.0}}),
        ],
        exposed_fields=[{"nodeId": node, "fieldName": field} for node in ("video", "image")],
    )
    _save_workflow(services, workflow)

    with pytest.raises(ToolError, match="Invalid value for workflow parameter: video::guidance_scale_low_noise"):
        _call_submit(parameters={"video::guidance_scale_low_noise": None})
    _assert_no_submission(services)

    _call_submit(parameters={"image::guidance_scale_low_noise": None})
    [item] = services.session_queue.list_all_queue_items(DEFAULT_QUEUE_ID)
    assert item.workflow.nodes[0]["data"]["inputs"][field]["value"] == 4.0
    assert item.session.graph.nodes["video"].guidance_scale_low_noise == 4.0
    assert item.session.graph.nodes["image"].guidance_scale_low_noise is None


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
    first = _call_submit(revision=description["revision"])
    services.workflow_records.update_is_public(_WORKFLOW_ID, False)
    replay = _call_submit(revision=description["revision"])

    assert first == replay
    assert _queued_graph(services).nodes["noise-1"].seed == 12
    assert draws == [4294967286]


def test_submit_resolves_public_workflow_output_boards_for_the_caller(services: InvocationServices) -> None:
    from invokeai.mcp.catalog import describe_workflow

    boards = services.board_records
    private = boards.save("Private", "workflow-owner").board_id
    shared = boards.save("Shared", "workflow-owner").board_id
    boards.update(shared, BoardChanges(general_access=GeneralAccess.Contributor))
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
        description = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)
    board_reads = [sql for sql, _ in statements if sql.startswith("SELECT") and "boards" in sql]
    assert 0 < len(board_reads) <= len(set(destinations.values()))
    outputs = description["output_destinations"]
    assert len(outputs) == 3
    assert {"type": "auto"} in outputs
    assert {d["board_id"]: d["owned_by_other"] for d in outputs if d["type"] == "board"} == {shared: True, own: False}
    assert all(d["warning"] for d in outputs if d["type"] == "board")
    assert private not in str(description) and "deleted" not in str(description)
    assert description["parameters"] == []

    # A description grants no rights. A new submission checks the current permissions.
    boards.update(shared, BoardChanges(general_access=GeneralAccess.Viewer))
    with capture_statements(services.database) as statements:
        accepted = _call_submit(revision=description["revision"])
    assert shared not in str(describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID))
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
        assert _call_submit(revision=description["revision"]) == accepted
    assert not any("boards" in sql for sql, _ in replay_statements)
    assert _queued_graph(services).nodes["shared"].board is None

    new = _call_submit(idempotency_key="new-submission")
    new_nodes = queue.get_queue_item(new["item_ids"][0]).session.graph.nodes
    assert new_nodes["shared"].board.board_id == new_nodes["repeat"].board.board_id == shared

    admin_ctx = _ctx("system", is_admin=True)
    admin_outputs = describe_workflow(admin_ctx, _WORKFLOW_ID)["output_destinations"]
    assert any(d.get("board_id") == private and d["owned_by_other"] for d in admin_outputs)
    assert {"type": "auto"} in admin_outputs
    admin = _call_submit(ctx=admin_ctx)
    admin_nodes = queue.get_queue_item(admin["item_ids"][0]).session.graph.nodes
    assert admin_nodes["private"].board.board_id == private
    assert admin_nodes["missing"].board is None


def test_submit_resolves_only_explicit_saved_call_board_literals(services: InvocationServices) -> None:
    own = services.board_records.save("Own", "submission-owner").board_id
    private = services.board_records.save("Private", "workflow-owner").board_id
    connected = "saved_workflow_input::connected::board"
    inputs = {
        "workflow_id": {"value": "child-workflow"},
        "saved_workflow_input::child-prompt::value": {"value": "the stored prompt"},
        "saved_workflow_input::metadata::value": {"value": {"board_id": private}},
        "saved_workflow_input::child-image::board": {"value": {"board_id": own}},
        "saved_workflow_input::private::board": {"value": {"board_id": private}},
        "saved_workflow_input::missing::board": {"value": {"board_id": "deleted"}},
        "saved_workflow_input::auto::board": {"value": "auto"},
        "saved_workflow_input::none::board": {"value": "none"},
        connected: {"value": {"board_id": "unused"}},
    }
    workflow = _submission_workflow(
        nodes=[
            _workflow_node("call-1", "call_saved_workflow", inputs),
            _workflow_node("direct", "blank_image", {"board": {"value": {"board_id": private}}}),
            _workflow_node("source", "string", {"value": {"value": "none"}}),
        ],
        edges=_model_edges([("source", "value", "call-1", connected)]),
    )
    _save_workflow(services, workflow)

    with capture_statements(services.database) as statements:
        _call_submit()

    assert _queued_graph(services).nodes["call-1"].workflow_inputs == {
        "saved_workflow_input::child-prompt::value": "the stored prompt",
        "saved_workflow_input::metadata::value": {"board_id": private},
        "saved_workflow_input::child-image::board": {"board_id": own},
        "saved_workflow_input::private::board": "auto",
        "saved_workflow_input::missing::board": "auto",
        "saved_workflow_input::auto::board": "auto",
        "saved_workflow_input::none::board": "none",
    }
    assert services.workflow_records.get(_WORKFLOW_ID).workflow.nodes == workflow.nodes
    board_reads = [sql for sql, _ in statements if sql.startswith("SELECT") and "boards" in sql]
    assert len(board_reads) <= 3  # own, private, deleted


def test_submit_spawns_child_with_auto_in_place_of_inaccessible_board(services: InvocationServices) -> None:
    from threading import Event

    from invokeai.app.services.session_processor.session_processor_default import DefaultSessionRunner
    from tests.app.services.workflow_call_test_utils import _DummyStats

    services.configuration.multiuser = True
    services.performance_statistics = _DummyStats()
    private = services.board_records.save("Private", "workflow-owner").board_id
    child = services.workflow_records.create(
        _submission_workflow(
            nodes=[
                _workflow_node("image", "blank_image", {"board": {"value": {"board_id": private}}}),
                _workflow_node("return", "workflow_return", {}),
            ],
            exposed_fields=[{"nodeId": "image", "fieldName": "board"}],
        ),
        user_id="workflow-owner",
        is_public=True,
    )
    inputs = {
        "workflow_id": {"value": child.workflow.id},
        "saved_workflow_input::image::board": {"value": {"board_id": private}},
        "saved_workflow_input::removed::board": {"value": {"board_id": "deleted"}},
    }
    _save_workflow(services, _submission_workflow(nodes=[_workflow_node("call", "call_saved_workflow", inputs)]))
    _call_submit()

    parent = services.session_queue.dequeue()
    assert parent is not None
    invocation = parent.session.next()
    assert invocation is not None
    runner = DefaultSessionRunner()
    runner.start(services, Event())
    runner.run_node(invocation, parent)

    spawned = services.session_queue.dequeue()
    assert spawned is not None and spawned.parent_item_id == parent.item_id
    assert spawned.session.graph.nodes["image"].board is None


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
    assert properties["revision"]["type"] == "string"
    assert properties["revision"]["pattern"] == r"^[0-9a-f]{64}$"
    assert properties["parameters"]["type"] == "object"
    assert properties["idempotency_key"]["minLength"] == 1
    assert properties["idempotency_key"]["maxLength"] == 255


@pytest.mark.parametrize("revision", [True, 0, -1, 1, "1", "x" * 64])
def test_submit_workflow_schema_rejects_invalid_revision_tokens(server_without_services: Any, revision: Any) -> None:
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
    revision = workflow_revision(record)
    first = _call_submit(revision=revision, parameters={"add-1::a": 6, "add-1::b": 7})
    records = services.workflow_records
    assert records.get(_WORKFLOW_ID).workflow.nodes == workflow.nodes
    records.update(record.workflow.model_copy(update={"name": "Edited"}))
    records.update_is_public(_WORKFLOW_ID, False)

    with capture_statements(services.database) as statements:
        replay = _call_submit(revision=revision, parameters={"add-1::b": 7, "add-1::a": 6})

    assert replay == first
    assert not any("workflow_library" in sql for sql, _ in statements)
    added = _queued_graph(services).nodes["add-1"]
    assert (added.a, added.b) == (6, 7)
    with pytest.raises(ToolError, match="not available"):
        _call_submit(revision=revision, idempotency_key="new-key")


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
        _call_submit(revision="0" * 64, parameters={"add-1::a": value})


def test_submit_workflow_rejects_invalid_unicode_in_idempotency_key_before_receipt_lookup(
    server_without_services: Any,
) -> None:
    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            server_without_services.call_tool(
                "submit_workflow",
                {
                    "workflow_id": _WORKFLOW_ID,
                    "revision": "0" * 64,
                    "parameters": {},
                    "idempotency_key": "\ud800",
                },
                context=_ctx("submission-owner"),
            )
        )

    assert not isinstance(exc_info.value, UnexpectedToolError)


@pytest.mark.parametrize(
    "changes",
    [{"parameters": {"add-1::a": 7}}, {"workflow_id": "missing-workflow"}, {"revision": "0" * 64}],
    ids=["parameter", "workflow", "revision"],
)
def test_submit_workflow_conflicting_key_fails_before_workflow_lookup(
    services: InvocationServices, changes: dict[str, Any]
) -> None:
    workflow = _submission_workflow(exposed_fields=[{"nodeId": "add-1", "fieldName": "a"}])
    record = _save_workflow(services, workflow)
    request = {"revision": workflow_revision(record), "parameters": {"add-1::a": 6}}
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
    from invokeai.mcp.catalog import describe_workflow

    record = _save_workflow(services)
    ctx = _ctx("submission-owner")
    revision = describe_workflow(ctx, _WORKFLOW_ID)["revision"]
    services.workflow_records.update(record.workflow)

    with pytest.raises(ToolError, match="revision is stale"):
        _call_submit(revision=revision)

    _assert_no_submission(services)
    assert _call_submit(revision=describe_workflow(ctx, _WORKFLOW_ID)["revision"])["status"] == "accepted"


@pytest.mark.parametrize("change", ["hidden-input", "owner"])
def test_reused_workflow_id_requires_a_new_description_but_preserves_accepted_retries(
    services: InvocationServices, change: str
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    ctx = _ctx("submission-owner")
    workflow = _submission_workflow(exposed_fields=[{"nodeId": "add-1", "fieldName": "a"}])
    original = _save_workflow(services, workflow)
    revision = describe_workflow(ctx, _WORKFLOW_ID)["revision"]
    parameters = {"add-1::a": 8}
    accepted = _call_submit(revision=revision, parameters=parameters)
    services.workflow_records.delete(_WORKFLOW_ID)
    if change == "hidden-input":
        workflow.nodes[0]["data"]["inputs"]["b"]["value"] = 999
    owner = "submission-other" if change == "owner" else original.user_id
    replacement = _save_workflow(services, workflow, user_id=owner)
    assert original.revision == replacement.revision == 1

    with capture_statements(services.database) as statements:
        assert _call_submit(revision=revision, parameters=parameters) == accepted
    assert not any("workflow_library" in sql for sql, _ in statements)
    with pytest.raises(ToolError, match="revision is stale"):
        _call_submit(revision=revision, parameters=parameters, idempotency_key="fresh")
    current = describe_workflow(ctx, _WORKFLOW_ID)["revision"]
    with pytest.raises(ToolError, match="different request"):
        _call_submit(revision=current, parameters=parameters)
    assert _queued_graph(services).nodes["add-1"].b == 3
    assert services.session_queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "fresh", "submission-owner") is None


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
    record = _save_workflow(services, workflow)

    result = asyncio.run(
        create_mcp_server().call_tool(
            "submit_workflow",
            {
                "workflow_id": _WORKFLOW_ID,
                "revision": workflow_revision(record),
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


@pytest.fixture
def install_model(services: InvocationServices, tmp_path: Path) -> Any:
    store = ModelRecordServiceSQL(services.database, logging.getLogger(__name__))
    services.model_manager = SimpleNamespace(store=store)  # type: ignore[assignment]
    services.configuration.models_dir = tmp_path

    def install(key: str, base: str, kind: str = "main", format: str = "diffusers", **extra: Any) -> None:
        config = {
            "key": key,
            "name": key,
            "base": base,
            "type": kind,
            "format": format,
            "path": key,
            "source": "test/source",
            "source_type": "path",
            "file_size": 1,
            "hash": f"hash-{key}",
        }
        if kind == "main" and base in ("sd-1", "sd-2", "sdxl"):
            config.update(variant="normal", prediction_type="epsilon")
        store.add_model(ModelConfigFactory.from_dict(config | extra))
        (tmp_path / key).touch()

    return install


def test_submit_rebuilds_saved_lora_collection_and_rejects_raw_caller_records(
    services: InvocationServices,
    install_model: Any,
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    install_model("saved-lora", "flux3", "lora", "lycoris")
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

    [field] = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)["parameters"]
    assert field["input_schema"]["default"] == [{"key": "saved-lora", "weight": 0.75}]
    assert "Saved LoRA" not in str(field)
    with pytest.raises(ToolError, match="Invalid value for workflow parameter: lora-loader::loras"):
        _call_submit(parameters={"lora-loader::loras": [{"lora": {"key": "caller-lora"}, "weight": 1.0}]})

    _assert_no_submission(services)

    _call_submit()

    accepted_graph = _queued_graph(services)
    assert accepted_graph.nodes["lora-loader"].loras[0].lora.key == "saved-lora"
    assert accepted_graph.nodes["lora-loader"].loras[0].weight == 0.75
    assert accepted_graph.nodes["lora-loader"].loras[0].lora.hash == "hash-saved-lora"
    services.model_manager.store.del_model("saved-lora")
    with pytest.raises(ToolError, match="installed model"):
        _call_submit(idempotency_key="fresh")
    [missing] = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)["parameters"]
    assert missing["required"] and "default" not in missing["input_schema"]
    assert "saved-lora" not in str(missing)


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


@pytest.mark.parametrize("with_other_node", [False, True], ids=["only-invocation", "partial-graph"])
def test_submit_rejects_workflows_that_drop_an_exposed_invocation(
    services: InvocationServices, with_other_node: bool
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    node = _workflow_node("prompt", "string", {"value": {"value": "saved"}})
    del node["data"]["id"]
    nodes = [node]
    if with_other_node:
        nodes.append(_workflow_node("other", "integer", {}))
    workflow = _submission_workflow(nodes=nodes, exposed_fields=[{"nodeId": "prompt", "fieldName": "value"}])
    _save_workflow(services, workflow)
    [parameter] = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)["parameters"]

    with pytest.raises(ToolError, match="Workflow graph is invalid"):
        _call_submit(parameters={parameter["name"]: "override"})
    _assert_no_submission(services)


def test_submit_rejects_workflows_without_invocations(services: InvocationServices) -> None:
    _save_workflow(services, _submission_workflow(nodes=[{"id": "note", "type": "notes", "data": {"notes": "text"}}]))

    with pytest.raises(ToolError, match="Workflow graph is invalid"):
        _call_submit()
    _assert_no_submission(services)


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
        record = record.model_copy(update={"workflow": malformed})
        monkeypatch.setattr(services.workflow_records, "get", lambda _: record)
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
        record = _save_workflow(services, workflow)

    with pytest.raises(ToolError) as exc_info:
        asyncio.run(
            create_mcp_server().call_tool(
                "submit_workflow",
                {
                    "workflow_id": _WORKFLOW_ID,
                    "revision": workflow_revision(record),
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

    record = _save_workflow(services, _seed_workflow("random", exposed=exposed))
    revision = workflow_revision(record)
    draws: list[int] = []

    def draw_seed(upper: int) -> int:
        draws.append(upper)
        return 123456

    monkeypatch.setattr(submission.secrets, "randbelow", draw_seed)
    first = _call_submit(revision=revision)
    services.workflow_records.update_is_public(_WORKFLOW_ID, False)
    replay = _call_submit(revision=revision)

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


def test_bundled_lora_selection_preserves_order_and_rejects_missing_model(services: InvocationServices) -> None:
    from invokeai.mcp.catalog import describe_workflow

    services.workflow_records.start(ApiDependencies.invoker)
    workflow_id = "default_e71d153c-2089-43c7-bd2c-f61f37d4c1c1"
    description = describe_workflow(_ctx("submission-owner"), workflow_id)
    main, lora, weight = description["parameters"][:3]
    assert [main["field_name"], lora["field_name"], weight["field_name"]] == ["model", "lora", "weight"]
    assert main["model_filters"] == {"type": ["main"], "base": ["sd-1", "sd-2"]}
    assert lora["model_filters"] == {"type": ["lora"], "base": ["sd-1"]}
    assert description["missing_parameters"] == [main["name"], lora["name"]]
    with pytest.raises(ToolError, match="Missing required workflow parameter"):
        _call_submit(workflow_id=workflow_id)
    _assert_no_submission(services)


@pytest.mark.parametrize(
    ("workflow_id", "main_base", "additional"),
    [
        ("default_7dde3e36-d78f-4152-9eea-00ef9c8124ed", "sd-1", None),
        ("default_5e8b008d-c697-45d0-8883-085a954c6ace", "sdxl", "vae_model"),
        ("default_e71d153c-2089-43c7-bd2c-f61f37d4c1c1", "sd-1", "lora"),
    ],
    ids=["sd15", "sdxl", "sd15-lora"],
)
def test_bundled_model_selections_accept_only_compatible_records_and_replay_after_removal(
    services: InvocationServices, install_model: Any, workflow_id: str, main_base: str, additional: str | None
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    services.workflow_records.start(ApiDependencies.invoker)
    original = services.workflow_records.get(workflow_id)
    description = describe_workflow(_ctx("submission-owner"), workflow_id)
    fields = {parameter["field_name"]: parameter for parameter in description["parameters"]}
    main = fields["model"]
    install_model("local", main_base)
    parameters = {main["name"]: {"key": "local"}}
    if additional:
        slot = fields[additional]
        if additional == "lora":
            install_model("alternate", "sd-2")
            install_model("extra", "sd-1", "lora", "lycoris", name="Selected")
            install_model("wrong", "sdxl", "lora", "lycoris", name="Selected")
            parameters[fields["weight"]["name"]] = 0.65
            invalid = {main["name"]: {"key": "alternate"}, slot["name"]: {"key": "extra"}}
        else:
            install_model("extra", "sdxl", "vae", name="Selected")
            install_model("wrong", "sd-1", "vae", name="Selected")
            invalid = parameters | {slot["name"]: {"key": "wrong"}}
        with pytest.raises(ToolError, match="compatible installed model"):
            _call_submit(workflow_id=workflow_id, parameters=invalid)
        _assert_no_submission(services)
        parameters[slot["name"]] = {"name": "Selected"}
    first = _call_submit(workflow_id=workflow_id, parameters=parameters)
    assert first["status"] == "accepted"
    graph = _queued_graph(services)
    assert graph.nodes[main["node_id"]].model.hash == "hash-local"
    if additional:
        assert getattr(graph.nodes[slot["node_id"]], additional).key == "extra"
        if additional == "lora":
            assert graph.nodes[slot["node_id"]].weight == 0.65
    assert services.workflow_records.get(workflow_id).workflow == original.workflow
    services.model_manager.store.del_model("local")
    assert _call_submit(workflow_id=workflow_id, parameters=parameters) == first
    parameters[main["name"]] = {"key": "another"}
    with pytest.raises(ToolError, match="different request"):
        _call_submit(workflow_id=workflow_id, parameters=parameters)
    assert len(services.session_queue.list_all_queue_items(DEFAULT_QUEUE_ID)) == 1


def test_bundled_encoder_and_lora_collection_validate_shape_and_preserve_weights(
    services: InvocationServices, install_model: Any
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    services.workflow_records.start(ApiDependencies.invoker)
    workflow_id = "default_ltx2_t2v_lora_collection"
    description = describe_workflow(_ctx("submission-owner"), workflow_id)
    fields = {parameter["field_name"]: parameter for parameter in description["parameters"]}
    install_model("main", "ltx-2", variant="ltx2_dev", generation="2.5")
    install_model("encoder", "ltx-2", "gemma4_encoder", "gemma4_encoder", weight_file="encoder.safetensors")
    install_model("a", "ltx-2", "lora", "lycoris")
    install_model("b", "ltx-2", "lora", "lycoris")
    selected = {
        fields["model"]["name"]: {"key": "main"},
        fields["text_encoder_model"]["name"]: {"key": "encoder"},
    }
    loras = fields["loras"]
    for invalid in (
        {"key": "a"},
        {"key": "a", "weight": True},
        {"key": "b", "weight": "1"},
        {"key": "main", "weight": 1},
    ):
        with pytest.raises(ToolError, match="Invalid value"):
            _call_submit(workflow_id=workflow_id, parameters=selected | {loras["name"]: [invalid]})
    with pytest.raises(ToolError, match="at most 100"):
        _call_submit(workflow_id=workflow_id, parameters=selected | {loras["name"]: [{"key": "a", "weight": 1}] * 101})
    _assert_no_submission(services)
    values = [{"key": "b", "weight": 0.4}, {"name": "a", "weight": -0.1}]
    parameters = selected | {loras["name"]: values}
    _call_submit(workflow_id=workflow_id, parameters=parameters)
    queued = _queued_graph(services).nodes[loras["node_id"]]
    assert [(item.lora.key, item.weight) for item in queued.loras] == [("b", 0.4), ("a", -0.1)]
    values[0]["weight"] = 0.5
    with pytest.raises(ToolError, match="different request"):
        _call_submit(workflow_id=workflow_id, parameters=parameters)


@pytest.mark.parametrize(
    ("workflow_id", "base"),
    [
        ("default_f96e794f-eb3e-4d01-a960-9b4e43402bcf", "sd-1"),
        ("default_35658541-6d41-4a20-8ec5-4bf2561faed0", "sdxl"),
    ],
)
def test_multidiffusion_intersects_both_controlnet_consumers(
    services: InvocationServices, install_model: Any, workflow_id: str, base: str
) -> None:
    from invokeai.mcp.catalog import _model_inputs, _workflow_parameters, describe_workflow

    services.workflow_records.start(ApiDependencies.invoker)
    install_model("main", base)
    install_model("upscaler", "any", "spandrel_image_to_image", "checkpoint")
    install_model("control", base, "controlnet")
    install_model("wrong", "sd-2", "controlnet")
    if base == "sdxl":
        install_model("decoder", base, "vae")
    fields = {
        p["model_filters"]["type"][0]: p
        for p in describe_workflow(_ctx("submission-owner"), workflow_id)["parameters"]
        if "model_filters" in p
    }
    control = fields["controlnet"]
    assert control["model_filters"]["base"] == ["sd-1", "sd-2", "sdxl"]
    assert control["field_name"] == "model"
    chosen = {"main": "main", "spandrel_image_to_image": "upscaler", "controlnet": "control", "vae": "decoder"}
    parameters = {field["name"]: {"key": chosen[kind]} for kind, field in fields.items()}
    workflow = services.workflow_records.get(workflow_id).workflow
    models = _model_inputs(workflow)
    exposed = _workflow_parameters(workflow, models)
    with pytest.raises(ToolError, match="compatible installed model"):
        models.resolve(exposed, parameters | {control["name"]: {"key": "wrong"}})
    assert models.resolve(exposed, parameters)[control["name"]]["hash"] == "hash-control"

    # Changing only the second consumer must invalidate the shared generic model field.
    _, second = [edge for edge in workflow.edges if edge["source"] == control["node_id"]]
    second["targetHandle"] = "model"
    models.nodes[second["target"]]["type"] = "main_model_loader"
    assert control["name"] not in {field["name"] for field in _workflow_parameters(workflow)}


def test_wan_experts_and_loras_must_fit_selected_transformer(services: InvocationServices, install_model: Any) -> None:
    from invokeai.mcp.catalog import describe_workflow

    services.workflow_records.start(ApiDependencies.invoker)
    workflow_id = "default_wan22_t2v_lightning"
    fields = describe_workflow(_ctx("submission-owner"), workflow_id)["parameters"]
    [main] = [p for p in fields if p["field_name"] == "model"]
    [low] = [p for p in fields if p["field_name"] == "transformer_low_noise_model"]
    [source] = [p for p in fields if p["field_name"] == "component_source"]
    assert not source["required"] and "component_source" in main["input_schema"]["description"]
    first, second = [p for p in fields if p["field_name"] == "lora"]
    for key, expert in (("high", "high"), ("duplicate", "high"), ("low", "low")):
        install_model(key, "wan", format="checkpoint", variant="t2v_a14b", expert=expert)
    install_model("i2v", "wan", format="checkpoint", variant="i2v_a14b", expert="low")
    install_model("folder", "wan", variant="i2v_a14b")
    for key in ("a", "b"):
        install_model(key, "wan", "lora", "lycoris", variant="a14b")
    install_model("5b", "wan", "lora", "lycoris", variant="5b")
    parameters = {
        main["name"]: {"key": "high"},
        low["name"]: {"key": "low"},
        first["name"]: {"key": "a"},
        second["name"]: {"key": "b"},
    }
    with pytest.raises(ToolError, match="component_source") as missing:
        _call_submit(workflow_id=workflow_id, parameters=parameters)
    assert "vae_model" in str(missing.value) and "wan_t5_encoder_model" in str(missing.value)
    parameters[source["name"]] = {"key": "folder"}
    for slot, key in [(low, "high"), (low, "duplicate"), (low, "i2v"), (second, "5b")]:
        with pytest.raises(ToolError, match="compatible installed model"):
            _call_submit(workflow_id=workflow_id, parameters=parameters | {slot["name"]: {"key": key}})
    _assert_no_submission(services)
    _call_submit(workflow_id=workflow_id, parameters=parameters)
    loader = _queued_graph(services).nodes[main["node_id"]]
    assert (loader.model.key, loader.transformer_low_noise_model.key) == ("high", "low")
    assert loader.component_source.key == "folder"


@pytest.mark.parametrize("name", ["Same", "org/Same"])
def test_submit_rejects_ambiguous_names_forged_identifiers_and_missing_files(
    services: InvocationServices, install_model: Any, tmp_path: Path, name: str
) -> None:
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node("loader", "main_model_loader", {})],
            exposed_fields=[{"nodeId": "loader", "fieldName": "model"}],
        ),
    )
    for key in ("a", "b"):
        install_model(key, "sd-1", name=name)
    field = "loader::model"
    with pytest.raises(ToolError, match="Ambiguous"):
        _call_submit(parameters={field: {"name": name}})
    (tmp_path / "b").unlink()
    for invalid in (
        "a",
        {"key": "a", "type": "main"},
        {"key": "a", "name": name},
        {"key": "b"},
        {"name": name.lower()},
        {"key": name},
        {"name": "/a"},
        {"key": "../a"},
        {"key": True},
        None,
    ):
        with pytest.raises(ToolError, match="Invalid value"):
            _call_submit(parameters={field: invalid})
    _assert_no_submission(services)
    _call_submit(parameters={field: {"name": name}})
    assert _queued_graph(services).nodes["loader"].model.key == "a"


def test_hidden_dependency_failure_does_not_disclose_saved_identifier(
    services: InvocationServices, install_model: Any
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node("private-loader", "main_model_loader", {"model": {"value": {"key": "private-key"}}})]
        ),
    )
    description = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)
    assert description["unsupported"] and not description["parameters"]
    assert "private" not in str(description)
    with pytest.raises(ToolError, match="hidden model") as exc:
        _call_submit()
    assert "private" not in str(exc.value)
    _assert_no_submission(services)


def test_unavailable_invocations_and_restricted_files_are_not_missing_model_choices(
    services: InvocationServices,
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    _save_workflow(
        services,
        _submission_workflow(
            nodes=[
                _workflow_node("absent", "missing_processor", {}),
                _workflow_node("file", "prompt_from_file", {"file_path": {"value": ""}}),
            ],
            exposed_fields=[{"nodeId": "file", "fieldName": "file_path"}],
        ),
    )
    description = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)
    assert not description["parameters"] and not description["missing_parameters"]
    assert any("missing_processor" in issue for issue in description["unsupported"])
    assert any("file" in issue for issue in description["unsupported"])


def test_model_compatibility_follows_each_branch_when_two_loaders_share_a_weight(
    services: InvocationServices, install_model: Any
) -> None:
    nodes = [_workflow_node("weight", "float", {"value": {"value": 0.5}})]
    edges = []
    for base, prefix in [("sd-1", ""), ("sdxl", "sdxl_")]:
        install_model(base, base)
        install_model(base + "-lora", base, "lora", "lycoris")
        nodes.extend(
            [
                _workflow_node(
                    base,
                    "main_model_loader" if not prefix else "sdxl_model_loader",
                    {"model": {"value": {"key": base}}},
                ),
                _workflow_node(base + "-lora", prefix + "lora_loader", {"lora": {"value": {"key": base + "-lora"}}}),
            ]
        )
        for source, output, target in [(base, "unet", "unet"), ("weight", "value", "weight")]:
            edges.append(
                {
                    "source": source,
                    "sourceHandle": output,
                    "target": base + "-lora",
                    "targetHandle": target,
                    "type": "default",
                }
            )
    _save_workflow(services, _submission_workflow(nodes=nodes, edges=edges))
    _call_submit()
    graph = _queued_graph(services)
    assert graph.nodes["sd-1-lora"].lora.base == "sd-1"
    assert graph.nodes["sdxl-lora"].lora.base == "sdxl"


def test_submission_reconstructs_authorized_secondary_encoder_role(
    services: InvocationServices, install_model: Any, tmp_path: Path
) -> None:
    from tests.fixtures.model_roles import text_llm_qwen3_folder

    install_model("klein", "flux2", format="checkpoint", variant="klein_4b")
    model = services.model_manager.store.add_model(text_llm_qwen3_folder("multi"))
    (tmp_path / model.path).mkdir(parents=True)
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node("loader", "flux2_klein_model_loader", {"model": {"value": {"key": "klein"}}})],
            exposed_fields=[{"nodeId": "loader", "fieldName": "qwen3_encoder_model"}],
        ),
    )
    _call_submit(parameters={"loader::qwen3_encoder_model": {"key": "multi"}})
    identifier = _queued_graph(services).nodes["loader"].qwen3_encoder_model
    assert (identifier.key, identifier.type) == ("multi", "qwen3_encoder")


def test_submit_distinguishes_clip_variants_and_ideogram_transformer_branches(
    services: InvocationServices, install_model: Any
) -> None:
    install_model("sd3", "sd-3", variant="sd3_medium")
    install_model("large", "any", "clip_embed", variant="large")
    install_model("gigantic", "any", "clip_embed", variant="gigantic")
    for branch in ("conditional", "unconditional"):
        install_model(branch, "ideogram-4", format="checkpoint", branch=branch)
    fields = {"sd3": ["model", "clip_l_model"], "ideogram4": ["model", "unconditional_model"]}
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node(node, f"{node}_model_loader", {}) for node in fields],
            exposed_fields=[{"nodeId": node, "fieldName": name} for node, names in fields.items() for name in names],
        ),
    )
    parameters = {
        "sd3::model": {"key": "sd3"},
        "sd3::clip_l_model": {"key": "large"},
        "ideogram4::model": {"key": "conditional"},
        "ideogram4::unconditional_model": {"key": "unconditional"},
    }
    for field, wrong in [
        ("sd3::clip_l_model", "gigantic"),
        ("ideogram4::model", "unconditional"),
        ("ideogram4::unconditional_model", "conditional"),
    ]:
        with pytest.raises(ToolError, match="compatible installed model"):
            _call_submit(parameters=parameters | {field: {"key": wrong}})
    _assert_no_submission(services)
    _call_submit(parameters=parameters)
    graph = _queued_graph(services)
    assert graph.nodes["ideogram4"].unconditional_model.key == "unconditional"
    assert graph.nodes["sd3"].clip_l_model.key == "large"


def _model_edges(wires: list[tuple[str, str, str, str]]) -> list[dict[str, str]]:
    return [
        {"source": src, "sourceHandle": out, "target": dst, "targetHandle": inp, "type": "default"}
        for src, out, dst, inp in wires
    ]


def test_controlnet_matches_the_consuming_denoiser_not_the_model_that_rendered_its_image(
    services: InvocationServices, install_model: Any
) -> None:
    for base in ("sd-1", "sdxl"):
        install_model(base, base)
        install_model(f"{base}-control", base, "controlnet")
    wires = [
        ("first", "unet", "render", "unet"),
        ("first", "vae", "decode", "vae"),
        ("render", "latents", "decode", "latents"),
        ("decode", "image", "adapter", "image"),
        ("adapter", "control", "apply", "control"),
        ("second", "unet", "apply", "unet"),
    ]
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[
                _workflow_node("first", "main_model_loader", {"model": {"value": {"key": "sd-1"}}}),
                _workflow_node("render", "denoise_latents", {}),
                _workflow_node("decode", "l2i", {}),
                _workflow_node("adapter", "controlnet", {}),
                _workflow_node("second", "sdxl_model_loader", {"model": {"value": {"key": "sdxl"}}}),
                _workflow_node("apply", "denoise_latents", {}),
            ],
            edges=_model_edges(wires),
            exposed_fields=[{"nodeId": "adapter", "fieldName": "control_model"}],
        ),
    )
    with pytest.raises(ToolError, match="compatible installed model"):
        _call_submit(parameters={"adapter::control_model": {"key": "sd-1-control"}})
    _assert_no_submission(services)
    _call_submit(parameters={"adapter::control_model": {"key": "sdxl-control"}})
    assert _queued_graph(services).nodes["adapter"].control_model.key == "sdxl-control"


@pytest.mark.parametrize(("loader", "valid", "invalid"), [("dev", "dev", "klein_4b"), ("klein", "klein_4b", "dev")])
def test_flux2_loader_filters_described_variants_discovery_and_submission(
    services: InvocationServices, install_model: Any, loader: str, valid: str, invalid: str
) -> None:
    from invokeai.mcp.catalog import describe_workflow
    from invokeai.mcp.models import list_models

    for variant in (valid, invalid):
        install_model(variant, "flux2", variant=variant)
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node("loader", f"flux2_{loader}_model_loader", {})],
            exposed_fields=[{"nodeId": "loader", "fieldName": "model"}],
        ),
    )
    ctx = _ctx("submission-owner")
    description = describe_workflow(ctx, _WORKFLOW_ID)
    [field] = description["parameters"]
    variants = field["model_filters"].get("variant", [])
    assert valid in variants and invalid not in variants
    result = list_models(ctx, workflow_id=_WORKFLOW_ID, revision=description["revision"], field_name=field["name"])
    assert [item["key"] for item in result["items"]] == [valid]
    with pytest.raises(ToolError, match="compatible installed model"):
        _call_submit(parameters={field["name"]: {"key": invalid}})
    _assert_no_submission(services)
    _call_submit(parameters={field["name"]: {"key": valid}})
    assert _queued_graph(services).nodes["loader"].model.key == valid


@pytest.mark.parametrize(("loader", "base"), [("flux2_dev", "flux2"), ("krea2", "krea-2")])
def test_lora_collections_without_picker_hints_use_the_loader_family(
    services: InvocationServices, install_model: Any, loader: str, base: str
) -> None:
    from invokeai.mcp.catalog import describe_workflow
    from invokeai.mcp.models import list_models

    install_model("dev", "flux2", "lora", "lycoris", variant="dev")
    install_model("klein", "flux2", "lora", "lycoris", variant="klein_4b")
    install_model("krea", "krea-2", "lora", "lycoris")
    install_model("unmarked", "flux2", "lora", "lycoris")
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node("loader", f"{loader}_lora_collection_loader", {"loras": {"value": []}})],
            exposed_fields=[{"nodeId": "loader", "fieldName": "loras"}],
        ),
    )
    ctx = _ctx("submission-owner")
    description = describe_workflow(ctx, _WORKFLOW_ID)
    assert not description["unsupported"]
    [field] = description["parameters"]
    assert field["input_schema"]["default"] == []
    assert field["model_filters"]["base"] == [base]
    valid = "dev" if base == "flux2" else "krea"
    result = list_models(ctx, workflow_id=_WORKFLOW_ID, revision=description["revision"], field_name=field["name"])
    expected = {"dev", "unmarked"} if base == "flux2" else {"krea"}
    assert {item["key"] for item in result["items"]} == expected
    with pytest.raises(ToolError, match="compatible installed model"):
        _call_submit(parameters={field["name"]: [{"key": "klein", "weight": 1}]})
    _assert_no_submission(services)
    _call_submit(parameters={field["name"]: [{"key": valid, "weight": 0.25}]})
    [lora] = _queued_graph(services).nodes["loader"].loras
    assert (lora.lora.key, lora.weight) == (valid, 0.25)
    empty = _call_submit(idempotency_key="empty-collection")
    assert services.session_queue.get_queue_item(empty["item_ids"][0]).session.graph.nodes["loader"].loras == []


@pytest.mark.parametrize(
    ("merge", "output", "left", "right"),
    [
        ("img_paste", "image", "base_image", "image"),
        ("if", "image", "true_input", "false_input"),
        ("if", "width", "true_input", "false_input"),
    ],
)
def test_separate_vaes_follow_their_latents_when_decoded_outputs_are_merged(
    services: InvocationServices, install_model: Any, merge: str, output: str, left: str, right: str
) -> None:
    nodes = [_workflow_node("merge", merge, {})]
    edges = []
    for base, loader, target in [("sd-1", "main_model_loader", left), ("sdxl", "sdxl_model_loader", right)]:
        install_model(base, base)
        install_model(f"{base}-vae", base, "vae")
        nodes.extend(
            [
                _workflow_node(base, loader, {"model": {"value": {"key": base}}}),
                _workflow_node(f"{base}-render", "denoise_latents", {}),
                _workflow_node(f"{base}-vae", "vae_loader", {"vae_model": {"value": {"key": f"{base}-vae"}}}),
                _workflow_node(f"{base}-decode", "l2i", {}),
            ]
        )
        edges.extend(
            _model_edges(
                [
                    (base, "unet", f"{base}-render", "unet"),
                    (f"{base}-render", "latents", f"{base}-decode", "latents"),
                    (f"{base}-vae", "vae", f"{base}-decode", "vae"),
                    (f"{base}-decode", output, "merge", target),
                ]
            )
        )
    _save_workflow(services, _submission_workflow(nodes=nodes, edges=edges))
    _call_submit()
    graph = _queued_graph(services)
    assert graph.nodes["sd-1-vae"].vae_model.base == "sd-1"
    assert graph.nodes["sdxl-vae"].vae_model.base == "sdxl"


def test_model_inputs_reject_an_invalid_connected_node_type(services: InvocationServices) -> None:
    from invokeai.mcp.catalog import describe_workflow

    invalid = _workflow_node("target", "denoise_latents", {})
    invalid["data"]["type"] = []
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[_workflow_node("loader", "main_model_loader", {}), invalid],
            edges=_model_edges([("loader", "unet", "target", "unet")]),
            exposed_fields=[{"nodeId": "loader", "fieldName": "model"}],
        ),
    )
    assert describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)["unsupported"]


def test_sdxl_base_lora_does_not_apply_to_the_refiner_receiving_its_latents(
    services: InvocationServices, install_model: Any
) -> None:
    install_model("base", "sdxl")
    install_model("base-lora", "sdxl", "lora", "lycoris")
    install_model("refiner", "sdxl-refiner", variant="normal", prediction_type="epsilon")
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[
                _workflow_node("base", "sdxl_model_loader", {"model": {"value": {"key": "base"}}}),
                _workflow_node("adapter", "sdxl_lora_loader", {}),
                _workflow_node("render", "denoise_latents", {}),
                _workflow_node("refiner", "sdxl_refiner_model_loader", {"model": {"value": {"key": "refiner"}}}),
                _workflow_node("refine", "denoise_latents", {}),
            ],
            edges=_model_edges(
                [
                    ("base", "unet", "adapter", "unet"),
                    ("adapter", "unet", "render", "unet"),
                    ("render", "latents", "refine", "latents"),
                    ("refiner", "unet", "refine", "unet"),
                ]
            ),
            exposed_fields=[{"nodeId": "adapter", "fieldName": "lora"}],
        ),
    )
    _call_submit(parameters={"adapter::lora": {"key": "base-lora"}})
    assert _queued_graph(services).nodes["adapter"].lora.key == "base-lora"


@pytest.mark.parametrize("route", ["direct", "collect", "nested"])
def test_each_conditional_controlnet_must_match_the_consuming_denoiser(
    services: InvocationServices, install_model: Any, route: str
) -> None:
    install_model("main", "sdxl")
    install_model("valid", "sdxl", "controlnet")
    install_model("wrong", "sd-1", "controlnet")
    routing = []
    wires = []
    source, output = "switch", "value"
    if route == "nested":
        routing.append(_workflow_node("outer", "if", {}))
        wires.append((source, output, "outer", "true_input"))
        wires.append(("b", "control", "outer", "false_input"))
        source = "outer"
    if route != "direct":
        routing.append(_workflow_node("controls", "collect", {}))
        wires.append((source, output, "controls", "item"))
        source, output = "controls", "collection"
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[
                _workflow_node("base", "sdxl_model_loader", {"model": {"value": {"key": "main"}}}),
                _workflow_node("image", "blank_image", {}),
                _workflow_node("a", "controlnet", {}),
                _workflow_node("b", "controlnet", {}),
                _workflow_node("switch", "if", {}),
                *routing,
                _workflow_node("render", "denoise_latents", {}),
            ],
            edges=_model_edges(
                [
                    ("image", "image", "a", "image"),
                    ("image", "image", "b", "image"),
                    ("base", "unet", "render", "unet"),
                    ("a", "control", "switch", "true_input"),
                    ("b", "control", "switch", "false_input"),
                    *wires,
                    (source, output, "render", "control"),
                ]
            ),
            exposed_fields=[{"nodeId": node, "fieldName": "control_model"} for node in ("a", "b")],
        ),
    )
    selections = {key: {"key": "valid"} for key in ("a::control_model", "b::control_model")}
    for name in selections:
        with pytest.raises(ToolError, match="compatible installed model"):
            _call_submit(parameters=selections | {name: {"key": "wrong"}})
    _assert_no_submission(services)
    _call_submit(parameters=selections)
    assert _queued_graph(services).nodes["b"].control_model.key == "valid"


def test_describing_a_conditional_cycle_still_reports_an_incompatible_controlnet(
    services: InvocationServices, install_model: Any
) -> None:
    from invokeai.mcp.catalog import describe_workflow

    install_model("main", "sdxl")
    install_model("wrong", "sd-1", "controlnet")
    _save_workflow(
        services,
        _submission_workflow(
            nodes=[
                _workflow_node("base", "sdxl_model_loader", {"model": {"value": {"key": "main"}}}),
                _workflow_node("adapter", "controlnet", {"control_model": {"value": {"key": "wrong"}}}),
                _workflow_node("a", "if", {}),
                _workflow_node("b", "if", {}),
                _workflow_node("render", "denoise_latents", {}),
            ],
            edges=_model_edges(
                [
                    ("base", "unet", "render", "unet"),
                    ("adapter", "control", "a", "true_input"),
                    ("a", "value", "b", "true_input"),
                    ("b", "value", "a", "false_input"),
                    ("b", "value", "render", "control"),
                ]
            ),
            exposed_fields=[{"nodeId": "adapter", "fieldName": "control_model"}],
        ),
    )
    description = describe_workflow(_ctx("submission-owner"), _WORKFLOW_ID)
    assert description["missing_parameters"] == ["adapter::control_model"]
