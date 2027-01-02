from types import SimpleNamespace
from typing import Any

import pytest

from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError, BoardAction
from invokeai.app.services.session_processor.workflow_call_batch import (
    build_child_workflow_session_results,
    build_child_workflow_sessions,
)
from invokeai.app.services.session_queue.session_queue_common import TooManySessionsError
from invokeai.app.services.shared.graph import Graph, GraphExecutionState, WorkflowCallFrame
from invokeai.app.services.shared.workflow_graph_builder import UnsupportedWorkflowNodeError, build_graph_from_workflow


def _invocation_node(node_id: str, invocation_type: str, inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": node_id,
        "type": "invocation",
        "position": {"x": 0, "y": 0},
        "data": {
            "id": node_id,
            "type": invocation_type,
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


def _workflow_dump(
    *,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    exposed_fields: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    nodes = list(nodes)
    edges = list(edges)
    for node in list(nodes):
        data = node.get("data", {})
        if data.get("type") != "workflow_return":
            continue
        inputs = data.get("inputs", {})
        if "collection" not in inputs:
            continue

        return_node_id = data["id"]
        value_node_id = f"{return_node_id}-value"
        collect_node_id = f"{return_node_id}-collect"
        data["inputs"] = {"values": {"value": []}}
        nodes.extend(
            [
                _invocation_node(
                    value_node_id,
                    "workflow_return_value",
                    {"key": {"value": "result"}, "value": {"value": None}},
                ),
                _invocation_node(collect_node_id, "collect", {"collection": {"value": []}}),
            ]
        )
        for edge in edges:
            if edge.get("target") == return_node_id and edge.get("targetHandle") == "collection":
                edge["target"] = value_node_id
                edge["targetHandle"] = "value"
        edges.extend(
            [
                {
                    "id": f"edge-{value_node_id}-collect",
                    "type": "default",
                    "source": value_node_id,
                    "sourceHandle": "value",
                    "target": collect_node_id,
                    "targetHandle": "item",
                },
                {
                    "id": f"edge-{collect_node_id}-return",
                    "type": "default",
                    "source": collect_node_id,
                    "sourceHandle": "collection",
                    "target": return_node_id,
                    "targetHandle": "values",
                },
            ]
        )

    return {
        "name": "Child Workflow",
        "author": "Tester",
        "description": "",
        "version": "1.0.0",
        "contact": "",
        "tags": "",
        "notes": "",
        "exposedFields": exposed_fields or [],
        "meta": {"category": "user", "version": "1.0.0"},
        "nodes": nodes,
        "edges": edges,
        "form": None,
    }


def _call_frame() -> WorkflowCallFrame:
    return WorkflowCallFrame(
        prepared_call_node_id="prepared-call",
        source_call_node_id="source-call",
        workflow_id="workflow-batch",
        depth=1,
    )


@pytest.mark.parametrize(
    "account", [SimpleNamespace(is_admin=True, is_active=False), None], ids=["deactivated", "deleted"]
)
def test_a_deactivated_or_deleted_callers_expansion_reads_no_board(account: Any) -> None:
    """The expansion resolves the queue user as execution will: an account that is deactivated, or no longer there,
    is refused before the board is even asked about."""
    from invokeai.app.services.session_processor.workflow_call_batch import (
        UnsupportedWorkflowNodeError,
        _assert_user_can_access_board,
    )

    asked: list[str] = []
    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=True),
        users=SimpleNamespace(get=lambda user_id: account),
        board_access=SimpleNamespace(require=lambda *args: asked.append(args[0])),
    )

    with pytest.raises(UnsupportedWorkflowNodeError, match="does not have access"):
        _assert_user_can_access_board("board", services, "caller-1")
    assert asked == []


def test_a_failing_account_lookup_refuses_the_expansion_as_the_board_being_unreachable() -> None:
    """A lookup that raises is reported like a raising access check: the board could not be read, which is not the
    caller's lack of access and not a crash of the expansion."""
    from invokeai.app.services.session_processor.workflow_call_batch import (
        UnsupportedWorkflowNodeError,
        _assert_user_can_access_board,
    )

    def failing_get(user_id: str) -> Any:
        raise RuntimeError("accounts unavailable")

    asked: list[str] = []
    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=True),
        users=SimpleNamespace(get=failing_get),
        board_access=SimpleNamespace(require=lambda *args: asked.append(args[0])),
    )

    with pytest.raises(UnsupportedWorkflowNodeError, match="could not access board 'board'") as refused:
        _assert_user_can_access_board("board", services, "caller-1")
    assert isinstance(refused.value.__cause__, RuntimeError)
    assert asked == []


def test_in_single_user_mode_the_expansion_reads_boards_as_an_admin_without_an_account() -> None:
    """Single-user mode has no accounts to consult: the queue user is an admin viewer, as at execution time."""
    from invokeai.app.services.session_processor.workflow_call_batch import _assert_user_can_access_board

    asked: list[tuple[Any, ...]] = []
    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=False),
        users=SimpleNamespace(get=lambda user_id: pytest.fail("single-user mode must not look the account up")),
        board_access=SimpleNamespace(require=lambda *args: asked.append(args)),
    )

    _assert_user_can_access_board("board", services, "caller-1")

    assert asked == [("board", "caller-1", True, BoardAction.Read)]


def _multiuser_account_services() -> dict[str, Any]:
    """Multiuser mode with an ordinary, active caller: what an expansion's board read is decided against."""
    return {
        "configuration": SimpleNamespace(multiuser=True),
        "users": SimpleNamespace(get=lambda user_id: SimpleNamespace(is_admin=False, is_active=True)),
    }


def _board_access(allows_read: bool) -> Any:
    """The board access service, answering every read as given: the expansion's part is asking it."""

    def require(board_id: str, user_id: str, is_admin: bool, action: BoardAction) -> None:
        # The callers in these tests are ordinary accounts; an expansion must ask as one, for a read.
        assert (is_admin, action) == (False, BoardAction.Read)
        if not allows_read:
            raise BoardAccessDeniedError(board_id, action)

    return SimpleNamespace(require=require)


def test_build_child_workflow_sessions_expands_direct_integer_batch() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": [2, 4, 6]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    parent_session = GraphExecutionState(graph=Graph())
    child_sessions = build_child_workflow_sessions(
        parent_session=parent_session,
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert len(child_sessions) == 3
    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == [2, 4, 6]


def test_build_child_workflow_session_results_preserves_batch_field_values() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": [2, 4]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            }
        ],
    )

    child_results = build_child_workflow_session_results(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [result.session.graph.nodes["target"].value for result in child_results] == [2, 4]
    assert [
        [
            (field_value.node_path, field_value.field_name, field_value.value)
            for field_value in result.field_values or []
        ]
        for result in child_results
    ] == [[("target", "value", 2)], [("target", "value", 4)]]


def test_build_child_workflow_sessions_expands_direct_integer_batch_into_named_return_value() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": [2, 4, 6]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-batch-return",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert len(child_sessions) == 3
    assert [child_session.graph.nodes["return-value"].value for child_session in child_sessions] == [2, 4, 6]


def test_build_child_workflow_sessions_rejects_inaccessible_image_generator_board() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "image_generator",
                {
                    "generator": {
                        "value": {
                            "type": "image_generator_images_from_board",
                            "board_id": "private-board",
                            "category": "images",
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "image_batch",
                {"images": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "img_paste", {"image": {"value": None}, "board": {"value": None}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "images",
                "target": "batch",
                "targetHandle": "images",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "images",
                "target": "target",
                "targetHandle": "image",
            },
            {
                "id": "edge-target-return",
                "type": "default",
                "source": "target",
                "sourceHandle": "image",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    services = type(
        "Services",
        (),
        {
            "board_images": type(
                "BoardImages",
                (),
                {
                    "get_all_board_image_names_for_board": staticmethod(
                        lambda board_id, categories, is_intermediate: ["img-a"]
                    )
                },
            )(),
            "board_access": _board_access(allows_read=False),
            **_multiuser_account_services(),
        },
    )()

    with pytest.raises(UnsupportedWorkflowNodeError, match="does not have access to board 'private-board'"):
        build_child_workflow_sessions(
            parent_session=GraphExecutionState(graph=Graph()),
            workflow=workflow,
            workflow_inputs={},
            call_frame=_call_frame(),
            maximum_children=10,
            services=services,
            user_id="caller-1",
        )


def test_build_child_workflow_sessions_allows_shared_image_generator_board() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "image_generator",
                {
                    "generator": {
                        "value": {
                            "type": "image_generator_images_from_board",
                            "board_id": "shared-board",
                            "category": "images",
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "image_batch",
                {"images": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "img_paste", {"image": {"value": None}, "board": {"value": None}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "images",
                "target": "batch",
                "targetHandle": "images",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "images",
                "target": "target",
                "targetHandle": "image",
            },
            {
                "id": "edge-target-return",
                "type": "default",
                "source": "target",
                "sourceHandle": "image",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    services = type(
        "Services",
        (),
        {
            "board_images": type(
                "BoardImages",
                (),
                {
                    "get_all_board_image_names_for_board": staticmethod(
                        lambda board_id, categories, is_intermediate: ["img-a", "img-b"]
                    )
                },
            )(),
            "board_access": _board_access(allows_read=True),
            **_multiuser_account_services(),
        },
    )()

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
        services=services,
        user_id="caller-1",
    )

    assert len(child_sessions) == 2


def test_build_child_workflow_sessions_zips_grouped_batches() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch-a",
                "integer_batch",
                {"integers": {"value": [1, 2, 3]}, "batch_group_id": {"value": "Group 1"}},
            ),
            _invocation_node(
                "batch-b",
                "integer_batch",
                {"integers": {"value": [10, 20, 30]}, "batch_group_id": {"value": "Group 1"}},
            ),
            _invocation_node("target", "add", {"a": {"value": 0}, "b": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-a",
                "type": "default",
                "source": "batch-a",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "a",
            },
            {
                "id": "edge-b",
                "type": "default",
                "source": "batch-b",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "b",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert len(child_sessions) == 3
    assert [(child.graph.nodes["target"].a, child.graph.nodes["target"].b) for child in child_sessions] == [
        (1, 10),
        (2, 20),
        (3, 30),
    ]


def test_build_child_workflow_sessions_expands_cartesian_batches() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch-a",
                "integer_batch",
                {"integers": {"value": [1, 2]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node(
                "batch-b",
                "integer_batch",
                {"integers": {"value": [10, 20]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "add", {"a": {"value": 0}, "b": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-a",
                "type": "default",
                "source": "batch-a",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "a",
            },
            {
                "id": "edge-b",
                "type": "default",
                "source": "batch-b",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "b",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert len(child_sessions) == 4
    assert [(child.graph.nodes["target"].a, child.graph.nodes["target"].b) for child in child_sessions] == [
        (1, 10),
        (1, 20),
        (2, 10),
        (2, 20),
    ]


def test_build_child_workflow_sessions_applies_parent_inputs_before_batch_expansion() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": [1]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
        exposed_fields=[{"nodeId": "batch", "fieldName": "integers"}],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={"saved_workflow_input::batch::integers": [9, 10]},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == [9, 10]


def test_build_child_workflow_sessions_receives_repacked_nested_call_inputs() -> None:
    stale_input = "saved_workflow_input::removed::value"
    saved_input = "saved_workflow_input::child-value::value"
    root_workflow = _workflow_dump(
        nodes=[
            _invocation_node("source", "integer", {"value": {"value": 31}}),
            _invocation_node(
                "call",
                "call_saved_workflow",
                {
                    "workflow_id": {"value": "selected-workflow"},
                    "workflow_inputs": {"value": {stale_input: "stale"}},
                    saved_input: {"value": 17},
                    "saved_workflow_input::connected::value": {"value": "stale connected value"},
                },
            ),
        ],
        edges=[
            {
                "id": "edge-connected-call-input",
                "type": "default",
                "source": "source",
                "sourceHandle": "value",
                "target": "call",
                "targetHandle": "saved_workflow_input::connected::value",
            }
        ],
    )
    root_graph = build_graph_from_workflow(root_workflow, workflow_mode="root")
    called_workflow = _workflow_dump(
        nodes=[
            _invocation_node("child-value", "integer", {"value": {"value": 0}}),
            _invocation_node("return", "workflow_return", {"values": {"value": []}}),
        ],
        edges=[],
        exposed_fields=[{"nodeId": "child-value", "fieldName": "value"}],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=called_workflow,
        workflow_inputs=root_graph.nodes["call"].workflow_inputs,
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert len(child_sessions) == 1
    assert child_sessions[0].graph.nodes["child-value"].value == 17


def test_build_child_workflow_sessions_rejects_non_generator_connected_batch_nodes() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node("generator", "integer", {"value": {"value": 7}}),
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "integers",
                "target": "batch",
                "targetHandle": "integers",
            }
        ],
    )

    with pytest.raises(UnsupportedWorkflowNodeError, match="connected batch child workflow inputs"):
        build_child_workflow_sessions(
            parent_session=GraphExecutionState(graph=Graph()),
            workflow=workflow,
            workflow_inputs={},
            call_frame=_call_frame(),
            maximum_children=10,
        )


def test_build_child_workflow_sessions_supports_generator_backed_batch_input_through_connector() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "integer_generator",
                {
                    "generator": {
                        "value": {
                            "type": "integer_generator_arithmetic_sequence",
                            "start": 1,
                            "step": 1,
                            "count": 3,
                        }
                    }
                },
            ),
            {
                "id": "connector",
                "type": "connector",
                "position": {"x": 0, "y": 0},
                "data": {"id": "connector", "type": "connector", "label": "Connector", "isOpen": True},
            },
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-connector",
                "type": "default",
                "source": "generator",
                "sourceHandle": "integers",
                "target": "connector",
                "targetHandle": "in",
            },
            {
                "id": "edge-connector-batch",
                "type": "default",
                "source": "connector",
                "sourceHandle": "out",
                "target": "batch",
                "targetHandle": "integers",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == [1, 2, 3]


def test_build_child_workflow_sessions_rejects_hybrid_child_workflows_with_unrelated_generator_nodes() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": [2, 4]}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node(
                "side-generator",
                "integer_generator",
                {
                    "generator": {
                        "value": {
                            "type": "integer_generator_arithmetic_sequence",
                            "start": 5,
                            "step": 1,
                            "count": 2,
                        }
                    }
                },
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    with pytest.raises(
        UnsupportedWorkflowNodeError,
        match="mix supported batch nodes with unrelated generator nodes",
    ):
        build_child_workflow_sessions(
            parent_session=GraphExecutionState(graph=Graph()),
            workflow=workflow,
            workflow_inputs={},
            call_frame=_call_frame(),
            maximum_children=10,
        )


def test_build_child_workflow_sessions_supports_integer_generator() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "integer_generator",
                {
                    "generator": {
                        "value": {
                            "type": "integer_generator_arithmetic_sequence",
                            "start": 3,
                            "step": 2,
                            "count": 3,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "integers",
                "target": "batch",
                "targetHandle": "integers",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == [3, 5, 7]


def test_build_child_workflow_sessions_rejects_oversized_generator_before_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "integer_generator",
                {
                    "generator": {
                        "value": {
                            "type": "integer_generator_arithmetic_sequence",
                            "start": 0,
                            "step": 1,
                            "count": 1_000_000,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "integers",
                "target": "batch",
                "targetHandle": "integers",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-return",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )
    monkeypatch.setattr(
        "invokeai.app.services.session_processor.workflow_call_batch._resolve_integer_generator",
        lambda value: pytest.fail("oversized generators must be rejected before resolution"),
    )

    with pytest.raises(TooManySessionsError, match="remaining queue capacity"):
        build_child_workflow_sessions(
            parent_session=GraphExecutionState(graph=Graph()),
            workflow=workflow,
            workflow_inputs={},
            call_frame=_call_frame(),
            maximum_children=10,
        )


def test_build_child_workflow_sessions_supports_float_generator() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "float_generator",
                {
                    "generator": {
                        "value": {
                            "type": "float_generator_linear_distribution",
                            "start": 0.5,
                            "end": 1.5,
                            "count": 3,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "float_batch",
                {"floats": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "float", {"value": {"value": 0.0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "floats",
                "target": "batch",
                "targetHandle": "floats",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "floats",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == [0.5, 1.0, 1.5]


@pytest.mark.parametrize(
    ("input_value", "split_on", "expected"),
    [
        ("alpha,beta,gamma", ",", ["alpha", "beta", "gamma"]),
        ("a cat\r\n\r\na dog\r\n", "\\n", ["a cat", "a dog"]),
        ("a cat\r\n\r\na dog\r\n", "\\r\\n", ["a cat", "a dog"]),
    ],
)
def test_build_child_workflow_sessions_supports_string_generator(
    input_value: str, split_on: str, expected: list[str]
) -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "string_generator",
                {
                    "generator": {
                        "value": {
                            "type": "string_generator_parse_string",
                            "input": input_value,
                            "splitOn": split_on,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "string_batch",
                {"strings": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "string", {"value": {"value": ""}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "strings",
                "target": "batch",
                "targetHandle": "strings",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "strings",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == expected


def test_build_child_workflow_sessions_supports_string_dynamic_prompts_generator() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "string_generator",
                {
                    "generator": {
                        "value": {
                            "type": "string_generator_dynamic_prompts_combinatorial",
                            "input": "a {red|blue} cube",
                            "maxPrompts": 10,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "string_batch",
                {"strings": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "string", {"value": {"value": ""}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "strings",
                "target": "batch",
                "targetHandle": "strings",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "strings",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in child_sessions] == [
        "a red cube",
        "a blue cube",
    ]


def test_build_child_workflow_sessions_supports_seeded_uniform_random_generators() -> None:
    integer_workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "integer_generator",
                {
                    "generator": {
                        "value": {
                            "type": "integer_generator_random_distribution_uniform",
                            "min": 1,
                            "max": 3,
                            "count": 3,
                            "seed": 4,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "integer_batch",
                {"integers": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "integer", {"value": {"value": 0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "integers",
                "target": "batch",
                "targetHandle": "integers",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "integers",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )
    float_workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "float_generator",
                {
                    "generator": {
                        "value": {
                            "type": "float_generator_random_distribution_uniform",
                            "min": 0.0,
                            "max": 1.0,
                            "count": 2,
                            "seed": 4,
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "float_batch",
                {"floats": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "float", {"value": {"value": 0.0}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "floats",
                "target": "batch",
                "targetHandle": "floats",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "floats",
                "target": "target",
                "targetHandle": "value",
            },
            {
                "id": "edge-target-collect",
                "type": "default",
                "source": "target",
                "sourceHandle": "value",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    integer_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=integer_workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )
    float_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=float_workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
    )

    assert [child_session.graph.nodes["target"].value for child_session in integer_sessions] == [1, 1, 2]
    assert [round(child_session.graph.nodes["target"].value, 6) for child_session in float_sessions] == [
        0.236048,
        0.103166,
    ]


def test_build_child_workflow_sessions_supports_image_generator_from_board() -> None:
    workflow = _workflow_dump(
        nodes=[
            _invocation_node(
                "generator",
                "image_generator",
                {
                    "generator": {
                        "value": {
                            "type": "image_generator_images_from_board",
                            "board_id": "board-1",
                            "category": "images",
                        }
                    }
                },
            ),
            _invocation_node(
                "batch",
                "image_batch",
                {"images": {"value": []}, "batch_group_id": {"value": "None"}},
            ),
            _invocation_node("target", "image", {"image": {"value": None}}),
            _invocation_node("collect", "collect", {"collection": {"value": []}}),
            _invocation_node("return", "workflow_return", {"collection": {"value": []}}),
        ],
        edges=[
            {
                "id": "edge-generator-batch",
                "type": "default",
                "source": "generator",
                "sourceHandle": "images",
                "target": "batch",
                "targetHandle": "images",
            },
            {
                "id": "edge-batch-target",
                "type": "default",
                "source": "batch",
                "sourceHandle": "images",
                "target": "target",
                "targetHandle": "image",
            },
            {
                "id": "edge-collect-return",
                "type": "default",
                "source": "target",
                "sourceHandle": "image",
                "target": "collect",
                "targetHandle": "item",
            },
            {
                "id": "edge-target-return",
                "type": "default",
                "source": "collect",
                "sourceHandle": "collection",
                "target": "return",
                "targetHandle": "collection",
            },
        ],
    )

    services = type(
        "Services",
        (),
        {
            "board_images": type(
                "BoardImages",
                (),
                {
                    "get_all_board_image_names_for_board": staticmethod(
                        lambda board_id, categories, is_intermediate: ["img-a", "img-b"]
                    )
                },
            )(),
            "board_access": _board_access(allows_read=True),
            **_multiuser_account_services(),
        },
    )()

    child_sessions = build_child_workflow_sessions(
        parent_session=GraphExecutionState(graph=Graph()),
        workflow=workflow,
        workflow_inputs={},
        call_frame=_call_frame(),
        maximum_children=10,
        services=services,
        user_id="user-1",
    )

    assert [child_session.graph.nodes["target"].image.image_name for child_session in child_sessions] == [
        "img-a",
        "img-b",
    ]
