import json
from pathlib import Path
from typing import Any

import pytest

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph, InvalidEdgeError
from invokeai.app.services.shared.workflow_graph_builder import (
    InvalidWorkflowInputError,
    UnsupportedWorkflowNodeError,
    build_graph_from_workflow,
)
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
from invokeai.app.services.workflow_records.workflow_records_default import WorkflowRecordsStorage


def _build_workflow_node(
    node_id: str,
    invocation_type: str,
    inputs: dict[str, object],
    *,
    is_intermediate: bool = False,
    use_cache: bool = True,
):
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
            "isIntermediate": is_intermediate,
            "useCache": use_cache,
            "dynamicInputTemplates": {},
            "inputs": {name: {"value": value} for name, value in inputs.items()},
        },
    }


def _build_connector_node(node_id: str):
    return {
        "id": node_id,
        "type": "connector",
        "position": {"x": 0, "y": 0},
        "data": {
            "id": node_id,
            "type": "connector",
            "label": "Connector",
            "isOpen": True,
        },
    }


def _build_edge(source: Any, source_handle: str, target: Any, target_handle: str) -> dict[str, Any]:
    return {
        "id": f"edge-{source}-{source_handle}-{target}-{target_handle}",
        "type": "default",
        "source": source,
        "sourceHandle": source_handle,
        "target": target,
        "targetHandle": target_handle,
    }


def _build_workflow(edges: list[dict], nodes: list[dict]):
    return {
        "name": "Child Workflow",
        "author": "Tester",
        "description": "",
        "version": "1.0.0",
        "contact": "",
        "tags": "",
        "notes": "",
        "exposedFields": [],
        "meta": {"version": "1.0.0", "category": "user"},
        "nodes": nodes,
        "edges": edges,
        "form": None,
    }


def _build_named_return_nodes():
    return [
        _build_workflow_node("return-value-1", "workflow_return_value", {"key": "result", "value": None}),
        _build_workflow_node("return-collect-1", "collect", {"collection": []}),
        _build_workflow_node("return-1", "workflow_return", {"values": []}),
    ]


def _build_named_return_edges(source: str, source_handle: str):
    return [
        {
            "id": "edge-return-value",
            "type": "default",
            "source": source,
            "sourceHandle": source_handle,
            "target": "return-value-1",
            "targetHandle": "value",
        },
        {
            "id": "edge-return-collect",
            "type": "default",
            "source": "return-value-1",
            "sourceHandle": "value",
            "target": "return-collect-1",
            "targetHandle": "item",
        },
        {
            "id": "edge-return-values",
            "type": "default",
            "source": "return-collect-1",
            "sourceHandle": "collection",
            "target": "return-1",
            "targetHandle": "values",
        },
    ]


FOR_LOOP_FIXTURE_DIR = (
    Path(__file__).parents[3] / "invokeai" / "frontend" / "web" / "src" / "features" / "workflow" / "core" / "fixtures"
)

FOR_LOOP_FIXTURES = sorted(FOR_LOOP_FIXTURE_DIR.glob("for-loop-*.json"))
# CI's python-tests change filter re-includes this directory by path; a silent empty glob would
# hide both a moved fixture directory and the resulting stale filter.
assert FOR_LOOP_FIXTURES, f"no for-loop fixtures found in {FOR_LOOP_FIXTURE_DIR}"


@pytest.mark.parametrize("fixture_path", FOR_LOOP_FIXTURES)
def test_for_loop_fixtures_have_matching_backend_validation(fixture_path: Path):
    fixture = json.loads(fixture_path.read_text())
    graph = build_graph_from_workflow(fixture)

    if fixture["fixture"] == "valid":
        graph.validate_self()
    else:
        with pytest.raises(InvalidEdgeError):
            graph.validate_self()


def test_build_graph_from_workflow_converts_invocation_nodes():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("add-1", "add", {"a": 1, "b": 2}),
            _build_workflow_node("return-1", "workflow_return", {"values": []}),
        ],
        edges=[],
    )

    graph = build_graph_from_workflow(workflow)

    # Existing enqueue receipts compare hashes of the serialized workflow and graph.
    assert "branches" not in WorkflowWithoutID.model_validate(workflow).model_dump()
    assert "branches" not in graph.model_dump()
    assert isinstance(graph, Graph)
    assert set(graph.nodes.keys()) == {"add-1", "return-1"}
    assert graph.nodes["add-1"].get_type() == "add"
    assert graph.nodes["add-1"].a == 1
    assert graph.nodes["add-1"].b == 2
    assert graph.nodes["return-1"].get_type() == "workflow_return"


@pytest.mark.parametrize("workflow_mode", ["root", "callable_child"])
def test_structured_branch_library_round_trip_compiles_detached_call_and_direct_capture(
    database: Database, workflow_mode: str
):
    model = {"key": "llm", "hash": "x", "name": "LLM", "base": "any", "type": "text_llm"}
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("raw", "string", {"value": "raw"}),
            _build_workflow_node("observer", "string", {}),
            _build_workflow_node("entry", "branch", {"condition": False}),
            _build_workflow_node("enhance", "text_llm", {"text_llm_model": model}),
            _build_workflow_node("call", "call_saved_workflow", {"workflow_id": "child"}),
            _build_workflow_node("join", "branch_return", {}),
            _build_workflow_node("collect", "collect", {}),
            _build_workflow_node("legacy", "if", {"condition": True, "false_input": "other"}),
        ],
        edges=[
            _build_edge(source, "value", target, field)
            for source, target, field in (
                ("raw", "observer", "value"),
                ("raw", "enhance", "prompt"),
                ("raw", "join", "false_input"),
                ("enhance", "join", "true_input"),
                ("entry", "collect", "item"),
                ("entry", "legacy", "true_input"),
            )
        ],
    )
    if workflow_mode == "callable_child":
        workflow["nodes"].append(_build_workflow_node("return", "workflow_return", {"values": []}))
    workflow["branches"] = {"entry": {"return_id": "join", "true_members": ["enhance", "call"], "false_members": []}}
    library = WorkflowRecordsStorage(database)
    saved = library.create(WorkflowWithoutID.model_validate(workflow))
    reopened = library.get(saved.workflow_id).workflow.model_dump()
    assert reopened.get("branches") == workflow["branches"]
    graph = Graph.model_validate_json(
        build_graph_from_workflow(reopened, workflow_mode=workflow_mode).model_dump_json()
    )
    graph.validate_self()
    assert graph.model_dump()["branches"] == workflow["branches"]
    assert {(e.source.field, e.destination.node_id) for e in graph.edges if e.source.node_id == "entry"} == {
        ("value", "collect"),
        ("value", "legacy"),
    }
    assert {e.destination.field: e.source.node_id for e in graph.edges if e.destination.node_id == "join"} == {
        "true_input": "enhance",
        "false_input": "raw",
    }


def test_build_graph_from_workflow_root_mode_converts_without_workflow_return():
    workflow = _build_workflow(
        nodes=[_build_workflow_node("add-1", "add", {"a": 1, "b": 2})],
        edges=[],
    )

    graph = build_graph_from_workflow(workflow, workflow_mode="root")

    assert isinstance(graph, Graph)
    assert set(graph.nodes.keys()) == {"add-1"}
    assert graph.nodes["add-1"].get_type() == "add"
    assert graph.nodes["add-1"].a == 1
    assert graph.nodes["add-1"].b == 2


def test_build_root_graph_packs_saved_call_dynamic_literals_into_workflow_inputs():
    dynamic_input = "saved_workflow_input::child-prompt::value"
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node(
                "call-1",
                "call_saved_workflow",
                {"workflow_id": "child-workflow", dynamic_input: "the stored prompt"},
            )
        ],
        edges=[],
    )

    graph = build_graph_from_workflow(workflow, workflow_mode="root")

    assert graph.nodes["call-1"].workflow_inputs == {dynamic_input: "the stored prompt"}


@pytest.mark.parametrize("workflow_mode", ["root", "callable_child"])
def test_build_graph_replaces_stale_saved_call_workflow_inputs_with_current_dynamic_literals(workflow_mode: str):
    stale_input = "saved_workflow_input::removed-node::value"
    saved_input = "saved_workflow_input::current-node::value"
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node(
                "call-1",
                "call_saved_workflow",
                {
                    "workflow_id": "child-workflow",
                    "workflow_inputs": {stale_input: "stale"},
                    saved_input: "saved literal",
                },
            ),
            *(_build_named_return_nodes() if workflow_mode == "callable_child" else []),
        ],
        edges=[],
    )

    graph = build_graph_from_workflow(workflow, workflow_mode=workflow_mode)

    assert graph.nodes["call-1"].workflow_inputs == {saved_input: "saved literal"}


def test_build_graph_connected_saved_call_input_drops_only_its_literal():
    connected_input = "saved_workflow_input::child-prompt::value"
    sibling_input = "saved_workflow_input::child-style::value"
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("source-1", "string", {"value": "connected prompt"}),
            _build_workflow_node(
                "call-1",
                "call_saved_workflow",
                {
                    "workflow_id": "child-workflow",
                    "workflow_inputs": {"saved_workflow_input::removed::value": "stale"},
                    connected_input: "stale prompt",
                    sibling_input: "saved style",
                },
            ),
        ],
        edges=[
            {
                "id": "edge-connected-input",
                "type": "default",
                "source": "source-1",
                "sourceHandle": "value",
                "target": "call-1",
                "targetHandle": connected_input,
            }
        ],
    )

    graph = build_graph_from_workflow(workflow, workflow_mode="root")

    assert graph.nodes["call-1"].workflow_inputs == {sibling_input: "saved style"}
    assert len(graph.edges) == 1
    assert graph.edges[0].destination.field == connected_input


def test_build_graph_from_workflow_preserves_loop_linkage_edges():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("for-1", "for", {"collection": ["a"]}),
            _build_workflow_node("for-return-1", "for_return", {}),
            _build_workflow_node("workflow-return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-for-body",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "item",
                "target": "for-return-1",
                "targetHandle": "output",
            },
            {
                "id": "edge-for-linkage",
                "type": "loop_linkage",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "for-return-1",
                "targetHandle": "loop_linkage",
            },
        ],
    )

    graph = build_graph_from_workflow(workflow)

    assert [edge.type for edge in graph.edges] == ["default", "loop_linkage"]
    assert graph.edges[1].source.node_id == "for-1"
    assert graph.edges[1].destination.node_id == "for-return-1"


def test_build_graph_from_workflow_canonicalizes_connector_loop_linkage():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("for-1", "for", {"collection": ["a"]}),
            _build_connector_node("connector-1"),
            _build_workflow_node("for-return-1", "for_return", {}),
            _build_workflow_node("workflow-return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-for-body",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "item",
                "target": "for-return-1",
                "targetHandle": "output",
            },
            {
                "id": "edge-linkage-input",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "connector-1",
                "targetHandle": "in",
            },
            {
                "id": "edge-linkage-output",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "for-return-1",
                "targetHandle": "loop_linkage",
            },
        ],
    )

    graph = build_graph_from_workflow(workflow)

    assert [edge.type for edge in graph.edges] == ["default", "loop_linkage"]
    assert graph.edges[1].source.node_id == "for-1"
    assert graph.edges[1].source.field == "loop_linkage"
    assert graph.edges[1].destination.node_id == "for-return-1"
    assert graph.edges[1].destination.field == "loop_linkage"


def test_build_graph_from_workflow_canonicalizes_chained_connector_loop_linkage():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("for-1", "for", {"collection": ["a"]}),
            _build_connector_node("connector-1"),
            _build_connector_node("connector-2"),
            _build_workflow_node("for-return-1", "for_return", {}),
            _build_workflow_node("workflow-return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-linkage-input",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "connector-1",
                "targetHandle": "in",
            },
            {
                "id": "edge-linkage-chain",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "connector-2",
                "targetHandle": "in",
            },
            {
                "id": "edge-linkage-output",
                "type": "default",
                "source": "connector-2",
                "sourceHandle": "out",
                "target": "for-return-1",
                "targetHandle": "loop_linkage",
            },
        ],
    )

    graph = build_graph_from_workflow(workflow)

    assert len(graph.edges) == 1
    assert graph.edges[0].type == "loop_linkage"
    assert graph.edges[0].source.node_id == "for-1"
    assert graph.edges[0].destination.node_id == "for-return-1"


def test_build_graph_from_workflow_rejects_branched_connector_loop_linkage():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("for-1", "for", {"collection": ["a"]}),
            _build_connector_node("connector-1"),
            _build_workflow_node("for-return-1", "for_return", {}),
            _build_workflow_node("for-return-2", "for_return", {}),
            _build_workflow_node("workflow-return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-linkage-input",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "connector-1",
                "targetHandle": "in",
            },
            {
                "id": "edge-linkage-output-1",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "for-return-1",
                "targetHandle": "loop_linkage",
            },
            {
                "id": "edge-linkage-output-2",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "for-return-2",
                "targetHandle": "loop_linkage",
            },
        ],
    )

    with pytest.raises(InvalidWorkflowInputError, match="loop_linkage connector path"):
        build_graph_from_workflow(workflow)


def test_build_graph_from_workflow_rejects_connector_loop_linkage_duplicate_ownership():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("for-1", "for", {"collection": ["a"]}),
            _build_connector_node("connector-1"),
            _build_connector_node("connector-2"),
            _build_workflow_node("for-return-1", "for_return", {}),
            _build_workflow_node("workflow-return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-linkage-input-1",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "connector-1",
                "targetHandle": "in",
            },
            {
                "id": "edge-linkage-output-1",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "for-return-1",
                "targetHandle": "loop_linkage",
            },
            {
                "id": "edge-linkage-input-2",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "connector-2",
                "targetHandle": "in",
            },
            {
                "id": "edge-linkage-output-2",
                "type": "default",
                "source": "connector-2",
                "sourceHandle": "out",
                "target": "for-return-1",
                "targetHandle": "loop_linkage",
            },
        ],
    )

    with pytest.raises(InvalidWorkflowInputError, match="already has a loop linkage"):
        build_graph_from_workflow(workflow)


def test_build_graph_from_workflow_rejects_loop_linkage_connector_ordinary_fanout():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("for-1", "for", {"collection": ["a"]}),
            _build_connector_node("connector-1"),
            _build_workflow_node("add-1", "add", {"a": 1, "b": 2}),
            _build_workflow_node("workflow-return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-linkage-input",
                "type": "default",
                "source": "for-1",
                "sourceHandle": "loop_linkage",
                "target": "connector-1",
                "targetHandle": "in",
            },
            {
                "id": "edge-ordinary-output",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "add-1",
                "targetHandle": "a",
            },
        ],
    )

    with pytest.raises(InvalidWorkflowInputError, match="loop_linkage connector path"):
        build_graph_from_workflow(workflow)


def test_build_graph_from_workflow_flattens_connector_edges():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("add-1", "add", {"a": 1, "b": 2}),
            _build_connector_node("connector-1"),
            _build_workflow_node("add-2", "add", {"a": 999, "b": 3}),
            *_build_named_return_nodes(),
        ],
        edges=[
            {
                "id": "edge-1",
                "type": "default",
                "source": "add-1",
                "sourceHandle": "value",
                "target": "connector-1",
                "targetHandle": "in",
            },
            {
                "id": "edge-2",
                "type": "default",
                "source": "connector-1",
                "sourceHandle": "out",
                "target": "add-2",
                "targetHandle": "a",
            },
            *_build_named_return_edges("add-2", "value"),
        ],
    )

    graph = build_graph_from_workflow(workflow)

    assert len(graph.edges) == 4
    first_edge, second_edge, third_edge, fourth_edge = graph.edges
    assert first_edge.source.node_id == "add-1"
    assert first_edge.source.field == "value"
    assert first_edge.destination.node_id == "add-2"
    assert first_edge.destination.field == "a"
    assert second_edge.source.node_id == "add-2"
    assert second_edge.source.field == "value"
    assert second_edge.destination.node_id == "return-value-1"
    assert second_edge.destination.field == "value"
    assert third_edge.destination.node_id == "return-collect-1"
    assert third_edge.destination.field == "item"
    assert fourth_edge.destination.node_id == "return-1"
    assert fourth_edge.destination.field == "values"
    assert graph.nodes["add-2"].a == 0
    assert graph.nodes["add-2"].b == 3
    assert graph.nodes["return-1"].values == []


def test_build_graph_from_workflow_uses_defaults_for_inputs_without_saved_values():
    collect_node = _build_workflow_node("return-collect-1", "collect", {})
    collect_node["data"]["inputs"] = {
        "item": {"name": "item", "label": "", "description": ""},
        "collection": {"name": "collection", "label": "", "description": ""},
    }
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("return-value-1", "workflow_return_value", {"key": "result", "value": None}),
            collect_node,
            _build_workflow_node("return-1", "workflow_return", {"values": []}),
        ],
        edges=[
            {
                "id": "edge-return-collect",
                "type": "default",
                "source": "return-value-1",
                "sourceHandle": "value",
                "target": "return-collect-1",
                "targetHandle": "item",
            },
            {
                "id": "edge-return-values",
                "type": "default",
                "source": "return-collect-1",
                "sourceHandle": "collection",
                "target": "return-1",
                "targetHandle": "values",
            },
        ],
    )

    graph = build_graph_from_workflow(workflow)

    assert graph.nodes["return-collect-1"].collection == []


def test_build_graph_from_workflow_uses_default_for_legacy_auto_board_values():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("image-1", "blank_image", {"board": "auto", "width": 64, "height": 64}),
            *_build_named_return_nodes(),
        ],
        edges=_build_named_return_edges("image-1", "image"),
    )

    graph = build_graph_from_workflow(workflow)

    assert graph.nodes["image-1"].board is None


def test_build_graph_from_workflow_uses_default_for_legacy_none_board_values():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("image-1", "blank_image", {"board": "none", "width": 64, "height": 64}),
            *_build_named_return_nodes(),
        ],
        edges=_build_named_return_edges("image-1", "image"),
    )

    graph = build_graph_from_workflow(workflow)

    assert graph.nodes["image-1"].board is None


def test_build_graph_from_workflow_rejects_batch_special_nodes_with_clear_error():
    workflow = _build_workflow(
        nodes=[_build_workflow_node("image-batch-1", "image_batch", {"images": []})],
        edges=[],
    )

    with pytest.raises(UnsupportedWorkflowNodeError, match="call_saved_workflow does not yet support batch-special"):
        build_graph_from_workflow(workflow)


def test_build_graph_from_workflow_rejects_workflows_without_workflow_return():
    workflow = _build_workflow(
        nodes=[_build_workflow_node("add-1", "add", {"a": 1, "b": 2})],
        edges=[],
    )

    with pytest.raises(UnsupportedWorkflowNodeError, match="exactly one workflow_return"):
        build_graph_from_workflow(workflow)


def test_build_graph_from_workflow_rejects_workflows_with_multiple_workflow_return_nodes():
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("return-1", "workflow_return", {"values": []}),
            _build_workflow_node("return-2", "workflow_return", {"values": []}),
        ],
        edges=[],
    )

    with pytest.raises(UnsupportedWorkflowNodeError, match="exactly one workflow_return"):
        build_graph_from_workflow(workflow)


@pytest.mark.parametrize("bad_handle", ["final", "intermediate"])
def test_build_root_graph_rejects_non_output_connector_handles(bad_handle: str) -> None:
    first_handle, final_handle = ("invalid", "out") if bad_handle == "intermediate" else ("out", "invalid")
    workflow = _build_workflow(
        nodes=[
            _build_workflow_node("source", "integer", {"value": 1}),
            _build_connector_node("connector-1"),
            _build_connector_node("connector-2"),
            _build_workflow_node("noise", "noise", {"seed": 123}),
        ],
        edges=[
            _build_edge("source", "value", "connector-1", "in"),
            _build_edge("connector-1", first_handle, "connector-2", "in"),
            _build_edge("connector-2", final_handle, "noise", "seed"),
        ],
    )

    graph = build_graph_from_workflow(workflow, workflow_mode="root")

    assert graph.edges == []
    assert graph.nodes["noise"].seed == 123


@pytest.mark.parametrize("target_id", [[], {}], ids=["list-target", "mapping-target"])
@pytest.mark.parametrize("through_connector", [False, True], ids=["direct", "connector"])
def test_build_root_graph_rejects_unhashable_for_loop_linkage_targets(target_id: Any, through_connector: bool) -> None:
    nodes = [_build_workflow_node("for", "for", {})]
    nodes.extend([_build_connector_node("connector")] if through_connector else [])
    edges = [
        _build_edge(
            "for",
            "loop_linkage",
            "connector" if through_connector else target_id,
            "in" if through_connector else "loop_linkage",
        ),
        *([_build_edge("connector", "out", target_id, "loop_linkage")] if through_connector else []),
    ]

    with pytest.raises(InvalidWorkflowInputError, match="loop_linkage connector path"):
        build_graph_from_workflow(_build_workflow(nodes=nodes, edges=edges), workflow_mode="root")


@pytest.mark.parametrize("identity_case", ["duplicate_outer", "duplicate_inner", "mismatched_identity"])
def test_build_root_graph_rejects_ambiguous_invocation_ids(identity_case: str) -> None:
    first = _build_workflow_node("first", "integer", {"value": 1})
    second = _build_workflow_node("second", "integer", {"value": 2})
    if identity_case == "duplicate_outer":
        second["id"] = "first"
        second["data"]["id"] = "first"
    elif identity_case == "duplicate_inner":
        second["data"]["id"] = "first"
    else:
        first["data"]["id"] = "inner-id"

    with pytest.raises(InvalidWorkflowInputError, match="ambiguous invocation node identifiers"):
        build_graph_from_workflow(_build_workflow(nodes=[first, second], edges=[]), workflow_mode="root")


def test_build_root_graph_resolves_long_connector_chains_without_recursion() -> None:
    connector_ids = [f"connector-{index}" for index in range(1_024)]
    nodes = [
        _build_workflow_node("source", "integer", {"value": 1}),
        *(_build_connector_node(connector_id) for connector_id in connector_ids),
        _build_workflow_node("noise", "noise", {"seed": 123}),
    ]
    edges = [
        _build_edge("source", "value", connector_ids[0], "in"),
        *(
            _build_edge(connector_id, "out", connector_ids[index + 1], "in")
            for index, connector_id in enumerate(connector_ids[:-1])
        ),
        _build_edge(connector_ids[-1], "out", "noise", "seed"),
    ]

    graph = build_graph_from_workflow(_build_workflow(nodes=nodes, edges=edges), workflow_mode="root")

    assert len(graph.edges) == 1
    assert graph.edges[0].source.node_id == "source"
    assert graph.edges[0].destination.node_id == "noise"
