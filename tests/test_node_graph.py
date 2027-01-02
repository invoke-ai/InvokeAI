import copy
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError
from pydantic.json_schema import models_json_schema

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    InvalidVersionError,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.collections import (
    CollectionCartesianInvocation,
    CollectionConcatInvocation,
    CollectionZipInvocation,
)
from invokeai.app.invocations.fields import InputField, OutputField, OutputScope
from invokeai.app.invocations.logic import BranchInvocation, BranchReturnInvocation, IfInvocation
from invokeai.app.invocations.loops import ForInvocation, ForReturnInvocation, StateGetInvocation
from invokeai.app.invocations.math import AddInvocation
from invokeai.app.invocations.metadata import MetadataInvocation, MetadataItemInvocation
from invokeai.app.invocations.primitives import (
    BooleanCollectionInvocation,
    BooleanInvocation,
    ColorInvocation,
    FloatCollectionInvocation,
    FloatInvocation,
    ImageCollectionInvocation,
    IntegerCollectionInvocation,
    IntegerInvocation,
    StringCollectionInvocation,
    StringInvocation,
)
from invokeai.app.invocations.upscale import ESRGANInvocation
from invokeai.app.invocations.workflow_return import WorkflowReturnInvocation
from invokeai.app.services.session_queue.session_queue_common import Batch
from invokeai.app.services.shared.graph import (
    CollectInvocation,
    CollectInvocationOutput,
    Edge,
    EdgeConnection,
    Graph,
    GraphExecutionState,
    InvalidEdgeError,
    IterateInvocation,
    NodeAlreadyInGraphError,
    NodeNotFoundError,
    are_connections_compatible,
    get_output_field_scope,
)
from tests.test_nodes import (
    AnyTypeTestInvocation,
    DerivedFieldTestInvocation,
    FixedCollectionTestInvocation,
    ImageToImageTestInvocation,
    ListPassThroughInvocation,
    LiteralTestInvocation,
    OptionalCollectionTestInvocation,
    Pep604UnionItemCollectionTestInvocation,
    PolymorphicStringTestInvocation,
    PromptCollectionTestInvocation,
    PromptTestInvocation,
    PromptTestInvocationOutput,
    TextToImageTestInvocation,
    TypeFormCollectionTestInvocation,
    UnionCollectionTestInvocation,
    UnionItemCollectionTestInvocation,
    get_single_output_from_session,
    run_session_with_mock_context,
)


# Helpers
def create_edge(from_id: str, from_field: str, to_id: str, to_field: str) -> Edge:
    return Edge(
        source=EdgeConnection(node_id=from_id, field=from_field),
        destination=EdgeConnection(node_id=to_id, field=to_field),
    )


def create_loop_linkage(from_id: str, to_id: str) -> Edge:
    return Edge(
        type="loop_linkage",
        source=EdgeConnection(node_id=from_id, field="loop_linkage"),
        destination=EdgeConnection(node_id=to_id, field="loop_linkage"),
    )


@invocation_output("test_scoped_output")
class ScopedTestInvocationOutput(BaseInvocationOutput):
    iteration_value: str = OutputField(output_scope=OutputScope.Iteration)
    final_value: str = OutputField(output_scope=OutputScope.Final)
    ordinary_value: str = OutputField()


@invocation("test_scoped", version="1.0.0")
class ScopedTestInvocation(BaseInvocation):
    def invoke(self) -> ScopedTestInvocationOutput:
        return ScopedTestInvocationOutput(iteration_value="iteration", final_value="final", ordinary_value="ordinary")


@invocation_output("test_two_any_graph_output")
class TwoAnyGraphTestInvocationOutput(BaseInvocationOutput):
    value: Any = OutputField()


@invocation("test_two_any_graph", version="1.0.0")
class TwoAnyGraphTestInvocation(BaseInvocation):
    first: Any = InputField(default=None)
    second: Any = InputField(default=None)

    def invoke(self) -> TwoAnyGraphTestInvocationOutput:
        return TwoAnyGraphTestInvocationOutput(value=(self.first, self.second))


@invocation("test_nullable_integer_collection", version="1.0.0")
class NullableIntegerCollectionTestInvocation(AnyTypeTestInvocation):
    value: list[int | None] = InputField(default=[])


# Tests
def test_get_output_field_scope_reads_scoped_output_metadata():
    node = ScopedTestInvocation(id="1")

    assert get_output_field_scope(node, "iteration_value") == OutputScope.Iteration
    assert get_output_field_scope(node, "final_value") == OutputScope.Final
    assert get_output_field_scope(node, "ordinary_value") is None
    assert get_output_field_scope(node, "missing_value") is None


def test_connections_are_compatible():
    from_node = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    from_field = "image"
    to_node = ESRGANInvocation(id="2")
    to_field = "image"

    result = are_connections_compatible(from_node, from_field, to_node, to_field)

    assert result is True


@pytest.fixture
def structured_branch() -> Graph:
    return Graph.model_validate(
        {
            "nodes": {
                "entry": {"id": "entry", "type": "branch", "condition": True},
                "raw": {"id": "raw", "type": "string", "value": "raw"},
                "enhance": {"id": "enhance", "type": "string"},
                "call": {"id": "call", "type": "call_saved_workflow", "workflow_id": "child"},
                "join": {"id": "join", "type": "branch_return"},
                "observer": {"id": "observer", "type": "string"},
            },
            "edges": [
                create_edge("raw", "value", "enhance", "value"),
                create_edge("enhance", "value", "join", "true_input"),
                create_edge("raw", "value", "join", "false_input"),
                create_edge("entry", "value", "observer", "value"),
            ],
            "branches": {"entry": {"return_id": "join", "true_members": ["enhance", "call"], "false_members": []}},
        }
    )


def test_structured_branch_choice_is_separate_from_its_final_value(structured_branch: Graph):
    entry = structured_branch.nodes["entry"]
    output = entry.invoke(None)
    assert output.selected is True
    assert output.value is None
    assert get_output_field_scope(entry, "value") == OutputScope.Final
    assert output.branch_linkage == "branch_linkage"


def test_structured_branch_graph_only_batch_and_id_changes_preserve_ownership(structured_branch: Graph):
    batch = Batch.model_validate_json(Batch(graph=structured_branch).model_dump_json())
    assert batch.workflow is None
    graph = batch.graph
    for old, new in (("entry", "choice"), ("call", "leaf"), ("join", "result")):
        graph.update_node(old, graph.nodes[old].model_copy(update={"id": new}))
    graph.validate_self()
    assert graph.model_dump()["branches"] == {
        "choice": {"return_id": "result", "true_members": ["enhance", "leaf"], "false_members": []}
    }
    assert graph.nodes["choice"].condition
    assert {e.destination.field: e.source.node_id for e in graph.edges if e.destination.node_id == "result"} == {
        "true_input": "enhance",
        "false_input": "raw",
    }


def _assert_branch_rejected(graph: Graph, reason: str):
    with pytest.raises(ValidationError, match=reason):
        Batch.model_validate({"graph": graph.model_dump(mode="json")})
    with pytest.raises(ValueError, match=reason):
        graph.validate_self()


def _assert_branch_edge_rejected(graph: Graph, wire: Edge, reason: str):
    with pytest.raises(InvalidEdgeError, match=reason):
        graph.add_edge(wire)
    assert wire not in graph.edges
    _assert_branch_rejected(Graph(nodes=graph.nodes, branches=graph.branches, edges=[*graph.edges, wire]), reason)


@pytest.mark.parametrize("problem", ["missing", "wrong", "orphan", "shared", "two owners"])
def test_structured_branch_rejects_invalid_pair_or_two_owners(structured_branch: Graph, problem: str):
    graph = structured_branch
    if problem == "missing":
        graph.branches.clear()
    elif problem == "wrong":
        graph.branches["entry"].return_id = "raw"
    elif problem == "orphan":
        graph.add_node(BranchReturnInvocation(id="orphan"))
    else:
        graph.add_node(BranchInvocation(id="second"))
        second = graph.branches["entry"].model_copy(deep=True)
        graph.branches["second"] = second
        if problem == "two owners":
            second.return_id = "another"
            graph.add_node(BranchReturnInvocation(id="another"))
            for field in ("true_input", "false_input"):
                graph.edges.append(create_edge("raw", "value", "another", field))
    _assert_branch_rejected(graph, "entry|join|orphan|enhance|call")


@pytest.mark.parametrize("member", ["entry", "join", "missing", "call", "terminal"])
def test_structured_branch_rejects_missing_duplicate_or_boundary_member(structured_branch: Graph, member: str):
    graph = structured_branch
    if member == "terminal":
        graph.add_node(WorkflowReturnInvocation(id=member))
    graph.branches["entry"].true_members.append(member)
    _assert_branch_rejected(graph, member)


@pytest.mark.parametrize("node_type", ["string_batch", "string_generator"])
def test_structured_branch_rejects_non_executable_members(structured_branch: Graph, node_type: str):
    graph = structured_branch.model_dump()
    graph["nodes"]["call"] = {"id": "call", "type": node_type}
    with pytest.raises(ValidationError, match="call"):
        Batch.model_validate({"graph": graph})


def test_structured_branch_requires_explicit_both_arms_and_rejects_unknown_keys(structured_branch: Graph):
    graph = structured_branch.model_dump()
    graph["branches"]["entry"]["unknown_members"] = graph["branches"]["entry"].pop("false_members")
    with pytest.raises(ValidationError, match="unknown_members"):
        Batch.model_validate({"graph": graph})
    structured_branch.branches["entry"].false_members.append("call")
    _assert_branch_rejected(structured_branch, "call")


@pytest.mark.parametrize("missing", [{"true_input"}, {"false_input"}, {"true_input", "false_input"}])
def test_structured_branch_accepts_unwired_results(structured_branch: Graph, missing: set[str]):
    graph = structured_branch
    graph.nodes["observer"] = UnionCollectionTestInvocation(id="observer")
    graph.edges = [edge for edge in graph.edges if edge.destination.field not in missing]
    graph.add_node(AnyTypeTestInvocation(id="any"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("entry", "value", "any", "value"))
    graph.add_edge(create_edge("entry", "value", "collect", "item"))
    graph.validate_self()
    restored = Batch.model_validate({"graph": graph.model_dump(mode="json")}).graph
    assert restored.branches["entry"].true_members == ["enhance", "call"]
    assert {e.destination.field for e in restored.edges if e.destination.node_id == "join"} == {
        "true_input",
        "false_input",
    } - missing


@pytest.mark.parametrize(
    ("source", "field", "consumer", "port"),
    [
        (IntegerInvocation(id="number"), "value", AddInvocation(id="add"), "a"),
        (IntegerCollectionInvocation(id="numbers"), "collection", IterateInvocation(id="iterate"), "collection"),
        (IntegerCollectionInvocation(id="numbers"), "collection", CollectInvocation(id="collect"), "collection"),
        (None, None, FixedCollectionTestInvocation(id="required_any"), "value"),
        (None, None, AddInvocation(id="add"), "a"),
    ],
    ids=["integer", "iterate", "collect-collection", "required-any", "both-empty"],
)
def test_structured_branch_rejects_unwired_result_for_non_nullable_input(
    structured_branch: Graph, source: BaseInvocation | None, field: str | None, consumer: BaseInvocation, port: str
):
    graph = structured_branch
    graph.edges.clear()
    graph.add_node(consumer)
    if source and field:
        graph.add_node(source)
        graph.add_edge(create_edge(source.id, field, "join", "true_input"))
    wire = create_edge("entry", "value", consumer.id, port)
    with pytest.raises(InvalidEdgeError, match="entry.value"):
        graph.add_edge(wire)
    graph.edges.append(wire)
    _assert_branch_rejected(graph, "entry.value")


@pytest.mark.parametrize("relay", ["branch", "if", "if with literal"])
def test_structured_branch_unwired_result_cannot_bypass_required_input(structured_branch: Graph, relay: str):
    graph = structured_branch
    graph.edges = graph.edges[:2]
    if relay == "branch":
        graph.add_node(BranchInvocation(id="relay"))
        graph.add_node(BranchReturnInvocation(id="second"))
        graph.branches["relay"] = graph.branches["entry"].model_copy(update={"return_id": "second", "true_members": []})
        target = "second"
    else:
        graph.add_node(IfInvocation(id="relay", false_input="fallback"))
        target = "relay"
    graph.add_edge(create_edge("entry", "value", target, "true_input"))
    if relay != "if with literal":
        graph.add_edge(create_edge("raw", "value", target, "false_input"))
    graph.edges.append(create_edge("relay", "value", "observer", "value"))
    _assert_branch_rejected(graph, "relay.value")


def test_structured_branch_unwired_arm_does_not_hide_a_known_incompatible_type(structured_branch: Graph):
    graph = structured_branch
    graph.nodes["observer"] = UnionCollectionTestInvocation(id="observer")
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.edges[1:3] = [create_edge("image", "image", "join", "false_input")]
    _assert_branch_rejected(graph, "entry.value")


def test_structured_branch_return_rejects_literal_values(structured_branch: Graph):
    graph = structured_branch
    graph.edges.pop(1)
    graph.nodes["join"].true_input = "literal"
    _assert_branch_rejected(graph, "true_input.*connection")


def test_structured_branch_rejects_literal_linkage(structured_branch: Graph):
    graph = structured_branch.model_dump()
    graph["edges"].pop()
    graph["nodes"]["join"]["branch_linkage"] = "entry"
    _assert_branch_rejected(Graph.model_validate(graph), "branch_linkage")


@pytest.mark.parametrize(
    "wire",
    [
        create_edge("join", "value", "observer", "value"),
        create_edge("entry", "branch_linkage", "join", "branch_linkage"),
        create_edge("raw", "value", "join", "branch_linkage"),
        create_edge("entry", "branch_linkage", "observer", "value"),
    ],
)
def test_structured_branch_blocks_return_output_and_linkage_data_wires(structured_branch: Graph, wire: Edge):
    graph = structured_branch
    graph.edges.pop()
    with pytest.raises(InvalidEdgeError, match="join.value|branch_linkage"):
        graph.add_edge(wire)
    graph.edges.append(wire)
    _assert_branch_rejected(graph, "join.value|branch_linkage")


@pytest.mark.parametrize(("source", "port"), [("entry", "selected"), ("join", "value")])
def test_structured_branch_hidden_outputs_cannot_be_wired_before_pairing(
    structured_branch: Graph, source: str, port: str
):
    graph = structured_branch
    graph.branches.clear()
    graph.edges.clear()
    graph.add_node(AnyTypeTestInvocation(id="expose"))
    with pytest.raises(InvalidEdgeError, match=f"{source}.{port}"):
        graph.add_edge(create_edge(source, port, "expose", "value"))


@pytest.mark.parametrize("problem", ["two", "wrong arm", "bypass", "cross arm", "hidden choice", "two conditions"])
def test_structured_branch_rejects_invalid_wires(structured_branch: Graph, problem: str):
    graph = structured_branch
    if problem == "two":
        graph.edges.append(create_edge("raw", "value", "join", "true_input"))
    elif problem == "wrong arm":
        graph.edges[2] = create_edge("enhance", "value", "join", "false_input")
    elif problem == "bypass":
        graph.edges[-1] = create_edge("enhance", "value", "observer", "value")
    elif problem == "cross arm":
        graph.branches["entry"].false_members.append("raw")
    elif problem == "hidden choice":
        graph.add_node(BooleanInvocation(id="expose"))
        graph.edges.append(create_edge("entry", "selected", "expose", "value"))
    else:
        for key in ("first", "second"):
            graph.add_node(BooleanInvocation(id=key))
            graph.edges.append(create_edge(key, "value", "entry", "condition"))
    _assert_branch_rejected(graph, "true_input|false_input|enhance|entry")


@pytest.mark.parametrize("condition", [True, False])
def test_structured_branch_checks_each_return_type_even_when_unselected(structured_branch: Graph, condition: bool):
    graph = structured_branch
    graph.nodes["entry"].condition = condition
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.edges[2] = create_edge("image", "image", "join", "false_input")
    _assert_branch_rejected(graph, "entry.value")
    invalid = graph.edges.pop(2)
    with pytest.raises(InvalidEdgeError, match="entry.value"):
        graph.add_edge(invalid)
    assert invalid not in graph.edges


def test_structured_branch_dynamic_input_does_not_mask_known_incompatible_sibling(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(IfInvocation(id="dynamic"))
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.edges[1:3] = [
        create_edge("dynamic", "value", "join", "true_input"),
        create_edge("image", "image", "join", "false_input"),
    ]
    _assert_branch_rejected(graph, "entry.value")


def test_structured_branch_dynamic_arm_does_not_hide_other_arm_of_outer_if(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(IfInvocation(id="dynamic"))
    graph.add_node(IfInvocation(id="relay"))
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.edges[2:] = [
        create_edge("dynamic", "value", "join", "false_input"),
        create_edge("entry", "value", "relay", "true_input"),
        create_edge("image", "image", "relay", "false_input"),
    ]
    wire = create_edge("relay", "value", "observer", "value")
    _assert_branch_edge_rejected(graph, wire, r"types .*relay\.value.*observer\.value")


def test_structured_branch_keeps_legacy_if_with_literal_input_dynamic(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(IfInvocation(id="dynamic", condition=False, false_input="literal"))
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.edges[2] = create_edge("dynamic", "value", "join", "false_input")
    graph.add_edge(create_edge("image", "image", "dynamic", "true_input"))
    graph.validate_self()


def test_structured_branch_checks_collection_shape_and_inferred_elements(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(StringCollectionInvocation(id="strings", collection=["text"]))
    graph.edges[2] = create_edge("strings", "collection", "join", "false_input")
    _assert_branch_rejected(graph, "entry.value")
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.add_node(CollectInvocation(id="images"))
    graph.edges.append(create_edge("image", "image", "images", "item"))
    graph.edges[1] = create_edge("images", "collection", "join", "true_input")
    graph.nodes["observer"] = StringCollectionInvocation(id="observer")
    graph.edges[3] = create_edge("entry", "value", "observer", "collection")
    _assert_branch_rejected(graph, "entry.value")


def test_structured_branch_collection_shape_survives_fully_wired_if_chain(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(IntegerCollectionInvocation(id="numbers", collection=[1]))
    graph.add_node(IntegerInvocation(id="number", value=2))
    graph.add_node(IfInvocation(id="inner"))
    graph.add_node(IfInvocation(id="outer"))
    graph.add_node(AddInvocation(id="add"))
    branch_wire = create_edge("entry", "value", "inner", "true_input")
    graph.edges = [
        create_edge("numbers", "collection", "join", "true_input"),
        create_edge("numbers", "collection", "join", "false_input"),
        branch_wire,
        create_edge("number", "value", "inner", "false_input"),
        create_edge("numbers", "collection", "outer", "true_input"),
        create_edge("inner", "value", "outer", "false_input"),
    ]
    wire = create_edge("outer", "value", "add", "a")
    reason = r"types .*outer\.value.*add\.a"
    _assert_branch_edge_rejected(graph, wire, reason)

    graph.delete_edge(branch_wire)
    graph.add_edge(wire)
    _assert_branch_edge_rejected(graph, branch_wire, reason)
    graph.add_edge(create_edge("numbers", "collection", "inner", "true_input"))
    graph.validate_self()


@pytest.mark.parametrize("wired_fallback", [False, True], ids=["unwired", "wired"])
def test_structured_branch_dynamic_arm_does_not_hide_collection_through_if(
    structured_branch: Graph, wired_fallback: bool
):
    graph = structured_branch
    graph.add_node(IntegerCollectionInvocation(id="numbers", collection=[1]))
    graph.add_node(IntegerInvocation(id="number", value=2))
    graph.add_node(IfInvocation(id="dynamic"))
    graph.add_node(IfInvocation(id="relay", condition=True))
    graph.add_node(AddInvocation(id="add"))
    branch_wire = create_edge("entry", "value", "relay", "true_input")
    graph.edges = [
        create_edge("numbers", "collection", "join", "true_input"),
        create_edge("dynamic", "value", "join", "false_input"),
        branch_wire,
    ]
    if wired_fallback:
        graph.add_edge(create_edge("number", "value", "relay", "false_input"))

    with pytest.raises(InvalidEdgeError, match=r"types .*entry\.value.*add\.a"):
        graph.add_edge(create_edge("entry", "value", "add", "a"))
    wire = create_edge("relay", "value", "add", "a")
    reason = r"types .*relay\.value.*add\.a"
    _assert_branch_edge_rejected(graph, wire, reason)

    graph.delete_edge(branch_wire)
    graph.add_edge(wire)
    _assert_branch_edge_rejected(graph, branch_wire, reason)
    graph.add_edge(create_edge("number", "value", "relay", "true_input"))
    graph.validate_self()


def test_structured_branch_partial_if_preserves_upstream_branch_collection(structured_branch: Graph):
    graph = structured_branch
    graph.nodes["observer"] = AddInvocation(id="observer")
    graph.add_node(IntegerCollectionInvocation(id="numbers", collection=[1]))
    graph.add_node(IntegerInvocation(id="number", value=2))
    graph.add_node(IfInvocation(id="relay", condition=True))
    graph.add_node(BranchInvocation(id="outer", condition=True))
    graph.add_node(BranchReturnInvocation(id="outer_return"))
    graph.branches["outer"] = graph.branches["entry"].model_copy(
        update={"return_id": "outer_return", "true_members": []}
    )
    branch_wire = create_edge("entry", "value", "relay", "true_input")
    graph.edges = [
        create_edge("numbers", "collection", "join", "true_input"),
        create_edge("numbers", "collection", "join", "false_input"),
        branch_wire,
        create_edge("relay", "value", "outer_return", "true_input"),
        create_edge("number", "value", "outer_return", "false_input"),
    ]
    _assert_branch_edge_rejected(
        graph, create_edge("relay", "value", "observer", "a"), r"types .*relay\.value.*observer\.a"
    )
    wire = create_edge("outer", "value", "observer", "a")
    reason = r"types .*outer\.value.*observer\.a"
    _assert_branch_edge_rejected(graph, wire, reason)

    graph.delete_edge(branch_wire)
    graph.add_edge(wire)
    _assert_branch_edge_rejected(graph, branch_wire, reason)
    graph.add_edge(create_edge("number", "value", "relay", "true_input"))
    graph.validate_self()


@pytest.mark.parametrize("structured", [True, False], ids=["branch", "legacy"])
def test_structured_branch_partial_if_contributes_known_collector_item_type(structured_branch: Graph, structured: bool):
    graph = structured_branch
    graph.nodes["entry"].condition = False
    graph.nodes["observer"] = CollectInvocation(id="observer")
    graph.add_node(IfInvocation(id="relay", condition=structured, false_input=None if structured else 2))
    graph.add_node(IntegerInvocation(id="number", value=1))
    graph.add_node(IntegerCollectionInvocation(id="result"))
    relay_input = create_edge("entry" if structured else "raw", "value", "relay", "true_input")
    graph.edges[-1:] = [
        relay_input,
        create_edge("number", "value", "observer", "item"),
        create_edge("observer", "collection", "result", "collection"),
    ]
    wire = create_edge("relay", "value", "observer", "item")
    if structured:
        reason = "Collector input collection items must be of a single type"
        _assert_branch_edge_rejected(graph, wire, reason)
        graph.delete_edge(relay_input)
        graph.add_edge(wire)
        _assert_branch_edge_rejected(graph, relay_input, reason)
        graph.add_edge(create_edge("number", "value", "relay", "true_input"))
    else:
        graph.add_edge(wire)
    state = GraphExecutionState(graph=graph)
    run_session_with_mock_context(state)
    assert sorted(get_single_output_from_session(state, "result").collection) == [1, 1 if structured else 2]


def test_structured_branch_revalidates_collector_after_return_input_changes(structured_branch: Graph):
    graph = structured_branch
    graph.nodes["observer"] = CollectInvocation(id="observer")
    graph.add_node(StringCollectionInvocation(id="sink"))
    graph.add_node(TextToImageTestInvocation(id="image"))
    graph.edges[-1] = create_edge("entry", "value", "observer", "item")
    graph.edges.append(create_edge("observer", "collection", "sink", "collection"))
    graph.validate_self()

    valid = graph.edges.pop(2)
    _assert_branch_rejected(graph, "observer")
    invalid = create_edge("image", "image", "join", "false_input")
    with pytest.raises(InvalidEdgeError, match="observer"):
        graph.add_edge(invalid)
    assert invalid not in graph.edges
    graph.add_edge(valid)
    graph.validate_self()


@pytest.mark.parametrize(
    ("consumer", "via_if"),
    [(StringInvocation, False), (FixedCollectionTestInvocation, False), (StringInvocation, True)],
)
def test_structured_branch_unwired_item_keeps_its_type_through_collect_and_iterate(
    structured_branch: Graph, consumer: type[BaseInvocation], via_if: bool
):
    graph = structured_branch
    graph.nodes["observer"] = consumer(id="observer")
    graph.edges = graph.edges[:2]
    graph.add_node(CollectInvocation(id="items"))
    graph.add_node(IterateInvocation(id="each"))
    graph.add_edge(create_edge("entry", "value", "items", "item"))
    graph.add_edge(create_edge("items", "collection", "each", "collection"))
    graph.add_node(UnionCollectionTestInvocation(id="optional"))
    graph.add_edge(create_edge("each", "item", "optional", "value"))
    graph.validate_self()
    if via_if:
        graph.add_node(IfInvocation(id="relay", condition=True))
        graph.add_edge(create_edge("raw", "value", "relay", "false_input"))
        graph.add_edge(create_edge("relay", "value", "observer", "value"))
        wire = create_edge("each", "item", "relay", "true_input")
        reason = "relay.value.*observer.value"
    else:
        wire = create_edge("each", "item", "observer", "value")
        reason = "each.item.*observer.value"
    with pytest.raises(InvalidEdgeError, match=reason):
        graph.add_edge(wire)
    graph.edges.append(wire)
    _assert_branch_rejected(graph, reason)


def test_structured_branch_collect_preserves_none_when_numeric_items_widen(structured_branch: Graph):
    graph = structured_branch
    graph.nodes["entry"].condition = False
    graph.add_node(IntegerInvocation(id="integer"))
    graph.add_node(FloatInvocation(id="float", value=1.5))
    graph.add_node(CollectInvocation(id="items"))
    graph.add_node(CollectInvocation(id="combined"))
    graph.edges = [
        create_edge("integer", "value", "join", "true_input"),
        create_edge("entry", "value", "items", "item"),
        create_edge("items", "collection", "combined", "collection"),
        create_edge("float", "value", "combined", "item"),
    ]
    state = GraphExecutionState(graph=graph)
    run_session_with_mock_context(state)
    assert get_single_output_from_session(state, "combined").collection == [None, 1.5]


def test_structured_branch_unwired_item_reaches_for_item_only(structured_branch: Graph):
    graph = structured_branch
    graph.nodes["entry"].condition = False
    graph.add_node(CollectInvocation(id="items"))
    graph.add_node(ForInvocation(id="loop"))
    graph.add_node(ForReturnInvocation(id="loop_return"))
    graph.add_node(AddInvocation(id="add"))
    graph.add_node(StateGetInvocation(id="read_state", default=True))
    index = create_edge("loop", "index", "add", "a")
    graph.edges = [
        *graph.edges[:2],
        create_edge("entry", "value", "items", "item"),
        create_edge("items", "collection", "loop", "collection"),
        create_loop_linkage("loop", "loop_return"),
        index,
        create_edge("loop", "total", "add", "b"),
        create_edge("loop", "state", "read_state", "state"),
        create_edge("read_state", "value", "loop_return", "continue_condition"),
        create_edge("add", "value", "loop_return", "output"),
    ]
    state = GraphExecutionState(graph=graph)
    run_session_with_mock_context(state)
    assert get_single_output_from_session(state, "loop").output_collection == [1]

    graph.delete_edge(index)
    wire = create_edge("loop", "item", "add", "a")
    reason = r"Unwired Branch result.*loop\.item.*add\.a"
    with pytest.raises(InvalidEdgeError, match=reason):
        graph.add_edge(wire)
    graph.edges.append(wire)
    _assert_branch_rejected(graph, reason)


def test_structured_branch_unwired_for_return_reaches_final_collection_items(structured_branch: Graph):
    graph = structured_branch
    graph.nodes["entry"].condition = False
    graph.nodes["observer"] = AnyTypeTestInvocation(id="observer")
    graph.add_node(ForInvocation(id="loop", collection=[0]))
    graph.add_node(ForReturnInvocation(id="loop_return"))
    graph.add_node(IterateInvocation(id="each"))
    graph.add_node(AddInvocation(id="add"))
    linkage = create_loop_linkage("loop", "loop_return")
    graph.edges = [
        *graph.edges[:2],
        linkage,
        create_edge("loop", "state", "loop_return", "state"),
        create_edge("entry", "value", "loop_return", "output"),
        create_edge("loop", "output_collection", "each", "collection"),
        create_edge("each", "item", "observer", "value"),
    ]
    state = GraphExecutionState(graph=graph)
    run_session_with_mock_context(state)
    assert get_single_output_from_session(state, "observer").value is None

    wire = create_edge("each", "item", "add", "a")
    reason = r"Unwired Branch result.*each\.item.*add\.a"
    _assert_branch_edge_rejected(graph, wire, reason)
    graph.delete_edge(linkage)
    graph.add_edge(wire)
    _assert_branch_edge_rejected(graph, linkage, reason)
    graph.delete_edge(wire)
    graph.add_edge(linkage)
    graph.validate_self()


@pytest.mark.parametrize("port", ["item", "collection"])
def test_structured_branch_nested_collect_preserves_item_depth(structured_branch: Graph, port: str):
    graph = structured_branch
    graph.nodes["entry"].condition = False
    graph.add_node(CollectInvocation(id="items"))
    graph.add_node(CollectInvocation(id="combined"))
    graph.add_node(IterateInvocation(id="each"))
    graph.add_node(CollectionConcatInvocation(id="concat"))
    graph.edges = [
        *graph.edges[:2],
        create_edge("entry", "value", "items", "item"),
        create_edge("items", "collection", "combined", port),
        create_edge("combined", "collection", "each", "collection"),
    ]
    wire = create_edge("each", "item", "concat", "first")
    if port == "collection":
        reason = r"Unwired Branch result.*each\.item.*concat\.first"
        with pytest.raises(InvalidEdgeError, match=reason):
            graph.add_edge(wire)
        graph.edges.append(wire)
        _assert_branch_rejected(graph, reason)
    else:
        graph.add_edge(wire)
        state = GraphExecutionState(graph=graph)
        run_session_with_mock_context(state)
        assert get_single_output_from_session(state, "concat").collection == [None]


@pytest.mark.parametrize("port", ["first", "second"])
@pytest.mark.parametrize(
    "combine",
    [CollectionConcatInvocation, CollectionZipInvocation, CollectionCartesianInvocation],
    ids=["concat", "zip", "cartesian"],
)
def test_structured_branch_unwired_item_passes_through_collection_combiners(
    structured_branch: Graph, port: str, combine: type[BaseInvocation]
):
    graph = structured_branch
    graph.nodes["entry"].condition = False
    paired = combine is not CollectionConcatInvocation
    observer = NullableIntegerCollectionTestInvocation if paired else AnyTypeTestInvocation
    graph.nodes["observer"] = observer(id="observer")
    graph.add_node(CollectInvocation(id="items"))
    other_port = "second" if port == "first" else "first"
    graph.add_node(combine(id="combine", **({other_port: [1]} if paired else {})))
    graph.add_node(IterateInvocation(id="each"))
    consumer = IntegerCollectionInvocation(id="typed") if paired else AddInvocation(id="typed")
    graph.add_node(consumer)
    combine_wire = create_edge("items", "collection", "combine", port)
    graph.edges = [
        *graph.edges[:2],
        create_edge("entry", "value", "items", "item"),
        combine_wire,
        create_edge("combine", "collection", "each", "collection"),
        create_edge("each", "item", "observer", "value"),
    ]
    state = GraphExecutionState(graph=graph)
    run_session_with_mock_context(state)
    pair = [None, 1] if port == "first" else [1, None]
    assert get_single_output_from_session(state, "observer").value == (pair if paired else None)

    target_port = "collection" if paired else "a"
    wire = create_edge("each", "item", "typed", target_port)
    reason = rf"Unwired Branch result.*each\.item.*typed\.{target_port}"
    _assert_branch_edge_rejected(graph, wire, reason)

    graph.delete_edge(combine_wire)
    graph.add_edge(wire)
    _assert_branch_edge_rejected(graph, combine_wire, reason)


@pytest.mark.parametrize("cycle", ["condition", "leaf", "empty"])
def test_structured_branch_checks_implicit_precedence(structured_branch: Graph, cycle: str):
    graph = structured_branch
    if cycle == "condition":
        graph.add_node(BooleanInvocation(id="flag"))
        graph.branches["entry"].true_members.append("flag")
        graph.edges.append(create_edge("flag", "value", "entry", "condition"))
    elif cycle == "leaf":
        graph.add_node(StringInvocation(id="leaf"))
        graph.branches["entry"].true_members.append("leaf")
        graph.edges.append(create_edge("observer", "value", "leaf", "value"))
    else:
        graph.branches["entry"].true_members.clear()
        graph.nodes["raw"] = BooleanInvocation(id="raw")
        graph.nodes["enhance"] = BooleanInvocation(id="enhance")
        graph.edges[-1] = create_edge("entry", "value", "entry", "condition")
    _assert_branch_rejected(graph, "cycle.*(join|entry|leaf)")
    if cycle == "leaf":
        final = graph.edges.pop(3)
        with pytest.raises(InvalidEdgeError, match="cycle"):
            graph.add_edge(final)


@pytest.mark.parametrize("target", ["entry", "join", "enhance"])
def test_structured_branch_rejects_open_iterate_inputs(structured_branch: Graph, target: str):
    graph = structured_branch
    source = BooleanCollectionInvocation(id="source") if target == "entry" else StringCollectionInvocation(id="source")
    graph.add_node(source)
    graph.add_node(IterateInvocation(id="stream"))
    graph.edges.append(create_edge("source", "collection", "stream", "collection"))
    if target == "entry":
        graph.edges.append(create_edge("stream", "item", "entry", "condition"))
    elif target == "join":
        graph.edges[2] = create_edge("stream", "item", "join", "false_input")
    else:
        graph.edges[0] = create_edge("stream", "item", "enhance", "value")
    _assert_branch_rejected(graph, f"{target}.*root")


def test_structured_branch_condition_rejects_a_collection_of_booleans(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(BooleanCollectionInvocation(id="flags", collection=[True]))
    graph.edges.append(create_edge("flags", "collection", "entry", "condition"))
    _assert_branch_rejected(graph, "entry.condition")


def test_structured_branch_rejects_interactive_wire_reopening_a_frame(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(BooleanCollectionInvocation(id="flags", collection=[True]))
    graph.add_node(IterateInvocation(id="stream"))
    graph.add_edge(create_edge("flags", "collection", "stream", "collection"))
    with pytest.raises(InvalidEdgeError, match="entry.*root"):
        graph.add_edge(create_edge("stream", "item", "entry", "condition"))


def test_structured_branch_rejects_for_body_but_accepts_independent_loop_and_closed_capture(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(ForInvocation(id="for", collection=["raw"]))
    graph.add_node(ForReturnInvocation(id="end"))
    graph.edges.extend([create_loop_linkage("for", "end"), create_edge("for", "item", "end", "output")])
    graph.validate_self()
    graph.add_node(AnyTypeTestInvocation(id="capture"))
    graph.branches["entry"].false_members.append("capture")
    graph.edges.append(create_edge("for", "output_collection", "capture", "value"))
    graph.validate_self()
    graph.edges[-1] = create_edge("for", "item", "capture", "value")
    _assert_branch_rejected(graph, "capture.*root")


def test_structured_branch_collect_does_not_close_an_enclosing_for(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(ForInvocation(id="for", collection=["raw"]))
    graph.add_node(ForReturnInvocation(id="end"))
    graph.add_node(CollectInvocation(id="items"))
    graph.edges = [
        create_loop_linkage("for", "end"),
        create_edge("for", "item", "items", "item"),
        create_edge("items", "collection", "join", "true_input"),
        create_edge("raw", "value", "join", "false_input"),
        create_edge("entry", "value", "end", "output"),
    ]
    _assert_branch_rejected(graph, "join.*root")


def test_structured_branch_for_final_cannot_gate_its_own_return_through_a_leaf(structured_branch: Graph):
    graph = structured_branch
    graph.add_node(ForInvocation(id="for", collection=["raw"]))
    graph.add_node(ForReturnInvocation(id="end"))
    graph.add_node(AnyTypeTestInvocation(id="leaf"))
    graph.branches["entry"].true_members.append("leaf")
    graph.nodes["raw"] = BooleanInvocation(id="raw")
    graph.nodes["enhance"] = BooleanInvocation(id="enhance")
    graph.edges[-1:] = [
        create_edge("for", "item", "end", "output"),
        create_edge("for", "output_collection", "leaf", "value"),
        create_edge("entry", "value", "end", "continue_condition"),
    ]
    _assert_branch_edge_rejected(graph, create_loop_linkage("for", "end"), "cycle.*(join|end|leaf)")


def test_graph_validates_direct_for_boundary_pair():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    g.validate_self()


def test_graph_validates_for_boundary_pair_with_loop_linkage():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))
    g.add_edge(
        Edge(
            type="loop_linkage",
            source=EdgeConnection(node_id=loop.id, field="loop_linkage"),
            destination=EdgeConnection(node_id=body_return.id, field="loop_linkage"),
        )
    )

    g.validate_self()


def test_graph_round_trips_for_loop_linkage():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    restored = Graph.model_validate_json(g.model_dump_json())

    assert restored.edges[-1].type == "loop_linkage"
    assert restored.edges[-1].source.node_id == loop.id
    assert restored.edges[-1].destination.node_id == body_return.id


def test_graph_rejects_invalid_loop_linkage_endpoints():
    g = Graph()
    source = ForInvocation(id="source", collection=["a"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(source)
    g.add_node(body_return)
    g.edges.append(
        Edge(
            type="loop_linkage",
            source=EdgeConnection(node_id=source.id, field="item"),
            destination=EdgeConnection(node_id=body_return.id, field="loop_linkage"),
        )
    )
    with pytest.raises(InvalidEdgeError, match="Invalid loop linkage"):
        g.validate_self()


def test_graph_rejects_default_edges_using_loop_linkage_fields():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body_return)
    g.edges.extend(
        [
            create_loop_linkage(loop.id, body_return.id),
            create_edge(loop.id, "item", body_return.id, "loop_linkage"),
        ]
    )

    with pytest.raises(InvalidEdgeError, match="must use a loop_linkage edge"):
        g.validate_self()


def test_graph_rejects_duplicate_loop_linkage():
    g = Graph()
    first_loop = ForInvocation(id="first", collection=["a"])
    second_loop = ForInvocation(id="second", collection=["b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(first_loop)
    g.add_node(second_loop)
    g.add_node(body_return)
    g.edges.extend(
        [
            create_loop_linkage(first_loop.id, body_return.id),
            create_loop_linkage(second_loop.id, body_return.id),
        ]
    )
    with pytest.raises(InvalidEdgeError, match="exactly one loop linkage"):
        g.validate_self()


def test_graph_rejects_edge_to_for_scheduler_index():
    g = Graph()
    index_source = IntegerInvocation(id="index_source", value=99)
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(index_source)
    g.add_node(loop)
    g.add_node(body_return)
    g.edges.extend(
        [
            create_edge(index_source.id, "value", loop.id, "index"),
            create_edge(loop.id, "item", body_return.id, "output"),
            create_loop_linkage(loop.id, body_return.id),
        ]
    )

    with pytest.raises(InvalidEdgeError, match="direct input"):
        g.validate_self()


@pytest.mark.parametrize(
    ("node_type", "destination_field", "expected_message"),
    [
        ("for", "collection", "For loop may have only one collection input edge"),
        ("for", "state", "For loop may have only one state input edge"),
        ("for_return", "output", "ForReturn may have only one input edge per field"),
        ("for_return", "state", "ForReturn may have only one input edge per field"),
        ("for_return", "continue_condition", "ForReturn may have only one input edge per field"),
    ],
)
def test_graph_rejects_duplicate_loop_boundary_inputs(node_type, destination_field, expected_message):
    g = Graph()
    g.add_node(AnyTypeTestInvocation(id="first"))
    g.add_node(AnyTypeTestInvocation(id="second"))
    g.add_node(ForInvocation(id="for", collection=[1]))
    g.add_node(ForReturnInvocation(id="return"))
    g.edges.append(create_loop_linkage("for", "return"))
    if node_type == "for_return":
        g.edges.append(create_edge("for", "item", "return", "output"))
        source_ids = ["first", "second"]
        if destination_field == "state":
            g.edges.append(create_edge("for", "state", "return", "state"))
            source_ids = ["first", "second"]
    else:
        source_ids = ["first", "second"]
    g.edges.extend(
        create_edge(source_id, "value", "for" if node_type == "for" else "return", destination_field)
        for source_id in source_ids
    )

    with pytest.raises(InvalidEdgeError, match=expected_message):
        g.validate_self()


def test_graph_validates_nested_for_boundary_pair():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[["a"]]))
    g.add_node(AnyTypeTestInvocation(id="inner_collection"))
    g.add_node(ForInvocation(id="inner"))
    g.add_node(AnyTypeTestInvocation(id="inner_body"))
    g.add_node(ForReturnInvocation(id="inner_return"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_body", "value"))
    g.add_edge(create_edge("inner_body", "value", "inner_return", "output"))
    g.add_edge(create_edge("inner", "output_collection", "outer_return", "output"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    g.validate_self()


def test_for_body_path_resolution_uses_loop_linkage_for_ambiguous_reachable_returns():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a"])
    matching_return = ForReturnInvocation(id="matching-return")
    other_return = ForReturnInvocation(id="other-return")

    g.add_node(loop)
    g.add_node(matching_return)
    g.add_node(other_return)
    g.add_edge(create_edge(loop.id, "item", matching_return.id, "output"))
    g.add_edge(create_edge(loop.id, "item", other_return.id, "output"))
    g.add_edge(create_loop_linkage(loop.id, matching_return.id))

    body_path_to_return = g._get_for_body_path_to_return(loop.id, g.nx_graph_flat())

    assert body_path_to_return is not None
    assert body_path_to_return[1] == matching_return.id


def test_for_body_path_resolution_rejects_missing_loop_linkage():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a"])
    first_return = ForReturnInvocation(id="first-return")
    second_return = ForReturnInvocation(id="second-return")

    g.add_node(loop)
    g.add_node(first_return)
    g.add_node(second_return)
    g.add_edge(create_edge(loop.id, "item", first_return.id, "output"))
    g.add_edge(create_edge(loop.id, "item", second_return.id, "output"))

    assert g._get_for_body_path_to_return(loop.id, g.nx_graph_flat()) is None


def test_graph_rejects_missing_for_loop_linkage():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))

    with pytest.raises(InvalidEdgeError, match="exactly one loop linkage"):
        g.validate_self()


def test_graph_rejects_missing_for_return_loop_linkage():
    g = Graph()
    body_return = ForReturnInvocation(id="return")

    g.add_node(body_return)

    with pytest.raises(InvalidEdgeError, match="exactly one loop linkage"):
        g.validate_self()


def test_graph_validates_indirect_for_body():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body = PromptTestInvocation(id="body")
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body)
    g.add_node(body_return)
    g.add_edge(create_edge(body.id, "prompt", body_return.id, "output"))
    g.add_edge(create_edge(loop.id, "item", body.id, "prompt"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    g.validate_self()


def test_graph_validates_for_body_inputs_from_outside_body_boundary():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    external = PromptTestInvocation(id="external", prompt="outside")
    body = TextToImageTestInvocation(id="body")
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(external)
    g.add_node(body)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", body.id, "prompt"))
    g.add_edge(create_edge(external.id, "prompt", body.id, "prompt2"))
    g.add_edge(create_edge(body.id, "image", body_return.id, "output"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    g.validate_self()


def test_graph_rejects_for_body_inputs_from_external_iterator_scope():
    g = Graph()
    external_values = StringCollectionInvocation(id="external_values", collection=["external-a", "external-b"])
    external_iterate = IterateInvocation(id="external_iterate")
    external_adapter = PromptTestInvocation(id="external_adapter")
    loop = ForInvocation(id="for", collection=["loop-a", "loop-b"])
    body = TextToImageTestInvocation(id="body")
    body_return = ForReturnInvocation(id="return")

    g.add_node(external_values)
    g.add_node(external_iterate)
    g.add_node(external_adapter)
    g.add_node(loop)
    g.add_node(body)
    g.add_node(body_return)
    g.add_edge(create_edge(external_values.id, "collection", external_iterate.id, "collection"))
    g.add_edge(create_edge(external_iterate.id, "item", external_adapter.id, "prompt"))
    g.add_edge(create_edge(external_adapter.id, "prompt", body.id, "prompt2"))
    g.add_edge(create_edge(loop.id, "item", body.id, "prompt"))
    g.add_edge(create_edge(body.id, "image", body_return.id, "output"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="iterator-derived external inputs"):
        g.validate_self()


def test_graph_rejects_for_without_matching_return():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body = PromptTestInvocation(id="body")

    g.add_node(loop)
    g.add_node(body)
    g.add_edge(create_edge(loop.id, "item", body.id, "prompt"))

    with pytest.raises(InvalidEdgeError, match="exactly one loop linkage"):
        g.validate_self()


def test_graph_rejects_nested_for_until_linkage_exists():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    nested_loop = ForInvocation(id="nested_for", collection=["c", "d"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(nested_loop)
    g.add_node(body_return)
    g.add_edge(create_edge(nested_loop.id, "item", body_return.id, "output"))
    g.add_edge(create_edge(loop.id, "item", nested_loop.id, "collection"))

    with pytest.raises(InvalidEdgeError, match="exactly one loop linkage"):
        g.validate_self()


def test_graph_validates_deeper_nested_for_loops_with_one_child_per_boundary():
    g = Graph()
    outer = ForInvocation(id="outer", collection=[[]])
    outer_collection = AnyTypeTestInvocation(id="outer_collection")
    inner = ForInvocation(id="inner")
    inner_collection = AnyTypeTestInvocation(id="inner_collection")
    leaf = ForInvocation(id="leaf")
    leaf_body = AnyTypeTestInvocation(id="leaf_body")
    leaf_return = ForReturnInvocation(id="leaf_return")
    inner_return = ForReturnInvocation(id="inner_return")
    outer_return = ForReturnInvocation(id="outer_return")

    for node in (
        outer,
        outer_collection,
        inner,
        inner_collection,
        leaf,
        leaf_body,
        leaf_return,
        inner_return,
        outer_return,
    ):
        g.add_node(node)
    g.add_edge(create_edge("outer", "item", "outer_collection", "value"))
    g.add_edge(create_edge("outer_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "leaf", "collection"))
    g.add_edge(create_edge("leaf", "item", "leaf_body", "value"))
    g.add_edge(create_edge("leaf_body", "value", "leaf_return", "output"))
    g.add_edge(create_edge("leaf", "output_collection", "inner_return", "output"))
    g.add_edge(create_edge("inner", "output_collection", "outer_return", "output"))
    g.add_edge(create_loop_linkage("leaf", "leaf_return"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    g.validate_self()


def test_graph_validates_nested_for_with_shared_outer_continuation_path():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(AnyTypeTestInvocation(id="inner_collection"))
    g.add_node(ForInvocation(id="inner"))
    g.add_node(AnyTypeTestInvocation(id="inner_body"))
    g.add_node(ForReturnInvocation(id="inner_return"))
    g.add_node(AnyTypeTestInvocation(id="continuation"))
    g.add_node(AnyTypeTestInvocation(id="continuation_tail"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_body", "value"))
    g.add_edge(create_edge("inner_body", "value", "inner_return", "output"))
    g.add_edge(create_edge("inner", "output_collection", "continuation", "value"))
    g.add_edge(create_edge("continuation", "value", "continuation_tail", "value"))
    g.add_edge(create_edge("continuation_tail", "value", "outer_return", "output"))
    g.add_edge(create_edge("continuation_tail", "value", "outer_return", "continue_condition"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    g.validate_self()


def test_graph_validates_nested_for_return_continue_condition():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(AnyTypeTestInvocation(id="inner_collection"))
    g.add_node(ForInvocation(id="inner"))
    g.add_node(AnyTypeTestInvocation(id="inner_body"))
    g.add_node(AnyTypeTestInvocation(id="inner_condition"))
    g.add_node(ForReturnInvocation(id="inner_return"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_body", "value"))
    g.add_edge(create_edge("inner", "item", "inner_condition", "value"))
    g.add_edge(create_edge("inner_body", "value", "inner_return", "output"))
    g.add_edge(create_edge("inner_condition", "value", "inner_return", "continue_condition"))
    g.add_edge(create_edge("inner", "output_collection", "outer_return", "output"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    g.validate_self()


def test_graph_rejects_nested_for_return_continue_condition_from_external_scope():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(AnyTypeTestInvocation(id="inner_collection"))
    g.add_node(ForInvocation(id="inner"))
    g.add_node(AnyTypeTestInvocation(id="inner_body"))
    g.add_node(ForReturnInvocation(id="inner_return"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_node(AnyTypeTestInvocation(id="external_condition"))
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_body", "value"))
    g.add_edge(create_edge("inner_body", "value", "inner_return", "output"))
    g.add_edge(create_edge("inner", "output_collection", "outer_return", "output"))
    g.add_edge(create_edge("external_condition", "value", "outer_return", "continue_condition"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    with pytest.raises(InvalidEdgeError, match="Nested For loops"):
        g.validate_self()


def test_graph_rejects_nested_for_return_state_from_outer_scope():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(AnyTypeTestInvocation(id="inner_collection"))
    g.add_node(ForInvocation(id="inner"))
    g.add_node(AnyTypeTestInvocation(id="inner_body"))
    g.add_node(ForReturnInvocation(id="inner_return"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_body", "value"))
    g.add_edge(create_edge("inner_body", "value", "inner_return", "output"))
    g.add_edge(create_edge("outer", "state", "inner_return", "state"))
    g.add_edge(create_edge("inner", "output_collection", "outer_return", "output"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    with pytest.raises(InvalidEdgeError, match="Nested For loops"):
        g.validate_self()


def test_graph_rejects_nested_for_continuation_branch_without_outer_return():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(AnyTypeTestInvocation(id="inner_collection"))
    g.add_node(ForInvocation(id="inner"))
    g.add_node(AnyTypeTestInvocation(id="inner_body"))
    g.add_node(ForReturnInvocation(id="inner_return"))
    g.add_node(AnyTypeTestInvocation(id="continuation"))
    g.add_node(AnyTypeTestInvocation(id="dead_branch"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "inner_body", "value"))
    g.add_edge(create_edge("inner_body", "value", "inner_return", "output"))
    g.add_edge(create_edge("inner", "output_collection", "continuation", "value"))
    g.add_edge(create_edge("continuation", "value", "outer_return", "output"))
    g.add_edge(create_edge("continuation", "value", "dead_branch", "value"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    with pytest.raises(InvalidEdgeError, match="Nested For loops"):
        g.validate_self()


def test_graph_validates_independent_nested_for_children_with_explicit_fan_in():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(ForInvocation(id="first"))
    g.add_node(ForInvocation(id="second"))
    g.add_node(AnyTypeTestInvocation(id="first_body"))
    g.add_node(AnyTypeTestInvocation(id="second_body"))
    g.add_node(ForReturnInvocation(id="first_return"))
    g.add_node(ForReturnInvocation(id="second_return"))
    g.add_node(TwoAnyGraphTestInvocation(id="fan_in"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "first", "collection"))
    g.add_edge(create_edge("outer", "item", "second", "collection"))
    g.add_edge(create_edge("first", "item", "first_body", "value"))
    g.add_edge(create_edge("first_body", "value", "first_return", "output"))
    g.add_edge(create_edge("second", "item", "second_body", "value"))
    g.add_edge(create_edge("second_body", "value", "second_return", "output"))
    g.add_edge(create_edge("first", "output_collection", "fan_in", "first"))
    g.add_edge(create_edge("second", "output_collection", "fan_in", "second"))
    g.add_edge(create_edge("fan_in", "value", "outer_return", "output"))
    g.add_edge(create_loop_linkage("first", "first_return"))
    g.add_edge(create_loop_linkage("second", "second_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    g.validate_self()


def test_graph_rejects_multiple_direct_nested_for_children():
    g = Graph()
    g.add_node(ForInvocation(id="outer", collection=[[]]))
    g.add_node(ForInvocation(id="first"))
    g.add_node(ForInvocation(id="second"))
    g.add_node(ForReturnInvocation(id="first_return"))
    g.add_node(ForReturnInvocation(id="second_return"))
    g.add_node(ForReturnInvocation(id="outer_return"))
    g.add_edge(create_edge("outer", "item", "first", "collection"))
    g.add_edge(create_edge("outer", "item", "second", "collection"))
    g.add_edge(create_edge("first", "item", "first_return", "output"))
    g.add_edge(create_edge("second", "item", "second_return", "output"))
    g.add_edge(create_edge("first", "output_collection", "outer_return", "output"))
    g.add_edge(create_loop_linkage("first", "first_return"))
    g.add_edge(create_loop_linkage("second", "second_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    with pytest.raises(InvalidEdgeError, match="Nested For loops"):
        g.validate_self()


def test_graph_rejects_mixed_nested_for_and_iterate_body():
    g = Graph()
    outer = ForInvocation(id="outer", collection=[[]])
    inner_collection = AnyTypeTestInvocation(id="inner_collection")
    inner = ForInvocation(id="inner")
    iterate_collection = PolymorphicStringTestInvocation(id="iterate_collection")
    iterate = IterateInvocation(id="iterate")
    body = AnyTypeTestInvocation(id="body")
    collect = CollectInvocation(id="collect")
    inner_return = ForReturnInvocation(id="inner_return")
    outer_return = ForReturnInvocation(id="outer_return")

    for node in (
        outer,
        inner_collection,
        inner,
        iterate_collection,
        iterate,
        body,
        collect,
        inner_return,
        outer_return,
    ):
        g.add_node(node)
    g.add_edge(create_edge("outer", "item", "inner_collection", "value"))
    g.add_edge(create_edge("inner_collection", "value", "inner", "collection"))
    g.add_edge(create_edge("inner", "item", "iterate_collection", "value"))
    g.add_edge(create_edge("iterate_collection", "collection", "iterate", "collection"))
    g.add_edge(create_edge("iterate", "item", "body", "value"))
    g.add_edge(create_edge("body", "value", "collect", "item"))
    g.add_edge(create_edge("collect", "collection", "inner_return", "output"))
    g.add_edge(create_edge("inner", "output_collection", "outer_return", "output"))
    g.add_edge(create_loop_linkage("inner", "inner_return"))
    g.add_edge(create_loop_linkage("outer", "outer_return"))

    with pytest.raises(InvalidEdgeError, match="Nested For loops"):
        g.validate_self()


def test_graph_rejects_for_return_shared_by_two_loops():
    first = ForInvocation(id="first", collection=["a"])
    second = ForInvocation(id="second", collection=["b"])
    body_return = ForReturnInvocation(id="return")

    g = Graph(
        nodes={first.id: first, second.id: second, body_return.id: body_return},
        edges=[
            create_edge("first", "item", "return", "output"),
            create_edge("second", "item", "return", "output"),
            create_loop_linkage("first", "return"),
            create_loop_linkage("second", "return"),
        ],
    )

    with pytest.raises(InvalidEdgeError, match="exactly one loop linkage"):
        g.validate_self()


def test_graph_rejects_iterate_inside_for_body():
    g = Graph()
    loop = ForInvocation(id="for", collection=[["a", "b"]])
    collection_adapter = PolymorphicStringTestInvocation(id="collection_adapter")
    nested_iterate = IterateInvocation(id="nested_iterate")
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(collection_adapter)
    g.add_node(nested_iterate)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", collection_adapter.id, "value"))
    g.add_edge(create_edge(collection_adapter.id, "collection", nested_iterate.id, "collection"))
    g.add_edge(create_edge(nested_iterate.id, "item", body_return.id, "output"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="Iterate nodes inside For loop bodies"):
        g.validate_self()


def test_graph_rejects_iterate_collect_for_return_condition_without_scalar_aggregation():
    g = Graph()
    loop = ForInvocation(id="for", collection=[["a", "b"], ["c", "d"]])
    collection_adapter = PolymorphicStringTestInvocation(id="collection_adapter")
    nested_iterate = IterateInvocation(id="nested_iterate")
    body = AnyTypeTestInvocation(id="body")
    condition = AnyTypeTestInvocation(id="condition")
    collect = CollectInvocation(id="collect")
    body_return = ForReturnInvocation(id="return")

    for node in (loop, collection_adapter, nested_iterate, body, condition, collect, body_return):
        g.add_node(node)
    g.add_edge(create_edge(loop.id, "item", collection_adapter.id, "value"))
    g.add_edge(create_edge(collection_adapter.id, "collection", nested_iterate.id, "collection"))
    g.add_edge(create_edge(nested_iterate.id, "item", body.id, "value"))
    g.add_edge(create_edge(nested_iterate.id, "item", condition.id, "value"))
    g.add_edge(create_edge(body.id, "value", collect.id, "item"))
    g.add_edge(create_edge(collect.id, "collection", body_return.id, "output"))
    g.add_edge(create_edge(condition.id, "value", body_return.id, "continue_condition"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="Iterate nodes inside For loop bodies"):
        g.validate_self()


def test_graph_rejects_for_body_edges_that_escape_to_after_loop_nodes():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body = PromptTestInvocation(id="body")
    body_return = ForReturnInvocation(id="return")
    after = AnyTypeTestInvocation(id="after")

    g.add_node(loop)
    g.add_node(body)
    g.add_node(body_return)
    g.add_node(after)
    g.add_edge(create_edge(body.id, "prompt", body_return.id, "output"))
    g.add_edge(create_edge(loop.id, "item", body.id, "prompt"))
    g.add_edge(create_edge(body.id, "prompt", after.id, "value"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="escape"):
        g.validate_self()


def test_graph_rejects_for_iteration_branch_that_does_not_reach_return():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")
    after = AnyTypeTestInvocation(id="after")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_node(after)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))
    g.add_edge(create_edge(loop.id, "index", after.id, "value"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="terminate"):
        g.validate_self()


def test_graph_rejects_for_return_outputs_to_after_loop_nodes():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")
    after = AnyTypeTestInvocation(id="after")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_node(after)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))
    g.add_edge(create_edge(body_return.id, "output", after.id, "value"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="terminate"):
        g.validate_self()


def test_graph_rejects_final_scoped_for_output_into_body():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body_return = ForReturnInvocation(id="return")

    g.add_node(loop)
    g.add_node(body_return)
    g.add_edge(create_edge(loop.id, "item", body_return.id, "output"))
    g.add_edge(create_edge(loop.id, "final_state", body_return.id, "state"))
    g.add_edge(create_loop_linkage(loop.id, body_return.id))

    with pytest.raises(InvalidEdgeError, match="final-scoped"):
        g.validate_self()


def test_graph_rejects_final_scoped_for_output_through_branch_to_return():
    g = Graph()
    loop = ForInvocation(id="for", collection=["a", "b"])
    body = AnyTypeTestInvocation(id="body")
    body_return = ForReturnInvocation(id="return")
    downstream = AnyTypeTestInvocation(id="downstream")
    downstream_tail = AnyTypeTestInvocation(id="downstream_tail")

    for node in (loop, body, body_return, downstream, downstream_tail):
        g.add_node(node)
    g.edges.extend(
        [
            create_edge(loop.id, "item", body.id, "value"),
            create_edge(body.id, "value", body_return.id, "output"),
            create_edge(loop.id, "final_state", downstream.id, "value"),
            create_edge(downstream.id, "value", downstream_tail.id, "value"),
            create_edge(downstream_tail.id, "value", body_return.id, "state"),
            create_loop_linkage(loop.id, body_return.id),
        ]
    )

    with pytest.raises(InvalidEdgeError, match="final-scoped"):
        g.validate_self()


def test_connections_are_incompatible():
    from_node = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    from_field = "image"
    to_node = ESRGANInvocation(id="2")
    to_field = "strength"

    result = are_connections_compatible(from_node, from_field, to_node, to_field)

    assert result is False


def test_connections_incompatible_with_invalid_fields():
    from_node = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    from_field = "invalid_field"
    to_node = ESRGANInvocation(id="2")
    to_field = "image"

    # From field is invalid
    result = are_connections_compatible(from_node, from_field, to_node, to_field)
    assert result is False

    # To field is invalid
    from_field = "image"
    to_field = "invalid_field"

    result = are_connections_compatible(from_node, from_field, to_node, to_field)
    assert result is False


def test_graph_can_add_node():
    g = Graph()
    n = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.add_node(n)

    assert n.id in g.nodes


def test_graph_fails_to_add_node_with_duplicate_id():
    g = Graph()
    n = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.add_node(n)
    n2 = TextToImageTestInvocation(id="1", prompt="Banana sushi the second")

    with pytest.raises(NodeAlreadyInGraphError):
        g.add_node(n2)


def test_graph_updates_node():
    g = Graph()
    n = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.add_node(n)
    n2 = TextToImageTestInvocation(id="2", prompt="Banana sushi the second")
    g.add_node(n2)

    nu = TextToImageTestInvocation(id="1", prompt="Banana sushi updated")

    g.update_node("1", nu)

    assert g.nodes["1"].prompt == "Banana sushi updated"


def test_graph_fails_to_update_node_if_type_changes():
    g = Graph()
    n = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.add_node(n)
    n2 = ESRGANInvocation(id="2")
    g.add_node(n2)

    nu = ESRGANInvocation(id="1")

    with pytest.raises(TypeError):
        g.update_node("1", nu)


def test_graph_allows_non_conflicting_id_change():
    g = Graph()
    n = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.add_node(n)
    n2 = ESRGANInvocation(id="2")
    g.add_node(n2)
    e1 = create_edge(n.id, "image", n2.id, "image")
    g.add_edge(e1)

    nu = TextToImageTestInvocation(id="3", prompt="Banana sushi")
    g.update_node("1", nu)

    with pytest.raises(NodeNotFoundError):
        g.get_node("1")

    assert g.get_node("3").prompt == "Banana sushi"

    assert len(g.edges) == 1
    assert (
        Edge(source=EdgeConnection(node_id="3", field="image"), destination=EdgeConnection(node_id="2", field="image"))
        in g.edges
    )


def test_graph_fails_to_update_node_id_if_conflict():
    g = Graph()
    n = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.add_node(n)
    n2 = TextToImageTestInvocation(id="2", prompt="Banana sushi the second")
    g.add_node(n2)

    nu = TextToImageTestInvocation(id="2", prompt="Banana sushi")
    with pytest.raises(NodeAlreadyInGraphError):
        g.update_node("1", nu)


def test_graph_adds_edge():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "image", n2.id, "image")

    g.add_edge(e)

    assert e in g.edges


def test_graph_fails_to_add_edge_with_cycle():
    g = Graph()
    n1 = ESRGANInvocation(id="1")
    g.add_node(n1)
    e = create_edge(n1.id, "image", n1.id, "image")
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e)


def test_graph_fails_to_add_edge_with_long_cycle():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    n3 = ESRGANInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    e1 = create_edge(n1.id, "image", n2.id, "image")
    e2 = create_edge(n2.id, "image", n3.id, "image")
    e3 = create_edge(n3.id, "image", n2.id, "image")
    g.add_edge(e1)
    g.add_edge(e2)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e3)


def test_graph_fails_to_add_edge_with_missing_node_id():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e1 = create_edge("1", "image", "3", "image")
    e2 = create_edge("3", "image", "1", "image")
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e1)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e2)


def test_graph_fails_to_add_edge_when_destination_exists():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    n3 = ESRGANInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    e1 = create_edge(n1.id, "image", n2.id, "image")
    e2 = create_edge(n1.id, "image", n3.id, "image")
    e3 = create_edge(n2.id, "image", n3.id, "image")
    g.add_edge(e1)
    g.add_edge(e2)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e3)


def test_graph_fails_to_add_edge_with_mismatched_types():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e1 = create_edge("1", "image", "2", "strength")
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e1)


def test_graph_connects_collector():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = TextToImageTestInvocation(id="2", prompt="Banana sushi 2")
    n3 = CollectInvocation(id="3")
    n4 = ListPassThroughInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)

    e1 = create_edge("1", "image", "3", "item")
    e2 = create_edge("2", "image", "3", "item")
    e3 = create_edge("3", "collection", "4", "collection")
    g.add_edge(e1)
    g.add_edge(e2)
    g.add_edge(e3)


def test_graph_collector_accepts_if_output_when_both_branches_have_matching_type():
    graph = Graph()
    true_value = StringInvocation(id="true", value="true")
    false_value = StringInvocation(id="false", value="false")
    if_node = IfInvocation(id="if")
    collector = CollectInvocation(id="collect")
    consumer = PromptCollectionTestInvocation(id="consumer", collection=[])
    for node in (true_value, false_value, if_node, collector, consumer):
        graph.add_node(node)

    graph.add_edge(create_edge(true_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(false_value.id, "value", if_node.id, "false_input"))
    graph.add_edge(create_edge(if_node.id, "value", collector.id, "item"))
    graph.add_edge(create_edge(collector.id, "collection", consumer.id, "collection"))


def test_graph_collectors_accept_if_output_with_and_without_a_string_collection_seed():
    graph = Graph()
    true_value = StringInvocation(id="true", value="true")
    false_value = StringInvocation(id="false", value="false")
    if_node = IfInvocation(id="if")
    unseeded_collector = CollectInvocation(id="unseeded_collect")
    seeded_collector = CollectInvocation(id="seeded_collect")
    seed = StringCollectionInvocation(id="seed", collection=["existing"])
    unseeded_consumer = PromptCollectionTestInvocation(id="unseeded_consumer", collection=[])
    seeded_consumer = PromptCollectionTestInvocation(id="seeded_consumer", collection=[])
    for node in (
        true_value,
        false_value,
        if_node,
        unseeded_collector,
        seeded_collector,
        seed,
        unseeded_consumer,
        seeded_consumer,
    ):
        graph.add_node(node)

    graph.add_edge(create_edge(true_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(false_value.id, "value", if_node.id, "false_input"))
    graph.add_edge(create_edge(if_node.id, "value", unseeded_collector.id, "item"))
    graph.add_edge(create_edge(if_node.id, "value", seeded_collector.id, "item"))
    graph.add_edge(create_edge(seed.id, "collection", seeded_collector.id, "collection"))
    graph.add_edge(create_edge(unseeded_collector.id, "collection", unseeded_consumer.id, "collection"))
    graph.add_edge(create_edge(seeded_collector.id, "collection", seeded_consumer.id, "collection"))


def test_graph_rejects_if_output_when_its_branches_do_not_match_target_type():
    graph = Graph()
    true_value = StringInvocation(id="true", value="true")
    false_value = StringInvocation(id="false", value="false")
    if_node = IfInvocation(id="if")
    consumer = ImageToImageTestInvocation(id="consumer")
    for node in (true_value, false_value, if_node, consumer):
        graph.add_node(node)

    graph.add_edge(create_edge(true_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(false_value.id, "value", if_node.id, "false_input"))

    with pytest.raises(InvalidEdgeError, match="Field types are incompatible"):
        graph.add_edge(create_edge(if_node.id, "value", consumer.id, "image"))


def test_graph_rejects_if_branch_that_invalidates_existing_output_edge():
    graph = Graph()
    true_value = StringInvocation(id="true", value="true")
    false_value = IntegerInvocation(id="false", value=1)
    if_node = IfInvocation(id="if")
    consumer = ImageToImageTestInvocation(id="consumer")
    for node in (true_value, false_value, if_node, consumer):
        graph.add_node(node)

    graph.add_edge(create_edge(true_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(if_node.id, "value", consumer.id, "image"))

    false_branch_edge = create_edge(false_value.id, "value", if_node.id, "false_input")
    with pytest.raises(InvalidEdgeError):
        graph.add_edge(false_branch_edge)

    assert false_branch_edge not in graph.edges
    assert graph.is_valid()


def test_graph_rejects_if_branch_that_makes_collector_items_incompatible():
    graph = Graph()
    true_value = StringInvocation(id="true", value="true")
    false_value = IntegerInvocation(id="false", value=1)
    if_node = IfInvocation(id="if")
    collector = CollectInvocation(id="collect")
    seed = StringCollectionInvocation(id="seed", collection=["existing"])
    consumer = PromptCollectionTestInvocation(id="consumer", collection=[])
    for node in (true_value, false_value, if_node, collector, seed, consumer):
        graph.add_node(node)

    graph.add_edge(create_edge(true_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(if_node.id, "value", collector.id, "item"))
    graph.add_edge(create_edge(seed.id, "collection", collector.id, "collection"))
    graph.add_edge(create_edge(collector.id, "collection", consumer.id, "collection"))

    false_branch_edge = create_edge(false_value.id, "value", if_node.id, "false_input")
    with pytest.raises(InvalidEdgeError, match="Collector output type does not match collector input type"):
        graph.add_edge(false_branch_edge)

    assert false_branch_edge not in graph.edges
    assert graph.is_valid()


def test_graph_collector_accepts_literal_items_as_the_type_of_their_values():
    # A Literal output (FLUX loaders' max_seq_len: Literal[256, 512]) fed to a collector used to raise
    # TypeError from issubclass() on its values, which enqueue_batch returned as a 500.
    graph = Graph()
    graph.add_node(LiteralTestInvocation(id="literal"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(IntegerCollectionInvocation(id="ints"))
    graph.add_edge(create_edge("literal", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "ints", "collection"))
    assert graph.is_valid()


def test_graph_collector_rejects_literal_items_for_a_collection_of_another_type():
    graph = Graph()
    graph.add_node(LiteralTestInvocation(id="literal"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(StringCollectionInvocation(id="strings"))
    graph.add_edge(create_edge("literal", "value", "collect", "item"))
    with pytest.raises(InvalidEdgeError, match="matching type"):
        graph.add_edge(create_edge("collect", "collection", "strings", "collection"))


def test_graph_collector_accepts_optional_literal_items():
    graph = Graph()
    graph.add_node(LiteralTestInvocation(id="literal"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(StringCollectionInvocation(id="strings"))
    graph.add_edge(create_edge("literal", "optional_value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "strings", "collection"))
    assert graph.is_valid()


def test_batch_with_literal_collector_items_is_validated_without_type_error():
    # The enqueue path: a graph posted in a Batch is validated while the request body is parsed.
    graph = {
        "id": "g",
        "nodes": {
            "literal": {"id": "literal", "type": "test_literal"},
            "collect": {"id": "collect", "type": "collect"},
            "strings": {"id": "strings", "type": "string_collection"},
        },
        "edges": [
            {
                "source": {"node_id": "literal", "field": "value"},
                "destination": {"node_id": "collect", "field": "item"},
            },
            {
                "source": {"node_id": "collect", "field": "collection"},
                "destination": {"node_id": "strings", "field": "collection"},
            },
        ],
    }
    with pytest.raises(ValidationError, match="matching type"):
        Batch.model_validate({"graph": graph})


def _collect_type_form_items(graph: Graph, type_form_field: str, other_item: BaseInvocation) -> None:
    graph.add_node(TypeFormCollectionTestInvocation(id="type_forms"))
    graph.add_node(other_item)
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("type_forms", type_form_field, "collect", "item"))
    graph.add_edge(create_edge(other_item.id, "value", "collect", "item"))


def test_graph_collector_accepts_union_items_with_a_member_item_for_a_union_collection():
    # Union items next to another typed item used to reach issubclass() with the union, which
    # enqueue_batch returned as a 500.
    graph = Graph()
    _collect_type_form_items(graph, "union_items", IntegerInvocation(id="other"))
    graph.add_node(TypeFormCollectionTestInvocation(id="consumer"))
    graph.add_edge(create_edge("collect", "collection", "consumer", "union_items"))
    assert graph.is_valid()


def test_graph_collector_rejects_union_items_for_a_collection_of_one_member():
    graph = Graph()
    _collect_type_form_items(graph, "union_items", IntegerInvocation(id="other"))
    graph.add_node(IntegerCollectionInvocation(id="ints"))
    with pytest.raises(InvalidEdgeError, match="matching type"):
        graph.add_edge(create_edge("collect", "collection", "ints", "collection"))


def test_graph_collector_accepts_union_items_whose_members_subclass_the_collection_members():
    graph = Graph()
    _collect_type_form_items(graph, "derived_union_items", DerivedFieldTestInvocation(id="other"))
    graph.add_node(UnionItemCollectionTestInvocation(id="consumer"))
    graph.add_edge(create_edge("collect", "collection", "consumer", "value"))
    assert graph.is_valid()


@pytest.mark.parametrize(
    ("type_form_field", "other_item"),
    [
        pytest.param("union_items", FloatInvocation(id="other"), id="union-and-non-member"),
        pytest.param("nested_items", IntegerInvocation(id="other"), id="generic-and-class"),
        pytest.param("optional_nested_items", IntegerInvocation(id="other"), id="optional-generic-and-class"),
    ],
)
def test_graph_collector_rejects_unrelated_type_form_items_as_mixed_types(
    type_form_field: str, other_item: BaseInvocation
):
    graph = Graph()
    with pytest.raises(InvalidEdgeError, match="single type"):
        _collect_type_form_items(graph, type_form_field, other_item)


def _collect_type_form_collection(graph: Graph, type_form_field: str = "literal_items") -> None:
    graph.add_node(TypeFormCollectionTestInvocation(id="type_forms"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("type_forms", type_form_field, "collect", "collection"))


@pytest.mark.parametrize(
    ("type_form_field", "consumer", "field"),
    [
        pytest.param(
            "literal_items",
            TypeFormCollectionTestInvocation(id="consumer"),
            "wider_literal_items",
            id="literal-superset",
        ),
        pytest.param(
            "literal_items", StringCollectionInvocation(id="consumer"), "collection", id="class-of-every-value"
        ),
        # Each value of `Literal["a", 1]` fits a different member of `int | str`.
        pytest.param(
            "mixed_literal_items",
            TypeFormCollectionTestInvocation(id="consumer"),
            "union_items",
            id="literal-values-across-union-members",
        ),
        # bool subclasses int, and pydantic accepts `True` for `int`.
        pytest.param(
            "true_literal_items", IntegerCollectionInvocation(id="consumer"), "collection", id="bool-into-int"
        ),
        pytest.param(
            "nested_items",
            TypeFormCollectionTestInvocation(id="consumer"),
            "nested_items",
            id="same-parameterized-generic",
        ),
    ],
)
def test_graph_collector_accepts_collection_items_for_a_collection_holding_every_value(
    type_form_field: str, consumer: BaseInvocation, field: str
):
    graph = Graph()
    _collect_type_form_collection(graph, type_form_field)
    graph.add_node(consumer)
    graph.add_edge(create_edge("collect", "collection", "consumer", field))
    assert graph.is_valid()


def test_graph_collector_rejects_literal_collection_items_for_a_collection_missing_a_value():
    graph = Graph()
    _collect_type_form_collection(graph)
    graph.add_node(TypeFormCollectionTestInvocation(id="consumer"))
    with pytest.raises(InvalidEdgeError, match="matching type"):
        graph.add_edge(create_edge("collect", "collection", "consumer", "narrower_literal_items"))


def test_graph_collector_accepts_literal_collection_items_with_an_item_of_their_values_type():
    graph = Graph()
    _collect_type_form_collection(graph)
    graph.add_node(StringInvocation(id="string"))
    graph.add_node(StringCollectionInvocation(id="strings"))
    graph.add_edge(create_edge("string", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "strings", "collection"))
    assert graph.is_valid()


def test_batch_with_union_collector_items_is_validated_without_type_error():
    graph = {
        "id": "g",
        "nodes": {
            "type_forms": {"id": "type_forms", "type": "test_type_form_collection"},
            "int": {"id": "int", "type": "integer"},
            "collect": {"id": "collect", "type": "collect"},
            "ints": {"id": "ints", "type": "integer_collection"},
        },
        "edges": [
            {
                "source": {"node_id": "type_forms", "field": "union_items"},
                "destination": {"node_id": "collect", "field": "item"},
            },
            {
                "source": {"node_id": "int", "field": "value"},
                "destination": {"node_id": "collect", "field": "item"},
            },
            {
                "source": {"node_id": "collect", "field": "collection"},
                "destination": {"node_id": "ints", "field": "collection"},
            },
        ],
    }
    with pytest.raises(ValidationError, match="matching type"):
        Batch.model_validate({"graph": graph})


def test_graph_rejects_mixed_if_branch_types_for_collector_items():
    graph = Graph()
    string_value = StringInvocation(id="string", value="text")
    integer_value = IntegerInvocation(id="integer", value=1)
    if_node = IfInvocation(id="if")
    collector = CollectInvocation(id="collect")
    for node in (string_value, integer_value, if_node, collector):
        graph.add_node(node)

    graph.add_edge(create_edge(string_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(integer_value.id, "value", if_node.id, "false_input"))

    with pytest.raises(InvalidEdgeError, match="Collector input collection items must be of a single type"):
        graph.add_edge(create_edge(if_node.id, "value", collector.id, "item"))


@pytest.mark.parametrize("condition", [True, False])
def test_graph_accepts_and_runs_mixed_numeric_if_branches_through_iterator(condition: bool):
    graph = Graph()
    integer_value = IntegerInvocation(id="integer", value=2)
    float_value = FloatInvocation(id="float", value=3.5)
    if_node = IfInvocation(id="if", condition=condition)
    collector = CollectInvocation(id="collect")
    iterator = IterateInvocation(id="iterate")
    float_consumer = FloatInvocation(id="float_consumer")
    for node in (integer_value, float_value, if_node, collector, iterator, float_consumer):
        graph.add_node(node)

    graph.add_edge(create_edge(integer_value.id, "value", if_node.id, "true_input"))
    graph.add_edge(create_edge(float_value.id, "value", if_node.id, "false_input"))
    graph.add_edge(create_edge(if_node.id, "value", collector.id, "item"))
    graph.add_edge(create_edge(collector.id, "collection", iterator.id, "collection"))
    graph.add_edge(create_edge(iterator.id, "item", float_consumer.id, "value"))

    session = GraphExecutionState(graph=graph)
    run_session_with_mock_context(session)
    output = get_single_output_from_session(session, float_consumer.id)

    assert output.value == (2.0 if condition else 3.5)
    assert isinstance(output.value, float)


@pytest.mark.parametrize("through_if", [False, True], ids=["direct collector", "If branches"])
def test_graph_rejects_integer_iterator_output_for_mixed_numeric_collector(through_if: bool):
    integer_value = IntegerInvocation(id="integer", value=2)
    float_value = FloatInvocation(id="float", value=3.5)
    collector = CollectInvocation(id="collect")
    iterator = IterateInvocation(id="iterate")
    integer_consumer = IntegerInvocation(id="integer_consumer")
    nodes = [integer_value, float_value, collector, iterator, integer_consumer]
    graph = Graph(nodes={node.id: node for node in nodes})

    if through_if:
        if_node = IfInvocation(id="if")
        graph.add_node(if_node)
        graph.add_edge(create_edge(integer_value.id, "value", if_node.id, "true_input"))
        graph.add_edge(create_edge(float_value.id, "value", if_node.id, "false_input"))
        graph.add_edge(create_edge(if_node.id, "value", collector.id, "item"))
    else:
        graph.add_edge(create_edge(integer_value.id, "value", collector.id, "item"))
        graph.add_edge(create_edge(float_value.id, "value", collector.id, "item"))

    graph.add_edge(create_edge(collector.id, "collection", iterator.id, "collection"))
    invalid_output_edge = create_edge(iterator.id, "item", integer_consumer.id, "value")
    with pytest.raises(InvalidEdgeError, match="Iterator collection type must match all iterator output types"):
        graph.add_edge(invalid_output_edge)

    assert invalid_output_edge not in graph.edges


def test_graph_collector_rejects_new_input_that_invalidates_iterator_output():
    integer_source = IntegerInvocation(id="integer", value=1)
    float_source = FloatInvocation(id="float", value=2.5)
    collector = CollectInvocation(id="collect")
    iterator = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="sink")
    graph = Graph(nodes={node.id: node for node in (integer_source, float_source, collector, iterator, integer_sink)})
    graph.add_edge(create_edge(integer_source.id, "value", collector.id, "item"))
    graph.add_edge(create_edge(collector.id, "collection", iterator.id, "collection"))
    graph.add_edge(create_edge(iterator.id, "item", integer_sink.id, "value"))
    graph.validate_self()

    invalid_input_edge = create_edge(float_source.id, "value", collector.id, "item")
    with pytest.raises(InvalidEdgeError, match="Iterator input type does not match iterator output type"):
        graph.add_edge(invalid_input_edge)

    assert invalid_input_edge not in graph.edges
    graph.validate_self()


def test_graph_collector_rejects_new_input_that_invalidates_if_branch_iterator_output():
    integer_source = IntegerInvocation(id="integer", value=1)
    float_source = FloatInvocation(id="float", value=2.5)
    collector = CollectInvocation(id="collect")
    fallback = IntegerCollectionInvocation(id="fallback", collection=[2])
    if_node = IfInvocation(id="if")
    iterator = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="sink")
    graph = Graph(
        nodes={
            node.id: node
            for node in (integer_source, float_source, collector, fallback, if_node, iterator, integer_sink)
        }
    )
    graph.add_edge(create_edge(integer_source.id, "value", collector.id, "item"))
    graph.add_edge(create_edge(collector.id, "collection", if_node.id, "true_input"))
    graph.add_edge(create_edge(fallback.id, "collection", if_node.id, "false_input"))
    graph.add_edge(create_edge(if_node.id, "value", iterator.id, "collection"))
    graph.add_edge(create_edge(iterator.id, "item", integer_sink.id, "value"))
    graph.validate_self()

    invalid_input_edge = create_edge(float_source.id, "value", collector.id, "item")
    with pytest.raises(InvalidEdgeError, match="Iterator input type does not match iterator output type"):
        graph.add_edge(invalid_input_edge)

    assert invalid_input_edge not in graph.edges
    graph.validate_self()


def test_graph_collector_rejects_new_input_through_if_and_downstream_collector():
    integer_source = IntegerInvocation(id="integer", value=1)
    float_source = FloatInvocation(id="float", value=2.5)
    collector = CollectInvocation(id="collect")
    fallback = IntegerCollectionInvocation(id="fallback", collection=[2])
    if_node = IfInvocation(id="if")
    downstream_collector = CollectInvocation(id="downstream_collect")
    iterator = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="sink")
    graph = Graph(
        nodes={
            node.id: node
            for node in (
                integer_source,
                float_source,
                collector,
                fallback,
                if_node,
                downstream_collector,
                iterator,
                integer_sink,
            )
        }
    )
    graph.add_edge(create_edge(integer_source.id, "value", collector.id, "item"))
    graph.add_edge(create_edge(collector.id, "collection", if_node.id, "true_input"))
    graph.add_edge(create_edge(fallback.id, "collection", if_node.id, "false_input"))
    graph.add_edge(create_edge(if_node.id, "value", downstream_collector.id, "collection"))
    graph.add_edge(create_edge(downstream_collector.id, "collection", iterator.id, "collection"))
    graph.add_edge(create_edge(iterator.id, "item", integer_sink.id, "value"))
    graph.validate_self()

    invalid_input_edge = create_edge(float_source.id, "value", collector.id, "item")
    with pytest.raises(InvalidEdgeError, match="Iterator input type does not match iterator output type"):
        graph.add_edge(invalid_input_edge)

    assert invalid_input_edge not in graph.edges
    graph.validate_self()


def test_graph_add_edge_revalidates_upstream_collector_after_downstream_item_change():
    integer_collection = IntegerCollectionInvocation(id="integer_collection", collection=[1])
    iterate = IterateInvocation(id="iterate")
    upstream_collector = CollectInvocation(id="upstream_collect")
    downstream_collector = CollectInvocation(id="downstream_collect")
    float_source = FloatInvocation(id="float", value=2.5)
    nodes = (integer_collection, iterate, upstream_collector, downstream_collector, float_source)
    graph = Graph(
        nodes={node.id: node for node in nodes},
        edges=[
            create_edge(integer_collection.id, "collection", iterate.id, "collection"),
            create_edge(iterate.id, "item", upstream_collector.id, "item"),
            create_edge(upstream_collector.id, "collection", downstream_collector.id, "collection"),
        ],
    )
    graph.validate_self()
    invalid_edge = create_edge(float_source.id, "value", downstream_collector.id, "item")
    invalid_graph = Graph(nodes=graph.nodes, edges=[*graph.edges, invalid_edge])

    with pytest.raises(InvalidEdgeError, match="Invalid collector node .*matching type"):
        invalid_graph.validate_self()

    with pytest.raises(InvalidEdgeError, match="Collector output type does not match collector input type"):
        graph.add_edge(invalid_edge)

    assert invalid_edge not in graph.edges
    graph.validate_self()


@pytest.mark.parametrize("use_unresolved_if", [False, True], ids=["iterate", "unresolved-if"])
def test_graph_collector_rejects_item_that_invalidates_downstream_collector_connected_first(
    use_unresolved_if: bool,
):
    integer_collection = IntegerCollectionInvocation(id="integer_collection", collection=[1])
    iterate = IterateInvocation(id="iterate")
    integer = IntegerInvocation(id="integer", value=1)
    if_node = IfInvocation(id="if")
    upstream_collector = CollectInvocation(id="upstream_collect")
    downstream_collector = CollectInvocation(id="downstream_collect")
    float_source = FloatInvocation(id="float", value=2.5)
    relay_nodes = (integer, if_node) if use_unresolved_if else (integer_collection, iterate)
    nodes = (*relay_nodes, upstream_collector, downstream_collector, float_source)
    graph = Graph(nodes={node.id: node for node in nodes})
    graph.add_edge(create_edge(float_source.id, "value", downstream_collector.id, "item"))
    graph.add_edge(create_edge(upstream_collector.id, "collection", downstream_collector.id, "collection"))
    if use_unresolved_if:
        graph.add_edge(create_edge(integer.id, "value", if_node.id, "true_input"))
        invalid_edge = create_edge(if_node.id, "value", upstream_collector.id, "item")
    else:
        graph.add_edge(create_edge(integer_collection.id, "collection", iterate.id, "collection"))
        invalid_edge = create_edge(iterate.id, "item", upstream_collector.id, "item")
    invalid_graph = Graph(nodes=graph.nodes, edges=[*graph.edges, invalid_edge])

    with pytest.raises(InvalidEdgeError, match="Invalid collector node .*matching type"):
        invalid_graph.validate_self()

    with pytest.raises(InvalidEdgeError, match="Collector output type does not match collector input type"):
        graph.add_edge(invalid_edge)

    assert invalid_edge not in graph.edges


def test_graph_collector_edges_are_independent_of_add_order():
    integer_one = IntegerInvocation(id="integer_one", value=1)
    integer_two = IntegerInvocation(id="integer_two", value=2)
    float_source = FloatInvocation(id="float", value=2.5)
    first_collector = CollectInvocation(id="first_collect")
    second_collector = CollectInvocation(id="second_collect")
    nodes = (integer_one, integer_two, float_source, first_collector, second_collector)
    edge_by_name = {
        "integer_one": create_edge(integer_one.id, "value", first_collector.id, "item"),
        "integer_two": create_edge(integer_two.id, "value", second_collector.id, "item"),
        "collector_chain": create_edge(first_collector.id, "collection", second_collector.id, "collection"),
        "float": create_edge(float_source.id, "value", first_collector.id, "item"),
    }

    def build_graph(edge_order: list[str]) -> Graph:
        graph = Graph(nodes={node.id: node for node in nodes})
        for edge_name in edge_order:
            graph.add_edge(edge_by_name[edge_name])
        graph.validate_self()
        return graph

    first_order_graph = build_graph(["integer_one", "collector_chain", "integer_two", "float"])
    second_order_graph = build_graph(["integer_one", "float", "collector_chain", "integer_two"])

    assert set(first_order_graph.edges) == set(second_order_graph.edges)

    second_order_graph.update_node("float", FloatInvocation(id="float_replacement", value=3.5))

    assert "float" not in second_order_graph.nodes
    assert "float_replacement" in second_order_graph.nodes
    assert create_edge("float_replacement", "value", first_collector.id, "item") in second_order_graph.edges
    second_order_graph.validate_self()


def test_graph_update_node_reconnects_source_feeding_collector_chain():
    value = IntegerInvocation(id="value", value=1)
    first_collector = CollectInvocation(id="first_collect")
    middle_collector = CollectInvocation(id="middle_collect")
    last_collector = CollectInvocation(id="last_collect")
    graph = Graph(nodes={node.id: node for node in (value, first_collector, middle_collector, last_collector)})
    # The edge into last_collect comes first, so it is reconnected while first_collect still has no input.
    graph.add_edge(create_edge(value.id, "value", last_collector.id, "item"))
    graph.add_edge(create_edge(value.id, "value", first_collector.id, "item"))
    graph.add_edge(create_edge(first_collector.id, "collection", middle_collector.id, "collection"))
    graph.add_edge(create_edge(middle_collector.id, "collection", last_collector.id, "collection"))
    graph.validate_self()

    graph.update_node(value.id, IntegerInvocation(id="renamed_value", value=1))

    assert create_edge("renamed_value", "value", last_collector.id, "item") in graph.edges
    assert create_edge("renamed_value", "value", first_collector.id, "item") in graph.edges
    graph.validate_self()


def test_graph_validate_self_accepts_iterator_before_collectors_with_float_roots():
    float_source = FloatInvocation(id="float", value=2.5)
    downstream_collector = CollectInvocation(id="collector_y")
    upstream_collector = CollectInvocation(id="collector_x")
    first_iterate = IterateInvocation(id="iterate_1")
    second_iterate = IterateInvocation(id="iterate_2")
    # Keep iterators earlier in nodes order than the collectors, as in issue #9695.
    graph = Graph(
        nodes={
            node.id: node
            for node in (float_source, first_iterate, second_iterate, downstream_collector, upstream_collector)
        },
        edges=[
            create_edge(float_source.id, "value", downstream_collector.id, "item"),
            create_edge(downstream_collector.id, "collection", upstream_collector.id, "collection"),
            create_edge(upstream_collector.id, "collection", first_iterate.id, "collection"),
            create_edge(upstream_collector.id, "collection", second_iterate.id, "collection"),
        ],
    )

    graph.validate_self()


def test_graph_add_collection_input_revalidates_iterator_consumers():
    integer_source = IntegerInvocation(id="integer", value=1)
    float_collection = FloatCollectionInvocation(id="float_collection", collection=[2.5])
    collector = CollectInvocation(id="collect")
    iterate = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="integer_sink")
    graph = Graph(
        nodes={node.id: node for node in (integer_source, float_collection, collector, iterate, integer_sink)},
        edges=[
            create_edge(integer_source.id, "value", collector.id, "item"),
            create_edge(collector.id, "collection", iterate.id, "collection"),
            create_edge(iterate.id, "item", integer_sink.id, "value"),
        ],
    )
    graph.validate_self()
    invalid_edge = create_edge(float_collection.id, "collection", collector.id, "collection")

    with pytest.raises(InvalidEdgeError, match="Iterator input type does not match iterator output type"):
        graph.add_edge(invalid_edge)

    assert invalid_edge not in graph.edges
    graph.validate_self()


def test_graph_collector_edit_keeps_unresolved_if_paths_editable():
    first_value = IntegerInvocation(id="first", value=1)
    second_value = IntegerInvocation(id="second", value=2)
    fallback = IntegerCollectionInvocation(id="fallback", collection=[2])
    collector = CollectInvocation(id="collect")
    if_node = IfInvocation(id="if")
    iterate = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="sink")
    graph = Graph(
        nodes={
            node.id: node for node in (first_value, second_value, fallback, collector, if_node, iterate, integer_sink)
        },
        edges=[
            create_edge(first_value.id, "value", collector.id, "item"),
            create_edge(collector.id, "collection", if_node.id, "true_input"),
            create_edge(fallback.id, "collection", if_node.id, "false_input"),
            create_edge(if_node.id, "value", iterate.id, "collection"),
            create_edge(iterate.id, "item", integer_sink.id, "value"),
        ],
    )
    graph.validate_self()
    false_branch_edge = create_edge(fallback.id, "collection", if_node.id, "false_input")
    graph.delete_edge(false_branch_edge)
    second_edge = create_edge(second_value.id, "value", collector.id, "item")

    graph.add_edge(second_edge)

    assert second_edge in graph.edges
    assert false_branch_edge not in graph.edges


def test_graph_collector_edit_ignores_incomplete_upstream_collector():
    first_value = IntegerInvocation(id="first", value=1)
    second_value = IntegerInvocation(id="second", value=2)
    empty_collector = CollectInvocation(id="empty_collect")
    middle_collector = CollectInvocation(id="middle_collect")
    collector = CollectInvocation(id="collect")
    nodes = (first_value, second_value, empty_collector, middle_collector, collector)
    graph = Graph(nodes={node.id: node for node in nodes})
    graph.add_edge(create_edge(empty_collector.id, "collection", middle_collector.id, "collection"))
    graph.add_edge(create_edge(middle_collector.id, "collection", collector.id, "collection"))
    item_edge = create_edge(first_value.id, "value", collector.id, "item")

    graph.add_edge(item_edge)
    graph.add_edge(create_edge(second_value.id, "value", empty_collector.id, "item"))

    assert item_edge in graph.edges
    graph.validate_self()


def test_graph_validate_self_rejects_invalid_if_collector_iterator_graph():
    integer_one = IntegerInvocation(id="integer_one", value=1)
    float_value = FloatInvocation(id="float", value=2.5)
    fallback = IntegerCollectionInvocation(id="fallback", collection=[2])
    collector = CollectInvocation(id="collect")
    if_node = IfInvocation(id="if")
    downstream_collector = CollectInvocation(id="downstream_collect")
    iterate = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="sink")
    graph = Graph(
        nodes={
            node.id: node
            for node in (
                integer_one,
                float_value,
                fallback,
                collector,
                if_node,
                downstream_collector,
                iterate,
                integer_sink,
            )
        },
        edges=[
            create_edge(integer_one.id, "value", collector.id, "item"),
            create_edge(float_value.id, "value", collector.id, "item"),
            create_edge(collector.id, "collection", if_node.id, "true_input"),
            create_edge(fallback.id, "collection", if_node.id, "false_input"),
            create_edge(if_node.id, "value", downstream_collector.id, "collection"),
            create_edge(downstream_collector.id, "collection", iterate.id, "collection"),
            create_edge(iterate.id, "item", integer_sink.id, "value"),
        ],
    )

    with pytest.raises(InvalidEdgeError, match="Invalid iterator node .*type"):
        graph.validate_self()


def test_graph_update_node_restores_edges_after_reconnection_failure():
    integer_value = IntegerInvocation(id="integer", value=1)
    float_value = FloatInvocation(id="float", value=2.5)
    collector = CollectInvocation(id="collect")
    iterate = IterateInvocation(id="iterate")
    integer_sink = IntegerInvocation(id="sink")
    original_float_edge = create_edge(float_value.id, "value", collector.id, "item")
    graph = Graph(
        nodes={node.id: node for node in (integer_value, float_value, collector, iterate, integer_sink)},
        edges=[
            create_edge(integer_value.id, "value", collector.id, "item"),
            original_float_edge,
            create_edge(collector.id, "collection", iterate.id, "collection"),
            create_edge(iterate.id, "item", integer_sink.id, "value"),
        ],
    )
    original_nodes = dict(graph.nodes)
    original_edges = list(graph.edges)

    with pytest.raises(InvalidEdgeError, match="Iterator input type does not match iterator output type"):
        graph.update_node("float", FloatInvocation(id="float_replacement", value=3.5))

    assert graph.nodes == original_nodes
    assert graph.edges == original_edges
    assert graph._get_output_edges("float") == [original_float_edge]
    assert original_float_edge in graph._get_input_edges("collect", "item")


def test_graph_if_type_checks_use_inferred_collector_roots_for_typed_outputs():
    integer_one = IntegerInvocation(id="integer_one", value=1)
    float_one = FloatInvocation(id="float_one", value=2.5)
    fallback = IntegerCollectionInvocation(id="fallback", collection=[2])
    collector = CollectInvocation(id="collect")
    if_node = IfInvocation(id="if")
    integer_collection_sink = IntegerCollectionInvocation(id="integer_collection_sink", collection=[])
    nodes = (integer_one, float_one, fallback, collector, if_node, integer_collection_sink)
    base_edges = [
        create_edge(integer_one.id, "value", collector.id, "item"),
        create_edge(float_one.id, "value", collector.id, "item"),
        create_edge(collector.id, "collection", if_node.id, "true_input"),
        create_edge(fallback.id, "collection", if_node.id, "false_input"),
    ]
    invalid_edge = create_edge(if_node.id, "value", integer_collection_sink.id, "collection")
    graph = Graph(nodes={node.id: node for node in nodes}, edges=base_edges)

    with pytest.raises(InvalidEdgeError, match="Field types are incompatible"):
        graph.add_edge(invalid_edge)

    raw_graph = Graph(nodes={node.id: node for node in nodes}, edges=[*base_edges, invalid_edge])
    with pytest.raises(InvalidEdgeError, match="Edge source and target types do not match"):
        raw_graph.validate_self()


def test_graph_if_rejects_integer_collector_for_optional_image_collection():
    integer = IntegerInvocation(id="integer", value=1)
    collector = CollectInvocation(id="integer_collect")
    image_collection = ImageCollectionInvocation(id="image_collection")
    if_node = IfInvocation(id="if")
    image_sink = ImageCollectionInvocation(id="image_sink")
    nodes = (integer, collector, image_collection, if_node, image_sink)
    base_edges = [
        create_edge(integer.id, "value", collector.id, "item"),
        create_edge(collector.id, "collection", if_node.id, "true_input"),
        create_edge(image_collection.id, "collection", if_node.id, "false_input"),
    ]
    invalid_edge = create_edge(if_node.id, "value", image_sink.id, "collection")
    graph = Graph(nodes={node.id: node for node in nodes}, edges=base_edges)

    with pytest.raises(InvalidEdgeError, match="Field types are incompatible"):
        graph.add_edge(invalid_edge)

    raw_graph = Graph(nodes={node.id: node for node in nodes}, edges=[*base_edges, invalid_edge])
    with pytest.raises(InvalidEdgeError, match="Edge source and target types do not match"):
        raw_graph.validate_self()


def test_graph_if_accepts_matching_collector_branch_for_typed_integer_collection():
    integer = IntegerInvocation(id="integer", value=1)
    collector = CollectInvocation(id="integer_collect")
    fallback = IntegerCollectionInvocation(id="fallback", collection=[2])
    if_node = IfInvocation(id="if")
    sink = IntegerCollectionInvocation(id="sink", collection=[])
    graph = Graph(nodes={node.id: node for node in (integer, collector, fallback, if_node, sink)})
    for edge in (
        create_edge(integer.id, "value", collector.id, "item"),
        create_edge(collector.id, "collection", if_node.id, "true_input"),
        create_edge(fallback.id, "collection", if_node.id, "false_input"),
        create_edge(if_node.id, "value", sink.id, "collection"),
    ):
        graph.add_edge(edge)

    graph.validate_self()


def test_graph_collector_collection_accepts_unresolved_if_as_any():
    integer_collection = IntegerCollectionInvocation(id="integer_collection", collection=[1])
    if_node = IfInvocation(id="if")
    collector = CollectInvocation(id="collect")
    iterate = IterateInvocation(id="iterate")
    string_sink = StringInvocation(id="string_sink")
    graph = Graph(
        nodes={node.id: node for node in (integer_collection, if_node, collector, iterate, string_sink)},
        edges=[
            create_edge(integer_collection.id, "collection", if_node.id, "true_input"),
            create_edge(if_node.id, "value", collector.id, "collection"),
            create_edge(collector.id, "collection", iterate.id, "collection"),
            create_edge(iterate.id, "item", string_sink.id, "value"),
        ],
    )

    graph.validate_self()


def test_graph_collect_rejects_distinct_item_roots_from_if_branches():
    integer_source = IntegerInvocation(id="integer", value=1)
    integer_collector = CollectInvocation(id="integer_collect")
    string_collection = StringCollectionInvocation(id="string_collection", collection=["text"])
    if_node = IfInvocation(id="if")
    downstream_collector = CollectInvocation(id="downstream_collect")
    nodes = (integer_source, integer_collector, string_collection, if_node, downstream_collector)
    edges = [
        create_edge(integer_source.id, "value", integer_collector.id, "item"),
        create_edge(integer_collector.id, "collection", if_node.id, "true_input"),
        create_edge(string_collection.id, "collection", if_node.id, "false_input"),
    ]
    invalid_edge = create_edge(if_node.id, "value", downstream_collector.id, "collection")
    graph = Graph(nodes={node.id: node for node in nodes}, edges=edges)

    with pytest.raises(InvalidEdgeError, match="Collector input collection items must be of a single type"):
        graph.add_edge(invalid_edge)

    invalid_graph = Graph(nodes={node.id: node for node in nodes}, edges=[*edges, invalid_edge])
    with pytest.raises(InvalidEdgeError, match="Invalid collector node .*single type"):
        invalid_graph.validate_self()


def test_graph_collect_accepts_numeric_if_branch_roots():
    integer_source = IntegerInvocation(id="integer", value=1)
    integer_collector = CollectInvocation(id="integer_collect")
    float_collection = FloatCollectionInvocation(id="float_collection", collection=[2.5])
    if_node = IfInvocation(id="if")
    downstream_collector = CollectInvocation(id="downstream_collect")
    iterate = IterateInvocation(id="iterate")
    float_sink = FloatInvocation(id="sink", value=0.0)
    nodes = (
        integer_source,
        integer_collector,
        float_collection,
        if_node,
        downstream_collector,
        iterate,
        float_sink,
    )
    graph = Graph(
        nodes={node.id: node for node in nodes},
        edges=[
            create_edge(integer_source.id, "value", integer_collector.id, "item"),
            create_edge(integer_collector.id, "collection", if_node.id, "true_input"),
            create_edge(float_collection.id, "collection", if_node.id, "false_input"),
            create_edge(if_node.id, "value", downstream_collector.id, "collection"),
            create_edge(downstream_collector.id, "collection", iterate.id, "collection"),
            create_edge(iterate.id, "item", float_sink.id, "value"),
        ],
    )

    graph.validate_self()


def test_graph_collector_revalidation_ignores_unrelated_incomplete_nodes():
    first_source = StringInvocation(id="first", value="one")
    second_source = StringInvocation(id="second", value="two")
    collector = CollectInvocation(id="collect")
    unrelated_collector = CollectInvocation(id="unrelated_collect")
    unrelated_iterator = IterateInvocation(id="unrelated_iterate")
    graph = Graph(
        nodes={
            node.id: node for node in (first_source, second_source, collector, unrelated_collector, unrelated_iterator)
        }
    )

    first_edge = create_edge(first_source.id, "value", collector.id, "item")
    second_edge = create_edge(second_source.id, "value", collector.id, "item")
    graph.add_edge(first_edge)
    graph.add_edge(second_edge)

    assert first_edge in graph.edges
    assert second_edge in graph.edges


def test_graph_collector_validation_bounds_shared_if_type_resolution(monkeypatch: pytest.MonkeyPatch):
    layers = 6
    first_value = IntegerInvocation(id="first_value", value=1)
    second_value = IntegerInvocation(id="second_value", value=2)
    first_collector = CollectInvocation(id="collect_a_0")
    second_collector = CollectInvocation(id="collect_b_0")
    nodes = [first_value, second_value, first_collector, second_collector]
    edges = [
        create_edge(first_value.id, "value", first_collector.id, "item"),
        create_edge(second_value.id, "value", second_collector.id, "item"),
    ]
    previous_collectors = [first_collector, second_collector]

    for layer in range(1, layers + 1):
        if_node = IfInvocation(id=f"if_{layer}")
        current_collectors = [CollectInvocation(id=f"collect_{branch}_{layer}") for branch in ("a", "b")]
        nodes.extend([if_node, *current_collectors])
        edges.extend(
            [
                create_edge(previous_collectors[0].id, "collection", if_node.id, "true_input"),
                create_edge(previous_collectors[1].id, "collection", if_node.id, "false_input"),
                *[create_edge(if_node.id, "value", collector.id, "collection") for collector in current_collectors],
            ]
        )
        previous_collectors = current_collectors

    graph = Graph(nodes={node.id: node for node in nodes}, edges=edges)
    resolution_counts: list[int] = []
    active_resolution_counts: list[int] = []
    original_resolve_collection = Graph._resolve_collection_input_types
    original_resolve_collector = Graph._resolve_collector_input_types

    def count_collector_resolutions(
        graph: Graph,
        node_id: str,
        visited: set[str] | None = None,
        collector_input_types_cache: dict[str, set[Any]] | None = None,
    ) -> set[Any]:
        if active_resolution_counts:
            active_resolution_counts[-1] += 1
        return original_resolve_collector(graph, node_id, visited, collector_input_types_cache)

    def count_collection_resolutions(
        graph: Graph,
        collection_inputs: list[EdgeConnection],
        visited_collectors: set[str] | None = None,
        collector_input_types_cache: dict[str, set[Any]] | None = None,
    ) -> set[Any]:
        is_root_resolution = visited_collectors is None
        if is_root_resolution:
            active_resolution_counts.append(0)
        try:
            return original_resolve_collection(
                graph, collection_inputs, visited_collectors, collector_input_types_cache
            )
        finally:
            if is_root_resolution:
                resolution_counts.append(active_resolution_counts.pop())

    monkeypatch.setattr(Graph, "_resolve_collection_input_types", count_collection_resolutions)
    monkeypatch.setattr(Graph, "_resolve_collector_input_types", count_collector_resolutions)

    graph.validate_self()

    assert max(resolution_counts) <= 4 * layers


def test_graph_collector_chain_resolution_is_bounded_per_validation_walk(monkeypatch: pytest.MonkeyPatch):
    collector_count = 24
    source = IntegerInvocation(id="source", value=1)
    extra_source = IntegerInvocation(id="extra_source", value=2)
    collectors = [CollectInvocation(id=f"collect_{index}") for index in range(collector_count)]
    graph = Graph(nodes={node.id: node for node in (source, extra_source, *collectors)})
    graph.add_edge(create_edge(source.id, "value", collectors[0].id, "item"))
    for previous, current in zip(collectors, collectors[1:], strict=False):
        graph.add_edge(create_edge(previous.id, "collection", current.id, "collection"))
    graph.validate_self()

    resolution_count = 0
    original_resolve_collection = Graph._resolve_collection_input_types

    def count_collection_resolutions(
        graph: Graph,
        collection_inputs: list[EdgeConnection],
        visited_collectors: set[str] | None = None,
        collector_input_types_cache: dict[str, set[Any]] | None = None,
    ) -> set[Any]:
        nonlocal resolution_count
        resolution_count += 1
        return original_resolve_collection(graph, collection_inputs, visited_collectors, collector_input_types_cache)

    monkeypatch.setattr(Graph, "_resolve_collection_input_types", count_collection_resolutions)

    graph.add_edge(create_edge(extra_source.id, "value", collectors[0].id, "item"))

    assert resolution_count <= 2 * collector_count

    resolution_count = 0
    graph.validate_self()

    assert resolution_count <= 2 * collector_count


def test_graph_rejects_iterator_consumers_incompatible_with_if_collector_branches():
    graph = Graph()
    string_value = StringInvocation(id="string", value="text")
    image_value = ImageToImageTestInvocation(id="image")
    string_collector = CollectInvocation(id="string_collector")
    image_collector = CollectInvocation(id="image_collector")
    if_node = IfInvocation(id="if")
    iterator = IterateInvocation(id="iterator")
    string_sink = StringInvocation(id="string_sink")
    for node in (string_value, image_value, string_collector, image_collector, if_node, iterator, string_sink):
        graph.add_node(node)

    graph.add_edge(create_edge(string_value.id, "value", string_collector.id, "item"))
    graph.add_edge(create_edge(image_value.id, "image", image_collector.id, "item"))
    graph.add_edge(create_edge(string_collector.id, "collection", if_node.id, "true_input"))
    graph.add_edge(create_edge(image_collector.id, "collection", if_node.id, "false_input"))
    graph.add_edge(create_edge(if_node.id, "value", iterator.id, "collection"))

    with pytest.raises(InvalidEdgeError, match="Iterator output type does not match iterator input type"):
        graph.add_edge(create_edge(iterator.id, "item", string_sink.id, "value"))


@pytest.mark.parametrize("collector_count", [1, 3])
def test_graph_rejects_if_branch_that_invalidates_iterator_through_collectors(collector_count: int):
    true_value = StringInvocation(id="true", value="true")
    false_value = StringInvocation(id="false", value="false")
    if_node = IfInvocation(id="if")
    collectors = [CollectInvocation(id=f"collect_{index}") for index in range(collector_count)]
    iterator = IterateInvocation(id="iterator")
    image_sink = ImageToImageTestInvocation(id="image_sink")
    string_sink = StringInvocation(id="string_sink")
    nodes = [true_value, false_value, if_node, *collectors, iterator, image_sink, string_sink]
    image_edge = create_edge(iterator.id, "item", image_sink.id, "image")
    graph = Graph(
        nodes={node.id: node for node in nodes},
        edges=[
            create_edge(true_value.id, "value", if_node.id, "true_input"),
            create_edge(if_node.id, "value", collectors[0].id, "item"),
            *[
                create_edge(source.id, "collection", target.id, "collection")
                for source, target in zip(collectors, collectors[1:], strict=False)
            ],
            create_edge(collectors[-1].id, "collection", iterator.id, "collection"),
            image_edge,
        ],
    )
    graph.validate_self()
    original_edges = list(graph.edges)
    branch_edge = create_edge(false_value.id, "value", if_node.id, "false_input")

    with pytest.raises(InvalidEdgeError, match="[Ii]terator.*type"):
        graph.add_edge(branch_edge)

    assert graph.edges == original_edges
    graph.validate_self()

    graph.delete_edge(image_edge)
    graph.add_edge(create_edge(iterator.id, "item", string_sink.id, "value"))
    graph.add_edge(branch_edge)
    graph.validate_self()


def test_graph_if_branch_revalidates_only_affected_iterators_once(monkeypatch: pytest.MonkeyPatch):
    nodes = [
        StringInvocation(id="true", value="true"),
        StringInvocation(id="false", value="false"),
        IfInvocation(id="if"),
        CollectInvocation(id="first_collect"),
        CollectInvocation(id="second_collect"),
        IterateInvocation(id="affected_iterator"),
        StringInvocation(id="sink"),
        *[IterateInvocation(id=f"unrelated_{index}") for index in range(32)],
    ]
    graph = Graph(
        nodes={node.id: node for node in nodes},
        edges=[
            create_edge("true", "value", "if", "true_input"),
            create_edge("if", "value", "first_collect", "item"),
            create_edge("if", "value", "second_collect", "item"),
            create_edge("first_collect", "collection", "second_collect", "collection"),
            create_edge("second_collect", "collection", "affected_iterator", "collection"),
            create_edge("affected_iterator", "item", "sink", "value"),
        ],
    )
    validated_iterators: list[str] = []
    original_validate_iterator = Graph._is_iterator_connection_valid

    def count_iterator_validations(graph: Graph, node_id: str, *args: Any, **kwargs: Any):
        validated_iterators.append(node_id)
        return original_validate_iterator(graph, node_id, *args, **kwargs)

    monkeypatch.setattr(Graph, "_is_iterator_connection_valid", count_iterator_validations)
    graph.add_edge(create_edge("false", "value", "if", "false_input"))

    assert validated_iterators == ["affected_iterator"]


def test_graph_collector_validation_avoids_ordinary_source_allocations(monkeypatch: pytest.MonkeyPatch):
    item_sources = [StringInvocation(id=f"string_{index}", value="text") for index in range(16)]
    seed = StringCollectionInvocation(id="seed", collection=["seed"])
    collector = CollectInvocation(id="collect")
    consumer = PromptCollectionTestInvocation(id="consumer", collection=[])
    nodes = [*item_sources, seed, collector, consumer]
    edges = [create_edge(source.id, "value", collector.id, "item") for source in item_sources]
    edges.extend(
        [
            create_edge(seed.id, "collection", collector.id, "collection"),
            create_edge(collector.id, "collection", consumer.id, "collection"),
        ]
    )
    graph = Graph(nodes={node.id: node for node in nodes}, edges=edges)
    original_connection_init = EdgeConnection.__init__
    connection_allocations = 0

    def count_connection_allocations(connection: EdgeConnection, **kwargs: Any):
        nonlocal connection_allocations
        connection_allocations += 1
        original_connection_init(connection, **kwargs)

    monkeypatch.setattr(EdgeConnection, "__init__", count_connection_allocations)

    graph.validate_self()

    assert graph.edges == edges
    assert connection_allocations == 0


def test_graph_validation_bounds_shared_if_branch_validation_work(monkeypatch: pytest.MonkeyPatch):
    from invokeai.app.services.shared import graph as graph_facade

    true_value = StringInvocation(id="true", value="true")
    false_value = StringInvocation(id="false", value="false")
    nodes = {true_value.id: true_value, false_value.id: false_value}
    edges = []

    previous_if_id = "if_0"
    nodes[previous_if_id] = IfInvocation(id=previous_if_id)
    edges.extend(
        [
            create_edge(true_value.id, "value", previous_if_id, "true_input"),
            create_edge(false_value.id, "value", previous_if_id, "false_input"),
        ]
    )

    for index in range(1, 12):
        if_node_id = f"if_{index}"
        nodes[if_node_id] = IfInvocation(id=if_node_id)
        edges.extend(
            [
                create_edge(previous_if_id, "value", if_node_id, "true_input"),
                create_edge(previous_if_id, "value", if_node_id, "false_input"),
            ]
        )
        previous_if_id = if_node_id

    graph = Graph(nodes=nodes, edges=edges)
    compatibility_calls = 0
    branch_input_lookups = 0
    original_are_connections_compatible = graph_facade.are_connections_compatible
    original_get_input_edges = Graph._get_input_edges

    def count_compatibility_calls(*args, **kwargs):
        nonlocal compatibility_calls
        compatibility_calls += 1
        return original_are_connections_compatible(*args, **kwargs)

    def count_branch_input_lookups(graph: Graph, node_id: str, field: str | None = None, **kwargs: Any):
        nonlocal branch_input_lookups
        if field in ("true_input", "false_input"):
            branch_input_lookups += 1
        return original_get_input_edges(graph, node_id, field, **kwargs)

    monkeypatch.setattr(graph_facade, "are_connections_compatible", count_compatibility_calls)
    monkeypatch.setattr(Graph, "_get_input_edges", count_branch_input_lookups)
    graph.validate_self()

    if_node_count = sum(isinstance(node, IfInvocation) for node in nodes.values())
    assert branch_input_lookups <= len(edges) * if_node_count * 2
    assert compatibility_calls <= len(edges) * 2


def test_graph_rejects_collector_output_edge_before_input_edge():
    graph = Graph()
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(ListPassThroughInvocation(id="consumer"))

    with pytest.raises(InvalidEdgeError, match="Collector must have at least one item or collection input edge"):
        graph.add_edge(create_edge("collect", "collection", "consumer", "collection"))


# TODO: test that derived types mixed with base types are compatible


def test_graph_collector_invalid_with_varying_input_types():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = PromptTestInvocation(id="2", prompt="banana sushi 2")
    n3 = CollectInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)

    e1 = create_edge("1", "image", "3", "item")
    e2 = create_edge("2", "prompt", "3", "item")
    g.add_edge(e1)

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e2)


def test_graph_collector_invalid_with_varying_input_output():
    g = Graph()
    n1 = PromptTestInvocation(id="1", prompt="Banana sushi")
    n2 = PromptTestInvocation(id="2", prompt="Banana sushi 2")
    n3 = CollectInvocation(id="3")
    n4 = ListPassThroughInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)

    e1 = create_edge("1", "prompt", "3", "item")
    e2 = create_edge("2", "prompt", "3", "item")
    e3 = create_edge("3", "collection", "4", "collection")
    g.add_edge(e1)
    g.add_edge(e2)

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e3)


def test_graph_collector_invalid_with_non_list_output():
    g = Graph()
    n1 = PromptTestInvocation(id="1", prompt="Banana sushi")
    n2 = PromptTestInvocation(id="2", prompt="Banana sushi 2")
    n3 = CollectInvocation(id="3")
    n4 = PromptTestInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)

    e1 = create_edge("1", "prompt", "3", "item")
    e2 = create_edge("2", "prompt", "3", "item")
    e3 = create_edge("3", "collection", "4", "prompt")
    g.add_edge(e1)
    g.add_edge(e2)

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e3)


def test_graph_collector_can_chain_collection_input():
    g = Graph()
    n1 = PromptCollectionTestInvocation(id="1", collection=["Banana", "Sushi"])
    n2 = PromptTestInvocation(id="2", prompt="Ramen")
    n3 = CollectInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)

    g.add_edge(create_edge("1", "collection", "3", "collection"))
    g.add_edge(create_edge("2", "prompt", "3", "item"))

    session = GraphExecutionState(graph=g)
    run_session_with_mock_context(session)
    output = get_single_output_from_session(session, n3.id)

    assert isinstance(output, CollectInvocationOutput)
    assert output.collection == ["Banana", "Sushi", "Ramen"]


def test_graph_collector_chain_rejects_mismatched_item_type():
    g = Graph()
    n1 = PromptCollectionTestInvocation(id="1", collection=["Banana", "Sushi"])
    n2 = IntegerInvocation(id="2", value=7)
    n3 = CollectInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)

    g.add_edge(create_edge("1", "collection", "3", "collection"))
    with pytest.raises(InvalidEdgeError):
        g.add_edge(create_edge("2", "value", "3", "item"))


def test_graph_iterator_accepts_collector_chained_collection_input():
    g = Graph()
    n1 = PromptTestInvocation(id="1", prompt="Banana")
    n2 = CollectInvocation(id="2")
    n3 = CollectInvocation(id="3")
    n4 = IterateInvocation(id="4")
    n5 = PromptTestInvocation(id="5")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)
    g.add_node(n5)

    g.add_edge(create_edge("1", "prompt", "2", "item"))
    g.add_edge(create_edge("2", "collection", "3", "collection"))
    g.add_edge(create_edge("3", "collection", "4", "collection"))
    g.add_edge(create_edge("4", "item", "5", "prompt"))

    session = GraphExecutionState(graph=g)
    run_session_with_mock_context(session)

    output = get_single_output_from_session(session, n5.id)
    assert isinstance(output, PromptTestInvocationOutput)
    assert output.prompt == "Banana"


def test_graph_collector_chain_rejects_upstream_mismatch_added_late():
    g = Graph()
    n1 = CollectInvocation(id="1")
    n2 = CollectInvocation(id="2")
    n3 = PromptTestInvocation(id="3", prompt="typed-as-string")
    n4 = ColorInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)

    # Connect chain first while n1 is still untyped.
    g.add_edge(create_edge("1", "collection", "2", "collection"))
    # Constrain downstream collector to strings.
    g.add_edge(create_edge("3", "prompt", "2", "item"))
    # Now adding an incompatible type to the upstream collector must fail.
    with pytest.raises(InvalidEdgeError):
        g.add_edge(create_edge("4", "color", "1", "item"))


def test_graph_collector_rejects_mismatched_item_with_union_collection_input():
    g = Graph()
    n1 = UnionCollectionTestInvocation(id="1")
    n2 = CollectInvocation(id="2")
    n3 = ColorInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)

    g.add_edge(create_edge("1", "value", "2", "collection"))
    with pytest.raises(InvalidEdgeError):
        g.add_edge(create_edge("3", "color", "2", "item"))


# A collection input whose annotation is not a bare list: the item type lives in a union branch.
COLLECTION_TARGETS_WITH_LIST_BRANCH = [
    pytest.param(lambda: MetadataInvocation(id="target"), "items", id="list-first-union"),
    pytest.param(lambda: OptionalCollectionTestInvocation(id="target"), "value", id="optional-list"),
]


@pytest.mark.parametrize(("make_target", "field"), COLLECTION_TARGETS_WITH_LIST_BRANCH)
def test_graph_collector_rejects_mismatched_items_for_collection_union_input(make_target, field: str):
    g = Graph()
    g.add_node(IntegerInvocation(id="1", value=1))
    g.add_node(IntegerInvocation(id="2", value=2))
    g.add_node(CollectInvocation(id="collect"))
    g.add_node(make_target())
    g.add_edge(create_edge("1", "value", "collect", "item"))
    g.add_edge(create_edge("2", "value", "collect", "item"))

    with pytest.raises(InvalidEdgeError, match="matching type"):
        g.add_edge(create_edge("collect", "collection", "target", field))


def test_graph_collector_accepts_matching_items_for_list_first_union_input():
    g = Graph()
    g.add_node(MetadataItemInvocation(id="1", label="a", value=1))
    g.add_node(MetadataItemInvocation(id="2", label="b", value=2))
    g.add_node(CollectInvocation(id="collect"))
    g.add_node(MetadataInvocation(id="target"))
    g.add_edge(create_edge("1", "item", "collect", "item"))
    g.add_edge(create_edge("2", "item", "collect", "item"))

    g.add_edge(create_edge("collect", "collection", "target", "items"))


def test_graph_collector_accepts_matching_items_for_optional_list_input():
    g = Graph()
    g.add_node(StringInvocation(id="1", value="a"))
    g.add_node(CollectInvocation(id="collect"))
    g.add_node(OptionalCollectionTestInvocation(id="target"))
    g.add_edge(create_edge("1", "value", "collect", "item"))

    g.add_edge(create_edge("collect", "collection", "target", "value"))


# Collection inputs whose item type is a union, spelled with typing.Union and with PEP 604.
UNION_ITEM_COLLECTION_TARGETS = [
    pytest.param(UnionItemCollectionTestInvocation, id="typing-union"),
    pytest.param(Pep604UnionItemCollectionTestInvocation, id="pep604-union"),
]


@pytest.mark.parametrize("target_type", UNION_ITEM_COLLECTION_TARGETS)
def test_graph_collector_accepts_subclass_items_for_union_item_collection_input(target_type):
    g = Graph()
    g.add_node(DerivedFieldTestInvocation(id="1"))
    g.add_node(DerivedFieldTestInvocation(id="2"))
    g.add_node(CollectInvocation(id="collect"))
    g.add_node(target_type(id="target"))
    g.add_edge(create_edge("1", "value", "collect", "item"))
    g.add_edge(create_edge("2", "value", "collect", "item"))

    g.add_edge(create_edge("collect", "collection", "target", "value"))


@pytest.mark.parametrize("target_type", UNION_ITEM_COLLECTION_TARGETS)
def test_graph_collector_rejects_mismatched_items_for_union_item_collection_input(target_type):
    g = Graph()
    g.add_node(IntegerInvocation(id="1", value=1))
    g.add_node(CollectInvocation(id="collect"))
    g.add_node(target_type(id="target"))
    g.add_edge(create_edge("1", "value", "collect", "item"))

    with pytest.raises(InvalidEdgeError, match="matching type"):
        g.add_edge(create_edge("collect", "collection", "target", "value"))


def test_graph_connects_iterator():
    g = Graph()
    n1 = ListPassThroughInvocation(id="1")
    n2 = IterateInvocation(id="2")
    n3 = ImageToImageTestInvocation(id="3", prompt="Banana sushi")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)

    e1 = create_edge("1", "collection", "2", "collection")
    e2 = create_edge("2", "item", "3", "image")
    g.add_edge(e1)
    g.add_edge(e2)


# TODO: TEST INVALID ITERATOR SCENARIOS


def test_graph_iterator_invalid_if_multiple_inputs():
    g = Graph()
    n1 = ListPassThroughInvocation(id="1")
    n2 = IterateInvocation(id="2")
    n3 = ImageToImageTestInvocation(id="3", prompt="Banana sushi")
    n4 = ListPassThroughInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)

    e1 = create_edge("1", "collection", "2", "collection")
    e2 = create_edge("2", "item", "3", "image")
    e3 = create_edge("4", "collection", "2", "collection")
    g.add_edge(e1)
    g.add_edge(e2)

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e3)


def test_graph_iterator_invalid_if_input_not_list():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = IterateInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)

    e1 = create_edge("1", "collection", "2", "collection")

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e1)


def test_graph_iterator_invalid_if_output_and_input_types_different():
    g = Graph()
    n1 = ListPassThroughInvocation(id="1")
    n2 = IterateInvocation(id="2")
    n3 = PromptTestInvocation(id="3", prompt="Banana sushi")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)

    e1 = create_edge("1", "collection", "2", "collection")
    e2 = create_edge("2", "item", "3", "prompt")
    g.add_edge(e1)

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e2)


def test_graph_validates():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e1 = create_edge("1", "image", "2", "image")
    g.add_edge(e1)

    assert g.is_valid() is True


def test_graph_invalid_if_edges_reference_missing_nodes():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    g.nodes[n1.id] = n1
    e1 = create_edge("1", "image", "2", "image")
    g.edges.append(e1)

    assert g.is_valid() is False


def test_graph_invalid_if_has_cycle():
    g = Graph()
    n1 = ESRGANInvocation(id="1")
    n2 = ESRGANInvocation(id="2")
    g.nodes[n1.id] = n1
    g.nodes[n2.id] = n2
    e1 = create_edge("1", "image", "2", "image")
    e2 = create_edge("2", "image", "1", "image")
    g.edges.append(e1)
    g.edges.append(e2)

    assert g.is_valid() is False


def test_graph_invalid_with_invalid_connection():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.nodes[n1.id] = n1
    g.nodes[n2.id] = n2
    e1 = create_edge("1", "image", "2", "strength")
    g.edges.append(e1)

    assert g.is_valid() is False


def test_graph_edge_indexes_follow_direct_edge_list_mutation():
    graph = Graph()
    range_node = PromptCollectionTestInvocation(id="range", collection=["one"])
    iterate_node = IterateInvocation(id="iterate")
    graph.add_node(range_node)
    graph.add_node(iterate_node)
    graph.add_edge(create_edge("range", "collection", "iterate", "collection"))

    assert len(graph._get_input_edges("iterate")) == 1

    graph.edges.clear()

    assert graph._get_input_edges("iterate") == []
    with pytest.raises(InvalidEdgeError):
        graph.validate_self()


def test_graph_edge_indexes_follow_edge_list_replacement():
    edge = create_edge("source", "value", "destination", "value")
    graph = Graph(edges=[edge])
    assert graph._get_output_edges("source") == [edge]

    graph.edges = []

    assert graph._get_output_edges("source") == []


def test_graph_edge_indexes_follow_partially_failed_edge_list_mutation():
    first_edge = create_edge("source", "value", "first", "value")
    second_edge = create_edge("source", "value", "second", "value")
    graph = Graph(edges=[first_edge])
    graph._get_output_edges("source")

    def failing_edges():
        yield second_edge
        raise RuntimeError("failed while extending edges")

    with pytest.raises(RuntimeError):
        graph.edges.extend(failing_edges())

    assert graph._get_output_edges("source") == [first_edge, second_edge]


def test_graph_copy_rebinds_edge_list_invalidation():
    edge = create_edge("source", "value", "destination", "value")
    original = Graph(edges=[edge])
    copied = original.model_copy()
    copied._get_output_edges("source")

    copied.edges.clear()

    assert copied._get_output_edges("source") == []
    assert original._get_output_edges("source") == [edge]


@pytest.mark.parametrize("copy_graph", [copy.copy, copy.deepcopy])
def test_graph_python_copy_rebinds_edge_list_invalidation(copy_graph):
    edge = create_edge("source", "value", "destination", "value")
    original = Graph(edges=[edge])
    copied = copy_graph(original)
    copied._get_output_edges("source")

    copied.edges.clear()

    assert copied._get_output_edges("source") == []
    assert original._get_output_edges("source") == [edge]


def test_graph_pickle_rebinds_edge_list_invalidation():
    edge = create_edge("source", "value", "destination", "value")
    graph = Graph(edges=[edge])

    restored = pickle.loads(pickle.dumps(graph))
    restored._get_output_edges("source")
    restored.edges.clear()

    assert restored._get_output_edges("source") == []


def test_graph_edges_cannot_be_mutated_after_indexing():
    edge = create_edge("source", "value", "destination", "value")
    graph = Graph(edges=[edge])
    graph._get_output_edges("source")

    with pytest.raises(ValidationError):
        edge.source.node_id = "different-source"

    assert graph._get_output_edges("source") == [edge]


def test_graph_equality_ignores_adjacency_cache_state():
    left = Graph(id="same")
    right = Graph(id="same")

    left._get_input_edges("missing")

    assert left == right


def test_graph_gets_networkx_graph():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "image", n2.id, "image")
    g.add_edge(e)

    nxg = g.nx_graph()

    assert "1" in nxg.nodes
    assert "2" in nxg.nodes
    assert ("1", "2") in nxg.edges


# TODO: Graph serializes and deserializes
def test_graph_can_serialize():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ESRGANInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "image", n2.id, "image")
    g.add_edge(e)

    # Not throwing on this line is sufficient
    _ = g.model_dump_json()


def test_graph_can_deserialize():
    g = Graph()
    n1 = TextToImageTestInvocation(id="1", prompt="Banana sushi")
    n2 = ImageToImageTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "image", n2.id, "image")
    g.add_edge(e)

    json = g.model_dump_json()
    GraphValidator = TypeAdapter(Graph)
    g2 = GraphValidator.validate_json(json)

    assert g2 is not None
    assert g2.nodes["1"] is not None
    assert g2.nodes["2"] is not None
    assert len(g2.edges) == 1
    assert g2.edges[0].source.node_id == "1"
    assert g2.edges[0].source.field == "image"
    assert g2.edges[0].destination.node_id == "2"
    assert g2.edges[0].destination.field == "image"


def test_invocation_decorator():
    invocation_type = "test_invocation_decorator"
    title = "Test Invocation"
    tags = ["first", "second", "third"]
    category = "category"
    version = "1.2.3"

    @invocation(invocation_type, title=title, tags=tags, category=category, version=version)
    class TestInvocation(BaseInvocation):
        def invoke(self) -> PromptTestInvocationOutput:
            pass

    schema = TestInvocation.model_json_schema()

    assert schema.get("title") == title
    assert schema.get("tags") == tags
    assert schema.get("category") == category
    assert schema.get("version") == version
    assert TestInvocation(id="1").type == invocation_type  # type: ignore (type is dynamically added)


def test_invocation_version_must_be_semver():
    valid_version = "1.0.0"
    invalid_version = "not_semver"

    @invocation("test_invocation_version_valid", version=valid_version)
    class ValidVersionInvocation(BaseInvocation):
        def invoke(self) -> PromptTestInvocationOutput:
            pass

    with pytest.raises(InvalidVersionError):

        @invocation("test_invocation_version_invalid", version=invalid_version)
        class InvalidVersionInvocation(BaseInvocation):
            def invoke(self):
                pass


def test_invocation_output_decorator():
    output_type = "test_output"

    @invocation_output(output_type)
    class TestOutput(BaseInvocationOutput):
        pass

    assert TestOutput().type == output_type  # type: ignore (type is dynamically added)


def test_floats_accept_ints():
    g = Graph()
    n1 = IntegerInvocation(id="1", value=1)
    n2 = FloatInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "value", n2.id, "value")

    # Not throwing on this line is sufficient
    g.add_edge(e)


def test_ints_do_not_accept_floats():
    g = Graph()
    n1 = FloatInvocation(id="1", value=1.0)
    n2 = IntegerInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "value", n2.id, "value")

    with pytest.raises(InvalidEdgeError):
        g.add_edge(e)


def test_polymorphic_accepts_single():
    g = Graph()
    n1 = StringInvocation(id="1", value="banana")
    n2 = PolymorphicStringTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e1 = create_edge(n1.id, "value", n2.id, "value")
    # Not throwing on this line is sufficient
    g.add_edge(e1)


def test_polymorphic_accepts_collection_of_same_base_type():
    g = Graph()
    n1 = PromptCollectionTestInvocation(id="1", collection=["banana", "sundae"])
    n2 = PolymorphicStringTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e1 = create_edge(n1.id, "collection", n2.id, "value")
    # Not throwing on this line is sufficient
    g.add_edge(e1)


def test_polymorphic_does_not_accept_collection_of_different_base_type():
    g = Graph()
    n1 = FloatCollectionInvocation(id="1", collection=[1.0, 2.0, 3.0])
    n2 = PolymorphicStringTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e1 = create_edge(n1.id, "collection", n2.id, "value")
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e1)


def test_polymorphic_does_not_accept_generic_collection():
    g = Graph()
    n1 = IntegerInvocation(id="1", value=1)
    n2 = IntegerInvocation(id="2", value=2)
    n3 = CollectInvocation(id="3")
    n4 = PolymorphicStringTestInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)
    e1 = create_edge(n1.id, "value", n3.id, "item")
    e2 = create_edge(n2.id, "value", n3.id, "item")
    e3 = create_edge(n3.id, "collection", n4.id, "value")
    g.add_edge(e1)
    g.add_edge(e2)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(e3)


def test_any_accepts_integer():
    g = Graph()
    n1 = IntegerInvocation(id="1", value=1)
    n2 = AnyTypeTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "value", n2.id, "value")
    # Not throwing on this line is sufficient
    g.add_edge(e)


def test_any_accepts_string():
    g = Graph()
    n1 = StringInvocation(id="1", value="banana sundae")
    n2 = AnyTypeTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "value", n2.id, "value")
    # Not throwing on this line is sufficient
    g.add_edge(e)


def test_any_accepts_generic_collection():
    g = Graph()
    n1 = IntegerInvocation(id="1", value=1)
    n2 = IntegerInvocation(id="2", value=2)
    n3 = CollectInvocation(id="3")
    n4 = AnyTypeTestInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)
    e1 = create_edge(n1.id, "value", n3.id, "item")
    e2 = create_edge(n2.id, "value", n3.id, "item")
    e3 = create_edge(n3.id, "collection", n4.id, "value")
    g.add_edge(e1)
    g.add_edge(e2)
    # Not throwing on this line is sufficient
    g.add_edge(e3)


def test_any_accepts_prompt_collection():
    g = Graph()
    n1 = PromptCollectionTestInvocation(id="1", collection=["banana", "sundae"])
    n2 = AnyTypeTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "collection", n2.id, "value")
    # Not throwing on this line is sufficient
    g.add_edge(e)


def test_any_accepts_any():
    g = Graph()
    n1 = AnyTypeTestInvocation(id="1")
    n2 = AnyTypeTestInvocation(id="2")
    g.add_node(n1)
    g.add_node(n2)
    e = create_edge(n1.id, "value", n2.id, "value")
    # Not throwing on this line is sufficient
    g.add_edge(e)


def test_iterate_accepts_collection():
    g = Graph()
    n1 = IntegerInvocation(id="1", value=1)
    n2 = IntegerInvocation(id="2", value=2)
    n3 = CollectInvocation(id="3")
    n4 = IterateInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)
    e1 = create_edge(n1.id, "value", n3.id, "item")
    e2 = create_edge(n2.id, "value", n3.id, "item")
    e3 = create_edge(n3.id, "collection", n4.id, "collection")
    g.add_edge(e1)
    g.add_edge(e2)
    g.add_edge(e3)


def test_iterate_accepts_collection_from_any_only_collector():
    g = Graph()
    n1 = AnyTypeTestInvocation(id="1")
    n2 = CollectInvocation(id="2")
    n3 = IterateInvocation(id="3")
    n4 = AnyTypeTestInvocation(id="4")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)
    e1 = create_edge(n1.id, "value", n2.id, "item")
    e2 = create_edge(n2.id, "collection", n3.id, "collection")
    e3 = create_edge(n3.id, "item", n4.id, "value")
    g.add_edge(e1)
    g.add_edge(e2)
    g.add_edge(e3)


def test_iterate_validates_collection_inputs_against_iterator_outputs():
    g = Graph()
    n1 = IntegerInvocation(id="1", value=1)
    n2 = IntegerInvocation(id="2", value=2)
    n3 = CollectInvocation(id="3")
    n4 = IterateInvocation(id="4")
    n5 = AddInvocation(id="5")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    g.add_node(n4)
    g.add_node(n5)
    e1 = create_edge(n1.id, "value", n3.id, "item")
    e2 = create_edge(n2.id, "value", n3.id, "item")
    e3 = create_edge(n3.id, "collection", n4.id, "collection")
    e4 = create_edge(n4.id, "item", n5.id, "a")
    g.add_edge(e1)
    g.add_edge(e2)
    g.add_edge(e3)
    # Not throwing on this line indicates the collector's input types validated successfully against the iterator's output types
    g.add_edge(e4)
    with pytest.raises(InvalidEdgeError, match="Iterator collection type must match all iterator output types"):
        # Connect iterator to a node with a different type than the collector inputs which is not allowed
        n6 = ColorInvocation(id="6")
        g.add_node(n6)
        e5 = create_edge(n4.id, "item", n6.id, "color")
        g.add_edge(e5)


def test_graph_can_generate_schema():
    # Not throwing on this line is sufficient
    # NOTE: if this test fails, it's PROBABLY because a new invocation type is breaking schema generation
    models_json_schema([(Graph, "serialization")])


def test_nodes_must_implement_invoke_method():
    with pytest.raises(ValueError, match='must implement the "invoke" method'):

        @invocation("test_no_invoke_method", version="1.0.0")
        class NoInvokeMethodInvocation(BaseInvocation):
            pass


def test_nodes_must_return_invocation_output():
    with pytest.raises(ValueError, match="must have a return annotation of a subclass of BaseInvocationOutput"):

        @invocation("test_no_output", version="1.0.0")
        class NoOutputInvocation(BaseInvocation):
            def invoke(self) -> str:
                return "foo"


@pytest.mark.platform_independent
def test_nodes_must_return_invocation_output_under_optimized_python():
    result = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            textwrap.dedent(
                """
                from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation

                try:
                    @invocation("test_no_output_optimized", version="1.0.0")
                    class NoOutputInvocation(BaseInvocation):
                        def invoke(self) -> str:
                            return "foo"
                except ValueError:
                    pass
                else:
                    raise SystemExit("invalid invocation return annotation was accepted under python -O")
                """
            ),
        ],
        capture_output=True,
        cwd=Path(__file__).resolve().parents[1],
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout


def test_collector_different_incomers():
    """Tests an edge case where a collector has incoming edges from invocations with differently-named output fields."""
    g = Graph()
    # This node has a str type output field named "prompt"
    n1 = PromptTestInvocation(id="1", prompt="Banana")
    # This node has a str type output field named "value"
    n2 = StringInvocation(id="2", value="Sushi")
    n3 = CollectInvocation(id="3")
    g.add_node(n1)
    g.add_node(n2)
    g.add_node(n3)
    e1 = create_edge(n1.id, "prompt", n3.id, "item")
    e2 = create_edge(n2.id, "value", n3.id, "item")
    g.add_edge(e1)
    g.add_edge(e2)
    session = GraphExecutionState(graph=g)
    # The bug resulted in an error like this when calling session.next():
    #   Field types are incompatible (a0f9797b-1179-4200-81ae-6ef981660163.prompt -> ccc6af96-2a65-4bbe-a02f-4189bb4770ac.item)
    run_session_with_mock_context(session)
    output = get_single_output_from_session(session, n3.id)
    assert isinstance(output, CollectInvocationOutput)
    assert set(output.collection) == {"Banana", "Sushi"}  # Both inputs should be collected, no order guarantee


def test_iterator_collector_iterator_chain():
    """Test basic Iterator -> Collector -> Iterator chain execution."""
    g = Graph()
    # Start with a collection of strings
    n1 = PromptCollectionTestInvocation(id="1", collection=["apple", "banana", "cherry"])
    # First iterator breaks down the collection
    n2 = IterateInvocation(id="2")
    # Process each item (pass-through for simplicity)
    n3 = PromptTestInvocation(id="3")
    # Collector reassembles the processed items
    n4 = CollectInvocation(id="4")
    # Second iterator breaks down the collected items again
    n5 = IterateInvocation(id="5")
    # Process each item again
    n6 = PromptTestInvocation(id="6")
    # Final collector
    n7 = CollectInvocation(id="7")

    for node in [n1, n2, n3, n4, n5, n6, n7]:
        g.add_node(node)

    # Chain the nodes together
    g.add_edge(create_edge(n1.id, "collection", n2.id, "collection"))
    g.add_edge(create_edge(n2.id, "item", n3.id, "prompt"))
    g.add_edge(create_edge(n3.id, "prompt", n4.id, "item"))
    g.add_edge(create_edge(n4.id, "collection", n5.id, "collection"))
    g.add_edge(create_edge(n5.id, "item", n6.id, "prompt"))
    g.add_edge(create_edge(n6.id, "prompt", n7.id, "item"))

    # Execute the graph
    session = GraphExecutionState(graph=g)
    run_session_with_mock_context(session)

    # Verify the final output contains all original items
    output = get_single_output_from_session(session, n7.id)
    assert isinstance(output, CollectInvocationOutput)
    assert set(output.collection) == {"apple", "banana", "cherry"}


def test_parallel_iterator_collector_iterator_chains():
    """Test two parallel Iterator -> Collector -> Iterator chains."""
    g = Graph()

    # First chain
    n1 = PromptCollectionTestInvocation(id="1", collection=["a", "b"])
    n2 = IterateInvocation(id="2")
    n3 = PromptTestInvocation(id="3")
    n4 = CollectInvocation(id="4")
    n5 = IterateInvocation(id="5")
    n6 = PromptTestInvocation(id="6")
    n7 = CollectInvocation(id="7")

    # Second chain
    n8 = PromptCollectionTestInvocation(id="8", collection=["x", "y", "z"])
    n9 = IterateInvocation(id="9")
    n10 = PromptTestInvocation(id="10")
    n11 = CollectInvocation(id="11")
    n12 = IterateInvocation(id="12")
    n13 = PromptTestInvocation(id="13")
    n14 = CollectInvocation(id="14")

    for node in [n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14]:
        g.add_node(node)

    # First chain edges
    g.add_edge(create_edge(n1.id, "collection", n2.id, "collection"))
    g.add_edge(create_edge(n2.id, "item", n3.id, "prompt"))
    g.add_edge(create_edge(n3.id, "prompt", n4.id, "item"))
    g.add_edge(create_edge(n4.id, "collection", n5.id, "collection"))
    g.add_edge(create_edge(n5.id, "item", n6.id, "prompt"))
    g.add_edge(create_edge(n6.id, "prompt", n7.id, "item"))

    # Second chain edges
    g.add_edge(create_edge(n8.id, "collection", n9.id, "collection"))
    g.add_edge(create_edge(n9.id, "item", n10.id, "prompt"))
    g.add_edge(create_edge(n10.id, "prompt", n11.id, "item"))
    g.add_edge(create_edge(n11.id, "collection", n12.id, "collection"))
    g.add_edge(create_edge(n12.id, "item", n13.id, "prompt"))
    g.add_edge(create_edge(n13.id, "prompt", n14.id, "item"))

    # Execute the graph
    session = GraphExecutionState(graph=g)
    run_session_with_mock_context(session)

    # Verify both chains executed correctly
    output1 = get_single_output_from_session(session, n7.id)
    output2 = get_single_output_from_session(session, n14.id)

    assert isinstance(output1, CollectInvocationOutput)
    assert isinstance(output2, CollectInvocationOutput)
    assert set(output1.collection) == {"a", "b"}
    assert set(output2.collection) == {"x", "y", "z"}


def test_iterator_collector_iterator_chain_with_cross_dependency():
    """Test Iterator -> Collector -> Iterator chain where the second iterator depends on both chains."""
    g = Graph()

    # First chain: process strings
    n1 = PromptCollectionTestInvocation(id="1", collection=["hello", "world"])
    n2 = IterateInvocation(id="2")
    n3 = PromptTestInvocation(id="3")
    n4 = CollectInvocation(id="4")

    # Second chain: process the collected results
    n5 = IterateInvocation(id="5")
    n6 = PromptTestInvocation(id="6")

    # Additional input that gets collected with the iterator results
    n7 = PromptTestInvocation(id="7", prompt="extra")

    # Collector that receives from both the iterator and the additional input
    n8 = CollectInvocation(id="8")

    for node in [n1, n2, n3, n4, n5, n6, n7, n8]:
        g.add_node(node)

    # First chain
    g.add_edge(create_edge(n1.id, "collection", n2.id, "collection"))
    g.add_edge(create_edge(n2.id, "item", n3.id, "prompt"))
    g.add_edge(create_edge(n3.id, "prompt", n4.id, "item"))

    # Second chain
    g.add_edge(create_edge(n4.id, "collection", n5.id, "collection"))
    g.add_edge(create_edge(n5.id, "item", n6.id, "prompt"))

    # Cross-dependency: collector receives from both iterator and regular node
    g.add_edge(create_edge(n6.id, "prompt", n8.id, "item"))
    g.add_edge(create_edge(n7.id, "prompt", n8.id, "item"))

    # Execute the graph
    session = GraphExecutionState(graph=g)
    run_session_with_mock_context(session)

    # Verify the final output contains items from both sources
    output = get_single_output_from_session(session, n8.id)
    assert isinstance(output, CollectInvocationOutput)
    # Should contain the processed items from the iterator plus the extra item
    assert set(output.collection) == {"hello", "world", "extra"}


def test_iterator_collector_iterator_chain_with_empty_collection():
    """Test Iterator -> Collector -> Iterator chain with empty input collection."""
    g = Graph()

    # Start with empty collection
    n1 = PromptCollectionTestInvocation(id="1", collection=[])
    n2 = IterateInvocation(id="2")
    n3 = PromptTestInvocation(id="3")
    n4 = CollectInvocation(id="4")
    n5 = IterateInvocation(id="5")
    n6 = PromptTestInvocation(id="6")
    n7 = CollectInvocation(id="7")

    for node in [n1, n2, n3, n4, n5, n6, n7]:
        g.add_node(node)

    # Chain the nodes
    g.add_edge(create_edge(n1.id, "collection", n2.id, "collection"))
    g.add_edge(create_edge(n2.id, "item", n3.id, "prompt"))
    g.add_edge(create_edge(n3.id, "prompt", n4.id, "item"))
    g.add_edge(create_edge(n4.id, "collection", n5.id, "collection"))
    g.add_edge(create_edge(n5.id, "item", n6.id, "prompt"))
    g.add_edge(create_edge(n6.id, "prompt", n7.id, "item"))

    # Execute the graph
    session = GraphExecutionState(graph=g)
    run_session_with_mock_context(session)

    first_output = get_single_output_from_session(session, n4.id)
    final_output = get_single_output_from_session(session, n7.id)
    assert isinstance(first_output, CollectInvocationOutput)
    assert isinstance(final_output, CollectInvocationOutput)
    assert first_output.collection == []
    assert final_output.collection == []
    assert session.is_complete()
