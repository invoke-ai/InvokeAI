from collections import Counter
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
from invokeai.app.invocations.fields import LatentsField
from invokeai.app.invocations.logic import (
    BranchInvocation,
    BranchOutput,
    BranchReturnInvocation,
    BranchReturnOutput,
    IfInvocation,
)
from invokeai.app.invocations.loops import ForInvocation, ForReturnInvocation
from invokeai.app.invocations.math import AddInvocation, MultiplyInvocation
from invokeai.app.invocations.primitives import (
    BooleanCollectionInvocation,
    BooleanInvocation,
    LatentsCollectionInvocation,
    StringInvocation,
)
from invokeai.app.invocations.strings import StringReplaceInvocation
from invokeai.app.services.shared.execution_effects import InvocationRunResult
from invokeai.app.services.shared.execution_state_migration import dump_execution_state, load_execution_state
from invokeai.app.services.shared.graph import (
    CollectInvocation,
    Edge,
    EdgeConnection,
    Graph,
    GraphExecutionState,
    InvalidEdgeError,
    IterateInvocation,
)
from invokeai.app.services.shared.graph_models import BranchSpec
from tests.test_nodes import (
    AnyTypeTestInvocation,
    ErrorInvocation,
    PromptTestInvocation,
    create_edge,
    create_loop_linkage,
)


@pytest.mark.parametrize("condition", [False, True])
@pytest.mark.parametrize("connected_condition", [False, True])
def test_if_executes_both_connected_branches_before_resolving_and_preserves_fanout(
    condition: bool, connected_condition: bool
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="shared", a=2, b=3))
    graph.add_node(AddInvocation(id="true_branch", b=10))
    graph.add_node(AddInvocation(id="false_branch", b=20))
    graph.add_node(IfInvocation(id="if", condition=condition if not connected_condition else False))
    graph.add_node(AddInvocation(id="consumer"))
    if connected_condition:
        graph.add_node(BooleanInvocation(id="condition", value=condition))
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="condition", field="value"),
                destination=EdgeConnection(node_id="if", field="condition"),
            )
        )
    for branch_id, branch_port in (("true_branch", "true_input"), ("false_branch", "false_input")):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="shared", field="value"),
                destination=EdgeConnection(node_id=branch_id, field="a"),
            )
        )
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=branch_id, field="value"),
                destination=EdgeConnection(node_id="if", field=branch_port),
            )
        )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="true_branch", field="value"),
            destination=EdgeConnection(node_id="consumer", field="a"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="if", field="value"),
            destination=EdgeConnection(node_id="consumer", field="b"),
        )
    )

    state = GraphExecutionState(graph=graph)
    execution_order: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        execution_order.append(source_id)
        if source_id == "if":
            assert node.true_input == (15 if condition else None)
            assert node.false_input == (25 if not condition else None)
        state.complete(node.id, node.invoke(Mock()))

    if_index = execution_order.index("if")
    assert execution_order.index("true_branch") < if_index
    assert execution_order.index("false_branch") < if_index
    assert execution_order.count("shared") == 1

    result_by_source = {
        source_id: state.results[execution_id]
        for source_id, execution_ids in state.source_prepared_mapping.items()
        for execution_id in execution_ids
    }
    assert result_by_source["if"].value == (15 if condition else 25)
    assert result_by_source["consumer"].value == (30 if condition else 40)
    assert state.is_complete()


@pytest.mark.parametrize("condition", [False, True])
def test_if_resolves_literal_branch_inputs(condition: bool) -> None:
    graph = Graph(nodes={"if": IfInvocation(id="if", condition=condition, true_input=11, false_input=22)})

    state = GraphExecutionState(graph=graph)
    node = state.next()
    assert node is not None
    state.complete(node.id, node.invoke(Mock()))

    assert state.results[node.id].value == (11 if condition else 22)
    assert state.is_complete()


def test_failure_in_unselected_if_branch_fails_execution() -> None:
    graph = Graph()
    graph.add_node(IfInvocation(id="if", condition=False))
    graph.add_node(ErrorInvocation(id="unselected_failure"))
    graph.add_node(AddInvocation(id="selected", a=4, b=5))
    graph.add_node(PromptTestInvocation(id="external_consumer"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="unselected_failure", field="prompt"),
            destination=EdgeConnection(node_id="if", field="true_input"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="selected", field="value"),
            destination=EdgeConnection(node_id="if", field="false_input"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="unselected_failure", field="prompt"),
            destination=EdgeConnection(node_id="external_consumer", field="prompt"),
        )
    )

    state = GraphExecutionState(graph=graph)
    with pytest.raises(Exception, match="supposed to fail"):
        while (node := state.next()) is not None:
            state.complete(node.id, node.invoke(Mock()))


@pytest.mark.parametrize(("condition", "expected"), [(True, 17), (False, 27)])
def test_root_if_executes_only_the_selected_private_branch_and_shared_ancestor_once(
    condition: bool, expected: int
) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="condition", value=condition))
    graph.add_node(AddInvocation(id="shared", a=3, b=4))
    graph.add_node(AddInvocation(id="true_branch", b=10))
    graph.add_node(AddInvocation(id="false_branch", b=20))
    graph.add_node(IfInvocation(id="if"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="condition", field="value"),
            destination=EdgeConnection(node_id="if", field="condition"),
        )
    )
    for branch_id, branch_field in (("true_branch", "true_input"), ("false_branch", "false_input")):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="shared", field="value"),
                destination=EdgeConnection(node_id=branch_id, field="a"),
            )
        )
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=branch_id, field="value"),
                destination=EdgeConnection(node_id="if", field=branch_field),
            )
        )

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        executed.append(source_id)
        state.complete(node.id, node.invoke(Mock()))

    assert executed.count("shared") == 1
    selected_branch = "true_branch" if condition else "false_branch"
    unselected_branch = "false_branch" if condition else "true_branch"
    assert selected_branch in executed
    assert executed.index("condition") < executed.index(selected_branch)
    assert unselected_branch not in executed
    if_exec_id = next(iter(state.source_prepared_mapping["if"]))
    assert state.results[if_exec_id].value == expected
    assert state.is_complete()


def test_single_iterate_if_collect_executes_only_selected_branch_per_frame_in_order() -> None:
    graph = Graph()
    graph.add_node(BooleanCollectionInvocation(id="conditions", collection=[True, False, True]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(BooleanInvocation(id="true_branch"))
    graph.add_node(BooleanInvocation(id="false_branch"))
    graph.add_node(CollectInvocation(id="collect"))
    for source, source_field, destination, destination_field in (
        ("conditions", "collection", "iterate", "collection"),
        ("iterate", "item", "if", "condition"),
        ("iterate", "item", "true_branch", "value"),
        ("true_branch", "value", "if", "true_input"),
        ("iterate", "item", "false_branch", "value"),
        ("false_branch", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        executed.append(source_id)
        state.complete(node.id, node.invoke(Mock()))

    assert executed.count("conditions") == 1
    assert executed.count("iterate") == 3
    assert executed.count("true_branch") == 2
    assert executed.count("false_branch") == 1
    collect_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_exec_id].collection == [True, False, True]
    assert state.is_complete()


def test_iterate_if_with_second_collect_consumer_remains_eager() -> None:
    graph = Graph()
    graph.add_node(BooleanCollectionInvocation(id="conditions", collection=[True, False, True]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(BooleanInvocation(id="true_branch"))
    graph.add_node(BooleanInvocation(id="false_branch"))
    graph.add_node(CollectInvocation(id="collect_a"))
    graph.add_node(CollectInvocation(id="collect_b"))
    for source, source_field, destination, destination_field in (
        ("conditions", "collection", "iterate", "collection"),
        ("iterate", "item", "if", "condition"),
        ("iterate", "item", "true_branch", "value"),
        ("true_branch", "value", "if", "true_input"),
        ("iterate", "item", "false_branch", "value"),
        ("false_branch", "value", "if", "false_input"),
        ("if", "value", "collect_a", "item"),
        ("if", "value", "collect_b", "item"),
    ):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        executed.append(source_id)
        state.complete(node.id, node.invoke(Mock()))

    assert executed.count("true_branch") == 3
    assert executed.count("false_branch") == 3
    for collect_id in ("collect_a", "collect_b"):
        collect_exec_id = next(iter(state.source_prepared_mapping[collect_id]))
        assert state.results[collect_exec_id].collection == [True, False, True]
    assert state.is_complete()


def test_nested_ifs_remain_eager() -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="outer_condition", value=True))
    graph.add_node(BooleanInvocation(id="inner_condition", value=False))
    graph.add_node(BooleanInvocation(id="inner_true", value=True))
    graph.add_node(BooleanInvocation(id="inner_false", value=False))
    graph.add_node(BooleanInvocation(id="outer_false", value=False))
    graph.add_node(IfInvocation(id="inner_if"))
    graph.add_node(IfInvocation(id="outer_if"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="inner_condition", field="value"),
            destination=EdgeConnection(node_id="inner_if", field="condition"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="inner_true", field="value"),
            destination=EdgeConnection(node_id="inner_if", field="true_input"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="inner_false", field="value"),
            destination=EdgeConnection(node_id="inner_if", field="false_input"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="outer_condition", field="value"),
            destination=EdgeConnection(node_id="outer_if", field="condition"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="inner_if", field="value"),
            destination=EdgeConnection(node_id="outer_if", field="true_input"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="outer_false", field="value"),
            destination=EdgeConnection(node_id="outer_if", field="false_input"),
        )
    )

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        executed.append(state.prepared_source_mapping[node.id])
        state.complete(node.id, node.invoke(Mock()))

    assert {"inner_true", "inner_false", "outer_false"}.issubset(executed)
    assert state.is_complete()


def test_sibling_ifs_remain_eager() -> None:
    graph = Graph()
    for node_id, value in (
        ("condition_a", True),
        ("condition_b", False),
        ("true_a", True),
        ("false_a", False),
        ("true_b", True),
        ("false_b", False),
    ):
        graph.add_node(BooleanInvocation(id=node_id, value=value))
    graph.add_node(IfInvocation(id="if_a"))
    graph.add_node(IfInvocation(id="if_b"))
    graph.add_node(CollectInvocation(id="collect"))
    for condition, if_id, true_id, false_id in (
        ("condition_a", "if_a", "true_a", "false_a"),
        ("condition_b", "if_b", "true_b", "false_b"),
    ):
        for source_id, source_field, destination_id, destination_field in (
            (condition, "value", if_id, "condition"),
            (true_id, "value", if_id, "true_input"),
            (false_id, "value", if_id, "false_input"),
            (if_id, "value", "collect", "item"),
        ):
            graph.add_edge(
                Edge(
                    source=EdgeConnection(node_id=source_id, field=source_field),
                    destination=EdgeConnection(node_id=destination_id, field=destination_field),
                )
            )

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        executed.append(state.prepared_source_mapping[node.id])
        state.complete(node.id, node.invoke(Mock()))

    assert {"true_a", "false_a", "true_b", "false_b"}.issubset(executed)
    collect_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert sorted(state.results[collect_exec_id].collection) == [False, True]
    assert state.is_complete()


def test_if_with_for_axis_remains_eager() -> None:
    graph = Graph()
    graph.add_node(ForInvocation(id="for", collection=[True, False]))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(AnyTypeTestInvocation(id="true_branch"))
    graph.add_node(AnyTypeTestInvocation(id="false_branch"))
    graph.add_node(ForReturnInvocation(id="return"))
    for source_id, source_field, destination_id, destination_field in (
        ("for", "item", "if", "condition"),
        ("for", "item", "true_branch", "value"),
        ("true_branch", "value", "if", "true_input"),
        ("for", "item", "false_branch", "value"),
        ("false_branch", "value", "if", "false_input"),
        ("if", "value", "return", "output"),
    ):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source_id, field=source_field),
                destination=EdgeConnection(node_id=destination_id, field=destination_field),
            )
        )
    graph.add_edge(create_loop_linkage("for", "return"))

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        executed.append(state.prepared_source_mapping[node.id])
        state.complete(node.id, node.invoke(Mock()))

    assert executed.count("true_branch") == 2
    assert executed.count("false_branch") == 2
    assert state.is_complete()


def test_iterate_if_with_unscoped_branch_inputs_remains_eager() -> None:
    graph = Graph()
    graph.add_node(BooleanCollectionInvocation(id="conditions", collection=[True, False]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(BooleanInvocation(id="true_branch", value=True))
    graph.add_node(BooleanInvocation(id="false_branch", value=False))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    for source_id, source_field, destination_id, destination_field in (
        ("conditions", "collection", "iterate", "collection"),
        ("iterate", "item", "if", "condition"),
        ("true_branch", "value", "if", "true_input"),
        ("false_branch", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source_id, field=source_field),
                destination=EdgeConnection(node_id=destination_id, field=destination_field),
            )
        )

    state = GraphExecutionState(graph=graph)
    executed: list[str] = []
    while (node := state.next()) is not None:
        executed.append(state.prepared_source_mapping[node.id])
        state.complete(node.id, node.invoke(Mock()))

    assert executed.count("true_branch") == 1
    assert executed.count("false_branch") == 1
    collect_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_exec_id].collection == [True, False]
    assert state.is_complete()


def test_invalid_edge_still_fails_graph_validation() -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="condition", value=True))
    graph.add_node(IfInvocation(id="if"))
    with pytest.raises(InvalidEdgeError, match="Field types are incompatible"):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="condition", field="not_an_output"),
                destination=EdgeConnection(node_id="if", field="condition"),
            )
        )


def _branch_graph(condition: bool, *, wired: bool = False, mixed: bool = False) -> Graph:
    graph = Graph(
        nodes={
            "entry": BranchInvocation(id="entry", condition=not condition if wired else condition),
            "raw": StringInvocation(id="raw", value="raw"),
            "observer": StringInvocation(id="observer"),
            "enhance": StringReplaceInvocation(id="enhance", search_string="raw", replace_string="enhanced"),
            "probe": BooleanInvocation(id="probe"),
            "join": BranchReturnInvocation(id="join"),
        },
        edges=[
            create_edge("raw", "value", "observer", "value"),
            create_edge("raw", "value", "enhance", "string"),
            create_edge("enhance", "value", "join", "true_input"),
            create_edge("raw", "value", "join", "false_input"),
        ],
        branches={"entry": BranchSpec(return_id="join", true_members=["enhance", "probe"], false_members=[])},
    )
    if wired:
        graph.add_node(BooleanInvocation(id="condition", value=condition))
        graph.add_edge(create_edge("condition", "value", "entry", "condition"))
    if mixed:
        graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="child"))
        graph.branches["entry"].true_members.append("call")
        graph.add_node(CollectInvocation(id="collect"))
        graph.add_node(IfInvocation(id="if", condition=True, false_input="unused"))
        graph.add_edge(create_edge("entry", "value", "collect", "item"))
        graph.add_edge(create_edge("entry", "value", "if", "true_input"))
    return graph


def _dispatch_branch(graph: Graph) -> tuple[GraphExecutionState, list[str]]:
    state = GraphExecutionState(graph=graph)
    dispatched = []
    while (node := state.next()) is not None:
        dispatched.append(state.prepared_source_mapping[node.id])
        state.complete(node.id, node.invoke(Mock()))
    assert state.is_complete()
    return state, dispatched


@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_structured_branch_dispatches_only_selected_members_before_join(wired: bool, mixed: bool) -> None:
    for condition, expected in ((False, "raw"), (True, "enhanced")):
        graph = _branch_graph(condition, wired=wired, mixed=mixed)
        state = GraphExecutionState(graph=graph)
        state.set_ready_order([StringReplaceInvocation, BranchReturnInvocation, BooleanInvocation])
        context = Mock()
        context._services.configuration.multiuser = False
        dispatched: Counter[str] = Counter()
        members = set(graph.branches["entry"].true_members)
        while (node := state.next()) is not None:
            source = state.prepared_source_mapping[node.id]
            if not dispatched["entry"]:
                assert not members.intersection(state.source_prepared_mapping)
            if source == "join":
                assert {member for member in members if dispatched[member]} == (members if condition else set())
                assert (node.false_input if condition else node.true_input) is None

            if source in {"collect", "if"}:
                assert dispatched["join"] == 1
            dispatched[source] += 1
            finalized = state.complete(node.id, node.invoke(context))
            if source == "join":
                [(owner, output)] = finalized
                assert state.prepared_source_mapping[owner.id] == "entry"
                assert output.selected is condition and output.value == expected
                assert state.execution_tokens[f"{state.id}:{owner.id}:value"].value == expected
            else:
                assert not finalized

        assert dispatched == Counter(set(graph.nodes) - (set() if condition else members))
        results = {state.prepared_source_mapping[exec_id]: output for exec_id, output in state.results.items()}
        assert results["observer"].value == "raw"
        assert results["entry"].value == expected
        if mixed:
            assert results["collect"].collection == [expected]
            assert results["if"].value == expected
        assert state.is_complete()


@pytest.mark.parametrize(("choice", "arm", "expected"), [(True, "true", 20), (False, "false", 42)])
def test_structured_branch_resumes_only_the_selected_chain(choice: bool, arm: str, expected: int) -> None:
    graph = Graph(
        nodes={
            "entry": BranchInvocation(id="entry", condition=choice),
            "true_add": AddInvocation(id="true_add", a=2, b=3),
            "true_scale": MultiplyInvocation(id="true_scale", b=4),
            "false_add": AddInvocation(id="false_add", a=5, b=2),
            "false_scale": MultiplyInvocation(id="false_scale", b=6),
            "join": BranchReturnInvocation(id="join"),
            "sink": AddInvocation(id="sink", b=1),
        },
        edges=[
            create_edge("true_add", "value", "true_scale", "a"),
            create_edge("true_scale", "value", "join", "true_input"),
            create_edge("false_add", "value", "false_scale", "a"),
            create_edge("false_scale", "value", "join", "false_input"),
            create_edge("entry", "value", "sink", "a"),
        ],
        branches={
            "entry": BranchSpec(
                return_id="join", true_members=["true_add", "true_scale"], false_members=["false_scale", "false_add"]
            )
        },
    )
    state = GraphExecutionState(graph=graph)
    inactive = {"false_add", "false_scale"} if choice else {"true_add", "true_scale"}
    dispatched = []
    while (node := state.next()) is not None:
        assert inactive.isdisjoint(state.prepared_source_mapping.values())
        source = state.prepared_source_mapping[node.id]
        dispatched.append(source)
        state.complete(node.id, node.invoke(Mock()))
        if source == f"{arm}_add":
            state = load_execution_state(dump_execution_state(state))

    assert dispatched == ["entry", f"{arm}_add", f"{arm}_scale", "join", "sink"]
    [entry_id] = state.source_prepared_mapping["entry"]
    [sink_id] = state.source_prepared_mapping["sink"]
    assert state.results[entry_id].value == expected
    assert state.results[sink_id].value == expected + 1
    assert state.is_complete()


def test_structured_branch_selected_leaf_error_suppresses_ready_value_and_consumers() -> None:
    graph = _branch_graph(True, mixed=True)
    graph.add_node(StringInvocation(id="late"))
    graph.branches["entry"].true_members.append("late")
    graph.add_edge(create_edge("enhance", "value", "late", "value"))
    state = GraphExecutionState(graph=graph)
    state.set_ready_order([BranchReturnInvocation])
    context = Mock()
    context._services.configuration.multiuser = False
    while (node := state.next()) is not None:
        assert not isinstance(node, BranchReturnInvocation)
        if state.prepared_source_mapping[node.id] == "late":
            assert "enhance" in state.executed
            state.set_node_error(node.id, "probe failed")
            break
        state.complete(node.id, node.invoke(context))
    assert state.has_error()
    assert not {"join", "if", "collect"}.intersection(state.source_prepared_mapping)
    assert state.next() is None


def test_structured_branch_choice_is_idempotent_and_rejects_replacement() -> None:
    state = GraphExecutionState(graph=_branch_graph(True))
    state.set_ready_order([BranchInvocation])
    entry = state.next()
    assert isinstance(entry, BranchInvocation)
    with pytest.raises(ValueError, match="Branch"):
        state.complete(entry.id, BranchOutput(selected=True, value="premature"))
    state.complete(entry.id, BranchOutput(selected=True))
    state.complete(entry.id, BranchOutput(selected=True))
    with pytest.raises(ValueError, match="Branch"):
        state.complete(entry.id, BranchOutput(selected=False))
    assert state.results[entry.id].selected is True
    assert not any(
        token.owner_node_id == entry.id and token.port == "value" for token in state.execution_tokens.values()
    )


@pytest.mark.parametrize("invalid", ["choice", "frame", "missing", "moved"])
def test_structured_branch_rejects_inconsistent_restored_choice(invalid: str) -> None:
    state = GraphExecutionState(graph=_branch_graph(True))
    state.set_ready_order([BranchInvocation])
    entry = state.next()
    assert isinstance(entry, BranchInvocation)
    state.complete(entry.id, entry.invoke(Mock()))
    snapshot = dump_execution_state(state)
    if invalid == "choice":
        snapshot["results"][entry.id]["selected"] = False
    elif invalid == "frame":
        snapshot["prepared_iteration_paths"][entry.id] = [2]
    elif invalid == "missing":
        del snapshot["results"][entry.id]
        del snapshot["execution_effects"][f"{state.id}:{entry.id}"]
    else:
        snapshot["execution_graph"]["nodes"][entry.id]["condition"] = False
        snapshot["results"][entry.id]["selected"] = False
    with pytest.raises(ValueError, match="Branch"):
        load_execution_state(snapshot)


def test_structured_branch_replay_does_not_reopen_gate_or_release_other_arm() -> None:
    state = GraphExecutionState(graph=_branch_graph(False))
    state.set_ready_order([BranchInvocation])
    entry = state.next()
    assert isinstance(entry, BranchInvocation)
    ref = state.get_execution_ref(entry.id)
    run = InvocationRunResult(output=BranchOutput(selected=False), effects=())
    state.apply(ref, run)
    state.apply(ref, run)
    with pytest.raises(ValueError):
        state.apply(ref, BranchOutput(selected=True), [])
    while (node := state.next()) is not None:
        assert state.prepared_source_mapping[node.id] not in {"probe", "enhance"}
        state.complete(node.id, node.invoke(Mock()))
    assert state.is_complete()
    (join_id,) = state.source_prepared_mapping["join"]
    assert state.apply(state.get_execution_ref(join_id), BranchReturnOutput(value="raw")) == []
    with pytest.raises(ValueError):
        state.complete(join_id, BranchReturnOutput(value="forged"))
    assert state.apply(ref, run) == []
    assert state.results[entry.id].value == "raw"
    assert run.output.value is None


def test_structured_branch_members_include_legacy_if_and_collect_beside_unrelated_loop() -> None:
    graph = _branch_graph(False)
    graph.add_node(ForInvocation(id="for", collection=["a", "b"]))
    graph.add_node(ForReturnInvocation(id="end"))
    graph.add_node(IfInvocation(id="choice", condition=False, false_input="from false"))
    graph.add_node(CollectInvocation(id="group"))
    graph.branches["entry"].false_members.extend(["choice", "group"])
    graph.edges.extend(
        [
            create_edge("choice", "value", "group", "item"),
            create_edge("for", "item", "end", "output"),
            create_loop_linkage("for", "end"),
        ]
    )
    state = GraphExecutionState(graph=graph)
    while (node := state.next()) is not None:
        if isinstance(node, BranchReturnInvocation):
            assert {"choice", "group"} <= state.executed
        assert state.prepared_source_mapping[node.id] not in {"probe", "enhance"}
        state.complete(node.id, node.invoke(Mock()))
    (group_id,) = state.source_prepared_mapping["group"]
    assert state.results[group_id].collection == ["from false"]
    assert len(state.source_prepared_mapping["end"]) == 2
    assert state.is_complete()


def test_structured_branch_explicit_work_is_independent_of_a_downstream_lazy_if() -> None:
    graph = _branch_graph(True)
    graph.delete_node("observer")
    graph.add_node(IfInvocation(id="outer", condition=False, false_input="other"))
    graph.add_edge(create_edge("entry", "value", "outer", "true_input"))
    state, dispatched = _dispatch_branch(graph)
    assert {"probe", "enhance", "join"} <= set(dispatched)
    (outer_id,) = state.source_prepared_mapping["outer"]
    assert state.results[outer_id].value == "other"


def test_structured_branch_returns_final_loop_output_only_after_all_iterations() -> None:
    graph = _branch_graph(False)
    graph.add_node(ForInvocation(id="for", collection=["a", "b"]))
    graph.add_node(ForReturnInvocation(id="end"))
    graph.edges[-1] = create_edge("for", "output_collection", "join", "false_input")
    graph.edges.extend([create_edge("for", "item", "end", "output"), create_loop_linkage("for", "end")])
    state, _ = _dispatch_branch(graph)
    (entry_id,) = state.source_prepared_mapping["entry"]
    assert state.results[entry_id].value == ["a", "b"]


def test_structured_branch_selected_members_have_priority_over_inferred_if_ownership() -> None:
    graph = _branch_graph(True)
    graph.add_node(IfInvocation(id="inner", condition=False, false_input="ordinary"))
    graph.branches["entry"].true_members.append("inner")
    graph.add_edge(create_edge("probe", "value", "inner", "true_input"))
    _, dispatched = _dispatch_branch(graph)
    assert dispatched.count("probe") == 1
    assert dispatched.index("probe") < dispatched.index("join")


@pytest.mark.parametrize("choice", [False, True])
@pytest.mark.parametrize("both_empty", [False, True])
def test_structured_branch_empty_selected_socket_waits_then_publishes_none(choice: bool, both_empty: bool) -> None:
    graph = _branch_graph(choice, wired=True)
    graph.add_node(IfInvocation(id="receive", condition=True, false_input="wrong"))
    graph.add_edge(create_edge("entry", "value", "receive", "true_input"))
    if not choice:
        graph.branches["entry"].true_members.remove("probe")
        graph.branches["entry"].false_members.append("probe")
    field = "true_input" if choice else "false_input"
    graph.edges = [
        edge
        for edge in graph.edges
        if edge.destination.node_id != "join" or not both_empty and edge.destination.field != field
    ]
    state = GraphExecutionState(graph=graph)
    dispatched = []
    while (node := state.next()) is not None:
        source = state.prepared_source_mapping[node.id]
        if source == "probe":
            assert "join" not in state.source_prepared_mapping
        if source == "join":
            assert "probe" in state.executed
            assert not state.execution_graph._get_input_edges(node.id)
        dispatched.append(source)
        state.complete(node.id, node.invoke(Mock()))
        if source == "join":
            [entry_id] = state.source_prepared_mapping["entry"]
            assert state.execution_tokens[f"{state.id}:{entry_id}:value"].value is None
            state = load_execution_state(dump_execution_state(state))
    assert dispatched.count("probe") == dispatched.count("join") == dispatched.count("receive") == 1
    assert dispatched.count("enhance") == int(choice)
    assert dispatched.index("receive") > dispatched.index("join")
    for source in ("entry", "receive"):
        (exec_id,) = state.source_prepared_mapping[source]
        assert state.results[exec_id].value is None
    assert state.is_complete()


@pytest.mark.parametrize("change", ["member", "edge"])
def test_structured_branch_restore_rejects_inactive_work_or_incorrect_return_wire(change: str) -> None:
    state, _ = _dispatch_branch(_branch_graph(True))
    snapshot = dump_execution_state(state)
    if change == "member":
        spec = snapshot["graph"]["branches"]["entry"]
        spec["true_members"].remove("probe")
        spec["false_members"].append("probe")
    else:
        (join_id,) = state.source_prepared_mapping["join"]
        edge = next(e for e in snapshot["execution_graph"]["edges"] if e["destination"]["node_id"] == join_id)
        edge["destination"]["field"] = "false_input"
    with pytest.raises(ValueError, match="Branch"):
        load_execution_state(snapshot)


def test_structured_branch_rejected_if_cannot_hold_outer_capture_pending() -> None:
    graph = _branch_graph(False, wired=True)
    graph.add_node(IfInvocation(id="inner"))
    graph.add_node(StringInvocation(id="outer", value="captured"))
    graph.branches["entry"].true_members.append("inner")
    graph.add_edge(create_edge("condition", "value", "inner", "condition"))
    graph.add_edge(create_edge("outer", "value", "inner", "true_input"))
    _, dispatched = _dispatch_branch(graph)
    assert dispatched.count("outer") == 1
    assert "inner" not in dispatched


def test_structured_branch_consumers_wait_for_final_value_across_checkpoints() -> None:
    graph = _branch_graph(False)
    graph.nodes.update(
        {
            "flag": BooleanInvocation(id="flag", value=True),
            "second": BranchInvocation(id="second"),
            "end": BranchReturnInvocation(id="end"),
            "receiver": BooleanInvocation(id="receiver"),
            "legacy": IfInvocation(id="legacy", true_input="yes", false_input="no"),
        }
    )
    graph.edges[-2] = create_edge("probe", "value", "join", "true_input")
    graph.edges[-1] = create_edge("flag", "value", "join", "false_input")
    graph.branches["second"] = BranchSpec(return_id="end", true_members=[], false_members=[])
    graph.edges.extend(
        [
            create_edge("entry", "value", "second", "condition"),
            create_edge("entry", "value", "end", "true_input"),
            create_edge("flag", "value", "end", "false_input"),
            create_edge("entry", "value", "legacy", "condition"),
            create_edge("second", "value", "receiver", "value"),
        ]
    )
    state = GraphExecutionState(graph=graph)
    state.set_ready_order([BranchInvocation, IfInvocation, BooleanInvocation])
    dispatched = []
    while (node := state.next()) is not None:
        source = state.prepared_source_mapping[node.id]
        dispatched.append(source)
        if source in {"second", "legacy"}:
            assert "join" in dispatched
        elif source == "receiver":
            assert "end" in dispatched
        state.complete(node.id, node.invoke(Mock()))
        state = load_execution_state(dump_execution_state(state))

    outputs = {state.prepared_source_mapping[node_id]: output for node_id, output in state.results.items()}
    assert outputs["entry"].selected is False
    assert outputs["second"].selected is outputs["receiver"].value is True
    assert outputs["legacy"].value == "yes"
    assert state.is_complete()


@pytest.mark.parametrize("seed", [None, 23])
def test_structured_branch_restores_typed_collection_and_resumes_consumer(seed: int | None) -> None:
    latents = LatentsField(latents_name="x", seed=seed)
    graph = Graph(
        nodes={
            "entry": BranchInvocation(id="entry", condition=True),
            "data": LatentsCollectionInvocation(id="data", collection=[latents]),
            "fallback": LatentsCollectionInvocation(id="fallback", collection=[]),
            "join": BranchReturnInvocation(id="join"),
            "consumer": LatentsCollectionInvocation(id="consumer"),
        },
        edges=[
            create_edge("data", "collection", "join", "true_input"),
            create_edge("fallback", "collection", "join", "false_input"),
            create_edge("entry", "value", "consumer", "collection"),
        ],
        branches={"entry": BranchSpec(return_id="join", true_members=["data"], false_members=["fallback"])},
    )
    state = GraphExecutionState(graph=graph)
    while (node := state.next()) is not None:
        if isinstance(node, BranchReturnInvocation):
            with pytest.raises(ValueError, match="Conflicting Branch Return output"):
                state.complete(node.id, BranchReturnOutput(value=[{"latents_name": "x"}]))
        state.complete(node.id, node.invoke(Mock()))
        if isinstance(node, BranchReturnInvocation):
            state = load_execution_state(dump_execution_state(state))

    snapshot = dump_execution_state(state)
    restored = load_execution_state(snapshot)
    [consumer_id] = restored.source_prepared_mapping["consumer"]
    assert restored.results[consumer_id].collection == [latents]
    assert restored.is_complete()

    for source in ("entry", "join"):
        [exec_id] = restored.source_prepared_mapping[source]
        snapshot["results"][exec_id]["value"][0]["forged"] = None
    with pytest.raises(ValueError, match="Conflicting Branch Return output"):
        load_execution_state(snapshot)


@pytest.mark.parametrize("change", ["premature", "entry", "return", "both"])
def test_structured_branch_restore_checks_final_output_against_selected_wire(change: str) -> None:
    state = GraphExecutionState(graph=_branch_graph(True))
    while (node := state.next()) is not None:
        state.complete(node.id, node.invoke(Mock()))
        if change == "premature" and isinstance(node, BranchInvocation):
            break
    snapshot = dump_execution_state(state)
    if change in {"entry", "both", "premature"}:
        [entry_id] = state.source_prepared_mapping["entry"]
        snapshot["results"][entry_id]["value"] = "forged"
    if change in {"return", "both"}:
        [join_id] = state.source_prepared_mapping["join"]
        snapshot["results"][join_id]["value"] = "forged"
    with pytest.raises(ValueError, match="Branch"):
        load_execution_state(snapshot)
