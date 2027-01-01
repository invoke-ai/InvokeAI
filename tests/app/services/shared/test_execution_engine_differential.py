from __future__ import annotations

import copy
import inspect
import itertools
import json
import random
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any, Callable
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
from invokeai.app.invocations.collections import CollectionConcatInvocation, RangeInvocation, RangeOfSizeInvocation
from invokeai.app.invocations.logic import IfInvocation
from invokeai.app.invocations.loops import (
    ForInvocation,
    ForReturnInvocation,
    LoopState,
    StateSetInvocation,
)
from invokeai.app.invocations.math import AddInvocation
from invokeai.app.invocations.primitives import BooleanInvocation, BooleanOutput
from invokeai.app.services.shared import graph as graph_module
from invokeai.app.services.shared import graph_if_runtime
from invokeai.app.services.shared.execution_state_migration import (
    CURRENT_EXECUTION_STATE_VERSION,
    UnsupportedExecutionStateVersionError,
    dump_execution_state,
    load_execution_state,
)
from invokeai.app.services.shared.graph import (
    CollectInvocation,
    Edge,
    EdgeConnection,
    Graph,
    GraphExecutionState,
    IterateInvocation,
    _ExecutionScheduler,
    _GenericGraphSchedulerAdapter,
)
from invokeai.app.services.shared.graph_iterator_ancestry import _IteratorAncestry
from invokeai.app.services.shared.graph_materializer import UnsupportedSharedIfCollectBranchesError
from invokeai.app.services.shared.graph_nested_iterate_planner import get_nested_iterate_sequence_depth
from invokeai.app.services.shared.invocation_context import InvocationContextData, build_invocation_context
from tests.test_nodes import (
    AnyTypeTestInvocation,
    ErrorInvocation,
    FixedCollectionTestInvocation,
    MarkedAnyTypeTestInvocation,
    PolymorphicStringTestInvocation,
    UnionCollectionTestInvocation,
    create_edge,
    create_loop_linkage,
)

FIXTURE_PATH = Path(__file__).parents[3] / "fixtures" / "execution_engine" / "static_dag_v1.json"


def _load_fixture(name: str = "static_dag_v1.json") -> GraphExecutionState:
    fixture_path = FIXTURE_PATH.with_name(name)
    with fixture_path.open(encoding="utf-8") as fixture:
        return load_execution_state(json.load(fixture))


def _run(
    state: GraphExecutionState,
    *,
    force_compatibility_scheduler: bool = False,
    stop_after: int | None = None,
    fail_source_id: str | None = None,
) -> tuple[list[str], GraphExecutionState]:
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        trace.append(source_id)
        if source_id == fail_source_id:
            state.set_node_error(node.id, "injected failure")
            break
        state.complete(node.id, node.invoke(Mock()))
        if stop_after is not None and len(trace) == stop_after:
            break
    return trace, state


def _restore_compatibility_scheduler(state: GraphExecutionState) -> None:
    state._ready_queues = {}
    state._ready_node_ids = set()
    state._active_class = None
    state._execution_scheduler = _ExecutionScheduler(state)
    state._rehydrate_ready_queues()


def _nested_if_graph() -> Graph:
    """Build a mixed graph whose selected outer branch contains an inner If."""
    graph = Graph()
    graph.add_node(BooleanInvocation(id="outer_condition", value=True))
    graph.add_node(BooleanInvocation(id="inner_condition", value=False))
    graph.add_node(AddInvocation(id="inner_true", a=2, b=2))
    graph.add_node(AddInvocation(id="inner_false", a=3, b=3))
    graph.add_node(AddInvocation(id="outer_false", a=10, b=0))
    graph.add_node(IfInvocation(id="inner_if"))
    graph.add_node(IfInvocation(id="outer_if"))
    graph.add_node(AddInvocation(id="sink", b=1))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    connect("outer_condition", "value", "outer_if", "condition")
    connect("inner_condition", "value", "inner_if", "condition")
    connect("inner_true", "value", "inner_if", "true_input")
    connect("inner_false", "value", "inner_if", "false_input")
    connect("inner_if", "value", "outer_if", "true_input")
    connect("outer_false", "value", "outer_if", "false_input")
    connect("outer_if", "value", "sink", "a")
    return graph


def _nested_if_graph_with_shared_ancestor() -> Graph:
    graph = _nested_if_graph()
    graph.add_node(AddInvocation(id="shared", a=1, b=1))
    graph.add_edge(create_edge("shared", "value", "inner_true", "a"))
    graph.add_edge(create_edge("shared", "value", "inner_false", "a"))
    return graph


def _three_nested_if_graph(
    *,
    outer_condition: bool = True,
    middle_condition: bool = True,
    inner_condition: bool = True,
    middle_branch: str = "true_input",
    outer_branch: str = "true_input",
) -> Graph:
    assert middle_branch in {"true_input", "false_input"}
    assert outer_branch in {"true_input", "false_input"}
    middle_other_branch = "false_input" if middle_branch == "true_input" else "true_input"
    outer_other_branch = "false_input" if outer_branch == "true_input" else "true_input"
    middle_other_id = "middle_false" if middle_branch == "true_input" else "middle_true"
    outer_other_id = "outer_false" if outer_branch == "true_input" else "outer_true"
    graph = Graph()
    graph.add_node(BooleanInvocation(id="outer_condition", value=outer_condition))
    graph.add_node(BooleanInvocation(id="middle_condition", value=middle_condition))
    graph.add_node(BooleanInvocation(id="inner_condition", value=inner_condition))
    graph.add_node(AddInvocation(id="inner_true", a=2, b=2))
    graph.add_node(AddInvocation(id="inner_false", a=3, b=3))
    graph.add_node(AddInvocation(id=middle_other_id, a=10, b=0))
    graph.add_node(AddInvocation(id=outer_other_id, a=20, b=0))
    graph.add_node(IfInvocation(id="inner_if"))
    graph.add_node(IfInvocation(id="middle_if"))
    graph.add_node(IfInvocation(id="outer_if"))
    graph.add_node(AddInvocation(id="sink", b=1))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    connect("inner_condition", "value", "inner_if", "condition")
    connect("inner_true", "value", "inner_if", "true_input")
    connect("inner_false", "value", "inner_if", "false_input")
    connect("middle_condition", "value", "middle_if", "condition")
    connect("inner_if", "value", "middle_if", middle_branch)
    connect(middle_other_id, "value", "middle_if", middle_other_branch)
    connect("outer_condition", "value", "outer_if", "condition")
    connect("middle_if", "value", "outer_if", outer_branch)
    connect(outer_other_id, "value", "outer_if", outer_other_branch)
    connect("outer_if", "value", "sink", "a")
    return graph


def _three_nested_if_graph_with_middle_leaf_fanout(**kwargs: Any) -> Graph:
    graph = _three_nested_if_graph(**kwargs)
    graph.add_node(AddInvocation(id="middle_side_consumer", b=1))
    graph.add_edge(create_edge("middle_if", "value", "middle_side_consumer", "a"))
    return graph


def _three_nested_if_graph_with_middle_leaf_fanout_and_shared_ancestor(**kwargs: Any) -> Graph:
    graph = _three_nested_if_graph_with_middle_leaf_fanout(**kwargs)
    graph.add_node(AddInvocation(id="shared", a=1, b=1))
    graph.add_edge(create_edge("shared", "value", "inner_true", "a"))
    graph.add_edge(create_edge("shared", "value", "inner_false", "a"))
    return graph


def _three_nested_if_graph_with_extra_middle_fanout() -> Graph:
    graph = _three_nested_if_graph_with_middle_leaf_fanout()
    graph.add_node(AddInvocation(id="middle_side_consumer_2", b=2))
    graph.add_edge(create_edge("middle_if", "value", "middle_side_consumer_2", "a"))
    return graph


def _three_nested_if_graph_with_non_leaf_middle_fanout() -> Graph:
    graph = _three_nested_if_graph_with_middle_leaf_fanout()
    graph.add_node(AddInvocation(id="middle_side_tail", b=2))
    graph.add_edge(create_edge("middle_side_consumer", "value", "middle_side_tail", "a"))
    return graph


def _three_nested_if_graph_with_inner_fanout() -> Graph:
    graph = _three_nested_if_graph_with_middle_leaf_fanout()
    graph.add_node(AddInvocation(id="inner_side_consumer", b=2))
    graph.add_edge(create_edge("inner_if", "value", "inner_side_consumer", "a"))
    return graph


def _three_nested_if_graph_with_shared_ancestor(**kwargs: bool) -> Graph:
    graph = _three_nested_if_graph(**kwargs)
    graph.add_node(AddInvocation(id="shared", a=1, b=1))
    graph.add_edge(create_edge("shared", "value", "inner_true", "a"))
    graph.add_edge(create_edge("shared", "value", "inner_false", "a"))
    return graph


def _four_nested_if_graph(
    *,
    root_condition: bool = True,
    outer_condition: bool = True,
    middle_condition: bool = True,
    inner_condition: bool = True,
    middle_branch: str = "true_input",
    outer_branch: str = "true_input",
    root_branch: str = "true_input",
    with_shared_ancestor: bool = False,
) -> Graph:
    branches = (middle_branch, outer_branch, root_branch)
    assert all(branch in {"true_input", "false_input"} for branch in branches)

    graph = Graph()
    graph.add_node(BooleanInvocation(id="root_condition", value=root_condition))
    graph.add_node(BooleanInvocation(id="outer_condition", value=outer_condition))
    graph.add_node(BooleanInvocation(id="middle_condition", value=middle_condition))
    graph.add_node(BooleanInvocation(id="inner_condition", value=inner_condition))
    graph.add_node(AddInvocation(id="inner_true", b=2))
    graph.add_node(AddInvocation(id="inner_false", b=3))
    graph.add_node(
        AddInvocation(
            id="middle_false" if middle_branch == "true_input" else "middle_true",
            a=10,
            b=0,
        )
    )
    graph.add_node(
        AddInvocation(
            id="outer_false" if outer_branch == "true_input" else "outer_true",
            a=20,
            b=0,
        )
    )
    graph.add_node(
        AddInvocation(
            id="root_false" if root_branch == "true_input" else "root_true",
            a=30,
            b=0,
        )
    )
    graph.add_node(IfInvocation(id="inner_if"))
    graph.add_node(IfInvocation(id="middle_if"))
    graph.add_node(IfInvocation(id="outer_if"))
    graph.add_node(IfInvocation(id="root_if"))
    graph.add_node(AddInvocation(id="sink", b=1))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("root_condition", "value", "root_if", "condition")
    connect("outer_condition", "value", "outer_if", "condition")
    connect("middle_condition", "value", "middle_if", "condition")
    connect("inner_condition", "value", "inner_if", "condition")
    connect("inner_true", "value", "inner_if", "true_input")
    connect("inner_false", "value", "inner_if", "false_input")
    connect("inner_if", "value", "middle_if", middle_branch)
    connect(
        "middle_false" if middle_branch == "true_input" else "middle_true",
        "value",
        "middle_if",
        "false_input" if middle_branch == "true_input" else "true_input",
    )
    connect("middle_if", "value", "outer_if", outer_branch)
    connect(
        "outer_false" if outer_branch == "true_input" else "outer_true",
        "value",
        "outer_if",
        "false_input" if outer_branch == "true_input" else "true_input",
    )
    connect("outer_if", "value", "root_if", root_branch)
    connect(
        "root_false" if root_branch == "true_input" else "root_true",
        "value",
        "root_if",
        "false_input" if root_branch == "true_input" else "true_input",
    )
    connect("root_if", "value", "sink", "a")

    if with_shared_ancestor:
        graph.add_node(AddInvocation(id="shared", a=1, b=1))
        connect("shared", "value", "inner_true", "a")
        connect("shared", "value", "inner_false", "a")
    else:
        graph.get_node("inner_true").a = 2
        graph.get_node("inner_false").a = 3
    return graph


def _flat_if_graph(*, condition: bool = True) -> Graph:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="condition", value=condition))
    graph.add_node(AddInvocation(id="true_branch", a=2, b=3))
    graph.add_node(AddInvocation(id="false_branch", a=10, b=20))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(AddInvocation(id="sink", b=1))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    connect("condition", "value", "if", "condition")
    connect("true_branch", "value", "if", "true_input")
    connect("false_branch", "value", "if", "false_input")
    connect("if", "value", "sink", "a")
    return graph


def _noncanonical_flat_if_graph(*, condition: bool = True) -> Graph:
    graph = _flat_if_graph(condition=condition)
    graph.delete_node("true_branch")
    graph.add_node(AddInvocation(id="true_source", a=2, b=3))
    graph.add_node(AddInvocation(id="true_branch", b=4))
    graph.add_edge(create_edge("true_source", "value", "true_branch", "a"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    return graph


def _sibling_if_graph(
    *, first_condition: bool = True, second_condition: bool = True, with_shared_ancestor: bool = False
) -> Graph:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="first_condition", value=first_condition))
    graph.add_node(BooleanInvocation(id="second_condition", value=second_condition))
    graph.add_node(AddInvocation(id="first_true", b=3))
    graph.add_node(AddInvocation(id="first_false", a=10, b=1))
    graph.add_node(AddInvocation(id="second_true", b=4))
    graph.add_node(AddInvocation(id="second_false", a=20, b=1))
    graph.add_node(IfInvocation(id="first_if"))
    graph.add_node(IfInvocation(id="second_if"))
    graph.add_node(AddInvocation(id="first_sink", b=100))
    graph.add_node(AddInvocation(id="second_sink", b=200))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    if with_shared_ancestor:
        graph.add_node(AddInvocation(id="shared", a=1, b=1))
        connect("shared", "value", "first_true", "a")
        connect("shared", "value", "second_true", "a")
    connect("first_condition", "value", "first_if", "condition")
    connect("first_true", "value", "first_if", "true_input")
    connect("first_false", "value", "first_if", "false_input")
    connect("second_condition", "value", "second_if", "condition")
    connect("second_true", "value", "second_if", "true_input")
    connect("second_false", "value", "second_if", "false_input")
    connect("first_if", "value", "first_sink", "a")
    connect("second_if", "value", "second_sink", "a")
    return graph


def _three_sibling_if_graph(
    *,
    first_condition: bool = True,
    second_condition: bool = True,
    third_condition: bool = True,
    with_shared_ancestor: bool = False,
) -> Graph:
    graph = _sibling_if_graph(
        first_condition=first_condition,
        second_condition=second_condition,
        with_shared_ancestor=with_shared_ancestor,
    )
    graph.add_node(BooleanInvocation(id="third_condition", value=third_condition))
    graph.add_node(AddInvocation(id="third_true", b=5))
    graph.add_node(AddInvocation(id="third_false", a=30, b=1))
    graph.add_node(IfInvocation(id="third_if"))
    graph.add_node(AddInvocation(id="third_sink", b=300))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    if with_shared_ancestor:
        connect("shared", "value", "third_true", "a")
    connect("third_condition", "value", "third_if", "condition")
    connect("third_true", "value", "third_if", "true_input")
    connect("third_false", "value", "third_if", "false_input")
    connect("third_if", "value", "third_sink", "a")
    return graph


def _four_sibling_if_graph(
    *,
    first_condition: bool = True,
    second_condition: bool = True,
    third_condition: bool = True,
    fourth_condition: bool = True,
    with_shared_ancestor: bool = False,
) -> Graph:
    graph = _three_sibling_if_graph(
        first_condition=first_condition,
        second_condition=second_condition,
        third_condition=third_condition,
        with_shared_ancestor=with_shared_ancestor,
    )
    graph.add_node(BooleanInvocation(id="fourth_condition", value=fourth_condition))
    graph.add_node(AddInvocation(id="fourth_true", b=6))
    graph.add_node(AddInvocation(id="fourth_false", a=40, b=1))
    graph.add_node(IfInvocation(id="fourth_if"))
    graph.add_node(AddInvocation(id="fourth_sink", b=400))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    if with_shared_ancestor:
        connect("shared", "value", "fourth_true", "a")
    connect("fourth_condition", "value", "fourth_if", "condition")
    connect("fourth_true", "value", "fourth_if", "true_input")
    connect("fourth_false", "value", "fourth_if", "false_input")
    connect("fourth_if", "value", "fourth_sink", "a")
    return graph


def _indirectly_connected_sibling_if_graph() -> Graph:
    graph = _sibling_if_graph()
    graph.delete_node("second_true")
    graph.add_node(AddInvocation(id="bridge", b=5))
    graph.add_edge(create_edge("first_if", "value", "bridge", "a"))
    graph.add_edge(create_edge("bridge", "value", "second_if", "true_input"))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_literal_if_keeps_live_consumer_while_pruning_nested_unused_edge(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="first_condition", value=True))
    graph.add_node(AddInvocation(id="first_true", a=1, b=1))
    graph.add_node(AddInvocation(id="first_false", a=2, b=2))
    graph.add_node(IfInvocation(id="first_if"))
    graph.add_node(AnyTypeTestInvocation(id="first_sink"))
    graph.add_node(AnyTypeTestInvocation(id="second_true", value="selected"))
    graph.add_node(IfInvocation(id="second_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("first_condition", "value", "first_if", "condition"))
    graph.add_edge(create_edge("first_true", "value", "first_if", "true_input"))
    graph.add_edge(create_edge("first_false", "value", "first_if", "false_input"))
    graph.add_edge(create_edge("first_if", "value", "second_if", "false_input"))
    graph.add_edge(create_edge("first_if", "value", "first_sink", "value"))
    graph.add_edge(create_edge("second_true", "value", "second_if", "true_input"))
    graph.add_edge(create_edge("second_if", "value", "sink", "value"))

    state = GraphExecutionState(graph=graph)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert "second_true" in trace
    assert "second_if" in trace
    assert "sink" in trace
    assert "first_false" not in trace
    first_sink_id = next(iter(state.source_prepared_mapping["first_sink"]))
    assert state.results[first_sink_id].value == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_private_branch_shared_only_with_unselected_if_branch_is_pruned(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="first_condition", value=False))
    graph.add_node(AddInvocation(id="first_true", a=1, b=1))
    graph.add_node(AddInvocation(id="first_false", a=2, b=2))
    graph.add_node(IfInvocation(id="first_if"))
    graph.add_node(AnyTypeTestInvocation(id="first_sink"))
    graph.add_node(AnyTypeTestInvocation(id="second_true", value="selected"))
    graph.add_node(IfInvocation(id="second_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="second_sink"))
    graph.add_edge(create_edge("first_condition", "value", "first_if", "condition"))
    graph.add_edge(create_edge("first_true", "value", "first_if", "true_input"))
    graph.add_edge(create_edge("first_false", "value", "first_if", "false_input"))
    graph.add_edge(create_edge("first_if", "value", "first_sink", "value"))
    graph.add_edge(create_edge("first_true", "value", "second_if", "false_input"))
    graph.add_edge(create_edge("second_true", "value", "second_if", "true_input"))
    graph.add_edge(create_edge("second_if", "value", "second_sink", "value"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert "first_true" not in trace
    assert "first_false" in trace
    assert "second_true" in trace
    assert "second_sink" in trace
    second_sink_id = next(iter(state.source_prepared_mapping["second_sink"]))
    assert state.results[second_sink_id].value == "selected"


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_private_branch_passthrough_to_unselected_if_branch_is_pruned(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="first_condition", value=False))
    graph.add_node(AddInvocation(id="first_true", a=1, b=1))
    graph.add_node(AddInvocation(id="first_false", a=2, b=2))
    graph.add_node(IfInvocation(id="first_if"))
    graph.add_node(AnyTypeTestInvocation(id="first_sink"))
    graph.add_node(AddInvocation(id="passthrough", b=1))
    graph.add_node(AnyTypeTestInvocation(id="second_true", value="selected"))
    graph.add_node(IfInvocation(id="second_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="second_sink"))
    graph.add_edge(create_edge("first_condition", "value", "first_if", "condition"))
    graph.add_edge(create_edge("first_true", "value", "first_if", "true_input"))
    graph.add_edge(create_edge("first_false", "value", "first_if", "false_input"))
    graph.add_edge(create_edge("first_if", "value", "first_sink", "value"))
    graph.add_edge(create_edge("first_true", "value", "passthrough", "a"))
    graph.add_edge(create_edge("passthrough", "value", "second_if", "false_input"))
    graph.add_edge(create_edge("second_true", "value", "second_if", "true_input"))
    graph.add_edge(create_edge("second_if", "value", "second_sink", "value"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert "first_true" not in trace
    assert "passthrough" not in trace
    assert "first_false" in trace
    assert "second_true" in trace
    assert "second_sink" in trace
    second_sink_id = next(iter(state.source_prepared_mapping["second_sink"]))
    assert state.results[second_sink_id].value == "selected"


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_unselected_literal_branch_keeps_dynamic_condition_ancestor_live(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="p", value=True))
    graph.add_node(FixedCollectionTestInvocation(id="m"))
    graph.add_node(IfInvocation(id="first_if", condition=False))
    graph.add_node(AnyTypeTestInvocation(id="first_false", value="first-false"))
    graph.add_node(IfInvocation(id="literal_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="literal_true", value="literal-selected"))
    graph.add_node(IfInvocation(id="dynamic_if"))
    graph.add_node(AnyTypeTestInvocation(id="dynamic_true", value="dynamic-selected"))
    graph.add_node(AnyTypeTestInvocation(id="dynamic_false", value="dynamic-fallback"))
    graph.add_node(AnyTypeTestInvocation(id="dynamic_sink"))
    graph.add_node(CollectionConcatInvocation(id="unrelated_source", first=[1]))
    graph.add_node(IterateInvocation(id="unrelated_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="unrelated_body"))
    graph.add_node(CollectInvocation(id="unrelated_collect"))
    for source, source_field, destination, destination_field in (
        ("p", "value", "first_if", "true_input"),
        ("p", "value", "m", "value"),
        ("first_false", "value", "first_if", "false_input"),
        ("m", "condition", "dynamic_if", "condition"),
        ("m", "condition", "literal_if", "false_input"),
        ("literal_true", "value", "literal_if", "true_input"),
        ("dynamic_true", "value", "dynamic_if", "true_input"),
        ("dynamic_false", "value", "dynamic_if", "false_input"),
        ("dynamic_if", "value", "dynamic_sink", "value"),
        ("unrelated_source", "collection", "unrelated_iterate", "collection"),
        ("unrelated_iterate", "item", "unrelated_body", "value"),
        ("unrelated_body", "value", "unrelated_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert "m" in trace
    assert "dynamic_if" in trace
    dynamic_sink_id = next(iter(state.source_prepared_mapping["dynamic_sink"]))
    assert state.results[dynamic_sink_id].value == "dynamic-selected"


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_connected_fixed_if_preserves_shared_unused_input_for_computed_if(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="x", a=1, b=1))
    graph.add_node(AddInvocation(id="y", a=2, b=2))
    graph.add_node(AddInvocation(id="z", a=3, b=3))
    graph.add_node(IfInvocation(id="fixed_if", condition=True))
    graph.add_node(FixedCollectionTestInvocation(id="to_bool"))
    graph.add_node(IfInvocation(id="computed_if"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("x", "value", "fixed_if", "true_input"),
        ("y", "value", "fixed_if", "false_input"),
        ("fixed_if", "value", "to_bool", "value"),
        ("to_bool", "condition", "computed_if", "condition"),
        ("z", "value", "computed_if", "true_input"),
        ("y", "value", "computed_if", "false_input"),
        ("computed_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 6


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_unselected_nested_if_preserves_owner_shared_input_for_sink(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="x", a=1, b=1))
    graph.add_node(AddInvocation(id="y", a=2, b=2))
    graph.add_node(IfInvocation(id="inner_if", condition=False))
    graph.add_node(IfInvocation(id="outer_if", condition=False))
    graph.add_node(AnyTypeTestInvocation(id="x_sink"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("x", "value", "inner_if", "true_input"),
        ("x", "value", "inner_if", "false_input"),
        ("x", "value", "x_sink", "value"),
        ("inner_if", "value", "outer_if", "true_input"),
        ("y", "value", "outer_if", "false_input"),
        ("outer_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 4


@pytest.mark.parametrize("inner_condition", [True, False], ids=["inner-true", "inner-false"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_outer_fixed_if_retires_nested_unused_branch(
    inner_condition: bool,
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="inner_true", a=1, b=1))
    graph.add_node(AddInvocation(id="inner_false", a=2, b=2))
    graph.add_node(AddInvocation(id="outer_false", a=2, b=2))
    graph.add_node(IfInvocation(id="inner_if", condition=inner_condition))
    graph.add_node(IfInvocation(id="outer_if", condition=False))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("inner_true", "value", "inner_if", "true_input"),
        ("inner_false", "value", "inner_if", "false_input"),
        ("inner_if", "value", "outer_if", "true_input"),
        ("outer_false", "value", "outer_if", "false_input"),
        ("outer_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert "inner_if" not in trace
    assert "inner_true" not in trace
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 4


def _connected_fixed_if_graph(*, with_disconnected_iterate: bool = False, with_independent_if: bool = False) -> Graph:
    graph = Graph()
    graph.add_node(AddInvocation(id="x", a=1, b=1))
    graph.add_node(AddInvocation(id="p", a=1, b=1))
    graph.add_node(AddInvocation(id="y", b=2))
    graph.add_node(AddInvocation(id="z", a=3, b=3))
    graph.add_node(IfInvocation(id="fixed_if", condition=True))
    graph.add_node(FixedCollectionTestInvocation(id="to_bool"))
    graph.add_node(IfInvocation(id="computed_if"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("p", "value", "y", "a"),
        ("x", "value", "fixed_if", "true_input"),
        ("y", "value", "fixed_if", "false_input"),
        ("fixed_if", "value", "to_bool", "value"),
        ("to_bool", "condition", "computed_if", "condition"),
        ("z", "value", "computed_if", "true_input"),
        ("y", "value", "computed_if", "false_input"),
        ("computed_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    if with_disconnected_iterate:
        graph.add_node(CollectionConcatInvocation(id="unrelated_source", first=[1]))
        graph.add_node(IterateInvocation(id="unrelated_iterate"))
        graph.add_node(AnyTypeTestInvocation(id="unrelated_body"))
        graph.add_node(CollectInvocation(id="unrelated_collect"))
        for source, source_field, destination, destination_field in (
            ("unrelated_source", "collection", "unrelated_iterate", "collection"),
            ("unrelated_iterate", "item", "unrelated_body", "value"),
            ("unrelated_body", "value", "unrelated_collect", "item"),
        ):
            graph.add_edge(create_edge(source, source_field, destination, destination_field))

    if with_independent_if:
        graph.add_node(AddInvocation(id="independent_true", a=4, b=4))
        graph.add_node(IfInvocation(id="independent_if", condition=True))
        graph.add_node(AnyTypeTestInvocation(id="independent_sink"))
        for source, source_field, destination, destination_field in (
            ("independent_true", "value", "independent_if", "true_input"),
            ("y", "value", "independent_if", "false_input"),
            ("independent_if", "value", "independent_sink", "value"),
        ):
            graph.add_edge(create_edge(source, source_field, destination, destination_field))

    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("with_disconnected_iterate", "with_independent_if"),
    [(False, False), (True, False), (False, True)],
    ids=["upstream", "disconnected-iterate", "independent-fixed-if"],
)
def test_connected_fixed_if_preserves_upstream_and_eager_routes(
    force_compatibility_scheduler: bool,
    with_disconnected_iterate: bool,
    with_independent_if: bool,
) -> None:
    trace, state = _run_graph(
        GraphExecutionState(
            graph=_connected_fixed_if_graph(
                with_disconnected_iterate=with_disconnected_iterate,
                with_independent_if=with_independent_if,
            )
        ),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), trace
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 6
    if with_independent_if:
        independent_sink_id = next(iter(state.source_prepared_mapping["independent_sink"]))
        assert state.results[independent_sink_id].value == 8


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_connected_fixed_if_keeps_dynamic_condition_before_private_upstream(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="x", a=1, b=1))
    graph.add_node(IfInvocation(id="fixed_if", condition=True))
    graph.add_node(AddInvocation(id="condition_seed", a=1, b=1))
    graph.add_node(AddInvocation(id="condition_step", b=1))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(IfInvocation(id="dynamic_if"))
    graph.add_node(AnyTypeTestInvocation(id="dynamic_false", value="fallback"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("x", "value", "fixed_if", "true_input"),
        ("fixed_if", "value", "dynamic_if", "true_input"),
        ("condition_seed", "value", "condition_step", "a"),
        ("condition_step", "value", "condition", "value"),
        ("condition", "condition", "dynamic_if", "condition"),
        ("dynamic_false", "value", "dynamic_if", "false_input"),
        ("dynamic_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert trace.index("condition_seed") < trace.index("x")
    assert trace.index("condition_step") < trace.index("x")
    assert trace.index("condition") < trace.index("x")
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 2


def test_long_literal_if_branch_compiles_membership_once(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = Graph()
    graph.add_node(IfInvocation(id="if", condition=True))
    graph.add_node(AddInvocation(id="false_branch", a=1, b=1))
    branch_ids = ["branch_0"]
    graph.add_node(AddInvocation(id=branch_ids[0], a=1, b=1))
    for index in range(1, 64):
        node_id = f"branch_{index}"
        graph.add_node(AddInvocation(id=node_id, b=1))
        graph.add_edge(create_edge(branch_ids[-1], "value", node_id, "a"))
        branch_ids.append(node_id)
    graph.add_edge(create_edge(branch_ids[-1], "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    state = GraphExecutionState(graph=graph)

    calls = 0
    original = graph_module.graph_if_dependencies._get_fresh_if_branch_sources

    def record_branch_compilation(*args: Any, **kwargs: Any) -> set[str]:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(graph_module.graph_if_dependencies, "_get_fresh_if_branch_sources", record_branch_compilation)
    for source_id in branch_ids:
        state._get_source_activation_dependencies(source_id)

    assert calls <= 1


def test_long_literal_if_reuses_candidate_status_and_topological_order(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = Graph()
    graph.add_node(IfInvocation(id="if", condition=True))
    graph.add_node(AddInvocation(id="false_branch", a=1, b=1))
    branch_ids = ["branch_0"]
    graph.add_node(AddInvocation(id=branch_ids[0], a=1, b=1))
    for index in range(1, 64):
        node_id = f"branch_{index}"
        graph.add_node(AddInvocation(id=node_id, b=1))
        graph.add_edge(create_edge(branch_ids[-1], "value", node_id, "a"))
        branch_ids.append(node_id)
    graph.add_edge(create_edge(branch_ids[-1], "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    state = GraphExecutionState(graph=graph)

    candidate_calls = 0
    topological_order_calls = 0
    original_candidate = graph_module.graph_if_dependencies._is_fresh_lazy_if_candidate
    original_topological_order = graph_module.graph_if_dependencies._get_if_topological_order

    def record_candidate(*args: Any, **kwargs: Any) -> bool:
        nonlocal candidate_calls
        candidate_calls += 1
        return original_candidate(*args, **kwargs)

    def record_topological_order(*args: Any, **kwargs: Any) -> tuple[str, ...] | None:
        nonlocal topological_order_calls
        topological_order_calls += 1
        return original_topological_order(*args, **kwargs)

    monkeypatch.setattr(graph_module.graph_if_dependencies, "_is_fresh_lazy_if_candidate", record_candidate)
    monkeypatch.setattr(graph_module.graph_if_dependencies, "_get_if_topological_order", record_topological_order)
    for source_id in branch_ids:
        state._get_source_activation_dependencies(source_id)

    assert candidate_calls <= 1
    assert topological_order_calls <= 1


def test_long_branch_with_disconnected_iterate_reuses_graph_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = Graph()
    graph.add_node(IfInvocation(id="if", condition=True))
    graph.add_node(AddInvocation(id="false_branch", a=1, b=1))
    branch_ids = ["branch_0"]
    graph.add_node(AddInvocation(id=branch_ids[0], a=1, b=1))
    for index in range(1, 64):
        node_id = f"branch_{index}"
        graph.add_node(AddInvocation(id=node_id, b=1))
        graph.add_edge(create_edge(branch_ids[-1], "value", node_id, "a"))
        branch_ids.append(node_id)
    graph.add_edge(create_edge(branch_ids[-1], "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_node(CollectionConcatInvocation(id="unrelated_source", first=[1]))
    graph.add_node(IterateInvocation(id="unrelated_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="unrelated_body"))
    graph.add_node(CollectInvocation(id="unrelated_collect"))
    for source, source_field, destination, destination_field in (
        ("unrelated_source", "collection", "unrelated_iterate", "collection"),
        ("unrelated_iterate", "item", "unrelated_body", "value"),
        ("unrelated_body", "value", "unrelated_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    state = GraphExecutionState(graph=graph)

    candidate_calls = 0
    control_flow_context_calls = 0
    fresh_if_node_calls = 0
    original_candidate = graph_module.graph_if_dependencies._is_fresh_lazy_if_candidate
    original_control_flow_context = graph_module.graph_if_dependencies._has_if_control_flow_context
    original_fresh_if_nodes = graph_module.graph_if_dependencies._get_fresh_if_nodes

    def record_candidate(*args: Any, **kwargs: Any) -> bool:
        nonlocal candidate_calls
        candidate_calls += 1
        return original_candidate(*args, **kwargs)

    def record_control_flow_context(*args: Any, **kwargs: Any) -> bool:
        nonlocal control_flow_context_calls
        control_flow_context_calls += 1
        return original_control_flow_context(*args, **kwargs)

    def record_fresh_if_nodes(*args: Any, **kwargs: Any) -> tuple[IfInvocation, ...]:
        nonlocal fresh_if_node_calls
        fresh_if_node_calls += 1
        return original_fresh_if_nodes(*args, **kwargs)

    monkeypatch.setattr(graph_module.graph_if_dependencies, "_is_fresh_lazy_if_candidate", record_candidate)
    monkeypatch.setattr(graph_module.graph_if_dependencies, "_has_if_control_flow_context", record_control_flow_context)
    monkeypatch.setattr(graph_module.graph_if_dependencies, "_get_fresh_if_nodes", record_fresh_if_nodes)
    for source_id in branch_ids:
        state._get_source_activation_dependencies(source_id)

    assert candidate_calls <= 1
    assert control_flow_context_calls <= 1
    assert fresh_if_node_calls <= 1


def _dynamic_if_with_unrelated_loop_graph(loop_variant: str) -> Graph:
    graph = Graph()
    graph.add_node(AddInvocation(id="condition_seed", a=1, b=1))
    graph.add_node(AddInvocation(id="condition_step", b=1))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AddInvocation(id="true_branch", a=4, b=1))
    graph.add_node(AnyTypeTestInvocation(id="true_side_effect"))
    graph.add_node(AnyTypeTestInvocation(id="root_opposite", value=9))
    graph.add_node(IfInvocation(id="dynamic_if"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("condition_seed", "value", "condition_step", "a"),
        ("condition_step", "value", "condition", "value"),
        ("condition", "condition", "dynamic_if", "condition"),
        ("true_branch", "value", "dynamic_if", "true_input"),
        ("true_branch", "value", "true_side_effect", "value"),
        ("root_opposite", "value", "dynamic_if", "false_input"),
        ("dynamic_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    if loop_variant == "iterate":
        graph.add_node(CollectionConcatInvocation(id="loop_source", first=[1]))
        graph.add_node(IterateInvocation(id="loop_iterate"))
        graph.add_node(AnyTypeTestInvocation(id="loop_body"))
        graph.add_node(CollectInvocation(id="loop_collect"))
        for source, source_field, destination, destination_field in (
            ("loop_source", "collection", "loop_iterate", "collection"),
            ("loop_iterate", "item", "loop_body", "value"),
            ("loop_body", "value", "loop_collect", "item"),
        ):
            graph.add_edge(create_edge(source, source_field, destination, destination_field))
    else:
        graph.add_node(ForInvocation(id="loop_for", collection=[1]))
        graph.add_node(AnyTypeTestInvocation(id="loop_body"))
        graph.add_node(ForReturnInvocation(id="loop_return"))
        for source, source_field, destination, destination_field in (
            ("loop_for", "item", "loop_body", "value"),
            ("loop_body", "value", "loop_return", "output"),
        ):
            graph.add_edge(create_edge(source, source_field, destination, destination_field))
        graph.add_edge(create_loop_linkage("loop_for", "loop_return"))

    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("loop_variant", ["iterate", "for"], ids=["iterate-collect", "for-return"])
def test_dynamic_if_condition_resolves_before_root_private_opposite_branch(
    force_compatibility_scheduler: bool,
    loop_variant: str,
) -> None:
    trace, state = _run_graph(
        GraphExecutionState(graph=_dynamic_if_with_unrelated_loop_graph(loop_variant)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), trace
    assert trace.index("condition_seed") < trace.index("root_opposite")
    assert trace.index("condition_step") < trace.index("root_opposite")
    assert trace.index("condition") < trace.index("root_opposite")
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 5


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_flat_dynamic_if_condition_resolves_before_root_opposite_branch(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="condition_seed", a=1, b=1))
    graph.add_node(AddInvocation(id="condition_step", b=1))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AddInvocation(id="true_branch", a=4, b=1))
    graph.add_node(AnyTypeTestInvocation(id="true_side_effect"))
    graph.add_node(AnyTypeTestInvocation(id="root_opposite", value=9))
    graph.add_node(IfInvocation(id="dynamic_if"))
    graph.add_node(IfInvocation(id="downstream_literal_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="downstream_false", value=10))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    for source, source_field, destination, destination_field in (
        ("condition_seed", "value", "condition_step", "a"),
        ("condition_step", "value", "condition", "value"),
        ("condition", "condition", "dynamic_if", "condition"),
        ("true_branch", "value", "dynamic_if", "true_input"),
        ("true_branch", "value", "true_side_effect", "value"),
        ("root_opposite", "value", "dynamic_if", "false_input"),
        ("dynamic_if", "value", "downstream_literal_if", "true_input"),
        ("downstream_false", "value", "downstream_literal_if", "false_input"),
        ("downstream_literal_if", "value", "sink", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert trace.index("condition_seed") < trace.index("root_opposite")
    assert trace.index("condition_step") < trace.index("root_opposite")
    assert trace.index("condition") < trace.index("root_opposite")
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 5


def _flat_for_graph(
    *,
    with_after: bool = False,
    collection: list[Any] | None = None,
    input_collection: list[Any] | None = None,
    body_returns_none: bool = False,
) -> Graph:
    graph = Graph()
    collection = [1, 2] if collection is None else collection
    graph.add_node(ForInvocation(id="for", collection=collection))
    if input_collection is not None:
        graph.add_node(AnyTypeTestInvocation(id="collection", value=input_collection))
    graph.add_node(UnionCollectionTestInvocation(id="body") if body_returns_none else AddInvocation(id="body", b=10))
    graph.add_node(ForReturnInvocation(id="return"))
    if with_after:
        graph.add_node(AnyTypeTestInvocation(id="after"))
    if input_collection is not None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="collection", field="value"),
                destination=EdgeConnection(node_id="for", field="collection"),
            )
        )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="for", field="item"),
            destination=EdgeConnection(node_id="body", field="value" if body_returns_none else "a"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="body", field="value"),
            destination=EdgeConnection(node_id="return", field="output"),
        )
    )
    graph.add_edge(
        Edge(
            type="loop_linkage",
            source=EdgeConnection(node_id="for", field="loop_linkage"),
            destination=EdgeConnection(node_id="return", field="loop_linkage"),
        )
    )
    if with_after:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="for", field="output_collection"),
                destination=EdgeConnection(node_id="after", field="value"),
            )
        )
    return graph


def _nested_for_graph(*, outer_collection: list[list[str]] | None = None) -> Graph:
    graph = Graph()
    graph.add_node(
        ForInvocation(id="outer_for", collection=[["a", "b"], ["c"]] if outer_collection is None else outer_collection)
    )
    graph.add_node(ForInvocation(id="inner_for"))
    graph.add_node(AnyTypeTestInvocation(id="inner_body"))
    graph.add_node(ForReturnInvocation(id="inner_return"))
    graph.add_node(ForReturnInvocation(id="outer_return"))
    graph.add_node(AnyTypeTestInvocation(id="after"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    connect("outer_for", "item", "inner_for", "collection")
    connect("inner_for", "item", "inner_body", "value")
    connect("inner_body", "value", "inner_return", "output")
    connect("inner_for", "output_collection", "outer_return", "output")
    connect("outer_for", "output_collection", "after", "value")
    graph.add_edge(create_loop_linkage("outer_for", "outer_return"))
    graph.add_edge(create_loop_linkage("inner_for", "inner_return"))
    return graph


def _two_sibling_nested_for_fan_in_graph(
    *, outer_collection: list[list[str]] | None = None, outer_output_field: str = "output_collection"
) -> Graph:
    graph = Graph()
    graph.add_node(
        ForInvocation(id="outer_for", collection=[["a", "b"], ["c"]] if outer_collection is None else outer_collection)
    )
    graph.add_node(ForInvocation(id="left_for"))
    graph.add_node(ForInvocation(id="right_for"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="left_body", marker="left:"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="right_body", marker="right:"))
    graph.add_node(ForReturnInvocation(id="left_return"))
    graph.add_node(ForReturnInvocation(id="right_return"))
    graph.add_node(CollectionConcatInvocation(id="join"))
    graph.add_node(ForReturnInvocation(id="outer_return"))
    graph.add_node(AnyTypeTestInvocation(id="after"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_for", "item", "left_for", "collection")
    connect("outer_for", "item", "right_for", "collection")
    connect("left_for", "item", "left_body", "value")
    connect("right_for", "item", "right_body", "value")
    connect("left_body", "value", "left_return", "output")
    connect("right_body", "value", "right_return", "output")
    connect("left_for", "output_collection", "join", "first")
    connect("right_for", "output_collection", "join", "second")
    connect("join", "collection", "outer_return", "output")
    connect("outer_for", outer_output_field, "after", "value")
    graph.add_edge(create_loop_linkage("outer_for", "outer_return"))
    graph.add_edge(create_loop_linkage("left_for", "left_return"))
    graph.add_edge(create_loop_linkage("right_for", "right_return"))
    return graph


def _three_level_nested_for_graph(*, outer_collection: list[list[list[str]]] | None = None) -> Graph:
    graph = Graph()
    graph.add_node(
        ForInvocation(
            id="outer_for",
            collection=[[["a", "b"], ["c"]], [["d"]]] if outer_collection is None else outer_collection,
        )
    )
    graph.add_node(ForInvocation(id="middle_for"))
    graph.add_node(ForInvocation(id="inner_for"))
    graph.add_node(AnyTypeTestInvocation(id="inner_body"))
    graph.add_node(ForReturnInvocation(id="inner_return"))
    graph.add_node(ForReturnInvocation(id="middle_return"))
    graph.add_node(ForReturnInvocation(id="outer_return"))
    graph.add_node(AnyTypeTestInvocation(id="after"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_for", "item", "middle_for", "collection")
    connect("middle_for", "item", "inner_for", "collection")
    connect("inner_for", "item", "inner_body", "value")
    connect("inner_body", "value", "inner_return", "output")
    connect("inner_for", "output_collection", "middle_return", "output")
    connect("middle_for", "output_collection", "outer_return", "output")
    connect("outer_for", "output_collection", "after", "value")
    graph.add_edge(create_loop_linkage("outer_for", "outer_return"))
    graph.add_edge(create_loop_linkage("middle_for", "middle_return"))
    graph.add_edge(create_loop_linkage("inner_for", "inner_return"))
    return graph


def _four_level_nested_for_graph(*, outer_collection: list[list[list[list[str]]]] | None = None) -> Graph:
    graph = _three_level_nested_for_graph()
    graph.get_node("outer_for").collection = (
        [[[["a", "b"], ["c"]], [["d"]]], [[["e"]]]] if outer_collection is None else outer_collection
    )
    graph.delete_node("inner_body")
    graph.add_node(ForInvocation(id="deep_for"))
    graph.add_node(AnyTypeTestInvocation(id="deep_body"))
    graph.add_node(ForReturnInvocation(id="deep_return"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("inner_for", "item", "deep_for", "collection")
    connect("deep_for", "item", "deep_body", "value")
    connect("deep_body", "value", "deep_return", "output")
    connect("deep_for", "output_collection", "inner_return", "output")
    graph.add_edge(create_loop_linkage("deep_for", "deep_return"))
    return graph


def _sibling_nested_for_graph() -> Graph:
    graph = _three_level_nested_for_graph()
    middle_return_edge = next(
        edge for edge in graph._get_input_edges("middle_return", "output") if edge.source.node_id == "inner_for"
    )
    graph.delete_edge(middle_return_edge)
    graph.add_node(ForInvocation(id="sibling_for"))
    graph.add_node(AnyTypeTestInvocation(id="sibling_body"))
    graph.add_node(ForReturnInvocation(id="sibling_return"))
    graph.add_node(CollectionConcatInvocation(id="middle_join"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("middle_for", "item", "sibling_for", "collection")
    connect("sibling_for", "item", "sibling_body", "value")
    connect("sibling_body", "value", "sibling_return", "output")
    connect("inner_for", "output_collection", "middle_join", "first")
    connect("sibling_for", "output_collection", "middle_join", "second")
    connect("middle_join", "collection", "middle_return", "output")
    graph.add_edge(create_loop_linkage("sibling_for", "sibling_return"))
    return graph


def _input_driven_three_level_nested_for_graph() -> Graph:
    graph = _three_level_nested_for_graph()
    graph.get_node("outer_for").collection = []
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[[["a", "b"], ["c"]], [["d"]]]))
    graph.add_edge(create_edge("outer_source", "collection", "outer_for", "collection"))
    return graph


def _input_driven_three_level_nested_for_graph_with_collection(
    outer_collection: list[list[list[str]]],
) -> Graph:
    graph = _three_level_nested_for_graph(outer_collection=outer_collection)
    graph.get_node("outer_for").collection = []
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=outer_collection))
    graph.add_edge(create_edge("outer_source", "collection", "outer_for", "collection"))
    return graph


def _input_driven_three_level_nested_for_graph_with_extra_node() -> Graph:
    graph = _input_driven_three_level_nested_for_graph()
    graph.add_node(AnyTypeTestInvocation(id="extra"))
    return graph


def _input_driven_nested_for_graph(*, outer_collection: list[list[str]] | None = None) -> Graph:
    graph = _nested_for_graph(outer_collection=outer_collection)
    graph.get_node("outer_for").collection = []
    graph.add_node(
        CollectionConcatInvocation(
            id="outer_source",
            first=[["a", "b"], ["c"]] if outer_collection is None else outer_collection,
        )
    )
    graph.add_edge(create_edge("outer_source", "collection", "outer_for", "collection"))
    return graph


def _malformed_three_level_nested_for_graph() -> Graph:
    graph = _three_level_nested_for_graph()
    outer_item_edge = next(
        edge for edge in graph._get_input_edges("middle_for", "collection") if edge.source.node_id == "outer_for"
    )
    graph.delete_edge(outer_item_edge)
    graph.add_node(AnyTypeTestInvocation(id="outer_bridge"))
    graph.add_edge(create_edge("outer_for", "item", "outer_bridge", "value"))
    graph.add_edge(create_edge("outer_bridge", "value", "middle_for", "collection"))
    return graph


def _input_driven_four_level_nested_for_graph() -> Graph:
    graph = _four_level_nested_for_graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[[[["a"]]]]))
    graph.add_edge(create_edge("outer_source", "collection", "outer_for", "collection"))
    return graph


def _malformed_four_level_nested_for_graph() -> Graph:
    graph = _four_level_nested_for_graph()
    outer_item_edge = next(
        edge for edge in graph._get_input_edges("middle_for", "collection") if edge.source.node_id == "outer_for"
    )
    graph.delete_edge(outer_item_edge)
    graph.add_node(AnyTypeTestInvocation(id="outer_bridge"))
    graph.add_edge(create_edge("outer_for", "item", "outer_bridge", "value"))
    graph.add_edge(create_edge("outer_bridge", "value", "middle_for", "collection"))
    return graph


def _five_level_nested_for_graph() -> Graph:
    graph = _four_level_nested_for_graph()
    graph.delete_node("deep_body")
    graph.add_node(ForInvocation(id="deepest_for"))
    graph.add_node(AnyTypeTestInvocation(id="deepest_body"))
    graph.add_node(ForReturnInvocation(id="deepest_return"))
    graph.add_edge(create_edge("deep_for", "item", "deepest_for", "collection"))
    graph.add_edge(create_edge("deepest_for", "item", "deepest_body", "value"))
    graph.add_edge(create_edge("deepest_body", "value", "deepest_return", "output"))
    graph.add_edge(create_edge("deepest_for", "output_collection", "deep_return", "output"))
    graph.add_edge(create_loop_linkage("deepest_for", "deepest_return"))
    return graph


def _four_level_nested_for_without_consumer() -> Graph:
    graph = _four_level_nested_for_graph()
    graph.delete_node("after")
    return graph


def _four_level_nested_for_with_extra_node() -> Graph:
    graph = _four_level_nested_for_graph()
    graph.add_node(AnyTypeTestInvocation(id="extra"))
    return graph


def _nested_for_iterate_collect_graph(*, outer_collection: list[list[str]] | None = None) -> Graph:
    graph = Graph()
    graph.add_node(ForInvocation(id="outer_for", collection=outer_collection or [["a", "b"], ["c"]]))
    graph.add_node(PolymorphicStringTestInvocation(id="nested_collection"))
    graph.add_node(IterateInvocation(id="nested_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="nested_body"))
    graph.add_node(CollectInvocation(id="nested_collect"))
    graph.add_node(ForReturnInvocation(id="outer_return"))
    graph.add_node(AnyTypeTestInvocation(id="after"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source, field=source_field),
                destination=EdgeConnection(node_id=destination, field=destination_field),
            )
        )

    connect("outer_for", "item", "nested_collection", "value")
    connect("nested_collection", "collection", "nested_iterate", "collection")
    connect("nested_iterate", "item", "nested_body", "value")
    connect("nested_body", "value", "nested_collect", "item")
    connect("nested_collect", "collection", "outer_return", "output")
    connect("outer_for", "output_collection", "after", "value")
    graph.add_edge(create_loop_linkage("outer_for", "outer_return"))
    return graph


def _input_driven_nested_for_iterate_collect_graph() -> Graph:
    graph = _nested_for_iterate_collect_graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[["a", "b"], ["c"]]))
    graph.add_edge(create_edge("outer_source", "collection", "outer_for", "collection"))
    return graph


def _serial_two_level_nested_for_iterate_collect_graph(*, outer_collection: list[list[str]] | None = None) -> Graph:
    graph = Graph()
    graph.add_node(ForInvocation(id="outer_for", collection=outer_collection or [["a", "b"], ["c"]]))
    graph.add_node(PolymorphicStringTestInvocation(id="nested_collection_1"))
    graph.add_node(IterateInvocation(id="nested_iterate_1"))
    graph.add_node(PolymorphicStringTestInvocation(id="nested_collection_2"))
    graph.add_node(IterateInvocation(id="nested_iterate_2"))
    graph.add_node(AnyTypeTestInvocation(id="nested_body"))
    graph.add_node(CollectInvocation(id="nested_collect"))
    graph.add_node(ForReturnInvocation(id="outer_return"))
    graph.add_node(AnyTypeTestInvocation(id="after"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_for", "item", "nested_collection_1", "value")
    connect("nested_collection_1", "collection", "nested_iterate_1", "collection")
    connect("nested_iterate_1", "item", "nested_collection_2", "value")
    connect("nested_collection_2", "collection", "nested_iterate_2", "collection")
    connect("nested_iterate_2", "item", "nested_body", "value")
    connect("nested_body", "value", "nested_collect", "item")
    connect("nested_collect", "collection", "outer_return", "output")
    connect("outer_for", "output_collection", "after", "value")
    graph.add_edge(create_loop_linkage("outer_for", "outer_return"))
    return graph


def _nested_iterate_chain_graph(*, outer_collection: list[list[str]] | None = None) -> Graph:
    """Existing nested-iterator shape: outer Iterate -> preparation -> inner Iterate -> body."""
    graph = Graph()
    graph.add_node(
        CollectionConcatInvocation(
            id="outer_source", first=[["a", "b"], ["c"]] if outer_collection is None else outer_collection
        )
    )
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(PolymorphicStringTestInvocation(id="inner_collection"))
    graph.add_node(IterateInvocation(id="inner_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "inner_collection", "value")
    connect("inner_collection", "collection", "inner_iterate", "collection")
    connect("inner_iterate", "item", "body", "value")
    return graph


def _nested_iterate_add_collect_graph() -> Graph:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="inner_source"))
    graph.add_node(IterateInvocation(id="inner_iterate"))
    graph.add_node(AddInvocation(id="add"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "inner_source", "value")
    connect("inner_source", "collection", "inner_iterate", "collection")
    connect("outer_iterate", "item", "add", "a")
    connect("inner_iterate", "item", "add", "b")
    connect("add", "value", "collect", "item")
    connect("collect", "collection", "sink", "value")
    return graph


def _add_unrelated_if(graph: Graph) -> Graph:
    graph.add_node(BooleanInvocation(id="unrelated_condition", value=True))
    graph.add_node(AddInvocation(id="unrelated_true", a=1, b=2))
    graph.add_node(AddInvocation(id="unrelated_false", a=3, b=4))
    graph.add_node(IfInvocation(id="unrelated_if"))
    graph.add_node(AddInvocation(id="unrelated_sink", b=1))
    graph.add_edge(create_edge("unrelated_condition", "value", "unrelated_if", "condition"))
    graph.add_edge(create_edge("unrelated_true", "value", "unrelated_if", "true_input"))
    graph.add_edge(create_edge("unrelated_false", "value", "unrelated_if", "false_input"))
    graph.add_edge(create_edge("unrelated_if", "value", "unrelated_sink", "a"))
    return graph


def _iterate_if_collect_inner_iterate_graph() -> Graph:
    """Build a validated nested Iterate graph with If output buffered through Collect.collection."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="true_source"))
    graph.add_node(FixedCollectionTestInvocation(id="false_source"))
    graph.add_node(IfInvocation(id="select_inner"))
    graph.add_node(CollectInvocation(id="selected_collection"))
    graph.add_node(IterateInvocation(id="inner_iterate"))
    graph.add_node(AddInvocation(id="add"))
    graph.add_node(CollectInvocation(id="results"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "true_source", "value")
    connect("outer_iterate", "item", "false_source", "value")
    connect("true_source", "condition", "select_inner", "condition")
    connect("true_source", "collection", "select_inner", "true_input")
    connect("false_source", "collection", "select_inner", "false_input")
    connect("select_inner", "value", "selected_collection", "collection")
    connect("selected_collection", "collection", "inner_iterate", "collection")
    connect("outer_iterate", "item", "add", "a")
    connect("inner_iterate", "item", "add", "b")
    connect("add", "value", "results", "item")
    connect("results", "collection", "sink", "value")
    return graph


def _chained_sibling_iterates_with_unrelated_if_graph() -> Graph:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="first_inner_source"))
    graph.add_node(FixedCollectionTestInvocation(id="second_inner_source"))
    graph.add_node(IterateInvocation(id="first_inner_iterate"))
    graph.add_node(IterateInvocation(id="second_inner_iterate"))
    graph.add_node(AddInvocation(id="first_add"))
    graph.add_node(AddInvocation(id="second_add"))
    graph.add_node(CollectInvocation(id="results"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "first_inner_source", "value")
    connect("outer_iterate", "item", "second_inner_source", "value")
    connect("first_inner_source", "collection", "first_inner_iterate", "collection")
    connect("second_inner_source", "collection", "second_inner_iterate", "collection")
    connect("outer_iterate", "item", "first_add", "a")
    connect("first_inner_iterate", "item", "first_add", "b")
    connect("first_add", "value", "second_add", "a")
    connect("second_inner_iterate", "item", "second_add", "b")
    connect("second_add", "value", "results", "item")
    connect("results", "collection", "sink", "value")
    return _add_unrelated_if(graph)


def _three_level_nested_iterate_chain_graph(*, outer_collection: list[list[list[str]]] | None = None) -> Graph:
    """Exact three-level serial nested-iterator shape."""
    graph = Graph()
    graph.add_node(
        CollectionConcatInvocation(
            id="outer_source",
            first=[[["a", "b"], ["c"]], [["d"]]] if outer_collection is None else outer_collection,
        )
    )
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(CollectionConcatInvocation(id="middle_collection"))
    graph.add_node(IterateInvocation(id="middle_iterate"))
    graph.add_node(CollectionConcatInvocation(id="inner_collection"))
    graph.add_node(IterateInvocation(id="inner_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "middle_collection", "first")
    connect("middle_collection", "collection", "middle_iterate", "collection")
    connect("middle_iterate", "item", "inner_collection", "first")
    connect("inner_collection", "collection", "inner_iterate", "collection")
    connect("inner_iterate", "item", "body", "value")
    return graph


def _four_level_nested_iterate_chain_graph(*, outer_collection: list[list[list[list[str]]]] | None = None) -> Graph:
    """Exact four-level serial nested-iterator shape."""
    graph = Graph()
    graph.add_node(
        CollectionConcatInvocation(
            id="outer_source",
            first=[[[["a", "b"], ["c"]], [["d"]]], [[["e"]]]] if outer_collection is None else outer_collection,
        )
    )
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level1_collection"))
    graph.add_node(IterateInvocation(id="level1_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level2_collection"))
    graph.add_node(IterateInvocation(id="level2_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level3_collection"))
    graph.add_node(IterateInvocation(id="level3_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "level1_collection", "first")
    connect("level1_collection", "collection", "level1_iterate", "collection")
    connect("level1_iterate", "item", "level2_collection", "first")
    connect("level2_collection", "collection", "level2_iterate", "collection")
    connect("level2_iterate", "item", "level3_collection", "first")
    connect("level3_collection", "collection", "level3_iterate", "collection")
    connect("level3_iterate", "item", "body", "value")
    return graph


def _five_level_nested_iterate_chain_graph(
    *, outer_collection: list[list[list[list[list[str]]]]] | None = None
) -> Graph:
    """Exact five-level serial nested-iterator shape."""
    graph = Graph()
    graph.add_node(
        CollectionConcatInvocation(
            id="outer_source",
            first=[
                [
                    [[["a", "b"]], [["c"]]],
                    [[["d"]]],
                ],
                [[[["e"]]]],
            ]
            if outer_collection is None
            else outer_collection,
        )
    )
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level1_collection"))
    graph.add_node(IterateInvocation(id="level1_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level2_collection"))
    graph.add_node(IterateInvocation(id="level2_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level3_collection"))
    graph.add_node(IterateInvocation(id="level3_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level4_collection"))
    graph.add_node(IterateInvocation(id="level4_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "level1_collection", "first")
    connect("level1_collection", "collection", "level1_iterate", "collection")
    connect("level1_iterate", "item", "level2_collection", "first")
    connect("level2_collection", "collection", "level2_iterate", "collection")
    connect("level2_iterate", "item", "level3_collection", "first")
    connect("level3_collection", "collection", "level3_iterate", "collection")
    connect("level3_iterate", "item", "level4_collection", "first")
    connect("level4_collection", "collection", "level4_iterate", "collection")
    connect("level4_iterate", "item", "body", "value")
    return graph


def _six_level_nested_iterate_chain_graph(
    *, outer_collection: list[list[list[list[list[list[str]]]]]] | None = None
) -> Graph:
    """Exact six-level serial nested-iterator shape."""
    graph = Graph()
    graph.add_node(
        CollectionConcatInvocation(
            id="outer_source",
            first=[
                [
                    [
                        [
                            [
                                [
                                    "a",
                                    "b",
                                ]
                            ],
                            [["c"]],
                        ],
                        [
                            [
                                [
                                    "d",
                                ]
                            ]
                        ],
                    ],
                ],
                [[[[["e"]]]]],
            ]
            if outer_collection is None
            else outer_collection,
        )
    )
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level1_collection"))
    graph.add_node(IterateInvocation(id="level1_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level2_collection"))
    graph.add_node(IterateInvocation(id="level2_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level3_collection"))
    graph.add_node(IterateInvocation(id="level3_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level4_collection"))
    graph.add_node(IterateInvocation(id="level4_iterate"))
    graph.add_node(CollectionConcatInvocation(id="level5_collection"))
    graph.add_node(IterateInvocation(id="level5_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))

    def connect(source: str, source_field: str, destination: str, destination_field: str) -> None:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    connect("outer_source", "collection", "outer_iterate", "collection")
    connect("outer_iterate", "item", "level1_collection", "first")
    connect("level1_collection", "collection", "level1_iterate", "collection")
    connect("level1_iterate", "item", "level2_collection", "first")
    connect("level2_collection", "collection", "level2_iterate", "collection")
    connect("level2_iterate", "item", "level3_collection", "first")
    connect("level3_collection", "collection", "level3_iterate", "collection")
    connect("level3_iterate", "item", "level4_collection", "first")
    connect("level4_collection", "collection", "level4_iterate", "collection")
    connect("level4_iterate", "item", "level5_collection", "first")
    connect("level5_collection", "collection", "level5_iterate", "collection")
    connect("level5_iterate", "item", "body", "value")
    return graph


def _serial_nested_iterate_chain_graph_at_depth(iterate_count: int) -> Graph:
    """Build one non-empty serial nested-iterator chain for admission-boundary tests."""
    collection: list[Any] = ["value"]
    for _ in range(iterate_count - 1):
        collection = [collection]

    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=collection))
    previous_iterate_id = "source"
    previous_field = "collection"
    for level in range(iterate_count):
        iterate_id = f"iterate_{level}"
        graph.add_node(IterateInvocation(id=iterate_id))
        graph.add_edge(create_edge(previous_iterate_id, previous_field, iterate_id, "collection"))
        if level == iterate_count - 1:
            graph.add_node(AnyTypeTestInvocation(id="body"))
            graph.add_edge(create_edge(iterate_id, "item", "body", "value"))
        else:
            preparation_id = f"preparation_{level}"
            graph.add_node(CollectionConcatInvocation(id=preparation_id))
            graph.add_edge(create_edge(iterate_id, "item", preparation_id, "first"))
            previous_iterate_id = preparation_id
            previous_field = "collection"
    return graph


def _direct_iterate_body_collect_graph(
    *, collection: list[Any] | None = None, with_after: bool = False, downstream_count: int | None = None
) -> Graph:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[] if collection is None else collection))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="source", field="collection"),
            destination=EdgeConnection(node_id="iterate", field="collection"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="iterate", field="item"),
            destination=EdgeConnection(node_id="body", field="value"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="body", field="value"),
            destination=EdgeConnection(node_id="collect", field="item"),
        )
    )
    if downstream_count is None:
        downstream_count = 1 if with_after else 0
    for downstream_index in range(downstream_count):
        downstream_id = "after" if downstream_count == 1 else f"after_{downstream_index + 1}"
        graph.add_node(AnyTypeTestInvocation(id=downstream_id))
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="collect", field="collection"),
                destination=EdgeConnection(node_id=downstream_id, field="value"),
            )
        )
    return graph


def _input_driven_iterate_body_collect_graph(values: list[Any] | None = None) -> Graph:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="producer", first=[1, 2, 3] if values is None else values))
    graph.add_node(CollectionConcatInvocation(id="source"))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="after"))

    graph.add_edge(create_edge("producer", "collection", "source", "first"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "after", "value"))
    return graph


def _direct_iterate_fan_in_graph(*, left: list[Any], right: list[Any]) -> Graph:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="left_source", first=left))
    graph.add_node(CollectionConcatInvocation(id="right_source", first=right))
    graph.add_node(IterateInvocation(id="left_iterate"))
    graph.add_node(IterateInvocation(id="right_iterate"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="left_source", field="collection"),
            destination=EdgeConnection(node_id="left_iterate", field="collection"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="right_source", field="collection"),
            destination=EdgeConnection(node_id="right_iterate", field="collection"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="left_iterate", field="item"),
            destination=EdgeConnection(node_id="collect", field="item"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="right_iterate", field="item"),
            destination=EdgeConnection(node_id="collect", field="item"),
        )
    )
    return graph


def _body_iterate_fan_in_graph(*, branches: tuple[tuple[str, str, str, list[Any]], ...]) -> Graph:
    graph = Graph()
    graph.add_node(CollectInvocation(id="collect"))
    for source_id, iterate_id, body_id, values in branches:
        graph.add_node(CollectionConcatInvocation(id=source_id, first=values))
        graph.add_node(IterateInvocation(id=iterate_id))
        graph.add_node(AnyTypeTestInvocation(id=body_id))
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source_id, field="collection"),
                destination=EdgeConnection(node_id=iterate_id, field="collection"),
            )
        )
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=iterate_id, field="item"),
                destination=EdgeConnection(node_id=body_id, field="value"),
            )
        )
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=body_id, field="value"),
                destination=EdgeConnection(node_id="collect", field="item"),
            )
        )
    return graph


def _direct_iterate_fan_in_graph_with_branches(
    branches: tuple[tuple[str, str, list[Any]], ...],
) -> Graph:
    graph = Graph()
    graph.add_node(CollectInvocation(id="collect"))
    for source_id, iterator_id, values in branches:
        graph.add_node(CollectionConcatInvocation(id=source_id, first=values))
        graph.add_node(IterateInvocation(id=iterator_id))
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source_id, field="collection"),
                destination=EdgeConnection(node_id=iterator_id, field="collection"),
            )
        )
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=iterator_id, field="item"),
                destination=EdgeConnection(node_id="collect", field="item"),
            )
        )
    return graph


def _direct_iterate_three_fan_in_graph(
    *,
    a: list[Any],
    m: list[Any],
    z: list[Any],
    unsorted: bool = False,
) -> Graph:
    branches = (
        ("a_source", "a_iterate", a),
        ("m_source", "m_iterate", m),
        ("z_source", "z_iterate", z),
    )
    if unsorted:
        branches = (branches[2], branches[0], branches[1])
    return _direct_iterate_fan_in_graph_with_branches(
        branches=branches,
    )


def _flat_for_state_graph(continue_condition: bool) -> Graph:
    graph = Graph()
    graph.add_node(ForInvocation(id="for", collection=[1, 2, 3], state=LoopState(values={"count": 0})))
    graph.add_node(StateSetInvocation(id="body", key="count"))
    graph.add_node(ForReturnInvocation(id="return", continue_condition=continue_condition))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="for", field="state"),
            destination=EdgeConnection(node_id="body", field="state"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="for", field="item"),
            destination=EdgeConnection(node_id="body", field="value"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="for", field="item"),
            destination=EdgeConnection(node_id="return", field="output"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="body", field="state"),
            destination=EdgeConnection(node_id="return", field="state"),
        )
    )
    graph.add_edge(
        Edge(
            type="loop_linkage",
            source=EdgeConnection(node_id="for", field="loop_linkage"),
            destination=EdgeConnection(node_id="return", field="loop_linkage"),
        )
    )
    return graph


def _run_graph(
    state: GraphExecutionState,
    *,
    force_compatibility_scheduler: bool = False,
    stop_after: int | None = None,
    fail_source_id: str | None = None,
    max_steps: int = 100_000,
) -> tuple[list[str], GraphExecutionState]:
    """Run a constructed graph through either scheduler path."""
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace: list[str] = []
    for _ in range(max_steps):
        node = state.next()
        if node is None:
            return trace, state
        source_id = state.prepared_source_mapping[node.id]
        trace.append(source_id)
        if source_id == fail_source_id:
            state.set_node_error(node.id, "injected failure")
            break
        state.complete(node.id, node.invoke(Mock()))
        if stop_after is not None and len(trace) == stop_after:
            break
    else:
        raise AssertionError(f"Execution exceeded {max_steps} scheduled nodes")
    return trace, state


def _run_graph_with_effects(
    state: GraphExecutionState,
    *,
    force_compatibility_scheduler: bool = False,
    stop_after_source: str | None = None,
    fail_source_id: str | None = None,
    stop_after: int | None = None,
) -> tuple[list[str], GraphExecutionState]:
    """Run a graph through the same invocation/effect/apply path as the session runner."""
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    services = Mock()
    services.invocation_cache.get.return_value = None
    trace: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        trace.append(source_id)
        execution_ref = state.get_execution_ref(node.id)
        context = build_invocation_context(
            services=services,
            data=InvocationContextData(
                queue_item=None,  # type: ignore[arg-type]
                invocation=node,
                source_invocation_id=source_id,
                execution_frame=execution_ref.frame.iteration_path,
                execution_state_id=execution_ref.state_id,
                execution_frame_id=execution_ref.frame.frame_id,
                execution_workflow_call_depth=execution_ref.frame.workflow_call_depth,
            ),
            is_canceled=lambda: False,
        )
        try:
            if source_id == fail_source_id:
                with patch.object(
                    type(node),
                    "invoke_internal_with_effects",
                    side_effect=RuntimeError("injected failure"),
                ):
                    run_result = node.invoke_internal_with_effects(context, services)
            else:
                run_result = node.invoke_internal_with_effects(context, services)
        except RuntimeError as exc:
            state.set_node_error(node.id, str(exc))
            break
        state.apply(state.get_execution_ref(node.id, effect_count=len(run_result.effects)), run_result)
        if stop_after_source == source_id:
            break
        if stop_after is not None and len(trace) == stop_after:
            break
    return trace, state


def _run_until_source(
    state: GraphExecutionState,
    source_id_to_stop: str,
    *,
    force_compatibility_scheduler: bool = False,
) -> tuple[list[str], GraphExecutionState]:
    """Run through one source node, modeling a queue cancellation boundary."""
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        trace.append(source_id)
        state.complete(node.id, node.invoke(Mock()))
        if source_id == source_id_to_stop:
            break
    return trace, state


def _run_both(**kwargs: Any) -> tuple[tuple[list[str], GraphExecutionState], tuple[list[str], GraphExecutionState]]:
    base_kwargs = {key: value for key, value in kwargs.items() if key != "force_compatibility_scheduler"}
    generic = _run(_load_fixture(), force_compatibility_scheduler=False, **base_kwargs)
    compatibility = _run(_load_fixture(), force_compatibility_scheduler=True, **base_kwargs)
    return generic, compatibility


def _state_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    """Compare durable behavior without depending on generated execution-node IDs."""
    prepared_sources = tuple(sorted(state.prepared_source_mapping.values()))
    executed_prepared_sources = tuple(
        sorted(
            state.prepared_source_mapping[execution_id]
            for execution_id in state.executed
            if execution_id in state.prepared_source_mapping
        )
    )
    completed_sources = tuple(sorted(source_id for source_id in state.graph.nodes if source_id in state.executed))
    results = tuple(
        sorted(
            (
                state.prepared_source_mapping[execution_id],
                json.dumps(output.model_dump(mode="json"), sort_keys=True),
            )
            for execution_id, output in state.results.items()
            if execution_id in state.prepared_source_mapping
        )
    )
    indegree = tuple(
        sorted(
            (state.prepared_source_mapping[execution_id], degree)
            for execution_id, degree in state.indegree.items()
            if execution_id in state.prepared_source_mapping
        )
    )
    errors = tuple(
        sorted(
            (state.prepared_source_mapping.get(execution_id, execution_id), message)
            for execution_id, message in state.errors.items()
        )
    )
    return (
        prepared_sources,
        executed_prepared_sources,
        completed_sources,
        tuple(state.executed_history),
        results,
        indegree,
        errors,
        state.is_complete(),
    )


def _assert_state_projection_matches_ignoring_execution_order(
    actual: GraphExecutionState,
    expected: GraphExecutionState,
) -> None:
    actual_projection = _state_projection(actual)
    expected_projection = _state_projection(expected)
    assert actual_projection[:3] == expected_projection[:3]
    assert Counter(actual_projection[3]) == Counter(expected_projection[3])
    assert actual_projection[4:] == expected_projection[4:]


def _activation_projection(state: GraphExecutionState) -> tuple[tuple[str, str, Any, tuple[int, ...]], ...]:
    """Normalize activation tokens to source IDs and frame paths."""
    return tuple(
        sorted(
            (
                state.prepared_source_mapping[token.owner_node_id],
                token.port,
                token.value,
                tuple(token.frame.iteration_path),
            )
            for token in state.execution_tokens.values()
            if token.token_kind == "activation"
        )
    )


def _execution_identity_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    def json_projection(value: Any) -> str:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return json.dumps(value, sort_keys=True)

    def normalize_effect_identity(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json", warnings=False)
        if isinstance(value, dict):
            return {
                key: normalize_effect_identity(item)
                for key, item in value.items()
                if key
                not in {
                    "state_id",
                    "execution_node_id",
                    "frame_id",
                    "reference_id",
                    "template_node_id",
                    "token",
                }
            }
        if isinstance(value, list):
            return [normalize_effect_identity(item) for item in value]
        return value

    references = tuple(
        sorted(
            (
                state.prepared_source_mapping.get(exec_node_id, exec_node_id),
                reference.source_node_id,
                tuple(reference.frame.iteration_path),
                reference.frame.workflow_call_depth,
                reference.effect_count,
            )
            for exec_node_id, reference in state.execution_refs.items()
            if exec_node_id in state.prepared_source_mapping
        )
    )
    tokens = tuple(
        sorted(
            (
                state.prepared_source_mapping.get(token.owner_node_id, token.owner_node_id),
                token.port,
                json_projection(token.value),
                token.token_kind,
                token.sequence,
                tuple(token.frame.iteration_path),
                token.frame.workflow_call_depth,
            )
            for token in state.execution_tokens.values()
        )
    )
    effects = tuple(
        sorted(
            (
                state.prepared_source_mapping.get(
                    next(
                        (
                            execution_id
                            for execution_id, reference in state.execution_refs.items()
                            if reference.reference_id == reference_id
                        ),
                        reference_id,
                    ),
                    reference_id,
                ),
                json.dumps(
                    [normalize_effect_identity(effect) for effect in effect_values],
                    sort_keys=True,
                ),
            )
            for reference_id, effect_values in state.execution_effects.items()
        )
    )
    return references, tokens, effects


def _continuation_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    return tuple(
        sorted(
            (
                state.prepared_source_mapping.get(continuation.owner_id, continuation.owner_id),
                continuation.kind,
                continuation.status,
                tuple(continuation.frame.iteration_path),
                continuation.frame.workflow_call_depth,
                json.dumps(continuation.payload, sort_keys=True),
                json.dumps(continuation.result, sort_keys=True),
                continuation.error,
            )
            for continuation in state._generic_runtime().continuations.values()
        )
    )


def _final_for_output(state: GraphExecutionState) -> Any:
    final_for_id = max(
        (
            exec_node_id
            for exec_node_id, source_node_id in state.prepared_source_mapping.items()
            if source_node_id == "for"
        ),
        key=lambda exec_node_id: state.execution_graph.get_node(exec_node_id).index,
    )
    return state.results[final_for_id]


def _source_output(state: GraphExecutionState, source_id: str) -> Any:
    execution_id = next(
        execution_id
        for execution_id, prepared_source_id in state.prepared_source_mapping.items()
        if prepared_source_id == source_id and execution_id in state.results
    )
    return state.results[execution_id]


def _execution_edge_projection(state: GraphExecutionState) -> tuple[tuple[str, str, str, str, str], ...]:
    return tuple(
        sorted(
            (
                state.prepared_source_mapping[edge.source.node_id],
                edge.source.field,
                state.prepared_source_mapping[edge.destination.node_id],
                edge.destination.field,
                edge.type,
            )
            for edge in state.execution_graph.edges
        )
    )


def _effect_ledger_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    """Compare persisted effects while ignoring generated state/reference IDs."""

    def normalized(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        if isinstance(value, dict):
            return tuple(
                sorted(
                    (key, normalized(item))
                    for key, item in value.items()
                    if key
                    not in {
                        "state_id",
                        "execution_node_id",
                        "frame_id",
                        "reference_id",
                        "template_node_id",
                        "token",
                    }
                    and not (key == "execution_ref" and item is None)
                )
            )
        if isinstance(value, list):
            return tuple(normalized(item) for item in value)
        return value

    return tuple(
        sorted(
            (
                (
                    next(
                        (
                            state.prepared_source_mapping.get(exec_node_id, exec_node_id)
                            for exec_node_id, reference in state.execution_refs.items()
                            if reference.reference_id == reference_id
                        ),
                        reference_id,
                    ),
                    normalized(effects),
                )
                for reference_id, effects in state.execution_effects.items()
            ),
            key=repr,
        )
    )


def _execution_token_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    """Project durable activation tokens without generated execution identities."""
    return tuple(
        sorted(
            (
                (
                    state.prepared_source_mapping.get(token.owner_node_id, token.owner_node_id),
                    token.port,
                    _stable_json(token.value),
                    token.token_kind,
                    token.sequence,
                    tuple(token.frame.iteration_path),
                    token.frame.workflow_call_depth,
                )
                for token in state.execution_tokens.values()
                if token.token_kind == "activation"
            ),
            key=repr,
        )
    )


def _stable_json(value: Any) -> str:
    def jsonable(item: Any) -> Any:
        if hasattr(item, "model_dump"):
            return jsonable(item.model_dump(mode="json", warnings=False))
        if isinstance(item, dict):
            return {str(key): jsonable(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [jsonable(value) for value in item]
        if isinstance(item, set):
            return sorted((jsonable(value) for value in item), key=repr)
        return item

    return json.dumps(jsonable(value), sort_keys=True, default=str)


def _body_fan_in_graph_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    nodes = tuple(sorted((node_id, _stable_json(node)) for node_id, node in state.execution_graph.nodes.items()))
    edges = tuple(
        sorted(
            (
                edge.source.node_id,
                edge.source.field,
                edge.destination.node_id,
                edge.destination.field,
                edge.type,
            )
            for edge in state.execution_graph.edges
        )
    )
    return nodes, edges


def _body_fan_in_durable_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    """Exact pre/post transaction projection; generated IDs intentionally remain exact."""
    return (
        tuple(sorted(state.prepared_source_mapping.items())),
        tuple(
            sorted(
                (source_id, tuple(sorted(exec_ids))) for source_id, exec_ids in state.source_prepared_mapping.items()
            )
        ),
        tuple(sorted(state.prepared_iteration_paths.items())),
        tuple(sorted(state.finalized_loop_contexts)),
        _body_fan_in_graph_projection(state),
        tuple(sorted(state.indegree.items())),
        tuple(sorted(state.executed)),
        tuple(state.executed_history),
        tuple(sorted((exec_node_id, _stable_json(output)) for exec_node_id, output in state.results.items())),
        tuple(sorted(state.errors.items())),
        tuple(
            sorted((exec_node_id, _stable_json(reference)) for exec_node_id, reference in state.execution_refs.items())
        ),
        tuple(sorted((token_id, _stable_json(token)) for token_id, token in state.execution_tokens.items())),
        tuple(
            sorted((reference_id, _stable_json(effects)) for reference_id, effects in state.execution_effects.items())
        ),
    )


def _body_fan_in_runtime_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    metadata = tuple(
        sorted(
            (
                exec_node_id,
                metadata.source_node_id,
                metadata.iteration_path,
                metadata.state,
            )
            for exec_node_id, metadata in state._prepared_exec_metadata.items()
        )
    )
    ready_queues = tuple(sorted((class_name, tuple(queue)) for class_name, queue in state._ready_queues.items()))
    return (
        _direct_iterate_fan_in_stream_projection(state),
        metadata,
        ready_queues,
        tuple(sorted(state._ready_node_ids)),
        state._active_class,
        tuple(state.ready_order),
    )


def _direct_iterate_fan_in_stream_projection(state: GraphExecutionState) -> tuple[Any, ...]:
    """Project fan-in streams without comparing state-generated UUID prefixes."""

    def value_projection(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return value

    streams = []
    for stream in state._generic_runtime().streams.values():
        assert stream.frame.state_id == state.id
        streams.append(
            (
                stream.stream_id.removeprefix(f"{state.id}:"),
                stream.owner_id,
                stream.frame.frame_id.removeprefix(f"{state.id}:"),
                tuple(stream.frame.iteration_path),
                stream.frame.workflow_call_depth,
                tuple(
                    (event.kind, event.sequence, value_projection(getattr(event, "value", None)))
                    for event in stream.events
                ),
                tuple(value_projection(value) for value in stream.values),
                stream.next_sequence,
                stream.closed,
                stream.end_sequence,
            )
        )
    return tuple(sorted(streams))


def _assert_retained_iterate_streams_match_expected(
    resumed_state: GraphExecutionState, expected_state: GraphExecutionState
) -> None:
    """Rehydration may omit finalized streams that have no consumer after loading."""
    expected_streams = {stream[0]: stream for stream in _direct_iterate_fan_in_stream_projection(expected_state)}
    retained_streams = _direct_iterate_fan_in_stream_projection(resumed_state)
    assert {stream[0] for stream in retained_streams} <= expected_streams.keys()
    assert all(stream == expected_streams[stream[0]] for stream in retained_streams)


def _direct_iterate_fan_in_execution_ref_projection(
    state: GraphExecutionState, *, execution_ids: set[str] | None = None
) -> tuple[Any, ...]:
    """Project fan-in execution references without comparing generated IDs."""

    refs = [
        (
            state.prepared_source_mapping.get(exec_node_id, exec_node_id),
            tuple(reference.frame.iteration_path),
            reference.frame.workflow_call_depth,
        )
        for exec_node_id, reference in state.execution_refs.items()
        if exec_node_id in state.prepared_source_mapping and (execution_ids is None or exec_node_id in execution_ids)
    ]
    return tuple(sorted(refs, key=lambda ref: (ref[0], ref[1], ref[2])))


def _source_edge_projection(graph: Graph) -> tuple[tuple[str, str, str, str, str], ...]:
    return tuple(
        sorted(
            (
                edge.source.node_id,
                edge.source.field,
                edge.destination.node_id,
                edge.destination.field,
                edge.type,
            )
            for edge in graph.edges
        )
    )


def _expected_edge_projection(
    graph: Graph,
    *,
    force_compatibility_scheduler: bool,
    outer_condition: bool,
    inner_condition: bool,
) -> tuple[tuple[str, str, str, str, str], ...]:
    """Project the live execution graph for either scheduler adapter."""
    del force_compatibility_scheduler
    live_edges = {("outer_condition", "value", "outer_if", "condition", "default")}
    live_edges.add(("inner_condition", "value", "inner_if", "condition", "default"))
    live_edges.add(
        (
            "inner_true" if inner_condition else "inner_false",
            "value",
            "inner_if",
            "true_input" if inner_condition else "false_input",
            "default",
        )
    )
    if outer_condition:
        live_edges.add(("inner_if", "value", "outer_if", "true_input", "default"))
    else:
        live_edges.add(("outer_false", "value", "outer_if", "false_input", "default"))
    live_edges.add(("outer_if", "value", "sink", "a", "default"))
    return tuple(sorted(live_edges))


def _normalized_indegree(state: GraphExecutionState) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple(
        sorted(
            (
                source_id,
                tuple(
                    sorted(
                        degree
                        for execution_id, degree in state.indegree.items()
                        if state.prepared_source_mapping.get(execution_id) == source_id
                    )
                ),
            )
            for source_id in state.graph.nodes
        )
    )


def _expected_remaining_input_indegree(
    state: GraphExecutionState,
    *,
    force_compatibility_scheduler: bool,
    outer_condition: bool,
    inner_condition: bool,
) -> dict[str, int]:
    """Calculate remaining indegrees from an independent source-graph oracle."""
    expected_edges = _expected_edge_projection(
        state.graph,
        force_compatibility_scheduler=force_compatibility_scheduler,
        outer_condition=outer_condition,
        inner_condition=inner_condition,
    )
    prepared_by_source = {
        source_id: sorted(
            prepared_ids,
            key=lambda exec_id: (state._get_iteration_path(exec_id), exec_id),
        )
        for source_id, prepared_ids in state.source_prepared_mapping.items()
    }
    return {
        execution_id: sum(
            source_exec_id not in state.executed
            for source_id, _source_field, destination_id, _destination_field, _edge_type in expected_edges
            if destination_id == state.prepared_source_mapping[execution_id]
            for source_exec_id in prepared_by_source.get(source_id, ())
            if state._get_iteration_path(source_exec_id) == state._get_iteration_path(execution_id)
            and not (
                isinstance(state.execution_graph.get_node(execution_id), IfInvocation)
                and isinstance(state.execution_graph.get_node(source_exec_id), IfInvocation)
                and source_exec_id not in state.executed
            )
        )
        for execution_id in state.prepared_source_mapping
    }


def _assert_execution_identity_consistent(state: GraphExecutionState) -> None:
    def value_from_object(value: Any, *names: str) -> Any:
        if isinstance(value, dict):
            for name in names:
                if name in value:
                    return value[name]
            return None
        for name in names:
            candidate = getattr(value, name, None)
            if candidate is not None:
                return candidate
        return None

    for exec_node_id, reference in state.execution_refs.items():
        if exec_node_id not in state.prepared_source_mapping:
            continue
        expected = state._expected_execution_ref(exec_node_id, effect_count=reference.effect_count)
        assert reference.reference_id == expected.reference_id
        assert reference.state_id == expected.state_id
        assert reference.exec_node_id == expected.exec_node_id
        assert reference.source_node_id == expected.source_node_id
        assert reference.frame == expected.frame
    for token_key, token in state.execution_tokens.items():
        expected = state.execution_refs.get(token.owner_node_id) or state._expected_execution_ref(token.owner_node_id)
        assert token_key == token.token_id
        assert token.reference_id == expected.reference_id
        assert token.owner_node_id == expected.exec_node_id
        assert token.frame.state_id == expected.frame.state_id
        assert token.frame.frame_id == expected.frame.frame_id
        assert token.frame.iteration_path == expected.frame.iteration_path
        assert token.frame.workflow_call_depth == expected.frame.workflow_call_depth
        if token.token_kind == "activation":
            owner = state.execution_graph.nodes[token.owner_node_id]
            activation_fields = getattr(type(owner), "execution_activation_fields", frozenset())
            assert token.port in activation_fields
            assert token.token_id == f"{expected.reference_id}:activation:{token.port}"
            assert token.value == token.port
    references_by_id = {reference.reference_id: reference for reference in state.execution_refs.values()}
    for reference_id, effects in state.execution_effects.items():
        reference = references_by_id[reference_id]
        for effect in effects:
            effect_reference = value_from_object(
                effect,
                "execution_ref",
                "execution_reference",
                "owner_ref",
                "owner",
            )
            assert effect_reference is not None
            assert value_from_object(effect_reference, "state_id", "session_id") == reference.state_id
            assert value_from_object(effect_reference, "execution_node_id", "node_id") == reference.exec_node_id
            assert value_from_object(effect_reference, "frame_id") == reference.frame.frame_id
            assert tuple(value_from_object(effect_reference, "frame_path", "iteration_path") or ()) == tuple(
                reference.frame.iteration_path
            )
            assert value_from_object(effect_reference, "workflow_call_depth", "call_depth", "depth") == (
                reference.frame.workflow_call_depth
            )


def _assert_generic_and_compatibility_schedulers(
    generic_state: GraphExecutionState, compatibility_state: GraphExecutionState
) -> None:
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)


def test_static_dag_fresh_execution_has_matching_source_trace() -> None:
    generic, compatibility = _run_both()

    assert generic[0] == compatibility[0] == ["left", "right", "join"]
    assert generic[1].is_complete()
    assert compatibility[1].is_complete()
    assert _state_projection(generic[1]) == _state_projection(compatibility[1])


@pytest.mark.parametrize(
    ("outer_condition", "inner_condition", "expected_sources", "expected_value"),
    [
        (
            True,
            True,
            {
                "outer_condition",
                "inner_condition",
                "inner_true",
                "inner_false",
                "inner_if",
                "outer_false",
                "outer_if",
                "sink",
            },
            5,
        ),
        (
            True,
            False,
            {
                "outer_condition",
                "inner_condition",
                "inner_true",
                "inner_false",
                "inner_if",
                "outer_false",
                "outer_if",
                "sink",
            },
            7,
        ),
        (
            False,
            True,
            {
                "outer_condition",
                "inner_condition",
                "inner_true",
                "inner_false",
                "inner_if",
                "outer_false",
                "outer_if",
                "sink",
            },
            11,
        ),
        (
            False,
            False,
            {
                "outer_condition",
                "inner_condition",
                "inner_true",
                "inner_false",
                "inner_if",
                "outer_false",
                "outer_if",
                "sink",
            },
            11,
        ),
    ],
)
def test_nested_if_fresh_execution_matches_compatibility_scheduler(
    outer_condition: bool,
    inner_condition: bool,
    expected_sources: set[str],
    expected_value: int,
) -> None:
    def run(force_compatibility_scheduler: bool) -> tuple[list[str], GraphExecutionState]:
        graph = _nested_if_graph()
        graph.get_node("outer_condition").value = outer_condition
        graph.get_node("inner_condition").value = inner_condition
        return _run_graph(
            GraphExecutionState(graph=graph),
            force_compatibility_scheduler=force_compatibility_scheduler,
        )

    generic_trace, generic_state = run(False)
    compatibility_trace, compatibility_state = run(True)

    assert generic_trace == compatibility_trace
    assert {
        source_id
        for exec_node_id, source_id in generic_state.prepared_source_mapping.items()
        if exec_node_id in generic_state.results
    } == expected_sources
    assert {
        source_id
        for exec_node_id, source_id in compatibility_state.prepared_source_mapping.items()
        if exec_node_id in compatibility_state.results
    } == expected_sources
    assert generic_state.results[next(iter(generic_state.source_prepared_mapping["sink"]))].value == expected_value
    assert (
        compatibility_state.results[next(iter(compatibility_state.source_prepared_mapping["sink"]))].value
        == expected_value
    )
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)
    expected_activations = [
        ("outer_if", "true_input" if outer_condition else "false_input"),
    ]
    expected_activations.append(("inner_if", "true_input" if inner_condition else "false_input"))
    expected_activation_projection = tuple(
        sorted((*activation, activation[1], ()) for activation in expected_activations)
    )
    assert (
        _activation_projection(generic_state)
        == _activation_projection(compatibility_state)
        == expected_activation_projection
    )
    assert _execution_edge_projection(generic_state) == _expected_edge_projection(
        generic_state.graph,
        force_compatibility_scheduler=False,
        outer_condition=outer_condition,
        inner_condition=inner_condition,
    )
    assert _execution_edge_projection(compatibility_state) == _expected_edge_projection(
        compatibility_state.graph,
        force_compatibility_scheduler=True,
        outer_condition=outer_condition,
        inner_condition=inner_condition,
    )
    assert dict(generic_state.indegree) == _expected_remaining_input_indegree(
        generic_state,
        force_compatibility_scheduler=False,
        outer_condition=outer_condition,
        inner_condition=inner_condition,
    )
    assert dict(compatibility_state.indegree) == _expected_remaining_input_indegree(
        compatibility_state,
        force_compatibility_scheduler=True,
        outer_condition=outer_condition,
        inner_condition=inner_condition,
    )
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()


def test_flat_for_fresh_execution_matches_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph()))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph()),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == ["for", "body", "return", "for", "body", "return"]
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)
    final_for_id = max(
        (
            exec_node_id
            for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
            if source_node_id == "for"
        ),
        key=lambda exec_node_id: generic_state.execution_graph.get_node(exec_node_id).index,
    )
    assert generic_state.results[final_for_id].output_collection == [11, 12]
    assert generic_state._generic_runtime().continuations
    assert all(
        continuation.status == "completed" for continuation in generic_state._generic_runtime().continuations.values()
    )
    assert len(generic_state._generic_runtime().continuations) == 2
    assert {continuation.owner_id for continuation in generic_state._generic_runtime().continuations.values()} == {
        exec_node_id
        for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
        if source_node_id == "for"
    }
    expected_continuations = [
        (
            (0,),
            "completed",
            {"index": 0, "total": 2, "state": {"values": {}}},
            {"output": 11, "state": None, "continue_condition": True},
        ),
        (
            (1,),
            "completed",
            {"index": 1, "total": 2, "state": {"values": {}}},
            {"output": 12, "state": None, "continue_condition": True},
        ),
    ]
    expected_effects = [
        ("start", {"index": 0, "total": 2, "state": {"values": {}}}),
        ("complete", {"output": 11, "state": None, "continue_condition": True}),
        ("start", {"index": 1, "total": 2, "state": {"values": {}}}),
        ("complete", {"output": 12, "state": None, "continue_condition": True}),
    ]
    for state in (generic_state, compatibility_state):
        assert [
            (tuple(continuation.frame.iteration_path), continuation.status, continuation.payload, continuation.result)
            for continuation in sorted(
                state._generic_runtime().continuations.values(),
                key=lambda continuation: continuation.frame.iteration_path,
            )
        ] == expected_continuations
        actual_effects = [
            (effect.operation, effect.payload)
            for effects in state.execution_effects.values()
            for effect in effects
            if effect.kind == "continuation"
        ]
        assert sorted(actual_effects, key=lambda item: (item[0], json.dumps(item[1], sort_keys=True))) == sorted(
            expected_effects, key=lambda item: (item[0], json.dumps(item[1], sort_keys=True))
        )
        assert _final_for_output(state).output_collection == [11, 12]
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)


def test_flat_for_generic_path_does_not_use_compatibility_continuation_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_compatibility_bridge(*_: object, **__: object) -> None:
        raise AssertionError("generic For execution used the compatibility continuation bridge")

    monkeypatch.setattr(GraphExecutionState, "_try_schedule_next_for_iteration", fail_compatibility_bridge)

    trace, state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph()))

    assert trace == ["for", "body", "return", "for", "body", "return"]
    assert state.is_complete()
    assert _final_for_output(state).output_collection == [11, 12]


def test_flat_for_generic_path_does_not_use_compatibility_materializer_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_compatibility_helper(*_: object, **__: object) -> None:
        raise AssertionError("generic For execution used a compatibility materializer helper")

    def fail_compatibility_materializer(*_: object, **__: object) -> None:
        raise AssertionError("generic For instantiated compatibility materializer")

    materializer_type = graph_module._ExecutionMaterializer
    monkeypatch.setattr(graph_module, "_ExecutionMaterializer", fail_compatibility_materializer)
    for method_name in ("create_for_iteration", "create_for_body_iteration", "create_nested_for_return"):
        monkeypatch.setattr(materializer_type, method_name, fail_compatibility_helper)

    trace, state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph()))

    assert trace == ["for", "body", "return", "for", "body", "return"]
    assert state.is_complete()
    assert _final_for_output(state).output_collection == [11, 12]


@pytest.mark.parametrize(
    "graph_factory",
    [
        pytest.param(_flat_for_graph, id="flat"),
        pytest.param(_nested_for_graph, id="nested"),
        pytest.param(_input_driven_nested_for_graph, id="input-driven-nested"),
        pytest.param(_two_sibling_nested_for_fan_in_graph, id="two-sibling"),
        pytest.param(_three_level_nested_for_graph, id="three-level"),
        pytest.param(_input_driven_three_level_nested_for_graph, id="input-driven-three-level"),
        pytest.param(_four_level_nested_for_graph, id="four-level"),
        pytest.param(_nested_for_iterate_collect_graph, id="nested-iterate-collect"),
        pytest.param(_input_driven_nested_for_iterate_collect_graph, id="input-driven-nested-iterate-collect"),
        pytest.param(_serial_two_level_nested_for_iterate_collect_graph, id="serial-nested-iterate"),
    ],
)
def test_admitted_generic_for_shapes_do_not_construct_compatibility_materializer(
    monkeypatch: pytest.MonkeyPatch,
    graph_factory: Callable[[], Graph],
) -> None:
    def fail_compatibility_materializer(*_: object, **__: object) -> None:
        raise AssertionError("generic For instantiated compatibility materializer")

    monkeypatch.setattr(graph_module, "_ExecutionMaterializer", fail_compatibility_materializer)

    trace, state = _run_graph_with_effects(GraphExecutionState(graph=graph_factory()))

    assert trace
    assert state.is_complete()


@pytest.mark.parametrize(
    "graph_factory",
    [
        pytest.param(_nested_for_graph, id="nested"),
        pytest.param(_input_driven_nested_for_graph, id="input-driven-nested"),
        pytest.param(_two_sibling_nested_for_fan_in_graph, id="two-sibling"),
        pytest.param(_input_driven_three_level_nested_for_graph, id="input-driven-three-level"),
        pytest.param(_nested_for_iterate_collect_graph, id="nested-iterate-collect"),
    ],
)
def test_admitted_nested_for_checkpoint_does_not_construct_compatibility_materializer(
    monkeypatch: pytest.MonkeyPatch,
    graph_factory: Callable[[], Graph],
) -> None:
    partial_trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph_factory()),
        stop_after=4,
    )

    def fail_compatibility_materializer(*_: object, **__: object) -> None:
        raise AssertionError("generic nested For rehydration instantiated compatibility materializer")

    monkeypatch.setattr(graph_module, "_ExecutionMaterializer", fail_compatibility_materializer)
    resumed_trace, resumed_state = _run_graph_with_effects(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace
    assert resumed_trace
    assert resumed_state.is_complete()


def test_legacy_nested_for_snapshot_uses_compatibility_materializer() -> None:
    _partial_trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=_nested_for_graph()),
        stop_after=2,
    )
    snapshot = dump_execution_state(partial_state)
    snapshot.pop("execution_state_version")
    snapshot.pop("execution_effects")
    materializer_type = graph_module._ExecutionMaterializer

    with patch.object(graph_module, "_ExecutionMaterializer", wraps=materializer_type) as materializer:
        restored = load_execution_state(snapshot)
        assert restored._legacy_snapshot_loaded
        _resumed_trace, restored = _run_graph(restored)

    assert materializer.call_count == 1
    assert restored.is_complete()


def test_generic_nested_for_path_does_not_use_compatibility_deferred_body_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_compatibility_helper(*_: object, **__: object) -> None:
        raise AssertionError("generic nested For execution used the compatibility deferred-body helper")

    monkeypatch.setattr(_ExecutionScheduler, "_try_materialize_deferred_nested_for_body", fail_compatibility_helper)

    trace, state = _run_graph_with_effects(GraphExecutionState(graph=_nested_for_graph()))

    assert trace
    assert state.is_complete()


def test_compatibility_for_path_does_not_construct_generic_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_generic_planner(*_: object, **__: object) -> None:
        raise AssertionError("compatibility For instantiated generic planner")

    monkeypatch.setattr(GraphExecutionState, "_for_planner", fail_generic_planner)

    trace, state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph()),
        force_compatibility_scheduler=True,
    )

    assert trace == ["for", "body", "return", "for", "body", "return"]
    assert state.is_complete()


def test_nested_for_generic_and_compatibility_paths_have_matching_completion() -> None:
    def run(force_compatibility: bool) -> tuple[list[str], GraphExecutionState]:
        state = GraphExecutionState(graph=_nested_for_graph())
        if force_compatibility:
            state._execution_scheduler = _ExecutionScheduler(state)
        return _run(state)

    compatibility_trace, compatibility_state = run(force_compatibility=True)
    generic_trace, generic_state = run(force_compatibility=False)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    after_exec_id = next(
        exec_node_id
        for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
        if source_node_id == "after"
    )
    assert generic_state.results[after_exec_id].value == [["a", "b"], ["c"]]
    compatibility_after_exec_id = next(
        exec_node_id
        for exec_node_id, source_node_id in compatibility_state.prepared_source_mapping.items()
        if source_node_id == "after"
    )
    assert compatibility_state.results[compatibility_after_exec_id].value == [["a", "b"], ["c"]]


def test_input_driven_nested_for_uses_generic_scheduler() -> None:
    state = GraphExecutionState(graph=_input_driven_nested_for_graph())

    assert state._can_use_generic_scheduler()

    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_input_driven_nested_for_graph()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(state)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _source_output(generic_state, "after").value == [["a", "b"], ["c"]]
    assert generic_trace.count("outer_source") == compatibility_trace.count("outer_source") == 1


def test_input_driven_nested_for_empty_outer_result_remains_compatibility_owned() -> None:
    graph = _input_driven_nested_for_graph(outer_collection=[])
    state = GraphExecutionState(graph=graph)

    assert not state._can_use_generic_scheduler()
    assert isinstance(state._scheduler(), _ExecutionScheduler)


def test_input_driven_nested_for_empty_range_remains_compatibility_owned_and_completes() -> None:
    graph = _input_driven_nested_for_graph()
    graph.delete_node("outer_source")
    graph.add_node(RangeInvocation(id="outer_source", start=0, stop=1, step=-1))
    graph.add_edge(create_edge("outer_source", "collection", "outer_for", "collection"))
    state = GraphExecutionState(graph=graph)

    assert not state._can_use_generic_scheduler()

    trace, state = _run_graph(state, stop_after=1)

    assert trace == ["outer_source"]
    assert _source_output(state, "outer_source").collection == []
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)


def test_input_driven_nested_for_generic_handles_empty_inner_collection() -> None:
    def graph_factory() -> Graph:
        return _input_driven_nested_for_graph(outer_collection=[[], ["c"]])

    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=graph_factory()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(GraphExecutionState(graph=graph_factory()))

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _source_output(generic_state, "after").value == [[], ["c"]]
    assert _source_output(compatibility_state, "after").value == [[], ["c"]]


@pytest.mark.parametrize("stop_after", [1, 4], ids=["after-producer", "mid-inner"])
def test_input_driven_nested_for_reload_does_not_replay_completed_work(stop_after: int) -> None:
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=_input_driven_nested_for_graph()))
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_input_driven_nested_for_graph()),
        stop_after=stop_after,
    )

    resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert "outer_source" not in resumed_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)

    compatibility_partial_trace, compatibility_partial_state = _run_graph(
        GraphExecutionState(graph=_input_driven_nested_for_graph()),
        force_compatibility_scheduler=True,
        stop_after=stop_after,
    )
    compatibility_resumed_trace, compatibility_resumed_state = _run_graph(
        load_execution_state(dump_execution_state(compatibility_partial_state)),
        force_compatibility_scheduler=True,
    )

    assert compatibility_partial_trace + compatibility_resumed_trace == expected_trace
    assert "outer_source" not in compatibility_resumed_trace
    assert compatibility_resumed_state.is_complete()
    assert _state_projection(compatibility_resumed_state) == _state_projection(expected_state)
    assert resumed_trace == compatibility_resumed_trace


def test_input_driven_nested_for_failure_matches_compatibility() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_input_driven_nested_for_graph()),
        fail_source_id="inner_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_input_driven_nested_for_graph()),
        force_compatibility_scheduler=True,
        fail_source_id="inner_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "inner_return" not in generic_trace
    assert "outer_return" not in generic_trace
    assert "after" not in generic_trace
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_two_sibling_nested_for_fan_in_uses_generic_scheduler() -> None:
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_two_sibling_nested_for_fan_in_graph()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(GraphExecutionState(graph=_two_sibling_nested_for_fan_in_graph()))

    assert generic_trace == compatibility_trace
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _source_output(generic_state, "after").value == [
        ["left:a", "left:b", "right:a", "right:b"],
        ["left:c", "right:c"],
    ]


def test_two_sibling_nested_for_final_state_consumer_uses_compatibility_scheduler() -> None:
    state = GraphExecutionState(graph=_two_sibling_nested_for_fan_in_graph(outer_output_field="final_state"))
    trace, state = _run_graph(state)

    assert trace
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete()
    assert _source_output(state, "after").value.values == {}


def test_two_sibling_nested_for_fan_in_failure_matches_compatibility() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_two_sibling_nested_for_fan_in_graph()),
        fail_source_id="left_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_two_sibling_nested_for_fan_in_graph()),
        force_compatibility_scheduler=True,
        fail_source_id="left_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "join" not in generic_trace
    assert "outer_return" not in generic_trace
    assert "after" not in generic_trace
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


@pytest.mark.parametrize(
    ("outer_collection", "expected"),
    [
        ([[], ["c"]], [[], ["c"]]),
        ([[], [1]], [[], [1]]),
        ([[], []], [[], []]),
    ],
    ids=["empty-then-value", "empty-then-single-value", "all-empty"],
)
def test_nested_for_generic_and_compatibility_paths_handle_empty_inner_collection(
    outer_collection: list[list[Any]], expected: list[list[Any]]
) -> None:
    def run(force_compatibility: bool) -> tuple[list[str], GraphExecutionState]:
        state = GraphExecutionState(graph=_nested_for_graph(outer_collection=outer_collection))
        if force_compatibility:
            state._execution_scheduler = _ExecutionScheduler(state)
        return _run(state)

    compatibility_trace, compatibility_state = run(force_compatibility=True)
    generic_trace, generic_state = run(force_compatibility=False)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    # Empty inner iterations use different synthetic execution-node projections, but must preserve trace and outputs.
    after_exec_id = next(
        exec_node_id
        for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
        if source_node_id == "after"
    )
    assert generic_state.results[after_exec_id].value == expected
    compatibility_after_exec_id = next(
        exec_node_id
        for exec_node_id, source_node_id in compatibility_state.prepared_source_mapping.items()
        if source_node_id == "after"
    )
    assert compatibility_state.results[compatibility_after_exec_id].value == expected


def test_nested_for_generic_path_rehydrates_after_inner_completion() -> None:
    expected_state = GraphExecutionState(graph=_nested_for_graph())
    expected_state._execution_scheduler = _ExecutionScheduler(expected_state)
    expected_trace, expected_state = _run(expected_state)
    assert expected_trace == [
        "outer_for",
        "inner_for",
        "inner_body",
        "inner_return",
        "inner_for",
        "inner_body",
        "inner_return",
        "outer_return",
        "outer_for",
        "inner_for",
        "inner_body",
        "inner_return",
        "outer_return",
        "after",
    ]

    state = GraphExecutionState(graph=_nested_for_graph())
    state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    partial_trace, partial_state = _run(state, stop_after=4)
    assert partial_trace == ["outer_for", "inner_for", "inner_body", "inner_return"]

    restored = load_execution_state(dump_execution_state(partial_state))
    restored._execution_scheduler = _GenericGraphSchedulerAdapter(restored)
    resumed_trace, resumed_state = _run(restored)

    assert resumed_trace == [
        "inner_for",
        "inner_body",
        "inner_return",
        "outer_return",
        "outer_for",
        "inner_for",
        "inner_body",
        "inner_return",
        "outer_return",
        "after",
    ]
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)

    compatibility_partial = GraphExecutionState(graph=_nested_for_graph())
    compatibility_partial._execution_scheduler = _ExecutionScheduler(compatibility_partial)
    _, compatibility_partial = _run(compatibility_partial, stop_after=4)
    compatibility_restored = load_execution_state(dump_execution_state(compatibility_partial))
    compatibility_restored._execution_scheduler = _ExecutionScheduler(compatibility_restored)
    compatibility_resumed_trace, compatibility_resumed = _run(compatibility_restored)
    assert compatibility_resumed_trace == resumed_trace
    assert _state_projection(compatibility_resumed) == _state_projection(expected_state)


def test_three_level_nested_for_generic_and_compatibility_paths_match() -> None:
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_three_level_nested_for_graph()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(GraphExecutionState(graph=_three_level_nested_for_graph()))

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _source_output(generic_state, "after").value == [[["a", "b"], ["c"]], [["d"]]]


def test_three_level_nested_for_generic_and_compatibility_paths_match_empty_inner_collection() -> None:
    graph = _three_level_nested_for_graph(outer_collection=[[[], ["c"]], [["d"]]])
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_three_level_nested_for_graph(outer_collection=[[[], ["c"]], [["d"]]]))
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _source_output(generic_state, "after").value == [[[], ["c"]], [["d"]]]
    assert _source_output(compatibility_state, "after").value == [[[], ["c"]], [["d"]]]


def test_three_level_nested_for_generic_rehydrates_after_inner_completion() -> None:
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=_three_level_nested_for_graph()))
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_three_level_nested_for_graph()),
        stop_after=5,
    )

    restored = load_execution_state(dump_execution_state(partial_state))
    resumed_trace, resumed_state = _run_graph(restored)

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_three_level_nested_for_generic_failure_matches_compatibility() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_three_level_nested_for_graph()),
        fail_source_id="inner_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_three_level_nested_for_graph()),
        force_compatibility_scheduler=True,
        fail_source_id="inner_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "inner_return" not in generic_trace
    assert "middle_return" not in generic_trace
    assert "outer_return" not in generic_trace
    assert "after" not in generic_trace
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_input_driven_three_level_nested_for_uses_generic_scheduler() -> None:
    state = GraphExecutionState(graph=_input_driven_three_level_nested_for_graph())

    assert state._can_use_generic_scheduler()

    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_input_driven_three_level_nested_for_graph()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(state)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _source_output(generic_state, "after").value == [[["a", "b"], ["c"]], [["d"]]]
    assert generic_trace.count("outer_source") == compatibility_trace.count("outer_source") == 1


def test_input_driven_three_level_nested_for_matches_empty_nested_collections() -> None:
    def graph_factory() -> Graph:
        return _input_driven_three_level_nested_for_graph_with_collection([[[], ["c"]], [[]]])

    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=graph_factory()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(GraphExecutionState(graph=graph_factory()))

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _source_output(generic_state, "after").value == [[[], ["c"]], [[]]]
    assert _source_output(compatibility_state, "after").value == [[[], ["c"]], [[]]]


@pytest.mark.parametrize("stop_after", [1, 7], ids=["after-producer", "mid-inner"])
def test_input_driven_three_level_nested_for_reload_does_not_replay_completed_work(stop_after: int) -> None:
    def graph_factory() -> Graph:
        return _input_driven_three_level_nested_for_graph()

    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=graph_factory()))
    partial_trace, partial_state = _run_graph(GraphExecutionState(graph=graph_factory()), stop_after=stop_after)

    resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert "outer_source" not in resumed_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_input_driven_three_level_nested_for_failure_matches_compatibility() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_input_driven_three_level_nested_for_graph()),
        fail_source_id="inner_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_input_driven_three_level_nested_for_graph()),
        force_compatibility_scheduler=True,
        fail_source_id="inner_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "inner_return" not in generic_trace
    assert "middle_return" not in generic_trace
    assert "outer_return" not in generic_trace
    assert "after" not in generic_trace
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


@pytest.mark.parametrize(
    "graph_factory",
    [
        pytest.param(_sibling_nested_for_graph, id="sibling"),
        pytest.param(_malformed_three_level_nested_for_graph, id="malformed-link"),
        pytest.param(
            lambda: _input_driven_three_level_nested_for_graph_with_collection([]),
            id="empty-outer-producer",
        ),
        pytest.param(_input_driven_three_level_nested_for_graph_with_extra_node, id="extra-node"),
    ],
)
def test_three_level_nested_for_gate_falls_back_for_unsupported_shapes(graph_factory: Any) -> None:
    state = GraphExecutionState(graph=graph_factory())

    assert not state._can_use_generic_scheduler()


@pytest.mark.parametrize(
    "graph_factory",
    [
        pytest.param(_four_level_nested_for_without_consumer, id="missing-consumer"),
        pytest.param(_four_level_nested_for_with_extra_node, id="extra-disconnected-node"),
        pytest.param(_input_driven_four_level_nested_for_graph, id="input-driven"),
        pytest.param(_malformed_four_level_nested_for_graph, id="malformed-link"),
        pytest.param(_sibling_nested_for_graph, id="sibling"),
        pytest.param(_five_level_nested_for_graph, id="depth-five"),
    ],
)
def test_four_level_nested_for_gate_falls_back_for_non_exact_shapes(graph_factory: Any) -> None:
    state = GraphExecutionState(graph=graph_factory())

    assert not state._can_use_generic_scheduler()


def test_four_level_nested_for_generic_and_compatibility_paths_match() -> None:
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_four_level_nested_for_graph()),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(GraphExecutionState(graph=_four_level_nested_for_graph()))

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _source_output(generic_state, "after").value == [
        [[["a", "b"], ["c"]], [["d"]]],
        [[["e"]]],
    ]


def test_four_level_nested_for_generic_handles_deepest_empty_collection() -> None:
    """Compare user-visible behavior; generic synthetic empty frames have a different durable projection."""
    graph = _four_level_nested_for_graph(outer_collection=[[[[]]]])
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_four_level_nested_for_graph(outer_collection=[[[[]]]]))
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _source_output(generic_state, "after").value == [[[[]]]]
    assert _source_output(compatibility_state, "after").value == [[[[]]]]


def test_four_level_nested_for_generic_rehydrates_without_replaying_completed_body() -> None:
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=_four_level_nested_for_graph()))
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_four_level_nested_for_graph()),
        stop_after=6,
    )

    resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_trace[0] != "outer_for"
    assert resumed_state.is_complete()
    assert isinstance(resumed_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert _state_projection(resumed_state) == _state_projection(expected_state)

    compatibility_partial_trace, compatibility_partial_state = _run_graph(
        GraphExecutionState(graph=_four_level_nested_for_graph()),
        force_compatibility_scheduler=True,
        stop_after=6,
    )
    compatibility_resumed_trace, compatibility_resumed_state = _run_graph(
        load_execution_state(dump_execution_state(compatibility_partial_state)),
        force_compatibility_scheduler=True,
    )

    assert compatibility_partial_trace + compatibility_resumed_trace == expected_trace
    assert _state_projection(compatibility_resumed_state) == _state_projection(expected_state)


def test_four_level_nested_for_generic_failure_matches_compatibility() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_four_level_nested_for_graph()),
        fail_source_id="deep_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_four_level_nested_for_graph()),
        force_compatibility_scheduler=True,
        fail_source_id="deep_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "deep_return" not in generic_trace
    assert "inner_return" not in generic_trace
    assert "middle_return" not in generic_trace
    assert "outer_return" not in generic_trace
    assert "after" not in generic_trace
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_four_level_nested_for_legacy_snapshot_remains_compatibility_owned() -> None:
    _, partial_state = _run_graph(
        GraphExecutionState(graph=_four_level_nested_for_graph()),
        stop_after=2,
    )
    snapshot = dump_execution_state(partial_state)
    snapshot.pop("execution_state_version")
    snapshot.pop("execution_effects")

    restored = load_execution_state(snapshot)

    assert restored._legacy_snapshot_loaded
    assert restored._can_use_generic_scheduler() is False
    assert isinstance(restored._scheduler(), _ExecutionScheduler)


def test_nested_for_iterate_collect_generic_and_compatibility_paths_have_matching_completion() -> None:
    compatibility_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph())
    compatibility_trace, compatibility_state = _run(
        compatibility_state,
        force_compatibility_scheduler=True,
    )
    generic_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph())
    generic_trace, generic_state = _run(generic_state)

    assert (
        generic_trace
        == compatibility_trace
        == [
            "outer_for",
            "nested_collection",
            "nested_iterate",
            "nested_iterate",
            "nested_body",
            "nested_body",
            "nested_collect",
            "outer_return",
            "outer_for",
            "nested_collection",
            "nested_iterate",
            "nested_body",
            "nested_collect",
            "outer_return",
            "after",
        ]
    )
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    for state in (generic_state, compatibility_state):
        after_exec_id = next(
            exec_node_id
            for exec_node_id, source_node_id in state.prepared_source_mapping.items()
            if source_node_id == "after"
        )
        assert state.results[after_exec_id].value == [["a", "b"], ["c"]]


def test_nested_for_iterate_collect_generic_owns_nested_stream_expansion() -> None:
    compatibility_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph())
    compatibility_trace, compatibility_state = _run(
        compatibility_state,
        force_compatibility_scheduler=True,
    )

    generic_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph())
    with patch.object(
        graph_module._ExecutionMaterializer,
        "_create_nested_iterate_body_iteration",
        side_effect=AssertionError("generic nested Iterate/Collect used materializer copy creation"),
    ):
        generic_trace, generic_state = _run(generic_state)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )


def test_nested_for_iterate_collect_generic_handles_empty_inner_collection() -> None:
    compatibility_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph(outer_collection=[[], ["c"]]))
    compatibility_trace, compatibility_state = _run(
        compatibility_state,
        force_compatibility_scheduler=True,
    )
    generic_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph(outer_collection=[[], ["c"]]))
    generic_trace, generic_state = _run(generic_state)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    for state in (generic_state, compatibility_state):
        after_exec_id = next(
            exec_node_id
            for exec_node_id, source_node_id in state.prepared_source_mapping.items()
            if source_node_id == "after"
        )
        assert state.results[after_exec_id].value == [[], ["c"]]
    generic_streams = generic_state._generic_runtime().streams
    assert generic_streams[generic_state._iteration_stream_id("nested_iterate", (0,))].closed
    assert generic_streams[generic_state._iteration_stream_id("nested_iterate", (0,))].values == ()
    assert generic_streams[generic_state._iteration_stream_id("nested_iterate", (1,))].values == ("c",)


def test_nested_for_iterate_collect_generic_rehydrates_after_inner_completion() -> None:
    expected_state = GraphExecutionState(graph=_nested_for_iterate_collect_graph())
    expected_state._execution_scheduler = _ExecutionScheduler(expected_state)
    expected_trace, expected_state = _run(expected_state)

    state = GraphExecutionState(graph=_nested_for_iterate_collect_graph())
    state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    partial_trace, partial_state = _run(state, stop_after=3)
    restored = load_execution_state(dump_execution_state(partial_state))
    resumed_trace, resumed_state = _run(restored)

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert isinstance(resumed_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )


def test_nested_for_iterate_collect_generic_failure_does_not_release_outer_return() -> None:
    graph = _nested_for_iterate_collect_graph()
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        fail_source_id="nested_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="nested_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "nested_collect" not in generic_trace
    assert "outer_return" not in generic_trace
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_input_driven_nested_for_iterate_collect_uses_generic_stream_planner() -> None:
    generic_state = GraphExecutionState(graph=_input_driven_nested_for_iterate_collect_graph())
    compatibility_state = GraphExecutionState(graph=_input_driven_nested_for_iterate_collect_graph())

    assert generic_state._can_use_generic_scheduler()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "_create_nested_iterate_body_iteration",
        side_effect=AssertionError("input-driven nested Iterate/Collect used materializer copy creation"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(generic_state)
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        compatibility_state,
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    after_exec_id = next(
        exec_node_id
        for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
        if source_node_id == "after"
    )
    assert generic_state.results[after_exec_id].value == [["a", "b"], ["c"]]


def test_input_driven_nested_for_iterate_collect_rehydrates_without_replay() -> None:
    graph = _input_driven_nested_for_iterate_collect_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=4)

    restored = load_execution_state(dump_execution_state(partial_state))
    resumed_trace, resumed_state = _run(restored)

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_input_driven_nested_for_iterate_collect_failure_matches_compatibility() -> None:
    graph = _input_driven_nested_for_iterate_collect_graph()
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        fail_source_id="nested_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="nested_body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert "nested_collect" not in generic_trace
    assert "outer_return" not in generic_trace
    assert "after" not in generic_state.source_prepared_mapping
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_serial_two_level_nested_for_iterate_collect_uses_generic_planner() -> None:
    compatibility_state = GraphExecutionState(graph=_serial_two_level_nested_for_iterate_collect_graph())
    compatibility_trace, compatibility_state = _run(
        compatibility_state,
        force_compatibility_scheduler=True,
    )
    state = GraphExecutionState(graph=_serial_two_level_nested_for_iterate_collect_graph())
    assert state._can_use_generic_scheduler()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "_create_nested_iterate_body_iteration",
        side_effect=AssertionError("serial nested Iterate/Collect used materializer copy creation"),
    ):
        trace, state = _run(state)
    assert state.is_complete()
    assert compatibility_state.is_complete()
    assert trace == compatibility_trace


def test_serial_two_level_nested_for_iterate_collect_generic_closes_empty_streams() -> None:
    graph = _serial_two_level_nested_for_iterate_collect_graph(outer_collection=[[], ["c"]])
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )
    state = GraphExecutionState(graph=graph)
    trace, state = _run(state)

    assert state.is_complete()
    assert compatibility_state.is_complete()
    assert trace == compatibility_trace
    assert _state_projection(state) == _state_projection(compatibility_state)
    assert trace[-1] == "after"
    runtime = state._generic_runtime()
    assert runtime.streams[state._iteration_stream_id("nested_iterate_1", (0,))].values == ()
    assert runtime.streams[state._iteration_stream_id("nested_iterate_2", (1, 0))].values == ("c",)
    assert _source_output(state, "after").value == [[], ["c"]]


def test_serial_two_level_nested_for_iterate_collect_generic_rehydrates() -> None:
    graph = _serial_two_level_nested_for_iterate_collect_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=5)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )
    assert compatibility_trace == expected_trace
    assert _state_projection(compatibility_state) == _state_projection(expected_state)


def test_serial_two_level_nested_for_iterate_collect_generic_failure_stops_outer_return() -> None:
    graph = _serial_two_level_nested_for_iterate_collect_graph()
    trace, state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        fail_source_id="nested_body",
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="nested_body",
    )

    assert state.has_error()
    assert state.is_complete()
    assert compatibility_state.has_error()
    assert compatibility_state.is_complete()
    assert trace == compatibility_trace
    assert "nested_collect" not in trace
    assert "outer_return" not in trace
    assert "after" not in trace


def test_serial_two_level_nested_for_iterate_collect_retry_isolated() -> None:
    graph = _serial_two_level_nested_for_iterate_collect_graph()
    canceled_trace, canceled_state = _run_until_source(
        GraphExecutionState(graph=graph),
        "nested_collection_2",
    )
    retry_trace, retry_state = _run_graph(GraphExecutionState(graph=graph.model_copy(deep=True)))

    assert canceled_trace[:3] == ["outer_for", "nested_collection_1", "nested_iterate_1"]
    assert not canceled_state.is_complete()
    assert retry_trace[-2:] == ["outer_return", "after"]
    assert retry_state.id != canceled_state.id
    assert _source_output(retry_state, "after").value == [["a", "b"], ["c"]]
    assert retry_state.is_complete()


def test_nested_iterate_chain_matches_compatibility() -> None:
    graph = _nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("nested Iterate chain used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_trace == [
        "outer_source",
        "outer_iterate",
        "outer_iterate",
        "inner_collection",
        "inner_collection",
        "inner_iterate",
        "inner_iterate",
        "inner_iterate",
        "body",
        "body",
        "body",
    ]
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_nested_iterate_keeps_values_in_outer_frame_with_unrelated_if(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _add_unrelated_if(_nested_iterate_add_collect_graph())
    graph.validate_self()

    trace, state = _run(GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler)

    assert trace.count("sink") == 2
    sinks_by_outer_path = {
        state._get_iteration_path(exec_id): state.results[exec_id].value
        for exec_id in state._prepared_registry().get_prepared_ids("sink")
    }
    assert sinks_by_outer_path == {(0,): [1, 2], (1,): [2, 3]}
    assert state.is_complete()


def _collected_iterate_branch_graph(condition: bool) -> Graph:
    """src -> iterate -> body -> collect -> if.true_input, the shape reported in #9484."""
    graph = Graph()
    graph.add_node(FixedCollectionTestInvocation(id="src", value=True))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value=["fallback"]))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("src", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    return graph


def _doubly_collected_nested_iterate_branch_graph(condition: bool) -> Graph:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=["x", "y"]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="inner_source"))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(CollectInvocation(id="outer_collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value=["fallback"]))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("outer_source", "collection", "outer_iterate", "collection"))
    graph.add_edge(create_edge("outer_iterate", "item", "inner_source", "value"))
    graph.add_edge(create_edge("inner_source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "outer_collect", "item"))
    graph.add_edge(create_edge("outer_collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    return graph


def _for_output_iterate_branch_graph(condition: bool) -> Graph:
    graph = Graph()
    graph.add_node(ForInvocation(id="for", collection=["a", "b"]))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value=["fallback"]))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("for", "item", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))
    graph.add_edge(create_edge("for", "output_collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    return graph


@pytest.mark.parametrize(
    "build_graph",
    [_collected_iterate_branch_graph, _doubly_collected_nested_iterate_branch_graph, _for_output_iterate_branch_graph],
    ids=["one-collect", "two-collects", "for-output"],
)
def test_literal_if_eagerly_runs_closed_iterate_branch_and_completes(build_graph: Callable[[bool], Graph]) -> None:
    """A non-candidate If runs both branches after its condition gate, including a closed Iterate branch."""
    graph = build_graph(False)
    graph.validate_self()

    trace, state = _run(GraphExecutionState(graph=graph))

    # This shape is outside both lazy candidates, so the closed branch is admitted eagerly.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    sink_exec_ids = state._prepared_registry().get_prepared_ids("sink")
    assert [state.results[exec_id].value for exec_id in sink_exec_ids] == [["fallback"]]
    assert {"for", "return", "iterate", "body", "collect"} & set(trace)


def _per_item_for_output_collect_branch_graph() -> Graph:
    """A Collect groups a For's final output in the For's parent frame, so the outer item frame stays open."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[["a", "b"], ["c"]]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(ForInvocation(id="for"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value=["fallback"]))
    graph.add_node(IfInvocation(id="if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("outer_source", "collection", "outer_iterate", "collection"))
    graph.add_edge(create_edge("outer_iterate", "item", "for", "collection"))
    graph.add_edge(create_edge("for", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))
    graph.add_edge(create_edge("for", "output_collection", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    return graph


def test_literal_if_selecting_collect_of_for_output_runs_per_outer_item() -> None:
    """A Collect of a For's final output stays in the outer item frame, so the If runs once per outer item."""
    graph = _per_item_for_output_collect_branch_graph()
    graph.validate_self()

    trace, state = _run(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    assert {
        state._get_iteration_path(exec_id): state.results[exec_id].value
        for exec_id in state._prepared_registry().get_prepared_ids("sink")
    } == {(0,): [["a", "b"]], (1,): [["c"]]}


@pytest.mark.parametrize("condition", [True, False], ids=["true", "false"])
@pytest.mark.parametrize("passthrough", [False, True], ids=["direct", "passthrough"])
@pytest.mark.parametrize("condition_passthrough", [False, True], ids=["direct-condition", "boolean-condition"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_root_condition_selects_between_nested_for_final_branches(
    condition: bool, passthrough: bool, condition_passthrough: bool, force_compatibility_scheduler: bool
) -> None:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=[[["a", "b"], ["c"]], [["d"]]]),
        IterateInvocation(id="outer"),
        CollectionConcatInvocation(id="inner_source", first=[]),
        IterateInvocation(id="inner"),
        FixedCollectionTestInvocation(id="condition", value=condition),
        IfInvocation(id="if"),
        CollectInvocation(id="inner_collect"),
        CollectInvocation(id="outer_collect"),
    ]
    edges: list[Any] = [
        ("source", "collection", "outer", "collection"),
        ("outer", "item", "inner_source", "first"),
        ("inner_source", "collection", "inner", "collection"),
        ("if", "value", "inner_collect", "item"),
        ("inner_collect", "collection", "outer_collect", "item"),
    ]
    if condition_passthrough:
        nodes.append(BooleanInvocation(id="condition_passthrough"))
        edges += [
            ("condition", "condition", "condition_passthrough", "value"),
            ("condition_passthrough", "value", "if", "condition"),
        ]
    else:
        edges.append(("condition", "condition", "if", "condition"))
    for prefix, branch in (("yes", "true_input"), ("no", "false_input")):
        nodes += [
            ForInvocation(id=f"{prefix}_for"),
            MarkedAnyTypeTestInvocation(id=f"{prefix}_body", marker=f"{prefix}:"),
            ForReturnInvocation(id=f"{prefix}_return"),
        ]
        edges += [
            ("inner", "item", f"{prefix}_for", "collection"),
            (f"{prefix}_for", "item", f"{prefix}_body", "value"),
            (f"{prefix}_body", "value", f"{prefix}_return", "output"),
            create_loop_linkage(f"{prefix}_for", f"{prefix}_return"),
        ]
        if passthrough:
            nodes.append(AnyTypeTestInvocation(id=f"{prefix}_pass"))
            edges += [
                (f"{prefix}_for", "output_collection", f"{prefix}_pass", "value"),
                (f"{prefix}_pass", "value", "if", branch),
            ]
        else:
            edges.append((f"{prefix}_for", "output_collection", "if", branch))
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    marker = "yes:" if condition else "no:"
    assert _source_values(state, "outer_collect") == {
        (): [[[f"{marker}a", f"{marker}b"], [f"{marker}c"]], [[f"{marker}d"]]]
    }
    selected, rejected = ("yes", "no") if condition else ("no", "yes")
    assert f"{selected}_for" in trace
    assert f"{rejected}_for" in trace


@pytest.mark.parametrize("condition_passthrough", [False, True], ids=["direct-condition", "boolean-condition"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_for_final_collect_closes_inner_axis_beyond_condition_frame(
    condition_passthrough: bool, force_compatibility_scheduler: bool
) -> None:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=[[["a", "b"], ["c"]], [["d"]]]),
        IterateInvocation(id="outer"),
        FixedCollectionTestInvocation(id="condition_source"),
        CollectionConcatInvocation(id="inner_source"),
        IterateInvocation(id="inner"),
        IfInvocation(id="if"),
        CollectInvocation(id="inner_collect"),
        CollectInvocation(id="outer_collect"),
    ]
    edges: list[Any] = [
        ("source", "collection", "outer", "collection"),
        ("outer", "item", "condition_source", "value"),
        ("outer", "item", "inner_source", "first"),
        ("inner_source", "collection", "inner", "collection"),
        ("condition_source", "condition", "if", "condition"),
        ("if", "value", "inner_collect", "item"),
        ("inner_collect", "collection", "outer_collect", "item"),
    ]
    if condition_passthrough:
        nodes.append(BooleanInvocation(id="condition"))
        edges.remove(("condition_source", "condition", "if", "condition"))
        edges += [
            ("condition_source", "condition", "condition", "value"),
            ("condition", "value", "if", "condition"),
        ]
    for prefix, branch in (("yes", "true_input"), ("no", "false_input")):
        nodes += [
            ForInvocation(id=f"{prefix}_for"),
            MarkedAnyTypeTestInvocation(id=f"{prefix}_body", marker=f"{prefix}:"),
            ForReturnInvocation(id=f"{prefix}_return"),
        ]
        edges += [
            ("inner", "item", f"{prefix}_for", "collection"),
            (f"{prefix}_for", "item", f"{prefix}_body", "value"),
            (f"{prefix}_body", "value", f"{prefix}_return", "output"),
            create_loop_linkage(f"{prefix}_for", f"{prefix}_return"),
            (f"{prefix}_for", "output_collection", "if", branch),
        ]
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    assert _source_values(state, "outer_collect") == {(): [[["yes:a", "yes:b"], ["yes:c"]], [["yes:d"]]]}


@pytest.mark.parametrize("fail_unselected", [False, True], ids=["succeeds", "unselected-fails"])
def test_per_item_if_eagerly_runs_for_output_branch_for_every_item(fail_unselected: bool) -> None:
    """A loop-containing If is eager, so failure in an unselected item branch fails the execution."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=["", "x"]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="items"))
    graph.add_node(ForInvocation(id="for"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("outer_source", "collection", "outer_iterate", "collection"))
    graph.add_edge(create_edge("outer_iterate", "item", "items", "value"))
    graph.add_edge(create_edge("items", "condition", "if", "condition"))
    graph.add_edge(create_edge("items", "collection", "for", "collection"))
    graph.add_edge(create_edge("for", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))
    graph.add_edge(create_edge("for", "output_collection", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    graph.validate_self()
    unselected_sources = {"for", "body", "return", "collect"}

    state = GraphExecutionState(graph=graph)
    trace: list[tuple[str, tuple[int, ...]]] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        iteration_path = state._get_iteration_path(node.id)
        trace.append((source_id, iteration_path))
        if fail_unselected and source_id in unselected_sources and iteration_path[:1] == (0,):
            state.set_node_error(node.id, f"{source_id} ran for an unselected item")
            continue
        state.complete(node.id, node.invoke(Mock()))

    # This shape is outside both lazy candidates.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert any(entry[0] in unselected_sources and entry[1][:1] == (0,) for entry in trace)
    if fail_unselected:
        assert state.has_error(), state.errors
        assert state.is_complete()
        assert any("ran for an unselected item" in error for error in state.errors.values())
        return
    assert not state.has_error(), state.errors
    assert state.is_complete(), f"execution stalled after {trace}"
    assert {source_id for source_id, path in trace if path[:1] == (1,)} >= {"for", "body", "collect"}
    assert {
        state._get_iteration_path(exec_id): state.results[exec_id].value
        for exec_id in state._prepared_registry().get_prepared_ids("sink")
    } == {(0,): "fallback", (1,): [[0, 1]]}


def _graph_from(nodes: list[Any], edges: list[Any]) -> Graph:
    graph = Graph()
    for node in nodes:
        graph.add_node(node)
    for edge in edges:
        graph.add_edge(edge if isinstance(edge, Edge) else create_edge(*edge))
    graph.validate_self()
    return graph


def _run_to_completion(graph: Graph) -> tuple[list[str], GraphExecutionState]:
    trace, state = _run(GraphExecutionState(graph=graph))
    # These shapes are outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert not state.has_error(), state.errors
    assert state.is_complete(), f"execution stalled after {trace}"
    return trace, state


def _source_values(state: GraphExecutionState, source_id: str) -> dict[tuple[int, ...], Any]:
    values = {}
    for exec_id in state._prepared_registry().get_prepared_ids(source_id):
        output = state.results[exec_id]
        values[state._get_iteration_path(exec_id)] = getattr(output, "collection", getattr(output, "value", None))
    return values


@pytest.mark.parametrize(
    ("source_data", "side_input"),
    [
        pytest.param([["a", "b"], ["c"]], False, id="nonempty"),
        pytest.param([["a", "b"], [], ["c"]], True, id="mixed-with-side-input"),
    ],
)
@pytest.mark.parametrize("computed_condition", [False, True], ids=["literal", "computed"])
@pytest.mark.parametrize("condition", [False, True], ids=["fallback", "nested-final"])
def test_if_in_for_body_runs_once_per_frame_after_nested_for_finalizes(
    source_data: list[list[str]], side_input: bool, computed_condition: bool, condition: bool
) -> None:
    nodes = [
        CollectionConcatInvocation(id="outer_src", first=source_data),
        ForInvocation(id="for"),
        ForInvocation(id="ifor"),
        MarkedAnyTypeTestInvocation(id="ibody", marker="i:"),
        ForReturnInvocation(id="iret"),
        AnyTypeTestInvocation(id="mid"),
        AnyTypeTestInvocation(id="fallback", value="fb"),
        IfInvocation(id="if", condition=condition),
        ForReturnInvocation(id="ret"),
        AnyTypeTestInvocation(id="sink"),
    ]
    edges = [
        ("outer_src", "collection", "for", "collection"),
        ("for", "item", "ifor", "collection"),
        ("ifor", "item", "ibody", "value"),
        ("ibody", "value", "iret", "output"),
        create_loop_linkage("ifor", "iret"),
        ("ifor", "output_collection", "mid", "value"),
        ("mid", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "sink", "value"),
    ]
    if computed_condition:
        nodes.append(FixedCollectionTestInvocation(id="condition", value=condition))
        edges.append(("condition", "condition", "if", "condition"))
    if side_input:
        nodes.extend(
            [
                CollectionConcatInvocation(id="extra_source", first=["x"]),
                AnyTypeTestInvocation(id="extra"),
                CollectionConcatInvocation(id="join"),
            ]
        )
        edges.remove(("ifor", "output_collection", "mid", "value"))
        edges.extend(
            [
                ("ifor", "output_collection", "join", "first"),
                ("extra_source", "collection", "extra", "value"),
                ("extra", "value", "join", "second"),
                ("join", "collection", "mid", "value"),
            ]
        )

    trace, state = _run_to_completion(_graph_from(nodes, edges))

    extra = ["x"] if side_input else []
    expected = [[f"i:{item}" for item in group] + extra if condition else "fb" for group in source_data]
    assert _source_values(state, "sink") == {(): expected}
    assert _source_values(state, "if") == {(index,): value for index, value in enumerate(expected)}
    assert trace.count("if") == trace.count("mid") == len(source_data)
    assert trace.count("ibody") == sum(map(len, source_data))
    assert trace.count("fallback") == 1
    assert trace.count("condition") == int(computed_condition)
    if side_input:
        assert trace.count("extra") == trace.count("extra_source") == 1
        assert trace.count("join") == len(source_data)
        if computed_condition or not condition:
            assert trace.index("iret") < trace.index("extra_source")
    selected_field = "true_input" if condition else "false_input"
    for exec_id in state._prepared_registry().get_prepared_ids("if"):
        assert [
            edge.destination.field
            for edge in state.execution_graph._get_input_edges(exec_id)
            if edge.destination.field != "condition"
        ] == [selected_field]


def _add_if_in_nested_for_continuation(
    graph: Graph, owner: str, child: str, fallback_value: Any, *, computed_condition: bool
) -> None:
    child_final = (f"{child}_for", "output_collection")
    if_id = f"{owner}_if"
    fallback_id = f"{owner}_fallback"
    graph.delete_edge(create_edge(*child_final, f"{owner}_return", "output"))
    graph.add_node(AnyTypeTestInvocation(id=fallback_id, value=fallback_value))
    graph.add_node(IfInvocation(id=if_id, condition=True))
    graph.add_edge(create_edge(*child_final, if_id, "true_input"))
    graph.add_edge(create_edge(fallback_id, "value", if_id, "false_input"))
    graph.add_edge(create_edge(if_id, "value", f"{owner}_return", "output"))
    if computed_condition:
        condition_id = f"{owner}_condition"
        graph.add_node(FixedCollectionTestInvocation(id=condition_id))
        graph.add_edge(create_edge(*child_final, condition_id, "value"))
        graph.add_edge(create_edge(condition_id, "condition", if_id, "condition"))


@pytest.mark.parametrize(("owner", "child"), [("outer", "middle"), ("middle", "inner")], ids=["outer", "middle"])
@pytest.mark.parametrize("computed_condition", [False, True], ids=["literal", "per-frame"])
@pytest.mark.parametrize(
    "source_data",
    [[[], [["a", "b"], []], [["c"]]], [[], []], []],
    ids=["leading-empty", "all-empty-middle", "empty-outer"],
)
def test_if_in_three_level_for_continuation_keeps_owning_frames(
    owner: str, child: str, computed_condition: bool, source_data: list[list[list[str]]]
) -> None:
    graph = _input_driven_three_level_nested_for_graph_with_collection(source_data)
    _add_if_in_nested_for_continuation(graph, owner, child, "fb", computed_condition=computed_condition)
    graph.validate_self()

    trace, state = _run_to_completion(graph)

    expected_frames = (
        {(index,): group for index, group in enumerate(source_data)}
        if owner == "outer"
        else {(i, j): group for i, groups in enumerate(source_data) for j, group in enumerate(groups)}
    )
    if computed_condition:
        expected_frames = {path: value or "fb" for path, value in expected_frames.items()}
    expected = (
        list(expected_frames.values())
        if owner == "outer"
        else [[expected_frames[(i, j)] for j in range(len(groups))] for i, groups in enumerate(source_data)]
    )
    assert _source_values(state, "after") == {(): expected}
    assert _source_values(state, f"{owner}_if") == expected_frames
    assert trace.count(f"{owner}_if") == len(expected_frames)
    assert trace.count("inner_body") == sum(len(group) for groups in source_data for group in groups)
    assert trace.count(f"{owner}_fallback") == int(bool(expected_frames))
    assert trace.count(f"{owner}_condition") == len(expected_frames) * int(computed_condition)


def test_nested_for_continuations_keep_middle_fallback_after_an_empty_outer_frame() -> None:
    graph = _input_driven_three_level_nested_for_graph_with_collection([[], [[], ["a"]]])
    _add_if_in_nested_for_continuation(graph, "middle", "inner", "fb", computed_condition=True)
    _add_if_in_nested_for_continuation(graph, "outer", "middle", [], computed_condition=True)
    graph.validate_self()

    trace, state = _run_to_completion(graph)

    assert _source_values(state, "after") == {(): [[], ["fb", ["a"]]]}
    assert trace.count("middle_fallback") == 1


@pytest.mark.parametrize("restore", [False, True], ids=["fresh", "restored"])
@pytest.mark.parametrize("fail_condition", [False, True], ids=["success", "later-condition-fails"])
def test_if_in_for_continuation_gates_branch_inputs_in_their_frame(restore: bool, fail_condition: bool) -> None:
    graph = _input_driven_nested_for_graph(outer_collection=[["a"], ["b"], []])
    graph.delete_edge(create_edge("inner_for", "output_collection", "outer_return", "output"))
    for node in [
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="mid"),
        AnyTypeTestInvocation(id="fallback", value="fb"),
        IfInvocation(id="if"),
    ]:
        graph.add_node(node)
    for edge in [
        create_edge("inner_for", "output_collection", "condition", "value"),
        create_edge("inner_for", "output_collection", "mid", "value"),
        create_edge("condition", "condition", "if", "condition"),
        create_edge("mid", "value", "if", "true_input"),
        create_edge("fallback", "value", "if", "false_input"),
        create_edge("if", "value", "outer_return", "output"),
    ]:
        graph.add_edge(edge)
    graph.validate_self()

    state = GraphExecutionState(graph=graph)
    trace: list[tuple[str, tuple[int, ...]]] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        path = state._get_iteration_path(node.id)
        if source_id == "mid":
            assert ("condition", path) in trace, trace
        trace.append((source_id, path))
        if fail_condition and (source_id, path) == ("condition", (1,)):
            state.set_node_error(node.id, "injected later condition failure")
            break
        state.complete(node.id, node.invoke(Mock()))
        if restore and (source_id, path) == ("inner_return", (1, 0)):
            state = load_execution_state(dump_execution_state(state))

    assert state.is_complete(), trace
    if fail_condition:
        assert state.has_error()
        assert ("mid", (1,)) not in trace and ("after", ()) not in trace
        return
    assert not state.has_error(), state.errors
    assert _source_values(state, "after") == {(): [["a"], ["b"], "fb"]}
    assert trace.count(("fallback", ())) == 1
    for source_id in ("condition", "mid", "if"):
        assert [path for source, path in trace if source == source_id] == [(0,), (1,), (2,)]


def test_if_in_for_continuation_waits_for_independent_for_final_after_restore() -> None:
    graph = _input_driven_nested_for_graph(outer_collection=[["a"], ["b"]])
    graph.delete_edge(create_edge("inner_for", "output_collection", "outer_return", "output"))
    for node in [
        CollectionConcatInvocation(id="side_source", first=["x", "y"]),
        ForInvocation(id="side_for"),
        AnyTypeTestInvocation(id="side_body"),
        ForReturnInvocation(id="side_return"),
        CollectionConcatInvocation(id="join"),
        IfInvocation(id="if", condition=False),
        AnyTypeTestInvocation(id="fallback", value="fb"),
    ]:
        graph.add_node(node)
    for edge in [
        create_edge("side_source", "collection", "side_for", "collection"),
        create_edge("side_for", "item", "side_body", "value"),
        create_edge("side_body", "value", "side_return", "output"),
        create_loop_linkage("side_for", "side_return"),
        create_edge("inner_for", "output_collection", "join", "first"),
        create_edge("side_for", "output_collection", "join", "second"),
        create_edge("join", "collection", "if", "true_input"),
        create_edge("fallback", "value", "if", "false_input"),
        create_edge("if", "value", "outer_return", "output"),
    ]:
        graph.add_edge(edge)
    graph.validate_self()

    state = GraphExecutionState(graph=graph)
    trace = []
    while ("inner_for", (0,)) not in state.finalized_loop_contexts:
        node = state.next()
        assert node is not None
        trace.append(state.prepared_source_mapping[node.id])
        state.complete(node.id, node.invoke(Mock()))
    assert ("side_for", ()) not in state.finalized_loop_contexts
    assert "join" not in state.source_prepared_mapping

    resumed_trace, state = _run(load_execution_state(dump_execution_state(state)))
    trace += resumed_trace

    assert state.is_complete()
    assert not state.has_error(), state.errors
    assert _source_values(state, "after") == {(): ["fb", "fb"]}
    assert _source_values(state, "join") == {(0,): ["a", "x", "y"], (1,): ["b", "x", "y"]}
    assert trace.count("if") == trace.count("join") == trace.count("side_body") == 2
    assert trace.count("fallback") == 1


@pytest.mark.parametrize(
    ("condition", "computed_condition", "source_data"),
    [
        (True, True, [["a", "b"], ["c"]]),
        (False, False, [["a", "b"], ["c"]]),
        (False, True, [["a", "b"], ["c"]]),
        (False, True, []),
    ],
    ids=["computed-True", "literal-False", "computed-False", "computed-False-empty-source"],
)
def test_root_condition_if_with_for_output_branch_under_iterate_completes(
    condition: bool, computed_condition: bool, source_data: list[list[str]]
) -> None:
    """Both branch producers run when a frame exists; empty Iterates leave no frame to admit."""
    nodes = [
        CollectionConcatInvocation(id="src", first=source_data),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        MarkedAnyTypeTestInvocation(id="body", marker="b:"),
        ForReturnInvocation(id="ret"),
        AnyTypeTestInvocation(id="mid"),
        AnyTypeTestInvocation(id="fallback", value="fb"),
        IfInvocation(id="if", condition=condition),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "mid", "value"),
        ("mid", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ]
    if computed_condition:
        nodes.append(FixedCollectionTestInvocation(id="condition", value=condition))
        edges.append(("condition", "condition", "if", "condition"))

    trace, state = _run_to_completion(_graph_from(nodes, edges))

    expected = [["b:a", "b:b"], ["b:c"]] if condition else ["fb"]
    assert _source_values(state, "collect") == {(): expected}
    if source_data:
        assert {"for", "body", "ret", "mid"} <= set(trace)
    else:
        assert not {"for", "body", "ret", "mid"} & set(trace)


def test_computed_root_if_selecting_root_value_over_unselected_for_emits_one_result() -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["c"], ["d"], ["e"]]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="F"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="root", value="R"),
            BooleanInvocation(id="condition", value=True),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("root", "value", "if", "true_input"),
            ("for", "output_collection", "if", "false_input"),
            ("condition", "value", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_graph(GraphExecutionState(graph=graph), force_compatibility_scheduler=True)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["R"]}
    assert trace.count("if") == 1
    assert {"for", "body", "ret"} <= set(trace)


def test_computed_root_if_selecting_root_value_over_empty_unselected_for_emits_one_result() -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="F"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="root", value="R"),
            BooleanInvocation(id="condition", value=True),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("root", "value", "if", "true_input"),
            ("for", "output_collection", "if", "false_input"),
            ("condition", "value", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_graph(GraphExecutionState(graph=graph), force_compatibility_scheduler=True)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["R"]}
    assert trace.count("if") == 1
    assert not {"for", "body", "ret"} & set(trace)


def test_literal_nested_if_collect_preserves_sibling_collection_input() -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=[["a"], ["b"]]),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="ret"),
        BooleanInvocation(id="inner_condition", value=True),
        IfInvocation(id="inner"),
        AnyTypeTestInvocation(id="inner_fallback", value="inner"),
        IfInvocation(id="outer", condition=True),
        AnyTypeTestInvocation(id="outer_fallback", value="outer"),
        CollectionConcatInvocation(id="sibling_collection", first=["sibling"]),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "inner", "true_input"),
        ("inner_fallback", "value", "inner", "false_input"),
        ("inner_condition", "value", "inner", "condition"),
        ("inner", "value", "outer", "true_input"),
        ("outer_fallback", "value", "outer", "false_input"),
        ("outer", "value", "collect", "item"),
        ("sibling_collection", "collection", "collect", "collection"),
    ]
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )

    assert not state.has_error(), trace
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {
        (0,): ["sibling", ["a"]],
        (1,): ["sibling", ["b"]],
    }


@pytest.mark.parametrize("computed_outer_condition", [False, True], ids=["literal-outer", "computed-outer"])
def test_empty_literal_nested_if_collect_with_sibling_collection_completes(
    computed_outer_condition: bool,
) -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=[]),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="ret"),
        BooleanInvocation(id="inner_condition", value=True),
        IfInvocation(id="inner"),
        AnyTypeTestInvocation(id="inner_fallback", value="inner"),
        IfInvocation(id="outer", condition=True),
        AnyTypeTestInvocation(id="outer_fallback", value="outer"),
        CollectionConcatInvocation(id="sibling_collection", first=["sibling"]),
        CollectInvocation(id="collect"),
    ]
    if computed_outer_condition:
        nodes.insert(-4, BooleanInvocation(id="outer_condition", value=True))
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "inner", "true_input"),
        ("inner_fallback", "value", "inner", "false_input"),
        ("inner_condition", "value", "inner", "condition"),
        ("inner", "value", "outer", "true_input"),
        ("outer_fallback", "value", "outer", "false_input"),
        ("outer", "value", "collect", "item"),
        ("sibling_collection", "collection", "collect", "collection"),
    ]
    if computed_outer_condition:
        edges.insert(-3, ("outer_condition", "value", "outer", "condition"))
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )

    assert not state.has_error(), trace
    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.source_prepared_mapping.get("outer")
    assert _source_values(state, "collect") == {(): ["sibling"]}


def test_literal_nested_if_collect_preserves_all_sibling_iterate_items() -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=[["a", "b"], ["c", "d"]]),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="ret"),
        BooleanInvocation(id="inner_condition", value=True),
        IfInvocation(id="inner"),
        AnyTypeTestInvocation(id="inner_fallback", value="inner"),
        IfInvocation(id="outer", condition=True),
        AnyTypeTestInvocation(id="outer_fallback", value="outer"),
        IterateInvocation(id="sibling_iterate"),
        AnyTypeTestInvocation(id="sibling_value"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "inner", "true_input"),
        ("inner_fallback", "value", "inner", "false_input"),
        ("inner_condition", "value", "inner", "condition"),
        ("inner", "value", "outer", "true_input"),
        ("outer_fallback", "value", "outer", "false_input"),
        ("outer", "value", "collect", "item"),
        ("for", "output_collection", "sibling_iterate", "collection"),
        ("sibling_iterate", "item", "sibling_value", "value"),
        ("sibling_value", "value", "collect", "item"),
    ]
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )

    assert not state.has_error(), trace
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {
        (0,): [["a", "b"], "a", "b"],
        (1,): [["c", "d"], "c", "d"],
    }


@pytest.mark.parametrize("reverse_collect_items", [False, True], ids=["first-narrow", "first-wide"])
def test_nested_literal_if_collect_uses_union_of_item_frame_paths(reverse_collect_items: bool) -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=[[], ["a"]]),
        IterateInvocation(id="outer_iterate"),
        PolymorphicStringTestInvocation(id="inner_collection"),
        IterateInvocation(id="inner_iterate"),
        FixedCollectionTestInvocation(id="for_collection"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body", value="for"),
        ForReturnInvocation(id="ret"),
        IfInvocation(id="first_inner", condition=True),
        AnyTypeTestInvocation(id="first_inner_fallback", value="first-inner-fallback"),
        IfInvocation(id="first_outer", condition=True),
        AnyTypeTestInvocation(id="first_outer_fallback", value="first-outer-fallback"),
        IfInvocation(id="second_inner", condition=True),
        AnyTypeTestInvocation(id="second_inner_fallback", value="second-inner-fallback"),
        IfInvocation(id="second_outer", condition=True),
        AnyTypeTestInvocation(id="second_outer_fallback", value="second-outer-fallback"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "outer_iterate", "collection"),
        ("outer_iterate", "item", "inner_collection", "value"),
        ("inner_collection", "collection", "inner_iterate", "collection"),
        ("inner_iterate", "item", "for_collection", "value"),
        ("for_collection", "collection", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "first_inner", "true_input"),
        ("first_inner_fallback", "value", "first_inner", "false_input"),
        ("first_inner", "value", "first_outer", "true_input"),
        ("first_outer_fallback", "value", "first_outer", "false_input"),
        ("outer_iterate", "item", "second_inner", "true_input"),
        ("second_inner_fallback", "value", "second_inner", "false_input"),
        ("second_inner", "value", "second_outer", "true_input"),
        ("second_outer_fallback", "value", "second_outer", "false_input"),
    ]
    collect_item_edges = [
        ("first_outer", "value", "collect", "item"),
        ("second_outer", "value", "collect", "item"),
    ]
    if reverse_collect_items:
        collect_item_edges.reverse()
    edges.extend(collect_item_edges)
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )

    assert not state.has_error(), trace
    assert state.is_complete(), f"graph stalled after {trace}"
    assert len(state.source_prepared_mapping["collect"]) == 2
    assert set(_source_values(state, "collect")) == {(0,), (1, 0)}
    assert _source_values(state, "collect") == {
        (0,): [[]],
        (1, 0): [["a"], [0, 1]],
    }


@pytest.mark.parametrize("computed_inner_condition", [False, True], ids=["literal-inner", "computed-inner"])
@pytest.mark.parametrize("inner_condition", [False, True], ids=["inner-false", "inner-true"])
@pytest.mark.parametrize("source_data", [[], [["a"], ["b"]]], ids=["empty", "nonempty"])
def test_nested_root_if_preserves_output_with_empty_unselected_for_branch(
    computed_inner_condition: bool,
    inner_condition: bool,
    source_data: list[list[str]],
) -> None:
    """Nested selected-branch cardinality is outside the README's direct root-If promise."""
    nodes = [
        CollectionConcatInvocation(id="src", first=source_data),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="ret"),
        AnyTypeTestInvocation(id="inner_fallback", value="inner"),
        IfInvocation(id="inner", condition=inner_condition),
        AnyTypeTestInvocation(id="outer_fallback", value="outer"),
        BooleanInvocation(id="outer_condition", value=True),
        IfInvocation(id="outer"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "inner", "true_input"),
        ("inner_fallback", "value", "inner", "false_input"),
        ("inner", "value", "outer", "true_input"),
        ("outer_fallback", "value", "outer", "false_input"),
        ("outer_condition", "value", "outer", "condition"),
        ("outer", "value", "collect", "item"),
    ]
    if computed_inner_condition:
        nodes.append(BooleanInvocation(id="inner_condition", value=inner_condition))
        edges.append(("inner_condition", "value", "inner", "condition"))

    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )

    assert not state.has_error(), trace
    assert state.is_complete(), f"graph stalled after {trace}"
    if source_data:
        assert {"for", "body", "ret"} <= set(trace)
        assert all(state.source_prepared_mapping.get(node_id) for node_id in ("for", "body", "ret"))
        assert state.source_prepared_mapping.get("outer")
    else:
        assert not {"for", "body", "ret"} & set(trace)
        assert all(not state.source_prepared_mapping.get(node_id) for node_id in ("for", "body", "ret"))
    expected = (
        {(): []}
        if inner_condition and not source_data
        else {(0,): [["a"]], (1,): [["b"]]}
        if inner_condition and computed_inner_condition
        else {(): [["a"], ["b"]]}
        if inner_condition
        else {(): ["inner"]}
    )
    assert _source_values(state, "collect") == expected
    if inner_condition and source_data:
        for node_id in ("inner", "outer"):
            assert sorted(state._get_iteration_path(exec_id) for exec_id in state.source_prepared_mapping[node_id]) == (
                [(0,), (1,)]
            )


@pytest.mark.parametrize("outer_computed", [False, True], ids=["literal-outer", "computed-outer"])
@pytest.mark.parametrize("source_data", [[], [["a"], ["b"]]], ids=["empty", "nonempty"])
def test_literal_and_computed_outer_if_match_empty_nested_selection(
    outer_computed: bool,
    source_data: list[list[str]],
) -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=source_data),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="ret"),
        BooleanInvocation(id="inner_condition", value=True),
        IfInvocation(id="inner"),
        AnyTypeTestInvocation(id="inner_fallback", value="inner"),
        IfInvocation(id="outer", condition=True),
        AnyTypeTestInvocation(id="outer_fallback", value="outer"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "inner", "true_input"),
        ("inner_fallback", "value", "inner", "false_input"),
        ("inner_condition", "value", "inner", "condition"),
        ("inner", "value", "outer", "true_input"),
        ("outer_fallback", "value", "outer", "false_input"),
        ("outer", "value", "collect", "item"),
    ]
    if outer_computed:
        nodes.append(BooleanInvocation(id="outer_condition", value=True))
        edges.append(("outer_condition", "value", "outer", "condition"))

    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )

    assert not state.has_error(), trace
    assert state.is_complete(), (
        f"graph stalled after {trace}; executed={state.executed}; mappings={state.source_prepared_mapping}"
    )
    if not source_data:
        assert not state.source_prepared_mapping.get("outer")
    assert _source_values(state, "collect") == ({(): []} if not source_data else {(0,): [["a"]], (1,): [["b"]]})


@pytest.mark.parametrize("source_data", [[], [["a"], ["b"]]], ids=["empty", "nonempty"])
def test_three_level_computed_if_chain_preserves_for_frames(
    source_data: list[list[str]],
) -> None:
    """Compatibility fallback guard; this nested selected-branch shape is outside direct root-If cardinality guarantees."""
    nodes = [
        CollectionConcatInvocation(id="src", first=source_data),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="ret"),
        BooleanInvocation(id="deep_condition", value=True),
        IfInvocation(id="deep"),
        BooleanInvocation(id="middle_condition", value=True),
        IfInvocation(id="middle"),
        BooleanInvocation(id="outer_condition", value=True),
        IfInvocation(id="outer"),
        AnyTypeTestInvocation(id="deep_fallback", value="deep"),
        AnyTypeTestInvocation(id="middle_fallback", value="middle"),
        AnyTypeTestInvocation(id="outer_fallback", value="outer"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "deep", "true_input"),
        ("deep_fallback", "value", "deep", "false_input"),
        ("deep_condition", "value", "deep", "condition"),
        ("deep", "value", "middle", "true_input"),
        ("middle_fallback", "value", "middle", "false_input"),
        ("middle_condition", "value", "middle", "condition"),
        ("middle", "value", "outer", "true_input"),
        ("outer_fallback", "value", "outer", "false_input"),
        ("outer_condition", "value", "outer", "condition"),
        ("outer", "value", "collect", "item"),
    ]
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=True,
    )
    assert not state.has_error(), trace
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == ({(): []} if not source_data else {(0,): [["a"]], (1,): [["b"]]})
    if source_data:
        for node_id in ("deep", "middle", "outer"):
            assert sorted(state._get_iteration_path(exec_id) for exec_id in state.source_prepared_mapping[node_id]) == [
                (0,),
                (1,),
            ]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("for_field", ["true_input", "false_input"], ids=["true-for", "false-for"])
def test_literal_if_skips_direct_unselected_for_final(force_compatibility_scheduler: bool, for_field: str) -> None:
    selected_field = "false_input" if for_field == "true_input" else "true_input"
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["a"], ["b"]]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="F"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if", condition=selected_field == "true_input"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "if", for_field),
            ("fallback", "value", "if", selected_field),
            ("if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["fb"]}
    assert {"for", "body", "ret"} <= set(trace)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_nested_literal_if_under_wired_root_if_keeps_parent_iterate_frames(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["a", "c"], ["c", "b"]]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="left_for"),
            MarkedAnyTypeTestInvocation(id="left_body", marker="F"),
            ForReturnInvocation(id="left_ret"),
            ForInvocation(id="right_for"),
            MarkedAnyTypeTestInvocation(id="right_body", marker="F"),
            ForReturnInvocation(id="right_ret"),
            IfInvocation(id="inner_if", condition=True),
            MarkedAnyTypeTestInvocation(id="passthrough", marker="p:"),
            AnyTypeTestInvocation(id="root", value="R"),
            BooleanInvocation(id="condition", value=True),
            IfInvocation(id="outer_if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "left_for", "collection"),
            ("left_for", "item", "left_body", "value"),
            ("left_body", "value", "left_ret", "output"),
            create_loop_linkage("left_for", "left_ret"),
            ("iterate", "item", "right_for", "collection"),
            ("right_for", "item", "right_body", "value"),
            ("right_body", "value", "right_ret", "output"),
            create_loop_linkage("right_for", "right_ret"),
            ("left_for", "output_collection", "inner_if", "true_input"),
            ("right_for", "output_collection", "inner_if", "false_input"),
            ("inner_if", "value", "passthrough", "value"),
            ("passthrough", "value", "outer_if", "true_input"),
            ("root", "value", "outer_if", "false_input"),
            ("condition", "value", "outer_if", "condition"),
            ("outer_if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["p:['Fa', 'Fc']", "p:['Fc', 'Fb']"]}
    assert trace.count("inner_if") == 2
    assert trace.count("outer_if") == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_literal_if_after_final_iterate_checkpoint_completes_with_eager_unselected_for(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["a", "b"], ["c"], ["d"]]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="F"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="root", value="R"),
            IfInvocation(id="if", condition=False),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "if", "true_input"),
            ("root", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    trace, partial = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler, stop_after=5
    )
    assert trace[-1] == "iterate"

    resumed_trace, state = _run_graph(
        load_execution_state(dump_execution_state(partial)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), f"graph stalled after {trace + resumed_trace}"
    assert _source_values(state, "collect") == {(): ["R"]}
    assert {"for", "body", "ret"} <= set(trace + resumed_trace)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_empty_nested_iterates_and_collects_complete_through_unselected_for(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[[], [[[]], [["c", "a", "c"]]]]),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="concat1"),
            IterateInvocation(id="it1"),
            CollectionConcatInvocation(id="concat2"),
            IterateInvocation(id="it2"),
            MarkedAnyTypeTestInvocation(id="x", marker="x"),
            CollectInvocation(id="branch_collect"),
            MarkedAnyTypeTestInvocation(id="passthrough", marker="F:"),
            CollectionConcatInvocation(id="empty_src", first=[]),
            IterateInvocation(id="empty_iterate"),
            ForInvocation(id="for"),
            AnyTypeTestInvocation(id="for_body"),
            ForReturnInvocation(id="for_ret"),
            BooleanInvocation(id="condition", value=False),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "it0", "collection"),
            ("it0", "item", "concat1", "first"),
            ("concat1", "collection", "it1", "collection"),
            ("it1", "item", "concat2", "first"),
            ("concat2", "collection", "it2", "collection"),
            ("it1", "item", "x", "value"),
            ("x", "value", "branch_collect", "item"),
            ("branch_collect", "collection", "passthrough", "value"),
            ("empty_src", "collection", "empty_iterate", "collection"),
            ("empty_iterate", "item", "for", "collection"),
            ("for", "item", "for_body", "value"),
            ("for_body", "value", "for_ret", "output"),
            create_loop_linkage("for", "for_ret"),
            ("for", "output_collection", "if", "true_input"),
            ("passthrough", "value", "if", "false_input"),
            ("condition", "value", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["F:[]", "F:['x[[]]', \"x[['c', 'a', 'c']]\"]"]}
    assert "for" not in trace and "for_body" not in trace


def test_literal_root_condition_runs_unselected_for_output_branch_under_iterate() -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["a", "b"], ["c"]]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="mid"),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if", condition=False),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "mid", "value"),
            ("mid", "value", "if", "true_input"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    trace, state = _run_to_completion(graph)
    assert _source_values(state, "collect") == {(): ["fb"]}
    assert {"for", "body", "ret", "mid"} <= set(trace)


@pytest.mark.parametrize("condition", [True, False])
def test_literal_if_with_empty_nested_iterate_on_a_branch_has_no_frames(condition: bool) -> None:
    """An open Iterate with no items gives the If no frame, whichever branch the literal condition selects."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[[], []]),
            IterateInvocation(id="outer"),
            CollectionConcatInvocation(id="inner_src", first=[]),
            IterateInvocation(id="inner"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=condition),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "outer", "collection"),
            ("outer", "item", "inner_src", "first"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("outer", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect") == {(0,): [], (1,): []}
    assert "if" not in trace


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "forced-compatibility"])
def test_wired_root_condition_with_empty_for_parent_frame_completes(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            ForReturnInvocation(id="ret"),
            FixedCollectionTestInvocation(id="condition", value=True),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "if", "true_input"),
            ("condition", "condition", "if", "condition"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace: list[str] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        trace.append(source_id)
        state.complete(node.id, node.invoke(Mock()))

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"trace={trace}; executed={state.executed}; prepared={state.source_prepared_mapping}"
    assert _source_values(state, "collect") == {(): []}
    assert not {"if", "for", "ret", "fallback"} & set(trace)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_wired_root_condition_with_empty_for_output_through_any_node_completes(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            AnyTypeTestInvocation(id="for_output"),
            ForReturnInvocation(id="ret"),
            FixedCollectionTestInvocation(id="condition", value=True),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "output_collection", "for_output", "value"),
            ("for_output", "value", "if", "true_input"),
            ("for", "item", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("condition", "condition", "if", "condition"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    state = GraphExecutionState(graph=graph)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): []}
    assert not {"if", "for", "for_output", "ret", "fallback"} & set(trace)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_wired_per_item_condition_with_empty_for_output_completes(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            AnyTypeTestInvocation(id="for_output"),
            ForReturnInvocation(id="ret"),
            FixedCollectionTestInvocation(id="condition"),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "output_collection", "for_output", "value"),
            ("for_output", "value", "if", "true_input"),
            ("for", "item", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("iterate", "item", "condition", "value"),
            ("condition", "condition", "if", "condition"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    state = GraphExecutionState(graph=graph)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): []}
    assert trace[0] == "src"
    assert not {"condition", "if", "for", "for_output", "ret", "fallback"} & set(trace)


@pytest.mark.parametrize(
    "force_compatibility_scheduler", [False, True], ids=["default-route", "forced-compatibility-route"]
)
def test_per_item_if_runs_direct_for_output_in_rejected_frames(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=["", "x"]),
            IterateInvocation(id="iterate"),
            FixedCollectionTestInvocation(id="condition"),
            ForInvocation(id="for"),
            AnyTypeTestInvocation(id="body"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "condition", "value"),
            ("condition", "condition", "if", "condition"),
            ("condition", "collection", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "if", "true_input"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace: list[tuple[str, tuple[int, ...]]] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        iteration_path = state._get_iteration_path(node.id)
        trace.append((source_id, iteration_path))
        state.complete(node.id, node.invoke(Mock()))

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"execution stalled after {trace}"
    assert _source_values(state, "if") == {(0,): "fb", (1,): [0, 1]}
    # The fallback and selected For final retain their distinct parent Iterate frames.
    assert _source_values(state, "collect") == {(0,): ["fb"], (1,): [[0, 1]]}
    assert [path for source_id, path in trace if source_id == "if"] == [(0,), (1,)]
    assert [path for source_id, path in trace if source_id == "for"] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert [path for source_id, path in trace if source_id == "body"] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert [path for source_id, path in trace if source_id == "ret"] == [(0, 0), (1, 0), (0, 1), (1, 1)]


def _unrelated_open_branches_graph(condition: bool, computed_condition: bool) -> Graph:
    nodes = [
        CollectionConcatInvocation(id="true_src", first=[1, 2]),
        IterateInvocation(id="true_iterate"),
        CollectionConcatInvocation(id="false_src", first=[10, 20, 30]),
        IterateInvocation(id="false_iterate"),
        IfInvocation(id="if", condition=condition),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("true_src", "collection", "true_iterate", "collection"),
        ("false_src", "collection", "false_iterate", "collection"),
        ("true_iterate", "item", "if", "true_input"),
        ("false_iterate", "item", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ]
    if computed_condition:
        nodes.append(FixedCollectionTestInvocation(id="condition", value=condition))
        edges.append(("condition", "condition", "if", "condition"))
    return _graph_from(nodes, edges)


def _root_condition_with_deeper_axis_on_one_branch_graph(outer_values: list[list[str]]) -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="src", first=outer_values),
            IterateInvocation(id="outer"),
            CollectionConcatInvocation(id="inner_src", first=[]),
            IterateInvocation(id="inner"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            FixedCollectionTestInvocation(id="condition", value=False),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "outer", "collection"),
            ("outer", "item", "inner_src", "first"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("outer", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("condition", "condition", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )


def _per_item_condition_with_deeper_collect_branch_graph() -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="src", first=["x", "y"]),
            IterateInvocation(id="outer"),
            FixedCollectionTestInvocation(id="middle_src"),
            IterateInvocation(id="middle"),
            FixedCollectionTestInvocation(id="inner_src"),
            IterateInvocation(id="inner"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            CollectInvocation(id="branch_collect"),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            FixedCollectionTestInvocation(id="condition"),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "outer", "collection"),
            ("outer", "item", "middle_src", "value"),
            ("middle_src", "collection", "middle", "collection"),
            ("middle", "item", "inner_src", "value"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "body", "value"),
            ("body", "value", "branch_collect", "item"),
            ("branch_collect", "collection", "if", "true_input"),
            ("outer", "item", "fallback", "value"),
            ("fallback", "value", "if", "false_input"),
            ("outer", "item", "condition", "value"),
            ("condition", "condition", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )


def _per_item_condition_with_deeper_for_output_collect_branch_graph() -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="src", first=["", "x"]),
            IterateInvocation(id="outer"),
            FixedCollectionTestInvocation(id="condition"),
            FixedCollectionTestInvocation(id="inner_src"),
            IterateInvocation(id="inner"),
            FixedCollectionTestInvocation(id="items"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            ForReturnInvocation(id="ret"),
            CollectInvocation(id="branch_collect"),
            MarkedAnyTypeTestInvocation(id="fallback", marker="f:"),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "outer", "collection"),
            ("outer", "item", "condition", "value"),
            ("condition", "condition", "if", "condition"),
            ("outer", "item", "inner_src", "value"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "items", "value"),
            ("items", "collection", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "branch_collect", "item"),
            ("branch_collect", "collection", "if", "true_input"),
            ("outer", "item", "fallback", "value"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )


def _cross_product_branch_graph(condition: bool, condition_from_branch: bool = False) -> Graph:
    nodes = [
        CollectionConcatInvocation(id="left_src", first=[1, 2]),
        IterateInvocation(id="left"),
        CollectionConcatInvocation(id="right_src", first=[10, 20, 30]),
        IterateInvocation(id="right"),
        AddInvocation(id="add"),
        AnyTypeTestInvocation(id="fallback", value=0),
        IfInvocation(id="if", condition=condition),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("left_src", "collection", "left", "collection"),
        ("right_src", "collection", "right", "collection"),
        ("left", "item", "add", "a"),
        ("right", "item", "add", "b"),
        ("add", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ]
    if condition_from_branch:
        nodes.append(FixedCollectionTestInvocation(id="condition"))
        edges += [("add", "value", "condition", "value"), ("condition", "condition", "if", "condition")]
    return _graph_from(nodes, edges)


def _collect_then_reopen_graph(
    condition: bool, extra_items: tuple[str, ...] = (), appended_items: tuple[str, ...] = ()
) -> Graph:
    nodes = [
        CollectionConcatInvocation(id="src", first=["a1", "a2"]),
        IterateInvocation(id="first"),
        MarkedAnyTypeTestInvocation(id="body", marker="b:"),
        CollectInvocation(id="closing_collect"),
        IterateInvocation(id="second"),
        MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
        MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
        IfInvocation(id="if", condition=condition),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "first", "collection"),
        ("first", "item", "body", "value"),
        ("body", "value", "closing_collect", "item"),
    ]
    if appended_items:
        nodes.append(CollectionConcatInvocation(id="appended", first=list(appended_items)))
        edges.append(("appended", "collection", "closing_collect", "collection"))
    if extra_items:
        nodes.append(CollectionConcatInvocation(id="extend", second=list(extra_items)))
        edges += [
            ("closing_collect", "collection", "extend", "first"),
            ("extend", "collection", "second", "collection"),
        ]
    else:
        edges.append(("closing_collect", "collection", "second", "collection"))
    edges += [
        ("second", "item", "true_value", "value"),
        ("true_value", "value", "if", "true_input"),
        ("first", "item", "false_value", "value"),
        ("false_value", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ]
    return _graph_from(nodes, edges)


def _collect_with_literal_items_then_reopen_graph() -> Graph:
    graph = _collect_then_reopen_graph(True)
    graph.get_node("closing_collect").collection = ["x"]
    return graph


def _collect_of_collect_reopen_graph(
    groups: list[list[str]], unselected_axis: str, extra_collect: bool = False, append_unrelated_axis: bool = False
) -> Graph:
    """An Iterate reopens a Collect of per-group Collects, so its frames are the groups of the outer axis."""
    nodes: list[Any] = [
        CollectionConcatInvocation(id="groups_src", first=groups),
        IterateInvocation(id="group"),
        CollectionConcatInvocation(id="members_src"),
        IterateInvocation(id="member"),
        MarkedAnyTypeTestInvocation(id="body", marker="b:"),
        CollectInvocation(id="group_collect"),
        CollectInvocation(id="closing_collect"),
        IterateInvocation(id="reopened"),
        MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
        MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
        IfInvocation(id="if", condition=True),
        CollectInvocation(id="collect"),
    ]
    edges: list[Any] = [
        ("groups_src", "collection", "group", "collection"),
        ("group", "item", "members_src", "first"),
        ("members_src", "collection", "member", "collection"),
        ("member", "item", "body", "value"),
        ("body", "value", "group_collect", "item"),
        ("group_collect", "collection", "closing_collect", "item"),
    ]
    if append_unrelated_axis:
        nodes += [
            CollectionConcatInvocation(id="appended_src", first=[["v1"], ["v2"], ["v3"]]),
            IterateInvocation(id="appended"),
            CollectionConcatInvocation(id="appended_items"),
        ]
        edges += [
            ("appended_src", "collection", "appended", "collection"),
            ("appended", "item", "appended_items", "first"),
            ("appended_items", "collection", "group_collect", "collection"),
        ]
    if extra_collect:
        nodes.append(CollectInvocation(id="outer_collect"))
        edges += [
            ("closing_collect", "collection", "outer_collect", "item"),
            ("outer_collect", "collection", "reopened", "collection"),
        ]
    else:
        edges.append(("closing_collect", "collection", "reopened", "collection"))
    edges += [
        ("reopened", "item", "true_value", "value"),
        ("true_value", "value", "if", "true_input"),
        (unselected_axis, "item", "false_value", "value"),
        ("false_value", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ]
    return _graph_from(nodes, edges)


def _per_item_condition_with_collect_of_collects_branch_graph() -> Graph:
    """A per-item condition on the outer axis chooses between a Collect over a deeper axis and a Collect of one."""
    nodes: list[Any] = [
        CollectionConcatInvocation(id="src", first=[[[["a"], ["b"]], [["c"]]], [[["x"]], []], [[["d", "e"]]]]),
    ]
    edges: list[Any] = []
    previous = ("src", "collection")
    for axis_id in ("outer", "middle", "deep", "inner"):
        nodes.append(IterateInvocation(id=axis_id))
        edges.append((*previous, axis_id, "collection"))
        if axis_id != "inner":
            nodes.append(CollectionConcatInvocation(id=f"{axis_id}_items"))
            edges.append((axis_id, "item", f"{axis_id}_items", "first"))
            previous = (f"{axis_id}_items", "collection")
    nodes += [
        MarkedAnyTypeTestInvocation(id="inner_body", marker="b:"),
        CollectInvocation(id="inner_collect"),
        CollectInvocation(id="deep_collect"),
        MarkedAnyTypeTestInvocation(id="deep_body", marker="n:"),
        CollectInvocation(id="deep_item_collect"),
        FixedCollectionTestInvocation(id="condition"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ]
    edges += [
        ("inner", "item", "inner_body", "value"),
        ("inner_body", "value", "inner_collect", "item"),
        ("inner_collect", "collection", "deep_collect", "item"),
        ("deep", "item", "deep_body", "value"),
        ("deep_body", "value", "deep_item_collect", "item"),
        ("outer", "index", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("deep_item_collect", "collection", "if", "true_input"),
        ("deep_collect", "collection", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ]
    return _graph_from(nodes, edges)


def _outer_condition_with_two_collects_graph(
    *,
    share_branch_axes: bool,
    passthrough_between_collects: bool = False,
    source_values: list[Any] | None = None,
) -> Graph:
    nodes: list[Any] = [
        CollectionConcatInvocation(
            id="source",
            first=source_values if source_values is not None else [[[["a"], ["b"]], [["c"]]], [], [[["d", "e"]]]],
        ),
    ]
    edges: list[Any] = []
    previous = ("source", "collection")
    for axis_id in ("outer", "middle", "deep", "inner"):
        nodes.append(IterateInvocation(id=axis_id))
        edges.append((*previous, axis_id, "collection"))
        if axis_id != "inner":
            concat_id = f"{axis_id}_items"
            nodes.append(CollectionConcatInvocation(id=concat_id))
            edges.append((axis_id, "item", concat_id, "first"))
            previous = (concat_id, "collection")
    nodes += [
        MarkedAnyTypeTestInvocation(id="body", marker="b:"),
        CollectInvocation(id="inner_collect"),
        CollectInvocation(id="middle_collect"),
        FixedCollectionTestInvocation(id="condition"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ]
    edges += [
        ("inner", "item", "body", "value"),
        ("body", "value", "inner_collect", "item"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("if", "value", "collect", "item"),
    ]
    if passthrough_between_collects:
        nodes.append(AnyTypeTestInvocation(id="collect_passthrough"))
        edges.append(("inner_collect", "collection", "collect_passthrough", "value"))
        edges.append(("collect_passthrough", "value", "middle_collect", "item"))
    else:
        edges.append(("inner_collect", "collection", "middle_collect", "item"))
    edges.append(("middle_collect", "collection", "if", "true_input"))
    if share_branch_axes:
        nodes.append(MarkedAnyTypeTestInvocation(id="false_copy", marker="f:"))
        edges += [
            ("middle_collect", "collection", "false_copy", "value"),
            ("false_copy", "value", "if", "false_input"),
        ]
    else:
        nodes.append(AnyTypeTestInvocation(id="fallback", value="root"))
        edges.append(("fallback", "value", "if", "false_input"))
    return _graph_from(nodes, edges)


def _separate_collect_branches_graph(
    *, shape: str, unrelated_root_collect: bool, unrelated_root_collect_branch: str | None = None
) -> Graph:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=[[["a", "b"], ["c"]], [["d"]]]),
        IterateInvocation(id="outer"),
        CollectionConcatInvocation(id="middle_source"),
        IterateInvocation(id="middle"),
        CollectionConcatInvocation(id="deep_source"),
        IterateInvocation(id="deep"),
        FixedCollectionTestInvocation(id="condition", value=True),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ]
    edges: list[Any] = [
        ("source", "collection", "outer", "collection"),
        ("outer", "item", "middle_source", "first"),
        ("middle_source", "collection", "middle", "collection"),
        ("middle", "item", "deep_source", "first"),
        ("deep_source", "collection", "deep", "collection"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("if", "value", "collect", "item"),
    ]
    nodes += [MarkedAnyTypeTestInvocation(id="true_body", marker="true:"), CollectInvocation(id="true_collect")]
    edges += [
        ("deep", "item", "true_body", "value"),
        ("true_body", "value", "true_collect", "item"),
    ]
    if not unrelated_root_collect and unrelated_root_collect_branch != "true_input":
        edges.append(("true_collect", "collection", "if", "true_input"))
    if shape == "distinct-inner-axis":
        nodes += [
            CollectionConcatInvocation(id="middle2_source"),
            IterateInvocation(id="middle2"),
            CollectionConcatInvocation(id="deep2_source"),
            IterateInvocation(id="deep2"),
            MarkedAnyTypeTestInvocation(id="false_body", marker="false:"),
            CollectInvocation(id="false_collect"),
        ]
        edges += [
            ("outer", "item", "middle2_source", "first"),
            ("middle2_source", "collection", "middle2", "collection"),
            ("middle2", "item", "deep2_source", "first"),
            ("deep2_source", "collection", "deep2", "collection"),
            ("deep2", "item", "false_body", "value"),
            ("false_body", "value", "false_collect", "item"),
        ]
        false_source = "false_collect"
        if not unrelated_root_collect and unrelated_root_collect_branch != "false_input":
            edges.append((false_source, "collection", "if", "false_input"))
    else:
        nodes += [MarkedAnyTypeTestInvocation(id="false_body", marker="false:"), CollectInvocation(id="false_collect")]
        edges += [
            ("deep", "item", "false_body", "value"),
            ("false_body", "value", "false_collect", "item"),
        ]
        if shape == "asymmetric":
            nodes.append(CollectInvocation(id="false_outer_collect"))
            edges += [
                ("false_collect", "collection", "false_outer_collect", "item"),
            ]
            false_source = "false_outer_collect"
        else:
            false_source = "false_collect"
        if not unrelated_root_collect and unrelated_root_collect_branch != "false_input":
            edges.append((false_source, "collection", "if", "false_input"))
    if unrelated_root_collect or unrelated_root_collect_branch:
        nodes += [
            CollectionConcatInvocation(id="unrelated_source", first=[]),
            IterateInvocation(id="unrelated_iterate"),
            AnyTypeTestInvocation(id="unrelated_body"),
            CollectInvocation(id="unrelated_collect"),
        ]
        edges += [
            ("unrelated_source", "collection", "unrelated_iterate", "collection"),
            ("unrelated_iterate", "item", "unrelated_body", "value"),
            ("unrelated_body", "value", "unrelated_collect", "item"),
        ]
        append_fields = (
            {"true_input", "false_input"}
            if unrelated_root_collect
            else {unrelated_root_collect_branch}
            if unrelated_root_collect_branch
            else set()
        )
        for branch_field, branch_source in (("true_input", "true_collect"), ("false_input", false_source)):
            if branch_field in append_fields:
                append_id = f"{branch_field}_append"
                nodes.append(CollectionConcatInvocation(id=append_id))
                edges += [
                    (branch_source, "collection", append_id, "first"),
                    ("unrelated_collect", "collection", append_id, "second"),
                    (append_id, "collection", "if", branch_field),
                ]
    return _graph_from(nodes, edges)


@pytest.mark.parametrize("unrelated_root_collect", [False, True], ids=["plain", "unrelated-collect"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_if_accepts_separate_collects_retaining_matching_axes(
    unrelated_root_collect: bool, force_compatibility_scheduler: bool
) -> None:
    state = GraphExecutionState(
        graph=_separate_collect_branches_graph(shape="matching", unrelated_root_collect=unrelated_root_collect)
    )
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {
        (0,): [["true:a", "true:b"], ["true:c"]],
        (1,): [["true:d"]],
    }
    assert trace.count("if") == 3
    assert any(source_id == "false_body" for source_id in trace)


@pytest.mark.parametrize("unrelated_root_collect_branch", ["true_input", "false_input"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_if_accepts_matching_collect_axes_with_one_sided_unrelated_root_collect(
    unrelated_root_collect_branch: str, force_compatibility_scheduler: bool
) -> None:
    state = GraphExecutionState(
        graph=_separate_collect_branches_graph(
            shape="matching", unrelated_root_collect=False, unrelated_root_collect_branch=unrelated_root_collect_branch
        )
    )
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {
        (0,): [["true:a", "true:b"], ["true:c"]],
        (1,): [["true:d"]],
    }
    assert trace.count("if") == 3
    assert "unrelated_body" not in trace


@pytest.mark.parametrize("shape", ["asymmetric", "distinct-inner-axis"], ids=["O-M-vs-O", "O-M-vs-O-M2"])
@pytest.mark.parametrize("unrelated_root_collect", [False, True], ids=["plain", "unrelated-collect"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_if_rejects_separate_collects_with_different_axes_before_invocation(
    shape: str, unrelated_root_collect: bool, force_compatibility_scheduler: bool
) -> None:
    state = GraphExecutionState(
        graph=_separate_collect_branches_graph(shape=shape, unrelated_root_collect=unrelated_root_collect)
    )
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    with pytest.raises(graph_if_runtime.UnsupportedIfIterationAxesError):
        state.next()
    assert state.executed_history == []


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
@pytest.mark.parametrize(
    ("source_values", "expected", "if_count"),
    [([[]], {(0,): []}, 0), ([[], []], {(0,): [], (1,): []}, 0), ([[[]], [[]]], {(0,): [[[]]], (1,): [[[]]]}, 2)],
    ids=["empty-outer", "empty-outer-frames", "empty-deep-groups"],
)
def test_shared_collect_chain_completes_empty_groups(
    force_compatibility_scheduler: bool, source_values: list[Any], expected: dict[tuple[int, ...], Any], if_count: int
) -> None:
    state = GraphExecutionState(
        graph=_outer_condition_with_two_collects_graph(share_branch_axes=True, source_values=source_values)
    )
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == expected
    assert trace.count("if") == if_count
    assert trace.count("false_copy") == if_count


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_if_branch_frame_axes_handles_long_passthrough_chain(force_compatibility_scheduler: bool) -> None:
    nodes: list[Any] = [CollectionConcatInvocation(id="source", first=["x"]), IterateInvocation(id="iterate")]
    edges: list[Any] = [("source", "collection", "iterate", "collection")]
    previous = ("iterate", "item")
    for index in range(1000):
        node_id = f"pass{index}"
        nodes.append(AnyTypeTestInvocation(id=node_id))
        edges.append((*previous, node_id, "value"))
        previous = (node_id, "value")
    nodes += [
        FixedCollectionTestInvocation(id="condition", value=True),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ]
    edges += [
        ("iterate", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        (*previous, "if", "true_input"),
        ("if", "value", "collect", "item"),
    ]
    state = GraphExecutionState(graph=_graph_from(nodes, edges))
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["x"]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_per_item_if_rejects_asymmetric_collect_chain_before_invocation(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_outer_condition_with_two_collects_graph(share_branch_axes=False))
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    with pytest.raises(graph_if_runtime.UnsupportedIfIterationAxesError, match="deeper open iterator axes"):
        state.next()
    assert state.executed_history == []


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_per_item_if_accepts_shared_collect_chain_axes_and_completes(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_outer_condition_with_two_collects_graph(share_branch_axes=True))
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {
        (0,): [[["b:a"], ["b:b"]], [["b:c"]]],
        (1,): [],
        (2,): [[["b:d", "b:e"]]],
    }
    assert trace.count("if") == 3
    assert trace.count("false_copy") == 4


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_per_item_if_preserves_collect_axes_through_passthrough_and_completes(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(
        graph=_outer_condition_with_two_collects_graph(share_branch_axes=True, passthrough_between_collects=True)
    )
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {
        (0,): [[["b:a"], ["b:b"]], [["b:c"]]],
        (1,): [],
        (2,): [[["b:d", "b:e"]]],
    }
    assert trace.count("if") == 3
    assert trace.count("false_copy") == 4


def _reopen_of_a_cross_product_graph(swap_add_inputs: bool, condition: bool = False) -> Graph:
    """A literal If chooses between an Iterate reopening a Collect over two crossed axes and the crossed inner axis."""
    first_axis, second_axis = ("right", "left") if swap_add_inputs else ("left", "right")
    return _graph_from(
        [
            CollectionConcatInvocation(id="left_src", first=[1, 2]),
            IterateInvocation(id="left"),
            CollectionConcatInvocation(id="right_src", first=[10, 20, 30]),
            IterateInvocation(id="right"),
            AddInvocation(id="add"),
            CollectInvocation(id="closing_collect"),
            IterateInvocation(id="reopened"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=condition),
            CollectInvocation(id="collect"),
        ],
        [
            ("left_src", "collection", "left", "collection"),
            ("right_src", "collection", "right", "collection"),
            (first_axis, "item", "add", "a"),
            (second_axis, "item", "add", "b"),
            ("add", "value", "closing_collect", "item"),
            ("closing_collect", "collection", "reopened", "collection"),
            ("reopened", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            (second_axis, "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )


def _reopen_of_a_different_closed_axis_graph() -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="closed_src", first=["z1", "z2", "z3"]),
            IterateInvocation(id="closed"),
            CollectInvocation(id="closing_collect"),
            IterateInvocation(id="reopened"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            CollectionConcatInvocation(id="other_src", first=["u1", "u2"]),
            IterateInvocation(id="other"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("closed_src", "collection", "closed", "collection"),
            ("closed", "item", "closing_collect", "item"),
            ("closing_collect", "collection", "reopened", "collection"),
            ("reopened", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("other_src", "collection", "other", "collection"),
            ("other", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )


def _for_output_connected_to_selected_axis_graph(selected_is_downstream: bool) -> Graph:
    """A For's final output on the unselected branch, under an axis connected to the selected one by a reopen."""
    upstream_ids = ("upstream_src", "upstream")
    downstream_ids = ("downstream_src", "downstream")
    for_parent = upstream_ids[1] if selected_is_downstream else downstream_ids[1]
    selected_axis = downstream_ids[1] if selected_is_downstream else upstream_ids[1]
    return _graph_from(
        [
            CollectionConcatInvocation(id="upstream_src", first=[["a0", "a1"], ["a2"]]),
            IterateInvocation(id="upstream"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            CollectInvocation(id="closing_collect"),
            CollectionConcatInvocation(id="downstream_src", second=[["x"]]),
            IterateInvocation(id="downstream"),
            FixedCollectionTestInvocation(id="for_items"),
            ForInvocation(id="for"),
            ForReturnInvocation(id="return"),
            MarkedAnyTypeTestInvocation(id="selected_value", marker="s:"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("upstream_src", "collection", "upstream", "collection"),
            ("upstream", "item", "body", "value"),
            ("body", "value", "closing_collect", "item"),
            ("closing_collect", "collection", "downstream_src", "first"),
            ("downstream_src", "collection", "downstream", "collection"),
            (for_parent, "item", "for_items", "value"),
            ("for_items", "collection", "for", "collection"),
            ("for", "item", "return", "output"),
            create_loop_linkage("for", "return"),
            ("for", "output_collection", "if", "false_input"),
            (selected_axis, "item", "selected_value", "value"),
            ("selected_value", "value", "if", "true_input"),
            ("if", "value", "collect", "item"),
        ],
    )


@pytest.mark.parametrize(
    ("selected_is_downstream", "expected"),
    [
        (True, ["s:b:['a0', 'a1']", "s:b:['a2']", "s:['x']"]),
        (False, ["s:['a0', 'a1']", "s:['a2']"]),
    ],
    ids=["selects-reopened-axis", "selects-closed-axis"],
)
def test_literal_if_ignores_unselected_for_output_under_an_axis_connected_to_the_selected_one(
    selected_is_downstream: bool, expected: list[str]
) -> None:
    """An unselected For final output adds no frames even when its axis feeds, or is fed by, the selected axis."""
    _trace, state = _run_to_completion(_for_output_connected_to_selected_axis_graph(selected_is_downstream))

    assert _source_values(state, "collect") == {(): expected}


@pytest.mark.parametrize("condition_from_branch", [False, True], ids=["literal", "condition-from-branch"])
def test_if_over_cross_product_carried_by_its_deciding_input_completes(condition_from_branch: bool) -> None:
    """Unrelated axes combined by one input are that input's own frames, so the If keeps the cross product."""
    _trace, state = _run_to_completion(_cross_product_branch_graph(True, condition_from_branch))

    assert _source_values(state, "collect") == {(0,): [11, 21, 31], (1,): [12, 22, 32]}


def test_literal_if_selecting_axis_reopened_directly_from_a_collect_pairs_frames() -> None:
    """An Iterate fed straight from the Collect that closed the other axis has its length, so frames pair by index."""
    _trace, state = _run_to_completion(_collect_then_reopen_graph(True))

    assert _source_values(state, "collect") == {(0,): ["t:b:a1"], (1,): ["t:b:a2"]}


def test_literal_if_selecting_axis_reopened_through_two_collects_pairs_frames() -> None:
    """A chain of direct reopens keeps the first axis's length, so the last reopened axis pairs with it."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=["a1", "a2", "a3"]),
            IterateInvocation(id="first"),
            MarkedAnyTypeTestInvocation(id="first_body", marker="b:"),
            CollectInvocation(id="first_collect"),
            IterateInvocation(id="middle"),
            MarkedAnyTypeTestInvocation(id="middle_body", marker="c:"),
            CollectInvocation(id="middle_collect"),
            IterateInvocation(id="last"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "first", "collection"),
            ("first", "item", "first_body", "value"),
            ("first_body", "value", "first_collect", "item"),
            ("first_collect", "collection", "middle", "collection"),
            ("middle", "item", "middle_body", "value"),
            ("middle_body", "value", "middle_collect", "item"),
            ("middle_collect", "collection", "last", "collection"),
            ("last", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("first", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    _trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect") == {(0,): ["t:c:b:a1"], (1,): ["t:c:b:a2"], (2,): ["t:c:b:a3"]}


def test_literal_if_selecting_axis_reopened_from_nested_collects_pairs_with_the_outer_axis() -> None:
    """Each Collect in a chain closes one more axis, so the last one gathers one item per outermost frame."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="outer_src", first=[[["a"], ["b"]], [["c", "d"]]]),
            IterateInvocation(id="outer"),
            CollectionConcatInvocation(id="middle_src"),
            IterateInvocation(id="middle"),
            CollectionConcatInvocation(id="inner_src"),
            IterateInvocation(id="inner"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            CollectInvocation(id="inner_collect"),
            CollectInvocation(id="middle_collect"),
            CollectInvocation(id="outer_collect"),
            IterateInvocation(id="reopened"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("outer_src", "collection", "outer", "collection"),
            ("outer", "item", "middle_src", "first"),
            ("middle_src", "collection", "middle", "collection"),
            ("middle", "item", "inner_src", "first"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "body", "value"),
            ("body", "value", "inner_collect", "item"),
            ("inner_collect", "collection", "middle_collect", "item"),
            ("middle_collect", "collection", "outer_collect", "item"),
            ("outer_collect", "collection", "reopened", "collection"),
            ("reopened", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("outer", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    _trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect") == {
        (0,): ["t:[['b:a'], ['b:b']]"],
        (1,): ["t:[['b:c', 'b:d']]"],
    }


def test_literal_if_selecting_axis_nested_under_a_reopened_axis_pairs_frames() -> None:
    """An Iterate nested under a direct reopen runs in the reopened frames, which pair with the closed axis."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["x1", "x2"], ["y1"]]),
            IterateInvocation(id="first"),
            AnyTypeTestInvocation(id="body"),
            CollectInvocation(id="closing_collect"),
            IterateInvocation(id="reopened"),
            CollectionConcatInvocation(id="nested_src"),
            IterateInvocation(id="nested"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "first", "collection"),
            ("first", "item", "body", "value"),
            ("body", "value", "closing_collect", "item"),
            ("closing_collect", "collection", "reopened", "collection"),
            ("reopened", "item", "nested_src", "first"),
            ("nested_src", "collection", "nested", "collection"),
            ("nested", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("first", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    _trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect") == {(0, 0): ["t:x1"], (0, 1): ["t:x2"], (1, 0): ["t:y1"]}


def test_literal_if_selecting_axis_reopened_within_kept_outer_frames_pairs_both_axes() -> None:
    """A Collect closing an inner axis keeps the outer one; its reopening pairs with the inner axis per outer frame."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="outer_src", first=[["a1", "a2"], ["b1"]]),
            IterateInvocation(id="outer"),
            CollectionConcatInvocation(id="inner_src"),
            IterateInvocation(id="inner"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            CollectInvocation(id="closing_collect"),
            IterateInvocation(id="reopened"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("outer_src", "collection", "outer", "collection"),
            ("outer", "item", "inner_src", "first"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "body", "value"),
            ("body", "value", "closing_collect", "item"),
            ("closing_collect", "collection", "reopened", "collection"),
            ("reopened", "item", "true_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("inner", "item", "false_value", "value"),
            ("false_value", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )
    _trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect") == {(0, 0): ["t:b:a1"], (0, 1): ["t:b:a2"], (1, 0): ["t:b:b1"]}


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (False, {(0,): [["a0", "a1"]], (1,): [["a2"]]}),
        (True, {(0,): [["b0"]], (1,): [["b1"]], (2,): [["b2"]]}),
    ],
    ids=["selects-a", "selects-b"],
)
def test_literal_if_collect_groups_selected_for_final_by_parent_frame(
    condition: bool, expected: dict[tuple[int, ...], list[list[str]]]
) -> None:
    """The selected For final closes its own axis while the parent Iterate frame stays open."""
    nodes: list[Any] = [IfInvocation(id="if", condition=condition), CollectInvocation(id="collect")]
    edges: list[Any] = [("if", "value", "collect", "item")]
    for prefix, values, branch in (
        ("a", [["a0", "a1"], ["a2"]], "false_input"),
        ("b", [["b0"], ["b1"], ["b2"]], "true_input"),
    ):
        nodes += [
            CollectionConcatInvocation(id=f"{prefix}_src", first=values),
            IterateInvocation(id=f"{prefix}_iter"),
            ForInvocation(id=f"{prefix}_for"),
            ForReturnInvocation(id=f"{prefix}_return"),
        ]
        edges += [
            (f"{prefix}_src", "collection", f"{prefix}_iter", "collection"),
            (f"{prefix}_iter", "item", f"{prefix}_for", "collection"),
            (f"{prefix}_for", "item", f"{prefix}_return", "output"),
            create_loop_linkage(f"{prefix}_for", f"{prefix}_return"),
            (f"{prefix}_for", "output_collection", "if", branch),
        ]
    _trace, state = _run_to_completion(_graph_from(nodes, edges))

    assert _source_values(state, "collect") == expected


@pytest.mark.parametrize("condition_source", ["literal", "computed"], ids=["literal", "computed"])
@pytest.mark.parametrize("condition", [True, False], ids=["true", "false"])
@pytest.mark.parametrize("unselected_values", [[], [["u", "v"]]], ids=["empty-unselected", "non-empty-unselected"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["default", "compatibility"])
def test_root_if_selection_runs_unselected_for_when_axis_has_items(
    condition_source: str, condition: bool, unselected_values: list[Any], force_compatibility_scheduler: bool
) -> None:
    root_branch, for_branch = ("true_input", "false_input") if condition else ("false_input", "true_input")
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=unselected_values),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        ForReturnInvocation(id="return"),
        AnyTypeTestInvocation(id="root", value="root"),
        IfInvocation(id="if", **({"condition": condition} if condition_source == "literal" else {})),
        CollectInvocation(id="collect"),
    ]
    edges: list[Any] = [
        ("source", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "return", "output"),
        create_loop_linkage("for", "return"),
        ("root", "value", "if", root_branch),
        ("for", "output_collection", "if", for_branch),
        ("if", "value", "collect", "item"),
    ]
    if condition_source == "computed":
        nodes.append(FixedCollectionTestInvocation(id="condition", value=condition))
        edges.append(("condition", "condition", "if", "condition"))
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert not state.has_error(), state.errors
    assert state.is_complete(), f"graph stalled after {trace}"
    assert _source_values(state, "collect") == {(): ["root"]}
    assert trace.count("if") == 1
    if unselected_values:
        assert {"for", "return"} <= set(trace)
    else:
        assert not {"for", "return"} & set(trace)


@pytest.mark.parametrize("condition", [True, False])
def test_root_condition_if_broadcasts_over_nested_axes_both_branches_share(condition: bool) -> None:
    """A root-frame condition selects between branches that run in the same nested frames, once per inner item."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["p", "q"], ["r"]]),
            IterateInvocation(id="outer"),
            CollectionConcatInvocation(id="inner_src", first=[]),
            IterateInvocation(id="inner"),
            MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
            MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
            FixedCollectionTestInvocation(id="condition", value=condition),
            IfInvocation(id="if"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "outer", "collection"),
            ("outer", "item", "inner_src", "first"),
            ("inner_src", "collection", "inner", "collection"),
            ("inner", "item", "true_value", "value"),
            ("inner", "item", "false_value", "value"),
            ("true_value", "value", "if", "true_input"),
            ("false_value", "value", "if", "false_input"),
            ("condition", "condition", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )

    _trace, state = _run_to_completion(graph)

    marker = "t:" if condition else "f:"
    assert _source_values(state, "collect") == {(0,): [f"{marker}p", f"{marker}q"], (1,): [f"{marker}r"]}


def _shared_nested_axes_graph(data: list[Any], levels: int, condition_on_outer: bool) -> Graph:
    """Both branches read the innermost of ``levels`` nested Iterates; the condition is root or per outer item."""
    axis_ids = ["outer", "middle", "inner"] if levels == 3 else ["outer", "inner"]
    nodes: list[Any] = [CollectionConcatInvocation(id="src", first=data), IterateInvocation(id=axis_ids[0])]
    edges: list[Any] = [("src", "collection", axis_ids[0], "collection")]
    for parent_id, axis_id in itertools.pairwise(axis_ids):
        nodes += [CollectionConcatInvocation(id=f"{axis_id}_src", first=[]), IterateInvocation(id=axis_id)]
        edges += [
            (parent_id, "item", f"{axis_id}_src", "first"),
            (f"{axis_id}_src", "collection", axis_id, "collection"),
        ]
    nodes += [
        MarkedAnyTypeTestInvocation(id="true_value", marker="t:"),
        MarkedAnyTypeTestInvocation(id="false_value", marker="f:"),
        FixedCollectionTestInvocation(id="condition", value=True),
        IfInvocation(id="if"),
    ]
    edges += [
        (axis_ids[-1], "item", "true_value", "value"),
        (axis_ids[-1], "item", "false_value", "value"),
        ("true_value", "value", "if", "true_input"),
        ("false_value", "value", "if", "false_input"),
        ("condition", "condition", "if", "condition"),
    ]
    if condition_on_outer:
        edges.append((axis_ids[0], "item", "condition", "value"))
    previous = ("if", "value")
    for index in range(levels):
        nodes.append(CollectInvocation(id=f"collect{index}"))
        edges.append((*previous, f"collect{index}", "item"))
        previous = (f"collect{index}", "collection")
    return _graph_from(nodes, edges)


def test_per_item_condition_if_over_three_shared_nested_axes_completes() -> None:
    """A per-outer-item condition broadcasts over two deeper shared axes, and no Collect closes before the If runs."""
    graph = _shared_nested_axes_graph([[["p", "q"], ["r"]], [["s"]]], levels=3, condition_on_outer=True)

    trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect2") == {(): [[["t:p", "t:q"], ["t:r"]], [["t:s"]]]}
    assert trace.index("collect0") > max(index for index, source_id in enumerate(trace) if source_id == "if")


@pytest.mark.parametrize(
    ("data", "levels", "expected"),
    [
        pytest.param([[], []], 2, {(): [[], []]}, id="two-levels"),
        pytest.param([[[], []], [[]]], 3, {(): [[[], []], [[]]]}, id="three-levels"),
    ],
)
def test_root_condition_if_over_shared_nested_axes_with_empty_innermost_iterate_has_no_frames(
    data: list[Any], levels: int, expected: dict[tuple[int, ...], Any]
) -> None:
    """An innermost shared Iterate empty in every frame leaves a root-conditioned If no frames, as a literal one has."""
    trace, state = _run_to_completion(_shared_nested_axes_graph(data, levels=levels, condition_on_outer=False))

    assert _source_values(state, f"collect{levels - 1}") == expected
    assert "if" not in trace


def test_literal_if_selecting_for_output_under_empty_iterate_has_no_frames() -> None:
    """An Iterate with no items that a selected branch For runs under leaves the If no executions."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[]),
            IterateInvocation(id="iterate"),
            ForInvocation(id="for"),
            MarkedAnyTypeTestInvocation(id="body", marker="b:"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="mid"),
            AnyTypeTestInvocation(id="fallback", value="fb"),
            IfInvocation(id="if", condition=True),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "iterate", "collection"),
            ("iterate", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "mid", "value"),
            ("mid", "value", "if", "true_input"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "collect", "item"),
        ],
    )

    trace, state = _run_to_completion(graph)

    assert _source_values(state, "collect") == {(): []}
    assert "if" not in trace and "fallback" not in trace


@pytest.mark.parametrize("fail_unselected", [False, True], ids=["succeeds", "unselected-fails"])
def test_per_item_if_gates_branch_for_together_with_the_for_nested_in_its_body(fail_unselected: bool) -> None:
    """Eager branch execution brings a nested For along after its frame-local condition resolves."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="outer_source", first=["", "x"]),
            IterateInvocation(id="outer_iterate"),
            FixedCollectionTestInvocation(id="items"),
            ForInvocation(id="for"),
            FixedCollectionTestInvocation(id="mk"),
            ForInvocation(id="ifor"),
            AnyTypeTestInvocation(id="ibody"),
            ForReturnInvocation(id="ireturn"),
            ForReturnInvocation(id="return"),
            CollectInvocation(id="branch_collect"),
            AnyTypeTestInvocation(id="fallback", value="fallback"),
            IfInvocation(id="if"),
            AnyTypeTestInvocation(id="sink"),
        ],
        [
            ("outer_source", "collection", "outer_iterate", "collection"),
            ("outer_iterate", "item", "items", "value"),
            ("items", "condition", "if", "condition"),
            ("items", "collection", "for", "collection"),
            ("for", "item", "mk", "value"),
            ("mk", "collection", "ifor", "collection"),
            ("ifor", "item", "ibody", "value"),
            ("ibody", "value", "ireturn", "output"),
            create_loop_linkage("ifor", "ireturn"),
            ("ifor", "output_collection", "return", "output"),
            create_loop_linkage("for", "return"),
            ("for", "output_collection", "branch_collect", "item"),
            ("branch_collect", "collection", "if", "true_input"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "sink", "value"),
        ],
    )
    gated_sources = {"for", "mk", "ifor", "ibody", "ireturn", "return", "branch_collect"}

    state = GraphExecutionState(graph=graph)
    trace: list[tuple[str, tuple[int, ...]]] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        iteration_path = state._get_iteration_path(node.id)
        trace.append((source_id, iteration_path))
        if fail_unselected and source_id in gated_sources and iteration_path[:1] == (0,):
            state.set_node_error(node.id, f"{source_id} ran for an unselected item")
            continue
        state.complete(node.id, node.invoke(Mock()))

    if fail_unselected:
        assert state.has_error(), state.errors
        assert any("ran for an unselected item" in error for error in state.errors.values())
        return
    assert not state.has_error(), state.errors
    assert state.is_complete(), f"execution stalled after {trace}"
    assert [entry for entry in trace if entry[0] in gated_sources and entry[1][:1] == (0,)]
    assert _source_values(state, "sink") == {(0,): "fallback", (1,): [[[0, 1], [0, 1]]]}


@pytest.mark.parametrize(
    ("build_graph", "message"),
    [
        pytest.param(
            lambda: _unrelated_open_branches_graph(True, False),
            "unrelated open iterator axes",
            id="unrelated-literal-T",
        ),
        pytest.param(
            lambda: _unrelated_open_branches_graph(False, False),
            "unrelated open iterator axes",
            id="unrelated-literal-F",
        ),
        pytest.param(
            lambda: _unrelated_open_branches_graph(True, True),
            "unrelated open iterator axes",
            id="unrelated-computed-T",
        ),
        pytest.param(
            lambda: _unrelated_open_branches_graph(False, True),
            "unrelated open iterator axes",
            id="unrelated-computed-F",
        ),
        pytest.param(
            lambda: _root_condition_with_deeper_axis_on_one_branch_graph([[], ["p", "q"]]),
            "different deeper open iterator axes",
            id="root-condition-partly-empty-deeper-axis",
        ),
        pytest.param(
            lambda: _root_condition_with_deeper_axis_on_one_branch_graph([["p"], ["q", "r"]]),
            "different deeper open iterator axes",
            id="root-condition-deeper-axis",
        ),
        pytest.param(
            _per_item_condition_with_deeper_collect_branch_graph,
            "deeper open iterator axes kept by a Collect",
            id="per-item-condition-deeper-collect",
        ),
        pytest.param(
            _per_item_condition_with_deeper_for_output_collect_branch_graph,
            "deeper open iterator axes kept by a Collect",
            id="per-item-condition-deeper-for-output-collect",
        ),
        pytest.param(
            lambda: _cross_product_branch_graph(condition=False),
            "unrelated open iterator axes",
            id="literal-root-value-over-cross-product",
        ),
        pytest.param(
            _per_item_condition_with_collect_of_collects_branch_graph,
            "deeper open iterator axes kept by a Collect",
            id="per-item-condition-deeper-collect-beside-collect-of-collects",
        ),
        pytest.param(
            lambda: _collect_then_reopen_graph(condition=False, extra_items=("x",)),
            "unrelated open iterator axes",
            id="literal-selects-axis-a-collect-closed-before-the-other",
        ),
        pytest.param(
            lambda: _collect_then_reopen_graph(condition=True, extra_items=("x",)),
            "unrelated open iterator axes",
            id="literal-selects-axis-reopened-through-a-node-after-the-collect",
        ),
        pytest.param(
            lambda: _collect_then_reopen_graph(condition=True, appended_items=("x",)),
            "unrelated open iterator axes",
            id="literal-selects-axis-reopened-from-a-collect-that-appends-items",
        ),
        pytest.param(
            _collect_with_literal_items_then_reopen_graph,
            "unrelated open iterator axes",
            id="literal-selects-axis-reopened-from-a-collect-with-literal-items",
        ),
        pytest.param(
            lambda: _collect_then_reopen_graph(condition=False),
            "unrelated open iterator axes",
            id="literal-selects-axis-an-iterate-reopens",
        ),
        pytest.param(
            lambda: _reopen_of_a_cross_product_graph(swap_add_inputs=False),
            "unrelated open iterator axes",
            id="literal-selects-closed-axis-of-a-reopened-cross-product",
        ),
        pytest.param(
            lambda: _reopen_of_a_cross_product_graph(swap_add_inputs=True),
            "unrelated open iterator axes",
            id="literal-selects-closed-axis-of-a-reopened-swapped-cross-product",
        ),
        pytest.param(
            lambda: _reopen_of_a_cross_product_graph(swap_add_inputs=True, condition=True),
            "unrelated open iterator axes",
            id="literal-selects-axis-reopening-a-cross-product",
        ),
        pytest.param(
            lambda: _collect_of_collect_reopen_graph([["a"], [], ["b", "c"]], "member"),
            "unrelated open iterator axes",
            id="literal-selects-collect-of-collects-reopening-over-the-inner-axis",
        ),
        pytest.param(
            lambda: _collect_of_collect_reopen_graph([["a"], ["b", "c"]], "group", extra_collect=True),
            "unrelated open iterator axes",
            id="literal-selects-reopening-of-more-collects-than-axes",
        ),
        *(
            pytest.param(
                lambda unselected_axis=unselected_axis: _collect_of_collect_reopen_graph(
                    [["a"], ["b", "c"]], unselected_axis, extra_collect=True, append_unrelated_axis=True
                ),
                "unrelated open iterator axes",
                id=f"literal-selects-reopening-of-collects-keeping-unrelated-axes-over-{unselected_axis}",
            )
            for unselected_axis in ("group", "appended")
        ),
        pytest.param(
            _reopen_of_a_different_closed_axis_graph,
            "unrelated open iterator axes",
            id="literal-selects-axis-reopening-a-different-closed-axis",
        ),
    ],
)
def test_if_without_one_nested_chain_of_frames_is_rejected_before_any_node_runs(
    build_graph: Callable[[], Graph], message: str
) -> None:
    """An If runs once per frame of a single chain of nested open axes; other frame sets fail before running."""
    state = GraphExecutionState(graph=build_graph())

    with pytest.raises(graph_if_runtime.UnsupportedIfIterationAxesError, match=message):
        _run(state)
    assert state.executed_history == []


@pytest.mark.parametrize("fail_unselected", [False, True], ids=["succeeds", "unselected-fails"])
def test_per_item_if_keeps_shared_for_running_but_gates_its_branch_collect(fail_unselected: bool) -> None:
    """A shared For and its branch Collect both run after each frame-local gate resolves."""
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="outer_source", first=["", "x"]),
            IterateInvocation(id="outer_iterate"),
            FixedCollectionTestInvocation(id="items"),
            ForInvocation(id="for"),
            AnyTypeTestInvocation(id="body"),
            ForReturnInvocation(id="return"),
            CollectInvocation(id="collect"),
            CollectInvocation(id="other_collect"),
            AnyTypeTestInvocation(id="side_sink"),
            AnyTypeTestInvocation(id="fallback", value="fallback"),
            IfInvocation(id="if"),
            AnyTypeTestInvocation(id="sink"),
        ],
        [
            ("outer_source", "collection", "outer_iterate", "collection"),
            ("outer_iterate", "item", "items", "value"),
            ("items", "condition", "if", "condition"),
            ("items", "collection", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "return", "output"),
            create_loop_linkage("for", "return"),
            ("for", "output_collection", "collect", "item"),
            ("collect", "collection", "if", "true_input"),
            ("for", "output_collection", "other_collect", "item"),
            ("other_collect", "collection", "side_sink", "value"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "sink", "value"),
        ],
    )

    state = GraphExecutionState(graph=graph)
    trace: list[tuple[str, tuple[int, ...]]] = []
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        iteration_path = state._get_iteration_path(node.id)
        trace.append((source_id, iteration_path))
        if fail_unselected and source_id == "collect" and iteration_path[:1] == (0,):
            state.set_node_error(node.id, "collect ran for an unselected item")
            continue
        state.complete(node.id, node.invoke(Mock()))

    if fail_unselected:
        assert state.has_error(), state.errors
        assert any("collect ran for an unselected item" in error for error in state.errors.values())
        return
    assert not state.has_error(), state.errors
    assert state.is_complete(), f"execution stalled after {trace}"
    assert ("collect", (0,)) in trace
    assert _source_values(state, "sink") == {(0,): "fallback", (1,): [[0, 1]]}
    assert _source_values(state, "side_sink") == {(0,): [[0, 1]], (1,): [[0, 1]]}


def _shared_outer_iterate_branch_graph(condition: bool) -> Graph:
    """The outer frame reaches the If only through the deferred branch, so the If cannot see it yet."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=["x", "y"]))
    graph.add_node(IterateInvocation(id="outer_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="side"))
    graph.add_node(FixedCollectionTestInvocation(id="inner_source"))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value=["fallback"]))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("outer_source", "collection", "outer_iterate", "collection"))
    graph.add_edge(create_edge("outer_iterate", "item", "side", "value"))
    graph.add_edge(create_edge("outer_iterate", "item", "inner_source", "value"))
    graph.add_edge(create_edge("inner_source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "body", "value"))
    graph.add_edge(create_edge("body", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    return graph


def _sibling_iterates_branch_graph(condition: bool) -> Graph:
    """The Collect closes only one of two sibling frames, so the If inherits the other."""
    graph = Graph()
    graph.add_node(FixedCollectionTestInvocation(id="left_source"))
    graph.add_node(FixedCollectionTestInvocation(id="right_source"))
    graph.add_node(IterateInvocation(id="left_iterate"))
    graph.add_node(IterateInvocation(id="right_iterate"))
    graph.add_node(AddInvocation(id="body"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value=["fallback"]))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_edge(create_edge("left_source", "collection", "left_iterate", "collection"))
    graph.add_edge(create_edge("right_source", "collection", "right_iterate", "collection"))
    graph.add_edge(create_edge("left_iterate", "item", "body", "a"))
    graph.add_edge(create_edge("right_iterate", "item", "body", "b"))
    graph.add_edge(create_edge("body", "value", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "if", "true_input"))
    graph.add_edge(create_edge("fallback", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    return graph


@pytest.mark.parametrize(
    "build_graph",
    [_shared_outer_iterate_branch_graph, _sibling_iterates_branch_graph],
    ids=["outer-frame-through-branch", "sibling-frame-left-open"],
)
def test_literal_if_rejecting_collect_branch_that_keeps_a_frame_open_runs_once(
    build_graph: Callable[[bool], Graph],
) -> None:
    """Eagerly admitting a private rejected Collect branch still preserves the selected root result."""
    graph = build_graph(False)
    graph.validate_self()

    trace, state = _run(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    assert [
        (state._get_iteration_path(exec_id), state.results[exec_id].value)
        for exec_id in state._prepared_registry().get_prepared_ids("sink")
    ] == [((), ["fallback"])]
    assert "body" in trace


@pytest.mark.parametrize(
    ("condition", "expected_paths", "expected_values"),
    [
        pytest.param(True, {(0,), (1,)}, [0, 1], id="selects-item-branch"),
        pytest.param(False, {(0,), (1,)}, ["root-value", "root-value"], id="selects-root-branch"),
    ],
)
def test_root_condition_if_keeps_branch_iterate_cardinality(
    condition: bool, expected_paths: set[tuple[int, ...]], expected_values: list[int | str]
) -> None:
    """A root-frame condition is read by one If execution per item of the Iterate open on a branch."""
    graph = Graph()
    graph.add_node(FixedCollectionTestInvocation(id="source", value=True))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="condition", value=condition))
    graph.add_node(AnyTypeTestInvocation(id="root_branch", value="root-value"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("condition", "condition", "if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "if", "true_input"))
    graph.add_edge(create_edge("root_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))
    graph.validate_self()

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    if_paths = {state._get_iteration_path(exec_id) for exec_id in state._prepared_registry().get_prepared_ids("if")}
    assert if_paths == expected_paths
    collect_id = next(iter(state._prepared_registry().get_prepared_ids("collect")))
    assert state.results[collect_id].collection == expected_values


def test_literal_if_selecting_empty_iterate_branch_produces_no_values() -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="root_branch", value="root-value"))
    graph.add_node(IfInvocation(id="if", condition=True))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "if", "true_input"))
    graph.add_edge(create_edge("root_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))
    graph.validate_self()

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    assert "root_branch" not in trace
    assert not state._prepared_registry().get_prepared_ids("if")
    collect_id = next(iter(state._prepared_registry().get_prepared_ids("collect")))
    assert state.results[collect_id].collection == []


def test_node_after_literal_if_selecting_root_branch_keeps_iterate_cardinality() -> None:
    """A literal If selecting a root value still runs once per item of the Iterate open on its other branch."""
    graph = Graph()
    graph.add_node(FixedCollectionTestInvocation(id="source", value=True))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="root_branch", value="root-value"))
    graph.add_node(IfInvocation(id="if", condition=False))
    graph.add_node(AnyTypeTestInvocation(id="sink"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "if", "true_input"))
    graph.add_edge(create_edge("root_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "value"))
    graph.add_edge(create_edge("sink", "value", "collect", "item"))
    graph.validate_self()

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    collect_id = next(iter(state._prepared_registry().get_prepared_ids("collect")))
    assert state.results[collect_id].collection == ["root-value", "root-value"]


def test_computed_condition_selecting_empty_iterate_branch_produces_no_values() -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="condition", value=True))
    graph.add_node(AnyTypeTestInvocation(id="root_branch", value="root-value"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("condition", "condition", "if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "if", "true_input"))
    graph.add_edge(create_edge("root_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))
    graph.validate_self()

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    assert "root_branch" not in trace
    collect_id = next(iter(state._prepared_registry().get_prepared_ids("collect")))
    assert state.results[collect_id].collection == []


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("checkpoint", [False, True], ids=["fresh", "checkpoint"])
def test_empty_iterate_for_output_to_computed_if_closes_collect(
    force_compatibility_scheduler: bool, checkpoint: bool
) -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[]),
        IterateInvocation(id="iterate"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="body"),
        ForReturnInvocation(id="return"),
        AnyTypeTestInvocation(id="passthrough"),
        FixedCollectionTestInvocation(id="condition", value=True),
        BooleanInvocation(id="fallback", value=False),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("source", "collection", "iterate", "collection"),
        ("iterate", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "return", "output"),
        ("for", "output_collection", "passthrough", "value"),
        ("passthrough", "value", "if", "true_input"),
        ("condition", "condition", "if", "condition"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    graph.add_edge(create_loop_linkage("for", "return"))

    fresh_trace, fresh_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )
    if checkpoint:
        partial_trace, partial_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after_source="condition",
        )
        assert not partial_state.is_complete()
        resumed_trace, state = _run_graph_with_effects(
            load_execution_state(dump_execution_state(partial_state)),
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        trace = partial_trace + resumed_trace
        assert trace == fresh_trace
    else:
        state = fresh_state
        trace = fresh_trace

    assert state.is_complete(), (
        f"execution stalled after {trace}; history={state.executed_history}; "
        f"prepared={state.prepared_source_mapping}; pending_if={state._pending_if_exec_nodes}; "
        f"indegree={state.indegree}"
    )
    assert not state.has_error(), state.errors
    assert not {"for", "body", "passthrough", "if", "fallback"} & set(trace)
    collect_results = {
        state._get_iteration_path(exec_id): state.results[exec_id].collection
        for exec_id in state.source_prepared_mapping["collect"]
    }
    assert collect_results == {(): []}
    if checkpoint:
        assert _state_projection(state) == _state_projection(fresh_state)


@pytest.mark.parametrize(
    ("conditions", "expected_values"),
    [
        pytest.param([True, False], ["inner:True", "outer-false"], id="first-nested"),
        pytest.param([False, True], ["outer-false", "inner:True"], id="second-nested"),
    ],
)
def test_per_item_if_selecting_per_item_nested_if_keeps_every_item(
    conditions: list[bool], expected_values: list[str]
) -> None:
    """The outer If runs in every item frame even when an item selects a nested If that is not materialized yet."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="conditions", first=conditions))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="inner_condition"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="inner_true", marker="inner:"))
    graph.add_node(AnyTypeTestInvocation(id="inner_false", value="inner-false"))
    graph.add_node(IfInvocation(id="inner_if"))
    graph.add_node(AnyTypeTestInvocation(id="outer_false", value="outer-false"))
    graph.add_node(IfInvocation(id="outer_if"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("conditions", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "outer_if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "inner_condition", "value"))
    graph.add_edge(create_edge("inner_condition", "condition", "inner_if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "inner_true", "value"))
    graph.add_edge(create_edge("inner_true", "value", "inner_if", "true_input"))
    graph.add_edge(create_edge("inner_false", "value", "inner_if", "false_input"))
    graph.add_edge(create_edge("inner_if", "value", "outer_if", "true_input"))
    graph.add_edge(create_edge("outer_false", "value", "outer_if", "false_input"))
    graph.add_edge(create_edge("outer_if", "value", "collect", "item"))
    graph.validate_self()

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    # This shape is outside the generic scheduler's supported set.
    assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    assert state.is_complete(), f"execution stalled after {trace}"
    collect_id = next(iter(state._prepared_registry().get_prepared_ids("collect")))
    assert state.results[collect_id].collection == expected_values


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_if_collect_collection_inner_iterate_keeps_values_in_outer_frame(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _iterate_if_collect_inner_iterate_graph()
    graph.validate_self()

    trace, state = _run(GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler)

    assert trace.count("sink") == 2
    sinks_by_outer_path = {
        state._get_iteration_path(exec_id): state.results[exec_id].value
        for exec_id in state._prepared_registry().get_prepared_ids("sink")
    }
    assert sinks_by_outer_path == {(0,): [1, 2], (1,): [2, 3]}
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_chained_sibling_iterates_keep_each_outer_and_inner_frame(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _chained_sibling_iterates_with_unrelated_if_graph()
    graph.validate_self()

    trace, state = _run(GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler)

    sinks_by_iteration_path = {
        state._get_iteration_path(exec_id): state.results[exec_id].value
        for exec_id in state._prepared_registry().get_prepared_ids("sink")
    }
    assert sinks_by_iteration_path == {
        (0, 0): [1, 2],
        (0, 1): [2, 3],
        (1, 0): [2, 3],
        (1, 1): [3, 4],
    }
    assert state.is_complete()


def test_nested_iterate_chain_closes_empty_inner_frame() -> None:
    graph = _nested_iterate_chain_graph(outer_collection=[[], ["c"]])
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("nested Iterate chain used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_trace == [
        "outer_source",
        "outer_iterate",
        "outer_iterate",
        "inner_collection",
        "inner_collection",
        "inner_iterate",
        "body",
    ]
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert (
        generic_state._generic_runtime().streams[generic_state._iteration_stream_id("inner_iterate", (0,))].values == ()
    )


def test_nested_iterate_chain_completes_when_all_collections_are_empty() -> None:
    graph = _nested_iterate_chain_graph(outer_collection=[[], []])
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("nested Iterate chain used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_trace == [
        "outer_source",
        "outer_iterate",
        "outer_iterate",
        "inner_collection",
        "inner_collection",
    ]
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_nested_iterate_chain_rehydrates_without_replay() -> None:
    graph = _nested_iterate_chain_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=5)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_nested_iterate_chain_failure_does_not_release_later_frames() -> None:
    graph = _nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("nested Iterate chain used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert "body" in generic_trace
    assert generic_trace.count("body") == 1


def test_three_level_nested_iterate_matches_compatibility() -> None:
    graph = _three_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("three-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_trace == [
        "outer_source",
        "outer_iterate",
        "outer_iterate",
        "middle_collection",
        "middle_collection",
        "middle_iterate",
        "middle_iterate",
        "middle_iterate",
        "inner_collection",
        "inner_collection",
        "inner_collection",
        "inner_iterate",
        "inner_iterate",
        "inner_iterate",
        "inner_iterate",
        "body",
        "body",
        "body",
        "body",
    ]
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert sorted(
        generic_state._get_iteration_path(exec_id)
        for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
    ) == [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)]


@pytest.mark.parametrize(
    ("outer_collection", "expected_body_paths"),
    [
        ([], []),
        ([[], [["c"]]], [(1, 0, 0)]),
        ([[[], []]], []),
    ],
    ids=["outer-empty", "mixed-empty", "all-empty"],
)
def test_three_level_nested_iterate_closes_empty_frames(
    outer_collection: list[list[list[str]]], expected_body_paths: list[tuple[int, ...]]
) -> None:
    graph = _three_level_nested_iterate_chain_graph(outer_collection=outer_collection)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("three-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert (
        sorted(
            generic_state._get_iteration_path(exec_id)
            for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
        )
        == expected_body_paths
    )


def test_three_level_nested_iterate_rehydrates_without_replay() -> None:
    graph = _three_level_nested_iterate_chain_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=8)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    _assert_retained_iterate_streams_match_expected(resumed_state, expected_state)


def test_three_level_nested_iterate_failure_matches_compatibility() -> None:
    graph = _three_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("three-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert generic_trace.count("body") == 1
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_four_level_nested_iterate_matches_compatibility() -> None:
    graph = _four_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("four-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_trace == (
        ["outer_source"]
        + ["outer_iterate"] * 2
        + ["level1_collection"] * 2
        + ["level1_iterate"] * 3
        + ["level2_collection"] * 3
        + ["level2_iterate"] * 4
        + ["level3_collection"] * 4
        + ["level3_iterate"] * 5
        + ["body"] * 5
    )
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert sorted(
        generic_state._get_iteration_path(exec_id)
        for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
    ) == [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0)]


@pytest.mark.parametrize(
    ("outer_collection", "expected_body_paths"),
    [
        ([], []),
        (
            [
                [],
                [
                    [
                        [
                            "c",
                        ]
                    ]
                ],
            ],
            [(1, 0, 0, 0)],
        ),
        ([[[]]], []),
        ([[[], []]], []),
    ],
    ids=["outer-empty", "mixed-empty", "deepest-empty", "all-empty"],
)
def test_four_level_nested_iterate_closes_empty_frames(
    outer_collection: list[list[list[list[str]]]], expected_body_paths: list[tuple[int, ...]]
) -> None:
    graph = _four_level_nested_iterate_chain_graph(outer_collection=outer_collection)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("four-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert (
        sorted(
            generic_state._get_iteration_path(exec_id)
            for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
        )
        == expected_body_paths
    )


def test_four_level_nested_iterate_rehydrates_without_replay() -> None:
    graph = _four_level_nested_iterate_chain_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=12)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    _assert_retained_iterate_streams_match_expected(resumed_state, expected_state)


def test_four_level_nested_iterate_failure_matches_compatibility() -> None:
    graph = _four_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("four-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert generic_trace.count("body") == 1
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_five_level_nested_iterate_matches_compatibility() -> None:
    graph = _five_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("five-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert sorted(
        generic_state._get_iteration_path(exec_id)
        for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
    ) == [
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 1),
        (0, 0, 1, 0, 0),
        (0, 1, 0, 0, 0),
        (1, 0, 0, 0, 0),
    ]


@pytest.mark.parametrize(
    ("outer_collection", "expected_body_paths"),
    [
        ([], []),
        ([[], [[[["c"]]]]], [(1, 0, 0, 0, 0)]),
        ([[[[]]]], []),
        ([[[[], []]]], []),
    ],
    ids=["outer-empty", "mixed-empty", "deepest-empty", "all-empty"],
)
def test_five_level_nested_iterate_closes_empty_frames(
    outer_collection: list[list[list[list[list[str]]]]], expected_body_paths: list[tuple[int, ...]]
) -> None:
    graph = _five_level_nested_iterate_chain_graph(outer_collection=outer_collection)
    generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert (
        sorted(
            generic_state._get_iteration_path(exec_id)
            for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
        )
        == expected_body_paths
    )


def test_five_level_nested_iterate_rehydrates_without_replay() -> None:
    graph = _five_level_nested_iterate_chain_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=15)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    _assert_retained_iterate_streams_match_expected(resumed_state, expected_state)


def test_five_level_nested_iterate_failure_matches_compatibility() -> None:
    graph = _five_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("five-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert generic_trace.count("body") == 1
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_six_level_nested_iterate_matches_compatibility() -> None:
    graph = _six_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("six-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert sorted(
        generic_state._get_iteration_path(exec_id)
        for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
    ) == [
        (0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 1),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
    ]


def _nested_collection(value: Any, depth: int) -> list[Any]:
    collection: Any = [value]
    for _ in range(depth - 1):
        collection = [collection]
    return collection


@pytest.mark.parametrize(
    ("outer_collection", "expected_body_paths"),
    [
        ([], []),
        ([[], _nested_collection("c", 5)], [(1, 0, 0, 0, 0, 0)]),
        ([_nested_collection([], 4)], []),
        ([_nested_collection([], 3)], []),
    ],
    ids=["outer-empty", "mixed-empty", "deepest-empty", "intermediate-empty"],
)
def test_six_level_nested_iterate_closes_empty_frames(
    outer_collection: list[Any], expected_body_paths: list[tuple[int, ...]]
) -> None:
    graph = _six_level_nested_iterate_chain_graph(outer_collection=outer_collection)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("six-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert (
        sorted(
            generic_state._get_iteration_path(exec_id)
            for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
        )
        == expected_body_paths
    )


def test_six_level_nested_iterate_rehydrates_without_replay() -> None:
    graph = _six_level_nested_iterate_chain_graph()
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=8)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_six_level_nested_iterate_failure_matches_compatibility() -> None:
    graph = _six_level_nested_iterate_chain_graph()
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("six-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert generic_trace.count("body") == 1


def test_seven_level_nested_iterate_matches_compatibility() -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(7)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("seven-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert sorted(
        generic_state._get_iteration_path(exec_id)
        for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
    ) == [(0, 0, 0, 0, 0, 0, 0)]


@pytest.mark.parametrize(
    ("outer_collection", "expected_body_paths"),
    [
        ([], []),
        ([[], _nested_collection("c", 6)], [(1, 0, 0, 0, 0, 0, 0)]),
        ([_nested_collection([], 5)], []),
    ],
    ids=["outer-empty", "mixed-empty", "deepest-empty"],
)
def test_seven_level_nested_iterate_closes_empty_frames(
    outer_collection: list[Any], expected_body_paths: list[tuple[int, ...]]
) -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(7)
    graph.get_node("source").first = outer_collection
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("seven-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert (
        sorted(
            generic_state._get_iteration_path(exec_id)
            for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
        )
        == expected_body_paths
    )


def test_seven_level_nested_iterate_rehydrates_without_replay() -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(7)
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=8)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_seven_level_nested_iterate_failure_matches_compatibility() -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(7)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("seven-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert generic_trace.count("body") == 1


def test_eight_level_nested_iterate_matches_compatibility() -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(8)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("eight-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert sorted(
        generic_state._get_iteration_path(exec_id)
        for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
    ) == [(0, 0, 0, 0, 0, 0, 0, 0)]


@pytest.mark.parametrize(
    ("outer_collection", "expected_body_paths"),
    [
        ([], []),
        ([[], _nested_collection("c", 7)], [(1, 0, 0, 0, 0, 0, 0, 0)]),
        ([_nested_collection([], 6)], []),
    ],
    ids=["outer-empty", "mixed-empty", "deepest-empty"],
)
def test_eight_level_nested_iterate_closes_empty_frames(
    outer_collection: list[Any], expected_body_paths: list[tuple[int, ...]]
) -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(8)
    graph.get_node("source").first = outer_collection
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("eight-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert (
        sorted(
            generic_state._get_iteration_path(exec_id)
            for exec_id in generic_state._prepared_registry().get_prepared_ids("body")
        )
        == expected_body_paths
    )


def test_eight_level_nested_iterate_rehydrates_without_replay() -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(8)
    expected_trace, expected_state = _run(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run(GraphExecutionState(graph=graph), stop_after=8)

    resumed_trace, resumed_state = _run(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_eight_level_nested_iterate_failure_matches_compatibility() -> None:
    graph = _serial_nested_iterate_chain_graph_at_depth(8)
    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("eight-level nested Iterate used compatibility materializer"),
    ):
        generic_trace, generic_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph),
            fail_source_id="body",
        )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id="body",
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() and compatibility_state.has_error()
    assert generic_state.is_complete() and compatibility_state.is_complete()
    assert generic_trace.count("body") == 1


def test_nine_level_nested_iterate_remains_on_compatibility_fallback() -> None:
    state = GraphExecutionState(graph=_serial_nested_iterate_chain_graph_at_depth(9))
    materializer = state._materializer()
    with patch.object(materializer, "prepare", wraps=materializer.prepare) as prepare:
        trace, state = _run(state)

    assert trace.count("body") == 1
    assert state.is_complete()
    assert prepare.call_count > 0


@pytest.mark.parametrize("depth", range(2, 9))
def test_nested_iterate_sequence_depth_matcher_matches_supported_inventory(depth: int) -> None:
    state = GraphExecutionState(graph=_serial_nested_iterate_chain_graph_at_depth(depth))

    assert get_nested_iterate_sequence_depth(state) == depth


@pytest.mark.parametrize("depth", [1, 9])
def test_nested_iterate_sequence_depth_matcher_rejects_unsupported_depth(depth: int) -> None:
    state = GraphExecutionState(graph=_serial_nested_iterate_chain_graph_at_depth(depth))

    assert get_nested_iterate_sequence_depth(state) is None


@pytest.mark.parametrize("values", [[1, None, 1], []], ids=["ordered-duplicates-and-none", "empty"])
def test_input_driven_iterate_collect_uses_generic_stream_ownership(values: list[Any]) -> None:
    compatibility_state = GraphExecutionState(graph=_input_driven_iterate_body_collect_graph(values))
    compatibility_trace, compatibility_state = _run(
        compatibility_state,
        force_compatibility_scheduler=True,
    )

    generic_state = GraphExecutionState(graph=_input_driven_iterate_body_collect_graph(values))
    with patch.object(
        generic_state._materializer(),
        "prepare",
        side_effect=AssertionError("input-driven Iterate/Collect must not use materializer.prepare"),
    ):
        generic_trace, generic_state = _run(generic_state)

    assert generic_trace == compatibility_trace
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _source_output(generic_state, "after").value == values


def test_input_driven_iterate_collect_partial_dump_load_preserves_generic_streams() -> None:
    graph = _input_driven_iterate_body_collect_graph(["first", None, "last"])
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run_graph(GraphExecutionState(graph=graph), stop_after=3)

    with patch.object(
        graph_module._ExecutionMaterializer,
        "prepare",
        side_effect=AssertionError("input-driven checkpoint must not use materializer.prepare"),
    ):
        resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "after").value == ["first", None, "last"]
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_input_driven_iterate_collect_failure_matches_compatibility() -> None:
    graph = _input_driven_iterate_body_collect_graph(["first", "last"])
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=graph), fail_source_id="body")
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=True, fail_source_id="body"
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() == compatibility_state.has_error()
    assert generic_state.is_complete() == compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert generic_state.next() is None


def test_input_driven_iterate_collect_planner_rolls_back_partial_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GraphExecutionState(graph=_input_driven_iterate_body_collect_graph(["first", "last"]))
    for _ in range(2):
        node = state.next()
        assert node is not None
        state.complete(node.id, node.invoke(Mock()))

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_body(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        node = original_create(self, source_node_id, *args, **kwargs)
        if source_node_id == "body":
            raise RuntimeError("injected input-driven planner failure")
        return node

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_body)
    with pytest.raises(RuntimeError, match="injected input-driven planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"producer", "source"}
    assert len(state.execution_graph.nodes) == 2
    assert len(state.execution_graph.edges) == 1

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph(state)
    assert trace == ["iterate", "iterate", "body", "body", "collect", "after"]
    assert _source_output(state, "after").value == ["first", "last"]
    assert state.is_complete()


def test_input_driven_iterate_collect_retry_after_input_boundary_isolated() -> None:
    graph = _input_driven_iterate_body_collect_graph(["first", None, "last"])
    canceled_trace, canceled_state = _run_until_source(
        GraphExecutionState(graph=graph),
        "source",
    )
    retry_trace, retry_state = _run_graph(GraphExecutionState(graph=graph.model_copy(deep=True)))

    assert canceled_trace == ["producer", "source"]
    assert not canceled_state.is_complete()
    assert retry_trace == [
        "producer",
        "source",
        "iterate",
        "iterate",
        "iterate",
        "body",
        "body",
        "body",
        "collect",
        "after",
    ]
    assert retry_state.id != canceled_state.id
    assert _source_output(retry_state, "after").value == ["first", None, "last"]
    assert retry_state.is_complete()


def test_direct_iterate_body_collect_fresh_execution_preserves_order_and_none() -> None:
    collection = ["first", None, "last"]
    state = GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection))

    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("canonical Iterate -> body -> Collect must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("canonical Iterate -> body -> Collect must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(state)

    assert trace.count("iterate") == len(collection)
    assert trace.count("body") == len(collection)
    assert trace.count("collect") == 1
    assert _source_output(state, "collect").collection == collection
    assert state.is_complete()
    assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


def test_direct_iterate_body_collect_fresh_construction_and_execution_do_not_instantiate_materializer() -> None:
    collection = ["first", None, "last"]
    with patch.object(
        graph_module,
        "_ExecutionMaterializer",
        side_effect=AssertionError("fresh direct Iterate/Collect must not instantiate materializer"),
    ) as materializer:
        trace, state = _run_graph(GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection)))

    assert trace == ["source", "iterate", "iterate", "iterate", "body", "body", "body", "collect"]
    assert _source_output(state, "collect").collection == collection
    assert state.is_complete()
    materializer.assert_not_called()


def test_direct_iterate_body_collect_checkpoint_rehydration_does_not_instantiate_materializer() -> None:
    collection = ["first", None, "last"]
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection)), stop_after=2
    )

    with patch.object(
        graph_module,
        "_ExecutionMaterializer",
        side_effect=AssertionError("direct Iterate/Collect checkpoint must not instantiate materializer"),
    ) as materializer:
        resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == [
        "source",
        "iterate",
        "iterate",
        "iterate",
        "body",
        "body",
        "body",
        "collect",
    ]
    assert _source_output(resumed_state, "collect").collection == collection
    assert resumed_state.is_complete()
    materializer.assert_not_called()


def test_legacy_direct_iterate_body_collect_snapshot_uses_compatibility_materializer() -> None:
    collection = ["first", None, "last"]
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection)), stop_after=1
    )
    snapshot = dump_execution_state(partial_state)
    snapshot.pop("execution_state_version")
    snapshot.pop("execution_effects")
    materializer_type = graph_module._ExecutionMaterializer

    with patch.object(graph_module, "_ExecutionMaterializer", wraps=materializer_type) as materializer:
        restored = load_execution_state(snapshot)
        assert restored._legacy_snapshot_loaded
        assert isinstance(restored._scheduler(), _GenericGraphSchedulerAdapter)
        resumed_trace, restored = _run_graph(restored)

    assert materializer.call_count == 1
    assert partial_trace + resumed_trace == [
        "source",
        "iterate",
        "iterate",
        "iterate",
        "body",
        "body",
        "body",
        "collect",
    ]
    assert _source_output(restored, "collect").collection == collection
    assert restored.is_complete()


def test_direct_iterate_fan_in_fresh_execution_owns_two_stream_expansion() -> None:
    state = GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=[None, "left-last"], right=["right-first"]))

    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("fresh direct fan-in must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("fresh direct fan-in must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(state)

    assert trace.count("collect") == 1
    assert trace == ["left_source", "right_source", "left_iterate", "right_iterate", "left_iterate", "collect"]
    assert _source_output(state, "collect").collection == [None, "left-last", "right-first"]
    streams = {
        stream.owner_id: stream
        for stream in state._generic_runtime().streams.values()
        if stream.owner_id in {"left_iterate", "right_iterate"}
    }
    assert {owner_id: (stream.values, stream.closed) for owner_id, stream in streams.items()} == {
        "left_iterate": ((None, "left-last"), True),
        "right_iterate": (("right-first",), True),
    }
    assert state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([], ["right", None], ["right", None]),
        (["left", None], [], ["left", None]),
        ([], [], []),
    ],
    ids=["left-empty", "right-empty", "both-empty"],
)
def test_direct_iterate_fan_in_fresh_execution_closes_empty_streams(
    left: list[Any], right: list[Any], expected: list[Any]
) -> None:
    trace, state = _run_graph(GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=left, right=right)))

    assert trace.count("collect") == 1
    assert _source_output(state, "collect").collection == expected
    streams = {
        stream.owner_id: stream
        for stream in state._generic_runtime().streams.values()
        if stream.owner_id in {"left_iterate", "right_iterate"}
    }
    assert set(streams) == {"left_iterate", "right_iterate"}
    assert all(stream.closed for stream in streams.values())
    assert state.is_complete()


def test_direct_iterate_fan_in_gates_collect_until_both_streams_close_and_rehydrates() -> None:
    graph = _direct_iterate_fan_in_graph(left=["left-0", "left-1"], right=["right-0", "right-1"])
    expected_trace, expected_state = _run_graph_with_effects(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run_graph_with_effects(GraphExecutionState(graph=graph), stop_after=3)

    assert partial_trace == ["left_source", "right_source", "left_iterate"]
    assert "collect" not in partial_trace
    collect_exec_ids = partial_state.source_prepared_mapping["collect"]
    assert len(collect_exec_ids) == 1
    collect_exec_id = next(iter(collect_exec_ids))
    assert collect_exec_id not in partial_state.executed
    assert not partial_state._generic_runtime().streams[partial_state._iteration_stream_id("left_iterate", ())].closed

    restored = load_execution_state(dump_execution_state(partial_state))
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(partial_state)
    assert _direct_iterate_fan_in_execution_ref_projection(
        restored, execution_ids=set(partial_state.execution_refs)
    ) == _direct_iterate_fan_in_execution_ref_projection(partial_state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
    resumed_trace, resumed_state = _run_graph_with_effects(restored)

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == ["left-0", "left-1", "right-0", "right-1"]
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        resumed_state
    ) == _direct_iterate_fan_in_execution_ref_projection(expected_state)
    assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
    assert collect_exec_id in resumed_state.executed
    assert resumed_state.is_complete()


def _assert_direct_iterate_fan_in_matches_forced_compatibility_scheduler(left: list[Any], right: list[Any]) -> None:
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=left, right=right))
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=left, right=right)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert (
        _source_output(generic_state, "collect").collection == _source_output(compatibility_state, "collect").collection
    )
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()


@pytest.mark.parametrize(
    ("left", "right"),
    [(["left", None], ["right"]), ([], ["right", None]), ([], [])],
    ids=["ordered-none", "mixed-empty", "both-empty"],
)
def test_direct_iterate_fan_in_parity_cases(left: list[Any], right: list[Any]) -> None:
    _assert_direct_iterate_fan_in_matches_forced_compatibility_scheduler(left, right)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_direct_iterate_fan_in_partial_dump_load_parity(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _direct_iterate_fan_in_graph(left=["left-0", "left-1"], right=["right-0", "right-1"])
    expected_trace, expected_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )
    partial_trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=3,
    )

    restored = load_execution_state(dump_execution_state(partial_state))
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(partial_state)
    assert _direct_iterate_fan_in_execution_ref_projection(
        restored, execution_ids=set(partial_state.execution_refs)
    ) == _direct_iterate_fan_in_execution_ref_projection(partial_state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph_with_effects(
        restored, force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == ["left-0", "left-1", "right-0", "right-1"]
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        resumed_state
    ) == _direct_iterate_fan_in_execution_ref_projection(expected_state)
    assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
    assert resumed_state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_direct_iterate_fan_in_failure_does_not_execute_collect(
    force_compatibility_scheduler: bool,
) -> None:
    trace, state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=["left"], right=["right"])),
        force_compatibility_scheduler=force_compatibility_scheduler,
        fail_source_id="right_iterate",
    )

    assert trace[-1] == "right_iterate"
    assert "collect" not in trace
    assert state.has_error()
    assert state.is_complete()
    restored = load_execution_state(dump_execution_state(state))
    assert restored.has_error()
    assert restored.is_complete()


@pytest.mark.parametrize(
    ("fail_source_id", "expected_trace"),
    [
        ("right_source", ["left_source", "right_source"]),
        ("right_iterate", ["left_source", "right_source", "left_iterate", "right_iterate"]),
    ],
    ids=["source-failure", "iterator-failure"],
)
def test_direct_iterate_fan_in_apply_failure_matches_compatibility_scheduler(
    fail_source_id: str, expected_trace: list[str]
) -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=["left"], right=["right"])),
        fail_source_id=fail_source_id,
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=["left"], right=["right"])),
        force_compatibility_scheduler=True,
        fail_source_id=fail_source_id,
    )

    assert generic_trace == compatibility_trace == expected_trace
    for state in (generic_state, compatibility_state):
        assert state.next() is None
        assert {
            state.prepared_source_mapping.get(node_id, node_id): message for node_id, message in state.errors.items()
        } == {fail_source_id: "injected failure"}
        assert "collect" not in {
            state.prepared_source_mapping.get(execution_id, execution_id) for execution_id in state.executed
        }
        assert state.is_complete()
        restored = load_execution_state(dump_execution_state(state))
        assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(state)
        assert _effect_ledger_projection(restored) == _effect_ledger_projection(state)
        assert restored.next() is None
        assert restored.is_complete()

    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )


def test_direct_iterate_fan_in_rolls_back_partial_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    state = GraphExecutionState(graph=_direct_iterate_fan_in_graph(left=["left"], right=["right"]))
    _partial_trace, state = _run_graph(state, stop_after=2)

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_right_iterate(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        if source_node_id == "right_iterate":
            raise RuntimeError("injected fan-in planner failure")
        return original_create(self, source_node_id, *args, **kwargs)

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_right_iterate)
    with pytest.raises(RuntimeError, match="injected fan-in planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"left_source", "right_source"}
    assert len(state.execution_graph.nodes) == 2
    assert not state.execution_graph.edges
    assert not state._generic_runtime().streams

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph(state)

    assert trace == ["left_iterate", "right_iterate", "collect"]
    assert _source_output(state, "collect").collection == ["left", "right"]
    assert state.is_complete()


def test_direct_iterate_three_fan_in_fresh_execution_owns_sorted_stream_expansion() -> None:
    graph = _direct_iterate_three_fan_in_graph(a=["dup", None, "dup"], m=["middle"], z=[None, "dup"], unsorted=True)
    assert tuple(graph.nodes) == (
        "collect",
        "z_source",
        "z_iterate",
        "a_source",
        "a_iterate",
        "m_source",
        "m_iterate",
    )
    state = GraphExecutionState(graph=graph)
    fan_in = state._get_direct_iterate_collect_nodes()
    assert isinstance(fan_in, graph_module._DirectIterateCollectFanIn)
    assert fan_in.branches == (
        ("a_source", "a_iterate"),
        ("m_source", "m_iterate"),
        ("z_source", "z_iterate"),
    )

    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("fresh three-branch fan-in must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("fresh three-branch fan-in must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(state)

    assert trace == [
        "a_source",
        "m_source",
        "z_source",
        "a_iterate",
        "m_iterate",
        "z_iterate",
        "a_iterate",
        "z_iterate",
        "a_iterate",
        "collect",
    ]
    assert _source_output(state, "collect").collection == ["dup", None, "dup", "middle", None, "dup"]
    streams = {
        stream.owner_id: stream
        for stream in state._generic_runtime().streams.values()
        if stream.owner_id in {"a_iterate", "m_iterate", "z_iterate"}
    }
    assert {owner_id: (stream.values, stream.closed) for owner_id, stream in streams.items()} == {
        "a_iterate": (("dup", None, "dup"), True),
        "m_iterate": (("middle",), True),
        "z_iterate": ((None, "dup"), True),
    }
    assert state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


@pytest.mark.parametrize(
    ("a", "m", "z"),
    [
        ([], [], []),
        (["a"], [], []),
        ([], ["m"], []),
        ([], [], ["z"]),
        (["a"], ["m"], []),
        (["a"], [], ["z"]),
        ([], ["m"], ["z"]),
    ],
    ids=["all-empty", "a-only", "m-only", "z-only", "a-m", "a-z", "m-z"],
)
def test_direct_iterate_three_fan_in_closes_every_empty_stream(a: list[Any], m: list[Any], z: list[Any]) -> None:
    trace, state = _run_graph(GraphExecutionState(graph=_direct_iterate_three_fan_in_graph(a=a, m=m, z=z)))

    assert trace.count("collect") == 1
    assert _source_output(state, "collect").collection == a + m + z
    streams = {
        stream.owner_id: stream
        for stream in state._generic_runtime().streams.values()
        if stream.owner_id in {"a_iterate", "m_iterate", "z_iterate"}
    }
    assert set(streams) == {"a_iterate", "m_iterate", "z_iterate"}
    assert all(stream.closed for stream in streams.values())
    assert state.is_complete()


def test_direct_iterate_three_fan_in_partial_dump_load_resumes_without_duplicate_work() -> None:
    graph = _direct_iterate_three_fan_in_graph(a=["a-0", "a-1"], m=["m-0", "m-1"], z=["z-0", "z-1"])
    expected_trace, expected_state = _run_graph_with_effects(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run_graph_with_effects(GraphExecutionState(graph=graph), stop_after=5)

    assert partial_trace == ["a_source", "m_source", "z_source", "a_iterate", "m_iterate"]
    assert "collect" not in partial_trace
    collect_exec_ids = partial_state.source_prepared_mapping["collect"]
    assert len(collect_exec_ids) == 1
    collect_exec_id = next(iter(collect_exec_ids))
    assert collect_exec_id not in partial_state.executed

    restored = load_execution_state(dump_execution_state(partial_state))
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(partial_state)
    assert _direct_iterate_fan_in_execution_ref_projection(
        restored, execution_ids=set(partial_state.execution_refs)
    ) == _direct_iterate_fan_in_execution_ref_projection(partial_state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
    resumed_trace, resumed_state = _run_graph_with_effects(restored)

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == ["a-0", "a-1", "m-0", "m-1", "z-0", "z-1"]
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        resumed_state
    ) == _direct_iterate_fan_in_execution_ref_projection(expected_state)
    assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
    assert collect_exec_id in resumed_state.executed
    assert resumed_state.is_complete()


@pytest.mark.parametrize(
    ("a", "m", "z"),
    [
        (["a", None, "a"], ["m"], ["z", None]),
        ([], ["m", "m"], []),
        ([], [], []),
    ],
    ids=["ordered-none-duplicates", "mixed-empty-duplicates", "all-empty"],
)
def test_direct_iterate_three_fan_in_matches_forced_compatibility_scheduler(
    a: list[Any], m: list[Any], z: list[Any]
) -> None:
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_three_fan_in_graph(a=a, m=m, z=z))
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_three_fan_in_graph(a=a, m=m, z=z)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert (
        _source_output(generic_state, "collect").collection == _source_output(compatibility_state, "collect").collection
    )
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()


@pytest.mark.parametrize(
    ("fail_source_id", "expected_trace"),
    [
        ("m_source", ["a_source", "m_source"]),
        (
            "m_iterate",
            ["a_source", "m_source", "z_source", "a_iterate", "m_iterate"],
        ),
    ],
    ids=["source-failure", "iterator-failure"],
)
def test_direct_iterate_three_fan_in_failure_matches_compatibility_and_blocks_collect(
    fail_source_id: str, expected_trace: list[str]
) -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_direct_iterate_three_fan_in_graph(a=["a"], m=["m"], z=["z"])),
        fail_source_id=fail_source_id,
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_direct_iterate_three_fan_in_graph(a=["a"], m=["m"], z=["z"])),
        force_compatibility_scheduler=True,
        fail_source_id=fail_source_id,
    )

    assert generic_trace == compatibility_trace == expected_trace
    for state in (generic_state, compatibility_state):
        assert state.next() is None
        assert state.has_error()
        assert "collect" not in {
            state.prepared_source_mapping.get(execution_id, execution_id) for execution_id in state.executed
        }
        assert state.is_complete()
        restored = load_execution_state(dump_execution_state(state))
        assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(state)
        assert _effect_ledger_projection(restored) == _effect_ledger_projection(state)
        assert restored.next() is None
        assert restored.is_complete()

    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )


def test_direct_iterate_three_fan_in_rolls_back_partial_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    state = GraphExecutionState(graph=_direct_iterate_three_fan_in_graph(a=["a"], m=["m"], z=["z"]))
    _partial_trace, state = _run_graph(state, stop_after=3)

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_m_iterate(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        if source_node_id == "m_iterate":
            raise RuntimeError("injected three-branch fan-in planner failure")
        return original_create(self, source_node_id, *args, **kwargs)

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_m_iterate)
    with pytest.raises(RuntimeError, match="injected three-branch fan-in planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"a_source", "m_source", "z_source"}
    assert len(state.execution_graph.nodes) == 3
    assert not state.execution_graph.edges
    assert not state._generic_runtime().streams

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph(state)

    assert trace == ["a_iterate", "m_iterate", "z_iterate", "collect"]
    assert _source_output(state, "collect").collection == ["a", "m", "z"]
    assert state.is_complete()


def test_direct_iterate_four_fan_in_stays_on_compatibility_fallback() -> None:
    graph = _direct_iterate_fan_in_graph_with_branches(
        branches=(
            ("a_source", "a_iterate", ["a"]),
            ("m_source", "m_iterate", ["m"]),
            ("z_source", "z_iterate", ["z"]),
            ("q_source", "q_iterate", ["q"]),
        )
    )
    state = GraphExecutionState(graph=graph)
    assert state._get_direct_iterate_collect_nodes() is None

    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=True
    )

    assert compatibility_trace
    assert sorted(_source_output(compatibility_state, "collect").collection) == ["a", "m", "q", "z"]
    assert compatibility_state.is_complete()


def test_body_iterate_fan_in_fresh_execution_owns_exact_two_branch_shape() -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("z_source", "z_iterate", "z_body", ["z", None, "z"]),
            ("a_source", "a_iterate", "a_body", ["a", None, "a"]),
        )
    )
    assert len(graph.nodes) == 7
    assert len(graph.edges) == 6
    state = GraphExecutionState(graph=graph)
    fan_in = state._get_direct_iterate_collect_nodes()
    assert isinstance(fan_in, graph_module._BodyIterateCollectFanIn)
    assert fan_in.branches == (
        ("a_source", "a_iterate", "a_body"),
        ("z_source", "z_iterate", "z_body"),
    )

    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("body fan-in must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("body fan-in must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(state)

    assert trace.count("a_source") == trace.count("z_source") == 1
    assert trace.count("a_iterate") == 3
    assert trace.count("z_iterate") == 3
    assert trace.count("a_body") == 3
    assert trace.count("z_body") == 3
    assert trace.count("collect") == 1
    assert _source_output(state, "collect").collection == ["a", None, "a", "z", None, "z"]
    assert state.is_complete()
    assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


def test_body_iterate_fan_in_orders_by_source_id_not_body_id() -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("z_source", "z_iterate", "a_body", ["z-0", "z-1"]),
            ("a_source", "a_iterate", "z_body", ["a-0", "a-1"]),
        )
    )
    state = GraphExecutionState(graph=graph)
    fan_in = state._get_direct_iterate_collect_nodes()
    assert isinstance(fan_in, graph_module._BodyIterateCollectFanIn)
    assert fan_in.branches == (
        ("a_source", "a_iterate", "z_body"),
        ("z_source", "z_iterate", "a_body"),
    )

    trace, state = _run_graph_with_effects(state)

    assert trace[-1] == "collect"
    assert _source_output(state, "collect").collection == ["a-0", "a-1", "z-0", "z-1"]
    assert state.is_complete()


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([], ["right", None], ["right", None]),
        (["left", None], [], ["left", None]),
        ([], [], []),
    ],
    ids=["left-empty", "right-empty", "both-empty"],
)
def test_body_iterate_fan_in_closes_empty_branches(left: list[Any], right: list[Any], expected: list[Any]) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("right_source", "right_iterate", "right_body", right),
            ("left_source", "left_iterate", "left_body", left),
        )
    )
    trace, state = _run_graph(GraphExecutionState(graph=graph))

    assert trace.count("collect") == 1
    assert _source_output(state, "collect").collection == expected
    streams = {
        stream.owner_id: stream
        for stream in state._generic_runtime().streams.values()
        if stream.owner_id in {"left_iterate", "right_iterate"}
    }
    assert set(streams) == {"left_iterate", "right_iterate"}
    assert all(stream.closed for stream in streams.values())
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_body_iterate_fan_in_partial_dump_load_preserves_streams_and_effects(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("right_source", "right_iterate", "right_body", ["right-0", "right-1"]),
            ("left_source", "left_iterate", "left_body", ["left-0", "left-1"]),
        )
    )
    expected_trace, expected_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )
    partial_trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=3,
    )

    assert "collect" not in partial_trace
    if not force_compatibility_scheduler:
        assert (
            not partial_state._generic_runtime().streams[partial_state._iteration_stream_id("left_iterate", ())].closed
        )
    restored = load_execution_state(dump_execution_state(partial_state))
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(partial_state)
    assert _direct_iterate_fan_in_execution_ref_projection(
        restored, execution_ids=set(partial_state.execution_refs)
    ) == _direct_iterate_fan_in_execution_ref_projection(partial_state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph_with_effects(
        restored, force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == [
        "left-0",
        "left-1",
        "right-0",
        "right-1",
    ]
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        resumed_state
    ) == _direct_iterate_fan_in_execution_ref_projection(expected_state)
    assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
    assert resumed_state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_body_iterate_fan_in_source_prepared_dump_load_resumes(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("right_source", "right_iterate", "right_body", ["right-0", "right-1"]),
            ("left_source", "left_iterate", "left_body", ["left-0", "left-1"]),
        )
    )
    expected_trace, expected_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )
    partial_trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=2,
    )

    assert partial_trace == expected_trace[:2]
    assert set(partial_trace) == {"left_source", "right_source"}
    assert set(partial_state.source_prepared_mapping) == {"left_source", "right_source"}
    assert "collect" not in partial_state.source_prepared_mapping
    assert not partial_state._generic_runtime().streams
    checkpoint = dump_execution_state(partial_state)
    restored = load_execution_state(checkpoint)
    assert _state_projection(restored) == _state_projection(partial_state)
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(partial_state)
    assert _direct_iterate_fan_in_execution_ref_projection(
        restored, execution_ids=set(partial_state.execution_refs)
    ) == _direct_iterate_fan_in_execution_ref_projection(partial_state)
    assert _execution_token_projection(restored) == _execution_token_projection(partial_state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)

    resumed_trace, resumed_state = _run_graph_with_effects(
        restored, force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert partial_trace + resumed_trace == expected_trace
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        resumed_state
    ) == _direct_iterate_fan_in_execution_ref_projection(expected_state)
    assert _execution_token_projection(resumed_state) == _execution_token_projection(expected_state)
    assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
    assert resumed_state.is_complete()


def test_body_iterate_fan_in_partial_dump_load_after_one_stream_closes() -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("right_source", "right_iterate", "right_body", ["right-0", "right-1"]),
            ("left_source", "left_iterate", "left_body", ["left-0"]),
        )
    )
    expected_trace, expected_state = _run_graph_with_effects(GraphExecutionState(graph=graph))
    partial_trace, partial_state = _run_graph_with_effects(GraphExecutionState(graph=graph), stop_after=3)

    assert partial_trace == ["left_source", "right_source", "left_iterate"]
    streams = partial_state._generic_runtime().streams
    assert streams[partial_state._iteration_stream_id("left_iterate", ())].closed
    right_stream = streams.get(partial_state._iteration_stream_id("right_iterate", ()))
    assert right_stream is None or not right_stream.closed
    assert "collect" not in partial_trace

    restored = load_execution_state(dump_execution_state(partial_state))
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(partial_state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
    resumed_trace, resumed_state = _run_graph_with_effects(restored)

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == ["left-0", "right-0", "right-1"]
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(resumed_state) == _direct_iterate_fan_in_stream_projection(
        expected_state
    )
    assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
    assert resumed_state.is_complete()


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (["left", None, "left"], ["right", None], ["left", None, "left", "right", None]),
        ([], ["right", None], ["right", None]),
        ([], [], []),
    ],
    ids=["ordered-none-duplicates", "mixed-empty", "all-empty"],
)
def test_body_iterate_fan_in_matches_forced_compatibility_scheduler(
    left: list[Any], right: list[Any], expected: list[Any]
) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("left_source", "left_iterate", "left_body", left),
            ("right_source", "right_iterate", "right_body", right),
        )
    )
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=True
    )

    assert generic_trace == compatibility_trace
    assert _source_output(generic_state, "collect").collection == expected
    assert (
        _source_output(generic_state, "collect").collection == _source_output(compatibility_state, "collect").collection
    )
    if left or right:
        assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        generic_state
    ) == _direct_iterate_fan_in_execution_ref_projection(compatibility_state)
    assert _execution_token_projection(generic_state) == _execution_token_projection(compatibility_state)
    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    assert _execution_edge_projection(generic_state) == _execution_edge_projection(compatibility_state)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("fail_source_id", ["right_source", "right_iterate", "right_body"])
def test_body_iterate_fan_in_failure_blocks_collect_and_persists(
    force_compatibility_scheduler: bool, fail_source_id: str
) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("left_source", "left_iterate", "left_body", ["left"]),
            ("right_source", "right_iterate", "right_body", ["right"]),
        )
    )
    trace, state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
        fail_source_id=fail_source_id,
    )

    assert trace[-1] == fail_source_id
    assert "collect" not in trace
    assert state.has_error()
    assert state.is_complete()
    assert state.next() is None
    assert tuple(
        sorted(
            (state.prepared_source_mapping.get(execution_id, execution_id), message)
            for execution_id, message in state.errors.items()
        )
    ) == ((fail_source_id, "injected failure"),)
    restored = load_execution_state(dump_execution_state(state))
    assert _state_projection(restored) == _state_projection(state)
    assert _execution_edge_projection(restored) == _execution_edge_projection(state)
    assert _direct_iterate_fan_in_stream_projection(restored) == _direct_iterate_fan_in_stream_projection(state)
    assert _direct_iterate_fan_in_execution_ref_projection(
        restored, execution_ids=set(state.execution_refs)
    ) == _direct_iterate_fan_in_execution_ref_projection(state)
    assert _execution_token_projection(restored) == _execution_token_projection(state)
    assert _effect_ledger_projection(restored) == _effect_ledger_projection(state)
    assert restored.has_error()
    assert tuple(
        sorted(
            (restored.prepared_source_mapping.get(execution_id, execution_id), message)
            for execution_id, message in restored.errors.items()
        )
    ) == ((fail_source_id, "injected failure"),)
    assert restored.next() is None
    assert restored.is_complete()


@pytest.mark.parametrize("fail_source_id", ["right_source", "right_iterate", "right_body"])
def test_body_iterate_fan_in_failure_matches_forced_compatibility_scheduler(fail_source_id: str) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("left_source", "left_iterate", "left_body", ["left"]),
            ("right_source", "right_iterate", "right_body", ["right"]),
        )
    )
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), fail_source_id=fail_source_id
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=True,
        fail_source_id=fail_source_id,
    )

    assert generic_trace == compatibility_trace
    assert generic_state.has_error() == compatibility_state.has_error()
    assert generic_state.is_complete() == compatibility_state.is_complete()
    assert {
        generic_state.prepared_source_mapping.get(execution_id, execution_id): message
        for execution_id, message in generic_state.errors.items()
    } == {
        compatibility_state.prepared_source_mapping.get(execution_id, execution_id): message
        for execution_id, message in compatibility_state.errors.items()
    }
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        generic_state
    ) == _direct_iterate_fan_in_execution_ref_projection(compatibility_state)
    assert _execution_token_projection(generic_state) == _execution_token_projection(compatibility_state)
    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    for state in (generic_state, compatibility_state):
        assert state.has_error()
        assert "collect" not in {
            state.prepared_source_mapping.get(execution_id, execution_id) for execution_id in state.executed
        }
        assert state.is_complete()


def test_body_iterate_fan_in_rolls_back_mid_expansion_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("left_source", "left_iterate", "left_body", ["left"]),
            ("right_source", "right_iterate", "right_body", ["right"]),
        )
    )
    state = GraphExecutionState(graph=graph)
    _partial_trace, state = _run_graph_with_effects(state, stop_after=2)
    before_failure_durable = _body_fan_in_durable_projection(state)
    before_failure_runtime = _body_fan_in_runtime_projection(state)

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_right_body(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        if source_node_id == "right_body":
            raise RuntimeError("injected body fan-in planner failure")
        return original_create(self, source_node_id, *args, **kwargs)

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_right_body)
    with pytest.raises(RuntimeError, match="injected body fan-in planner failure"):
        state.next()

    assert _body_fan_in_durable_projection(state) == before_failure_durable
    assert _body_fan_in_runtime_projection(state) == before_failure_runtime

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph_with_effects(state)
    expected_trace, expected_state = _run_graph_with_effects(
        GraphExecutionState(
            graph=_body_iterate_fan_in_graph(
                branches=(
                    ("left_source", "left_iterate", "left_body", ["left"]),
                    ("right_source", "right_iterate", "right_body", ["right"]),
                )
            )
        )
    )

    assert _partial_trace + trace == expected_trace
    assert trace == ["left_iterate", "right_iterate", "left_body", "right_body", "collect"]
    assert _source_output(state, "collect").collection == ["left", "right"]
    assert _state_projection(state) == _state_projection(expected_state)
    assert _direct_iterate_fan_in_stream_projection(state) == _direct_iterate_fan_in_stream_projection(expected_state)
    assert _direct_iterate_fan_in_execution_ref_projection(state) == _direct_iterate_fan_in_execution_ref_projection(
        expected_state
    )
    assert _execution_token_projection(state) == _execution_token_projection(expected_state)
    assert _effect_ledger_projection(state) == _effect_ledger_projection(expected_state)
    assert state.is_complete()


def test_body_iterate_fan_in_unsupported_topology_uses_compatibility_fallback() -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("m_source", "m_iterate", "m_body", ["m"]),
            ("z_source", "z_iterate", "z_body", ["z"]),
            ("a_source", "a_iterate", "a_body", ["a"]),
        )
    )
    assert GraphExecutionState(graph=graph)._get_direct_iterate_collect_nodes() is None

    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=True
    )

    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter) and isinstance(
        compatibility_state._execution_scheduler, _ExecutionScheduler
    )
    assert generic_trace == compatibility_trace
    generic_collection = _source_output(generic_state, "collect").collection
    compatibility_collection = _source_output(compatibility_state, "collect").collection
    # Unsupported body-mediated fan-in stays on the legacy materializer. Its item ordering
    # is not part of this bounded planner's contract, but values (including duplicates) must
    # be retained; only the admitted two-branch planner promises lexical source ordering.
    assert sorted(generic_collection) == sorted(compatibility_collection) == ["a", "m", "z"]
    assert _execution_edge_projection(generic_state) == _execution_edge_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        generic_state
    ) == _direct_iterate_fan_in_execution_ref_projection(compatibility_state)
    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()


def test_body_iterate_fan_in_downstream_topology_stays_on_compatibility_fallback() -> None:
    graph = _body_iterate_fan_in_graph(
        branches=(
            ("right_source", "right_iterate", "right_body", ["right"]),
            ("left_source", "left_iterate", "left_body", ["left"]),
        )
    )
    graph.add_node(AnyTypeTestInvocation(id="after"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="collect", field="collection"),
            destination=EdgeConnection(node_id="after", field="value"),
        )
    )

    assert GraphExecutionState(graph=graph)._get_direct_iterate_collect_nodes() is None

    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=graph))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=True
    )

    assert generic_trace == compatibility_trace
    assert generic_trace[-2:] == ["collect", "after"]
    generic_collection = _source_output(generic_state, "collect").collection
    compatibility_collection = _source_output(compatibility_state, "collect").collection
    assert sorted(generic_collection) == sorted(compatibility_collection) == ["left", "right"]
    assert _source_output(generic_state, "after").value == generic_collection
    assert _source_output(compatibility_state, "after").value == compatibility_collection
    assert _execution_edge_projection(generic_state) == _execution_edge_projection(compatibility_state)
    assert _direct_iterate_fan_in_stream_projection(generic_state) == _direct_iterate_fan_in_stream_projection(
        compatibility_state
    )
    assert _direct_iterate_fan_in_execution_ref_projection(
        generic_state
    ) == _direct_iterate_fan_in_execution_ref_projection(compatibility_state)
    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()


def test_direct_iterate_body_collect_fresh_execution_handles_empty_input() -> None:
    state = GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=[]))
    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("canonical empty Iterate -> body -> Collect must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("canonical empty Iterate -> body -> Collect must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(state)

    assert "iterate" not in trace
    assert "body" not in trace
    assert trace[-1] == "collect"
    assert _source_output(state, "collect").collection == []
    assert state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


def test_direct_iterate_body_collect_planner_rolls_back_partial_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["first", "last"]))
    source_node = state.next()
    assert source_node is not None
    state.complete(source_node.id, source_node.invoke(Mock()))

    original_create = GraphExecutionState._create_direct_execution_node_copy
    failed = False

    def fail_after_body(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        nonlocal failed
        node = original_create(self, source_node_id, *args, **kwargs)
        if source_node_id == "body" and not failed:
            failed = True
            raise RuntimeError("injected direct planner failure")
        return node

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_after_body)
    with pytest.raises(RuntimeError, match="injected direct planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"source"}
    assert len(state.execution_graph.nodes) == 1
    assert not state.execution_graph.edges

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run(state)

    assert trace == ["iterate", "iterate", "body", "body", "collect"]
    assert _source_output(state, "collect").collection == ["first", "last"]
    assert state.is_complete()


def test_direct_iterate_body_collect_downstream_planner_rolls_back_partial_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["first", "last"], with_after=True))
    source_node = state.next()
    assert source_node is not None
    state.complete(source_node.id, source_node.invoke(Mock()))

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_downstream(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        if source_node_id == "after":
            raise RuntimeError("injected downstream planner failure")
        return original_create(self, source_node_id, *args, **kwargs)

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_downstream)
    with pytest.raises(RuntimeError, match="injected downstream planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"source"}
    assert len(state.execution_graph.nodes) == 1
    assert not state.execution_graph.edges

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph(state)

    assert trace == ["iterate", "iterate", "body", "body", "collect", "after"]
    assert _source_output(state, "after").value == ["first", "last"]
    assert state.is_complete()


@pytest.mark.parametrize(
    "collection",
    [
        ["first", None, "last"],
        [],
    ],
    ids=["ordered-values-including-none", "empty"],
)
def test_direct_iterate_body_collect_matches_forced_compatibility_scheduler(collection: list[Any]) -> None:
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection))
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert _source_output(generic_state, "collect").collection == collection
    assert _source_output(compatibility_state, "collect").collection == collection
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_direct_iterate_body_collect_partial_dump_load_resume_matches_fresh_execution(
    force_compatibility_scheduler: bool,
) -> None:
    collection = ["first", None, "last"]
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=2,
    )

    restored = load_execution_state(dump_execution_state(partial_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(
        restored,
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == collection
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)
    if force_compatibility_scheduler:
        assert isinstance(resumed_state._execution_scheduler, _ExecutionScheduler)
    else:
        assert isinstance(resumed_state._execution_scheduler, _GenericGraphSchedulerAdapter)


def test_direct_iterate_body_collect_empty_checkpoint_rehydrates_without_materializer() -> None:
    _partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=[])), stop_after=1
    )
    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("empty canonical checkpoint must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("empty canonical checkpoint must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert resumed_trace == ["collect"]
    assert _source_output(resumed_state, "collect").collection == []
    assert resumed_state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


def test_direct_iterate_body_collect_failure_rehydrates_pending_state_without_replanning() -> None:
    trace, failed_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["first", "last"])),
        fail_source_id="body",
    )
    assert trace[0] == "source"
    assert trace.count("iterate") == 2
    assert trace[-1] == "body"
    assert failed_state.has_error()

    restored = load_execution_state(dump_execution_state(failed_state))
    assert restored.has_error()
    assert restored.source_prepared_mapping.get("collect")
    assert restored.is_complete()


def test_direct_iterate_body_collect_with_downstream_consumer_uses_private_planner() -> None:
    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("direct Iterate -> body -> Collect -> after must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("direct downstream Collect must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(
            GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["value"], with_after=True))
        )

    assert trace[-1] == "after"
    assert _source_output(state, "after").value == ["value"]
    assert state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


def test_direct_iterate_body_collect_two_downstream_consumers_admits_exact_shape() -> None:
    state = GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["value"], downstream_count=2))

    assert len(state.graph.nodes) == 6
    assert len(state.graph.edges) == 5
    assert state._get_direct_iterate_collect_nodes() == (
        "source",
        "iterate",
        "body",
        "collect",
        ("after_1", "after_2"),
    )
    assert state._can_use_direct_iterate_collect_planner()


def test_direct_iterate_body_collect_three_downstream_consumers_uses_private_planner() -> None:
    state = GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["value"], downstream_count=3))
    assert state._get_direct_iterate_collect_nodes() == (
        "source",
        "iterate",
        "body",
        "collect",
        ("after_1", "after_2", "after_3"),
    )
    assert state._can_use_direct_iterate_collect_planner()

    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("three direct downstream consumers must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("three direct downstream consumers must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(state)

    assert trace == ["source", "iterate", "body", "collect", "after_1", "after_2", "after_3"]
    for downstream_id in ("after_1", "after_2", "after_3"):
        assert _source_output(state, downstream_id).value == ["value"]
    assert state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


@pytest.mark.parametrize("collection", [["first", None, "last"], []], ids=["ordered-none", "empty"])
def test_direct_iterate_body_collect_three_downstream_consumers_matches_compatibility(
    collection: list[Any],
) -> None:
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=3))
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=3)),
        force_compatibility_scheduler=True,
    )

    expected_trace = ["source"] + ["iterate"] * len(collection) + ["body"] * len(collection)
    expected_trace += ["collect", "after_1", "after_2", "after_3"]
    assert generic_trace == expected_trace
    assert generic_trace[:-3] == compatibility_trace[:-3]
    assert sorted(generic_trace[-3:]) == sorted(compatibility_trace[-3:]) == ["after_1", "after_2", "after_3"]
    for state in (generic_state, compatibility_state):
        assert _source_output(state, "collect").collection == collection
        for downstream_id in ("after_1", "after_2", "after_3"):
            assert _source_output(state, downstream_id).value == collection
        assert state.is_complete()


def test_direct_iterate_body_collect_two_downstream_consumers_uses_private_planner() -> None:
    with (
        patch.object(
            graph_module._ExecutionMaterializer,
            "prepare",
            side_effect=AssertionError("two direct downstream consumers must not use materializer.prepare"),
        ) as prepare,
        patch.object(
            graph_module._ExecutionMaterializer,
            "_get_collect_iteration_mapping_groups",
            side_effect=AssertionError("two direct downstream consumers must not group collector inputs"),
        ) as group_collector_inputs,
    ):
        trace, state = _run_graph(
            GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=["value"], downstream_count=2))
        )

    assert trace == ["source", "iterate", "body", "collect", "after_1", "after_2"]
    assert _source_output(state, "after_1").value == ["value"]
    assert _source_output(state, "after_2").value == ["value"]
    assert state.is_complete()
    prepare.assert_not_called()
    group_collector_inputs.assert_not_called()


@pytest.mark.parametrize("collection", [["first", None, "last"], []], ids=["ordered-none", "empty"])
def test_direct_iterate_body_collect_two_downstream_consumers_matches_compatibility(
    collection: list[Any],
) -> None:
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=2))
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=2)),
        force_compatibility_scheduler=True,
    )

    expected_trace = ["source"] + ["iterate"] * len(collection) + ["body"] * len(collection)
    expected_trace += ["collect", "after_1", "after_2"]
    assert generic_trace == expected_trace
    assert generic_trace[:-2] == compatibility_trace[:-2]
    assert sorted(generic_trace[-2:]) == sorted(compatibility_trace[-2:]) == ["after_1", "after_2"]
    for state in (generic_state, compatibility_state):
        assert _source_output(state, "collect").collection == collection
        assert _source_output(state, "after_1").value == collection
        assert _source_output(state, "after_2").value == collection
        assert state.is_complete()


def test_direct_iterate_body_collect_two_downstream_consumers_rolls_back_partial_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GraphExecutionState(
        graph=_direct_iterate_body_collect_graph(collection=["first", "last"], downstream_count=2)
    )
    source_node = state.next()
    assert source_node is not None
    state.complete(source_node.id, source_node.invoke(Mock()))

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_second_downstream(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        if source_node_id == "after_2":
            raise RuntimeError("injected second downstream planner failure")
        return original_create(self, source_node_id, *args, **kwargs)

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_second_downstream)
    with pytest.raises(RuntimeError, match="injected second downstream planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"source"}
    assert len(state.execution_graph.nodes) == 1
    assert not state.execution_graph.edges

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph(state)

    assert trace == ["iterate", "iterate", "body", "body", "collect", "after_1", "after_2"]
    assert _source_output(state, "after_1").value == ["first", "last"]
    assert _source_output(state, "after_2").value == ["first", "last"]
    assert state.is_complete()


def test_direct_iterate_body_collect_three_downstream_consumers_rolls_back_partial_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GraphExecutionState(
        graph=_direct_iterate_body_collect_graph(collection=["first", "last"], downstream_count=3)
    )
    source_node = state.next()
    assert source_node is not None
    state.complete(source_node.id, source_node.invoke(Mock()))

    original_create = GraphExecutionState._create_direct_execution_node_copy

    def fail_at_third_downstream(self: GraphExecutionState, source_node_id: str, *args: Any, **kwargs: Any):
        if source_node_id == "after_3":
            raise RuntimeError("injected third downstream planner failure")
        return original_create(self, source_node_id, *args, **kwargs)

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", fail_at_third_downstream)
    with pytest.raises(RuntimeError, match="injected third downstream planner failure"):
        state.next()

    assert set(state.source_prepared_mapping) == {"source"}
    assert len(state.execution_graph.nodes) == 1
    assert not state.execution_graph.edges

    monkeypatch.setattr(GraphExecutionState, "_create_direct_execution_node_copy", original_create)
    trace, state = _run_graph(state)

    assert trace == ["iterate", "iterate", "body", "body", "collect", "after_1", "after_2", "after_3"]
    for downstream_id in ("after_1", "after_2", "after_3"):
        assert _source_output(state, downstream_id).value == ["first", "last"]
    assert state.is_complete()


def test_direct_iterate_body_collect_two_downstream_consumers_checkpoint_rehydrates() -> None:
    collection = ["first", None, "last"]
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=2))
    )
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=2)),
        stop_after=3,
    )

    resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == collection
    assert _source_output(resumed_state, "after_1").value == collection
    assert _source_output(resumed_state, "after_2").value == collection
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_direct_iterate_body_collect_three_downstream_consumers_checkpoint_rehydrates() -> None:
    collection = ["first", None, "last"]
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=3))
    )
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, downstream_count=3)),
        stop_after=3,
    )

    resumed_trace, resumed_state = _run_graph(load_execution_state(dump_execution_state(partial_state)))

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == collection
    for downstream_id in ("after_1", "after_2", "after_3"):
        assert _source_output(resumed_state, downstream_id).value == collection
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_direct_iterate_body_collect_with_downstream_consumer_matches_forced_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph(
        GraphExecutionState(
            graph=_direct_iterate_body_collect_graph(collection=["first", None, "last"], with_after=True)
        )
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(
            graph=_direct_iterate_body_collect_graph(collection=["first", None, "last"], with_after=True)
        ),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace
    assert generic_trace[-2:] == ["collect", "after"]
    assert _source_output(generic_state, "after").value == ["first", None, "last"]
    assert _source_output(compatibility_state, "after").value == ["first", None, "last"]
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_direct_iterate_body_collect_downstream_checkpoint_after_none_item_rehydrates() -> None:
    collection = ["first", None, "last"]
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, with_after=True))
    )
    partial_trace, partial_state = _run_graph(
        GraphExecutionState(graph=_direct_iterate_body_collect_graph(collection=collection, with_after=True)),
        stop_after=3,
    )

    assert partial_trace == ["source", "iterate", "iterate"]
    iterate_exec_id = next(
        exec_node_id
        for exec_node_id, source_node_id in partial_state.prepared_source_mapping.items()
        if source_node_id == "iterate"
        and exec_node_id in partial_state.results
        and partial_state.results[exec_node_id].index == 1  # type: ignore[union-attr]
    )
    snapshot = dump_execution_state(partial_state)
    assert snapshot["results"][iterate_exec_id]["item"] is None

    resumed_trace, resumed_state = _run_graph(load_execution_state(snapshot))

    assert partial_trace + resumed_trace == expected_trace
    assert _source_output(resumed_state, "collect").collection == collection
    assert _source_output(resumed_state, "after").value == collection
    assert resumed_state.is_complete()
    assert _state_projection(resumed_state) == _state_projection(expected_state)


def test_direct_flat_for_completion_persists_continuations_and_result_outputs() -> None:
    trace, state = _run(GraphExecutionState(graph=_flat_for_graph()))

    assert trace == ["for", "body", "return", "for", "body", "return"]
    snapshot = dump_execution_state(state)
    restored = load_execution_state(snapshot)
    final_for_id = max(
        state.source_prepared_mapping["for"],
        key=lambda exec_node_id: state.execution_graph.get_node(exec_node_id).index,
    )
    final_output = state.results[final_for_id]

    assert snapshot["execution_effects"]
    assert final_output.output_collection == [11, 12]
    assert snapshot["execution_refs"] == {}
    assert restored.execution_tokens == {}
    assert restored.execution_refs
    assert restored.results[final_for_id].output_collection == [11, 12]
    assert restored.results[final_for_id].final_state == final_output.final_state
    assert sorted(
        (effect.operation, effect.continuation_kind)
        for effects in state.execution_effects.values()
        for effect in effects
        if effect.kind == "continuation"
    ) == [("complete", "for"), ("complete", "for"), ("start", "for"), ("start", "for")]
    assert restored.is_complete()


def test_legacy_flat_for_snapshot_uses_compatibility_scheduler() -> None:
    _trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph()),
        stop_after=1,
    )
    snapshot = dump_execution_state(partial_state)
    snapshot.pop("execution_state_version")
    snapshot.pop("execution_effects")

    restored = load_execution_state(snapshot)
    migrated = load_execution_state(dump_execution_state(restored))

    assert isinstance(restored._scheduler(), _ExecutionScheduler)
    remaining_trace, restored = _run(restored)
    migrated_trace, migrated = _run(migrated)
    assert remaining_trace == ["body", "return", "for", "body", "return"]
    assert migrated_trace == remaining_trace
    assert restored.is_complete()
    assert migrated.is_complete()
    assert _final_for_output(restored).output_collection == [11, 12]
    assert _final_for_output(migrated).output_collection == [11, 12]


def test_terminal_legacy_flat_for_snapshot_can_be_resaved_and_reloaded() -> None:
    _trace, state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph()))
    snapshot = dump_execution_state(state)
    snapshot.pop("execution_state_version")
    snapshot.pop("execution_effects")

    restored = load_execution_state(snapshot)
    migrated = load_execution_state(dump_execution_state(restored))

    assert restored.execution_effects == {}
    assert migrated.is_complete()
    assert _final_for_output(migrated).output_collection == [11, 12]


def test_failed_direct_completion_does_not_persist_a_reference() -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="add", a=1, b=2))
    state = GraphExecutionState(graph=graph)
    node = state.next()
    assert isinstance(node, AddInvocation)
    before = dump_execution_state(state)

    with pytest.raises(TypeError, match="does not belong to execution node"):
        state.complete(node.id, BooleanOutput(value=True))

    assert dump_execution_state(state) == before


def test_flat_for_fresh_execution_releases_after_loop_consumer() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(with_after=True)),
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(with_after=True)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == ["for", "body", "return", "for", "body", "return", "after"]
    after_id = next(
        exec_node_id
        for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
        if source_node_id == "after"
    )
    assert generic_state.results[after_id].value == [11, 12]
    assert compatibility_state.results[
        next(
            exec_node_id
            for exec_node_id, source_node_id in compatibility_state.prepared_source_mapping.items()
            if source_node_id == "after"
        )
    ].value == [11, 12]
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)


def test_flat_for_none_output_matches_compatibility_scheduler() -> None:
    graph = _flat_for_graph(collection=[None, None], body_returns_none=True)
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=graph.model_copy(deep=True)))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == ["for", "body", "return", "for", "body", "return"]
    assert _final_for_output(generic_state).output_collection == [None, None]
    assert _final_for_output(compatibility_state).output_collection == [None, None]
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _execution_identity_projection(generic_state) == _execution_identity_projection(compatibility_state)
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)


def test_flat_for_apply_path_matches_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph(with_after=True)))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(with_after=True)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == ["for", "body", "return", "for", "body", "return", "after"]
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    assert _effect_ledger_projection(generic_state) == _effect_ledger_projection(compatibility_state)
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)
    for state in (generic_state, compatibility_state):
        after_id = next(
            execution_id for execution_id, source_id in state.prepared_source_mapping.items() if source_id == "after"
        )
        assert state.results[after_id].value == [11, 12]
        assert _final_for_output(state).output_collection == [11, 12]

        continuations = sorted(
            state._generic_runtime().continuations.values(), key=lambda continuation: continuation.frame.iteration_path
        )
        assert [
            (
                state.prepared_source_mapping[continuation.owner_id],
                continuation.kind,
                continuation.status,
                tuple(continuation.frame.iteration_path),
                continuation.frame.state_id,
                continuation.frame.workflow_call_depth,
            )
            for continuation in continuations
        ] == [
            ("for", "for", "completed", (0,), state.id, 0),
            ("for", "for", "completed", (1,), state.id, 0),
        ]
        continuation_effects = sorted(
            (
                state.prepared_source_mapping[effect.execution_ref.node_id],
                effect.operation,
                effect.continuation_kind,
                tuple(effect.execution_ref.frame),
            )
            for effects in state.execution_effects.values()
            for effect in effects
            if effect.kind == "continuation"
        )
        assert continuation_effects == [
            ("for", "start", "for", (0,)),
            ("for", "start", "for", (1,)),
            ("return", "complete", "for", (0,)),
            ("return", "complete", "for", (1,)),
        ]


def test_flat_for_apply_partial_rehydration_preserves_continuation_runtime() -> None:
    graph = _flat_for_graph(with_after=True, collection=[None, None], body_returns_none=True)
    resumed_projections: list[tuple[Any, ...]] = []

    for force_compatibility_scheduler in (False, True):
        expected_trace, expected_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph.model_copy(deep=True)),
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        partial_trace, partial_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph.model_copy(deep=True)),
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after_source="return",
        )
        restored = load_execution_state(dump_execution_state(partial_state))
        if force_compatibility_scheduler:
            _restore_compatibility_scheduler(restored)

        assert _effect_ledger_projection(restored) == _effect_ledger_projection(partial_state)
        # Rehydration reconstructs references for all prepared nodes, while the partial in-memory
        # state only has references for nodes reached so far. Compare the durable token/effect projection.
        assert _execution_token_projection(restored) == _execution_token_projection(partial_state)
        _assert_execution_identity_consistent(restored)
        assert any(
            (effect.get("kind") if isinstance(effect, dict) else effect.kind) == "continuation"
            and (effect.get("operation") if isinstance(effect, dict) else effect.operation) == "complete"
            and (effect.get("payload") if isinstance(effect, dict) else effect.payload)
            == {"output": None, "state": None, "continue_condition": True}
            for effects in restored.execution_effects.values()
            for effect in effects
        )

        remaining_trace, resumed_state = _run_graph_with_effects(
            restored,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )

        assert partial_trace + remaining_trace == expected_trace
        assert _state_projection(resumed_state) == _state_projection(expected_state)
        assert _continuation_projection(resumed_state) == _continuation_projection(expected_state)
        assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
        assert _execution_token_projection(resumed_state) == _execution_token_projection(expected_state)
        assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
        assert _final_for_output(resumed_state).output_collection == [None, None]
        _assert_execution_identity_consistent(resumed_state)
        if force_compatibility_scheduler:
            assert isinstance(resumed_state._execution_scheduler, _ExecutionScheduler)
        else:
            assert isinstance(resumed_state._execution_scheduler, _GenericGraphSchedulerAdapter)
        resumed_projections.append(
            (
                _state_projection(resumed_state),
                _continuation_projection(resumed_state),
                _effect_ledger_projection(resumed_state),
                _execution_identity_projection(resumed_state),
            )
        )

    assert resumed_projections[0] == resumed_projections[1]


@pytest.mark.parametrize(
    ("fail_source_id", "expected_trace"),
    [
        ("body", ["for", "body"]),
        ("return", ["for", "body", "return"]),
    ],
)
def test_flat_for_failure_matches_compatibility_scheduler(fail_source_id: str, expected_trace: list[str]) -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph()),
        fail_source_id=fail_source_id,
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph()),
        force_compatibility_scheduler=True,
        fail_source_id=fail_source_id,
    )

    assert generic_trace == compatibility_trace == expected_trace
    for state in (generic_state, compatibility_state):
        assert state.next() is None
        assert {
            state.prepared_source_mapping.get(node_id, node_id): message for node_id, message in state.errors.items()
        } == {fail_source_id: "injected failure"}
        assert state.is_complete()
        assert sum(len(effects) for effects in state.execution_effects.values()) == 1
        assert all(item.status == "running" for item in state._generic_runtime().continuations.values())
        _assert_execution_identity_consistent(state)
        restored = load_execution_state(dump_execution_state(state))
        if isinstance(state._execution_scheduler, _ExecutionScheduler):
            _restore_compatibility_scheduler(restored)
        assert _effect_ledger_projection(restored) == _effect_ledger_projection(state)
        assert _continuation_projection(restored) == _continuation_projection(state)
        _assert_execution_identity_consistent(restored)
        assert {
            state.prepared_source_mapping.get(node_id, node_id): message for node_id, message in restored.errors.items()
        } == {fail_source_id: "injected failure"}
        assert restored.next() is None
        assert restored.is_complete()
        if isinstance(state._execution_scheduler, _ExecutionScheduler):
            assert isinstance(restored._execution_scheduler, _ExecutionScheduler)
        else:
            assert restored._execution_scheduler is None
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


@pytest.mark.parametrize("stop_after_source", ["for", "body"])
def test_flat_for_partial_rehydration_matches_compatibility_scheduler(stop_after_source: str) -> None:
    graph = _flat_for_graph()
    expected_trace, expected_state = _run_graph_with_effects(GraphExecutionState(graph=graph.model_copy(deep=True)))
    resumed_projections: list[tuple[Any, ...]] = []

    for force_compatibility_scheduler in (False, True):
        partial_trace, partial_state = _run_graph_with_effects(
            GraphExecutionState(graph=graph.model_copy(deep=True)),
            stop_after_source=stop_after_source,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        snapshot = dump_execution_state(partial_state)
        restored = load_execution_state(snapshot)
        if force_compatibility_scheduler:
            _restore_compatibility_scheduler(restored)

        remaining_trace, resumed_state = _run_graph_with_effects(
            restored,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )

        assert partial_trace + remaining_trace == expected_trace
        assert _state_projection(resumed_state) == _state_projection(expected_state)
        # Rehydration reconstructs durable execution references for all prepared nodes; a fresh
        # in-memory run does not retain those references after terminal cleanup. Compare durable
        # token/effect state and continuation records instead.
        assert _execution_token_projection(resumed_state) == _execution_token_projection(expected_state)
        assert _continuation_projection(resumed_state) == _continuation_projection(expected_state)
        assert _effect_ledger_projection(resumed_state) == _effect_ledger_projection(expected_state)
        _assert_execution_identity_consistent(resumed_state)
        if force_compatibility_scheduler:
            assert isinstance(resumed_state._execution_scheduler, _ExecutionScheduler)
        else:
            assert isinstance(resumed_state._execution_scheduler, _GenericGraphSchedulerAdapter)
        resumed_projections.append(
            (
                _state_projection(resumed_state),
                _continuation_projection(resumed_state),
                _effect_ledger_projection(resumed_state),
            )
        )

    assert resumed_projections[0] == resumed_projections[1]


def test_flat_for_frame_and_continuation_identity_matches_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph()), stop_after=4)
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph()),
        force_compatibility_scheduler=True,
        stop_after=4,
    )

    assert generic_trace == compatibility_trace == ["for", "body", "return", "for"]
    assert _execution_identity_projection(generic_state) == _execution_identity_projection(compatibility_state)
    assert _continuation_projection(generic_state) == _continuation_projection(compatibility_state)
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)
    for state in (generic_state, compatibility_state):
        continuations = sorted(
            state._generic_runtime().continuations.values(), key=lambda item: item.frame.iteration_path
        )
        assert len(continuations) == 2
        assert [tuple(item.frame.iteration_path) for item in continuations] == [(0,), (1,)]
        assert {state.prepared_source_mapping[item.owner_id] for item in continuations} == {"for"}
        assert {item.frame.state_id for item in continuations} == {state.id}
        assert {item.frame.workflow_call_depth for item in continuations} == {0}
        frame_ids = [item.frame.frame_id for item in continuations]
        assert all(frame_ids)
        assert len(set(frame_ids)) == len(frame_ids)
        assert all(
            item.frame.model_dump(mode="json")
            == state._expected_execution_ref(item.owner_id).frame.model_dump(mode="json")
            for item in continuations
        )
        assert [item.status for item in continuations] == ["completed", "running"]
        _assert_execution_identity_consistent(state)

    generic_frames = {item.frame.frame_id for item in generic_state._generic_runtime().continuations.values()}
    compatibility_frames = {
        item.frame.frame_id for item in compatibility_state._generic_runtime().continuations.values()
    }
    assert generic_frames.isdisjoint(compatibility_frames)

    other_trace, other_state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph()), stop_after=4)
    assert other_trace == generic_trace
    other_frames = {item.frame.frame_id for item in other_state._generic_runtime().continuations.values()}
    generic_frames = {item.frame.frame_id for item in generic_state._generic_runtime().continuations.values()}
    assert other_frames.isdisjoint(generic_frames)


def test_empty_literal_flat_for_uses_generic_scheduler() -> None:
    state = GraphExecutionState(graph=_flat_for_graph(collection=[]))

    assert state._can_use_generic_scheduler()
    assert isinstance(state._scheduler(), _GenericGraphSchedulerAdapter)


def test_empty_literal_flat_for_matches_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph_with_effects(GraphExecutionState(graph=_flat_for_graph(collection=[])))
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(collection=[])),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == []
    assert _final_for_output(generic_state).output_collection == []
    assert _final_for_output(compatibility_state).output_collection == []
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)


def test_input_driven_empty_flat_for_uses_generic_scheduler_and_exact_terminal_semantics() -> None:
    state = GraphExecutionState(graph=_flat_for_graph(input_collection=[]))

    assert state._can_use_generic_scheduler()
    trace, state = _run_graph_with_effects(state)

    assert trace == ["collection"]
    assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    final_output = _final_for_output(state)
    assert final_output.item is None
    assert final_output.index == -1
    assert final_output.total == 0
    assert final_output.state == LoopState()
    assert final_output.output_collection == []
    assert final_output.final_state == LoopState()
    assert "body" not in state.source_prepared_mapping
    assert "return" not in state.source_prepared_mapping
    assert state.is_complete()
    assert list(state._generic_runtime().continuations.values()) == []
    _assert_execution_identity_consistent(state)


def test_input_driven_empty_flat_for_matches_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(input_collection=[]))
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(input_collection=[])),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == ["collection"]
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    _assert_execution_identity_consistent(generic_state)
    _assert_execution_identity_consistent(compatibility_state)


def test_input_driven_empty_flat_for_checkpoint_after_producer_does_not_replay() -> None:
    expected_trace, expected_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(input_collection=[]))
    )
    partial_trace, partial_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(input_collection=[])),
        stop_after_source="collection",
    )

    restored = load_execution_state(dump_execution_state(partial_state))
    resumed_trace, restored = _run_graph_with_effects(restored)
    terminal_reload = load_execution_state(dump_execution_state(restored))

    assert expected_trace == partial_trace == ["collection"]
    assert resumed_trace == []
    assert isinstance(restored._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert _state_projection(restored) == _state_projection(expected_state)
    assert terminal_reload.is_complete()
    assert _state_projection(terminal_reload) == _state_projection(restored)
    assert _final_for_output(terminal_reload).output_collection == []
    _assert_execution_identity_consistent(restored)
    _assert_execution_identity_consistent(terminal_reload)


def test_input_driven_empty_flat_for_with_downstream_remains_compatibility_owned() -> None:
    state = GraphExecutionState(graph=_flat_for_graph(input_collection=[], with_after=True))

    assert state._can_use_generic_scheduler() is False
    assert isinstance(state._scheduler(), _ExecutionScheduler)


def test_input_driven_empty_flat_for_with_index_body_edge_remains_compatibility_owned() -> None:
    graph = _flat_for_graph(input_collection=[])
    body_edge = next(edge for edge in graph.edges if edge.destination.node_id == "body")
    graph.delete_edge(body_edge)
    graph.add_edge(create_edge("for", "index", "body", body_edge.destination.field))

    state = GraphExecutionState(graph=graph)

    assert state._can_use_generic_scheduler() is False


def test_input_driven_empty_flat_for_with_wrong_return_edge_remains_compatibility_owned() -> None:
    graph = _flat_for_graph(input_collection=[])
    graph.delete_node("body")
    graph.add_node(StateSetInvocation(id="body"))
    graph.add_edge(create_edge("for", "item", "body", "value"))
    graph.add_edge(create_edge("body", "state", "return", "state"))

    state = GraphExecutionState(graph=graph)

    assert state._can_use_generic_scheduler() is False


def test_input_driven_flat_for_uses_generic_scheduler() -> None:
    state = GraphExecutionState(graph=_flat_for_graph(input_collection=[3, 7]))

    assert state._can_use_generic_scheduler()
    assert isinstance(state._scheduler(), _GenericGraphSchedulerAdapter)


def test_input_driven_flat_for_matches_compatibility_scheduler() -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(input_collection=[3, 7]))
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_graph(input_collection=[3, 7])),
        force_compatibility_scheduler=True,
    )

    assert (
        generic_trace
        == compatibility_trace
        == [
            "collection",
            "for",
            "body",
            "return",
            "for",
            "body",
            "return",
        ]
    )
    assert _final_for_output(generic_state).output_collection == [13, 17]
    assert _final_for_output(compatibility_state).output_collection == [13, 17]
    assert generic_state.is_complete()
    assert compatibility_state.is_complete()
    assert isinstance(generic_state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert isinstance(compatibility_state._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)

    restored_generic = load_execution_state(dump_execution_state(generic_state))
    restored_compatibility = load_execution_state(dump_execution_state(compatibility_state))
    _restore_compatibility_scheduler(restored_compatibility)
    assert isinstance(restored_generic._scheduler(), _GenericGraphSchedulerAdapter)
    assert isinstance(restored_compatibility._execution_scheduler, _ExecutionScheduler)
    assert _state_projection(restored_generic) == _state_projection(generic_state)
    assert _state_projection(restored_compatibility) == _state_projection(compatibility_state)
    _assert_execution_identity_consistent(restored_generic)
    _assert_execution_identity_consistent(restored_compatibility)


@pytest.mark.parametrize(
    ("continue_condition", "expected_trace", "expected_collection", "expected_state"),
    [
        (True, ["for", "body", "return"] * 3, [1, 2, 3], {"count": 3}),
        (False, ["for", "body", "return"], [1], {"count": 1}),
    ],
)
def test_flat_for_fresh_execution_matches_state_and_break_semantics(
    continue_condition: bool,
    expected_trace: list[str],
    expected_collection: list[int],
    expected_state: dict[str, int],
) -> None:
    generic_trace, generic_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_state_graph(continue_condition)),
    )
    compatibility_trace, compatibility_state = _run_graph_with_effects(
        GraphExecutionState(graph=_flat_for_state_graph(continue_condition)),
        force_compatibility_scheduler=True,
    )

    assert generic_trace == compatibility_trace == expected_trace
    final_for_id = max(
        (
            exec_node_id
            for exec_node_id, source_node_id in generic_state.prepared_source_mapping.items()
            if source_node_id == "for"
        ),
        key=lambda exec_node_id: generic_state.execution_graph.get_node(exec_node_id).index,
    )
    final_for_output = generic_state.results[final_for_id]
    assert final_for_output.output_collection == expected_collection
    assert final_for_output.final_state == LoopState(values=expected_state)
    assert _state_projection(generic_state) == _state_projection(compatibility_state)
    _assert_generic_and_compatibility_schedulers(generic_state, compatibility_state)


def test_nested_if_checkpoint_restore_matches_compatibility_scheduler() -> None:
    graph = _nested_if_graph()
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=graph.model_copy(deep=True)))

    for force_compatibility_scheduler in (False, True):
        checkpoint_trace, checkpoint_state = _run_graph(
            GraphExecutionState(graph=graph.model_copy(deep=True)),
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after=4,
        )
        restored = load_execution_state(dump_execution_state(checkpoint_state))
        if force_compatibility_scheduler:
            _restore_compatibility_scheduler(restored)
        remaining_trace, restored_state = _run_graph(
            restored,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )

        assert checkpoint_trace + remaining_trace == expected_trace
        assert _state_projection(restored_state) == _state_projection(expected_state)
        assert _activation_projection(restored_state) == _activation_projection(expected_state)
        assert restored_state.is_complete()


def test_nested_if_failure_round_trip_matches_compatibility_scheduler() -> None:
    expected_trace = ["outer_condition", "inner_condition", "outer_false", "inner_true", "inner_false"]
    expected_errors = {"inner_false": "injected failure"}

    generic_trace, generic_state = _run_graph(
        GraphExecutionState(graph=_nested_if_graph()),
        fail_source_id="inner_false",
    )
    compatibility_trace, compatibility_state = _run_graph(
        GraphExecutionState(graph=_nested_if_graph()),
        force_compatibility_scheduler=True,
        fail_source_id="inner_false",
    )

    assert generic_trace == compatibility_trace == expected_trace
    assert generic_state.next() is None
    assert compatibility_state.next() is None
    for state in (generic_state, compatibility_state):
        assert {
            state.prepared_source_mapping.get(execution_id, execution_id): message
            for execution_id, message in state.errors.items()
        } == expected_errors
        result_sources = {state.prepared_source_mapping[execution_id] for execution_id in state.results}
        assert "inner_if" not in result_sources
        assert "outer_if" not in result_sources
        assert "sink" not in result_sources
    assert _state_projection(generic_state) == _state_projection(compatibility_state)

    restored_generic = load_execution_state(dump_execution_state(generic_state))
    restored_compatibility = load_execution_state(dump_execution_state(compatibility_state))
    _restore_compatibility_scheduler(restored_compatibility)
    assert restored_generic.next() is None
    assert restored_compatibility.next() is None
    assert _state_projection(restored_generic) == _state_projection(restored_compatibility)


def test_static_dag_checkpoint_restore_has_matching_remaining_trace() -> None:
    expected_trace, expected_state = _run(_load_fixture())

    for force_compatibility_scheduler in (False, True):
        checkpoint_trace, checkpoint_state = _run(
            _load_fixture(),
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after=1,
        )
        restored = load_execution_state(dump_execution_state(checkpoint_state))
        remaining_trace, restored_state = _run(
            restored,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )

        assert checkpoint_trace + remaining_trace == expected_trace
        assert restored_state.is_complete()
        assert _state_projection(restored_state) == _state_projection(expected_state)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_inflight_checkpoint_replays_claimed_work_after_rehydrate(force_compatibility_scheduler: bool) -> None:
    state = _load_fixture()
    if force_compatibility_scheduler:
        object.__setattr__(state, "_execution_scheduler", _ExecutionScheduler(state))

    claimed = state.next()
    assert claimed is not None
    snapshot = dump_execution_state(state)
    restored = load_execution_state(snapshot)
    if force_compatibility_scheduler:
        object.__setattr__(restored, "_execution_scheduler", _ExecutionScheduler(restored))

    replayed = restored.next()
    assert replayed is not None
    assert state.prepared_source_mapping[claimed.id] == "left"
    assert restored.prepared_source_mapping[replayed.id] == "left"
    assert restored.executed == set()


def test_injected_failure_stops_both_schedulers_without_further_scheduling() -> None:
    for trace, state in _run_both(fail_source_id="right"):
        assert trace == ["left", "right"]
        assert {
            state.prepared_source_mapping.get(node_id, node_id): message for node_id, message in state.errors.items()
        } == {"right": "injected failure"}
        assert state.next() is None
        assert "join" not in state.results


def test_injected_failure_round_trip_preserves_both_scheduler_terminal_state() -> None:
    generic, compatibility = _run_both(fail_source_id="right")
    restored_generic = load_execution_state(dump_execution_state(generic[1]))
    restored_compatibility = load_execution_state(dump_execution_state(compatibility[1]))
    _restore_compatibility_scheduler(restored_compatibility)

    assert restored_generic.next() is None
    assert restored_compatibility.next() is None
    assert restored_generic.is_complete()
    assert restored_compatibility.is_complete()
    assert _state_projection(restored_generic) == _state_projection(restored_compatibility)


def test_real_invocation_failure_round_trip_preserves_both_scheduler_terminal_state() -> None:
    expected_error = "This invocation is supposed to fail"
    terminal_states: list[tuple[str, bool, bool]] = []

    for force_compatibility_scheduler in (False, True):
        graph = Graph()
        graph.add_node(ErrorInvocation(id="error"))
        state = GraphExecutionState(graph=graph)
        if force_compatibility_scheduler:
            state._execution_scheduler = _ExecutionScheduler(state)

        node = state.next()
        assert node is not None
        with pytest.raises(Exception) as invocation_error:
            node.invoke(Mock())
        assert str(invocation_error.value) == expected_error
        state.set_node_error(node.id, str(invocation_error.value))

        assert state.next() is None
        assert state.is_complete()
        assert {
            state.prepared_source_mapping.get(node_id, node_id): message for node_id, message in state.errors.items()
        } == {"error": expected_error}

        restored = load_execution_state(dump_execution_state(state))
        if force_compatibility_scheduler:
            _restore_compatibility_scheduler(restored)

        assert restored.errors == state.errors
        assert restored.next() is None
        assert restored.is_complete()
        terminal_states.append((str(next(iter(restored.errors.values()))), True, restored.is_complete()))

    assert terminal_states == [(expected_error, True, True), (expected_error, True, True)]


@pytest.mark.parametrize("fixture_name", ["static_dag_partial_v1.json", "static_dag_failed_v1.json"])
def test_durable_snapshot_corpus_round_trips_without_losing_terminal_state(fixture_name: str) -> None:
    state = _load_fixture(fixture_name)
    restored = load_execution_state(dump_execution_state(state))

    assert restored.id == state.id
    assert restored.executed == state.executed
    assert restored.executed_history == state.executed_history
    assert restored.errors == state.errors
    assert restored.indegree == state.indegree

    if state.errors:
        for force_compatibility_scheduler in (False, True):
            candidate = load_execution_state(dump_execution_state(state))
            if force_compatibility_scheduler:
                _restore_compatibility_scheduler(candidate)
            assert candidate.next() is None
            assert candidate.is_complete()
        generic = load_execution_state(dump_execution_state(state))
        compatibility = load_execution_state(dump_execution_state(state))
        _restore_compatibility_scheduler(compatibility)
        assert _state_projection(generic) == _state_projection(compatibility)
    else:
        generic_trace, generic_state = _run(restored)
        compatibility_trace, compatibility_state = _run(
            load_execution_state(dump_execution_state(state)),
            force_compatibility_scheduler=True,
        )
        assert generic_trace == compatibility_trace == ["right", "join"]
        assert generic_state.is_complete()
        assert compatibility_state.is_complete()


def test_fixture_is_versioned_and_future_versions_are_explicitly_rejected() -> None:
    with FIXTURE_PATH.open(encoding="utf-8") as fixture:
        snapshot = json.load(fixture)

    assert snapshot["execution_state_version"] == 1
    restored = load_execution_state(snapshot)
    assert restored.id == "fixture-state"
    assert dump_execution_state(restored)["execution_state_version"] == CURRENT_EXECUTION_STATE_VERSION

    future_snapshot = dict(snapshot)
    future_snapshot["execution_state_version"] = CURRENT_EXECUTION_STATE_VERSION + 1
    with pytest.raises(UnsupportedExecutionStateVersionError, match="newer than supported"):
        load_execution_state(future_snapshot)


def test_generic_legacy_shaped_if_does_not_prune_or_skip_during_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _nested_if_graph()
    state = GraphExecutionState(graph=graph)
    deleted_edges: list[Edge] = []

    def record_deleted_edge(self: GraphExecutionState, edge: Edge) -> None:
        deleted_edges.append(edge)

    monkeypatch.setattr(GraphExecutionState, "_tx_delete_execution_edge", record_deleted_edge)

    trace, state = _run_graph(state)

    assert trace == [
        "outer_condition",
        "inner_condition",
        "outer_false",
        "inner_true",
        "inner_false",
        "inner_if",
        "outer_if",
        "sink",
    ]
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 7
    assert state.is_complete()
    assert deleted_edges == []


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_if_readiness_preserves_both_schedulers(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _nested_if_graph()

    trace, state = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert trace == [
        "outer_condition",
        "inner_condition",
        "outer_false",
        "inner_true",
        "inner_false",
        "inner_if",
        "outer_if",
        "sink",
    ]
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_private_flat_if_runs_selected_branch_and_records_authoritative_token(
    force_compatibility_scheduler: bool,
) -> None:
    trace, state = _run_graph(
        GraphExecutionState(graph=_flat_if_graph()),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert trace == ["condition", "true_branch", "if", "sink"]
    assert set(state.source_prepared_mapping) == {"condition", "true_branch", "false_branch", "if", "sink"}
    assert "false_branch" not in trace
    assert not any(state.prepared_source_mapping[execution_id] == "false_branch" for execution_id in state.results)
    activation_tokens = [token for token in state.execution_tokens.values() if token.token_kind == "activation"]
    assert len(activation_tokens) == 1
    assert activation_tokens[0].port == "true_input"
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == 6
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_fresh_flat_if_records_dependencies_without_author_graph_branch_analysis(
    force_compatibility_scheduler: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh flat If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)

    trace, state = _run_graph(
        GraphExecutionState(graph=_flat_if_graph()),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert trace == ["condition", "true_branch", "if", "sink"]
    true_branch_id = next(
        execution_id for execution_id, source_id in state.prepared_source_mapping.items() if source_id == "true_branch"
    )
    assert [
        (dependency.owner_id, dependency.branch, dependency.frame)
        for dependency in state._if_activation_dependencies_by_exec[true_branch_id]
    ] == [("if", "true_input", ())]
    assert state.is_complete()


def _assert_independent_if_branches(state: GraphExecutionState, trace: list[str], conditions: dict[str, bool]) -> None:
    assert set(state.source_prepared_mapping) == set(state.graph.nodes)
    for prefix, condition in conditions.items():
        for branch, selected in (("true", condition), ("false", not condition)):
            source_id = f"{prefix}_{branch}"
            assert trace.count(source_id) == int(selected)
            prepared = state.source_prepared_mapping[source_id]
            assert len(prepared.intersection(state.results)) == int(selected)
            for exec_id in prepared:
                assert {
                    (dep.owner_id, dep.branch, dep.frame) for dep in state._if_activation_dependencies_by_exec[exec_id]
                } == {(f"{prefix}_if", f"{branch}_input", ())}


@pytest.mark.parametrize(
    ("first_condition", "second_condition"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_fresh_sibling_ifs_preserve_owner_local_selection_and_scheduler_parity(
    first_condition: bool,
    second_condition: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh sibling If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    runs: list[tuple[list[str], GraphExecutionState]] = []

    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(
            graph=_sibling_if_graph(first_condition=first_condition, second_condition=second_condition)
        )
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        _assert_independent_if_branches(state, trace, {"first": first_condition, "second": second_condition})
        first_sink_id = next(iter(state.source_prepared_mapping["first_sink"]))
        second_sink_id = next(iter(state.source_prepared_mapping["second_sink"]))
        assert state.results[first_sink_id].value == (103 if first_condition else 111)
        assert state.results[second_sink_id].value == (204 if second_condition else 221)

        assert state.is_complete()

    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize(
    ("first_condition", "second_condition"),
    [(True, True), (True, False), (False, True), (False, False)],
)
@pytest.mark.parametrize("stop_after", range(1, 8))
def test_fresh_sibling_ifs_checkpoint_resume_matches_fresh_execution(
    force_compatibility_scheduler: bool,
    first_condition: bool,
    second_condition: bool,
    stop_after: int,
) -> None:
    graph = _sibling_if_graph(first_condition=first_condition, second_condition=second_condition)
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    checkpoint_trace, checkpoint_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )

    restored = load_execution_state(dump_execution_state(checkpoint_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(
        restored,
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert Counter(checkpoint_trace + resumed_trace) == Counter(expected_trace)
    _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
    assert _activation_projection(resumed_state) == _activation_projection(expected_state)
    assert resumed_state.is_complete()


@pytest.mark.parametrize(
    ("first_condition", "second_condition"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_fresh_sibling_ifs_shared_ancestor_executes_once(
    first_condition: bool,
    second_condition: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh sibling If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    trace, state = _run_graph(
        GraphExecutionState(
            graph=_sibling_if_graph(
                first_condition=first_condition,
                second_condition=second_condition,
                with_shared_ancestor=True,
            )
        )
    )

    assert trace.count("shared") == 1
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("first_condition,second_condition", [(True, False), (False, True), (False, False)])
def test_independent_ifs_prune_private_leaves_with_shared_ancestor(
    force_compatibility_scheduler: bool, first_condition: bool, second_condition: bool
) -> None:
    state = GraphExecutionState(
        graph=_sibling_if_graph(
            first_condition=first_condition,
            second_condition=second_condition,
            with_shared_ancestor=True,
        )
    )
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert trace.count("shared") == 1
    assert trace.count("first_true") == int(first_condition)
    assert trace.count("first_false") == int(not first_condition)
    assert trace.count("second_true") == int(second_condition)
    assert trace.count("second_false") == int(not second_condition)
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_independent_if_prunes_when_unrelated_iterate_collect_exists(force_compatibility_scheduler: bool) -> None:
    graph = _sibling_if_graph(first_condition=False, second_condition=False)
    graph.add_node(CollectionConcatInvocation(id="unrelated_source", first=[1]))
    graph.add_node(IterateInvocation(id="unrelated_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="unrelated_body"))
    graph.add_node(CollectInvocation(id="unrelated_collect"))
    graph.add_edge(create_edge("unrelated_source", "collection", "unrelated_iterate", "collection"))
    graph.add_edge(create_edge("unrelated_iterate", "item", "unrelated_body", "value"))
    graph.add_edge(create_edge("unrelated_body", "value", "unrelated_collect", "item"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete()
    assert trace.count("first_true") == 0
    assert trace.count("first_false") == 1
    assert trace.count("second_true") == 0
    assert trace.count("second_false") == 1
    unrelated_collect_id = next(iter(state.source_prepared_mapping["unrelated_collect"]))
    assert state.results[unrelated_collect_id].collection == [1]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_disconnected_flat_if_component_prunes_with_unrelated_loop_component(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(AddInvocation(id="x", a=1, b=2))
    graph.add_node(IfInvocation(id="first_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="first_true", value=11))
    graph.add_node(AnyTypeTestInvocation(id="first_sink"))
    graph.add_node(IfInvocation(id="second_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="second_true", value=22))
    graph.add_node(AnyTypeTestInvocation(id="second_sink"))
    graph.add_node(CollectionConcatInvocation(id="loop_source", first=[3, 4]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="loop_if", condition=True))
    graph.add_node(CollectInvocation(id="loop_collect"))
    for source, source_field, destination, destination_field in (
        ("x", "value", "first_if", "false_input"),
        ("first_true", "value", "first_if", "true_input"),
        ("first_if", "value", "first_sink", "value"),
        ("x", "value", "second_if", "false_input"),
        ("second_true", "value", "second_if", "true_input"),
        ("second_if", "value", "second_sink", "value"),
        ("loop_source", "collection", "iterate", "collection"),
        ("iterate", "item", "loop_if", "true_input"),
        ("loop_if", "value", "loop_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert "x" not in trace
    assert trace.count("first_true") == 1
    assert trace.count("second_true") == 1
    assert trace.count("loop_if") == 2
    assert _source_values(state, "first_sink") == {(): 11}
    assert _source_values(state, "second_sink") == {(): 22}
    assert _source_values(state, "loop_collect") == {(): [3, 4]}


@pytest.mark.parametrize(
    ("first_condition", "second_condition", "third_condition"),
    [
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (True, False, False),
        (False, True, True),
        (False, True, False),
        (False, False, True),
        (False, False, False),
    ],
)
def test_fresh_three_sibling_ifs_run_owner_local_branches_and_match_compatibility(
    first_condition: bool,
    second_condition: bool,
    third_condition: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh three-sibling If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    runs: list[tuple[list[str], GraphExecutionState]] = []

    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(
            graph=_three_sibling_if_graph(
                first_condition=first_condition,
                second_condition=second_condition,
                third_condition=third_condition,
            )
        )
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        _assert_independent_if_branches(
            state, trace, {"first": first_condition, "second": second_condition, "third": third_condition}
        )
        first_sink_id = next(iter(state.source_prepared_mapping["first_sink"]))
        second_sink_id = next(iter(state.source_prepared_mapping["second_sink"]))
        third_sink_id = next(iter(state.source_prepared_mapping["third_sink"]))
        assert state.results[first_sink_id].value == (103 if first_condition else 111)
        assert state.results[second_sink_id].value == (204 if second_condition else 221)
        assert state.results[third_sink_id].value == (305 if third_condition else 331)
        assert state.is_complete()

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])


def test_fresh_three_sibling_ifs_shared_ancestor_executes_once_without_cross_owner_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh three-sibling If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    runs: list[tuple[list[str], GraphExecutionState]] = []

    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(graph=_three_sibling_if_graph(with_shared_ancestor=True))
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        assert trace.count("shared") == 1
        assert state.results[next(iter(state.source_prepared_mapping["first_sink"]))].value == 105
        assert state.results[next(iter(state.source_prepared_mapping["second_sink"]))].value == 206
        assert state.results[next(iter(state.source_prepared_mapping["third_sink"]))].value == 307
        assert state.is_complete()

        for source_id, if_id, branch in (
            ("first_true", "first_if", "true_input"),
            ("second_true", "second_if", "true_input"),
            ("third_true", "third_if", "true_input"),
        ):
            execution_id = next(
                execution_id
                for execution_id, prepared_source_id in state.prepared_source_mapping.items()
                if prepared_source_id == source_id
            )
            assert {
                (dependency.owner_id, dependency.branch, dependency.frame)
                for dependency in state._if_activation_dependencies_by_exec[execution_id]
            } == {(if_id, branch, ())}

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])


@pytest.mark.parametrize("first_condition", [False, True])
@pytest.mark.parametrize("second_condition", [False, True])
@pytest.mark.parametrize("third_condition", [False, True])
@pytest.mark.parametrize("fourth_condition", [False, True])
def test_fresh_four_sibling_ifs_match_compatibility_for_all_polarities(
    first_condition: bool,
    second_condition: bool,
    third_condition: bool,
    fourth_condition: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh four-sibling If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _four_sibling_if_graph(
        first_condition=first_condition,
        second_condition=second_condition,
        third_condition=third_condition,
        fourth_condition=fourth_condition,
    )
    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(graph=graph.model_copy(deep=True))
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))
        assert state.is_complete()
        _assert_independent_if_branches(
            state,
            trace,
            {
                "first": first_condition,
                "second": second_condition,
                "third": third_condition,
                "fourth": fourth_condition,
            },
        )
        for sink_id, expected in (
            ("first_sink", 103 if first_condition else 111),
            ("second_sink", 204 if second_condition else 221),
            ("third_sink", 305 if third_condition else 331),
            ("fourth_sink", 406 if fourth_condition else 441),
        ):
            sink_exec_id = next(iter(state.source_prepared_mapping[sink_id]))
            assert state.results[sink_exec_id].value == expected

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("stop_after", [1, 4, 5, 8, 9, 12])
def test_fresh_four_sibling_ifs_checkpoint_resume_matches_fresh_execution(
    force_compatibility_scheduler: bool,
    stop_after: int,
) -> None:
    graph = _four_sibling_if_graph(
        first_condition=True,
        second_condition=False,
        third_condition=True,
        fourth_condition=False,
    )
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    checkpoint_trace, checkpoint_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )

    restored = load_execution_state(dump_execution_state(checkpoint_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(
        restored,
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert Counter(checkpoint_trace + resumed_trace) == Counter(expected_trace)
    _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
    assert _activation_projection(resumed_state) == _activation_projection(expected_state)
    assert resumed_state.is_complete()


def test_fresh_four_sibling_ifs_shared_ancestor_executes_once_without_cross_owner_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh four-sibling If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _four_sibling_if_graph(with_shared_ancestor=True)
    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(graph=graph.model_copy(deep=True))
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))
        assert trace.count("shared") == 1
        assert state.is_complete()

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])


def test_fresh_mixed_iterate_if_collect_uses_selected_branches_in_both_scheduler_routes() -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[True, False, True, False]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(AnyTypeTestInvocation(id="true_branch"))
    graph.add_node(AnyTypeTestInvocation(id="false_branch"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "true_branch", "value"))
    graph.add_edge(create_edge("iterate", "item", "false_branch", "value"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))

    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(graph=graph.model_copy(deep=True))
        assert state._is_fresh_lazy_if_candidate("if")
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        assert trace[0] == "source"
        assert trace[-1] == "collect"
        assert trace.count("iterate") == 4
        assert trace.count("true_branch") == 2
        assert trace.count("false_branch") == 2
        assert trace.count("if") == 4
        assert state.executed_history[-1] == "collect"
        assert set(state.executed_history) == {"source", "iterate", "true_branch", "false_branch", "if", "collect"}
        assert state.results[next(iter(state.source_prepared_mapping["collect"]))].collection == [
            True,
            False,
            True,
            False,
        ]
        activation_tokens = sorted(
            (token for token in state.execution_tokens.values() if token.token_kind == "activation"),
            key=lambda token: token.frame.iteration_path,
        )
        assert [token.port for token in activation_tokens] == [
            "true_input",
            "false_input",
            "true_input",
            "false_input",
        ]
        assert state.is_complete()

    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])


@pytest.mark.parametrize(("condition", "branch"), [(True, "true:"), (False, "false:")])
def test_constant_if_inside_iterate_routes_each_loop_item(condition: bool, branch: str) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(MarkedAnyTypeTestInvocation(id="true_branch", marker="true:"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="false_branch", marker="false:"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "true_branch", "value"))
    graph.add_edge(create_edge("iterate", "item", "false_branch", "value"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    selected_source = "true_branch" if condition else "false_branch"
    unselected_source = "false_branch" if condition else "true_branch"
    assert trace[0] == "source"
    assert trace[-1] == "collect"
    assert trace.count("iterate") == 2
    assert trace.count(selected_source) == 2
    assert trace.count("if") == 2
    assert trace.count(unselected_source) == 2
    collect_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_id].collection == [f"{branch}1", f"{branch}2"]
    assert state.is_complete()
    assert state.next() is None
    assert not state._ready_node_ids
    assert all(not queue for queue in state._ready_queues.values())


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_selected_if_frame_cache_tracks_branch_resolution_and_restore(force_compatibility_scheduler: bool) -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[2, 1]),
        IterateInvocation(id="items"),
        AddInvocation(id="condition_value", b=-1),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="true_value", value="T"),
        AnyTypeTestInvocation(id="false_value", value="F"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("source", "collection", "items", "collection"),
        ("items", "item", "condition_value", "a"),
        ("condition_value", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("true_value", "value", "if", "true_input"),
        ("false_value", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace: list[str] = []
    selected_true_frames: set[tuple[int, ...]] = set()
    if_frames_seen = 0
    while (node := state.next()) is not None:
        source_id = state.prepared_source_mapping[node.id]
        trace.append(source_id)
        if source_id == "condition":
            assert set(graph_if_runtime._get_selected_if_frames_for_preparation(state, "if", "true_input")) == (
                selected_true_frames
            )
        elif source_id == "if":
            if_frames_seen += 1
            iteration_path = state._get_iteration_path(node.id)
            expected_selected_frames = selected_true_frames | ({iteration_path} if node.condition else set())
            assert set(graph_if_runtime._get_selected_if_frames_for_preparation(state, "if", "true_input")) == (
                expected_selected_frames
            )
        output = node.invoke(Mock())
        state.complete(node.id, output)
        if source_id == "condition":
            assert set(graph_if_runtime._get_selected_if_frames_for_preparation(state, "if", "true_input")) == (
                selected_true_frames
            )
        elif source_id == "if" and node.condition:
            selected_true_frames.add(iteration_path)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert if_frames_seen == 2
    assert state.results[next(iter(state.source_prepared_mapping["collect"]))].collection == ["T", "F"]

    restored = load_execution_state(dump_execution_state(state))
    assert (
        set(graph_if_runtime._get_selected_if_frames_for_preparation(restored, "if", "true_input"))
        == selected_true_frames
    )


@pytest.mark.parametrize(("condition", "branch"), [(True, "true:"), (False, "false:")])
def test_constant_if_inside_for_routes_each_loop_item(condition: bool, branch: str) -> None:
    graph = Graph()
    graph.add_node(ForInvocation(id="for", collection=[1, 2]))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(MarkedAnyTypeTestInvocation(id="true_branch", marker="true:"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="false_branch", marker="false:"))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_edge(create_edge("for", "item", "true_branch", "value"))
    graph.add_edge(create_edge("for", "item", "false_branch", "value"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    selected_source = "true_branch" if condition else "false_branch"
    unselected_source = "false_branch" if condition else "true_branch"
    assert trace.count("for") == 2
    assert trace.count(selected_source) == 2
    assert trace.count("if") == 2
    assert trace.count("return") == 2
    assert trace.count(unselected_source) == 2
    assert sorted(state._get_iteration_path(exec_node_id) for exec_node_id in state.source_prepared_mapping["if"]) == [
        (0,),
        (1,),
    ]
    final_for_id = max(
        state.source_prepared_mapping["for"],
        key=lambda exec_node_id: state.execution_graph.get_node(exec_node_id).index,
    )
    assert state.results[final_for_id].output_collection == [f"{branch}1", f"{branch}2"]
    assert state.is_complete()
    assert state.next() is None
    assert not state._ready_node_ids
    assert all(not queue for queue in state._ready_queues.values())


@pytest.mark.parametrize(("condition", "branch"), [(True, "true:"), (False, "false:")])
def test_external_condition_if_inside_iterate_routes_each_loop_item(condition: bool, branch: str) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="condition", value=condition))
    graph.add_node(CollectionConcatInvocation(id="source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="true_branch", marker="true:"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="false_branch", marker="false:"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("condition", "value", "if", "condition"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "true_branch", "value"))
    graph.add_edge(create_edge("iterate", "item", "false_branch", "value"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    selected_source = "true_branch" if condition else "false_branch"
    unselected_source = "false_branch" if condition else "true_branch"
    assert trace.count("condition") == 1
    assert trace.count("source") == 1
    assert trace.count("iterate") == 2
    assert trace.count(selected_source) == 2
    assert trace.count("if") == 2
    assert trace.count("collect") == 1
    assert trace.count(unselected_source) == 2
    assert sorted(state._get_iteration_path(exec_node_id) for exec_node_id in state.source_prepared_mapping["if"]) == [
        (0,),
        (1,),
    ]
    collect_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_id].collection == [f"{branch}1", f"{branch}2"]
    assert state.is_complete()
    assert state.next() is None
    assert not state._pending_if_exec_nodes
    assert not state._ready_node_ids
    assert all(not queue for queue in state._ready_queues.values())


@pytest.mark.parametrize(("condition", "branch"), [(True, "true:"), (False, "false:")])
def test_external_condition_if_inside_for_routes_each_loop_item(condition: bool, branch: str) -> None:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="condition", value=condition))
    graph.add_node(ForInvocation(id="for", collection=[1, 2]))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="true_branch", marker="true:"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="false_branch", marker="false:"))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_edge(create_edge("condition", "value", "if", "condition"))
    graph.add_edge(create_edge("for", "item", "true_branch", "value"))
    graph.add_edge(create_edge("for", "item", "false_branch", "value"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    selected_source = "true_branch" if condition else "false_branch"
    unselected_source = "false_branch" if condition else "true_branch"
    assert trace.count("condition") == 1
    assert trace.count("for") == 2
    assert trace.count(selected_source) == 2
    assert trace.count("if") == 2
    assert trace.count("return") == 2
    assert trace.count(unselected_source) == 2
    assert sorted(state._get_iteration_path(exec_node_id) for exec_node_id in state.source_prepared_mapping["if"]) == [
        (0,),
        (1,),
    ]
    final_for_id = max(
        state.source_prepared_mapping["for"],
        key=lambda exec_node_id: state.execution_graph.get_node(exec_node_id).index,
    )
    assert state.results[final_for_id].output_collection == [f"{branch}1", f"{branch}2"]
    assert state.is_complete()
    assert state.next() is None
    assert not state._pending_if_exec_nodes
    assert not state._ready_node_ids
    assert all(not queue for queue in state._ready_queues.values())


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize(
    ("first_condition", "second_condition", "third_condition"),
    [
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (True, False, False),
        (False, True, True),
        (False, True, False),
        (False, False, True),
        (False, False, False),
    ],
)
@pytest.mark.parametrize("stop_after", range(1, 12))
def test_fresh_three_sibling_ifs_checkpoint_resume_matches_fresh_execution(
    force_compatibility_scheduler: bool,
    first_condition: bool,
    second_condition: bool,
    third_condition: bool,
    stop_after: int,
) -> None:
    graph = _three_sibling_if_graph(
        first_condition=first_condition,
        second_condition=second_condition,
        third_condition=third_condition,
    )
    expected_trace, expected_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    checkpoint_trace, checkpoint_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )

    restored = load_execution_state(dump_execution_state(checkpoint_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(
        restored,
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert Counter(checkpoint_trace + resumed_trace) == Counter(expected_trace)
    _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
    assert _activation_projection(resumed_state) == _activation_projection(expected_state)
    assert resumed_state.is_complete()


def test_sibling_if_unsupported_saved_workflow_keeps_controller_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _sibling_if_graph()
    graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="saved-workflow"))
    state = GraphExecutionState(graph=graph)
    branch_analysis_calls: list[tuple[str, str]] = []
    original_branch_sources = graph_module._IfActivationController._branch_sources

    def record_branch_analysis(
        controller: graph_module._IfActivationController,
        if_node_id: str,
        branch_field: str,
        source_graph: Any,
    ) -> set[str]:
        branch_analysis_calls.append((if_node_id, branch_field))
        return original_branch_sources(controller, if_node_id, branch_field, source_graph)

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", record_branch_analysis)

    assert not state._can_use_fresh_flat_if_activation()
    dependencies = state._get_source_activation_dependencies("first_true", (7,))
    assert {dependency.owner_id for dependency in dependencies} == {"first_if"}
    assert branch_analysis_calls


def test_indirectly_connected_sibling_ifs_eagerly_run_private_branch_sources() -> None:
    runs: list[GraphExecutionState] = []
    for force_compatibility_scheduler in (False, True):
        trace, state = _run_graph(
            GraphExecutionState(graph=_indirectly_connected_sibling_if_graph()),
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        assert {"first_true", "first_false", "bridge", "second_false"}.issubset(trace)
        assert state.is_complete()
        assert state.results[next(iter(state.source_prepared_mapping["second_sink"]))].value == 208
        runs.append(state)

    _assert_state_projection_matches_ignoring_execution_order(runs[0], runs[1])


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize(
    ("outer_condition", "inner_condition", "expected_trace"),
    [
        (
            True,
            True,
            ["outer_condition", "inner_condition", "inner_true", "inner_if", "outer_if", "sink"],
        ),
        (
            True,
            False,
            ["outer_condition", "inner_condition", "inner_false", "inner_if", "outer_if", "sink"],
        ),
        (False, True, ["outer_condition", "outer_false", "outer_if", "sink"]),
        (False, False, ["outer_condition", "outer_false", "outer_if", "sink"]),
    ],
)
def test_fresh_nested_if_records_graph_state_dependencies_without_controller_analysis(
    force_compatibility_scheduler: bool,
    outer_condition: bool,
    inner_condition: bool,
    expected_trace: list[str],
) -> None:
    graph = _nested_if_graph()
    graph.get_node("outer_condition").value = outer_condition
    graph.get_node("inner_condition").value = inner_condition
    state = GraphExecutionState(graph=graph)
    dependencies_by_source = {
        source_id: {
            (dependency.owner_id, dependency.branch, dependency.frame)
            for dependency in state._get_source_activation_dependencies(source_id)
        }
        for source_id in {"inner_condition", "inner_true", "inner_false", "inner_if"}
    }

    trace, state = _run_graph(
        state,
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    branch_sources = {
        edge.source.node_id
        for edge in graph.edges
        if edge.destination.node_id in {"inner_if", "outer_if"}
        and edge.destination.field in {"true_input", "false_input"}
    }
    assert set(expected_trace).issubset(trace)
    assert branch_sources.issubset(trace)
    assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == (
        11 if not outer_condition else (5 if inner_condition else 7)
    )
    assert dependencies_by_source == {
        "inner_condition": {("outer_if", "true_input", ())},
        "inner_true": {("inner_if", "true_input", ())},
        "inner_false": {("inner_if", "false_input", ())},
        "inner_if": {("outer_if", "true_input", ())},
    }
    assert state.is_complete()


@pytest.mark.parametrize(
    ("outer_condition", "middle_condition", "inner_condition", "selected", "expected_value", "expected_trace"),
    [
        (
            True,
            True,
            True,
            "inner_true",
            5,
            [
                "outer_condition",
                "middle_condition",
                "inner_condition",
                "inner_true",
                "inner_if",
                "middle_if",
                "outer_if",
                "sink",
            ],
        ),
        (
            True,
            True,
            False,
            "inner_false",
            7,
            [
                "outer_condition",
                "middle_condition",
                "inner_condition",
                "inner_false",
                "inner_if",
                "middle_if",
                "outer_if",
                "sink",
            ],
        ),
        (
            True,
            False,
            True,
            "middle_false",
            11,
            ["outer_condition", "middle_condition", "middle_false", "middle_if", "outer_if", "sink"],
        ),
        (
            True,
            False,
            False,
            "middle_false",
            11,
            ["outer_condition", "middle_condition", "middle_false", "middle_if", "outer_if", "sink"],
        ),
        (False, True, True, "outer_false", 21, ["outer_condition", "outer_false", "outer_if", "sink"]),
        (False, True, False, "outer_false", 21, ["outer_condition", "outer_false", "outer_if", "sink"]),
        (False, False, True, "outer_false", 21, ["outer_condition", "outer_false", "outer_if", "sink"]),
        (False, False, False, "outer_false", 21, ["outer_condition", "outer_false", "outer_if", "sink"]),
    ],
)
def test_fresh_three_nested_ifs_select_only_branches_and_match_compatibility(
    outer_condition: bool,
    middle_condition: bool,
    inner_condition: bool,
    selected: str,
    expected_value: int,
    expected_trace: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh three-nested If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(
            graph=_three_nested_if_graph(
                outer_condition=outer_condition,
                middle_condition=middle_condition,
                inner_condition=inner_condition,
            )
        )
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        branch_producers = set(state.graph.nodes) & {
            "inner_true",
            "inner_false",
            "middle_true",
            "middle_false",
            "outer_true",
            "outer_false",
        }
        assert set(expected_trace).issubset(trace)
        assert branch_producers.issubset(trace)
        assert selected in trace
        sink_id = next(iter(state.source_prepared_mapping["sink"]))
        assert state.results[sink_id].value == expected_value
        assert state.is_complete()

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert Counter(runs[0][0]) == Counter(runs[1][0])
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])


@pytest.mark.parametrize("middle_branch", ["true_input", "false_input"])
@pytest.mark.parametrize("outer_branch", ["true_input", "false_input"])
def test_fresh_three_nested_ifs_support_direct_false_parent_branch_edges(
    middle_branch: str,
    outer_branch: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh three-nested If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _three_nested_if_graph(
        outer_condition=outer_branch == "true_input",
        middle_condition=middle_branch == "true_input",
        middle_branch=middle_branch,
        outer_branch=outer_branch,
    )

    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        trace, state = _run_graph(
            GraphExecutionState(graph=graph.model_copy(deep=True)),
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        runs.append((trace, state))

        branch_sources = {
            edge.source.node_id
            for edge in graph.edges
            if edge.destination.node_id in {"inner_if", "middle_if", "outer_if"}
            and edge.destination.field in {"true_input", "false_input"}
        }
        assert {
            "outer_condition",
            "middle_condition",
            "inner_condition",
            "inner_if",
            "middle_if",
            "outer_if",
            "sink",
        }.issubset(trace)
        assert branch_sources.issubset(trace)
        assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == 5
        assert state.is_complete()

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert Counter(runs[0][0]) == Counter(runs[1][0])
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("stop_after", range(1, 10))
def test_fresh_three_nested_ifs_shared_ancestor_isolated_and_checkpoint_resumes(
    force_compatibility_scheduler: bool,
    stop_after: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh three-nested If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _three_nested_if_graph_with_shared_ancestor(
        outer_condition=True, middle_condition=True, inner_condition=False
    )
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=graph.model_copy(deep=True)))
    checkpoint_trace, checkpoint_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )
    restored = load_execution_state(dump_execution_state(checkpoint_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    combined_trace = checkpoint_trace + resumed_trace
    assert Counter(combined_trace) == Counter(expected_trace)
    assert Counter(resumed_state.executed_history) == Counter(expected_state.executed_history)
    assert resumed_state.results[next(iter(resumed_state.source_prepared_mapping["sink"]))].value == 6
    assert resumed_state.is_complete()
    assert resumed_state.executed_history.count("shared") == 1
    _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
    assert _activation_projection(resumed_state) == _activation_projection(expected_state)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize(
    ("outer_condition", "middle_condition", "inner_condition", "expected_trace", "expected_value"),
    [
        (
            True,
            True,
            True,
            [
                "outer_condition",
                "middle_condition",
                "inner_condition",
                "inner_true",
                "inner_if",
                "middle_if",
                "middle_side_consumer",
                "outer_if",
                "sink",
            ],
            5,
        ),
        (
            True,
            True,
            False,
            [
                "outer_condition",
                "middle_condition",
                "inner_condition",
                "inner_false",
                "inner_if",
                "middle_if",
                "middle_side_consumer",
                "outer_if",
                "sink",
            ],
            7,
        ),
        (
            True,
            False,
            True,
            [
                "outer_condition",
                "middle_condition",
                "middle_false",
                "middle_if",
                "middle_side_consumer",
                "outer_if",
                "sink",
            ],
            11,
        ),
        (
            True,
            False,
            False,
            [
                "outer_condition",
                "middle_condition",
                "middle_false",
                "middle_if",
                "middle_side_consumer",
                "outer_if",
                "sink",
            ],
            11,
        ),
        (False, True, True, ["outer_condition", "outer_false", "outer_if", "sink"], 21),
        (False, True, False, ["outer_condition", "outer_false", "outer_if", "sink"], 21),
        (False, False, True, ["outer_condition", "outer_false", "outer_if", "sink"], 21),
        (False, False, False, ["outer_condition", "outer_false", "outer_if", "sink"], 21),
    ],
)
def test_fresh_three_nested_middle_leaf_fanout_matches_compatibility(
    force_compatibility_scheduler: bool,
    outer_condition: bool,
    middle_condition: bool,
    inner_condition: bool,
    expected_trace: list[str],
    expected_value: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh middle fanout If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _three_nested_if_graph_with_middle_leaf_fanout(
        outer_condition=outer_condition,
        middle_condition=middle_condition,
        inner_condition=inner_condition,
    )
    state = GraphExecutionState(graph=graph)

    assert state._can_use_fresh_flat_if_activation()
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    expected_events = set(expected_trace) | (
        set(graph.nodes) & {"inner_true", "inner_false", "middle_true", "middle_false", "outer_true", "outer_false"}
    )
    assert expected_events.issubset(trace)
    assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == expected_value
    side_consumer_id = next(iter(state.source_prepared_mapping["middle_side_consumer"]))
    middle_value = (4 if inner_condition else 6) if middle_condition else 10
    assert state.results[side_consumer_id].value == middle_value + 1
    assert state.is_complete()


@pytest.mark.parametrize("middle_branch", ["true_input", "false_input"])
@pytest.mark.parametrize("outer_branch", ["true_input", "false_input"])
def test_fresh_three_nested_middle_leaf_fanout_supports_direct_parent_branch_ports(
    middle_branch: str,
    outer_branch: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh middle fanout If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _three_nested_if_graph_with_middle_leaf_fanout(
        outer_condition=outer_branch == "true_input",
        middle_condition=middle_branch == "true_input",
        inner_condition=True,
        middle_branch=middle_branch,
        outer_branch=outer_branch,
    )
    expected_events = {
        "outer_condition",
        "middle_condition",
        "inner_condition",
        "inner_true",
        "inner_if",
        "middle_if",
        "middle_side_consumer",
        "outer_if",
        "sink",
    }
    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        trace, state = _run_graph(
            GraphExecutionState(graph=graph.model_copy(deep=True)),
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        runs.append((trace, state))
        branch_sources = {
            edge.source.node_id
            for edge in graph.edges
            if edge.destination.node_id in {"inner_if", "middle_if", "outer_if"}
            and edge.destination.field in {"true_input", "false_input"}
        }
        assert expected_events.issubset(trace)
        assert branch_sources.issubset(trace)
        assert state.is_complete()

    assert Counter(runs[0][0]) == Counter(runs[1][0])
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("stop_after", range(1, 11))
def test_fresh_three_nested_middle_leaf_fanout_shared_checkpoint_resumes(
    force_compatibility_scheduler: bool,
    stop_after: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh middle fanout If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _three_nested_if_graph_with_middle_leaf_fanout_and_shared_ancestor(
        outer_condition=True,
        middle_condition=True,
        inner_condition=False,
    )
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=graph.model_copy(deep=True)))
    checkpoint_trace, checkpoint_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )
    restored = load_execution_state(dump_execution_state(checkpoint_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    assert Counter(checkpoint_trace + resumed_trace) == Counter(expected_trace)
    assert Counter(resumed_state.executed_history) == Counter(expected_state.executed_history)
    assert resumed_state.executed_history.count("shared") == 1
    assert resumed_state.executed_history.count("middle_side_consumer") == 1
    _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
    assert _activation_projection(resumed_state) == _activation_projection(expected_state)
    assert resumed_state.is_complete()


@pytest.mark.parametrize(
    "graph_factory",
    [
        pytest.param(_three_nested_if_graph_with_extra_middle_fanout, id="extra-middle-fanout"),
        pytest.param(_three_nested_if_graph_with_non_leaf_middle_fanout, id="non-leaf-middle-fanout"),
        pytest.param(_three_nested_if_graph_with_inner_fanout, id="inner-fanout"),
    ],
)
def test_fresh_three_nested_invalid_fanout_shapes_use_controller_fallback(
    graph_factory: Any,
) -> None:
    graph = graph_factory()
    state = GraphExecutionState(graph=graph)
    if_nodes = {"inner_if", "middle_if", "outer_if"}

    assert all(not state._is_fresh_lazy_if_candidate(if_id) for if_id in if_nodes)
    trace, state = _run_graph(state)
    branch_sources = {
        edge.source.node_id
        for edge in graph.edges
        if edge.destination.node_id in if_nodes and edge.destination.field in {"true_input", "false_input"}
    }
    assert branch_sources.issubset(trace)
    assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == 5
    assert state.is_complete()


@pytest.mark.parametrize(
    ("outer_condition", "inner_condition", "expected_value"),
    [(True, True, 5), (True, False, 6), (False, True, 11), (False, False, 11)],
)
def test_fresh_nested_if_preserves_shared_ancestor_isolation(
    outer_condition: bool,
    inner_condition: bool,
    expected_value: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh nested If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _nested_if_graph_with_shared_ancestor()
    graph.get_node("outer_condition").value = outer_condition
    graph.get_node("inner_condition").value = inner_condition

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    assert trace.count("shared") == 1
    assert "inner_true" in trace
    assert "inner_false" in trace
    assert trace.count("outer_false") == 1
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == expected_value
    assert state.is_complete()


def test_noncanonical_private_root_if_runs_only_the_selected_branch() -> None:
    state = GraphExecutionState(graph=_noncanonical_flat_if_graph())
    assert state._is_fresh_lazy_if_candidate("if")

    trace, state = _run_graph(state)

    assert trace == ["condition", "true_source", "true_branch", "if", "sink"]
    assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == 10
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_fresh_if_dependency_cache_refreshes_after_branch_source_graph_edit(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_flat_if_graph(condition=False))

    assert state._get_source_activation_dependencies("true_branch") == (
        graph_module.ActivationDependency(owner_id="if", branch="true_input", frame=()),
    )

    state.add_node(AddInvocation(id="true_consumer", b=1))
    state.add_edge(create_edge("true_branch", "value", "true_consumer", "a"))

    assert state._get_source_activation_dependencies("true_branch") == ()
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert trace == ["true_branch", "true_consumer", "condition", "false_branch", "if", "sink"]
    assert state.results[next(iter(state.source_prepared_mapping["true_consumer"]))].value == 6
    assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == 31
    assert state.is_complete()


def test_fresh_flat_if_with_saved_workflow_uses_controller_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _flat_if_graph()
    graph.delete_node("sink")
    graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="saved-workflow"))
    graph.add_edge(create_edge("if", "value", "call", "saved_workflow_input::input::value"))
    state = GraphExecutionState(graph=graph)
    branch_analysis_calls: list[tuple[str, str]] = []
    original_branch_sources = graph_module._IfActivationController._branch_sources

    def record_branch_analysis(
        controller: graph_module._IfActivationController,
        if_node_id: str,
        branch_field: str,
        source_graph: Any,
    ) -> set[str]:
        branch_analysis_calls.append((if_node_id, branch_field))
        return original_branch_sources(controller, if_node_id, branch_field, source_graph)

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", record_branch_analysis)

    assert not state._can_use_fresh_flat_if_activation()
    assert state._get_source_activation_dependencies("true_branch") == (
        graph_module.ActivationDependency(owner_id="if", branch="true_input", frame=()),
    )
    assert branch_analysis_calls


@pytest.mark.parametrize(
    ("outer_condition", "inner_condition", "expected_value"),
    [
        (
            True,
            True,
            5,
        ),
        (
            True,
            False,
            7,
        ),
        (
            False,
            True,
            11,
        ),
        (
            False,
            False,
            11,
        ),
    ],
)
def test_fresh_generic_nested_if_preserves_state_without_legacy_branch_projection(
    outer_condition: bool,
    inner_condition: bool,
    expected_value: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _nested_if_graph()
    graph.get_node("outer_condition").value = outer_condition
    graph.get_node("inner_condition").value = inner_condition

    def fail_edge_deletion(*_: object, **__: object) -> None:
        raise AssertionError("fresh generic If execution deleted an execution edge")

    monkeypatch.setattr(GraphExecutionState, "_tx_delete_execution_edge", fail_edge_deletion)

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    assert {
        "outer_condition",
        "outer_false",
        "inner_condition",
        "inner_true",
        "inner_false",
        "inner_if",
        "outer_if",
        "sink",
    }.issubset(trace)
    assert Counter(state.executed_history) == Counter(trace)
    assert set(state.indegree) == set(state.prepared_source_mapping)
    assert set(state.indegree.values()) == {0}
    assert state.is_complete()
    sink_id = next(iter(state.source_prepared_mapping["sink"]))
    assert state.results[sink_id].value == expected_value
    assert _execution_edge_projection(state) == _expected_edge_projection(
        graph,
        force_compatibility_scheduler=False,
        outer_condition=outer_condition,
        inner_condition=inner_condition,
    )


@pytest.mark.parametrize("stop_after_source", ["outer_if", "inner_false"])
def test_if_partial_state_round_trip_rebuilds_fresh_runtime_and_matches_both_scheduler_paths(
    stop_after_source: str,
) -> None:
    """A partial If state round-trips and a fresh runtime matches both scheduler paths."""
    expected_trace, expected_state = _run_graph(GraphExecutionState(graph=_nested_if_graph()))
    partial_projections: list[tuple[Any, ...]] = []
    projections: list[tuple[list[str], GraphExecutionState]] = []

    for force_compatibility_scheduler in (False, True):
        partial_trace, canceled_state = _run_until_source(
            GraphExecutionState(graph=_nested_if_graph()),
            stop_after_source,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        assert partial_trace[-1] == stop_after_source
        assert not canceled_state.is_complete()
        assert dict(canceled_state.indegree) == _expected_remaining_input_indegree(
            canceled_state,
            force_compatibility_scheduler=force_compatibility_scheduler,
            outer_condition=True,
            inner_condition=False,
        )
        assert _activation_projection(canceled_state) == (
            ("inner_if", "false_input", "false_input", ()),
            ("outer_if", "true_input", "true_input", ()),
        )
        partial_snapshot = dump_execution_state(canceled_state)
        restored_canceled = load_execution_state(partial_snapshot)
        restored_expected = load_execution_state(partial_snapshot)
        if force_compatibility_scheduler:
            _restore_compatibility_scheduler(restored_canceled)
        assert _state_projection(restored_canceled) == _state_projection(canceled_state)
        assert _activation_projection(restored_canceled) == _activation_projection(canceled_state)
        assert dump_execution_state(restored_canceled)["execution_tokens"] == partial_snapshot["execution_tokens"]
        assert dump_execution_state(restored_canceled)["execution_effects"] == partial_snapshot["execution_effects"]
        assert _execution_identity_projection(restored_canceled) == _execution_identity_projection(restored_expected)
        _assert_execution_identity_consistent(restored_canceled)
        assert dict(restored_canceled.indegree) == _expected_remaining_input_indegree(
            restored_canceled,
            force_compatibility_scheduler=force_compatibility_scheduler,
            outer_condition=True,
            inner_condition=False,
        )
        partial_projections.append(
            (_state_projection(restored_canceled), _execution_identity_projection(restored_canceled))
        )

        remaining_trace, resumed_state = _run_graph(
            restored_canceled,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        assert Counter(partial_trace + remaining_trace) == Counter(expected_trace)
        assert Counter(resumed_state.executed_history) == Counter(expected_state.executed_history)
        _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
        assert resumed_state.results[next(iter(resumed_state.source_prepared_mapping["sink"]))].value == 7
        assert resumed_state.is_complete()
        assert dict(resumed_state.indegree) == _expected_remaining_input_indegree(
            resumed_state,
            force_compatibility_scheduler=force_compatibility_scheduler,
            outer_condition=True,
            inner_condition=False,
        )

        retried_state = GraphExecutionState(graph=canceled_state.graph.model_copy(deep=True))
        assert retried_state.id != canceled_state.id
        assert retried_state.results == {}
        assert retried_state.execution_refs == {}
        assert retried_state.execution_tokens == {}

        retried_trace, retried_state = _run_graph(
            retried_state,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        projections.append((retried_trace, retried_state))

    assert partial_projections[0] == partial_projections[1]
    expected_events = [
        "outer_condition",
        "outer_false",
        "inner_condition",
        "inner_true",
        "inner_false",
        "inner_if",
        "outer_if",
        "sink",
    ]
    assert Counter(projections[0][0]) == Counter(projections[1][0]) == Counter(expected_events)
    _assert_state_projection_matches_ignoring_execution_order(projections[0][1], projections[1][1])
    assert _activation_projection(projections[0][1]) == _activation_projection(projections[1][1])
    assert _execution_identity_projection(projections[0][1]) == _execution_identity_projection(projections[1][1])
    _assert_execution_identity_consistent(projections[0][1])
    _assert_execution_identity_consistent(projections[1][1])
    assert projections[0][1].results[next(iter(projections[0][1].source_prepared_mapping["sink"]))].value == 7


@pytest.mark.parametrize(
    "tampered_field",
    [
        "token_id",
        "owner_node_id",
        "reference_id",
        "frame_id",
        "state_id",
        "iteration_path",
        "workflow_call_depth",
        "blank_owner_node_id",
        "blank_frame_id",
        "blank_state_id",
        "mapping_key",
        "both_ids",
    ],
)
def test_rehydrated_if_rejects_tampered_activation_identity(tampered_field: str) -> None:
    """A persisted activation token with stale identity or frame data is rejected."""
    _, partial_state = _run_until_source(GraphExecutionState(graph=_nested_if_graph()), "outer_if")
    snapshot = dump_execution_state(partial_state)
    token_id, token = next(
        (token_id, token)
        for token_id, token in snapshot["execution_tokens"].items()
        if token["token_kind"] == "activation"
    )
    source_if_id = partial_state.prepared_source_mapping[token["owner_node_id"]]

    valid_restored = load_execution_state(snapshot)
    valid_plan = valid_restored._scheduler()._scheduler.plan
    dependency = next(
        dependency
        for plan_node in valid_plan.nodes.values()
        for dependency in plan_node.activation_dependencies
        if dependency.owner_id == source_if_id
    )
    assert valid_restored._is_activation_dependency_satisfied(dependency)
    restored_token = valid_restored.execution_tokens[token_id]
    expected_ref = valid_restored.execution_refs[restored_token.owner_node_id]
    assert restored_token.token_id == token_id == f"{expected_ref.reference_id}:activation:{restored_token.port}"
    assert restored_token.reference_id == expected_ref.reference_id
    assert restored_token.owner_node_id == expected_ref.exec_node_id
    assert restored_token.frame == expected_ref.frame

    stale_snapshot = json.loads(json.dumps(snapshot))
    stale_token = stale_snapshot["execution_tokens"][token_id]
    if tampered_field == "token_id":
        stale_token["token_id"] = "stale-token"
    elif tampered_field == "owner_node_id":
        stale_token["owner_node_id"] = "stale-owner"
    elif tampered_field == "reference_id":
        stale_token["reference_id"] = "stale-reference"
    elif tampered_field == "frame_id":
        stale_token["frame"]["frame_id"] = "stale-frame"
    elif tampered_field == "state_id":
        stale_token["frame"]["state_id"] = "stale-state"
    elif tampered_field == "iteration_path":
        stale_token["frame"]["iteration_path"] = [1]
    elif tampered_field == "workflow_call_depth":
        stale_token["frame"]["workflow_call_depth"] = 1
    elif tampered_field == "blank_owner_node_id":
        stale_token["owner_node_id"] = ""
    elif tampered_field == "blank_frame_id":
        stale_token["frame"]["frame_id"] = ""
    elif tampered_field == "blank_state_id":
        stale_token["frame"]["state_id"] = ""
    elif tampered_field == "mapping_key":
        stale_snapshot["execution_tokens"]["stale-key"] = stale_snapshot["execution_tokens"].pop(token_id)
    else:
        stale_snapshot["execution_tokens"]["stale-key"] = stale_snapshot["execution_tokens"].pop(token_id)
        stale_snapshot["execution_tokens"]["stale-key"]["token_id"] = "stale-key"
    with pytest.raises(ValidationError, match="Activation token|Execution token"):
        load_execution_state(stale_snapshot)


def test_rehydrated_if_rejects_activation_token_with_ghost_owner_and_reference() -> None:
    _, partial_state = _run_until_source(GraphExecutionState(graph=_nested_if_graph()), "outer_if")
    snapshot = dump_execution_state(partial_state)
    token_id, token = next(
        (token_id, token)
        for token_id, token in snapshot["execution_tokens"].items()
        if token["token_kind"] == "activation"
    )
    expected_ref = partial_state._expected_execution_ref(token["owner_node_id"]).model_dump(mode="json")
    ghost_ref = {**expected_ref, "exec_node_id": "ghost", "reference_id": f"{snapshot['id']}:ghost"}
    snapshot["execution_refs"]["ghost"] = ghost_ref
    ghost_token_id = f"{ghost_ref['reference_id']}:activation:{token['port']}"
    ghost_token = {
        **token,
        "token_id": ghost_token_id,
        "reference_id": ghost_ref["reference_id"],
        "owner_node_id": "ghost",
    }
    snapshot["execution_tokens"].pop(token_id)
    snapshot["execution_tokens"][ghost_token_id] = ghost_token

    with pytest.raises(ValidationError, match="Activation token|Execution token"):
        load_execution_state(snapshot)


def test_rehydrated_if_rejects_activation_token_on_invocation_without_declared_field() -> None:
    _, partial_state = _run_until_source(GraphExecutionState(graph=_nested_if_graph()), "outer_if")
    snapshot = dump_execution_state(partial_state)
    ordinary_exec_id = next(
        execution_id
        for execution_id, source_id in partial_state.prepared_source_mapping.items()
        if source_id == "inner_false"
    )
    reference = partial_state._expected_execution_ref(ordinary_exec_id).model_dump(mode="json")
    token_id = f"{reference['reference_id']}:activation:value"
    snapshot["execution_tokens"][token_id] = {
        "token_id": token_id,
        "reference_id": reference["reference_id"],
        "owner_node_id": ordinary_exec_id,
        "port": "value",
        "frame": reference["frame"],
        "value": "value",
        "token_kind": "activation",
    }

    with pytest.raises(ValidationError, match="Activation token|Execution token"):
        load_execution_state(snapshot)


def test_rehydrated_activation_token_allows_unknown_frame_metadata() -> None:
    _, partial_state = _run_until_source(GraphExecutionState(graph=_nested_if_graph()), "outer_if")
    snapshot = dump_execution_state(partial_state)
    token_id, token = next(
        (token_id, token)
        for token_id, token in snapshot["execution_tokens"].items()
        if token["token_kind"] == "activation"
    )
    snapshot["execution_tokens"][token_id]["frame"]["future_frame_metadata"] = "preserved"

    restored = load_execution_state(snapshot)
    assert restored.execution_tokens[token_id].frame.model_extra["future_frame_metadata"] == "preserved"


def _expected_four_nested_if_value(conditions: tuple[bool, bool, bool, bool]) -> int:
    root_condition, outer_condition, middle_condition, inner_condition = conditions
    if not root_condition:
        return 31
    if not outer_condition:
        return 21
    if not middle_condition:
        return 11
    return 5 if inner_condition else 7


@pytest.mark.parametrize("conditions", list(product((True, False), repeat=4)))
def test_fresh_four_nested_ifs_select_only_branches_and_match_compatibility(
    conditions: tuple[bool, bool, bool, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh four-nested If used controller-owned branch analysis")

    def fail_controller_access(*_: object, **__: object) -> Any:
        raise AssertionError("fresh four-nested If instantiated the compatibility controller")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    monkeypatch.setattr(GraphExecutionState, "_if_activation_controller", fail_controller_access)
    expected_value = _expected_four_nested_if_value(conditions)
    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(
            graph=_four_nested_if_graph(
                root_condition=conditions[0],
                outer_condition=conditions[1],
                middle_condition=conditions[2],
                inner_condition=conditions[3],
            )
        )
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        assert set(trace) == set(state.graph.nodes)
        assert all(trace.count(source_id) == 1 for source_id in state.graph.nodes)
        assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == expected_value
        assert state.is_complete()

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])
    assert _execution_token_projection(runs[0][1]) == _execution_token_projection(runs[1][1])


@pytest.mark.parametrize("middle_branch", ["true_input", "false_input"])
@pytest.mark.parametrize("outer_branch", ["true_input", "false_input"])
@pytest.mark.parametrize("root_branch", ["true_input", "false_input"])
def test_fresh_four_nested_ifs_support_all_direct_parent_branch_ports(
    middle_branch: str,
    outer_branch: str,
    root_branch: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh four-nested If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _four_nested_if_graph(
        middle_branch=middle_branch,
        outer_branch=outer_branch,
        root_branch=root_branch,
        middle_condition=middle_branch == "true_input",
        outer_condition=outer_branch == "true_input",
        root_condition=root_branch == "true_input",
    )
    runs: list[tuple[list[str], GraphExecutionState]] = []
    for force_compatibility_scheduler in (False, True):
        state = GraphExecutionState(graph=graph.model_copy(deep=True))
        assert state._can_use_fresh_flat_if_activation()
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
        runs.append((trace, state))

        assert set(trace) == set(state.graph.nodes)
        assert state.results[next(iter(state.source_prepared_mapping["sink"]))].value == 5
        assert state.is_complete()
        assert {
            (dependency.owner_id, dependency.branch, dependency.frame)
            for dependency in state._get_source_activation_dependencies("inner_true")
        } == {("inner_if", "true_input", ())}

    _assert_generic_and_compatibility_schedulers(runs[0][1], runs[1][1])
    assert runs[0][0] == runs[1][0]
    assert _state_projection(runs[0][1]) == _state_projection(runs[1][1])
    assert _activation_projection(runs[0][1]) == _activation_projection(runs[1][1])


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("stop_after", range(1, 12))
def test_fresh_four_nested_ifs_shared_ancestor_checkpoint_resume_matches_both_schedulers(
    force_compatibility_scheduler: bool,
    stop_after: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_branch_analysis(*_: object, **__: object) -> set[str]:
        raise AssertionError("fresh four-nested If used controller-owned branch analysis")

    monkeypatch.setattr(graph_module._IfActivationController, "_branch_sources", fail_branch_analysis)
    graph = _four_nested_if_graph(
        root_condition=True,
        outer_condition=True,
        middle_condition=True,
        inner_condition=False,
        with_shared_ancestor=True,
    )
    expected_trace_run, expected_state = _run_graph(GraphExecutionState(graph=graph.model_copy(deep=True)))
    assert set(expected_trace_run) == set(graph.nodes)
    assert expected_trace_run.count("shared") == 1
    checkpoint_trace, checkpoint_state = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )
    restored = load_execution_state(dump_execution_state(checkpoint_state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(restored)
    resumed_trace, resumed_state = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    assert Counter(checkpoint_trace + resumed_trace) == Counter(expected_trace_run)
    assert Counter(resumed_state.executed_history) == Counter(expected_state.executed_history)
    assert resumed_state.executed_history.count("shared") == 1
    assert resumed_state.results[next(iter(resumed_state.source_prepared_mapping["sink"]))].value == 6
    _assert_state_projection_matches_ignoring_execution_order(resumed_state, expected_state)
    assert _activation_projection(resumed_state) == _activation_projection(expected_state)
    assert _execution_token_projection(resumed_state) == _execution_token_projection(expected_state)
    assert resumed_state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("collection", "expected"),
    [
        ([False, True], ["false-root", "true-root"]),
        ([True, True], ["true-root", "true-root"]),
        ([False, False], ["false-root", "false-root"]),
    ],
    ids=["mixed", "all-true", "all-false"],
)
def test_for_condition_if_reads_root_frame_sources_and_runs_both_roots(
    force_compatibility_scheduler: bool, collection: list[bool], expected: list[str]
) -> None:
    graph = Graph()
    graph.add_node(ForInvocation(id="for", collection=collection))
    graph.add_node(AnyTypeTestInvocation(id="root_true", value="true-root"))
    graph.add_node(AnyTypeTestInvocation(id="root_false", value="false-root"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_node(AnyTypeTestInvocation(id="after"))
    graph.add_edge(create_edge("for", "item", "if", "condition"))
    graph.add_edge(create_edge("root_true", "value", "if", "true_input"))
    graph.add_edge(create_edge("root_false", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))
    graph.add_edge(create_edge("for", "output_collection", "after", "value"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), (
        f"graph stalled after {trace}; history={state.executed_history}; "
        f"sources={state.source_prepared_mapping}; pending_if={state._pending_if_exec_nodes}; "
        f"resolved={state._resolved_if_exec_branches}; indegree={state.indegree}"
    )
    assert _source_output(state, "after").value == expected
    assert trace.count("root_true") == 1
    assert trace.count("root_false") == 1


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("conditions", "expected"),
    [
        ([False, True], ["false-root", "true-root"]),
        ([True, True], ["true-root", "true-root"]),
        ([False, False], ["false-root", "false-root"]),
    ],
    ids=["mixed", "all-true", "all-false"],
)
def test_iterate_condition_if_reads_root_frame_sources_and_runs_both_roots(
    force_compatibility_scheduler: bool, conditions: list[bool], expected: list[str]
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="conditions", first=conditions))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="root_true", value="true-root"))
    graph.add_node(AnyTypeTestInvocation(id="root_false", value="false-root"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="output"))
    graph.add_edge(create_edge("conditions", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "if", "condition"))
    graph.add_edge(create_edge("root_true", "value", "if", "true_input"))
    graph.add_edge(create_edge("root_false", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "output", "item"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}; history={state.executed_history}"
    assert _source_output(state, "output").collection == expected
    assert trace.count("root_true") == 1
    assert trace.count("root_false") == 1


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_iterate_for_collect_preserves_empty_inner_collection(force_compatibility_scheduler: bool) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[[1, 2], []]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(ForInvocation(id="for"))
    graph.add_node(AddInvocation(id="add", b=10))
    graph.add_node(ForReturnInvocation(id="return"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(AnyTypeTestInvocation(id="after"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "for", "collection"))
    graph.add_edge(create_edge("for", "item", "add", "a"))
    graph.add_edge(create_edge("add", "value", "return", "output"))
    graph.add_edge(create_loop_linkage("for", "return"))
    graph.add_edge(create_edge("for", "output_collection", "collect", "item"))
    graph.add_edge(create_edge("collect", "collection", "after", "value"))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    after_exec_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert trace.count("add") == 2
    assert trace.count("after") == 2
    assert [state._get_iteration_path(exec_id) for exec_id in after_exec_ids] == [(0,), (1,)]
    assert [state.results[exec_id].value for exec_id in after_exec_ids] == [[[11, 12]], [[]]]
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("left_values", "expected"),
    [([1, 2], ["fallback", [12, 22]]), ([1, 1], ["fallback", "fallback"])],
    ids=["mixed", "branch-never-selected"],
)
@pytest.mark.parametrize(
    "node_order",
    [
        tuple(order)
        for order in (
            random.Random(seed).sample(
                (
                    "left_source",
                    "right_source",
                    "left",
                    "right",
                    "body",
                    "branch_collect",
                    "minus_one",
                    "condition",
                    "fallback",
                    "if",
                    "collect",
                ),
                11,
            )
            for seed in range(20)
        )
    ],
)
def test_sibling_iterates_collect_through_if_branch_without_unsupported_frames(
    left_values, expected, node_order, force_compatibility_scheduler
):
    graph = Graph()
    nodes = {
        "left_source": CollectionConcatInvocation(id="left_source", first=left_values),
        "right_source": CollectionConcatInvocation(id="right_source", first=[10, 20]),
        "left": IterateInvocation(id="left"),
        "right": IterateInvocation(id="right"),
        "body": AddInvocation(id="body"),
        "branch_collect": CollectInvocation(id="branch_collect"),
        "minus_one": AddInvocation(id="minus_one", b=-1),
        "condition": FixedCollectionTestInvocation(id="condition"),
        "fallback": AnyTypeTestInvocation(id="fallback", value="fallback"),
        "if": IfInvocation(id="if"),
        "collect": CollectInvocation(id="collect"),
    }
    for node_id in node_order:
        graph.add_node(nodes[node_id])
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("left", "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    assert state.is_complete()
    assert state.results[next(iter(state.source_prepared_mapping["collect"]))].collection == expected
    if left_values == [1, 1]:
        assert "right" not in trace
        assert "body" not in trace


def test_sibling_collect_shared_by_distinct_if_owners_remains_unsupported() -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="left_source", first=[1, 2]),
        IterateInvocation(id="left"),
        CollectionConcatInvocation(id="right_source", first=[10, 20]),
        IterateInvocation(id="right"),
        AddInvocation(id="body"),
        CollectInvocation(id="branch_collect"),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="fallback_a", value=0),
        AnyTypeTestInvocation(id="fallback_b", value=0),
        IfInvocation(id="if_a"),
        IfInvocation(id="if_b"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("left", "item", "condition", "value"),
        ("condition", "condition", "if_a", "condition"),
        ("condition", "condition", "if_b", "condition"),
        ("branch_collect", "collection", "if_a", "true_input"),
        ("branch_collect", "collection", "if_b", "true_input"),
        ("fallback_a", "value", "if_a", "false_input"),
        ("fallback_b", "value", "if_b", "false_input"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)

    with pytest.raises(UnsupportedSharedIfCollectBranchesError, match="multiple If nodes"):
        state.next()


def test_nested_iterate_collected_in_if_branch_is_not_misclassified_as_sibling():
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[["a", "b"], ["c"]]))
    graph.add_node(IterateInvocation(id="outer"))
    graph.add_node(PolymorphicStringTestInvocation(id="inner_collection"))
    graph.add_node(IterateInvocation(id="inner"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="result_collect"))
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "inner_collection", "value"),
        ("inner_collection", "collection", "inner", "collection"),
        ("inner", "item", "body", "value"),
        ("body", "value", "branch_collect", "item"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "result_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)

    trace, state = _run_graph(state)

    assert state.is_complete()
    assert state.results[next(iter(state.source_prepared_mapping["result_collect"]))].collection == [
        ["a", "b"],
        ["c"],
    ]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_nested_collect_preserves_condition_frame_when_classifying_branch_iterate(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="outer"))
    graph.add_node(RangeOfSizeInvocation(id="middle_range", size=1))
    graph.add_node(IterateInvocation(id="middle"))
    graph.add_node(CollectInvocation(id="middle_collect"))
    graph.add_node(CollectInvocation(id="middle_collect_2"))
    graph.add_node(IterateInvocation(id="inner"))
    graph.add_node(AddInvocation(id="body"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="result_collect"))
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "middle_range", "start"),
        ("middle_range", "collection", "middle", "collection"),
        ("middle", "item", "middle_collect", "item"),
        ("middle_collect", "collection", "middle_collect_2", "collection"),
        ("middle_collect_2", "collection", "inner", "collection"),
        ("outer", "item", "body", "a"),
        ("inner", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "result_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace, state = _run_graph(state)

    assert state.is_complete(), (
        f"graph stalled after {trace}; pending={state._pending_if_exec_nodes}; "
        f"prepared={state.source_prepared_mapping}; indegree={state.indegree}; "
        f"resolved={state._resolved_if_exec_branches}; "
        f"unindexed={set(state.prepared_source_mapping) - state._if_activation_dependents_indexed_exec_ids}; "
        f"middle_axes={state._materializer().get_node_iterators('middle_body', state._get_source_graph_flat())}; "
        f"middle_mappings={list(state._materializer()._get_parent_iteration_mappings('middle_body', state._get_source_graph_flat()))}; "
        f"middle_dependencies={state._get_source_activation_dependencies('middle_body', (0,))}; "
        f"middle_admitted={state._is_source_activation_admitted('middle_body', (0,))}; "
        f"iterator_sources_executed={[(source_id, source_id in state.executed) for source_id in ('left', 'right')]}"
    )
    middle_collect_exec_ids = sorted(state.source_prepared_mapping["middle_collect"], key=state._get_iteration_path)
    assert [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection) for exec_id in middle_collect_exec_ids
    ] == [((0,), [1]), ((1,), [2])]
    middle_collect_2_exec_ids = sorted(state.source_prepared_mapping["middle_collect_2"], key=state._get_iteration_path)
    assert [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection) for exec_id in middle_collect_2_exec_ids
    ] == [((0,), [1]), ((1,), [2])]
    inner_exec_ids = sorted(state.source_prepared_mapping["inner"], key=state._get_iteration_path)
    assert [state._get_iteration_path(exec_id) for exec_id in inner_exec_ids] == [(0, 0), (1, 0)]
    branch_collect_exec_ids = sorted(state.source_prepared_mapping["branch_collect"], key=state._get_iteration_path)
    assert [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection) for exec_id in branch_collect_exec_ids
    ] == [((0,), [2]), ((1,), [4])]
    assert state.results[next(iter(state.source_prepared_mapping["result_collect"]))].collection == [[2], [4]]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_direct_collect_collapses_condition_frame_for_branch_iterate(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="outer"))
    graph.add_node(CollectInvocation(id="middle_collect"))
    graph.add_node(IterateInvocation(id="inner"))
    graph.add_node(AddInvocation(id="body"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="result_collect"))
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "middle_collect", "item"),
        ("middle_collect", "collection", "inner", "collection"),
        ("outer", "item", "body", "a"),
        ("inner", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "result_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace, state = _run_graph(state)

    assert state.is_complete()
    middle_collect_id = next(iter(state.source_prepared_mapping["middle_collect"]))
    assert state._get_iteration_path(middle_collect_id) == ()
    assert state.results[middle_collect_id].collection == [1, 2]
    inner_exec_ids = sorted(state.source_prepared_mapping["inner"], key=state._get_iteration_path)
    assert [state._get_iteration_path(exec_id) for exec_id in inner_exec_ids] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert state.results[next(iter(state.source_prepared_mapping["result_collect"]))].collection == [[2, 3], [3, 4]]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("node_order", ["original", "reverse", "seed7", "renamed", "renamed_producers"])
def test_independent_iterator_collect_preserves_ordered_parent_axis_for_branch_iterate(
    force_compatibility_scheduler: bool,
    node_order: str,
) -> None:
    graph = Graph()
    condition_axis_id, other_axis_id = ("z_condition", "a_other") if node_order == "renamed" else ("left", "right")
    condition_source_id, other_source_id = (
        ("z_condition_source", "a_other_source")
        if node_order == "renamed_producers"
        else ("left_source", "right_source")
    )
    nodes = {
        condition_source_id: CollectionConcatInvocation(id=condition_source_id, first=[1, 2]),
        condition_axis_id: IterateInvocation(id=condition_axis_id),
        other_source_id: CollectionConcatInvocation(id=other_source_id, first=[10, 20]),
        other_axis_id: IterateInvocation(id=other_axis_id),
        "middle_body": AddInvocation(id="middle_body"),
        "middle_collect": CollectInvocation(id="middle_collect"),
        "candidate": IterateInvocation(id="candidate"),
        "body": AddInvocation(id="body"),
        "branch_collect": CollectInvocation(id="branch_collect"),
        "condition": FixedCollectionTestInvocation(id="condition"),
        "fallback": AnyTypeTestInvocation(id="fallback", value="fallback"),
        "if": IfInvocation(id="if"),
        "result_collect": CollectInvocation(id="result_collect"),
    }
    ordered_node_ids = list(nodes)
    if node_order == "reverse":
        ordered_node_ids.reverse()
    elif node_order == "seed7":
        ordered_node_ids = random.Random(7).sample(ordered_node_ids, len(ordered_node_ids))
    for node_id in ordered_node_ids:
        graph.add_node(nodes[node_id])
    for source, source_field, destination, destination_field in (
        (condition_source_id, "collection", condition_axis_id, "collection"),
        (other_source_id, "collection", other_axis_id, "collection"),
        (condition_axis_id, "item", "middle_body", "a"),
        (other_axis_id, "item", "middle_body", "b"),
        ("middle_body", "value", "middle_collect", "item"),
        ("middle_collect", "collection", "candidate", "collection"),
        (condition_axis_id, "item", "body", "a"),
        ("candidate", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        (condition_axis_id, "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "result_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    trace, state = _run_graph(state)

    assert state.is_complete(), f"graph stalled after {trace}"
    middle_collect_exec_ids = sorted(state.source_prepared_mapping["middle_collect"], key=state._get_iteration_path)
    assert [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection) for exec_id in middle_collect_exec_ids
    ] == [((0,), [11, 21]), ((1,), [12, 22])]
    candidate_exec_ids = sorted(state.source_prepared_mapping["candidate"], key=state._get_iteration_path)
    assert [state._get_iteration_path(exec_id) for exec_id in candidate_exec_ids] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert state.results[next(iter(state.source_prepared_mapping["result_collect"]))].collection == [
        [12, 22],
        [14, 24],
    ]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("xs", "expected"),
    [
        ([], []),
        ([True], ["T"]),
    ],
    ids=["empty-condition", "non-empty-condition"],
)
def test_iterate_if_condition_completes_after_invoking_both_branches(
    force_compatibility_scheduler: bool,
    xs: list[bool],
    expected: list[str],
) -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="xs", first=xs),
        IterateInvocation(id="iterate"),
        AnyTypeTestInvocation(id="true_value", value="T"),
        AnyTypeTestInvocation(id="false_value", value="F"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("xs", "collection", "iterate", "collection"),
        ("iterate", "item", "if", "condition"),
        ("true_value", "value", "if", "true_input"),
        ("false_value", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    if xs:
        assert trace[:2] == ["xs", "iterate"]
        assert trace[-2:] == ["if", "collect"]
        assert trace.count("true_value") == trace.count("false_value") == 1
        assert trace.index("true_value") < trace.index("if")
        assert trace.index("false_value") < trace.index("if")
    else:
        assert trace == ["xs", "collect"]
    collect_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_exec_id].collection == expected
    assert not state.has_error()
    assert state.is_complete(), f"graph stalled after {trace}"
    if xs:
        assert state.executed_history.index("true_value") < state.executed_history.index("if")
        assert state.executed_history.index("false_value") < state.executed_history.index("if")
    if not xs:
        assert state.source_prepared_mapping["true_value"] == set()
        assert state.source_prepared_mapping["false_value"] == set()
    else:
        assert state.source_prepared_mapping["true_value"]
        assert state.source_prepared_mapping["false_value"]

    restored = load_execution_state(dump_execution_state(state))
    assert restored.is_complete()
    assert restored.executed_history == state.executed_history
    restored_collect_exec_id = next(iter(restored.source_prepared_mapping["collect"]))
    assert restored.results[restored_collect_exec_id].collection == expected


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_if_allows_shared_condition_and_branch_iterator_axis(force_compatibility_scheduler: bool) -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[1, 0]),
        IterateInvocation(id="iterate"),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="branch"),
        AnyTypeTestInvocation(id="fallback", value="fallback"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("source", "collection", "iterate", "collection"),
        ("iterate", "item", "condition", "value"),
        ("iterate", "item", "branch", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    result_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[result_exec_id].collection == [1, "fallback"]


def test_if_iteration_axis_validation_cache_invalidates_after_graph_edit() -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="branch_source", first=[10, 20]),
        IterateInvocation(id="branch_iterate"),
        AnyTypeTestInvocation(id="branch_value"),
        CollectionConcatInvocation(id="condition_source", first=[1]),
        IterateInvocation(id="condition_iterate"),
        FixedCollectionTestInvocation(id="condition"),
        IfInvocation(id="if"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("branch_source", "collection", "branch_iterate", "collection"),
        ("branch_iterate", "item", "branch_value", "value"),
        ("condition_source", "collection", "condition_iterate", "collection"),
        ("condition_iterate", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    assert state.next() is not None
    state.add_edge(create_edge("branch_value", "value", "if", "true_input"))

    with pytest.raises(
        graph_if_runtime.UnsupportedIfIterationAxesError,
        match=(
            r"If node 'if' cannot select branch input 'true_input' from unrelated open iterator axes: "
            r"condition \['condition_iterate'\], branch \['branch_iterate'\]"
        ),
    ):
        state.next()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_if_rejects_sibling_inner_iterator_axes_with_shared_outer_axis(force_compatibility_scheduler: bool) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=["truth"]))
    graph.add_node(IterateInvocation(id="outer"))
    graph.add_node(PolymorphicStringTestInvocation(id="left_source"))
    graph.add_node(IterateInvocation(id="left"))
    graph.add_node(FixedCollectionTestInvocation(id="right_source"))
    graph.add_node(IterateInvocation(id="right"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="branch"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "left_source", "value"),
        ("left_source", "collection", "left", "collection"),
        ("outer", "item", "right_source", "value"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "condition", "value"),
        ("right", "item", "branch", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    graph.validate_self()
    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    with pytest.raises(
        graph_if_runtime.UnsupportedIfIterationAxesError,
        match="cannot select branch input 'true_input' from unrelated open iterator axes",
    ):
        _run_graph(state)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_sibling_collect_cannot_feed_multiple_if_branches(force_compatibility_scheduler: bool) -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="left_source", first=[0, 1]),
        CollectionConcatInvocation(id="right_source", first=[10, 20]),
        IterateInvocation(id="left"),
        IterateInvocation(id="right"),
        AddInvocation(id="body"),
        CollectInvocation(id="branch_collect"),
        FixedCollectionTestInvocation(id="left_condition"),
        AddInvocation(id="right_minus_one", b=-1),
        FixedCollectionTestInvocation(id="right_condition"),
        AnyTypeTestInvocation(id="fallback", value="fallback"),
        IfInvocation(id="left_if"),
        IfInvocation(id="right_if"),
        CollectInvocation(id="left_result"),
        CollectInvocation(id="right_result"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("left", "item", "left_condition", "value"),
        ("left", "item", "right_minus_one", "a"),
        ("right_minus_one", "value", "right_condition", "value"),
        ("left_condition", "condition", "left_if", "condition"),
        ("right_condition", "condition", "right_if", "condition"),
        ("branch_collect", "collection", "left_if", "true_input"),
        ("branch_collect", "collection", "right_if", "true_input"),
        ("fallback", "value", "left_if", "false_input"),
        ("fallback", "value", "right_if", "false_input"),
        ("left_if", "value", "left_result", "item"),
        ("right_if", "value", "right_result", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    graph.validate_self()
    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    with pytest.raises(ValueError, match="cannot supply Collect-backed inputs to multiple If nodes"):
        _run_graph(state)


@pytest.mark.slow
def test_1000_node_any_chain_inside_iterate_if_completes_with_eager_branches() -> None:
    chain_length = 1_000
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[True, False]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="false_branch", marker="f"))
    for index in range(chain_length):
        graph.add_node(AnyTypeTestInvocation(id=f"chain_{index}"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "chain_0", "value"))
    graph.add_edge(create_edge("iterate", "item", "false_branch", "value"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    for index in range(chain_length - 1):
        graph.add_edge(create_edge(f"chain_{index}", "value", f"chain_{index + 1}", "value"))
    graph.add_edge(create_edge(f"chain_{chain_length - 1}", "value", "if", "true_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))

    state = GraphExecutionState(graph=graph)
    original_recursion_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(len(inspect.stack()) + 250)
        trace, state = _run_graph(state)
    finally:
        sys.setrecursionlimit(original_recursion_limit)

    collect_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_exec_id].collection == [True, "fFalse"]
    assert all(trace.count(f"chain_{index}") == 2 for index in range(chain_length))
    assert trace.count("false_branch") == 2
    assert state.is_complete(), f"graph stalled after {trace[-8:]}"


def test_execution_materializer_cache_refreshes_after_sibling_iterate_edge_addition() -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="left_source", first=[2, 2]))
    graph.add_node(CollectionConcatInvocation(id="right_source", first=[10, 20]))
    graph.add_node(IterateInvocation(id="left"))
    graph.add_node(IterateInvocation(id="right"))
    graph.add_node(AddInvocation(id="body"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(AddInvocation(id="minus_one", b=-1))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("body", "value", "branch_collect", "item"),
        ("left", "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    first_node = state.next()
    assert first_node is not None
    first_source = state.prepared_source_mapping[first_node.id]
    state.complete(first_node.id, first_node.invoke(Mock()))

    state.add_edge(create_edge("right", "item", "body", "b"))

    trace, state = _run_graph(state)

    collect_exec_id = next(iter(state.source_prepared_mapping["collect"]))
    assert state.results[collect_exec_id].collection == [[12, 22], [12, 22]]
    assert "right" in trace or first_source == "right"
    assert "body" in trace
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_if_diamond_branch_traversal_scales_with_graph_size(
    force_compatibility_scheduler: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    diamond_count = 16
    graph = Graph()
    graph.add_node(AnyTypeTestInvocation(id="source", value=1))
    graph.add_node(IfInvocation(id="if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="result"))
    previous_node_id = "source"
    for index in range(diamond_count):
        left_id = f"left_{index}"
        right_id = f"right_{index}"
        merge_id = f"merge_{index}"
        graph.add_node(AnyTypeTestInvocation(id=left_id))
        graph.add_node(AnyTypeTestInvocation(id=right_id))
        graph.add_node(AddInvocation(id=merge_id))
        graph.add_edge(create_edge(previous_node_id, "value", left_id, "value"))
        graph.add_edge(create_edge(previous_node_id, "value", right_id, "value"))
        graph.add_edge(create_edge(left_id, "value", merge_id, "a"))
        graph.add_edge(create_edge(right_id, "value", merge_id, "b"))
        previous_node_id = merge_id
    graph.add_edge(create_edge(previous_node_id, "value", "if", "true_input"))
    graph.add_edge(create_edge("if", "value", "result", "value"))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    original_get_node = Graph.get_node
    original_if_paths = graph_if_runtime._get_if_iteration_paths_with_ancestry
    if_path_node_visits = 0
    if_path_depth = 0

    def count_node_visits(self: Graph, node_id: str):
        nonlocal if_path_node_visits
        if if_path_depth:
            if_path_node_visits += 1
        return original_get_node(self, node_id)

    def count_if_path_work(*args: Any, **kwargs: Any):
        nonlocal if_path_depth
        if_path_depth += 1
        try:
            return original_if_paths(*args, **kwargs)
        finally:
            if_path_depth -= 1

    monkeypatch.setattr(Graph, "get_node", count_node_visits)
    monkeypatch.setattr(graph_if_runtime, "_get_if_iteration_paths_with_ancestry", count_if_path_work)
    trace, state = _run_graph(state)

    result_exec_id = next(iter(state.source_prepared_mapping["result"]))
    assert state.results[result_exec_id].value == 2**diamond_count
    assert state.is_complete(), f"graph stalled after {trace}"
    assert if_path_node_visits < 100 * len(graph.nodes), (
        f"If path inference visited {if_path_node_visits} graph nodes for {len(graph.nodes)} nodes"
    )


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("xs", "ys", "expected"),
    [
        ([1, 1, 0], [10, 20, 30], [[10, 20, 30], [10, 20, 30], "fb"]),
        ([1, 0], [10, 20], [[10, 20], "fb"]),
        ([0, 1], [10, 20], ["fb", [10, 20]]),
    ],
    ids=["false-last", "false-last-short", "false-first"],
)
def test_per_item_if_preserves_unrelated_root_collect_frames(
    force_compatibility_scheduler: bool,
    xs: list[int],
    ys: list[int],
    expected: list[Any],
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="xs", first=xs))
    graph.add_node(IterateInvocation(id="x"))
    graph.add_node(CollectionConcatInvocation(id="ys", first=ys))
    graph.add_node(IterateInvocation(id="y"))
    graph.add_node(AnyTypeTestInvocation(id="yv"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fb"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="output"))
    for source, source_field, destination, destination_field in (
        ("xs", "collection", "x", "collection"),
        ("x", "item", "if", "condition"),
        ("ys", "collection", "y", "collection"),
        ("y", "item", "yv", "value"),
        ("yv", "value", "branch_collect", "item"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    assert state.is_complete(), f"graph stalled after {trace}"
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    assert state.results[output_exec_id].collection == expected


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("conditions", "expected"),
    [
        pytest.param([False, True, True], ["fb", [5, 6], [5, 6]], id="mixed-conditions"),
        pytest.param([True, True], [[5, 6], [5, 6]], id="all-true"),
        pytest.param([False, False, False], ["fb", "fb", "fb"], id="all-false"),
    ],
)
def test_per_item_if_keeps_closed_for_output_collection(
    force_compatibility_scheduler: bool,
    conditions: list[bool],
    expected: list[Any],
) -> None:
    """Root For item paths are distinct from condition frames; no selected frame means no For work."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="conditions", first=conditions))
    graph.add_node(IterateInvocation(id="condition_iterate"))
    graph.add_node(ForInvocation(id="for", collection=[5, 6], state=LoopState(values={"count": 0})))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(ForReturnInvocation(id="for_return"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fb"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="output"))
    for source, source_field, destination, destination_field in (
        ("conditions", "collection", "condition_iterate", "collection"),
        ("condition_iterate", "item", "if", "condition"),
        ("for", "item", "body", "value"),
        ("body", "value", "for_return", "output"),
        ("for", "output_collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    graph.add_edge(create_loop_linkage("for", "for_return"))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    assert state.is_complete(), f"graph stalled after {trace}"
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    assert state.results[output_exec_id].collection == expected
    if any(conditions):
        final_for_exec_id = max(
            state.source_prepared_mapping["for"],
            key=lambda exec_node_id: state.execution_graph.get_node(exec_node_id).index,
        )
        assert state.results[final_for_exec_id].output_collection == [5, 6]
    else:
        assert {"for", "body", "for_return"} <= set(trace)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("extra_source", ["right", "branch_collect"])
def test_deferred_sibling_iterate_does_not_starve_ready_consumers(
    force_compatibility_scheduler: bool,
    extra_source: str,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="left_source", first=[1, 2]))
    graph.add_node(CollectionConcatInvocation(id="right_source", first=[10, 20]))
    graph.add_node(IterateInvocation(id="left"))
    graph.add_node(IterateInvocation(id="right"))
    graph.add_node(AddInvocation(id="body"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(AddInvocation(id="minus_one", b=-1))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="output"))
    graph.add_node(AnyTypeTestInvocation(id="extra"))
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("left", "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "output", "item"),
        (extra_source, "item" if extra_source == "right" else "collection", "extra", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    assert state.is_complete(), f"graph stalled after {trace}"
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    assert state.results[output_exec_id].collection == ["fallback", [12, 22]]
    assert "extra" in trace


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("reverse_node_insertion", [False, True], ids=["forward-insertion", "reverse-insertion"])
@pytest.mark.parametrize(
    ("source_a", "iterate_a", "source_b", "iterate_b"),
    [
        ("zz_source", "zz_iterate", "aa_source", "aa_iterate"),
        ("p_source", "q_iterate", "x_source", "y_iterate"),
    ],
    ids=["reverse-lexical-ids", "alternate-ids"],
)
def test_independent_iterate_axes_follow_add_input_order(
    force_compatibility_scheduler: bool,
    reverse_node_insertion: bool,
    source_a: str,
    iterate_a: str,
    source_b: str,
    iterate_b: str,
) -> None:
    nodes = [
        CollectionConcatInvocation(id=source_a, first=[10, 20]),
        IterateInvocation(id=iterate_a),
        CollectionConcatInvocation(id=source_b, first=[1, 2, 3]),
        IterateInvocation(id=iterate_b),
        AddInvocation(id="sum"),
        CollectInvocation(id="output"),
    ]
    if reverse_node_insertion:
        nodes.reverse()
    graph = Graph(nodes={node.id: node for node in nodes})
    for source, source_field, destination, destination_field in (
        (source_a, "collection", iterate_a, "collection"),
        (source_b, "collection", iterate_b, "collection"),
        (iterate_a, "item", "sum", "a"),
        (iterate_b, "item", "sum", "b"),
        ("sum", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    _, state = _run_graph(state)

    output_exec_ids = sorted(state.source_prepared_mapping["output"], key=state._get_iteration_path)
    actual = [(state._get_iteration_path(exec_id), state.results[exec_id].collection) for exec_id in output_exec_ids]
    assert actual == [((0,), [11, 12, 13]), ((1,), [21, 22, 23])]
    assert state.is_complete()


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("condition", "wire_opposite_root"),
    [(True, True), (False, True), (False, False)],
    ids=["true-with-root-false", "false-with-root-true", "false-without-true-input"],
)
def test_literal_if_inside_iterate_uses_selected_branch_frame(
    force_compatibility_scheduler: bool,
    condition: bool,
    wire_opposite_root: bool,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(CollectInvocation(id="output"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    selected_branch = "true_input" if condition else "false_input"
    selected_source = "true_branch" if condition else "false_branch"
    opposite_branch = "false_input" if condition else "true_input"
    graph.add_node(MarkedAnyTypeTestInvocation(id=selected_source, marker=f"{selected_branch}:"))
    graph.add_edge(create_edge("iterate", "item", selected_source, "value"))
    graph.add_edge(create_edge(selected_source, "value", "if", selected_branch))
    if wire_opposite_root:
        graph.add_node(AnyTypeTestInvocation(id="root_opposite", value="root"))
        graph.add_edge(create_edge("root_opposite", "value", "if", opposite_branch))
    graph.add_edge(create_edge("if", "value", "output", "item"))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    assert state.is_complete(), (
        f"graph stalled after {trace}; prepared_paths={[(source_id, [state._get_iteration_path(exec_id) for exec_id in exec_ids]) for source_id, exec_ids in state.source_prepared_mapping.items()]}; "
        f"indegree={state.indegree}; pending_if={state._pending_if_exec_nodes}; resolved={state._resolved_if_exec_branches}"
    )
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    marker = f"{selected_branch}:"
    assert state.results[output_exec_id].collection == [f"{marker}1", f"{marker}2"]
    assert trace.count("if") == 2
    assert trace.count(selected_source) == 2
    assert trace.count("root_opposite") == (1 if wire_opposite_root else 0)
    assert state.is_complete(), f"graph stalled after {trace}"
    assert state.next() is None
    assert not state._ready_node_ids
    assert all(not queue for queue in state._ready_queues.values())


@pytest.mark.parametrize("round_trip_after", [None, 6], ids=["fresh", "restored"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_literal_if_branch_feeds_per_item_if_without_stranding_unselected_root(
    force_compatibility_scheduler: bool,
    round_trip_after: int | None,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="conditions", first=[True, True]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AnyTypeTestInvocation(id="literal_selected", value="literal"))
    graph.add_node(AnyTypeTestInvocation(id="literal_unselected", value="literal-unselected"))
    graph.add_node(IfInvocation(id="literal_if", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="per_item_unselected", value="per-item-unselected"))
    graph.add_node(IfInvocation(id="per_item_if"))
    graph.add_node(CollectInvocation(id="output"))
    for source, source_field, destination, destination_field in (
        ("conditions", "collection", "iterate", "collection"),
        ("literal_selected", "value", "literal_if", "true_input"),
        ("literal_unselected", "value", "literal_if", "false_input"),
        ("iterate", "item", "per_item_if", "condition"),
        ("literal_if", "value", "per_item_if", "true_input"),
        ("per_item_unselected", "value", "per_item_if", "false_input"),
        ("per_item_if", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    state = GraphExecutionState(graph=graph)
    if round_trip_after is None:
        trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    else:
        checkpoint_trace, partial_state = _run_graph(
            state,
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after=round_trip_after,
        )
        assert "literal_unselected" in checkpoint_trace
        assert "output" not in checkpoint_trace
        restored = load_execution_state(dump_execution_state(partial_state))
        if force_compatibility_scheduler:
            _restore_compatibility_scheduler(restored)
        resumed_trace, state = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)
        trace = checkpoint_trace + resumed_trace

    assert state.is_complete(), f"graph stalled after {trace}; pending={state._pending_if_exec_nodes}"
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    assert state.results[output_exec_id].collection == ["literal", "literal"]
    assert trace.count("literal_if") == 1
    assert trace.count("per_item_if") == 2
    assert state.source_prepared_mapping["literal_unselected"]
    assert state.source_prepared_mapping["per_item_unselected"]
    assert trace.count("literal_unselected") == 1
    assert trace.count("per_item_unselected") == 1


def test_per_item_if_condition_from_iterate_index_selects_literal_values() -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[10, 20]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="false_value", value="no"))
    graph.add_node(AnyTypeTestInvocation(id="true_value", value="yes"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="output"))
    for source, source_field, destination, destination_field in (
        ("source", "collection", "iterate", "collection"),
        ("iterate", "index", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("false_value", "value", "if", "false_input"),
        ("true_value", "value", "if", "true_input"),
        ("if", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(GraphExecutionState(graph=graph))

    assert state.is_complete(), f"graph stalled after {trace}"
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    assert state.results[output_exec_id].collection == ["no", "yes"]
    assert trace.count("if") == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_deep_branch_root_false_with_two_outer_frames_and_nested_collect(
    force_compatibility_scheduler: bool,
) -> None:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="outer_source", first=[0, 2]),
        IterateInvocation(id="outer"),
        AddInvocation(id="inner_size", b=1),
        RangeOfSizeInvocation(id="inner_source", start=100),
        IterateInvocation(id="inner"),
        AnyTypeTestInvocation(id="body"),
        CollectInvocation(id="branch_collect"),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="fallback", value="F"),
        IfInvocation(id="if"),
        CollectInvocation(id="output"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "inner_size", "a"),
        ("inner_size", "value", "inner_source", "size"),
        ("inner_source", "collection", "inner", "collection"),
        ("inner", "item", "body", "value"),
        ("body", "value", "branch_collect", "item"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}; history={state.executed_history}"
    assert _source_output(state, "output").collection == ["F", [100, 101, 102]]
    assert trace.count("if") == 2
    assert trace.count("branch_collect") == 2
    assert trace.count("fallback") == 1
    assert trace.count("output") == 1


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("extra_inner_consumer", [False, True], ids=["no-extra-consumer", "extra-inner-consumer"])
def test_nested_if_collect_branch_with_all_outer_frames_false_completes(
    force_compatibility_scheduler: bool,
    extra_inner_consumer: bool,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="outer_source", first=["", ""]))
    graph.add_node(IterateInvocation(id="outer"))
    graph.add_node(PolymorphicStringTestInvocation(id="inner_collection"))
    graph.add_node(IterateInvocation(id="inner"))
    graph.add_node(AnyTypeTestInvocation(id="body"))
    graph.add_node(CollectInvocation(id="branch_collect"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="output"))
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "inner_collection", "value"),
        ("inner_collection", "collection", "inner", "collection"),
        ("inner", "item", "body", "value"),
        ("body", "value", "branch_collect", "item"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "output", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    if extra_inner_consumer:
        graph.add_node(AnyTypeTestInvocation(id="extra"))
        graph.add_edge(create_edge("inner", "item", "extra", "value"))

    state = GraphExecutionState(graph=graph)
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)
    trace, state = _run_graph(state)

    assert state.is_complete(), (
        f"graph stalled after {trace}; prepared={state.source_prepared_mapping}; pending_if={state._pending_if_exec_nodes}; "
        f"inactive_inner={state._is_source_inactive('inner')}; "
        f"inner_dependencies={state._get_source_activation_dependencies('inner')}"
    )
    output_exec_id = next(iter(state.source_prepared_mapping["output"]))
    assert state.results[output_exec_id].collection == ["fallback", "fallback"]
    assert trace.count("branch_collect") == 2
    assert trace.count("body") == 2
    assert "inner" in trace
    assert ("extra" in trace) is extra_inner_consumer
    assert state.is_complete(), f"graph stalled after {trace}"
    assert state.next() is None
    assert not state._ready_node_ids
    assert all(not queue for queue in state._ready_queues.values())


def _sibling_collect_if_graph(
    *,
    left: list[int],
    right: list[int],
    condition_axis: str = "left",
    collect_field: str = "true_input",
    same_if_both_fields: bool = False,
) -> Graph:
    """Build the #9820 shape: a Collect over a left x right product feeds one branch of a per-item If."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="left_source", first=left),
        CollectionConcatInvocation(id="right_source", first=right),
        IterateInvocation(id="left"),
        IterateInvocation(id="right"),
        AddInvocation(id="body"),
        CollectInvocation(id="branch_collect"),
        AddInvocation(id="minus_one", b=-1),
        FixedCollectionTestInvocation(id="condition"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    other_field = "false_input" if collect_field == "true_input" else "true_input"
    edges = [
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        (condition_axis, "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", collect_field),
        ("if", "value", "collect", "item"),
    ]
    if same_if_both_fields:
        edges.append(("branch_collect", "collection", "if", other_field))
    else:
        graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
        edges.append(("fallback", "value", "if", other_field))
    for source, source_field, destination, destination_field in edges:
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


def _collect_output(state: GraphExecutionState, source_id: str = "collect") -> list[Any]:
    return state.results[next(iter(state.source_prepared_mapping[source_id]))].collection


def _zip_collect_branch_with_root_condition_graph(condition_value: int) -> Graph:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="left_source", first=[1, 2]),
        CollectionConcatInvocation(id="right_source", first=[10, 20]),
        IterateInvocation(id="left"),
        IterateInvocation(id="right"),
        AddInvocation(id="body"),
        CollectInvocation(id="branch_collect"),
        FixedCollectionTestInvocation(id="condition", value=condition_value),
        AnyTypeTestInvocation(id="fallback", value="fallback"),
        IfInvocation(id="if"),
        AnyTypeTestInvocation(id="after"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("body", "value", "branch_collect", "item"),
        ("condition", "condition", "if", "condition"),
        ("branch_collect", "collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "after", "value"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


def _zip_collect_then_after_graph() -> Graph:
    graph = _zip_collect_branch_with_root_condition_graph(1)
    graph.delete_node("if")
    graph.delete_node("fallback")
    graph.add_edge(create_edge("branch_collect", "collection", "after", "value"))
    return graph


def _zip_collect_branch_with_after2_graph() -> Graph:
    graph = _zip_collect_branch_with_root_condition_graph(condition_value=1)
    graph.add_node(AnyTypeTestInvocation(id="after2"))
    graph.add_edge(create_edge("after", "value", "after2", "value"))
    return graph


def _zip_collect_branch_with_after_collect_graph() -> Graph:
    graph = _zip_collect_branch_with_root_condition_graph(condition_value=1)
    graph.add_node(CollectInvocation(id="after_collect"))
    graph.add_edge(create_edge("after", "value", "after_collect", "item"))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_then_after_completes_without_if(force_compatibility_scheduler: bool) -> None:
    state = GraphExecutionState(graph=_zip_collect_then_after_graph())
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert [state._get_iteration_path(node_id) for node_id in after_ids] == [(0,), (1,)]
    assert [state.results[node_id].value for node_id in after_ids] == [[11, 21], [12, 22]]
    assert trace.count("body") == 4
    assert trace.count("branch_collect") == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_then_after_with_empty_right_completes_without_if(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _zip_collect_then_after_graph()
    graph.update_node("right_source", CollectionConcatInvocation(id="right_source", first=[]))
    state = GraphExecutionState(graph=graph)
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert [state._get_iteration_path(node_id) for node_id in after_ids] == [(0,), (1,)]
    assert [state.results[node_id].value for node_id in after_ids] == [[], []]
    assert trace.count("body") == 0
    assert trace.count("branch_collect") == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("condition_value", "expected"), [(1, [[11, 21], [12, 22]]), (0, "fallback")], ids=["true", "false"]
)
def test_zip_collect_branch_with_root_condition_completes(
    force_compatibility_scheduler: bool, condition_value: int, expected: Any
) -> None:
    state = GraphExecutionState(graph=_zip_collect_branch_with_root_condition_graph(condition_value))
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    if_ids = set(state.source_prepared_mapping["if"])
    activation_tokens = sorted(
        (
            token
            for token in state.execution_tokens.values()
            if token.token_kind == "activation" and token.owner_node_id in if_ids
        ),
        key=lambda token: token.frame.iteration_path,
    )
    if condition_value:
        assert [state._get_iteration_path(node_id) for node_id in after_ids] == [(0,), (1,)]
        assert [state.results[node_id].value for node_id in after_ids] == expected
        assert trace.count("body") == 4
        assert trace.count("branch_collect") == 2
        assert trace.count("if") == 2
        assert [(token.port, token.frame.iteration_path) for token in activation_tokens] == [
            ("true_input", (0,)),
            ("true_input", (1,)),
        ]
        restored = load_execution_state(dump_execution_state(state))
        assert restored.is_complete()
        assert not restored.has_error()
        restored_after_ids = sorted(restored.source_prepared_mapping["after"], key=restored._get_iteration_path)
        assert [restored.results[node_id].value for node_id in restored_after_ids] == expected
    else:
        assert [state._get_iteration_path(node_id) for node_id in after_ids] == [()]
        assert [state.results[node_id].value for node_id in after_ids] == [expected]
        assert trace.count("body") == 4
        assert trace.count("branch_collect") == 2
        assert trace.count("if") == 1
        assert [(token.port, token.frame.iteration_path) for token in activation_tokens] == [("false_input", ())]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_root_condition_preserves_frames_through_ordinary_descendants(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_zip_collect_branch_with_after2_graph())
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    after2_ids = sorted(state.source_prepared_mapping["after2"], key=state._get_iteration_path)
    assert [state._get_iteration_path(node_id) for node_id in after2_ids] == [(0,), (1,)]
    assert [state.results[node_id].value for node_id in after2_ids] == [[11, 21], [12, 22]]
    assert trace.count("after2") == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_root_condition_preserves_groups_in_downstream_collect(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_zip_collect_branch_with_after_collect_graph())
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    collect_ids = sorted(state.source_prepared_mapping["after_collect"], key=state._get_iteration_path)
    assert len(collect_ids) == 1
    assert state._get_iteration_path(collect_ids[0]) == ()
    assert state.results[collect_ids[0]].collection == [[11, 21], [12, 22]]
    assert trace.count("after_collect") == 1


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_root_condition_expansion_rolls_back_after_if_initialization_failure(
    monkeypatch: pytest.MonkeyPatch, force_compatibility_scheduler: bool
) -> None:
    state = GraphExecutionState(graph=_zip_collect_branch_with_root_condition_graph(condition_value=1))
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    while (
        len(
            [exec_id for exec_id in state.source_prepared_mapping.get("branch_collect", ()) if exec_id in state.results]
        )
        < 2
    ):
        node = state.next()
        assert node is not None
        state.complete(node.id, node.invoke(Mock()))

    root_if_ids = [
        exec_id for exec_id in state.source_prepared_mapping["if"] if state._get_iteration_path(exec_id) == ()
    ]
    assert len(root_if_ids) == 1
    root_if_id = root_if_ids[0]
    assert root_if_id not in state.executed

    before_nodes = set(state.execution_graph.nodes)
    before_edges = tuple(state.execution_graph.edges)
    before_prepared_sources = dict(state.prepared_source_mapping)
    before_source_prepared = {source_id: set(exec_ids) for source_id, exec_ids in state.source_prepared_mapping.items()}
    before_paths = dict(state.prepared_iteration_paths)
    before_indegree = dict(state.indegree)
    before_tokens = state.execution_tokens.copy()
    before_gates = copy.deepcopy(state._generic_runtime().gates)
    materializer = state._materializer()
    initialize_execution_node = materializer._initialize_execution_node

    def fail_after_if_initialization(exec_node_id: str, input_edges: Any = None) -> None:
        initialize_execution_node(exec_node_id, input_edges)
        if state.prepared_source_mapping.get(exec_node_id) == "if" and state._get_iteration_path(exec_node_id) == (1,):
            raise RuntimeError("injected If-copy initialization failure")

    monkeypatch.setattr(materializer, "_initialize_execution_node", fail_after_if_initialization)
    with pytest.raises(RuntimeError, match="injected If-copy initialization failure"):
        while (node := state.next()) is not None:
            state.complete(node.id, node.invoke(Mock()))

    assert set(state.execution_graph.nodes) == before_nodes
    assert tuple(state.execution_graph.edges) == before_edges
    assert state.prepared_source_mapping == before_prepared_sources
    assert state.source_prepared_mapping == before_source_prepared
    assert state.prepared_iteration_paths == before_paths
    assert state.indegree == before_indegree
    assert state.execution_tokens == before_tokens
    assert state._generic_runtime().gates == before_gates
    assert state._get_iteration_path(root_if_id) == ()

    monkeypatch.undo()
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    assert state.is_complete(), f"graph stalled after retry: {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert [state.results[node_id].value for node_id in after_ids] == [[11, 21], [12, 22]]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_root_condition_deferred_consumer_failure_rolls_back_and_retries(
    monkeypatch: pytest.MonkeyPatch, force_compatibility_scheduler: bool
) -> None:
    state = GraphExecutionState(graph=_zip_collect_branch_with_root_condition_graph(condition_value=1))
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    while (
        len(
            [exec_id for exec_id in state.source_prepared_mapping.get("branch_collect", ()) if exec_id in state.results]
        )
        < 2
    ):
        node = state.next()
        assert node is not None
        state.complete(node.id, node.invoke(Mock()))

    root_if_exec_ids = [
        exec_id for exec_id in state.source_prepared_mapping["if"] if state._get_iteration_path(exec_id) == ()
    ]
    assert len(root_if_exec_ids) == 1
    state._materializer().create_execution_node("after", [("if", root_if_exec_ids[0])], iteration_path=())
    assert len(state.source_prepared_mapping["after"]) == 1

    materializer_type = graph_module._ExecutionMaterializer
    initialize_execution_node = materializer_type._initialize_execution_node
    run_materialization_transaction = state._run_materialization_transaction
    failed_transaction_snapshot: dict[str, Any] | None = None

    def snapshot_state() -> dict[str, Any]:
        return {
            "nodes": {
                node_id: copy.deepcopy(state.execution_graph.get_node(node_id))
                for node_id in state.execution_graph.nodes
            },
            "edges": copy.deepcopy(tuple(state.execution_graph.edges)),
            "prepared_source_mapping": copy.deepcopy(state.prepared_source_mapping),
            "source_prepared_mapping": copy.deepcopy(state.source_prepared_mapping),
            "prepared_iteration_paths": copy.deepcopy(state.prepared_iteration_paths),
            "indegree": copy.deepcopy(state.indegree),
            "execution_tokens": copy.deepcopy(state.execution_tokens),
            "gates": copy.deepcopy(state._generic_runtime().gates),
        }

    def capture_failed_transaction(operation: Any) -> Any:
        nonlocal failed_transaction_snapshot
        transaction_snapshot = snapshot_state() if state._apply_transaction is None else None
        try:
            return run_materialization_transaction(operation)
        except RuntimeError as error:
            if transaction_snapshot is not None and str(error) == "injected deferred consumer initialization failure":
                failed_transaction_snapshot = transaction_snapshot
            raise

    def fail_after_second_frame(materializer: Any, exec_node_id: str, input_edges: Any = None) -> None:
        initialize_execution_node(materializer, exec_node_id, input_edges)
        if (
            materializer._state is state
            and state.prepared_source_mapping.get(exec_node_id) == "after"
            and state._get_iteration_path(exec_node_id) == (1,)
        ):
            raise RuntimeError("injected deferred consumer initialization failure")

    monkeypatch.setattr(materializer_type, "_initialize_execution_node", fail_after_second_frame)
    monkeypatch.setattr(state, "_run_materialization_transaction", capture_failed_transaction)
    with pytest.raises(RuntimeError, match="injected deferred consumer initialization failure"):
        while (node := state.next()) is not None:
            state.complete(node.id, node.invoke(Mock()))

    assert failed_transaction_snapshot is not None, "injected failure did not occur in a materialization transaction"
    assert snapshot_state() == failed_transaction_snapshot

    monkeypatch.undo()
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    assert state.is_complete(), f"graph stalled after retry: {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert [state.results[node_id].value for node_id in after_ids] == [[11, 21], [12, 22]]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_branch_with_empty_selected_collect_completes(force_compatibility_scheduler: bool) -> None:
    graph = _zip_collect_branch_with_root_condition_graph(condition_value=1)
    graph.update_node("left_source", CollectionConcatInvocation(id="left_source", first=[]))
    state = GraphExecutionState(graph=graph)
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    collect_ids = sorted(state.source_prepared_mapping["branch_collect"], key=state._get_iteration_path)
    assert len(after_ids) == 1
    assert state._get_iteration_path(after_ids[0]) == ()
    assert state.results[after_ids[0]].value == []
    assert len(collect_ids) == 1
    assert state.results[collect_ids[0]].collection == []
    assert trace.count("right") == 2
    assert trace.count("body") == 0
    assert trace.count("branch_collect") == 1
    assert trace.count("if") == 1
    activation_tokens = [token for token in state.execution_tokens.values() if token.token_kind == "activation"]
    assert [(token.port, token.frame.iteration_path) for token in activation_tokens] == [("true_input", ())]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_branch_with_empty_right_preserves_left_frames(force_compatibility_scheduler: bool) -> None:
    graph = _zip_collect_branch_with_root_condition_graph(condition_value=1)
    graph.update_node("right_source", CollectionConcatInvocation(id="right_source", first=[]))
    state = GraphExecutionState(graph=graph)
    state._execution_scheduler = (
        _ExecutionScheduler(state) if force_compatibility_scheduler else _GenericGraphSchedulerAdapter(state)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert [state._get_iteration_path(node_id) for node_id in after_ids] == [(0,), (1,)]
    assert [state.results[node_id].value for node_id in after_ids] == [[], []]
    assert trace.count("body") == 0
    assert trace.count("branch_collect") == 2
    assert trace.count("if") == 2
    tokens = sorted(
        (token for token in state.execution_tokens.values() if token.token_kind == "activation"),
        key=lambda token: token.frame.iteration_path,
    )
    assert [(token.port, token.frame.iteration_path) for token in tokens] == [
        ("true_input", (0,)),
        ("true_input", (1,)),
    ]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_zip_collect_branch_activation_frames_resume_after_round_trip(force_compatibility_scheduler: bool) -> None:
    state = GraphExecutionState(graph=_zip_collect_branch_with_root_condition_graph(condition_value=1))
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    partial_trace, state = _run_graph(
        state,
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=15,
    )
    assert partial_trace[-1] == "if"
    assert partial_trace.count("if") == 1
    assert not state.is_complete()
    assert not state.has_error()
    partial_if_ids = sorted(state.source_prepared_mapping["if"], key=state._get_iteration_path)
    assert [state._get_iteration_path(node_id) for node_id in partial_if_ids] == [(0,), (1,)]
    assert sum(node_id in state.results for node_id in partial_if_ids) == 1
    assert sum(node_id not in state.results for node_id in partial_if_ids) == 1

    state = load_execution_state(dump_execution_state(state))
    if force_compatibility_scheduler:
        _restore_compatibility_scheduler(state)
    remaining_trace, state = _run_graph(state)

    assert state.is_complete(), f"resume stalled after {remaining_trace}"
    assert not state.has_error()
    assert not state._pending_if_exec_nodes
    assert not state._has_pending_lifecycle_execution()
    after_ids = sorted(state.source_prepared_mapping["after"], key=state._get_iteration_path)
    assert [state.results[node_id].value for node_id in after_ids] == [[11, 21], [12, 22]]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([5, 6, 7, 8], [10], [[15, 16, 17, 18]]),
        ([1, 2, 3], [10, 20], [[11, 12, 13], [21, 22, 23]]),
    ],
    ids=["one-right-item", "two-right-items"],
)
def test_sibling_collect_branch_keeps_every_item_when_condition_comes_from_the_other_axis(
    force_compatibility_scheduler: bool, left: list[int], right: list[int], expected: list[list[int]]
) -> None:
    state = GraphExecutionState(graph=_sibling_collect_if_graph(left=left, right=right, condition_axis="right"))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _collect_output(state) == expected
    assert trace.count("body") == len(left) * len(right)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("left", "collect_field", "expected"),
    [
        ([1, 2], "true_input", ["fallback", []]),
        ([2, 2], "true_input", [[], []]),
        ([2], "true_input", [[]]),
        ([1, 2], "false_input", [[], "fallback"]),
    ],
    ids=["mixed", "all-selected", "single-selected", "false-branch"],
)
def test_sibling_collect_branch_with_empty_right_collection_completes(
    force_compatibility_scheduler: bool, left: list[int], collect_field: str, expected: list[Any]
) -> None:
    state = GraphExecutionState(graph=_sibling_collect_if_graph(left=left, right=[], collect_field=collect_field))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _collect_output(state) == expected
    assert "body" not in trace


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_one_collect_may_feed_both_branches_of_the_same_if(force_compatibility_scheduler: bool) -> None:
    state = GraphExecutionState(graph=_sibling_collect_if_graph(left=[1, 2], right=[10, 20], same_if_both_fields=True))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _collect_output(state) == [[11, 21], [12, 22]]


def _nested_collect_branch_graph(*, outer_values: list[int], extra_consumer_of: str) -> Graph:
    """Per-outer If whose true branch collects an inner Iterate; another node also consumes the inner axis."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="outer_source", first=outer_values),
        IterateInvocation(id="outer"),
        RangeInvocation(id="range", start=0, step=1),
        IterateInvocation(id="inner"),
        AddInvocation(id="body", b=100),
        CollectInvocation(id="inner_collect"),
        AnyTypeTestInvocation(id="root_false", value="F"),
        AddInvocation(id="minus_one", b=-1),
        FixedCollectionTestInvocation(id="condition"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
        AnyTypeTestInvocation(id="extra"),
        CollectInvocation(id="extra_collect"),
    ):
        graph.add_node(node)
    extra_field = "item" if extra_consumer_of == "inner" else "value"
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "range", "stop"),
        ("range", "collection", "inner", "collection"),
        ("inner", "item", "body", "a"),
        ("body", "value", "inner_collect", "item"),
        ("outer", "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("inner_collect", "collection", "if", "true_input"),
        ("root_false", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
        (extra_consumer_of, extra_field, "extra", "value"),
        ("extra", "value", "extra_collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("extra_consumer_of", ["inner", "body"])
@pytest.mark.parametrize(
    ("outer_values", "expected"),
    [([2], [[100, 101]]), ([3, 1, 2], [[100, 101, 102], "F", [100, 101]])],
    ids=["single-outer", "mixed-outer"],
)
def test_nested_collect_branch_with_extra_inner_consumer_runs_if_once_per_outer_item(
    force_compatibility_scheduler: bool, extra_consumer_of: str, outer_values: list[int], expected: list[Any]
) -> None:
    state = GraphExecutionState(
        graph=_nested_collect_branch_graph(outer_values=outer_values, extra_consumer_of=extra_consumer_of)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert _collect_output(state) == expected
    assert trace.count("if") == len(outer_values)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    "conditions",
    [[True], [False], [True, False], [False, False]],
    ids=["selected", "never-selected", "mixed", "all-unselected"],
)
def test_if_with_unrelated_branch_axis_is_rejected_before_any_node_runs(
    force_compatibility_scheduler: bool, conditions: list[bool]
) -> None:
    """The axis mismatch is topological, so it must not depend on condition values or run upstream work first."""
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="branch_source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="branch_iterate"))
    graph.add_node(AnyTypeTestInvocation(id="branch_value"))
    graph.add_node(CollectionConcatInvocation(id="condition_source", first=conditions))
    graph.add_node(IterateInvocation(id="condition_iterate"))
    graph.add_node(FixedCollectionTestInvocation(id="condition"))
    graph.add_node(AnyTypeTestInvocation(id="fallback", value="fallback"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    for source, source_field, destination, destination_field in (
        ("branch_source", "collection", "branch_iterate", "collection"),
        ("branch_iterate", "item", "branch_value", "value"),
        ("condition_source", "collection", "condition_iterate", "collection"),
        ("condition_iterate", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("branch_value", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))

    executed: list[str] = []
    with pytest.raises(graph_if_runtime.UnsupportedIfIterationAxesError):
        graph.validate_self()
        state = GraphExecutionState(graph=graph)
        if force_compatibility_scheduler:
            state._execution_scheduler = _ExecutionScheduler(state)
        while (node := state.next()) is not None:
            executed.append(state.prepared_source_mapping[node.id])
            state.complete(node.id, node.invoke(Mock()))
    assert executed == []


def _product_branch_deeper_than_condition_graph() -> Graph:
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="left_source", first=[1, 2]),
        CollectionConcatInvocation(id="right_source", first=[10, 20]),
        IterateInvocation(id="left"),
        IterateInvocation(id="right"),
        AddInvocation(id="body"),
        AddInvocation(id="minus_one", b=-1),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="fallback", value="fallback"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("left_source", "collection", "left", "collection"),
        ("right_source", "collection", "right", "collection"),
        ("left", "item", "body", "a"),
        ("right", "item", "body", "b"),
        ("left", "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("body", "value", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


def _nested_branch_deeper_than_condition_graph() -> Graph:
    """Condition per outer item; true branch per inner item, false branch per outer item."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="outer_source", first=[1, 2]),
        IterateInvocation(id="outer"),
        RangeInvocation(id="range", start=0, step=1),
        IterateInvocation(id="inner"),
        AddInvocation(id="minus_one", b=-1),
        FixedCollectionTestInvocation(id="condition"),
        MarkedAnyTypeTestInvocation(id="true_branch", marker="t"),
        MarkedAnyTypeTestInvocation(id="false_branch", marker="f"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "range", "stop"),
        ("range", "collection", "inner", "collection"),
        ("outer", "item", "minus_one", "a"),
        ("minus_one", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("inner", "item", "true_branch", "value"),
        ("outer", "item", "false_branch", "value"),
        ("true_branch", "value", "if", "true_input"),
        ("false_branch", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


def _nested_branch_with_root_false_graph() -> Graph:
    """Condition per outer item; true branch per inner item, false branch at root."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="outer_source", first=[3, 2]),
        IterateInvocation(id="outer"),
        RangeInvocation(id="range", start=0, step=1),
        IterateInvocation(id="inner"),
        AddInvocation(id="body", b=100),
        AddInvocation(id="minus_two", b=-2),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="root_false", value="F"),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "range", "stop"),
        ("range", "collection", "inner", "collection"),
        ("inner", "item", "body", "a"),
        ("outer", "item", "minus_two", "a"),
        ("minus_two", "value", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("body", "value", "if", "true_input"),
        ("root_false", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    "build_graph",
    [
        _product_branch_deeper_than_condition_graph,
        _nested_branch_deeper_than_condition_graph,
        _nested_branch_with_root_false_graph,
    ],
    ids=["product-branch", "nested-true-branch", "nested-branch-root-false"],
)
def test_if_branch_deeper_than_its_condition_completes_or_is_rejected(
    force_compatibility_scheduler: bool, build_graph: Callable[[], Graph]
) -> None:
    """Deeper open branch axes are explicitly rejected before any node executes."""
    state = GraphExecutionState(graph=build_graph())
    with pytest.raises(
        graph_if_runtime.UnsupportedIfIterationAxesError,
        match=(
            r"If node 'if' cannot select branch input 'true_input' from deeper open iterator axes "
            r"without a Collect boundary"
        ),
    ):
        _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    assert state.executed_history == []


def _broadcast_deeper_if_graph(*, selected: bool) -> Graph:
    """An outer condition selects one of two complete inner-Iterate branches."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="outer_source", first=[2, 0] if selected else [0, 2]),
        IterateInvocation(id="outer"),
        AddInvocation(id="range_stop", b=1),
        RangeInvocation(id="range", start=0, step=1),
        IterateInvocation(id="inner"),
        FixedCollectionTestInvocation(id="condition"),
        AddInvocation(id="true_value", b=10),
        AddInvocation(id="false_value", b=100),
        IfInvocation(id="if"),
        CollectInvocation(id="collect"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("outer_source", "collection", "outer", "collection"),
        ("outer", "item", "condition", "value"),
        ("condition", "condition", "if", "condition"),
        ("outer", "item", "range_stop", "a"),
        ("range_stop", "value", "range", "stop"),
        ("range", "collection", "inner", "collection"),
        ("inner", "item", "true_value", "a"),
        ("inner", "item", "false_value", "a"),
        ("true_value", "value", "if", "true_input"),
        ("false_value", "value", "if", "false_input"),
        ("if", "value", "collect", "item"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("selected", [True, False], ids=["true-branch", "false-branch"])
def test_if_broadcasts_a_deeper_iterate_branch_across_each_outer_condition_frame(
    force_compatibility_scheduler: bool, selected: bool
) -> None:
    state = GraphExecutionState(graph=_broadcast_deeper_if_graph(selected=selected))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error()
    expected = [[10, 11, 12], [100]] if selected else [[100], [10, 11, 12]]
    collect_nodes = sorted(state.source_prepared_mapping["collect"], key=state._get_iteration_path)
    collected = [state.results[node_id].collection for node_id in collect_nodes]
    assert collected == expected, f"{trace=}"
    assert trace.count("if") == 4
    assert trace.count("true_value") == 4
    assert trace.count("false_value") == 4
    assert len(collect_nodes) == 2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_if_broadcast_deeper_iterate_frames_resume_after_dump_load(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_broadcast_deeper_if_graph(selected=True))
    _, partial = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler, stop_after=7)
    restored = load_execution_state(dump_execution_state(partial))

    trace, restored = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    assert restored.is_complete(), f"graph stalled after resume: {trace}"
    collect_nodes = sorted(restored.source_prepared_mapping["collect"], key=restored._get_iteration_path)
    assert [restored.results[node_id].collection for node_id in collect_nodes] == [[10, 11, 12], [100]]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("condition", "per_item_field", "root_field", "expected_value"),
    [
        (True, "false_input", "true_input", "root"),
        (False, "true_input", "false_input", "root"),
        (False, "true_input", None, None),
    ],
    ids=["true-selects-root", "false-selects-root", "false-selects-unwired"],
)
def test_literal_if_selecting_a_root_branch_runs_both_branches_eagerly(
    force_compatibility_scheduler: bool,
    condition: bool,
    per_item_field: str,
    root_field: str | None,
    expected_value: str | None,
) -> None:
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[1, 2]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(AddInvocation(id="per_item", b=10))
    graph.add_node(IfInvocation(id="if", condition=condition))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "per_item", "a"))
    graph.add_edge(create_edge("per_item", "value", "if", per_item_field))
    graph.add_edge(create_edge("if", "value", "collect", "item"))
    if root_field is not None:
        graph.add_node(AnyTypeTestInvocation(id="root", value="root"))
        graph.add_edge(create_edge("root", "value", "if", root_field))
    state = GraphExecutionState(graph=graph)

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert trace.count("per_item") == 2
    collected = _collect_output(state)
    assert collected == [expected_value, expected_value]
    assert trace.count("if") == 2


def test_deep_if_branch_chain_does_not_need_recursion_per_chain_node() -> None:
    """Guard #9821 cheaply: a recursive traversal exceeds this limit long before the issue's 1,000-node repro does."""
    chain_length = 150
    graph = Graph()
    graph.add_node(CollectionConcatInvocation(id="source", first=[True, False]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_node(MarkedAnyTypeTestInvocation(id="false_branch", marker="f"))
    for index in range(chain_length):
        graph.add_node(AnyTypeTestInvocation(id=f"chain_{index}"))
    graph.add_edge(create_edge("source", "collection", "iterate", "collection"))
    graph.add_edge(create_edge("iterate", "item", "if", "condition"))
    graph.add_edge(create_edge("iterate", "item", "chain_0", "value"))
    graph.add_edge(create_edge("iterate", "item", "false_branch", "value"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    for index in range(chain_length - 1):
        graph.add_edge(create_edge(f"chain_{index}", "value", f"chain_{index + 1}", "value"))
    graph.add_edge(create_edge(f"chain_{chain_length - 1}", "value", "if", "true_input"))
    graph.add_edge(create_edge("if", "value", "collect", "item"))
    state = GraphExecutionState(graph=graph)

    previous_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack()) + 250)
    try:
        _, state = _run_graph(state)
    finally:
        sys.setrecursionlimit(previous_limit)

    assert state.is_complete()
    assert _collect_output(state) == [True, "fFalse"]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_root_if_waits_for_reopened_collect_axis(force_compatibility_scheduler: bool) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=["a", "b"]),
            IterateInvocation(id="it"),
            AnyTypeTestInvocation(id="m"),
            CollectInvocation(id="first"),
            IterateInvocation(id="rit"),
            AnyTypeTestInvocation(id="rm"),
            IfInvocation(id="if"),
            BooleanInvocation(id="cond", value=True),
            AnyTypeTestInvocation(id="root", value="RR"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "it", "collection"),
            ("it", "item", "m", "value"),
            ("m", "value", "first", "item"),
            ("first", "collection", "rit", "collection"),
            ("rit", "item", "rm", "value"),
            ("rm", "value", "if", "true_input"),
            ("root", "value", "if", "false_input"),
            ("cond", "value", "if", "condition"),
            ("if", "value", "collect", "item"),
        ],
    )
    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )
    assert state.is_complete(), trace
    assert _source_values(state, "collect") == {(): ["a", "b"]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("reverse_items", [False, True])
def test_plain_literal_if_chain_preserves_collect_items(
    force_compatibility_scheduler: bool, sibling: bool, reverse_items: bool
) -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=["x", "y"]),
        IterateInvocation(id="it"),
        MarkedAnyTypeTestInvocation(id="m", marker="m"),
        IfInvocation(id="if0", condition=True),
        IfInvocation(id="if1", condition=True),
        AnyTypeTestInvocation(id="fb0", value="R0"),
        AnyTypeTestInvocation(id="fb1", value="R1"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "it", "collection"),
        ("it", "item", "m", "value"),
        ("m", "value", "if0", "true_input"),
        ("fb0", "value", "if0", "false_input"),
        ("if0", "value", "if1", "true_input"),
        ("fb1", "value", "if1", "false_input"),
    ]
    items = [("if1", "value", "collect", "item")]
    if sibling:
        nodes += [
            CollectionConcatInvocation(id="srcb", first=["p", "q", "r"]),
            IterateInvocation(id="itb"),
            MarkedAnyTypeTestInvocation(id="n", marker="n"),
        ]
        edges += [("srcb", "collection", "itb", "collection"), ("itb", "item", "n", "value")]
        items += [("n", "value", "collect", "item")]
    edges += list(reversed(items)) if reverse_items else items
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    assert state.is_complete(), trace
    values = _source_values(state, "collect")
    assert set(values) == {()}
    if sibling:
        assert set(values[()][:2]) == {"mx", "np"}
        assert set(values[()][2:4]) == {"my", "nq"}
        assert values[()][4:] == ["nr"]
    else:
        assert values[()] == ["mx", "my"]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("inner_condition", [False, True])
@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("collect", [False, True])
def test_rejected_nested_if_with_shared_direct_and_for_axis_completes(
    force_compatibility_scheduler: bool, inner_condition: bool, wired: bool, collect: bool
) -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=[["a"]]),
        IterateInvocation(id="it"),
        AnyTypeTestInvocation(id="cm"),
        CollectInvocation(id="col"),
        AnyTypeTestInvocation(id="p3"),
        ForInvocation(id="for"),
        AnyTypeTestInvocation(id="fb"),
        ForReturnInvocation(id="ret"),
        AnyTypeTestInvocation(id="p8"),
        AnyTypeTestInvocation(id="m9"),
        IfInvocation(id="inner", condition=inner_condition),
        IfInvocation(id="outer"),
        BooleanInvocation(id="cond", value=True),
    ]
    edges = [
        ("src", "collection", "it", "collection"),
        ("it", "item", "cm", "value"),
        ("cm", "value", "col", "item"),
        ("col", "collection", "p3", "value"),
        ("p3", "value", "outer", "true_input"),
        ("it", "item", "for", "collection"),
        ("for", "item", "fb", "value"),
        ("fb", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "p8", "value"),
        ("p8", "value", "inner", "true_input"),
        ("it", "item", "m9", "value"),
        ("m9", "value", "inner", "false_input"),
        ("inner", "value", "outer", "false_input"),
        ("cond", "value", "outer", "condition"),
    ]
    if wired:
        nodes += [BooleanInvocation(id="inner_cond", value=inner_condition)]
        edges += [("inner_cond", "value", "inner", "condition")]
    if collect:
        nodes += [CollectInvocation(id="collect")]
        edges += [("outer", "value", "collect", "item")]
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    assert state.is_complete(), trace
    assert _source_values(state, "outer") == {(0,): [["a"]]}
    if collect:
        assert _source_values(state, "collect") == {(): [[["a"]]]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
@pytest.mark.parametrize("inner_condition", [False, True])
def test_nested_literal_branch_validation_preserves_shared_frames(
    force_compatibility_scheduler: bool, inner_condition: bool
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["a", "b"], ["", ""]]),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="cc"),
            IterateInvocation(id="it1"),
            MarkedAnyTypeTestInvocation(id="m1", marker="T:"),
            MarkedAnyTypeTestInvocation(id="m4", marker="U:"),
            AnyTypeTestInvocation(id="root", value="R"),
            IfInvocation(id="inner", condition=inner_condition),
            FixedCollectionTestInvocation(id="cond"),
            IfInvocation(id="outer"),
            CollectInvocation(id="collect"),
        ],
        [
            ("src", "collection", "it0", "collection"),
            ("it0", "item", "cc", "first"),
            ("cc", "collection", "it1", "collection"),
            ("it1", "item", "m1", "value"),
            ("m1", "value", "outer", "true_input"),
            ("it1", "item", "m4", "value"),
            ("m4", "value", "inner", "false_input"),
            ("root", "value", "inner", "true_input"),
            ("inner", "value", "outer", "false_input"),
            ("it0", "item", "cond", "value"),
            ("cond", "condition", "outer", "condition"),
            ("outer", "value", "collect", "item"),
        ],
    )
    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )
    assert state.is_complete(), trace
    assert _source_values(state, "collect") == {(0,): ["T:a", "T:b"], (1,): ["T:", "T:"]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True])
def test_per_item_if_with_deep_literal_chain_completes(force_compatibility_scheduler: bool) -> None:
    nodes = [
        CollectionConcatInvocation(id="src", first=[True]),
        IterateInvocation(id="it"),
        AnyTypeTestInvocation(id="m"),
        AnyTypeTestInvocation(id="root", value="R"),
        IfInvocation(id="outer"),
        CollectInvocation(id="collect"),
    ]
    edges = [
        ("src", "collection", "it", "collection"),
        ("it", "item", "m", "value"),
        ("it", "item", "outer", "condition"),
        ("root", "value", "outer", "false_input"),
        ("outer", "value", "collect", "item"),
    ]
    previous = "m"
    for index in range(600):
        node_id = f"literal{index}"
        nodes.append(IfInvocation(id=node_id, condition=True))
        edges += [(previous, "value", node_id, "true_input"), ("m", "value", node_id, "false_input")]
        previous = node_id
    edges += [(previous, "value", "outer", "true_input")]
    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    assert state.is_complete(), trace
    assert _source_values(state, "collect") == {(): [True]}


def _review_b1_nested_literal_if_collect_graph(*, inner_condition: bool | None = None) -> Graph:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[[["a"], ["b", "c"]], [["d"]]]),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="cc0"),
            IterateInvocation(id="it1"),
            CollectionConcatInvocation(id="cc1"),
            IterateInvocation(id="it2"),
            MarkedAnyTypeTestInvocation(id="t", marker="T:"),
            FixedCollectionTestInvocation(id="cond"),
            AnyTypeTestInvocation(id="root", value="R"),
            IfInvocation(id="inner", condition=True),
            CollectInvocation(id="col"),
            MarkedAnyTypeTestInvocation(id="u", marker="U:"),
            IfInvocation(id="outer"),
            CollectInvocation(id="out"),
        ],
        [
            ("src", "collection", "it0", "collection"),
            ("it0", "item", "cc0", "first"),
            ("cc0", "collection", "it1", "collection"),
            ("it1", "item", "cc1", "first"),
            ("cc1", "collection", "it2", "collection"),
            ("it0", "item", "t", "value"),
            ("t", "value", "outer", "true_input"),
            ("it0", "item", "cond", "value"),
            ("cond", "condition", "outer", "condition"),
            ("root", "value", "inner", "true_input"),
            ("it2", "item", "col", "item"),
            ("col", "collection", "u", "value"),
            ("u", "value", "inner", "false_input"),
            ("inner", "value", "outer", "false_input"),
            ("outer", "value", "out", "item"),
        ],
    )
    if inner_condition is not None:
        graph.update_node("inner", IfInvocation(id="inner"))
        graph.add_node(BooleanInvocation(id="inner_condition", value=inner_condition))
        graph.add_edge(create_edge("inner_condition", "value", "inner", "condition"))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("inner_condition", [None, True], ids=["literal", "wired-root"])
def test_nested_literal_if_collect_preserves_selected_outer_frames(
    force_compatibility_scheduler: bool, inner_condition: bool | None
) -> None:
    state = GraphExecutionState(graph=_review_b1_nested_literal_if_collect_graph(inner_condition=inner_condition))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert _source_values(state, "out") == {(): ["T:[['a'], ['b', 'c']]", "T:[['d']]"]}


def _review_b2_root_condition_for_final_nested_if_graph() -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="empty", first=[]),
            IterateInvocation(id="it0"),
            MarkedAnyTypeTestInvocation(id="m10", marker="bF:"),
            ForInvocation(id="for", collection=["u", "v"]),
            MarkedAnyTypeTestInvocation(id="fb8", marker="F"),
            ForReturnInvocation(id="ret9"),
            IfInvocation(id="iif6"),
            BooleanInvocation(id="cond", value=False),
            MarkedAnyTypeTestInvocation(id="p12", marker="F:"),
            IfInvocation(id="outer", condition=False),
            AnyTypeTestInvocation(id="root", value="R"),
            CollectInvocation(id="out"),
        ],
        [
            ("empty", "collection", "it0", "collection"),
            ("it0", "item", "m10", "value"),
            ("m10", "value", "iif6", "false_input"),
            ("for", "item", "fb8", "value"),
            ("fb8", "value", "ret9", "output"),
            create_loop_linkage("for", "ret9"),
            ("for", "output_collection", "iif6", "true_input"),
            ("cond", "value", "iif6", "condition"),
            ("iif6", "value", "p12", "value"),
            ("p12", "value", "outer", "false_input"),
            ("root", "value", "outer", "true_input"),
            ("outer", "value", "out", "item"),
        ],
    )


def test_static_if_frame_analysis_is_independent_of_runtime_cache_order() -> None:
    def analyze(*, prime_runtime_selection: bool) -> Any:
        state = GraphExecutionState(graph=_review_b2_root_condition_for_final_nested_if_graph())
        ancestry = _IteratorAncestry(state)
        if prime_runtime_selection:
            state.source_prepared_mapping["iif6"] = {"iif6-exec"}
            state._resolved_if_exec_branches["iif6-exec"] = "true_input"
            graph_if_runtime._get_if_runtime_branch_frame_axes(state, ancestry, "iif6")
        return graph_if_runtime._get_if_static_frame_analysis(state, ancestry, "outer")

    assert analyze(prime_runtime_selection=False) == analyze(prime_runtime_selection=True)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("stop_after", [1, 2], ids=["dump-step-1", "dump-step-2"])
def test_root_condition_for_final_nested_if_restores_cold(force_compatibility_scheduler: bool, stop_after: int) -> None:
    graph = _review_b2_root_condition_for_final_nested_if_graph()
    _, expected = _run_graph(
        GraphExecutionState(graph=graph.model_copy(deep=True)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )
    _, partial = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=stop_after,
    )
    restored = load_execution_state(dump_execution_state(partial))

    trace, restored = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    assert restored.is_complete(), trace
    assert _source_values(restored, "out") == _source_values(expected, "out") == {(): []}


def _review_b3_nested_collect_selected_a_graph() -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[[["a"], ["b", "c"]], [[""]]]),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="cc0"),
            IterateInvocation(id="it1"),
            CollectionConcatInvocation(id="cc1"),
            IterateInvocation(id="it2"),
            FixedCollectionTestInvocation(id="cond"),
            AnyTypeTestInvocation(id="a", value="A"),
            AnyTypeTestInvocation(id="b", value="B"),
            IfInvocation(id="if"),
            IfInvocation(id="if2", condition=True),
            MarkedAnyTypeTestInvocation(id="cm", marker="x"),
            CollectInvocation(id="col"),
            MarkedAnyTypeTestInvocation(id="u", marker="U:"),
            CollectInvocation(id="out"),
        ],
        [
            ("src", "collection", "it0", "collection"),
            ("it0", "item", "cc0", "first"),
            ("cc0", "collection", "it1", "collection"),
            ("it1", "item", "cc1", "first"),
            ("cc1", "collection", "it2", "collection"),
            ("it0", "item", "cond", "value"),
            ("cond", "condition", "if", "condition"),
            ("a", "value", "if", "true_input"),
            ("b", "value", "if", "false_input"),
            ("if", "value", "if2", "true_input"),
            ("it2", "item", "cm", "value"),
            ("cm", "value", "col", "item"),
            ("col", "collection", "u", "value"),
            ("u", "value", "if2", "false_input"),
            ("if2", "value", "out", "item"),
        ],
    )


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("stop_after", [2, 5, 8], ids=["dump-step-2", "dump-step-5", "dump-step-8"])
def test_nested_collect_selected_a_survives_dump_load(force_compatibility_scheduler: bool, stop_after: int) -> None:
    state = GraphExecutionState(graph=_review_b3_nested_collect_selected_a_graph())
    _, partial = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler, stop_after=stop_after)
    restored = load_execution_state(dump_execution_state(partial))

    trace, restored = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    assert restored.is_complete(), trace
    assert _source_values(restored, "out") == {(): ["A", "A"]}


def _review_b4_empty_for_if_chain_graph(chain_length: int, *, empty_collect: bool = False) -> Graph:
    nodes: list[Any] = [IterateInvocation(id="rit"), MarkedAnyTypeTestInvocation(id="rm", marker="r")]
    edges: list[Any] = []
    if empty_collect:
        nodes += [
            CollectionConcatInvocation(id="empty_source", first=[]),
            IterateInvocation(id="empty_iterate"),
            CollectInvocation(id="empty_collect"),
        ]
        edges += [
            ("empty_source", "collection", "empty_iterate", "collection"),
            ("empty_iterate", "item", "empty_collect", "item"),
            ("empty_collect", "collection", "rit", "collection"),
        ]
    else:
        nodes += [
            ForInvocation(id="for", collection=[]),
            MarkedAnyTypeTestInvocation(id="fb", marker="f"),
            ForReturnInvocation(id="ret"),
        ]
        edges += [
            ("for", "output_collection", "rit", "collection"),
            ("for", "item", "fb", "value"),
            ("fb", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
        ]
    edges.append(("rit", "item", "rm", "value"))
    nodes.append(CollectInvocation(id="out"))
    previous = "rm"
    for index in range(chain_length):
        if_node = f"rif{index}"
        fallback = f"rr{index}"
        nodes += [
            IfInvocation(id=if_node),
            BooleanInvocation(id=f"cond{index}", value=True),
            AnyTypeTestInvocation(id=fallback, value=f"RR{index}"),
        ]
        edges += [
            (f"cond{index}", "value", if_node, "condition"),
            (previous, "value", if_node, "true_input"),
            (fallback, "value", if_node, "false_input"),
        ]
        previous = if_node
    edges.append((previous, "value", "out", "item"))
    return _graph_from(nodes, edges)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("chain_length", [1, 2, 4], ids=["one-if", "two-if", "four-if"])
@pytest.mark.parametrize("empty_collect", [False, True], ids=["empty-for", "empty-collect-iterate"])
def test_empty_iterator_root_if_chain_completes_empty(
    force_compatibility_scheduler: bool, chain_length: int, empty_collect: bool
) -> None:
    state = GraphExecutionState(graph=_review_b4_empty_for_if_chain_graph(chain_length, empty_collect=empty_collect))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert _source_values(state, "out") == {(): []}


def _empty_collected_iterate_into_if_graph(
    *, wired_condition: bool, shared_upstream: bool = False, upstream_chain_length: int = 1
) -> Graph:
    assert upstream_chain_length > 0
    nodes: list[Any] = [
        CollectionConcatInvocation(id="empty_source", first=[]),
        IterateInvocation(id="iterate"),
        MarkedAnyTypeTestInvocation(id="body", marker="body:"),
        CollectInvocation(id="collected"),
        IterateInvocation(id="re_iterate"),
        MarkedAnyTypeTestInvocation(id="re_body", marker="re:"),
        AnyTypeTestInvocation(id="rr"),
        IfInvocation(id="if") if wired_condition else IfInvocation(id="if", condition=False),
        CollectInvocation(id="out"),
    ]
    edges: list[Any] = [
        ("empty_source", "collection", "iterate", "collection"),
        ("iterate", "item", "body", "value"),
        ("body", "value", "collected", "item"),
        ("collected", "collection", "re_iterate", "collection"),
        ("re_iterate", "item", "re_body", "value"),
        ("re_body", "value", "if", "true_input"),
        ("rr", "value", "if", "false_input"),
        ("if", "value", "out", "item"),
    ]
    upstream_ids = ["upstream", *(f"upstream_{index}" for index in range(1, upstream_chain_length))]
    nodes.extend(
        AnyTypeTestInvocation(id=node_id, **({"value": "RR"} if index == 0 else {}))
        for index, node_id in enumerate(upstream_ids)
    )
    edges.extend(
        [
            (upstream_ids[index - 1], "value", node_id, "value")
            for index, node_id in enumerate(upstream_ids)
            if index > 0
        ]
    )
    edges.append((upstream_ids[-1], "value", "rr", "value"))
    if shared_upstream:
        nodes.append(AnyTypeTestInvocation(id="upstream_sink"))
        edges.append(("upstream", "value", "upstream_sink", "value"))
    if wired_condition:
        nodes.append(BooleanInvocation(id="condition", value=False))
        edges.append(("condition", "value", "if", "condition"))
    return _graph_from(nodes, edges)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("wired_condition", [False, True], ids=["literal-false", "wired-false"])
@pytest.mark.parametrize("upstream_chain_length", [1, 3], ids=["one-ancestor", "three-ancestors"])
@pytest.mark.parametrize(
    "checkpoint", [None, "collected", "condition"], ids=["fresh", "after-collect", "after-condition"]
)
def test_empty_collected_iterate_into_rejected_if_branch_completes(
    force_compatibility_scheduler: bool,
    wired_condition: bool,
    upstream_chain_length: int,
    checkpoint: str | None,
) -> None:
    state = GraphExecutionState(
        graph=_empty_collected_iterate_into_if_graph(
            wired_condition=wired_condition, upstream_chain_length=upstream_chain_length
        )
    )
    if checkpoint is not None:
        _, state = _run_until_source(
            state,
            checkpoint,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        state = load_execution_state(dump_execution_state(state))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    assert _source_values(state, "out") == {(): []}
    assert "re_body" not in trace
    assert not any(source_id.startswith("upstream") for source_id in trace)
    assert "rr" not in trace


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("wired_condition", [False, True], ids=["literal-false", "wired-false"])
def test_empty_collect_rejects_branch_local_upstream_but_keeps_shared_source(
    force_compatibility_scheduler: bool,
    wired_condition: bool,
) -> None:
    state = GraphExecutionState(
        graph=_empty_collected_iterate_into_if_graph(wired_condition=wired_condition, shared_upstream=True)
    )

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    assert _source_values(state, "out") == {(): []}
    assert "upstream" in trace
    assert "upstream_sink" in trace
    assert "re_body" not in trace
    assert "rr" not in trace


def test_empty_collect_iterate_owner_cache_rebuilds_after_graph_edit() -> None:
    state = GraphExecutionState(graph=_empty_collected_iterate_into_if_graph(wired_condition=False))

    dependencies = graph_if_runtime._get_static_selected_collect_iterate_dependencies(state, "upstream", ())
    assert {(dependency.owner_id, dependency.branch) for dependency in dependencies} == {("if", "false_input")}
    original_runtime = state._runtime()

    state.add_node(AnyTypeTestInvocation(id="upstream_sink"))
    state.add_edge(create_edge("upstream", "value", "upstream_sink", "value"))

    assert state._runtime() is not original_runtime
    assert graph_if_runtime._get_static_selected_collect_iterate_dependencies(state, "upstream", ()) == ()


def test_empty_collect_iterate_ancestor_keeps_all_selected_if_dependencies() -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="empty_source", first=[]),
            IterateInvocation(id="iterate"),
            MarkedAnyTypeTestInvocation(id="body", marker="body:"),
            CollectInvocation(id="collected"),
            IterateInvocation(id="inner_re_iterate"),
            MarkedAnyTypeTestInvocation(id="inner_re_body", marker="inner:"),
            AnyTypeTestInvocation(id="upstream", value="RR"),
            AnyTypeTestInvocation(id="rr"),
            IfInvocation(id="inner_if", condition=False),
            IterateInvocation(id="outer_re_iterate"),
            MarkedAnyTypeTestInvocation(id="outer_re_body", marker="outer:"),
            IfInvocation(id="outer_if", condition=False),
            CollectInvocation(id="out"),
        ],
        [
            ("empty_source", "collection", "iterate", "collection"),
            ("iterate", "item", "body", "value"),
            ("body", "value", "collected", "item"),
            ("collected", "collection", "inner_re_iterate", "collection"),
            ("inner_re_iterate", "item", "inner_re_body", "value"),
            ("inner_re_body", "value", "inner_if", "true_input"),
            ("upstream", "value", "rr", "value"),
            ("rr", "value", "inner_if", "false_input"),
            ("inner_if", "value", "outer_if", "false_input"),
            ("collected", "collection", "outer_re_iterate", "collection"),
            ("outer_re_iterate", "item", "outer_re_body", "value"),
            ("outer_re_body", "value", "outer_if", "true_input"),
            ("outer_if", "value", "out", "item"),
        ],
    )
    state = GraphExecutionState(graph=graph)

    dependencies = graph_if_runtime._get_static_selected_collect_iterate_dependencies(state, "upstream", ())

    assert {(dependency.owner_id, dependency.branch) for dependency in dependencies} == {
        ("inner_if", "false_input"),
        ("outer_if", "false_input"),
    }


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("chain_length", [0, 1, 2, 3])
def test_for_final_through_literal_if_chain_groups_by_parent_frame(
    force_compatibility_scheduler: bool, chain_length: int
) -> None:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="src", first=[["a"], ["b"]]),
        IterateInvocation(id="it"),
        ForInvocation(id="for"),
        ForReturnInvocation(id="ret"),
        CollectInvocation(id="out"),
    ]
    edges: list[Any] = [
        ("src", "collection", "it", "collection"),
        ("it", "item", "for", "collection"),
        ("for", "item", "ret", "output"),
        create_loop_linkage("for", "ret"),
    ]
    previous = "for"
    previous_field = "output_collection"
    for index in range(chain_length):
        if_node = f"if{index}"
        nodes += [
            IfInvocation(id=if_node, condition=True),
            AnyTypeTestInvocation(id=f"fallback{index}", value="fallback"),
        ]
        edges += [
            (previous, previous_field, if_node, "true_input"),
            (f"fallback{index}", "value", if_node, "false_input"),
        ]
        previous, previous_field = if_node, "value"
    edges.append((previous, previous_field, "out", "item"))
    graph = _graph_from(nodes, edges)

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert _source_values(state, "out") == {(0,): [["a"]], (1,): [["b"]]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_long_literal_true_if_chain_feeding_collect_completes(
    force_compatibility_scheduler: bool,
) -> None:
    chain_length = 1000
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=["preserved"]),
        IterateInvocation(id="iterate"),
        AnyTypeTestInvocation(id="m"),
        CollectInvocation(id="out"),
    ]
    edges: list[Any] = [("source", "collection", "iterate", "collection"), ("iterate", "item", "m", "value")]
    previous = "m"
    for index in range(chain_length):
        if_node = f"if{index}"
        nodes.append(IfInvocation(id=if_node, condition=True))
        edges.extend(
            [
                (previous, "value", if_node, "true_input"),
                ("m", "value", if_node, "false_input"),
            ]
        )
        previous = if_node
    edges.append((previous, "value", "out", "item"))

    trace, state = _run_graph(
        GraphExecutionState(graph=_graph_from(nodes, edges)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    assert _source_values(state, "out") == {(): ["preserved"]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_if_with_dynamic_boolean_invocation_condition_groups_for_final_by_parent_frame(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[["a"], []]),
            IterateInvocation(id="it"),
            FixedCollectionTestInvocation(id="condition_source"),
            BooleanInvocation(id="condition", value=True),
            ForInvocation(id="for"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="fallback", value="fallback"),
            IfInvocation(id="if"),
            CollectInvocation(id="out"),
        ],
        [
            ("src", "collection", "it", "collection"),
            ("it", "item", "condition_source", "value"),
            ("condition_source", "condition", "condition", "value"),
            ("condition", "value", "if", "condition"),
            ("it", "item", "for", "collection"),
            ("for", "item", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "if", "true_input"),
            ("fallback", "value", "if", "false_input"),
            ("if", "value", "out", "item"),
        ],
    )

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert _source_values(state, "out") == {(0,): [["a"]], (1,): ["fallback"]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_literal_if_after_wired_if_preserves_parent_for_final_frames(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="src", first=[[], ["b"]]),
            IterateInvocation(id="it"),
            FixedCollectionTestInvocation(id="condition_source"),
            BooleanInvocation(id="condition", value=True),
            ForInvocation(id="for"),
            AnyTypeTestInvocation(id="body"),
            ForReturnInvocation(id="ret"),
            AnyTypeTestInvocation(id="inner_fallback", value="inner"),
            IfInvocation(id="inner"),
            AnyTypeTestInvocation(id="outer_fallback", value="outer"),
            IfInvocation(id="outer", condition=True),
            CollectInvocation(id="out"),
        ],
        [
            ("src", "collection", "it", "collection"),
            ("it", "item", "condition_source", "value"),
            ("condition_source", "condition", "condition", "value"),
            ("condition", "value", "inner", "condition"),
            ("it", "item", "for", "collection"),
            ("for", "item", "body", "value"),
            ("body", "value", "ret", "output"),
            create_loop_linkage("for", "ret"),
            ("for", "output_collection", "inner", "true_input"),
            ("inner_fallback", "value", "inner", "false_input"),
            ("inner", "value", "outer", "true_input"),
            ("outer_fallback", "value", "outer", "false_input"),
            ("outer", "value", "out", "item"),
        ],
    )

    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), trace
    assert _source_values(state, "out") == {(0,): ["inner"], (1,): [["b"]]}


def _root_for_final_through_iterate_if_graph(*, wrapper_count: int, wired_condition: bool) -> Graph:
    nodes: list[Any] = [
        ForInvocation(id="for", collection=["a", "b"]),
        MarkedAnyTypeTestInvocation(id="for_body", marker="f"),
        ForReturnInvocation(id="for_return"),
        IterateInvocation(id="rit"),
        MarkedAnyTypeTestInvocation(id="rm", marker="r"),
        AnyTypeTestInvocation(id="fallback", value="R"),
        CollectInvocation(id="out"),
    ]
    edges: list[Any] = [
        ("for", "item", "for_body", "value"),
        ("for_body", "value", "for_return", "output"),
        create_loop_linkage("for", "for_return"),
        ("for", "output_collection", "rit", "collection"),
        ("rit", "item", "rm", "value"),
    ]
    previous_id = "rm"
    previous_field = "value"
    for index in range(wrapper_count):
        if_id = f"if_{index}"
        nodes.append(IfInvocation(id=if_id) if wired_condition else IfInvocation(id=if_id, condition=True))
        edges.extend(
            [
                (previous_id, previous_field, if_id, "true_input"),
                ("fallback", "value", if_id, "false_input"),
            ]
        )
        if wired_condition:
            condition_id = f"condition_{index}"
            nodes.append(BooleanInvocation(id=condition_id, value=True))
            edges.append((condition_id, "value", if_id, "condition"))
        previous_id, previous_field = if_id, "value"
    edges.append((previous_id, previous_field, "out", "item"))
    return _graph_from(nodes, edges)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, "rit"], ids=["fresh", "after-iterate"])
@pytest.mark.parametrize(
    ("wrapper_count", "wired_condition"),
    [(0, False), (1, False), (1, True), (2, False), (2, True)],
    ids=["no-wrapper", "one-literal", "one-wired", "two-literal", "two-wired"],
)
def test_root_for_final_through_iterate_if_wrappers_stays_in_root_group(
    force_compatibility_scheduler: bool,
    checkpoint: str | None,
    wrapper_count: int,
    wired_condition: bool,
) -> None:
    graph = _root_for_final_through_iterate_if_graph(
        wrapper_count=wrapper_count,
        wired_condition=wired_condition,
    )
    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    if checkpoint is not None:
        _, state = _run_until_source(
            state,
            checkpoint,
            force_compatibility_scheduler=force_compatibility_scheduler,
        )
        state = load_execution_state(dump_execution_state(state))
        if not force_compatibility_scheduler:
            state._execution_scheduler = _GenericGraphSchedulerAdapter(state)

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    if force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    else:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert _source_values(state, "out") == {(): ["rfa", "rfb"]}


def _for_final_if_with_iteration_condition_graph(
    *,
    pass_condition: bool,
    collection: list[list[str]] | None = None,
    reverse_nodes: bool = False,
    reverse_edges: bool = False,
) -> Graph:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="src", first=[["a"], ["b", "c"]] if collection is None else collection),
        IterateInvocation(id="it"),
        ForInvocation(id="for"),
        MarkedAnyTypeTestInvocation(id="body", marker="F"),
        ForReturnInvocation(id="ret"),
        FixedCollectionTestInvocation(id="fc"),
        IfInvocation(id="if"),
        AnyTypeTestInvocation(id="fallback", value="R"),
        CollectInvocation(id="out"),
    ]
    edges: list[Any] = [
        ("src", "collection", "it", "collection"),
        ("it", "item", "for", "collection"),
        ("for", "item", "body", "value"),
        ("body", "value", "ret", "output"),
        create_loop_linkage("for", "ret"),
        ("for", "output_collection", "if", "true_input"),
        ("fallback", "value", "if", "false_input"),
        ("it", "item", "fc", "value"),
        ("if", "value", "out", "item"),
    ]
    if pass_condition:
        nodes.append(BooleanInvocation(id="condition"))
        edges += [
            ("fc", "condition", "condition", "value"),
            ("condition", "value", "if", "condition"),
        ]
    else:
        edges.append(("fc", "condition", "if", "condition"))
    if reverse_nodes:
        nodes.reverse()
    if reverse_edges:
        edges = [edges[0], *reversed(edges[1:])]
    return _graph_from(nodes, edges)


@pytest.mark.parametrize("pass_condition", [False, True], ids=["direct-condition", "boolean-pass-through"])
@pytest.mark.parametrize(
    ("checkpoint", "reverse_edges", "reverse_nodes"),
    [(None, False, False), (None, True, True), (3, False, True), (5, True, False)],
    ids=["fresh-forward", "fresh-reverse", "after-step-3", "after-step-5-reverse-edges"],
)
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_for_final_if_iteration_condition_keeps_parent_groups(
    pass_condition: bool,
    checkpoint: int | None,
    reverse_edges: bool,
    reverse_nodes: bool,
    force_compatibility_scheduler: bool,
) -> None:
    graph = _for_final_if_with_iteration_condition_graph(
        pass_condition=pass_condition,
        reverse_nodes=reverse_nodes,
        reverse_edges=reverse_edges,
    )
    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    if checkpoint is not None:
        _, state = _run_graph(
            state,
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after=checkpoint,
        )
        state = load_execution_state(dump_execution_state(state))
        if not force_compatibility_scheduler:
            state._execution_scheduler = _GenericGraphSchedulerAdapter(state)

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    if force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    else:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert _source_values(state, "out") == {(0,): [["Fa"]], (1,): [["Fb", "Fc"]]}


@pytest.mark.parametrize("pass_condition", [False, True], ids=["direct-condition", "boolean-pass-through"])
@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_for_final_if_iteration_condition_keeps_mixed_fallback_and_for_groups(
    pass_condition: bool,
    force_compatibility_scheduler: bool,
) -> None:
    graph = _for_final_if_with_iteration_condition_graph(
        pass_condition=pass_condition,
        collection=[[], ["b", "c"]],
    )

    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), trace
    assert not state.has_error(), state.errors
    if force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _ExecutionScheduler)
    else:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    assert _source_values(state, "out") == {(0,): ["R"], (1,): [["Fb", "Fc"]]}


def _unselected_for_collect_with_sibling_graph(*, pass_condition: bool, reverse_nodes: bool = False) -> Graph:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=[["b"], ["a"]]),
        IterateInvocation(id="it"),
        MarkedAnyTypeTestInvocation(id="selected", marker="T:"),
        ForInvocation(id="for"),
        MarkedAnyTypeTestInvocation(id="for_body", marker="F:"),
        ForReturnInvocation(id="for_return"),
        FixedCollectionTestInvocation(id="condition"),
        IfInvocation(id="if"),
        AnyTypeTestInvocation(id="root", value="S"),
        CollectionConcatInvocation(id="sibling_source", first=["s0", "s1", "s2"]),
        IterateInvocation(id="sibling"),
        CollectInvocation(id="out"),
        AnyTypeTestInvocation(id="downstream"),
    ]
    edges: list[Any] = [
        ("source", "collection", "it", "collection"),
        ("it", "item", "selected", "value"),
        ("selected", "value", "if", "true_input"),
        ("it", "item", "for", "collection"),
        ("for", "item", "for_body", "value"),
        ("for_body", "value", "for_return", "output"),
        create_loop_linkage("for", "for_return"),
        ("for", "output_collection", "if", "false_input"),
        ("it", "item", "condition", "value"),
        ("if", "value", "out", "item"),
        ("root", "value", "out", "item"),
        ("sibling_source", "collection", "sibling", "collection"),
        ("sibling", "item", "out", "item"),
        ("out", "collection", "downstream", "value"),
    ]
    if pass_condition:
        nodes.append(BooleanInvocation(id="condition_passthrough"))
        edges += [
            ("condition", "condition", "condition_passthrough", "value"),
            ("condition_passthrough", "value", "if", "condition"),
        ]
    else:
        edges.append(("condition", "condition", "if", "condition"))
    if reverse_nodes:
        nodes.reverse()
    return _graph_from(nodes, edges)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("pass_condition", "reverse_nodes"),
    [(False, False), (True, False), (False, True)],
    ids=["direct-condition", "boolean-pass-through", "reverse-node-insertion"],
)
def test_unselected_for_does_not_split_root_collect_or_copy_sibling_items(
    force_compatibility_scheduler: bool,
    pass_condition: bool,
    reverse_nodes: bool,
) -> None:
    state = GraphExecutionState(
        graph=_unselected_for_collect_with_sibling_graph(
            pass_condition=pass_condition,
            reverse_nodes=reverse_nodes,
        )
    )
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    outputs = _source_values(state, "out")
    assert set(outputs) == {()}
    assert sorted(outputs[()]) == sorted(["S", "T:['b']", "T:['a']", "s0", "s1", "s2"])
    assert [value for value in outputs[()] if value.startswith("T:")] == ["T:['b']", "T:['a']"]
    assert [value for value in outputs[()] if value in {"s0", "s1", "s2"}] == ["s0", "s1", "s2"]
    assert trace.count("downstream") == 1
    assert {"for", "for_body", "for_return"} <= set(trace)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_unselected_for_collect_grouping_survives_dump_load(
    force_compatibility_scheduler: bool,
) -> None:
    state = GraphExecutionState(graph=_unselected_for_collect_with_sibling_graph(pass_condition=False))
    partial_trace, state = _run_graph(
        state,
        force_compatibility_scheduler=force_compatibility_scheduler,
        stop_after=16,
    )
    assert partial_trace.count("if") == 2
    assert "out" not in partial_trace

    restored = load_execution_state(dump_execution_state(state))
    trace, restored = _run_graph(restored, force_compatibility_scheduler=force_compatibility_scheduler)

    assert restored.is_complete(), trace
    assert not restored.has_error(), restored.errors
    outputs = _source_values(restored, "out")
    assert set(outputs) == {()}
    assert sorted(outputs[()]) == sorted(["S", "T:['b']", "T:['a']", "s0", "s1", "s2"])
    assert [value for value in outputs[()] if value.startswith("T:")] == ["T:['b']", "T:['a']"]
    assert [value for value in outputs[()] if value in {"s0", "s1", "s2"}] == ["s0", "s1", "s2"]
    assert trace.count("downstream") == 1


def _seed52_if_collect_graph() -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="empty", first=[]),
            IterateInvocation(id="it0"),
            MarkedAnyTypeTestInvocation(id="m", marker="bF:"),
            AnyTypeTestInvocation(id="c", value="c"),
            CollectInvocation(id="col"),
            MarkedAnyTypeTestInvocation(id="p", marker="aF:"),
            IfInvocation(id="iif", condition=False),
            AnyTypeTestInvocation(id="T", value="T"),
            IfInvocation(id="outer", condition=True),
            CollectInvocation(id="out"),
        ],
        [
            ("empty", "collection", "it0", "collection"),
            ("it0", "item", "m", "value"),
            ("m", "value", "iif", "false_input"),
            ("c", "value", "col", "item"),
            ("col", "collection", "p", "value"),
            ("p", "value", "iif", "true_input"),
            ("iif", "value", "outer", "false_input"),
            ("T", "value", "outer", "true_input"),
            ("outer", "value", "out", "item"),
        ],
    )


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, 2], ids=["fresh", "after-empty-source"])
def test_empty_unselected_inner_if_retires_while_outer_selects_root_value(
    force_compatibility_scheduler: bool,
    checkpoint: int | None,
) -> None:
    state = GraphExecutionState(graph=_seed52_if_collect_graph())
    if checkpoint is not None:
        partial_trace, state = _run_graph(
            state,
            force_compatibility_scheduler=force_compatibility_scheduler,
            stop_after=checkpoint,
        )
        assert set(partial_trace) == {"T", "empty"}
        assert not state.is_complete()
        assert not state.has_error(), state.errors
        state = load_execution_state(dump_execution_state(state))

    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    assert _source_values(state, "out") == {(): []}
    assert _source_values(state, "outer") == {}


def _asymmetric_collect_chain_seed_graph(source: list[Any]) -> Graph:
    return _graph_from(
        [
            CollectionConcatInvocation(id="src", first=source),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="cc0"),
            IterateInvocation(id="it1"),
            CollectionConcatInvocation(id="cc1"),
            IterateInvocation(id="it2"),
            MarkedAnyTypeTestInvocation(id="cm", marker="x"),
            CollectInvocation(id="col"),
            MarkedAnyTypeTestInvocation(id="p", marker="F:"),
            FixedCollectionTestInvocation(id="condition"),
            IfInvocation(id="if"),
        ],
        [
            ("src", "collection", "it0", "collection"),
            ("it0", "item", "cc0", "first"),
            ("cc0", "collection", "it1", "collection"),
            ("it1", "item", "cc1", "first"),
            ("cc1", "collection", "it2", "collection"),
            ("it2", "item", "cm", "value"),
            ("cm", "value", "col", "item"),
            ("col", "collection", "p", "value"),
            ("p", "value", "if", "false_input"),
            ("it0", "item", "condition", "value"),
            ("condition", "condition", "if", "condition"),
        ],
    )


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    "source",
    [
        pytest.param([[[]]], id="seed-157"),
        pytest.param([[[[""]], [["b"]]], [[[], ["b", "b"]]]], id="seed-795"),
    ],
)
def test_seeded_unwired_if_branch_rejects_asymmetric_collect_chain_before_invocation(
    force_compatibility_scheduler: bool,
    source: list[Any],
) -> None:
    state = GraphExecutionState(graph=_asymmetric_collect_chain_seed_graph(source))
    if force_compatibility_scheduler:
        state._execution_scheduler = _ExecutionScheduler(state)

    with pytest.raises(graph_if_runtime.UnsupportedIfIterationAxesError, match="deeper open iterator axes"):
        state.next()
    assert state.executed_history == []


def _for_final_if_with_unrelated_sibling_graph(collection: list[list[str]]) -> Graph:
    graph = _for_final_if_with_iteration_condition_graph(pass_condition=False, collection=collection)
    graph.add_node(CollectionConcatInvocation(id="sibling_source", first=["s0", "s1", "s2"]))
    graph.add_node(IterateInvocation(id="sibling"))
    graph.add_edge(create_edge("sibling_source", "collection", "sibling", "collection"))
    graph.add_edge(create_edge("sibling", "item", "out", "item"))
    return graph


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("collection", "expected_by_frame"),
    [
        pytest.param([["a"], ["b", "c"]], {(0,): ["Fa"], (1,): ["Fb", "Fc"]}, id="all-for-frames"),
        pytest.param([["a"], []], {(0,): ["Fa"], (1,): "R"}, id="mixed-for-and-fallback"),
    ],
)
def test_selected_for_final_does_not_duplicate_unrelated_sibling_items(
    force_compatibility_scheduler: bool,
    collection: list[list[str]],
    expected_by_frame: dict[tuple[int, ...], Any],
) -> None:
    trace, state = _run_graph(
        GraphExecutionState(graph=_for_final_if_with_unrelated_sibling_graph(collection)),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    outputs = _source_values(state, "out")
    for frame, expected in expected_by_frame.items():
        assert expected in outputs[frame]
        assert all(expected not in values for other_frame, values in outputs.items() if other_frame != frame)
    sibling_values = [
        value
        for _, values in sorted(outputs.items())
        for value in values
        if isinstance(value, str) and value in {"s0", "s1", "s2"}
    ]
    assert sibling_values == ["s0", "s1", "s2"]
    assert sum(map(len, outputs.values())) == 5


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_root_item_broadcasts_into_selected_for_groups_and_keeps_sibling_group(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _for_final_if_with_unrelated_sibling_graph([["a"], ["b", "c"]])
    graph.delete_edge(next(edge for edge in graph._get_input_edges("out", "item") if edge.source.node_id == "if"))
    graph.add_node(IfInvocation(id="outer", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="root", value="ROOT"))
    graph.add_edge(create_edge("if", "value", "outer", "true_input"))
    graph.add_edge(create_edge("outer", "value", "out", "item"))
    graph.add_edge(create_edge("root", "value", "out", "item"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    outputs = _source_values(state, "out")
    assert set(outputs) == {(), (0,), (1,)}
    assert len(outputs[(0,)]) == 2
    assert "ROOT" in outputs[(0,)] and ["Fa"] in outputs[(0,)]
    assert len(outputs[(1,)]) == 2
    assert "ROOT" in outputs[(1,)] and ["Fb", "Fc"] in outputs[(1,)]
    assert outputs[()] == ["s0", "s1", "s2"]
    assert [value for value in outputs[()] if value in {"s0", "s1", "s2"}] == ["s0", "s1", "s2"]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_root_item_broadcast_into_nested_literal_if_for_groups_has_no_empty_root_group(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _for_final_if_with_iteration_condition_graph(pass_condition=False)
    graph.delete_edge(next(edge for edge in graph._get_input_edges("if", "condition")))
    graph.update_node("if", IfInvocation(id="if", condition=True))
    graph.delete_edge(next(edge for edge in graph._get_input_edges("out", "item")))
    graph.add_node(IfInvocation(id="outer", condition=True))
    graph.add_node(AnyTypeTestInvocation(id="root", value="ROOT"))
    graph.add_edge(create_edge("if", "value", "outer", "true_input"))
    graph.add_edge(create_edge("outer", "value", "out", "item"))
    graph.add_edge(create_edge("root", "value", "out", "item"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    outputs = _source_values(state, "out")
    assert set(outputs) == {(0,), (1,)}
    assert len(outputs[(0,)]) == 2
    assert "ROOT" in outputs[(0,)] and ["Fa"] in outputs[(0,)]
    assert len(outputs[(1,)]) == 2
    assert "ROOT" in outputs[(1,)] and ["Fb", "Fc"] in outputs[(1,)]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_root_collect_collection_broadcasts_to_sibling_and_selected_for_groups(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _for_final_if_with_unrelated_sibling_graph([["a"], ["b", "c"]])
    graph.add_node(CollectionConcatInvocation(id="root_collection", first=["ROOT"]))
    graph.add_edge(create_edge("root_collection", "collection", "out", "collection"))

    trace, state = _run_graph(
        GraphExecutionState(graph=graph),
        force_compatibility_scheduler=force_compatibility_scheduler,
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    outputs = _source_values(state, "out")
    assert set(outputs) == {(), (0,), (1,)}
    assert len(outputs[()]) == 4
    assert outputs[()].count("ROOT") == 1
    assert [value for value in outputs[()] if value in {"s0", "s1", "s2"}] == ["s0", "s1", "s2"]
    assert len(outputs[(0,)]) == 2
    assert "ROOT" in outputs[(0,)] and ["Fa"] in outputs[(0,)]
    assert len(outputs[(1,)]) == 2
    assert "ROOT" in outputs[(1,)] and ["Fb", "Fc"] in outputs[(1,)]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_root_collect_item_broadcasts_into_nested_iterator_groups(force_compatibility_scheduler: bool) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="source", first=[0, 10]),
            IterateInvocation(id="outer"),
            RangeOfSizeInvocation(id="inner_source", size=2),
            IterateInvocation(id="inner"),
            AnyTypeTestInvocation(id="inner_item"),
            AnyTypeTestInvocation(id="root_item", value=100),
            CollectInvocation(id="collect"),
        ],
        [
            ("source", "collection", "outer", "collection"),
            ("outer", "item", "inner_source", "start"),
            ("inner_source", "collection", "inner", "collection"),
            ("inner", "item", "inner_item", "value"),
            ("inner_item", "value", "collect", "item"),
            ("root_item", "value", "collect", "item"),
        ],
    )
    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    assert _source_values(state, "collect") == {(0,): [100, 0, 1], (1,): [100, 10, 11]}


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("collection", "expected"),
    [
        pytest.param([["a"]], {(0,): ["a"]}, id="single-nested"),
        pytest.param([[], [["s"]]], {(0,): [], (1,): [["s"]]}, id="empty-before-nonempty"),
        pytest.param([[], []], {(0,): [], (1,): []}, id="all-empty"),
        pytest.param([[["a"]], [], [["b"]]], {(0,): [["a"]], (1,): [], (2,): [["b"]]}, id="ragged-empty-middle"),
    ],
)
def test_collect_preserves_empty_and_ragged_nested_iterator_paths(
    force_compatibility_scheduler: bool,
    collection: list[Any],
    expected: dict[tuple[int, ...], Any],
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="source", first=collection),
            IterateInvocation(id="outer"),
            CollectionConcatInvocation(id="inner_source"),
            IterateInvocation(id="inner"),
            AnyTypeTestInvocation(id="item"),
            CollectInvocation(id="collect"),
        ],
        [
            ("source", "collection", "outer", "collection"),
            ("outer", "item", "inner_source", "first"),
            ("inner_source", "collection", "inner", "collection"),
            ("inner", "item", "item", "value"),
            ("item", "value", "collect", "item"),
        ],
    )
    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    assert _source_values(state, "collect") == expected


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_two_literal_if_sibling_wrappers_share_one_group_with_selected_for(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _for_final_if_with_unrelated_sibling_graph([["a"], ["b"]])
    graph.delete_edge(next(edge for edge in graph._get_input_edges("out", "item") if edge.source.node_id == "if"))
    graph.delete_edge(next(edge for edge in graph._get_input_edges("out", "item") if edge.source.node_id == "sibling"))
    graph.add_node(IfInvocation(id="selected_if_outer", condition=True))
    graph.add_edge(create_edge("if", "value", "selected_if_outer", "true_input"))
    graph.add_edge(create_edge("selected_if_outer", "value", "out", "item"))
    graph.add_node(IfInvocation(id="sibling_if", condition=True))
    graph.add_node(IfInvocation(id="sibling_if_outer", condition=True))
    graph.add_edge(create_edge("sibling", "item", "sibling_if", "true_input"))
    graph.add_edge(create_edge("sibling_if", "value", "sibling_if_outer", "true_input"))
    graph.add_edge(create_edge("sibling_if_outer", "value", "out", "item"))
    trace, state = _run_graph(
        GraphExecutionState(graph=graph), force_compatibility_scheduler=force_compatibility_scheduler
    )

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    outputs = _source_values(state, "out")
    assert set(outputs) == {(), (0,), (1,)}
    assert outputs[(0,)] == [["Fa"]]
    assert outputs[(1,)] == [["Fb"]]
    root_values = outputs[()]
    assert len(root_values) == 3
    assert root_values == ["s0", "s1", "s2"]


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("with_literal_if", [False, True], ids=["plain", "literal-if"])
def test_parallel_root_iterates_collect_each_pair_with_both_values_from_third_iterate(
    force_compatibility_scheduler: bool, with_literal_if: bool
) -> None:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="a_source", first=[0, 1]),
        IterateInvocation(id="a"),
        CollectionConcatInvocation(id="b_source", first=[10, 20, 30]),
        IterateInvocation(id="b"),
        CollectionConcatInvocation(id="c_source", first=[100, 200]),
        IterateInvocation(id="c"),
        AddInvocation(id="pair"),
        AddInvocation(id="consumer"),
        CollectInvocation(id="collect"),
        AnyTypeTestInvocation(id="downstream"),
    ]
    edges: list[Any] = [
        ("a_source", "collection", "a", "collection"),
        ("b_source", "collection", "b", "collection"),
        ("c_source", "collection", "c", "collection"),
        ("a", "item", "pair", "a"),
        ("b", "item", "pair", "b"),
        ("pair", "value", "consumer", "a"),
        ("c", "item", "consumer", "b"),
    ]
    if with_literal_if:
        nodes.append(IfInvocation(id="literal_if", condition=True))
        edges.extend([("consumer", "value", "literal_if", "true_input"), ("literal_if", "value", "collect", "item")])
    else:
        edges.append(("consumer", "value", "collect", "item"))
    edges.append(("collect", "collection", "downstream", "value"))
    graph = _graph_from(
        nodes,
        edges,
    )
    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)

    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    if not force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    collect_runs = [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection)
        for exec_id in state._prepared_registry().get_prepared_ids("collect")
    ]
    assert sorted(collect_runs) == [
        ((a_index, b_index), [a + b + 100, a + b + 200])
        for a_index, a in enumerate((0, 1))
        for b_index, b in enumerate((10, 20, 30))
    ]
    assert len(state._prepared_registry().get_prepared_ids("pair")) == 6
    assert len(state._prepared_registry().get_prepared_ids("consumer")) == 12
    assert len(state._prepared_registry().get_prepared_ids("downstream")) == 6
    assert all(path != (2,) for path, _ in collect_runs)


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize(
    ("source", "expected_col1", "expected_col2"),
    [
        ([[["a"], []]], [((0,), [["t:a"], []])], [((), [[["t:a"], []]])]),
        (
            [[["a", "c"]], []],
            [((0,), [["t:a", "t:c"]]), ((1,), [[]])],
            [((), [[["t:a", "t:c"]], [[]]])],
        ),
        (
            [[["a"]], [], [["b"]]],
            [((0,), [["t:a"]]), ((1,), [[]]), ((2,), [["t:b"]])],
            [((), [[["t:a"]], [[]], [["t:b"]]])],
        ),
    ],
)
def test_three_nested_iterates_collect_chains_preserve_every_ordered_execution(
    force_compatibility_scheduler: bool,
    source: list[Any],
    expected_col1: list[tuple[tuple[int, ...], Any]],
    expected_col2: list[tuple[tuple[int, ...], Any]],
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(id="source", first=source),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="c0"),
            IterateInvocation(id="it1"),
            CollectionConcatInvocation(id="c1"),
            IterateInvocation(id="it2"),
            MarkedAnyTypeTestInvocation(id="mark", marker="t:"),
            CollectInvocation(id="col0"),
            CollectInvocation(id="col1"),
            CollectInvocation(id="col2"),
        ],
        [
            ("source", "collection", "it0", "collection"),
            ("it0", "item", "c0", "first"),
            ("c0", "collection", "it1", "collection"),
            ("it1", "item", "c1", "first"),
            ("c1", "collection", "it2", "collection"),
            ("it2", "item", "mark", "value"),
            ("mark", "value", "col0", "item"),
            ("col0", "collection", "col1", "item"),
            ("col1", "collection", "col2", "item"),
        ],
    )
    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    if not force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)

    def records(node: str) -> list[tuple[tuple[int, ...], Any]]:
        return [
            (state._get_iteration_path(exec_id), getattr(state.results[exec_id], "collection", None))
            for exec_id in state._prepared_registry().get_prepared_ids(node)
        ]

    assert len(records("col1")) == len(expected_col1)
    assert sorted(records("col1"), key=lambda record: (record[0], repr(record[1]))) == sorted(
        expected_col1, key=lambda record: (record[0], repr(record[1]))
    )
    assert len(records("col2")) == 1
    assert records("col2") == expected_col2


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
@pytest.mark.parametrize("if_variant", ["plain", "literal", "wired"], ids=["plain", "literal-if", "wired-if"])
@pytest.mark.parametrize("with_root_item", [False, True], ids=["no-root-S", "root-S"])
def test_root_item_and_nested_collect_iterate_out2_keep_exact_groups(
    force_compatibility_scheduler: bool, if_variant: str, with_root_item: bool
) -> None:
    nodes: list[Any] = [
        CollectionConcatInvocation(id="source", first=[[], [["b", ""]]]),
        IterateInvocation(id="it0"),
        CollectionConcatInvocation(id="concat"),
        IterateInvocation(id="it1"),
        MarkedAnyTypeTestInvocation(id="m1", marker="T:"),
        CollectInvocation(id="out"),
        IterateInvocation(id="rit"),
        MarkedAnyTypeTestInvocation(id="rm", marker="r:"),
        CollectInvocation(id="out2"),
    ]
    edges: list[Any] = [
        ("source", "collection", "it0", "collection"),
        ("it0", "item", "concat", "first"),
        ("concat", "collection", "it1", "collection"),
        ("it1", "item", "m1", "value"),
        ("m1", "value", "out", "item"),
        ("out", "collection", "rit", "collection"),
        ("rit", "item", "rm", "value"),
    ]
    if with_root_item:
        nodes.append(AnyTypeTestInvocation(id="root", value="S"))
        edges.append(("root", "value", "out", "item"))
    if if_variant != "plain":
        nodes.append(IfInvocation(id="if", condition=True))
        edges.append(("rm", "value", "if", "true_input"))
        if if_variant == "wired":
            nodes.append(BooleanInvocation(id="condition", value=True))
            edges.append(("condition", "value", "if", "condition"))
        edges.append(("if", "value", "out2", "item"))
    else:
        edges.append(("rm", "value", "out2", "item"))
    graph = _graph_from(
        nodes,
        edges,
    )
    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    if not force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    expected_out = {(0,): ["S"], (1,): ["S", "T:['b', '']"]} if with_root_item else {(0,): [], (1,): ["T:['b', '']"]}
    expected_out2 = (
        {(0,): ["r:S"], (1,): ["r:S", "r:T:['b', '']"]} if with_root_item else {(0,): [], (1,): ["r:T:['b', '']"]}
    )
    out_records = [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection)
        for exec_id in state._prepared_registry().get_prepared_ids("out")
    ]
    out2_records = [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection)
        for exec_id in state._prepared_registry().get_prepared_ids("out2")
    ]
    assert len(out_records) == len(expected_out)
    assert dict(out_records) == expected_out
    assert len(out2_records) == len(expected_out2)
    assert dict(out2_records) == expected_out2
    if with_root_item:
        assert sorted(out_records, key=lambda record: (record[0], repr(record[1]))) == sorted(
            expected_out.items(), key=lambda record: (record[0], repr(record[1]))
        )
        assert sorted(out2_records, key=lambda record: (record[0], repr(record[1]))) == sorted(
            expected_out2.items(), key=lambda record: (record[0], repr(record[1]))
        )
        assert [path for path, _ in out2_records].count((1,)) == 1


@pytest.mark.parametrize("force_compatibility_scheduler", [False, True], ids=["generic", "compatibility"])
def test_literal_false_if_after_collect_chain_keeps_selected_values_and_no_phantom_collect(
    force_compatibility_scheduler: bool,
) -> None:
    graph = _graph_from(
        [
            CollectionConcatInvocation(
                id="source", first=[[[["b"], ["b", "c"]], [["a"], ["c", "b"], ["b", "a", ""]], []], []]
            ),
            IterateInvocation(id="it0"),
            CollectionConcatInvocation(id="concat0"),
            IterateInvocation(id="it1"),
            CollectionConcatInvocation(id="concat1"),
            IterateInvocation(id="it2"),
            MarkedAnyTypeTestInvocation(id="cm", marker="x"),
            CollectInvocation(id="col3"),
            CollectInvocation(id="col4"),
            MarkedAnyTypeTestInvocation(id="m1", marker="T:"),
            IfInvocation(id="if", condition=False),
            CollectionConcatInvocation(id="root", first=["S"]),
            CollectInvocation(id="out"),
        ],
        [
            ("source", "collection", "it0", "collection"),
            ("it0", "item", "concat0", "first"),
            ("concat0", "collection", "it1", "collection"),
            ("it1", "item", "concat1", "first"),
            ("concat1", "collection", "it2", "collection"),
            ("it2", "item", "cm", "value"),
            ("cm", "value", "col3", "item"),
            ("col3", "collection", "col4", "item"),
            ("it1", "item", "m1", "value"),
            ("m1", "value", "if", "true_input"),
            ("col4", "collection", "if", "false_input"),
            ("if", "value", "out", "item"),
            ("root", "collection", "out", "collection"),
        ],
    )
    state = GraphExecutionState(graph=graph)
    if not force_compatibility_scheduler:
        state._execution_scheduler = _GenericGraphSchedulerAdapter(state)
    trace, state = _run_graph(state, force_compatibility_scheduler=force_compatibility_scheduler)
    assert state.is_complete(), f"graph stalled after {trace}"
    assert not state.has_error(), state.errors
    if not force_compatibility_scheduler:
        assert isinstance(state._execution_scheduler, _GenericGraphSchedulerAdapter)
    out_runs = [
        (state._get_iteration_path(exec_id), state.results[exec_id].collection)
        for exec_id in state._prepared_registry().get_prepared_ids("out")
    ]
    aggregate = [
        ["x['b']", "x['b', 'c']"],
        ["x['a']", "x['c', 'b']", "x['b', 'a', '']"],
        [],
    ]
    assert sorted(out_runs, key=lambda record: (record[0], repr(record[1]))) == sorted(
        [
            ((0,), ["S", aggregate, aggregate, aggregate]),
            ((1,), ["S"]),
        ],
        key=lambda record: (record[0], repr(record[1])),
    )
    if_runs = [
        (state._get_iteration_path(exec_id), state.results[exec_id].value)
        for exec_id in state._prepared_registry().get_prepared_ids("if")
    ]
    assert sorted(if_runs, key=lambda record: (record[0], repr(record[1]))) == [
        ((0, 0), aggregate),
        ((0, 1), aggregate),
        ((0, 2), aggregate),
    ]
    assert all(path != () for path, _ in out_runs)
    empty_col4_paths = [
        state._get_iteration_path(exec_id)
        for exec_id in state._prepared_registry().get_prepared_ids("col4")
        if state.results[exec_id].collection == [[]]
    ]
    assert empty_col4_paths == [(1,)]
