"""Small semantic regressions distilled from the execution-engine fuzzer stalls."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.collections import CollectionConcatInvocation
from invokeai.app.invocations.logic import IfInvocation
from invokeai.app.invocations.primitives import BooleanInvocation
from invokeai.app.services.shared.execution_state_migration import dump_execution_state, load_execution_state
from invokeai.app.services.shared.graph import (
    CollectInvocation,
    Graph,
    GraphExecutionState,
    IterateInvocation,
    _ExecutionScheduler,
    _GenericGraphSchedulerAdapter,
)
from tests.app.services.shared.test_execution_engine_fuzz import build
from tests.test_nodes import (
    AnyTypeTestInvocation,
    FixedCollectionTestInvocation,
    MarkedAnyTypeTestInvocation,
    create_edge,
)


def _run_seed(
    seed: int,
    *,
    compatibility: bool,
    checkpoint: int | None,
    checkpoint_when: Callable[[GraphExecutionState], bool] | None = None,
    checkpoint_observer: Callable[[GraphExecutionState], None] | None = None,
    completion_observer: Callable[[GraphExecutionState], None] | None = None,
) -> dict[str, list[tuple[tuple[int, ...], Any]]]:
    _, graph_factory = build(seed)
    return _run_graph(
        graph_factory(),
        compatibility=compatibility,
        checkpoint=checkpoint,
        checkpoint_when=checkpoint_when,
        checkpoint_observer=checkpoint_observer,
        completion_observer=completion_observer,
    )


def _run_graph(
    graph: Graph,
    *,
    compatibility: bool,
    checkpoint: int | None,
    checkpoint_when: Callable[[GraphExecutionState], bool] | None = None,
    checkpoint_observer: Callable[[GraphExecutionState], None] | None = None,
    completion_observer: Callable[[GraphExecutionState], None] | None = None,
    source_ids: tuple[str, ...] = ("if", "out", "out2"),
) -> dict[str, list[tuple[tuple[int, ...], Any]]]:
    state = GraphExecutionState(graph=graph)
    if compatibility:
        state._execution_scheduler = _ExecutionScheduler(state)
    route_type = type(state._scheduler())

    checkpointed = False
    for step in range(500):
        if not checkpointed and (checkpoint == step or (checkpoint_when is not None and checkpoint_when(state))):
            checkpointed = True
            state = load_execution_state(json.loads(json.dumps(dump_execution_state(state))))
            state._execution_scheduler = (
                _ExecutionScheduler(state)
                if route_type is _ExecutionScheduler
                else _GenericGraphSchedulerAdapter(state)
            )
            if checkpoint_observer is not None:
                checkpoint_observer(state)
        node = state.next()
        if node is None:
            break
        state.complete(node.id, node.invoke(Mock()))

    assert checkpoint_when is None or checkpointed, "semantic checkpoint was never reached"
    assert state.is_complete(), f"route={route_type.__name__} stopped before source completion"
    if completion_observer is not None:
        completion_observer(state)
    outputs: dict[str, list[tuple[tuple[int, ...], Any]]] = {}
    for source_id in source_ids:
        executions = []
        for exec_id, prepared_source_id in state.prepared_source_mapping.items():
            if prepared_source_id != source_id or exec_id not in state.results:
                continue
            result = state.results[exec_id]
            value = getattr(result, "collection", getattr(result, "value", None))
            executions.append((state._get_iteration_path(exec_id), value))
        outputs[source_id] = sorted(executions)
    return outputs


_ROOT_IF_BRANCH_ITEMS: dict[int, list[tuple[tuple[int, ...], list[list[str]]]]] = {
    # These are the values collected by the selected nested branch for each root If frame.
    2394: [((0, 0), [["c"], [], ["b", "c"]]), ((0, 1), [["c", "b"]])],
    1728: [((0, 0), []), ((0, 1), [["", "a"]]), ((0, 2), [[]])],
    2775: [
        ((0, 0), [[""]]),
        ((0, 1), [["c"], ["", "a", "a"], ["c"]]),
        ((1,), []),
        ((2, 0), [["c"], ["b"]]),
        ((2, 1), [["a"]]),
    ],
}
_ROOT_IF_OTHER_COLLECT_VALUES: dict[int, Any] = {2394: "S", 1728: ["Fu"], 2775: "S"}


def _expected_root_if_outputs(seed: int) -> list[tuple[tuple[int, ...], str]]:
    _, graph_factory = build(seed)
    graph = graph_factory()
    condition_edge = graph._get_input_edges("if", "condition")[0]
    condition = graph.get_node(condition_edge.source.node_id).value
    selected_field = "true_input" if condition else "false_input"
    selected_branch_edge = graph._get_input_edges("if", selected_field)[0]
    marker = graph.get_node(selected_branch_edge.source.node_id).marker
    return [
        (path, f"{marker}{[f'x{item}' for item in branch_items]}") for path, branch_items in _ROOT_IF_BRANCH_ITEMS[seed]
    ]


def _assert_out_collect_uses_matching_if_frames(
    state: GraphExecutionState, expected_paths: list[tuple[int, ...]]
) -> None:
    if_exec_ids_by_path: dict[tuple[int, ...], list[str]] = {}
    for exec_id in state.source_prepared_mapping["if"]:
        if_exec_ids_by_path.setdefault(state._get_iteration_path(exec_id), []).append(exec_id)
    assert set(if_exec_ids_by_path) == set(expected_paths)
    assert all(len(exec_ids) == 1 for exec_ids in if_exec_ids_by_path.values())

    out_exec_ids = state.source_prepared_mapping["out"]
    assert sorted(state._get_iteration_path(exec_id) for exec_id in out_exec_ids) == sorted(expected_paths)
    for out_exec_id in out_exec_ids:
        out_path = state._get_iteration_path(out_exec_id)
        if_edges = [
            edge
            for edge in state.execution_graph._get_input_edges(out_exec_id)
            if edge.destination.field == "item" and state.prepared_source_mapping.get(edge.source.node_id) == "if"
        ]
        assert len(if_edges) == 1
        assert if_edges[0].source.node_id == if_exec_ids_by_path[out_path][0]


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "partial-expansion-checkpoint"])
@pytest.mark.parametrize("seed", [2394, 1728, 2775], ids=lambda seed: f"seed-{seed}")
def test_root_if_expansion_preserves_collect_groups(compatibility: bool, resume: bool, seed: int) -> None:
    expected_if = _expected_root_if_outputs(seed)
    expected_paths = [path for path, _ in expected_if]

    def has_partial_expansion(state: GraphExecutionState) -> bool:
        prepared_if_ids = state.source_prepared_mapping.get("if", ())
        prepared_paths = {state._get_iteration_path(exec_id) for exec_id in prepared_if_ids}
        completed_count = sum(exec_id in state.results for exec_id in prepared_if_ids)
        return prepared_paths == set(expected_paths) and 0 < completed_count < len(expected_paths)

    def check_partial_expansion(state: GraphExecutionState) -> None:
        assert has_partial_expansion(state)
        if state.source_prepared_mapping.get("out"):
            _assert_out_collect_uses_matching_if_frames(state, expected_paths)

    outputs = _run_seed(
        seed,
        compatibility=compatibility,
        checkpoint=None,
        checkpoint_when=has_partial_expansion if resume else None,
        checkpoint_observer=check_partial_expansion if resume else None,
        completion_observer=lambda state: _assert_out_collect_uses_matching_if_frames(state, expected_paths),
    )

    assert outputs["if"] == expected_if
    expected_out_value = _ROOT_IF_OTHER_COLLECT_VALUES[seed]
    assert outputs["out"] == [(path, [expected_out_value, value]) for path, value in expected_if]


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, 5], ids=["fresh", "resume-after-iteration-preparation"])
def test_root_condition_selects_each_collected_frame(compatibility: bool, checkpoint: int | None) -> None:
    outputs = _run_seed(3, compatibility=compatibility, checkpoint=checkpoint)

    assert outputs["if"] == [
        ((0,), "T:[\"x['']\", \"x['c', 'a']\"]"),
        ((1,), "T:['x[]', \"x['', 'b']\"]"),
    ]


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", [3, 5], ids=["before-empty-parent-input", "after-empty-parent-input"])
def test_per_item_if_broadcasts_eager_collected_branches(compatibility: bool, checkpoint: int | None) -> None:
    def check_empty_parent_anchor(state: GraphExecutionState) -> None:
        results = [
            (state._get_iteration_path(exec_id), state.results[exec_id].collection)
            for exec_id in state.source_prepared_mapping["cc0"]
            if exec_id in state.results
        ]
        assert sorted(results) == [((0,), [["b", "a"]]), ((1,), [])]

    outputs = _run_seed(
        233,
        compatibility=compatibility,
        checkpoint=checkpoint,
        checkpoint_observer=check_empty_parent_anchor if checkpoint == 5 else None,
    )

    true_items = ["x[['b', 'a']]", "x[]"]
    true_value = f"T:{true_items}"
    false_value = [["x['b', 'a']"], []]
    assert outputs["if"] == [((0,), true_value), ((1,), false_value)]
    expected_items = ["S:[\"x['b', 'a']\"]", true_value, "S:[]", false_value]
    assert len(outputs["out"]) == 1 and outputs["out"][0][0] == ()
    assert sorted(outputs["out"][0][1], key=repr) == sorted(expected_items, key=repr)
    assert outputs["out2"] == [((), [outputs["out"][0][1]])]


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", ["fresh", "resumed", "after-parent-collections"])
def test_nested_per_item_if_broadcasts_eager_collect_results_and_resumes(compatibility: bool, checkpoint: str) -> None:
    def parent_inputs_completed(state: GraphExecutionState) -> bool:
        return all(
            source_id in state.executed
            and state.source_prepared_mapping.get(source_id)
            and all(exec_id in state.results for exec_id in state.source_prepared_mapping[source_id])
            for source_id in ("cc1", "sx")
        )

    def check_parent_inputs(state: GraphExecutionState) -> None:
        assert sorted(
            (state._get_iteration_path(exec_id), state.results[exec_id].collection)
            for exec_id in state.source_prepared_mapping["cc1"]
        ) == [((0, 0), []), ((0, 1), [["a"], ["c", "b"], []])]
        assert [
            (state._get_iteration_path(exec_id), state.results[exec_id].value)
            for exec_id in state.source_prepared_mapping["sx"]
        ] == [((0,), "np")]

    outputs = _run_seed(
        2057,
        compatibility=compatibility,
        checkpoint=5 if checkpoint == "resumed" else None,
        checkpoint_when=parent_inputs_completed if checkpoint == "after-parent-collections" else None,
        checkpoint_observer=check_parent_inputs if checkpoint == "after-parent-collections" else None,
    )

    branch_value = [[], ["x['a']", "x['c', 'b']", "x[]"]]
    assert outputs["if"] == [((0, 0), branch_value), ((0, 1), branch_value)]
    assert outputs["out"][0] == ((), ["np"])
    expected_nested_items = [branch_value, branch_value]
    assert outputs["out"][1][0] == (0,)
    assert sorted(outputs["out"][1][1], key=repr) == sorted(expected_nested_items, key=repr)
    assert outputs["out2"][0][0] == ()
    assert sorted(outputs["out2"][0][1], key=repr) == sorted([["np"], outputs["out"][1][1]], key=repr)


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, 5], ids=["fresh", "resumed"])
def test_empty_if_frames_retire_and_finish_downstream_collects(compatibility: bool, checkpoint: int | None) -> None:
    outputs = _run_seed(2575, compatibility=compatibility, checkpoint=checkpoint)

    assert outputs["out"] == [((), ["np"]), ((0,), []), ((1,), [])]


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (880, [((), ["S:[]"])]),
        (992, [((0,), [["Fu"]])]),
    ],
    ids=["empty-iterate-branch", "empty-iterate-nested-collect"],
)
@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, 5], ids=["fresh", "resumed"])
def test_empty_iterate_frames_retire_before_downstream_collect(
    seed: int,
    expected: list[tuple[tuple[int, ...], Any]],
    compatibility: bool,
    checkpoint: int | None,
) -> None:
    outputs = _run_seed(seed, compatibility=compatibility, checkpoint=checkpoint)

    assert outputs["out"] == expected


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
def test_nested_if_branch_completion_reaches_downstream_collect(compatibility: bool) -> None:
    outputs = _run_seed(573, compatibility=compatibility, checkpoint=4)

    # The selected true branch comes from an empty Iterate; the J input is unselected.
    assert outputs["if"] == []
    assert outputs["out"] == [((), [])]


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, 5], ids=["fresh", "resumed"])
def test_root_condition_expands_partial_frames_from_completed_branch(
    compatibility: bool, checkpoint: int | None
) -> None:
    outputs = _run_seed(1331, compatibility=compatibility, checkpoint=checkpoint)

    assert outputs["if"] == [
        ((0, 0), "T:bT:[\"x['c']\", \"x['', 'c']\"]"),
        ((1, 0), "T:bT:[\"x['a', 'a']\", \"x['b', 'a', 'c']\", \"x['b']\"]"),
    ]


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("checkpoint", [None, 15], ids=["fresh", "blocked-frame-resume"])
def test_nested_if_activation_uses_matching_axis_frame(compatibility: bool, checkpoint: int | None) -> None:
    outputs = _run_seed(1836, compatibility=compatibility, checkpoint=checkpoint)
    selected_value = "bT:[\"F['c']\"]"

    assert outputs == {
        "if": [((0, 0), selected_value)],
        "out": [((0,), ["S", selected_value]), ((1,), ["S"])],
        "out2": [((), [["S", selected_value], ["S"]])],
    }


def _nested_if_over_shared_iterate(outer_condition_axis: str) -> Graph:
    """Nest a root-condition If, fed by a Collect, in an If whose second parent frame has an empty inner Iterate.

    `early` reads the inner Iterate outside the If branches, so the Iterate runs before the nested If is prepared.
    """
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[[["b"]], []]),
        IterateInvocation(id="parents"),
        CollectionConcatInvocation(id="children"),
        IterateInvocation(id="items"),
        MarkedAnyTypeTestInvocation(id="early", marker="early:"),
        MarkedAnyTypeTestInvocation(id="item", marker="item:"),
        CollectInvocation(id="collect"),
        BooleanInvocation(id="root_condition", value=False),
        IfInvocation(id="nested"),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="true_value", value="T"),
        IfInvocation(id="outer"),
    ):
        graph.add_node(node)
    for edge in (
        ("source", "collection", "parents", "collection"),
        ("parents", "item", "children", "first"),
        ("children", "collection", "items", "collection"),
        ("items", "item", "early", "value"),
        ("items", "item", "item", "value"),
        ("item", "value", "collect", "item"),
        ("root_condition", "value", "nested", "condition"),
        ("collect", "collection", "nested", "false_input"),
        (outer_condition_axis, "item", "condition", "value"),
        ("condition", "condition", "outer", "condition"),
        ("true_value", "value", "outer", "true_input"),
        ("nested", "value", "outer", "false_input"),
    ):
        graph.add_edge(create_edge(*edge))
    return graph


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize(
    "checkpoint", [None, *range(1, 17)], ids=lambda step: "fresh" if step is None else f"at-{step}"
)
def test_nested_if_runs_in_parent_frame_with_empty_collect(compatibility: bool, checkpoint: int | None) -> None:
    outputs = _run_graph(
        _nested_if_over_shared_iterate("parents"),
        compatibility=compatibility,
        checkpoint=checkpoint,
        source_ids=("collect", "nested", "outer"),
    )

    collected = [((0,), ["item:['b']"]), ((1,), [])]
    assert outputs == {"collect": collected, "nested": collected, "outer": [((0,), "T"), ((1,), [])]}


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize(
    "checkpoint", [None, *range(1, 13)], ids=lambda step: "fresh" if step is None else f"at-{step}"
)
def test_nested_if_skips_empty_parent_frame_without_enclosing_if(compatibility: bool, checkpoint: int | None) -> None:
    """The outer If runs per item, so the empty parent frame has no outer If to admit the Collect there."""
    outputs = _run_graph(
        _nested_if_over_shared_iterate("items"),
        compatibility=compatibility,
        checkpoint=checkpoint,
        source_ids=("collect", "nested", "outer"),
    )

    collected = [((0,), ["item:['b']"])]
    assert outputs == {"collect": collected, "nested": collected, "outer": [((0, 0), "T")]}


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
def test_nested_if_runs_in_empty_frame_of_collect_with_root_collection(compatibility: bool) -> None:
    """A root list on the Collect is a shallower input; it must not hide the parent frame without items."""
    graph = _nested_if_over_shared_iterate("parents")
    graph.add_node(CollectionConcatInvocation(id="root_list", first=["S"]))
    graph.add_edge(create_edge("root_list", "collection", "collect", "collection"))

    outputs = _run_graph(graph, compatibility=compatibility, checkpoint=None, source_ids=("collect", "nested", "outer"))

    collected = [((0,), ["S", "item:['b']"]), ((1,), ["S"])]
    assert outputs == {"collect": collected, "nested": collected, "outer": [((0,), "T"), ((1,), ["S"])]}


def _nested_if_over_chained_collects(outer_condition_axis: str, early_axis: str) -> Graph:
    """Feed the nested If through two Collects over three Iterates; the second parent frame is empty at the middle one."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[[[["b"]]], []]),
        IterateInvocation(id="parents"),
        CollectionConcatInvocation(id="parent_children"),
        IterateInvocation(id="groups"),
        CollectionConcatInvocation(id="group_children"),
        IterateInvocation(id="items"),
        MarkedAnyTypeTestInvocation(id="early", marker="early:"),
        MarkedAnyTypeTestInvocation(id="item", marker="item:"),
        CollectInvocation(id="collect_items"),
        CollectInvocation(id="collect_groups"),
        BooleanInvocation(id="root_condition", value=False),
        IfInvocation(id="nested"),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="true_value", value="T"),
        IfInvocation(id="outer"),
    ):
        graph.add_node(node)
    for edge in (
        ("source", "collection", "parents", "collection"),
        ("parents", "item", "parent_children", "first"),
        ("parent_children", "collection", "groups", "collection"),
        ("groups", "item", "group_children", "first"),
        ("group_children", "collection", "items", "collection"),
        (early_axis, "item", "early", "value"),
        ("items", "item", "item", "value"),
        ("item", "value", "collect_items", "item"),
        ("collect_items", "collection", "collect_groups", "item"),
        ("root_condition", "value", "nested", "condition"),
        ("collect_groups", "collection", "nested", "false_input"),
        (outer_condition_axis, "item", "condition", "value"),
        ("condition", "condition", "outer", "condition"),
        ("true_value", "value", "outer", "true_input"),
        ("nested", "value", "outer", "false_input"),
    ):
        graph.add_edge(create_edge(*edge))
    return graph


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
@pytest.mark.parametrize("early_axis", ["groups", "items"])
@pytest.mark.parametrize(
    ("outer_condition_axis", "expected"),
    [
        (
            "parents",
            {
                "collect_items": [((0, 0), ["item:['b']"]), ((1,), [])],
                "nested": [((0,), [["item:['b']"]]), ((1,), [[]])],
                "outer": [((0,), "T"), ((1,), [[]])],
            },
        ),
        (
            "groups",
            {
                "collect_items": [((0, 0), ["item:['b']"])],
                "nested": [((0,), [["item:['b']"]])],
                "outer": [((0, 0), "T")],
            },
        ),
    ],
    ids=["outer-if-per-parent", "outer-if-per-group"],
)
def test_nested_if_frames_follow_chained_collects(
    outer_condition_axis: str,
    expected: dict[str, list[tuple[tuple[int, ...], Any]]],
    early_axis: str,
    compatibility: bool,
) -> None:
    outputs = _run_graph(
        _nested_if_over_chained_collects(outer_condition_axis, early_axis),
        compatibility=compatibility,
        checkpoint=None,
        source_ids=("collect_items", "nested", "outer"),
    )

    assert outputs == expected


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
def test_empty_parent_frame_does_not_replace_unresolved_collect_frames(compatibility: bool) -> None:
    """A per-item If over root values feeds the Collects, so their frames are unknown when the literal If is checked."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[[["a"]], []]),
        IterateInvocation(id="parents"),
        CollectionConcatInvocation(id="children"),
        IterateInvocation(id="items"),
        FixedCollectionTestInvocation(id="condition"),
        AnyTypeTestInvocation(id="root_value", value="R"),
        IfInvocation(id="per_item"),
        CollectInvocation(id="selected"),
        CollectInvocation(id="unselected"),
        IfInvocation(id="literal", condition=True),
    ):
        graph.add_node(node)
    for edge in (
        ("source", "collection", "parents", "collection"),
        ("parents", "item", "children", "first"),
        ("children", "collection", "items", "collection"),
        ("items", "item", "condition", "value"),
        ("condition", "condition", "per_item", "condition"),
        ("root_value", "value", "per_item", "true_input"),
        ("root_value", "value", "per_item", "false_input"),
        ("per_item", "value", "selected", "item"),
        ("per_item", "value", "unselected", "item"),
        ("selected", "collection", "literal", "true_input"),
        ("unselected", "collection", "literal", "false_input"),
    ):
        graph.add_edge(create_edge(*edge))

    outputs = _run_graph(graph, compatibility=compatibility, checkpoint=None, source_ids=("selected", "literal"))

    collected = [((0,), ["R"]), ((1,), [])]
    assert outputs == {"selected": collected, "literal": collected}


@pytest.mark.parametrize("compatibility", [False, True], ids=["auto", "compatibility"])
def test_root_collection_does_not_hide_unresolved_items_of_collect(compatibility: bool) -> None:
    """Only the root list has frames when the literal If is checked; the per-item If has no condition result yet."""
    graph = Graph()
    for node in (
        CollectionConcatInvocation(id="source", first=[[], [["a"]]]),
        IterateInvocation(id="parents"),
        CollectionConcatInvocation(id="children"),
        IterateInvocation(id="items"),
        IfInvocation(id="literal", condition=True),
        CollectInvocation(id="collect"),
        IfInvocation(id="per_item"),
        FixedCollectionTestInvocation(id="condition"),
        CollectionConcatInvocation(id="root_list", first=["S"]),
    ):
        graph.add_node(node)
    for edge in (
        ("source", "collection", "parents", "collection"),
        ("parents", "item", "children", "first"),
        ("children", "collection", "items", "collection"),
        ("items", "item", "condition", "value"),
        ("condition", "condition", "per_item", "condition"),
        ("items", "item", "per_item", "false_input"),
        ("per_item", "value", "collect", "item"),
        ("root_list", "collection", "collect", "collection"),
        ("collect", "collection", "literal", "true_input"),
    ):
        graph.add_edge(create_edge(*edge))

    outputs = _run_graph(graph, compatibility=compatibility, checkpoint=None, source_ids=("collect", "literal"))

    assert [path for path, _ in outputs["collect"]] == [(0,), (1,)]
    assert outputs["literal"] == outputs["collect"]
