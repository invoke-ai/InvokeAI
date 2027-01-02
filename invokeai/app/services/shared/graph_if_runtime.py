"""If activation and selected-branch context helpers operating on graph execution state."""

from typing import TYPE_CHECKING, Any, Callable, Optional

from invokeai.app.invocations.fields import OutputScope
from invokeai.app.invocations.logic import IfInvocation
from invokeai.app.invocations.primitives import BooleanInvocation
from invokeai.app.services.shared.execution_engine.primitives import ActivationGate
from invokeai.app.services.shared.execution_engine.scheduler import ActivationDependency
from invokeai.app.services.shared.graph_iterator_ancestry import _IteratorAncestry
from invokeai.app.services.shared.graph_models import Edge, ExecutionToken
from invokeai.app.services.shared.graph_validation import (
    COLLECTION_FIELD,
    ITEM_FIELD,
    CollectInvocation,
    ForInvocation,
    IterateInvocation,
    get_output_field_scope,
    nx,
)

if TYPE_CHECKING:
    from invokeai.app.services.shared.graph import GraphExecutionState


class UnsupportedIfIterationAxesError(ValueError):
    """Raised when an If condition and its branches cannot share a supported open-axis scope."""


def _get_static_if_selection(state: "GraphExecutionState", node_id: str) -> Optional[str]:
    """Return the selected branch when the condition is a graph literal."""
    node = state.graph.get_node(node_id)
    assert isinstance(node, IfInvocation)
    condition_edges = state.graph._get_input_edges(node_id, "condition")
    if not condition_edges:
        return "true_input" if node.condition else "false_input"
    condition_edge = condition_edges[0]
    condition_source = state.graph.get_node(condition_edge.source.node_id)
    if (
        isinstance(condition_source, BooleanInvocation)
        and condition_edge.source.field == "value"
        and not state.graph._get_input_edges(condition_source.id, "value")
    ):
        return "true_input" if condition_source.value else "false_input"
    return None


def _get_collects_before_iteration_boundary(state: "GraphExecutionState", edges: list[Edge]) -> set[str]:
    """Find Collects in an input's open ancestry, stopping where iteration or collection closes it."""
    collects: set[str] = set()
    visited: set[str] = set()
    pending = [edge.source.node_id for edge in edges]
    while pending:
        node_id = pending.pop()
        if node_id in visited:
            continue
        visited.add(node_id)
        node = state.graph.get_node(node_id)
        if isinstance(node, CollectInvocation):
            collects.add(node_id)
            continue
        if isinstance(node, (ForInvocation, IterateInvocation)):
            continue
        pending.extend(edge.source.node_id for edge in state.graph._get_input_edges(node_id))
    return collects


def _is_sibling_collect_iterate_axis(
    state: "GraphExecutionState", iterator_ancestry: _IteratorAncestry, axis_id: str
) -> bool:
    """Return whether an Iterate axis replays a Collect fed by sibling Iterates."""
    prepared_ids = state.source_prepared_mapping.get(axis_id, ())
    cached = iterator_ancestry.sibling_collect_iterate_axis_cache.get(axis_id)
    if cached is not None and cached[0] is prepared_ids and cached[1] == len(prepared_ids):
        return cached[2]

    def cache_result(result: bool) -> bool:
        iterator_ancestry.sibling_collect_iterate_axis_cache[axis_id] = (prepared_ids, len(prepared_ids), result)
        return result

    collection_edges = state.graph._get_input_edges(axis_id, COLLECTION_FIELD)
    if len(collection_edges) != 1 or not isinstance(
        state.graph.get_node(collection_edges[0].source.node_id), CollectInvocation
    ):
        return cache_result(False)
    collect_id = collection_edges[0].source.node_id
    item_edges = state.graph._get_input_edges(collect_id, ITEM_FIELD)
    iterator_ids = [
        (axes[-1] if axes else None)
        for axes in (
            _get_edge_frame_axes(state, iterator_ancestry, edge, iterator_ancestry.frame_axes_cache)
            for edge in item_edges
        )
    ]
    is_sibling_collect = (
        len(iterator_ids) > 1
        and not any(_get_if_final_axes_for_edge(state, iterator_ancestry, edge)[0] for edge in item_edges)
        and all(iterator_id is not None for iterator_id in iterator_ids)
        and len(set(iterator_ids)) == len(iterator_ids)
        and all(
            isinstance(state.graph.get_node(iterator_id), IterateInvocation)
            for iterator_id in iterator_ids
            if iterator_id
        )
    )
    if not is_sibling_collect:
        return cache_result(False)

    # A numeric path alone is insufficient when prepared frames at that path carry different axes.
    registry = state._prepared_registry()
    axes_by_path: dict[tuple[int, ...], tuple[str, ...]] = {}
    projected_axes_by_path: dict[tuple[int, ...], tuple[str, ...]] = {}
    for prepared_id in prepared_ids:
        path = registry.get_iteration_path(prepared_id)
        axes = registry.get_iteration_axes(prepared_id)
        if path is None or axes is None or len(path) != len(axes):
            return cache_result(False)
        previous_axes = axes_by_path.setdefault(path, axes)
        if previous_axes != axes:
            return cache_result(False)
        projected_path = tuple(coordinate for axis, coordinate in zip(axes, path, strict=True) if axis != axis_id)
        projected_axes = tuple(axis for axis in axes if axis != axis_id)
        previous_projected_axes = projected_axes_by_path.setdefault(projected_path, projected_axes)
        if previous_projected_axes != projected_axes:
            return cache_result(False)
    return cache_result(True)


def _project_prepared_iteration_paths(
    prepared_frames: list[tuple[tuple[int, ...], tuple[str, ...]]], reiterated_axes: set[str]
) -> Optional[dict[tuple[int, ...], tuple[int, ...]]]:
    """Project prepared paths only when the resulting numeric paths retain unique axis identities."""
    axes_by_path: dict[tuple[int, ...], tuple[str, ...]] = {}
    projected_axes_by_path: dict[tuple[int, ...], tuple[str, ...]] = {}
    projected_paths: dict[tuple[int, ...], tuple[int, ...]] = {}
    for path, axes in prepared_frames:
        if len(path) != len(axes):
            return None
        previous_axes = axes_by_path.setdefault(path, axes)
        if previous_axes != axes:
            return None
        projected_path = tuple(
            coordinate for axis_id, coordinate in zip(axes, path, strict=True) if axis_id not in reiterated_axes
        )
        projected_axes = tuple(axis_id for axis_id in axes if axis_id not in reiterated_axes)
        previous_projected_axes = projected_axes_by_path.setdefault(projected_path, projected_axes)
        if previous_projected_axes != projected_axes:
            return None
        projected_paths[path] = projected_path
    return projected_paths


def _get_sibling_collect_iterate_axes_to_project(
    state: "GraphExecutionState", iterator_ancestry: _IteratorAncestry, axis_ids: list[str] | tuple[str, ...]
) -> set[str]:
    """Return the sibling Collect re-Iterate axes whose combined projection preserves frame identity."""
    if not axis_ids:
        return set()
    cache_key = tuple(axis_ids)
    prepared_sets = tuple(state.source_prepared_mapping.get(axis_id, ()) for axis_id in cache_key)
    prepared_set_token = tuple((prepared_ids, len(prepared_ids)) for prepared_ids in prepared_sets)
    prepared_ids = state.source_prepared_mapping.get(cache_key[-1], ())
    cached = iterator_ancestry.sibling_collect_iterate_projection_cache.get(cache_key)
    if (
        cached is not None
        and len(cached[0]) == len(prepared_set_token)
        and all(
            cached_set is current_set and cached_count == current_count
            for (cached_set, cached_count), (current_set, current_count) in zip(
                cached[0], prepared_set_token, strict=True
            )
        )
    ):
        return set(cached[1])

    def cache_result(result: set[str]) -> set[str]:
        iterator_ancestry.sibling_collect_iterate_projection_cache[cache_key] = (
            prepared_set_token,
            frozenset(result),
        )
        return result

    reiterated_axes = {
        axis_id
        for axis_id in axis_ids
        if isinstance(state.graph.get_node(axis_id), IterateInvocation)
        and _is_sibling_collect_iterate_axis(state, iterator_ancestry, axis_id)
    }
    reiterated_axes.intersection_update(axis_ids[-1:])
    if not reiterated_axes:
        return cache_result(set())

    registry = state._prepared_registry()
    prepared_frames = [
        (registry.get_iteration_path(prepared_id), registry.get_iteration_axes(prepared_id))
        for prepared_id in prepared_ids
    ]
    if prepared_ids and (
        len(prepared_frames) != len(prepared_ids)
        or any(path is None or axes is None for path, axes in prepared_frames)
        or _project_prepared_iteration_paths(prepared_frames, reiterated_axes) is None
    ):
        return cache_result(set())
    return cache_result(reiterated_axes)


def validate_if_iteration_axes(state: "GraphExecutionState") -> None:
    """Reject unrelated condition and branch axes using graph topology alone."""
    iterator_ancestry = _IteratorAncestry(state)
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]] = {}
    for node_id, node in state.graph.nodes.items():
        if not isinstance(node, IfInvocation):
            continue
        condition_edges = state.graph._get_input_edges(node_id, "condition")
        if not condition_edges:
            _validate_frame_axes(state, iterator_ancestry, node_id, condition_edges, frame_axes_cache)
            continue
        condition_iterators = iterator_ancestry.get_iterator_ancestors_for_edge(condition_edges[0])
        branch_edges = {
            branch_field: state.graph._get_input_edges(node_id, branch_field)
            for branch_field in ("true_input", "false_input")
        }
        broadcast_axes = None
        if all(len(edges) == 1 for edges in branch_edges.values()):
            true_axes = iterator_ancestry.get_iterator_ancestors_for_edge(branch_edges["true_input"][0])
            false_axes = iterator_ancestry.get_iterator_ancestors_for_edge(branch_edges["false_input"][0])
            if true_axes == false_axes and condition_iterators < true_axes:
                broadcast_axes = true_axes
        for branch_field in ("true_input", "false_input"):
            for edge in state.graph._get_input_edges(node_id, branch_field):
                branch_iterators = iterator_ancestry.get_iterator_ancestors_for_edge(edge)
                branch_source = state.graph.get_node(edge.source.node_id)
                if (
                    condition_iterators
                    and condition_iterators < branch_iterators
                    and branch_iterators != broadcast_axes
                    and not isinstance(branch_source, CollectInvocation)
                ):
                    raise UnsupportedIfIterationAxesError(
                        f"If node '{node_id}' cannot select branch input '{branch_field}' from deeper open iterator "
                        f"axes without a Collect boundary: condition {sorted(condition_iterators)}, "
                        f"branch {sorted(branch_iterators)}"
                    )
                shared_iterators = condition_iterators.intersection(branch_iterators)
                nested_axes = condition_iterators.issubset(branch_iterators) or branch_iterators.issubset(
                    condition_iterators
                )
                if condition_iterators and branch_iterators and (not shared_iterators or not nested_axes):
                    raise UnsupportedIfIterationAxesError(
                        f"If node '{node_id}' cannot select branch input '{branch_field}' from "
                        f"unrelated open iterator axes: condition {sorted(condition_iterators)}, "
                        f"branch {sorted(branch_iterators)}"
                    )
        _validate_frame_axes(state, iterator_ancestry, node_id, condition_edges, frame_axes_cache)


def _validate_frame_axes(
    state: "GraphExecutionState",
    iterator_ancestry: _IteratorAncestry,
    node_id: str,
    condition_edges: list[Edge],
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]],
) -> None:
    """Reject frame sets an If cannot run in.

    The If's frames come from the iterators open at it, including one reached through a For's final output. Two of
    them that are unrelated (neither stays open inside the other) form a cross product, which only the input deciding
    the If's frames can carry: the condition, or the known selected branch of a literal condition. A literal condition
    whose selected branch carries one of the two axes also runs when the other comes only from the unselected branch
    and either:
    - the unselected one reaches the If only through a For's final output, so it adds no frames and the If runs in
      the selected branch's frames; or
    - the selected axis, or an iterator enclosing it, reopens the unselected one one-to-one (see
      `_get_reopened_source_axes`), so the selected frames pair with it by index. Selecting the upstream axis over its
      reopening is not supported.
    A root-frame condition cannot select between branches with different deeper axes.
    """
    if condition_edges:
        _validate_collect_branch_axes(state, iterator_ancestry, node_id, condition_edges[0], frame_axes_cache)
    frame_iterators = iterator_ancestry.get_frame_iterators(node_id)
    if condition_edges:
        deciding_edges = condition_edges
    else:
        node = state.graph.get_node(node_id)
        assert isinstance(node, IfInvocation)
        deciding_edges = state.graph._get_input_edges(node_id, "true_input" if node.condition else "false_input")
    deciding_axes = {axis_id for edge in deciding_edges for axis_id in iterator_ancestry.get_frame_axes_for_edge(edge)}
    for index, axis_id in enumerate(frame_iterators):
        for other_axis_id in frame_iterators[index + 1 :]:
            if axis_id in iterator_ancestry.get_frame_iterators(
                other_axis_id
            ) or other_axis_id in iterator_ancestry.get_frame_iterators(axis_id):
                continue
            if axis_id in deciding_axes and other_axis_id in deciding_axes:
                continue
            if not condition_edges and (axis_id in deciding_axes) != (other_axis_id in deciding_axes):
                selected_id, unselected_id = (
                    (axis_id, other_axis_id) if axis_id in deciding_axes else (other_axis_id, axis_id)
                )
                if unselected_id not in iterator_ancestry.get_ordered_iterator_ancestors(node_id):
                    continue
                if unselected_id in _get_reopened_source_axes(state, iterator_ancestry, selected_id, frame_axes_cache):
                    continue
            raise UnsupportedIfIterationAxesError(
                f"If node '{node_id}' cannot run in the frames of unrelated open iterator axes: "
                f"{sorted((axis_id, other_axis_id))}"
            )
    if len(frame_iterators) < 2 or not condition_edges or iterator_ancestry.get_frame_axes_for_edge(condition_edges[0]):
        return
    branch_axes = {
        branch_field: {
            axis_id
            for edge in state.graph._get_input_edges(node_id, branch_field)
            for axis_id in iterator_ancestry.get_frame_axes_for_edge(edge)
        }
        for branch_field in ("true_input", "false_input")
    }
    if branch_axes["true_input"] != branch_axes["false_input"]:
        raise UnsupportedIfIterationAxesError(
            f"If node '{node_id}' cannot select between branches with different deeper open iterator axes against a "
            f"root-frame condition: true {sorted(branch_axes['true_input'])}, "
            f"false {sorted(branch_axes['false_input'])}"
        )


def _get_reopened_source_axes(
    state: "GraphExecutionState",
    iterator_ancestry: _IteratorAncestry,
    axis_id: str,
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]],
) -> set[str]:
    """Return the axes whose frames an axis, or an iterator enclosing it, reopens one-to-one.

    An Iterate reopens a Collect's item axes when its collection comes straight from that Collect, the Collect
    gathers exactly one item per frame of them (a single item input and nothing appended through `collection`), and
    those axes form one nested chain. Each item then becomes one frame of the Iterate, in the item frames' order, so a
    selected axis can pair by index with those axes, and with the axes they in turn reopen. A node between the Collect
    and the Iterate, extra collected items, or an item crossing unrelated axes can break that pairing, and the If
    would then pair frames of unequal axes by index.
    """
    sources: set[str] = set()
    visited: set[str] = set()
    pending = [axis_id]
    while pending:
        current_id = pending.pop()
        for reopened_id in (current_id, *iterator_ancestry.get_frame_iterators(current_id)):
            if reopened_id in visited:
                continue
            visited.add(reopened_id)
            if not isinstance(state.graph.get_node(reopened_id), IterateInvocation):
                continue
            # Graph validation gives every Iterate exactly one collection input.
            [collection_edge] = state.graph._get_input_edges(reopened_id, COLLECTION_FIELD)
            collect_id = collection_edge.source.node_id
            collect = state.graph.get_node(collect_id)
            if not isinstance(collect, CollectInvocation) or collect.collection:
                continue
            collect_inputs = state.graph._get_input_edges(collect_id)
            if len(collect_inputs) != 1 or collect_inputs[0].destination.field != ITEM_FIELD:
                continue
            item_axes = _get_edge_frame_axes(state, iterator_ancestry, collect_inputs[0], frame_axes_cache)
            if item_axes is None or not _is_nested_chain(iterator_ancestry, item_axes):
                continue
            sources.update(item_axes)
            pending.extend(item_axes)
    return sources


def _validate_collect_branch_axes(
    state: "GraphExecutionState",
    iterator_ancestry: _IteratorAncestry,
    node_id: str,
    condition_edge: Edge,
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]],
) -> None:
    """Reject a branch Collect that keeps axes open below a per-item condition unless the other branch shares them."""
    condition_axes = set(iterator_ancestry.get_frame_axes_for_edge(condition_edge))
    if not condition_axes:
        return
    branch_axes = {
        branch_field: set(axes)
        for branch_field, axes in _get_if_branch_frame_axes(state, iterator_ancestry, node_id, frame_axes_cache).items()
    }
    branch_collect_axes: dict[str, tuple[tuple[str, ...], ...]] = {}
    for branch_field in ("true_input", "false_input"):
        branch_edges = state.graph._get_input_edges(node_id, branch_field)
        branch_nodes: set[str] = set()
        pending = [edge.source.node_id for edge in branch_edges]
        while pending:
            source_id = pending.pop()
            if source_id in branch_nodes:
                continue
            branch_nodes.add(source_id)
            source_node = state.graph.get_node(source_id)
            selected_field = (
                _get_static_if_selection(state, source_id) if isinstance(source_node, IfInvocation) else None
            )
            input_edges = state.graph._get_input_edges(source_id)
            if selected_field is not None:
                input_edges = [
                    edge
                    for edge in input_edges
                    if edge.destination.field not in ("true_input", "false_input")
                    or edge.destination.field == selected_field
                ]
            pending.extend(edge.source.node_id for edge in input_edges)
        retained_axes = set()
        branch_destinations = branch_nodes | {node_id}
        for collect_id in branch_nodes:
            if not isinstance(state.graph.get_node(collect_id), CollectInvocation):
                continue
            for edge in state.graph._get_output_edges(collect_id, COLLECTION_FIELD):
                if edge.destination.node_id not in branch_destinations or (
                    edge.destination.node_id == node_id and edge.destination.field != branch_field
                ):
                    continue
                axes = _get_edge_frame_axes(state, iterator_ancestry, edge, frame_axes_cache)
                if axes is not None and set(axes) > condition_axes:
                    retained_axes.add(tuple(axes))
        branch_collect_axes[branch_field] = tuple(sorted(retained_axes))
    for branch_field, other_field in (("true_input", "false_input"), ("false_input", "true_input")):
        axes = branch_axes[branch_field]
        if axes > condition_axes and (
            axes != branch_axes[other_field] or branch_collect_axes[branch_field] != branch_collect_axes[other_field]
        ):
            raise UnsupportedIfIterationAxesError(
                f"If node '{node_id}' cannot select branch input '{branch_field}' from deeper open iterator axes "
                f"kept by a Collect: condition {sorted(condition_axes)}, branch {sorted(axes)}"
            )


def _without_closed_axis(state: "GraphExecutionState", edge: Edge, axes: tuple[str, ...]) -> tuple[str, ...]:
    """Return the axes a Collect input keeps: an item closes its innermost axis unless it is a For's final output."""
    source = state.graph.get_node(edge.source.node_id)
    is_for_final = isinstance(source, ForInvocation) and (
        get_output_field_scope(source, edge.source.field) == OutputScope.Final
    )
    if edge.destination.field == ITEM_FIELD and not is_for_final:
        return axes[:-1]
    return axes


def _is_nested_chain(iterator_ancestry: _IteratorAncestry, axes: tuple[str, ...]) -> bool:
    """Return whether each axis encloses the next one."""
    return all(
        outer_id in iterator_ancestry.get_frame_iterators(inner_id)
        for outer_id, inner_id in zip(axes, axes[1:], strict=False)
    )


def _get_edge_frame_axes(
    state: "GraphExecutionState",
    iterator_ancestry: _IteratorAncestry,
    edge: Edge,
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]],
    *,
    use_runtime_if_selection: bool = False,
) -> Optional[tuple[str, ...]]:
    """Resolve open axes through Collects and ordinary nodes that pass their collection output through.

    Iterator ancestry stops at a Collect, so following its output requires closing its item axis and retaining the
    outer axes. A result that is not one nested chain has no frame order to pair with and yields None. Results are
    cached for one validation run; Collect chains are resolved with an explicit stack.
    """

    def can_use_static_axes(source_id: str) -> bool:
        if source_id not in iterator_ancestry.frame_axes_cache:
            return False
        source_node = state.graph.get_node(source_id)
        if not isinstance(source_node, IfInvocation):
            return True
        if not use_runtime_if_selection:
            return _get_static_if_selection(state, source_id) is None
        static_branches = _get_if_branch_frame_axes(
            state, iterator_ancestry, source_id, iterator_ancestry.frame_axes_cache
        )
        return static_branches["true_input"] == static_branches["false_input"]

    pending: list[tuple[Edge, bool]] = [(edge, False)]
    while pending:
        current_edge, exiting = pending.pop()
        source_id = current_edge.source.node_id
        source_node = state.graph.get_node(source_id)
        if isinstance(source_node, (ForInvocation, IterateInvocation)):
            continue
        if source_id in frame_axes_cache:
            continue
        if can_use_static_axes(source_id):
            frame_axes_cache[source_id] = iterator_ancestry.frame_axes_cache[source_id]
            continue
        input_edges = state.graph._get_input_edges(source_id)
        if not exiting:
            pending.append((current_edge, True))
            pending.extend(
                (input_edge, False)
                for input_edge in reversed(input_edges)
                if input_edge.source.node_id not in frame_axes_cache
                and not can_use_static_axes(input_edge.source.node_id)
            )
            continue

        def get_input_axes(input_edge: Edge) -> Optional[tuple[str, ...]]:
            input_node = state.graph.get_node(input_edge.source.node_id)
            return (
                iterator_ancestry.get_frame_axes_for_edge(input_edge)
                if isinstance(input_node, (ForInvocation, IterateInvocation))
                else frame_axes_cache[input_edge.source.node_id]
                if input_edge.source.node_id in frame_axes_cache
                else iterator_ancestry.frame_axes_cache[input_edge.source.node_id]
            )

        axes: Optional[set[str]] = set()
        if isinstance(source_node, IfInvocation) and use_runtime_if_selection:
            branch_axes = {
                branch: {
                    axis_id
                    for input_edge in state.graph._get_input_edges(source_id, branch)
                    for axis_id in (get_input_axes(input_edge) or ())
                }
                for branch in ("true_input", "false_input")
            }
            condition_edges = state.graph._get_input_edges(source_id, "condition")
            condition_axes = {
                axis_id for input_edge in condition_edges for axis_id in (get_input_axes(input_edge) or ())
            }
            if not condition_edges:
                selected = "true_input" if source_node.condition else "false_input"
                axes.update(
                    branch_axes[selected]
                    if any(branch_axes.values())
                    else iterator_ancestry.get_frame_axes_for_edge(current_edge)
                )
            elif condition_axes:
                axes.update(condition_axes | branch_axes["true_input"] | branch_axes["false_input"])
            else:
                selected_fields = {
                    state._resolved_if_exec_branches.get(prepared_id)
                    for prepared_id in state.source_prepared_mapping.get(source_id, ())
                }
                selected_fields.discard(None)
                axes.update(
                    set().union(*(branch_axes[field] for field in selected_fields))
                    if selected_fields
                    else branch_axes["true_input"].intersection(branch_axes["false_input"])
                )
        elif isinstance(source_node, IfInvocation):
            selected_field = _get_static_if_selection(state, source_id)
            if selected_field is None:
                for input_edge in input_edges:
                    input_axes = get_input_axes(input_edge)
                    if input_axes is None:
                        axes = None
                        break
                    axes.update(input_axes)
            else:
                other_field = "false_input" if selected_field == "true_input" else "true_input"
                branch_axes = {
                    branch: {
                        axis_id
                        for input_edge in state.graph._get_input_edges(source_id, branch)
                        for axis_id in (get_input_axes(input_edge) or ())
                    }
                    for branch in ("true_input", "false_input")
                }
                axes.update(branch_axes[selected_field])
                other_edges = state.graph._get_input_edges(source_id, other_field)
                if _get_collects_before_iteration_boundary(state, other_edges):
                    axes.update(branch_axes[other_field] & branch_axes[selected_field])
                else:
                    for input_edge in other_edges:
                        final_axes, direct_axes = _get_if_final_axes_for_edge(state, iterator_ancestry, input_edge)
                        axes.update(branch_axes[other_field] - (final_axes - direct_axes))
                for input_edge in state.graph._get_input_edges(source_id, "condition"):
                    input_axes = get_input_axes(input_edge)
                    if input_axes is None:
                        axes = None
                        break
                    axes.update(input_axes)
        else:
            for input_edge in input_edges:
                input_axes = get_input_axes(input_edge)
                if input_axes is None:
                    axes = None
                    break
                if isinstance(source_node, CollectInvocation):
                    axes.update(_without_closed_axis(state, input_edge, input_axes))
                else:
                    axes.update(input_axes)
        ordered = (
            None
            if axes is None
            else tuple(sorted(axes, key=lambda axis_id: (len(iterator_ancestry.get_frame_iterators(axis_id)), axis_id)))
        )
        if ordered is not None and not _is_nested_chain(iterator_ancestry, ordered):
            ordered = None
        frame_axes_cache[source_id] = ordered
    if isinstance(state.graph.get_node(edge.source.node_id), (ForInvocation, IterateInvocation)):
        return iterator_ancestry.get_frame_axes_for_edge(edge)
    return frame_axes_cache[edge.source.node_id]


def _get_if_branch_frame_axes(
    state: "GraphExecutionState",
    iterator_ancestry: _IteratorAncestry,
    node_id: str,
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]],
) -> dict[str, tuple[str, ...]]:
    """Return each If branch's ordered open axes, resolving Collect-backed sources once per call."""
    result: dict[str, tuple[str, ...]] = {}
    for branch in ("true_input", "false_input"):
        axes: list[str] = []
        seen: set[str] = set()
        for edge in state.graph._get_input_edges(node_id, branch):
            for axis_id in _get_edge_frame_axes(state, iterator_ancestry, edge, frame_axes_cache) or ():
                if axis_id not in seen:
                    seen.add(axis_id)
                    axes.append(axis_id)
        result[branch] = tuple(axes)
    return result


def _get_if_runtime_branch_frame_axes(
    state: "GraphExecutionState", iterator_ancestry: _IteratorAncestry, node_id: str
) -> dict[str, tuple[str, ...]]:
    """Resolve branch axes using the selections known to the current execution state."""
    result: dict[str, tuple[str, ...]] = {}
    frame_axes_cache: dict[str, Optional[tuple[str, ...]]] = {}
    for branch in ("true_input", "false_input"):
        axes: list[str] = []
        seen: set[str] = set()
        for edge in state.graph._get_input_edges(node_id, branch):
            for axis_id in (
                _get_edge_frame_axes(state, iterator_ancestry, edge, frame_axes_cache, use_runtime_if_selection=True)
                or ()
            ):
                if axis_id not in seen:
                    seen.add(axis_id)
                    axes.append(axis_id)
        result[branch] = tuple(axes)
    return result


def _get_if_final_axes_for_edge(
    state: "GraphExecutionState", iterator_ancestry: _IteratorAncestry, edge: Edge
) -> tuple[set[str], set[str]]:
    """Return cached For-final and direct iterator axes reachable upstream of an edge."""
    cache = iterator_ancestry.if_final_axes_by_edge
    pending: list[tuple[Edge, bool]] = [(edge, False)]
    while pending:
        current_edge, exiting = pending.pop()
        if current_edge in cache:
            continue
        source_id = current_edge.source.node_id
        source_node = state.graph.get_node(source_id)
        if isinstance(source_node, ForInvocation):
            cache[current_edge] = (
                (set(iterator_ancestry.get_frame_axes_for_edge(current_edge)), set())
                if get_output_field_scope(source_node, current_edge.source.field) == OutputScope.Final
                else (set(), set(iterator_ancestry.get_frame_axes_for_edge(current_edge)))
            )
            continue
        if isinstance(source_node, IterateInvocation):
            cache[current_edge] = (set(), set(iterator_ancestry.get_frame_axes_for_edge(current_edge)))
            continue
        input_edges = state.graph._get_input_edges(source_id)
        if not exiting:
            pending.append((current_edge, True))
            pending.extend((input_edge, False) for input_edge in reversed(input_edges) if input_edge not in cache)
            continue
        final_axes: set[str] = set()
        direct_axes: set[str] = set()
        for input_edge in input_edges:
            input_final, input_direct = cache[input_edge]
            final_axes.update(input_final)
            direct_axes.update(input_direct)
        cache[current_edge] = (final_axes, direct_axes)
    return cache[edge]


def _get_if_static_frame_analysis(
    state: "GraphExecutionState", iterator_ancestry: _IteratorAncestry, node_id: str
) -> tuple[dict[str, tuple[str, ...]], dict[str, set[str]]]:
    """Cache branch axes and exclusively For-final axes for one source topology."""
    cache = getattr(iterator_ancestry, "_if_static_frame_analysis", None)
    if cache is None:
        cache = {}
        iterator_ancestry._if_static_frame_analysis = cache
    if node_id in cache:
        return cache[node_id]

    branch_axes = _get_if_branch_frame_axes(state, iterator_ancestry, node_id, iterator_ancestry.frame_axes_cache)
    final_axes: dict[str, set[str]] = {}
    for branch_field in ("true_input", "false_input"):
        branch_final_axes: set[str] = set()
        direct_axes: set[str] = set()
        for edge in state.graph._get_input_edges(node_id, branch_field):
            edge_final, edge_direct = _get_if_final_axes_for_edge(state, iterator_ancestry, edge)
            branch_final_axes.update(edge_final)
            direct_axes.update(edge_direct)
        final_axes[branch_field] = branch_final_axes - direct_axes

    cache[node_id] = (branch_axes, final_axes)
    return branch_axes, final_axes


def _get_empty_collect_frame_paths(
    state: "GraphExecutionState", collect_id: str, inferring_if_ids: set[str]
) -> set[tuple[int, ...]]:
    """Return the parent frames where an unprepared Collect will run without items.

    Collect also runs in a parent frame whose Iterate had no items, and no item path reveals that frame. It is created
    there only if its activation dependencies on the Ifs around it are satisfied in that frame. Ifs whose frames are
    still being inferred are left out of that check.
    """
    materializer = state._materializer()
    empty_paths: set[tuple[int, ...]] = set()
    for edge in state.graph._get_input_edges(collect_id):
        # These axes stop at an upstream Collect, whose own inferred frames already include its empty ones.
        axes = tuple(materializer._get_collect_source_iterator_ids(edge.source.node_id))
        for axis_index, axis_id in enumerate(axes[1:], start=1):
            empty_paths.update(
                path
                for parent_axes, path in materializer._get_empty_iterate_parent_groups(axis_id)
                if parent_axes == axes[:axis_index]
            )
    return {
        path
        for path in empty_paths
        if all(
            state._is_activation_dependency_satisfied(dependency)
            for dependency in _get_source_activation_dependencies_for_preparation(state, collect_id, path)
            if dependency.owner_id not in inferring_if_ids
        )
    }


def _get_effective_iteration_paths_for_edge(
    state: "GraphExecutionState",
    edge: Edge,
    visited_source_ids: set[str],
    get_prepared_nodes_for_source: Callable[[str], set[str]],
    get_prepared_edge_iteration_path: Callable[[Edge, str], tuple[int, ...]],
    iterator_ancestry: _IteratorAncestry,
    effective_paths_by_edge: Optional[dict[Edge, set[tuple[int, ...]]]] = None,
) -> set[tuple[int, ...]]:
    cache = (
        effective_paths_by_edge
        if effective_paths_by_edge is not None
        else iterator_ancestry.effective_iteration_paths_by_edge
    )
    pending: list[tuple[Edge, bool]] = [(edge, False)]

    while pending:
        current_edge, exiting_source = pending.pop()
        current_source_id = current_edge.source.node_id
        cache_key = current_edge
        if cache_key in cache:
            continue

        if current_source_id in visited_source_ids:
            cache[cache_key] = set()
            continue
        prepared_nodes: set[str] = set()
        if current_source_id in state.source_prepared_mapping:
            prepared_nodes = get_prepared_nodes_for_source(current_source_id)
            if not prepared_nodes and current_source_id in state.executed:
                cache[cache_key] = set()
                continue
        if prepared_nodes:
            cache[cache_key] = {
                get_prepared_edge_iteration_path(current_edge, prepared_id) for prepared_id in prepared_nodes
            }
            continue

        source_node = state.graph.get_node(current_source_id)
        if (
            isinstance(source_node, ForInvocation)
            and get_output_field_scope(source_node, current_edge.source.field) == OutputScope.Final
        ):
            frame_axes = iterator_ancestry.get_frame_axes_for_edge(current_edge)
            if not frame_axes:
                cache[cache_key] = {()}
                continue
            axis_id = frame_axes[-1]
            axis_edges = state.graph._get_output_edges(axis_id, ITEM_FIELD)
            cache[cache_key] = (
                {
                    get_prepared_edge_iteration_path(axis_edges[0], prepared_id)
                    for prepared_id in (
                        get_prepared_nodes_for_source(axis_id) if axis_id in state.source_prepared_mapping else set()
                    )
                }
                if axis_edges
                else set()
            )
            continue
        input_edges = state.graph._get_input_edges(current_source_id)
        if not exiting_source:
            pending.append((current_edge, True))
            pending.extend((input_edge, False) for input_edge in reversed(input_edges))
            continue
        if isinstance(source_node, CollectInvocation) and current_edge.source.field == COLLECTION_FIELD:
            input_edges = state.graph._get_input_edges(current_source_id)
            collapsed_paths: set[tuple[int, ...]] = set()
            # A path shorter than its input's retained axes stands for every frame below it, until those are known.
            stand_in_paths: set[tuple[int, ...]] = set()
            has_input_without_paths = False
            frame_axes_cache = iterator_ancestry.frame_axes_cache
            retained_axes_by_edge = {
                input_edge: _without_closed_axis(
                    state,
                    input_edge,
                    _get_edge_frame_axes(state, iterator_ancestry, input_edge, frame_axes_cache) or (),
                )
                for input_edge in input_edges
            }
            # Collect.item collapses its final open axis even before its own execution frame exists.
            for input_edge in input_edges:
                input_paths = cache[input_edge]
                group_depth = len(retained_axes_by_edge[input_edge])
                collapsed_paths.update(path[:group_depth] for path in input_paths)
                stand_in_paths.update(path for path in input_paths if len(path) < group_depth)
                has_input_without_paths |= group_depth > 0 and not input_paths
            if not collapsed_paths and input_edges:
                for input_edge in input_edges:
                    group_axes = retained_axes_by_edge[input_edge]
                    if not group_axes:
                        collapsed_paths.add(())
                        continue
                    axis_id = group_axes[-1]
                    axis_edges = state.graph._get_output_edges(axis_id, ITEM_FIELD)
                    if axis_edges:
                        collapsed_paths.update(
                            get_prepared_edge_iteration_path(axis_edges[0], prepared_id)
                            for prepared_id in (
                                get_prepared_nodes_for_source(axis_id)
                                if axis_id in state.source_prepared_mapping
                                else set()
                            )
                        )
            if collapsed_paths:
                if has_input_without_paths:
                    # That input has no paths, or none are known yet, so every path found may stand for its frames.
                    stand_in_paths.update(collapsed_paths)
                # An empty frame below a stand-in would replace it and lose the other frames it stands for.
                collapsed_paths.update(
                    path
                    for path in _get_empty_collect_frame_paths(state, current_source_id, visited_source_ids)
                    if not any(path[:depth] in stand_in_paths for depth in range(len(path)))
                )
            cache[cache_key] = collapsed_paths or ({()} if not input_edges else set())
            continue
        if isinstance(source_node, IfInvocation):
            cache[cache_key] = set(
                _get_if_iteration_paths_with_ancestry(
                    state,
                    current_source_id,
                    visited_source_ids,
                    get_prepared_nodes_for_source,
                    get_prepared_edge_iteration_path,
                    iterator_ancestry,
                )
            )
            if not cache[cache_key] and current_edge.destination.field == ITEM_FIELD:
                branch_axes = _get_if_branch_frame_axes(
                    state, iterator_ancestry, current_source_id, iterator_ancestry.frame_axes_cache
                )
                if branch_axes["true_input"] == branch_axes["false_input"]:
                    group_axes = _without_closed_axis(state, current_edge, branch_axes["true_input"])
                    if not group_axes:
                        cache[cache_key] = {()}
                    else:
                        axis_edges = state.graph._get_output_edges(group_axes[-1], ITEM_FIELD)
                        if axis_edges:
                            cache[cache_key] = {
                                get_prepared_edge_iteration_path(axis_edges[0], prepared_id)
                                for prepared_id in (
                                    get_prepared_nodes_for_source(group_axes[-1])
                                    if group_axes[-1] in state.source_prepared_mapping
                                    else set()
                                )
                            }
            continue

        cache[cache_key] = set().union(*(cache[input_edge] for input_edge in input_edges)) if input_edges else {()}

    return cache[edge]


def _get_if_iteration_paths_with_ancestry(
    state: "GraphExecutionState",
    node_id: str,
    visited_source_ids: set[str],
    get_prepared_nodes_for_source: Callable[[str], set[str]],
    get_prepared_edge_iteration_path: Callable[[Edge, str], tuple[int, ...]],
    iterator_ancestry: _IteratorAncestry,
) -> list[tuple[int, ...]]:
    """Infer selected branch paths using the ancestry context's iterative edge traversal."""
    path_terminal = object()
    has_descendant = object()

    def make_path_index(paths: set[tuple[int, ...]]) -> dict[object, Any]:
        index: dict[object, Any] = {}
        for path in paths:
            node = index
            if path:
                node[has_descendant] = True
            for path_index, coordinate in enumerate(path):
                node = node.setdefault(coordinate, {})
                if path_index < len(path) - 1:
                    node[has_descendant] = True
            node[path_terminal] = True
        return index

    def has_path_prefix(path: tuple[int, ...], index: dict[object, Any]) -> bool:
        node = index
        if path_terminal in node:
            return True
        for coordinate in path:
            node = node.get(coordinate)
            if not isinstance(node, dict):
                return False
            if path_terminal in node:
                return True
        return False

    def has_longer_path(path: tuple[int, ...], index: dict[object, Any]) -> bool:
        node = index
        for coordinate in path:
            node = node.get(coordinate)
            if not isinstance(node, dict):
                return False
        return has_descendant in node

    effective_paths_by_edge = iterator_ancestry.effective_iteration_paths_by_edge
    node = state.graph.get_node(node_id)
    assert isinstance(node, IfInvocation)
    next_visited_source_ids = {*visited_source_ids, node_id}
    condition_edges = state.graph._get_input_edges(node_id, "condition")
    condition_axes: set[str] = set()
    for edge in condition_edges:
        try:
            condition_axes.update(iterator_ancestry.get_frame_axes_for_edge(edge))
        except nx.NetworkXError:
            # A filtered materialization view can omit unresolved condition sources.
            continue
    _, branch_for_final_axes = _get_if_static_frame_analysis(state, iterator_ancestry, node_id)
    branch_axes = {
        branch: set(axes)
        for branch, axes in _get_if_runtime_branch_frame_axes(state, iterator_ancestry, node_id).items()
    }
    shared_deeper_branch_axes = (
        bool(branch_axes["true_input"])
        and branch_axes["true_input"] == branch_axes["false_input"]
        and branch_axes["true_input"] > condition_axes
    )

    condition_selections: list[tuple[Optional[tuple[int, ...]], str]] = []
    if condition_edges:
        condition_edge = condition_edges[0]
        if condition_edge.source.node_id not in state.source_prepared_mapping:
            return []
        for prepared_id in get_prepared_nodes_for_source(condition_edge.source.node_id):
            if prepared_id not in state.results:
                return []
            condition_value = getattr(state.results[prepared_id], condition_edge.source.field)
            condition_path = get_prepared_edge_iteration_path(condition_edge, prepared_id)
            selected_field = "true_input" if condition_value else "false_input"
            condition_selections.append((condition_path, selected_field))
    else:
        selected_field = "true_input" if node.condition else "false_input"
        condition_selections.append((None, selected_field))

    paths: set[tuple[int, ...]] = set()
    unselected_final_axes: set[str] = set()
    has_selected_edges = False
    has_unresolved_selected_source = False
    for condition_path, selected_field in condition_selections:
        if condition_path in (None, ()):
            other_field = "false_input" if selected_field == "true_input" else "true_input"
            unselected_final_axes.update(branch_for_final_axes[other_field] - branch_axes[selected_field])
        selected_edges = state.graph._get_input_edges(node_id, selected_field)
        has_selected_edges = has_selected_edges or bool(selected_edges)
        has_unresolved_selected_source = has_unresolved_selected_source or any(
            edge.source.node_id not in state.source_prepared_mapping and edge.source.node_id not in state.executed
            for edge in selected_edges
        )
        if selected_edges:
            branch_paths = set().union(
                *(
                    _get_effective_iteration_paths_for_edge(
                        state,
                        edge,
                        next_visited_source_ids,
                        get_prepared_nodes_for_source,
                        get_prepared_edge_iteration_path,
                        iterator_ancestry,
                        effective_paths_by_edge,
                    )
                    for edge in selected_edges
                )
            )
        else:
            branch_paths = {condition_path or ()}

        if (
            not branch_paths
            and condition_path is not None
            and any(
                edge.source.node_id not in state.source_prepared_mapping and edge.source.node_id not in state.executed
                for edge in selected_edges
            )
        ):
            if shared_deeper_branch_axes:
                other_field = "false_input" if selected_field == "true_input" else "true_input"
                other_edges = state.graph._get_input_edges(node_id, other_field)
                branch_paths = (
                    set().union(
                        *(
                            _get_effective_iteration_paths_for_edge(
                                state,
                                edge,
                                next_visited_source_ids,
                                get_prepared_nodes_for_source,
                                get_prepared_edge_iteration_path,
                                iterator_ancestry,
                                effective_paths_by_edge,
                            )
                            for edge in other_edges
                        )
                    )
                    if other_edges
                    else set()
                )
            else:
                # The selected branch is not materialized yet; the If still runs in the condition's frame.
                branch_paths = {condition_path}

        if shared_deeper_branch_axes and condition_path is not None:
            branch_paths = {
                branch_path
                for branch_path in branch_paths
                if len(branch_path) > len(condition_path) and branch_path[: len(condition_path)] == condition_path
            }
            if not branch_paths:
                ordered_branch_axes = _get_if_branch_frame_axes(
                    state, iterator_ancestry, node_id, iterator_ancestry.frame_axes_cache
                )[selected_field]
                axis_edges = state.graph._get_output_edges(ordered_branch_axes[-1], ITEM_FIELD)
                if axis_edges and ordered_branch_axes[-1] in state.source_prepared_mapping:
                    branch_paths = {
                        get_prepared_edge_iteration_path(axis_edges[0], prepared_id)
                        for prepared_id in get_prepared_nodes_for_source(ordered_branch_axes[-1])
                    }

        for branch_path in branch_paths:
            if condition_path is None:
                paths.add(branch_path)
            elif condition_path[: len(branch_path)] == branch_path:
                paths.add(condition_path)
            elif branch_path[: len(condition_path)] == condition_path:
                paths.add(branch_path)

    # The If runs once per frame of the innermost iterator open at it; validation keeps those iterators nested. An
    # iterator that has not run leaves the frames unknown, and one with no items leaves the If no frames. An iterator
    # reaching the If only through a For's final output does not add frames here.
    frame_iterators = [
        axis_id
        for axis_id in iterator_ancestry.get_ordered_iterator_ancestors(node_id)
        if axis_id not in unselected_final_axes
    ]
    if condition_selections:
        selected_axes_by_field = {
            branch_field: {
                axis_id
                for edge in state.graph._get_input_edges(node_id, branch_field)
                for axis_id in (
                    _get_edge_frame_axes(
                        state,
                        iterator_ancestry,
                        edge,
                        iterator_ancestry.frame_axes_cache,
                        use_runtime_if_selection=True,
                    )
                    or ()
                )
            }
            for branch_field in ("true_input", "false_input")
        }
        for _, selected_field in condition_selections:
            selected_axes = condition_axes | selected_axes_by_field[selected_field]
            if not selected_axes:
                continue
            other_field = "false_input" if selected_field == "true_input" else "true_input"
            other_edges = state.graph._get_input_edges(node_id, other_field)
            if _get_collects_before_iteration_boundary(state, other_edges):
                frame_iterators = [
                    axis_id
                    for axis_id in frame_iterators
                    if axis_id not in selected_axes_by_field[other_field] or axis_id in selected_axes
                ]
    preserve_projected_prefixes = False
    if frame_iterators:
        innermost_id = frame_iterators[-1]
        if innermost_id not in state.executed and innermost_id not in state.source_prepared_mapping:
            return []
        prepared_ids = (
            get_prepared_nodes_for_source(innermost_id) if innermost_id in state.source_prepared_mapping else set()
        )
        iterator_edges = state.graph._get_output_edges(innermost_id, ITEM_FIELD)
        if not prepared_ids:
            return []
        frame_paths = (
            {get_prepared_edge_iteration_path(iterator_edges[0], prepared_id) for prepared_id in prepared_ids}
            if iterator_edges
            else {state._get_iteration_path(prepared_id) for prepared_id in prepared_ids}
        )
        branch_paths = paths
        reiterated_axes = _get_sibling_collect_iterate_axes_to_project(state, iterator_ancestry, frame_iterators)
        if reiterated_axes:
            registry = state._prepared_registry()
            prepared_frames: list[tuple[tuple[int, ...], tuple[str, ...]]] = []
            for prepared_id in prepared_ids:
                path = (
                    get_prepared_edge_iteration_path(iterator_edges[0], prepared_id)
                    if iterator_edges
                    else state._get_iteration_path(prepared_id)
                )
                axes = registry.get_iteration_axes(prepared_id)
                if axes is None:
                    prepared_frames = []
                    break
                prepared_frames.append((path, axes))
            projected_paths = _project_prepared_iteration_paths(prepared_frames, reiterated_axes)
            if projected_paths:
                frame_paths = set(projected_paths.values())
                paths = {projected_paths.get(path, path) for path in paths}
                preserve_projected_prefixes = True
        branch_path_index = make_path_index(branch_paths)
        frame_path_index = make_path_index(frame_paths)
        paths = {
            frame_path
            for frame_path in frame_paths
            if not (
                preserve_projected_prefixes
                and frame_path
                and frame_path not in branch_paths
                and has_longer_path(frame_path, branch_path_index)
            )
            and has_path_prefix(frame_path, branch_path_index)
        } | {branch_path for branch_path in branch_paths if has_path_prefix(branch_path, frame_path_index)}

    if not paths:
        if not has_selected_edges:
            return [()]
        if not condition_edges and has_unresolved_selected_source:
            if not iterator_ancestry.has_iterator_ancestor(node_id):
                return [()]
        return []
    if preserve_projected_prefixes:
        return sorted(paths)
    paths_index = make_path_index(paths)
    return sorted(path for path in paths if not has_longer_path(path, paths_index))


def _record_activation_dependencies(
    state: "GraphExecutionState", exec_node_id: str
) -> tuple[ActivationDependency, ...]:
    dependencies = state._if_activation_dependencies_by_exec.get(exec_node_id)
    if dependencies is not None:
        state._index_activation_dependencies(exec_node_id, dependencies)
        return dependencies
    source_node_id = state._prepared_registry().get_source_node_id(exec_node_id)
    if any(isinstance(node, IfInvocation) for node in state.graph.nodes.values()):
        dependencies = _get_source_activation_dependencies_for_preparation(
            state, source_node_id, state._get_iteration_path(exec_node_id)
        )
    else:
        dependencies = ()
    state._tx_set_mapping(state._if_activation_dependencies_by_exec, exec_node_id, dependencies)
    state._index_activation_dependencies(exec_node_id, dependencies)
    return dependencies


def _get_source_activation_dependencies_for_preparation(
    state: "GraphExecutionState", source_node_id: str, iteration_path: tuple[int, ...]
) -> tuple[ActivationDependency, ...]:
    dependencies = state._get_source_activation_dependencies(source_node_id, iteration_path)
    for extra_dependency in _get_static_selected_collect_iterate_dependencies(state, source_node_id, iteration_path):
        if extra_dependency not in dependencies:
            dependencies = (*dependencies, extra_dependency)
    if not dependencies:
        return dependencies

    runtime = state._runtime()
    source_axes = runtime._get_ordered_iterator_sources(source_node_id)
    # Materialization can prepend a condition axis to a branch iterator, so a dependent node's path may
    # follow input-port order rather than its graph-ancestry order. Use the path's construction order when
    # translating axis coordinates into the selected If frame. Collect nodes can collapse a trailing axis,
    # so only axes represented by this path participate.
    input_axes = state._materializer()._get_ordered_input_iterator_axes(state.graph._get_input_edges(source_node_id))
    if input_axes:
        source_axes = list(input_axes[: len(iteration_path)])
    resolved_dependencies = []
    for dependency in dependencies:
        owner_axes = runtime._get_ordered_iterator_sources(dependency.owner_id)
        shared_axis_indices = [
            (owner_axes.index(axis_id), source_axes.index(axis_id)) for axis_id in owner_axes if axis_id in source_axes
        ]
        if not shared_axis_indices and owner_axes and iteration_path:
            iterator_ancestry = runtime._iterator_ancestry
            edge_axes = list(
                dict.fromkeys(
                    axis_id
                    for edge in state.graph._get_input_edges(source_node_id)
                    for axis_id in iterator_ancestry.get_frame_axes_for_edge(edge)
                    if axis_id in owner_axes
                )
            )
            shared_axis_indices = [
                (owner_axes.index(axis_id), edge_axes.index(axis_id)) for axis_id in owner_axes if axis_id in edge_axes
            ]
        exact_frame_mapping = (
            len(iteration_path) == len(owner_axes) == len(source_axes)
            and len(shared_axis_indices) == len(owner_axes)
            and all(owner_index == source_index for owner_index, source_index in shared_axis_indices)
        )
        matching_frames = (
            [iteration_path]
            if exact_frame_mapping and state._prepared_if_exec_ids(dependency.owner_id, iteration_path)
            else []
        )
        if not matching_frames:
            candidate_frames = state._prepared_if_exec_frames(dependency.owner_id)
            matching_frames = [
                frame
                for frame in candidate_frames
                if all(
                    owner_index < len(frame)
                    and source_index < len(iteration_path)
                    and frame[owner_index] == iteration_path[source_index]
                    for owner_index, source_index in shared_axis_indices
                )
            ]
            if not matching_frames and iteration_path and candidate_frames == ((),):
                matching_frames = [()]
        if not matching_frames:
            resolved_dependencies.append(dependency)
            continue

        frame_dependencies = [
            ActivationDependency(owner_id=dependency.owner_id, branch=dependency.branch, frame=frame)
            for frame in matching_frames
        ]
        resolved_dependencies.append(
            next(
                (candidate for candidate in frame_dependencies if state._is_activation_dependency_satisfied(candidate)),
                frame_dependencies[0],
            )
        )
    return tuple(resolved_dependencies)


def _get_static_selected_collect_iterate_dependencies(
    state: "GraphExecutionState", source_node_id: str, iteration_path: tuple[int, ...]
) -> tuple[ActivationDependency, ...]:
    """Return selected-branch dependencies for sources owned by empty Collect-fed Iterate scopes."""
    runtime = state._runtime()
    owners_by_source = runtime._static_selected_collect_iterate_owners
    if owners_by_source is None:
        ancestry = runtime._iterator_ancestry
        owner_sources: dict[str, list[tuple[str, str]]] = {}
        for if_node_id, node in state.graph.nodes.items():
            if not isinstance(node, IfInvocation):
                continue
            selected_field = _get_static_if_selection(state, if_node_id)
            if selected_field is None:
                continue
            other_field = "false_input" if selected_field == "true_input" else "true_input"
            selected_axes = {
                axis_id
                for edge in state.graph._get_input_edges(if_node_id, selected_field)
                for axis_id in ancestry.get_frame_axes_for_edge(edge)
            }
            other_axes = {
                axis_id
                for edge in state.graph._get_input_edges(if_node_id, other_field)
                for axis_id in ancestry.get_frame_axes_for_edge(edge)
            }
            if not any(
                isinstance(state.graph.get_node(axis_id), IterateInvocation)
                and _get_collects_before_iteration_boundary(
                    state, state.graph._get_input_edges(axis_id, COLLECTION_FIELD)
                )
                for axis_id in other_axes - selected_axes
            ):
                continue
            for source_id in state._get_fresh_if_branch_sources(if_node_id, selected_field):
                owner_sources.setdefault(source_id, []).append((if_node_id, selected_field))
        owners_by_source = {source_id: tuple(owners) for source_id, owners in owner_sources.items()}
        runtime._static_selected_collect_iterate_owners = owners_by_source

    return tuple(
        ActivationDependency(owner_id=owner_id, branch=branch, frame=iteration_path)
        for owner_id, branch in owners_by_source.get(source_node_id, ())
    )


def _get_selected_if_frames_for_preparation(
    state: "GraphExecutionState", if_node_id: str, branch_field: Optional[str]
) -> tuple[tuple[int, ...], ...]:
    """Return only resolved If frames that selected a Collect-backed branch."""
    cache_key = (if_node_id, branch_field)
    cached = state._selected_if_frames_for_preparation.get(cache_key)
    if cached is None:
        selected_frames = tuple(
            state._get_iteration_path(exec_node_id)
            for exec_node_id in state.source_prepared_mapping.get(if_node_id, ())
            if branch_field is None or state._resolved_if_exec_branches.get(exec_node_id) == branch_field
        )
        cached = (selected_frames, frozenset(selected_frames))
        state._selected_if_frames_for_preparation[cache_key] = cached
    return cached[0]


def _has_selected_if_frame_for_preparation(
    state: "GraphExecutionState", if_node_id: str, branch_field: Optional[str], frame: tuple[int, ...]
) -> bool:
    """Test one selected frame without scanning every frame owned by the If."""
    _get_selected_if_frames_for_preparation(state, if_node_id, branch_field)
    return frame in state._selected_if_frames_for_preparation[(if_node_id, branch_field)][1]


def _is_source_activation_admitted(
    state: "GraphExecutionState", source_node_id: str, iteration_path: tuple[int, ...] = ()
) -> bool:
    dependencies = _get_source_activation_dependencies_for_preparation(state, source_node_id, iteration_path)
    return not dependencies or all(state._is_activation_dependency_satisfied(dependency) for dependency in dependencies)


def _is_activation_axis_complete(state: "GraphExecutionState", axis_source_id: str) -> bool:
    axis_source = state.graph.nodes.get(axis_source_id)
    if isinstance(axis_source, ForInvocation):
        return state._all_for_contexts_finalized(axis_source_id)
    if isinstance(axis_source, IterateInvocation):
        streams = [stream for stream in state._generic_runtime().streams.values() if stream.owner_id == axis_source_id]
        if streams:
            return all(stream.closed for stream in streams)
        prepared_ids = state.source_prepared_mapping.get(axis_source_id, ())
        return (
            axis_source_id in state.executed
            or bool(prepared_ids)
            and all(exec_node_id in state.executed for exec_node_id in prepared_ids)
        )
    return True


def _is_source_inactive(
    state: "GraphExecutionState", source_node_id: str, iteration_path: tuple[int, ...] = ()
) -> bool:
    dependencies = _get_source_activation_dependencies_for_preparation(state, source_node_id, iteration_path)
    if not dependencies:
        return False

    if any(
        axis_id in state.executed and not state.source_prepared_mapping.get(axis_id)
        for axis_id in state._runtime()._get_ordered_iterator_sources(source_node_id)
    ):
        return True
    if iteration_path:
        return any(state._is_activation_dependency_rejected(dependency) for dependency in dependencies)

    def has_completed_empty_if(dependency: ActivationDependency) -> bool:
        owner_id = dependency.owner_id
        if (
            state._legacy_snapshot_loaded
            or not isinstance(state.graph.nodes.get(owner_id), IfInvocation)
            or state._is_fresh_lazy_if_candidate(owner_id)
            or owner_id not in state.executed
            or owner_id not in state.source_prepared_mapping
            or state.source_prepared_mapping[owner_id]
        ):
            return False
        return not any(
            source_id == owner_id and isinstance(state.execution_graph.nodes.get(exec_node_id), IfInvocation)
            for exec_node_id, source_id in state.prepared_source_mapping.items()
        )

    frames = {frame for dependency in dependencies for frame in state._prepared_if_exec_frames(dependency.owner_id)}
    if not frames:
        if any(has_completed_empty_if(dependency) for dependency in dependencies):
            return True
        if any(
            isinstance((owner := state.graph.get_node(dependency.owner_id)), IfInvocation)
            and state._is_fresh_lazy_if_candidate(dependency.owner_id)
            and not state.graph._get_input_edges(dependency.owner_id, "condition")
            and dependency.branch != ("true_input" if owner.condition else "false_input")
            for dependency in dependencies
        ):
            return True
        return any(_has_empty_if_frame(state, dependency.owner_id) for dependency in dependencies)

    source_axes = set(state._runtime()._get_ordered_iterator_sources(source_node_id))
    for dependency in dependencies:
        for axis_source_id in state._runtime()._get_ordered_iterator_sources(dependency.owner_id):
            if axis_source_id not in source_axes and not _is_activation_axis_complete(state, axis_source_id):
                return False

    materializer = state._materializer()
    source_iterator_axes = materializer._get_collect_source_iterator_ids(source_node_id)

    def is_inactive_at_frame(frame: tuple[int, ...]) -> bool:
        prepared_dependencies = _get_source_activation_dependencies_for_preparation(state, source_node_id, frame)
        if not prepared_dependencies:
            return False
        if any(has_completed_empty_if(dependency) for dependency in prepared_dependencies):
            return True
        if any(state._is_activation_dependency_rejected(dependency) for dependency in prepared_dependencies):
            return True
        if not all(state._is_activation_dependency_satisfied(dependency) for dependency in prepared_dependencies):
            return False

        for dependency in prepared_dependencies:
            owner_axes = tuple(state._runtime()._get_ordered_iterator_sources(dependency.owner_id))
            if (
                len(source_iterator_axes) > len(owner_axes)
                and tuple(source_iterator_axes[: len(owner_axes)]) == owner_axes
                and materializer._has_empty_iterate_parent_group(
                    source_iterator_axes[len(owner_axes)], owner_axes, dependency.frame
                )
            ):
                return True
        return False

    return all(is_inactive_at_frame(frame) for frame in frames)


def _has_empty_if_frame(state: "GraphExecutionState", if_node_id: str) -> bool:
    """Recognize an If that has no executions because an Iterate open at it had no items at all."""

    if not isinstance(state.graph.nodes.get(if_node_id), IfInvocation):
        return False
    ancestry = state._runtime()._iterator_ancestry
    condition_edges = state.graph._get_input_edges(if_node_id, "condition")
    axes = {axis_id for edge in condition_edges for axis_id in ancestry.get_frame_axes_for_edge(edge)}
    static_selection = _get_static_if_selection(state, if_node_id)
    branch_axes = (
        _get_if_static_frame_analysis(state, ancestry, if_node_id)[0]
        if static_selection is not None
        else _get_if_runtime_branch_frame_axes(state, ancestry, if_node_id)
    )
    _, branch_final_axes = _get_if_static_frame_analysis(state, ancestry, if_node_id)

    selected_fields: set[str] = set()
    if static_selection is not None:
        selected_fields.add(static_selection)
    else:
        condition_edge = condition_edges[0]
        for exec_id in state.source_prepared_mapping.get(condition_edge.source.node_id, ()):
            if exec_id in state.results:
                value = getattr(state.results[exec_id], condition_edge.source.field)
                selected_fields.add("true_input" if value else "false_input")

    for branch_field, branch_axis_ids in branch_axes.items():
        branch_for_final_axes = branch_final_axes[branch_field]
        if branch_field in selected_fields:
            axes.update(branch_axis_ids)
        elif static_selection is not None:
            branch_edges = state.graph._get_input_edges(if_node_id, branch_field)
            if _get_collects_before_iteration_boundary(state, branch_edges):
                selected_axes = branch_axes[static_selection]
                axes.update((set(branch_axis_ids) & set(selected_axes)) - branch_for_final_axes)
            else:
                axes.update(set(branch_axis_ids) - branch_for_final_axes)
        else:
            # Preserve the If's old empty-iterator behavior, but an unselected For final must not add frames.
            axes.update(set(branch_axis_ids) - branch_for_final_axes)
    return any(
        isinstance(state.graph.get_node(iterator_id), IterateInvocation)
        and iterator_id in state.executed
        and not state.source_prepared_mapping.get(iterator_id)
        for iterator_id in axes
    )


def _has_empty_selected_for_final_frame(
    state: "GraphExecutionState", iterator_ancestry: _IteratorAncestry, if_node_id: str
) -> bool:
    """Check for an empty root-selected branch whose open axes all come from For final outputs."""
    condition_edges = state.graph._get_input_edges(if_node_id, "condition")
    if not condition_edges or any(iterator_ancestry.get_frame_axes_for_edge(edge) for edge in condition_edges):
        return False
    branch_axes, branch_final_axes = _get_if_static_frame_analysis(state, iterator_ancestry, if_node_id)
    condition_edge = condition_edges[0]
    for exec_id in state.source_prepared_mapping.get(condition_edge.source.node_id, ()):
        if exec_id not in state.results:
            continue
        value = getattr(state.results[exec_id], condition_edge.source.field)
        selected_field = "true_input" if value else "false_input"
        selected_axes = set(branch_axes[selected_field])
        final_axes = branch_final_axes[selected_field]
        if not selected_axes or not selected_axes <= final_axes:
            continue
        if not set(iterator_ancestry.get_ordered_iterator_ancestors(if_node_id)) <= final_axes:
            continue
        if any(
            isinstance(state.graph.get_node(axis_id), IterateInvocation)
            and axis_id in state.executed
            and not state.source_prepared_mapping.get(axis_id)
            for axis_id in final_axes
        ):
            return True
    return False


def _has_unresolved_if_frame_axes(
    state: "GraphExecutionState", if_node_id: str, iterator_ancestry: _IteratorAncestry
) -> bool:
    condition_axes = {
        axis_id
        for edge in state.graph._get_input_edges(if_node_id, "condition")
        for axis_id in iterator_ancestry.get_frame_axes_for_edge(edge)
    }
    branch_axes = _get_if_runtime_branch_frame_axes(state, iterator_ancestry, if_node_id)
    axes = branch_axes["true_input"]
    return (
        bool(axes)
        and axes == branch_axes["false_input"]
        and set(axes) > condition_axes
        and any(axis_id not in state.source_prepared_mapping and axis_id not in state.executed for axis_id in axes)
    )


def _activation_gate(state: "GraphExecutionState", exec_node_id: str) -> ActivationGate:
    runtime = state._generic_runtime()
    is_new_gate = exec_node_id not in runtime.gates
    gate = runtime.register_gate(
        gate_id=exec_node_id,
        owner_id=exec_node_id,
        frame=state._engine_frame(state._get_iteration_path(exec_node_id)),
        branches=("true_input", "false_input"),
    )
    if is_new_gate:
        state._tx_record(lambda runtime=runtime, gate_id=exec_node_id: runtime.remove_gate(gate_id))
    return gate


def _record_compatibility_activation_token(
    state: "GraphExecutionState", exec_node_id: str, selected_field: str
) -> None:
    execution_ref = state._expected_execution_ref(exec_node_id)
    activation_token_id = f"{execution_ref.reference_id}:activation:{selected_field}"
    state._tx_set_mapping(
        state.execution_tokens,
        activation_token_id,
        ExecutionToken(
            token_id=activation_token_id,
            reference_id=execution_ref.reference_id,
            owner_node_id=exec_node_id,
            port=selected_field,
            frame=execution_ref.frame,
            value=selected_field,
            token_kind="activation",
        ),
    )


def _is_activation_dependency_satisfied(state: "GraphExecutionState", dependency: ActivationDependency) -> bool:
    """Check one opaque plan requirement against durable gate and token state."""
    lazy_candidate = not state._legacy_snapshot_loaded and state._is_fresh_lazy_if_candidate(dependency.owner_id)
    if lazy_candidate:
        matching_gate_ids = state._prepared_if_exec_ids(dependency.owner_id, dependency.frame)
    else:
        matching_gate_ids = tuple(
            exec_node_id
            for exec_node_id in state._prepared_registry().get_prepared_ids_with_overlapping_path(
                dependency.owner_id, dependency.frame
            )
            if isinstance(state.execution_graph.nodes.get(exec_node_id), IfInvocation)
        )
    if not matching_gate_ids:
        return False

    for gate_id in matching_gate_ids:
        expected_ref = state._expected_execution_ref(gate_id)
        gate = state._activation_gate(gate_id)
        if (
            gate.frame.state_id != expected_ref.frame.state_id
            or gate.frame.frame_id != expected_ref.frame.frame_id
            or gate.frame.iteration_path != expected_ref.frame.iteration_path
            or gate.frame.workflow_call_depth != expected_ref.frame.workflow_call_depth
            or (lazy_candidate and gate.frame.iteration_path != dependency.frame)
        ):
            return False
        activation_branch = dependency.branch
        if not state._legacy_snapshot_loaded:
            if not gate.resolved or gate.selected_branch is None:
                return False
            activation_branch = gate.selected_branch
        if not gate.is_active(activation_branch, owner_id=gate_id, frame=gate.frame):
            return False
        token = state.execution_tokens.get(f"{expected_ref.reference_id}:activation:{activation_branch}")
        if token is None or not (
            token.token_id == f"{expected_ref.reference_id}:activation:{activation_branch}"
            and token.reference_id == expected_ref.reference_id
            and token.owner_node_id == gate_id
            and token.token_kind == "activation"
            and token.port == activation_branch
            and token.value == activation_branch
            and token.frame.state_id == expected_ref.frame.state_id
            and token.frame.frame_id == expected_ref.frame.frame_id
            and token.frame.iteration_path == expected_ref.frame.iteration_path
            and token.frame.workflow_call_depth == expected_ref.frame.workflow_call_depth
        ):
            return False
    return True


def _is_activation_dependency_rejected(state: "GraphExecutionState", dependency: ActivationDependency) -> bool:
    """Return whether a resolved gate explicitly selected another branch."""

    if not state._legacy_snapshot_loaded and not state._is_fresh_lazy_if_candidate(dependency.owner_id):
        return False

    matching_gate_ids = state._prepared_if_exec_ids(dependency.owner_id, dependency.frame)
    for gate_id in matching_gate_ids:
        gate = state._activation_gate(gate_id)
        expected_frame = state._expected_execution_ref(gate_id).frame
        if (
            gate.frame.state_id != expected_frame.state_id
            or gate.frame.frame_id != expected_frame.frame_id
            or gate.frame.iteration_path != expected_frame.iteration_path
            or gate.frame.workflow_call_depth != expected_frame.workflow_call_depth
        ):
            return False
        if gate.resolved and gate.selected_branch != dependency.branch:
            return True
    return False


def _resolve_activation_gate(state: "GraphExecutionState", exec_node_id: str, branch: str) -> bool:
    runtime = state._generic_runtime()
    gate = state._activation_gate(exec_node_id)
    if gate.resolved and gate.selected_branch == branch:
        return False
    previous = ActivationGate.model_validate(gate.model_dump(mode="python"))
    changed = runtime.resolve_gate(
        exec_node_id,
        exec_node_id,
        gate.frame,
        branch,
    )
    if changed:
        state._completed_source_ids_cache = None
        state._tx_record(lambda: runtime.replace_gate(previous))
        materializer = state.__pydantic_private__["_runtime_state"].execution_materializer
        if materializer is not None and state._legacy_snapshot_loaded:
            source_if_id = state._prepared_registry().get_source_node_id(exec_node_id)
            materializer._queue_rejected_activation_branch(source_if_id, branch)
            materializer._queue_selected_empty_iterate_branch_retirements(
                source_if_id, branch, gate.frame.iteration_path
            )
    return changed


def _is_deferred_by_unresolved_if(state: "GraphExecutionState", exec_node_id: str) -> bool:
    dependencies = state._get_activation_dependencies(exec_node_id)
    if not dependencies or any(state._is_activation_dependency_rejected(dependency) for dependency in dependencies):
        return False
    return not all(state._is_activation_dependency_satisfied(dependency) for dependency in dependencies)


def _has_rejected_activation_dependency(state: "GraphExecutionState", exec_node_id: str) -> bool:
    return any(
        state._is_activation_dependency_rejected(dependency)
        for dependency in state._get_activation_dependencies(exec_node_id)
    )


def _get_activation_dependencies(state: "GraphExecutionState", exec_node_id: str) -> tuple[ActivationDependency, ...]:
    return state._record_activation_dependencies(exec_node_id)
