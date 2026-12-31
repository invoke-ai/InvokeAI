import pytest

from invokeai.app.services.shared.graph import GraphExecutionState
from invokeai.app.services.shared.workflow_graph_builder import build_graph_from_workflow
from tests.app.services import workflow_call_test_utils as workflow_call_tests


def test_run_node_enters_waiting_state_without_executing_child_inline(monkeypatch) -> None:
    workflow_call_tests.test_run_node_enters_waiting_state_without_executing_child_inline(monkeypatch)


def test_run_node_persists_saved_workflow_lifecycle_effects_before_queue_dispatch(monkeypatch) -> None:
    workflow_call_tests.test_run_node_persists_saved_workflow_lifecycle_effects_before_queue_dispatch(monkeypatch)


def test_run_node_discards_stale_workflow_call_transition_without_failing_parent(monkeypatch) -> None:
    workflow_call_tests.test_run_node_discards_stale_workflow_call_transition_without_failing_parent(monkeypatch)


def test_run_node_preserves_saved_workflow_failure_metadata(monkeypatch) -> None:
    workflow_call_tests.test_run_node_preserves_saved_workflow_failure_metadata(monkeypatch)


def test_run_persists_waiting_session_without_completing_queue_item(monkeypatch) -> None:
    workflow_call_tests.test_run_persists_waiting_session_without_completing_queue_item(monkeypatch)


def test_workflow_call_coordinator_suspends_parent_and_enqueues_child_queue_item(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_coordinator_suspends_parent_and_enqueues_child_queue_item(monkeypatch)


def test_workflow_call_queue_lifecycle_leaves_non_call_workflows_on_normal_execution_path(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_queue_lifecycle_leaves_non_call_workflows_on_normal_execution_path(
        monkeypatch
    )


def test_default_session_processor_uses_runner_workflow_call_lifecycle(monkeypatch) -> None:
    workflow_call_tests.test_default_session_processor_uses_runner_workflow_call_lifecycle(monkeypatch)


def test_workflow_call_queue_lifecycle_resumes_parent_from_completed_child(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_queue_lifecycle_resumes_parent_from_completed_child(monkeypatch)


def test_nonfinal_child_completion_does_not_rewrite_the_persisted_parent_session(monkeypatch) -> None:
    workflow_call_tests.test_nonfinal_child_completion_does_not_rewrite_the_persisted_parent_session(monkeypatch)


def test_resume_waiting_workflow_call_applies_parent_output_to_execution_ledger(monkeypatch) -> None:
    workflow_call_tests.test_resume_waiting_workflow_call_applies_parent_output_to_execution_ledger(monkeypatch)


def test_run_preserves_canceled_child_workflow_chain_without_failing_parent(monkeypatch) -> None:
    workflow_call_tests.test_run_preserves_canceled_child_workflow_chain_without_failing_parent(monkeypatch)


def test_run_does_not_resume_canceled_parent_after_completed_child(monkeypatch) -> None:
    workflow_call_tests.test_run_does_not_resume_canceled_parent_after_completed_child(monkeypatch)


def test_run_does_not_overwrite_parent_canceled_during_completion_save(monkeypatch) -> None:
    workflow_call_tests.test_run_does_not_overwrite_parent_canceled_during_completion_save(monkeypatch)


def test_run_does_not_fail_canceled_parent_after_child_return_error(monkeypatch) -> None:
    workflow_call_tests.test_run_does_not_fail_canceled_parent_after_child_return_error(monkeypatch)


def test_run_queue_item_tolerates_queue_item_deleted_mid_run(monkeypatch) -> None:
    workflow_call_tests.test_run_queue_item_tolerates_queue_item_deleted_mid_run(monkeypatch)


def test_run_queue_item_tolerates_parent_deleted_while_child_runs(monkeypatch) -> None:
    workflow_call_tests.test_run_queue_item_tolerates_parent_deleted_while_child_runs(monkeypatch)


def test_run_queue_item_tolerates_parent_deleted_before_completed_parent_mutation(monkeypatch) -> None:
    workflow_call_tests.test_run_queue_item_tolerates_parent_deleted_before_completed_parent_mutation(monkeypatch)


def test_run_queue_item_tolerates_parent_deleted_before_failed_parent_mutation(monkeypatch) -> None:
    workflow_call_tests.test_run_queue_item_tolerates_parent_deleted_before_failed_parent_mutation(monkeypatch)


def test_run_queue_item_tolerates_parent_deleted_before_canceled_parent_mutation(monkeypatch) -> None:
    workflow_call_tests.test_run_queue_item_tolerates_parent_deleted_before_canceled_parent_mutation(monkeypatch)


def test_workflow_call_coordinator_builds_child_queue_item_with_relationship_metadata(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_coordinator_builds_child_queue_item_with_relationship_metadata(monkeypatch)


def test_workflow_call_coordinator_cleans_up_enqueued_children_when_boundary_setup_fails(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_coordinator_cleans_up_enqueued_children_when_boundary_setup_fails(
        monkeypatch
    )


def test_workflow_call_coordinator_rejects_child_expansion_that_exceeds_remaining_queue_capacity(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_coordinator_rejects_child_expansion_that_exceeds_remaining_queue_capacity(
        monkeypatch
    )


def test_run_completes_call_saved_workflow_and_runs_downstream_nodes(monkeypatch) -> None:
    workflow_call_tests.test_run_completes_call_saved_workflow_and_runs_downstream_nodes(monkeypatch)


def test_run_completes_parent_queue_item_when_return_get_is_terminal(monkeypatch) -> None:
    workflow_call_tests.test_run_completes_parent_queue_item_when_return_get_is_terminal(monkeypatch)


def test_run_node_records_child_execution_state_for_call_saved_workflow(monkeypatch) -> None:
    workflow_call_tests.test_run_node_records_child_execution_state_for_call_saved_workflow(monkeypatch)


def test_a_resumed_workflow_call_parent_tells_the_model_cache_the_same_session(monkeypatch) -> None:
    workflow_call_tests.test_a_resumed_workflow_call_parent_tells_the_model_cache_the_same_session(monkeypatch)


def test_run_executes_child_workflow_and_completes_parent_queue_item(monkeypatch) -> None:
    workflow_call_tests.test_run_executes_child_workflow_and_completes_parent_queue_item(monkeypatch)


def test_run_completes_call_saved_workflow_with_child_return_collection(monkeypatch) -> None:
    workflow_call_tests.test_run_completes_call_saved_workflow_with_child_return_collection(monkeypatch)


def test_run_extracts_named_call_saved_workflow_return(monkeypatch) -> None:
    workflow_call_tests.test_run_extracts_named_call_saved_workflow_return(monkeypatch)


def test_workflow_call_batch_aggregation_rejects_inconsistent_return_keys() -> None:
    workflow_call_tests.test_workflow_call_batch_aggregation_rejects_inconsistent_return_keys()


def test_workflow_call_return_aggregation_failure_cancels_remaining_siblings(monkeypatch) -> None:
    workflow_call_tests.test_workflow_call_return_aggregation_failure_cancels_remaining_siblings(monkeypatch)


def test_run_fails_call_saved_workflow_when_child_has_no_workflow_return(monkeypatch) -> None:
    workflow_call_tests.test_run_fails_call_saved_workflow_when_child_has_no_workflow_return(monkeypatch)


def test_run_respects_child_dependency_readiness(monkeypatch) -> None:
    workflow_call_tests.test_run_respects_child_dependency_readiness(monkeypatch)


def test_run_respects_child_if_branching(monkeypatch) -> None:
    workflow_call_tests.test_run_respects_child_if_branching(monkeypatch)


def test_run_supports_nested_call_saved_workflow_execution(monkeypatch) -> None:
    workflow_call_tests.test_run_supports_nested_call_saved_workflow_execution(monkeypatch)


@pytest.mark.parametrize(
    "case", ["saved", "nested-type-change", "connected", "different-selection", "overridden-value", "malformed-name"]
)
def test_root_call_ignores_only_obsolete_saved_literals(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    queue = workflow_call_tests._DummySessionQueue()
    runner, events, records = workflow_call_tests._build_workflow_runner(monkeypatch, session_queue=queue)
    document = records.get("workflow-nested").workflow
    obsolete = "saved_workflow_input::old-node::value"
    fields = document.nodes[0]["data"]["inputs"]
    if case in {"saved", "nested-type-change"}:
        fields[obsolete]["value"] = {"items": [1], "label": "old"}
    elif case == "connected":
        document.edges[0]["targetHandle"] = obsolete
        fields[obsolete]["value"] = 4
    elif case == "malformed-name":
        fields["saved_workflow_input::bad"] = fields.pop(obsolete)
    graph = build_graph_from_workflow(document.model_dump(), workflow_mode="root")
    if case in {"saved", "nested-type-change"}:
        graph.nodes["nested-call"].workflow_inputs[obsolete] = {
            "label": "old",
            "items": [True if case == "nested-type-change" else 1],
        }
    elif case == "different-selection":
        fields["workflow_id"]["value"] = "other"
    elif case == "overridden-value":
        graph.nodes["nested-call"].workflow_inputs[obsolete] = 100

    item = queue._ensure_queue_item(1, GraphExecutionState(graph=graph))
    item.workflow = document
    workflow_call_tests._drain_workflow_call_queue(runner.workflow_call_queue_lifecycle, queue, item)

    if case == "saved":
        assert events.errors == []
        assert queue.completed_item_ids == [100, 1]
        assert queue.items[100].session.graph.nodes["leaf-add"].a == 13
    else:
        assert queue.enqueued_child_item_ids == []
        assert queue.failed_item_ids == [1]
        if case == "malformed-name":
            assert "saved_workflow_input::bad" in events.errors[0][3]
        else:
            assert f"'{obsolete}' is not exposed" in events.errors[0][3]


def test_run_cascades_nested_child_workflow_failures_to_all_parents(monkeypatch) -> None:
    workflow_call_tests.test_run_cascades_nested_child_workflow_failures_to_all_parents(monkeypatch)


def test_run_forwards_literal_dynamic_workflow_inputs_to_child_workflow(monkeypatch) -> None:
    workflow_call_tests.test_run_forwards_literal_dynamic_workflow_inputs_to_child_workflow(monkeypatch)


def test_run_forwards_connected_dynamic_workflow_inputs_to_child_workflow(monkeypatch) -> None:
    workflow_call_tests.test_run_forwards_connected_dynamic_workflow_inputs_to_child_workflow(monkeypatch)


def test_run_rejects_non_exposed_dynamic_workflow_inputs(monkeypatch) -> None:
    workflow_call_tests.test_run_rejects_non_exposed_dynamic_workflow_inputs(monkeypatch)


def test_run_fails_call_saved_workflow_when_child_workflow_graph_cannot_be_built(monkeypatch) -> None:
    workflow_call_tests.test_run_fails_call_saved_workflow_when_child_workflow_graph_cannot_be_built(monkeypatch)


def test_run_fails_call_saved_workflow_with_invalid_selection_without_entering_waiting_state(monkeypatch) -> None:
    workflow_call_tests.test_run_fails_call_saved_workflow_with_invalid_selection_without_entering_waiting_state(
        monkeypatch
    )


def test_run_fails_call_saved_workflow_when_depth_limit_is_exceeded(monkeypatch) -> None:
    workflow_call_tests.test_run_fails_call_saved_workflow_when_depth_limit_is_exceeded(monkeypatch)
