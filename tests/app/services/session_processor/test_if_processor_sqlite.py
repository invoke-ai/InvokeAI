import asyncio
import json
import uuid
from collections import Counter
from contextlib import contextmanager
from threading import Condition, Event
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import Mock

import pytest
import torch
from fastapi_events.handlers.local import local_handler

from invokeai.app.invocations import text_llm
from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
from invokeai.app.invocations.logic import BranchInvocation, BranchReturnInvocation, IfInvocation
from invokeai.app.invocations.math import AddInvocation
from invokeai.app.invocations.primitives import BooleanInvocation, StringInvocation
from invokeai.app.invocations.text_llm import TextLLMInvocation
from invokeai.app.services.events.events_base import EventServiceBase
from invokeai.app.services.events.events_common import (
    EventBase,
    InvocationCompleteEvent,
    InvocationStartedEvent,
    QueueItemStatusChangedEvent,
)
from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.app.services.invocation_stats.invocation_stats_common import GESStatsNotFoundError
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_processor.session_processor_default import (
    DefaultSessionProcessor,
    DefaultSessionRunner,
)
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItem
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.execution_state_migration import dump_execution_state, load_execution_state
from invokeai.app.services.shared.graph import CollectInvocation, Graph, GraphExecutionState
from invokeai.app.services.shared.graph_models import BranchSpec
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.app.services.users.users_common import UserCreateRequest
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowMeta, WorkflowWithoutID
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.sqlite_database import sqlite_cursor_of
from tests.test_nodes import ErrorInvocation, create_edge

# These waits bound hangs, not processor latency on contended CI workers.
_PROCESSOR_TIMEOUT = 30


class _RecordingRegisteredEventService(EventServiceBase):
    def __init__(self) -> None:
        self._events: list[EventBase] = []
        self._events_condition = Condition()

    def dispatch(self, event: EventBase) -> None:
        with self._events_condition:
            self._events.append(event)
            self._events_condition.notify_all()
        asyncio.run(local_handler.handle((event.__event_name__, event)))

    def wait_for_status(self, item_id: int, status: str, timeout: float = _PROCESSOR_TIMEOUT) -> bool:
        def has_status() -> bool:
            return any(
                isinstance(event, QueueItemStatusChangedEvent) and event.item_id == item_id and event.status == status
                for event in self._events
            )

        with self._events_condition:
            if has_status():
                return True
            return self._events_condition.wait_for(has_status, timeout=timeout)


class _Stats:
    @contextmanager
    def collect_stats(self, invocation, graph_execution_state_id):
        yield

    def log_stats(self, graph_execution_state_id) -> None:
        pass

    def reset_stats(self, graph_execution_state_id) -> None:
        pass


def _build_if_graph(*, condition: bool = True) -> Graph:
    graph = Graph()
    graph.add_node(BooleanInvocation(id="condition", value=condition))
    graph.add_node(AddInvocation(id="true_branch", a=2, b=3))
    graph.add_node(AddInvocation(id="false_branch", a=10, b=20))
    graph.add_node(IfInvocation(id="if"))
    graph.add_node(AddInvocation(id="sink", b=1))
    graph.add_edge(create_edge("condition", "value", "if", "condition"))
    graph.add_edge(create_edge("true_branch", "value", "if", "true_input"))
    graph.add_edge(create_edge("false_branch", "value", "if", "false_input"))
    graph.add_edge(create_edge("if", "value", "sink", "a"))
    return graph


def _insert_session(queue: SessionQueue, graph: Graph, user_id: str = "system") -> int:
    session = GraphExecutionState(graph=graph)
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            """--sql
            INSERT INTO session_queue (
                queue_id, session, session_id, batch_id, field_values, priority,
                workflow, origin, destination, retried_from_item_id, user_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "default",
                json.dumps(dump_execution_state(session)),
                session.id,
                str(uuid.uuid4()),
                None,
                0,
                None,
                None,
                None,
                None,
                user_id,
            ),
        )
        return cursor.lastrowid  # type: ignore[return-value]


def _source_ids(session: GraphExecutionState, execution_ids: list[str] | set[str]) -> list[str]:
    return [session.prepared_source_mapping[execution_id] for execution_id in execution_ids]


def _assert_if_activation_token(
    session: GraphExecutionState,
    *,
    expected_field: str = "true_input",
) -> None:
    activation_tokens = [token for token in session.execution_tokens.values() if token.token_kind == "activation"]
    assert len(activation_tokens) == 1
    token = activation_tokens[0]
    [if_execution_id] = session.source_prepared_mapping["if"]
    assert token.owner_node_id == if_execution_id
    assert token.reference_id == session.execution_refs[if_execution_id].reference_id
    assert token.frame == session.execution_refs[if_execution_id].frame
    assert token.token_id == f"{token.reference_id}:activation:{expected_field}"
    assert token.token_id in session.execution_tokens
    assert token.port == expected_field
    assert token.value == expected_field


def _stop_processor(processor: DefaultSessionProcessor) -> None:
    processor.stop()
    for worker in processor._workers:
        assert worker.thread is not None
        worker.thread.join(timeout=_PROCESSOR_TIMEOUT)
        assert not worker.thread.is_alive()


def _completed_source_ids(session: GraphExecutionState) -> list[str]:
    return _source_ids(session, session.results)


@pytest.fixture
def registered_event_bus() -> Iterator[_RecordingRegisteredEventService]:
    yield _RecordingRegisteredEventService()


@pytest.mark.parametrize(
    ("condition", "selected_branch", "unselected_branch", "selected_field"),
    [
        (True, "true_branch", "false_branch", "true_input"),
        (False, "false_branch", "true_branch", "false_input"),
    ],
)
def test_if_cancellation_preserves_activation_and_never_resumes_unselected_branch(
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    registered_event_bus: _RecordingRegisteredEventService,
    condition: bool,
    selected_branch: str,
    unselected_branch: str,
    selected_field: str,
) -> None:
    queue = SessionQueue(mock_sqlite_database)
    mock_invoker.services.events = registered_event_bus
    mock_invoker.services.session_queue = queue
    mock_invoker.services.performance_statistics = _Stats()
    queue.start(mock_invoker)

    processor: DefaultSessionProcessor | None = None
    item_id = _insert_session(queue, _build_if_graph(condition=condition))
    completed_sources: list[str] = []
    session_persisted = Event()

    def cancel_after_if(invocation, queue_item, output) -> None:
        source_id = queue_item.session.prepared_source_mapping[invocation.id]
        completed_sources.append(source_id)
        if source_id == "if":
            queue.cancel_queue_item(queue_item.item_id)

    processor = DefaultSessionProcessor(
        session_runner=DefaultSessionRunner(
            on_after_run_node_callbacks=[cancel_after_if],
            on_after_run_session_callbacks=[lambda queue_item: session_persisted.set()],
        ),
        polling_interval=0,
    )
    try:
        processor.start(mock_invoker)
        assert registered_event_bus.wait_for_status(item_id, "canceled", timeout=_PROCESSOR_TIMEOUT), completed_sources
        assert session_persisted.wait(timeout=_PROCESSOR_TIMEOUT)

        queue_item = queue.get_queue_item(item_id)
        assert queue_item.status == "canceled"
        assert queue.get_current("default") is None
        assert set(completed_sources) == {"condition", selected_branch, "if"}
        if_index = completed_sources.index("if")
        assert completed_sources.index("condition") < if_index
        assert completed_sources.index(selected_branch) < if_index
        assert unselected_branch not in completed_sources
        assert _completed_source_ids(queue_item.session) == completed_sources
        assert "sink" not in completed_sources
        assert not queue_item.session.is_complete()
        _assert_if_activation_token(queue_item.session, expected_field=selected_field)
    finally:
        _stop_processor(processor)


@pytest.mark.parametrize(
    (
        "condition",
        "selected_branch",
        "unselected_branch",
        "selected_field",
        "sink_value",
        "cancel_after_source",
    ),
    [
        (True, "true_branch", "false_branch", "true_input", 6, "if"),
        (False, "false_branch", "true_branch", "false_input", 31, "if"),
        (True, "true_branch", "false_branch", "true_input", 6, "true_branch"),
        (False, "false_branch", "true_branch", "false_input", 31, "false_branch"),
    ],
)
def test_if_retry_starts_fresh_and_preserves_selected_output_without_stale_activation(
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    registered_event_bus: _RecordingRegisteredEventService,
    condition: bool,
    selected_branch: str,
    unselected_branch: str,
    selected_field: str,
    sink_value: int,
    cancel_after_source: str,
) -> None:
    queue = SessionQueue(mock_sqlite_database)
    mock_invoker.services.events = registered_event_bus
    mock_invoker.services.session_queue = queue
    mock_invoker.services.performance_statistics = _Stats()
    queue.start(mock_invoker)

    item_id = _insert_session(queue, _build_if_graph(condition=condition))
    session_persisted = Event()
    processor = DefaultSessionProcessor(
        session_runner=DefaultSessionRunner(
            on_after_run_node_callbacks=[
                lambda invocation, queue_item, output: queue.cancel_queue_item(queue_item.item_id)
                if queue_item.session.prepared_source_mapping[invocation.id] == cancel_after_source
                else None
            ],
            on_after_run_session_callbacks=[lambda queue_item: session_persisted.set()],
        ),
        polling_interval=0,
    )
    try:
        processor.start(mock_invoker)
        assert registered_event_bus.wait_for_status(item_id, "canceled")
        assert session_persisted.wait(timeout=_PROCESSOR_TIMEOUT)
    finally:
        _stop_processor(processor)

    canceled_item = queue.get_queue_item(item_id)
    _assert_if_activation_token(canceled_item.session, expected_field=selected_field)
    retry_result = queue.retry_items_by_id("default", [item_id])
    assert retry_result.retried_item_ids == [item_id]

    retried_item = queue.dequeue()
    assert retried_item is not None
    assert retried_item.item_id != item_id
    assert retried_item.retried_from_item_id == item_id
    assert retried_item.session.id != canceled_item.session.id
    assert retried_item.session.results == {}
    assert retried_item.session.execution_tokens == {}
    assert retried_item.session.execution_refs == {}

    runner = DefaultSessionRunner()
    runner.start(services=mock_invoker.services, cancel_event=Event())
    runner.run(retried_item)

    completed_item = queue.get_queue_item(retried_item.item_id)
    assert queue.get_queue_item(item_id).status == "canceled"
    assert completed_item.status == "completed"
    assert completed_item.session.is_complete()
    completed_sources = _completed_source_ids(completed_item.session)
    assert set(completed_sources) == {"condition", selected_branch, "if", "sink"}
    if_index = completed_sources.index("if")
    assert completed_sources.index("condition") < if_index
    assert completed_sources.index(selected_branch) < if_index
    assert unselected_branch not in completed_sources
    [sink_execution_id] = completed_item.session.source_prepared_mapping["sink"]
    assert completed_item.session.results[sink_execution_id].value == sink_value
    _assert_if_activation_token(completed_item.session, expected_field=selected_field)


@pytest.mark.parametrize(
    ("condition", "selected_branch", "unselected_branch", "selected_field"),
    [
        (True, "true_branch", "false_branch", "true_input"),
        (False, "false_branch", "true_branch", "false_input"),
    ],
)
def test_if_early_cancellation_before_resolution_does_not_run_any_branch_continuation(
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    registered_event_bus: _RecordingRegisteredEventService,
    condition: bool,
    selected_branch: str,
    unselected_branch: str,
    selected_field: str,
) -> None:
    queue = SessionQueue(mock_sqlite_database)
    mock_invoker.services.events = registered_event_bus
    mock_invoker.services.session_queue = queue
    mock_invoker.services.performance_statistics = _Stats()
    queue.start(mock_invoker)

    item_id = _insert_session(queue, _build_if_graph(condition=condition))
    session_persisted = Event()
    completed_sources: list[str] = []

    def cancel_after_selected(invocation, queue_item, output) -> None:
        source_id = queue_item.session.prepared_source_mapping[invocation.id]
        completed_sources.append(source_id)
        if source_id == selected_branch:
            queue.cancel_queue_item(queue_item.item_id)

    processor = DefaultSessionProcessor(
        session_runner=DefaultSessionRunner(
            on_after_run_node_callbacks=[cancel_after_selected],
            on_after_run_session_callbacks=[lambda queue_item: session_persisted.set()],
        ),
        polling_interval=0,
    )
    try:
        processor.start(mock_invoker)
        assert registered_event_bus.wait_for_status(item_id, "canceled")
        assert session_persisted.wait(timeout=_PROCESSOR_TIMEOUT)
    finally:
        _stop_processor(processor)

    canceled_item = queue.get_queue_item(item_id)
    assert canceled_item.status == "canceled"
    assert queue.get_current("default") is None
    assert completed_sources[0] == "condition"
    assert completed_sources[-1] == selected_branch
    assert unselected_branch not in completed_sources
    assert _completed_source_ids(canceled_item.session) == completed_sources
    assert selected_branch in completed_sources
    assert "if" not in completed_sources
    assert "sink" not in completed_sources
    assert "if" not in _completed_source_ids(canceled_item.session)
    _assert_if_activation_token(canceled_item.session, expected_field=selected_field)
    assert not canceled_item.session.is_complete()


@pytest.fixture
def branch_queue(mock_invoker: Invoker, mock_sqlite_database: Database, monkeypatch: pytest.MonkeyPatch):
    services = mock_invoker.services
    queue = SessionQueue(mock_sqlite_database)
    services.session_queue = queue
    services.performance_statistics = _Stats()
    queue.start(mock_invoker)
    services.configuration.multiuser = True
    child = services.workflow_records.create(
        WorkflowWithoutID(
            name="Child",
            author="",
            description="",
            version="1.0.0",
            contact="",
            tags="",
            notes="",
            exposedFields=[],
            meta=WorkflowMeta(version="1.0.0", category="user"),
            nodes=[{"id": "return", "type": "invocation", "data": {"id": "return", "type": "workflow_return"}}],
            edges=[],
        )
    )
    inference = Mock(return_value="enhanced")
    load = Mock(side_effect=AssertionError("Unexpected model load"))
    monkeypatch.setattr(text_llm, "_run_text_llm", inference)
    monkeypatch.setattr(ModelsInterface, "load", load)
    yield queue, child.workflow_id, inference
    load.assert_not_called()


def _prompt_graph(workflow_id: str, *, choice: bool = True, wired: bool = False) -> Graph:
    graph = Graph(
        nodes={
            "raw": StringInvocation(id="raw", value="raw"),
            "observer": StringInvocation(id="observer"),
            "entry": BranchInvocation(id="entry", condition=not choice if wired else choice),
            "enhance": TextLLMInvocation(
                id="enhance",
                text_llm_model={"key": "llm", "hash": "x", "name": "LLM", "base": "any", "type": "text_llm"},
            ),
            "call": CallSavedWorkflowInvocation(id="call", workflow_id=workflow_id),
            "join": BranchReturnInvocation(id="join"),
            "collect": CollectInvocation(id="collect"),
            "legacy": IfInvocation(id="legacy", condition=True, false_input="other"),
        },
        edges=[
            create_edge("raw", "value", "observer", "value"),
            create_edge("raw", "value", "enhance", "prompt"),
            create_edge("enhance", "value", "join", "true_input"),
            create_edge("raw", "value", "join", "false_input"),
            create_edge("entry", "value", "collect", "item"),
            create_edge("entry", "value", "legacy", "true_input"),
        ],
        branches={"entry": BranchSpec(return_id="join", true_members=["enhance", "call"], false_members=[])},
    )
    if wired:
        graph.add_node(BooleanInvocation(id="condition", value=choice))
        graph.add_edge(create_edge("condition", "value", "entry", "condition"))
    return graph


def _run_next(queue: SessionQueue, runner: DefaultSessionRunner) -> SessionQueueItem:
    item = queue.dequeue()
    assert item is not None
    item.session.set_ready_order(
        [StringInvocation, TextLLMInvocation, BranchReturnInvocation, CallSavedWorkflowInvocation]
    )
    runner.workflow_call_queue_lifecycle.run_queue_item(item)
    return queue.get_queue_item(item.item_id)


def _started(invoker: Invoker, item_id: int) -> Counter[str]:
    return Counter(
        event.invocation_source_id
        for event in invoker.services.events.events
        if isinstance(event, InvocationStartedEvent) and event.item_id == item_id
    )


@pytest.mark.parametrize("choice", [False, True])
@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_structured_branch_dispatch_and_checkpoint_resume(
    mock_invoker: Invoker, branch_queue, choice, wired, checkpoint
):
    queue, workflow_id, inference = branch_queue
    graph = _prompt_graph(workflow_id, choice=choice, wired=wired)
    parent_id = _insert_session(queue, graph)

    def restore(invocation, queue_item, output):
        if queue_item.item_id == parent_id:
            queue_item.session = load_execution_state(dump_execution_state(queue_item.session))

    runner = DefaultSessionRunner(on_after_run_node_callbacks=[restore] if checkpoint else [])
    runner.start(mock_invoker.services, Event())
    parent = _run_next(queue, runner)
    children = [item for item in queue.list_all_queue_items("default") if item.parent_item_id == parent_id]
    assert len(children) == int(choice)
    if choice:
        assert parent.status == "waiting", parent.error_message
        session = load_execution_state(dump_execution_state(parent.session))
        call = session.waiting_workflow_call_execution
        assert call is not None and call.source_call_node_id == "call"
        assert call.child_item_ids == [children[0].item_id]
        assert call.id == children[0].workflow_call_id
        ref = session.execution_refs[call.prepared_call_node_id]
        assert [e.kind for e in session.execution_effects[ref.reference_id]] == ["spawn_execution", "await"]
        assert session.next() is None
        assert not {"join", "legacy", "collect"}.intersection(_started(mock_invoker, parent_id))
        assert _started(mock_invoker, parent_id)["call"] == inference.call_count == 1
        child = _run_next(queue, runner)
        assert child.item_id == children[0].item_id and child.status == "completed"
        runner.workflow_call_queue_lifecycle._resume_parent_from_completed_child(child)
        with pytest.raises(ValueError, match="not waiting"):
            queue.record_workflow_call_child_completion(parent_id, -1, {})
        parent = _run_next(queue, runner)
    else:
        assert not any(
            e.kind in {"spawn_execution", "await", "fail"}
            for effects in parent.session.execution_effects.values()
            for e in effects
        )
    assert parent.item_id == parent_id and parent.status == "completed", parent.error_message
    assert queue.dequeue() is None
    assert _started(mock_invoker, parent_id) == Counter(set(graph.nodes) - (set() if choice else {"enhance", "call"}))
    assert [call.kwargs["prompt"] for call in inference.call_args_list] == (["raw"] if choice else [])
    session = parent.session
    results = {session.prepared_source_mapping[node_id]: output for node_id, output in session.results.items()}
    assert results["observer"].value == "raw"
    expected = "enhanced" if choice else "raw"
    assert results["entry"].value == results["legacy"].value == expected
    completed = [
        e
        for e in mock_invoker.services.events.events
        if isinstance(e, InvocationCompleteEvent) and e.item_id == parent_id
    ]
    owner_events = [e for e in completed if e.invocation_source_id == "entry"]
    assert owner_events[-1].result.value == expected
    assert completed.index(owner_events[-1]) > next(
        i for i, e in enumerate(completed) if e.invocation_source_id == "join"
    )
    assert results["collect"].collection == [expected]


@pytest.fixture
def branch_runner(mock_invoker: Invoker) -> DefaultSessionRunner:
    runner = DefaultSessionRunner()
    runner.start(mock_invoker.services, Event())
    return runner


@pytest.mark.parametrize("choice", [False, True])
@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_structured_branch_never_dispatches_other_arms_cached_model_call_or_error(
    mock_invoker: Invoker, branch_queue, branch_runner, choice: bool, wired: bool, cached: bool
):
    queue, workflow_id, inference = branch_queue
    graph = _prompt_graph(workflow_id, choice=choice, wired=wired)
    graph.add_node(graph.nodes["enhance"].model_copy(update={"id": "alternate", "prompt": "other"}))
    graph.add_node(CallSavedWorkflowInvocation(id="alternate_call", workflow_id=workflow_id))
    graph.add_node(ErrorInvocation(id="trap"))
    graph.delete_edge(create_edge("raw", "value", "join", "false_input"))
    spec = graph.branches["entry"]
    spec.false_members.extend(["alternate", "alternate_call"])
    inactive = spec.false_members if choice else spec.true_members
    inactive.append("trap")
    graph.add_edge(create_edge("alternate", "value", "join", "false_input"))

    services = mock_invoker.services
    services.configuration.node_cache_size = 4
    cache = services.invocation_cache = MemoryInvocationCache(max_cache_size=4)
    for node in graph.nodes.values():
        node.use_cache = node.id in {"enhance", "alternate"}
    # Run the producers with hydrated inputs so the runner caches them under the user and model revision.
    warm_graph = Graph(
        nodes={
            source: graph.nodes[source].model_copy(update={"prompt": prompt})
            for source, prompt in (("enhance", "raw"), ("alternate", "other"))
            if cached or source in inactive
        }
    )
    inference.side_effect = lambda **kwargs: f"cached {kwargs['prompt']}"
    warm_id = _insert_session(queue, warm_graph)
    warmed = _run_next(queue, branch_runner)
    assert warmed.item_id == warm_id and warmed.status == "completed", warmed.error_message
    queue.delete_queue_item(warm_id)
    inference.reset_mock(side_effect=True)
    status_before = cache.get_status()
    assert status_before.size == len(warm_graph.nodes)

    parent_id = _insert_session(queue, graph)
    waiting = _run_next(queue, branch_runner)
    started = _started(mock_invoker, parent_id)
    assert not set(inactive).intersection(started)
    assert waiting.status == "waiting", waiting.error_message
    call = waiting.session.waiting_workflow_call_execution
    assert call is not None and call.source_call_node_id == ("call" if choice else "alternate_call")
    assert set(waiting.session.execution_child_dependencies) == {call.id}
    [child] = [row for row in queue.list_all_queue_items("default") if row.parent_item_id == parent_id]
    assert child.workflow_call_id == call.id
    assert _run_next(queue, branch_runner).status == "completed"
    parent = _run_next(queue, branch_runner)
    assert parent.item_id == parent_id and parent.status == "completed", parent.error_message
    assert _started(mock_invoker, parent_id) == Counter(set(graph.nodes) - set(inactive))
    assert queue.get_queue_item_ids("default").total_count == 2
    prompt = "raw" if choice else "other"
    assert [call.kwargs["prompt"] for call in inference.call_args_list] == ([] if cached else [prompt])
    status = cache.get_status()
    assert (status.hits - status_before.hits, status.misses - status_before.misses) == (int(cached), int(not cached))
    [entry_id] = parent.session.source_prepared_mapping["entry"]
    assert parent.session.results[entry_id].value == (f"cached {prompt}" if cached else "enhanced")


def test_structured_branch_rejects_other_users_private_child(mock_invoker: Invoker, branch_queue, branch_runner):
    queue, workflow_id, _ = branch_queue
    user = mock_invoker.services.users.create(UserCreateRequest(username="guest", password="TestPass123"))
    _insert_session(queue, _prompt_graph(workflow_id), user_id=user.user_id)
    parent = _run_next(queue, branch_runner)
    assert parent.status == "failed" and "not accessible" in parent.error_message
    started = _started(mock_invoker, parent.item_id)
    assert started["entry"] == started["call"] == 1
    assert not {"join", "legacy", "collect"}.intersection(started)
    assert queue.get_queue_item_ids("default").total_count == 1


def test_structured_branch_outside_call_runs_with_switch_off(mock_invoker: Invoker, branch_queue, branch_runner):
    queue, workflow_id, inference = branch_queue
    graph = _prompt_graph(workflow_id, choice=False)
    graph.add_node(CallSavedWorkflowInvocation(id="outside", workflow_id=workflow_id))
    parent_id = _insert_session(queue, graph)
    parent = _run_next(queue, branch_runner)
    assert parent.status == "waiting"
    assert parent.session.waiting_workflow_call_execution.source_call_node_id == "outside"
    assert _run_next(queue, branch_runner).status == "completed"
    assert _run_next(queue, branch_runner).status == "completed"
    started = _started(mock_invoker, parent_id)
    assert started["outside"] == 1 and started["call"] == 0
    inference.assert_not_called()


@pytest.mark.parametrize("stop", ["condition", "cancel", "enhance"])
def test_structured_branch_stops_before_child_dispatch(mock_invoker: Invoker, branch_queue, stop):
    queue, workflow_id, inference = branch_queue
    parent_id = _insert_session(queue, _prompt_graph(workflow_id, wired=True))
    canceled = Event()

    def stop_at_condition(invocation, queue_item):
        if isinstance(invocation, BooleanInvocation):
            if stop == "condition":
                raise RuntimeError("condition failed")
            if stop == "cancel":
                queue.cancel_queue_item(parent_id)
                canceled.set()

    if stop == "enhance":
        inference.side_effect = RuntimeError("enhance failed")
    runner = DefaultSessionRunner(on_before_run_node_callbacks=[stop_at_condition])
    runner.start(mock_invoker.services, canceled)
    parent = _run_next(queue, runner)
    assert parent.status == ("canceled" if stop == "cancel" else "failed")
    if stop != "cancel":
        assert parent.error_message == f"{stop} failed"
    started = _started(mock_invoker, parent_id)
    assert started["condition"] == 1
    assert started["entry"] == inference.call_count == int(stop == "enhance")
    assert not {"call", "join", "legacy", "collect"}.intersection(started)
    assert queue.get_queue_item_ids("default").total_count == 1


@pytest.mark.parametrize("stop", ["failure", "cancel", "restart"])
def test_structured_branch_interrupted_child_never_releases_parent(
    mock_invoker: Invoker, branch_queue, branch_runner, stop
):
    queue, workflow_id, inference = branch_queue
    if stop == "failure":
        library = mock_invoker.services.workflow_records
        workflow = library.get(workflow_id).workflow
        workflow.nodes.append({"id": "error", "type": "invocation", "data": {"id": "error", "type": "test_error"}})
        library.update(workflow)

    parent_id = _insert_session(queue, _prompt_graph(workflow_id))
    parent = _run_next(queue, branch_runner)
    assert parent.status == "waiting"
    assert _started(mock_invoker, parent_id)["entry"] == inference.call_count == 1
    [child_id] = parent.session.waiting_workflow_call_execution.child_item_ids
    if stop == "failure":
        child = _run_next(queue, branch_runner)
        assert child.status == "failed" and "supposed to fail" in child.error_message
    elif stop == "cancel":
        child = queue.dequeue()
        assert child is not None and child.item_id == child_id
        branch_runner.run(child)
        completed = queue.get_queue_item(child_id)
        assert completed.status == "completed"
        queue.cancel_queue_item(parent_id)
        branch_runner.workflow_call_queue_lifecycle._resume_parent_from_completed_child(completed)
    else:
        queue.start(mock_invoker)
        assert queue.get_queue_item(child_id).status == "canceled"

    terminal = queue.get_queue_item(parent_id)
    assert terminal.status == ("failed" if stop == "failure" else "canceled")
    assert not {"join", "legacy", "collect"}.intersection(_started(mock_invoker, parent_id))
    assert queue.dequeue() is None
    if stop == "restart":
        assert queue.retry_items_by_id("default", [child_id]).retried_item_ids == [parent_id]
        retry = _run_next(queue, branch_runner)
        assert retry.retried_from_item_id == parent_id and retry.session.id != parent.session.id
        assert retry.status == "waiting" and inference.call_count == 2
        child = _run_next(queue, branch_runner)
        assert child.item_id != child_id and child.parent_item_id == retry.item_id
        assert _run_next(queue, branch_runner).status == "completed"
        assert _started(mock_invoker, retry.item_id)["join"] == 1
        assert queue.get_queue_item(parent_id).status == "canceled"


def test_clear_stops_running_graph_through_registered_event_bus(
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    registered_event_bus: _RecordingRegisteredEventService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = mock_invoker.services
    queue = SessionQueue(mock_sqlite_database)
    services.events = registered_event_bus
    services.session_queue = queue
    queue.start(mock_invoker)

    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        services,
        "model_manager",
        SimpleNamespace(load=SimpleNamespace(ram_cache=SimpleNamespace(begin_session=lambda _: None))),
    )

    stats = services.performance_statistics
    stats.start(mock_invoker)

    graph = Graph()
    graph.add_node(AddInvocation(id="first", a=1, b=2))
    graph.add_node(AddInvocation(id="second", b=3))
    graph.add_edge(create_edge("first", "value", "second", "a"))

    running = _insert_session(queue, graph)
    pending = _insert_session(queue, graph)
    running_session_id = queue.get_queue_item(running).session.id

    executed: list[tuple[int, str]] = []
    subsequent: list[int] = []
    deleted_counts: list[int] = []
    cancellation_signals: list[bool] = []
    subsequent_finished = Event()

    def clear_after_first_node(invocation, queue_item, output) -> None:
        source_id = queue_item.session.prepared_source_mapping[invocation.id]
        executed.append((queue_item.item_id, source_id))

        if queue_item.item_id == running and source_id == "first":
            deleted_counts.append(queue.clear("default").deleted)
            cancellation_signals.append(processor._workers[0].cancel_event.is_set())
            subsequent.append(_insert_session(queue, graph))

    def after_session(queue_item) -> None:
        if queue_item.item_id in subsequent:
            subsequent_finished.set()

    processor = DefaultSessionProcessor(
        session_runner=DefaultSessionRunner(
            on_after_run_node_callbacks=[clear_after_first_node],
            on_after_run_session_callbacks=[after_session],
        ),
        polling_interval=0,
    )

    try:
        processor.start(mock_invoker)
        assert subsequent_finished.wait(timeout=_PROCESSOR_TIMEOUT), executed

        assert deleted_counts == [2]
        assert cancellation_signals == [True]
        assert len(subsequent) == 1
        assert executed == [
            (running, "first"),
            (subsequent[0], "first"),
            (subsequent[0], "second"),
        ]
        assert not registered_event_bus.wait_for_status(pending, "in_progress", timeout=0)
        assert queue.get_queue_item(subsequent[0]).status == "completed"

        with pytest.raises(GESStatsNotFoundError):
            stats.get_stats(running_session_id)
    finally:
        _stop_processor(processor)
