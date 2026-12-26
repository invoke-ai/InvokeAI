import pytest

from invokeai.app.services.events.events_common import EventBase, InvocationStartedEvent, UserAccessChangedEvent
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItem
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from tests.test_nodes import PromptTestInvocation


def test_get_events_excludes_server_internal_events() -> None:
    """Server-internal events must stay out of the generated client API schema.

    `EventBase.get_events()` feeds the OpenAPI generator, so any event it returns ends up
    in `openapi.json`/`schema.ts`. `UserAccessChangedEvent` is dispatched only between
    server components and is never delivered to clients.
    """
    assert UserAccessChangedEvent not in EventBase.get_events()


def test_get_events_includes_client_facing_events() -> None:
    event_names = {event.__event_name__ for event in EventBase.get_events()}

    assert "invocation_complete" in event_names
    assert "queue_item_status_changed" in event_names


@pytest.mark.parametrize("sequence", [None, 3])
def test_invocation_started_carries_the_claim_version(sequence: int | None) -> None:
    invocation = PromptTestInvocation(id="prompt", prompt="test")
    graph = Graph()
    graph.add_node(invocation)
    session = GraphExecutionState(graph=graph)
    session.prepared_source_mapping[invocation.id] = invocation.id
    queue_item = SessionQueueItem(
        item_id=1,
        queue_id="default",
        batch_id="batch",
        session_id=session.id,
        session=session,
        status="in_progress",
        status_sequence=sequence,
        created_at="2026-01-01T00:00:00",
        updated_at="2026-01-01T00:00:00",
        started_at="2026-01-01T00:00:00",
        completed_at=None,
    )
    event = InvocationStartedEvent.build(queue_item, invocation.get_event_invocation())

    assert event.status_sequence == sequence
    assert event.model_dump(mode="json")["status_sequence"] == sequence
