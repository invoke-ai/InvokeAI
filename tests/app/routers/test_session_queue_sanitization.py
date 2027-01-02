"""Tests for session queue item sanitization in multiuser mode."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.api.routers import session_queue as session_queue_router
from invokeai.app.api.routers.session_queue import sanitize_queue_item_for_user, strip_missing_image_results
from invokeai.app.invocations.baseinvocation import BaseInvocation, BaseInvocationOutput, invocation, invocation_output
from invokeai.app.invocations.collections import RangeInvocation
from invokeai.app.invocations.fields import ImageField, InputField, OutputField, VideoField
from invokeai.app.invocations.primitives import ImageCollectionOutput, ImageOutput, VideoOutput
from invokeai.app.services.session_queue.session_queue_common import (
    NodeFieldValue,
    SessionQueueItem,
    SessionQueueItemSummary,
)
from invokeai.app.services.shared.execution_state_migration import dump_execution_state, load_execution_state
from invokeai.app.services.shared.graph import (
    CollectInvocation,
    Edge,
    EdgeConnection,
    Graph,
    GraphExecutionState,
    IterateInvocation,
)
from invokeai.app.services.shared.invocation_context import InvocationContext


# Define a minimal test invocation for the test
@invocation_output("test_sanitization_output")
class TestSanitizationInvocationOutput(BaseInvocationOutput):
    value: str = OutputField(default="")


@invocation("test_sanitization", version="1.0.0")
class TestSanitizationInvocation(BaseInvocation):
    test_field: str = InputField(default="")

    def invoke(self, context: InvocationContext) -> TestSanitizationInvocationOutput:
        return TestSanitizationInvocationOutput(value=self.test_field)


@pytest.fixture
def sample_session_queue_item() -> SessionQueueItem:
    """Create a sample queue item with full data for testing."""
    graph = Graph()
    # Add a simple node to the graph
    graph.add_node(TestSanitizationInvocation(id="test_node", test_field="test value"))

    session = GraphExecutionState(id="test_session", graph=graph)

    # Create timestamps for the queue item
    now = datetime.now()

    return SessionQueueItem(
        item_id=1,
        status="pending",
        batch_id="batch_123",
        session_id="session_123",
        queue_id="default",
        user_id="user_123",
        user_username="Test User",
        user_email="test@example.com",
        field_values=[
            NodeFieldValue(node_path="test_node", field_name="test_field", value="sensitive prompt data"),
        ],
        session=session,
        workflow=None,
        workflow_call_id="workflow-call-1",
        parent_item_id=99,
        parent_session_id="parent-session-1",
        root_item_id=1,
        workflow_call_depth=2,
        created_at=now,
        updated_at=now,
        started_at=None,
        completed_at=None,
    )


def test_sanitize_queue_item_for_admin(sample_session_queue_item):
    """Test that admins can see all data regardless of user_id."""
    result = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item,
        current_user_id="different_user",
        is_admin=True,
    )

    # Admin should see everything
    assert result.field_values is not None
    assert len(result.field_values) == 1
    assert result.session.graph.nodes is not None
    assert len(result.session.graph.nodes) == 1


def test_sanitize_queue_item_for_owner(sample_session_queue_item):
    """Test that queue item owners can see their own data."""
    result = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item,
        current_user_id="user_123",  # Same as queue item user_id
        is_admin=False,
    )

    # Owner should see everything
    assert result.field_values is not None
    assert len(result.field_values) == 1
    assert result.session.graph.nodes is not None
    assert len(result.session.graph.nodes) == 1


def test_sanitize_queue_item_for_different_user(sample_session_queue_item):
    """Test that non-admin users cannot see other users' sensitive data."""
    result = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item,
        current_user_id="different_user",
        is_admin=False,
    )

    # Non-admin viewing another user's item should have sanitized data
    assert result.field_values is None
    assert result.workflow is None
    # Session should be replaced with empty/redacted graph
    assert result.session.graph.nodes is not None
    assert len(result.session.graph.nodes) == 0
    assert result.session.id == "redacted"
    # Identity and batch fields should be redacted
    assert result.user_id == "redacted"
    assert result.batch_id == "redacted"
    assert result.session_id == "redacted"
    assert result.user_username is None
    assert result.user_email is None
    assert result.origin is None
    assert result.destination is None
    assert result.error_type is None
    assert result.error_message is None
    assert result.error_traceback is None


def test_sanitize_preserves_non_sensitive_fields(sample_session_queue_item):
    """Test that sanitization preserves non-sensitive fields."""
    result = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item,
        current_user_id="different_user",
        is_admin=False,
    )

    # Non-sensitive fields should be preserved
    assert result.item_id == 1
    assert result.status == "pending"
    assert result.queue_id == "default"
    assert result.created_at is not None
    assert result.updated_at is not None
    # Sensitive fields should be redacted for non-owner non-admin
    assert result.batch_id == "redacted"
    assert result.session_id == "redacted"
    assert result.user_id == "redacted"
    assert result.user_username is None
    assert result.user_email is None


def test_sanitize_redacts_workflow_call_metadata_for_different_user(sample_session_queue_item):
    result = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item,
        current_user_id="different_user",
        is_admin=False,
    )

    assert result.workflow_call_id is None
    assert result.parent_item_id is None
    assert result.parent_session_id is None
    assert result.root_item_id is None
    assert result.workflow_call_depth is None


def test_sanitize_system_user_item_for_non_admin(sample_session_queue_item):
    """Test that non-admin users cannot see sensitive data from System user's queue items."""
    # Simulate a legacy System user queue item
    system_item = sample_session_queue_item.model_copy(update={"user_id": "system"})

    result = sanitize_queue_item_for_user(
        queue_item=system_item,
        current_user_id="non_admin_user",
        is_admin=False,
    )

    # System user's sensitive fields should be sanitized for non-admin users
    assert result.field_values is None
    assert result.workflow is None
    assert len(result.session.graph.nodes) == 0


def test_sanitize_system_user_item_for_admin(sample_session_queue_item):
    """Test that admin users can see full data from System user's queue items."""
    system_item = sample_session_queue_item.model_copy(update={"user_id": "system"})

    result = sanitize_queue_item_for_user(
        queue_item=system_item,
        current_user_id="admin_user",
        is_admin=True,
    )

    # Admin should see everything including System user's data
    assert result.field_values is not None
    assert len(result.field_values) == 1
    assert len(result.session.graph.nodes) == 1


def test_sanitize_owner_strips_missing_image_results(monkeypatch, sample_session_queue_item):
    sample_session_queue_item.session.results = {
        "missing_node": ImageOutput(image=ImageField(image_name="missing.png"), width=64, height=64),
        "kept_node": ImageOutput(image=ImageField(image_name="kept.png"), width=64, height=64),
    }
    monkeypatch.setattr(
        "invokeai.app.api.routers.session_queue._image_record_exists",
        lambda name: name == "kept.png",
    )

    result = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item,
        current_user_id="user_123",
        is_admin=False,
    )

    assert "missing_node" not in result.session.results
    assert "kept_node" in result.session.results


def test_strip_missing_image_results_removes_deleted_single_image_output(sample_session_queue_item):
    sample_session_queue_item.session.results = {
        "missing_node": ImageOutput(image=ImageField(image_name="missing.png"), width=64, height=64),
        "kept_node": ImageOutput(image=ImageField(image_name="kept.png"), width=64, height=64),
    }

    result = strip_missing_image_results(sample_session_queue_item, image_exists=lambda name: name == "kept.png")

    assert "missing_node" not in result.session.results
    assert "kept_node" in result.session.results
    # The original queue item is not mutated; only the API response copy is sanitized.
    assert "missing_node" in sample_session_queue_item.session.results


def test_queue_detail_and_list_routes_drop_deleted_image_results(
    monkeypatch: pytest.MonkeyPatch, sample_session_queue_item: SessionQueueItem
) -> None:
    sample_session_queue_item.status = "completed"
    sample_session_queue_item.session.results = {
        "deleted_node": ImageOutput(image=ImageField(image_name="deleted.png"), width=64, height=64),
        "kept_node": ImageOutput(image=ImageField(image_name="kept.png"), width=64, height=64),
    }
    queue_service = Mock()
    queue_service.get_queue_item_for_api.return_value = sample_session_queue_item
    queue_service.list_all_queue_items_for_api.return_value = [sample_session_queue_item]
    monkeypatch.setattr(
        session_queue_router.ApiDependencies,
        "invoker",
        SimpleNamespace(
            services=SimpleNamespace(
                session_queue=queue_service,
                image_records=SimpleNamespace(exists=lambda name: name == "kept.png"),
            )
        ),
        raising=False,
    )
    current_user = SimpleNamespace(user_id="user_123", is_admin=False)

    detail = session_queue_router.get_queue_item(current_user=current_user, queue_id="default", item_id=1)
    listed = session_queue_router.list_all_queue_items(current_user=current_user, queue_id="default")

    assert detail.status == "completed"
    assert set(detail.session.results) == {"kept_node"}
    assert len(listed) == 1
    assert listed[0].status == "completed"
    assert set(listed[0].session.results) == {"kept_node"}
    assert set(sample_session_queue_item.session.results) == {"deleted_node", "kept_node"}


@pytest.mark.parametrize("user_id", ["system", "user_123"])
@pytest.mark.parametrize("status", ["pending", "in_progress", "completed"])
def test_disabled_remote_workers_queue_detail_preserves_native_response(
    monkeypatch: pytest.MonkeyPatch, sample_session_queue_item: SessionQueueItem, user_id: str, status: str
) -> None:
    from invokeai.app.invocations.remote_worker import model_transfer_state

    item = sample_session_queue_item.model_copy(
        update={"user_id": user_id, "status": status, "status_sequence": 3, "device": "cuda:0"}
    )
    owner = SimpleNamespace(user_id=user_id, is_admin=False)
    read = Mock(return_value=item)
    registry_lookup = Mock(return_value="a" * 32)
    verify_claim = Mock(return_value=True)
    services = SimpleNamespace(
        configuration=SimpleNamespace(remote_workers_enabled=False),
        session_queue=SimpleNamespace(get_queue_item_for_api=read, matches_in_progress_claim=verify_claim),
    )
    monkeypatch.setattr(
        session_queue_router.ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False
    )
    monkeypatch.setattr(model_transfer_state, "get_active_model_transfer_attempt", registry_lookup)
    result = session_queue_router.get_queue_item(current_user=owner, queue_id=item.queue_id, item_id=item.item_id)
    read.assert_called_once_with(item_id=item.item_id)
    registry_lookup.assert_not_called()
    verify_claim.assert_not_called()
    assert result.model_dump() == item.model_dump()
    assert "remote_model_transfer_attempt_id" not in result.model_dump()


@pytest.mark.parametrize("settlement", ["completed", "failed", "cancelled", "retrying", "unregistered"])
def test_queue_detail_exposes_only_the_owners_live_transfer_attempt(
    monkeypatch: pytest.MonkeyPatch, sample_session_queue_item: SessionQueueItem, settlement: str
) -> None:
    from invokeai.app.invocations.remote_worker import model_transfer_state, remote_nodes

    item = sample_session_queue_item
    item.status = "in_progress"
    item.status_sequence = 3
    invocation = item.session.graph.nodes["test_node"]
    configuration = SimpleNamespace(remote_workers_enabled=True)
    events = SimpleNamespace(dispatch=Mock())
    services = SimpleNamespace(
        configuration=configuration,
        session_queue=SimpleNamespace(
            get_queue_item_for_api=lambda **_: item,
            matches_in_progress_claim=lambda **claim: (
                claim["item_id"],
                claim["queue_id"],
                claim["user_id"],
                claim["status_sequence"],
                "in_progress",
            )
            == (item.item_id, item.queue_id, item.user_id, item.status_sequence, item.status),
        ),
        events=events,
    )
    monkeypatch.setattr(
        session_queue_router.ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False
    )
    context = SimpleNamespace(_data=SimpleNamespace(queue_item=item), _services=services, logger=Mock())
    owner = SimpleNamespace(user_id=item.user_id, is_admin=False)
    attempt = "a" * 32
    transfer_id, task = model_transfer_state.register_model_transfer("http://worker", "hash")

    def emit(phase: str) -> None:
        remote_nodes._emit_model_transfer_progress(
            transfer_id=transfer_id,
            transfer_attempt_id=attempt,
            claim_sequence=3,
            attempt_sequence=1,
            context=context,
            invocation=invocation,
            remote_index=1,
            model=SimpleNamespace(hash="hash", name="model"),
            directory=False,
            phase=phase,
        )

    def read(user=owner):
        return session_queue_router.get_queue_item(current_user=user, queue_id=item.queue_id, item_id=item.item_id)

    try:
        emit("preparing")
        events.dispatch.assert_called_once()
        assert read().remote_model_transfer_attempt_id == attempt
        assert item.remote_model_transfer_attempt_id is None
        for is_admin in (False, True):
            assert read(SimpleNamespace(user_id="other", is_admin=is_admin)).remote_model_transfer_attempt_id is None
        item.status_sequence = 4
        assert read().remote_model_transfer_attempt_id is None
        item.status_sequence = 3
        item.status = "waiting"
        assert read().remote_model_transfer_attempt_id is None
        item.status = "in_progress"
        configuration.remote_workers_enabled = False
        assert "remote_model_transfer_attempt_id" not in read().model_dump()
        configuration.remote_workers_enabled = True
        task.cancel_requested.set()
        assert read().remote_model_transfer_attempt_id is None
        task.cancel_requested.clear()
        if settlement == "unregistered":
            model_transfer_state.unregister_model_transfer(transfer_id)
        else:
            emit(settlement)
        assert read().remote_model_transfer_attempt_id is None
    finally:
        model_transfer_state.unregister_model_transfer(transfer_id)


@pytest.mark.parametrize("change", ["canceled", "deleted", "reclaimed", "unavailable", "unchanged"])
def test_queue_detail_rejects_inconsistent_live_transfer_evidence(
    monkeypatch: pytest.MonkeyPatch, sample_session_queue_item: SessionQueueItem, change: str
) -> None:
    from invokeai.app.invocations.remote_worker import model_transfer_state
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    snapshot = sample_session_queue_item.model_copy(update={"status": "in_progress", "status_sequence": 3})
    owner = SimpleNamespace(user_id=snapshot.user_id, is_admin=False)
    changed = False
    lookup = model_transfer_state.get_active_model_transfer_attempt
    transfer_id, _ = model_transfer_state.register_model_transfer("http://worker", "hash")

    def read_queue_item(*, item_id):
        assert item_id == snapshot.item_id
        if not changed or change == "unchanged":
            return snapshot
        if change == "deleted":
            raise SessionQueueItemNotFoundError("Item deleted")
        if change == "unavailable":
            raise RuntimeError("Claim verification unavailable")
        return snapshot.model_copy(
            update={
                "status": "canceled" if change == "canceled" else "in_progress",
                "status_sequence": 4 if change == "canceled" else 5,
            }
        )

    def matches_in_progress_claim(*, item_id, queue_id, user_id, status_sequence):
        current = read_queue_item(item_id=item_id)
        return (current.queue_id, current.user_id, current.status, current.status_sequence) == (
            queue_id,
            user_id,
            "in_progress",
            status_sequence,
        )

    def publish_after_snapshot(queue_id, user_id, item_id, claim_sequence):
        nonlocal changed
        changed = True
        model_transfer_state.set_model_transfer_notification(
            transfer_id,
            model_transfer_state.ModelTransferNotification(queue_id, user_id, item_id, claim_sequence, "a" * 32),
        )
        return lookup(queue_id, user_id, item_id, claim_sequence)

    services = SimpleNamespace(
        configuration=SimpleNamespace(remote_workers_enabled=True),
        session_queue=SimpleNamespace(
            get_queue_item_for_api=read_queue_item, matches_in_progress_claim=matches_in_progress_claim
        ),
    )
    monkeypatch.setattr(
        session_queue_router.ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False
    )
    monkeypatch.setattr(model_transfer_state, "get_active_model_transfer_attempt", publish_after_snapshot)
    try:
        result = session_queue_router.get_queue_item(
            current_user=owner, queue_id=snapshot.queue_id, item_id=snapshot.item_id
        )
        assert changed
        assert result.remote_model_transfer_attempt_id == ("a" * 32 if change == "unchanged" else None)
    finally:
        model_transfer_state.unregister_model_transfer(transfer_id)


def test_strip_missing_image_results_deep_copies_rehydrated_iterate_runtime(sample_session_queue_item):
    graph = Graph()
    graph.add_node(RangeInvocation(id="range", start=0, stop=2, step=1))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="range", field="collection"),
            destination=EdgeConnection(node_id="iterate", field="collection"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="iterate", field="item"),
            destination=EdgeConnection(node_id="collect", field="item"),
        )
    )
    state = GraphExecutionState(graph=graph)
    range_node = state.next()
    assert isinstance(range_node, RangeInvocation)
    state.complete(range_node.id, range_node.invoke(Mock(InvocationContext)))
    iterate_node = state.next()
    assert isinstance(iterate_node, IterateInvocation)
    state.complete(iterate_node.id, iterate_node.invoke(Mock(InvocationContext)))
    restored = load_execution_state(dump_execution_state(state))
    restored.results["missing_node"] = ImageOutput(image=ImageField(image_name="missing.png"), width=64, height=64)
    queue_item = sample_session_queue_item.model_copy(update={"session": restored, "status": "completed"})

    result = strip_missing_image_results(queue_item, image_exists=lambda _name: False)

    assert "missing_node" not in result.session.results
    assert len(result.session.results) == len(restored.results) - 1
    assert queue_item.session.results["missing_node"].image.image_name == "missing.png"


def test_strip_missing_image_results_filters_deleted_collection_items(sample_session_queue_item):
    sample_session_queue_item.session.results = {
        "collection_node": ImageCollectionOutput(
            collection=[ImageField(image_name="missing.png"), ImageField(image_name="kept.png")]
        )
    }

    result = strip_missing_image_results(sample_session_queue_item, image_exists=lambda name: name == "kept.png")

    output = result.session.results["collection_node"]
    assert isinstance(output, ImageCollectionOutput)
    assert output.collection == [ImageField(image_name="kept.png")]
    assert sample_session_queue_item.session.results["collection_node"].collection == [
        ImageField(image_name="missing.png"),
        ImageField(image_name="kept.png"),
    ]


def test_strip_missing_image_results_handles_projected_dict_outputs(sample_session_queue_item):
    sample_session_queue_item.session.results = {
        "collection_node": {
            "collection": [{"image_name": "missing.png"}, {"image_name": "kept.png"}],
        }
    }

    result = strip_missing_image_results(sample_session_queue_item, image_exists=lambda name: name == "kept.png")

    assert result.session.results["collection_node"]["collection"] == [{"image_name": "kept.png"}]


def test_sanitize_preserves_device_for_owner_and_admin(sample_session_queue_item):
    sample_session_queue_item.device = "cuda:1"

    owner_view = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item, current_user_id="user_123", is_admin=False
    )
    admin_view = sanitize_queue_item_for_user(
        queue_item=sample_session_queue_item, current_user_id="someone_else", is_admin=True
    )

    assert owner_view.device == "cuda:1"
    assert admin_view.device == "cuda:1"


def test_strip_missing_image_results_removes_deleted_video_output(sample_session_queue_item):
    """Video outputs go stale exactly like image outputs. Clients hydrate `session.results`, so a
    deleted video advertised in completed history produces the same 404 loop this helper exists to
    prevent."""
    sample_session_queue_item.session.results = {
        "missing_node": VideoOutput(
            video=VideoField(video_name="missing.mp4"), width=64, height=64, num_frames=8, fps=8.0, duration=1.0
        ),
        "kept_node": VideoOutput(
            video=VideoField(video_name="kept.mp4"), width=64, height=64, num_frames=8, fps=8.0, duration=1.0
        ),
    }

    result = strip_missing_image_results(
        sample_session_queue_item,
        video_exists=lambda name: name == "kept.mp4",
    )

    assert "missing_node" not in result.session.results
    assert "kept_node" in result.session.results
    assert "missing_node" in sample_session_queue_item.session.results


def test_strip_missing_image_results_checks_images_and_videos_independently(sample_session_queue_item):
    """A video and an image may share a stem; each must be resolved against its own record store."""
    sample_session_queue_item.session.results = {
        "image_node": ImageOutput(image=ImageField(image_name="asset"), width=64, height=64),
        "video_node": VideoOutput(
            video=VideoField(video_name="asset"), width=64, height=64, num_frames=8, fps=8.0, duration=1.0
        ),
    }

    result = strip_missing_image_results(
        sample_session_queue_item,
        image_exists=lambda name: True,
        video_exists=lambda name: False,
    )

    assert "image_node" in result.session.results
    assert "video_node" not in result.session.results


def test_sanitize_queue_item_summary_for_different_user(sample_session_queue_item: SessionQueueItem) -> None:
    summary = SessionQueueItemSummary(**sample_session_queue_item.model_copy(update={"device": "cuda:1"}).model_dump())

    result = sanitize_queue_item_for_user(summary, current_user_id="different_user", is_admin=False)

    assert result.item_id == summary.item_id
    assert result.created_at == summary.created_at
    assert result.status == summary.status
    assert result.started_at == summary.started_at
    assert result.completed_at == summary.completed_at
    # The GPU is a property of the instance's hardware, not of the other user's work, and the
    # queue list has always shown it. Redacting it here would also make the list disagree with
    # the detail view, which does not redact it.
    assert result.device == "cuda:1"
    assert result.origin is None
    assert result.destination is None
    assert result.batch_id == "redacted"
    assert result.user_id == "redacted"
    assert result.user_username is None
    assert result.user_email is None
    assert result.field_values is None
    assert result.parent_item_id is None


@pytest.mark.parametrize("summary", [False, True])
@pytest.mark.parametrize("viewer,is_admin", [("different_user", False), ("user_123", False), ("admin", True)])
def test_remote_device_label_is_private(sample_session_queue_item, summary, viewer, is_admin):
    item = sample_session_queue_item.model_copy(update={"device": "remote:Alice private LAN"})
    if summary:
        item = SessionQueueItemSummary(**item.model_dump())
    visible = sanitize_queue_item_for_user(item, current_user_id=viewer, is_admin=is_admin)
    expected = "remote:Remote" if viewer == "different_user" else "remote:Alice private LAN"
    assert visible.device == expected
    assert item.device == "remote:Alice private LAN"


def test_summary_and_full_item_redact_shared_fields_identically(sample_session_queue_item: SessionQueueItem) -> None:
    """The list summary and the full item are two projections of the same row.

    A field redacted in one and left in the other is leaked anyway, so both must go through the
    same redaction. This pins that they do — it is what fails if a future field is added to one
    sanitization path and forgotten in the other.
    """
    item = sample_session_queue_item.model_copy(update={"device": "cuda:1"})
    summary = SessionQueueItemSummary(**item.model_dump())

    sanitized_item = sanitize_queue_item_for_user(item, current_user_id="different_user", is_admin=False)
    sanitized_summary = sanitize_queue_item_for_user(summary, current_user_id="different_user", is_admin=False)

    shared_fields = set(SessionQueueItemSummary.model_fields) & set(SessionQueueItem.model_fields)
    assert "user_id" in shared_fields  # guards against the intersection silently going empty
    for field in sorted(shared_fields):
        assert getattr(sanitized_summary, field) == getattr(sanitized_item, field), (
            f"'{field}' is redacted differently in the summary than in the full item"
        )
