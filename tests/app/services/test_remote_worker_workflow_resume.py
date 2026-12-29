"""A resumed native workflow must not replay its completed nodes on a remote worker."""

from functools import wraps
from types import SimpleNamespace
from unittest.mock import Mock

from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
from invokeai.app.invocations.math import AddInvocation
from invokeai.app.invocations.remote_worker import worker_pool
from invokeai.app.invocations.remote_worker.remote_nodes import (
    AAARemoteWorkerDispatchInvocation,
    RemoteWorkerDispatchOutput,
)
from invokeai.app.invocations.workflow_return import WorkflowReturnGetInvocation
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy
from tests.app.services import workflow_call_test_utils as utils
from tests.test_nodes import create_edge


def test_resumed_parent_never_replays_side_effect_before_workflow_call(monkeypatch):
    queue = utils._DummySessionQueue()
    runner, events, _ = utils._build_workflow_runner(monkeypatch, session_queue=queue)
    lifecycle = runner.workflow_call_queue_lifecycle
    url = "http://192.168.1.10:9090"
    worker = worker_pool.WorkerSpec(url, "Remote 1", 1)
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: WorkerDestinationPolicy([url], {}))
    monkeypatch.setattr(
        AAARemoteWorkerDispatchInvocation,
        "invoke",
        wraps(AAARemoteWorkerDispatchInvocation.invoke)(lambda *_: RemoteWorkerDispatchOutput(started=False)),
    )
    # Count the simulated external write made by the node feeding the child call.
    # The native runner actually executes the graph, suspends it, runs the child,
    # and applies the child's return before resuming the parent.
    writes = []
    add = AddInvocation.invoke

    @wraps(add)
    def invoke_add(self, context):
        if context._data.queue_item.item_id == 1:
            writes.append(self.id)
        return add(self, context)

    monkeypatch.setattr(AddInvocation, "invoke", invoke_add)
    graph = Graph()
    graph.add_node(AAARemoteWorkerDispatchInvocation(id="__irw_remote_worker_dispatch__", remote_url=url))
    graph.add_node(AddInvocation(id="source-add", a=2, b=3))
    graph.add_node(CallSavedWorkflowInvocation(id="call-node", workflow_id="workflow-a"))
    graph.add_node(WorkflowReturnGetInvocation(id="get-return", key="result"))
    graph.add_edge(create_edge("source-add", "value", "call-node", "saved_workflow_input::child-add::a"))
    graph.add_edge(create_edge("call-node", "values", "get-return", "values"))
    session = GraphExecutionState(graph=graph)
    parent = SimpleNamespace(
        item_id=1,
        status="in_progress",
        session=session,
        session_id=session.id,
        user_id="user-1",
        queue_id="default",
        batch_id="batch-1",
    )
    queue.add_queue_item(parent)
    lifecycle.run_queue_item(parent)
    assert parent.status == "waiting"
    assert len(writes) == 1
    child = queue.dequeue()
    assert child is not None and child.item_id != parent.item_id
    lifecycle.run_queue_item(child)
    assert parent.status == "pending"
    assert session.workflow_call_history
    assert not session.is_complete()

    # Present the resumed root to the real remote claim logic while a worker is
    # available, before the next local dequeue. It must not attempt a claim.
    monkeypatch.setattr(queue, "get_root_queue_item_priorities", lambda *_: {parent.item_id: 0}, raising=False)
    claim = Mock(side_effect=AssertionError("A resumed primary must not be remotely claimed"))
    monkeypatch.setattr(queue, "transition_queue_item_if_status", claim, raising=False)
    assert not worker_pool._has_eligible_item(runner._services, queue_id="default", user_id="user-1", worker=worker)
    assert (
        worker_pool._claim_for_worker(
            runner._services, queue_id="default", user_id="user-1", worker=worker, excluded=set()
        )
        is None
    )
    claim.assert_not_called()
    lifecycle.run_queue_item(queue.dequeue())
    assert parent.status == "completed"
    assert len(writes) == 1
    assert events.errors == []
