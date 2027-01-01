from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_queue.session_queue_common import (
    Batch,
    EnqueueBatchReceipt,
    EnqueueIdempotencyConflictError,
    EnqueueProjectNotFoundError,
    EnqueueReceiptLimitError,
)
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.graph import Graph

RECEIPT_ROUTE = "/api/v1/queue/default/enqueue_batch/receipt"
ACKNOWLEDGE_ROUTE = "/api/v1/queue/default/enqueue_batch/acknowledge"
ENQUEUE_ROUTE = "/api/v1/queue/default/enqueue_batch"


@pytest.fixture
def mock_queue_invoker(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    invoker = MagicMock()
    invoker.services.configuration.multiuser = False
    invoker.services.image_moves.is_maintenance_active.return_value = False
    monkeypatch.setattr(ApiDependencies, "invoker", invoker, raising=False)
    return invoker


def test_get_enqueue_receipt_returns_the_authenticated_owners_result(mock_queue_invoker: MagicMock) -> None:
    mock_queue_invoker.services.session_queue.get_enqueue_receipt.return_value = EnqueueBatchReceipt(
        batch_id="batch-1", enqueued=2, item_ids=[10, 11], requested=2
    )

    response = TestClient(app).get(RECEIPT_ROUTE, params={"idempotency_key": "webv2:project:item"})

    assert response.status_code == 200
    assert response.json() == {"batch_id": "batch-1", "enqueued": 2, "item_ids": [10, 11], "requested": 2}
    mock_queue_invoker.services.session_queue.get_enqueue_receipt.assert_called_once_with(
        queue_id="default", idempotency_key="webv2:project:item", user_id="system"
    )


def test_get_enqueue_receipt_returns_404_when_absent(mock_queue_invoker: MagicMock) -> None:
    mock_queue_invoker.services.session_queue.get_enqueue_receipt.return_value = None

    response = TestClient(app).get(RECEIPT_ROUTE, params={"idempotency_key": "missing"})

    assert response.status_code == 404


@pytest.mark.parametrize("idempotency_key", ["", "x" * 256])
def test_get_enqueue_receipt_validates_the_key_before_storage(
    mock_queue_invoker: MagicMock, idempotency_key: str
) -> None:
    response = TestClient(app).get(RECEIPT_ROUTE, params={"idempotency_key": idempotency_key})

    assert response.status_code == 422
    mock_queue_invoker.services.session_queue.get_enqueue_receipt.assert_not_called()


@pytest.mark.parametrize("idempotency_key", ["", "x" * 256])
def test_acknowledge_enqueue_validates_the_key_before_storage(
    mock_queue_invoker: MagicMock, idempotency_key: str
) -> None:
    response = TestClient(app).post(ACKNOWLEDGE_ROUTE, json={"idempotency_key": idempotency_key})

    assert response.status_code == 422
    mock_queue_invoker.services.session_queue.acknowledge_enqueue.assert_not_called()


def test_enqueue_receipt_capacity_is_a_retryable_http_error(mock_queue_invoker: MagicMock) -> None:
    mock_queue_invoker.services.session_queue.enqueue_batch = AsyncMock(
        side_effect=EnqueueReceiptLimitError("Too many unacknowledged enqueue requests")
    )

    response = TestClient(app).post(
        ENQUEUE_ROUTE,
        json={"batch": Batch(graph=Graph()).model_dump(mode="json"), "prepend": False},
    )

    assert response.status_code == 429


def test_enqueue_idempotency_conflict_is_http_409(mock_queue_invoker: MagicMock) -> None:
    mock_queue_invoker.services.session_queue.enqueue_batch = AsyncMock(
        side_effect=EnqueueIdempotencyConflictError("Idempotency key is already used by another submission")
    )

    response = TestClient(app).post(
        ENQUEUE_ROUTE,
        json={"batch": Batch(graph=Graph()).model_dump(mode="json"), "prepend": False},
    )

    assert response.status_code == 409


def test_project_scoped_enqueue_missing_project_is_404(mock_queue_invoker: MagicMock) -> None:
    mock_queue_invoker.services.session_queue.enqueue_batch = AsyncMock(
        side_effect=EnqueueProjectNotFoundError("project-1")
    )

    response = TestClient(app).post(
        ENQUEUE_ROUTE,
        json={"batch": Batch(graph=Graph(), project_id="project-1").model_dump(mode="json"), "prepend": False},
    )

    assert response.status_code == 404


@pytest.fixture
def branch_queue(mock_queue_invoker: MagicMock, mock_invoker: Invoker) -> SessionQueue:
    queue = SessionQueue(mock_invoker.services.database)
    queue.start(mock_invoker)
    mock_queue_invoker.services.session_queue = queue
    return queue


def _branch_batch(with_workflow: bool) -> dict:
    nodes = {
        "entry": {"id": "entry", "type": "branch", "condition": False},
        "join": {"id": "join", "type": "branch_return"},
        "call": {"id": "call", "type": "call_saved_workflow", "workflow_id": "child"},
    }
    branches = {"entry": {"return_id": "join", "true_members": ["call"], "false_members": []}}
    batch = {"graph": {"nodes": nodes, "edges": [], "branches": branches}}
    if with_workflow:
        batch["workflow"] = {
            "name": "Optional child",
            "author": "",
            "description": "",
            "version": "1.0.0",
            "contact": "",
            "tags": "",
            "notes": "",
            "exposedFields": [],
            "meta": {"version": "3.0.0", "category": "user"},
            "nodes": [{"type": "invocation", "id": key, "data": node} for key, node in nodes.items()],
            "edges": [],
            "branches": branches,
        }
    return batch


@pytest.mark.parametrize("with_workflow", [False, True])
def test_enqueue_structured_branch_keeps_detached_call(
    client: TestClient, branch_queue: SessionQueue, with_workflow: bool
) -> None:
    batch = _branch_batch(with_workflow)
    response = client.post(ENQUEUE_ROUTE, json={"batch": batch})

    assert response.status_code == 200, response.text
    item = branch_queue.get_queue_item(response.json()["item_ids"][0])
    assert item.session.graph.model_dump()["branches"] == batch["graph"]["branches"]
    if with_workflow:
        assert item.workflow is not None
        assert item.workflow.branches == item.session.graph.branches
    else:
        assert item.workflow is None


@pytest.mark.parametrize("with_workflow", [False, True])
def test_enqueue_rejects_missing_structured_branch_ownership_before_insertion(
    client: TestClient, branch_queue: SessionQueue, with_workflow: bool
) -> None:
    batch = _branch_batch(with_workflow)
    if with_workflow:
        # The graph is valid alone, but would run the workflow's detached true member unconditionally.
        batch["graph"]["branches"] = {"entry": {"return_id": "join", "true_members": [], "false_members": []}}
    else:
        del batch["graph"]["branches"]

    response = client.post(ENQUEUE_ROUTE, json={"batch": batch})

    assert response.status_code == 422, response.text
    message = response.json()["detail"][0]["msg"]
    assert ("Branch ownership" if with_workflow else "Unpaired Branch") in message
    assert branch_queue.list_all_queue_items("default") == []


@pytest.mark.parametrize(
    ("node_id", "field", "items"),
    [
        ("join", "true_input", ["bypass"]),
        ("entry", "type", ["boolean"]),
        ("call", "id", ["outside"]),
        ("entry", "condition", [0, 1]),
        ("entry", "condition", [False, 1.0]),
        ("entry", "condition", ["true", "false"]),
    ],
)
def test_enqueue_rejects_invalid_structured_branch_substitutions(
    client: TestClient, branch_queue: SessionQueue, node_id: str, field: str, items: list
) -> None:
    batch = _branch_batch(False)
    batch["data"] = [[{"node_path": node_id, "field_name": field, "items": items}]]

    response = client.post(ENQUEUE_ROUTE, json={"batch": batch})

    assert response.status_code == 422, response.text
    assert f"{node_id}.{field}" in response.json()["detail"][0]["msg"]
    assert branch_queue.list_all_queue_items("default") == []


def test_enqueue_structured_branch_boolean_condition_batch(client: TestClient, branch_queue: SessionQueue) -> None:
    batch = _branch_batch(False)
    batch["data"] = [[{"node_path": "entry", "field_name": "condition", "items": [False, True]}]]

    response = client.post(ENQUEUE_ROUTE, json={"batch": batch})

    assert response.status_code == 200, response.text
    result = response.json()
    conditions = result["batch"]["data"][0][0]["items"]
    assert conditions[0] is False and conditions[1] is True
    first, second = [branch_queue.get_queue_item(item_id) for item_id in result["item_ids"]]
    assert first.session.graph.nodes["entry"].condition is False
    assert second.session.graph.nodes["entry"].condition is True

    summaries = client.post("/api/v1/queue/default/item_summaries_by_ids", json={"item_ids": result["item_ids"]})
    assert summaries.status_code == 200, summaries.text
    off, on = summaries.json()
    assert off["field_values"][0]["value"] is False
    assert on["field_values"][0]["value"] is True


def test_legacy_if_boolean_batch_replays_its_numeric_receipt(client: TestClient, branch_queue: SessionQueue) -> None:
    datum = {"node_path": "choose", "field_name": "condition", "items": [0.0, 1.0]}
    batch = {
        "idempotency_key": "legacy-if-batch",
        "graph": {"id": "legacy-graph", "nodes": {"choose": {"id": "choose", "type": "if"}}},
        "data": [[datum]],
    }
    original = client.post(ENQUEUE_ROUTE, json={"batch": batch})
    assert original.status_code == 200, original.text

    datum["items"] = [False, True]
    replay = client.post(ENQUEUE_ROUTE, json={"batch": batch})

    assert replay.status_code == 200, replay.text
    assert replay.json()["item_ids"] == original.json()["item_ids"]
    assert len(branch_queue.list_all_queue_items("default")) == 2
