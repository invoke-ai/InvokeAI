"""The batch routes show and change a non-admin's own batches only; admins may read and change every account's."""

import base64
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor
from invokeai.app.services.session_queue.session_queue_common import Batch
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph
from tests.app.routers.conftest import MockApiDependencies, _auth
from tests.fixtures.sqlite_database import sqlite_cursor_of
from tests.test_nodes import PromptTestInvocation


@pytest.fixture
def queue(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, mock_sqlite_database: Database, enable_multiuser: Any
) -> SessionQueue:
    queue = SessionQueue(mock_sqlite_database)
    queue.start(mock_invoker)
    mock_invoker.services.session_queue = queue
    # Never started: the routes only read and set its pause state.
    processor = DefaultSessionProcessor()
    processor._invoker, processor._resume_event = mock_invoker, threading.Event()
    mock_invoker.services.session_processor = processor
    monkeypatch.setattr("invokeai.app.api.routers.session_queue.ApiDependencies", MockApiDependencies(mock_invoker))
    return queue


def _enqueue(client: TestClient, queue: SessionQueue, token: str, origin: str | None = None) -> str:
    user_id = client.get("/api/v1/auth/me", headers=_auth(token)).json()["user_id"]
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt="test"))
    return queue._enqueue_batch("default", Batch(graph=graph, origin=origin), False, user_id).batch.batch_id


def _finish(queue: SessionQueue, status: str = "failed") -> None:
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("UPDATE session_queue SET status = ?, completed_at = '2026-01-01 00:00:00.000'", (status,))


def _batches_of_items(queue: SessionQueue) -> list[str]:
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("SELECT batch_id FROM session_queue ORDER BY batch_id")
        return [row[0] for row in cursor.fetchall()]


def _next(client: TestClient, token: str, owner: str = "me") -> tuple[int, list[str]]:
    response = client.get(
        "/api/v1/queue/default/batches", params={"section": "next", "owner": owner}, headers=_auth(token)
    )
    return response.status_code, [batch["batch_id"] for batch in response.json().get("items", [])]


def test_a_non_admin_lists_only_their_own_batches(
    client: TestClient, queue: SessionQueue, user1_token: str, user2_token: str, admin_token: str
) -> None:
    mine, theirs = _enqueue(client, queue, user1_token), _enqueue(client, queue, user2_token)

    assert _next(client, user1_token) == (200, [mine])
    assert _next(client, user1_token, owner="all")[0] == 403
    assert sorted(_next(client, admin_token, owner="all")[1]) == sorted([mine, theirs])


def test_batch_items_are_their_owners_and_an_admin_picks_one_account_of_a_shared_id(
    client: TestClient, queue: SessionQueue, user1_token: str, user2_token: str, admin_token: str
) -> None:
    batch_id = _enqueue(client, queue, user1_token)
    user1, user2 = (
        client.get("/api/v1/auth/me", headers=_auth(t)).json()["user_id"] for t in (user1_token, user2_token)
    )

    def items(token: str, **params: str) -> tuple[int, list[str]]:
        url = f"/api/v1/queue/default/b/{batch_id}/items"
        response = client.get(url, params={"group": "open", **params}, headers=_auth(token))
        return response.status_code, [item["user_id"] for item in response.json().get("items", [])]

    assert (items(user1_token), items(user2_token)[0], items(admin_token)) == ((200, [user1]), 404, (200, [user1]))
    # A legacy batch of another account under the same id, from before batch ids were unique per queue.
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            """INSERT INTO session_queue (queue_id, session, session_id, batch_id, user_id, status)
            SELECT queue_id, session, 'legacy', batch_id, ?, status FROM session_queue""",
            (user2,),
        )
    assert items(admin_token, user_id=user2) == (200, [user2])
    assert items(user2_token) == (200, [user2])
    assert items(user2_token, user_id=user1)[0] == 404
    assert items(user1_token, cursor="W" * 9000)[0] == 400
    nested = base64.urlsafe_b64encode(b"[" * 5000).decode()
    assert items(user1_token, cursor=nested)[0] == 400


def test_a_non_admin_cannot_move_another_accounts_batch_and_an_admin_can(
    client: TestClient, queue: SessionQueue, user1_token: str, user2_token: str, admin_token: str
) -> None:
    batch_id = _enqueue(client, queue, user1_token)

    def band(token: str) -> tuple[int, Any]:
        response = client.put(f"/api/v1/queue/default/b/{batch_id}/band", json={"band": "last"}, headers=_auth(token))
        return response.status_code, response.json()

    assert band(user2_token)[0] == 404
    assert band(admin_token) == (200, {"batch_id": batch_id, "band": "last", "priority": -1, "updated": 1})


def test_retry_by_selector_without_a_batch_retries_only_the_callers_own_items_even_for_an_admin(
    client: TestClient, queue: SessionQueue, user1_token: str, user2_token: str, admin_token: str
) -> None:
    theirs, mine = _enqueue(client, queue, user1_token), _enqueue(client, queue, admin_token)
    _finish(queue)

    def retry(token: str, **body: Any) -> tuple[int, list[int]]:
        response = client.put("/api/v1/queue/default/retry_by_selector", json=body, headers=_auth(token))
        return response.status_code, response.json().get("retried_item_ids", [])

    status, retried = retry(admin_token)
    assert status == 200 and [queue.get_queue_item(item_id).batch_id for item_id in retried] == [mine]
    assert sorted(_batches_of_items(queue)) == sorted([theirs, mine, mine])
    assert retry(user2_token, batch_id=theirs)[0] == 404
    assert retry(admin_token, batch_id=theirs)[0] == 200
    assert sorted(_batches_of_items(queue)) == sorted([theirs, theirs, mine, mine])


def test_clear_history_for_me_under_a_prefix_leaves_other_prefixes_and_accounts(
    client: TestClient, queue: SessionQueue, user1_token: str, admin_token: str
) -> None:
    pruned = _enqueue(client, queue, admin_token, origin="webv2:p:a:")
    other_project = _enqueue(client, queue, admin_token, origin="webv2:p:b:")
    other_account = _enqueue(client, queue, user1_token, origin="webv2:p:a:")
    _finish(queue, "completed")

    response = client.put(
        "/api/v1/queue/default/prune", params={"origin_prefix": "webv2:p:a:", "owner": "me"}, headers=_auth(admin_token)
    )

    assert response.json() == {"deleted": 1}
    assert pruned not in _batches_of_items(queue)
    assert sorted(_batches_of_items(queue)) == sorted([other_project, other_account])


def test_only_an_admin_sets_or_sees_the_pause_after_marker(
    client: TestClient, queue: SessionQueue, user1_token: str, admin_token: str
) -> None:
    batch_id = _enqueue(client, queue, admin_token)
    url = "/api/v1/queue/default/processor/pause_after"

    assert client.put(url, json={"batch_id": batch_id}, headers=_auth(user1_token)).status_code == 403
    set_by_admin = client.put(url, json={"batch_id": batch_id}, headers=_auth(admin_token))
    assert set_by_admin.json()["pause_after_batch_id"] == batch_id

    def marker(token: str) -> Any:
        status = client.get("/api/v1/queue/default/status", headers=_auth(token)).json()
        return status["processor"]["pause_after_batch_id"]

    assert (marker(user1_token), marker(admin_token)) == (None, batch_id)
    listed = client.get("/api/v1/queue/default/batches", params={"section": "next"}, headers=_auth(admin_token))
    assert [batch["pause_after"] for batch in listed.json()["items"]] == [True]


@pytest.mark.parametrize("route", ["cancel_all", "cancel_all_except_current"])
def test_an_admins_cancel_for_me_leaves_other_accounts_items(
    client: TestClient, queue: SessionQueue, user1_token: str, admin_token: str, route: str
) -> None:
    mine, theirs = _enqueue(client, queue, admin_token), _enqueue(client, queue, user1_token)

    response = client.put(f"/api/v1/queue/default/{route}", params={"owner": "me"}, headers=_auth(admin_token))

    assert response.status_code == 200
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("SELECT batch_id, status FROM session_queue")
        assert sorted(tuple(row) for row in cursor.fetchall()) == sorted([(mine, "canceled"), (theirs, "pending")])


def test_retry_by_selector_leaves_out_excluded_origin_prefixes_and_bounds_them(
    client: TestClient, queue: SessionQueue, user1_token: str
) -> None:
    _enqueue(client, queue, user1_token, origin="webv2:util:upscale")
    _enqueue(client, queue, user1_token, origin="WEBV2:UTIL:upscale")
    kept, plain = _enqueue(client, queue, user1_token, origin="webv2:p:a:"), _enqueue(client, queue, user1_token)
    _finish(queue)

    def retry(prefixes: list[str]) -> Any:
        body = {"except_origin_prefixes": prefixes}
        return client.put("/api/v1/queue/default/retry_by_selector", json=body, headers=_auth(user1_token))

    retried = retry(["webv2:util:"]).json()["retried_item_ids"]
    assert sorted(queue.get_queue_item(item_id).batch_id for item_id in retried) == sorted([kept, plain])
    assert [retry(bad).status_code for bad in (["a"] * 9, [""], ["a" * 129])] == [422, 422, 422]
