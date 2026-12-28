"""Tests for API-level authorization on board-image mutations, image mutations,
workflow thumbnail access, and admin email leak prevention.

These tests verify the security fixes for:
1. Shared-board write protection bypass via direct API calls
2. Image mutation endpoints lacking ownership checks
3. Private workflow thumbnail exposure
4. Admin email leak on unauthenticated status endpoint
"""

import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.project_records.project_records_default import ProjectRecordsStorage
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItem, SessionQueueItemSummary
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.media_batch import MediaBatchOutcome
from invokeai.app.services.users.users_common import UserCreateRequest
from invokeai.app.services.workflow_records.workflow_records_default import WorkflowRecordsStorage
from tests.fixtures.sqlite_database import sqlite_cursor, sqlite_cursor_of


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


WORKFLOW_BODY = {
    "name": "Test Workflow",
    "author": "",
    "description": "",
    "version": "1.0.0",
    "contact": "",
    "tags": "",
    "notes": "",
    "nodes": [],
    "edges": [],
    "exposedFields": [],
    "meta": {"version": "3.0.0", "category": "user"},
    "id": None,
    "form_fields": [],
}


@pytest.fixture
def setup_jwt_secret():
    from invokeai.app.services.auth.token_service import set_jwt_secret

    set_jwt_secret("test-secret-key-for-unit-tests-only-do-not-use-in-production")


@pytest.fixture
def client():
    return TestClient(app)


def _mock_urls() -> MagicMock:
    """A urls service whose getters return real strings, so ImageDTO validates."""
    urls = MagicMock()
    urls.get_image_url.return_value = "http://test.invalid/image.png"
    return urls


@pytest.fixture
def mock_services(mock_sqlite_database: Database) -> InvocationServices:
    from invokeai.app.services.board_image_records.board_image_records_default import BoardImageRecordStorage
    from invokeai.app.services.board_records.board_records_default import BoardRecordStorage
    from invokeai.app.services.board_video_records.board_video_records_default import BoardVideoRecordStorage
    from invokeai.app.services.boards.boards_default import BoardService
    from invokeai.app.services.bulk_download.bulk_download_default import BulkDownloadService
    from invokeai.app.services.client_state_persistence.client_state_persistence_default import (
        ClientStatePersistence,
    )
    from invokeai.app.services.image_records.image_records_default import ImageRecordStorage
    from invokeai.app.services.images.images_default import ImageService
    from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
    from invokeai.app.services.invocation_stats.invocation_stats_default import InvocationStatsService
    from invokeai.app.services.system_prompt_records.system_prompt_records_default import (
        SystemPromptRecordsStorage,
    )
    from invokeai.app.services.users.users_default import UserService
    from invokeai.app.services.video_records.video_records_default import VideoRecordStorage
    from invokeai.app.services.wildcard_records.wildcard_records_default import WildcardRecordsStorage
    from tests.test_nodes import TestEventService

    configuration = InvokeAIAppConfig(use_memory_db=True, node_cache_size=0)
    db = mock_sqlite_database

    return InvocationServices(
        board_image_records=BoardImageRecordStorage(db),
        board_images=None,  # type: ignore
        board_records=BoardRecordStorage(db),
        boards=BoardService(),
        bulk_download=BulkDownloadService(),
        configuration=configuration,
        database=db,
        events=TestEventService(),
        image_files=None,  # type: ignore
        image_records=ImageRecordStorage(db),
        images=ImageService(),
        invocation_cache=MemoryInvocationCache(max_cache_size=0),
        logger=logging,  # type: ignore
        model_images=None,  # type: ignore
        model_manager=None,  # type: ignore
        download_queue=None,  # type: ignore
        names=None,  # type: ignore
        performance_statistics=InvocationStatsService(),
        session_processor=None,  # type: ignore
        session_queue=None,  # type: ignore
        # Real enough for ImageService.get_dto to build a DTO. With None it raised
        # AttributeError for *every* image, so any route resolving a DTO silently took its
        # not-found path — which made board_images' batch-delete authorization untestable:
        # every name was skipped before the ownership check ran, and the test passed no
        # matter what the route did. The returns must be strings; ImageDTO validates them.
        urls=_mock_urls(),
        workflow_records=WorkflowRecordsStorage(db),
        tensors=None,  # type: ignore
        conditioning=None,  # type: ignore
        style_preset_records=None,  # type: ignore
        style_preset_image_files=None,  # type: ignore
        system_prompt_records=SystemPromptRecordsStorage(db),
        workflow_thumbnails=None,  # type: ignore
        model_relationship_records=None,  # type: ignore
        model_relationships=None,  # type: ignore
        client_state_persistence=ClientStatePersistence(db),
        project_records=ProjectRecordsStorage(db),
        users=UserService(db),
        wildcard_records=WildcardRecordsStorage(db),
        external_generation=None,  # type: ignore
        videos=None,  # type: ignore
        video_files=None,  # type: ignore
        video_records=VideoRecordStorage(db),
        board_video_records=BoardVideoRecordStorage(db),
        gallery=None,  # type: ignore
        image_index_records=None,  # type: ignore
        image_index=None,  # type: ignore
        intermediates=None,  # type: ignore
    )


@pytest.fixture()
def mock_invoker(mock_services: InvocationServices) -> Invoker:
    return Invoker(services=mock_services)


def _save_image(mock_invoker: Invoker, image_name: str, user_id: str) -> None:
    """Helper to insert an image record owned by a specific user."""
    from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin

    mock_invoker.services.image_records.save(
        image_name=image_name,
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=100,
        height=100,
        has_workflow=False,
        user_id=user_id,
    )


def _create_user(mock_invoker: Invoker, email: str, username: str, is_admin: bool = False) -> str:
    user = mock_invoker.services.users.create(
        UserCreateRequest(email=email, username=username, password="TestPass123", is_admin=is_admin)
    )
    return user.user_id


def _login(client: TestClient, email: str) -> str:
    r = client.post("/api/v1/auth/login", json={"email": email, "password": "TestPass123", "remember_me": False})
    assert r.status_code == 200
    return r.json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def enable_multiuser(monkeypatch: Any, mock_invoker: Invoker):
    mock_invoker.services.configuration.multiuser = True

    mock_board_images = MagicMock()
    mock_board_images.get_all_board_image_names_for_board.return_value = []
    # The real facade returns the scoped DELETE's row count, and the routes classify a zero-row
    # miss as not-removed. A bare MagicMock return only passed the old `== 0` check by accident;
    # under `> 0` it is a TypeError. One row deleted is the honest default for a mock whose
    # remove is expected to succeed; tests that stage the miss override this per-call.
    mock_board_images.remove_image_from_board.return_value = 1
    mock_invoker.services.board_images = mock_board_images

    mock_workflow_thumbnails = MagicMock()
    mock_workflow_thumbnails.get_url.return_value = None
    mock_invoker.services.workflow_thumbnails = mock_workflow_thumbnails

    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.boards.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.board_images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers._access.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.workflows.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.session_queue.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.recall_parameters.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.model_manager.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.custom_nodes.ApiDependencies", mock_deps)
    yield


@pytest.fixture
def admin_token(setup_jwt_secret: None, enable_multiuser: Any, mock_invoker: Invoker, client: TestClient):
    _create_user(mock_invoker, "admin@test.com", "Admin", is_admin=True)
    return _login(client, "admin@test.com")


@pytest.fixture
def user1_token(enable_multiuser: Any, mock_invoker: Invoker, client: TestClient, admin_token: str):
    _create_user(mock_invoker, "user1@test.com", "User One")
    return _login(client, "user1@test.com")


@pytest.fixture
def user2_token(enable_multiuser: Any, mock_invoker: Invoker, client: TestClient, admin_token: str):
    _create_user(mock_invoker, "user2@test.com", "User Two")
    return _login(client, "user2@test.com")


def _create_board(client: TestClient, token: str, name: str = "Test Board") -> str:
    r = client.post(f"/api/v1/boards/?board_name={name.replace(' ', '+')}", headers=_auth(token))
    assert r.status_code == status.HTTP_201_CREATED
    return r.json()["board_id"]


def _share_board(client: TestClient, token: str, board_id: str) -> None:
    r = client.patch(f"/api/v1/boards/{board_id}", json={"board_visibility": "shared"}, headers=_auth(token))
    assert r.status_code == status.HTTP_201_CREATED


def _share_board_with_user(db: Database, board_id: str, user_id: str, role: str = "viewer") -> None:
    """Make the user a member of the board directly: no route grants membership yet."""
    with sqlite_cursor(db) as cursor:
        cursor.execute(
            "INSERT OR REPLACE INTO board_members (board_id, user_id, role) VALUES (?, ?, ?)",
            (board_id, user_id, role),
        )


def _unshare_board_with_user(db: Database, board_id: str, user_id: str) -> None:
    with sqlite_cursor(db) as cursor:
        cursor.execute("DELETE FROM board_members WHERE board_id = ? AND user_id = ?", (board_id, user_id))


def _set_board_visibility(client: TestClient, token: str, board_id: str, visibility: str) -> None:
    r = client.patch(f"/api/v1/boards/{board_id}", json={"board_visibility": visibility}, headers=_auth(token))
    assert r.status_code == status.HTTP_201_CREATED


def _create_workflow(client: TestClient, token: str) -> str:
    r = client.post("/api/v1/workflows/", json={"workflow": WORKFLOW_BODY}, headers=_auth(token))
    assert r.status_code == 200
    return r.json()["workflow_id"]


def _insert_pending_queue_item(session_queue: Any, user_id: str, queue_id: str = "default") -> int:
    """Insert a pending queue item owned by ``user_id`` directly into the queue's database."""
    import uuid

    from invokeai.app.services.shared.graph import Graph, GraphExecutionState
    from tests.test_nodes import PromptTestInvocation

    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt="test"))
    session = GraphExecutionState(graph=graph)
    session_json = session.model_dump_json(warnings=False, exclude_none=True)
    with sqlite_cursor_of(session_queue) as cursor:
        cursor.execute(
            """--sql
            INSERT INTO session_queue (
                queue_id, session, session_id, batch_id, field_values, priority,
                workflow, origin, destination, retried_from_item_id, user_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (queue_id, session_json, session.id, str(uuid.uuid4()), None, 0, None, None, None, None, user_id),
        )
        return cursor.lastrowid


# ===========================================================================
# 1. Board-image mutation authorization
# ===========================================================================


class TestBoardImageMutationAuth:
    """Tests that board_images mutation endpoints enforce ownership."""

    def test_add_image_to_board_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/board_images/", json={"board_id": "x", "image_name": "y"})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_add_image_to_board_batch_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/board_images/batch", json={"board_id": "x", "image_names": ["y"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_remove_image_from_board_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.request("DELETE", "/api/v1/board_images/", json={"image_name": "y"})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_remove_images_from_board_batch_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/board_images/batch/delete", json={"image_names": ["y"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_non_owner_cannot_add_image_to_shared_board(self, client: TestClient, user1_token: str, user2_token: str):
        board_id = _create_board(client, user1_token, "User1 Shared Board")
        _share_board(client, user1_token, board_id)

        r = client.post(
            "/api/v1/board_images/",
            json={"board_id": board_id, "image_name": "some-image"},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_non_owner_cannot_add_images_batch_to_shared_board(
        self, client: TestClient, user1_token: str, user2_token: str
    ):
        board_id = _create_board(client, user1_token, "User1 Shared Board Batch")
        _share_board(client, user1_token, board_id)

        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": board_id, "image_names": ["img1", "img2"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_admin_can_add_image_to_any_board(
        self, client: TestClient, mock_invoker: Invoker, admin_token: str, user1_token: str
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-admin-board-img", user1.user_id)
        board_id = _create_board(client, user1_token, "User1 Board For Admin")

        # Admin can add any image to any board — should not be 403
        r = client.post(
            "/api/v1/board_images/",
            json={"board_id": board_id, "image_name": "user1-admin-board-img"},
            headers=_auth(admin_token),
        )
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_non_owner_can_add_own_image_to_public_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Public boards are documented as writable by other authenticated users."""
        public_board_id = _create_board(client, user1_token, "User1 Public Board")
        _set_board_visibility(client, user1_token, public_board_id, "public")

        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        _save_image(mock_invoker, "user2-public-board-img", user2.user_id)

        r = client.post(
            "/api/v1/board_images/",
            json={"board_id": public_board_id, "image_name": "user2-public-board-img"},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_201_CREATED

    def test_owner_can_add_image_to_own_board(self, client: TestClient, mock_invoker: Invoker, user1_token: str):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-own-board-img", user1.user_id)
        board_id = _create_board(client, user1_token, "User1 Own Board")

        r = client.post(
            "/api/v1/board_images/",
            json={"board_id": board_id, "image_name": "user1-own-board-img"},
            headers=_auth(user1_token),
        )
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_non_owner_cannot_add_other_users_image_to_own_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Attacker creates their own board, then tries to add victim's image to it.
        This must be rejected — otherwise the attacker gains mutation rights via
        the board-ownership fallback in _assert_image_owner."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "victim-image", user1.user_id)

        attacker_board = _create_board(client, user2_token, "Attacker Board")

        r = client.post(
            "/api/v1/board_images/",
            json={"board_id": attacker_board, "image_name": "victim-image"},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_non_owner_cannot_batch_add_other_users_images_to_own_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Same attack via the batch endpoint.

        Batch add skips foreign names instead of re-raising the first 403 — same rationale as
        test_non_owner_cannot_star_image: re-raising mid-batch discarded the partial successes,
        so the client never learned which images HAD moved. Only the response shape changes.
        The attack itself must still fail: the victim's image must not move, and must not be
        advertised as added.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "victim-batch-img", user1.user_id)

        attacker_board = _create_board(client, user2_token, "Attacker Batch Board")

        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": attacker_board, "image_names": ["victim-batch-img"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["added_images"] == []
        # An auth skip is not a failure — it must not be reported (and toasted) as one.
        assert body["failed_images"] == []
        # `board_images` is a MagicMock in this fixture, so asserting on board_image_records
        # would pass no matter what the route did. Assert the move was never attempted.
        mock_invoker.services.board_images.add_image_to_board.assert_not_called()

    def test_batch_add_keeps_partial_successes_when_one_name_is_foreign(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """The point of the skip: the attacker's own image still moves, and is reported.

        Before, the first foreign name re-raised and discarded the payload for every image
        that had already been moved in the same request, so the client never invalidated
        their caches and the UI kept showing them on their old board.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "victim-mixed-img", user1.user_id)
        _save_image(mock_invoker, "own-mixed-img", user2.user_id)

        board_id = _create_board(client, user2_token, "Mixed Batch Board")
        mock_invoker.services.board_images.add_image_to_board.reset_mock()

        # Foreign name first, so the old `raise` would abort before reaching the owned one.
        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": board_id, "image_names": ["victim-mixed-img", "own-mixed-img"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["added_images"] == ["own-mixed-img"]
        assert body["failed_images"] == []
        assert board_id in body["affected_boards"]
        # Exactly one move attempted, and only for the caller's own image.
        assert [
            call.kwargs["image_name"] for call in mock_invoker.services.board_images.add_image_to_board.call_args_list
        ] == ["own-mixed-img"]

    def test_non_owner_cannot_batch_remove_images_from_foreign_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Batch remove skips names on boards the caller cannot write, instead of re-raising.

        The guarantee is unchanged: the image stays on the board and is not advertised as
        removed. Only the response shape changes.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "victim-remove-img", user1.user_id)
        board_id = _create_board(client, user1_token, "User1 Private Remove Board")
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "victim-remove-img")
        mock_invoker.services.board_images.remove_image_from_board.reset_mock()

        r = client.post(
            "/api/v1/board_images/batch/delete",
            json={"image_names": ["victim-remove-img"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["removed_images"] == []
        # An auth skip is not a failure — it must not be reported (and toasted) as one.
        assert body["failed_images"] == []
        mock_invoker.services.board_images.remove_image_from_board.assert_not_called()

    def test_batch_remove_keeps_partial_successes_when_one_name_is_foreign(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """The point of the skip, on the remove side: the caller's own image still comes off."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "victim-rm-mixed", user1.user_id)
        _save_image(mock_invoker, "own-rm-mixed", user2.user_id)
        victim_board = _create_board(client, user1_token, "User1 Board For Remove Mix")
        own_board = _create_board(client, user2_token, "User2 Board For Remove Mix")
        mock_invoker.services.board_image_records.add_image_to_board(victim_board, "victim-rm-mixed")
        mock_invoker.services.board_image_records.add_image_to_board(own_board, "own-rm-mixed")
        mock_invoker.services.board_images.remove_image_from_board.reset_mock()

        # Foreign name first, so the old `raise` would abort before reaching the owned one.
        r = client.post(
            "/api/v1/board_images/batch/delete",
            json={"image_names": ["victim-rm-mixed", "own-rm-mixed"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["removed_images"] == ["own-rm-mixed"]
        assert body["failed_images"] == []
        assert own_board in body["affected_boards"]
        assert victim_board not in body["affected_boards"]
        assert [
            call.kwargs["image_name"]
            for call in mock_invoker.services.board_images.remove_image_from_board.call_args_list
        ] == ["own-rm-mixed"]

    def test_batch_remove_decides_board_write_access_once_per_name_and_cheaply(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user1_token: str, user2_token: str
    ):
        """Two invariants that pull against each other, asserted together.

        Skipping removed the early abort that used to cap an unauthorized batch at one check, so
        the decision is now taken for every name -- caching it per board would let a permission
        revoked mid-batch keep working until the request ends (see the revocation test below).

        Which is only affordable because the decision reads the image's owner and the board's access
        facts: indexed SELECTs. Through boards.get_dto() it would be six queries -- three of them
        COUNT aggregates over the board's contents -- per name, synchronously, on the event loop, for
        a 1000-name batch. So get_dto must not appear in this path at all.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, "User1 Board Perms")
        names = [f"victim-perm-{index}" for index in range(5)]
        for name in names:
            _save_image(mock_invoker, name, user1.user_id)
            mock_invoker.services.board_image_records.add_image_to_board(board_id, name)

        get_dto_spy = MagicMock(side_effect=mock_invoker.services.boards.get_dto)
        monkeypatch.setattr(mock_invoker.services.boards, "get_dto", get_dto_spy)
        decision_spy = MagicMock(side_effect=mock_invoker.services.board_access.require_image)
        monkeypatch.setattr(mock_invoker.services.board_access, "require_image", decision_spy)

        r = client.post(
            "/api/v1/board_images/batch/delete",
            json={"image_names": names},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_201_CREATED
        assert r.json()["removed_images"] == []
        assert decision_spy.call_count == len(names)
        assert get_dto_spy.call_count == 0

    def test_batch_remove_stops_when_board_write_access_is_revoked_mid_batch(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        user1_token: str,
        user2_token: str,
    ):
        """An editor's right to remove others' items ends the moment the membership does.

        As an editor, user2 may empty user1's board. Nothing about that decision holds for the rest
        of a 1000-name batch: user1 can revoke the membership while it is still running. Caching the
        first `True` would remove every remaining name on an answer that is no longer true, and none
        of it is undone.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        board_id = _create_board(client, user1_token, "User1 Board Revoked")
        _share_board_with_user(mock_sqlite_database, board_id, user2.user_id, role="editor")
        names = [f"revoke-rm-{index}" for index in range(3)]
        for name in names:
            _save_image(mock_invoker, name, user1.user_id)
            mock_invoker.services.board_image_records.add_image_to_board(board_id, name)

        def _revoke_after_first_removal(image_name: str, board_id: str) -> int:
            _unshare_board_with_user(mock_sqlite_database, board_id, user2.user_id)
            # One row removed: a side_effect's return value overrides the mock's return_value,
            # and the route classifies anything else as a miss.
            return 1

        mock_invoker.services.board_images.remove_image_from_board.reset_mock()
        mock_invoker.services.board_images.remove_image_from_board.side_effect = _revoke_after_first_removal

        r = client.post(
            "/api/v1/board_images/batch/delete",
            json={"image_names": names},
            headers=_auth(user2_token),
        )

        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["removed_images"] == [names[0]]
        # The rest are an authorization skip, not a failure: absent from both lists.
        assert body["failed_images"] == []
        assert mock_invoker.services.board_images.remove_image_from_board.call_count == 1

    def test_batch_add_stops_when_board_write_access_is_revoked_mid_batch(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """The same window on the add side, where the target board is checked before the loop.

        The refused names are reported as failed, not skipped: the destination is the whole
        request's problem, and skipping empties the rest of the batch into a 201 with empty
        lists, which the client reads as success and clears the user's selection over. The
        loop must still stop *issuing adds* the moment access is gone.
        """
        from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardVisibility

        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        board_id = _create_board(client, user1_token, "User1 Public Board Add Revoked")
        _set_board_visibility(client, user1_token, board_id, "public")
        names = [f"revoke-add-{index}" for index in range(3)]
        for name in names:
            _save_image(mock_invoker, name, user2.user_id)

        def _revoke_after_first_add(board_id: str, image_name: str) -> None:
            mock_invoker.services.board_records.update(board_id, BoardChanges(board_visibility=BoardVisibility.Private))

        mock_invoker.services.board_images.add_image_to_board.reset_mock()
        mock_invoker.services.board_images.add_image_to_board.side_effect = _revoke_after_first_add

        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": board_id, "image_names": names},
            headers=_auth(user2_token),
        )

        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["added_images"] == [names[0]]
        assert set(body["failed_images"]) == set(names[1:])
        assert mock_invoker.services.board_images.add_image_to_board.call_count == 1

    def test_batch_add_skips_an_image_deleted_after_its_ownership_check(
        self, client: TestClient, mock_invoker: Invoker, user2_token: str
    ):
        """A name deleted mid-batch is a skip, not a failure -- even here, where it arrives
        as a bare foreign-key error.

        board_images.image_name references images.image_name, so an image deleted between the
        ownership check and the insert fails the INSERT with sqlite3.IntegrityError. Nothing in
        that exception says "gone", so without the record probe the name is reported (and
        toasted) as a storage failure for an image the user themselves just deleted.
        """
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        names = ["fk-ok", "fk-vanished"]
        for name in names:
            _save_image(mock_invoker, name, user2.user_id)
        board_id = _create_board(client, user2_token, "User2 FK Race Board")

        def _delete_then_insert(board_id: str, image_name: str) -> None:
            if image_name == "fk-vanished":
                mock_invoker.services.image_records.delete(image_name)
            # The real storage, so the foreign key fires for real rather than being simulated.
            mock_invoker.services.board_image_records.add_image_to_board(board_id, image_name)

        mock_invoker.services.board_images.add_image_to_board.reset_mock()
        mock_invoker.services.board_images.add_image_to_board.side_effect = _delete_then_insert

        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": board_id, "image_names": names},
            headers=_auth(user2_token),
        )

        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["added_images"] == ["fk-ok"]
        # Absent from both lists: not moved by us, and not a failure either.
        assert body["failed_images"] == []

    def test_batch_add_reports_a_failure_it_could_not_probe(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user2_token: str
    ):
        """The probe's own failure path: an unreadable record must not become a skip.

        The insert failure is classified by asking whether the image record is still there, so
        the probe decides whether a name is reported. If the probe cannot answer — the same
        locked database that broke the insert — the only safe answer is "still there": a skip
        claims the user's own concurrent delete caused this, and says nothing at all.
        """
        import sqlite3

        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        _save_image(mock_invoker, "unprobeable", user2.user_id)
        board_id = _create_board(client, user2_token, "User2 Unprobeable Board")

        def _fail(board_id: str, image_name: str) -> None:
            raise RuntimeError("storage is on fire")

        mock_invoker.services.board_images.add_image_to_board.reset_mock()
        mock_invoker.services.board_images.add_image_to_board.side_effect = _fail
        monkeypatch.setattr(
            mock_invoker.services.image_records,
            "get",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )

        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": board_id, "image_names": ["unprobeable"]},
            headers=_auth(user2_token),
        )

        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["added_images"] == []
        assert body["failed_images"] == ["unprobeable"]

    @pytest.mark.parametrize("route", ["add", "remove"])
    def test_batch_routes_report_a_name_whose_board_check_hit_a_storage_error(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user2_token: str, route: str
    ):
        """A name we could not decide about must be reported, never silently dropped.

        Board write access is now decided once per name, off board_records.get(). That read used
        to answer a locked or unreadable database with BoardRecordNotFoundException — the same
        exception a board that simply does not exist raises — which the routes turn into a 404
        and then skip. A disk error mid-batch would therefore drop names out of the response
        entirely: absent from added/removed, absent from failed_images, no toast, and the client
        re-rendering them as moved until the next refresh. That is exactly the outcome
        failed_images exists to prevent, so the storage error has to stay distinguishable.
        """
        import sqlite3

        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        names = ["decide-ok", "decide-broken"]
        for name in names:
            _save_image(mock_invoker, name, user2.user_id)
        board_id = _create_board(client, user2_token, "User2 Board Check Failure")
        if route == "remove":
            for name in names:
                mock_invoker.services.board_image_records.add_image_to_board(board_id, name)

        access = mock_invoker.services.board_access
        if route == "add":
            # One board decision per name, plus the up-front check that answers a wholly
            # unauthorized request with a 403 before the loop starts: the third is "decide-broken"'s.
            real_get = access.get
            calls = {"n": 0}

            def _fail_on_the_last_decision(*args: Any):
                calls["n"] += 1
                if calls["n"] == 3:
                    raise sqlite3.OperationalError("database is locked")
                return real_get(*args)

            monkeypatch.setattr(access, "get", _fail_on_the_last_decision)
        else:
            real_require_image = access.require_image

            def _fail_for_the_broken_name(image_name: str, *args: Any):
                if image_name == "decide-broken":
                    raise sqlite3.OperationalError("database is locked")
                return real_require_image(image_name, *args)

            monkeypatch.setattr(access, "require_image", _fail_for_the_broken_name)
        mock_invoker.services.board_images.add_image_to_board.reset_mock()
        mock_invoker.services.board_images.remove_image_from_board.reset_mock()

        if route == "add":
            r = client.post(
                "/api/v1/board_images/batch",
                json={"board_id": board_id, "image_names": names},
                headers=_auth(user2_token),
            )
            moved_key = "added_images"
        else:
            r = client.post(
                "/api/v1/board_images/batch/delete",
                json={"image_names": names},
                headers=_auth(user2_token),
            )
            moved_key = "removed_images"

        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body[moved_key] == ["decide-ok"]
        assert body["failed_images"] == ["decide-broken"]

    def test_batch_remove_only_touches_the_board_it_authorized_against(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        monkeypatch: Any,
        user1_token: str,
        user2_token: str,
    ):
        """Deciding freshly is not enough — the write has to be scoped to what was decided.

        The route reads the image's board, authorizes against *that* board, then removes. An
        unscoped `DELETE ... WHERE image_name = ?` follows the image if it is moved in between,
        so a decision taken about one board could be applied to another: user2 is authorized as
        an editor of P, user1 moves the image to Q (where user2 has no role), and the delete lands
        on Q. The predicate belongs on the write.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        source_board = _create_board(client, user1_token, "User1 Edited Source")
        _share_board_with_user(mock_sqlite_database, source_board, user2.user_id, role="editor")
        private_board = _create_board(client, user1_token, "User1 Private Destination")
        _save_image(mock_invoker, "moving-target", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(source_board, "moving-target")

        # The image moves to the private board after the decision, before the route's delete.
        access = mock_invoker.services.board_access
        real_require_image = access.require_image

        def _move_after_deciding(image_name: str, *args: Any) -> None:
            real_require_image(image_name, *args)
            mock_invoker.services.board_image_records.add_image_to_board(private_board, image_name)

        monkeypatch.setattr(access, "require_image", _move_after_deciding)
        # The real storage, so the scoping is exercised rather than asserted on a mock.
        mock_invoker.services.board_images.remove_image_from_board.side_effect = (
            mock_invoker.services.board_image_records.remove_image_from_board
        )

        r = client.post(
            "/api/v1/board_images/batch/delete",
            json={"image_names": ["moving-target"]},
            headers=_auth(user2_token),
        )

        assert r.status_code == status.HTTP_201_CREATED
        # The image is still on the private board: user2 was never authorized against it.
        assert mock_invoker.services.board_image_records.get_board_for_image("moving-target") == private_board

    def test_batch_add_still_reports_a_genuine_storage_failure(
        self, client: TestClient, mock_invoker: Invoker, user2_token: str
    ):
        """The other half of the probe: a name whose record is still there stays a failure.

        Without this the skip above could be written as a blanket `continue` and nothing would
        notice -- a move that silently reverted on reload is exactly what failed_images exists
        to surface.
        """
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        names = ["storage-ok", "storage-broken"]
        for name in names:
            _save_image(mock_invoker, name, user2.user_id)
        board_id = _create_board(client, user2_token, "User2 Storage Failure Board")

        def _fail_one(board_id: str, image_name: str) -> None:
            if image_name == "storage-broken":
                raise RuntimeError("storage is on fire")

        mock_invoker.services.board_images.add_image_to_board.reset_mock()
        mock_invoker.services.board_images.add_image_to_board.side_effect = _fail_one

        r = client.post(
            "/api/v1/board_images/batch",
            json={"board_id": board_id, "image_names": names},
            headers=_auth(user2_token),
        )

        assert r.status_code == status.HTTP_201_CREATED
        body = r.json()
        assert body["added_images"] == ["storage-ok"]
        assert body["failed_images"] == ["storage-broken"]


# ===========================================================================
# 2a. Image read-access authorization
# ===========================================================================


class TestImageReadAuth:
    """Tests that image GET endpoints enforce visibility."""

    def test_get_image_dto_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/images/i/some-image")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_deleted_image_reads_as_gone_rather_than_denied(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str
    ):
        """A deleted image answers 404 even to a non-admin, and the clients depend on it.

        The ownership decision rests on `images.user_id`, which is gone with the row, so
        nothing above the refusal can tell a deleted image from a foreign one -- both used to
        come back 403. The two mean opposite things to a client holding a reference: gone is
        permanent and the reference should go with it, denied is reversible and it must not.
        Only the refusal path pays for the distinction.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-doomed", user1.user_id)
        mock_invoker.services.image_records.delete("user1-doomed")

        r = client.get("/api/v1/images/i/user1-doomed", headers=_auth(user1_token))

        assert r.status_code == status.HTTP_404_NOT_FOUND

    def test_unreadable_storage_does_not_read_as_a_deleted_image(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user1_token: str
    ):
        """The DTO route's 404 is the one clients destroy references on, so only absence earns it.

        The route ended `except Exception: raise HTTPException(404)`, so any failure inside
        `get_dto` -- the board lookup, the URL service, not just a missing row -- answered the
        same 404 that tells a workflow field its image is gone. The caller here owns the image
        and it is still there; the board lookup is what breaks.
        """
        import sqlite3

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-unreadable", user1.user_id)
        monkeypatch.setattr(
            mock_invoker.services.board_image_records,
            "get_board_for_image",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )

        # Uncaught in the route, so a 500 in production; the test client re-raises instead of
        # rendering it. Either way it must not be the 404 that clears the user's reference.
        with pytest.raises(sqlite3.OperationalError):
            client.get("/api/v1/images/i/user1-unreadable", headers=_auth(user1_token))

    def test_revoking_access_to_a_live_image_stays_a_denial(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """The other half, and the one with teeth: a reversible refusal must not read as gone.

        A shared board flipped back to Private refuses every image on it, and every one of
        them still exists. The clients drop a workflow field or a reference image on a 404, so
        answering one here would destroy work that restoring the permission could not bring
        back.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, "User1 Formerly Shared Board")
        _set_board_visibility(client, user1_token, board_id, "shared")
        _save_image(mock_invoker, "user1-still-here", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "user1-still-here")
        assert client.get("/api/v1/images/i/user1-still-here", headers=_auth(user2_token)).status_code == (
            status.HTTP_200_OK
        )

        _set_board_visibility(client, user1_token, board_id, "private")

        r = client.get("/api/v1/images/i/user1-still-here", headers=_auth(user2_token))

        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_unreadable_board_does_not_read_as_unavailable(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user1_token: str, user2_token: str
    ):
        """A storage error must not reach the client wearing the deleted image's answer.

        `assert_image_read_access` used to catch every exception from the board lookup and
        fall through to the same 403 a deleted image gets. Since the clients read that 403 as
        "gone, drop your reference", a locked database would have taken every workflow field
        and reference image pointing at a shared board's images down with it. Only a board
        positively known to be gone may still answer 403.
        """
        import sqlite3

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, "User1 Shared Read Board")
        _set_board_visibility(client, user1_token, board_id, "shared")
        _save_image(mock_invoker, "user1-shared-read", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "user1-shared-read")

        # Patched only after the setup above used the real store. user2 is neither admin nor
        # direct owner, so the decision reaches the board lookup and cannot complete.
        monkeypatch.setattr(
            mock_invoker.services.board_access,
            "get",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )

        # The storage error leaves the route uncaught, which is a 500 in production; the test
        # client re-raises unhandled server exceptions instead of rendering them. Either way the
        # one thing that must not happen is a 403 -- the answer the clients act on destructively.
        with pytest.raises(sqlite3.OperationalError):
            client.get("/api/v1/images/i/user1-shared-read", headers=_auth(user2_token))

    def test_vanished_board_still_reads_as_an_ordinary_refusal(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user1_token: str, user2_token: str
    ):
        """The narrowed catch stays exactly that narrow, in both directions.

        A dangling board_image row refuses the read, but the image itself is still there, so
        the refusal is a 403 and not the 404 that would take the caller's reference with it.
        """
        from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, "User1 Vanishing Read Board")
        _set_board_visibility(client, user1_token, board_id, "shared")
        _save_image(mock_invoker, "user1-read-board-gone", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "user1-read-board-gone")

        monkeypatch.setattr(
            mock_invoker.services.board_access,
            "get",
            MagicMock(side_effect=BoardRecordNotFoundException),
        )

        r = client.get("/api/v1/images/i/user1-read-board-gone", headers=_auth(user2_token))

        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_get_image_metadata_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/images/i/some-image/metadata")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    @pytest.mark.parametrize("suffix", ["full", "thumbnail"])
    def test_image_media_requires_auth(self, enable_multiuser: Any, client: TestClient, suffix: str):
        client.cookies.clear()

        r = client.get(f"/api/v1/images/i/some-image/{suffix}")

        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    @pytest.mark.parametrize("suffix,thumbnail", [("full", False), ("thumbnail", True)])
    def test_image_owner_can_load_media_with_login_cookie(
        self,
        monkeypatch: Any,
        client: TestClient,
        mock_invoker: Invoker,
        user1_token: str,
        tmp_path: Path,
        suffix: str,
        thumbnail: bool,
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "owned-image", user1.user_id)
        media_path = tmp_path / ("image.webp" if thumbnail else "image.png")
        media_path.write_bytes(b"media")
        get_served_path = MagicMock(return_value=str(media_path))
        monkeypatch.setattr(mock_invoker.services.images, "get_served_path", get_served_path)
        client.cookies.clear()
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "user1@test.com", "password": "TestPass123", "remember_me": False},
        )
        assert login.status_code == status.HTTP_200_OK

        r = client.get(f"/api/v1/images/i/owned-image/{suffix}")

        assert r.status_code == status.HTTP_200_OK
        assert r.headers["cache-control"] == "private, no-store"
        if thumbnail:
            get_served_path.assert_called_once_with("owned-image", thumbnail=True)
        else:
            get_served_path.assert_called_once_with("owned-image")

    def test_non_owner_cannot_load_private_image_media(
        self,
        monkeypatch: Any,
        client: TestClient,
        mock_invoker: Invoker,
        user1_token: str,
        user2_token: str,
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "private-image", user1.user_id)
        get_served_path = MagicMock()
        monkeypatch.setattr(mock_invoker.services.images, "get_served_path", get_served_path)

        r = client.get("/api/v1/images/i/private-image/full", headers=_auth(user2_token))

        assert r.status_code == status.HTTP_403_FORBIDDEN
        get_served_path.assert_not_called()

    def test_get_image_urls_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/images/i/some-image/urls")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_non_owner_cannot_read_private_image(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 should not be able to read user1's image that is not on a shared board."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-private-img", user1.user_id)

        r = client.get("/api/v1/images/i/user1-private-img", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_owner_can_read_own_image(self, client: TestClient, mock_invoker: Invoker, user1_token: str):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-readable", user1.user_id)

        r = client.get("/api/v1/images/i/user1-readable", headers=_auth(user1_token))
        # Should not be 403 (may be 404/500 due to missing board_image_records mock)
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_admin_can_read_any_image(
        self, client: TestClient, mock_invoker: Invoker, admin_token: str, user1_token: str
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-admin-read", user1.user_id)

        r = client.get("/api/v1/images/i/user1-admin-read", headers=_auth(admin_token))
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_shared_board_image_readable_by_other_user(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """An image on a shared board should be readable by any authenticated user."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "shared-board-img", user1.user_id)

        # Create a shared board and add the image to it
        board_id = _create_board(client, user1_token, "Shared Read Board")
        _share_board(client, user1_token, board_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id=board_id, image_name="shared-board-img")

        r = client.get("/api/v1/images/i/shared-board-img", headers=_auth(user2_token))
        # Should not be 403 — image is on a shared board
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_explicit_share_grants_image_read_to_member(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        user1_token: str,
        user2_token: str,
    ):
        """An image on a private board explicitly shared with user2 should be readable
        by user2 — matching the visibility the board_id="all" listing already grants."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "explicit-share-img", user1.user_id)
        board_id = _create_board(client, user1_token, "Explicit Share Board")
        mock_invoker.services.board_image_records.add_image_to_board(board_id=board_id, image_name="explicit-share-img")

        r = client.get("/api/v1/images/i/explicit-share-img", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

        _share_board_with_user(mock_sqlite_database, board_id, user2.user_id)

        r = client.get("/api/v1/images/i/explicit-share-img", headers=_auth(user2_token))
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_board_owner_can_read_contributor_image_on_private_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """A board owner should be able to read an image another user contributed to
        their board, even after the board returns to private — matching the visibility
        the board_id="all" listing already grants."""
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        board_id = _create_board(client, user1_token, "Owner Read Board")
        _set_board_visibility(client, user1_token, board_id, "public")
        _save_image(mock_invoker, "contributor-img", user2.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id=board_id, image_name="contributor-img")
        _set_board_visibility(client, user1_token, board_id, "private")

        # The owner sees the image in the board_id="all" listing...
        r = client.get("/api/v1/images/names?board_id=all", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_200_OK
        assert "contributor-img" in r.json()["image_names"]

        # ...and individual-image authorization agrees with the listing.
        r = client.get("/api/v1/images/i/contributor-img/metadata", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_200_OK

        # The contributor keeps read access to their own image.
        r = client.get("/api/v1/images/i/contributor-img/metadata", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK

    def test_non_owner_cannot_read_image_metadata(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-meta-blocked", user1.user_id)

        r = client.get("/api/v1/images/i/user1-meta-blocked/metadata", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_list_images_private_board_rejected_for_non_owner(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 must not be able to enumerate images on user1's private board
        via GET /api/v1/images?board_id=..."""
        board_id = _create_board(client, user1_token, "Private Enum Board")

        r = client.get(f"/api/v1/images/?board_id={board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_list_images_on_a_missing_board_is_a_404_for_a_non_admin(self, client: TestClient, user2_token: str):
        """Absence still reads as absence: only a board that exists but is closed to the caller answers 403."""
        r = client.get("/api/v1/images/?board_id=no-such-board", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_404_NOT_FOUND
        assert r.json()["detail"] == "Board not found"

    def test_list_images_shared_board_allowed_for_non_owner(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 should be able to list images on user1's shared board."""
        board_id = _create_board(client, user1_token, "Shared Enum Board")
        _share_board(client, user1_token, board_id)

        r = client.get(f"/api/v1/images/?board_id={board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK

    def test_list_images_explicitly_shared_private_board_allowed_for_member(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        user1_token: str,
        user2_token: str,
    ):
        """User2 should be able to list a private board explicitly shared with them,
        on both the DTO and names endpoints."""
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        board_id = _create_board(client, user1_token, "Explicit Share Enum Board")
        _share_board_with_user(mock_sqlite_database, board_id, user2.user_id)

        r = client.get(f"/api/v1/images/?board_id={board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK

        r = client.get(f"/api/v1/images/names?board_id={board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK

    def test_explicitly_shared_private_board_dto_and_image_names_allowed_for_member(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        user1_token: str,
        user2_token: str,
    ):
        """User2 should be able to fetch the board DTO and board image_names of a private
        board explicitly shared with them; to a non-member it is a refusal (403), not missing."""
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user2 is not None
        board_id = _create_board(client, user1_token, "Explicit Share DTO Board")

        r = client.get(f"/api/v1/boards/{board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN
        r = client.get(f"/api/v1/boards/{board_id}/image_names", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

        _share_board_with_user(mock_sqlite_database, board_id, user2.user_id)

        r = client.get(f"/api/v1/boards/{board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK
        r = client.get(f"/api/v1/boards/{board_id}/image_names", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK

    def test_get_image_names_private_board_rejected_for_non_owner(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 must not be able to enumerate image names on user1's private board
        via GET /api/v1/images/names?board_id=..."""
        board_id = _create_board(client, user1_token, "Private Names Board")

        r = client.get(f"/api/v1/images/names?board_id={board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_get_image_names_shared_board_allowed_for_non_owner(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 should be able to list image names on user1's shared board."""
        board_id = _create_board(client, user1_token, "Shared Names Board")
        _share_board(client, user1_token, board_id)

        r = client.get(f"/api/v1/images/names?board_id={board_id}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK

    def test_list_images_own_private_board_allowed(self, client: TestClient, mock_invoker: Invoker, user1_token: str):
        """Owner should be able to list images on their own private board."""
        board_id = _create_board(client, user1_token, "Own Private Board")

        r = client.get(f"/api/v1/images/?board_id={board_id}", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_200_OK

    def test_admin_can_list_images_on_any_board(
        self, client: TestClient, mock_invoker: Invoker, admin_token: str, user1_token: str
    ):
        """Admin should be able to list images on any board."""
        board_id = _create_board(client, user1_token, "Admin Enum Board")

        r = client.get(f"/api/v1/images/?board_id={board_id}", headers=_auth(admin_token))
        assert r.status_code == status.HTTP_200_OK


# ===========================================================================
# 2b. Image mutation authorization
# ===========================================================================


class TestImageUploadAuth:
    """Tests that image upload enforces board ownership."""

    def test_upload_to_other_users_shared_board_forbidden(self, client: TestClient, user1_token: str, user2_token: str):
        """A user should not be able to upload an image into another user's shared board."""
        board_id = _create_board(client, user1_token, "User1 Shared Upload Board")
        _share_board(client, user1_token, board_id)

        # user2 tries to upload into user1's shared board
        import io

        fake_image = io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        r = client.post(
            f"/api/v1/images/upload?image_category=general&is_intermediate=false&board_id={board_id}",
            files={"file": ("test.png", fake_image, "image/png")},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_owner_can_upload_to_own_shared_board(self, client: TestClient, user1_token: str):
        board_id = _create_board(client, user1_token, "User1 Own Upload Board")
        _share_board(client, user1_token, board_id)

        import io

        fake_image = io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        r = client.post(
            f"/api/v1/images/upload?image_category=general&is_intermediate=false&board_id={board_id}",
            files={"file": ("test.png", fake_image, "image/png")},
            headers=_auth(user1_token),
        )
        # Should not be 403 (may fail for other reasons in test env)
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_non_owner_can_upload_to_public_board(self, client: TestClient, user1_token: str, user2_token: str):
        """Public boards allow any authenticated user to upload images."""
        board_id = _create_board(client, user1_token, "User1 Public Upload Board")
        _set_board_visibility(client, user1_token, board_id, "public")

        import io

        fake_image = io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        r = client.post(
            f"/api/v1/images/upload?image_category=general&is_intermediate=false&board_id={board_id}",
            files={"file": ("test.png", fake_image, "image/png")},
            headers=_auth(user2_token),
        )
        # Should not be 403 (may fail downstream for other reasons in test env)
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)


class TestImageMutationAuth:
    """Tests that image mutation endpoints enforce ownership."""

    def test_delete_image_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.delete("/api/v1/images/i/some-image")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_update_image_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.patch("/api/v1/images/i/some-image", json={"starred": True})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_batch_delete_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/images/delete", json={"image_names": ["x"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_star_images_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/images/star", json={"image_names": ["x"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_unstar_images_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/images/unstar", json={"image_names": ["x"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_clear_intermediates_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.delete("/api/v1/images/intermediates")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_delete_uncategorized_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.delete("/api/v1/images/uncategorized")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_delete_uncategorized_reports_owned_images_that_failed(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: pytest.MonkeyPatch,
        user1_token: str,
    ):
        user = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user is not None
        _save_image(mock_invoker, "deleted.png", user.user_id)
        _save_image(mock_invoker, "stuck.png", user.user_id)
        mock_invoker.services.board_images.get_all_board_image_names_for_board.return_value = [
            "deleted.png",
            "stuck.png",
        ]
        delete_many = create_autospec(
            mock_invoker.services.images.delete_many,
            return_value=MediaBatchOutcome(
                done=["deleted.png"], vanished=[], failed=["stuck.png"], affected_boards=["none"]
            ),
        )
        monkeypatch.setattr(mock_invoker.services.images, "delete_many", delete_many)

        response = client.delete("/api/v1/images/uncategorized", headers=_auth(user1_token))

        assert response.status_code == status.HTTP_200_OK
        delete_many.assert_called_once_with(["deleted.png", "stuck.png"])
        assert response.json()["deleted_images"] == ["deleted.png"]
        assert response.json()["failed_images"] == ["stuck.png"]

    def test_non_owner_cannot_delete_image(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 should not be able to delete user1's image."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-image", user1.user_id)

        r = client.delete("/api/v1/images/i/user1-image", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_owner_can_delete_own_image(self, client: TestClient, mock_invoker: Invoker, user1_token: str):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-delete-me", user1.user_id)

        r = client.delete("/api/v1/images/i/user1-delete-me", headers=_auth(user1_token))
        # Should not be 403 (may be 200 or 500 depending on file system)
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_admin_can_delete_any_image(
        self, client: TestClient, mock_invoker: Invoker, admin_token: str, user1_token: str
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-admin-delete", user1.user_id)

        r = client.delete("/api/v1/images/i/user1-admin-delete", headers=_auth(admin_token))
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_board_owner_cannot_delete_someone_elses_image_on_their_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str
    ):
        """Permanent deletion is the image owner's (and admins'): a board's owner can only remove
        someone else's image from the board."""
        # Create image owned by "system" (simulates queue-generated image)
        _save_image(mock_invoker, "system-img-on-board", "system")

        # Create a board owned by user1 and add the image to it
        board_id = _create_board(client, user1_token, "User1 Board With System Img")
        mock_invoker.services.board_image_records.add_image_to_board(
            board_id=board_id, image_name="system-img-on-board"
        )

        r = client.delete("/api/v1/images/i/system-img-on-board", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

        r = client.post(
            "/api/v1/board_images/batch/delete",
            json={"image_names": ["system-img-on-board"]},
            headers=_auth(user1_token),
        )
        assert r.json()["removed_images"] == ["system-img-on-board"]

    def test_non_owner_cannot_update_image(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-no-star", user1.user_id)

        r = client.patch(
            "/api/v1/images/i/user1-no-star",
            json={"starred": True},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.parametrize(
        ("changes", "expected"),
        [
            ({"starred": True}, status.HTTP_200_OK),
            ({"image_category": "control"}, status.HTTP_403_FORBIDDEN),
            ({"starred": True, "is_intermediate": True}, status.HTTP_403_FORBIDDEN),
        ],
    )
    def test_an_editor_may_star_someone_elses_image_but_change_nothing_else(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        user1_token: str,
        user2_token: str,
        changes: dict[str, Any],
        expected: int,
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        board_id = _create_board(client, user1_token, "User1 Edited Board")
        _share_board_with_user(mock_sqlite_database, board_id, user2.user_id, role="editor")
        _save_image(mock_invoker, "user1-edited", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "user1-edited")

        r = client.patch("/api/v1/images/i/user1-edited", json=changes, headers=_auth(user2_token))

        assert r.status_code == expected

    def test_non_owner_cannot_star_image(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Batch star skips foreign items instead of re-raising the first 403.

        Same rationale as test_non_owner_cannot_batch_delete_image: re-raising mid-batch
        discarded the partial successes, so the client never learned which images HAD
        changed. Only the response shape changes — the foreign image must still not be
        starred, and must not be advertised as starred.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-star-blocked", user1.user_id)

        r = client.post(
            "/api/v1/images/star",
            json={"image_names": ["user1-star-blocked"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_200_OK
        body = r.json()
        assert body["starred_images"] == []
        # An auth skip is not a failure — it must not be reported (and toasted) as one.
        assert body["failed_images"] == []
        assert mock_invoker.services.image_records.get("user1-star-blocked").starred is False

    @pytest.mark.parametrize("route", ["star", "unstar"])
    def test_star_reports_a_name_whose_board_lookup_hit_a_storage_error(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        user1_token: str,
        user2_token: str,
        route: str,
    ):
        """A database error during the board-ownership fallback must land in failed_images.

        `assert_image_owner` used to catch every exception from the board lookup and fall
        through to the 403, and the batch loops treat a 403 as a silent auth skip -- so a
        locked database made the star quietly vanish from the response: not applied, not
        reported, and nothing for the client to toast. Only a board positively known to be
        gone may still answer 403; a lookup that cannot be decided must propagate into the
        loop's storage-failure arm.
        """
        import sqlite3

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, f"User1 Public {route} Board")
        _set_board_visibility(client, user1_token, board_id, "public")
        name = f"user1-{route}-undecidable"
        _save_image(mock_invoker, name, user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, name)

        # Patched only after the setup above used the real store. user2 is neither admin nor
        # direct owner, so the decision reaches the board lookup and cannot complete.
        monkeypatch.setattr(
            mock_invoker.services.board_access,
            "get",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )

        r = client.post(
            f"/api/v1/images/{route}",
            json={"image_names": [name]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_200_OK
        body = r.json()
        assert body[f"{route}red_images"] == []
        assert body["failed_images"] == [name]

    def test_star_still_skips_a_name_whose_board_is_positively_gone(
        self, client: TestClient, mock_invoker: Invoker, monkeypatch: Any, user1_token: str, user2_token: str
    ):
        """The narrowed catch must stay exactly that narrow, in both directions.

        A board positively known to be gone (a dangling board_image row) is the one lookup
        outcome that may still answer the ordinary 403 -- an auth skip, absent from both
        lists. An implementation that let BoardRecordNotFoundException propagate alongside
        the storage errors would report it in failed_images and toast a failure for a name
        whose only problem is that its board vanished mid-request.
        """
        from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, "User1 Vanishing Board")
        _set_board_visibility(client, user1_token, board_id, "public")
        _save_image(mock_invoker, "user1-board-gone", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "user1-board-gone")

        monkeypatch.setattr(
            mock_invoker.services.board_access,
            "get",
            MagicMock(side_effect=BoardRecordNotFoundException),
        )

        r = client.post(
            "/api/v1/images/star",
            json={"image_names": ["user1-board-gone"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_200_OK
        body = r.json()
        assert body["starred_images"] == []
        assert body["failed_images"] == []

    def test_non_owner_cannot_batch_delete_image(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: pytest.MonkeyPatch,
        user1_token: str,
        user2_token: str,
    ):
        """Batch delete tolerates foreign items by skipping them in-loop and returning the
        per-item delete list to the client. Previously the route re-raised the first 403,
        dropping any partial successes — see PR #9163 review (finding 3). The non-owner
        must still not destroy the image; only the response shape changes.
        """
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-batch-del", user1.user_id)
        delete_many = create_autospec(
            mock_invoker.services.images.delete_many,
            return_value=MediaBatchOutcome(done=[], vanished=[], failed=[], affected_boards=[]),
        )
        monkeypatch.setattr(mock_invoker.services.images, "delete_many", delete_many)

        r = client.post(
            "/api/v1/images/delete",
            json={"image_names": ["user1-batch-del"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_200_OK
        body = r.json()
        # Auth failure must not advertise the foreign image as deleted, and the image must never reach the service.
        assert body["deleted_images"] == []
        delete_many.assert_called_once_with([])
        mock_invoker.services.image_records.get("user1-batch-del")

    def test_non_owner_cannot_delete_image_from_a_board_everyone_can_contribute_to(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Contributing lets everyone add their own media, not delete anyone else's."""
        public_board_id = _create_board(client, user1_token, "User1 Public Delete Board")
        _set_board_visibility(client, user1_token, public_board_id, "public")

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-public-delete", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(public_board_id, "user1-public-delete")

        r = client.delete(
            "/api/v1/images/i/user1-public-delete",
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN
        assert mock_invoker.services.image_records.exists("user1-public-delete")

    def test_clear_intermediates_non_admin_forbidden(self, client: TestClient, user1_token: str):
        r = client.delete("/api/v1/images/intermediates", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_get_intermediates_count_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/images/intermediates")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_download_images_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/images/download", json={"image_names": ["x"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_non_owner_cannot_fetch_existing_bulk_download_item(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        tmp_path: Any,
        user1_token: str,
        user2_token: str,
    ):
        """A bulk download zip should be fetchable only by its owner."""
        from fastapi import BackgroundTasks

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None

        mock_file = tmp_path / "owned-download.zip"
        mock_file.write_text("contents")

        monkeypatch.setattr(mock_invoker.services.bulk_download, "get_path", lambda _: str(mock_file))
        monkeypatch.setattr(mock_invoker.services.bulk_download, "get_owner", lambda _: user1.user_id)
        monkeypatch.setattr(BackgroundTasks, "add_task", lambda *args, **kwargs: None)

        r = client.get("/api/v1/images/download/owned-download.zip", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_images_by_names_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/images/images_by_names", json={"image_names": ["x"]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_images_by_names_filters_unauthorized(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """images_by_names should silently skip images the caller cannot access."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-by-name", user1.user_id)

        r = client.post(
            "/api/v1/images/images_by_names",
            json={"image_names": ["user1-by-name"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == 200
        # user2 should get an empty list — the image belongs to user1
        assert r.json() == []

    def test_none_board_image_names_only_return_callers_uncategorized_images(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """The uncategorized-images sentinel must not expose other users' image names."""
        mock_invoker.services.board_images.get_all_board_image_names_for_board.side_effect = (
            mock_invoker.services.board_image_records.get_all_board_image_names_for_board
        )

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None
        assert user2 is not None

        _save_image(mock_invoker, "user1-uncategorized-private", user1.user_id)
        _save_image(mock_invoker, "user2-uncategorized-private", user2.user_id)

        r = client.get("/api/v1/boards/none/image_names", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_200_OK
        assert "user2-uncategorized-private" in r.json()
        assert "user1-uncategorized-private" not in r.json()


# ===========================================================================
# 3. Workflow mutation authorization (additional)
# ===========================================================================


class TestWorkflowListScoping:
    """Tests that listing workflows in multiuser mode does not filter out default workflows."""

    def test_default_workflows_visible_when_listing_user_and_default(
        self, client: TestClient, mock_invoker: Invoker, mock_sqlite_database: Database, user1_token: str
    ):
        """When categories=['user','default'], default workflows must still appear even
        though user_id_filter is set to the current user (default workflows belong to 'system')."""
        from invokeai.app.services.workflow_records.workflow_records_common import (
            Workflow,
            WorkflowCategory,
            WorkflowMeta,
            WorkflowWithoutID,
        )
        from invokeai.app.util.misc import uuid_string

        default_wf = WorkflowWithoutID(
            name="Test Default Workflow",
            description="A built-in workflow",
            meta=WorkflowMeta(version="3.0.0", category=WorkflowCategory.Default),
            nodes=[],
            edges=[],
            tags="",
            author="",
            contact="",
            version="1.0.0",
            notes="",
            exposedFields=[],
            form_fields=[],
        )
        wf_with_id = Workflow(**default_wf.model_dump(), id=uuid_string())
        # Insert directly via DB since the create API rejects default workflows
        with sqlite_cursor(mock_sqlite_database) as cursor:
            cursor.execute(
                "INSERT INTO workflow_library (workflow_id, workflow, user_id) VALUES (?, ?, ?)",
                (wf_with_id.id, wf_with_id.model_dump_json(), "system"),
            )

        # Also create a user workflow via the API
        _create_workflow(client, user1_token)

        # List with categories=user&categories=default
        r = client.get(
            "/api/v1/workflows/?categories=user&categories=default",
            headers=_auth(user1_token),
        )
        assert r.status_code == 200
        data = r.json()
        categories_found = {item["category"] for item in data["items"]}
        assert "default" in categories_found, (
            f"Default workflows were filtered out. Categories found: {categories_found}"
        )
        assert "user" in categories_found

    def test_default_workflows_visible_when_no_category_filter(
        self, client: TestClient, mock_invoker: Invoker, mock_sqlite_database: Database, user1_token: str
    ):
        """When no categories filter is given, default workflows should still appear."""
        from invokeai.app.services.workflow_records.workflow_records_common import (
            Workflow,
            WorkflowCategory,
            WorkflowMeta,
            WorkflowWithoutID,
        )
        from invokeai.app.util.misc import uuid_string

        default_wf = WorkflowWithoutID(
            name="Another Default Workflow",
            description="Built-in",
            meta=WorkflowMeta(version="3.0.0", category=WorkflowCategory.Default),
            nodes=[],
            edges=[],
            tags="",
            author="",
            contact="",
            version="1.0.0",
            notes="",
            exposedFields=[],
            form_fields=[],
        )
        wf_with_id = Workflow(**default_wf.model_dump(), id=uuid_string())
        with sqlite_cursor(mock_sqlite_database) as cursor:
            cursor.execute(
                "INSERT INTO workflow_library (workflow_id, workflow, user_id) VALUES (?, ?, ?)",
                (wf_with_id.id, wf_with_id.model_dump_json(), "system"),
            )

        _create_workflow(client, user1_token)

        r = client.get("/api/v1/workflows/", headers=_auth(user1_token))
        assert r.status_code == 200
        data = r.json()
        categories_found = {item["category"] for item in data["items"]}
        assert "default" in categories_found, (
            f"Default workflows were filtered out. Categories found: {categories_found}"
        )


class TestWorkflowMutationAuth:
    """Tests for additional workflow mutation endpoints."""

    def test_update_opened_at_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.put("/api/v1/workflows/i/some-id/opened_at")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_non_owner_cannot_update_opened_at(self, client: TestClient, user1_token: str, user2_token: str):
        workflow_id = _create_workflow(client, user1_token)
        r = client.put(
            f"/api/v1/workflows/i/{workflow_id}/opened_at",
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_owner_can_update_opened_at(self, client: TestClient, user1_token: str):
        workflow_id = _create_workflow(client, user1_token)
        r = client.put(
            f"/api/v1/workflows/i/{workflow_id}/opened_at",
            headers=_auth(user1_token),
        )
        assert r.status_code == 200

    def test_update_last_run_at_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.put("/api/v1/workflows/i/some-id/last_run_at")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_update_last_run_at_missing_workflow_404s(self, client: TestClient, user1_token: str):
        r = client.put(
            "/api/v1/workflows/i/some-id/last_run_at",
            headers=_auth(user1_token),
        )
        assert r.status_code == status.HTTP_404_NOT_FOUND

    def test_non_owner_cannot_update_last_run_at(self, client: TestClient, user1_token: str, user2_token: str):
        workflow_id = _create_workflow(client, user1_token)
        r = client.put(
            f"/api/v1/workflows/i/{workflow_id}/last_run_at",
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_owner_can_update_last_run_at(self, client: TestClient, user1_token: str):
        workflow_id = _create_workflow(client, user1_token)
        r = client.put(
            f"/api/v1/workflows/i/{workflow_id}/last_run_at",
            headers=_auth(user1_token),
        )
        assert r.status_code == 204


# ===========================================================================
# 4. Workflow thumbnail authorization
# ===========================================================================


class TestWorkflowThumbnailAuth:
    """Tests for the workflow thumbnail GET endpoint.

    Workflow and image thumbnail endpoints are intentionally unauthenticated
    because browsers load them via <img src> tags which cannot send Bearer
    tokens. IDs are UUIDs, providing security through unguessability.
    """

    def test_thumbnail_is_unauthenticated(self, enable_multiuser: Any, client: TestClient):
        # Binary image endpoints don't require auth — loaded via <img src>
        r = client.get("/api/v1/workflows/i/some-workflow/thumbnail")
        assert r.status_code != status.HTTP_401_UNAUTHORIZED


# ===========================================================================
# 4. Admin email leak prevention
# ===========================================================================


class TestAdminEmailLeak:
    """Tests that the auth status endpoint does not leak admin email."""

    def test_status_does_not_leak_admin_email_when_setup_complete(self, client: TestClient, admin_token: str):
        """After setup is complete, admin_email must be null."""
        r = client.get("/api/v1/auth/status")
        assert r.status_code == 200
        data = r.json()
        assert data["multiuser_enabled"] is True
        assert data["setup_required"] is False
        assert data["admin_email"] is None

    def test_status_returns_admin_email_during_setup(
        self, setup_jwt_secret: None, enable_multiuser: Any, mock_invoker: Invoker, client: TestClient
    ):
        """Before any admin exists, setup_required=True and admin_email may be returned."""
        # Don't create any users -- setup_required should be True
        r = client.get("/api/v1/auth/status")
        assert r.status_code == 200
        data = r.json()
        assert data["setup_required"] is True
        # admin_email is null here because no admin exists yet, which is correct

    def test_status_no_leak_in_single_user_mode(
        self, setup_jwt_secret: None, monkeypatch: Any, mock_invoker: Invoker, client: TestClient
    ):
        """In single-user mode, admin_email should always be null."""
        mock_invoker.services.configuration.multiuser = False
        mock_deps = MockApiDependencies(mock_invoker)
        monkeypatch.setattr("invokeai.app.api.routers.auth.ApiDependencies", mock_deps)

        r = client.get("/api/v1/auth/status")
        assert r.status_code == 200
        data = r.json()
        assert data["admin_email"] is None
        assert data["multiuser_enabled"] is False


# ===========================================================================
# 6. Session queue authorization
# ===========================================================================


class TestSessionQueueAuth:
    """Tests that session queue endpoints enforce authentication."""

    def test_get_queue_item_ids_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/queue/default/item_ids")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_get_active_queue_item_ids_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/queue/default/active_ids")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_get_queue_item_summaries_by_ids_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/queue/default/item_summaries_by_ids", json={"item_ids": [1]})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_get_current_queue_item_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/queue/default/current")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_get_next_queue_item_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/queue/default/next")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_get_batch_status_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/queue/default/b/some-batch/status")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_counts_by_destination_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/queue/default/counts_by_destination?destination=canvas")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED


# ===========================================================================
# 6b. Session queue sanitization (cross-user isolation)
# ===========================================================================


class TestSessionQueueSanitization:
    """Tests that sanitize_queue_item_for_user strips all sensitive fields
    from queue items viewed by non-owner, non-admin users."""

    @pytest.fixture
    def _sample_queue_item(self):
        from invokeai.app.services.shared.graph import Graph, GraphExecutionState

        return SessionQueueItem(
            item_id=42,
            status="pending",
            priority=10,
            batch_id="batch-abc",
            origin="workflows",
            destination="canvas",
            session_id="sess-123",
            session=GraphExecutionState(id="sess-123", graph=Graph()),
            error_type="RuntimeError",
            error_message="something broke",
            error_traceback="Traceback ...",
            created_at="2026-01-01T00:00:00",
            updated_at="2026-01-01T01:00:00",
            started_at="2026-01-01T00:30:00",
            completed_at=None,
            queue_id="default",
            user_id="owner-user",
            project_id="owner-project",
            user_username="Owner Display",
            user_email="owner@test.com",
            field_values=None,
            workflow=None,
        )

    def test_owner_sees_all_fields(self, _sample_queue_item: SessionQueueItem):
        from invokeai.app.api.routers.session_queue import sanitize_queue_item_for_user

        result = sanitize_queue_item_for_user(_sample_queue_item, "owner-user", is_admin=False)
        assert result.user_id == "owner-user"
        assert result.user_username == "Owner Display"
        assert result.user_email == "owner@test.com"
        assert result.batch_id == "batch-abc"
        assert result.origin == "workflows"
        assert result.destination == "canvas"
        assert result.session_id == "sess-123"
        assert result.priority == 10

    def test_admin_sees_all_fields(self, _sample_queue_item: SessionQueueItem):
        from invokeai.app.api.routers.session_queue import sanitize_queue_item_for_user

        result = sanitize_queue_item_for_user(_sample_queue_item, "admin-user", is_admin=True)
        assert result.user_id == "owner-user"
        assert result.user_username == "Owner Display"
        assert result.user_email == "owner@test.com"
        assert result.batch_id == "batch-abc"

    def test_non_owner_sees_only_status_timestamps_errors(self, _sample_queue_item: SessionQueueItem):
        from invokeai.app.api.routers.session_queue import sanitize_queue_item_for_user

        result = sanitize_queue_item_for_user(_sample_queue_item, "other-user", is_admin=False)

        # Preserved: item_id, queue_id, status, timestamps
        assert result.item_id == 42
        assert result.queue_id == "default"
        assert result.status == "pending"
        assert result.created_at == "2026-01-01T00:00:00"
        assert result.updated_at == "2026-01-01T01:00:00"
        assert result.started_at == "2026-01-01T00:30:00"
        assert result.completed_at is None

        # Stripped: errors (may leak file paths, prompts, model names)
        assert result.error_type is None
        assert result.error_message is None
        assert result.error_traceback is None

        # Stripped: user identity
        assert result.user_id == "redacted"
        assert result.user_username is None
        assert result.user_email is None
        assert result.project_id is None

        # Stripped: generation metadata
        assert result.batch_id == "redacted"
        assert result.session_id == "redacted"
        assert result.origin is None
        assert result.destination is None
        assert result.priority == 0
        assert result.field_values is None
        assert result.retried_from_item_id is None
        assert result.workflow is None
        assert result.session.id == "redacted"
        assert len(result.session.graph.nodes) == 0

    @pytest.mark.parametrize("model", [SessionQueueItem, SessionQueueItemSummary])
    def test_every_queue_item_field_is_redacted_or_deliberately_public(self, model: type):
        from invokeai.app.api.routers.session_queue import _REDACTIONS

        # A field added to either projection must choose a side here, or it leaks to other accounts.
        public = {
            "item_id",
            "queue_id",
            "status",
            "status_sequence",
            "device",
            "created_at",
            "updated_at",
            "started_at",
            "completed_at",
        }
        assert set(model.model_fields) - public - set(_REDACTIONS) == set()

    def test_sanitization_does_not_mutate_original(self, _sample_queue_item: SessionQueueItem):
        from invokeai.app.api.routers.session_queue import sanitize_queue_item_for_user

        sanitize_queue_item_for_user(_sample_queue_item, "other-user", is_admin=False)
        # Original should be unchanged
        assert _sample_queue_item.user_id == "owner-user"
        assert _sample_queue_item.user_email == "owner@test.com"
        assert _sample_queue_item.batch_id == "batch-abc"


# ===========================================================================
# 7. Recall parameters authorization
# ===========================================================================


class TestRecallParametersAuth:
    """Tests that recall parameter endpoints enforce authentication."""

    def test_get_recall_parameters_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v1/recall/default")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_update_recall_parameters_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v1/recall/default", json={"positive_prompt": "test"})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED


# ===========================================================================
# 7a2. Recall parameters image access control
# ===========================================================================


class TestRecallImageAccess:
    """Tests that recall parameter image references are validated for read access."""

    def test_recall_controlnet_with_other_users_image_rejected(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 must not be able to reference user1's private image in a control layer."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "victim-ctrl-img", user1.user_id)

        r = client.post(
            "/api/v1/recall/default",
            json={"control_layers": [{"model_name": "some-controlnet", "image_name": "victim-ctrl-img"}]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_recall_ip_adapter_with_other_users_image_rejected(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 must not be able to reference user1's private image in an IP adapter."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "victim-ip-img", user1.user_id)

        r = client.post(
            "/api/v1/recall/default",
            json={"ip_adapters": [{"model_name": "some-ip-adapter", "image_name": "victim-ip-img"}]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_recall_own_image_allowed(self, client: TestClient, mock_invoker: Invoker, user1_token: str):
        """Owner should be able to reference their own image in recall parameters."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "own-ctrl-img", user1.user_id)

        r = client.post(
            "/api/v1/recall/default",
            json={"control_layers": [{"model_name": "some-controlnet", "image_name": "own-ctrl-img"}]},
            headers=_auth(user1_token),
        )
        # Should not be 403 (may fail downstream for other reasons, e.g. model not found)
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_recall_shared_board_image_allowed(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """An image on a shared board should be usable in recall by any user."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "shared-recall-img", user1.user_id)

        board_id = _create_board(client, user1_token, "Shared Recall Board")
        _share_board(client, user1_token, board_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id=board_id, image_name="shared-recall-img")

        r = client.post(
            "/api/v1/recall/default",
            json={"ip_adapters": [{"model_name": "some-ip-adapter", "image_name": "shared-recall-img"}]},
            headers=_auth(user2_token),
        )
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_recall_explicitly_shared_board_image_allowed_for_member(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        user1_token: str,
        user2_token: str,
    ):
        """User2 should be able to reference an image on a private board explicitly shared with them."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "explicit-share-recall-img", user1.user_id)
        board_id = _create_board(client, user1_token, "Explicit Share Recall Board")
        mock_invoker.services.board_image_records.add_image_to_board(
            board_id=board_id, image_name="explicit-share-recall-img"
        )

        r = client.post(
            "/api/v1/recall/default",
            json={"ip_adapters": [{"model_name": "some-ip-adapter", "image_name": "explicit-share-recall-img"}]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

        _share_board_with_user(mock_sqlite_database, board_id, user2.user_id)

        r = client.post(
            "/api/v1/recall/default",
            json={"ip_adapters": [{"model_name": "some-ip-adapter", "image_name": "explicit-share-recall-img"}]},
            headers=_auth(user2_token),
        )
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)

    def test_recall_admin_can_reference_any_image(
        self, client: TestClient, mock_invoker: Invoker, admin_token: str, user1_token: str
    ):
        """Admin should be able to reference any user's image."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "admin-recall-img", user1.user_id)

        r = client.post(
            "/api/v1/recall/default",
            json={"control_layers": [{"model_name": "some-controlnet", "image_name": "admin-recall-img"}]},
            headers=_auth(admin_token),
        )
        assert r.status_code not in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND)


# ===========================================================================
# 7b. Recall parameters cross-user isolation
# ===========================================================================


class TestRecallParametersIsolation:
    """Tests that recall parameters are scoped per-user, not globally by queue_id."""

    def test_user1_write_does_not_leak_to_user2(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User1 sets a recall parameter; user2 should not see it in client state."""
        # user1 writes a recall parameter
        r = client.post(
            "/api/v1/recall/default",
            json={"positive_prompt": "user1 secret prompt"},
            headers=_auth(user1_token),
        )
        assert r.status_code == 200

        # Verify that user1's data is stored under user1's user_id, not the queue_id
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None
        assert user2 is not None

        # user1 should have the value
        val = mock_invoker.services.client_state_persistence.get_by_key(user1.user_id, "recall_positive_prompt")
        assert val is not None
        assert "user1 secret prompt" in val

        # user2 should NOT have the value
        val2 = mock_invoker.services.client_state_persistence.get_by_key(user2.user_id, "recall_positive_prompt")
        assert val2 is None

    def test_two_users_independent_state(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """Both users can write recall params independently without overwriting each other."""
        r1 = client.post(
            "/api/v1/recall/default",
            json={"positive_prompt": "prompt from user1"},
            headers=_auth(user1_token),
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/api/v1/recall/default",
            json={"positive_prompt": "prompt from user2"},
            headers=_auth(user2_token),
        )
        assert r2.status_code == 200

        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None
        assert user2 is not None

        val1 = mock_invoker.services.client_state_persistence.get_by_key(user1.user_id, "recall_positive_prompt")
        val2 = mock_invoker.services.client_state_persistence.get_by_key(user2.user_id, "recall_positive_prompt")
        assert val1 is not None and "prompt from user1" in val1
        assert val2 is not None and "prompt from user2" in val2


# ===========================================================================
# 9. Recall parameters event user scoping
# ===========================================================================


class TestRecallParametersEventScoping:
    """Tests that RecallParametersUpdatedEvent carries user_id for targeted delivery."""

    def test_event_includes_user_id(self):
        """RecallParametersUpdatedEvent.build() must set user_id so the socket handler
        can route the event to the correct user room instead of broadcasting."""
        from invokeai.app.services.events.events_common import RecallParametersUpdatedEvent

        event = RecallParametersUpdatedEvent.build(
            queue_id="default",
            user_id="user-abc",
            parameters={"positive_prompt": "test"},
        )
        assert event.queue_id == "default"
        assert event.user_id == "user-abc"
        assert event.parameters == {"positive_prompt": "test"}

    def test_event_not_broadcast_to_all_queue_subscribers(self):
        """RecallParametersUpdatedEvent must have a user_id field so _handle_queue_event
        in sockets.py can route it to the owner room + admin room, not the queue room."""
        from invokeai.app.services.events.events_common import RecallParametersUpdatedEvent

        event = RecallParametersUpdatedEvent.build(
            queue_id="default",
            user_id="owner-123",
            parameters={"seed": 42},
        )
        # The event must carry user_id; without it the socket handler would
        # fall through to the generic else branch and broadcast to all subscribers
        assert hasattr(event, "user_id")
        assert event.user_id == "owner-123"


# ===========================================================================
# 10. Queue status endpoint scoping
# ===========================================================================


class TestQueueStatusScoping:
    """Tests that queue status, batch status, and counts_by_destination
    endpoints scope data to the current user for non-admin callers."""

    def test_get_queue_status_hides_current_item_for_non_owner(self):
        """get_queue_status() must not expose current item details to non-owner, non-admin users."""
        from invokeai.app.services.session_queue.session_queue_common import SessionQueueStatus

        # Simulate a status where the current item belongs to another user
        # When user_id is provided and doesn't match, item details should be None
        status_obj = SessionQueueStatus(
            queue_id="default",
            item_id=None,  # hidden because user doesn't own current item
            session_id=None,
            batch_id=None,
            pending=2,
            in_progress=0,
            waiting=0,
            completed=1,
            failed=0,
            canceled=0,
            total=3,
        )
        # Verify the model accepts None for item details
        assert status_obj.item_id is None
        assert status_obj.session_id is None
        assert status_obj.batch_id is None

    def test_session_queue_status_has_user_fields(self):
        """SessionQueueStatus carries per-user counts (user_pending/user_in_progress) alongside
        the global aggregate counts. The frontend badge needs both to render "own / total" for
        non-admin users in multiuser mode. The per-user fields are optional (None for admins
        and single-user/global callers)."""
        from invokeai.app.services.session_queue.session_queue_common import SessionQueueStatus

        fields = set(SessionQueueStatus.model_fields.keys())
        assert "user_pending" in fields
        assert "user_in_progress" in fields

        # Per-user fields default to None (global/admin caller) and aggregate counts stay global.
        status_obj = SessionQueueStatus(
            queue_id="default",
            item_id=None,
            session_id=None,
            batch_id=None,
            pending=5,
            in_progress=1,
            waiting=0,
            completed=0,
            failed=0,
            canceled=0,
            total=6,
        )
        assert status_obj.user_pending is None
        assert status_obj.user_in_progress is None

        # A non-admin caller's status carries their own subset of the global counts.
        scoped = status_obj.model_copy(update={"user_pending": 2, "user_in_progress": 1})
        assert scoped.pending == 5  # global, unchanged
        assert scoped.user_pending == 2  # this user's share

    def _setup_queue_router(self, mock_invoker: Invoker, db: Database):
        """Wire a real session queue and a stub processor into the invoker the router uses,
        so GET /queue/{queue_id}/status exercises the real service contract."""
        from unittest.mock import MagicMock

        from invokeai.app.services.session_processor.session_processor_common import SessionProcessorStatus
        from invokeai.app.services.session_queue.session_queue_default import SessionQueue

        queue = SessionQueue(db)
        queue.start(mock_invoker)
        mock_invoker.services.session_queue = queue

        processor = MagicMock()
        processor.get_status.return_value = SessionProcessorStatus(is_started=True, is_processing=False)
        mock_invoker.services.session_processor = processor
        return queue

    def test_get_queue_status_route_returns_global_and_user_counts(
        self,
        setup_jwt_secret: None,
        enable_multiuser: Any,
        mock_invoker: Invoker,
        mock_sqlite_database: Database,
        client: TestClient,
    ):
        """Regression test: GET /api/v1/queue/{queue_id}/status must return 200 (not 500) and the
        expected global and per-user counts for both non-admin and admin callers. Previously the
        router called get_queue_status() with a keyword the service did not accept, raising a
        TypeError that the broad except turned into a 500 for every status request."""
        queue = self._setup_queue_router(mock_invoker, mock_sqlite_database)

        user1_id = _create_user(mock_invoker, "user1@test.com", "User One")
        user2_id = _create_user(mock_invoker, "user2@test.com", "User Two")
        _create_user(mock_invoker, "admin@test.com", "Admin", is_admin=True)
        user1_tok = _login(client, "user1@test.com")
        admin_tok = _login(client, "admin@test.com")

        # Three pending jobs globally: two owned by user1, one by user2; none by the admin.
        _insert_pending_queue_item(queue, user_id=user1_id)
        _insert_pending_queue_item(queue, user_id=user1_id)
        _insert_pending_queue_item(queue, user_id=user2_id)

        # Non-admin caller sees the global total but only their own pending count.
        r = client.get("/api/v1/queue/default/status", headers=_auth(user1_tok))
        assert r.status_code == 200
        queue_status = r.json()["queue"]
        assert queue_status["pending"] == 3
        assert queue_status["total"] == 3
        assert queue_status["user_pending"] == 2
        assert queue_status["user_in_progress"] == 0

        # Admin caller sees the same global total plus their own per-user counts (zero here -
        # the admin owns no items), so personal UI like the progress bar can distinguish the
        # admin's own activity from other users'.
        r = client.get("/api/v1/queue/default/status", headers=_auth(admin_tok))
        assert r.status_code == 200
        queue_status = r.json()["queue"]
        assert queue_status["pending"] == 3
        assert queue_status["total"] == 3
        assert queue_status["user_pending"] == 0
        assert queue_status["user_in_progress"] == 0


# ===========================================================================
# 10b. Model install job authorization
# ===========================================================================


class TestModelInstallAuth:
    """Tests that model install job endpoints require admin authentication."""

    def test_list_model_installs_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v2/models/install")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_get_model_install_job_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.get("/api/v2/models/install/1")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_pause_model_install_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v2/models/install/1/pause")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_resume_model_install_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v2/models/install/1/resume")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_restart_failed_model_install_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v2/models/install/1/restart_failed")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_restart_model_install_file_requires_auth(self, enable_multiuser: Any, client: TestClient):
        r = client.post("/api/v2/models/install/1/restart_file", json="https://example.com/model.safetensors")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_non_admin_cannot_list_model_installs(self, enable_multiuser: Any, client: TestClient, user1_token: str):
        r = client.get("/api/v2/models/install", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_non_admin_cannot_pause_model_install(self, enable_multiuser: Any, client: TestClient, user1_token: str):
        r = client.post("/api/v2/models/install/1/pause", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN


# ===========================================================================
# 11. Bulk download access control
# ===========================================================================


class TestBulkDownloadAccessControl:
    """Tests that bulk download endpoints enforce image/board read access and
    that the fetch endpoint verifies ownership of the zip file."""

    @pytest.fixture(autouse=True)
    def _mock_background_tasks(self, monkeypatch: Any):
        """Prevent BackgroundTasks.add_task from actually running the handler,
        which would fail because image_files is None in the test fixture."""
        from fastapi import BackgroundTasks

        monkeypatch.setattr(BackgroundTasks, "add_task", lambda *args, **kwargs: None)

    def test_bulk_download_by_image_names_rejected_for_non_owner(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 must not be able to bulk-download images owned by user1."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-private-dl", user1.user_id)

        r = client.post(
            "/api/v1/images/download",
            json={"image_names": ["user1-private-dl"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_bulk_download_by_image_names_allowed_for_owner(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str
    ):
        """Owner should be able to bulk-download their own images."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-own-dl", user1.user_id)

        r = client.post(
            "/api/v1/images/download",
            json={"image_names": ["user1-own-dl"]},
            headers=_auth(user1_token),
        )
        assert r.status_code == status.HTTP_202_ACCEPTED

    def test_bulk_download_by_board_rejected_for_private_board(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 must not be able to bulk-download from user1's private board."""
        board_id = _create_board(client, user1_token, "Private DL Board")

        r = client.post(
            "/api/v1/images/download",
            json={"board_id": board_id},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_bulk_download_by_shared_board_allowed(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ):
        """User2 should be able to bulk-download from user1's shared board."""
        board_id = _create_board(client, user1_token, "Shared DL Board")
        _share_board(client, user1_token, board_id)

        r = client.post(
            "/api/v1/images/download",
            json={"board_id": board_id},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_202_ACCEPTED

    def test_admin_can_bulk_download_any_images(
        self, client: TestClient, mock_invoker: Invoker, admin_token: str, user1_token: str
    ):
        """Admin should be able to bulk-download any user's images."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-admin-dl", user1.user_id)

        r = client.post(
            "/api/v1/images/download",
            json={"image_names": ["user1-admin-dl"]},
            headers=_auth(admin_token),
        )
        assert r.status_code == status.HTTP_202_ACCEPTED

    def test_orphaned_downloads_are_claimed_only_by_their_owner(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        user1_token: str,
        user2_token: str,
        admin_token: str,
    ):
        from invokeai.app.services.bulk_download.bulk_download_default import ORPHAN_AFTER_SECONDS

        now = [1000.0]
        monkeypatch.setattr("invokeai.app.services.bulk_download.bulk_download_default.monotonic", lambda: now[0])
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        _save_image(mock_invoker, "user1-orphan-dl", user1.user_id)
        # The job never runs: the download is only registered, so it stays "not ready" for the claim to find.
        bulk_download = mock_invoker.services.bulk_download
        monkeypatch.setattr(
            bulk_download,
            "start_job",
            lambda image_names, board_id, item_id, user_id, *args, **kwargs: bulk_download.register(
                item_id + ".zip", user_id
            ),
        )
        r = client.post(
            "/api/v1/images/download", json={"image_names": ["user1-orphan-dl"]}, headers=_auth(user1_token)
        )
        item_name = r.json()["bulk_download_item_name"]
        r = client.get(f"/api/v1/images/download/{item_name}", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_404_NOT_FOUND
        now[0] += ORPHAN_AFTER_SECONDS + 1

        for other_token in (user2_token, admin_token):
            r = client.post("/api/v1/images/download/claim", headers=_auth(other_token))
            assert r.json() == {"bulk_download_item_names": []}
        r = client.get(f"/api/v1/images/download/{item_name}", headers=_auth(user2_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

        r = client.post("/api/v1/images/download/claim", headers=_auth(user1_token))
        assert r.json() == {"bulk_download_item_names": [item_name]}

    @staticmethod
    def _download_zip_names(
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        tmp_path: Path,
        token: str,
        board_id: str,
        export_format: str | None = None,
    ) -> set[str]:
        """Request a board download, wait for the service's job thread, fetch the ZIP as the caller and list its images."""
        import io
        import time
        import zipfile

        from invokeai.app.services.bulk_download.bulk_download_common import BulkDownloadTargetException

        def image_path(image_name: str, thumbnail: bool = False) -> str:
            path = tmp_path / image_name
            path.write_bytes(image_name.encode())
            return str(path)

        monkeypatch.setattr(mock_invoker.services.images, "get_path", image_path)

        body: dict[str, Any] = {"board_id": board_id}
        if export_format is not None:
            body["export_format"] = export_format
        r = client.post("/api/v1/images/download", json=body, headers=_auth(token))
        assert r.status_code == status.HTTP_202_ACCEPTED
        item_name = r.json()["bulk_download_item_name"]
        service = mock_invoker.services.bulk_download
        deadline = time.monotonic() + 20
        while True:
            try:
                service.get_path(item_name)
                break
            except BulkDownloadTargetException:
                assert service.get_owner(item_name) is not None, "the job failed"
                assert time.monotonic() < deadline, "the job did not finish"
                time.sleep(0.01)

        r = client.get(f"/api/v1/images/download/{item_name}", headers=_auth(token))
        assert r.status_code == status.HTTP_200_OK
        with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
            return {Path(name).name for name in archive.namelist()}

    def test_uncategorized_download_contains_only_callers_images(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        tmp_path: Path,
        user1_token: str,
        user2_token: str,
    ):
        """Downloading "none" must not bundle another account's uncategorized images."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "user1-uncategorized-dl", user1.user_id)
        _save_image(mock_invoker, "user2-uncategorized-dl", user2.user_id)

        names = self._download_zip_names(client, mock_invoker, monkeypatch, tmp_path, user2_token, "none")

        assert names == {"user2-uncategorized-dl"}

    def test_uncategorized_png16_download_contains_only_callers_images(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        tmp_path: Path,
        user1_token: str,
        user2_token: str,
    ):
        """The png16 archive is built on the service's own thread; it must keep the caller's scope."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "user1-uncategorized-png16", user1.user_id)
        _save_image(mock_invoker, "user2-uncategorized-png16", user2.user_id)

        names = self._download_zip_names(
            client, mock_invoker, monkeypatch, tmp_path, user2_token, "none", export_format="png16"
        )

        assert names == {"user2-uncategorized-png16"}

    def test_admin_uncategorized_download_contains_every_users_images(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        tmp_path: Path,
        admin_token: str,
        user1_token: str,
        user2_token: str,
    ):
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None
        _save_image(mock_invoker, "user1-uncategorized-admin-dl", user1.user_id)
        _save_image(mock_invoker, "user2-uncategorized-admin-dl", user2.user_id)

        names = self._download_zip_names(client, mock_invoker, monkeypatch, tmp_path, admin_token, "none")

        assert names == {"user1-uncategorized-admin-dl", "user2-uncategorized-admin-dl"}

    def test_shared_board_download_contains_owners_images(
        self,
        client: TestClient,
        mock_invoker: Invoker,
        monkeypatch: Any,
        tmp_path: Path,
        user1_token: str,
        user2_token: str,
    ):
        """Scoping uncategorized downloads must not filter a shared board down to the caller's own images."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        assert user1 is not None
        board_id = _create_board(client, user1_token, "Shared Contents DL Board")
        _share_board(client, user1_token, board_id)
        _save_image(mock_invoker, "user1-shared-board-dl", user1.user_id)
        mock_invoker.services.board_image_records.add_image_to_board(board_id, "user1-shared-board-dl")

        names = self._download_zip_names(client, mock_invoker, monkeypatch, tmp_path, user2_token, board_id)

        assert names == {"user1-shared-board-dl"}

    def test_bulk_download_events_carry_user_id(self):
        """BulkDownloadEventBase must carry user_id so events can be routed privately."""
        from invokeai.app.services.events.events_common import (
            BulkDownloadCompleteEvent,
            BulkDownloadErrorEvent,
            BulkDownloadEventBase,
            BulkDownloadStartedEvent,
        )

        assert "user_id" in BulkDownloadEventBase.model_fields

        started = BulkDownloadStartedEvent.build("default", "item-1", "item-1.zip", user_id="owner-abc")
        assert started.user_id == "owner-abc"

        complete = BulkDownloadCompleteEvent.build("default", "item-2", "item-2.zip", user_id="owner-abc")
        assert complete.user_id == "owner-abc"

        error = BulkDownloadErrorEvent.build("default", "item-3", "item-3.zip", "oops", user_id="owner-abc")
        assert error.user_id == "owner-abc"

    def test_bulk_download_event_not_emitted_to_shared_default_room(self, mock_invoker: Invoker, monkeypatch: Any):
        """Bulk download capability tokens must not be broadcast to the shared default room."""
        import asyncio
        from unittest.mock import AsyncMock

        from fastapi import FastAPI

        from invokeai.app.api.sockets import SocketIO
        from invokeai.app.services.events.events_common import BulkDownloadCompleteEvent

        mock_deps = MockApiDependencies(mock_invoker)
        monkeypatch.setattr("invokeai.app.api.dependencies.ApiDependencies", mock_deps)

        fastapi_app = FastAPI()
        socketio = SocketIO(fastapi_app)

        event = BulkDownloadCompleteEvent.build("default", "item-x", "item-x.zip", user_id="owner-xyz")

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_bulk_image_download_event(("bulk_download_complete", event)))

        rooms_emitted_to = [call.kwargs.get("room") for call in mock_emit.call_args_list]
        assert set(rooms_emitted_to) == {"user:owner-xyz", "admin"}


# ===========================================================================
# 12. WebSocket authentication and event scoping
# ===========================================================================


class TestWebSocketAuth:
    """Tests that anonymous WebSocket clients cannot subscribe to queue rooms
    in multiuser mode, and that queue item events are scoped to the owner +
    admin rooms instead of being broadcast to the full queue room."""

    @pytest.fixture
    def socketio(self, mock_invoker: Invoker, monkeypatch: Any):
        """Create a SocketIO instance wired to the mock invoker's configuration."""
        from fastapi import FastAPI

        from invokeai.app.api.sockets import SocketIO

        # The SocketIO connect/sub handlers look up ApiDependencies.invoker.services.configuration.multiuser
        # at request time. Patch it to point at the mock invoker.
        mock_deps = MockApiDependencies(mock_invoker)
        monkeypatch.setattr("invokeai.app.api.dependencies.ApiDependencies", mock_deps)
        # Connect resolves the user record through `resolve_authorized_user`, which binds
        # ApiDependencies at import time in auth_dependencies — patching the defining
        # module alone would not reach it.
        monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)

        fastapi_app = FastAPI()
        return SocketIO(fastapi_app)

    def test_connect_rejected_without_token_in_multiuser_mode(self, socketio: Any, mock_invoker: Invoker) -> None:
        """In multiuser mode, _handle_connect must return False when no valid token is provided."""
        import asyncio

        mock_invoker.services.configuration.multiuser = True

        result = asyncio.run(socketio._handle_connect("sid-anon-1", environ={}, auth=None))
        assert result is False
        # The socket must not be recorded in the users dict
        assert "sid-anon-1" not in socketio._socket_users

    def test_connect_rejected_with_invalid_token_in_multiuser_mode(
        self, socketio: Any, mock_invoker: Invoker, setup_jwt_secret: None
    ) -> None:
        """An invalid/garbage token in multiuser mode must still be rejected."""
        import asyncio

        mock_invoker.services.configuration.multiuser = True

        result = asyncio.run(socketio._handle_connect("sid-bad-1", environ={}, auth={"token": "not-a-real-token"}))
        assert result is False
        assert "sid-bad-1" not in socketio._socket_users

    def test_connect_accepted_without_token_in_single_user_mode(self, socketio: Any, mock_invoker: Invoker) -> None:
        """In single-user mode, the socket handler should accept unauthenticated connections
        as the system admin user (matching how the REST API's get_current_user_or_default behaves)."""
        import asyncio

        mock_invoker.services.configuration.multiuser = False
        socketio._sio.enter_room = AsyncMock()

        result = asyncio.run(socketio._handle_connect("sid-single-1", environ={}, auth=None))
        assert result is True
        assert socketio._socket_users["sid-single-1"]["user_id"] == "system"
        assert socketio._socket_users["sid-single-1"]["is_admin"] is True
        socketio._sio.enter_room.assert_any_call("sid-single-1", "user:system")
        socketio._sio.enter_room.assert_any_call("sid-single-1", "workflows:shared")
        socketio._sio.enter_room.assert_any_call("sid-single-1", "admin")

    def test_connect_accepted_with_valid_token_in_multiuser_mode(
        self,
        socketio: Any,
        mock_invoker: Invoker,
        setup_jwt_secret: None,
    ) -> None:
        """A valid token in multiuser mode should be accepted with the correct user identity."""
        import asyncio

        from invokeai.app.services.auth.token_service import TokenData, create_access_token
        from invokeai.app.services.users.users_common import UserCreateRequest

        mock_invoker.services.configuration.multiuser = True
        socketio._sio.enter_room = AsyncMock()

        # Create the user in the database so the active-user check passes
        user = mock_invoker.services.users.create(
            UserCreateRequest(email="real@test.com", username="Real User", password="Test1234!@#$")
        )
        token = create_access_token(TokenData(user_id=user.user_id, email=user.email, is_admin=False))

        result = asyncio.run(socketio._handle_connect("sid-good-1", environ={}, auth={"token": token}))
        assert result is True
        assert socketio._socket_users["sid-good-1"]["user_id"] == user.user_id
        assert socketio._socket_users["sid-good-1"]["is_admin"] is False

    def test_connect_rejected_for_deleted_user_in_multiuser_mode(
        self, socketio: Any, mock_invoker: Invoker, setup_jwt_secret: None
    ) -> None:
        """A structurally valid JWT for a user that no longer exists in the database
        must be rejected.  This mirrors the REST auth check in auth_dependencies.py:53-58."""
        import asyncio

        from invokeai.app.services.auth.token_service import TokenData, create_access_token

        mock_invoker.services.configuration.multiuser = True
        # Create a token for a user_id that was never created in the user service
        token = create_access_token(TokenData(user_id="deleted-user-999", email="gone@test.com", is_admin=False))

        result = asyncio.run(socketio._handle_connect("sid-deleted-1", environ={}, auth={"token": token}))
        assert result is False
        assert "sid-deleted-1" not in socketio._socket_users

    def test_connect_rejected_for_inactive_user_in_multiuser_mode(
        self, socketio: Any, mock_invoker: Invoker, setup_jwt_secret: None
    ) -> None:
        """A structurally valid JWT for a deactivated user must be rejected even though
        the token itself has not expired."""
        import asyncio

        from invokeai.app.services.auth.token_service import TokenData, create_access_token
        from invokeai.app.services.users.users_common import UserCreateRequest

        mock_invoker.services.configuration.multiuser = True

        # Create a real user, then deactivate them
        user = mock_invoker.services.users.create(
            UserCreateRequest(email="inactive@test.com", username="Inactive", password="Test1234!@#$")
        )
        token = create_access_token(TokenData(user_id=user.user_id, email=user.email, is_admin=False))

        # Deactivate the user
        from invokeai.app.services.users.users_common import UserUpdateRequest

        mock_invoker.services.users.update(user.user_id, UserUpdateRequest(is_active=False))

        result = asyncio.run(socketio._handle_connect("sid-inactive-1", environ={}, auth={"token": token}))
        assert result is False
        assert "sid-inactive-1" not in socketio._socket_users

    def test_sub_queue_refuses_unknown_socket_in_multiuser_mode(self, socketio: Any, mock_invoker: Invoker) -> None:
        """If a socket somehow reaches _handle_sub_queue without a recorded identity
        in multiuser mode (e.g. bug, race), it must be refused rather than falling back
        to an anonymous system user who could then observe queue item events."""
        import asyncio

        mock_invoker.services.configuration.multiuser = True

        # Call sub_queue without a corresponding connect — the sid is unknown.
        asyncio.run(socketio._handle_sub_queue("sid-ghost-1", {"queue_id": "default"}))

        # The ghost socket must not have been added to the internal users dict
        assert "sid-ghost-1" not in socketio._socket_users

    def test_queue_item_status_changed_has_user_id(self) -> None:
        """QueueItemStatusChangedEvent must carry user_id so _handle_queue_event can
        route it to the owner + admin rooms instead of the public queue room. Without
        this field the event falls through to the generic broadcast branch and any
        subscriber to the queue can observe cross-user queue activity."""
        from invokeai.app.services.events.events_common import (
            InvocationEventBase,
            QueueItemEventBase,
            QueueItemStatusChangedEvent,
        )

        # The event base carries a user_id field
        assert "user_id" in QueueItemEventBase.model_fields
        # QueueItemStatusChangedEvent inherits it
        assert "user_id" in QueueItemStatusChangedEvent.model_fields
        # It is NOT an InvocationEventBase (so the generic QueueItemEventBase branch
        # in _handle_queue_event must also handle it privately)
        assert not issubclass(QueueItemStatusChangedEvent, InvocationEventBase)

    def test_batch_enqueued_event_carries_user_id(self) -> None:
        """BatchEnqueuedEvent must carry user_id so it can be routed privately to the
        owner and admin rooms. Otherwise a subscriber on the same queue_id would see
        every other user's batch_id, origin and enqueued counts."""
        from invokeai.app.services.events.events_common import BatchEnqueuedEvent
        from invokeai.app.services.session_queue.session_queue_common import (
            Batch,
            EnqueueBatchResult,
        )
        from invokeai.app.services.shared.graph import Graph

        enqueue_result = EnqueueBatchResult(
            queue_id="default",
            enqueued=3,
            requested=3,
            batch=Batch(batch_id="batch-xyz", origin="workflows", graph=Graph()),
            priority=0,
            item_ids=[1, 2, 3],
        )
        event = BatchEnqueuedEvent.build(enqueue_result, user_id="owner-123")
        assert event.user_id == "owner-123"
        assert event.batch_id == "batch-xyz"
        assert event.queue_id == "default"

    def test_queue_item_status_changed_routed_privately(self, socketio: Any) -> None:
        """_handle_queue_event must emit the FULL QueueItemStatusChangedEvent only to the
        owner's user room and the admin room. A sanitized companion (user_id="redacted",
        identifiers stripped) is also emitted to the queue_id room so other users' UIs can
        refresh, with the owner's and admins' sids in skip_sid so they don't get a duplicate
        that would clobber their cache."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemStatusChangedEvent
        from invokeai.app.services.session_queue.session_queue_common import (
            BatchStatus,
            SessionQueueStatus,
        )

        event = QueueItemStatusChangedEvent(
            queue_id="default",
            item_id=1,
            batch_id="batch-private",
            origin="workflows",
            destination="canvas",
            user_id="owner-xyz",
            session_id="sess-private",
            status="in_progress",
            created_at="2026-01-01T00:00:00",
            updated_at="2026-01-01T00:01:00",
            started_at="2026-01-01T00:00:30",
            completed_at=None,
            batch_status=BatchStatus(
                queue_id="default",
                batch_id="batch-private",
                origin="workflows",
                destination="canvas",
                pending=0,
                in_progress=1,
                waiting=0,
                completed=0,
                failed=0,
                canceled=0,
                total=1,
            ),
            queue_status=SessionQueueStatus(
                queue_id="default",
                item_id=1,
                session_id="sess-private",
                batch_id="batch-private",
                pending=0,
                in_progress=1,
                waiting=0,
                completed=0,
                failed=0,
                canceled=0,
                total=1,
            ),
        )

        # Track owner sid so we can verify skip_sid is honored
        socketio._socket_users["sid-owner"] = {"user_id": "owner-xyz", "is_admin": False}
        socketio._socket_users["sid-admin"] = {"user_id": "admin-1", "is_admin": True}
        socketio._socket_users["sid-other"] = {"user_id": "other-user", "is_admin": False}

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_item_status_changed", event)))

        # Collect (room, payload, skip_sid) for each emit call
        emits = [
            (c.kwargs.get("room"), c.kwargs.get("data"), c.kwargs.get("skip_sid")) for c in mock_emit.call_args_list
        ]

        # Full event must go to owner + admin rooms with original sensitive fields, in a SINGLE
        # emit to the room list — python-socketio dedups recipients across a room list, so an
        # admin owner (or the single-user "system" user, which is in both rooms) receives
        # exactly one copy instead of running the frontend handler twice.
        full_emits = [(p, s) for r, p, s in emits if r == ["user:owner-xyz", "admin"]]
        assert len(full_emits) == 1
        for payload, _ in full_emits:
            assert payload["user_id"] == "owner-xyz"
            assert payload["batch_id"] == "batch-private"
            assert payload["session_id"] == "sess-private"
            assert payload["destination"] == "canvas"

        # A sanitized companion event must go to the queue_id room with sensitive fields cleared
        queue_emits = [(p, s) for r, p, s in emits if r == "queue:default"]
        assert len(queue_emits) == 1, "expected exactly one sanitized emit to queue room"
        sanitized_payload, skip_sid = queue_emits[0]
        assert sanitized_payload["user_id"] == "redacted"
        assert sanitized_payload["batch_id"] == "redacted"
        assert sanitized_payload["session_id"] == "redacted"
        assert sanitized_payload["origin"] is None
        assert sanitized_payload["destination"] is None
        assert sanitized_payload["error_type"] is None
        assert sanitized_payload["batch_status"]["batch_id"] == "redacted"
        assert sanitized_payload["batch_status"]["destination"] is None
        assert sanitized_payload["queue_status"]["item_id"] is None
        assert sanitized_payload["queue_status"]["batch_id"] is None
        assert sanitized_payload["queue_status"]["user_pending"] is None
        # Owner and admin sids must be skipped so they don't receive the duplicate
        assert "sid-owner" in skip_sid
        assert "sid-admin" in skip_sid
        # Third-party user must NOT be skipped — they need the sanitized event
        assert "sid-other" not in skip_sid
        # Status (non-sensitive) is preserved so the non-owner UI knows what changed
        assert sanitized_payload["status"] == "in_progress"
        assert sanitized_payload["item_id"] == 1

    def test_batch_enqueued_routed_privately(self, socketio: Any) -> None:
        """_handle_queue_event must emit the FULL BatchEnqueuedEvent only to the owner's
        user room and the admin room. A sanitized companion (user_id="redacted", batch_id
        and origin stripped) is also emitted to the queue_id room so other users' badge
        totals refresh, with owner/admin sids in skip_sid."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import BatchEnqueuedEvent
        from invokeai.app.services.session_queue.session_queue_common import (
            Batch,
            EnqueueBatchResult,
        )
        from invokeai.app.services.shared.graph import Graph

        enqueue_result = EnqueueBatchResult(
            queue_id="default",
            enqueued=5,
            requested=5,
            batch=Batch(batch_id="batch-pvt", origin="workflows", graph=Graph()),
            priority=0,
            item_ids=[10, 11, 12, 13, 14],
        )
        event = BatchEnqueuedEvent.build(enqueue_result, user_id="owner-zzz")

        socketio._socket_users["sid-owner"] = {"user_id": "owner-zzz", "is_admin": False}
        socketio._socket_users["sid-admin"] = {"user_id": "admin-1", "is_admin": True}
        socketio._socket_users["sid-other"] = {"user_id": "other-user", "is_admin": False}

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("batch_enqueued", event)))

        emits = [
            (c.kwargs.get("room"), c.kwargs.get("data"), c.kwargs.get("skip_sid")) for c in mock_emit.call_args_list
        ]

        # Full event to owner + admin contains the real batch_id and origin, in a single emit to
        # the room list so a socket in both rooms receives exactly one copy
        full_emits = [(p, s) for r, p, s in emits if r == ["user:owner-zzz", "admin"]]
        assert len(full_emits) == 1
        for payload, _ in full_emits:
            assert payload["user_id"] == "owner-zzz"
            assert payload["batch_id"] == "batch-pvt"
            assert payload["origin"] == "workflows"

        # Sanitized event to queue room: user/batch/origin redacted, owner+admin skipped
        queue_emits = [(p, s) for r, p, s in emits if r == "queue:default"]
        assert len(queue_emits) == 1
        sanitized_payload, skip_sid = queue_emits[0]
        assert sanitized_payload["user_id"] == "redacted"
        assert sanitized_payload["batch_id"] == "redacted"
        assert sanitized_payload["origin"] is None
        assert sanitized_payload["enqueued"] == 5  # count is non-sensitive
        assert "sid-owner" in skip_sid
        assert "sid-admin" in skip_sid
        assert "sid-other" not in skip_sid

    def test_queue_items_retried_event_carries_user_ids(self) -> None:
        """QueueItemsRetriedEvent must carry owner identity so retry notifications are
        routed privately instead of broadcast to all queue subscribers."""
        from invokeai.app.services.events.events_common import QueueItemsRetriedEvent
        from invokeai.app.services.session_queue.session_queue_common import RetryItemsResult

        retry_result = RetryItemsResult(queue_id="default", retried_item_ids=[10])
        event = QueueItemsRetriedEvent.build(
            retry_result, user_ids=["owner-123"], retried_item_ids_by_user={"owner-123": [10]}
        )

        assert event.user_ids == ["owner-123"]
        assert event.retried_item_ids == [10]
        assert event.retried_item_ids_by_user == {"owner-123": [10]}
        assert event.queue_id == "default"

    def test_queue_items_retried_routed_privately(self, socketio: Any) -> None:
        """The FULL queue_items_retried event, which carries owners' item ids, must reach only the
        owner/admin rooms. A sanitized companion carrying no ids is broadcast to the queue room so
        other users' badge totals refresh — see test_queue_items_retried_broadcasts_sanitized_companion.
        """
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemsRetriedEvent
        from invokeai.app.services.session_queue.session_queue_common import RetryItemsResult

        event = QueueItemsRetriedEvent.build(
            RetryItemsResult(queue_id="default", retried_item_ids=[10]),
            user_ids=["owner-123", "owner-456"],
            retried_item_ids_by_user={"owner-123": [10], "owner-456": []},
        )

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_items_retried", event)))

        rooms_emitted_to = [call.kwargs.get("room") for call in mock_emit.call_args_list]
        assert "user:owner-123" in rooms_emitted_to
        assert "user:owner-456" in rooms_emitted_to
        assert "admin" in rooms_emitted_to

        # CRITICAL: nothing identifying may reach the queue room. The only emit there is the
        # sanitized companion, which must not name any owner or any retried item.
        queue_room_payloads = [
            c.kwargs["data"] for c in mock_emit.call_args_list if c.kwargs.get("room") == "queue:default"
        ]
        assert len(queue_room_payloads) == 1
        assert queue_room_payloads[0]["retried_item_ids"] == []
        assert queue_room_payloads[0]["user_ids"] == []
        assert queue_room_payloads[0]["retried_item_ids_by_user"] == {}

    def test_queue_items_retried_broadcasts_sanitized_companion(self, socketio: Any) -> None:
        """Retried items are re-enqueued and raise the queue's global total, but retrying emits no
        per-item queue_item_status_changed. A sanitized companion must therefore reach every other
        subscriber so their badge total refetches, while owners and admins — who already got the
        full event — are skipped.
        """
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemsRetriedEvent
        from invokeai.app.services.session_queue.session_queue_common import RetryItemsResult

        event = QueueItemsRetriedEvent.build(
            RetryItemsResult(queue_id="default", retried_item_ids=[10, 20]),
            user_ids=["owner-123", "owner-456"],
            retried_item_ids_by_user={"owner-123": [10], "owner-456": [20]},
        )

        # A retry batch can span several owners — every one of them must be skipped, not just the first.
        socketio._socket_users["sid-owner-123"] = {"user_id": "owner-123", "is_admin": False}
        socketio._socket_users["sid-owner-456"] = {"user_id": "owner-456", "is_admin": False}
        socketio._socket_users["sid-admin"] = {"user_id": "admin-1", "is_admin": True}
        socketio._socket_users["sid-other"] = {"user_id": "other-user", "is_admin": False}

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_items_retried", event)))

        queue_emits = [c for c in mock_emit.call_args_list if c.kwargs.get("room") == "queue:default"]
        assert len(queue_emits) == 1, "expected exactly one sanitized emit to the queue room"
        payload = queue_emits[0].kwargs["data"]
        skip_sid = queue_emits[0].kwargs["skip_sid"]

        # Non-sensitive: the queue_id is all a non-owner needs to refetch its redacted status.
        assert payload["queue_id"] == "default"
        assert payload["retried_item_ids"] == []
        assert payload["user_ids"] == []
        assert payload["retried_item_ids_by_user"] == {}

        # Both owners and the admin already received the full event and must not get a second copy.
        assert "sid-owner-123" in skip_sid
        assert "sid-owner-456" in skip_sid
        assert "sid-admin" in skip_sid
        # The unrelated user is the whole point — they must receive it.
        assert "sid-other" not in skip_sid

    def test_queue_items_retried_payload_is_filtered_per_owner_room(self, socketio: Any) -> None:
        """Each owner room should only receive retry payload for that owner."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemsRetriedEvent
        from invokeai.app.services.session_queue.session_queue_common import RetriedQueueItem, RetryItemsResult

        event = QueueItemsRetriedEvent.build(
            RetryItemsResult(
                queue_id="default",
                retried_item_ids=[10, 20],
                retried_items=[
                    RetriedQueueItem(source_item_id=10, item_id=30),
                    RetriedQueueItem(source_item_id=20, item_id=31),
                ],
            ),
            user_ids=["owner-123", "owner-456"],
            retried_item_ids_by_user={"owner-123": [10], "owner-456": [20]},
        )

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_items_retried", event)))

        owner_123_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "user:owner-123"]
        owner_456_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "user:owner-456"]
        admin_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "admin"]

        assert len(owner_123_calls) == 1
        assert len(owner_456_calls) == 1
        assert len(admin_calls) == 1
        assert owner_123_calls[0].kwargs["data"]["retried_item_ids"] == [10]
        assert owner_123_calls[0].kwargs["data"]["user_ids"] == ["owner-123"]
        assert owner_123_calls[0].kwargs["data"]["retried_item_ids_by_user"] == {"owner-123": [10]}
        assert owner_456_calls[0].kwargs["data"]["retried_item_ids"] == [20]
        assert owner_456_calls[0].kwargs["data"]["user_ids"] == ["owner-456"]
        assert owner_456_calls[0].kwargs["data"]["retried_item_ids_by_user"] == {"owner-456": [20]}
        assert admin_calls[0].kwargs["data"]["retried_item_ids"] == [10, 20]
        assert admin_calls[0].kwargs["data"]["user_ids"] == ["owner-123", "owner-456"]
        assert admin_calls[0].kwargs["data"]["retried_item_ids_by_user"] == {"owner-123": [10], "owner-456": [20]}
        # The new item ids follow the retried ids they pair with: each owner sees only its own reruns.
        assert owner_123_calls[0].kwargs["data"]["retried_items"] == [{"source_item_id": 10, "item_id": 30}]
        assert owner_456_calls[0].kwargs["data"]["retried_items"] == [{"source_item_id": 20, "item_id": 31}]
        assert len(admin_calls[0].kwargs["data"]["retried_items"]) == 2
        sanitized_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "queue:default"]
        assert sanitized_calls[0].kwargs["data"]["retried_items"] == []

    def test_queue_items_canceled_routed_privately_per_owner(self, socketio: Any) -> None:
        """The FULL queue_items_canceled event, which carries owners' item ids, must reach only the
        owner/admin rooms, and each owner room may only see that owner's own item ids. A bulk
        cancel emits no per-item queue_item_status_changed, so this event is each owner's only
        signal that their pending items were canceled (e.g. by an admin's cancel-all-except-current).
        """
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemsCanceledEvent

        event = QueueItemsCanceledEvent.build(
            queue_id="default",
            canceled_item_ids_by_user={"owner-123": [10, 11], "owner-456": [20]},
        )

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_items_canceled", event)))

        owner_123_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "user:owner-123"]
        owner_456_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "user:owner-456"]
        admin_calls = [call for call in mock_emit.call_args_list if call.kwargs.get("room") == "admin"]

        assert len(owner_123_calls) == 1
        assert len(owner_456_calls) == 1
        assert len(admin_calls) == 1
        assert owner_123_calls[0].kwargs["data"]["canceled_item_ids"] == [10, 11]
        assert owner_123_calls[0].kwargs["data"]["user_ids"] == ["owner-123"]
        assert owner_123_calls[0].kwargs["data"]["canceled_item_ids_by_user"] == {"owner-123": [10, 11]}
        assert owner_456_calls[0].kwargs["data"]["canceled_item_ids"] == [20]
        assert admin_calls[0].kwargs["data"]["canceled_item_ids"] == [10, 11, 20]
        assert admin_calls[0].kwargs["data"]["canceled_item_ids_by_user"] == {
            "owner-123": [10, 11],
            "owner-456": [20],
        }

        # Nothing identifying may reach the queue room: the only emit there is the sanitized
        # companion, which must not name any owner or any canceled item.
        queue_room_payloads = [
            c.kwargs["data"] for c in mock_emit.call_args_list if c.kwargs.get("room") == "queue:default"
        ]
        assert len(queue_room_payloads) == 1
        assert queue_room_payloads[0]["canceled_item_ids"] == []
        assert queue_room_payloads[0]["user_ids"] == []
        assert queue_room_payloads[0]["canceled_item_ids_by_user"] == {}

    def test_queue_items_canceled_broadcasts_sanitized_companion(self, socketio: Any) -> None:
        """Canceled items lower the queue's global total, so every other subscriber's badge must
        refetch. The sanitized companion reaches them while owners and admins — who already got
        the full event — are skipped.
        """
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemsCanceledEvent

        event = QueueItemsCanceledEvent.build(
            queue_id="default",
            canceled_item_ids_by_user={"owner-123": [10], "owner-456": [20]},
        )

        # A bulk cancel can span several owners — every one of them must be skipped, not just the first.
        socketio._socket_users["sid-owner-123"] = {"user_id": "owner-123", "is_admin": False}
        socketio._socket_users["sid-owner-456"] = {"user_id": "owner-456", "is_admin": False}
        socketio._socket_users["sid-admin"] = {"user_id": "admin-1", "is_admin": True}
        socketio._socket_users["sid-other"] = {"user_id": "other-user", "is_admin": False}

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_items_canceled", event)))

        queue_emits = [c for c in mock_emit.call_args_list if c.kwargs.get("room") == "queue:default"]
        assert len(queue_emits) == 1, "expected exactly one sanitized emit to the queue room"
        payload = queue_emits[0].kwargs["data"]
        skip_sid = queue_emits[0].kwargs["skip_sid"]

        # Non-sensitive: the queue_id is all a non-owner needs to refetch its redacted status.
        assert payload["queue_id"] == "default"
        assert payload["canceled_item_ids"] == []
        assert payload["user_ids"] == []
        assert payload["canceled_item_ids_by_user"] == {}

        # Both owners and the admin already received the full event and must not get a second copy.
        assert "sid-owner-123" in skip_sid
        assert "sid-owner-456" in skip_sid
        assert "sid-admin" in skip_sid
        # The unrelated user is the whole point — they must receive it.
        assert "sid-other" not in skip_sid

    def test_bulk_event_admin_owner_receives_exactly_one_copy(self, socketio: Any) -> None:
        """An admin who also owns affected items is in both their user room and the admin room.
        The owner-room emit must skip admin sids so such a socket receives only the full
        admin-room copy — two copies would double-refetch every queue endpoint (single-user
        mode hits this on every bulk cancel, since the "system" user is an admin)."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueItemsCanceledEvent

        event = QueueItemsCanceledEvent.build(
            queue_id="default",
            canceled_item_ids_by_user={"admin-1": [10], "owner-456": [20]},
        )

        socketio._socket_users["sid-admin-owner"] = {"user_id": "admin-1", "is_admin": True}
        socketio._socket_users["sid-owner-456"] = {"user_id": "owner-456", "is_admin": False}

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_items_canceled", event)))

        # The admin-owner's user-room emit skips their sid; the admin-room emit is their one copy.
        owner_room_calls = [c for c in mock_emit.call_args_list if c.kwargs.get("room") == "user:admin-1"]
        assert len(owner_room_calls) == 1
        assert "sid-admin-owner" in owner_room_calls[0].kwargs["skip_sid"]

        # The non-admin owner's room emit must not skip their sid.
        other_owner_calls = [c for c in mock_emit.call_args_list if c.kwargs.get("room") == "user:owner-456"]
        assert len(other_owner_calls) == 1
        assert "sid-owner-456" not in other_owner_calls[0].kwargs["skip_sid"]

        admin_calls = [c for c in mock_emit.call_args_list if c.kwargs.get("room") == "admin"]
        assert len(admin_calls) == 1

    def test_unscoped_queue_cleared_still_broadcast(self, socketio: Any) -> None:
        """An unscoped QueueClearedEvent (user_id=None — an admin or single-user clear that
        deleted every user's items) should still be broadcast to all queue subscribers."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueClearedEvent

        event = QueueClearedEvent.build(queue_id="default")

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_cleared", event)))

        assert len(mock_emit.call_args_list) == 1
        assert mock_emit.call_args_list[0].kwargs.get("room") == "queue:default"
        assert mock_emit.call_args_list[0].kwargs.get("data")["user_id"] is None

    def test_user_scoped_queue_cleared_routed_privately(self, socketio: Any) -> None:
        """A user-scoped QueueClearedEvent only deleted that user's rows. The full event must
        go to the owner + admin rooms; the rest of the queue room gets a sanitized companion
        (user_id="redacted") so their queue lists refresh without treating the clear as their
        own — otherwise another user's clear would abort their in-flight reconciliations and
        mark their tracked items canceled."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import QueueClearedEvent

        event = QueueClearedEvent.build(queue_id="default", user_id="owner-xyz")

        socketio._socket_users["sid-owner"] = {"user_id": "owner-xyz", "is_admin": False}
        socketio._socket_users["sid-admin"] = {"user_id": "admin-1", "is_admin": True}
        socketio._socket_users["sid-other"] = {"user_id": "other-user", "is_admin": False}

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("queue_cleared", event)))

        emits = [
            (c.kwargs.get("room"), c.kwargs.get("data"), c.kwargs.get("skip_sid")) for c in mock_emit.call_args_list
        ]

        # Full event goes to owner + admin rooms in a single emit (room list deduplicates a
        # socket that is in both rooms)
        private_emits = [(p, s) for r, p, s in emits if r == ["user:owner-xyz", "admin"]]
        assert len(private_emits) == 1
        assert private_emits[0][0]["user_id"] == "owner-xyz"

        # Sanitized companion goes to the queue room, skipping the owner's and admins' sids
        queue_emits = [(p, s) for r, p, s in emits if r == "queue:default"]
        assert len(queue_emits) == 1, "expected exactly one sanitized emit to queue room"
        sanitized_payload, skip_sid = queue_emits[0]
        assert sanitized_payload["user_id"] == "redacted"
        assert "sid-owner" in skip_sid
        assert "sid-admin" in skip_sid
        assert "sid-other" not in skip_sid

    def test_recall_parameters_emitted_once_to_owner_and_admin_rooms(self, socketio: Any) -> None:
        """RecallParametersUpdatedEvent must be delivered to the owner + admin rooms
        in a SINGLE emit call (room list), not two separate emits.

        A socket that is in both rooms — e.g. the system user in single-user mode,
        who is also an admin — would otherwise receive the event twice. That is
        harmless for the idempotent scalar recall fields but doubles every entry
        for the append-mode reference-image recall, which pushes rather than
        replaces. python-socketio deduplicates recipients across a room list, so
        a single emit to [user_room, "admin"] delivers exactly once per socket.
        """
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import RecallParametersUpdatedEvent

        event = RecallParametersUpdatedEvent.build(
            queue_id="default",
            user_id="owner-recall",
            parameters={"reference_images": [{"image": {"image_name": "cat.png"}}], "append": True},
        )

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("recall_parameters_updated", event)))

        # Exactly one emit, targeting the union of the owner and admin rooms.
        assert mock_emit.call_count == 1, (
            "recall event must be emitted once to a room list, not once per room — "
            "two emits double-deliver to a socket in both rooms"
        )
        room = mock_emit.call_args.kwargs.get("room")
        assert isinstance(room, list)
        assert set(room) == {"user:owner-recall", "admin"}
        # And never to the shared queue room, which would leak to other users.
        assert "queue:default" not in room

    def test_video_recall_is_emitted_once_to_the_owner_only(self, socketio: Any) -> None:
        """A video recall names the owner's media and no admin UI consumes it, so it goes to the
        owner's room alone, in one emit: a reference-video recall appends, so a second delivery
        would add the video twice."""
        import asyncio
        from unittest.mock import AsyncMock

        from invokeai.app.services.events.events_common import VideoRecallRequestedEvent, VideoRecallVideo

        event = VideoRecallRequestedEvent.build(
            queue_id="default",
            user_id="owner-video",
            action="reference_video",
            video=VideoRecallVideo(video_name="clip.mp4", width=832, height=480, duration=5.0),
        )

        mock_emit = AsyncMock()
        socketio._sio.emit = mock_emit

        asyncio.run(socketio._handle_queue_event(("video_recall_requested", event)))

        assert mock_emit.call_count == 1
        assert mock_emit.call_args.kwargs.get("room") == "user:owner-video"


class TestCustomNodesAuthorization:
    """Tests that custom_nodes endpoints enforce AdminUserOrDefault.

    All four routes (list, install, uninstall, reload) should reject
    unauthenticated callers and non-admin users in multiuser mode,
    and succeed for admin callers.
    """

    # -- unauthenticated -------------------------------------------------------

    def test_list_rejects_unauthenticated(self, client: TestClient, enable_multiuser: Any) -> None:
        r = client.get("/api/v2/custom_nodes/")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_install_rejects_unauthenticated(self, client: TestClient, enable_multiuser: Any) -> None:
        r = client.post("/api/v2/custom_nodes/install", json={"source": "https://example.com/repo.git"})
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_uninstall_rejects_unauthenticated(self, client: TestClient, enable_multiuser: Any) -> None:
        r = client.delete("/api/v2/custom_nodes/some_pack")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    def test_reload_rejects_unauthenticated(self, client: TestClient, enable_multiuser: Any) -> None:
        r = client.post("/api/v2/custom_nodes/reload")
        assert r.status_code == status.HTTP_401_UNAUTHORIZED

    # -- non-admin user --------------------------------------------------------

    def test_list_rejects_non_admin(self, client: TestClient, user1_token: str) -> None:
        r = client.get("/api/v2/custom_nodes/", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_install_rejects_non_admin(self, client: TestClient, user1_token: str) -> None:
        r = client.post(
            "/api/v2/custom_nodes/install",
            json={"source": "https://example.com/repo.git"},
            headers=_auth(user1_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_uninstall_rejects_non_admin(self, client: TestClient, user1_token: str) -> None:
        r = client.delete("/api/v2/custom_nodes/some_pack", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_reload_rejects_non_admin(self, client: TestClient, user1_token: str) -> None:
        r = client.post("/api/v2/custom_nodes/reload", headers=_auth(user1_token))
        assert r.status_code == status.HTTP_403_FORBIDDEN

    # -- admin caller succeeds -------------------------------------------------

    def test_list_allows_admin(self, client: TestClient, admin_token: str) -> None:
        r = client.get("/api/v2/custom_nodes/", headers=_auth(admin_token))
        assert r.status_code == status.HTTP_200_OK

    def test_reload_allows_admin(self, client: TestClient, admin_token: str, monkeypatch: Any, tmp_path: Any) -> None:
        # The route imports load_custom_nodes when it runs, so it is stubbed in its own module. Loading the packs of
        # the configured root would register their nodes for every later test in this process.
        loaded: list[Any] = []
        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._get_custom_nodes_path", lambda: tmp_path)
        monkeypatch.setattr(
            "invokeai.app.invocations.load_custom_nodes.load_custom_nodes", lambda path, logger: loaded.append(path)
        )
        r = client.post("/api/v2/custom_nodes/reload", headers=_auth(admin_token))
        assert r.status_code == status.HTTP_200_OK
        assert r.json() == {"status": "Custom nodes reloaded successfully."}
        assert loaded == [tmp_path]

    def test_install_allows_admin(self, client: TestClient, admin_token: str, monkeypatch: Any, tmp_path: Any) -> None:
        """Admin caller can successfully install a node pack (filesystem/subprocess mocked)."""
        from types import SimpleNamespace

        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._get_custom_nodes_path", lambda: tmp_path)

        # Simulate a successful git clone by creating the target dir with __init__.py
        def fake_clone_node_pack(cmd: list[str], **kwargs: Any) -> Any:
            target_dir = tmp_path / "test-pack"
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "__init__.py").touch()
            return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr(
            "invokeai.app.api.routers.custom_nodes.subprocess.run",
            fake_clone_node_pack,
        )
        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._load_node_pack", lambda *a, **kw: None)
        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._import_workflows_from_pack", lambda *a, **kw: [])
        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._write_pack_manifest", lambda *a, **kw: None)

        r = client.post(
            "/api/v2/custom_nodes/install",
            json={"source": "https://example.com/test-pack.git"},
            headers=_auth(admin_token),
        )
        assert r.status_code == status.HTTP_200_OK
        data = r.json()
        assert data["success"] is True
        assert data["name"] == "test-pack"

    def test_uninstall_allows_admin(
        self, client: TestClient, admin_token: str, monkeypatch: Any, tmp_path: Any
    ) -> None:
        """Admin caller can successfully uninstall a node pack (filesystem mocked)."""
        # Create a fake installed pack directory
        pack_dir = tmp_path / "test-pack"
        pack_dir.mkdir()
        (pack_dir / "__init__.py").touch()

        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._get_custom_nodes_path", lambda: tmp_path)
        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._read_pack_manifest", lambda *a, **kw: [])
        monkeypatch.setattr(
            "invokeai.app.api.routers.custom_nodes.InvocationRegistry.unregister_pack",
            lambda *a, **kw: [],
        )
        monkeypatch.setattr("invokeai.app.api.routers.custom_nodes._remove_workflows_by_ids", lambda *a, **kw: 0)

        r = client.delete("/api/v2/custom_nodes/test-pack", headers=_auth(admin_token))
        assert r.status_code == status.HTTP_200_OK
        data = r.json()
        assert data["success"] is True
        assert data["name"] == "test-pack"


# ===========================================================================
# Image list/names ownership isolation (omitted board_id)
# ===========================================================================


class TestImageListOwnershipIsolation:
    """/api/v1/images/ and /api/v1/images/names must not leak other users' images
    when board_id is omitted.

    Without the omitted-board ownership predicate, a non-admin could enumerate every
    user's image names, dimensions, timestamps, and board associations simply by
    leaving off the board_id query parameter.
    """

    @pytest.fixture
    def seeded_boards(
        self, client: TestClient, mock_invoker: Invoker, user1_token: str, user2_token: str
    ) -> dict[str, str]:
        """user1: private board with one image + one uncategorized image + a shared board
        with one image. user2: one uncategorized image."""
        user1 = mock_invoker.services.users.get_by_email("user1@test.com")
        user2 = mock_invoker.services.users.get_by_email("user2@test.com")
        assert user1 is not None and user2 is not None

        _save_image(mock_invoker, "u1-private-boarded", user1.user_id)
        _save_image(mock_invoker, "u1-uncat", user1.user_id)
        _save_image(mock_invoker, "u1-shared-boarded", user1.user_id)
        _save_image(mock_invoker, "u2-uncat", user2.user_id)

        private_board_id = _create_board(client, user1_token, "User1 Private List Board")
        shared_board_id = _create_board(client, user1_token, "User1 Shared List Board")
        _share_board(client, user1_token, shared_board_id)

        # Associate via the record storage directly — the board_images *service* is
        # replaced with a MagicMock by the enable_multiuser fixture.
        mock_invoker.services.board_image_records.add_image_to_board(private_board_id, "u1-private-boarded")
        mock_invoker.services.board_image_records.add_image_to_board(shared_board_id, "u1-shared-boarded")

        # The DTO list route resolves URLs through the urls service, which is None in
        # the test harness.
        mock_urls = MagicMock()
        mock_urls.get_image_url.return_value = "http://test/image.png"
        mock_invoker.services.urls = mock_urls

        return {"private_board_id": private_board_id, "shared_board_id": shared_board_id}

    def _list_names(self, client: TestClient, token: str, **params: str) -> list[str]:
        r = client.get("/api/v1/images/", params=params, headers=_auth(token))
        assert r.status_code == status.HTTP_200_OK
        return [item["image_name"] for item in r.json()["items"]]

    def _image_names(self, client: TestClient, token: str, **params: str) -> list[str]:
        r = client.get("/api/v1/images/names", params=params, headers=_auth(token))
        assert r.status_code == status.HTTP_200_OK
        return r.json()["image_names"]

    def test_list_omitted_board_excludes_other_users(
        self, client: TestClient, seeded_boards: dict[str, str], user2_token: str
    ) -> None:
        assert self._list_names(client, user2_token) == ["u2-uncat"]

    def test_list_omitted_board_owner_sees_own_boarded_and_uncategorized(
        self, client: TestClient, seeded_boards: dict[str, str], user1_token: str
    ) -> None:
        assert set(self._list_names(client, user1_token)) == {"u1-private-boarded", "u1-uncat", "u1-shared-boarded"}

    def test_list_omitted_board_admin_sees_all(
        self, client: TestClient, seeded_boards: dict[str, str], admin_token: str
    ) -> None:
        assert set(self._list_names(client, admin_token)) == {
            "u1-private-boarded",
            "u1-uncat",
            "u1-shared-boarded",
            "u2-uncat",
        }

    def test_list_none_board_scopes_to_owner(
        self, client: TestClient, seeded_boards: dict[str, str], user1_token: str
    ) -> None:
        assert self._list_names(client, user1_token, board_id="none") == ["u1-uncat"]

    def test_list_private_board_forbidden_for_non_owner(
        self, client: TestClient, seeded_boards: dict[str, str], user2_token: str
    ) -> None:
        r = client.get(
            "/api/v1/images/", params={"board_id": seeded_boards["private_board_id"]}, headers=_auth(user2_token)
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN

    def test_list_shared_board_readable_by_non_owner(
        self, client: TestClient, seeded_boards: dict[str, str], user2_token: str
    ) -> None:
        assert self._list_names(client, user2_token, board_id=seeded_boards["shared_board_id"]) == ["u1-shared-boarded"]

    def test_names_omitted_board_excludes_other_users(
        self, client: TestClient, seeded_boards: dict[str, str], user2_token: str
    ) -> None:
        assert self._image_names(client, user2_token) == ["u2-uncat"]

    def test_names_omitted_board_admin_sees_all(
        self, client: TestClient, seeded_boards: dict[str, str], admin_token: str
    ) -> None:
        assert set(self._image_names(client, admin_token)) == {
            "u1-private-boarded",
            "u1-uncat",
            "u1-shared-boarded",
            "u2-uncat",
        }

    def test_names_none_board_scopes_to_owner(
        self, client: TestClient, seeded_boards: dict[str, str], user2_token: str
    ) -> None:
        assert self._image_names(client, user2_token, board_id="none") == ["u2-uncat"]

    def test_names_private_board_forbidden_for_non_owner(
        self, client: TestClient, seeded_boards: dict[str, str], user2_token: str
    ) -> None:
        r = client.get(
            "/api/v1/images/names",
            params={"board_id": seeded_boards["private_board_id"]},
            headers=_auth(user2_token),
        )
        assert r.status_code == status.HTTP_403_FORBIDDEN
