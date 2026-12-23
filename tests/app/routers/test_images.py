import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from fastapi import BackgroundTasks, status
from fastapi.testclient import TestClient
from pydantic import ValidationError

from invokeai.app.api.auth_dependencies import get_current_user_or_default
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._limits import MAX_IMAGE_BATCH_SIZE
from invokeai.app.api_app import app
from invokeai.app.invocations.fields import MetadataField
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.bulk_download.bulk_download_default import ORPHAN_AFTER_SECONDS
from invokeai.app.services.image_files.image_files_common import ImageFileNotFoundException
from invokeai.app.services.image_records.image_records_common import ImageNamesResult, ImageRecordNotFoundException
from invokeai.app.services.images.images_common import ImageDTO
from invokeai.app.services.images.images_default import ImageService
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import LockTimeoutError
from invokeai.app.services.shared.media_batch import MediaBatchOutcome
from invokeai.app.services.shared.pagination import MAX_PAGE_SIZE, OffsetPaginatedResults


@pytest.fixture(autouse=True, scope="module")
def client(invokeai_root_dir: Path) -> TestClient:
    os.environ["INVOKEAI_ROOT"] = invokeai_root_dir.as_posix()
    return TestClient(app)


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker) -> None:
        self.invoker = invoker


def test_download_images_from_list(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    prepare_download_images_test(monkeypatch, mock_invoker)

    response = client.post("/api/v1/images/download", json={"image_names": ["test.png"]})
    json_response = response.json()
    assert response.status_code == 202
    assert json_response["bulk_download_item_name"] == "test.zip"


def test_download_images_from_board_id_empty_image_name_list(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    mock_invoker.services.database.queries.boards.insert(board_id="test", board_name="test", user_id="system")
    prepare_download_images_test(monkeypatch, mock_invoker)

    response = client.post("/api/v1/images/download", json={"board_id": "test"})
    json_response = response.json()
    assert response.status_code == 202
    assert json_response["bulk_download_item_name"] == "test.zip"


def test_download_uncategorized_board(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    prepare_download_images_test(monkeypatch, mock_invoker)

    response = client.post("/api/v1/images/download", json={"board_id": "none"})
    json_response = response.json()
    assert response.status_code == 202
    assert json_response["bulk_download_item_name"] == "test.zip"


def prepare_download_images_test(monkeypatch: Any, mock_invoker: Invoker) -> None:
    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers._access.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)
    monkeypatch.setattr(
        "invokeai.app.api.routers.images.ApiDependencies.invoker.services.bulk_download.generate_item_id",
        lambda arg: "test",
    )

    def mock_add_task(*args, **kwargs):
        return None

    monkeypatch.setattr(BackgroundTasks, "add_task", mock_add_task)


def prepare_image_maintenance_test(monkeypatch: Any, mock_invoker: Invoker) -> None:
    mock_deps = MockApiDependencies(mock_invoker)
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = True
    monkeypatch.setattr(mock_invoker.services.image_records, "exists", MagicMock(return_value=True))
    monkeypatch.setattr(mock_invoker.services.image_records, "get_user_id", MagicMock(return_value="system"))
    monkeypatch.setattr(mock_invoker.services.board_image_records, "get_board_for_image", MagicMock(return_value=None))
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers._access.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.image_move_maintenance.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)


@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        ("get", "/api/v1/images/i/test.png/full", None),
        ("head", "/api/v1/images/i/test.png/full", None),
        ("get", "/api/v1/images/i/test.png/thumbnail", None),
        ("get", "/api/v1/images/i/test.png/workflow", None),
        ("delete", "/api/v1/images/i/test.png", None),
        ("delete", "/api/v1/images/intermediates", None),
        ("delete", "/api/v1/images/uncategorized", None),
        ("patch", "/api/v1/images/i/test.png", {"starred": True}),
        ("post", "/api/v1/images/delete", {"image_names": ["test.png"]}),
        ("post", "/api/v1/images/star", {"image_names": ["test.png"]}),
        ("post", "/api/v1/images/unstar", {"image_names": ["test.png"]}),
        ("post", "/api/v1/images/download", {"image_names": ["test.png"]}),
    ],
)
def test_image_operations_are_blocked_during_image_move_maintenance(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, method: str, path: str, json_body: dict | None
) -> None:
    prepare_image_maintenance_test(monkeypatch, mock_invoker)

    if json_body is not None:
        response = getattr(client, method)(path, json=json_body)
    else:
        response = getattr(client, method)(path)

    assert response.status_code == 409
    if method != "head":
        assert response.json()["detail"] == "Image storage maintenance is active"


def test_image_mutation_checks_access_before_image_move_maintenance(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    prepare_image_maintenance_test(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.image_records, "get_user_id", MagicMock(return_value="other-user"))

    async def current_user_override() -> TokenData:
        return TokenData(user_id="request-user", email="request-user@example.com", is_admin=False)

    app.dependency_overrides[get_current_user_or_default] = current_user_override
    try:
        response = client.delete("/api/v1/images/i/test.png")

        assert response.status_code == 403
        mock_invoker.services.image_moves.is_maintenance_active.assert_not_called()
    finally:
        app.dependency_overrides.pop(get_current_user_or_default, None)


def test_image_upload_is_blocked_during_image_move_maintenance(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    prepare_image_maintenance_test(monkeypatch, mock_invoker)

    response = client.post(
        "/api/v1/images/upload",
        params={"image_category": "general", "is_intermediate": False},
        files={"file": ("test.png", b"not-read-during-maintenance", "image/png")},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Image storage maintenance is active"


def test_image_to_prompt_is_blocked_during_image_move_maintenance(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    prepare_image_maintenance_test(monkeypatch, mock_invoker)

    response = client.post(
        "/api/v1/utilities/image-to-prompt",
        json={"image_name": "test.png", "model_key": "model-key", "instruction": "describe"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Image storage maintenance is active"


def test_download_images_with_empty_image_list_and_no_board_id(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    prepare_download_images_test(monkeypatch, mock_invoker)

    response = client.post("/api/v1/images/download", json={"image_names": []})

    assert response.status_code == 400


def test_get_bulk_download_image(tmp_path: Path, monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    mock_file: Path = tmp_path / "test.zip"
    mock_file.write_text("contents")

    monkeypatch.setattr(mock_invoker.services.bulk_download, "get_path", lambda x: str(mock_file))
    mock_invoker.services.bulk_download.register("test.zip", "system")
    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)

    def mock_add_task(*args, **kwargs):
        return None

    monkeypatch.setattr(BackgroundTasks, "add_task", mock_add_task)

    response = client.get("/api/v1/images/download/test.zip")

    assert response.status_code == 200
    assert response.content == b"contents"


def test_get_unknown_bulk_download_is_gone(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    prepare_download_images_test(monkeypatch, mock_invoker)

    response = client.get("/api/v1/images/download/test.zip")

    assert response.status_code == 410


def test_bulk_download_polled_right_after_request_is_not_ready(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    # The job never runs here, as when the client polls before the background task starts.
    prepare_download_images_test(monkeypatch, mock_invoker)
    client.post("/api/v1/images/download", json={"image_names": ["test.png"]})

    response = client.get("/api/v1/images/download/test.zip")

    assert response.status_code == 404


def test_polling_a_bulk_download_keeps_it_from_being_claimed(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    now = [1000.0]
    monkeypatch.setattr("invokeai.app.services.bulk_download.bulk_download_default.monotonic", lambda: now[0])
    prepare_download_images_test(monkeypatch, mock_invoker)
    client.post("/api/v1/images/download", json={"image_names": ["test.png"]})

    claim = "/api/v1/images/download/claim"

    now[0] += ORPHAN_AFTER_SECONDS + 1
    assert client.post(claim).json() == {"bulk_download_item_names": []}  # never polled
    assert client.get("/api/v1/images/download/test.zip").status_code == 404
    assert client.post(claim).json() == {"bulk_download_item_names": []}

    now[0] += ORPHAN_AFTER_SECONDS + 1
    assert client.post(claim).json() == {"bulk_download_item_names": ["test.zip"]}
    assert client.post(claim).json() == {"bulk_download_item_names": []}


def prepare_created_range_test(monkeypatch: Any, mock_invoker: Invoker) -> tuple[MagicMock, MagicMock]:
    """Patches list endpoints' service calls with capturing mocks; returns (get_many, get_image_names)."""
    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)

    mock_get_many = MagicMock(return_value=OffsetPaginatedResults(items=[], offset=0, limit=10, total=0))
    mock_get_image_names = MagicMock(return_value=ImageNamesResult(image_names=[], starred_count=0, total_count=0))
    monkeypatch.setattr(mock_invoker.services.images, "get_many", mock_get_many)
    monkeypatch.setattr(mock_invoker.services.images, "get_image_names", mock_get_image_names)
    return mock_get_many, mock_get_image_names


@pytest.mark.parametrize("path", ["/api/v1/images/", "/api/v1/images/names"])
@pytest.mark.parametrize("bad_value", ["next-tuesday", "2026-02-31"])
@pytest.mark.parametrize("param", ["created_from", "created_to"])
def test_list_endpoints_reject_invalid_created_range_dates(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str, bad_value: str, param: str
) -> None:
    """Malformed shapes and impossible calendar dates are both rejected with 422."""
    prepare_created_range_test(monkeypatch, mock_invoker)

    response = client.get(path, params={param: bad_value})

    assert response.status_code == 422


def test_list_image_dtos_forwards_created_range(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    mock_get_many, _ = prepare_created_range_test(monkeypatch, mock_invoker)

    response = client.get("/api/v1/images/", params={"created_from": "2026-07-01", "created_to": "2026-07-15"})

    assert response.status_code == 200
    kwargs = mock_get_many.call_args.kwargs
    assert kwargs["created_from"] == "2026-07-01"
    assert kwargs["created_to"] == "2026-07-15"


def test_list_image_dtos_omits_created_range_by_default(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    mock_get_many, _ = prepare_created_range_test(monkeypatch, mock_invoker)

    response = client.get("/api/v1/images/")

    assert response.status_code == 200
    kwargs = mock_get_many.call_args.kwargs
    assert kwargs["created_from"] is None
    assert kwargs["created_to"] is None


def test_get_image_names_forwards_created_range(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    _, mock_get_image_names = prepare_created_range_test(monkeypatch, mock_invoker)

    response = client.get("/api/v1/images/names", params={"created_from": "2026-07-01", "created_to": "2026-07-15"})

    assert response.status_code == 200
    kwargs = mock_get_image_names.call_args.kwargs
    assert kwargs["created_from"] == "2026-07-01"
    assert kwargs["created_to"] == "2026-07-15"


@pytest.mark.parametrize("path", ["/api/v1/images/", "/api/v1/images/names"])
@pytest.mark.parametrize("board_id", ["all", "none"])
def test_list_image_sentinel_scopes_skip_concrete_board_access_check(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str, board_id: str
) -> None:
    prepare_created_range_test(monkeypatch, mock_invoker)
    access_check = MagicMock()
    monkeypatch.setattr("invokeai.app.api.routers.images._assert_board_read_access", access_check)

    response = client.get(path, params={"board_id": board_id})

    assert response.status_code == 200
    access_check.assert_not_called()


@pytest.mark.parametrize("path", ["/api/v1/images/", "/api/v1/images/names"])
def test_list_image_concrete_board_requires_read_access(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str
) -> None:
    prepare_created_range_test(monkeypatch, mock_invoker)
    access_check = MagicMock()
    monkeypatch.setattr("invokeai.app.api.routers.images._assert_board_read_access", access_check)

    response = client.get(path, params={"board_id": "board-123"})

    assert response.status_code == 200
    access_check.assert_called_once()
    assert access_check.call_args.args[0] == "board-123"


@pytest.mark.parametrize("path", ["/api/v1/images/", "/api/v1/images/names"])
def test_list_image_all_scope_combines_with_created_range(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str
) -> None:
    mock_get_many, mock_get_image_names = prepare_created_range_test(monkeypatch, mock_invoker)

    response = client.get(
        path,
        params={"board_id": "all", "created_from": "2026-07-01", "created_to": "2026-07-15"},
    )

    assert response.status_code == 200
    service_call = mock_get_image_names if path.endswith("/names") else mock_get_many
    assert service_call.call_args.kwargs["board_id"] == "all"
    assert service_call.call_args.kwargs["created_from"] == "2026-07-01"
    assert service_call.call_args.kwargs["created_to"] == "2026-07-15"


def test_get_bulk_download_image_image_deleted_after_response(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    mock_file: Path = tmp_path / "test.zip"
    mock_file.write_text("contents")

    monkeypatch.setattr(mock_invoker.services.bulk_download, "get_path", lambda x: str(mock_file))
    mock_invoker.services.bulk_download.register("test.zip", "system")
    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)

    client.get("/api/v1/images/download/test.zip")

    assert not (tmp_path / "test.zip").exists()


def test_bulk_download_being_served_is_gone_and_unclaimable(
    tmp_path: Path, monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    now = [1000.0]
    monkeypatch.setattr("invokeai.app.services.bulk_download.bulk_download_default.monotonic", lambda: now[0])
    mock_file: Path = tmp_path / "test.zip"
    mock_file.write_text("contents")
    prepare_download_images_test(monkeypatch, mock_invoker)  # also holds back the delete-after-serve task
    monkeypatch.setattr(mock_invoker.services.bulk_download, "get_path", lambda x: str(mock_file))
    mock_invoker.services.bulk_download.register("test.zip", "system")

    assert client.get("/api/v1/images/download/test.zip").status_code == 200

    # The transfer may still be streaming past the lease: nobody may claim or fetch it again.
    now[0] += ORPHAN_AFTER_SECONDS + 1
    assert client.post("/api/v1/images/download/claim").json() == {"bulk_download_item_names": []}
    assert client.get("/api/v1/images/download/test.zip").status_code == 410


# ── Transactional single-image deletion (DELETE /api/v1/images/i/{image_name}) ──


def prepare_delete_image_test(monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path):
    """Wire the delete route to a real ImageService + real DiskImageFileStorage + real SQLite records."""
    from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage

    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers._access.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.image_move_maintenance.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)

    mock_invoker.services.urls = MagicMock()
    mock_invoker.services.urls.get_image_url.return_value = "http://localhost/img.png"

    storage = DiskImageFileStorage(tmp_path / "outputs")
    mock_invoker.services.image_files = storage
    storage.start(mock_invoker)
    mock_invoker.services.images.start(mock_invoker)
    return storage


def _save_deletable_image(mock_invoker: Invoker, storage, image_name: str, image_subfolder: str = "") -> None:
    from PIL import Image

    from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin

    mock_invoker.services.image_records.save(
        image_name=image_name,
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=64,
        height=64,
        has_workflow=False,
        image_subfolder=image_subfolder,
    )
    storage.save(image=Image.new("RGB", (64, 64)), image_name=image_name, image_subfolder=image_subfolder)


def test_delete_image_success_deletes_files_and_record(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    from invokeai.app.services.image_records.image_records_common import ImageRecordNotFoundException

    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "del.png")

    response = client.delete("/api/v1/images/i/del.png")

    assert response.status_code == 200
    json_response = response.json()
    assert json_response["deleted_images"] == ["del.png"]
    assert json_response["affected_boards"] == ["none"]
    assert not storage.get_path("del.png").exists()
    assert not storage.get_path("del.png", thumbnail=True).exists()
    with pytest.raises(ImageRecordNotFoundException):
        mock_invoker.services.image_records.get("del.png")
    assert list(storage.image_root.glob(".delete_*")) == []


def test_delete_image_not_found_returns_404(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)

    response = client.delete("/api/v1/images/i/does-not-exist.png")

    assert response.status_code == 404
    assert response.json()["detail"] == "Image not found"


def test_delete_image_deleted_mid_request_returns_404(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    """An image deleted between the DTO lookup and the service delete is gone, not a server fault.

    Answering 500 here sent the client a failure toast for a postcondition that already held
    (JPPhoto, PR #9361 round 4).
    """
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "del.png")
    real_get_dto = mock_invoker.services.images.get_dto

    def get_dto_then_lose_the_race(image_name: str):
        dto = real_get_dto(image_name)
        # Another request completes its delete before this one reaches the service.
        mock_invoker.services.image_records.delete(image_name)
        return dto

    monkeypatch.setattr(mock_invoker.services.images, "get_dto", get_dto_then_lose_the_race)

    response = client.delete("/api/v1/images/i/del.png")

    assert response.status_code == 404
    assert response.json()["detail"] == "Image not found"
    assert list(storage.image_root.glob(".delete_*")) == []


def test_delete_image_lookup_failure_returns_500_not_404(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    """A DTO lookup that fails for a reason other than a missing record is a 500, not a 404.

    Reporting it as 404 would tell the frontend the image is gone and drop a live item from its cache.
    """
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "del.png")

    def failing_get_dto(image_name: str):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(mock_invoker.services.images, "get_dto", failing_get_dto)

    response = client.delete("/api/v1/images/i/del.png")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to delete image"
    # Nothing was touched: the record and its files are intact.
    assert storage.get_path("del.png").exists()
    assert mock_invoker.services.image_records.get("del.png").image_name == "del.png"


def test_delete_image_db_fault_during_lookup_returns_500_not_404(
    monkeypatch: Any, mock_invoker: Invoker, mock_sqlite_database: Database, tmp_path: Path, client: TestClient
) -> None:
    """A database fault while reading the record is a 500, driven through the real record store.

    The store used to convert every ``sqlite3.Error`` into ``ImageRecordNotFoundException``, which
    made a database fault indistinguishable from a missing image and produced a 404 for a live one.
    This drives the real store rather than stubbing it, so the store's translation is what is under
    test — stubbing ``get`` would bypass the very code that used to be wrong.
    """
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "del.png")

    # Break the table out from under the query. Any database error would do; this one is deterministic.
    records = mock_invoker.services.image_records
    mock_sqlite_database.sqlite.conn.execute("ALTER TABLE images RENAME TO images_moved;")
    try:
        response = client.delete("/api/v1/images/i/del.png")
    finally:
        mock_sqlite_database.sqlite.conn.execute("ALTER TABLE images_moved RENAME TO images;")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to delete image"
    # The image is still there once the database recovers.
    assert records.get("del.png").image_name == "del.png"
    assert storage.get_path("del.png").exists()


@pytest.mark.parametrize(
    ("failure", "status", "detail"),
    [
        (LockTimeoutError("database is locked"), 503, "The database is busy; try again"),
        (RuntimeError("disk I/O error"), 500, "Failed to delete image"),
    ],
)
def test_delete_image_db_failure_is_reported_and_restores_files(
    monkeypatch: Any,
    mock_invoker: Invoker,
    tmp_path: Path,
    client: TestClient,
    failure: Exception,
    status: int,
    detail: str,
) -> None:
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "del.png")

    def failing_delete(image_name: str) -> None:
        raise failure

    monkeypatch.setattr(mock_invoker.services.image_records, "delete", failing_delete)

    response = client.delete("/api/v1/images/i/del.png")

    # The route must report the failure, not a success-shaped empty payload; a busy database as such.
    assert response.status_code == status
    assert response.json()["detail"] == detail
    # The staged files must be rolled back: image and thumbnail restored, record intact.
    assert storage.get_path("del.png").exists()
    assert storage.get_path("del.png", thumbnail=True).exists()
    assert mock_invoker.services.image_records.get("del.png").image_name == "del.png"
    assert list(storage.image_root.glob(".delete_*")) == []


def prepare_image_batch_test(monkeypatch: Any, mock_invoker: Invoker) -> MagicMock:
    """Wires the image router to a MagicMock image service with maintenance inactive.

    Returns the mock service so tests can script outcomes; it is autospecced, so calls must match real signatures.
    """
    images_service = create_autospec(ImageService, instance=True)
    monkeypatch.setattr(mock_invoker.services, "images", images_service)
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = False
    monkeypatch.setattr(mock_invoker.services.image_records, "exists", MagicMock(return_value=True))
    monkeypatch.setattr(mock_invoker.services.board_image_records, "get_board_for_image", MagicMock(return_value=None))

    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.images.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers._access.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.routers.image_move_maintenance.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)
    return images_service


@pytest.fixture
def non_admin_user():
    """Makes ownership decisions depend on image_records.get_user_id rather than admin bypass."""

    async def current_user_override() -> TokenData:
        return TokenData(user_id="request-user", email="request-user@example.com", is_admin=False)

    app.dependency_overrides[get_current_user_or_default] = current_user_override
    yield
    app.dependency_overrides.pop(get_current_user_or_default, None)


@pytest.mark.parametrize(
    ("route", "updated_key", "starred"),
    [("star", "starred_images", True), ("unstar", "unstarred_images", False)],
)
def test_star_unstar_acts_only_on_authorized_names_and_maps_the_outcome(
    monkeypatch: Any,
    mock_invoker: Invoker,
    client: TestClient,
    non_admin_user: None,
    route: str,
    updated_key: str,
    starred: bool,
) -> None:
    """A foreign name is dropped before the service sees it, as is one whose authorization cannot be decided, which
    is reported failed; the service's outcome maps onto the response, and a vanished name lands in no list."""
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)

    def get_user_id(image_name: str) -> str:
        if image_name == "undecided.png":
            raise RuntimeError("database is locked")
        return "someone-else" if image_name == "foreign.png" else "request-user"

    monkeypatch.setattr(mock_invoker.services.image_records, "get_user_id", MagicMock(side_effect=get_user_id))
    images_service.set_starred.return_value = MediaBatchOutcome(
        done=["ok.png"], vanished=["vanished.png"], failed=["broken.png"], affected_boards=["board-1"]
    )

    response = client.post(
        f"/api/v1/images/{route}",
        json={"image_names": ["ok.png", "foreign.png", "undecided.png", "broken.png", "vanished.png", "ok.png"]},
    )

    assert response.status_code == 200
    images_service.set_starred.assert_called_once_with(["ok.png", "broken.png", "vanished.png"], starred=starred)
    assert response.json() == {
        updated_key: ["ok.png"],
        "failed_images": ["broken.png", "undecided.png"],
        "affected_boards": ["board-1"],
    }


@pytest.mark.parametrize("route", ["list", "uncategorized"])
def test_delete_acts_only_on_authorized_names_and_maps_the_outcome(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, non_admin_user: None, route: str
) -> None:
    """Both delete batches drop a foreign name and report an undecidable one as failed, neither reaching the service;
    the service's outcome maps onto the response, and a vanished name lands in no list."""
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)
    names = ["ok.png", "foreign.png", "undecided.png", "broken.png", "vanished.png"]
    board_images = MagicMock()
    board_images.get_all_board_image_names_for_board.return_value = names
    monkeypatch.setattr(mock_invoker.services, "board_images", board_images)

    def get_user_id(image_name: str) -> str:
        if image_name == "undecided.png":
            raise RuntimeError("database is locked")
        return "someone-else" if image_name == "foreign.png" else "request-user"

    monkeypatch.setattr(mock_invoker.services.image_records, "get_user_id", MagicMock(side_effect=get_user_id))
    images_service.delete_many.return_value = MediaBatchOutcome(
        done=["ok.png"], vanished=["vanished.png"], failed=["broken.png"], affected_boards=["board-1"]
    )

    if route == "list":
        response = client.post("/api/v1/images/delete", json={"image_names": [*names, "ok.png"]})
    else:
        response = client.delete("/api/v1/images/uncategorized")
        # Listed for the caller only: Delete allows a non-admin nothing else.
        assert board_images.get_all_board_image_names_for_board.call_args.kwargs["user_id"] == "request-user"

    assert response.status_code == 200
    images_service.delete_many.assert_called_once_with(["ok.png", "broken.png", "vanished.png"], delete_starred=True)
    assert response.json() == {
        "deleted_images": ["ok.png"],
        "failed_images": ["broken.png", "undecided.png"],
        "affected_boards": ["board-1"],
        "starred_skipped": [],
    }


@pytest.mark.parametrize("route", ["list", "uncategorized"])
def test_delete_can_keep_starred_images(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, route: str
) -> None:
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)
    board_images = MagicMock()
    board_images.get_all_board_image_names_for_board.return_value = ["plain.png", "starred.png"]
    monkeypatch.setattr(mock_invoker.services, "board_images", board_images)
    images_service.delete_many.return_value = MediaBatchOutcome(
        done=["plain.png"], vanished=[], failed=[], affected_boards=["none"], starred_skipped=["starred.png"]
    )

    if route == "list":
        response = client.post(
            "/api/v1/images/delete", json={"image_names": ["plain.png", "starred.png"], "delete_starred": False}
        )
    else:
        response = client.delete("/api/v1/images/uncategorized", params={"delete_starred": "false"})

    assert response.status_code == 200
    images_service.delete_many.assert_called_once_with(["plain.png", "starred.png"], delete_starred=False)
    assert response.json() == {
        "deleted_images": ["plain.png"],
        "failed_images": [],
        "affected_boards": ["none"],
        "starred_skipped": ["starred.png"],
    }


def test_single_delete_reports_a_protected_starred_image(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)
    images_service.get_dto.return_value.board_id = "board-1"
    images_service.delete.return_value = False

    response = client.delete("/api/v1/images/i/starred.png", params={"delete_starred": "false"})

    assert response.status_code == 200
    images_service.delete.assert_called_once_with("starred.png", delete_starred=False)
    assert response.json() == {
        "deleted_images": [],
        "failed_images": [],
        "affected_boards": [],
        "starred_skipped": ["starred.png"],
    }


def test_uncategorized_delete_lists_every_account_for_an_admin(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)
    board_images = MagicMock()
    board_images.get_all_board_image_names_for_board.return_value = ["theirs.png"]
    monkeypatch.setattr(mock_invoker.services, "board_images", board_images)
    images_service.delete_many.return_value = MediaBatchOutcome(
        done=["theirs.png"], vanished=[], failed=[], affected_boards=["none"]
    )

    response = client.delete("/api/v1/images/uncategorized")

    assert response.status_code == 200
    assert board_images.get_all_board_image_names_for_board.call_args.kwargs["user_id"] is None
    images_service.delete_many.assert_called_once_with(["theirs.png"], delete_starred=True)


@pytest.mark.parametrize("route", ["delete", "star", "unstar"])
def test_batch_refuses_a_foreign_name_before_answering_maintenance(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, non_admin_user: None, route: str
) -> None:
    """During maintenance a batch still authorizes every name first, so a foreign one answers 403, not 409."""
    prepare_image_maintenance_test(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.image_records, "get_user_id", MagicMock(return_value="other-user"))

    response = client.post(f"/api/v1/images/{route}", json={"image_names": ["test.png"]})

    assert response.status_code == 403


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/images/delete",
        "/api/v1/images/star",
        "/api/v1/images/unstar",
        "/api/v1/images/images_by_names",
        "/api/v1/images/download",
        "/api/v1/images/copy",
        "/api/v1/board_images/batch",
        "/api/v1/board_images/batch/delete",
    ],
)
def test_image_name_batches_are_bounded(monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str) -> None:
    """An unbounded name list is a free amplification: each name costs at least one DB lookup,
    and up to six when the caller is reading someone else's shared board."""
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)
    # /download would otherwise authorize every name and schedule a background task; if the
    # bound ever regresses we want the assertion below to fail, not the service call to blow up.
    bulk_download = MagicMock()
    bulk_download.generate_item_id.return_value = "test"
    monkeypatch.setattr(mock_invoker.services, "bulk_download", bulk_download)

    body: dict[str, Any] = {"image_names": [f"image-{index}.png" for index in range(MAX_IMAGE_BATCH_SIZE + 1)]}
    if path == "/api/v1/board_images/batch":
        body["board_id"] = "board-1"
    response = client.post(path, json=body)
    assert response.status_code == 422

    response = client.post(path, json={**body, "image_names": ["x" * 256]})
    assert response.status_code == 422

    # Rejection is FastAPI request validation, so it lands before the route body runs at all.
    # These two only bite on the /v1/images routes -- the board_images router reads its own
    # module-level ApiDependencies, which prepare_image_batch_test does not patch -- but they
    # are what catches a bound that gets "enforced" inside the handler instead of on the body.
    assert images_service.mock_calls == []
    assert bulk_download.mock_calls == []


def test_every_image_names_body_is_bounded(client: TestClient) -> None:
    """Drift guard: a new explicit-name batch route must not ship without a bound.

    /download shipped unbounded because the limits were applied route-by-route rather
    than to the shape. Rather than restate the limit on every route, assert the published
    contract: every request body that takes an `image_names` array declares both a list
    bound and a per-name length bound.
    """
    schema = client.get("/openapi.json").json()
    components = schema["components"]["schemas"]

    unbounded: list[str] = []
    checked: list[str] = []
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            ref = (
                operation.get("requestBody", {})
                .get("content", {})
                .get("application/json", {})
                .get("schema", {})
                .get("$ref")
            )
            if ref is None:
                continue
            body = components[ref.rsplit("/", 1)[-1]]
            image_names = body.get("properties", {}).get("image_names")
            if image_names is None:
                continue
            # Optional fields are wrapped in anyOf: [{array}, {null}].
            variants = image_names.get("anyOf", [image_names])
            array = next((variant for variant in variants if variant.get("type") == "array"), None)
            if array is None:
                continue
            checked.append(path)
            if array.get("maxItems") is None or array.get("items", {}).get("maxLength") is None:
                unbounded.append(f"{method.upper()} {path}")

    # Pin the exact route set rather than a floor. A floor cannot see the failure this test
    # exists to catch: a route the walk *skips* (a body that nests image_names inside a model
    # rather than declaring it flat with Body(embed=True)) leaves the count unchanged and the
    # guard green. Adding a route here is deliberate — bound it, then add it to this list.
    assert sorted(checked) == [
        "/api/v1/board_images/batch",
        "/api/v1/board_images/batch/delete",
        "/api/v1/gallery/usage",
        "/api/v1/images/copy",
        "/api/v1/images/delete",
        "/api/v1/images/download",
        "/api/v1/images/gone",
        "/api/v1/images/images_by_names",
        "/api/v1/images/star",
        "/api/v1/images/unstar",
    ]
    assert unbounded == [], f"unbounded image_names batch bodies: {unbounded}"


@pytest.mark.parametrize(
    "params",
    [
        # A negative LIMIT means *unlimited* in SQLite — every image row, materialized.
        {"limit": -1},
        {"limit": MAX_PAGE_SIZE + 1},
        {"offset": -1},
    ],
)
def test_list_image_dtos_rejects_out_of_range_pagination(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, params: dict[str, int]
) -> None:
    prepare_image_batch_test(monkeypatch, mock_invoker)
    assert client.get("/api/v1/images/", params=params).status_code == 422


def test_list_image_dtos_allows_count_only_query(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """The frontend issues limit=0 to read `total` without fetching rows."""
    images_service = prepare_image_batch_test(monkeypatch, mock_invoker)
    images_service.get_many.return_value = OffsetPaginatedResults[ImageDTO](items=[], offset=0, limit=0, total=7)

    response = client.get("/api/v1/images/", params={"limit": 0})

    assert response.status_code == 200
    assert response.json()["total"] == 7


def prepare_image_read_test(monkeypatch: Any, mock_invoker: Invoker) -> None:
    prepare_image_maintenance_test(monkeypatch, mock_invoker)
    mock_invoker.services.image_moves.is_maintenance_active.return_value = False


@pytest.mark.parametrize(
    ("path", "service_method"),
    [("/api/v1/images/i/test.png/metadata", "get_metadata"), ("/api/v1/images/i/test.png/workflow", "get_workflow")],
)
def test_unreadable_storage_does_not_read_as_missing_image_metadata(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str, service_method: str
) -> None:
    """Clients cache a metadata/workflow 404 as "nothing recorded", so a busy database must not answer it."""
    import sqlite3

    prepare_image_read_test(monkeypatch, mock_invoker)
    monkeypatch.setattr(
        mock_invoker.services.images,
        service_method,
        MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
    )

    response = TestClient(client.app, raise_server_exceptions=False).get(path)

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR


def test_invalid_stored_metadata_answers_500(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """Stored metadata that no longer validates is a server fault, not an image without metadata."""
    try:
        MetadataField.model_validate("not a metadata object")
    except ValidationError as error:
        validation_error = error

    prepare_image_read_test(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.images, "get_metadata", MagicMock(side_effect=validation_error))

    response = TestClient(client.app, raise_server_exceptions=False).get("/api/v1/images/i/test.png/metadata")

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR


@pytest.mark.parametrize(
    ("path", "service_method"),
    [("/api/v1/images/i/test.png/metadata", "get_metadata"), ("/api/v1/images/i/test.png/workflow", "get_workflow")],
)
def test_image_deleted_mid_request_answers_metadata_404(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, path: str, service_method: str
) -> None:
    prepare_image_read_test(monkeypatch, mock_invoker)
    monkeypatch.setattr(
        mock_invoker.services.images, service_method, MagicMock(side_effect=ImageRecordNotFoundException)
    )

    assert client.get(path).status_code == 404


def test_image_workflow_file_missing_answers_404(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    prepare_image_read_test(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.images, "get_workflow", MagicMock(side_effect=ImageFileNotFoundException))

    assert client.get("/api/v1/images/i/test.png/workflow").status_code == 404


def test_gone_lists_only_positively_absent_names(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    """A storage error is "could not look", never "gone": it must not prune a client's references."""
    prepare_image_batch_test(monkeypatch, mock_invoker)

    def exists(image_name: str) -> bool:
        if image_name == "unreadable.png":
            raise LockTimeoutError("database is locked")
        return image_name == "present.png"

    monkeypatch.setattr(mock_invoker.services.image_records, "exists", MagicMock(side_effect=exists))

    response = client.post(
        "/api/v1/images/gone",
        json={"image_names": ["present.png", "deleted.png", "unreadable.png", "deleted.png"]},
    )

    assert response.status_code == 200
    assert response.json() == ["deleted.png"]


# ── Missing files (GET/HEAD /i/{image_name}/full, GET /i/{image_name}/thumbnail) ──


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("get", "full"), ("head", "full"), ("get", "thumbnail")],
)
def test_image_media_is_served_when_files_exist(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, method: str, suffix: str
) -> None:
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "here.png")

    assert getattr(client, method)(f"/api/v1/images/i/here.png/{suffix}").status_code == 200


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("get", "full"), ("head", "full"), ("get", "thumbnail")],
)
def test_image_media_answers_410_when_the_original_is_missing(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, method: str, suffix: str
) -> None:
    # The thumbnail is left on disk on purpose: it must not stand in for the original.
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "gone.png")
    storage.get_path("gone.png").unlink()
    assert storage.get_path("gone.png", thumbnail=True).exists()

    assert getattr(client, method)(f"/api/v1/images/i/gone.png/{suffix}").status_code == 410


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_image_media_missing_answers_are_never_cacheable(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, suffix: str
) -> None:
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "gone.png")
    storage.get_path("gone.png").unlink()

    assert client.get(f"/api/v1/images/i/gone.png/{suffix}").headers["cache-control"] == "no-store"

    shutil.rmtree(storage.image_root)
    assert client.get(f"/api/v1/images/i/gone.png/{suffix}").headers["cache-control"] == "no-store"


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_image_media_answers_503_when_the_storage_folder_is_gone(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, suffix: str
) -> None:
    # An unplugged drive must not read as "the file was deleted".
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "gone.png")
    shutil.rmtree(storage.image_root)

    assert client.get(f"/api/v1/images/i/gone.png/{suffix}").status_code == 503
    assert client.head("/api/v1/images/i/gone.png/full").status_code == 503


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_image_media_answers_503_when_only_the_mount_point_is_left(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, suffix: str
) -> None:
    # An unmounted drive can leave the (empty) outputs folder behind: nothing under it is evidence of a deletion.
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "gone.png")
    shutil.rmtree(storage.thumbnail_root)
    storage.get_path("gone.png").unlink()

    assert client.get(f"/api/v1/images/i/gone.png/{suffix}").status_code == 503


def test_image_media_in_a_subfolder_is_served_then_410_once_the_file_is_gone(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    from PIL import Image

    from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin

    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    mock_invoker.services.image_records.save(
        image_name="dated.png",
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=64,
        height=64,
        has_workflow=False,
        image_subfolder="2026/12/06",
    )
    storage.save(image=Image.new("RGB", (64, 64)), image_name="dated.png", image_subfolder="2026/12/06")

    assert client.get("/api/v1/images/i/dated.png/full").status_code == 200
    assert client.get("/api/v1/images/i/dated.png/thumbnail").status_code == 200

    storage.get_path("dated.png", image_subfolder="2026/12/06").unlink()

    assert client.get("/api/v1/images/i/dated.png/full").status_code == 410
    assert client.get("/api/v1/images/i/dated.png/thumbnail").status_code == 410


def _real_image_moves(mock_invoker: Invoker, storage):
    from invokeai.app.services.image_moves.image_moves_default import ImageMoveService

    services = mock_invoker.services
    moves = ImageMoveService(services.database, storage, services.configuration, services.logger)
    mock_invoker.services.image_moves = moves
    return moves


@contextmanager
def _lock_held_in_a_thread(moves, *, before_release=None):
    """Holds the real mutation lock in another thread until the block ends; `before_release` runs while it is held."""
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with moves.image_mutation_lock():
            held.set()
            release.wait(timeout=10)
            if before_release is not None:
                before_release()

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(timeout=5)
    try:
        yield release
    finally:
        release.set()
        holder.join(timeout=10)
        assert not holder.is_alive()


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_image_media_answers_503_not_410_after_a_bounded_wait_for_a_long_lock_holder(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, suffix: str
) -> None:
    monkeypatch.setattr("invokeai.app.services.images.images_default.MISS_LOCK_TIMEOUT_SECONDS", 0.3)
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "gone.png")
    storage.get_path("gone.png").unlink()
    moves = _real_image_moves(mock_invoker, storage)

    with _lock_held_in_a_thread(moves):
        started = time.monotonic()
        response = client.get(f"/api/v1/images/i/gone.png/{suffix}")
        waited = time.monotonic() - started

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert 0.25 <= waited < 5
    # The request gave up without keeping the lock.
    assert moves._image_mutation_lock.acquire(blocking=False)
    moves._image_mutation_lock.release()


def test_image_media_waits_for_an_image_still_being_saved(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    """A create commits the record, then writes the file, all under the image-mutation lock."""
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "saving.png", image_subfolder="2026/12/06")
    original = storage.get_path("saving.png", image_subfolder="2026/12/06")
    content = original.read_bytes()
    original.unlink()
    moves = _real_image_moves(mock_invoker, storage)

    def finish_writing() -> None:
        original.write_bytes(content)

    with _lock_held_in_a_thread(moves, before_release=finish_writing) as release:
        # Let the request reach the lock before the holder finishes (a request that comes later still serves 200).
        threading.Timer(0.2, release.set).start()
        response = client.get("/api/v1/images/i/saving.png/full")

    assert response.status_code == 200
    assert response.content == content


def test_image_media_does_not_take_the_mutation_lock_when_the_file_exists(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "here.png")
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = False

    assert client.get("/api/v1/images/i/here.png/full").status_code == 200
    assert client.get("/api/v1/images/i/here.png/thumbnail").status_code == 200
    mock_invoker.services.image_moves.image_mutation_lock.assert_not_called()


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_image_media_answers_404_for_an_unknown_record(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, suffix: str
) -> None:
    prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)

    assert client.get(f"/api/v1/images/i/unknown.png/{suffix}").status_code == 404


def test_image_thumbnail_answers_404_when_only_the_thumbnail_is_missing(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient
) -> None:
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "nothumb.png")
    storage.get_path("nothumb.png", thumbnail=True).unlink()

    assert client.get("/api/v1/images/i/nothumb.png/thumbnail").status_code == 404
    assert client.get("/api/v1/images/i/nothumb.png/full").status_code == 200


@pytest.mark.parametrize("suffix", ["full", "thumbnail"])
def test_image_media_hides_a_missing_file_from_users_without_read_access(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, suffix: str
) -> None:
    from invokeai.app.api.auth_dependencies import get_current_media_user_or_default

    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "private.png")
    storage.get_path("private.png").unlink()

    async def current_user_override() -> TokenData:
        return TokenData(user_id="request-user", email="request-user@example.com", is_admin=False)

    # The default fixture user ("system") owns the image; the requester owns nothing and shares no board.
    app.dependency_overrides[get_current_media_user_or_default] = current_user_override
    app.dependency_overrides[get_current_user_or_default] = current_user_override
    try:
        assert client.get(f"/api/v1/images/i/private.png/{suffix}").status_code == 403
    finally:
        app.dependency_overrides.pop(get_current_media_user_or_default, None)
        app.dependency_overrides.pop(get_current_user_or_default, None)


@pytest.mark.parametrize("thumbnail_left", [True, False])
def test_bulk_delete_removes_an_image_whose_original_file_is_missing(
    monkeypatch: Any, mock_invoker: Invoker, tmp_path: Path, client: TestClient, thumbnail_left: bool
) -> None:
    storage = prepare_delete_image_test(monkeypatch, mock_invoker, tmp_path)
    _save_deletable_image(mock_invoker, storage, "orphan.png")
    thumbnail = storage.get_path("orphan.png", thumbnail=True)
    storage.get_path("orphan.png").unlink()
    if not thumbnail_left:
        thumbnail.unlink()

    response = client.post("/api/v1/images/delete", json={"image_names": ["orphan.png"]})

    assert response.status_code == 200
    assert response.json()["deleted_images"] == ["orphan.png"]
    assert response.json()["failed_images"] == []
    assert client.get("/api/v1/images/i/orphan.png").status_code == 404
    assert not thumbnail.exists()
