"""The gallery lists uploads in the order of the creation times they were uploaded with.

Project import and duplication upload concurrently, so the order they finish in is arbitrary. The stated
`created_at` is what puts each copy back where the source had it. This runs the real route, image service and
SQLite together; the mocked-service tests cannot see a route that drops the time.
"""

import io
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from PIL import Image

from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.invoker import Invoker
from tests.app.routers.conftest import _auth


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_the_gallery_lists_uploads_by_their_stated_creation_time_not_their_upload_order(
    client: TestClient, mock_invoker: Invoker, user1_token: str, real_images: DiskImageFileStorage
) -> None:
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = False
    # Uploaded in this order, with these times: the middle one is the oldest.
    uploads = [("second", "2021-03-01T00:00:00Z"), ("first", "2020-01-01T00:00:00Z"), ("third", "2022-06-01T00:00:00Z")]

    names: dict[str, str] = {}
    for label, created_at in uploads:
        response = client.post(
            "/api/v1/images/upload",
            params={"image_category": "general", "is_intermediate": False, "created_at": created_at},
            files={"file": (f"{label}.png", _png_bytes(), "image/png")},
            headers=_auth(user1_token),
        )
        assert response.status_code == 201, response.text
        names[response.json()["image_name"]] = label

    listed = client.get(
        "/api/v1/images/",
        params={"board_id": "none", "categories": "general", "order_dir": "ASC", "starred_first": False},
        headers=_auth(user1_token),
    )

    assert listed.status_code == 200, listed.text
    assert [names[item["image_name"]] for item in listed.json()["items"]] == ["first", "second", "third"]
