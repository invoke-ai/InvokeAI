"""Tests for the canvas recall router (`/api/v1/recall/canvas`).

Image records and files are real (SQLite and disk). The editor tab is a socket registered on the app's real
`SocketIO`; its outgoing emit is captured, and its report, when a test wants one, is delivered through the same
handler the tab's `canvas_recall_result` message reaches.
"""

import asyncio
import io
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers import canvas_recall
from invokeai.app.api.sockets import MAX_PENDING_CANVAS_RECALLS_PER_USER, SocketIO
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardVisibility
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records import ModelRecordServiceBase
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.users.users_common import UserCreateRequest
from invokeai.backend.model_manager.configs.controlnet import (
    ControlNet_Diffusers_SD1_Config,
    ControlNet_Diffusers_SDXL_Config,
)
from invokeai.backend.model_manager.taxonomy import ModelRepoVariant, ModelSourceType
from tests.app.routers.conftest import _PATCHED_API_DEPENDENCIES_MODULES
from tests.fixtures.sqlite_database import sqlite_cursor

RECALL = "/api/v1/recall/canvas/default"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


@pytest.fixture
def invoker(monkeypatch: Any, mock_invoker: Invoker, real_images: DiskImageFileStorage) -> Invoker:
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = False
    dependencies = MockApiDependencies(mock_invoker)
    for module_path in (*_PATCHED_API_DEPENDENCIES_MODULES, "invokeai.app.api.routers.image_move_maintenance"):
        monkeypatch.setattr(f"{module_path}.ApiDependencies", dependencies)
    return mock_invoker


class Editor:
    """The editor tabs registered on the app's socket server, and what was sent to them."""

    def __init__(self, socket_io: SocketIO, monkeypatch: Any) -> None:
        self.socket_io = socket_io
        self.monkeypatch = monkeypatch
        self.sent: list[tuple[str, dict[str, Any], str]] = []
        self.report: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None
        self._order = 0
        monkeypatch.setattr(socket_io, "_socket_users", {})
        monkeypatch.setattr(socket_io, "_canvas_recalls", {})
        monkeypatch.setattr(socket_io._sio, "emit", self._emit)

    def register(
        self,
        sid: str,
        user_id: str = "system",
        focused: bool = True,
        features: tuple[str, ...] = ("control_layers", "update_layers"),
    ) -> None:
        """Register a tab; fewer `features` stand for a tab loaded before those fields were supported."""
        self._order += 1
        self.socket_io._socket_users[sid] = {
            "user_id": user_id,
            "is_admin": False,
            "editor": (focused, -1, self._order),
            "editor_features": frozenset(features),
        }

    async def _emit(self, event: str, data: dict[str, Any], to: str) -> None:
        self.sent.append((event, data, to))
        if self.report is not None:
            await self.socket_io._handle_canvas_recall_result(to, self.report(to, data))

    def replies(self, **report: Any) -> None:
        self.report = lambda _sid, data: {"request_id": data["request_id"], **report}


@pytest.fixture
def editor(monkeypatch: Any) -> Editor:
    return Editor(app.state.socket_io, monkeypatch)


@pytest.fixture
def control_models(invoker: Invoker, mm2_record_store: ModelRecordServiceBase) -> ModelRecordServiceBase:
    """The model store: the shared fixture's models (VAE `test2`, mains, LoRAs `test4` and `test5`) plus ControlNets
    `canny-sd1`, `canny-sdxl` (both named `canny`), `depth-sd1` (named `depth`) and `depth-sdxl` (named `test5`, like a
    LoRA)."""
    for key, name, config in [
        ("canny-sd1", "canny", ControlNet_Diffusers_SD1_Config),
        ("canny-sdxl", "canny", ControlNet_Diffusers_SDXL_Config),
        ("depth-sd1", "depth", ControlNet_Diffusers_SD1_Config),
        ("depth-sdxl", "test5", ControlNet_Diffusers_SDXL_Config),
    ]:
        mm2_record_store.add_model(
            config(
                key=key,
                path=f"/tmp/{key}",
                name=name,
                hash=key,
                file_size=1,
                source=f"author/{key}",
                source_type=ModelSourceType.HFRepoID,
                repo_variant=ModelRepoVariant.Default,
            )
        )
    invoker.services.model_manager = SimpleNamespace(store=mm2_record_store)  # type: ignore[assignment]
    return mm2_record_store


def _save_record(invoker: Invoker, image_name: str, user_id: str = "system", width: int = 64, height: int = 64) -> None:
    invoker.services.image_records.save(
        image_name=image_name,
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=width,
        height=height,
        has_workflow=False,
        user_id=user_id,
    )


def _store_image(invoker: Invoker, image: Image.Image, user_id: str = "system") -> str:
    return invoker.services.images.create(
        image=image, image_origin=ResourceOrigin.EXTERNAL, image_category=ImageCategory.OTHER, user_id=user_id
    ).image_name


def _stored_pixels(invoker: Invoker, image_name: str) -> list[Any]:
    """The image's pixels as stored on disk, bypassing the storage's in-memory cache."""
    with Image.open(invoker.services.images.get_path(image_name)) as image:
        rgba = image.convert("RGBA")
        return [rgba.getpixel((x, y)) for y in range(rgba.height) for x in range(rgba.width)]


def _stored_files(images: DiskImageFileStorage) -> set[Path]:
    return {*images.iter_image_paths(), *images.iter_thumbnail_paths()}


def _image_count(db: Database) -> int:
    with sqlite_cursor(db) as cursor:
        cursor.execute("SELECT COUNT(*) FROM images;")
        return cursor.fetchone()[0]


def _create_board(invoker: Invoker, owner_id: str, visibility: BoardVisibility = BoardVisibility.Private) -> str:
    board = invoker.services.board_records.save("Board", owner_id)
    invoker.services.board_records.update(board.board_id, BoardChanges(board_visibility=visibility))
    return board.board_id


def _sent_payload(editor: Editor) -> dict[str, Any]:
    assert len(editor.sent) == 1
    event, data, _ = editor.sent[0]
    assert event == "canvas_recall_requested"
    return data


# --- Outcomes -----------------------------------------------------------------------------------


class TestOutcomes:
    def test_the_tabs_applied_report_is_the_answer(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        editor.register("tab")
        editor.replies(status="applied", layers_added=0)

        response = client.post(RECALL, json={"board_id": "none", "bbox": {"x": 0, "y": 0, "width": 512, "height": 512}})

        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert body["status"] == "applied"
        assert body["layers_added"] == 0
        assert body["queue_id"] == "default"
        assert body["request_id"] == _sent_payload(editor)["request_id"]

    def test_a_failure_report_carries_its_reason(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        editor.register("tab")
        editor.replies(status="failed", reason="project_mismatch")

        response = client.post(RECALL, json={"project_id": None})

        assert response.json()["status"] == "failed"
        assert response.json()["reason"] == "project_mismatch"
        assert response.json()["layer_ids"] == [] and response.json()["layers_removed"] == 0
        assert response.json()["layers_updated"] == 0 and response.json()["layers_missing"] == []

    def test_an_append_removes_layers_and_answers_with_the_ids_it_added(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        image = _store_image(invoker, Image.new("RGB", (8, 8)))
        editor.register("tab")
        editor.replies(status="applied", layers_added=1, layer_ids=["new-layer"], layers_removed=1)

        response = client.post(
            RECALL,
            json={"raster_layers": [{"image_name": image}], "remove_layer_ids": ["old-1", "old-2", "old-1"]},
        )

        assert _sent_payload(editor)["remove_layer_ids"] == ["old-1", "old-2"]
        body = response.json()
        assert body["status"] == "applied"
        assert (body["layers_added"], body["layer_ids"], body["layers_removed"]) == (1, ["new-layer"], 1)

    def test_an_update_only_append_is_forwarded_and_answers_with_what_was_updated(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        editor.register("tab")
        editor.replies(status="applied", layers_added=0, layers_updated=1, layers_missing=["gone"])

        response = client.post(
            RECALL,
            json={
                "update_layers": [
                    {"id": "region", "is_hidden": True, "positive_prompt": "", "fill_color": "#E6194B"},
                    {"id": "gone", "is_enabled": False},
                ]
            },
        )

        assert _sent_payload(editor)["update_layers"] == [
            {
                "id": "region",
                "is_hidden": True,
                "is_enabled": None,
                "positive_prompt": "",
                "negative_prompt": None,
                "fill_color": "#e6194b",
            },
            {
                "id": "gone",
                "is_hidden": None,
                "is_enabled": False,
                "positive_prompt": None,
                "negative_prompt": None,
                "fill_color": None,
            },
        ]
        body = response.json()
        assert body["status"] == "applied"
        assert (body["layers_updated"], body["layers_missing"]) == (1, ["gone"])

    def test_no_report_in_time_is_unconfirmed(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        editor.register("tab")

        response = client.post(RECALL, params={"timeout_seconds": 0.05}, json={})

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["status"] == "unconfirmed"
        assert len(editor.sent) == 1
        assert editor.socket_io._canvas_recalls == {}

    def test_without_an_editor_nothing_is_sent_or_converted(
        self, invoker: Invoker, client: TestClient, editor: Editor, mock_sqlite_database: Database
    ) -> None:
        mask = _store_image(invoker, Image.new("L", (8, 8), 255))
        before = _image_count(mock_sqlite_database)

        response = client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}]})

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["status"] == "no_editor"
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == before

    def test_the_recall_goes_only_to_the_focused_tab(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        editor.register("focused", focused=True)
        editor.register("newer-background", focused=False)
        editor.replies(status="applied")

        client.post(RECALL, json={})

        assert [to for _, _, to in editor.sent] == ["focused"]


# --- Payload ------------------------------------------------------------------------------------


class TestPayload:
    def test_raster_layers_carry_native_size_and_resolved_scale(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        wide = _store_image(invoker, Image.new("RGB", (200, 100)))
        editor.register("tab")
        editor.replies(status="applied", layers_added=4)

        response = client.post(
            RECALL,
            json={
                "mode": "replace",
                "board_id": "none",
                "fit_viewport": True,
                "bbox": {"x": -8, "y": 16, "width": 1024, "height": 768},
                "raster_layers": [
                    {"image_name": wide},
                    {"image_name": wide, "x": 10, "y": -20, "width": 400},
                    {"image_name": wide, "height": 50, "name": "Half"},
                    {"image_name": wide, "width": 100, "height": 300},
                    {"image_name": wide, "scale": 1.5},
                ],
            },
        )

        assert response.json()["status"] == "applied"
        payload = _sent_payload(editor)
        assert payload["user_id"] == "system"
        assert payload["queue_id"] == "default"
        assert payload["mode"] == "replace"
        assert payload["layout_edit"] is True
        assert payload["board_id"] == "none"
        assert payload["project_id"] is None
        assert payload["fit_viewport"] is True
        assert payload["bbox"] == {"x": -8, "y": 16, "width": 1024, "height": 768}
        assert payload["regional_guidance"] == [] and payload["inpaint_masks"] == []
        layers = payload["raster_layers"]
        assert all((layer["width"], layer["height"]) == (200, 100) for layer in layers)
        assert [(layer["scale_x"], layer["scale_y"]) for layer in layers] == [
            (1.0, 1.0),
            (2.0, 2.0),
            (0.5, 0.5),
            (0.5, 3.0),
            (1.5, 1.5),
        ]
        assert (layers[1]["x"], layers[1]["y"]) == (10, -20)
        assert [layer["name"] for layer in layers] == [None, None, "Half", None, None]

    def test_regional_guidance_carries_its_prompts_and_color(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        mask = _store_image(invoker, Image.new("RGBA", (16, 8), (255, 255, 255, 0)))
        editor.register("tab")
        editor.replies(status="applied")

        client.post(
            RECALL,
            json={
                "regional_guidance": [
                    {
                        "mask_image_name": mask,
                        "x": 4,
                        "y": 2,
                        "positive_prompt": "a cat",
                        "negative_prompt": "blurry",
                        "fill_color": "#E6194b",
                    },
                    {"mask_image_name": mask},
                ]
            },
        )

        assert _sent_payload(editor)["regional_guidance"] == [
            {
                "image_name": mask,
                "width": 16,
                "height": 8,
                "x": 4,
                "y": 2,
                "positive_prompt": "a cat",
                "negative_prompt": "blurry",
                "fill_color": "#e6194b",
                "name": None,
            },
            {
                "image_name": mask,
                "width": 16,
                "height": 8,
                "x": 0,
                "y": 0,
                "positive_prompt": None,
                "negative_prompt": None,
                "fill_color": None,
                "name": None,
            },
        ]


# --- Control layers -----------------------------------------------------------------------------


class TestControlLayers:
    def test_control_layers_carry_their_resolved_model_and_leave_omitted_settings_to_the_tab(
        self, invoker: Invoker, client: TestClient, editor: Editor, control_models: ModelRecordServiceBase
    ) -> None:
        image = _store_image(invoker, Image.new("RGB", (200, 100)))
        editor.register("tab")
        ids = ["raster", "by-key", "by-name", "lora"]
        editor.replies(status="applied", layers_added=4, layer_ids=ids)
        depth = {"type": "depth_anything_depth_estimation", "model_size": "small_v2"}

        response = client.post(
            RECALL,
            json={
                "mode": "replace",
                "raster_layers": [{"image_name": image}],
                "control_layers": [
                    {"image_name": image, "model_key": "canny-sdxl"},
                    {
                        "image_name": image,
                        "model_name": "depth",
                        "x": 10,
                        "y": -20,
                        "width": 400,
                        "name": "Depth",
                        "weight": -0.5,
                        "begin_step_percent": 0.1,
                        "end_step_percent": 0.9,
                        "filter": depth,
                    },
                    {"image_name": image, "model_name": "test4", "scale": 0.5, "end_step_percent": 0.4},
                ],
            },
        )

        assert (response.json()["status"], response.json()["layer_ids"]) == ("applied", ids)
        size = {"image_name": image, "width": 200, "height": 100}
        unset = {"name": None, "weight": None, "begin_step_percent": None, "end_step_percent": None, "filter": None}
        assert _sent_payload(editor)["control_layers"] == [
            {**size, **unset, "x": 0, "y": 0, "scale_x": 1.0, "scale_y": 1.0, "model_key": "canny-sdxl"},
            {
                **size,
                "x": 10,
                "y": -20,
                "scale_x": 2.0,
                "scale_y": 2.0,
                "name": "Depth",
                "model_key": "depth-sd1",
                "weight": -0.5,
                "begin_step_percent": 0.1,
                "end_step_percent": 0.9,
                "filter": depth,
            },
            {
                **size,
                **unset,
                "x": 0,
                "y": 0,
                "scale_x": 0.5,
                "scale_y": 0.5,
                "model_key": "test_config_4",
                "end_step_percent": 0.4,
            },
        ]

    @pytest.mark.parametrize(
        ("model", "detail"),
        [
            ({"model_key": "no-such-model"}, "not found"),
            ({"model_key": "test_config_1"}, "not a control model"),
            ({"model_key": "test_config_3"}, "not a control model"),
            ({"model_name": "no such model"}, "No control model"),
            ({"model_name": "test2"}, "No control model"),
            ({"model_name": "canny"}, "model_key"),
            ({"model_name": "test5"}, "model_key"),
        ],
        ids=[
            "unknown-key",
            "vae-key",
            "main-key",
            "unknown-name",
            "vae-name",
            "ambiguous-name",
            "name-shared-with-lora",
        ],
    )
    def test_a_model_that_is_not_exactly_one_control_model_is_refused(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        control_models: ModelRecordServiceBase,
        mock_sqlite_database: Database,
        model: dict[str, str],
        detail: str,
    ) -> None:
        image = _store_image(invoker, Image.new("RGB", (8, 8)))
        mask = _store_image(invoker, Image.new("L", (4, 4), 255))
        before = _image_count(mock_sqlite_database)
        editor.register("tab")

        response = client.post(
            RECALL,
            json={
                "inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}],
                "control_layers": [{"image_name": image, "model_key": "canny-sd1"}, {"image_name": image, **model}],
            },
        )

        assert response.status_code == 422
        assert detail in response.json()["detail"]
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == before

    def test_a_tab_without_control_layer_support_is_sent_nothing_and_converted_masks_are_deleted(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        control_models: ModelRecordServiceBase,
        mock_sqlite_database: Database,
    ) -> None:
        image = _store_image(invoker, Image.new("RGB", (8, 8)))
        mask = _store_image(invoker, Image.new("L", (4, 4), 255))
        before = _image_count(mock_sqlite_database)
        editor.register("outdated", features=())

        response = client.post(
            RECALL,
            json={
                "inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}],
                "control_layers": [{"image_name": image, "model_key": "canny-sd1"}],
            },
        )

        assert (response.json()["status"], response.json()["reason"]) == ("failed", "editor_outdated")
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == before

    def test_a_tab_without_layer_update_support_is_sent_nothing(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        editor.register("outdated", features=("control_layers",))

        response = client.post(RECALL, json={"update_layers": [{"id": "region", "is_hidden": True}]})

        assert (response.json()["status"], response.json()["reason"]) == ("failed", "editor_outdated")
        assert editor.sent == []


# --- Masks --------------------------------------------------------------------------------------


class TestMaskNormalization:
    def test_luminance_becomes_a_white_alpha_mask_owned_by_the_caller(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        source = Image.new("L", (3, 1))
        source.putdata([0, 128, 255])
        mask = _store_image(invoker, source)
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}]})

        sent = _sent_payload(editor)["inpaint_masks"][0]
        assert sent["image_name"] != mask
        assert (sent["width"], sent["height"]) == (3, 1)
        converted = invoker.services.images.get_pil_image(sent["image_name"])
        assert converted.mode == "RGBA"
        assert [converted.getpixel((x, 0)) for x in range(3)] == [
            (255, 255, 255, 0),
            (255, 255, 255, 128),
            (255, 255, 255, 255),
        ]
        record = invoker.services.images.get_record(sent["image_name"])
        assert record.image_category == ImageCategory.OTHER
        assert record.is_intermediate is False
        assert invoker.services.image_records.get_user_id(sent["image_name"]) == "system"

    def test_luminance_counts_transparent_pixels_as_unmasked(
        self, invoker: Invoker, client: TestClient, editor: Editor
    ) -> None:
        source = Image.new("RGBA", (2, 1))
        source.putdata([(255, 255, 255, 0), (255, 255, 255, 255)])
        mask = _store_image(invoker, source)
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}]})

        converted = invoker.services.images.get_pil_image(_sent_payload(editor)["inpaint_masks"][0]["image_name"])
        assert [converted.getpixel((x, 0))[3] for x in range(2)] == [0, 255]

    @pytest.mark.parametrize("mask_mode", ["auto", "luminance"])
    def test_a_16_bit_grayscale_mask_keeps_its_gradient(
        self, invoker: Invoker, client: TestClient, editor: Editor, mask_mode: str
    ) -> None:
        source = Image.fromarray(np.array([[0, 256, 32768, 65535]], dtype=np.uint16))
        upload = client.post(f"{RECALL}/mask/upload", files={"file": ("mask.png", _png(source), "image/png")})
        mask = upload.json()["image_name"]
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": mask_mode}]})

        converted = _sent_payload(editor)["inpaint_masks"][0]["image_name"]
        assert [alpha for *_, alpha in _stored_pixels(invoker, converted)] == [0, 1, 128, 255]

    @pytest.mark.parametrize(
        ("image", "converted"),
        [
            (Image.new("RGBA", (4, 4), (0, 0, 0, 0)), False),
            (Image.new("RGBA", (4, 4), (255, 255, 255, 255)), True),
            (Image.new("RGB", (4, 4), (255, 255, 255)), True),
        ],
        ids=["transparent-is-alpha", "opaque-rgba-is-luminance", "rgb-is-luminance"],
    )
    def test_auto_reads_transparency_as_alpha_and_anything_else_as_luminance(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        mock_sqlite_database: Database,
        image: Image.Image,
        converted: bool,
    ) -> None:
        mask = _store_image(invoker, image)
        before = _image_count(mock_sqlite_database)
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"regional_guidance": [{"mask_image_name": mask}]})

        sent_name = _sent_payload(editor)["regional_guidance"][0]["image_name"]
        assert (sent_name != mask) is converted
        assert _image_count(mock_sqlite_database) == before + int(converted)

    def test_alpha_is_used_as_given(
        self, invoker: Invoker, client: TestClient, editor: Editor, mock_sqlite_database: Database
    ) -> None:
        mask = _store_image(invoker, Image.new("RGB", (4, 4), (0, 0, 0)))
        before = _image_count(mock_sqlite_database)
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": "alpha"}]})

        assert _sent_payload(editor)["inpaint_masks"][0]["image_name"] == mask
        assert _image_count(mock_sqlite_database) == before

    def test_one_mask_used_twice_is_converted_once(
        self, invoker: Invoker, client: TestClient, editor: Editor, mock_sqlite_database: Database
    ) -> None:
        mask = _store_image(invoker, Image.new("L", (4, 4), 200))
        before = _image_count(mock_sqlite_database)
        editor.register("tab")
        editor.replies(status="applied")

        client.post(
            RECALL,
            json={
                "regional_guidance": [{"mask_image_name": mask}, {"mask_image_name": mask}],
                "inpaint_masks": [{"mask_image_name": mask}],
            },
        )

        payload = _sent_payload(editor)
        names = {layer["image_name"] for layer in [*payload["regional_guidance"], *payload["inpaint_masks"]]}
        assert len(names) == 1 and mask not in names
        assert _image_count(mock_sqlite_database) == before + 1


class TestMaskCleanup:
    @pytest.mark.parametrize(
        ("report", "kept"),
        [
            ({"status": "applied"}, True),
            (None, True),
            ({"status": "failed", "reason": "error"}, True),
            ({"status": "failed"}, True),
            ({"status": "failed", "reason": "project_mismatch"}, False),
            ({"status": "failed", "reason": "layers_locked"}, False),
            ({"status": "failed", "reason": "editor_busy"}, False),
            ({"status": "failed", "reason": "canvas_unavailable"}, False),
            ({"status": "failed", "reason": "control_model_unsuitable"}, False),
            ({"status": "failed", "reason": "filter_failed"}, False),
        ],
        ids=[
            "applied-keeps",
            "unconfirmed-keeps",
            "failed-error-keeps",
            "failed-no-reason-keeps",
            "failed-early-deletes",
            "failed-locked-deletes",
            "failed-busy-deletes",
            "failed-canvas-unavailable-deletes",
            "failed-control-model-deletes",
            "failed-filter-deletes",
        ],
    )
    def test_a_converted_mask_is_kept_only_if_the_tab_may_have_used_it(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        mock_sqlite_database: Database,
        report: Optional[dict[str, Any]],
        kept: bool,
    ) -> None:
        mask = _store_image(invoker, Image.new("L", (4, 4), 255))
        before = _image_count(mock_sqlite_database)
        editor.register("tab")
        if report is not None:
            editor.replies(**report)

        client.post(
            RECALL,
            params={"timeout_seconds": 0.05},
            json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}]},
        )

        converted = _sent_payload(editor)["inpaint_masks"][0]["image_name"]
        assert invoker.services.image_records.exists(converted) is kept
        assert invoker.services.image_records.exists(mask)
        assert _image_count(mock_sqlite_database) == before + int(kept)

    def test_a_recall_that_fails_to_build_deletes_the_masks_it_converted(
        self, invoker: Invoker, editor: Editor, real_images: DiskImageFileStorage, mock_sqlite_database: Database
    ) -> None:
        mask = _store_image(invoker, Image.new("L", (4, 4), 255))
        unreadable = _store_image(invoker, Image.new("L", (4, 4), 255))
        unreadable_path = Path(invoker.services.images.get_path(unreadable))
        unreadable_path.write_bytes(b"not an image")
        real_images.evict_cache_paths([unreadable_path])
        before = _image_count(mock_sqlite_database)
        editor.register("tab")

        response = TestClient(app, raise_server_exceptions=False).post(
            RECALL,
            json={
                "regional_guidance": [{"mask_image_name": mask, "mask_mode": "luminance"}],
                "inpaint_masks": [{"mask_image_name": unreadable, "mask_mode": "luminance"}],
            },
        )

        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == before
        assert editor.socket_io._canvas_recalls == {}

    @pytest.mark.anyio
    async def test_a_recall_cancelled_during_conversion_deletes_the_masks_converted_after(
        self,
        invoker: Invoker,
        editor: Editor,
        real_images: DiskImageFileStorage,
        mock_sqlite_database: Database,
        monkeypatch: Any,
    ) -> None:
        mask = _store_image(invoker, Image.new("L", (4, 4), 255))
        records_before = _image_count(mock_sqlite_database)
        files_before = _stored_files(real_images)
        editor.register("tab")
        converting = threading.Event()
        resume = threading.Event()
        convert = canvas_recall._luminance_to_alpha

        def suspended_convert(image: Image.Image) -> Image.Image:
            converting.set()
            resume.wait(timeout=30)
            return convert(image)

        monkeypatch.setattr(canvas_recall, "_luminance_to_alpha", suspended_convert)
        try:
            recall = asyncio.create_task(
                canvas_recall.recall_canvas(
                    current_user=TokenData(user_id="system", email="system@system.invokeai", is_admin=True),
                    request=SimpleNamespace(app=app),  # type: ignore[arg-type]
                    queue_id="default",
                    recall=canvas_recall.CanvasRecallRequest(
                        inpaint_masks=[{"mask_image_name": mask, "mask_mode": "luminance"}]  # type: ignore[list-item]
                    ),
                    timeout_seconds=5,
                )
            )
            assert await asyncio.to_thread(converting.wait, 30)

            recall.cancel()
            with pytest.raises(asyncio.CancelledError):
                await recall
            # The worker still runs: it keeps its reservation, so the cap still bounds it.
            assert len(editor.socket_io._canvas_recalls) == 1
        finally:
            resume.set()
        for _ in range(3000):
            if not editor.socket_io._canvas_recalls:
                break
            await asyncio.sleep(0.01)

        assert editor.socket_io._canvas_recalls == {}
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == records_before
        assert _stored_files(real_images) == files_before
        assert invoker.services.image_records.exists(mask)

    def test_over_the_in_flight_cap_nothing_is_converted_or_sent(
        self, invoker: Invoker, client: TestClient, editor: Editor, mock_sqlite_database: Database
    ) -> None:
        mask = _store_image(invoker, Image.new("L", (4, 4), 255))
        before = _image_count(mock_sqlite_database)
        editor.register("tab")
        for i in range(MAX_PENDING_CANVAS_RECALLS_PER_USER):
            editor.socket_io._canvas_recalls[f"held-{i}"] = SimpleNamespace(user_id="system")

        response = client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": "luminance"}]})

        assert response.status_code == 429
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == before


# --- Validation ---------------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize(
        "body",
        [
            {"raster_layers": [{"image_name": "a.png", "scale": 2, "width": 10}]},
            {"raster_layers": [{"image_name": "a.png", "scale": 0}]},
            {"bbox": {"x": 0, "y": 0, "width": 0, "height": 64}},
            {"inpaint_masks": [{"mask_image_name": "m.png", "mask_mode": "red"}]},
            {"mode": "merge"},
            {"layers": []},
            {"raster_layers": [{"image_name": "a.png", "opacity": 0.5}]},
            {"mode": "replace", "remove_layer_ids": ["layer"]},
            {"remove_layer_ids": [""]},
            {"remove_layer_ids": [f"layer-{i}" for i in range(257)]},
            *(
                {"regional_guidance": [{"mask_image_name": "m.png", "fill_color": color}]}
                for color in ["e6194b", "#e6194", "#e6194bff", "#ggg000", "red", "#e6194b\n"]
            ),
            {"inpaint_masks": [{"mask_image_name": "m.png", "fill_color": "#e6194b"}]},
            *(
                {"control_layers": [{"image_name": "a.png", **fields}]}
                for fields in [
                    {},
                    {"model_key": "k", "model_name": "n"},
                    {"model_key": ""},
                    {"model_key": "k", "weight": 2.5},
                    {"model_key": "k", "weight": -1.5},
                    {"model_key": "k", "begin_step_percent": -0.1},
                    {"model_key": "k", "end_step_percent": 1.5},
                    {"model_key": "k", "begin_step_percent": 0.5, "end_step_percent": 0.5},
                    {"model_key": "k", "begin_step_percent": 0.8, "end_step_percent": 0.2},
                    {"model_key": "k", "scale": 2, "width": 10},
                    {"model_key": "k", "opacity": 0.5},
                    {"model_key": "k", "filter": {"model_size": "small"}},
                    {"model_key": "k", "filter": {"type": ""}},
                    {"model_key": "k", "filter": {"type": 7}},
                    {"model_key": "k", "filter": {"type": "x" * 65}},
                    {"model_key": "k", "filter": {"type": "canny_edge_detection", "low_threshold": [1, 2]}},
                    {"model_key": "k", "filter": {"type": "canny_edge_detection", "model": {"nested": {"a": 1}}}},
                    {"model_key": "k", "filter": {"type": "canny_edge_detection", "text": "x" * 4096}},
                    {"model_key": "k", "filter": "canny_edge_detection"},
                ]
            ),
            {"control_layers": [{"image_name": "a.png", "model_key": "k"}] * 33},
            {"mode": "replace", "update_layers": [{"id": "layer", "is_hidden": True}]},
            {"update_layers": [{"id": "layer"}]},
            {"update_layers": [{"id": "", "is_hidden": True}]},
            {"update_layers": [{"id": "layer", "is_hidden": True}, {"id": "layer", "is_enabled": True}]},
            {"remove_layer_ids": ["layer"], "update_layers": [{"id": "layer", "is_hidden": True}]},
            {"update_layers": [{"id": "layer", "fill_color": "red"}]},
            {"update_layers": [{"id": "layer", "mask_image_name": "m.png"}]},
            {"update_layers": [{"id": "layer", "is_hidden": "maybe"}]},
            {"update_layers": [{"id": f"layer-{i}", "is_hidden": True} for i in range(257)]},
        ],
        ids=[
            "scale-and-width",
            "zero-scale",
            "empty-bbox",
            "unknown-mask-mode",
            "unknown-mode",
            "extra",
            "extra-layer",
            "removal-on-replace",
            "empty-removal-id",
            "too-many-removals",
            "fill-without-hash",
            "fill-too-short",
            "fill-with-alpha",
            "fill-not-hex",
            "fill-named",
            "fill-trailing-newline",
            "fill-on-inpaint-mask",
            "control-without-model",
            "control-with-key-and-name",
            "control-empty-key",
            "control-weight-too-high",
            "control-weight-too-low",
            "control-begin-negative",
            "control-end-over-one",
            "control-begin-equals-end",
            "control-begin-after-end",
            "control-scale-and-width",
            "control-extra",
            "filter-without-type",
            "filter-empty-type",
            "filter-type-not-a-string",
            "filter-type-too-long",
            "filter-list-setting",
            "filter-nested-too-deep",
            "filter-too-large",
            "filter-not-an-object",
            "too-many-control-layers",
            "update-on-replace",
            "update-without-changes",
            "update-empty-id",
            "update-duplicate-id",
            "update-of-a-removed-layer",
            "update-fill-named",
            "update-mask",
            "update-hidden-not-a-boolean",
            "too-many-updates",
        ],
    )
    def test_malformed_requests_are_refused(
        self, invoker: Invoker, client: TestClient, editor: Editor, body: dict[str, Any]
    ) -> None:
        editor.register("tab")

        response = client.post(RECALL, json=body)

        assert response.status_code == 422
        assert editor.sent == []

    def test_the_timeout_is_bounded(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        assert client.post(RECALL, params={"timeout_seconds": 0}, json={}).status_code == 422
        assert client.post(RECALL, params={"timeout_seconds": 121}, json={}).status_code == 422

    @pytest.mark.parametrize("field", ["raster_layers", "inpaint_masks"])
    def test_a_missing_image_is_a_404_naming_it(
        self, invoker: Invoker, client: TestClient, editor: Editor, field: str
    ) -> None:
        editor.register("tab")
        key = "image_name" if field == "raster_layers" else "mask_image_name"

        response = client.post(RECALL, json={field: [{key: "missing.png"}]})

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert "missing.png" in response.json()["detail"]
        assert editor.sent == []

    @pytest.mark.parametrize(
        "layer",
        [
            lambda name: {"raster_layers": [{"image_name": name}]},
            lambda name: {"inpaint_masks": [{"mask_image_name": name, "mask_mode": "alpha"}]},
            lambda name: {"control_layers": [{"image_name": name, "model_key": "canny-sd1"}]},
        ],
        ids=["raster-layer", "alpha-mask", "control-layer"],
    )
    def test_an_image_whose_original_file_is_missing_is_a_404_before_anything_is_converted_or_sent(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        mock_sqlite_database: Database,
        control_models: ModelRecordServiceBase,
        layer: Callable[[str], dict[str, Any]],
    ) -> None:
        convertible = _store_image(invoker, Image.new("L", (4, 4), 255))
        missing = _store_image(invoker, Image.new("RGB", (4, 4)))
        Path(invoker.services.images.get_path(missing)).unlink()
        assert Path(invoker.services.images.get_path(missing, thumbnail=True)).exists()
        before = _image_count(mock_sqlite_database)
        editor.register("tab")

        response = client.post(
            RECALL,
            json={
                "mode": "replace",
                "regional_guidance": [{"mask_image_name": convertible, "mask_mode": "luminance"}],
                **layer(missing),
            },
        )

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert missing in response.json()["detail"]
        assert editor.sent == []
        assert _image_count(mock_sqlite_database) == before
        assert editor.socket_io._canvas_recalls == {}

    def test_an_unknown_board_is_a_404(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        editor.register("tab")

        response = client.post(RECALL, json={"board_id": "no-such-board"})

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert editor.sent == []

    def test_an_unknown_project_is_a_404(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        editor.register("tab")

        response = client.post(RECALL, json={"project_id": "no-such-project"})

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert editor.sent == []

    def test_maintenance_refuses_the_recall(self, invoker: Invoker, client: TestClient, editor: Editor) -> None:
        invoker.services.image_moves.is_maintenance_active.return_value = True
        editor.register("tab")

        response = client.post(RECALL, json={})

        assert response.status_code == status.HTTP_409_CONFLICT
        assert editor.sent == []


# --- Mask upload --------------------------------------------------------------------------------


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class TestMaskUpload:
    def test_an_uploaded_mask_is_a_canvas_asset_outside_the_gallery(self, invoker: Invoker, client: TestClient) -> None:
        response = client.post(
            f"{RECALL}/mask/upload", files={"file": ("mask.png", _png(Image.new("L", (12, 6), 255)), "image/png")}
        )

        assert response.status_code == status.HTTP_201_CREATED
        body = response.json()
        assert (body["width"], body["height"]) == (12, 6)
        dto = invoker.services.images.get_dto(body["image_name"])
        assert dto.image_category == ImageCategory.OTHER
        assert dto.is_intermediate is False
        assert dto.board_id is None
        assert invoker.services.image_records.get_user_id(body["image_name"]) == "system"
        assert [event for event in invoker.services.events.events if event.__event_name__ == "image_uploaded"] == []

    @pytest.mark.parametrize("mask_mode", ["auto", "alpha"])
    def test_palette_transparency_survives_upload_as_the_mask(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        real_images: DiskImageFileStorage,
        mask_mode: str,
    ) -> None:
        # A transparent white pixel, then an opaque black one: only the second is masked.
        source = Image.new("P", (2, 1))
        source.putpalette([255, 255, 255, 0, 0, 0])
        source.putdata([0, 1])
        buffer = io.BytesIO()
        source.save(buffer, format="PNG", transparency=0)
        upload = client.post(f"{RECALL}/mask/upload", files={"file": ("mask.png", buffer.getvalue(), "image/png")})
        mask = upload.json()["image_name"]
        real_images.evict_cache_paths([Path(invoker.services.images.get_path(mask))])
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": mask_mode}]})

        sent = _sent_payload(editor)["inpaint_masks"][0]["image_name"]
        assert [alpha for *_, alpha in _stored_pixels(invoker, sent)] == [0, 255]

    @pytest.mark.parametrize(
        ("transparent", "mask_mode", "expected"),
        [
            (32768, "alpha", [255, 255, 0, 255]),
            (32768, "auto", [255, 255, 0, 255]),
            (32768, "luminance", [0, 1, 0, 255]),
            (1234, "alpha", [255, 255, 255, 255]),
            (1234, "auto", [0, 1, 128, 255]),
            (1234, "luminance", [0, 1, 128, 255]),
        ],
        ids=[
            "matching-alpha",
            "matching-auto",
            "matching-luminance",
            "unmatched-alpha",
            "unmatched-auto",
            "unmatched-luminance",
        ],
    )
    def test_a_16_bit_grayscale_transparent_value_survives_upload_as_the_mask(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        real_images: DiskImageFileStorage,
        transparent: int,
        mask_mode: str,
        expected: list[int],
    ) -> None:
        source = Image.fromarray(np.array([[0, 256, 32768, 65535]], dtype=np.uint16))
        buffer = io.BytesIO()
        source.save(buffer, format="PNG", transparency=transparent)
        upload = client.post(f"{RECALL}/mask/upload", files={"file": ("mask.png", buffer.getvalue(), "image/png")})
        mask = upload.json()["image_name"]
        real_images.evict_cache_paths([Path(invoker.services.images.get_path(mask))])
        editor.register("tab")
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask, "mask_mode": mask_mode}]})

        sent = _sent_payload(editor)["inpaint_masks"][0]["image_name"]
        assert [alpha for *_, alpha in _stored_pixels(invoker, sent)] == expected

    @pytest.mark.parametrize(
        ("content", "content_type"), [(b"hello", "text/plain"), (b"not a png", "image/png")], ids=["text", "garbage"]
    )
    def test_anything_but_an_image_is_refused(
        self, invoker: Invoker, client: TestClient, mock_sqlite_database: Database, content: bytes, content_type: str
    ) -> None:
        before = _image_count(mock_sqlite_database)

        response = client.post(f"{RECALL}/mask/upload", files={"file": ("mask", content, content_type)})

        assert response.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        assert _image_count(mock_sqlite_database) == before


# --- Multi-user ---------------------------------------------------------------------------------


@pytest.fixture
def multiuser(setup_jwt_secret: None, invoker: Invoker, client: TestClient) -> dict[str, Any]:
    """Enable multi-user mode; returns each user's id and bearer headers."""
    invoker.services.configuration.multiuser = True
    users: dict[str, Any] = {}
    for email, is_admin in (("admin@test.com", True), ("owner@test.com", False), ("other@test.com", False)):
        user = invoker.services.users.create(
            UserCreateRequest(email=email, username=email.split("@")[0], password="TestPass123", is_admin=is_admin)
        )
        login = client.post(
            "/api/v1/auth/login", json={"email": email, "password": "TestPass123", "remember_me": False}
        )
        assert login.status_code == 200
        users[email.split("@")[0]] = {
            "id": user.user_id,
            "headers": {"Authorization": f"Bearer {login.json()['token']}"},
        }
    return users


class TestMultiUser:
    @pytest.mark.parametrize("path", [RECALL, f"{RECALL}/mask/upload"], ids=["recall", "mask-upload"])
    def test_every_route_requires_authentication(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any], path: str
    ) -> None:
        editor.register("tab", user_id=multiuser["owner"]["id"])

        if path == RECALL:
            response = client.post(path, json={})
        else:
            response = client.post(path, files={"file": ("m.png", _png(Image.new("L", (2, 2))), "image/png")})

        assert response.status_code == status.HTTP_401_UNAUTHORIZED
        assert editor.sent == []

    def test_a_recall_reaches_only_the_callers_own_tab(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        editor.register("owner-tab", user_id=multiuser["owner"]["id"])
        editor.register("other-tab", user_id=multiuser["other"]["id"])
        editor.replies(status="applied")

        response = client.post(RECALL, json={}, headers=multiuser["owner"]["headers"])

        assert response.json()["status"] == "applied"
        assert [to for _, _, to in editor.sent] == ["owner-tab"]
        assert _sent_payload(editor)["user_id"] == multiuser["owner"]["id"]

    def test_another_users_tab_does_not_count_as_an_editor(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        editor.register("owner-tab", user_id=multiuser["owner"]["id"])

        response = client.post(RECALL, json={}, headers=multiuser["other"]["headers"])

        assert response.json()["status"] == "no_editor"
        assert editor.sent == []

    def test_another_users_report_does_not_settle_the_recall(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        editor.register("owner-tab", user_id=multiuser["owner"]["id"])
        editor.register("other-tab", user_id=multiuser["other"]["id"])
        editor.report = lambda _sid, data: {"request_id": data["request_id"], "status": "applied"}
        original: Callable[[str, Any], Awaitable[None]] = editor.socket_io._handle_canvas_recall_result

        async def report_from_other_tab(_sid: str, data: Any) -> None:
            await original("other-tab", data)

        editor.monkeypatch.setattr(editor.socket_io, "_handle_canvas_recall_result", report_from_other_tab)

        response = client.post(RECALL, params={"timeout_seconds": 0.05}, json={}, headers=multiuser["owner"]["headers"])

        assert response.json()["status"] == "unconfirmed"

    def test_another_users_private_image_cannot_be_recalled(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        _save_record(invoker, "private.png", multiuser["owner"]["id"])
        editor.register("other-tab", user_id=multiuser["other"]["id"])

        response = client.post(
            RECALL, json={"raster_layers": [{"image_name": "private.png"}]}, headers=multiuser["other"]["headers"]
        )

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert editor.sent == []

    def test_another_users_private_mask_cannot_be_recalled(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        _save_record(invoker, "private-mask.png", multiuser["owner"]["id"])
        editor.register("other-tab", user_id=multiuser["other"]["id"])

        response = client.post(
            RECALL,
            json={"regional_guidance": [{"mask_image_name": "private-mask.png"}]},
            headers=multiuser["other"]["headers"],
        )

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert editor.sent == []

    @pytest.mark.parametrize("visibility", [BoardVisibility.Private, BoardVisibility.Shared])
    def test_a_board_the_caller_cannot_write_to_is_refused(
        self,
        invoker: Invoker,
        client: TestClient,
        editor: Editor,
        multiuser: dict[str, Any],
        visibility: BoardVisibility,
    ) -> None:
        board_id = _create_board(invoker, multiuser["owner"]["id"], visibility)
        editor.register("other-tab", user_id=multiuser["other"]["id"])

        response = client.post(RECALL, json={"board_id": board_id}, headers=multiuser["other"]["headers"])

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert editor.sent == []

    def test_a_missing_image_is_a_404_for_a_non_admin_too(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        editor.register("other-tab", user_id=multiuser["other"]["id"])

        response = client.post(
            RECALL, json={"raster_layers": [{"image_name": "gone.png"}]}, headers=multiuser["other"]["headers"]
        )

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert "gone.png" in response.json()["detail"]
        assert editor.sent == []

    def test_the_owner_may_target_their_own_board(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        board_id = _create_board(invoker, multiuser["owner"]["id"])
        editor.register("owner-tab", user_id=multiuser["owner"]["id"])
        editor.replies(status="applied")

        response = client.post(RECALL, json={"board_id": board_id}, headers=multiuser["owner"]["headers"])

        assert response.json()["status"] == "applied"
        assert _sent_payload(editor)["board_id"] == board_id

    def test_a_converted_mask_belongs_to_the_caller(
        self, invoker: Invoker, client: TestClient, editor: Editor, multiuser: dict[str, Any]
    ) -> None:
        owner = multiuser["owner"]["id"]
        mask = _store_image(invoker, Image.new("L", (4, 4), 255), user_id=owner)
        editor.register("owner-tab", user_id=owner)
        editor.replies(status="applied")

        client.post(RECALL, json={"inpaint_masks": [{"mask_image_name": mask}]}, headers=multiuser["owner"]["headers"])

        converted = _sent_payload(editor)["inpaint_masks"][0]["image_name"]
        assert converted != mask
        assert invoker.services.image_records.get_user_id(converted) == owner
