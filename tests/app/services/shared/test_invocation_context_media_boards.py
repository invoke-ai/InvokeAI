from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from invokeai.app.invocations.fields import BoardField
from invokeai.app.invocations.image import BlankImageInvocation
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.names.names_default import SimpleNameService
from invokeai.app.services.shared.invocation_context import ImagesInterface, VideosInterface
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.videos.videos_default import VideoService
from invokeai.app.util.video_encoding import make_mp4_writer


@pytest.fixture
def media_services(mock_services: InvocationServices, tmp_path: Path):
    mock_services.configuration.multiuser = True
    mock_services.names = SimpleNameService()
    mock_services.urls = LocalUrlService()
    mock_services.image_files = DiskImageFileStorage(tmp_path / "images")
    mock_services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    mock_services.videos = VideoService()
    invoker = Invoker(mock_services)
    try:
        yield mock_services
    finally:
        invoker.stop()


@pytest.mark.parametrize("kind", ["image", pytest.param("video", marks=pytest.mark.ffmpeg)])
@pytest.mark.parametrize(
    "destination", ["deleted", "deleted_after_check", "owner", "contributor", "viewer", "private", "none", "inactive"]
)
def test_media_save_resolves_the_current_board(
    media_services: InvocationServices, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, destination: str
) -> None:
    services = media_services
    user = services.users.create(UserCreateRequest(username="queue-user", password="TestPass123"))
    owner = services.users.create(UserCreateRequest(username="board-owner", password="TestPass123"))
    board = services.board_records.save(
        "Output", owner.user_id if destination in {"contributor", "viewer", "private"} else user.user_id
    )
    if destination in {"contributor", "viewer"}:
        services.board_records.update(board.board_id, BoardChanges(general_access=GeneralAccess(destination)))

    data = MagicMock()
    data.queue_item.user_id = user.user_id
    data.queue_item.workflow = None
    data.queue_item.root_item_id = None
    data.queue_item._workflow_json_loaded = False
    data.queue_item._workflow_json_snapshot = None
    data.queue_item.session.graph = None
    data.queue_item.session_id = "session"
    data.queue_item.project_id = None
    data.invocation = BlankImageInvocation(
        id="output", board=BoardField(board_id=board.board_id) if destination != "none" else None
    )

    if destination == "deleted_after_check":
        require = services.board_access.require

        def delete_after_check(*args, **kwargs):
            access = require(*args, **kwargs)
            assert services.boards.delete_if_unclaimed(board.board_id)
            return access

        monkeypatch.setattr(services.board_access, "require", delete_after_check)
    elif destination in {"deleted", "inactive"}:
        assert services.boards.delete_if_unclaimed(board.board_id)
        if destination == "inactive":
            services.users.update(user.user_id, UserUpdateRequest(is_active=False))

    if kind == "image":
        images = ImagesInterface(services, data, MagicMock())
        image = Image.new("RGB", (16, 16), (12, 34, 56))

        def save():
            return images.save(image)

    else:
        videos = VideosInterface(services, data, MagicMock())
        source = tmp_path / "source.mp4"
        writer = make_mp4_writer(source, fps=8.0)
        try:
            writer.append_data(np.zeros((16, 16, 3), dtype=np.uint8))
        finally:
            writer.close()
        source_bytes = source.read_bytes()

        def save():
            # Exercise the explicit override as well as the WithBoard default used by images.
            board_id = None if destination == "none" else board.board_id
            return videos.save(source, width=16, height=16, duration=0.125, fps=8.0, board_id=board_id)

    if destination in {"viewer", "private", "inactive"}:
        with pytest.raises(PermissionError, match="not authorized"):
            save()
        assert not list((tmp_path / "images").rglob("*.png"))
        assert not list((tmp_path / "videos").rglob("*.mp4"))
        return

    dto = save()
    expected_board = board.board_id if destination in {"owner", "contributor"} else None
    assert dto.board_id == expected_board
    if kind == "image":
        assert services.image_records.get_user_id(dto.image_name) == user.user_id
        assert images.get_dto(dto.image_name).board_id == expected_board
        with Image.open(images.get_path(dto.image_name)) as reopened:
            assert reopened.size == (16, 16)
            assert reopened.getpixel((0, 0)) == (12, 34, 56)
        assert dto.image_name in services.board_image_records.get_all_board_image_names_for_board(
            expected_board or "none", None, None, user_id=user.user_id
        )
    else:
        assert services.video_records.get_user_id(dto.video_name) == user.user_id
        assert videos.get_dto(dto.video_name).board_id == expected_board
        assert videos.get_path(dto.video_name).read_bytes() == source_bytes
        assert not source.exists()
        assert dto.video_name in services.board_video_records.get_all_board_video_names_for_board(
            expected_board or "none", None, None, user_id=user.user_id
        )
