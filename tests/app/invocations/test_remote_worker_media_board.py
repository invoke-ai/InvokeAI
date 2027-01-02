"""Remote result imports preserve media on deleted boards without bypassing authorization."""

import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from sqlalchemy import insert

from invokeai.app.invocations.remote_worker import remote_media
from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError, BoardAction, GeneralAccess
from invokeai.app.services.board_access.board_access_default import BoardAccessService
from invokeai.app.services.board_image_records.board_image_records_default import BoardImageRecordStorage
from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardRecordNotFoundException
from invokeai.app.services.board_records.board_records_default import BoardRecordStorage
from invokeai.app.services.board_video_records.board_video_records_default import BoardVideoRecordStorage
from invokeai.app.services.image_records.image_records_default import ImageRecordStorage
from invokeai.app.services.images.images_default import ImageService
from invokeai.app.services.shared.database.queries.board_images import BoardImageQueries
from invokeai.app.services.shared.database.queries.board_videos import BoardVideoQueries
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.users.users_common import UserUpdateRequest
from invokeai.app.services.users.users_default import UserService
from invokeai.app.services.video_records.video_records_default import VideoRecordStorage
from invokeai.app.services.videos.videos_default import VideoService


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize(
    "case",
    [
        "authorized",
        "missing",
        "denied",
        "inactive",
        "deleted_user",
        "no_user",
        "database_error",
        "canvas",
        "single_user",
    ],
)
def test_remote_result_board_access(monkeypatch, tmp_path, media, case):
    owner_id = None if case == "no_user" else "owner"
    user = None if case == "deleted_user" else SimpleNamespace(is_active=case != "inactive", is_admin=False)
    require = Mock()
    if case == "missing":
        require.side_effect = BoardRecordNotFoundException
    elif case == "denied":
        require.side_effect = BoardAccessDeniedError("board-1", BoardAction.AddMedia)
    elif case == "database_error":
        require.side_effect = RuntimeError("board lookup failed")

    create = Mock()
    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=case != "single_user", outputs_path=tmp_path),
        users=SimpleNamespace(get=Mock(return_value=user)),
        board_access=SimpleNamespace(require=require),
        images=SimpleNamespace(create=create),
        videos=SimpleNamespace(create=create),
    )
    monkeypatch.setattr(remote_media, "probe_video_with_codec", lambda _: (16, 16, 1.0, 24.0, "h264"))
    kwargs = {
        "services": services,
        "queue_item": SimpleNamespace(user_id=owner_id, project_id="project-1", session_id="session-1"),
        "invocation": SimpleNamespace(id="helper"),
        "source_node_id": "output",
        "metadata": None,
        "board_id": "board-1",
        "result_destination": "canvas" if case == "canvas" else "gallery",
    }

    def save():
        if media == "image":
            return remote_media.save_local_image(image=object(), **kwargs)
        client = Mock()
        client.download_video.side_effect = lambda _name, destination, **kwargs: destination.write_bytes(b"video")
        return remote_media.save_local_video(
            client=client,
            remote_name="remote.mp4",
            check_canceled=lambda: None,
            **kwargs,
        )

    if case in {"denied", "inactive", "deleted_user", "no_user"}:
        with pytest.raises(PermissionError):
            save()
        create.assert_not_called()
    elif case == "database_error":
        with pytest.raises(RuntimeError, match="board lookup failed"):
            save()
        create.assert_not_called()
    else:
        assert save() is create.return_value
        create.assert_called_once()
        assert create.call_args.kwargs["board_id"] == (None if case in {"missing", "canvas"} else "board-1")
        assert create.call_args.kwargs["authorize_board"] == (case != "single_user")
        assert create.call_args.kwargs["user_id"] == owner_id
        assert create.call_args.kwargs["project_id"] == "project-1"
        assert create.call_args.kwargs["node_id"] == "output"

    if case in {"authorized", "missing", "denied", "database_error"}:
        require.assert_called_once_with("board-1", "owner", False, BoardAction.AddMedia)
    else:
        require.assert_not_called()
    if media == "video":
        assert not list(tmp_path.rglob("*.mp4"))


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize("change", ["none", "revoke", "delete", "deactivate", "demote", "attach_error"])
def test_remote_board_access_is_rechecked_at_record_commit(database, monkeypatch, tmp_path, media, change):
    # Real record, board, account and authorization services. Only storage of the media bytes and
    # the external worker are doubled; no database transaction or access decision is mocked.
    owner_id, actor_id = "board-owner", "remote-actor"
    with database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [
                {"user_id": owner_id, "email": "owner@test.com", "password_hash": "-", "is_admin": True},
                {"user_id": actor_id, "email": "actor@test.com", "password_hash": "-", "is_admin": change == "demote"},
            ],
        )
    boards = BoardRecordStorage(database)
    board_id = boards.save("Shared", owner_id).board_id
    if change != "demote":
        boards.update(board_id, BoardChanges(general_access=GeneralAccess.Contributor))
    name = "remote-result.png" if media == "image" else "remote-result.mp4"
    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=True, outputs_path=tmp_path, image_subfolder_strategy="flat"),
        users=UserService(database),
        board_access=BoardAccessService(database),
        image_records=ImageRecordStorage(database),
        video_records=VideoRecordStorage(database),
        board_image_records=BoardImageRecordStorage(database),
        board_video_records=BoardVideoRecordStorage(database),
        images=ImageService(),
        videos=VideoService(),
        image_files=Mock(),
        video_files=Mock(),
        names=SimpleNamespace(create_image_name=lambda: name, create_video_name=lambda: name),
        urls=LocalUrlService(),
        logger=logging.getLogger(__name__),
    )
    invoker = SimpleNamespace(services=services)
    services.images.start(invoker)
    services.videos.start(invoker)
    services.image_files.get_file_size_bytes.return_value = 100
    services.video_files.get_file_size_bytes.return_value = 100
    records = services.image_records if media == "image" else services.video_records
    board_of = (
        services.board_image_records.get_board_for_image
        if media == "image"
        else services.board_video_records.get_board_for_video
    )
    files = services.image_files if media == "image" else services.video_files

    checked, resume = Event(), Event()
    require = services.board_access.require

    def pause_after_preflight(*args, **kwargs):
        access = require(*args, **kwargs)
        checked.set()
        assert resume.wait(10), "Import was not released"
        return access

    monkeypatch.setattr(services.board_access, "require", pause_after_preflight)
    if change == "attach_error":
        query_class = BoardImageQueries if media == "image" else BoardVideoQueries
        add = query_class.add

        def fail_after_attach(self, *args, **kwargs):
            add(self, *args, **kwargs)
            raise RuntimeError("attachment write failed")

        monkeypatch.setattr(query_class, "add", fail_after_attach)
    monkeypatch.setattr(remote_media, "probe_video_with_codec", lambda _: (16, 16, 1.0, 24.0, "h264"))
    kwargs = {
        "services": services,
        "queue_item": SimpleNamespace(user_id=actor_id, project_id=None, session_id="session-1"),
        "invocation": SimpleNamespace(id="helper"),
        "metadata": None,
        "board_id": board_id,
        "result_destination": "gallery",
    }

    def save():
        if media == "image":
            return remote_media.save_local_image(image=Image.new("RGB", (16, 16)), **kwargs)
        client = Mock()
        client.download_video.side_effect = lambda _name, destination, **kwargs: destination.write_bytes(b"video")
        return remote_media.save_local_video(
            client=client, remote_name="remote.mp4", check_canceled=lambda: None, **kwargs
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(save)
        try:
            assert checked.wait(10), "Import did not pass its initial authorization check"
            assert not records.exists(name)
            if change == "revoke":
                boards.update(board_id, BoardChanges(general_access=GeneralAccess.Viewer))
            elif change == "delete":
                assert boards.delete_if_unclaimed(board_id)
            elif change == "deactivate":
                services.users.update(actor_id, UserUpdateRequest(is_active=False))
            elif change == "demote":
                services.users.update(actor_id, UserUpdateRequest(is_admin=False))
        finally:
            resume.set()

        if change in {"revoke", "deactivate", "demote", "attach_error"}:
            if change == "attach_error":
                with pytest.raises(RuntimeError, match="attachment write failed"):
                    future.result(timeout=10)
            else:
                with pytest.raises(PermissionError, match="not authorized"):
                    future.result(timeout=10)
            assert not records.exists(name)
            assert board_of(name) is None
            files.save.assert_not_called()
        else:
            expected_board = None if change == "delete" else board_id
            assert future.result(timeout=10).board_id == expected_board
            assert records.get_user_id(name) == actor_id
            assert board_of(name) == expected_board
            files.save.assert_called_once()
    assert not list(tmp_path.rglob(".irw_remote_*.mp4"))
