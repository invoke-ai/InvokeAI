"""Remote result imports preserve media on deleted boards without bypassing authorization."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import remote_media
from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError, BoardAction
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException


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
        assert create.call_args.kwargs["user_id"] == owner_id
        assert create.call_args.kwargs["project_id"] == "project-1"
        assert create.call_args.kwargs["node_id"] == "output"

    if case in {"authorized", "missing", "denied", "database_error"}:
        require.assert_called_once_with("board-1", "owner", False, BoardAction.AddMedia)
    else:
        require.assert_not_called()
    if media == "video":
        assert not list(tmp_path.rglob("*.mp4"))
