"""Remote Worker final video imports through the backend worker pool."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import delete, insert

from invokeai.app.invocations.fields import ImageField, VideoField
from invokeai.app.invocations.primitives import ImageCollectionOutput, ImageOutput, VideoOutput
from invokeai.app.invocations.remote_worker import remote_media, remote_nodes, worker_pool
from invokeai.app.invocations.remote_worker.remote_client import RemoteInvokeClient, RemoteInvokeError
from invokeai.app.invocations.workflow_return import WorkflowReturnOutput
from invokeai.app.services.board_access.board_access_common import BoardRole, GeneralAccess
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.shared.database.schema.boards import board_members
from invokeai.app.services.shared.database.schema.users import users


def test_extract_video_names_from_native_and_list_results():
    item = {
        "session": {
            "results": {
                "video": {"video": {"video_name": "one.mp4"}},
                "batch": {"videos": [{"video_name": "two.mp4"}, {"video_name": "one.mp4"}]},
                "image": {"image": {"image_name": "unrelated.png"}},
            }
        }
    }
    assert RemoteInvokeClient.extract_video_names(item) == ["one.mp4", "two.mp4"]
    assert RemoteInvokeClient.extract_image_names(item) == ["unrelated.png"]
    assert (
        RemoteInvokeClient.extract_image_names(
            {"session": {"results": {"video": {"video": {"video_name": "one.mp4"}}}}}
        )
        == []
    )


def test_extract_image_names_includes_intermediate_and_list_outputs():
    item = {
        "session": {
            "graph": {"nodes": {"draft": {"is_intermediate": True}}},
            "results": {
                "draft": {"image": {"image_name": "draft.png"}},
                "final": {"images": [{"image_name": "final.png"}, {"image_name": "draft.png"}]},
            },
        }
    }
    assert RemoteInvokeClient.extract_image_names(item) == ["draft.png", "final.png"]


def _completed_item(results, mapping=None, *, item_id=42, session_id="worker-session", nodes=None):
    mapping = mapping or {}
    return {
        "item_id": item_id,
        "status": "completed",
        "session_id": session_id,
        "queue_id": "default",
        "batch_id": "worker-batch",
        "user_id": "worker-owner",
        "session": {
            "id": session_id,
            "graph": {"nodes": nodes if nodes is not None else {mapping.get(node, node): {} for node in results}},
            "prepared_source_mapping": mapping,
            "results": results,
        },
    }


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_media, "probe_video_with_codec", lambda _path: (640, 480, 1.5, 24.0, "h264"))
    saved = []

    def create_video(**kwargs):
        saved.append((kwargs, Path(kwargs["source_path"]).read_bytes()))
        return SimpleNamespace(video_name="primary.mp4")

    services = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=False, outputs_path=tmp_path),
        session_queue=SimpleNamespace(get_queue_item=Mock(return_value=SimpleNamespace(status="in_progress"))),
        videos=SimpleNamespace(create=Mock(side_effect=create_video)),
        images=SimpleNamespace(create=Mock()),
        logger=SimpleNamespace(info=Mock(), warning=Mock()),
    )
    client = Mock()
    client.extract_image_names.return_value = []
    client.extract_video_names.return_value = ["remote.mp4"]
    client.get_image_dto.return_value = {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "image-output",
    }
    client.get_video_dto.return_value = {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "video-output",
    }
    client.download_video.side_effect = lambda _name, destination, **kwargs: destination.write_bytes(
        b"mp4 fixture bytes"
    )
    client.get_image_metadata.return_value = None
    client.get_video_metadata.return_value = None
    queue_item = SimpleNamespace(
        item_id=321, user_id="owner", project_id="project-1", workflow=None, session=None, session_id="session"
    )
    invocation = SimpleNamespace(id="node")
    return services, client, queue_item, invocation, saved, tmp_path


def import_video(environment, *, keep=False):
    services, client, queue_item, invocation, *_ = environment
    settings = worker_pool.PoolSettings(
        mode="Distributed",
        workers=(),
        result_destination="gallery",
        local_gallery_board_id="board-1",
        keep_remote_copies=keep,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.75,
        timeout_seconds=14400,
    )
    images, videos = worker_pool._import_completed(
        services,
        queue_item,
        invocation,
        settings,
        client,
        _completed_item(
            {
                "image-output": {"image": {"image_name": "remote.png"}},
                "video-output": {"video": {"video_name": "remote.mp4"}},
            }
        ),
        {"video-output": "board-1"},
    )
    return [*images, *videos]


def test_video_only_import_uses_configured_outputs_and_native_service(environment):
    services, client, _item, _invocation, saved, output_path = environment
    assert import_video(environment) == [SimpleNamespace(video_name="primary.mp4")]
    assert len(saved) == 1
    args, data = saved[0]
    assert data == b"mp4 fixture bytes"
    assert args["source_path"].parent == output_path / "videos"
    assert args["width"] == 640 and args["duration"] == 1.5 and args["fps"] == 24
    assert args["board_id"] == "board-1" and args["user_id"] == "owner"
    assert args["project_id"] == "project-1"
    assert args["is_intermediate"] is False
    assert args["strict_provenance"] is True
    assert list((output_path / "videos").glob(".irw_remote_*")) == []
    # Import alone must not delete the worker output before queue settlement.
    client.delete_video.assert_not_called()
    services.images.create.assert_not_called()


def test_mixed_image_video_import_retains_image_behavior(environment):
    services, client, *_rest = environment
    client.extract_image_names.return_value = ["remote.png"]
    services.images.create.return_value = SimpleNamespace(image_name="primary.png")
    imported = import_video(environment)
    assert [getattr(dto, "image_name", None) or getattr(dto, "video_name", None) for dto in imported] == [
        "primary.png",
        "primary.mp4",
    ]
    services.images.create.assert_called_once()
    assert services.images.create.call_args.kwargs["project_id"] == "project-1"
    assert services.images.create.call_args.kwargs["is_intermediate"] is False
    client.delete_image.assert_not_called()
    client.delete_video.assert_not_called()


@pytest.mark.parametrize("revoked", [False, True])
@pytest.mark.parametrize("media", ["image", "video"])
def test_mixed_output_boards_preserve_privacy(environment, mock_invoker, mock_sqlite_database, revoked, media):
    services, client, queue_item, invocation, *_ = environment
    native = mock_invoker.services
    with mock_sqlite_database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [{"user_id": user, "email": f"{user}@test.com", "password_hash": "-"} for user in ("owner", "board-owner")],
        )
    shared = native.board_records.save("Shared", "board-owner").board_id
    private = native.board_records.save("Private", "board-owner").board_id
    native.board_records.update(shared, BoardChanges(general_access=GeneralAccess.Contributor))
    with mock_sqlite_database.begin(write=True) as conn:
        conn.execute(insert(board_members).values(board_id=private, user_id="owner", role=BoardRole.Contributor.value))
    services.configuration.multiuser = True
    services.users = native.users
    services.board_access = native.board_access

    nodes = {
        "shared": {"is_intermediate": False, "board": {"board_id": shared}},
        "private": {"is_intermediate": False, "board": {"board_id": private}},
        "loose": {"is_intermediate": False, "board": None},
        "draft": {"is_intermediate": True, "board": None},
    }
    queue_item.model_dump = Mock(return_value={"session": {"graph": {"nodes": nodes, "edges": []}}})
    settings = worker_pool.PoolSettings(
        mode="Distributed",
        workers=(),
        result_destination="gallery",
        local_gallery_board_id=shared,
        keep_remote_copies=False,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.75,
        timeout_seconds=14400,
    )
    remote_graph, boards = worker_pool._build_remote_graph(queue_item, settings, services)
    assert all(node["board"] is None for node in remote_graph["nodes"].values())
    assert nodes["private"]["board"] == {"board_id": private}

    if revoked:
        with mock_sqlite_database.begin(write=True) as conn:
            conn.execute(delete(board_members).where(board_members.c.board_id == private))

    suffix = "png" if media == "image" else "mp4"
    key = f"{media}_name"
    names = [f"{node}.{suffix}" for node in ("shared", "loose", "unknown", "private", "draft")]
    results = {
        f"{node}-exec": {media: {key: name}}
        for node, name in zip(("shared", "loose", "unknown", "private", "draft"), names, strict=True)
    }
    # A downstream reference is not the producer of the private output.
    results["shared-alias"] = {media: {key: f"private.{suffix}"}}
    completed = _completed_item(
        results,
        {
            "shared-exec": "shared",
            "private-exec": "private",
            "loose-exec": "loose",
            "shared-alias": "shared",
            "unknown-exec": "shared",
            "draft-exec": "draft",
        },
        nodes=remote_graph["nodes"],
    )
    records = {
        name: {
            "is_intermediate": name == f"draft.{suffix}",
            "session_id": "worker-session",
            "node_id": f"{name.split('.')[0]}-exec",
        }
        for name in names
    }
    records[f"unknown.{suffix}"]["session_id"] = "other-session"
    client.extract_image_names.side_effect = RemoteInvokeClient.extract_image_names
    client.extract_video_names.side_effect = RemoteInvokeClient.extract_video_names
    lookup = getattr(client, f"get_{media}_dto")
    lookup.side_effect = records.__getitem__
    sink = services.images.create if media == "image" else services.videos.create
    if media == "image":
        sink.return_value = SimpleNamespace(image_name="primary.png")

    def run_import():
        return worker_pool._import_completed(
            services,
            queue_item,
            invocation,
            settings,
            client,
            completed,
            boards,
            **{f"input_{media}s": {f"unknown.{suffix}": f"primary-input.{suffix}"}},
        )

    if revoked:
        with pytest.raises(PermissionError):
            run_import()
    else:
        run_import()
    expected_boards = [shared, None] + ([] if revoked else [private])
    assert [call.kwargs["board_id"] for call in sink.call_args_list] == expected_boards
    assert [call.kwargs["node_id"] for call in sink.call_args_list][:2] == ["shared", "loose"]
    assert lookup.call_count == len(names) - 1
    if not revoked:
        assert sink.call_args.kwargs["node_id"] == "private"


def _link_completed_child(parent, child, *, depth, root_id):
    call_id = f"call-{child['item_id']}"
    parent["session"]["graph"]["nodes"]["call"] = {}
    parent["session"]["workflow_call_history"] = [
        {
            "id": call_id,
            "status": "completed",
            "parent_session_id": parent["session_id"],
            "source_call_node_id": "call",
            "depth": depth,
            "child_item_ids": [child["item_id"]],
            "completed_child_item_ids": [child["item_id"]],
            "child_session_ids": [child["session_id"]],
        }
    ]
    child.update(
        parent_item_id=parent["item_id"],
        parent_session_id=parent["session_id"],
        root_item_id=root_id,
        workflow_call_id=call_id,
        workflow_call_depth=depth,
    )


def _import_returned_media(environment, completed, *, canvas=False, boards=None, **kwargs):
    services, client, queue_item, invocation, *_ = environment
    settings = worker_pool.PoolSettings(
        mode="Distributed",
        workers=(),
        result_destination="canvas" if canvas else "gallery",
        local_gallery_board_id="shared-board",
        keep_remote_copies=False,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.75,
        timeout_seconds=14400,
    )
    client.extract_image_names.side_effect = RemoteInvokeClient.extract_image_names
    client.extract_video_names.side_effect = RemoteInvokeClient.extract_video_names
    worker_pool._import_completed(services, queue_item, invocation, settings, client, completed, boards or {}, **kwargs)
    return settings


@pytest.mark.parametrize("include_single", [False, True])
@pytest.mark.parametrize("shape", ["collection", "workflow_return"])
def test_native_media_outputs_are_imported_without_omissions(environment, shape, include_single):
    services, client, _, _, saved, _ = environment
    images = [ImageField(image_name="first.png"), ImageField(image_name="second.png")]
    video = VideoField(video_name="native.mp4")
    collection = ImageCollectionOutput(collection=[*images, images[0]])
    expected_images = ["first.png", "second.png"]
    expected_videos = []

    if shape == "collection":
        completed = _completed_item(
            {"collection-exec": collection.model_dump(mode="json")},
            {"collection-exec": "collection"},
        )
        image_dtos = {
            name: {"session_id": "worker-session", "node_id": "collection-exec", "is_intermediate": False}
            for name in expected_images
        }
        expected_image_sources = ["collection", "collection"]
        expected_image_boards = ["collection-board", "collection-board"]
        expected_deleted_images = expected_images.copy()
    else:
        returned = WorkflowReturnOutput(values={"images": [*images, images[0]], "nested": {"video": video}})
        completed = _completed_item(
            {"call-exec": returned.model_dump(mode="json")},
            {"call-exec": "call"},
        )
        child = _completed_item(
            {
                "collection-exec": collection.model_dump(mode="json"),
                "video-exec": VideoOutput(
                    video=video, width=640, height=480, num_frames=36, fps=24, duration=1.5
                ).model_dump(mode="json"),
                "return-exec": returned.model_dump(mode="json"),
            },
            {"collection-exec": "collection", "video-exec": "video", "return-exec": "return"},
            item_id=43,
            session_id="child-session",
        )
        _link_completed_child(completed, child, depth=1, root_id=42)
        client.get_item.return_value = child
        image_dtos = {
            name: {"session_id": "child-session", "node_id": "collection-exec", "is_intermediate": False}
            for name in expected_images
        }
        client.get_video_dto.return_value = {
            "session_id": "child-session",
            "node_id": "video-exec",
            "is_intermediate": False,
        }
        expected_videos = ["native.mp4"]
        expected_image_sources = ["call", "call"]
        expected_image_boards = [None, None]
        expected_deleted_images = []

    if include_single:
        completed["session"]["results"]["single-exec"] = ImageOutput(
            image=ImageField(image_name="single.png"), width=64, height=64
        ).model_dump(mode="json")
        completed["session"]["prepared_source_mapping"]["single-exec"] = "single"
        completed["session"]["graph"]["nodes"]["single"] = {}
        image_dtos["single.png"] = {"session_id": "worker-session", "node_id": "single-exec", "is_intermediate": False}
        expected_images.append("single.png")
        expected_image_sources.append("single")
        expected_image_boards.append("single-board")
        expected_deleted_images.append("single.png")

    client.get_image_dto.side_effect = image_dtos.__getitem__
    payloads = {name: object() for name in expected_images}
    client.download_image.side_effect = payloads.__getitem__
    services.images.create.side_effect = [SimpleNamespace(image_name=f"primary-{name}") for name in expected_images]
    imported = ([], [])
    settings = _import_returned_media(
        environment,
        completed,
        boards={"collection": "collection-board", "single": "single-board"},
        imported=imported,
    )

    # Real native output serialization and provenance must lead to a save of every
    # unique generated output, even when another output would make the job look successful.
    assert [dto.image_name for dto in imported[0]] == [f"primary-{name}" for name in expected_images]
    assert [dto.video_name for dto in imported[1]] == (["primary.mp4"] if expected_videos else [])
    assert [call.args[0] for call in client.download_image.call_args_list] == expected_images
    assert [call.args[0] for call in client.download_video.call_args_list] == expected_videos
    assert [call.kwargs["image"] for call in services.images.create.call_args_list] == [
        payloads[name] for name in expected_images
    ]
    assert [call.kwargs["node_id"] for call in services.images.create.call_args_list] == expected_image_sources
    assert [call.kwargs["board_id"] for call in services.images.create.call_args_list] == expected_image_boards
    if shape == "workflow_return":
        client.get_item.assert_called_once_with(43, "default")
        assert len(saved) == 1 and saved[0][1] == b"mp4 fixture bytes"
        assert saved[0][0]["node_id"] == "call" and saved[0][0]["board_id"] is None
    else:
        client.get_item.assert_not_called()
        services.videos.create.assert_not_called()

    client.delete_image.assert_not_called()
    client.delete_video.assert_not_called()
    worker_pool._cleanup_completed_remote_media(services, settings, client, completed)
    assert [call.args[0] for call in client.delete_image.call_args_list] == expected_deleted_images
    # Verified child outputs are imported, but not removed by root cleanup.
    client.delete_video.assert_not_called()


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("invalid", [None, "owner", "parent", "root", "call", "missing", "producer"])
def test_returned_child_media_requires_verified_lineage(environment, media, depth, invalid):
    services, client, *_ = environment
    name = "returned.png" if media == "image" else "returned.mp4"
    field = ImageField(image_name=name) if media == "image" else VideoField(video_name=name)
    returned = WorkflowReturnOutput(values={"named": [field]}).model_dump(mode="json")
    root = _completed_item({"call-exec": returned}, {"call-exec": "call"})
    # Deliberately collide with a different primary node's board assignment.
    root["session"]["graph"]["nodes"]["shared"] = {}
    leaf = _completed_item(
        {"producer-exec": {media: field.model_dump(mode="json")}},
        {"producer-exec": "shared"},
        item_id=44,
        session_id="leaf-session",
    )
    children = {44: leaf}
    if depth == 2:
        middle = _completed_item({"call-exec": returned}, {"call-exec": "call"}, item_id=43, session_id="middle")
        _link_completed_child(root, middle, depth=1, root_id=42)
        _link_completed_child(middle, leaf, depth=2, root_id=42)
        children[43] = middle
    else:
        _link_completed_child(root, leaf, depth=1, root_id=42)
    if invalid == "owner":
        leaf["user_id"] = "another-account"
    elif invalid == "parent":
        leaf["parent_session_id"] = "unrelated-parent"
    elif invalid == "root":
        leaf["root_item_id"] = 999
    elif invalid == "call":
        leaf["workflow_call_id"] = "different-call"
    elif invalid == "missing":
        del children[44]
    elif invalid == "producer":
        leaf["session"]["results"]["producer-exec"] = {media: {f"{media}_name": "different"}}

    def fetch_child(item_id, queue_id):
        assert queue_id == "default"
        if item_id not in children:
            raise RemoteInvokeError("Child queue item no longer exists")
        return children[item_id]

    client.get_item.side_effect = fetch_child
    lookup = getattr(client, f"get_{media}_dto")
    lookup.return_value = {"session_id": "leaf-session", "node_id": "producer-exec", "is_intermediate": False}
    sink = services.images.create if media == "image" else services.videos.create
    if invalid is not None:
        with pytest.raises(RemoteInvokeError):
            _import_returned_media(environment, root, boards={"shared": "shared-board"})
        sink.assert_not_called()
        getattr(client, f"download_{media}").assert_not_called()
        return

    settings = _import_returned_media(environment, root, boards={"shared": "shared-board"})
    sink.assert_called_once()
    assert sink.call_args.kwargs["board_id"] is None
    assert sink.call_args.kwargs["node_id"] == "call"
    assert client.get_item.call_count == depth
    worker_pool._cleanup_completed_remote_media(services, settings, client, root)
    getattr(client, f"delete_{media}").assert_not_called()


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize("canvas", [False, True])
@pytest.mark.parametrize("provenance", ["foreign-session", "missing-session", "unknown-node", "wrong-producer"])
def test_unverified_references_are_not_imported_or_used_as_canvas_fallback(environment, media, canvas, provenance):
    services, client, *_ = environment
    name = "unrelated.png" if media == "image" else "unrelated.mp4"
    item = _completed_item(
        {
            "producer": {"value": 123},
            "alias": WorkflowReturnOutput(values={"named": {f"{media}_name": name}}).model_dump(mode="json"),
        }
    )
    dto = {"session_id": "worker-session", "node_id": "producer", "is_intermediate": False}
    if provenance == "foreign-session":
        dto["session_id"] = "another-session"
    elif provenance == "missing-session":
        del dto["session_id"]
    elif provenance == "unknown-node":
        dto["node_id"] = "unrecognized"
    # If Canvas falls back, it must still reject an unverified intermediate.
    if canvas:
        dto["is_intermediate"] = True
    lookup = getattr(client, f"get_{media}_dto")
    lookup.return_value = dto
    with pytest.raises(RemoteInvokeError, match="unverified remote"):
        _import_returned_media(environment, item, canvas=canvas)
    services.images.create.assert_not_called()
    services.videos.create.assert_not_called()
    getattr(client, f"download_{media}").assert_not_called()


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize("worker_intermediate", [False, True])
def test_canvas_import_uses_only_verified_outputs(environment, media, worker_intermediate):
    services, client, *_ = environment
    suffix = "png" if media == "image" else "mp4"
    item = _completed_item(
        {
            "valid": {media: {f"{media}_name": f"valid.{suffix}"}},
            "alias": {media: {f"{media}_name": f"old.{suffix}"}},
        }
    )
    lookup = getattr(client, f"get_{media}_dto")
    lookup.return_value = {"session_id": "worker-session", "node_id": "valid", "is_intermediate": worker_intermediate}
    _import_returned_media(
        environment, item, canvas=True, **{f"input_{media}s": {f"old.{suffix}": f"primary-input.{suffix}"}}
    )
    lookup.assert_called_once_with(f"valid.{suffix}")
    getattr(client, f"download_{media}").assert_called_once()
    assert getattr(client, f"download_{media}").call_args.args[0] == f"valid.{suffix}"
    sink = services.images.create if media == "image" else services.videos.create
    assert sink.call_args.kwargs["board_id"] is None
    if media == "image":
        assert sink.call_args.kwargs["is_intermediate"] is True


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize("canvas", [False, True])
@pytest.mark.parametrize("bad_field", ["session_id", "node_id", "is_intermediate"])
def test_mixed_verified_and_invalid_results_fail_before_import(environment, media, canvas, bad_field):
    services, client, *_ = environment
    suffix = "png" if media == "image" else "mp4"
    item = _completed_item({node: {media: {f"{media}_name": f"{node}.{suffix}"}} for node in ("valid", "invalid")})
    invalid = {"session_id": "worker-session", "node_id": "invalid", "is_intermediate": False}
    invalid[bad_field] = None
    lookup = getattr(client, f"get_{media}_dto")
    lookup.side_effect = [
        {"session_id": "worker-session", "node_id": "valid", "is_intermediate": canvas},
        invalid,
    ]
    with pytest.raises(RemoteInvokeError, match="Cannot (import|determine)"):
        _import_returned_media(environment, item, canvas=canvas)
    services.images.create.assert_not_called()
    services.videos.create.assert_not_called()
    getattr(client, f"download_{media}").assert_not_called()


@pytest.mark.parametrize("media", ["image", "video"])
@pytest.mark.parametrize("include_root", [False, True])
def test_unreturned_child_gallery_outputs_are_imported(environment, media, include_root):
    services, client, *_ = environment
    suffix = "png" if media == "image" else "mp4"
    child_name = f"child.{suffix}"
    root_name = f"root.{suffix}"
    root_results = {"call": WorkflowReturnOutput(values={"count": 1}).model_dump(mode="json")}
    if include_root:
        root_results["root"] = {media: {f"{media}_name": root_name}}
    root = _completed_item(root_results)
    # Include an existing worker reference and an intermediate that the parent never returns.
    names = [child_name, f"draft.{suffix}", f"reference.{suffix}"]
    child = _completed_item(
        {f"producer-{i}": {media: {f"{media}_name": name}} for i, name in enumerate(names)},
        item_id=43,
        session_id="child-session",
    )
    _link_completed_child(root, child, depth=1, root_id=42)
    client.get_item.return_value = child
    records = {
        name: {"session_id": "child-session", "node_id": f"producer-{i}", "is_intermediate": i == 1}
        for i, name in enumerate(names)
    }
    records[names[2]]["session_id"] = "unrelated-session"
    records[root_name] = {"session_id": "worker-session", "node_id": "root", "is_intermediate": False}
    lookup = getattr(client, f"get_{media}_dto")
    lookup.side_effect = records.__getitem__
    sink = services.images.create if media == "image" else services.videos.create
    expected = ([root_name] if include_root else []) + [child_name]
    _import_returned_media(environment, root, boards={"root": "root-board", "producer-0": "unrelated-board"})
    assert [call.args[0] for call in getattr(client, f"download_{media}").call_args_list] == expected
    assert [call.kwargs["node_id"] for call in sink.call_args_list] == (["root"] if include_root else []) + ["call"]
    expected_boards = (["root-board"] if include_root else []) + [None]
    assert [call.kwargs["board_id"] for call in sink.call_args_list] == expected_boards
    assert lookup.call_count == len(names) + int(include_root)


@pytest.mark.parametrize("intermediate", [False, True])
def test_unreturned_child_media_cannot_be_canvas_fallback(environment, intermediate):
    services, client, *_ = environment
    root = _completed_item({"call": WorkflowReturnOutput(values={"count": 1}).model_dump(mode="json")})
    child = _completed_item(
        {"producer": {"image": {"image_name": "draft.png"}}}, item_id=43, session_id="child-session"
    )
    _link_completed_child(root, child, depth=1, root_id=42)
    client.get_item.return_value = child
    client.get_image_dto.return_value = {
        "session_id": "child-session",
        "node_id": "producer",
        "is_intermediate": intermediate,
    }
    with pytest.raises(RemoteInvokeError, match="without an importable"):
        _import_returned_media(environment, root, canvas=True)
    services.images.create.assert_not_called()
    client.get_image_dto.assert_not_called()
    client.download_image.assert_not_called()


def test_completed_workflow_with_more_than_256_children_imports_root_output(environment):
    services, client, *_ = environment
    root = _completed_item({"root": {"image": {"image_name": "root.png"}}})
    children = {
        i: _completed_item({"scalar": {"value": i}}, item_id=i, session_id=f"child-{i}") for i in range(43, 300)
    }
    first = children[43]
    _link_completed_child(root, first, depth=1, root_id=42)
    call = root["session"]["workflow_call_history"][0]
    for child in children.values():
        child.update(
            parent_item_id=42,
            parent_session_id=root["session_id"],
            root_item_id=42,
            workflow_call_id=call["id"],
            workflow_call_depth=1,
        )
    call.update(
        child_item_ids=list(children),
        completed_child_item_ids=list(children),
        child_session_ids=[child["session_id"] for child in children.values()],
    )
    client.get_item.side_effect = lambda item_id, _queue_id: children[item_id]
    client.get_image_dto.return_value = {"session_id": "worker-session", "node_id": "root", "is_intermediate": False}
    _import_returned_media(environment, root)
    assert client.get_item.call_count == 257
    client.download_image.assert_called_once_with("root.png")
    services.images.create.assert_called_once()


@pytest.mark.parametrize("interruption", ["timeout", "cancellation"])
def test_completed_descendant_retrieval_stops_before_import(environment, monkeypatch, interruption):
    services, client, *_ = environment
    root = _completed_item({"root": {"image": {"image_name": "root.png"}}})
    middle = _completed_item({}, item_id=43, session_id="middle")
    leaf = _completed_item({}, item_id=44, session_id="leaf")
    _link_completed_child(root, middle, depth=1, root_id=42)
    _link_completed_child(middle, leaf, depth=2, root_id=42)
    clock = [0.0]
    monkeypatch.setattr(worker_pool.time, "monotonic", lambda: clock[0])

    def fetch_child(item_id, _queue_id):
        assert item_id == 43
        if interruption == "timeout":
            clock[0] = 14401.0
        else:
            services.session_queue.get_queue_item.return_value.status = "canceled"
        return middle

    client.get_item.side_effect = fetch_child
    if interruption == "timeout":
        with pytest.raises(RemoteInvokeError, match="Timed out verifying"):
            _import_returned_media(environment, root)
    else:
        with pytest.raises(worker_pool._RemoteImportCanceled):
            _import_returned_media(environment, root)
    client.get_item.assert_called_once_with(43, "default")
    client.get_image_dto.assert_not_called()
    services.images.create.assert_not_called()


@pytest.mark.parametrize("item_id, queue_id", [(42, "default"), (43, "default"), (42, "other"), (None, "default")])
def test_worker_queue_reads_validate_dispatch_identity(item_id, queue_id):
    client = object.__new__(RemoteInvokeClient)
    response = {"item_id": item_id, "queue_id": queue_id, "status": "completed"}
    client._request_json = Mock(return_value=response)
    if item_id == 42 and queue_id == "default":
        assert client.get_item(42) == response
    else:
        with pytest.raises(RemoteInvokeError, match="queue item identity"):
            client.get_item(42)
    client._request_json.assert_called_once_with("GET", "/api/v1/queue/default/i/42")


def test_upload_input_video_streams_multipart_and_returns_remote_name(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video-bytes")

    client = object.__new__(RemoteInvokeClient)
    client._request = Mock(return_value=b'{"video_name":"remote-input.mp4"}')

    assert client.upload_input_video(source) == "remote-input.mp4"

    call = client._request.call_args
    assert call.args[0] == "POST"
    assert call.args[1] == "/api/v1/videos/upload?video_category=user&is_intermediate=true"
    assert call.kwargs["content_type"].startswith("multipart/form-data; boundary=irw-")
    assert call.kwargs["content_length"] > source.stat().st_size
    body = b"".join(call.kwargs["body"])
    assert b'filename="remote-input.mp4"' in body
    assert b"video-bytes" in body


def test_transfer_source_videos_uploads_once_and_remaps_all_references(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")

    context = SimpleNamespace(
        videos=SimpleNamespace(get_path=Mock(return_value=source)),
        logger=SimpleNamespace(debug=Mock(), info=Mock()),
    )
    client = SimpleNamespace(upload_input_video=Mock(return_value="remote.mp4"))
    graph = {
        "nodes": {
            "source": {"video": {"video_name": "local.mp4"}},
            "nested": {"clips": [{"video_name": "local.mp4"}]},
        }
    }

    uploaded_to_primary: dict[str, str] = {}
    remote_nodes._transfer_source_videos_to_remote(
        context=context,
        remote_client=client,
        graph=graph,
        video_names=["local.mp4"],
        remote_index=1,
        uploaded_to_primary=uploaded_to_primary,
    )

    context.videos.get_path.assert_called_once_with("local.mp4")
    client.upload_input_video.assert_called_once_with(source)
    assert uploaded_to_primary == {"remote.mp4": "local.mp4"}
    assert graph["nodes"]["source"]["video"]["video_name"] == "remote.mp4"
    assert graph["nodes"]["nested"]["clips"][0]["video_name"] == "remote.mp4"


def test_video_client_uses_existing_authenticated_transport(tmp_path):
    client = object.__new__(RemoteInvokeClient)
    client._request = Mock(return_value=b"mp4")
    client._request_json = Mock(return_value={"is_intermediate": False})
    destination = tmp_path / "download.mp4"
    check_canceled = Mock()
    client.download_video("a b.mp4", destination, check_canceled=check_canceled)
    client._request.assert_called_once_with(
        "GET",
        "/api/v1/videos/i/a%20b.mp4/full",
        response_path=destination,
        check_canceled=check_canceled,
    )
    client.get_video_dto("a b.mp4")
    client._request_json.assert_called_with("GET", "/api/v1/videos/i/a%20b.mp4")
    client.delete_video("a b.mp4")
    client._request_json.assert_called_with("DELETE", "/api/v1/videos/i/a%20b.mp4")


def test_cancel_during_video_download_preserves_remote_output(environment):
    services, client, *_ = environment

    def download(_name, destination, **kwargs):
        destination.write_bytes(b"mp4 fixture bytes")
        services.session_queue.get_queue_item.return_value.status = "canceled"

    client.download_video.side_effect = download

    with pytest.raises(worker_pool._RemoteImportCanceled):
        import_video(environment)

    services.videos.create.assert_not_called()
    client.delete_video.assert_not_called()


def test_failed_import_keeps_remote_video_and_cleans_staging(environment):
    services, client, _item, _invocation, _saved, output_path = environment
    services.videos.create.side_effect = RuntimeError("disk full")
    with pytest.raises(RuntimeError, match="disk full"):
        import_video(environment)
    client.delete_video.assert_not_called()
    assert list((output_path / "videos").glob(".irw_remote_*")) == []


def test_remote_metadata_client_preserves_json_objects_and_null():
    import json

    client = object.__new__(RemoteInvokeClient)
    client._request_json_value = Mock(
        side_effect=[
            {"prompt": "rabbit", "seed": 42, "unicode": "🐰"},
            {"prompt": "video", "fps": 24},
            None,
            None,
        ]
    )
    assert json.loads(client.get_image_metadata("a b.png")) == {"prompt": "rabbit", "seed": 42, "unicode": "🐰"}
    assert json.loads(client.get_video_metadata("x y.mp4")) == {"prompt": "video", "fps": 24}
    assert client.get_image_metadata("blank.png") is None
    assert client.get_video_metadata("blank.mp4") is None
    assert client._request_json_value.call_args_list[0].args == ("GET", "/api/v1/images/i/a%20b.png/metadata")
    assert client._request_json_value.call_args_list[1].args == ("GET", "/api/v1/videos/i/x%20y.mp4/metadata")


def test_remote_source_node_id_is_preserved_on_local_image_record(environment):
    services, client, queue_item, invocation, *_ = environment
    client.extract_image_names.return_value = ["remote.png"]
    client.extract_video_names.return_value = []
    client.get_image_dto.return_value = {
        "is_intermediate": False,
        "session_id": "worker-session",
        "node_id": "image-exec",
    }
    services.images.create.return_value = SimpleNamespace(image_name="primary.png")

    settings = worker_pool.PoolSettings(
        mode="Distributed",
        workers=(),
        result_destination="gallery",
        local_gallery_board_id="",
        keep_remote_copies=True,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.75,
        timeout_seconds=14400,
    )
    worker_pool._import_completed(
        services,
        queue_item,
        invocation,
        settings,
        client,
        _completed_item(
            {"image-exec": {"image": {"image_name": "remote.png"}}},
            {"image-exec": "canvas_output"},
        ),
        {},
    )

    assert services.images.create.call_args.kwargs["node_id"] == "canvas_output"


def test_remote_image_and_video_metadata_reaches_local_services(environment):
    import json

    services, client, *_ = environment
    client.extract_image_names.return_value = ["remote.png"]
    services.images.create.return_value = SimpleNamespace(image_name="primary.png")
    client.get_image_metadata.return_value = json.dumps({"prompt": "image", "seed": 15})
    client.get_video_metadata.return_value = json.dumps({"prompt": "video", "seed": 27})
    import_video(environment, keep=True)
    assert json.loads(services.images.create.call_args.kwargs["metadata"]) == {"prompt": "image", "seed": 15}
    assert json.loads(services.videos.create.call_args.kwargs["metadata"]) == {"prompt": "video", "seed": 27}
    client.delete_image.assert_not_called()
    client.delete_video.assert_not_called()


@pytest.mark.parametrize("outcome", ["completed", "partial-upload", "ambiguous-upload"])
def test_input_media_names_round_trip_through_dispatch_and_import(environment, monkeypatch, outcome):
    import json
    from copy import deepcopy

    services, client, queue_item, invocation, _, tmp_path = environment
    services.logger.debug = Mock()
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"primary video")
    source_image = object()
    metadata = {
        "first_frame": {"image_name": "primary-frame.png"},
        "nested": [{"source_video": {"video_name": "primary-source.mp4"}}, {"image_name": "primary-frame.png"}],
        "prompt": "worker-input.png worker-input.mp4",
    }
    graph = {"id": "primary-graph", "nodes": {"source": {"metadata": metadata}}, "edges": []}
    if outcome == "ambiguous-upload":
        graph["nodes"]["second"] = {"image": {"image_name": "second-frame.png"}}
    original = deepcopy(graph)
    queue_item.session = SimpleNamespace(graph=graph)
    queue_item.model_dump = Mock(return_value={"session": {"graph": graph}})
    context = SimpleNamespace(
        _services=services,
        images=SimpleNamespace(
            get_pil=Mock(side_effect={"primary-frame.png": source_image, "second-frame.png": object()}.__getitem__)
        ),
        videos=SimpleNamespace(get_path=Mock(side_effect={"primary-source.mp4": source_video}.__getitem__)),
        logger=services.logger,
    )
    monkeypatch.setattr(worker_pool, "_build_context", lambda *_: context)
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: client)
    monkeypatch.setattr(worker_pool, "_helper_for_queue_item", lambda *_: invocation)
    monkeypatch.setattr(worker_pool, "_emit_started", lambda *_: queue_item)
    monkeypatch.setattr(worker_pool, "_emit_progress", lambda *_, **__: None)
    monkeypatch.setattr(worker_pool, "_emit_result", lambda *_, **__: None)
    client.upload_input_image.return_value = "worker-input.png"
    client.upload_input_video.return_value = "worker-input.mp4"
    settings = worker_pool.PoolSettings(
        mode="Distributed",
        workers=(),
        result_destination="gallery",
        local_gallery_board_id="",
        keep_remote_copies=False,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.75,
        timeout_seconds=60,
    )
    worker = worker_pool.WorkerSpec(url="http://worker.test", name="Remote 1", slot=1)
    if outcome == "partial-upload":
        client.upload_input_video.side_effect = RemoteInvokeError("video upload failed")
    if outcome != "completed":
        with pytest.raises(RemoteInvokeError, match="video upload failed|same upload name"):
            worker_pool._run_remote_job(services, queue_item, settings, worker)
        client.enqueue_graph.assert_not_called()
        client.delete_image.assert_called_once_with("worker-input.png")
        client.delete_video.assert_not_called()
        assert graph == original
        return

    # Simulate the worker deriving output metadata from the graph it actually receives.
    # New output names and unrelated strings must not be rewritten on return.
    def enqueue(**kwargs):
        sent = kwargs["graph"]["nodes"]["source"]["metadata"]
        assert sent["first_frame"] == {"image_name": "worker-input.png"}
        assert sent["nested"] == [
            {"source_video": {"video_name": "worker-input.mp4"}},
            {"image_name": "worker-input.png"},
        ]
        returned = deepcopy(sent)
        returned["generated"] = [{"image_name": "remote.png"}, {"video_name": "remote.mp4"}]
        returned["other"] = {"image_name": "worker-input.mp4", "video_name": "worker-input.png"}
        client.get_image_metadata.return_value = json.dumps(returned)
        client.get_video_metadata.return_value = json.dumps(returned)
        return 42

    client.enqueue_graph.side_effect = enqueue
    client.get_item.return_value = _completed_item(
        {
            "image-output": {"image": {"image_name": "remote.png"}},
            "video-output": {"video": {"video_name": "remote.mp4"}},
        }
    )
    client.extract_image_names.side_effect = RemoteInvokeClient.extract_image_names
    client.extract_video_names.side_effect = RemoteInvokeClient.extract_video_names
    services.images.create.return_value = SimpleNamespace(image_name="local.png", width=64, height=64)
    save_video = services.videos.create.side_effect

    def create_video(**kwargs):
        dto = save_video(**kwargs)
        return SimpleNamespace(video_name=dto.video_name, width=640, height=480, duration=1.5, fps=24)

    services.videos.create.side_effect = create_video
    services.session_queue.complete_queue_item = Mock(return_value=SimpleNamespace(status="completed"))
    services.session_queue.save_queue_item_session = Mock()
    expected = deepcopy(metadata)
    expected["generated"] = [{"image_name": "remote.png"}, {"video_name": "remote.mp4"}]
    expected["other"] = {"image_name": "worker-input.mp4", "video_name": "worker-input.png"}
    worker_inputs = {"worker-input.png", "worker-input.mp4"}

    def delete_input(name):
        if name in worker_inputs:
            # Both native save boundaries must already have the restored metadata.
            for sink in (services.images.create, services.videos.create):
                assert json.loads(sink.call_args.kwargs["metadata"]) == expected
            worker_inputs.remove(name)

    client.delete_image.side_effect = delete_input
    client.delete_video.side_effect = delete_input
    assert worker_pool._run_remote_job(services, queue_item, settings, worker) == "completed"
    assert not worker_inputs
    assert graph == original
    context.images.get_pil.assert_called_once_with("primary-frame.png")
    context.videos.get_path.assert_called_once_with("primary-source.mp4")
    client.upload_input_image.assert_called_once_with(source_image)
    client.upload_input_video.assert_called_once_with(source_video)
    for sink in (services.images.create, services.videos.create):
        restored = json.loads(sink.call_args.kwargs["metadata"])
        assert restored == expected
        assert json.loads(sink.call_args.kwargs["graph"]) == original
        # Recall uses primary names after worker input cleanup, not temporary uploads.
        assert context.images.get_pil(restored["first_frame"]["image_name"]) is source_image
        recalled_video = context.videos.get_path(restored["nested"][0]["source_video"]["video_name"])
        assert recalled_video.read_bytes() == b"primary video"


def test_failed_metadata_lookup_does_not_delete_remote_media(environment):
    _services, client, *_ = environment
    client.get_video_metadata.side_effect = RuntimeError("metadata unavailable")
    with pytest.raises(RuntimeError, match="metadata unavailable"):
        import_video(environment)
    client.download_video.assert_not_called()
    client.delete_video.assert_not_called()


@pytest.mark.parametrize("cancelled", [False, True])
def test_streamed_video_interruption_cleans_staging(environment, cancelled):
    services, client, _, _, _, output_path = environment

    def download(_name, destination, **kwargs):
        destination.write_bytes(b"partial video")

        if cancelled:
            services.session_queue.get_queue_item.return_value.status = "canceled"
        else:
            raise RuntimeError("Interrupted download")

    client.download_video.side_effect = download

    expected = worker_pool._RemoteImportCanceled if cancelled else RuntimeError

    with pytest.raises(expected):
        import_video(environment)

    services.videos.create.assert_not_called()
    client.delete_video.assert_not_called()
    assert not list((output_path / "videos").glob(".irw_remote_*"))


def test_video_download_stops_reading_after_cancellation(environment, monkeypatch):
    import http.client
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from invokeai.app.invocations.remote_worker import remote_client as client_module
    from invokeai.app.services.config import config_default
    from invokeai.app.services.config.config_default import InvokeAIAppConfig

    services, client, _, _, saved, output_path = environment
    payload = b"12345678"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()

    try:
        base = f"http://127.0.0.1:{server.server_port}"
        config = InvokeAIAppConfig(
            remote_workers_enabled=True,
            remote_worker_allowed_urls=[base],
        )

        monkeypatch.setattr(config_default, "get_config", lambda: config)
        monkeypatch.setattr(client_module, "_RESPONSE_CHUNK", 2)

        actual_client = RemoteInvokeClient(client_module.RemoteConfig.from_url(base))

        monkeypatch.setattr(actual_client, "_ensure_auth_mode", lambda: None)

        client.download_video.side_effect = actual_client.download_video

        original_read = http.client.HTTPResponse.read
        bytes_read = 0

        def read_then_cancel(response, *args, **kwargs):
            nonlocal bytes_read

            chunk = original_read(response, *args, **kwargs)
            bytes_read += len(chunk)

            if bytes_read:
                services.session_queue.get_queue_item.return_value.status = "canceled"

            return chunk

        monkeypatch.setattr(http.client.HTTPResponse, "read", read_then_cancel)

        with pytest.raises(worker_pool._RemoteImportCanceled):
            import_video(environment)

        services.videos.create.assert_not_called()
        client.delete_video.assert_not_called()

        assert not saved
        assert not list((output_path / "videos").glob(".irw_remote_*"))

        # Cancellation must stop consumption of the response,
        # rather than merely prevent the final video import.
        assert bytes_read == 2

    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert not thread.is_alive()
