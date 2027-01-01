from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from mcp.server.mcpserver.exceptions import ToolError

from invokeai.app.api.routers._limits import MAX_IMAGE_BATCH_SIZE, MAX_VIDEO_BATCH_SIZE
from invokeai.app.invocations.fields import ImageField, VideoField
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.session_queue.session_queue_common import DEFAULT_QUEUE_ID
from invokeai.app.services.shared.invocation_context import InvocationContextData, build_invocation_context
from invokeai.mcp.catalog import describe_workflow
from tests.app.api import test_mcp_jobs as jobs
from tests.app.api import test_mcp_submission as submission

job_env = jobs.job_env
mock_sqlite_database = jobs.mock_sqlite_database
install_model = submission.install_model


@pytest.fixture
def services(job_env: SimpleNamespace) -> InvocationServices:
    job_env.invoker.services.configuration.multiuser = True
    return job_env.invoker.services


def test_bundled_ltx2_accepts_both_media_and_replays_after_deletion(
    job_env: SimpleNamespace, services: InvocationServices, install_model: Any
) -> None:
    services.workflow_records.start(job_env.invoker)
    workflow_id = "default_ltx2_extend_to_image"
    original = services.workflow_records.get(workflow_id)
    ctx = jobs._ctx("job-owner")
    description = describe_workflow(ctx, workflow_id)
    media = [field for field in description["parameters"] if "media_kind" in field]
    assert [(field["name"], field["media_kind"]) for field in media] == [
        ("source_video::video", "video"),
        ("last_frame::image", "image"),
    ]
    assert all(field["name"] in description["missing_parameters"] for field in media)
    assert not description["unsupported"]
    install_model("main", "ltx-2", variant="ltx2_dev", generation="2.5")
    install_model("encoder", "ltx-2", "gemma4_encoder", "gemma4_encoder", weight_file="encoder.safetensors")
    fields = {field["field_name"]: field["name"] for field in description["parameters"]}
    params = {
        fields["model"]: {"key": "main"},
        fields["text_encoder_model"]: {"key": "encoder"},
    }
    with pytest.raises(ToolError, match="Missing required workflow parameter"):
        submission._call_submit(ctx=ctx, workflow_id=workflow_id, parameters=params)
    submission._assert_no_submission(services, "job-owner")
    jobs._save_video(job_env, "source.mp4")
    jobs._save_image(job_env, "target.png", b"image")
    params.update(
        {"source_video::video": {"video_name": "source.mp4"}, "last_frame::image": {"image_name": "target.png"}}
    )
    first = submission._call_submit(ctx=ctx, workflow_id=workflow_id, parameters=params)
    graph = submission._queued_graph(services)
    assert graph.nodes["source_video"].video == VideoField(video_name="source.mp4")
    assert graph.nodes["last_frame"].image == ImageField(image_name="target.png")
    assert services.workflow_records.get(workflow_id).workflow == original.workflow
    job_env.image_paths["target.png"].unlink()
    assert submission._call_submit(ctx=ctx, workflow_id=workflow_id, parameters=params) == first
    with pytest.raises(ToolError, match="different request"):
        submission._call_submit(
            ctx=ctx, workflow_id=workflow_id, parameters=params | {"last_frame::image": {"image_name": "other.png"}}
        )
    with pytest.raises(ToolError, match="last_frame::image"):
        submission._call_submit(ctx=ctx, workflow_id=workflow_id, parameters=params, idempotency_key="fresh")
    assert len(services.session_queue.list_all_queue_items(DEFAULT_QUEUE_ID)) == 1


def test_saved_media_defaults_follow_board_grants_at_description_submission_and_execution(
    job_env: SimpleNamespace, services: InvocationServices
) -> None:
    jobs._save_video(job_env, "shared.mp4", user_id="other-user")
    board = services.board_records.save("shared", "other-user")
    services.board_video_records.add_video_to_board(board.board_id, "shared.mp4")
    services.board_records.update(board.board_id, BoardChanges(general_access="viewer"))
    saved = {"video_name": "shared.mp4"}
    workflow = submission._submission_workflow(
        nodes=[submission._workflow_node("source", "video", {"video": {"value": saved}})],
        exposed_fields=[{"nodeId": "source", "fieldName": "video"}],
    )
    record = submission._save_workflow(services, workflow, user_id="other-user")
    ctx = jobs._ctx("job-owner")
    [field] = describe_workflow(ctx, record.workflow_id)["parameters"]
    assert not field["required"] and field["input_schema"]["default"] == saved
    first = submission._call_submit(ctx=ctx)
    item = services.session_queue.get_queue_item(first["item_ids"][0])
    source = item.session.graph.nodes["source"]
    data = InvocationContextData(queue_item=item, invocation=source, source_invocation_id="source")
    context = build_invocation_context(services, data, is_canceled=lambda: False)
    assert context.videos.get_dto(source.video.video_name).video_name == "shared.mp4"
    services.board_records.update(board.board_id, BoardChanges(general_access="restricted"))
    with pytest.raises(PermissionError):
        context.videos.get_dto(source.video.video_name)
    description = describe_workflow(ctx, record.workflow_id)
    [field] = description["parameters"]
    assert "shared.mp4" not in str(description)
    assert field["required"] and field["selection_error"] and "default" not in field["input_schema"]
    assert description["missing_parameters"] == ["source::video"] and not description["unsupported"]
    assert submission._call_submit(ctx=ctx) == first
    with pytest.raises(ToolError, match="source::video") as error:
        submission._call_submit(ctx=ctx, idempotency_key="revoked")
    assert "shared.mp4" not in str(error.value)
    jobs._save_video(job_env, "mine.mp4")
    submission._call_submit(ctx=ctx, parameters={"source::video": {"video_name": "mine.mp4"}}, idempotency_key="mine")
    assert services.workflow_records.get(record.workflow_id).workflow == record.workflow


def test_supplied_media_must_match_exact_reference_schema_and_be_readable(
    job_env: SimpleNamespace, services: InvocationServices
) -> None:
    jobs._save_image(job_env, "mine.png", b"mine")
    jobs._save_image(job_env, "private.png", b"private", user_id="other-user")
    jobs._save_image(job_env, "temp.png", b"private", is_intermediate=True)
    jobs._save_video(job_env, "clip.mp4")
    record = submission._save_workflow(
        services,
        submission._submission_workflow(
            nodes=[submission._workflow_node("input", "image", {})],
            exposed_fields=[{"nodeId": "input", "fieldName": "image"}],
        ),
        user_id="other-user",
    )
    ctx = jobs._ctx("job-owner")
    [field] = describe_workflow(ctx, record.workflow_id)["parameters"]
    validator = Draft202012Validator(field["input_schema"])
    assert validator.is_valid({"image_name": "mine.png"})
    invalid_shapes = (
        None,
        "mine.png",
        [{"image_name": "mine.png"}],
        {"video_name": "clip.mp4"},
        {"image_name": "mine.png", "path": "mine.png"},
        {"image_name": "../mine.png"},
        {"image_name": "https://example.org"},
        {"image_name": 1},
    )
    assert not any(validator.is_valid(value) for value in invalid_shapes)
    for value in (
        *invalid_shapes,
        *({"image_name": name} for name in ("private.png", "temp.png", "clip.mp4", "absent.png")),
    ):
        with pytest.raises(ToolError, match="input::image"):
            submission._call_submit(ctx=ctx, parameters={"input::image": value})
    submission._assert_no_submission(services, "job-owner")


def test_saved_media_storage_outage_is_retryable_for_description_and_submission(
    job_env: SimpleNamespace, services: InvocationServices
) -> None:
    jobs._save_image(job_env, "source.png", b"image")
    record = submission._save_workflow(
        services,
        submission._submission_workflow(
            nodes=[submission._workflow_node("input", "image", {"image": {"value": {"image_name": "source.png"}}})],
            exposed_fields=[{"nodeId": "input", "fieldName": "image"}],
        ),
        user_id="other-user",
    )
    ctx = jobs._ctx("job-owner")
    description = describe_workflow(ctx, record.workflow_id)
    assert description["parameters"][0]["input_schema"]["default"] == {"image_name": "source.png"}

    image_path = job_env.image_paths["source.png"]
    image_bytes = image_path.read_bytes()
    image_path.unlink()
    services.image_files.image_root = job_env.tmp_path / "offline-images"
    services.image_files.thumbnail_root = job_env.tmp_path / "offline-thumbnails"

    with pytest.raises(ToolError, match="storage.*Retry") as describe_error:
        describe_workflow(ctx, record.workflow_id)
    assert "source.png" not in str(describe_error.value)
    with pytest.raises(ToolError, match="storage.*Retry") as submit_error:
        submission._call_submit(ctx=ctx, idempotency_key="storage-retry")
    assert "source.png" not in str(submit_error.value)
    assert services.session_queue.get_queue_item_ids(DEFAULT_QUEUE_ID).item_ids == []
    assert services.session_queue.get_enqueue_receipt(DEFAULT_QUEUE_ID, "storage-retry", "job-owner") is None

    image_path.write_bytes(image_bytes)
    accepted = submission._call_submit(ctx=ctx, idempotency_key="storage-retry")
    assert accepted["status"] == "accepted"
    assert len(services.session_queue.get_queue_item_ids(DEFAULT_QUEUE_ID).item_ids) == 1


@pytest.mark.parametrize(
    ("node_type", "field_name", "value"),
    [
        ("image", "image", {"image_name": "private.png"}),
        ("video", "video", None),
        ("image_collection", "images", [{"image_name": "private.png"}]),
    ],
)
def test_missing_hidden_media_prevents_submission_without_disclosing_names(
    job_env: SimpleNamespace, services: InvocationServices, node_type: str, field_name: str, value: Any
) -> None:
    jobs._save_image(job_env, "private.png", b"foreign", user_id="other-user")
    record = submission._save_workflow(
        services,
        submission._submission_workflow(
            nodes=[submission._workflow_node("private-node", node_type, {field_name: {"value": value}})],
        ),
        user_id="other-user",
    )
    ctx = jobs._ctx("job-owner")
    description = describe_workflow(ctx, record.workflow_id)
    assert description["unsupported"] and not description["parameters"] and not description["missing_parameters"]
    assert "private" not in str(description)
    with pytest.raises(ToolError, match="hidden media") as error:
        submission._call_submit(ctx=ctx)
    assert "private" not in str(error.value)
    submission._assert_no_submission(services, "job-owner")


def test_connected_inputs_are_ignored_and_optional_media_still_has_a_strict_shape(
    job_env: SimpleNamespace, services: InvocationServices
) -> None:
    jobs._save_image(job_env, "mine.png", b"mine")
    source = submission._workflow_node("input", "image", {"image": {"value": {"image_name": "mine.png"}}})
    paste = submission._workflow_node(
        "paste",
        "img_paste",
        {"base_image": {"value": {"image_name": "stale.png"}}, "image": {"value": {"image_name": "mine.png"}}},
    )
    workflow = submission._submission_workflow(
        nodes=[source, paste],
        edges=[
            {
                "type": "default",
                "source": "input",
                "sourceHandle": "image",
                "target": "paste",
                "targetHandle": "base_image",
            }
        ],
        exposed_fields=[{"nodeId": "paste", "fieldName": field} for field in ["base_image", "mask"]],
    )
    record = submission._save_workflow(services, workflow, user_id="other-user")
    ctx = jobs._ctx("job-owner")
    description = describe_workflow(ctx, record.workflow_id)
    [mask] = description["parameters"]
    assert mask["name"] == "paste::mask" and mask["media_kind"] == "image" and not mask["required"]
    assert not description["unsupported"] and "stale.png" not in str(description)
    for params in ({"paste::base_image": {"image_name": "mine.png"}}, {"paste::mask": None}):
        with pytest.raises(ToolError, match="workflow parameter"):
            submission._call_submit(ctx=ctx, parameters=params)
    submission._assert_no_submission(services, "job-owner")
    submission._call_submit(ctx=ctx, parameters={"paste::mask": {"image_name": "mine.png"}})
    node = submission._queued_graph(services).nodes["paste"]
    assert node.mask == ImageField(image_name="mine.png") and node.base_image is None


def test_private_image_in_saved_ip_adapter_list_is_checked_without_exposing_lists(
    job_env: SimpleNamespace, services: InvocationServices, install_model: Any
) -> None:
    install_model("adapter", "sd-1", "ip_adapter", "invokeai", image_encoder_model_id="clip")
    jobs._save_image(job_env, "private.png", b"foreign", user_id="other-user")
    inputs = {"ip_adapter_model": {"value": {"key": "adapter"}}, "image": {"value": [{"image_name": "private.png"}]}}
    record = submission._save_workflow(
        services,
        submission._submission_workflow(
            nodes=[submission._workflow_node("adapter", "ip_adapter", inputs)],
            exposed_fields=[{"nodeId": "adapter", "fieldName": "image"}],
        ),
        user_id="other-user",
    )
    ctx = jobs._ctx("job-owner")
    description = describe_workflow(ctx, record.workflow_id)
    assert not description["parameters"] and "private.png" not in str(description)
    assert "hidden media" in str(description["unsupported"])
    with pytest.raises(ToolError, match="hidden media"):
        submission._call_submit(ctx=ctx)
    submission._assert_no_submission(services, "job-owner")


def test_saved_collection_checks_each_image_once_per_workflow_request(
    job_env: SimpleNamespace, services: InvocationServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs._save_image(job_env, "mine.png", b"image")
    reference = {"image_name": "mine.png"}
    workflow = submission._submission_workflow(
        nodes=[
            submission._workflow_node("source", "image", {"image": {"value": reference}}),
            submission._workflow_node(
                "other", "image_collection", {"images": {"value": [reference] * (MAX_IMAGE_BATCH_SIZE - 1)}}
            ),
        ]
    )
    record = submission._save_workflow(services, workflow, user_id="other-user")
    lookups = jobs._track_owner_lookups(job_env, monkeypatch, "image")
    ctx = jobs._ctx("job-owner")
    assert not describe_workflow(ctx, record.workflow_id)["unsupported"]
    assert lookups == ["mine.png"]
    submission._call_submit(ctx=ctx)
    assert lookups == ["mine.png", "mine.png"]
    assert len(submission._queued_graph(services).nodes["other"].images) == MAX_IMAGE_BATCH_SIZE - 1


@pytest.mark.parametrize(
    ("kind", "collection", "limit"),
    [("image", "image_collection", MAX_IMAGE_BATCH_SIZE), ("video", "video_concat", MAX_VIDEO_BATCH_SIZE)],
)
def test_oversized_saved_media_fails_before_reading_private_items(
    job_env: SimpleNamespace,
    services: InvocationServices,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    collection: str,
    limit: int,
) -> None:
    reference = {f"{kind}_name": "private-file"}
    workflow = submission._submission_workflow(
        nodes=[
            submission._workflow_node("source", kind, {kind: {"value": reference}}),
            submission._workflow_node("batch", collection, {f"{kind}s": {"value": [reference] * limit}}),
        ]
    )
    record = submission._save_workflow(services, workflow, user_id="other-user")
    lookups = jobs._track_owner_lookups(job_env, monkeypatch, kind)
    ctx = jobs._ctx("job-owner")
    for request in (lambda: describe_workflow(ctx, record.workflow_id), lambda: submission._call_submit(ctx=ctx)):
        with pytest.raises(ToolError, match=f"{limit} {kind} references") as error:
            request()
        assert "private-file" not in str(error.value)
    assert not lookups
    submission._assert_no_submission(services, "job-owner")
