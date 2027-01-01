"""The SAM 3 node: what it skips, what it hands the pipeline, and how it merges and refines the instances."""

import inspect
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image
from transformers import Sam3Config, Sam3Model, Sam3Processor

from invokeai.app.invocations.fields import BoundingBoxField, ImageField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.sam3_segment import SAM3SegmentInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.image_util.segment_anything.sam3_pipeline import Sam3Instances, find_sam3_instances
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType

HEIGHT, WIDTH = 12, 16
COMPUTE_DEVICE = torch.device("cpu")


def node(**fields: Any) -> SAM3SegmentInvocation:
    return SAM3SegmentInvocation(
        id="sam3",
        image=ImageField(image_name="input.png"),
        model=ModelIdentifierField(
            key="sam3", hash="blake3:x", name="SAM 3", base=BaseModelType.Any, type=ModelType.SAM3
        ),
        **fields,
    )


def square(top: int, left: int, size: int) -> torch.Tensor:
    mask = torch.zeros(HEIGHT, WIDTH, dtype=torch.bool)
    mask[top : top + size, left : left + size] = True
    return mask


def instances(*masks: torch.Tensor) -> Sam3Instances:
    """Instances at the image's own resolution, which the upsampling leaves as it is."""
    stack = torch.stack(masks).float() if masks else torch.zeros(0, HEIGHT, WIDTH)
    return Sam3Instances(probabilities=stack, scores=torch.full((len(masks),), 0.9), boxes=torch.zeros(len(masks), 4))


def context() -> MagicMock:
    ctx = MagicMock()
    ctx.images.get_pil.return_value = Image.new("RGB", (WIDTH, HEIGHT))
    ctx.util.is_canceled.return_value = False
    processor = MagicMock(spec=Sam3Processor)
    model = MagicMock(spec=Sam3Model)
    model.config = Sam3Config(dtype=torch.bfloat16)
    ctx.loaded_model_types = []
    ctx.working_memory = []

    def load(identifier, submodel_type=None):
        ctx.loaded_model_types.append(submodel_type)
        loaded = MagicMock()
        loaded.model = processor if submodel_type is SubModelType.Processor else model
        loaded.compute_device = COMPUTE_DEVICE

        @contextmanager
        def model_on_device(working_memory=None):
            ctx.working_memory.append(working_memory)
            yield None, model

        loaded.model_on_device = model_on_device
        return loaded

    ctx.models.load.side_effect = load
    ctx.saved = []
    ctx.tensors.save.side_effect = lambda tensor: ctx.saved.append(tensor) or "mask-name"
    return ctx


def run(invocation: SAM3SegmentInvocation, found: Sam3Instances, ctx: MagicMock | None = None):
    ctx = ctx or context()
    with patch("invokeai.app.invocations.sam3_segment.find_sam3_instances", return_value=found) as find:
        output = invocation.invoke(ctx)
    return output, ctx, find


def pipeline_arguments(find: MagicMock) -> dict[str, Any]:
    """The arguments of the pipeline call by name, however they were passed."""
    return dict(inspect.signature(find_sam3_instances).bind(*find.call_args.args, **find.call_args.kwargs).arguments)


def saved_mask(ctx: MagicMock) -> torch.Tensor:
    (mask,) = ctx.saved
    assert mask.dtype is torch.bool and mask.shape == (1, HEIGHT, WIDTH)
    return mask[0]


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": "  "},
        {"negative_boxes": [BoundingBoxField(x_min=1, y_min=1, x_max=5, y_max=5)]},
    ],
    ids=["empty prompt", "negative boxes alone"],
)
def test_nothing_asked_returns_an_empty_mask_without_loading_a_model(fields: dict[str, Any]) -> None:
    output, ctx, find = run(node(**fields), instances(square(2, 2, 4)))
    ctx.models.load.assert_not_called()
    find.assert_not_called()
    assert not saved_mask(ctx).any()
    assert (output.width, output.height) == (WIDTH, HEIGHT)


def test_the_prompt_boxes_thresholds_device_and_dtype_reach_the_pipeline() -> None:
    invocation = node(
        prompt=" a cat ",
        positive_boxes=[BoundingBoxField(x_min=1, y_min=1, x_max=5, y_max=5, score=0.3)],
        negative_boxes=[BoundingBoxField(x_min=6, y_min=2, x_max=9, y_max=8)],
        score_threshold=0.4,
        mask_threshold=0.6,
        mask_filter="largest",
    )
    _, ctx, find = run(invocation, instances(square(2, 2, 4)))
    arguments = pipeline_arguments(find)
    assert arguments["prompt"] == "a cat"
    assert [b.tuple() for b in arguments["positive_boxes"]] == [(1, 1, 5, 5)]
    assert [b.tuple() for b in arguments["negative_boxes"]] == [(6, 2, 9, 8)]
    assert (arguments["score_threshold"], arguments["mask_threshold"], arguments["mask_filter"]) == (
        0.4,
        0.6,
        "largest",
    )
    assert arguments["device"] == COMPUTE_DEVICE
    assert arguments["dtype"] is torch.bfloat16
    assert arguments["image"].size == (WIDTH, HEIGHT)
    assert SubModelType.Processor in ctx.loaded_model_types
    # The model is locked with the forward's working memory reserved.
    (estimate,) = ctx.working_memory
    assert estimate.estimator == "sam3.forward" and estimate.reservation_bytes > 0


def test_positive_boxes_alone_are_a_prompt() -> None:
    _, _, find = run(node(positive_boxes=[BoundingBoxField(x_min=1, y_min=1, x_max=5, y_max=5)]), instances())
    find.assert_called_once()


def test_no_hit_returns_an_empty_mask() -> None:
    _, ctx, _ = run(node(prompt="zebra"), instances())
    assert not saved_mask(ctx).any()


def test_the_instances_are_merged() -> None:
    _, ctx, _ = run(node(prompt="cat", apply_polygon_refinement=False), instances(square(1, 1, 3), square(6, 9, 4)))
    assert torch.equal(saved_mask(ctx), square(1, 1, 3) | square(6, 9, 4))


@pytest.mark.parametrize(("mask_threshold", "expected"), [(0.4, True), (0.6, False)])
def test_the_masks_are_cut_at_the_mask_threshold(mask_threshold: float, expected: bool) -> None:
    probabilities = square(2, 2, 4).float() * 0.55
    found = Sam3Instances(probabilities=probabilities[None], scores=torch.tensor([0.9]), boxes=torch.zeros(1, 4))
    _, ctx, _ = run(node(prompt="cat", mask_threshold=mask_threshold, apply_polygon_refinement=False), found)
    assert torch.equal(saved_mask(ctx), square(2, 2, 4) & expected)


def test_refinement_fills_holes_and_keeps_an_empty_instance_among_the_hits() -> None:
    ring = square(1, 1, 8)
    ring[3:6, 3:6] = False
    _, ctx, _ = run(node(prompt="cat"), instances(ring, torch.zeros(HEIGHT, WIDTH, dtype=torch.bool)))
    assert torch.equal(saved_mask(ctx), square(1, 1, 8))


def test_a_canceled_run_does_not_load_the_model() -> None:
    ctx = context()
    ctx.util.is_canceled.return_value = True
    with patch("invokeai.app.invocations.sam3_segment.find_sam3_instances") as find:
        with pytest.raises(CanceledException):
            node(prompt="cat").invoke(ctx)
    find.assert_not_called()
    assert SubModelType.Processor in ctx.loaded_model_types
    assert ctx.loaded_model_types.count(None) == 0


def test_a_run_canceled_while_merging_stops_before_the_mask_is_saved() -> None:
    ctx = context()
    answers = iter([False, False, True])
    ctx.util.is_canceled.side_effect = lambda: next(answers)
    with pytest.raises(CanceledException):
        run(node(prompt="cat"), instances(square(1, 1, 3), square(6, 9, 4)), ctx)
    assert ctx.saved == []
