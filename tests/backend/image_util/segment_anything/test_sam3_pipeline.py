"""SAM 3 inference: a real tiny `Sam3Model` and the real processor of the released folder (its stripped fixture), plus
fakes for what only a fake can show (the labels the processor is given, the dtype the inputs are cast to)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from invokeai.backend.image_util.segment_anything.sam3_pipeline import (
    TEXT_TOKEN_LIMIT,
    Sam3Instances,
    encode_sam3_image,
    find_sam3_instances,
    fit_prompt_to_text_encoder,
    iter_instance_masks,
)
from invokeai.backend.image_util.segment_anything.shared import BoundingBox
from tests.backend.sam3.fixtures import tiny_sam3_config

STRIPPED_SAM3 = (
    Path(__file__).parents[3] / "model_identification" / "stripped_models" / "c57c2944-088e-406c-8500-48bf18137104"
)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def processor() -> Sam3Processor:
    return Sam3Processor.from_pretrained(STRIPPED_SAM3, local_files_only=True, size={"height": 56, "width": 56})


@pytest.fixture(scope="module")
def model() -> Sam3Model:
    torch.manual_seed(0)
    return Sam3Model(tiny_sam3_config()).eval()


def box(x_min: int, y_min: int, x_max: int, y_max: int) -> BoundingBox:
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def find(model: Any, processor: Any, image: Image.Image, **kwargs: Any) -> Sam3Instances:
    arguments: dict[str, Any] = {
        "prompt": "a cat",
        "positive_boxes": [],
        "negative_boxes": [],
        "score_threshold": 0.0,
        "mask_threshold": 0.5,
        "mask_filter": "all",
        "device": CPU,
        "dtype": torch.float32,
        **kwargs,
    }
    return find_sam3_instances(model, processor, image, **arguments)


@pytest.mark.parametrize("size", [(40, 24), (24, 40), (32, 32)], ids=["landscape", "portrait", "square"])
def test_a_prompt_finds_instances_whose_masks_have_the_images_size(
    model: Sam3Model, processor: Sam3Processor, size: tuple[int, int]
) -> None:
    image = Image.new("RGB", size)
    instances = find(model, processor, image)
    # The tiny model has 4 queries and a score threshold of 0 keeps them all.
    assert len(instances) == 4
    masks = list(iter_instance_masks(instances, image.height, image.width, 0.5))
    assert [tuple(m.shape) for m in masks] == [(size[1], size[0])] * 4
    assert all(m.dtype is torch.bool for m in masks)


def test_prompts_that_share_one_image_encoding_find_what_full_calls_find(
    model: Sam3Model, processor: Sam3Processor
) -> None:
    image = Image.new("RGB", (40, 24), (200, 30, 90))
    prompts = ("a cat", "a red car")
    full = [find(model, processor, image, prompt=prompt) for prompt in prompts]

    runs: list[None] = []
    hook = model.vision_encoder.register_forward_hook(lambda *_: runs.append(None))
    try:
        embeds = encode_sam3_image(model, processor, image, CPU, torch.float32)
        shared = [find(model, processor, image, prompt=prompt, vision_embeds=embeds) for prompt in prompts]
    finally:
        hook.remove()

    assert len(runs) == 1
    for one, other in zip(shared, full, strict=True):
        assert torch.equal(one.scores, other.scores)
        assert torch.equal(one.probabilities, other.probabilities)
        assert torch.equal(one.boxes, other.boxes)


def test_boxes_alone_find_instances(model: Sam3Model, processor: Sam3Processor) -> None:
    instances = find(model, processor, Image.new("RGB", (40, 24)), prompt="", positive_boxes=[box(2, 2, 20, 20)])
    assert len(instances) == 4


def test_a_score_threshold_above_every_score_finds_nothing(model: Sam3Model, processor: Sam3Processor) -> None:
    image = Image.new("RGB", (40, 24))
    instances = find(model, processor, image, score_threshold=0.99)
    assert len(instances) == 0
    assert list(iter_instance_masks(instances, image.height, image.width, 0.5)) == []


def test_negative_boxes_alone_and_boxes_outside_the_image_ask_for_nothing(
    model: Sam3Model, processor: Sam3Processor
) -> None:
    image = Image.new("RGB", (40, 24))
    assert len(find(model, processor, image, prompt="", negative_boxes=[box(2, 2, 20, 20)])) == 0
    assert len(find(model, processor, image, prompt="", positive_boxes=[box(100, 100, 120, 120)])) == 0


def test_a_filter_keeps_the_instance_it_names(model: Sam3Model, processor: Sam3Processor) -> None:
    image = Image.new("RGB", (40, 24))
    everything = find(model, processor, image)
    best = find(model, processor, image, mask_filter="highest_score")
    largest = find(model, processor, image, mask_filter="largest")
    assert best.scores.tolist() == [everything.scores.max().item()]
    areas = (everything.probabilities > 0.5).flatten(1).sum(dim=1)
    assert torch.equal(largest.probabilities[0], everything.probabilities[areas.argmax()])


@pytest.mark.parametrize(("mask_threshold", "chosen_score"), [(0.3, 0.7), (0.7, 0.9)])
def test_the_largest_instance_is_counted_at_the_mask_threshold(
    processor: Sam3Processor, mask_threshold: float, chosen_score: float
) -> None:
    # The first instance covers more pixels faintly, the second fewer pixels surely.
    probabilities = torch.full((2, 4, 4), 0.01)
    probabilities[0, :3] = 0.4
    probabilities[0, 3, 0] = 0.8
    probabilities[1, :2] = 0.8
    outputs = SimpleNamespace(
        pred_logits=torch.logit(torch.tensor([[0.7, 0.9]])),
        pred_masks=torch.logit(probabilities)[None],
        pred_boxes=torch.zeros(1, 2, 4),
        presence_logits=None,
    )
    instances = find(
        lambda **_: outputs,
        processor,
        Image.new("RGB", (8, 8)),
        mask_threshold=mask_threshold,
        mask_filter="largest",
    )
    assert instances.scores.tolist() == pytest.approx([chosen_score])


def test_a_long_prompt_is_cut_to_what_the_text_encoder_takes(model: Sam3Model, processor: Sam3Processor) -> None:
    prompt = " ".join(["red car parked near the old stone house"] * 6)
    assert len(processor.tokenizer(prompt)["input_ids"]) > TEXT_TOKEN_LIMIT
    fitted = fit_prompt_to_text_encoder(processor, prompt)
    assert len(processor.tokenizer(fitted)["input_ids"]) <= TEXT_TOKEN_LIMIT
    assert prompt.startswith(fitted.split()[0])
    assert len(find(model, processor, Image.new("RGB", (40, 24)), prompt=prompt)) == 4


def test_a_short_prompt_is_left_alone(processor: Sam3Processor) -> None:
    assert fit_prompt_to_text_encoder(processor, "a red car") == "a red car"


def test_the_instances_are_what_transformers_post_processing_returns(
    model: Sam3Model, processor: Sam3Processor
) -> None:
    """The scores, the threshold on them, the bilinear upsampling and the threshold on the mask probabilities."""
    torch.manual_seed(1)
    queries, low = 40, 16
    outputs = SimpleNamespace(
        pred_logits=torch.randn(1, queries) * 2 + 1,
        pred_boxes=torch.rand(1, queries, 4),
        pred_masks=torch.randn(1, queries, low, low) * 3,
        presence_logits=torch.full((1, 1), 1.5),
    )
    expected = processor.post_process_instance_segmentation(
        outputs, threshold=0.3, mask_threshold=0.4, target_sizes=[(37, 53)]
    )[0]
    assert 0 < len(expected["scores"]) < queries

    class Model(torch.nn.Module):
        def forward(self, **_: Any) -> SimpleNamespace:
            return outputs

    instances = find(Model(), processor, Image.new("RGB", (53, 37)), score_threshold=0.3, mask_threshold=0.4)
    masks = torch.stack(list(iter_instance_masks(instances, 37, 53, 0.4)))
    assert torch.allclose(instances.scores, expected["scores"])
    assert torch.equal(masks, expected["masks"].bool())
    assert torch.allclose(instances.boxes * torch.tensor([53.0, 37.0, 53.0, 37.0]), expected["boxes"])


def test_no_presence_head_leaves_the_scores_unscaled(processor: Sam3Processor) -> None:
    outputs = SimpleNamespace(
        pred_logits=torch.zeros(1, 2),
        pred_masks=torch.zeros(1, 2, 4, 4),
        pred_boxes=torch.zeros(1, 2, 4),
        presence_logits=None,
    )
    instances = find(lambda **_: outputs, processor, Image.new("RGB", (8, 8)))
    assert instances.scores.tolist() == [0.5, 0.5]


class FakeProcessor:
    """What `Sam3Processor.__call__` receives, and a float image and an int prompt coming back."""

    def __init__(self) -> None:
        self.input_kwargs: dict[str, Any] = {}
        self.tokenizer = lambda text, **_: {"input_ids": [0, 1, 2]}

    def __call__(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        self.input_kwargs = kwargs
        return {"pixel_values": torch.ones(1, 3, 2, 2), "input_ids": torch.ones(1, 3, dtype=torch.int64)}


class FakeModel:
    def __init__(self) -> None:
        self.call_kwargs: dict[str, torch.Tensor] = {}

    def __call__(self, **kwargs: torch.Tensor) -> SimpleNamespace:
        self.call_kwargs = kwargs
        return SimpleNamespace(
            pred_logits=torch.zeros(1, 1),
            pred_masks=torch.zeros(1, 1, 4, 4),
            pred_boxes=torch.zeros(1, 1, 4),
            presence_logits=None,
        )


def test_positive_boxes_come_first_with_label_1_and_negative_boxes_follow_with_label_0() -> None:
    processor = FakeProcessor()
    find(
        FakeModel(),
        processor,
        Image.new("RGB", (40, 24)),
        prompt="",
        positive_boxes=[box(1, 2, 3, 4)],
        negative_boxes=[box(0, 0, 2, 2), box(4, 1, 5, 3)],
    )
    # Corner coordinates in pixels of the image: the processor normalizes them itself.
    assert processor.input_kwargs["input_boxes"] == [[[1, 2, 3, 4], [0, 0, 2, 2], [4, 1, 5, 3]]]
    assert processor.input_kwargs["input_boxes_labels"] == [[1, 0, 0]]
    # No text: the processor prompts with the boxes alone.
    assert processor.input_kwargs["text"] is None


def test_boxes_are_clamped_to_the_image_so_that_no_coordinate_is_the_processors_padding_value() -> None:
    processor = FakeProcessor()
    find(FakeModel(), processor, Image.new("RGB", (40, 24)), prompt="x", positive_boxes=[box(-10, -3, 60, 24)])
    assert processor.input_kwargs["input_boxes"] == [[[0, 0, 40, 24]]]


def test_inputs_reach_the_model_in_the_given_dtype_with_integer_tensors_untouched() -> None:
    model = FakeModel()
    find(model, FakeProcessor(), Image.new("RGB", (8, 8)), dtype=torch.bfloat16)
    assert model.call_kwargs["pixel_values"].dtype is torch.bfloat16
    assert model.call_kwargs["input_ids"].dtype is torch.int64
