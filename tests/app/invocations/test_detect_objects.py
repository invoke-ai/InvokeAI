from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from transformers import RfDetrImageProcessor

from invokeai.app.invocations.detect_objects import DetectObjectsInvocation
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import GroundingDinoPipeline
from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.image_util.segment_anything.sam3_pipeline import Sam3Instances
from invokeai.backend.model_manager.configs.object_detector import ObjectDetector_Diffusers_Config
from invokeai.backend.model_manager.configs.sam3 import SAM3_Diffusers_Config
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from tests.app.invocations.test_sam3_segment import HEIGHT, WIDTH, square
from tests.app.invocations.test_sam3_segment import context as sam3_context
from tests.backend.image_util.object_detection.fixtures import FixedOutputModel

LABELS = {0: "N/A", 1: "person", 2: "bicycle"}
# A large box that scores lower than the small one beside it, on a 200×100 image.
QUERIES = [({1: 0.6}, (0.25, 0.5, 0.4, 0.8)), ({2: 0.9}, (0.75, 0.25, 0.2, 0.2))]
LARGE_BOX, SMALL_BOX = (10, 10, 90, 90), (130, 15, 170, 35)


def _config(detector: str) -> ObjectDetector_Diffusers_Config:
    return ObjectDetector_Diffusers_Config(
        key="key",
        hash="hash",
        path="detector",
        name="Detector",
        source="detector",
        source_type="path",
        file_size=1,
        detector=detector,
        labels=None if detector == "grounding_dino" else ["person", "bicycle"],
    )


def _detr(masks: torch.Tensor | None = None) -> DetrObjectDetector:
    processor = RfDetrImageProcessor(size={"height": 64, "width": 64})
    return DetrObjectDetector(FixedOutputModel(QUERIES, LABELS, masks), processor)


def _run(detector=None, kind="rf_detr", is_canceled=lambda: False, image_modes=None, saved=None, **inputs):
    """Run the node; `detector=None` fails if the node loads the model. Returns the output and the merged mask.

    Every saved tensor is appended to `saved` and named after its position there.
    """
    saved = [] if saved is None else saved

    def load(_identifier):
        assert detector is not None, "the model was loaded"
        return nullcontext(detector)

    def save(tensor):
        saved.append(tensor)
        return str(len(saved) - 1)

    def get_pil(_name, mode=None):
        if image_modes is not None:
            image_modes.append(mode)
        return Image.new("RGB", (200, 100))

    context = SimpleNamespace(
        models=SimpleNamespace(get_config=lambda _identifier: _config(kind), load=load),
        images=SimpleNamespace(get_pil=get_pil),
        util=SimpleNamespace(is_canceled=is_canceled),
        tensors=SimpleNamespace(save=save),
    )
    model = ModelIdentifierField(
        key="key", hash="hash", name="Detector", base=BaseModelType.Any, type=ModelType.ObjectDetector
    )
    output = DetectObjectsInvocation(image=ImageField(image_name="input"), model=model, **inputs).invoke(context)
    return output, saved[int(output.mask.tensor_name)]


def _boxes(output) -> list[tuple[int, int, int, int]]:
    return [(box.x_min, box.y_min, box.x_max, box.y_max) for box in output.bounding_boxes]


def _rectangles(*boxes) -> torch.Tensor:
    mask = torch.zeros(1, 100, 200, dtype=torch.bool)
    for x_min, y_min, x_max, y_max in boxes:
        mask[0, y_min:y_max, x_min:x_max] = True
    return mask


def test_returns_boxes_best_first_with_their_mask():
    image_modes: list[str] = []
    output, mask = _run(_detr(), image_modes=image_modes)

    assert image_modes == ["RGB"]

    assert _boxes(output) == [SMALL_BOX, LARGE_BOX]
    assert [box.score for box in output.bounding_boxes] == pytest.approx([0.9, 0.6])
    assert (output.width, output.height) == (200, 100)
    assert torch.equal(mask, _rectangles(SMALL_BOX, LARGE_BOX))


def test_mask_is_the_union_of_the_outlines_where_the_model_gives_them():
    masks = torch.full((2, 10, 20), -1.0)
    masks[0, :, :5] = 1.0
    masks[1, :, -5:] = 1.0

    _, mask = _run(_detr(masks))

    assert torch.equal(mask, _rectangles((0, 0, 50, 100), (150, 0, 200, 100)))


@pytest.mark.parametrize(("detection_filter", "box"), [("largest", LARGE_BOX), ("highest_score", SMALL_BOX)])
def test_the_filter_applies_to_boxes_and_mask(detection_filter, box):
    output, mask = _run(_detr(), detection_filter=detection_filter)

    assert _boxes(output) == [box]
    assert torch.equal(mask, _rectangles(box))


def test_labels_choose_the_classes_without_regard_to_case_or_repetition():
    output, _ = _run(_detr(), labels=" Person, ,PERSON ")

    assert _boxes(output) == [LARGE_BOX]


def test_an_unknown_class_is_refused_before_the_model_is_loaded():
    with pytest.raises(ValueError, match="does not detect cat. Its classes are: person, bicycle."):
        _run(labels="person, cat")


@pytest.mark.parametrize("labels", ["", " , ", "."])
def test_grounding_dino_needs_a_text(labels):
    with pytest.raises(ValueError, match="enter it in 'labels'"):
        _run(kind="grounding_dino", labels=labels)


@pytest.mark.parametrize("detection_filter", ["all", "largest", "highest_score"])
def test_no_hit_is_not_an_error(detection_filter):
    output, mask = _run(_detr(), score_threshold=0.95, detection_filter=detection_filter)

    assert output.bounding_boxes == []
    assert torch.equal(mask, torch.zeros(1, 100, 200, dtype=torch.bool))


def test_grounding_dino_is_asked_for_sentences_and_its_boxes_are_clipped():
    asked: list[str] = []
    thresholds: list[float] = []

    def pipeline(image, candidate_labels, threshold):
        asked.extend(candidate_labels)
        thresholds.append(threshold)
        return [
            {"label": "a red hat.", "score": 0.5, "box": {"xmin": -5, "ymin": 10, "xmax": 50, "ymax": 120}},
            {"label": "dog.", "score": 0.8, "box": {"xmin": 210, "ymin": 10, "xmax": 230, "ymax": 20}},
        ]

    detector = GroundingDinoPipeline(pipeline)
    output, mask = _run(detector, kind="grounding_dino", labels="a red hat, Dog., dog", score_threshold=0.15)

    assert asked == ["a red hat.", "Dog."]
    assert thresholds == [0.15]
    assert _boxes(output) == [(0, 10, 50, 100)]
    assert torch.equal(mask, _rectangles((0, 10, 50, 100)))


def test_a_canceled_run_stops_between_two_outlines():
    answers = iter([False, True])

    with pytest.raises(CanceledException):
        _run(_detr(torch.ones(2, 10, 20)), is_canceled=lambda: next(answers))


def _separate(output, saved) -> list[torch.Tensor]:
    return [saved[int(mask.tensor_name)] for mask in output.masks]


def test_boxes_carry_the_label_of_their_object():
    output, _ = _run(_detr())

    assert [box.label for box in output.bounding_boxes] == ["bicycle", "person"]


def test_separate_masks_are_off_by_default_and_save_only_the_merged_mask():
    saved: list[torch.Tensor] = []
    output, _ = _run(_detr(), saved=saved)

    assert output.masks == []
    assert len(saved) == 1


def test_separate_masks_follow_the_order_of_the_boxes():
    saved: list[torch.Tensor] = []
    output, mask = _run(_detr(), saved=saved, separate_masks=True)

    small, large = _separate(output, saved)
    assert torch.equal(small, _rectangles(SMALL_BOX))
    assert torch.equal(large, _rectangles(LARGE_BOX))
    assert torch.equal(mask, _rectangles(SMALL_BOX, LARGE_BOX))


def test_overlapping_objects_keep_separate_masks():
    # Two outlines over the left three quarters and the right three quarters of the image.
    outlines = torch.full((2, 10, 20), -1.0)
    outlines[0, :, :15] = 1.0
    outlines[1, :, 5:] = 1.0
    saved: list[torch.Tensor] = []

    output, mask = _run(_detr(outlines), saved=saved, separate_masks=True)

    # The second query has the higher score, so its outline comes first.
    first, second = _separate(output, saved)
    assert torch.equal(first, _rectangles((50, 0, 200, 100)))
    assert torch.equal(second, _rectangles((0, 0, 150, 100)))
    assert torch.equal(mask, _rectangles((0, 0, 200, 100)))


@pytest.mark.parametrize(
    ("detection_filter", "max_objects", "boxes"),
    [
        ("all", 0, [SMALL_BOX, LARGE_BOX]),
        ("all", 1, [SMALL_BOX]),
        ("all", 5, [SMALL_BOX, LARGE_BOX]),
        ("largest", 1, [LARGE_BOX]),
        ("highest_score", 1, [SMALL_BOX]),
    ],
)
def test_max_objects_keeps_the_best_of_what_the_filter_leaves(detection_filter, max_objects, boxes):
    saved: list[torch.Tensor] = []
    output, mask = _run(
        _detr(), saved=saved, detection_filter=detection_filter, max_objects=max_objects, separate_masks=True
    )

    assert _boxes(output) == boxes
    assert torch.equal(mask, _rectangles(*boxes))
    assert len(saved) == len(boxes) + 1
    for separate, box in zip(_separate(output, saved), boxes, strict=True):
        assert torch.equal(separate, _rectangles(box))


def _found(*hits: tuple[float, torch.Tensor, tuple[int, int, int, int]]) -> Sam3Instances:
    """SAM 3 instances at the image's own resolution: a score, an outline and the model's box in pixels for each."""
    size = torch.tensor([WIDTH, HEIGHT, WIDTH, HEIGHT], dtype=torch.float32)
    return Sam3Instances(
        probabilities=torch.stack([mask.float() for _, mask, _ in hits]) if hits else torch.zeros(0, HEIGHT, WIDTH),
        scores=torch.tensor([score for score, _, _ in hits]),
        boxes=torch.tensor([box for _, _, box in hits], dtype=torch.float32).reshape(-1, 4) / size,
    )


def _run_sam3(found: dict[str, Sam3Instances], ctx=None, calls=None, **inputs):
    """Run the node with SAM 3 finding `found[phrase]`. Returns the output, the context and the phrases asked for.

    The keyword arguments of each pipeline call are appended to `calls`."""
    ctx = ctx or sam3_context()
    ctx.models.get_config.return_value = SAM3_Diffusers_Config(
        key="key", hash="hash", path="sam3", name="SAM 3", source="sam3", source_type="path", file_size=1
    )
    asked: list[str] = []

    def find(_model, _processor, _image, prompt, **kwargs):
        asked.append(prompt)
        if calls is not None:
            calls.append(kwargs)
        return found[prompt]

    model = ModelIdentifierField(key="key", hash="hash", name="SAM 3", base=BaseModelType.Any, type=ModelType.SAM3)
    with (
        patch("invokeai.app.invocations.detect_objects.find_sam3_instances", find),
        patch("invokeai.app.invocations.detect_objects.encode_sam3_image", return_value="embeds") as encode,
    ):
        output = DetectObjectsInvocation(image=ImageField(image_name="input"), model=model, **inputs).invoke(ctx)
    encode.assert_called_once()
    return output, ctx, asked


def test_sam3_needs_a_text_before_it_is_loaded():
    ctx = sam3_context()

    with pytest.raises(ValueError, match="enter it in 'labels'"):
        _run_sam3({}, ctx=ctx, labels=" . , ")

    ctx.models.load.assert_not_called()


def test_sam3_hits_carry_their_phrase_score_and_the_models_box():
    # The box is the model's, not the bounds of the outline.
    found = {
        "button": _found((0.5, square(1, 1, 3), (1, 1, 5, 4))),
        "hand": _found((0.9, square(6, 9, 4), (9, 6, 13, 10))),
    }

    calls: list[dict] = []

    output, ctx, asked = _run_sam3(found, calls=calls, labels="button, hand.", score_threshold=0.3, separate_masks=True)

    assert asked == ["button", "hand"]
    assert [(call["score_threshold"], call["mask_filter"], call["vision_embeds"]) for call in calls] == [
        (0.3, "all", "embeds"),
        (0.3, "all", "embeds"),
    ]
    assert [(box.label, box.score) for box in output.bounding_boxes] == [
        ("hand", pytest.approx(0.9)),
        ("button", pytest.approx(0.5)),
    ]
    assert _boxes(output) == [(9, 6, 13, 10), (1, 1, 5, 4)]
    hand, button, merged = ctx.saved
    assert torch.equal(hand, square(6, 9, 4)[None])
    assert torch.equal(button, square(1, 1, 3)[None])
    assert torch.equal(merged, (square(6, 9, 4) | square(1, 1, 3))[None])


@pytest.mark.parametrize(
    ("second_outline", "second_box", "labels"),
    [
        (square(1, 1, 5), (1, 1, 6, 6), ["bracelet"]),
        # Three of 25 pixels and a row of the box differ: much for an IoU, nothing for an object this small.
        (square(1, 1, 5) & ~square(1, 1, 1) & ~square(1, 5, 1) & ~square(5, 1, 1), (1, 2, 6, 6), ["bracelet"]),
        (square(2, 2, 3), (1, 1, 6, 6), ["bracelet", "watch"]),
    ],
    ids=["same outline", "a few pixels differ", "other outline in the same box"],
)
def test_two_phrases_found_one_object_only_with_one_outline(second_outline, second_box, labels):
    found = {
        "watch": _found((0.6, second_outline, second_box)),
        "bracelet": _found((0.8, square(1, 1, 5), (1, 1, 6, 6))),
    }

    output, _, _ = _run_sam3(found, labels="watch, bracelet")

    assert [box.label for box in output.bounding_boxes] == labels


def test_nearly_the_same_box_twice_under_one_phrase_is_one_object():
    found = {"x": _found((0.6, square(1, 1, 3), (1, 1, 11, 11)), (0.8, square(6, 9, 4), (1, 1, 11, 10)))}

    output, _, _ = _run_sam3(found, labels="x")

    assert [box.score for box in output.bounding_boxes] == pytest.approx([0.8])


@pytest.mark.parametrize(
    ("inputs", "box"),
    [({"max_objects": 1}, (1, 1, 4, 4)), ({"detection_filter": "largest"}, (9, 6, 13, 10))],
)
def test_sam3_hits_are_filtered_and_limited(inputs, box):
    found = {"x": _found((0.9, square(1, 1, 3), (1, 1, 4, 4)), (0.5, square(6, 9, 4), (9, 6, 13, 10)))}

    output, _, _ = _run_sam3(found, labels="x", **inputs)

    assert _boxes(output) == [box]


def test_stray_pixels_of_a_sam3_outline_do_not_reach_the_mask():
    outline = square(1, 1, 5)
    outline[10, 14] = True

    _, ctx, _ = _run_sam3({"x": _found((0.9, outline, (1, 1, 6, 6)))}, labels="x")

    (mask,) = ctx.saved
    assert torch.equal(mask, square(1, 1, 5)[None])


def test_a_canceled_sam3_run_stops_between_two_phrases():
    ctx = sam3_context()
    # Asked after loading the processor, before encoding the image, then before each phrase.
    answers = iter([False, False, False, True])
    ctx.util.is_canceled.side_effect = lambda: next(answers)
    found = {"a": _found(), "b": _found()}

    calls: list[dict] = []

    with pytest.raises(CanceledException):
        _run_sam3(found, ctx=ctx, calls=calls, labels="a, b")

    assert len(calls) == 1
    assert ctx.saved == []
