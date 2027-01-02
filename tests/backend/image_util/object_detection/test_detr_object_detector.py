import pytest
import torch
from PIL import Image
from transformers import RfDetrImageProcessor, RTDetrImageProcessor

from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from tests.backend.image_util.object_detection.fixtures import FixedOutputModel

LABELS = {0: "N/A", 1: "person", 2: "bicycle", 3: "traffic light"}
IMAGE = Image.new("RGB", (200, 100))


def _processor(cls=RfDetrImageProcessor):
    return cls(size={"height": 64, "width": 64})


def _detect(queries, labels=None, threshold=0.4, masks=None, image=IMAGE):
    return DetrObjectDetector(FixedOutputModel(queries, LABELS, masks), _processor()).detect(image, labels, threshold)


@pytest.mark.parametrize("processor_class", [RfDetrImageProcessor, RTDetrImageProcessor])
def test_boxes_and_scores_are_those_of_transformers(processor_class):
    queries = [
        ({1: 0.6}, (0.21, 0.33, 0.2, 0.4)),
        ({1: 0.9}, (0.71, 0.52, 0.31, 0.5)),
        ({1: 0.3}, (0.5, 0.5, 0.1, 0.1)),
    ]
    model = FixedOutputModel(queries, LABELS)
    processor = _processor(processor_class)

    detections = DetrObjectDetector(model, processor).detect(IMAGE, ["person"], 0.4)

    expected = processor.post_process_object_detection(model.outputs, threshold=0.4, target_sizes=[(100, 200)])[0]
    order = expected["scores"].argsort(descending=True)
    assert [d.score for d in detections] == pytest.approx(expected["scores"][order].tolist())
    assert [d.box for d in detections] == [tuple(round(x) for x in box) for box in expected["boxes"][order].tolist()]


def test_outlines_are_those_of_transformers():
    torch.manual_seed(0)
    queries = [({1: 0.6}, (0.25, 0.5, 0.3, 0.6)), ({1: 0.2}, (0.5, 0.5, 0.2, 0.2)), ({1: 0.9}, (0.75, 0.5, 0.3, 0.6))]
    masks = torch.randn(3, 16, 16)
    model = FixedOutputModel(queries, LABELS, masks)

    detections = DetrObjectDetector(model, _processor()).detect(IMAGE, ["person"], 0.4)

    expected = _processor().post_process_instance_segmentation(
        model.outputs, threshold=0.4, target_sizes=[(100, 200)], return_binary_maps=True
    )[0]["segmentation"]
    outlines = torch.stack([d.mask(100, 200) for d in detections])
    assert torch.equal(outlines, expected)
    assert detections[0].mask_logits is not None and detections[0].mask_logits.shape == (16, 16)


def test_boxes_are_clipped_to_the_image_and_empty_ones_dropped():
    detections = _detect(
        [
            ({1: 0.9}, (0.0, 0.0, 0.5, 0.5)),
            ({1: 0.8}, (1.0, 1.0, 0.5, 0.5)),
            # Entirely to the right of the image.
            ({1: 0.7}, (1.5, 0.5, 0.2, 0.2)),
            # Narrower than a pixel.
            ({1: 0.6}, (0.5, 0.5, 0.001, 0.5)),
        ]
    )

    assert [d.box for d in detections] == [(0, 0, 50, 25), (150, 75, 200, 100)]


def test_each_query_counts_once_for_its_best_wanted_class():
    queries = [
        ({1: 0.9, 2: 0.7}, (0.2, 0.5, 0.1, 0.1)),
        ({2: 0.8}, (0.5, 0.5, 0.1, 0.1)),
        ({0: 0.95}, (0.8, 0.5, 0.1, 0.1)),
    ]

    everything = _detect(queries)
    bicycles = _detect(queries, ["Bicycle"])

    # The unused class number 0 is never reported.
    assert [(d.label, round(d.score, 2)) for d in everything] == [("person", 0.9), ("bicycle", 0.8)]
    assert [(d.label, round(d.score, 2)) for d in bicycles] == [("bicycle", 0.8), ("bicycle", 0.7)]


def test_only_scores_above_the_threshold_are_reported_best_first():
    detections = _detect(
        [({1: 0.5}, (0.2, 0.5, 0.1, 0.1)), ({1: 0.7}, (0.5, 0.5, 0.1, 0.1)), ({1: 0.3}, (0.8, 0.5, 0.1, 0.1))]
    )

    assert [round(d.score, 2) for d in detections] == [0.7, 0.5]


@pytest.mark.parametrize(
    ("second_width", "second_class", "kept"),
    [
        (0.41, 1, 1),  # IoU 0.82 with the first: a duplicate.
        (0.39, 1, 2),  # IoU 0.78: two objects that overlap.
        (0.5, 2, 2),  # The same box, but of another class.
    ],
)
def test_a_second_box_on_the_same_object_is_dropped(second_width, second_class, kept):
    first = ({1: 0.9}, (0.25, 0.5, 0.5, 1.0))
    # Shares the first one's left edge and height, so their IoU is the ratio of the widths.
    second = ({second_class: 0.8}, (second_width / 2, 0.5, second_width, 1.0))

    assert len(_detect([second, first])) == kept


@pytest.mark.parametrize("image_size", [(200, 100), (100, 200)])
def test_boxes_and_outlines_of_a_padding_processor_are_relative_to_the_image(image_size):
    # The image keeps its aspect in a 64×64 input, so it covers 64×32 (or 32×64) of it and the rest is padding.
    processor = RfDetrImageProcessor(
        size={"max_height": 64, "max_width": 64}, do_pad=True, pad_size={"height": 64, "width": 64}
    )
    width, height = image_size
    share_w, share_h = width / 200, height / 200
    # The box in the middle of the image and an outline over its left half, in fractions of the padded input.
    box = (0.5 * share_w, 0.5 * share_h, 0.5 * share_w, 0.5 * share_h)
    masks = torch.full((1, 16, 16), -1.0)
    masks[0, : round(16 * share_h), : round(8 * share_w)] = 1.0
    model = FixedOutputModel([({1: 0.9}, box)], LABELS, masks)

    [detection] = DetrObjectDetector(model, processor).detect(Image.new("RGB", image_size), None, 0.4)

    # Without the mask the model answers in fractions of the padded input, which the expected values rely on.
    assert model.input_names == {"pixel_values"}
    assert detection.box == (width // 4, height // 4, width * 3 // 4, height * 3 // 4)
    expected = torch.zeros(height, width, dtype=torch.bool)
    expected[:, : width // 2] = True
    assert torch.equal(detection.mask(height, width), expected)


def test_class_names_are_reported_without_surrounding_whitespace():
    model = FixedOutputModel([({0: 0.9}, (0.5, 0.5, 0.5, 0.5))], {0: " person "})

    detections = DetrObjectDetector(model, _processor()).detect(IMAGE, ["person"], 0.4)

    assert [d.label for d in detections] == ["person"]


def test_no_hit_gives_an_empty_list():
    assert _detect([({1: 0.2}, (0.5, 0.5, 0.1, 0.1))], masks=torch.zeros(1, 4, 4)) == []
