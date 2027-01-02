"""Both pipelines against the real transformers processors, with a model that returns random masks."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers.models.sam.image_processing_sam import SamImageProcessor
from transformers.models.sam.processing_sam import SamProcessor
from transformers.models.sam2.image_processing_sam2 import Sam2ImageProcessor
from transformers.models.sam2.processing_sam2 import Sam2Processor

from invokeai.backend.image_util.segment_anything.segment_anything_2_pipeline import SegmentAnything2Pipeline
from invokeai.backend.image_util.segment_anything.segment_anything_pipeline import SegmentAnythingPipeline
from invokeai.backend.image_util.segment_anything.shared import BoundingBox, SAMInput, SAMPoint, SAMPointLabel

BOXES = [SAMInput(bounding_box=BoundingBox(x_min=i, y_min=i, x_max=30 + 9 * i, y_max=20 + 5 * i)) for i in range(4)]
POINTS = [SAMInput(points=[SAMPoint(x=5 + 20 * i, y=7 + 9 * i, label=SAMPointLabel.positive)]) for i in range(3)]


class _RandomMaskModel:
    """Returns `[1, objects, 3, 64, 64]` logits in place of a SAM mask decoder."""

    def __init__(self, objects: int):
        self.device = torch.device("cpu")
        self.pred_masks = torch.randn(1, objects, 3, 64, 64, generator=torch.Generator().manual_seed(0))

    def __call__(self, **_kwargs):
        return SimpleNamespace(pred_masks=self.pred_masks)


@pytest.mark.parametrize("inputs", [BOXES, POINTS], ids=["boxes", "points"])
@pytest.mark.parametrize("version", [1, 2])
def test_one_object_is_upscaled_at_a_time_with_the_result_of_upscaling_all_at_once(version, inputs, monkeypatch):
    if version == 1:
        processor = SamProcessor(image_processor=SamImageProcessor())
        pipeline_class = SegmentAnythingPipeline
    else:
        processor = Sam2Processor(image_processor=Sam2ImageProcessor())
        pipeline_class = SegmentAnything2Pipeline
    model = _RandomMaskModel(len(inputs))
    post_process = processor.post_process_masks
    calls: list[tuple[int, dict]] = []

    def spy(masks, **kwargs):
        calls.append((masks.shape[1], kwargs))
        return post_process(masks=masks, **kwargs)

    monkeypatch.setattr(processor, "post_process_masks", spy)

    masks = pipeline_class(model, processor).segment(Image.new("RGB", (97, 61)), inputs)  # type: ignore[arg-type]

    assert [objects for objects, _ in calls] == [1] * len(inputs)
    all_at_once = post_process(masks=model.pred_masks, **calls[0][1])[0]
    assert all_at_once.shape == (len(inputs), 3, 61, 97)
    assert masks.dtype == torch.bool
    assert torch.equal(masks, all_at_once)
