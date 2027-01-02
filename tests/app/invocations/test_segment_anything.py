from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from invokeai.app.invocations.fields import BoundingBoxField, ImageField
from invokeai.app.invocations.segment_anything import SegmentAnythingInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.image_util.segment_anything.segment_anything_2_pipeline import SegmentAnything2Pipeline

# A small, an empty and a large object on a 40×20 image, as `(x_min, y_min, x_max, y_max)` of what SAM paints.
SMALL, EMPTY, LARGE = (2, 2, 8, 8), (0, 0, 0, 0), (12, 4, 36, 18)


class _FakeSam(SegmentAnything2Pipeline):
    """Paints one rectangle per input, in the `[num_masks, channels, height, width]` shape SAM returns."""

    def __init__(self, painted):
        self._painted = painted

    def segment(self, image, inputs):
        assert len(inputs) == len(self._painted)
        return torch.stack([_mask(box) for box in self._painted])


def _mask(*boxes) -> torch.Tensor:
    mask = torch.zeros(1, 20, 40, dtype=torch.bool)
    for x_min, y_min, x_max, y_max in boxes:
        mask[0, y_min:y_max, x_min:x_max] = True
    return mask


def _run(painted, scores=(0.5, 0.9, 0.7), is_canceled=lambda: False, saved=None, sam=None, **inputs):
    saved = [] if saved is None else saved

    def save(tensor):
        saved.append(tensor)
        return str(len(saved) - 1)

    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name, mode=None: Image.new("RGB", (40, 20))),
        models=SimpleNamespace(load_remote_model=lambda source, loader: nullcontext(sam or _FakeSam(painted))),
        tensors=SimpleNamespace(save=save),
        util=SimpleNamespace(is_canceled=is_canceled),
    )
    boxes = [BoundingBoxField(x_min=0, y_min=0, x_max=40, y_max=20, score=score) for score in scores[: len(painted)]]
    output = SegmentAnythingInvocation(
        id="sam",
        model="segment-anything-2-tiny",
        image=ImageField(image_name="input"),
        bounding_boxes=boxes,
        **inputs,
    ).invoke(context)
    return output, saved


@pytest.mark.parametrize("refine", [False, True])
def test_separate_masks_keep_the_input_order_and_the_empty_ones(refine):
    output, saved = _run([SMALL, EMPTY, LARGE], separate_masks=True, apply_polygon_refinement=refine)

    masks = [saved[int(field.tensor_name)] for field in output.masks]
    assert len(masks) == 3
    for mask, box in zip(masks, [SMALL, EMPTY, LARGE], strict=True):
        assert torch.equal(mask, _mask(box))
        # A view of a larger tensor would write all of that tensor to disk.
        assert mask.untyped_storage().nbytes() == mask.numel()
    assert torch.equal(saved[int(output.mask.tensor_name)], _mask(SMALL, LARGE))
    assert (output.width, output.height) == (40, 20)


@pytest.mark.parametrize(("mask_filter", "kept"), [("largest", LARGE), ("highest_box_score", SMALL)])
def test_separate_masks_are_the_ones_the_filter_keeps(mask_filter, kept):
    output, saved = _run([SMALL, LARGE], scores=(0.9, 0.5), separate_masks=True, mask_filter=mask_filter)

    assert [field.tensor_name for field in output.masks] == ["0"]
    assert torch.equal(saved[0], _mask(kept))
    assert torch.equal(saved[int(output.mask.tensor_name)], _mask(kept))


def test_separate_masks_are_off_by_default():
    output, saved = _run([SMALL, LARGE])

    assert output.masks == []
    assert len(saved) == 1
    assert torch.equal(saved[0], _mask(SMALL, LARGE))


def test_without_boxes_or_points_there_are_no_separate_masks():
    output, saved = _run([], separate_masks=True)

    assert output.masks == []
    assert len(saved) == 1
    assert torch.equal(saved[0], _mask())


@pytest.mark.parametrize(
    ("inputs", "saved_before"),
    [
        ({"apply_polygon_refinement": True}, 0),
        ({"apply_polygon_refinement": False, "separate_masks": True}, 1),
    ],
)
def test_a_canceled_run_stops_between_two_objects(inputs, saved_before):
    answers = iter([False, True])
    saved: list[torch.Tensor] = []

    with pytest.raises(CanceledException):
        _run([SMALL, LARGE], is_canceled=lambda: next(answers), saved=saved, **inputs)

    assert len(saved) == saved_before


def test_the_candidates_of_an_object_are_merged():
    # Three candidates per object, each painting its own column.
    columns = [(2, 2, 3, 8), (4, 2, 5, 8), (6, 2, 7, 8)]
    candidates = torch.cat([_mask(box) for box in columns])
    saved: list[torch.Tensor] = []

    class _Candidates(_FakeSam):
        def segment(self, image, inputs):
            return candidates.unsqueeze(0)

    output, _ = _run(
        [SMALL], saved=saved, sam=_Candidates([SMALL]), separate_masks=True, apply_polygon_refinement=False
    )

    assert torch.equal(saved[int(output.masks[0].tensor_name)], _mask(*columns))
    assert torch.equal(saved[int(output.mask.tensor_name)], _mask(*columns))
