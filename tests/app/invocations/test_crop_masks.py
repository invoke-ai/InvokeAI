from types import SimpleNamespace

import numpy
import pytest
import torch
from PIL import Image

from invokeai.app.invocations.fields import BoundingBoxField, ImageField, TensorField
from invokeai.app.invocations.mask import ApplyMaskTensorToImageInvocation, CropMasksInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException


def _mask(shape, *boxes) -> torch.Tensor:
    mask = torch.zeros(shape, dtype=torch.bool)
    for x_min, y_min, x_max, y_max in boxes:
        mask[..., y_min:y_max, x_min:x_max] = True
    return mask


def _box(score, label) -> BoundingBoxField:
    # Where the detector saw the object. The node reports where the mask is painted instead.
    return BoundingBoxField(x_min=0, y_min=0, x_max=1, y_max=1, score=score, label=label)


def _run(masks: list[torch.Tensor], bounding_boxes=None, is_canceled=lambda: False, source=None, reads=None):
    saved: list[Image.Image] = []

    def get_pil(name, mode=None):
        assert source is not None and mode == "RGBA"
        if reads is not None:
            reads.append(name)
        return source.convert(mode)

    def save(image):
        saved.append(image)
        return SimpleNamespace(image_name=f"image-{len(saved) - 1}")

    context = SimpleNamespace(
        tensors=SimpleNamespace(load=lambda name: masks[int(name)].clone()),
        images=SimpleNamespace(save=save, get_pil=get_pil),
        util=SimpleNamespace(is_canceled=is_canceled),
    )
    fields = [TensorField(tensor_name=str(index)) for index in range(len(masks))]
    image = None if source is None else ImageField(image_name="source")
    output = CropMasksInvocation(id="crop", masks=fields, bounding_boxes=bounding_boxes, image=image).invoke(context)
    return output, saved


def _boxes(output) -> list[tuple[int, int, int, int]]:
    return [(box.x_min, box.y_min, box.x_max, box.y_max) for box in output.bounding_boxes]


def test_each_mask_is_cut_to_its_painted_area():
    # Different sizes, with and without a channel dimension; the last one touches all edges.
    masks = [_mask((1, 20, 30), (4, 5, 9, 12)), _mask((10, 16), (15, 9, 16, 10)), _mask((1, 3, 2), (0, 0, 2, 3))]

    output, saved = _run(masks)

    assert _boxes(output) == [(4, 5, 9, 12), (15, 9, 16, 10), (0, 0, 2, 3)]
    assert [image.size for image in saved] == [(5, 7), (1, 1), (2, 3)]
    assert [field.image_name for field in output.collection] == ["image-0", "image-1", "image-2"]
    assert [(box.score, box.label) for box in output.bounding_boxes] == [(None, None)] * 3


def test_the_image_reads_as_a_mask_by_alpha_and_by_brightness():
    mask = torch.zeros(1, 4, 5, dtype=torch.bool)
    mask[0, 1, 1] = True
    mask[0, 2, 3] = True

    _, saved = _run([mask])

    assert saved[0].mode == "RGBA"
    inside, outside = [255] * 4, [0] * 4
    assert numpy.asarray(saved[0]).tolist() == [[inside, outside, outside], [outside, outside, inside]]


def test_a_float_mask_is_thresholded_at_a_half():
    mask = torch.tensor([[0.2, 0.5, 0.6, 0.0, 0.9, 0.4]])

    output, saved = _run([mask])

    assert _boxes(output) == [(2, 0, 5, 1)]
    assert numpy.asarray(saved[0])[0, :, 3].tolist() == [255, 0, 255]


def test_an_empty_mask_is_left_out_and_the_others_keep_their_labels():
    masks = [_mask((1, 8, 8), (0, 0, 2, 2)), _mask((1, 8, 8)), _mask((1, 8, 8), (4, 4, 8, 8))]

    output, saved = _run(masks, [_box(0.9, "face"), _box(0.8, "hand"), _box(0.7, "cat")])

    assert len(saved) == len(output.collection) == 2
    assert _boxes(output) == [(0, 0, 2, 2), (4, 4, 8, 8)]
    assert [(box.score, box.label) for box in output.bounding_boxes] == [(0.9, "face"), (0.7, "cat")]


def test_no_masks_give_empty_lists():
    output, _ = _run([], [])

    assert output.collection == []
    assert output.bounding_boxes == []


@pytest.mark.parametrize("count", [0, 2])
def test_a_different_number_of_boxes_is_refused(count):
    with pytest.raises(ValueError, match=f"Got 1 masks but {count} bounding boxes"):
        _run([_mask((1, 4, 4))], [_box(0.5, "face")] * count)


def test_a_mask_with_several_channels_is_refused():
    with pytest.raises(ValueError, match="Expected a mask with shape"):
        _run([_mask((2, 4, 4))])


def test_a_canceled_run_stops_between_two_masks():
    answers = iter([False, True])
    saved_before_cancel = [_mask((1, 4, 4), (0, 0, 1, 1))] * 2

    with pytest.raises(CanceledException):
        _run(saved_before_cancel, is_canceled=lambda: next(answers))


def _partly_transparent_source() -> Image.Image:
    # 12×4: columns 0-3 opaque, 4-7 at alpha 128, 8-11 transparent.
    pixels = numpy.full((4, 12, 4), 200, dtype=numpy.uint8)
    pixels[..., 3] = numpy.repeat([255, 128, 0], 4)
    return Image.fromarray(pixels, mode="RGBA")


def _union_alpha(source: Image.Image, mask: torch.Tensor) -> numpy.ndarray:
    saved: list[Image.Image] = []

    def save(image):
        saved.append(image)
        return SimpleNamespace(image_name="union", width=image.width, height=image.height)

    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name, mode=None: source.copy(), save=save),
        tensors=SimpleNamespace(load=lambda _name: mask),
    )
    ApplyMaskTensorToImageInvocation(
        id="union", image=ImageField(image_name="source"), mask=TensorField(tensor_name="mask")
    ).invoke(context)
    return numpy.asarray(saved[0])[..., 3]


def test_crops_show_what_the_union_cut_out_of_the_image_shows():
    # Opaque into half transparent, half transparent into transparent, and only transparent pixels.
    masks = [_mask((1, 4, 12), (2, 0, 6, 2)), _mask((1, 4, 12), (6, 1, 11, 4)), _mask((1, 4, 12), (9, 0, 12, 4))]
    source = _partly_transparent_source()
    reads: list[str] = []

    output, saved = _run(masks, [_box(0.9, "face"), _box(0.8, "hand"), _box(0.7, "cat")], source=source, reads=reads)

    assert reads == ["source"]
    assert _boxes(output) == [(2, 0, 6, 2), (6, 1, 8, 4)]
    assert [box.label for box in output.bounding_boxes] == ["face", "hand"]
    assert numpy.asarray(saved[0])[0].tolist() == [[255] * 4] * 2 + [[128] * 4] * 2
    union = numpy.zeros((4, 12), dtype=numpy.uint8)
    for box, crop in zip(output.bounding_boxes, saved, strict=True):
        area = union[box.y_min : box.y_max, box.x_min : box.x_max]
        numpy.maximum(area, numpy.asarray(crop)[..., 3], out=area)
    assert numpy.array_equal(union, _union_alpha(source, masks[0] | masks[1] | masks[2]))


def test_a_mask_that_does_not_match_the_image_is_refused():
    with pytest.raises(ValueError, match="to match the image"):
        _run([_mask((1, 1, 12), (0, 0, 2, 1))], source=_partly_transparent_source())
