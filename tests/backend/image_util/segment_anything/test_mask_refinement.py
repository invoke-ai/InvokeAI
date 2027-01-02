import numpy as np
import torch

from invokeai.app.invocations.segment_anything import SegmentAnythingInvocation
from invokeai.backend.image_util.segment_anything.mask_refinement import mask_to_polygon, polygon_to_mask


def _square_mask(shape: tuple[int, int] = (16, 20)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    mask[4:10, 5:13] = 1
    return mask


def test_empty_mask_round_trips_to_empty_mask_of_same_shape():
    mask = np.zeros((16, 20), dtype=np.uint8)

    polygon = mask_to_polygon(mask)
    refined = polygon_to_mask(polygon, mask.shape)

    assert polygon == []
    assert refined.shape == mask.shape
    assert refined.dtype == np.uint8
    assert not refined.any()


def test_polygon_to_mask_with_empty_polygon_returns_zeros():
    refined = polygon_to_mask([], (7, 9))

    assert refined.shape == (7, 9)
    assert not refined.any()


def test_single_pixel_mask_round_trips_to_that_pixel():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[3, 5] = 1

    refined = polygon_to_mask(mask_to_polygon(mask), mask.shape)

    np.testing.assert_array_equal(refined, mask)


def test_filled_square_round_trips_to_same_square():
    mask = _square_mask()

    refined = polygon_to_mask(mask_to_polygon(mask), mask.shape)

    np.testing.assert_array_equal(refined, mask)


def test_polygon_refinement_keeps_non_empty_masks_when_one_mask_is_empty():
    invocation = SegmentAnythingInvocation(id="sam")
    square = torch.from_numpy(_square_mask()).bool()
    empty = torch.zeros_like(square)

    refined = invocation._apply_polygon_refinement([square, empty, square.clone()], lambda: False)

    assert len(refined) == 3
    assert all(m.dtype == torch.bool and m.shape == square.shape for m in refined)
    assert torch.equal(refined[0], square)
    assert not refined[1].any()
    assert torch.equal(refined[2], square)
