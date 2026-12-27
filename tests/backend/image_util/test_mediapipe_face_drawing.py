from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mediapipe.tasks.python import vision as mp_vision

from invokeai.backend.image_util.mediapipe_face import mediapipe_face_common
from invokeai.backend.image_util.mediapipe_face.mediapipe_face_common import draw_annotation, generate_annotation

SIZE = 100


def _face_with_points(points: dict[int, tuple[float, float]]) -> np.ndarray:
    """A 478-landmark face whose listed landmarks are at the given normalized positions and all others off-image."""
    landmarks = np.full((478, 3), 2.0, dtype=np.float32)
    for idx, (x, y) in points.items():
        landmarks[idx, :2] = (x, y)
    return landmarks


def test_connection_is_drawn_in_its_group_color_and_nothing_else():
    connection = mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE[0]
    face = _face_with_points({connection.start: (0.25, 0.5), connection.end: (0.75, 0.5)})

    out = draw_annotation((SIZE, SIZE, 3), [face])

    # The left eye is drawn as BGR (180, 200, 10), so RGB (10, 200, 180) in the result.
    assert tuple(out[50, 50]) == (10, 200, 180)
    drawn = out.any(axis=2)
    ys, xs = np.nonzero(drawn)
    assert xs.min() >= 24 and xs.max() <= 76
    assert ys.min() >= 48 and ys.max() <= 52
    assert not out[:40].any() and not out[60:].any()


def test_iris_center_is_a_four_pixel_square():
    face = _face_with_points({468: (0.5, 0.5)})

    out = draw_annotation((SIZE, SIZE, 3), [face])

    # Right iris: BGR (10, 200, 250), so RGB (250, 200, 10), over [48, 52) in both axes.
    expected = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    expected[48:52, 48:52] = (250, 200, 10)
    np.testing.assert_array_equal(out, expected)


def test_points_outside_the_image_draw_nothing():
    face = _face_with_points({468: (1.0, 0.5), 473: (-0.1, 0.5)})

    assert not draw_annotation((SIZE, SIZE, 3), [face]).any()


def _annotate_face_spanning(x_range: tuple[float, float], y_range: tuple[float, float], monkeypatch) -> np.ndarray:
    """Annotation of a 256 px image whose one detected face spans the given normalized x and y ranges."""
    points = [
        (
            x_range[0] if i % 2 == 0 else x_range[1],
            y_range[0] if i % 4 < 2 else y_range[1],
        )
        for i in range(478)
    ]

    class StandInLandmarker:
        def detect(self, _image):
            return SimpleNamespace(face_landmarks=[[SimpleNamespace(x=x, y=y, z=0.0) for x, y in points]])

    @contextmanager
    def stand_in_landmarker(*_args):
        yield StandInLandmarker()

    monkeypatch.setattr(mediapipe_face_common, "face_landmarker", stand_in_landmarker)
    return generate_annotation(np.zeros((256, 256, 3), dtype=np.uint8), Path("unused.task"), 1, 0.5)


def test_face_just_under_the_size_cutoff_is_skipped_and_one_over_it_is_drawn(monkeypatch):
    # float32(0.35) - float32(0.10) is 0.25 - 7.5e-9 in double, so 63.999998 px: under the 64 px cutoff.
    # Subtracting in float32 would round it up to exactly 64. Both axes are checked, the other one being large.
    wide = (0.05, 0.95)
    assert not _annotate_face_spanning((0.10, 0.35), wide, monkeypatch).any()
    assert _annotate_face_spanning((0.10, 0.36), wide, monkeypatch).any()
    assert not _annotate_face_spanning(wide, (0.10, 0.35), monkeypatch).any()
    assert _annotate_face_spanning(wide, (0.10, 0.36), monkeypatch).any()
