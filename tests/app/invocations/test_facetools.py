from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from invokeai.app.invocations.facetools import FaceResultData, generate_face_box_mask, get_faces_list
from invokeai.backend.image_util.mediapipe_face import mediapipe_face_common

MESH_CORNERS = [(0.25, 0.375), (0.5, 0.375), (0.25, 0.625), (0.5, 0.625)]


class StandInLandmarker:
    """Returns the given faces (lists of (x, y) points) for any image, like FaceLandmarker.detect."""

    def __init__(self, faces: list[list[tuple[float, float]]]):
        self._faces = faces

    def detect(self, _image):
        return SimpleNamespace(
            face_landmarks=[[SimpleNamespace(x=x, y=y, z=0.0) for x, y in face] for face in self._faces]
        )


def _face_with_far_iris() -> list[tuple[float, float]]:
    mesh = [MESH_CORNERS[i % 4] for i in range(468)]
    iris = [(0.95, 0.95)] * 10
    return mesh + iris


@pytest.fixture
def face() -> FaceResultData:
    """The one face found in a 200x100 image with the chunk offset (30, 10)."""
    [face] = generate_face_box_mask(
        landmarker=StandInLandmarker([_face_with_far_iris()]),
        x_offset=0.0,
        y_offset=0.0,
        pil_image=Image.new("RGB", (200, 100)),
        chunk_x_offset=30,
        chunk_y_offset=10,
    )
    return face


def test_face_box_uses_the_mesh_points_and_adds_the_chunk_offset(face):
    # The mesh spans x 50..100 and y 37.5..62.5 px, centered at (75, 50); the iris points at 95% do not count.
    assert (face["mesh_width"], face["mesh_height"]) == (50, 25)
    assert (face["x_center"], face["y_center"]) == (105.0, 60.0)
    assert (face["chunk_x_offset"], face["chunk_y_offset"]) == (30, 10)


def test_face_mask_is_black_inside_the_hull_and_white_outside(face):
    mask = np.array(face["mask"])
    assert mask.shape == (110, 230)
    assert mask[60, 105] == 0  # the face center, shifted by the chunk offset
    assert mask[60, 75] == 255  # the same row left of the hull
    assert mask[10 + 90, 30 + 75] == 255  # below the hull
    assert mask[5, 5] == 255  # the chunk offset margin
    assert mask[10 + 95, 30 + 190] == 255  # where the iris points lie: not in the hull


class ScriptedLandmarker:
    """Returns the faces scripted for the n-th `detect` call, and none after the script ends."""

    def __init__(self, faces_per_call: list[list[list[tuple[float, float]]]]):
        self._faces_per_call = faces_per_call
        self._calls = 0

    def detect(self, _image):
        faces = self._faces_per_call[self._calls] if self._calls < len(self._faces_per_call) else []
        self._calls += 1
        return SimpleNamespace(face_landmarks=[[SimpleNamespace(x=x, y=y, z=0.0) for x, y in f] for f in faces])


def _mesh_around(cx: float, cy: float) -> list[tuple[float, float]]:
    """478 points: a 0.25 x 0.25 (normalized) square mesh centered on (cx, cy)."""
    corners = [(cx - 0.125, cy - 0.125), (cx + 0.125, cy - 0.125), (cx - 0.125, cy + 0.125), (cx + 0.125, cy + 0.125)]
    return [corners[i % 4] for i in range(478)]


class RecordingContext:
    """The parts of InvocationContext that `get_faces_list` uses."""

    def __init__(self, model_download):
        self.logger = SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)
        self.models = SimpleNamespace(download_and_cache_model=model_download)


def _use_landmarker(monkeypatch, landmarker) -> None:
    @contextmanager
    def stand_in(*_args, **_kwargs):
        yield landmarker

    monkeypatch.setattr(mediapipe_face_common, "face_landmarker", stand_in)


def test_chunked_landscape_image_merges_a_face_seen_in_overlapping_chunks(monkeypatch):
    # A 250x100 image is cut into 100 px squares at x = 0, 30, 60, 90, 120 and 150. A face centered at x = 100
    # is inside the chunks at 30, 60 and 90; a second one at x = 230 only inside the chunk at 150.
    chunk_offsets = [0, 30, 60, 90, 120, 150]
    face_a, face_b = 100, 230
    script = []
    for offset in chunk_offsets:
        faces = []
        for center in (face_a, face_b):
            if offset + 10 <= center <= offset + 90:
                faces.append(_mesh_around((center - offset) / 100, 0.5))
        script.append(faces)
    _use_landmarker(monkeypatch, ScriptedLandmarker(script))
    context = RecordingContext(lambda _url: "model.task")

    faces = get_faces_list(
        context, Image.new("RGB", (250, 100)), should_chunk=True, minimum_confidence=0.5, x_offset=0.0, y_offset=0.0
    )

    assert [f["face_id"] for f in faces] == [0, 1]
    assert [f["x_center"] for f in faces] == pytest.approx([face_a, face_b], abs=0.01)
    assert [f["y_center"] for f in faces] == pytest.approx([50, 50], abs=0.01)


def test_chunking_a_square_image_finds_nothing_and_does_not_fetch_the_model(monkeypatch):
    def download(_url):
        raise AssertionError("the model must not be downloaded")

    _use_landmarker(monkeypatch, ScriptedLandmarker([]))

    faces = get_faces_list(
        RecordingContext(download),
        Image.new("RGB", (100, 100)),
        should_chunk=True,
        minimum_confidence=0.5,
        x_offset=0.0,
        y_offset=0.0,
    )

    assert faces == []


def test_unchunked_detection_falls_back_to_chunks_when_the_full_image_has_no_face(monkeypatch):
    # A 250x100 image has chunks at x = 0, 30, 60, 90, 120 and 150. Detection runs on the full image first (call 0),
    # then on the chunks in order, so the chunk at x = 90 is call 4. Its face is centered in the chunk: x = 90 + 50.
    script = [[], [], [], [], [_mesh_around(0.5, 0.5)]]
    _use_landmarker(monkeypatch, ScriptedLandmarker(script))

    faces = get_faces_list(
        RecordingContext(lambda _url: "model.task"),
        Image.new("RGB", (250, 100)),
        should_chunk=False,
        minimum_confidence=0.5,
        x_offset=0.0,
        y_offset=0.0,
    )

    assert [f["face_id"] for f in faces] == [0]
    assert faces[0]["x_center"] == pytest.approx(140, abs=0.01)
    assert faces[0]["y_center"] == pytest.approx(50, abs=0.01)
