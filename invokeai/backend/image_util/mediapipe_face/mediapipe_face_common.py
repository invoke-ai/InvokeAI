"""Face landmark detection with the MediaPipe Tasks `FaceLandmarker`, and the ControlNet face annotation.

Adapted from https://github.com/huggingface/controlnet_aux. Importing this module imports mediapipe, which is
slow and noisy on stderr: import it lazily.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision
from numpy.typing import NDArray

from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger(__name__)

min_face_size_pixels: int = 64
f_thick = 2

# Colors are BGR-ordered because the annotation is drawn in BGR and flipped to RGB at the end.
_C = mp_vision.FaceLandmarksConnections
_CONNECTION_GROUPS = (
    (_C.FACE_LANDMARKS_FACE_OVAL, (10, 200, 10)),
    (_C.FACE_LANDMARKS_LEFT_EYE, (180, 200, 10)),
    (_C.FACE_LANDMARKS_LEFT_EYEBROW, (180, 220, 10)),
    (_C.FACE_LANDMARKS_RIGHT_EYE, (10, 200, 180)),
    (_C.FACE_LANDMARKS_RIGHT_EYEBROW, (10, 220, 180)),
    (_C.FACE_LANDMARKS_LIPS, (10, 180, 10)),
)
face_connection_spec: dict[tuple[int, int], tuple[int, int, int]] = {
    (c.start, c.end): color for connections, color in _CONNECTION_GROUPS for c in connections
}
# Iris centers of the 478-point mesh: right (468) and left (473).
iris_landmark_spec: dict[int, tuple[int, int, int]] = {468: (10, 200, 250), 473: (250, 200, 10)}


@contextmanager
def face_landmarker(
    model_path: Path, num_faces: int, min_detection_confidence: float
) -> Iterator["mp_vision.FaceLandmarker"]:
    """A FaceLandmarker for single images.

    Creating one takes tens of ms and closing it can take up to a few hundred ms, and it logs natively: reuse one
    for several images.
    """
    options = mp_vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=num_faces,
        # At 0 with many faces the graph fails with "ROI contains NaN values", so keep the detector above 0.
        min_face_detection_confidence=max(min_detection_confidence, 1e-3),
        # A small floor, not tied to the user's confidence: stylized (anime) faces score low on presence, so a low
        # floor keeps them, while at 0 the detector's false hits (lamps, feathers) pass.
        min_face_presence_confidence=0.03,
    )
    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        yield landmarker


def detect_face_landmarks(landmarker: "mp_vision.FaceLandmarker", img_rgb: NDArray[Any]) -> list[NDArray[Any]]:
    """Returns one (478, 3) array of normalized x, y, z landmarks per detected face; the last 10 are iris points."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
    result = landmarker.detect(image)
    return [np.array([[p.x, p.y, p.z] for p in face], dtype=np.float32) for face in result.face_landmarks]


def _normalized_to_pixel(x: float, y: float, width: int, height: int) -> tuple[int, int] | None:
    """Pixel position of a normalized point, or None if it lies outside the image."""

    def in_unit_range(v: float) -> bool:
        return (v > 0 or math.isclose(0, v)) and (v < 1 or math.isclose(1, v))

    if not (in_unit_range(x) and in_unit_range(y)):
        return None
    return min(math.floor(x * width), width - 1), min(math.floor(y * height), height - 1)


def _draw_face(canvas: NDArray[Any], landmarks: NDArray[Any]) -> None:
    """Draws the face contours and the iris squares of one face onto a BGR canvas."""
    height, width = canvas.shape[:2]
    points = [_normalized_to_pixel(float(x), float(y), width, height) for x, y, _ in landmarks]
    for (start, end), color in face_connection_spec.items():
        p0, p1 = points[start], points[end]
        if p0 is not None and p1 is not None:
            cv2.line(canvas, p0, p1, color, f_thick)

    for idx, color in iris_landmark_spec.items():
        x, y = float(landmarks[idx, 0]), float(landmarks[idx, 1])
        if x >= 1.0 or x < 0 or y >= 1.0 or y < 0:
            continue
        ix, iy = int(width * x), int(height * y)
        canvas[iy - 2 : iy + 2, ix - 2 : ix + 2, :] = color


def draw_annotation(img_shape: tuple[int, ...], faces: list[NDArray[Any]]) -> NDArray[Any]:
    """Draws the annotation for the given faces on a black RGB image of the given shape."""
    canvas = np.zeros(img_shape, dtype=np.uint8)
    for landmarks in faces:
        _draw_face(canvas, landmarks)
    # Drawn in BGR, flip to RGB.
    return canvas[:, :, ::-1].copy()


def generate_annotation(img_rgb: NDArray[Any], model_path: Path, max_faces: int, min_confidence: float) -> NDArray[Any]:
    """
    Find up to 'max_faces' inside the provided input image and draw their annotation.
    Faces smaller than min_face_size_pixels are skipped. An image without faces yields an empty annotation.
    """
    img_height, img_width, img_channels = img_rgb.shape
    assert img_channels == 3

    with face_landmarker(model_path, max_faces, min_confidence) as landmarker:
        faces = detect_face_landmarks(landmarker, img_rgb)

    if not faces:
        logger.info("No faces detected in controlnet image for Mediapipe face annotator.")
        return np.zeros_like(img_rgb)

    def face_size_pixels(landmarks: NDArray[Any]) -> float:
        # Subtract in double: float32 rounding can lift a face just under the 64 px cutoff onto it.
        width = (float(landmarks[:, 0].max()) - float(landmarks[:, 0].min())) * img_width
        height = (float(landmarks[:, 1].max()) - float(landmarks[:, 1].min())) * img_height
        return min(width, height)

    return draw_annotation(img_rgb.shape, [f for f in faces if face_size_pixels(f) >= min_face_size_pixels])
