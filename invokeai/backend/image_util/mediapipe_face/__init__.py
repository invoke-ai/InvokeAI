from pathlib import Path

from PIL import Image

from invokeai.backend.image_util.util import np_to_pil, pil_to_np

# The pinned (versioned) FaceLandmarker model. Callers fetch it, for example with
# `context.models.download_and_cache_model`, and pass the local path in: this package never downloads.
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def detect_faces(image: Image.Image, model_path: Path, max_faces: int = 1, min_confidence: float = 0.5) -> Image.Image:
    """Detects faces in an image using MediaPipe and draws the ControlNet face annotation."""

    # Imported here, not at module level: importing mediapipe is slow and logs to stderr, and every node
    # module is imported at startup.
    from invokeai.backend.image_util.mediapipe_face.mediapipe_face_common import generate_annotation

    np_img = pil_to_np(image)
    detected_map = generate_annotation(np_img, model_path, max_faces, min_confidence)
    return np_to_pil(detected_map)
