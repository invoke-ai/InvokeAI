from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, GroundingDinoForObjectDetection, pipeline
from transformers.pipelines import ZeroShotObjectDetectionPipeline

from invokeai.backend.image_util.grounding_dino.detection_result import DetectionResult
from invokeai.backend.image_util.object_detection.detection import Detection, clip_box
from invokeai.backend.image_util.object_detection.loading import from_pretrained_complete
from invokeai.backend.raw_model import RawModel


class GroundingDinoPipeline(RawModel):
    """A wrapper class for a ZeroShotObjectDetectionPipeline that makes it compatible with the model manager's memory
    management system.
    """

    def __init__(self, pipeline: ZeroShotObjectDetectionPipeline):
        self._pipeline = pipeline

    def detect(self, image: Image.Image, candidate_labels: list[str], threshold: float = 0.1) -> list[DetectionResult]:
        results = self._pipeline(image=image, candidate_labels=candidate_labels, threshold=threshold)
        assert results is not None
        results = [DetectionResult.model_validate(result) for result in results]
        return results

    def detect_objects(self, image: Image.Image, labels: list[str], threshold: float) -> list[Detection]:
        """What the given words name in an RGB image, scored above `threshold`, best first."""
        # The model takes each phrase as a sentence of its own, ended by a period.
        prompts = [label if label.endswith(".") else label + "." for label in labels]
        detections: list[Detection] = []
        for result in self.detect(image=image, candidate_labels=prompts, threshold=threshold):
            corners = (result.box.xmin, result.box.ymin, result.box.xmax, result.box.ymax)
            if box := clip_box(corners, image.width, image.height):
                detections.append(Detection(label=result.label.removesuffix("."), score=result.score, box=box))
        return sorted(detections, key=lambda detection: detection.score, reverse=True)

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        # HACK(ryand): The GroundingDinoPipeline does not work on MPS devices. We only allow it to be moved to CPU or
        # CUDA.
        if device is not None and device.type not in {"cpu", "cuda", "xpu"}:
            device = None
        self._pipeline.model.to(device=device, dtype=dtype)
        self._pipeline.device = self._pipeline.model.device

    def calc_size(self) -> int:
        # HACK(ryand): Fix the circular import issue.
        from invokeai.backend.model_manager.load.model_util import calc_module_size

        return calc_module_size(self._pipeline.model)


def load_grounding_dino(model_path: Path) -> GroundingDinoPipeline:
    """Load a Grounding DINO folder. The model stays on the CPU until the model cache places it."""
    model = from_pretrained_complete(GroundingDinoForObjectDetection, model_path)
    # Naming the file keeps transformers from reading config.json in the system encoding, which fails on Windows for
    # some non-ASCII values. A folder with only processor_config.json still loads.
    processor = AutoProcessor.from_pretrained(
        model_path, local_files_only=True, image_processor_filename="preprocessor_config.json"
    )
    grounding_dino_pipeline = pipeline(
        task="zero-shot-object-detection",
        model=model,
        tokenizer=processor.tokenizer,
        image_processor=processor.image_processor,
        device="cpu",
    )
    assert isinstance(grounding_dino_pipeline, ZeroShotObjectDetectionPipeline)
    return GroundingDinoPipeline(grounding_dino_pipeline)
