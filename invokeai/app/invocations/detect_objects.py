from typing import Literal

import torch

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import BoundingBoxField, ImageField, InputField, OutputField, TensorField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import GroundingDinoPipeline
from invokeai.backend.image_util.object_detection.detection import Detection
from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.model_manager.configs.object_detector import ObjectDetector_Diffusers_Config
from invokeai.backend.model_manager.taxonomy import ModelType

DetectionFilter = Literal["all", "largest", "highest_score"]


@invocation_output("detect_objects_output")
class DetectObjectsOutput(BaseInvocationOutput):
    """The objects found in an image."""

    bounding_boxes: list[BoundingBoxField] = OutputField(
        title="Bounding Boxes", description="One box per object, best score first."
    )
    mask: TensorField = OutputField(description="The found objects as one mask: outlines, or boxes if unavailable.")
    width: int = OutputField(description="The width of the mask in pixels.")
    height: int = OutputField(description="The height of the mask in pixels.")
    masks: list[TensorField] = OutputField(
        description="One mask per box, in the same order. Empty unless 'separate_masks' is on."
    )


@invocation(
    "detect_objects",
    title="Detect Objects",
    tags=["object detection", "segmentation", "mask", "grounding dino", "rf-detr", "d-fine"],
    category="segmentation",
    version="1.0.0",
)
class DetectObjectsInvocation(BaseInvocation):
    """Finds objects in an image and returns their boxes and a mask."""

    image: ImageField = InputField(description="The image to search.")
    model: ModelIdentifierField = InputField(
        description="The object detection model.", ui_model_type=ModelType.ObjectDetector
    )
    labels: str = InputField(
        default="",
        description="What to find, separated by commas. Empty finds every class the model knows; "
        "Grounding DINO needs text here.",
    )
    score_threshold: float = InputField(default=0.4, ge=0.0, le=1.0, description="Keep objects that score above this.")
    detection_filter: DetectionFilter = InputField(
        default="all", description="Which of the found objects to keep: all, the largest, or the highest scoring."
    )
    max_objects: int = InputField(
        default=0, ge=0, description="Keep at most this many objects, best score first. 0 keeps all."
    )
    separate_masks: bool = InputField(default=False, description="Also return one mask per object in 'masks'.")

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> DetectObjectsOutput:
        config = context.models.get_config(self.model)
        if not isinstance(config, ObjectDetector_Diffusers_Config):
            raise ValueError(f"'{config.name}' is not an object detection model.")
        # Checked before the model is loaded.
        labels = self._resolve_labels(config)

        image = context.images.get_pil(self.image.image_name, mode="RGB")
        with context.models.load(self.model) as detector:
            if isinstance(detector, GroundingDinoPipeline):
                assert labels is not None
                detections = detector.detect_objects(image, labels, self.score_threshold)
            else:
                assert isinstance(detector, DetrObjectDetector)
                detections = detector.detect(image, labels, self.score_threshold)

        detections = self._filter(detections)
        # The detectors return the best score first.
        if self.max_objects:
            detections = detections[: self.max_objects]
        masks: list[TensorField] = []
        mask = torch.zeros((image.height, image.width), dtype=torch.bool)
        for detection in detections:
            # Scaling an outline up takes a while on a large image, and a low threshold finds hundreds.
            if context.util.is_canceled():
                raise CanceledException
            outline = detection.mask(image.height, image.width)
            if outline is None:
                x_min, y_min, x_max, y_max = detection.box
                if not self.separate_masks:
                    mask[y_min:y_max, x_min:x_max] = True
                    continue
                outline = torch.zeros_like(mask)
                outline[y_min:y_max, x_min:x_max] = True
            mask |= outline
            if self.separate_masks:
                masks.append(TensorField(tensor_name=context.tensors.save(outline.unsqueeze(0))))
        mask_name = context.tensors.save(mask.unsqueeze(0))

        return DetectObjectsOutput(
            bounding_boxes=[
                BoundingBoxField(
                    x_min=detection.box[0],
                    y_min=detection.box[1],
                    x_max=detection.box[2],
                    y_max=detection.box[3],
                    score=detection.score,
                    label=detection.label,
                )
                for detection in detections
            ],
            mask=TensorField(tensor_name=mask_name),
            width=image.width,
            height=image.height,
            masks=masks,
        )

    def _resolve_labels(self, config: ObjectDetector_Diffusers_Config) -> list[str] | None:
        """The classes to look for, or None for all of them."""
        requested: dict[str, str] = {}
        for label in self.labels.split(","):
            label = label.strip()
            # Grounding DINO reads each text as a sentence, so "dog" and "dog." are the same request.
            if config.labels is None:
                label = label.rstrip(".").strip()
            if label:
                requested.setdefault(label.lower(), label)

        if config.labels is None:
            if not requested:
                raise ValueError(f"'{config.name}' finds what a text describes: enter it in 'labels'.")
            return list(requested.values())

        if not requested:
            return None
        known = {label.lower(): label for label in config.labels}
        unknown = [label for key, label in requested.items() if key not in known]
        if unknown:
            raise ValueError(
                f"'{config.name}' does not detect {', '.join(unknown)}. Its classes are: {', '.join(config.labels)}."
            )
        return [known[key] for key in requested]

    def _filter(self, detections: list[Detection]) -> list[Detection]:
        if not detections or self.detection_filter == "all":
            return detections
        if self.detection_filter == "largest":
            return [max(detections, key=lambda detection: detection.area)]
        return [max(detections, key=lambda detection: detection.score)]
