from typing import Literal

import torch
from PIL import Image

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import BoundingBoxField, ImageField, InputField, OutputField, TensorField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.sam3_segment import sam3_on_device
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import GroundingDinoPipeline
from invokeai.backend.image_util.object_detection.detection import Detection
from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.image_util.object_detection.sam3_detection import (
    MASK_THRESHOLD,
    Sam3Detection,
    merge_duplicates,
    sam3_detections,
)
from invokeai.backend.image_util.segment_anything.sam3_pipeline import (
    encode_sam3_image,
    find_sam3_instances,
)
from invokeai.backend.model_manager.configs.object_detector import ObjectDetector_Diffusers_Config
from invokeai.backend.model_manager.configs.sam3 import SAM3_Diffusers_Config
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
    tags=["object detection", "segmentation", "mask", "grounding dino", "rf-detr", "d-fine", "sam3"],
    category="segmentation",
    version="1.0.0",
)
class DetectObjectsInvocation(BaseInvocation):
    """Finds objects in an image and returns their boxes and a mask."""

    image: ImageField = InputField(description="The image to search.")
    model: ModelIdentifierField = InputField(
        description="An object detection model, or SAM 3, which finds what a text names.",
        ui_model_type=[ModelType.ObjectDetector, ModelType.SAM3],
    )
    labels: str = InputField(
        default="",
        description="What to find, separated by commas. Empty finds every class the model knows; "
        "Grounding DINO and SAM 3 need text here.",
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
        if not isinstance(config, (ObjectDetector_Diffusers_Config, SAM3_Diffusers_Config)):
            raise ValueError(f"'{config.name}' is not an object detection model.")
        # Checked before the model is loaded.
        # SAM 3 has no class list.
        known = config.labels if isinstance(config, ObjectDetector_Diffusers_Config) else None
        labels = self._resolve_labels(config.name, known)

        image = context.images.get_pil(self.image.image_name, mode="RGB")
        detections: list[Detection]
        if isinstance(config, SAM3_Diffusers_Config):
            assert labels is not None
            detections = self._detect_with_sam3(context, image, labels)
        else:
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

    def _detect_with_sam3(self, context: InvocationContext, image: Image.Image, labels: list[str]) -> list[Detection]:
        found: list[Sam3Detection] = []
        with sam3_on_device(context, self.model) as (model, processor, device, dtype):
            if context.util.is_canceled():
                raise CanceledException
            # Once for all phrases: it is most of the work.
            vision_embeds = encode_sam3_image(model, processor, image, device, dtype)
            for label in labels:
                if context.util.is_canceled():
                    raise CanceledException
                instances = find_sam3_instances(
                    model,
                    processor,
                    image,
                    label,
                    positive_boxes=[],
                    negative_boxes=[],
                    score_threshold=self.score_threshold,
                    mask_threshold=MASK_THRESHOLD,
                    mask_filter="all",
                    device=device,
                    dtype=dtype,
                    vision_embeds=vision_embeds,
                )
                found += sam3_detections(instances, label, image.width, image.height)
        return [*merge_duplicates(found)]

    def _resolve_labels(self, name: str, known_labels: list[str] | None) -> list[str] | None:
        """The classes to look for, or None for all of them."""
        requested: dict[str, str] = {}
        for label in self.labels.split(","):
            label = label.strip()
            # Grounding DINO reads each text as a sentence, so "dog" and "dog." are the same request.
            if known_labels is None:
                label = label.rstrip(".").strip()
            if label:
                requested.setdefault(label.lower(), label)

        if known_labels is None:
            if not requested:
                raise ValueError(f"'{name}' finds what a text describes: enter it in 'labels'.")
            return list(requested.values())

        if not requested:
            return None
        known = {label.lower(): label for label in known_labels}
        unknown = [label for key, label in requested.items() if key not in known]
        if unknown:
            raise ValueError(
                f"'{name}' does not detect {', '.join(unknown)}. Its classes are: {', '.join(known_labels)}."
            )
        return [known[key] for key in requested]

    def _filter(self, detections: list[Detection]) -> list[Detection]:
        if not detections or self.detection_filter == "all":
            return detections
        if self.detection_filter == "largest":
            return [max(detections, key=lambda detection: detection.area)]
        return [max(detections, key=lambda detection: detection.score)]
