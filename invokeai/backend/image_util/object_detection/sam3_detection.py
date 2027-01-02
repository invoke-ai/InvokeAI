"""SAM 3's instances as the detections of an object detector."""

from dataclasses import dataclass

import torch

from invokeai.backend.image_util.object_detection.detection import DUPLICATE_IOU, Detection, box_iou, clip_box
from invokeai.backend.image_util.segment_anything.mask_refinement import refine_mask
from invokeai.backend.image_util.segment_anything.sam3_pipeline import (
    Sam3Instances,
    upsample_instance_mask,
)

# The probability from which a pixel belongs to its object, as `sam3_segment` uses by default.
MASK_THRESHOLD = 0.5
# Across labels the outline decides, not the box: a coat has nearly the box of the person wearing it, and the boxes of a
# small button differ between two labels by more than `DUPLICATE_IOU` allows.
SAME_OUTLINE_IOU = 0.95
# At the mask resolution a small button has 10 to 60 pixels, so the IoU alone would tell apart what differs by one.
SAME_OUTLINE_PIXELS = 3


@dataclass(frozen=True, kw_only=True)
class Sam3Detection(Detection):
    probabilities: torch.Tensor
    """This object's mask probabilities `[h, w]` at the model's mask resolution, on the CPU."""

    def mask(self, height: int, width: int) -> torch.Tensor:
        # Unrefined, stray pixels can reach over to the neighboring object.
        return refine_mask(upsample_instance_mask(self.probabilities, height, width, MASK_THRESHOLD))


def sam3_detections(instances: Sam3Instances, label: str, width: int, height: int) -> list[Sam3Detection]:
    """The instances whose box has an area inside an image of the given size."""
    detections: list[Sam3Detection] = []
    for probabilities, score, (x_min, y_min, x_max, y_max) in zip(
        instances.probabilities, instances.scores.tolist(), instances.boxes.tolist(), strict=True
    ):
        box = clip_box((x_min * width, y_min * height, x_max * width, y_max * height), width, height)
        if box is None:
            continue
        # A copy, so that the instances that are dropped later do not stay in memory.
        detections.append(Sam3Detection(label=label, score=score, box=box, probabilities=probabilities.clone()))
    return detections


def _same_object(a: Sam3Detection, b: Sam3Detection) -> bool:
    overlap = box_iou(a.box, b.box)
    if a.label == b.label:
        return overlap > DUPLICATE_IOU
    # The boxes spare most pairs the comparison of their outlines.
    if overlap == 0:
        return False
    first, second = a.probabilities > MASK_THRESHOLD, b.probabilities > MASK_THRESHOLD
    shared, differing = int((first & second).sum()), int((first ^ second).sum())
    # Outlines without a shared pixel, such as two empty ones, are not one object.
    return shared > differing and (differing <= SAME_OUTLINE_PIXELS or shared / (shared + differing) > SAME_OUTLINE_IOU)


def merge_duplicates(detections: list[Sam3Detection]) -> list[Sam3Detection]:
    """Best score first, and an object that was found twice only with the better score: nearly the same box under one
    label, or nearly the same outline under two."""
    kept: list[Sam3Detection] = []
    for detection in sorted(detections, key=lambda detection: detection.score, reverse=True):
        if not any(_same_object(detection, other) for other in kept):
            kept.append(detection)
    return kept
