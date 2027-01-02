from dataclasses import dataclass

import torch
import torch.nn.functional as F

# Some detectors return an object twice, mostly with an IoU of 0.9 or more. The limit is high so that two people who
# overlap stay two.
DUPLICATE_IOU = 0.8


@dataclass(frozen=True)
class Detection:
    """One detected object."""

    label: str
    score: float
    box: tuple[int, int, int, int]
    """`(x_min, y_min, x_max, y_max)` in pixels of the image, clipped to it, with a positive area."""
    mask_logits: torch.Tensor | None = None
    """The model's low-resolution outline `[h, w]` on the CPU, where it gives one. Kept at the model's size, so that
    many hits on a large image do not each hold a full-size mask."""

    @property
    def area(self) -> int:
        x_min, y_min, x_max, y_max = self.box
        return (x_max - x_min) * (y_max - y_min)

    def mask(self, height: int, width: int) -> torch.Tensor | None:
        """The outline as a bool mask `[height, width]`, or None if the model gives only a box."""
        if self.mask_logits is None:
            return None
        logits = self.mask_logits[None, None].float()
        return F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)[0, 0] > 0


def clip_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int] | None:
    """The box's corners rounded to pixels and clipped to the image, or None if nothing of it is left."""
    x_min, x_max = (min(max(round(x), 0), width) for x in (box[0], box[2]))
    y_min, y_max = (min(max(round(y), 0), height) for y in (box[1], box[3]))
    if x_max <= x_min or y_max <= y_min:
        return None
    return x_min, y_min, x_max, y_max


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two `(x_min, y_min, x_max, y_max)` boxes with a positive area."""
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union
