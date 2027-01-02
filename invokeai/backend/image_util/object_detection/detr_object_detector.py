from typing import Optional

import torch
from PIL import Image
from transformers import BaseImageProcessor, PreTrainedModel

from invokeai.backend.image_util.object_detection.detection import Detection, box_iou, clip_box
from invokeai.backend.raw_model import RawModel

# D-FINE returns some objects twice, mostly with an IoU of 0.9 or more. The limit is high so that two people who
# overlap stay two.
DUPLICATE_IOU = 0.8
# What `id2label` calls the class numbers its dataset leaves unused.
UNUSED_LABEL = "N/A"


def _image_share(pixel_mask: torch.Tensor | None) -> tuple[float, float]:
    """The share of the model input's height and width that the image covers. Padding goes below and to the right."""
    if pixel_mask is None:
        return 1.0, 1.0
    valid = pixel_mask[0].bool()
    height, width = valid.shape
    return int(valid.any(dim=1).sum()) / height, int(valid.any(dim=0).sum()) / width


class DetrObjectDetector(RawModel):
    """A fixed-class transformers detector (RF-DETR or D-FINE) with its image processor.

    A `RawModel` and not an `nn.Module` on purpose: the model cache then always loads it whole. RF-DETR reads
    `reference_point_embed.weight` and `query_feat.weight` directly, which breaks under partial loading."""

    def __init__(self, model: PreTrainedModel, image_processor: BaseImageProcessor):
        self._model = model
        self._image_processor = image_processor

    @torch.no_grad()
    def detect(self, image: Image.Image, labels: list[str] | None, threshold: float) -> list[Detection]:
        """The objects of the given classes (all if None) in an RGB image that score above `threshold`, best first."""
        wanted = None if labels is None else {label.lower() for label in labels}
        names = {int(index): name.strip() for index, name in self._model.config.id2label.items()}
        classes = {
            index: name
            for index, name in names.items()
            if name != UNUSED_LABEL and (wanted is None or name.lower() in wanted)
        }
        if not classes:
            return []
        class_ids = list(classes)

        inputs = self._image_processor(images=image, return_tensors="pt").to(self._model.device)
        # A padding processor's mask is kept from the model: its outputs are then relative to the padded input, and
        # are mapped to the image here. Given the mask, RF-DETR places its boxes markedly worse.
        height_share, width_share = _image_share(inputs.pop("pixel_mask", None))
        outputs = self._model(**inputs)

        # One class per query: the best of the wanted ones.
        scores, best = outputs.logits[0].sigmoid()[:, class_ids].max(dim=1)
        queries = (scores > threshold).nonzero().flatten()
        hits = sorted(
            zip(
                scores[queries].tolist(),
                best[queries].tolist(),
                outputs.pred_boxes[0][queries].tolist(),
                queries.tolist(),
                strict=True,
            ),
            key=lambda hit: hit[0],
            reverse=True,
        )

        kept: list[tuple[str, float, tuple[int, int, int, int], int]] = []
        for score, column, (cx, cy, w, h), query in hits:
            corners = (
                (cx - w / 2) / width_share * image.width,
                (cy - h / 2) / height_share * image.height,
                (cx + w / 2) / width_share * image.width,
                (cy + h / 2) / height_share * image.height,
            )
            box = clip_box(corners, image.width, image.height)
            label = classes[class_ids[column]]
            if box is None or any(other[0] == label and box_iou(other[2], box) > DUPLICATE_IOU for other in kept):
                continue
            kept.append((label, score, box, query))

        pred_masks = getattr(outputs, "pred_masks", None)
        mask_logits: list[torch.Tensor | None] = [None] * len(kept)
        if pred_masks is not None and kept:
            rows, columns = pred_masks.shape[-2:]
            rows, columns = max(1, round(rows * height_share)), max(1, round(columns * width_share))
            kept_masks = pred_masks[0][[query for *_, query in kept], :rows, :columns]
            mask_logits = list(kept_masks.float().cpu().unbind())
        return [
            Detection(label=label, score=score, box=box, mask_logits=logits)
            for (label, score, box, _), logits in zip(kept, mask_logits, strict=True)
        ]

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        self._model.to(device=device, dtype=dtype)

    def calc_size(self) -> int:
        # HACK: model_util imports this module.
        from invokeai.backend.model_manager.load.model_util import calc_module_size

        return calc_module_size(self._model)
