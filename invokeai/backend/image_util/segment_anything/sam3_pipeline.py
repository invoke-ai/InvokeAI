"""Text- and exemplar-prompted segmentation with SAM 3.

The model predicts up to 200 instance masks at a low resolution (288x288). `transformers`' own post-processing
upsamples every kept instance to the image size at once, in the model's dtype on the device, and then widens it to
int64: about 11 bytes per pixel and instance, so a 2048x2048 image with 200 instances needs about 9 GB. Here the
instances are scored, filtered and selected at the low resolution on the device, only the kept low-resolution
probabilities go to the CPU, and `iter_instance_masks` upsamples one instance at a time, so memory grows with the
image size and not with its size times the number of instances. The scores and the thresholds mean what they mean in
`Sam3Processor.post_process_instance_segmentation`.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

from invokeai.backend.image_util.segment_anything.shared import BoundingBox
from invokeai.backend.util.logging import InvokeAILogger

Sam3MaskFilter = Literal["all", "largest", "highest_score"]

# The label values `Sam3Model` takes for an exemplar box: 1 adds what the box shows, 0 excludes it.
POSITIVE_BOX_LABEL = 1
NEGATIVE_BOX_LABEL = 0

# `Sam3Processor` pads the tokenized prompt to exactly this many tokens, and never truncates: a longer prompt does not
# fit the text encoder's 32 positions and fails inside the model.
TEXT_TOKEN_LIMIT = 32


@dataclass(frozen=True)
class Sam3Instances:
    """The instances found in one image, at the model's mask resolution, on the CPU."""

    probabilities: torch.Tensor
    """Shape [num_instances, mask_height, mask_width], float32: the probability that a pixel is in the instance."""
    scores: torch.Tensor
    """Shape [num_instances], float32."""
    boxes: torch.Tensor
    """Shape [num_instances, 4], float32: the model's `(x_min, y_min, x_max, y_max)`, as fractions of the image."""

    def __len__(self) -> int:
        return self.scores.shape[0]


def _no_instances() -> Sam3Instances:
    return Sam3Instances(probabilities=torch.zeros(0, 1, 1), scores=torch.zeros(0), boxes=torch.zeros(0, 4))


def fit_prompt_to_text_encoder(processor: Sam3Processor, prompt: str) -> str:
    """The prompt, cut to the tokens the text encoder has positions for (the start and end tokens included)."""
    tokenizer = processor.tokenizer
    if len(tokenizer(prompt)["input_ids"]) <= TEXT_TOKEN_LIMIT:
        return prompt
    kept = tokenizer(prompt, add_special_tokens=False)["input_ids"][: TEXT_TOKEN_LIMIT - 2]
    fitted = tokenizer.decode(kept)
    # Decoding and tokenizing again can differ by a token at the cut.
    while kept and len(tokenizer(fitted)["input_ids"]) > TEXT_TOKEN_LIMIT:
        kept = kept[:-1]
        fitted = tokenizer.decode(kept)
    InvokeAILogger.get_logger("sam3").warning(
        f"The SAM 3 prompt is longer than the text encoder's {TEXT_TOKEN_LIMIT} tokens and was cut to: {fitted!r}"
    )
    return fitted


def _clamped_boxes(boxes: list[BoundingBox], image: Image.Image) -> list[BoundingBox]:
    """The boxes inside the image, those with no area left dropped. The processor pads its boxes with -10 and skips
    their normalization wherever it finds that value, so a coordinate of exactly -10 would reach the model in pixels."""
    clamped = [
        BoundingBox(
            x_min=min(max(b.x_min, 0), image.width),
            y_min=min(max(b.y_min, 0), image.height),
            x_max=min(max(b.x_max, 0), image.width),
            y_max=min(max(b.y_max, 0), image.height),
        )
        for b in boxes
    ]
    return [b for b in clamped if b.x_max > b.x_min and b.y_max > b.y_min]


def _to_model(inputs: Mapping[str, torch.Tensor], device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        name: value.to(device=device, dtype=dtype if value.is_floating_point() else None)
        for name, value in inputs.items()
    }


@torch.no_grad()
def encode_sam3_image(
    model: Sam3Model, processor: Sam3Processor, image: Image.Image, device: torch.device, dtype: torch.dtype
) -> Sam3VisionEncoderOutput:
    """The vision encoder's output for an image, for `find_sam3_instances` to reuse across prompts of that image."""
    inputs = _to_model(processor(images=image, return_tensors="pt"), device, dtype)
    return model.get_vision_features(pixel_values=inputs["pixel_values"])


@torch.no_grad()
def find_sam3_instances(
    model: Sam3Model,
    processor: Sam3Processor,
    image: Image.Image,
    prompt: str,
    positive_boxes: list[BoundingBox],
    negative_boxes: list[BoundingBox],
    score_threshold: float,
    mask_threshold: float,
    mask_filter: Sam3MaskFilter,
    device: torch.device,
    dtype: torch.dtype,
    vision_embeds: Sam3VisionEncoderOutput | None = None,
) -> Sam3Instances:
    """Find the instances of what the prompt and the exemplar boxes describe.

    Args:
        model: The SAM 3 model, on `device`.
        processor: The SAM 3 processor.
        image: The RGB image to segment.
        prompt: A short noun phrase, such as "a red car". May be empty when positive boxes are given. Cut to what the
            text encoder takes.
        positive_boxes: Exemplar boxes in pixels of `image`: instances that look like what a box shows are found.
        negative_boxes: Exemplar boxes in pixels of `image`: instances that look like what a box shows are excluded.
            Without a prompt or a positive box, nothing is asked for.
        score_threshold: The score an instance needs to be kept.
        mask_threshold: The probability from which a pixel belongs to an instance, for "largest".
        mask_filter: Keep every instance, the one with the most pixels, or the one with the highest score. The most
            pixels are counted at the mask resolution, before any refinement: SAM 1 and 2 pick the largest of the
            full-size, refined masks. The two agree unless instances are nearly the same size.
        device: The device the model's weights compute on.
        dtype: The dtype the model computes in.
        vision_embeds: What `encode_sam3_image` returned for `image`. Without it, the image is encoded here.
    """
    positive = _clamped_boxes(positive_boxes, image)
    negative = _clamped_boxes(negative_boxes, image)
    if not prompt and not positive:
        return _no_instances()

    boxes = [*positive, *negative]
    labels = [POSITIVE_BOX_LABEL] * len(positive) + [NEGATIVE_BOX_LABEL] * len(negative)
    # Without text, the processor prompts with the boxes alone.
    inputs = processor(
        images=image if vision_embeds is None else None,
        # Without the image, the processor needs its size to place boxes.
        original_sizes=None if vision_embeds is None else [[image.height, image.width]],
        text=fit_prompt_to_text_encoder(processor, prompt) if prompt else None,
        input_boxes=[[[b.x_min, b.y_min, b.x_max, b.y_max] for b in boxes]] if boxes else None,
        input_boxes_labels=[labels] if boxes else None,
        return_tensors="pt",
    )
    inputs = _to_model(inputs, device, dtype)
    outputs = model(**inputs) if vision_embeds is None else model(vision_embeds=vision_embeds, **inputs)

    # One image: the first of the batch. The scores are those of `post_process_instance_segmentation`.
    scores = outputs.pred_logits[0].float().sigmoid()
    if outputs.presence_logits is not None:
        scores = scores * outputs.presence_logits[0].float().sigmoid()
    keep = scores > score_threshold
    scores = scores[keep]
    probabilities = outputs.pred_masks[0][keep].float().sigmoid()
    boxes = outputs.pred_boxes[0][keep].float()

    if len(scores) > 1 and mask_filter != "all":
        if mask_filter == "largest":
            chosen = (probabilities > mask_threshold).flatten(1).sum(dim=1).argmax()
        else:
            chosen = scores.argmax()
        scores, probabilities, boxes = (values[chosen].unsqueeze(0) for values in (scores, probabilities, boxes))
    return Sam3Instances(probabilities=probabilities.cpu(), scores=scores.cpu(), boxes=boxes.cpu())


def iter_instance_masks(
    instances: Sam3Instances, height: int, width: int, mask_threshold: float
) -> Iterator[torch.Tensor]:
    """The masks of the instances, one at a time: bool, shape [height, width], bilinearly upsampled from the mask
    resolution as `post_process_instance_segmentation` does."""
    for probabilities in instances.probabilities:
        yield upsample_instance_mask(probabilities, height, width, mask_threshold)


def upsample_instance_mask(probabilities: torch.Tensor, height: int, width: int, mask_threshold: float) -> torch.Tensor:
    """One instance's mask from its probabilities at the mask resolution: bool, shape [height, width]."""
    upsampled = F.interpolate(probabilities[None, None], size=(height, width), mode="bilinear", align_corners=False)
    return upsampled[0, 0] > mask_threshold
