"""MiniMax-H3-Image text conditioning.

Reproduces ``MiniMaxH3ImageTextEncoderStep`` and ``MiniMaxH3ImageEditTextEncoderStep``: the prompt verbatim with no
chat template and no special tokens, truncated to 4096 tokens; an edit prepends, per reference, a ``"Picture i: "``
label (no angle brackets, unlike the ``<Picture i>`` the video model and the user's prompt use) and its vision
block. The forward pass is shared with MiniMax-H3 video.
"""

from dataclasses import dataclass

import torch
from PIL import Image

from invokeai.backend.minimax_h3.text_conditioning import run_text_conditioner, validate_text_encoder_depth
from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, MAX_TEXT_TOKENS, TEXT_TAG


def build_presentation(
    tokenizer, prompt: str, image_token_counts: list[int] | None = None
) -> tuple[list[int], list[int]]:
    """Tokenize the presentation and return ``(token_ids, token_tags)``.

    ``image_token_counts`` is the number of ``<|image_pad|>`` tokens of every reference (``grid_thw.prod() //
    merge_size**2``), in packed order. Labels are tagged text, vision blocks image, the prompt text.
    """
    token_ids: list[int] = []
    token_tags: list[int] = []
    for index, count in enumerate(image_token_counts or []):
        label_ids = tokenizer(f"Picture {index + 1}: ", add_special_tokens=False)["input_ids"][:MAX_TEXT_TOKENS]
        vision_ids = (
            [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
            + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * count
            + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
        )
        token_ids += label_ids + vision_ids
        token_tags += [TEXT_TAG] * len(label_ids) + [IMAGE_TAG] * len(vision_ids)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:MAX_TEXT_TOKENS]
    return token_ids + prompt_ids, token_tags + [TEXT_TAG] * len(prompt_ids)


@dataclass(frozen=True)
class Presentation:
    """A tokenized request: what the conditioner is fed, and what its size is known from before it runs."""

    token_ids: list[int]
    token_tags: list[int]
    vision_inputs: dict[str, torch.Tensor] | None
    num_vision_patches: int
    """Rows the vision tower processes (``image_grid_thw.prod(dim=1).sum()``), before the 2x2 merge."""


def build_request_presentation(
    tokenizer, processor, prompt: str, vision_images: list[Image.Image] | None = None
) -> Presentation:
    """Tokenize a text-to-image prompt, or an edit prompt with its reference images, and run the image processor.

    Needs no text encoder, so a caller can size the encoder's working memory before it locks the encoder.

    Args:
        tokenizer: The Qwen2 fast tokenizer.
        processor: The ``Qwen3VLProcessor``.
        prompt: A single non-empty string.
        vision_images: The references resized for the vision tower (``PreparedReference.vision_image``), in
            packed order; None or empty for text-to-image.
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError(
            f"MiniMax-H3-Image packs one request into one sequence, so the prompt must be a non-empty string, got {prompt!r}."
        )
    vision_inputs = None
    image_token_counts = None
    num_vision_patches = 0
    if vision_images:
        vision = processor.image_processor(images=vision_images, return_tensors="pt")
        vision_inputs = {"pixel_values": vision["pixel_values"], "image_grid_thw": vision["image_grid_thw"]}
        merge_area = processor.image_processor.merge_size**2
        image_token_counts = [int(grid.prod()) // merge_area for grid in vision["image_grid_thw"]]
        num_vision_patches = int(vision["image_grid_thw"].prod(dim=1).sum())

    token_ids, token_tags = build_presentation(tokenizer, prompt, image_token_counts)
    return Presentation(token_ids, token_tags, vision_inputs, num_vision_patches)


@torch.no_grad()
def encode_presentation(
    text_encoder, processor, presentation: Presentation, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a presentation.

    Args:
        text_encoder: A ``Qwen3VLForConditionalGeneration``, the full 64-layer checkpoint or the H3 single-file
            encoder truncated to 50 layers with an Identity final norm.
        processor: The ``Qwen3VLProcessor``.
        presentation: From :func:`build_request_presentation`.
        device: The device to run the conditioner on.

    Returns:
        ``(prompt_embeds, text_token_tags)``: the ``(1, num_text_rows, hidden)`` unnormalized hidden state after
        decoder layer 50 and the ``(num_text_rows,)`` modality tag of every row.
    """
    validate_text_encoder_depth(text_encoder)
    prompt_embeds = run_text_conditioner(
        text_encoder, processor, presentation.token_ids, presentation.vision_inputs, device
    )
    return prompt_embeds, torch.tensor(presentation.token_tags, dtype=torch.long)


def encode_prompt(
    text_encoder,
    tokenizer,
    processor,
    prompt: str,
    vision_images: list[Image.Image] | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build and encode a text-to-image prompt, or an edit prompt with its reference images."""
    presentation = build_request_presentation(tokenizer, processor, prompt, vision_images)
    return encode_presentation(text_encoder, processor, presentation, device)
