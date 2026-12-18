"""MOSS-Image's prompt encoding: a chat-templated user turn, read from Qwen3.5-9B after its final norm.

Mirrors the reference pipeline's `encode_prompt` (OpenMOSS-Team/MOSS-Image-Base, revision
1ceede80badddd6a7812069619edaa5633587192): the prompt becomes the user turn of a chat with the
generation prompt and thinking enabled, so the formatted string ends in the assistant's opening
`<think>`, and its tokens are encoded in one unpadded forward.

`encode_moss_prompt_with_images` adds reference images ahead of the prompt, read by Qwen3.5's vision tower, as
ai-toolkit trains MOSS-Image edit LoRAs (ostris/ai-toolkit `extensions_built_in/diffusion_models/moss_image`).
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from PIL import Image
from transformers import PreTrainedTokenizerBase

from invokeai.backend.krea2.text_encoding import prepare_vlm_reference
from invokeai.backend.util.logging import InvokeAILogger

if TYPE_CHECKING:
    # Not imported at runtime: transformers' qwen3_5 modeling module costs ~0.25 s, which every app
    # start would otherwise pay through the node module that imports this one.
    from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder

logger = InvokeAILogger.get_logger(__name__)

# ai-toolkit's edit defaults: up to three references, read by the vision tower at no more than 384^2 pixels
# (`vlm_max_pixels`, 144 merged tokens), each side at least 32. Detail reaches the transformer through the
# references' latents, not through these tokens.
MOSS_MAX_REFERENCE_IMAGES = 3
MOSS_VLM_MAX_PIXELS = 384 * 384
MOSS_VLM_MIN_SIDE = 32


def encode_moss_prompt(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    encoder: "Qwen35Encoder",
    max_length: int = 4096,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Encode a prompt the way MOSS-Image's reference pipeline does.

    Args:
        prompt: The prompt. An empty one still encodes: the chat template alone yields tokens.
        tokenizer: The Qwen3.5 tokenizer.
        encoder: A Qwen3.5-9B encoder built with its final norm.
        max_length: Tokens kept of the formatted prompt; the reference pipeline's default. A longer
            prompt loses its end, the assistant turn included, exactly as in the reference.
        device: Where to run the encoder: its compute device, not where its weights happen to sit,
            since partial loading may have offloaded them all.

    Returns:
        Shape (seq_len, hidden_size), on `device`, in the encoder's dtype.
    """
    formatted = _chat(tokenizer, prompt)
    input_ids = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=max_length).input_ids
    # A prompt of exactly `max_length` tokens fills the budget without losing anything; only count again then.
    if input_ids.shape[1] == max_length and len(tokenizer(formatted).input_ids) > max_length:
        logger.warning(
            f"The MOSS-Image prompt is longer than {max_length} tokens and was truncated, as the reference "
            "pipeline does. Shorten it for best results."
        )
    return encoder.last_hidden_state(input_ids.to(device))[0]


@dataclass(frozen=True)
class MossImagePromptInputs:
    """A prompt with reference images, tokenized on the CPU by `tokenize_moss_prompt_with_images`."""

    input_ids: torch.Tensor
    """Shape (1, seq_len): the whole sequence, image runs included, never truncated."""
    image_mask: torch.Tensor
    """Shape (seq_len,): which tokens the vision tower's merged patches replace."""
    pixel_values: torch.Tensor
    """The image processor's patches of every image, in order."""
    grid_thw: torch.Tensor
    """Shape (num_images, 3): each image's patch grid."""
    merge_size: int
    """Patches merged per side into one token."""


def tokenize_moss_prompt_with_images(
    prompt: str, images: Sequence[torch.Tensor], tokenizer: PreTrainedTokenizerBase
) -> MossImagePromptInputs:
    """Tokenize a prompt with reference images, as ai-toolkit trains MOSS-Image edit LoRAs.

    ai-toolkit's ``MossImageModel._encode_with_images``: each image, prepared by `prepare_moss_vlm_reference`, is
    named ahead of the prompt (``Picture N: <|vision_start|>`` + one ``<|image_pad|>`` per merged patch +
    ``<|vision_end|>``) in the same chat turn as `encode_moss_prompt`'s, without truncation, which would cut the
    image runs apart. Qwen3.5-9B's image processor is Qwen3-VL's (see `invokeai.backend.qwen3_5.qwen3_5_vl`).

    Args:
        images: ``(3, H, W)`` float images in ``[0, 1]``, from `prepare_moss_vlm_reference`.
    """
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import build_qwen3_vl_image_processor

    if not images:
        raise ValueError("tokenize_moss_prompt_with_images needs at least one reference image.")
    image_processor = build_qwen3_vl_image_processor()
    merge_size: int = image_processor.merge_size
    pixels = image_processor(images=list(images), return_tensors="pt", do_rescale=False)
    grid_thw: torch.Tensor = pixels["image_grid_thw"]
    counts = (grid_thw.prod(-1) // merge_size**2).tolist()
    content = "".join(
        f"Picture {i + 1}: <|vision_start|>{'<|image_pad|>' * n}<|vision_end|>" for i, n in enumerate(counts)
    )
    input_ids = tokenizer(_chat(tokenizer, content + prompt), return_tensors="pt").input_ids
    image_mask = input_ids[0] == tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if int(image_mask.sum()) != sum(counts):
        raise ValueError(
            "The MOSS-Image prompt's image placeholders do not match its reference images. Remove any "
            "'<|image_pad|>' from the prompt text."
        )
    return MossImagePromptInputs(input_ids, image_mask, pixels["pixel_values"], grid_thw, merge_size)


def encode_moss_prompt_with_images(
    inputs: MossImagePromptInputs, encoder: "Qwen35Encoder", vision_tower: torch.nn.Module, *, device: torch.device
) -> torch.Tensor:
    """Encode `tokenize_moss_prompt_with_images` output as `transformers.Qwen3_5Model` reads a prompt with images.

    The tower's merged patch embeddings replace the image tokens' embeddings, and the three mRoPE axes follow the
    image grids (`_mrope_position_ids`).

    Args:
        vision_tower: Qwen3.5-9B's `Qwen3_5VisionModel`, locked on `device` with the encoder.

    Returns:
        Shape (seq_len, hidden_size), on `device`, in the encoder's dtype.
    """
    image_embeds = vision_tower(
        inputs.pixel_values.to(device, encoder.dtype), grid_thw=inputs.grid_thw.to(device), return_dict=True
    ).pooler_output
    input_ids = inputs.input_ids.to(device)
    inputs_embeds = encoder.embed_tokens(input_ids)
    inputs_embeds[:, inputs.image_mask.to(device)] = image_embeds.to(inputs_embeds.dtype)
    position_ids = _mrope_position_ids(inputs.image_mask, inputs.grid_thw, inputs.merge_size).to(device)
    return encoder.last_hidden_state(input_ids, inputs_embeds=inputs_embeds, position_ids=position_ids)[0]


def working_memory_bytes(num_tokens: int) -> int:
    """Device memory an image-prompt encode of `num_tokens` tokens needs above the weights (an estimate).

    Qwen-Image-2.1's measurement on Qwen3-VL-8B (4096 wide, as the 9B is): ~286 B * T^2 + 224 KiB * T at peak,
    the allocator reserving about a fifth more. An upper bound on attention here: only every fourth Qwen3.5
    layer attends over the whole sequence. Three references at 384^2 come to ~0.3 GB.
    """
    return int((286 * num_tokens**2 + 224 * 1024 * num_tokens) * 1.25)


def prepare_moss_vlm_reference(image: Image.Image) -> torch.Tensor:
    """A reference image for the vision tower: ai-toolkit's MOSS ``_prep_vlm_images`` (sides at least 32)."""
    return prepare_vlm_reference(image, max_pixels=MOSS_VLM_MAX_PIXELS, min_side=MOSS_VLM_MIN_SIDE)


def _mrope_position_ids(image_mask: torch.Tensor, grid_thw: torch.Tensor, merge_size: int) -> torch.Tensor:
    """The (3, 1, seq_len) mRoPE positions of one unpadded sequence: `Qwen3_5Model.get_rope_index`.

    A text run counts up on all three axes. An image run holds its start position on the temporal axis and counts
    its merged rows and columns from it on the other two; the text after it resumes past its longer side.
    """
    grids = iter(grid_thw.tolist())
    runs: list[torch.Tensor] = []
    position = 0
    for is_image, group in itertools.groupby(image_mask.tolist()):
        length = len(list(group))
        if not is_image:
            runs.append(torch.arange(length).expand(3, -1) + position)
            position += length
            continue
        _, height, width = next(grids)
        rows, cols = height // merge_size, width // merge_size
        if rows * cols != length:
            raise ValueError("Adjacent MOSS-Image reference images must be separated by text tokens.")
        runs.append(
            torch.stack(
                [
                    torch.zeros(length, dtype=torch.long),
                    torch.arange(rows).repeat_interleave(cols),
                    torch.arange(cols).repeat(rows),
                ]
            )
            + position
        )
        position += max(rows, cols)
    return torch.cat(runs, dim=1).unsqueeze(1)


def _chat(tokenizer: PreTrainedTokenizerBase, content: str) -> str:
    """`content` as the user turn, with the generation prompt and thinking enabled: the turn MOSS-Image reads."""
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if not isinstance(formatted, str):
        raise TypeError(f"Expected the chat template to render a string, got {type(formatted).__name__}.")
    return formatted
