"""Native SenseNova reference features and multimodal prompt preparation."""

# Adapted from NEOChatModel.it2i_generate in OpenSenseNova/SenseNova-U1,
# commit 79389c582e6afa887207f0a377762b31c305c5de (Apache-2.0).
# See NOTICE.md and LICENSE.txt.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from invokeai.backend.sensenova._vendor.conversation import get_conv_template
from invokeai.backend.sensenova._vendor.utils import SYSTEM_MESSAGE_FOR_GEN
from invokeai.backend.sensenova.reference_images import MAX_REFERENCE_IMAGES
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel


@torch.no_grad()
def encode_reference_patches(
    tower: NEOVisionModel, pixels: torch.Tensor, grid_hw: torch.Tensor, *, device: torch.device
) -> torch.Tensor:
    """Encode preprocessed patches with a cache-locked tower and return CPU features."""
    dtype = tower.embeddings.patch_embedding.weight.dtype
    embeds = tower(
        pixel_values=pixels.to(device=device, dtype=dtype),
        grid_hw=grid_hw.to(device=device),
    ).last_hidden_state
    expected_tokens = int((grid_hw // 2).prod(dim=1).sum().item())
    if embeds.ndim != 2 or embeds.shape[0] != expected_tokens:
        raise ValueError("SenseNova vision features do not match the reference patch grid.")
    return embeds.cpu()


@torch.no_grad()
def encode_generated_image(
    tower: NEOVisionModel,
    image: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode generated RGB pixels for native interleaved inference.

    Adapted from NEOChatModel.interleave_gen at the pinned upstream
    revision documented in NOTICE.md. Preserve the generated resolution
    and normalize directly without an intermediate PIL conversion.
    """
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("SenseNova feedback requires a single RGB image tensor.")

    patch_size = tower.embeddings.patch_size
    merge_size = tower.embeddings.downsample_factor
    height, width = image.shape[-2:]
    image_patch_size = patch_size * merge_size

    if min(height, width) <= 0 or height % image_patch_size or width % image_patch_size:
        raise ValueError("SenseNova feedback dimensions must match the vision patch grid.")

    grid_h = height // patch_size
    grid_w = width // patch_size

    if max(grid_h, grid_w) > tower.config.max_position_embeddings_vision:
        raise ValueError("SenseNova feedback exceeds the vision position limit.")

    dtype = tower.embeddings.patch_embedding.weight.dtype
    pixels = image.to(device=device, dtype=dtype)

    raw = pixels * 0.5 + 0.5

    mean = raw.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = raw.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    normalized = (raw - mean) / std

    patches = (
        normalized[0]
        .reshape(3, grid_h, patch_size, grid_w, patch_size)
        .permute(1, 3, 0, 2, 4)
        .reshape(grid_h * grid_w, 3 * patch_size**2)
    )

    grid_hw = torch.tensor(
        [[grid_h, grid_w]],
        dtype=torch.long,
        device=device,
    )

    features = tower(
        pixel_values=patches,
        grid_hw=grid_hw,
    ).last_hidden_state

    expected_tokens = (grid_h // merge_size) * (grid_w // merge_size)

    if features.ndim != 2 or features.shape[0] != expected_tokens:
        raise ValueError("SenseNova feedback features do not match the vision patch grid.")

    return features, grid_hw


def tokenize_edit_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    template_name: str,
    reference_embeds: torch.Tensor,
    reference_grid_hw: torch.Tensor,
) -> SenseNovaConditioningInfo:
    """Prepare the three native CFG prefixes using ordered, precomputed reference features."""
    if reference_grid_hw.ndim != 2 or reference_grid_hw.shape[1] != 2 or reference_grid_hw.dtype != torch.long:
        raise ValueError("SenseNova reference grids must have shape [N, 2] and integer coordinates.")
    grid_hw = reference_grid_hw.cpu()
    count = grid_hw.shape[0]
    if not 1 <= count <= MAX_REFERENCE_IMAGES:
        raise ValueError(f"SenseNova requires between 1 and {MAX_REFERENCE_IMAGES} reference images for editing.")
    if (grid_hw <= 0).any() or (grid_hw % 2 != 0).any():
        raise ValueError("SenseNova reference grids must contain positive, even patch dimensions.")
    token_counts = (grid_hw // 2).prod(dim=1).tolist()
    if reference_embeds.ndim != 2 or reference_embeds.shape[0] != sum(token_counts):
        raise ValueError("SenseNova vision features do not match the reference patch grid.")

    special_tokens = ("<img>", "</img>", "<IMG_CONTEXT>")
    if any(token in prompt for token in special_tokens):
        raise ValueError("SenseNova editing prompts must not contain internal image tokens.")
    start_id, end_id, context_id = tokenizer.convert_tokens_to_ids(list(special_tokens))
    ids = (start_id, end_id, context_id)
    if len(set(ids)) != 3 or any(i is None or i == tokenizer.unk_token_id for i in ids):
        raise ValueError("SenseNova tokenizer is missing distinct image tokens.")

    markers = prompt.count("<image>")
    if markers > count:
        raise ValueError("SenseNova prompt contains more image placeholders than reference images.")
    if markers == 0 and count > 1:
        prompt = "".join(f"Image-{i + 1}:<image>\n" for i in range(count)) + prompt
    else:
        prompt = "<image>\n" * (count - markers) + prompt

    def tokenize(text: str, *, positive: bool, with_images: bool) -> torch.Tensor:
        template = get_conv_template(template_name)
        if positive:
            template.system_message = SYSTEM_MESSAGE_FOR_GEN
        template.append_message(template.roles[0], text)
        template.append_message(template.roles[1], None)
        suffix = "<think>\n\n</think>\n\n<img>" if positive else "<img>"
        query = template.get_prompt() + suffix
        if with_images:
            for n in token_counts:
                query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * n + "</img>", 1)
        input_ids = tokenizer(query, return_tensors="pt")["input_ids"].cpu()
        expected = sum(token_counts) if with_images else 0
        if int((input_ids == context_id).sum().item()) != expected:
            raise ValueError("SenseNova image token count does not match the reference patch grid.")
        return input_ids

    return SenseNovaConditioningInfo(
        positive_input_ids=tokenize(prompt, positive=True, with_images=True),
        unconditional_input_ids=tokenize("", positive=False, with_images=False),
        image_input_ids=tokenize("<image>" * count, positive=False, with_images=True),
        reference_embeds=reference_embeds.detach().cpu(),
        reference_grid_hw=grid_hw,
        image_context_token_id=context_id,
        image_start_token_id=start_id,
    )
