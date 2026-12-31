"""Native text-to-image sampling for SenseNova."""

# Adapted from NEOChatModel.t2i_generate in OpenSenseNova/SenseNova-U1,
# commit 79389c582e6afa887207f0a377762b31c305c5de (Apache-2.0).
# See NOTICE.md and LICENSE.txt.

import math
from collections.abc import Callable

import torch
from transformers import PreTrainedTokenizerBase

from invokeai.backend.sensenova._vendor.conversation import get_conv_template
from invokeai.backend.sensenova._vendor.modeling_neo_chat import (
    NEOChatModel,
    clear_flash_kv_cache,
    prepare_flash_kv_cache,
)
from invokeai.backend.sensenova._vendor.modeling_qwen3 import create_block_causal_mask
from invokeai.backend.sensenova._vendor.utils import SYSTEM_MESSAGE_FOR_GEN
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo

MIN_TIMESTEP_SHIFT = 0.1
MAX_TIMESTEP_SHIFT = 10.0
MAX_IMAGE_PIXELS = 16 * 1024 * 1024


def validate_image_size(width: int, height: int, image_patch_size: int = 32) -> None:
    """Validate the patch grid and bound the total generation area."""
    if width <= 0 or height <= 0 or width % image_patch_size or height % image_patch_size:
        raise ValueError(f"SenseNova dimensions must be positive multiples of {image_patch_size}.")

    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"SenseNova image area must not exceed {MAX_IMAGE_PIXELS:,} pixels.")


def validate_vision_image_size(model: NEOChatModel, width: int, height: int) -> None:
    max_side = model.patch_size * model.config.vision_config.max_position_embeddings_vision

    if max(width, height) > max_side:
        raise ValueError(f"SenseNova image dimensions must not exceed {max_side:,} pixels per side.")


def tokenize_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    template_name: str,
) -> SenseNovaConditioningInfo:
    """Build the conditional and unconditional text prefixes."""

    def tokenize(text: str, conditional: bool) -> torch.Tensor:
        template = get_conv_template(template_name)

        if conditional:
            template.system_message = SYSTEM_MESSAGE_FOR_GEN

        template.append_message(template.roles[0], text)
        template.append_message(template.roles[1], None)

        suffix = "<think>\n\n</think>\n\n<img>" if conditional else "<img>"
        query = template.get_prompt() + suffix

        return tokenizer(query, return_tensors="pt")["input_ids"].cpu()

    return SenseNovaConditioningInfo(
        positive_input_ids=tokenize(prompt, conditional=True),
        unconditional_input_ids=tokenize("", conditional=False),
    )


def shifted_timesteps(
    steps: int,
    shift: float,
    device: torch.device,
) -> torch.Tensor:
    """Construct the native increasing flow-matching time schedule."""
    if steps < 1:
        raise ValueError("SenseNova requires at least one denoising step.")

    if not math.isfinite(shift) or not MIN_TIMESTEP_SHIFT <= shift <= MAX_TIMESTEP_SHIFT:
        raise ValueError(
            f"SenseNova timestep shift must be finite and between {MIN_TIMESTEP_SHIFT} and {MAX_TIMESTEP_SHIFT}."
        )

    t = torch.linspace(0.0, 1.0, steps + 1, device=device)
    sigma = 1 - t
    sigma = shift * sigma / (1 + (shift - 1) * sigma)

    return 1 - sigma


@torch.no_grad()
def denoise(
    model: NEOChatModel,
    conditioning: SenseNovaConditioningInfo,
    *,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    device: torch.device,
    timestep_shift: float = 3.0,
    step_callback: Callable[[int, torch.Tensor], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Generate a single normalized RGB image with a cache-locked model."""
    if not math.isfinite(cfg_scale) or cfg_scale < 1:
        raise ValueError("SenseNova CFG scale must be finite and at least 1.")

    merge_size = int(1 / model.downsample_ratio)
    patch_size = model.patch_size
    image_patch_size = patch_size * merge_size

    validate_image_size(width, height, image_patch_size)
    validate_vision_image_size(model, width, height)

    if model.concat_time_token_num != 0:
        raise ValueError("Unsupported SenseNova time-token configuration.")

    timesteps = shifted_timesteps(steps, timestep_shift, device)
    token_h = height // image_patch_size
    token_w = width // image_patch_size
    image_tokens = token_h * token_w
    grid_h = height // patch_size
    grid_w = width // patch_size

    image_size = (width, height)
    grid_hw = torch.tensor([[grid_h, grid_w]], device=device)

    def prepare_prefix(input_ids: torch.Tensor):
        input_ids = input_ids.to(device=device)
        positions = torch.arange(input_ids.shape[1], dtype=torch.long, device=device)
        zeros = torch.zeros_like(positions)
        indexes = torch.stack([positions, zeros, zeros], dim=0)
        mask = {"full_attention": create_block_causal_mask(positions)}

        cache, hidden = model._t2i_prefix_forward(input_ids, indexes, mask)

        if hidden.device != input_ids.device:
            raise ValueError(f"SenseNova prefix output is on {hidden.device}, expected {input_ids.device}.")

        return cache, hidden

    positive_cache = None
    unconditional_cache = None

    t_eps = 0.02

    try:
        if check_cancel is not None:
            check_cancel()

        positive_cache, hidden = prepare_prefix(conditioning.positive_input_ids)
        dtype = hidden.dtype
        del hidden

        positive_indexes = model._build_t2i_image_indexes(
            token_h,
            token_w,
            conditioning.positive_input_ids.shape[1],
            device=device,
        )

        unconditional_indexes = None

        if cfg_scale > 1:
            if check_cancel is not None:
                check_cancel()

            unconditional_cache, hidden = prepare_prefix(conditioning.unconditional_input_ids)
            del hidden

            unconditional_indexes = model._build_t2i_image_indexes(
                token_h,
                token_w,
                conditioning.unconditional_input_ids.shape[1],
                device=device,
            )

        prepare_flash_kv_cache(positive_cache, image_tokens, batch_size=1)

        if unconditional_cache is not None:
            prepare_flash_kv_cache(unconditional_cache, image_tokens, batch_size=1)

        noise_scale = model.noise_scale

        if model.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
            base = float(model.noise_scale_base_image_seq_len)
            scale = math.sqrt((grid_h * grid_w) / (merge_size**2) / base)
            noise_scale = scale * float(model.noise_scale)

            if model.noise_scale_mode == "dynamic_sqrt":
                noise_scale = math.sqrt(noise_scale)

        noise_scale = min(noise_scale, model.noise_scale_max_value)

        generator = torch.Generator(device=device).manual_seed(seed)

        image = noise_scale * torch.randn(
            (1, 3, height, width),
            device=device,
            dtype=dtype,
            generator=generator,
        )

        attention_mask = {"full_attention": None}

        for step in range(steps):
            if check_cancel is not None:
                check_cancel()

            t = timesteps[step]
            t_next = timesteps[step + 1]

            z = model.patchify(image, image_patch_size)

            image_input = model.patchify(image, patch_size, channel_first=True)

            image_embeds = model.extract_feature(
                image_input.view(grid_h * grid_w, -1),
                gen_model=True,
                grid_hw=grid_hw,
            ).view(1, image_tokens, -1)

            t_expanded = t.expand(image_tokens)

            timestep_embeddings = model.fm_modules["timestep_embedder"](t_expanded).view(1, image_tokens, -1)

            if model.add_noise_scale_embedding:
                noise_scale_tensor = torch.full_like(
                    t_expanded,
                    noise_scale / model.noise_scale_max_value,
                )
                noise_embeddings = model.fm_modules["noise_scale_embedder"](noise_scale_tensor).view(
                    1, image_tokens, -1
                )

                timestep_embeddings += noise_embeddings

            image_embeds = image_embeds + timestep_embeddings

            positive = model._t2i_predict_v(
                image_embeds,
                positive_indexes,
                attention_mask,
                positive_cache,
                t,
                z,
                image_tokens,
                timestep_embeddings=timestep_embeddings,
                image_size=image_size,
                t_eps=t_eps,
            )

            if unconditional_cache is not None:
                unconditional = model._t2i_predict_v(
                    image_embeds,
                    unconditional_indexes,
                    attention_mask,
                    unconditional_cache,
                    t,
                    z,
                    image_tokens,
                    timestep_embeddings=timestep_embeddings,
                    image_size=image_size,
                    t_eps=t_eps,
                )

                velocity = unconditional + cfg_scale * (positive - unconditional)
            else:
                velocity = positive

            z = z + (t_next - t) * velocity

            image = model.unpatchify(z, image_patch_size, height, width)

            if step_callback is not None:
                step_callback(step + 1, image)

            if check_cancel is not None:
                check_cancel()

        return image

    finally:
        clear_flash_kv_cache(positive_cache)
        clear_flash_kv_cache(unconditional_cache)
