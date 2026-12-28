"""Native text-to-image and reference-conditioned sampling for SenseNova."""

# Adapted from NEOChatModel.t2i_generate and it2i_generate in OpenSenseNova/SenseNova-U1,
# commit 79389c582e6afa887207f0a377762b31c305c5de (Apache-2.0).
# See NOTICE.md and LICENSE.txt.

import math
from collections.abc import Callable

import torch
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import Cache

from invokeai.backend.sensenova._vendor.conversation import get_conv_template
from invokeai.backend.sensenova._vendor.modeling_neo_chat import (
    NEOChatModel,
    build_abs_positions_from_grid_hw,
    clear_flash_kv_cache,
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
def prepare_edit_prefix(
    model: NEOChatModel,
    conditioning: SenseNovaConditioningInfo,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
):
    """Build a multimodal KV cache and return its dtype and next temporal position."""
    # Adapted from the pinned upstream get_thw_indexes and _build_it2i_inputs.
    # Token IDs are request-local rather than attributes of the cached model.
    reference_embeds = conditioning.reference_embeds
    grid_hw = conditioning.reference_grid_hw
    context_id = conditioning.image_context_token_id
    start_id = conditioning.image_start_token_id
    if reference_embeds is None or grid_hw is None or context_id is None or start_id is None:
        raise ValueError("SenseNova editing requires complete reference conditioning.")

    input_ids = input_ids.to(device=device)
    grid_hw = grid_hw.to(device=device)
    tokens = input_ids[0]
    selected = tokens == context_id
    merge_size = int(1 / model.downsample_ratio)
    abs_w, abs_h = build_abs_positions_from_grid_hw(grid_hw // merge_size, device=device)
    if int(selected.sum().item()) != abs_w.numel() or reference_embeds.shape[0] != abs_w.numel():
        raise ValueError("SenseNova image tokens and reference features do not match the patch grid.")

    start_shift = torch.cat((torch.zeros_like(tokens[:1]), (tokens == start_id).long()))[:-1]
    temporal = (start_shift + (~selected).long()).cumsum(0) - 1
    height = torch.zeros_like(temporal)
    width = torch.zeros_like(temporal)
    height[selected] = abs_h
    width[selected] = abs_w
    indexes = torch.stack((temporal, height, width))

    embeds = model.language_model.get_input_embeddings()(input_ids)
    if reference_embeds.shape[1] != embeds.shape[-1]:
        raise ValueError("SenseNova reference feature width does not match the language model.")
    embeds[0, selected] = reference_embeds.to(device=embeds.device, dtype=embeds.dtype)
    mask = {"full_attention": create_block_causal_mask(temporal)}
    out = model.language_model.model(
        inputs_embeds=embeds,
        indexes=indexes,
        attention_mask=mask,
        use_cache=True,
    )
    hidden = out.last_hidden_state
    if hidden.device != input_ids.device:
        raise ValueError(f"SenseNova prefix output is on {hidden.device}, expected {input_ids.device}.")
    # A block of reference tokens shares one temporal position, so sequence length is not the next position.
    return out.past_key_values, hidden.dtype, int(temporal[-1].item()) + 1


def guidance_branches(
    conditioning: SenseNovaConditioningInfo, cfg_scale: float, img_cfg_scale: float
) -> tuple[bool, bool]:
    """Return whether image-only and unconditional prefixes are needed, respectively."""
    if conditioning.image_input_ids is None:
        return False, cfg_scale > 1
    needs_image = (cfg_scale != 1 or img_cfg_scale != 1) and (img_cfg_scale == 1 or cfg_scale != img_cfg_scale)
    return needs_image, img_cfg_scale != 1


def _prepare_denoise_cache(
    cache: Cache,
    image_tokens: int,
    check_cancel: Callable[[], None] | None = None,
) -> None:
    """Move prefix storage into the preallocated denoising buffers."""
    for layer in cache.layers:
        if check_cancel is not None:
            check_cancel()

        if layer.keys is None or layer.values is None:
            raise ValueError("SenseNova denoising requires an initialized prefix cache.")

        prefix_len = layer.keys.shape[2]
        total_len = prefix_len + image_tokens
        layer.flash_prefix_len = prefix_len
        layer.flash_total_len = total_len

        layer.flash_k_cache = layer.keys.new_empty(
            (layer.keys.shape[0], total_len, layer.keys.shape[1], layer.keys.shape[3])
        )
        layer.flash_k_cache[:, :prefix_len].copy_(layer.keys.transpose(1, 2))

        # Preserve prefix shape and release each original allocation before
        # migrating the next tensor.
        layer.keys = layer.flash_k_cache[:, :prefix_len].transpose(1, 2)

        layer.flash_v_cache = layer.values.new_empty(
            (layer.values.shape[0], total_len, layer.values.shape[1], layer.values.shape[3])
        )
        layer.flash_v_cache[:, :prefix_len].copy_(layer.values.transpose(1, 2))

        layer.values = layer.flash_v_cache[:, :prefix_len].transpose(1, 2)


def compact_denoise_prefix(
    cache: Cache,
    check_cancel: Callable[[], None] | None = None,
) -> None:
    """Discard temporary denoising storage while retaining conversation KV values.

    The caller owns the cache and must discard it if compaction fails.
    """
    clear_flash_kv_cache(cache)

    for layer in cache.layers:
        if check_cancel is not None:
            check_cancel()

        if layer.keys is None or layer.values is None:
            raise ValueError("SenseNova requires an initialized prefix cache.")

        # A contiguous prefix may still be a view of a larger allocation.
        # Clone explicitly so only the prefix storage remains owned.
        layer.keys = layer.keys.clone(memory_format=torch.contiguous_format)
        layer.values = layer.values.clone(memory_format=torch.contiguous_format)


def _release_denoise_cache(cache: Cache | None) -> None:
    """Release both buffer ownership and prefix views."""
    if cache is None:
        return
    clear_flash_kv_cache(cache)
    for layer in cache.layers:
        layer.keys = None
        layer.values = None


@torch.no_grad()
def sample_image_from_prefixes(
    model: NEOChatModel,
    *,
    width: int,
    height: int,
    timesteps: torch.Tensor,
    cfg_scale: float,
    img_cfg_scale: float,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
    positive_cache: Cache,
    positive_indexes: torch.Tensor,
    image_cache: Cache | None = None,
    image_indexes: torch.Tensor | None = None,
    unconditional_cache: Cache | None = None,
    unconditional_indexes: torch.Tensor | None = None,
    step_callback: Callable[[int, torch.Tensor], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Sample one image using caller-owned, prepared denoising caches.

    The caller owns cache preparation and cleanup. The supplied generator
    is advanced without reseeding so interleaved inference can reuse it.
    """
    merge_size = int(1 / model.downsample_ratio)
    patch_size = model.patch_size
    image_patch_size = patch_size * merge_size
    image_tokens = (height // image_patch_size) * (width // image_patch_size)

    grid_h = height // patch_size
    grid_w = width // patch_size
    grid_hw = torch.tensor([[grid_h, grid_w]], device=device)

    image_size = (width, height)
    t_eps = 0.02

    noise_scale = model.noise_scale

    if model.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
        base = float(model.noise_scale_base_image_seq_len)
        scale = math.sqrt((grid_h * grid_w) / (merge_size**2) / base)
        noise_scale = scale * float(model.noise_scale)

        if model.noise_scale_mode == "dynamic_sqrt":
            noise_scale = math.sqrt(noise_scale)

    noise_scale = min(noise_scale, model.noise_scale_max_value)

    image = noise_scale * torch.randn(
        (1, 3, height, width),
        device=device,
        dtype=dtype,
        generator=generator,
    )

    attention_mask = {"full_attention": None}

    for step in range(timesteps.numel() - 1):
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
            noise_embeddings = model.fm_modules["noise_scale_embedder"](noise_scale_tensor).view(1, image_tokens, -1)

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

        if image_cache is not None:
            image_conditioned = model._t2i_predict_v(
                image_embeds,
                image_indexes,
                attention_mask,
                image_cache,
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

            if image_cache is not None:
                velocity = (
                    unconditional
                    + cfg_scale * (positive - image_conditioned)
                    + img_cfg_scale * (image_conditioned - unconditional)
                )
            else:
                velocity = unconditional + cfg_scale * (positive - unconditional)
        elif image_cache is not None:
            velocity = image_conditioned + cfg_scale * (positive - image_conditioned)
        else:
            velocity = positive

        if image_cache is not None:
            del image_conditioned

        z = z + (t_next - t) * velocity

        image = model.unpatchify(z, image_patch_size, height, width)

        if step_callback is not None:
            step_callback(step + 1, image)

        if check_cancel is not None:
            check_cancel()

    return image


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
    img_cfg_scale: float = 1.0,
    step_callback: Callable[[int, torch.Tensor], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Generate a single normalized RGB image with a cache-locked model and optional references."""
    if not math.isfinite(cfg_scale) or cfg_scale < 1:
        raise ValueError("SenseNova CFG scale must be finite and at least 1.")

    if not math.isfinite(img_cfg_scale) or img_cfg_scale < 1:
        raise ValueError("SenseNova image CFG scale must be finite and at least 1.")

    image_input_ids = conditioning.image_input_ids
    editing = image_input_ids is not None
    needs_image, needs_unconditional = guidance_branches(conditioning, cfg_scale, img_cfg_scale)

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
    image_cache = None
    unconditional_cache = None

    try:
        if check_cancel is not None:
            check_cancel()

        if editing:
            positive_cache, dtype, next_position = prepare_edit_prefix(
                model, conditioning, conditioning.positive_input_ids, device=device
            )
        else:
            positive_cache, hidden = prepare_prefix(conditioning.positive_input_ids)
            dtype = hidden.dtype
            del hidden
            next_position = conditioning.positive_input_ids.shape[1]

        positive_indexes = model._build_t2i_image_indexes(token_h, token_w, next_position, device=device)

        image_indexes = None
        if needs_image and image_input_ids is not None:
            if check_cancel is not None:
                check_cancel()
            image_cache, _, next_position = prepare_edit_prefix(model, conditioning, image_input_ids, device=device)
            image_indexes = model._build_t2i_image_indexes(token_h, token_w, next_position, device=device)

        unconditional_indexes = None

        if needs_unconditional:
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

        _prepare_denoise_cache(positive_cache, image_tokens, check_cancel)

        if image_cache is not None:
            _prepare_denoise_cache(image_cache, image_tokens, check_cancel)

        if unconditional_cache is not None:
            _prepare_denoise_cache(unconditional_cache, image_tokens, check_cancel)

        return sample_image_from_prefixes(
            model,
            width=width,
            height=height,
            timesteps=timesteps,
            cfg_scale=cfg_scale,
            img_cfg_scale=img_cfg_scale,
            device=device,
            dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(seed),
            positive_cache=positive_cache,
            positive_indexes=positive_indexes,
            image_cache=image_cache,
            image_indexes=image_indexes,
            unconditional_cache=unconditional_cache,
            unconditional_indexes=unconditional_indexes,
            step_callback=step_callback,
            check_cancel=check_cancel,
        )

    finally:
        _release_denoise_cache(positive_cache)
        _release_denoise_cache(image_cache)
        _release_denoise_cache(unconditional_cache)
