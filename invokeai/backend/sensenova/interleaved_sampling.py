"""Native SenseNova interleaved text and image generation."""

# Adapted from NEOChatModel.interleave_gen in OpenSenseNova/SenseNova-U1,
# commit 79389c582e6afa887207f0a377762b31c305c5de (Apache-2.0).
# See NOTICE.md and LICENSE.txt.

import math
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Literal

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import Cache

from invokeai.backend.sensenova._vendor.conversation import get_conv_template
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
from invokeai.backend.sensenova._vendor.utils import SYSTEM_MESSAGE_FOR_GEN
from invokeai.backend.sensenova.editing_conditioning import encode_generated_image
from invokeai.backend.sensenova.sampling import (
    _prepare_denoise_cache,
    _release_denoise_cache,
    compact_denoise_prefix,
    sample_image_from_prefixes,
    shifted_timesteps,
    validate_image_size,
    validate_vision_image_size,
)
from invokeai.backend.sensenova.text_generation import (
    append_image_feedback,
    forward_text_tokens,
    generate_text_until,
)
from invokeai.backend.util.logging import InvokeAILogger


def _retained_cache_bytes(*caches: Cache | None) -> int:
    """Count retained KV tensor bytes before acquiring another model."""
    return sum(
        tensor.numel() * tensor.element_size()
        for cache in caches
        if cache is not None
        for layer in cache.layers
        for tensor in (layer.keys, layer.values)
        if tensor is not None
    )


def tokenize_interleaved_prefixes(
    model: NEOChatModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    *,
    cfg_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Prepare native interleaved prefixes on CPU for memory planning."""
    if not math.isfinite(cfg_scale) or cfg_scale < 1:
        raise ValueError("SenseNova CFG scale must be finite and at least 1.")

    if any(marker in prompt for marker in ("<image>", "<img>", "</img>", "<IMG_CONTEXT>")):
        raise ValueError("SenseNova self-correction currently requires a text-only prompt.")

    positive_query = model._build_t2i_query(
        prompt,
        system_message=SYSTEM_MESSAGE_FOR_GEN,
        append_text="<think>\n\n</think>\n\n",
    )

    positive_ids = tokenizer(positive_query, return_tensors="pt")["input_ids"].cpu()

    image_ids = None

    if cfg_scale > 1:
        image_ids = tokenizer(
            model._build_t2i_query(""),
            return_tensors="pt",
        )["input_ids"].cpu()

    return positive_ids, image_ids


InterleavedPhase = Literal["prefill", "decode", "denoise", "feedback"]


@torch.no_grad()
def generate_self_corrected_image(
    model: NEOChatModel | None,
    language_head_context: Callable[[int], AbstractContextManager[nn.Module]],
    vision_tower_context: Callable[[int, int, int], AbstractContextManager[tuple[NEOVisionModel, torch.device]]],
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    *,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    device: torch.device,
    timestep_shift: float = 3.0,
    max_images: int = 2,
    max_new_tokens: int = 2048,
    step_callback: Callable[[int, int, torch.Tensor], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
    expert_context: Callable[[InterleavedPhase, int, int, int, int], AbstractContextManager[NEOChatModel]]
    | None = None,
) -> torch.Tensor:
    """Generate and optionally revise an image using phase-scoped components.

    This initial implementation supports text-only prompts and native
    text CFG. Explicit thinking and input references are not enabled.
    Pass either a locked unified model or phase-scoped expert contexts.
    Context requests include retained KV bytes, physical prefix lengths,
    and the remaining text budget for decoding (zero for other phases).
    """
    if max_images < 1 or max_new_tokens < 1:
        raise ValueError("SenseNova interleaved generation requires positive limits.")

    if (model is None) == (expert_context is None):
        raise ValueError("Pass either a unified SenseNova model or expert contexts.")

    @contextmanager
    def phase_scope(phase: InterleavedPhase, live_bytes: int) -> Iterator[NEOChatModel]:
        scope = (
            nullcontext(model)
            if expert_context is None
            else expert_context(
                phase,
                live_bytes,
                positive_cache.get_seq_length() if positive_cache is not None else 0,
                image_cache.get_seq_length() if image_cache is not None else 0,
                max_new_tokens - generated_tokens if phase == "decode" else 0,
            )
        )
        with scope as active_model:
            assert active_model is not None
            backbone = active_model.language_model.model
            previous_index = backbone.current_index
            try:
                yield active_model
            finally:
                backbone.current_index = previous_index

    timesteps = shifted_timesteps(steps, timestep_shift, device)

    def cancel():
        if check_cancel is not None:
            check_cancel()

    positive_cache = None
    image_cache = None
    last_image = None

    generator = torch.Generator(device=device).manual_seed(seed)

    logger = InvokeAILogger.get_logger()
    started = time.perf_counter()
    generated_tokens = 0
    initial_text_tokens = 0
    critique_tokens = 0
    critique_seconds = 0.0
    image_count = 0
    stop_reason = "image_limit"

    try:
        cancel()

        with phase_scope("prefill", 0) as active_model:
            merge_size = int(1 / active_model.downsample_ratio)
            image_patch_size = active_model.patch_size * merge_size

            validate_image_size(width, height, image_patch_size)
            validate_vision_image_size(active_model, width, height)

            if active_model.concat_time_token_num != 0:
                raise ValueError("Unsupported SenseNova time-token configuration.")

            token_h = height // image_patch_size
            token_w = width // image_patch_size
            image_tokens = token_h * token_w

            backbone = active_model.language_model.model

            template = get_conv_template(active_model.template)
            eos_id, start_id, end_id = tokenizer.convert_tokens_to_ids([template.sep.strip(), "<img>", "</img>"])

            special_ids = (eos_id, start_id, end_id)

            if len(set(special_ids)) != 3 or any(
                token is None or token == tokenizer.unk_token_id or not 0 <= token < backbone.vocab_size
                for token in special_ids
            ):
                raise ValueError("SenseNova tokenizer is missing distinct interleaved tokens.")

            positive_ids, image_ids = tokenize_interleaved_prefixes(
                active_model,
                tokenizer,
                prompt,
                cfg_scale=cfg_scale,
            )

            positive_ids = positive_ids.to(device=device)

            with language_head_context(_retained_cache_bytes(positive_cache, image_cache)) as language_head:
                logits, positive_cache = forward_text_tokens(
                    backbone,
                    language_head,
                    positive_ids,
                    next_position=0,
                )
            del language_head

            assert logits is not None

            positive_position = positive_ids.shape[1]
            image_position = 0

            if image_ids is not None:
                cancel()

                image_ids = image_ids.to(device=device)

                _, image_cache = forward_text_tokens(
                    backbone,
                    None,
                    image_ids,
                    next_position=0,
                )

                image_position = image_ids.shape[1]

            del positive_ids, image_ids
        del active_model, backbone

        while image_count < max_images:
            cancel()

            phase_name = "initial" if image_count == 0 else "critique"
            logger.debug(
                "SenseNova self-correction: %s text decoding started (images=%d, remaining_tokens=%d)",
                phase_name,
                image_count,
                max_new_tokens - generated_tokens,
            )
            decode_started = time.perf_counter()

            with phase_scope("decode", _retained_cache_bytes(positive_cache, image_cache)) as active_model:
                backbone = active_model.language_model.model
                with language_head_context(_retained_cache_bytes(positive_cache, image_cache)) as language_head:
                    segment = generate_text_until(
                        backbone,
                        language_head,
                        logits,
                        cache=positive_cache,
                        next_position=positive_position,
                        eos_token_id=eos_id,
                        image_start_token_id=start_id,
                        max_new_tokens=max_new_tokens - generated_tokens,
                        cancel_callback=check_cancel,
                    )
                del language_head

                generated_tokens += len(segment.token_ids)
                positive_cache = segment.cache
                positive_position = segment.next_position

                if segment.stop_reason == "image_start":
                    cancel()

                    start = torch.tensor([[start_id]], dtype=torch.long, device=device)

                    _, positive_cache = forward_text_tokens(
                        backbone,
                        None,
                        start,
                        next_position=positive_position,
                        cache=positive_cache,
                    )

                    positive_position += 1

                    if image_cache is not None:
                        cancel()

                        _, image_cache = forward_text_tokens(
                            backbone,
                            None,
                            start,
                            next_position=image_position,
                            cache=image_cache,
                        )

                        image_position += 1

            del active_model, backbone

            decode_seconds = time.perf_counter() - decode_started
            segment_tokens = len(segment.token_ids)
            if image_count == 0:
                initial_text_tokens += segment_tokens
            else:
                critique_tokens += segment_tokens
                critique_seconds += decode_seconds

            logger.debug(
                "SenseNova self-correction: %s text decoding completed (tokens=%d, stop_reason=%s, seconds=%.2f)",
                phase_name,
                segment_tokens,
                segment.stop_reason,
                decode_seconds,
            )

            if segment.stop_reason != "image_start":
                stop_reason = segment.stop_reason
                break

            logger.debug("SenseNova self-correction: generating image %d/%d", image_count + 1, max_images)

            # Do not retain an earlier full-resolution image while
            # producing its replacement.
            last_image = None

            with phase_scope("denoise", _retained_cache_bytes(positive_cache, image_cache)) as active_model:
                positive_indexes = active_model._build_t2i_image_indexes(
                    token_h, token_w, positive_position, device=device
                )
                image_indexes = (
                    active_model._build_t2i_image_indexes(token_h, token_w, image_position, device=device)
                    if image_cache is not None
                    else None
                )

                _prepare_denoise_cache(positive_cache, image_tokens, check_cancel)

                if image_cache is not None:
                    _prepare_denoise_cache(image_cache, image_tokens, check_cancel)

                def on_step(step, pixels, image_number=image_count + 1):
                    if step_callback is not None:
                        step_callback(image_number, step, pixels)

                last_image = sample_image_from_prefixes(
                    active_model,
                    width=width,
                    height=height,
                    timesteps=timesteps,
                    cfg_scale=cfg_scale,
                    img_cfg_scale=1.0,
                    device=device,
                    dtype=logits.dtype,
                    generator=generator,
                    positive_cache=positive_cache,
                    positive_indexes=positive_indexes,
                    image_cache=image_cache,
                    image_indexes=image_indexes,
                    step_callback=on_step,
                    check_cancel=check_cancel,
                )

                image_count += 1
                cancel()

                # The final permitted image needs no further feedback pass.
                if image_count < max_images:
                    compact_denoise_prefix(positive_cache, check_cancel)

                    if image_cache is not None:
                        compact_denoise_prefix(image_cache, check_cancel)
            del active_model, positive_indexes, image_indexes

            logger.debug("SenseNova self-correction: image %d/%d completed", image_count, max_images)

            if image_count >= max_images:
                break

            cancel()

            with vision_tower_context(
                _retained_cache_bytes(positive_cache, image_cache),
                positive_cache.get_seq_length(),
                image_cache.get_seq_length() if image_cache is not None else 0,
            ) as (
                vision_tower,
                vision_device,
            ):
                features, grid_hw = encode_generated_image(
                    vision_tower,
                    last_image,
                    device=vision_device,
                )
            del vision_tower

            cancel()

            with phase_scope("feedback", _retained_cache_bytes(positive_cache, image_cache)) as active_model:
                backbone = active_model.language_model.model
                with language_head_context(_retained_cache_bytes(positive_cache, image_cache)) as language_head:
                    logits, positive_cache, positive_position = append_image_feedback(
                        backbone,
                        language_head,
                        features,
                        grid_hw,
                        merge_size=merge_size,
                        image_end_token_id=end_id,
                        next_position=positive_position,
                        cache=positive_cache,
                        device=device,
                        check_cancel=cancel,
                    )
                del language_head

                assert logits is not None

                if image_cache is not None:
                    cancel()

                    _, image_cache, image_position = append_image_feedback(
                        backbone,
                        None,
                        features,
                        grid_hw,
                        merge_size=merge_size,
                        image_end_token_id=end_id,
                        next_position=image_position,
                        cache=image_cache,
                        device=device,
                        check_cancel=cancel,
                    )
            del active_model, backbone

            del features, grid_hw

        cancel()

        if last_image is None:
            if stop_reason == "token_limit":
                raise RuntimeError(
                    "SenseNova exhausted the Critique Token Limit before generating the first image. "
                    "Increase the limit, simplify the prompt, or disable Self-Correction."
                )
            if stop_reason == "eos":
                raise RuntimeError(
                    "SenseNova ended text generation before generating the first image. "
                    "Try rephrasing the prompt or disable Self-Correction."
                )
            raise RuntimeError("SenseNova interleaved generation produced no image.")

        logger.info(
            "SenseNova self-correction: images=%d/%d, initial_text_tokens=%d, critique_tokens=%d, "
            "stop_reason=%s, critique_decode_seconds=%.2f, total_seconds=%.2f",
            image_count,
            max_images,
            initial_text_tokens,
            critique_tokens,
            stop_reason,
            critique_seconds,
            time.perf_counter() - started,
        )

        return last_image

    finally:
        _release_denoise_cache(positive_cache)
        _release_denoise_cache(image_cache)
