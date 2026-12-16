"""Native language inference for SenseNova."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from transformers.cache_utils import Cache

from invokeai.backend.sensenova._vendor.modeling_qwen3 import (
    Qwen3Model,
    create_block_causal_mask,
)
from invokeai.backend.util.devices import TorchDevice, _host_memory_available, device_has_dedicated_vram


def _attention_allocation_headroom(device: torch.device) -> int:
    """Best-effort room for an individual allocation, not a residency budget.

    Credit idle allocator storage optimistically here: unlike a cache residency
    estimate, this guard only rejects allocations that exceed even that room.
    Fragmentation, other work and streaming can still cause a later OOM.
    """
    if device.type == "cpu":
        return _host_memory_available()
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device)
        idle = max(0, torch.cuda.memory_reserved(device) - allocated)
        return max(0, TorchDevice.memory_available_to_process(device) - allocated + idle)
    if device.type == "xpu":
        allocated = torch.xpu.memory_allocated(device)
        idle = max(0, torch.xpu.memory_reserved(device) - allocated)
        if device_has_dedicated_vram(device):
            return max(0, TorchDevice.memory_available_to_process(device) - allocated + idle)
        return _host_memory_available() + idle
    if device.type == "mps":
        idle = max(0, torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory())
        return _host_memory_available() + idle
    raise ValueError(f"Unsupported SenseNova attention device: {device.type}")


def _require_attention_headroom(
    backbone: Qwen3Model,
    device: torch.device,
    *,
    query_tokens: int,
    key_tokens: int,
    active_queries: int,
    phase: str,
) -> None:
    """Reject an oversized dense mask or eager FP32 softmax tensor before allocation.

    These are individual tensor sizes, not estimates of the full forward peak.
    Existing model locks have already made room for the phase's workspace.
    """
    mask_bytes = 4 * query_tokens * key_tokens
    score_bytes = 4 * backbone.config.num_attention_heads * active_queries * key_tokens
    required = max(mask_bytes, score_bytes)
    available = _attention_allocation_headroom(device)
    if required > available:
        raise torch.OutOfMemoryError(
            f"SenseNova self-correction {phase} needs an attention allocation of at least "
            f"{required / 2**20:.2f} MiB, but only {available / 2**20:.2f} MiB is available on {device}. "
            "Use a shorter prompt, lower image resolution or fewer revisions, or free up memory."
        )


@torch.no_grad()
def forward_text_tokens(
    backbone: Qwen3Model,
    language_head: nn.Module | None,
    input_ids: torch.Tensor,
    *,
    next_position: int,
    cache: Cache | None = None,
) -> tuple[torch.Tensor | None, Cache]:
    """Append text tokens to a language cache and project the final hidden state."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("SenseNova requires a nonempty single sequence of text tokens.")

    length = input_ids.shape[1]
    device = input_ids.device

    if cache is None:
        _require_attention_headroom(
            backbone,
            device,
            query_tokens=length,
            key_tokens=length,
            active_queries=length,
            phase="prompt prefill",
        )

    temporal = torch.arange(
        next_position,
        next_position + length,
        dtype=torch.long,
        device=device,
    )
    zeros = torch.zeros_like(temporal)
    indexes = torch.stack((temporal, zeros, zeros))

    mask = create_block_causal_mask(temporal)
    past_length = cache.get_seq_length() if cache is not None else 0

    if past_length:
        prefix_mask = mask.new_zeros((1, 1, length, past_length))
        mask = torch.cat((prefix_mask, mask), dim=-1)

    # The vendored backbone updates this attribute even when positions
    # are supplied explicitly. Preserve the cached model's original state.
    previous_index = backbone.current_index
    try:
        outputs = backbone(
            input_ids=input_ids,
            indexes=indexes,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
        )
    finally:
        backbone.current_index = previous_index

    logits = None

    if language_head is not None:
        logits = language_head(outputs.last_hidden_state[:, -1:, :])

    return logits, outputs.past_key_values


@dataclass
class TextGenerationResult:
    """A text segment and the state required to continue interleaved inference."""

    token_ids: list[int]
    cache: Cache
    next_position: int
    stop_reason: Literal["eos", "image_start", "token_limit"]


@torch.no_grad()
def generate_text_until(
    backbone: Qwen3Model,
    language_head: nn.Module,
    logits: torch.Tensor,
    *,
    cache: Cache,
    next_position: int,
    eos_token_id: int,
    image_start_token_id: int,
    max_new_tokens: int,
    cancel_callback: Callable[[], None] | None = None,
) -> TextGenerationResult:
    """Generate a bounded text segment using native greedy token selection.

    Stop tokens remain unconsumed so the caller can handle the transition
    to image generation. The caller owns the request-local KV cache.
    """
    if max_new_tokens < 0:
        raise ValueError("SenseNova text-token budget must be nonnegative.")

    token_ids: list[int] = []

    while len(token_ids) < max_new_tokens:
        if cancel_callback is not None:
            cancel_callback()

        token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        token_id = int(token.item())

        if token_id == eos_token_id:
            return TextGenerationResult(token_ids, cache, next_position, "eos")

        if token_id == image_start_token_id:
            return TextGenerationResult(token_ids, cache, next_position, "image_start")

        token_ids.append(token_id)

        logits, cache = forward_text_tokens(
            backbone,
            language_head,
            token,
            next_position=next_position,
            cache=cache,
        )

        next_position += 1

    return TextGenerationResult(token_ids, cache, next_position, "token_limit")


IMAGE_FEEDBACK_QUERY_CHUNK_SIZE = 512


@torch.no_grad()
def append_image_feedback(
    backbone: Qwen3Model,
    language_head: nn.Module | None,
    features: torch.Tensor,
    grid_hw: torch.Tensor,
    *,
    merge_size: int,
    image_end_token_id: int,
    next_position: int,
    cache: Cache,
    device: torch.device,
    query_chunk_size: int = IMAGE_FEEDBACK_QUERY_CHUNK_SIZE,
    check_cancel: Callable[[], None] | None = None,
) -> tuple[torch.Tensor | None, Cache, int]:
    """Append understanding features and the native image-end token.

    Adapted from NEOChatModel.interleave_gen at the pinned upstream
    revision documented in NOTICE.md. The image-start token must
    already be present in the caller-owned conversation cache.
    """
    from invokeai.backend.sensenova._vendor.modeling_neo_chat import (
        build_abs_positions_from_grid_hw,
    )

    if grid_hw.shape != (1, 2) or grid_hw.dtype != torch.long:
        raise ValueError("SenseNova feedback requires a single integer image grid.")

    if merge_size < 1 or (grid_hw <= 0).any() or (grid_hw % merge_size != 0).any():
        raise ValueError("SenseNova feedback requires a valid merged image grid.")

    grid = grid_hw.to(device=device) // merge_size

    abs_w, abs_h = build_abs_positions_from_grid_hw(grid, device=device)
    image_tokens = abs_w.numel()

    if features.ndim != 2 or features.shape[0] != image_tokens:
        raise ValueError("SenseNova feedback features do not match the image grid.")

    end_ids = torch.tensor([[image_end_token_id]], dtype=torch.long, device=device)
    end_embed = backbone.embed_tokens(end_ids)

    if features.shape[1] != end_embed.shape[-1]:
        raise ValueError("SenseNova feedback feature width does not match the language model.")

    embeds = torch.cat(
        (
            features.to(device=device, dtype=end_embed.dtype).unsqueeze(0),
            end_embed,
        ),
        dim=1,
    )

    length = image_tokens + 1

    temporal = torch.full((length,), next_position, dtype=torch.long, device=device)
    temporal[-1] = next_position + 1

    height = torch.zeros_like(temporal)
    width = torch.zeros_like(temporal)
    height[:-1] = abs_h
    width[:-1] = abs_w

    indexes = torch.stack((temporal, height, width))

    past_length = cache.get_seq_length()

    _require_attention_headroom(
        backbone,
        device,
        query_tokens=length,
        key_tokens=past_length + length,
        active_queries=min(length, query_chunk_size),
        phase="image feedback",
    )

    mask = torch.zeros(
        (1, 1, length, past_length + length),
        dtype=torch.float32,
        device=device,
    )

    # The image patches are bidirectional within their own block,
    # but cannot attend to the following image-end token.
    mask[:, :, :-1, -1] = float("-inf")

    previous_index = backbone.current_index

    try:
        outputs = backbone(
            inputs_embeds=embeds,
            indexes=indexes,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
            sensenova_feedback_query_chunk_size=query_chunk_size,
            sensenova_feedback_check_cancel=check_cancel,
        )
    finally:
        backbone.current_index = previous_index

    logits = None

    if language_head is not None:
        logits = language_head(outputs.last_hidden_state[:, -1:, :])

    return logits, outputs.past_key_values, next_position + 2
