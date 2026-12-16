"""Working-memory reservations for native SenseNova inference."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from invokeai.backend.util.attention import (
    SDPA_MATH_BYTES_PER_SCORE_ELEMENT,
    sdpa_score_matrix_bytes,
)
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line
from invokeai.backend.working_memory.platform import platform_for
from invokeai.backend.working_memory.spec import EstimatorSpec, register

if TYPE_CHECKING:
    from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel


def _attention_score_bytes(
    model: "NEOChatModel",
    *,
    image_tokens: int,
    prefix_tokens: int,
    device: torch.device,
) -> int:
    config = model.config.llm_config

    def score_bytes(tokens: int, masked: bool) -> int:
        return sdpa_score_matrix_bytes(
            device=device,
            dtype=torch.bfloat16,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            seq_len=tokens,
            has_attn_mask=masked,
        )

    # Prefix and image attention execute in separate phases.
    return max(
        score_bytes(prefix_tokens, True),
        score_bytes(image_tokens + prefix_tokens, False),
    )


def estimate_working_memory_bytes(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    unconditional_tokens: int,
    device: torch.device,
    image_conditioned_tokens: int = 0,
    reference_tokens: int = 0,
) -> int:
    """Reserve KV caches and conservative inference activation headroom.

    Used for configurations outside the measured inference regime.
    Model weight residency is managed separately by InvokeAI's model cache.
    Pass only the prefix lengths of active guidance branches, including the
    image-only prefix for editing. Reference features are encoded separately.
    """
    patch = model.patch_size * int(1 / model.downsample_ratio)
    image_tokens = (width // patch) * (height // patch)

    config = model.config.llm_config
    branches = 1 + int(unconditional_tokens > 0) + int(image_conditioned_tokens > 0)
    prefix_tokens = positive_tokens + unconditional_tokens + image_conditioned_tokens

    # K and V, across all layers, stored in BF16.
    bytes_per_cached_token = 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * 2

    # Prefix views share storage with the preallocated denoising buffers.
    kv_bytes = bytes_per_cached_token * (prefix_tokens + branches * image_tokens)

    longest_prefix = max(positive_tokens, unconditional_tokens, image_conditioned_tokens)

    # Cache preparation replaces one K or V tensor at a time.
    migration_bytes = longest_prefix * config.num_key_value_heads * config.head_dim * 2

    attended_tokens = image_tokens + longest_prefix

    # Conservative allowance for per-forward activations.
    activation_bytes = attended_tokens * 512 * 1024

    # Reference embeddings are staged on the device during multimodal prefix preparation.
    reference_bytes = reference_tokens * config.hidden_size * 2

    # Prefix attention is eager and always materializes its scores.
    prefix_attention_bytes = config.num_attention_heads * longest_prefix**2 * SDPA_MATH_BYTES_PER_SCORE_ELEMENT

    generation_attention_bytes = sdpa_score_matrix_bytes(
        device=device,
        dtype=torch.bfloat16,
        num_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        seq_len=attended_tokens,
        has_attn_mask=False,
    )

    # The two phases execute separately, so reserve their peak.
    attention_bytes = max(prefix_attention_bytes, generation_attention_bytes)

    return max(
        4 * 2**30,
        2**30 + kv_bytes + migration_bytes + activation_bytes + attention_bytes + reference_bytes,
    )


def interleaved_prefix_limits(
    *,
    positive_tokens: int,
    image_conditioned_tokens: int,
    image_tokens: int,
    max_images: int,
    max_new_tokens: int,
) -> tuple[int, int]:
    """Bound retained prefixes before the final permitted image pass.

    Each image adds a start token. Every completed feedback pass
    additionally adds its image features and an image-end token.
    Generated text is retained only in the positive branch.
    """
    if positive_tokens < 1 or image_conditioned_tokens < 0 or image_tokens < 1 or max_images < 1 or max_new_tokens < 0:
        raise ValueError("Invalid SenseNova interleaved context lengths.")

    feedback_tokens = (max_images - 1) * (image_tokens + 1)
    shared_tokens = max_images + feedback_tokens

    positive = positive_tokens + max_new_tokens + shared_tokens

    image_conditioned = image_conditioned_tokens + shared_tokens if image_conditioned_tokens else 0

    return positive, image_conditioned


@dataclass(frozen=True)
class InterleavedMemoryPlan:
    """Inclusive, uncalibrated workspace budgets in bytes, excluding model weights."""

    combined_bytes: int
    prefill_bytes: int
    denoise_bytes: int
    feedback_bytes: int | None
    decode_bytes: int
    denoise_bytes_for_prefixes: Callable[[int, int], int]
    feedback_bytes_for_prefixes: Callable[[int, int], int]
    decode_bytes_for_prefixes: Callable[[int, int, int], int]


def estimate_interleaved_memory_plan(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    image_conditioned_tokens: int,
    max_images: int,
    max_new_tokens: int,
    device: torch.device,
) -> InterleavedMemoryPlan:
    """Plan uncalibrated BF16 workspace for each interleaved phase.

    Each estimate includes retained conversation tensors, not model weights.
    Callers acquiring residency must account for already-live allocations
    separately. The combined estimate preserves the existing reservation.
    """
    merge_size = int(1 / model.downsample_ratio)
    patch_size = model.patch_size
    patch = patch_size * merge_size

    if min(width, height) <= 0 or width % patch or height % patch:
        raise ValueError("Invalid SenseNova interleaved image dimensions.")

    image_tokens = (width // patch) * (height // patch)

    positive_limit, image_limit = interleaved_prefix_limits(
        positive_tokens=positive_tokens,
        image_conditioned_tokens=image_conditioned_tokens,
        image_tokens=image_tokens,
        max_images=max_images,
        max_new_tokens=max_new_tokens,
    )

    config = model.config.llm_config
    branches = 1 + int(image_conditioned_tokens > 0)
    longest_prefix = max(positive_limit, image_limit)
    attended_tokens = longest_prefix + image_tokens

    # Conservatively bound the physical context as well as the
    # temporal positions used by the multimodal backbone.
    if attended_tokens > config.max_position_embeddings:
        raise ValueError("SenseNova interleaved context exceeds the model limit.")

    # BF16 K and V across all language layers.
    bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * 2

    kv_bytes = bytes_per_token * (positive_limit + image_limit + branches * image_tokens)

    # Allow one layer's additional K/V storage during cache growth,
    # preparation or compaction.
    migration_bytes = 2 * longest_prefix * config.num_key_value_heads * config.head_dim * 2

    # Reuse the existing uncalibrated SenseNova activation allowance.
    activation_bytes = attended_tokens * 512 * 1024

    from invokeai.backend.sensenova.text_generation import (
        IMAGE_FEEDBACK_QUERY_CHUNK_SIZE,
    )

    initial_prefix = max(positive_tokens, image_conditioned_tokens)

    def eager_attention_bytes(
        query_tokens: int,
        key_tokens: int,
        chunk_size: int | None = None,
    ) -> int:
        # Only the generated-image feedback path chunks its queries.
        active_queries = min(query_tokens, chunk_size) if chunk_size is not None else query_tokens

        score_bytes = config.num_attention_heads * SDPA_MATH_BYTES_PER_SCORE_ELEMENT * active_queries * key_tokens

        # Retain the full explicit mask and construction allowance.
        mask_bytes = 8 * query_tokens * key_tokens

        # Eager grouped-query attention expands both K and V
        # to the full number of attention heads.
        expanded_kv_bytes = 2 * config.num_attention_heads * key_tokens * config.head_dim * 2

        # BF16 attention output and temporary contiguous storage.
        # Chunking still requires the complete output buffer.
        output_bytes = 2 * query_tokens * config.num_attention_heads * config.head_dim * 2

        return score_bytes + mask_bytes + expanded_kv_bytes + output_bytes

    # Initial prompt processing and autoregressive decoding remain
    # unchunked. Generated-image feedback uses bounded query chunks.
    prefill_attention_bytes = eager_attention_bytes(initial_prefix, initial_prefix)
    decode_attention_bytes = eager_attention_bytes(1, longest_prefix)
    feedback_attention_bytes = (
        eager_attention_bytes(image_tokens + 1, longest_prefix, IMAGE_FEEDBACK_QUERY_CHUNK_SIZE)
        if max_images > 1
        else 0
    )
    language_attention_bytes = max(prefill_attention_bytes, decode_attention_bytes, feedback_attention_bytes)

    # Native image denoising takes the Flash/SDPA path when no
    # explicit attention mask is supplied. The language backbone's
    # eager attention setting does not select this backend.
    generation_attention_bytes = sdpa_score_matrix_bytes(
        device=device,
        dtype=torch.bfloat16,
        num_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        seq_len=attended_tokens,
        has_attn_mask=False,
    )

    # Language and image attention execute in separate phases.
    attention_bytes = max(
        language_attention_bytes,
        generation_attention_bytes,
    )

    feedback_bytes = 0

    if max_images > 1:
        vision = model.config.vision_config
        vision_patches = (width // patch_size) * (height // patch_size)

        rgb_bytes = 3 * width * height * 2

        feedback_bytes = (
            4 * rgb_bytes + 2 * vision_patches * vision.hidden_size * 2 + 2 * image_tokens * config.hidden_size * 2
        )

    combined_bytes = max(
        4 * 2**30,
        2**30 + kv_bytes + migration_bytes + activation_bytes + attention_bytes + feedback_bytes,
    )

    # These are inclusive workspace estimates, not additional allocation
    # requests. Keep the existing floor and per-query activation allowance.
    # Single-token decoding expands historical K/V for eager attention, but
    # does not run the MLP or other tokenwise operations over that history.
    def phase_bytes(
        *,
        cache_tokens: int,
        query_tokens: int,
        attention_workspace_bytes: int,
        migration_tokens: int = longest_prefix,
        extra_bytes: int = 0,
    ) -> int:
        migration = 2 * migration_tokens * config.num_key_value_heads * config.head_dim * 2
        return max(
            4 * 2**30,
            2**30
            + bytes_per_token * cache_tokens
            + migration
            + query_tokens * 512 * 1024
            + attention_workspace_bytes
            + extra_bytes,
        )

    def denoise_workspace(positive_length: int, image_length: int, attention_bytes: int | None = None) -> int:
        # These lengths already include the current image-start token.
        # Reserve for this image, not for text or feedback from future passes.
        if (
            not 0 < positive_length <= positive_limit
            or not 0 <= image_length <= image_limit
            or bool(image_length) != bool(image_conditioned_tokens)
        ):
            raise ValueError("SenseNova denoising prefixes exceed the planned context.")

        longest = max(positive_length, image_length)
        attended = longest + image_tokens
        if attention_bytes is None:
            attention_bytes = sdpa_score_matrix_bytes(
                device=device,
                dtype=torch.bfloat16,
                num_heads=config.num_attention_heads,
                head_dim=config.head_dim,
                seq_len=attended,
                has_attn_mask=False,
            )

        return phase_bytes(
            cache_tokens=positive_length + image_length + branches * image_tokens,
            query_tokens=attended,
            migration_tokens=longest,
            attention_workspace_bytes=attention_bytes,
            extra_bytes=feedback_bytes,
        )

    def feedback_workspace(positive_length: int, image_length: int) -> int:
        # The start token is already present; append image features and the end token
        # to each active branch. Reserve the peak after both branches have grown.
        if max_images <= 1:
            raise ValueError("SenseNova feedback is not enabled for this request.")
        query = image_tokens + 1
        if (
            not 0 < positive_length <= positive_limit - query
            or not 0 <= image_length <= image_limit
            or bool(image_length) != bool(image_conditioned_tokens)
            or (image_length and image_length + query > image_limit)
        ):
            raise ValueError("SenseNova feedback prefixes exceed the planned context.")
        longest = max(positive_length, image_length) + query
        return phase_bytes(
            cache_tokens=positive_length + image_length + branches * query,
            query_tokens=query,
            migration_tokens=longest,
            attention_workspace_bytes=eager_attention_bytes(query, longest, IMAGE_FEEDBACK_QUERY_CHUNK_SIZE),
            extra_bytes=feedback_bytes,
        )

    def decode_workspace(positive_length: int, image_length: int, remaining_text_tokens: int) -> int:
        # A decode scope can consume the entire remaining text budget and
        # append one image-start token to each active branch. It cannot append
        # image feedback until the next phase.
        positive_end = positive_length + remaining_text_tokens + 1
        image_end = image_length + 1 if image_length else 0
        if (
            positive_length <= 0
            or image_length < 0
            or bool(image_length) != bool(image_conditioned_tokens)
            or not 0 <= remaining_text_tokens <= max_new_tokens
            or positive_end > positive_limit
            or image_end > image_limit
        ):
            raise ValueError("SenseNova decoding prefixes exceed the planned context.")

        longest = max(positive_end, image_end)
        return phase_bytes(
            cache_tokens=positive_end + image_end,
            query_tokens=1,
            migration_tokens=longest,
            attention_workspace_bytes=eager_attention_bytes(1, longest),
            extra_bytes=feedback_bytes,
        )

    retained_tokens = positive_limit + image_limit
    return InterleavedMemoryPlan(
        combined_bytes=combined_bytes,
        prefill_bytes=phase_bytes(
            cache_tokens=positive_tokens + image_conditioned_tokens,
            query_tokens=initial_prefix,
            migration_tokens=initial_prefix,
            attention_workspace_bytes=prefill_attention_bytes,
        ),
        denoise_bytes=denoise_workspace(positive_limit, image_limit, generation_attention_bytes),
        denoise_bytes_for_prefixes=denoise_workspace,
        feedback_bytes_for_prefixes=feedback_workspace,
        decode_bytes_for_prefixes=decode_workspace,
        feedback_bytes=(
            phase_bytes(
                cache_tokens=retained_tokens,
                query_tokens=image_tokens + 1,
                attention_workspace_bytes=feedback_attention_bytes,
                extra_bytes=feedback_bytes,
            )
            if max_images > 1
            else None
        ),
        decode_bytes=phase_bytes(
            cache_tokens=retained_tokens,
            query_tokens=1,
            attention_workspace_bytes=decode_attention_bytes,
            extra_bytes=feedback_bytes,
        ),
    )


def estimate_interleaved_working_memory_bytes(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    image_conditioned_tokens: int,
    max_images: int,
    max_new_tokens: int,
    device: torch.device,
) -> int:
    """Reserve the existing conservative combined interleaved workspace."""
    return estimate_interleaved_memory_plan(
        model,
        width=width,
        height=height,
        positive_tokens=positive_tokens,
        image_conditioned_tokens=image_conditioned_tokens,
        max_images=max_images,
        max_new_tokens=max_new_tokens,
        device=device,
    ).combined_bytes


def _tokens(features: Mapping[str, FeatureValue]) -> int:
    return (
        (cast(int, features["width"]) // 32) * (cast(int, features["height"]) // 32)
        + max(261, cast(int, features["positive_tokens"]))
        + cast(int, features["unconditional_tokens"])
    )


def _suffix(features: Mapping[str, FeatureValue]) -> str:
    return "cfg" if features["unconditional_tokens"] else "single"


def _terms(
    features: Mapping[str, FeatureValue],
    values: Mapping[str, float],
) -> tuple[WorkingMemoryTerm, ...]:
    suffix = _suffix(features)

    return (
        WorkingMemoryTerm.fitted(
            "inference",
            f"k_{suffix}",
            _tokens(features),
            values,
        ),
        WorkingMemoryTerm.fitted(
            "base",
            f"b_{suffix}",
            1,
            values,
        ),
        WorkingMemoryTerm(
            "attention_scores",
            cast(int, features["score_matrix_bytes"]),
            True,
        ),
    )


def _line(features: Mapping[str, FeatureValue]) -> Line:
    suffix = _suffix(features)
    scores = cast(int, features["score_matrix_bytes"])
    label = (
        f"{suffix}-{features['width']}x{features['height']}"
        f"-pos{features['positive_tokens']}"
        f"-uncond{features['unconditional_tokens']}"
    )

    if scores:
        label += f"-scores{scores}"

    return Line(
        suffix,
        _tokens(features),
        scores == 0,
        label,
    )


SENSENOVA_DENOISE_SPEC = register(
    EstimatorSpec(
        id="denoise.sensenova",
        version=1,
        coefficients=frozenset(
            {
                "k_single",
                "b_single",
                "k_cfg",
                "b_cfg",
            }
        ),
        platform_keys=(),
        terms=_terms,
        line=_line,
    )
)


def estimate_sensenova_working_memory(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    unconditional_tokens: int,
    device: torch.device,
) -> WorkingMemoryEstimate:
    """Estimate native BF16 inference, including both retained CFG caches.

    The fitted lines include prefix preparation, KV caches, activations
    and streamed-weight transients. The score-matrix term conservatively
    prices an attention backend that materializes its scores.
    """
    scores = _attention_score_bytes(
        model,
        image_tokens=(width // 32) * (height // 32),
        prefix_tokens=max(positive_tokens, unconditional_tokens),
        device=device,
    )

    features: dict[str, FeatureValue] = {
        "width": width,
        "height": height,
        "positive_tokens": positive_tokens,
        "unconditional_tokens": unconditional_tokens,
        "score_matrix_bytes": scores,
    }

    return SENSENOVA_DENOISE_SPEC.estimate(features, device)


def supports_calibrated_working_memory(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    unconditional_tokens: int,
    device: torch.device,
    reference_tokens: int = 0,
) -> bool:
    """Whether inference falls within the measured BF16 U1.6 regime."""
    if reference_tokens:
        return False

    platform = platform_for(device)

    if platform.conv_backend != "cudnn" or platform.allocator != "native":
        return False

    config = model.config.llm_config

    if (
        model.patch_size != 16
        or model.downsample_ratio != 0.5
        or model.concat_time_token_num != 0
        or not model.use_pixel_head
        or config.hidden_size != 4096
        or config.intermediate_size != 12288
        or config.num_hidden_layers != 42
        or config.num_attention_heads != 32
        or config.num_key_value_heads != 8
        or config.head_dim != 128
    ):
        return False

    return (
        512 <= width <= 2048
        and 512 <= height <= 2048
        and width % 32 == 0
        and height % 32 == 0
        and 0 < positive_tokens <= 571
        and 0 <= unconditional_tokens <= 9
    )
