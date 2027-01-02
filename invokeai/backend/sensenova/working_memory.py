"""Working-memory reservations for native SenseNova inference."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch.nn.attention import SDPBackend

from invokeai.backend.util.attention import (
    SDPA_MATH_BYTES_PER_SCORE_ELEMENT,
    sdpa_score_matrix_bytes,
)
from invokeai.backend.util.sdpa_scope import DEFAULT_SDPA_PRIORITY, sdpa_priority_order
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

    Used when neither the text-only fit nor the measured editing estimator applies.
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

    # Unmeasured regimes retain the original conservative estimate.
    attention_bytes = max(prefix_attention_bytes, generation_attention_bytes)

    return max(
        4 * 2**30,
        2**30 + kv_bytes + migration_bytes + activation_bytes + attention_bytes + reference_bytes,
    )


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

    if not _has_measured_geometry(model):
        return False

    return (
        512 <= width <= 2048
        and 512 <= height <= 2048
        and width % 32 == 0
        and height % 32 == 0
        and 0 < positive_tokens <= 571
        and 0 <= unconditional_tokens <= 9
    )


def _has_measured_geometry(model: "NEOChatModel") -> bool:
    config = model.config.llm_config
    return (
        model.patch_size == 16
        and model.downsample_ratio == 0.5
        and model.concat_time_token_num == 0
        and model.use_pixel_head
        and config.hidden_size == 4096
        and config.intermediate_size == 12288
        and config.num_hidden_layers == 42
        and config.num_attention_heads == 32
        and config.num_key_value_heads == 8
        and config.head_dim == 128
    )


def _matches_measured_editing_runtime(device: torch.device) -> bool:
    """Require the measured allocator/backend regime, not a GPU name or library version.

    Native BF16 tensor storage and the fixed model geometry determine the retained
    buffers; the eager score allowance covers the measured allocator overhead.
    Transfer to other CUDA cards in this regime is an analytic extrapolation, not
    cross-device calibration. Keep the conservative fallback for unknown policies.
    """
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    try:
        platform = platform_for(device)
        if (platform.conv_backend, platform.allocator, platform.os) != ("cudnn", "native", "windows"):
            return False
        # Pre-Ampere cards do not have native BF16 arithmetic. Do not infer
        # their workspace demand from the BF16 CUDA measurements.
        if torch.cuda.get_device_capability(device) < (8, 0):
            return False
        order = sdpa_priority_order()
        return (
            torch.backends.cuda.cudnn_sdp_enabled()
            and torch.backends.cuda.flash_sdp_enabled()
            and torch.backends.cuda.mem_efficient_sdp_enabled()
            and torch.backends.cuda.math_sdp_enabled()
            and order is not None
            and tuple(backend for backend in dict.fromkeys(order) if backend in DEFAULT_SDPA_PRIORITY)
            in (
                DEFAULT_SDPA_PRIORITY,
                (
                    SDPBackend.CUDNN_ATTENTION,
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.MATH,
                ),
            )
        )
    except (AttributeError, AssertionError, RuntimeError, ValueError):
        # A failed device or dispatch query is not qualification evidence.
        return False


def _supports_measured_editing_reservation(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    image_conditioned_tokens: int,
    unconditional_tokens: int,
    reference_tokens: int,
    device: torch.device,
) -> bool:
    # Use only measured output sides and the observed prefix/branch bounds.
    # Positive and image-only prefix overheads are at most 456 and 17 tokens
    # respectively in the measured workloads.
    # Intermediate token counts use the same monotone tensor-size accounting,
    # with the original fixed and per-token activation allowances retained.
    return (
        1024 <= reference_tokens <= 4096
        and width == height
        and width in (1024, 1536, 2048)
        and reference_tokens <= positive_tokens <= reference_tokens + 456
        and (image_conditioned_tokens == 0 or reference_tokens <= image_conditioned_tokens <= reference_tokens + 17)
        and unconditional_tokens in (0, 9)
        and _matches_measured_editing_runtime(device)
        and _has_measured_geometry(model)
    )


def _editing_terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    # This spec is only used for the native, fixed BF16 geometry checked above.
    width = cast(int, features["width"])
    height = cast(int, features["height"])
    positive = cast(int, features["positive_tokens"])
    image = cast(int, features["image_conditioned_tokens"])
    unconditional = cast(int, features["unconditional_tokens"])
    references = cast(int, features["reference_tokens"])
    generation_attention = cast(int, features["generation_attention_bytes"])
    image_tokens = (width // 32) * (height // 32)
    branches = 1 + int(unconditional > 0) + int(image > 0)
    longest_prefix = max(positive, image, unconditional)
    bytes_per_cached_token = 2 * 42 * 8 * 128 * 2
    prefix_kv = bytes_per_cached_token * (positive + image + unconditional)
    reference_bytes = references * 4096 * 2
    base = 2**30
    # The serial prefix forwards retain all earlier prefixes, but not future
    # image K/V. The per-score allowance comes from the shipped measurements.
    prefix_other = base + prefix_kv + longest_prefix * 512 * 1024 + reference_bytes
    scores = WorkingMemoryTerm.fitted("prefix_scores", "k_prefix_score", 32 * longest_prefix**2, values)
    prefix = prefix_other + scores.bytes
    generation = (
        base
        + prefix_kv
        + bytes_per_cached_token * branches * image_tokens
        + longest_prefix * 8 * 128 * 2
        + (image_tokens + longest_prefix) * 512 * 1024
        + reference_bytes
        + generation_attention
    )
    minimum = 4 * 2**30
    prefix_wins = prefix >= max(generation, minimum)
    generation_wins = not prefix_wins and generation >= minimum
    return (
        WorkingMemoryTerm("prefix_other", prefix_other, prefix_wins),
        replace(scores, included=prefix_wins),
        WorkingMemoryTerm("generation_phase", generation, generation_wins),
        WorkingMemoryTerm("minimum", minimum, not (prefix_wins or generation_wins)),
    )


def _editing_line(features: Mapping[str, FeatureValue]) -> Line:
    # A measured analytic score allowance, not a linear fit of total denoise demand.
    longest = max(
        cast(int, features[key]) for key in ("positive_tokens", "image_conditioned_tokens", "unconditional_tokens")
    )
    label = (
        f"{features['width']}x{features['height']}-pos{features['positive_tokens']}"
        f"-img{features['image_conditioned_tokens']}-uncond{features['unconditional_tokens']}"
        f"-ref{features['reference_tokens']}"
    )
    return Line("prefix_score", 32 * longest**2, False, label)


SENSENOVA_EDITING_SPEC = register(
    EstimatorSpec(
        id="denoise.sensenova_editing",
        version=1,
        coefficients=frozenset({"k_prefix_score"}),
        platform_keys=(),
        terms=_editing_terms,
        line=_editing_line,
    )
)


def estimate_sensenova_editing_working_memory(
    model: "NEOChatModel",
    *,
    width: int,
    height: int,
    positive_tokens: int,
    unconditional_tokens: int,
    device: torch.device,
    image_conditioned_tokens: int = 0,
    reference_tokens: int = 0,
) -> WorkingMemoryEstimate | None:
    """Return a measured analytic editing estimate, or leave the legacy fallback in force.

    The initial optimization is limited to Windows CUDA with the native allocator,
    native BF16, the measured geometry and square output sizes. The shared SDPA
    probe must report fused attention. Actual unequal Q/K layouts were measured
    on one GPU under normal cache admission; other qualifying CUDA cards use
    the same tensor-size accounting and conservative allowances, not a separate
    device-specific fit. Unknown policies or unmeasured shapes keep the fallback.
    """
    if not _supports_measured_editing_reservation(
        model,
        width=width,
        height=height,
        positive_tokens=positive_tokens,
        image_conditioned_tokens=image_conditioned_tokens,
        unconditional_tokens=unconditional_tokens,
        reference_tokens=reference_tokens,
        device=device,
    ):
        return None
    scores = sdpa_score_matrix_bytes(
        device=device,
        dtype=torch.bfloat16,
        num_heads=model.config.llm_config.num_attention_heads,
        head_dim=model.config.llm_config.head_dim,
        seq_len=(width // 32) * (height // 32) + max(positive_tokens, image_conditioned_tokens, unconditional_tokens),
        has_attn_mask=False,
    )
    if scores != 0:
        return None
    features: dict[str, FeatureValue] = {
        "width": width,
        "height": height,
        "positive_tokens": positive_tokens,
        "image_conditioned_tokens": image_conditioned_tokens,
        "unconditional_tokens": unconditional_tokens,
        "reference_tokens": reference_tokens,
        "generation_attention_bytes": scores,
    }
    return SENSENOVA_EDITING_SPEC.estimate(features, device)
