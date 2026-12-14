"""Working-memory reservations for native SenseNova inference."""

from collections.abc import Mapping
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
    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel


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

    # Original prefix caches plus the preallocated prefix/image buffers.
    kv_bytes = bytes_per_cached_token * (2 * prefix_tokens + branches * image_tokens)

    longest_prefix = max(positive_tokens, unconditional_tokens, image_conditioned_tokens)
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
        2**30 + kv_bytes + activation_bytes + attention_bytes + reference_bytes,
    )


def estimate_reference_working_memory_bytes(tower: "NEOVisionModel", *, patch_count: int) -> int:
    """Conservative uncalibrated workspace for encoding one reference image.

    The vision tower's weights are accounted for by its own cache entry.
    References are encoded serially, so reserve for the largest individual
    patch grid, not the sum of all reference images.
    """
    config = tower.config
    merge_size = int(1 / config.downsample_ratio[0])
    pixel_bytes = patch_count * config.num_channels * config.patch_size**2 * 2
    # RoPE computes in FP32, including indexed sine/cosine, rotated halves,
    # arithmetic temporaries and their concatenation. Allow eight full patch
    # embedding buffers to cover overlapping tensor lifetimes.
    rotary_bytes = 8 * patch_count * config.hidden_size * 4
    # The dense projection and its concatenated output coexist.
    output_bytes = 2 * (patch_count // merge_size**2) * config.llm_hidden_size[0] * 2
    # Four FP32 sine/cosine tables, each with hidden_size / 4 columns.
    table_bytes = 4 * config.max_position_embeddings_vision * (config.hidden_size // 4) * 4
    # Leave the same unmeasured 1 GiB headroom as the denoising fallback for
    # convolution workspaces, allocator overhead and smaller temporaries.
    return 2**30 + pixel_bytes + rotary_bytes + output_bytes + table_bytes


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
