"""The SAM 3 forward's reservation: a constant for a forward on a fused SDPA kernel, plus the score matrices where the
build has none."""

from unittest.mock import patch

import pytest
import torch
from transformers import Sam3Config

from invokeai.backend.image_util.segment_anything.sam3_working_memory import (
    SAM3_FORWARD_SPEC,
    estimate_sam3_working_memory,
)
from invokeai.backend.working_memory.coefficients import shipped_coefficients
from invokeai.backend.working_memory.platform import Platform

MIB = 2**20
CPU = torch.device("cpu")
# The released model: 16 heads of 64 over 72x72 tokens in the vision encoder's global attention, 8 of 32 in the DETR
# encoder's.
SCORES_PER_ELEMENT = 17
VISION_SCORES = 16 * 5184**2 * SCORES_PER_ELEMENT


def reservation(conv_backend: str, allocator: str, os: str = "windows") -> int:
    platform = Platform(conv_backend, allocator, os)  # type: ignore[arg-type]
    values = shipped_coefficients(SAM3_FORWARD_SPEC, platform)
    return SAM3_FORWARD_SPEC.evaluate({"images": 1, "score_matrix_bytes": 0}, values).reservation_bytes


def estimate(*, fused: bool):
    # The probe the score-matrix term asks torch with: whether SDPA would materialize the scores.
    with patch("invokeai.backend.util.attention._torch_sdpa_materializes_score_matrix", return_value=not fused):
        return estimate_sam3_working_memory(Sam3Config(), CPU, torch.bfloat16)


def test_the_forward_on_a_fused_kernel_reserves_what_was_measured_with_the_margin() -> None:
    # Measured +520 MiB on an RTX 4090 and 580 MiB allocated on an RX 9060 XT, both with a fused kernel.
    assert reservation("cudnn", "native") == 546 * MIB
    assert reservation("miopen", "native") == 609 * MIB
    assert reservation("miopen", "expandable") == reservation("miopen", "native")
    # Off Windows the native allocator demanded 912 MiB on a Radeon Pro W7900, and expandable segments there are
    # priced as it.
    assert reservation("miopen", "native", os="linux") == 958 * MIB
    assert reservation("miopen", "expandable", os="linux") == 958 * MIB
    assert reservation("cudnn", "cudaMallocAsync") == reservation("cudnn", "native")


def test_a_fused_kernel_adds_no_score_matrices() -> None:
    result = estimate(fused=True)
    assert result.features["score_matrix_bytes"] == 0
    assert result.reservation_bytes == 546 * MIB


def test_a_build_without_a_fused_kernel_reserves_the_vision_encoders_score_matrices_on_top() -> None:
    result = estimate(fused=False)
    # 16 heads x 5184^2 tokens beat the DETR encoder's 8 heads over the same tokens.
    assert result.features["score_matrix_bytes"] == VISION_SCORES
    assert result.reservation_bytes == 546 * MIB + VISION_SCORES
    assert result.reservation_bytes > 4366 * MIB  # what a 4090 forced onto the math kernel measured


def test_the_larger_attention_is_priced_whichever_it_is() -> None:
    config = Sam3Config()
    config.detr_encoder_config.num_attention_heads = 64
    with patch("invokeai.backend.util.attention._torch_sdpa_materializes_score_matrix", return_value=True):
        result = estimate_sam3_working_memory(config, CPU, torch.bfloat16)
    assert result.features["score_matrix_bytes"] == 64 * 5184**2 * SCORES_PER_ELEMENT


@pytest.mark.parametrize("chunked", [False, True])
def test_the_rocm_guard_chunks_the_score_matrices_to_one_gibibyte(chunked: bool) -> None:
    with patch("invokeai.backend.util.attention.rocm_sdpa_chunks_math", return_value=chunked):
        result = estimate(fused=False)
    assert result.features["score_matrix_bytes"] == (2**30 if chunked else VISION_SCORES)
