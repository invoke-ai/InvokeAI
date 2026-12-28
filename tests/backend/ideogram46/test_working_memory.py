"""The reservation the denoise node asks the model cache for: the longer pass, the line or the prompt's conditioning,
and the analytic terms on top. The coefficients and the points they bound are checked by
`tests/backend/working_memory/test_shipped_coefficients.py`."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from invokeai.backend.ideogram46 import working_memory
from invokeai.backend.ideogram46.working_memory import (
    IDEOGRAM46_DENOISE_SPEC,
    attended_tokens,
    estimate_ideogram46_denoise_working_memory,
)
from invokeai.backend.quantization.fp8_rowwise import Fp8Linear
from tests.backend.ideogram46.tiny import tiny_transformer

CPU = torch.device("cpu")
# The released model's text width; the tiny module's is 26, too narrow for the conditioning to outweigh the base.
RELEASED = SimpleNamespace(
    config=SimpleNamespace(num_attention_heads=18, attention_head_dim=256, llm_features_dim=53248)
)


def _estimate(model=None, dtype: torch.dtype = torch.bfloat16, **tokens: int):
    kwargs = {"image_tokens": 4096, "text_tokens": 48, "reference_tokens": 0, **tokens}
    with patch.object(working_memory, "sdpa_score_matrix_bytes", return_value=0):
        return estimate_ideogram46_denoise_working_memory(
            model if model is not None else tiny_transformer(), device=CPU, dtype=dtype, **kwargs
        )


def _term(estimate, name: str):
    return next(term for term in estimate.terms if term.name == name)


def test_the_longer_of_the_two_passes_decides_the_sequence() -> None:
    assert attended_tokens(image_tokens=100, text_tokens=10, reference_tokens=40) == 150
    assert attended_tokens(image_tokens=100, text_tokens=10, reference_tokens=40, negative_tokens=30) == 150
    # A negative prompt longer than the positive one plus its references is the pass that sets the peak.
    assert attended_tokens(image_tokens=100, text_tokens=10, reference_tokens=0, negative_tokens=300) == 400


def test_the_activations_follow_the_attended_tokens_and_the_compute_dtype() -> None:
    plain = _term(_estimate(), "activations").bytes
    assert _term(_estimate(reference_tokens=1024), "activations").bytes > plain
    assert _term(_estimate(negative_tokens=2000), "activations").bytes > plain
    # The line was measured in bf16: a float32 forward holds twice the activations.
    assert _term(_estimate(dtype=torch.float32), "activations").bytes == 2 * plain


def test_a_long_prompt_on_a_small_image_is_priced_by_its_conditioning_not_the_token_line() -> None:
    """`llm_cond_norm` holds a float32 copy and its square of the text features, which the blocks' token line does not
    see; on a large image the same prompt adds nothing."""
    small = _estimate(RELEASED, image_tokens=256, text_tokens=2048)
    large = _estimate(RELEASED, image_tokens=16384, text_tokens=2048)

    conditioning = 2048 * 53248 * (8 + 2)
    assert _term(small, "text_conditioning").bytes == conditioning
    assert _term(small, "text_conditioning").included
    # Instead of the line's activations, on the same base.
    assert not _term(small, "activations").included
    assert small.reservation_bytes == conditioning + int(_term(small, "base").bytes)
    assert not _term(large, "text_conditioning").included
    assert large.reservation_bytes == int(_term(large, "activations").bytes + _term(large, "base").bytes)


def test_the_longer_prompt_of_the_two_passes_sets_the_conditioning() -> None:
    estimate = _estimate(RELEASED, image_tokens=256, text_tokens=48, negative_tokens=2048)

    assert _term(estimate, "text_conditioning").bytes == 2048 * 53248 * (8 + 2)
    assert _term(estimate, "text_conditioning").included


def test_a_materialized_score_matrix_is_added_for_the_whole_attended_sequence() -> None:
    model = tiny_transformer()
    with patch.object(working_memory, "sdpa_score_matrix_bytes", return_value=7_000_000) as score:
        estimate = estimate_ideogram46_denoise_working_memory(
            model, image_tokens=100, text_tokens=10, reference_tokens=40, device=CPU, dtype=torch.bfloat16
        )

    assert _term(estimate, "attention_scores").bytes == 7_000_000
    assert score.call_args.kwargs == {
        "device": CPU,
        "dtype": torch.bfloat16,
        "num_heads": model.config.num_attention_heads,
        "head_dim": model.config.attention_head_dim,
        "seq_len": 150,
        "via_diffusers_dispatch": True,
    }


def test_the_row_wise_fp8_build_reserves_the_copy_of_its_largest_layer_per_forward() -> None:
    model = tiny_transformer()
    layer = model.llm_cond_proj
    model.llm_cond_proj = Fp8Linear(layer.in_features, layer.out_features, bias=True, compute_dtype=torch.bfloat16)

    estimate = _estimate(model)

    assert _term(estimate, "dequant_transient").bytes > 0
    assert _term(_estimate(), "dequant_transient").bytes == 0


def test_lora_sidecars_are_reserved_as_the_caller_prices_them() -> None:
    assert _term(_estimate(lora_sidecar_bytes=123_456), "lora_sidecar").bytes == 123_456


def test_only_the_plain_forward_is_on_the_line() -> None:
    plain = _estimate()
    with_lora = _estimate(lora_sidecar_bytes=1)

    assert IDEOGRAM46_DENOISE_SPEC.line(plain.features).fits
    assert not IDEOGRAM46_DENOISE_SPEC.line(with_lora.features).fits


def test_the_nf4_build_reserves_the_dense_copy_of_its_largest_weight() -> None:
    """bitsandbytes dequantizes a whole nf4 weight per forward above 1536 rows; no other term counts that layer."""
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.quantization.bnb_nf4 import quantize_model_nf4

    model = tiny_transformer()
    layer = model.llm_cond_proj
    dense = {name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)} - {"llm_cond_proj"}
    model = quantize_model_nf4(model, modules_to_not_convert=dense, compute_dtype=torch.bfloat16)

    assert type(model.llm_cond_proj).__name__ == "InvokeLinearNF4"
    assert _term(_estimate(model), "dequant_transient").bytes == layer.in_features * layer.out_features * 2
