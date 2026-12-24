"""The working memory one Ideogram 4.6 transformer forward needs on its compute device.

Two things set the peak of a forward, and the larger one decides:

- the activations of the blocks, which scale with the tokens the pass attends over -- the image's and the references',
  and the prompt's. The line (`k_token` per attended token, `b_token` once) and the points it was measured on ship in
  `invokeai/backend/working_memory/data/ideogram46.json`. A float16 or float32 forward holds wider activations, so the
  token count is taken in bf16 equivalents (`_line_tokens`);
- the prompt's conditioning, which `llm_cond_norm` upcasts: an RMSNorm over the 53248-wide text features holds a float32
  copy and its square at once, ``text_tokens x llm_features_dim x (8 + itemsize)`` bytes, before the blocks start. It
  is what a long prompt on a small image costs (256 px with 2048 text tokens: 1.1 GB, where the token line prices the
  2304 attended tokens at 0.5 GB) and it adds nothing to a large image: the same prompt at 1024 px peaks where the
  token line says. The estimate reserves the larger of the two (`text_conditioning` is included only where it exceeds
  `activations`, on top of `base`).

The positive pass is ``[text][references][image]`` and the negative pass (guidance above 1) ``[negative text][image]``,
run after it: they never live at once, so the longer sequence decides the line and the longer prompt the conditioning.

Added on top, analytic as in the other estimators: the score matrix of attention where SDPA runs no fused kernel, the
dequantization copy of the largest packed layer (int8, GGUF, the row-wise fp8 folder, nf4), the compute-dtype copies of a
float8-stored layer that FP8 Storage widens per forward (`llm_cond_proj` is 468 MiB in bf16), and the LoRAs' sidecars.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Optional, cast

import torch

from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.util.attention import sdpa_score_matrix_bytes
from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line, off_line_reasons
from invokeai.backend.working_memory.spec import EstimatorSpec, register

_BF16_ITEMSIZE = 2
_FLOAT32_BYTES_PER_ELEMENT = 8
"""What `llm_cond_norm` holds per text feature besides the input: the float32 upcast and its square, 4 bytes each."""


def attended_tokens(image_tokens: int, text_tokens: int, reference_tokens: int, negative_tokens: int = 0) -> int:
    """The longest sequence one transformer pass attends over: the positive pass or the negative one."""
    return max(text_tokens + reference_tokens, negative_tokens) + image_tokens


def _peak_nf4_dequant_bytes(model: torch.nn.Module, dtype: torch.dtype) -> int:
    """The compute-dtype copy of the largest nf4 weight. bitsandbytes dequantizes a Linear4bit's whole weight when the
    input has more rows than its fused kernel takes (CUDA, above 1536 rows), which every image forward does, and
    `peak_dequant_transient_bytes` does not count that layer class. Layers run one after another, so the largest decides
    (108 MiB for an MLP Linear, 468 MiB for `llm_cond_proj` in bf16). Zero where bitsandbytes is not installed."""
    try:
        from bitsandbytes.nn import Linear4bit
    except ImportError:
        return 0
    return max(
        (m.in_features * m.out_features * dtype.itemsize for m in model.modules() if isinstance(m, Linear4bit)),
        default=0,
    )


def _line_tokens(features: Mapping[str, FeatureValue]) -> int:
    """Attended tokens in bf16 equivalents: the line was measured in bf16, and its activations grow with the width of
    the compute dtype."""
    return cast(int, features["attended_tokens"]) * cast(int, features["dtype_bytes"]) // _BF16_ITEMSIZE


def _line(features: Mapping[str, FeatureValue]) -> Optional[Line]:
    """The forward's line, `token` over bf16-equivalent attended tokens. Only the plain forward fits it: every analytic
    term other than the prompt's conditioning is zero (the conditioning is an excess a point declares by being out of
    fit, `MeasuredPoint.in_fit`, where it decides). The label names the sequence and each such term that is not zero."""
    if not all(isinstance(features.get(name), int) for name in ("attended_tokens", "dtype_bytes", "text_tokens")):
        return None
    off_line = [
        reason
        for reason in off_line_reasons(_terms, features, ("k_token", "b_token"))
        if not reason.startswith("text_conditioning=")
    ]
    label = "-".join(
        (
            f"{features['image_tokens']}",
            *([f"{features['reference_tokens']}ref"] if features["reference_tokens"] else []),
            f"{features['text_tokens']}tok",
            *off_line,
        )
    )
    return Line("token", _line_tokens(features), not off_line, label)


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    activations = WorkingMemoryTerm.fitted("activations", "k_token", _line_tokens(features), values)
    base = WorkingMemoryTerm.fitted("base", "b_token", 1, values)
    conditioning = (
        cast(int, features["text_tokens"])
        * cast(int, features["llm_features_dim"])
        * (_FLOAT32_BYTES_PER_ELEMENT + cast(int, features["dtype_bytes"]))
    )
    # The larger of the blocks' activations and the conditioning, on the base both stand on. The conditioning is
    # analytic (zero in what `off_line_reasons` prices, naming no coefficient) and decides only the forwards where a
    # long prompt outweighs the blocks.
    conditioning_decides = conditioning > activations.bytes
    return (
        replace(activations, included=not conditioning_decides),
        base,
        WorkingMemoryTerm("text_conditioning", conditioning, conditioning_decides),
        WorkingMemoryTerm("attention_scores", cast(int, features["score_matrix_bytes"]), True),
        WorkingMemoryTerm("dequant_transient", cast(int, features["dequant_bytes"]), True),
        WorkingMemoryTerm("fp8_cast_transient", cast(int, features["fp8_cast_bytes"]), True),
        WorkingMemoryTerm("lora_sidecar", cast(int, features["lora_sidecar_bytes"]), True),
    )


IDEOGRAM46_DENOISE_SPEC = register(
    EstimatorSpec(
        id="denoise.ideogram46",
        version=1,
        coefficients=frozenset({"k_token", "b_token"}),
        # Not keyed by platform: GEMM and fused-attention activations, not convolution workspaces. Measured on CUDA
        # only; a backend without a fused SDPA kernel is priced by the analytic score-matrix term.
        platform_keys=(),
        terms=_terms,
        line=_line,
    )
)


def estimate_ideogram46_denoise_working_memory(
    model: object,
    *,
    image_tokens: int,
    text_tokens: int,
    reference_tokens: int,
    negative_tokens: int = 0,
    lora_sidecar_bytes: int = 0,
    device: torch.device,
    dtype: torch.dtype,
) -> WorkingMemoryEstimate:
    """What one forward of `model` over these token counts needs on `device`, beside the transformer's weights.

    `model` is read unlocked, before the lock this reservation applies to. `text_tokens` and `negative_tokens` are the
    two prompts' lengths; `lora_sidecar_bytes` the LoRAs' (`patches.sidecar_working_memory.lora_sidecar_bytes`).
    """
    attended = attended_tokens(image_tokens, text_tokens, reference_tokens, negative_tokens)
    config = getattr(model, "config", None)
    heads = int(config.num_attention_heads) if config is not None else 0
    head_dim = int(config.attention_head_dim) if config is not None else 0
    features: dict[str, FeatureValue] = {
        "image_tokens": image_tokens,
        "reference_tokens": reference_tokens,
        "text_tokens": max(text_tokens, negative_tokens),
        "attended_tokens": attended,
        "dtype_bytes": dtype.itemsize,
        "llm_features_dim": int(config.llm_features_dim) if config is not None else 0,
        "score_matrix_bytes": sdpa_score_matrix_bytes(
            device=device,
            dtype=dtype,
            num_heads=heads,
            head_dim=head_dim,
            seq_len=attended,
            via_diffusers_dispatch=True,
        )
        if config is not None
        else 0,
        "dequant_bytes": max(peak_dequant_transient_bytes(model, dtype), _peak_nf4_dequant_bytes(model, dtype))
        if isinstance(model, torch.nn.Module)
        else 0,
        "fp8_cast_bytes": peak_fp8_cast_transient_bytes(model, dtype) if isinstance(model, torch.nn.Module) else 0,
        "lora_sidecar_bytes": lora_sidecar_bytes,
    }
    return IDEOGRAM46_DENOISE_SPEC.estimate(features, device)
