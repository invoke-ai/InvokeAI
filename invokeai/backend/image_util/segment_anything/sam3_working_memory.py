"""The working memory one SAM 3 forward needs on its compute device.

The processor resizes every image to the model's 1008x1008, so the forward's activations do not depend on the input:
a constant per platform, shipped with the points it was measured on in
`invokeai/backend/working_memory/data/sam3.json`. Every point is a forward on a fused SDPA kernel.

Where SDPA has no fused kernel for the dtype (an NVIDIA GPU before Ampere in bfloat16, ROCm without AOTriton, or any
GPU after `attention_backend: math`) it materializes the score matrices, and the forward needs several GiB more: 4366
MiB instead of 520 MiB on an RTX 4090 forced onto the math kernel. `sdpa_score_matrix_bytes` prices that on top, for
the attention that holds the most scores of each kind, as the other estimators do: the vision encoder's global
attention (every token attends to every token, 16 heads) and the DETR encoder's (8 narrower heads over the same
tokens). Both run one layer at a time, so the larger is what is alive at once.
"""

from collections.abc import Mapping
from typing import Optional, cast

import torch
from transformers import Sam3Config

from invokeai.backend.util.attention import sdpa_score_matrix_bytes
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line, off_line_reasons
from invokeai.backend.working_memory.spec import EstimatorSpec, register


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    return (
        WorkingMemoryTerm.fitted("activations", "k_forward", cast(int, features["images"]), values),
        WorkingMemoryTerm.fitted("forward_base", "b_forward", 1, values),
        # Analytic: zero on a fused SDPA kernel, the materialized score matrices where the build has none.
        WorkingMemoryTerm("attention_scores", cast(int, features["score_matrix_bytes"]), True),
    )


def _line(features: Mapping[str, FeatureValue]) -> Optional[Line]:
    """The forward's line, `forward` over the images in the batch. Only a forward on a fused kernel fits it."""
    images = features.get("images")
    if not isinstance(images, int):
        return None
    off_line = off_line_reasons(_terms, features, ("k_forward", "b_forward"))
    return Line("forward", images, not off_line, "-".join((f"{images}img", *off_line)))


SAM3_FORWARD_SPEC = register(
    EstimatorSpec(
        id="sam3.forward",
        version=1,
        coefficients=frozenset({"k_forward", "b_forward"}),
        platform_keys=("conv_backend", "allocator"),
        terms=_terms,
        line=_line,
    )
)


def _score_matrix_bytes(config: Sam3Config, device: torch.device, dtype: torch.dtype) -> int:
    """The score matrices of the attention that materializes the most, in bytes, 0 on a fused kernel."""
    vit = config.vision_config.backbone_config
    tokens = (vit.image_size // vit.patch_size) ** 2
    detr = config.detr_encoder_config
    attentions = (
        (vit.num_attention_heads, vit.hidden_size // vit.num_attention_heads),
        (detr.num_attention_heads, detr.hidden_size // detr.num_attention_heads),
    )
    return max(
        sdpa_score_matrix_bytes(device=device, dtype=dtype, num_heads=heads, head_dim=head_dim, seq_len=tokens)
        for heads, head_dim in attentions
    )


def estimate_sam3_working_memory(config: Sam3Config, device: torch.device, dtype: torch.dtype) -> WorkingMemoryEstimate:
    """What one SAM 3 forward on one image needs on `device` with the weights in `dtype`. `config` is the model's."""
    features: dict[str, FeatureValue] = {
        "images": 1,
        "score_matrix_bytes": _score_matrix_bytes(config, device, dtype),
    }
    return SAM3_FORWARD_SPEC.estimate(features, device)
