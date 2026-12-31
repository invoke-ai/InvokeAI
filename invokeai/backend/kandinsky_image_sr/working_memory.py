"""The working memory one Kandinsky ImageSR transformer forward needs on its compute device.

The forward runs one latent tile, so its activations depend on the tile's tokens alone: `k_token` bytes per token,
shipped with the point it was measured on in `invokeai/backend/working_memory/data/kandinsky_image_sr.json`. The
analytic terms go on top: the score matrix SDPA materializes where the build has no fused kernel for the tile's
attention, the largest layer partial loading streams to the device for its forward, the dequantized copy of the
widest packed Linear of a GGUF or INT8 build, and the widened copies of the largest float8 layer of the FP8 build.
"""

from collections.abc import Mapping
from typing import Optional, cast

import torch

from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.util.attention import sdpa_score_matrix_bytes
from invokeai.backend.util.calc_tensor_size import largest_module_bytes
from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line, off_line_reasons
from invokeai.backend.working_memory.spec import EstimatorSpec, register

# The baked forward runs under bf16 autocast only.
_DTYPE = torch.bfloat16


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    return (
        WorkingMemoryTerm.fitted("activations", "k_token", cast(int, features["tokens"]), values),
        # Analytic: zero on a fused SDPA kernel, the materialized score matrices where the build has none.
        WorkingMemoryTerm("attention_scores", cast(int, features["score_matrix_bytes"]), True),
        # Analytic: the largest layer's stored weights, which partial loading copies to the device for its forward.
        # Whether the cache loads the transformer whole is decided by the lock this sizes, so it is always charged.
        WorkingMemoryTerm("streamed_layer", cast(int, features["streamed_layer_bytes"]), True),
        # Analytic: the dequantized copy of the largest packed Linear of a quantized build, zero for a dense one.
        WorkingMemoryTerm("dequant_transient", cast(int, features["dequant_bytes"]), True),
        # Analytic: the compute-dtype copies of the largest float8 layer, which a kept fp8 checkpoint dequantizes with
        # its scale per forward (two copies); zero for a build with no float8 weight. Absent from the points
        # measured before it was priced, all of them bf16 forwards without one.
        WorkingMemoryTerm("fp8_cast_transient", cast(int, features.get("fp8_cast_bytes", 0)), True),
    )


def _line(features: Mapping[str, FeatureValue]) -> Optional[Line]:
    """The forward's line, `token` over the tile's tokens. Only the plain forward fits it: every analytic term zero.
    The shipped entry carries the slope alone, so the value is hand-set (`fit.hand_set_values`) until a base ships."""
    tokens = features.get("tokens")
    if not isinstance(tokens, int):
        return None
    off_line = off_line_reasons(_terms, features, ("k_token",))
    return Line("token", tokens, not off_line, "-".join((f"tile{tokens}tok", *off_line)))


KANDINSKY_IMAGE_SR_TRANSFORMER_SPEC = register(
    EstimatorSpec(
        id="kandinsky_image_sr.transformer",
        version=1,
        coefficients=frozenset({"k_token"}),
        # Not keyed by platform: the fitted term is the activations of GEMMs and fused attention, not convolution
        # workspaces. A backend without a fused SDPA kernel for the tile is what moves it, and the analytic
        # score-matrix term prices that.
        platform_keys=(),
        terms=_terms,
        line=_line,
    )
)


def estimate_transformer_working_memory(
    transformer: KandinskyImageSRBakedTransformer3DModel, device: torch.device
) -> WorkingMemoryEstimate:
    """What one tile's forward of `transformer` needs on `device`, read from the model unlocked before its lock."""
    config = transformer.config
    head_dim = sum(config.axes_dims)
    _, patch_h, patch_w = config.patch_size
    tokens = (config.baked_latent_size // patch_h) * (config.baked_latent_size // patch_w)
    features: dict[str, FeatureValue] = {
        "tokens": tokens,
        "score_matrix_bytes": sdpa_score_matrix_bytes(
            device=device,
            dtype=_DTYPE,
            num_heads=config.model_dim // head_dim,
            head_dim=head_dim,
            seq_len=tokens,
            # Kandinsky5Attention attends through `dispatch_attention_fn`.
            via_diffusers_dispatch=True,
        ),
        "streamed_layer_bytes": largest_module_bytes(transformer),
        "dequant_bytes": peak_dequant_transient_bytes(transformer, _DTYPE),
        "fp8_cast_bytes": peak_fp8_cast_transient_bytes(transformer, _DTYPE),
    }
    return KANDINSKY_IMAGE_SR_TRANSFORMER_SPEC.estimate(features, device)
