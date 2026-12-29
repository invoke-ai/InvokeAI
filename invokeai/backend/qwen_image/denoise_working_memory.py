"""The working memory of one Qwen-Image transformer forward, as the denoise node reserves it for the transformer's lock.

The transformer attends over one joint sequence: the caption's tokens and the image's (one per 16x16 pixels), the noisy
latents' and, for an Edit build, every reference segment's, which the node concatenates to the noisy tokens. On a fused
SDPA kernel its activations scale linearly with that sequence: `k_denoise_bf16` bytes per attended token plus a base of
`b_denoise_bf16` bytes, shipped per platform in `backend/working_memory/data/denoise.json`. One slope prices image and
caption tokens alike, which the caption checks of `scripts/calibrate_qwen_image_working_memory.py` hold the line to: a
caption of 768 to 1536 tokens (an Edit prompt carries about 334 vision-language tokens per reference image) demanded
less than the line gives, on every platform measured, so the estimate needs no caption term of its own. The guidance
branches run one after the other, so CFG adds nothing. The platform keys are those of the VAE estimators; for a
transformer, `conv_backend` just names the CUDA (`cudnn`) or ROCm (`miopen`) stack it runs on.

Only bfloat16 has a line: the node pins `inference_dtype` to it, so no other dtype is ever reserved for, and
`estimate_qwen_image_denoise_working_memory` refuses one.

That line is `denoise_bf16` over the attended tokens (`_line`), and only the plain forward fits it: every analytic term
below comes to zero, and no attention mask is passed, which narrows the kernels SDPA can pick. `_line` reads that off
the terms themselves, so a term added here takes the forwards it prices out of the fit. The fit takes a point's demand
as measured, so a forward with an analytic term bounds its estimate but fits nothing. The text encoder drops the
padding mask when every token is valid (`qwen_image_text_encoder.py`), which a single prompt always is, so the node's
forward is unmasked; a mask reaches the transformer only from a conditioning that carries padding, and the estimate
then asks the score-matrix probe about a masked call. The spec does not opt in to user calibration
(`EstimatorSpec.user_calibrated`): the line is the shipped fit's alone.

Where the line has no measurement, the estimate prices with the constants the node reserved by hand before the line was
measured: 0.25 MiB per attended token and a 1 GiB base, the figures of the Qwen-Image-2.1 node, with the per-token term
scaled by the compute dtype's width. The `legacy` entry of `denoise.json`, and the floors of the entries that platforms
nothing measures borrow, carry them, so the terms reproduce that formula exactly and the spec declares no
`EstimatorSpec.legacy_formula`. The terms the hand-set formula lacked (the streamed layer, the fp8 cast, the LoRA
patches and their sidecar residual) go on top.

The analytic terms:

- Where SDPA has no fused kernel for the joint sequence it materializes the score matrices (`sdpa_score_matrix_bytes`),
  which the line was never priced for: 24 heads over 4608 tokens are ~1 GB. A padding mask narrows which fused kernels a
  build can use, so the call is told whether one is passed.
- A ControlNet's image-sized tensors (`control_hint_bytes`). The Fun branch runs its blocks over the image sequence and
  keeps one hint per block alive until the last listed base layer has consumed it: `blocks + 4` is what Z-Image measured
  for its adapter over the plain forward, pending the same measurement here. The InstantX ControlNet adds no fitted
  coefficient, only what provably stays alive. It runs its forward before the transformer's: its blocks are the
  transformer's at the same joint sequence and never run beside them, so their activations are inside the line, and so
  is the transient at the end of its forward (block outputs, projections, scaled copies: three image-sized tensors,
  18,432 bytes per token at Qwen-Image's width, about an eighth of the line's slope). What stays alive through both
  guidance forwards is the list of scaled residuals, one per block: exactly `blocks` tensors.
- The largest layer's stored weights (the blocks' `img_mod` and `txt_mod`, 3072 x 18432, in a dense build), for a
  transformer the model cache may load partially: a RAM-held layer is copied to the device for its forward, alive during
  its matmul. Whether the cache loads the transformer whole is decided by the lock this estimate sizes, so the node
  charges it on every forward, as the FLUX.2 and FLUX.3 estimates do; a fully resident model over-reserves one layer.
  The calibration script, whose models are resident, declares them so.
- The dequantization copy an int8_tensorwise, nvfp4 or GGUF build materializes per quantized linear and forward, alive
  alongside the activations and invisible to them (`peak_dequant_transient_bytes`); zero for every other build.
- The compute-dtype copies of a layer's float8-stored weights that FP8 Storage, or a kept fp8 checkpoint, widens per
  forward (`peak_fp8_cast_transient_bytes`); zero for every other build.
- The LoRA patches, at their files' size, and the sidecar residual of the patch types that are no `LoRALayer` (LoKr,
  LoHa, DoRA, full layers) on layers patched as sidecars (`working_memory/sidecar_residual.py`, derived from the code
  path). DoRA uses the logical weight dimensions for the decoded base, promoted factors and residuals, and the
  corresponding image, text or timestep row count for one sidecar output. As in
  Krea-2, the sidecar residual is summed with the streamed-layer and dequantization terms although they run one after
  the other, which over-reserves by up to one layer's copy and transient.
"""

from collections.abc import Mapping, Sequence
from typing import Final, Optional, TypeAlias, cast

import torch
from diffusers.models.controlnets.controlnet_qwenimage import QwenImageControlNetModel

from invokeai.backend.fun_controlnet.qwen_image import QwenImageFunControlBranch
from invokeai.backend.patches.lora_conversions.qwen_image_lora_constants import (
    QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.util.attention import sdpa_score_matrix_bytes
from invokeai.backend.util.calc_tensor_size import largest_module_bytes
from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line, off_line_reasons
from invokeai.backend.working_memory.platform import platform_for
from invokeai.backend.working_memory.sidecar_residual import sidecar_residual_bytes
from invokeai.backend.working_memory.spec import EstimatorSpec, register

QwenImageControlModel: TypeAlias = QwenImageFunControlBranch | QwenImageControlNetModel
"""The two ControlNets a Qwen-Image denoise runs."""

_CONTROL_HINTS_BEYOND_BLOCKS: Final = 4
_DTYPE_NAMES: Final[Mapping[torch.dtype, str]] = {torch.bfloat16: "bf16"}
"""The dtypes the node runs the transformer in."""
_COEFFICIENTS: Final = frozenset(f"{part}_denoise_{dtype}" for part in ("k", "b") for dtype in _DTYPE_NAMES.values())


def control_hint_bytes(control_model: Optional[QwenImageControlModel], tokens: int, element_size: int) -> int:
    """The image-sized tensors a ControlNet keeps alive over `tokens` image tokens (one batch item): see the module
    docstring. 0 without one."""
    if control_model is None:
        return 0
    if isinstance(control_model, QwenImageFunControlBranch):
        blocks, width = len(control_model.control_blocks) + _CONTROL_HINTS_BEYOND_BLOCKS, control_model.hidden_size
    else:
        blocks, width = len(control_model.controlnet_blocks), control_model.inner_dim
    return blocks * tokens * width * element_size


def _line(features: Mapping[str, FeatureValue]) -> Optional[Line]:
    """The forward's line, `denoise_<dtype>` over the attended tokens. Only the plain forward fits it: every analytic
    term of `_terms` zero (see the module docstring). The label names what puts a forward off the line: each analytic
    term that is not zero, in bytes. A dtype without a line names none."""
    dtype, tokens = features.get("dtype"), features.get("tokens")
    if not isinstance(dtype, str) or dtype not in _DTYPE_NAMES.values() or not isinstance(tokens, int):
        return None
    off_line = off_line_reasons(_terms, features, _COEFFICIENTS)
    shape = f"{features.get('image_tokens')}+{features.get('text_tokens')}tok"
    return Line(f"denoise_{dtype}", tokens, not off_line, "-".join(("denoise", dtype, shape, *off_line)))


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    tokens = cast(int, features["tokens"])
    dtype = cast(str, features["dtype"])
    return (
        WorkingMemoryTerm.fitted("activations", f"k_denoise_{dtype}", tokens, values),
        WorkingMemoryTerm.fitted("base", f"b_denoise_{dtype}", 1, values),
        WorkingMemoryTerm("attention_scores", cast(int, features["score_matrix_bytes"]), True),
        WorkingMemoryTerm("control_hints", cast(int, features["control_hint_bytes"]), True),
        WorkingMemoryTerm("streamed_layer", cast(int, features["streamed_layer_bytes"]), True),
        WorkingMemoryTerm("dequant_transient", cast(int, features["dequant_transient_bytes"]), True),
        WorkingMemoryTerm("fp8_cast_transient", cast(int, features["fp8_cast_transient_bytes"]), True),
        WorkingMemoryTerm("sidecar_patch_residual", cast(int, features["sidecar_residual_bytes"]), True),
        WorkingMemoryTerm("lora_patches", cast(int, features["lora_bytes"]), True),
    )


QWEN_IMAGE_DENOISE_SPEC = register(
    EstimatorSpec(
        id="denoise.qwen_image",
        version=1,
        coefficients=_COEFFICIENTS,
        platform_keys=("conv_backend", "allocator"),
        terms=_terms,
        line=_line,
    )
)


def _score_matrix_bytes(
    transformer: torch.nn.Module, *, seq_len: int, device: torch.device, dtype: torch.dtype, has_attention_mask: bool
) -> int:
    """The score matrix attention materializes on a build without a fused kernel for it (0 where it has one, and for a
    module that declares no heads). Every block attends the joint [text ; image] sequence once per forward through
    diffusers' attention dispatch."""
    config = getattr(transformer, "config", None)
    num_heads = getattr(config, "num_attention_heads", None)
    head_dim = getattr(config, "attention_head_dim", None)
    if not isinstance(num_heads, int) or not isinstance(head_dim, int):
        return 0
    return sdpa_score_matrix_bytes(
        device=device,
        dtype=dtype,
        num_heads=num_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        has_attn_mask=has_attention_mask,
        via_diffusers_dispatch=True,
    )


def estimate_qwen_image_denoise_working_memory(
    transformer: torch.nn.Module,
    *,
    image_seq_len: int,
    text_seq_len: int,
    has_attention_mask: bool,
    control_model: Optional[QwenImageControlModel] = None,
    loras: Sequence[tuple[ModelPatchRaw, int]] = (),
    weights_resident: bool = False,
    device: torch.device,
    dtype: torch.dtype,
) -> WorkingMemoryEstimate:
    """The working memory one forward of `transformer` needs on `device` in `dtype`.

    `transformer` is the model about to be locked, read unlocked for its heads and its dequantization and fp8 cast
    transients. `image_seq_len` is the joint image sequence, the noisy tokens and every reference segment's;
    `text_seq_len` the longer caption of a CFG pair; `has_attention_mask` whether either caption carries a padding
    mask. `control_model` is the ControlNet run beside the transformer, if any. `loras` are the patches applied under
    the lock, each with its file's size. `weights_resident` is True only where the caller knows every weight stays on
    the device; otherwise the largest block layer is reserved for streaming, and every patched layer may be a sidecar.
    """
    dtype_name = _DTYPE_NAMES.get(dtype)
    if dtype_name is None:
        raise ValueError(
            f"Working-memory estimator '{QWEN_IMAGE_DENOISE_SPEC.id}' has no {dtype} line on {platform_for(device)}: "
            "the transformer runs in a dtype it is not measured for."
        )
    tokens = image_seq_len + text_seq_len
    # Edit 2511 embeds the current timestep and timestep zero for the image stream.
    timestep_rows = 2 if getattr(transformer, "zero_cond_t", False) else 1

    def sidecar_rows(path: str) -> int:
        block_layer = path.split(".", 2)[-1] if path.startswith("transformer_blocks.") else ""
        if block_layer == "img_mod.1" or path.startswith("time_text_embed.timestep_embedder."):
            return timestep_rows
        if block_layer == "txt_mod.1" or path == "norm_out.linear":
            return 1
        if path == "txt_in" or block_layer == "attn.to_add_out" or block_layer.startswith(("attn.add_", "txt_mlp.")):
            return text_seq_len
        if path in ("img_in", "proj_out") or block_layer.startswith(("attn.to_", "img_mlp.")):
            return image_seq_len
        return max(tokens, timestep_rows)

    features: dict[str, FeatureValue] = {
        "image_tokens": image_seq_len,
        "text_tokens": text_seq_len,
        "tokens": tokens,
        "dtype": dtype_name,
        "has_attention_mask": has_attention_mask,
        "score_matrix_bytes": _score_matrix_bytes(
            transformer, seq_len=tokens, device=device, dtype=dtype, has_attention_mask=has_attention_mask
        ),
        "control_hint_bytes": control_hint_bytes(control_model, image_seq_len, dtype.itemsize),
        "streamed_layer_bytes": 0 if weights_resident else largest_module_bytes(transformer),
        "dequant_transient_bytes": peak_dequant_transient_bytes(transformer, dtype, include_streamed_weights=False),
        "fp8_cast_transient_bytes": peak_fp8_cast_transient_bytes(transformer, dtype),
        "sidecar_residual_bytes": sidecar_residual_bytes(
            transformer,
            [patch for patch, _ in loras],
            QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX,
            dtype,
            weights_resident,
            rows_for_path=sidecar_rows,
        ),
        "lora_bytes": sum(size for _, size in loras),
    }
    return QWEN_IMAGE_DENOISE_SPEC.estimate(features, device)
