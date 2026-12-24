"""The Ideogram 4.6 denoising loop.

``Ideogram46Pipeline.__call__``'s sampling loop for one sample, decoupled from model loading and text encoding: Euler
steps over a logit-normal sigma schedule, one transformer pass per step, plus the pipeline's negative-prompt pass when
``guidance_scale`` is above 1.
"""

from __future__ import annotations

from typing import Callable

import torch

from invokeai.backend.ideogram4.modeling_ideogram4 import compute_dtype_of
from invokeai.backend.ideogram46.layout import REFERENCE_LATENT_DIM, build_ids
from invokeai.backend.rectified_flow.rectified_flow_inpaint_extension import RectifiedFlowInpaintExtension
from invokeai.backend.stable_diffusion.diffusers_pipeline import PipelineIntermediateState

# Called after each step with the packed ``(1, N, 128)`` sample, still normalized.
StepCallback = Callable[[PipelineIntermediateState], None]


def transformer_compute_dtype(transformer: torch.nn.Module) -> torch.dtype:
    """The dtype the transformer computes in -- not its weights': a quantized build stores uint8 or float8.

    Read off the timestep embedding, which the model declares in ``_skip_layerwise_casting_patterns``: every other
    build-time cast (FP8 Storage, kept fp8) leaves it in the compute dtype, and a quantized Linear carries it as
    ``compute_dtype``.
    """
    return compute_dtype_of(transformer.t_embedding.mlp_in)  # type: ignore[arg-type,union-attr]


@torch.no_grad()
def run_ideogram46_denoise(
    *,
    transformer: torch.nn.Module,
    text_features: torch.Tensor,
    x: torch.Tensor,
    grid_h: int,
    grid_w: int,
    sigmas: list[float],
    reference_latents: torch.Tensor | None = None,
    reference_grids: list[tuple[int, int]] | None = None,
    guidance_scale: float = 1.0,
    negative_features: torch.Tensor | None = None,
    inpaint_extension: RectifiedFlowInpaintExtension | None = None,
    step_callback: StepCallback | None = None,
) -> torch.Tensor:
    """Step the packed sample ``x`` ``(1, grid_h * grid_w, 128)`` through ``sigmas`` and return it, float32.

    ``text_features`` is ``(num_text_tokens, 53248)``, ``reference_latents`` ``(num_reference_tokens, 512)`` with one
    ``(grid_h, grid_w)`` per image in ``reference_grids``. ``sigmas`` ends in the terminal 0. Everything must already be
    on the transformer's device. ``negative_features`` is required when ``guidance_scale`` is not 1.
    """
    device = x.device
    dtype = transformer_compute_dtype(transformer)
    reference_grids = reference_grids or []
    do_guidance = guidance_scale != 1.0
    if do_guidance and negative_features is None:
        raise ValueError("guidance_scale is above 1, which needs a negative prompt conditioning.")

    num_text = int(text_features.shape[0])
    position_ids, indicator = build_ids(num_text, reference_grids, grid_h, grid_w, device)
    cond_len = position_ids.shape[1] - grid_h * grid_w
    latent_dim = int(x.shape[-1])

    llm_features = text_features.to(device=device, dtype=dtype).unsqueeze(0)
    reference_hidden = None
    if reference_latents is not None and reference_latents.shape[0]:
        reference_hidden = torch.zeros(1, cond_len, REFERENCE_LATENT_DIM, dtype=dtype, device=device)
        reference_hidden[0, num_text:] = reference_latents.to(device=device, dtype=dtype)
    cond_padding = torch.zeros(1, cond_len, latent_dim, dtype=torch.float32, device=device)

    if do_guidance:
        assert negative_features is not None
        neg_len = int(negative_features.shape[0])
        # No reference images and no padding in the negative pass: it is conditioned on the negative prompt alone.
        neg_position_ids, neg_indicator = build_ids(neg_len, [], grid_h, grid_w, device)
        neg_llm_features = negative_features.to(device=device, dtype=dtype).unsqueeze(0)
        neg_padding = torch.zeros(1, neg_len, latent_dim, dtype=torch.float32, device=device)

    total_steps = len(sigmas) - 1
    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        # Model time runs 0 = noise to 1 = clean; sigma is 1 - t.
        t_model = torch.full((1,), 1.0 - sigma, dtype=dtype, device=device)

        out = transformer(
            hidden_states=torch.cat([cond_padding, x], dim=1).to(dtype),
            timestep=t_model,
            encoder_hidden_states=llm_features,
            reference_hidden_states=reference_hidden,
            position_ids=position_ids,
            segment_ids=None,
            indicator=indicator,
            return_dict=False,
        )[0]
        v = out[:, cond_len:].to(torch.float32)
        if do_guidance:
            neg_out = transformer(
                hidden_states=torch.cat([neg_padding, x], dim=1).to(dtype),
                timestep=t_model,
                encoder_hidden_states=neg_llm_features,
                position_ids=neg_position_ids,
                segment_ids=None,
                indicator=neg_indicator,
                return_dict=False,
            )[0]
            v_neg = neg_out[:, neg_len:].to(torch.float32)
            v = v_neg + guidance_scale * (v - v_neg)

        # The scheduler is handed -v and steps `x + (sigma_next - sigma) * model_output`.
        x = x + (sigma_next - sigma) * (-v)
        if inpaint_extension is not None:
            x = inpaint_extension.merge_intermediate_latents_with_init_latents(x, sigma_next)

        if step_callback is not None:
            step_callback(
                PipelineIntermediateState(
                    step=i + 1,
                    order=1,
                    total_steps=total_steps,
                    timestep=int(sigma * 1000),
                    latents=x,
                )
            )
    return x
