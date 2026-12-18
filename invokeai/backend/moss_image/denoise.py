"""MOSS-Image denoising loop.

A re-implementation of the sampling loop in the reference `MOSSImagePipeline.__call__` (see `__init__`), factored out
so InvokeAI can drive the vendored transformer with its own schedule windows, inpainting and progress previews. Over
the full schedule it computes exactly what the reference computes with its default skip-layer settings.
"""

import math
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from tqdm import tqdm

from invokeai.backend.ernie_image.sampling_utils import unpatchify_latents
from invokeai.backend.moss_image.pipeline_moss_image import MOSSImageTransformer, _validate_skip_layers
from invokeai.backend.moss_image.reference_edit import (
    MossImageReferenceKV,
    forward_with_references,
    precompute_reference_kv,
)
from invokeai.backend.rectified_flow.rectified_flow_inpaint_extension import RectifiedFlowInpaintExtension
from invokeai.backend.stable_diffusion.diffusers_pipeline import PipelineIntermediateState
from invokeai.backend.util.devices import TorchDevice

# The reference feeds the transformer the scheduler's timesteps: sigma * num_train_timesteps, in float32.
_NUM_TRAIN_TIMESTEPS = 1000


@dataclass
class MossImageEdit:
    """Reference conditioning by an edit LoRA, active on steps ``[first_step, end_step)`` of this denoise.

    Attributes:
        reference_latents: Model-space references, each ``(1, 128, h, w)``.
        positive: Positive text embeddings encoded with the references, used on the active steps.
        negative: Negative text embeddings encoded with the references, used on the active steps with guidance.
        first_step: First active step index.
        end_step: Step index the edit stops at (exclusive).
        use_kv_cache: Isolated references with cached K/V (ai-toolkit ``kv_cache``); joint references otherwise.
        apply_lora: Enters the edit LoRA's patch scope for the active steps. The scope must leave every other
            patch on the transformer in place when it exits.
    """

    reference_latents: list[torch.Tensor]
    positive: torch.Tensor
    negative: torch.Tensor | None
    first_step: int
    end_step: int
    use_kv_cache: bool
    apply_lora: Callable[[], AbstractContextManager[object]]

    def is_active(self, step_index: int) -> bool:
        return self.first_step <= step_index < self.end_step


def edit_step_range(begin_step_percent: float, end_step_percent: float, total_steps: int) -> tuple[int, int]:
    """The active step indices ``[first, end)`` of an edit over ``total_steps`` steps."""
    # Rounded first: a percentage on a step boundary must not land a float ulp to either side of it.
    return math.floor(round(begin_step_percent * total_steps, 9)), math.ceil(round(end_step_percent * total_steps, 9))


def reference_kv_cache_blocks(num_layers: int, uncond_skip_layers: Sequence[int]) -> int:
    """Blocks the reference K/V caches of an edit hold: every block for the positive branch, plus the blocks a
    negative branch that skips some runs (one that skips none shares the positive cache)."""
    skipped = len(set(uncond_skip_layers))
    return num_layers + (num_layers - skipped if skipped else 0)


def denoise(
    transformer: MOSSImageTransformer,
    latents: torch.Tensor,
    sigmas: list[float],
    positive: torch.Tensor,
    negative: torch.Tensor | None,
    cfg_scale: float,
    uncond_skip_layers: Sequence[int],
    step_callback: Callable[[PipelineIntermediateState], None],
    inpaint_extension: RectifiedFlowInpaintExtension | None = None,
    edit: MossImageEdit | None = None,
) -> torch.Tensor:
    """Denoise model-space latents along `sigmas`.

    Args:
        transformer: The vendored MOSS-Image DiT, in any dtype; it casts its float32 inputs itself.
        latents: float32 model-space latents (B, 128, H/16, W/16) at `sigmas[0]`: the noise, or the img2img blend.
        sigmas: Descending schedule from `get_moss_sigmas`, terminal sigma included.
        positive: Positive text embeddings (B, L, text_dim), unpadded; without references when there is an edit.
        negative: Negative text embeddings (B, L', text_dim). Required when `cfg_scale != 1`, unused otherwise.
        cfg_scale: Classifier-free guidance scale; 1 runs the positive branch alone.
        uncond_skip_layers: Zero-based DiT blocks the negative branch skips (the reference default is [22]); empty
            skips none.
        step_callback: Called after every step with that step's x0 estimate, unpatchified to (B, 32, H/8, W/8) and
            still BN-normalized. Cancelling is up to the callback: InvokeAI's step callbacks raise on cancel.
        inpaint_extension: Model-space inpainting state, merged into the latents after every step.
        edit: Edit-LoRA reference conditioning. On its active steps the edit LoRA is applied and both branches see
            the references, as latents and through the edit's own text embeddings; every other step is the plain
            transformer call on `positive` and `negative`. The schedule and latents carry on unchanged across its
            boundaries.

    Returns:
        float32 model-space latents at `sigmas[-1]`.
    """
    skip_layers = _validate_skip_layers(uncond_skip_layers, len(transformer.layers), "uncond_skip_layers")
    if cfg_scale != 1.0 and negative is None:
        raise ValueError("Negative conditioning is required when cfg_scale != 1.0.")
    # As in the reference, a guidance scale of exactly 1 is the positive branch alone.
    uncond_embeddings = negative if cfg_scale != 1.0 else None
    if edit is not None and uncond_embeddings is not None and edit.negative is None:
        raise ValueError("The edit needs negative embeddings when cfg_scale != 1.0.")

    total_steps = len(sigmas) - 1
    timesteps = torch.tensor(sigmas, dtype=torch.float32, device=latents.device) * _NUM_TRAIN_TIMESTEPS
    # Holds the edit LoRA scope (and each branch's reference K/V) while the edit is active.
    edit_scope: ExitStack | None = None
    reference_kv: MossImageReferenceKV | None = None
    uncond_reference_kv: MossImageReferenceKV | None = None

    def predict(latents: torch.Tensor, timestep: torch.Tensor, uncond: bool) -> torch.Tensor:
        step_skip_layers = skip_layers if uncond else None
        if edit_scope is None:
            embeddings = uncond_embeddings if uncond else positive
            assert embeddings is not None
            return transformer(latents, timestep, embeddings, skip_layers=step_skip_layers).sample
        assert edit is not None
        embeddings = edit.negative if uncond else edit.positive
        assert embeddings is not None
        return forward_with_references(
            transformer,
            latents,
            timestep,
            embeddings,
            reference_latents=None if edit.use_kv_cache else edit.reference_latents,
            reference_kv=uncond_reference_kv if uncond else reference_kv,
            skip_layers=step_skip_layers,
        )

    try:
        for step_index in tqdm(range(total_steps), desc=f"Denoising{TorchDevice.get_session_device_label()}"):
            sigma, sigma_next = sigmas[step_index], sigmas[step_index + 1]
            timestep = timesteps[step_index]

            edit_active = edit is not None and edit.is_active(step_index)
            if edit_active and edit_scope is None:
                assert edit is not None
                edit_scope = ExitStack()
                edit_scope.enter_context(edit.apply_lora())
                if edit.use_kv_cache:
                    reference_kv = precompute_reference_kv(transformer, edit.reference_latents)
                    uncond_reference_kv = reference_kv
                    if uncond_embeddings is not None and skip_layers:
                        uncond_reference_kv = precompute_reference_kv(transformer, edit.reference_latents, skip_layers)
            elif not edit_active and edit_scope is not None:
                reference_kv = uncond_reference_kv = None
                edit_scope.close()
                edit_scope = None

            # Guidance combines float32 predictions even when the DiT runs in bf16, as the reference does.
            pred = predict(latents, timestep, uncond=False).float()
            if uncond_embeddings is not None:
                uncond = predict(latents, timestep, uncond=True).float()
                pred = uncond + cfg_scale * (pred - uncond)

            preview = latents - sigma * pred
            # The Euler update FlowMatchEulerDiscreteScheduler.step performs, which the reference steps with.
            latents = latents + (sigma_next - sigma) * pred
            if inpaint_extension is not None:
                latents = inpaint_extension.merge_intermediate_latents_with_init_latents(latents, sigma_next)
                # Show the kept region as the init image itself rather than the model's estimate of it.
                preview = inpaint_extension.merge_intermediate_latents_with_init_latents(preview, 0.0)

            step_callback(
                PipelineIntermediateState(
                    step=step_index + 1,
                    order=1,
                    total_steps=total_steps,
                    timestep=int(sigma * _NUM_TRAIN_TIMESTEPS),
                    latents=unpatchify_latents(preview),
                )
            )
    finally:
        reference_kv = uncond_reference_kv = None
        if edit_scope is not None:
            edit_scope.close()
    return latents
