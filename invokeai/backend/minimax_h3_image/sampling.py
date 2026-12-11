"""Fixed six-step sampling of MiniMax-H3-Image: schedule, Euler step, partial-denoise range, reference noising and
the per-row timestep plan.

Reproduces ``MiniMaxH3ImageSetTimestepsStep``, ``MiniMaxH3ImageLoopSchedulerStep`` and the reference noising of
``MiniMaxH3ImageEditPrepareLatentsStep``. The start/end range and the mid-schedule initialization serve
img2img and inpaint, which the reference does not have.
"""

import torch

from invokeai.backend.minimax_h3_image.constants import NUM_STEPS, REFERENCE_T, SAMPLE_SIGMAS


def build_schedule() -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(timesteps, sigmas)``, float32 on CPU, of shapes ``(6,)`` and ``(7,)``.

    The released sampler rounds every sigma through its float32 timestep ``1 - sigma`` and back and steps on the
    result (below 0.5 that moves a sigma by an ulp); the timesteps the transformer sees are then derived from those
    sigmas once more, exactly as ``MiniMaxH3Scheduler.set_timesteps`` does.
    """
    first = torch.tensor([1.0 - sigma for sigma in SAMPLE_SIGMAS[:-1]], dtype=torch.float32)
    sigmas = torch.cat([1.0 - first, torch.zeros(1)])
    return 1.0 - sigmas[:-1], sigmas


def step_range(denoising_start: float = 0.0, denoising_end: float = 1.0) -> range:
    """The absolute step indices ``[round(start * 6), round(end * 6))`` to run; empty when there is nothing to do.

    The index doubles as the transformer's ``pdd_step_index``: a partial denoise keeps the head of the step it
    runs.
    """
    if not 0.0 <= denoising_start <= 1.0 or not 0.0 <= denoising_end <= 1.0:
        raise ValueError(
            f"denoising_start and denoising_end must be within [0, 1], got {denoising_start}, {denoising_end}."
        )
    return range(round(denoising_start * NUM_STEPS), round(denoising_end * NUM_STEPS))


def noise_to_step(clean: torch.Tensor, noise: torch.Tensor, sigmas: torch.Tensor, step: int) -> torch.Tensor:
    """Noise a clean latent to the level the sampler is at before ``step``: ``sigma * noise + (1 - sigma) * clean``.

    Step 0 has sigma 1 and returns the noise itself, so a text-to-image run needs no call.
    """
    sigma = sigmas[step].to(device=noise.device, dtype=torch.float32)
    return sigma * noise.to(torch.float32) + (1.0 - sigma) * clean.to(device=noise.device, dtype=torch.float32)


def euler_step(sample: torch.Tensor, velocity: torch.Tensor, sigmas: torch.Tensor, step: int) -> torch.Tensor:
    """One Euler step in the velocity form: ``x + (sigma_i - sigma_{i+1}) * v``, evaluated in float32.

    The distilled heads were trained with this form; the blend form differs in the last bit, which the bfloat16
    transformer amplifies into a visibly different image.
    """
    sigma = sigmas[step].to(device=sample.device, dtype=torch.float32)
    sigma_next = sigmas[step + 1].to(device=sample.device, dtype=torch.float32)
    result = sample.to(torch.float32) + (sigma - sigma_next) * velocity.to(torch.float32)
    return result.to(dtype=sample.dtype)


def noise_reference(reference_latents: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Noise a normalized reference latent to ``t = 0.999``: ``t * x0 + (1 - t) * noise`` in float32.

    ``t`` goes in as a float32 tensor so ``1 - t`` is evaluated in float32, as the released model mixes it.
    """
    t = torch.tensor(REFERENCE_T).to(device=reference_latents.device, dtype=torch.float32)
    return t * reference_latents.to(torch.float32) + (1.0 - t) * noise.to(torch.float32)


def build_row_timestep_plan(
    timesteps: torch.Tensor,
    num_text_rows: int,
    num_reference_rows: int,
    num_target_rows: int,
    device: torch.device | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """One ``(timestep, timestep_indices)`` pair per step for the transformer's per-row timestep conditioning.

    Text and target rows carry the step's timestep, reference rows ``t = 0.999`` at every step. The pair is the
    sorted distinct timesteps of the sequence and every row's index into them.
    """
    sequence_length = num_text_rows + num_reference_rows + num_target_rows
    reference_rows = slice(num_text_rows, num_text_rows + num_reference_rows)
    plan = []
    for timestep in timesteps:
        row_timesteps = torch.full((sequence_length,), float(timestep), dtype=torch.float32)
        row_timesteps[reference_rows] = REFERENCE_T
        unique_timesteps, timestep_indices = torch.unique(row_timesteps, sorted=True, return_inverse=True)
        plan.append((unique_timesteps.to(device), timestep_indices.to(device)))
    return plan
