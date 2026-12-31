"""PNDM keeps its warm-up repeat when a denoise starts partway (img2img, inpainting, the SDXL refiner).

The scheduler counts its own calls, so without the repeat every call after the warm-up runs one step off.
"""

import pytest
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_pndm import PNDMScheduler

from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation

# The SD1.5 / SDXL scheduler configuration.
CONFIG = {
    "num_train_timesteps": 1000,
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "steps_offset": 1,
    "set_alpha_to_one": False,
}


def _init(scheduler, steps: int, start: float, end: float = 1.0):
    return DenoiseLatentsInvocation.init_scheduler(
        scheduler, device=torch.device("cpu"), steps=steps, denoising_start=start, denoising_end=end, seed=0
    )


def _denoise_with_exact_noise_prediction(scheduler, steps: int, start: float) -> torch.Tensor:
    """Denoise with a model that returns the true noise: an aligned scheduler gets the clean latents back."""
    init = _init(scheduler, steps, start)
    generator = torch.Generator().manual_seed(0)
    clean = torch.randn((1, 4, 8, 8), generator=generator)
    noise = torch.randn((1, 4, 8, 8), generator=generator)
    latents = scheduler.add_noise(clean, noise, init.init_timestep)
    for t in init.timesteps:
        latents = scheduler.step(noise, t, latents).prev_sample
    return latents


@pytest.mark.parametrize("steps", [10, 30])
@pytest.mark.parametrize("start", [0.15, 0.3, 0.5, 0.7])
def test_partial_pndm_run_matches_ddim_with_an_exact_model(steps: int, start: float):
    pndm = _denoise_with_exact_noise_prediction(PNDMScheduler(**CONFIG, skip_prk_steps=True), steps, start)
    ddim = _denoise_with_exact_noise_prediction(DDIMScheduler(**CONFIG, clip_sample=False), steps, start)
    torch.testing.assert_close(pndm, ddim, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    "start, end, expected, start_index",
    [
        (0.0, 1.0, [901, 801, 801, 701, 601, 501, 401, 301, 201, 101, 1], 0),
        (0.1, 1.0, [801, 701, 701, 601, 501, 401, 301, 201, 101, 1], 1),
        (0.3, 1.0, [601, 501, 501, 401, 301, 201, 101, 1], 3),
    ],
)
def test_partial_pndm_timesteps_repeat_the_second_entry(start, end, expected, start_index):
    init = _init(PNDMScheduler(**CONFIG, skip_prk_steps=True), 10, start, end)
    assert init.timesteps.tolist() == expected
    assert init.start_step_index == start_index
    assert init.start_step_index + len(init.timesteps) == init.full_timestep_count
    assert init.init_timestep.tolist() == expected[:1]


@pytest.mark.parametrize(
    "start, end, expected, start_index",
    [
        (0.0, 0.6, [901, 801, 801, 701, 601, 501, 401], 0),
        (0.3, 0.6, [601, 501, 501, 401], 3),
        # Starts on the repeated entry and ends right after it.
        (0.15, 0.25, [801], 2),
        (0.85, 1.0, [101, 1, 1], 8),
    ],
)
def test_partial_pndm_timesteps_that_end_early_or_start_late(start, end, expected, start_index):
    init = _init(PNDMScheduler(**CONFIG, skip_prk_steps=True), 10, start, end)
    assert init.timesteps.tolist() == expected
    assert init.start_step_index == start_index


def test_prk_schedule_is_left_alone():
    scheduler = PNDMScheduler(**CONFIG, skip_prk_steps=False)
    init = _init(scheduler, 10, 0.0)
    assert init.timesteps.tolist() == scheduler.timesteps.tolist()

    partial = _init(scheduler, 10, 0.5)
    assert partial.timesteps.tolist() == scheduler.timesteps.tolist()[partial.start_step_index :]
