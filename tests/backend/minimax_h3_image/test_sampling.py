import pytest
import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence

from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, NUM_STEPS, PATCH_SIZE, REFERENCE_T, SAMPLE_SIGMAS
from invokeai.backend.minimax_h3_image.sampling import (
    build_row_timestep_plan,
    build_schedule,
    euler_step,
    noise_reference,
    noise_to_step,
    step_range,
)


def _reference_scheduler() -> MiniMaxH3Scheduler:
    """The scheduler configured as the released pipeline runs it, set to the reference's sampling grid."""
    scheduler = MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity")
    # MiniMaxH3ImageSetTimestepsStep: every sigma goes through its float32 timestep and back.
    timesteps = torch.tensor([1.0 - sigma for sigma in SAMPLE_SIGMAS[:-1]], dtype=torch.float32)
    scheduler.set_timesteps(sigmas=torch.cat([1.0 - timesteps, torch.zeros(1)]))
    return scheduler


def test_schedule_equals_the_diffusers_scheduler_grid():
    scheduler = _reference_scheduler()
    timesteps, sigmas = build_schedule()

    assert timesteps.dtype == sigmas.dtype == torch.float32
    assert torch.equal(sigmas, scheduler.sigmas)
    assert torch.equal(timesteps, scheduler.timesteps)
    assert len(timesteps) == NUM_STEPS == 6


def test_euler_step_equals_the_scheduler_step_at_every_step():
    scheduler = _reference_scheduler()
    timesteps, sigmas = build_schedule()
    generator = torch.Generator().manual_seed(0)
    for step in range(NUM_STEPS):
        sample = torch.randn(40, 96, generator=generator)
        velocity = torch.randn(40, 96, generator=generator)
        expected = scheduler.step(velocity, scheduler.timesteps[step], sample, return_dict=False)[0]
        assert torch.equal(euler_step(sample, velocity, sigmas, step), expected)
        scheduler._step_index = None


def test_euler_step_reads_a_half_precision_velocity_in_float32():
    _, sigmas = build_schedule()
    sample = torch.randn(8, 96)
    velocity = torch.randn(8, 96, dtype=torch.bfloat16)
    expected = sample + (sigmas[2] - sigmas[3]) * velocity.float()
    assert torch.equal(euler_step(sample, velocity, sigmas, 2), expected)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0.0, 1.0, [0, 1, 2, 3, 4, 5]),
        (0.5, 1.0, [3, 4, 5]),
        (0.0, 0.5, [0, 1, 2]),
        (0.25, 0.75, [2, 3]),  # 1.5 and 4.5 round half to even
        (0.2, 0.9, [1, 2, 3, 4]),
        (0.6, 0.6, []),
        (0.9, 0.3, []),
        (1.0, 1.0, []),
    ],
)
def test_step_range_rounds_the_fractions_to_absolute_step_indices(start, end, expected):
    assert list(step_range(start, end)) == expected


@pytest.mark.parametrize("start, end", [(-0.1, 1.0), (0.0, 1.1)])
def test_step_range_rejects_fractions_outside_the_unit_interval(start, end):
    with pytest.raises(ValueError):
        step_range(start, end)


def test_noise_to_step_blends_at_the_sigma_of_the_start_step():
    _, sigmas = build_schedule()
    clean, noise = torch.randn(2, 3, 4), torch.randn(2, 3, 4)

    assert torch.equal(noise_to_step(clean, noise, sigmas, 0), noise)
    midway = noise_to_step(clean, noise, sigmas, 3)
    assert torch.allclose(midway, 0.75 * noise + 0.25 * clean, atol=1e-6)
    # Past the last grid point (sigma 0) nothing of the noise is left.
    assert torch.equal(noise_to_step(clean, noise, sigmas, 6), clean)


def test_reference_noising_equals_the_scheduler_scale_noise():
    scheduler = _reference_scheduler()
    reference, noise = torch.randn(1, 24, 6, 8), torch.randn(1, 24, 6, 8)

    expected = scheduler.scale_noise(reference, torch.tensor(REFERENCE_T), noise)

    assert torch.equal(noise_reference(reference, noise), expected)


@pytest.mark.parametrize("reference_grids", [[], [(4, 6)], [(4, 6), (8, 2), (6, 6)]])
def test_row_timestep_plan_equals_the_reference_plan(reference_grids):
    num_text_rows, latent_h, latent_w = 7, 6, 8
    _, _, image_indices, text_indices, num_reference_rows = build_image_packed_sequence(
        torch.ones(num_text_rows, dtype=torch.long), reference_grids, latent_h, latent_w, PATCH_SIZE, IMAGE_TAG
    )
    timesteps, _ = build_schedule()

    # MiniMaxH3ImageSetTimestepsStep.__call__, per step.
    sequence_length = int(image_indices.numel() + text_indices.numel())
    expected = []
    for timestep in timesteps:
        row_timesteps = torch.full((sequence_length,), float(timestep), dtype=torch.float32)
        row_timesteps[image_indices[:num_reference_rows]] = 0.999
        expected.append(torch.unique(row_timesteps, sorted=True, return_inverse=True))

    plan = build_row_timestep_plan(
        timesteps, num_text_rows, num_reference_rows, (latent_h // 2) * (latent_w // 2), device=torch.device("cpu")
    )

    assert len(plan) == NUM_STEPS
    for (unique, indices), (expected_unique, expected_indices) in zip(plan, expected, strict=True):
        assert torch.equal(unique, expected_unique)
        assert torch.equal(indices, expected_indices)
    # Reference rows sit at 0.999 and everything else at the step's timestep.
    unique, indices = plan[0]
    assert (unique.numel() == 2) == bool(reference_grids)
