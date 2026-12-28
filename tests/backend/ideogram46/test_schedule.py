"""The sampling schedule against `Ideogram46Pipeline`'s own helpers, and the denoising window onto it."""

import math

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import _logit_normal_sigmas, _resolution_aware_mu

from invokeai.backend.ideogram46.schedule import (
    ALPHA,
    MU,
    STD,
    ideogram46_sigmas,
    logit_normal_sigmas,
    resolution_aware_mu,
)


@pytest.mark.parametrize(("height", "width"), [(512, 512), (1024, 1024), (2048, 2048), (768, 1536), (256, 4096)])
def test_the_mean_follows_the_pipeline_at_every_resolution(height: int, width: int) -> None:
    assert resolution_aware_mu(height, width) == _resolution_aware_mu(height, width, base_mu=MU, alpha=ALPHA)


@pytest.mark.parametrize("steps", [1, 4, 12, 50])
@pytest.mark.parametrize("mu", [-1.0, 0.0, 1.25, 1.6])
def test_the_sigmas_are_the_pipelines_with_the_scheduler_terminal_zero(steps: int, mu: float) -> None:
    ours = logit_normal_sigmas(steps, mu, std=STD)
    reference = _logit_normal_sigmas(steps, mu, std=STD)

    assert len(ours) == steps + 1
    assert ours[-1] == 0.0
    assert ours[:-1] == pytest.approx(reference.tolist(), abs=0, rel=0)


def test_the_scheduler_steps_the_list_this_node_steps() -> None:
    """The pipeline hands `_logit_normal_sigmas` to `FlowMatchEulerDiscreteScheduler`, which appends the terminal 0 and
    scales to timesteps; the node's own list must be the scheduler's `sigmas`."""
    scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0)
    mu = resolution_aware_mu(1024, 1024)
    scheduler.set_timesteps(sigmas=_logit_normal_sigmas(12, mu, std=STD).tolist())

    assert ideogram46_sigmas(12, 1024, 1024) == pytest.approx(scheduler.sigmas.tolist(), abs=1e-7)
    assert (1000 * torch.tensor(ideogram46_sigmas(12, 1024, 1024)[:-1])).tolist() == pytest.approx(
        scheduler.timesteps.tolist(), abs=1e-3
    )


def test_the_full_window_is_not_clipped() -> None:
    """Clipping pins the first sigma to exactly 1.0; the pipeline starts at the schedule's own 1 - t_min."""
    sigmas = ideogram46_sigmas(12, 1024, 1024)

    assert sigmas[0] < 1.0
    assert sigmas[0] == pytest.approx(1.0 - 1.0 / (1.0 + math.exp(0.5 * 18.0)), abs=1e-6)


@pytest.mark.parametrize("start", [0.2, 0.5, 0.8])
def test_denoising_start_begins_at_that_sigma_and_keeps_the_schedule_after_it(start: int) -> None:
    """InvokeAI's `denoising_start = s` means "begin where a full run is `1 - s` noisy", on the schedule's own sigma
    scale: Ideogram's flow time is the complement (0 = noise), so the first step's time is exactly `s`."""
    full = ideogram46_sigmas(12, 1024, 1024)
    clipped = ideogram46_sigmas(12, 1024, 1024, denoising_start=start)

    assert clipped[0] == pytest.approx(1.0 - start)
    assert clipped[-1] == 0.0
    assert clipped[1:] == full[len(full) - len(clipped) + 1 :]
    assert all(a > b for a, b in zip(clipped, clipped[1:], strict=False))


def test_denoising_end_stops_at_that_sigma() -> None:
    clipped = ideogram46_sigmas(12, 1024, 1024, denoising_start=0.0, denoising_end=0.6)

    assert clipped[-1] == pytest.approx(0.4)
    assert clipped[:-1] == ideogram46_sigmas(12, 1024, 1024)[: len(clipped) - 1]


def test_a_pass_that_ends_where_the_next_starts_covers_the_schedule_once() -> None:
    first = ideogram46_sigmas(12, 1024, 1024, denoising_end=0.5)
    second = ideogram46_sigmas(12, 1024, 1024, denoising_start=0.5)

    assert first[-1] == pytest.approx(second[0])
