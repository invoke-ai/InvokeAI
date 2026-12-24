"""The Ideogram 4.6 sampling schedule.

Ideogram's flow time runs 0 = noise to 1 = clean data; InvokeAI's sigma is ``1 - t`` (1 = noise). Everything here
is in sigma, which is what the denoise node clips with ``denoising_start`` / ``denoising_end``.
"""

from __future__ import annotations

import math

import torch

from invokeai.backend.flux.sampling_utils import clip_timestep_schedule_fractional

# `Ideogram46Pipeline`'s config defaults (they are pipeline config, not user settings).
MU = 1.25
STD = 2.25
ALPHA = 0.25
DEFAULT_STEPS = 12

LOGSNR_MIN = -15.0
LOGSNR_MAX = 18.0


def resolution_aware_mu(height: int, width: int, base_mu: float = MU, alpha: float = ALPHA) -> float:
    """The schedule mean at this resolution: shifted by ``alpha * log(pixels / 512^2)``."""
    return base_mu + alpha * math.log(height * width / (512 * 512))


def logit_normal_sigmas(num_steps: int, mu: float, std: float = STD) -> list[float]:
    """The ``num_steps + 1`` sigmas of one Euler pass, decreasing, ending in the terminal 0.

    ``Ideogram46Pipeline`` builds ``num_steps`` sigmas from the logit-normal quantiles and lets the scheduler append the
    zero; this is that list with the zero in place.
    """
    intervals = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mu + std * torch.special.ndtri(intervals))
    t_min = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN))
    sigmas = (1.0 - t.clamp(t_min, t_max)).flip(0)[:-1].to(torch.float32)
    return [*sigmas.tolist(), 0.0]


def ideogram46_sigmas(
    num_steps: int, height: int, width: int, denoising_start: float = 0.0, denoising_end: float = 1.0
) -> list[float]:
    """The sigmas to step through, clipped to the ``[denoising_start, denoising_end]`` window.

    The whole schedule is built first and the window cut out of it, so ``denoising_start`` and ``denoising_end`` are on one
    scale: a pass that ends at ``x`` stops at the sigma a later pass starting at ``x`` begins at. (Chaining two passes
    also needs the second not to add noise to its input: ``add_noise`` off on ``ideogram46_denoise``.) The full window is
    returned untouched; clipping would pin the first sigma to exactly 1.0, where the pipeline starts at the schedule's
    own ``1 - t_min``.
    """
    sigmas = logit_normal_sigmas(num_steps, resolution_aware_mu(height, width))
    if denoising_start <= 0.0 and denoising_end >= 1.0:
        return sigmas
    # The schedule's first sigma sits just under 1.0, so a window starting at 0 is cut from a copy that starts at 1.0
    # and keeps the real first sigma.
    clipped = clip_timestep_schedule_fractional([1.0, *sigmas[1:]], denoising_start, denoising_end)
    if denoising_start <= 0.0:
        clipped[0] = sigmas[0]
    return clipped
