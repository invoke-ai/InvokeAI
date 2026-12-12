"""Z-Image's Heun and LCM schedulers run the node's shifted, clipped schedule.

Heun and LCM used to rebuild their own schedule from the step count with a shift of 1.0: they ran linear sigmas
instead of the shifted ones, started img2img at sigma 1.0 whatever the img2img blend used, ignored
`denoising_end`, and Heun's progress stopped one step short of the end.

These tests drive the real `_run_diffusion` through the denoising loop with a stand-in transformer.
The node's own manual Euler path is the reference for the schedule: it steps the clipped sigmas
directly, so Heun has to evaluate the same sigmas in Diffusers' Heun layout.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.app.invocations.z_image.z_image_denoise import ZImageDenoiseInvocation
from invokeai.app.util.step_callback import calc_percentage
from invokeai.backend.flux.schedulers import ZIMAGE_SCHEDULER_MAP
from invokeai.backend.model_manager.taxonomy import ModelFormat

SIZE = 128  # a 16x16 latent
STEPS = 8
VELOCITY = 0.25


class _ConstantVelocityTransformer(torch.nn.Module):
    """Predicts a constant velocity and records each evaluation's sigma and sample level.

    With a constant velocity every flow-matching solver moves the sample by exactly
    (sigma_end - sigma_start) * velocity, so the result shows where the schedule ended.
    """

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.sigmas: list[float] = []
        self.sample_levels: list[float] = []

    def forward(self, x: list[torch.Tensor], t: torch.Tensor, cap_feats: list[torch.Tensor]):
        del cap_feats
        # The model's t runs from 0 (noise) to 1 (clean); the node negates the prediction.
        self.sigmas.append(1.0 - float(t[0]))
        self.sample_levels.append(float(torch.stack(x).mean()))
        return ([torch.full_like(sample, -VELOCITY) for sample in x],)


def _drive(scheduler: str, denoising_start: float = 0.0, denoising_end: float = 1.0, shift: float | None = None):
    """Run the node with zero init latents and unit noise, so a blended sample's value is its sigma."""
    transformer = _ConstantVelocityTransformer()
    transformer_info = MagicMock(model=transformer)
    transformer_info.model_on_device.return_value = nullcontext((None, transformer))

    context = MagicMock()
    context.models.load.return_value = transformer_info
    context.models.get_config.return_value = SimpleNamespace(format=ModelFormat.Diffusers)
    context.tensors.load.return_value = torch.zeros(1, 16, SIZE // 8, SIZE // 8)

    node = ZImageDenoiseInvocation.model_construct(
        id="test",
        latents=MagicMock(latents_name="latents") if denoising_start > 0 else None,
        add_noise=True,
        width=SIZE,
        height=SIZE,
        steps=STEPS,
        denoising_start=denoising_start,
        denoising_end=denoising_end,
        shift=shift,
        guidance_scale=1.0,
        positive_conditioning=SimpleNamespace(conditioning_name="positive", mask=None),
        negative_conditioning=None,
        transformer=MagicMock(transformer="transformer", loras=[]),
        control=None,
        denoise_mask=None,
        seed=0,
        scheduler=scheduler,
    )
    regional_extension = SimpleNamespace(
        regional_text_conditioning=SimpleNamespace(prompt_embeds=torch.zeros(4, 16)),
        regional_attn_mask=None,
    )
    callbacks = []

    with (
        patch(
            "invokeai.app.invocations.z_image.z_image_denoise.TorchDevice.choose_torch_device",
            return_value=torch.device("cpu"),
        ),
        patch(
            "invokeai.app.invocations.z_image.z_image_denoise.TorchDevice.choose_bfloat16_safe_dtype",
            return_value=torch.float32,
        ),
        patch(
            "invokeai.app.invocations.z_image.z_image_denoise.ZImageRegionalPromptingExtension.from_text_conditionings",
            return_value=regional_extension,
        ),
        patch.object(node, "_load_text_conditioning", return_value=[]),
        patch.object(node, "_prepare_noise_tensor", return_value=torch.ones(1, 16, SIZE // 8, SIZE // 8)),
        patch("invokeai.app.invocations.z_image.z_image_denoise.estimate_z_image_denoise_working_memory"),
        patch.object(node, "_build_step_callback", return_value=callbacks.append),
    ):
        result = node._run_diffusion(context)

    return transformer, result, callbacks


def _heun_layout(sigmas: list[float]) -> list[float]:
    """Diffusers' Heun evaluates the first sigma once and every later one twice."""
    return [sigmas[0]] + [sigma for sigma in sigmas[1:] for _ in range(2)]


@pytest.mark.parametrize(
    ("denoising_start", "denoising_end"),
    [
        pytest.param(0.0, 1.0, id="txt2img"),
        pytest.param(0.5, 1.0, id="img2img"),
        pytest.param(0.0, 0.5, id="partial"),
    ],
)
def test_heun_evaluates_the_sigmas_euler_steps(denoising_start: float, denoising_end: float):
    euler, _, _ = _drive("euler", denoising_start, denoising_end)
    heun, _, _ = _drive("heun", denoising_start, denoising_end)

    assert heun.sigmas == pytest.approx(_heun_layout(euler.sigmas), abs=1e-6)


def test_heun_img2img_starts_at_the_sigma_the_blend_used():
    heun, _, _ = _drive("heun", denoising_start=0.5)

    # Zero init latents and unit noise: the blended sample's value is the sigma it was blended at.
    assert heun.sigmas[0] == pytest.approx(heun.sample_levels[0], abs=1e-6)
    assert heun.sigmas[0] < 1.0


@pytest.mark.parametrize("scheduler", ["euler", "heun"])
def test_a_pass_ending_at_denoising_end_stops_where_the_continuing_pass_starts(scheduler: str):
    _, result, _ = _drive(scheduler, denoising_end=0.5)
    continuing, _, _ = _drive(scheduler, denoising_start=0.5)

    # From unit noise at sigma 1.0, a constant velocity leaves the sample at 1 + (sigma_end - 1) * v.
    end_sigma = 1.0 + (float(result.mean()) - 1.0) / VELOCITY
    assert end_sigma == pytest.approx(continuing.sample_levels[0], abs=1e-5)
    assert end_sigma > 0.0


@pytest.mark.skipif("lcm" not in ZIMAGE_SCHEDULER_MAP, reason="FlowMatchLCMScheduler unavailable")
@pytest.mark.parametrize(
    ("denoising_start", "denoising_end"),
    [
        pytest.param(0.0, 1.0, id="txt2img"),
        pytest.param(0.5, 1.0, id="img2img"),
        pytest.param(0.3, 1.0, id="img2img-low-strength"),
        pytest.param(0.0, 0.5, id="partial"),
    ],
)
def test_lcm_evaluates_the_sigmas_euler_steps(denoising_start: float, denoising_end: float):
    euler, _, _ = _drive("euler", denoising_start, denoising_end)
    lcm, _, callbacks = _drive("lcm", denoising_start, denoising_end)

    assert lcm.sigmas == pytest.approx(euler.sigmas, abs=1e-6)
    assert [callback.step for callback in callbacks] == list(range(1, len(euler.sigmas) + 1))


@pytest.mark.skipif("lcm" not in ZIMAGE_SCHEDULER_MAP, reason="FlowMatchLCMScheduler unavailable")
@pytest.mark.parametrize("denoising_end", [1.0, 0.5])
def test_lcm_ends_at_the_clipped_schedules_terminal_sigma(denoising_end: float):
    real = ZIMAGE_SCHEDULER_MAP["lcm"]
    made = []

    class _Recording(real):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            made.append(self)

    with patch.dict(ZIMAGE_SCHEDULER_MAP, {"lcm": _Recording}):
        _drive("lcm", denoising_end=denoising_end)

    # A pass ending at denoising_end stops where the continuing pass starts; a full pass ends at 0.
    expected = _drive("euler", denoising_start=denoising_end)[0].sample_levels[0] if denoising_end < 1.0 else 0.0
    (scheduler,) = made
    assert scheduler.sigmas[-1].item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.skipif("lcm" not in ZIMAGE_SCHEDULER_MAP, reason="FlowMatchLCMScheduler unavailable")
def test_lcm_img2img_starts_at_the_sigma_the_blend_used():
    lcm, _, _ = _drive("lcm", denoising_start=0.5)

    # Zero init latents and unit noise: the blended sample's value is the sigma it was blended at.
    assert lcm.sigmas[0] == pytest.approx(lcm.sample_levels[0], abs=1e-6)
    assert lcm.sigmas[0] < 1.0


def test_heun_progress_reaches_every_step():
    _, _, callbacks = _drive("heun")

    assert [callback.step for callback in callbacks] == list(range(1, STEPS + 1))
    assert [calc_percentage(callback) for callback in callbacks] == pytest.approx(
        [step / STEPS for step in range(1, STEPS + 1)]
    )


@pytest.mark.parametrize("scheduler", ["euler", "heun"])
@pytest.mark.parametrize("denoising_start", [0.0, 0.5])
def test_a_shift_of_zero_runs_the_auto_schedule(scheduler: str, denoising_start: float):
    # The workflow editor sends 0 for an optional float field left alone; that must read as unset, not as a shift.
    auto, auto_result, _ = _drive(scheduler, denoising_start, shift=None)
    zero, zero_result, _ = _drive(scheduler, denoising_start, shift=0.0)

    assert len(auto.sigmas) > 1
    assert zero.sigmas == auto.sigmas
    assert torch.equal(zero_result, auto_result)


def test_heun_rejects_a_shift_whose_sigmas_collapse_in_float32():
    # 1e-50 is positive, so it is a real shift, but every interior sigma rounds to 0 in float32 and Heun would
    # divide 0 by 0 across the repeated zero intervals.
    with pytest.raises(ValueError, match="collapse"):
        _drive("heun", shift=1e-50)


def test_a_tiny_shift_that_float32_still_resolves_runs_finite_in_heun():
    _, result, _ = _drive("heun", shift=1e-30)

    assert torch.isfinite(result).all()


def test_euler_steps_through_a_collapsed_schedule_unchanged():
    # Euler's zero-length intervals are no-ops, so the Heun-only guard must not reject it.
    _, result, _ = _drive("euler", shift=1e-50)

    assert torch.isfinite(result).all()
