"""The SD3 denoise node, run against stand-ins for the transformer and the context."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

from invokeai.app.invocations.fields import LatentsField, SD3ConditioningField
from invokeai.app.invocations.model import ModelIdentifierField, TransformerField
from invokeai.app.invocations.sd3.sd3_denoise import SD3DenoiseInvocation
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, SD3ConditioningInfo

DENOISE = "invokeai.app.invocations.sd3.sd3_denoise"


class _Transformer(torch.nn.Module):
    config = SimpleNamespace(in_channels=16, joint_attention_dim=8, patch_size=2)

    def __init__(self) -> None:
        super().__init__()
        self.timesteps: list[float] = []

    def forward(
        self, *, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor, **_kwargs
    ) -> tuple[torch.Tensor]:
        self.timesteps.append(timestep[0].item())
        # Zero for the negative row, one for the positive row: the guided prediction is then the CFG scale itself.
        positive = (encoder_hidden_states.flatten(1).amax(1) > 0).to(hidden_states.dtype)
        return (torch.ones_like(hidden_states) * positive.view(-1, 1, 1, 1),)


class _TransformerInfo:
    def __init__(self, events: list[str] | None = None) -> None:
        self.model = _Transformer()
        self.events = events if events is not None else []

    @contextmanager
    def model_on_device(self, **_kwargs):
        self.events.append("lock")
        yield ({}, self.model)
        self.events.append("unlock")


def _conditioning(fill: float = 0.0) -> ConditioningFieldData:
    info = SD3ConditioningInfo(
        clip_l_pooled_embeds=torch.zeros(1, 4),
        clip_l_embeds=torch.zeros(1, 2, 4),
        clip_g_pooled_embeds=torch.zeros(1, 4),
        clip_g_embeds=torch.zeros(1, 2, 4),
        t5_embeds=torch.full((1, 3, 8), fill),
    )
    return ConditioningFieldData(conditionings=[info])


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{DENOISE}.TorchDevice.choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(f"{DENOISE}.TorchDevice.choose_torch_dtype", lambda: torch.float32)
    monkeypatch.setattr(f"{DENOISE}.SD3Transformer2DModel", _Transformer)


def _context(transformer_info: _TransformerInfo, model_path: Path, **namespaces: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        models=SimpleNamespace(
            load=lambda _identifier: transformer_info,
            get_config=lambda _identifier: SimpleNamespace(path=str(model_path)),
            get_absolute_path=lambda config: Path(config.path),
        ),
        conditioning=SimpleNamespace(load=lambda name: _conditioning(1.0 if name == "pos" else 0.0)),
        util=SimpleNamespace(sd_step_callback=lambda *_args: transformer_info.events.append("preview")),
        **namespaces,
    )


def _invocation(**fields) -> SD3DenoiseInvocation:
    model = ModelIdentifierField(key="m", hash="h", name="m", base=BaseModelType.StableDiffusion3, type=ModelType.Main)
    defaults = {
        "transformer": TransformerField(transformer=model, loras=[]),
        "positive_conditioning": SD3ConditioningField(conditioning_name="pos"),
        "negative_conditioning": SD3ConditioningField(conditioning_name="neg"),
        "latents": None,
        "noise": None,
        "denoise_mask": None,
        "denoising_start": 0.0,
        "denoising_end": 1.0,
        "cfg_scale": 3.5,
        "width": 64,
        "height": 64,
        "steps": 3,
        "seed": 0,
    }
    return SD3DenoiseInvocation.model_construct(**(defaults | fields))


def test_every_preview_is_sent_while_the_transformer_is_locked(tmp_path: Path) -> None:
    """A Tiny AutoEncoder preview places its TAE next to the locked model; before the lock there is none to fit."""
    events: list[str] = []
    context = _context(_TransformerInfo(events), tmp_path / "sd3.gguf")

    _invocation()._run_diffusion(context)  # type: ignore[arg-type]

    assert events == ["lock", "preview", "preview", "preview", "preview", "unlock"]


# Stability's SD3.5 sampling at shift 3.0 and 4 steps: timesteps from 1000 to the shifted first training timestep,
# evenly spaced, each shifted by `3t / (1 + 2t)`.
SHIFTED_4_STEPS = [1000.0, 857.69, 602.15, 8.93]


def test_a_transformer_without_a_scheduler_config_samples_with_the_sd35_shift(tmp_path: Path) -> None:
    """A GGUF build carries no scheduler, so it gets the shift every SD3 release ships."""
    transformer_info = _TransformerInfo()

    _invocation(steps=4)._run_diffusion(_context(transformer_info, tmp_path / "sd3.5_large_turbo-Q4_0.gguf"))  # type: ignore[arg-type]

    assert transformer_info.model.timesteps == pytest.approx(SHIFTED_4_STEPS, abs=0.01)


def test_a_diffusers_model_samples_with_its_own_scheduler_config(tmp_path: Path) -> None:
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 1.0})
    )
    transformer_info = _TransformerInfo()

    _invocation(steps=4)._run_diffusion(_context(transformer_info, tmp_path))  # type: ignore[arg-type]

    assert transformer_info.model.timesteps == pytest.approx([1000.0, 667.0, 334.0, 1.0], abs=0.01)


def test_image_to_image_starts_at_the_noise_level_denoising_start_names(tmp_path: Path) -> None:
    """The shifted schedule is clipped, not the unshifted one: a pass at denoising_start 0.3 starts at sigma 0.7 and
    keeps the shifted steps below it."""
    transformer_info = _TransformerInfo()
    tensors = {"init": torch.ones(1, 16, 8, 8), "noise": torch.full((1, 16, 8, 8), 10.0)}
    context = _context(transformer_info, tmp_path / "sd3.gguf", tensors=SimpleNamespace(load=tensors.__getitem__))
    invocation = _invocation(
        steps=4,
        cfg_scale=0.0,
        denoising_start=0.3,
        latents=LatentsField(latents_name="init"),
        noise=LatentsField(latents_name="noise"),
    )

    result = invocation._run_diffusion(context)  # type: ignore[arg-type]

    assert transformer_info.model.timesteps == pytest.approx([700.0, *SHIFTED_4_STEPS[2:]], abs=0.01)
    # Guidance 0 keeps the stand-in's velocity at zero, so the result is the input as noised for the first step.
    assert torch.allclose(result, torch.full((1, 16, 8, 8), 0.7 * 10.0 + 0.3 * 1.0))


def _write_scheduler_config(model_dir: Path, **config) -> None:
    (model_dir / "scheduler").mkdir()
    (model_dir / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler"} | config)
    )


def _write_scheduler_config(model_dir: Path, **config) -> None:
    (model_dir / "scheduler").mkdir()
    (model_dir / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler"} | config)
    )


def test_a_diffusers_folder_with_shift_3_samples_the_sd35_schedule(tmp_path: Path) -> None:
    _write_scheduler_config(tmp_path, num_train_timesteps=1000, shift=3.0)
    transformer_info = _TransformerInfo()

    _invocation(steps=4)._run_diffusion(_context(transformer_info, tmp_path))  # type: ignore[arg-type]

    assert transformer_info.model.timesteps == pytest.approx(SHIFTED_4_STEPS, abs=0.01)


def test_the_transformer_timestep_scales_by_the_schedulers_num_train_timesteps(tmp_path: Path) -> None:
    _write_scheduler_config(tmp_path, num_train_timesteps=500, shift=1.0)
    transformer_info = _TransformerInfo()

    _invocation(steps=4)._run_diffusion(_context(transformer_info, tmp_path))  # type: ignore[arg-type]

    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=500, shift=1.0)
    scheduler.set_timesteps(4)
    assert transformer_info.model.timesteps == pytest.approx(scheduler.timesteps.tolist(), abs=0.01)
    assert transformer_info.model.timesteps[0] == pytest.approx(500.0)


DYNAMIC_SHIFT_CONFIG = {
    "num_train_timesteps": 1000,
    "use_dynamic_shifting": True,
    "base_image_seq_len": 64,
    "max_image_seq_len": 1024,
    "base_shift": 0.4,
    "max_shift": 0.9,
}


def _dynamic_timesteps(mu: float, steps: int) -> list[float]:
    """The exponential time shift `e^mu / (e^mu + 1/s - 1)` of sigmas evenly spaced from 1 to 1/1000."""
    sigmas = [1.0 + (0.001 - 1.0) * i / (steps - 1) for i in range(steps)]
    return [1000.0 * math.exp(mu) / (math.exp(mu) + 1 / s - 1) for s in sigmas]


@pytest.mark.parametrize(
    ("width", "height", "mu"),
    [
        # 256x384 px -> 32x48 latent -> 16x24 = 384 tokens, on the line from (64, 0.4) to (1024, 0.9).
        (256, 384, 0.4 + (384 - 64) / (1024 - 64) * (0.9 - 0.4)),
        # 1536x1536 px -> 96x96 = 9216 tokens, past the largest image size: held at max_shift.
        (1536, 1536, 0.9),
    ],
)
def test_dynamic_shifting_takes_mu_from_the_token_count_held_at_the_largest_size(
    tmp_path: Path, width: int, height: int, mu: float
) -> None:
    _write_scheduler_config(tmp_path, **DYNAMIC_SHIFT_CONFIG)
    transformer_info = _TransformerInfo()

    _invocation(steps=4, width=width, height=height)._run_diffusion(_context(transformer_info, tmp_path))  # type: ignore[arg-type]

    assert transformer_info.model.timesteps == pytest.approx(_dynamic_timesteps(mu, 4)[:4], abs=0.01)


def _step_scales(
    tmp_path: Path, steps: int, cfg_scale: list[float], start: float = 0.0, end: float = 1.0, shift: float = 1.0
) -> list[float]:
    """The CFG scale each step applied, read back from how far it moved the latents.

    The stand-in transformer predicts 0 for the negative prompt and 1 for the positive one, so a step moves every
    latent by `(t_prev - t_curr) * scale`.
    """
    _write_scheduler_config(tmp_path, num_train_timesteps=1000, shift=shift)
    transformer_info = _TransformerInfo()
    means: list[float] = []
    context = _context(
        transformer_info,
        tmp_path,
        tensors=SimpleNamespace(load=lambda _name: torch.zeros(1, 16, 8, 8)),
    )
    context.util.sd_step_callback = lambda state, *_args: means.append(state.latents.mean().item())
    invocation = _invocation(
        steps=steps,
        cfg_scale=cfg_scale,
        denoising_start=start,
        denoising_end=end,
        latents=LatentsField(latents_name="init") if start > 0 else None,
    )

    invocation._run_diffusion(context)  # type: ignore[arg-type]

    sigmas = [t / 1000 for t in transformer_info.model.timesteps] + [1.0 - end]
    return [
        (after - before) / (t_prev - t_curr)
        for before, after, t_curr, t_prev in zip(means[:-1], means[1:], sigmas[:-1], sigmas[1:], strict=True)
    ]


# With shift 1.0 and 6 steps the sigmas fall evenly from 1 to 0.001, then 0: 0.8002, 0.6004, 0.4006, 0.2008 between.
PER_STEP = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0.0, 1.0, PER_STEP),
        # Starts inside the second step: runs steps 2..6 of the configured ones.
        (0.3, 1.0, PER_STEP[1:]),
        # A split chain: the third step straddles the 0.5 boundary, so both nodes run it, each with its value.
        (0.0, 0.5, PER_STEP[:3]),
        (0.5, 1.0, PER_STEP[2:]),
    ],
)
def test_a_per_step_cfg_list_gives_each_run_the_values_of_its_own_steps(
    tmp_path: Path, start: float, end: float, expected: list[float]
) -> None:
    assert _step_scales(tmp_path, 6, PER_STEP, start, end) == pytest.approx(expected, rel=1e-3)


def test_a_cfg_list_with_one_value_per_step_that_runs_is_used_as_given(tmp_path: Path) -> None:
    # Shift 3 runs 4 of 6 steps from 0.3 (sigma 0.7, 0.667, 0.429, 0.003); the linear schedule ran 5.
    assert _step_scales(tmp_path, 6, [9.0, 8.0, 7.0, 6.0], start=0.3, shift=3.0) == pytest.approx(
        [9.0, 8.0, 7.0, 6.0], rel=1e-3
    )


def test_a_legacy_list_whose_length_matches_the_steps_that_run_is_still_mapped_by_noise_level(
    tmp_path: Path,
) -> None:
    """4 steps from 0.3 ran 3 linear steps starting at sigma 0.7, 0.5, 0.25; shifted by 3 they start at 0.7, 0.602,
    0.009. The lengths coincide, but the second step now starts at the noise level the first old step covered."""
    assert _step_scales(tmp_path, 4, [10.0, 20.0, 30.0], start=0.3, shift=3.0) == pytest.approx(
        [10.0, 10.0, 30.0], rel=1e-3
    )


def test_a_cfg_list_sized_for_the_old_linear_schedule_is_mapped_by_noise_level(tmp_path: Path) -> None:
    """30 steps from denoising_start 0.3 ran 21 steps on the old linear schedule (sigma 0.7, then 20/30 .. 1/30) and
    run 14 on the shifted one. Each step that runs takes the value of the old step covering the sigma it starts at."""
    legacy_starts = [0.7] + [k / 30 for k in range(20, 0, -1)]
    values = [float(i + 1) for i in range(len(legacy_starts))]
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    scheduler.set_timesteps(30)
    shifted = [t / 1000 for t in scheduler.timesteps.tolist()]
    starts = [0.7] + [s for s in shifted if s < 0.7 - 1e-6]
    expected = [max(v for v, ls in zip(values, legacy_starts, strict=True) if ls >= s - 1e-6) for s in starts]

    assert len(values) == 21
    assert len(set(expected)) > 1
    assert _step_scales(tmp_path, 30, values, start=0.3, shift=3.0) == pytest.approx(expected, rel=1e-3)


def test_a_cfg_list_of_another_length_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cfg_scale list has 4 values but this node runs 5 of 6 steps"):
        _step_scales(tmp_path, 6, [1.0, 2.0, 3.0, 4.0], start=0.3)
