"""Per-step CFG and adapter schedules follow the sampler's steps, not its UNet evaluations."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from diffusers import UNet2DConditionModel

from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation
from invokeai.app.invocations.sd.tiled_multi_diffusion_denoise_latents import TiledMultiDiffusionDenoiseLatents
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.stable_diffusion.denoise_context import DenoiseContext, DenoiseInputs
from invokeai.backend.stable_diffusion.diffusers_pipeline import T2IAdapterData
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import BasicConditioningInfo, TextConditioningData
from invokeai.backend.stable_diffusion.diffusion.custom_atttention import CustomAttnProcessor2_0
from invokeai.backend.stable_diffusion.diffusion_backend import StableDiffusionBackend
from invokeai.backend.stable_diffusion.extensions.t2i_adapter import T2IAdapterExt
from invokeai.backend.stable_diffusion.extensions_manager import ExtensionsManager
from invokeai.backend.stable_diffusion.multi_diffusion_pipeline import MultiDiffusionRegionConditioning
from invokeai.backend.stable_diffusion.schedulers.schedulers import SCHEDULER_MAP
from invokeai.backend.tiles.tiles import calc_tiles_min_overlap

STEPS = 4
RAMP = [5.0, 4.0, 3.0, 2.0]
CPU = torch.device("cpu")

# Sampler step of every UNet evaluation in a four-step run.
FIRST_ORDER = [0, 1, 2, 3]
SECOND_ORDER = [0, 0, 1, 1, 2, 2, 3]
# The first PLMS step has no history and takes two evaluations.
PLMS = [0, 0, 1, 2, 3]
EVALUATIONS = [
    ("euler", FIRST_ORDER),
    ("dpmpp_2m_k", FIRST_ORDER),
    ("heun", SECOND_ORDER),
    ("kdpm_2_a", SECOND_ORDER),
    ("dpmpp_sde", SECOND_ORDER),
    ("pndm", PLMS),
]


def _scheduler(name: str):
    scheduler_class, extra_config = SCHEDULER_MAP[name]
    config = {"beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear"}
    if name == "pndm":
        config["skip_prk_steps"] = True
    return scheduler_class(**config, **extra_config)


class Run:
    """A denoise run whose UNet predicts 0 for the negative prompt and 1 for the positive one.

    The combined prediction that reaches the scheduler is then the CFG scale of that evaluation.
    """

    def __init__(self, scheduler_name: str, cfg_scale: float | list[float], denoising_start: float = 0.0):
        self.cfg_scales: list[float] = []
        self.adapter_weights: list[float] = []

        self.unet = UNet2DConditionModel(
            block_out_channels=(32, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            layers_per_block=1,
            cross_attention_dim=8,
            attention_head_dim=4,
        )
        self.unet.forward = self._predict
        self.scheduler = _scheduler(scheduler_name)
        self.init = DenoiseLatentsInvocation.init_scheduler(
            self.scheduler, device=CPU, steps=STEPS, denoising_start=denoising_start, denoising_end=1.0, seed=0
        )
        prompt = BasicConditioningInfo(embeds=torch.zeros(1, 77, 8))
        self.conditioning = TextConditioningData(prompt, prompt, None, None, guidance_scale=cfg_scale)
        self.latents = torch.zeros(1, 4, 8, 8)
        self.noise = torch.randn(self.latents.shape, generator=torch.Generator().manual_seed(0))

    def _predict(self, sample, timestep, encoder_hidden_states, down_intrablock_additional_residuals=None, **kwargs):
        residuals = down_intrablock_additional_residuals
        self.adapter_weights.append(0.0 if residuals is None else residuals[0].max().item())
        negative, positive = sample.chunk(2)
        return SimpleNamespace(sample=torch.cat([torch.zeros_like(negative), torch.ones_like(positive)]))

    def _record_cfg_scales(self, scheduler):
        step = scheduler.step

        # `init_scheduler` has already read the signature of the real method.
        def record(model_output, *args, **kwargs):
            self.cfg_scales.append(model_output.mean().item())
            return step(model_output, *args, **kwargs)

        scheduler.step = record

    def pipeline(self, **adapter) -> "Run":
        self._record_cfg_scales(self.scheduler)
        adapter = {"begin_step_percent": 0.0, "end_step_percent": 1.0, "weight": 1.0, **adapter}
        adapter_data = [T2IAdapterData(adapter_state=[torch.ones(2, 32, 8, 8)], **adapter)]
        DenoiseLatentsInvocation.create_pipeline(self.unet, self.scheduler).latents_from_embeddings(
            latents=self.latents,
            scheduler_step_kwargs=self.init.scheduler_step_kwargs,
            conditioning_data=self.conditioning,
            noise=self.noise,
            seed=0,
            timesteps=self.init.timesteps,
            init_timestep=self.init.init_timestep,
            callback=lambda _: None,
            t2i_adapter_data=adapter_data,
        )
        return self

    def modular(self, **adapter) -> "Run":
        self._record_cfg_scales(self.scheduler)
        models = SimpleNamespace(get_config=lambda _: SimpleNamespace(base=BaseModelType.StableDiffusion1))
        adapter = {"begin_step_percent": 0.0, "end_step_percent": 1.0, "weight": 1.0, **adapter}
        extension = T2IAdapterExt(
            node_context=SimpleNamespace(models=models),
            model_id=SimpleNamespace(key="adapter"),
            image=None,
            resize_mode="just_resize",
            **adapter,
        )
        extension._adapter_state = [torch.ones(1, 32, 8, 8)]
        extensions = ExtensionsManager()
        extensions.add_extension(extension)
        with ExitStack() as exit_stack:
            context = DenoiseContext(
                dtype=torch.float32,
                device=CPU,
                exit_stack=exit_stack,
                inputs=DenoiseInputs(
                    orig_latents=self.latents,
                    scheduler_step_kwargs=self.init.scheduler_step_kwargs,
                    conditioning_data=self.conditioning,
                    noise=self.noise,
                    seed=0,
                    timesteps=self.init.timesteps,
                    init_timestep=self.init.init_timestep,
                    attention_processor_cls=CustomAttnProcessor2_0,
                ),
                scheduler=self.scheduler,
                unet=self.unet,
            )
            StableDiffusionBackend(self.unet, self.scheduler).latents_from_embeddings(context, extensions)
        return self


@pytest.mark.parametrize("backend", [Run.pipeline, Run.modular])
@pytest.mark.parametrize(("scheduler_name", "steps"), EVALUATIONS)
def test_per_step_lists_are_read_by_sampler_step(backend, scheduler_name, steps):
    run = backend(Run(scheduler_name, RAMP), weight=[0.8, 0.6, 0.4, 0.2])

    assert run.cfg_scales == pytest.approx([RAMP[step] for step in steps])
    assert run.adapter_weights == pytest.approx([[0.8, 0.6, 0.4, 0.2][step] for step in steps])


@pytest.mark.parametrize("backend", [Run.pipeline, Run.modular])
def test_partial_denoise_reads_one_list_entry_per_sampler_step(backend):
    # Three evaluations are left of a Heun run that starts half way: two for its first step, one for the last.
    assert backend(Run("heun", RAMP, denoising_start=0.5)).cfg_scales == pytest.approx([5.0, 5.0, 4.0])


@pytest.mark.parametrize("backend", [Run.pipeline, Run.modular])
@pytest.mark.parametrize(("scheduler_name", "steps"), EVALUATIONS)
def test_step_range_never_splits_a_sampler_step(backend, scheduler_name, steps):
    late = backend(Run(scheduler_name, 2.0), begin_step_percent=0.5)
    early = backend(Run(scheduler_name, 2.0), end_step_percent=0.25)

    # The range is inclusive: it ends after the step at ceil(0.25 * 4).
    assert late.adapter_weights == [float(step >= 2) for step in steps]
    assert early.adapter_weights == [float(step <= 1) for step in steps]


@pytest.mark.parametrize(("scheduler_name", "steps"), EVALUATIONS)
def test_tiled_denoise_reads_cfg_list_by_sampler_step(scheduler_name, steps, monkeypatch):
    run = Run(scheduler_name, RAMP)
    pipeline = TiledMultiDiffusionDenoiseLatents.create_pipeline(run.unet, run.scheduler)
    combine = pipeline.invokeai_diffuser._combine

    # Every tile steps its own copy of the scheduler, so the scale is read where it is applied.
    def record(negative, positive, guidance_scale):
        run.cfg_scales.append(guidance_scale)
        return combine(negative, positive, guidance_scale)

    monkeypatch.setattr(pipeline.invokeai_diffuser, "_combine", record)
    tiles = calc_tiles_min_overlap(image_height=8, image_width=12, tile_height=8, tile_width=8, min_overlap=2)
    assert len(tiles) == 2
    pipeline.multi_diffusion_denoise(
        multi_diffusion_conditioning=[MultiDiffusionRegionConditioning(tile, run.conditioning, []) for tile in tiles],
        target_overlap=2,
        latents=torch.zeros(1, 4, 8, 12),
        scheduler_step_kwargs=run.init.scheduler_step_kwargs,
        noise=torch.randn(1, 4, 8, 12, generator=torch.Generator().manual_seed(0)),
        timesteps=run.init.timesteps,
        init_timestep=run.init.init_timestep,
        callback=lambda _: None,
    )

    assert run.cfg_scales == [RAMP[step] for step in steps for _ in tiles]
