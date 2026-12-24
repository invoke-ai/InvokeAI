"""One whole generation of InvokeAI's loop against `Ideogram46Pipeline.__call__` on the same small real modules.

Only the Qwen3-VL encoder pass is replaced (by `stub_hidden_states`, for both sides); the rest -- packing, sigmas, the
transformer and its inputs, the Euler step, guidance -- is the pipeline's own code on one side and this repository's on
the other, from the same seed.
"""

import diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 as pipeline_module
import pytest
import torch
from PIL import Image

from invokeai.backend.ideogram46.denoise import run_ideogram46_denoise
from invokeai.backend.ideogram46.layout import LATENT_DIM, pack_reference_latents
from invokeai.backend.ideogram46.schedule import ideogram46_sigmas
from invokeai.backend.ideogram46.text_encoding import ideogram46_prompt_text
from tests.backend.ideogram46.tiny import stub_hidden_states, tiny_pipeline, tiny_transformer, tiny_vae

HEIGHT, WIDTH, STEPS = 64, 96, 3


@pytest.fixture(autouse=True)
def _stub_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "_get_text_encoder_hidden_states", stub_hidden_states)
    monkeypatch.setattr(pipeline_module.Ideogram46Pipeline, "_execution_device", torch.device("cpu"), raising=False)


def _features(prompt: str, with_references: bool) -> torch.Tensor:
    text = ideogram46_prompt_text(prompt, with_reference_images=with_references)
    ids = torch.tensor([[ord(c) % 50 for c in text]])
    stacked = torch.stack(stub_hidden_states(None, ids, torch.ones_like(ids), ids), dim=0)  # (13, 1, L, 2)
    return stacked.permute(1, 2, 3, 0).reshape(ids.shape[1], -1)


def _reference_image(seed: int, size: tuple[int, int]) -> Image.Image:
    generator = torch.Generator().manual_seed(seed)
    return Image.fromarray((torch.rand(size[1], size[0], 3, generator=generator) * 255).byte().numpy(), mode="RGB")


def _run_ours(pipe, prompt, *, seed, references=(), guidance_scale=1.0, negative_prompt="") -> torch.Tensor:
    grid_h, grid_w = HEIGHT // 16, WIDTH // 16
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(1, grid_h * grid_w, LATENT_DIM, generator=generator, dtype=torch.float32)

    reference_tokens, grids = [], []
    for image in references:
        z = pipe.vae.encode(pipe.image_processor.preprocess(image)).latent_dist.mode()
        tokens, grid = pack_reference_latents(z)
        reference_tokens.append(tokens)
        grids.append(grid)
    negative = _features(negative_prompt, False) if guidance_scale != 1.0 else None
    return run_ideogram46_denoise(
        transformer=pipe.transformer,
        text_features=_features(prompt, bool(references)),
        x=x,
        grid_h=grid_h,
        grid_w=grid_w,
        sigmas=ideogram46_sigmas(STEPS, HEIGHT, WIDTH),
        reference_latents=torch.cat(reference_tokens) if reference_tokens else None,
        reference_grids=grids,
        guidance_scale=guidance_scale,
        negative_features=negative,
    )


def _run_pipeline(pipe, prompt, *, seed, references=(), guidance_scale=1.0, negative_prompt="") -> torch.Tensor:
    return pipe(
        prompt=prompt,
        reference_images=[list(references)] if references else None,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
        generator=torch.Generator().manual_seed(seed),
        output_type="latent",
        snapback=False,
    ).images


CASES = {
    "text-to-image": {},
    "guided": {"guidance_scale": 2.5, "negative_prompt": "blurry"},
    "one reference": {"references": (_reference_image(1, (96, 64)),)},
    "two references": {"references": (_reference_image(2, (64, 64)), _reference_image(3, (128, 32)))},
    "reference and guidance": {
        "references": (_reference_image(4, (64, 96)),),
        "guidance_scale": 3.0,
        "negative_prompt": "dark",
    },
}


@pytest.mark.parametrize("case", CASES)
def test_the_loop_reproduces_the_pipeline(case: str) -> None:
    pipe = tiny_pipeline(tiny_transformer(), tiny_vae())

    expected = _run_pipeline(pipe, "a red fox", seed=11, **CASES[case])
    actual = _run_ours(pipe, "a red fox", seed=11, **CASES[case])

    assert expected.shape == actual.shape == (1, (HEIGHT // 16) * (WIDTH // 16), LATENT_DIM)
    assert expected.abs().max() > 0.1
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_the_guard_against_a_vacuous_comparison() -> None:
    """The pipeline's output moves with the seed and with the prompt, so matching it says something."""
    pipe = tiny_pipeline(tiny_transformer(), tiny_vae())

    base = _run_pipeline(pipe, "a red fox", seed=11)

    assert not torch.allclose(base, _run_pipeline(pipe, "a red fox", seed=12), atol=1e-3)
    assert not torch.allclose(base, _run_pipeline(pipe, "a blue fox", seed=11), atol=1e-3)
    assert not torch.allclose(base, _run_pipeline(pipe, "a red fox", seed=11, guidance_scale=2.5), atol=1e-3)
