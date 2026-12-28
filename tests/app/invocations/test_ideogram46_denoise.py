"""`Ideogram46DenoiseInvocation` end to end on tiny real modules: modes, metadata and the ways it refuses.

The context is a stand-in for the model cache, tensor store and step callback (the services); the transformer, VAE,
sigmas, packing and the loop are the real code, and the generated latents are compared with `Ideogram46Pipeline`'s own
output for the same seed.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 as pipeline_module
import pytest
import torch
from PIL import Image

import invokeai.backend.ideogram46.layout as layout
from invokeai.app.invocations.fields import (
    DenoiseMaskField,
    FluxKontextConditioningField,
    Ideogram46ConditioningField,
    ImageField,
    LatentsField,
)
from invokeai.app.invocations.ideogram46.ideogram46_denoise import Ideogram46DenoiseInvocation
from invokeai.app.invocations.model import ModelIdentifierField, TransformerField, VAEField
from invokeai.backend.ideogram46.layout import (
    LATENT_DIM,
    denormalize_packed,
    normalize_packed,
    pack_latents,
    unpack_latents,
)
from invokeai.backend.ideogram46.schedule import ideogram46_sigmas
from invokeai.backend.ideogram46.text_encoding import ideogram46_prompt_text
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    Ideogram46ConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice
from tests.backend.ideogram46.tiny import stub_hidden_states, tiny_pipeline, tiny_transformer, tiny_vae

HEIGHT, WIDTH, STEPS = 64, 96, 3


def _identifier(key: str, model_type: ModelType = ModelType.Main) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=BaseModelType.Ideogram46, type=model_type)


class _Loaded:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.compute_device = torch.device("cpu")

    @contextmanager
    def model_on_device(self, **kwargs):
        self.locked_with = kwargs
        yield None, self.model


class _World:
    """The services one run needs, with the real tiny transformer and VAE behind the model cache."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
        self.transformer = tiny_transformer()
        self.vae = tiny_vae()
        self.tensors: dict[str, torch.Tensor] = {}
        self.conditionings: dict[str, ConditioningFieldData] = {}
        self.images: dict[str, Image.Image] = {}
        self.previews: list[torch.Tensor] = []
        context = MagicMock()
        self.loaded = {"transformer": _Loaded(self.transformer), "vae": _Loaded(self.vae)}
        context.models.load.side_effect = lambda ident: self.loaded.get(ident.key) or _Loaded(self.transformer)
        context.models.get_config.return_value = SimpleNamespace(
            base=BaseModelType.Ideogram46, type=ModelType.Main, format=ModelFormat.Diffusers, name="ideogram46"
        )
        context.tensors.load.side_effect = lambda name: self.tensors[name]
        context.conditioning.load.side_effect = lambda name: self.conditionings[name]
        context.images.get_pil.side_effect = lambda name: self.images[name]
        context.util.sd_step_callback.side_effect = lambda state, base: self.previews.append(state.latents)
        self.context = context

    def conditioning(self, name: str, prompt_features: torch.Tensor, *, with_references: bool = False):
        self.conditionings[name] = ConditioningFieldData(
            conditionings=[
                Ideogram46ConditioningInfo(prompt_embeds=prompt_features, with_reference_images=with_references)
            ]
        )
        return Ideogram46ConditioningField(conditioning_name=name)

    def node(self, **fields) -> Ideogram46DenoiseInvocation:
        defaults = {
            "transformer": TransformerField(transformer=_identifier("transformer"), loras=[]),
            "width": WIDTH,
            "height": HEIGHT,
            "steps": STEPS,
            "seed": 5,
        }
        return Ideogram46DenoiseInvocation.model_construct(
            **{
                "latents": None,
                "denoise_mask": None,
                "denoising_start": 0.0,
                "denoising_end": 1.0,
                "negative_conditioning": None,
                "guidance_scale": 1.0,
                "vae": None,
                "reference_images": None,
                "metadata": None,
                **defaults,
                **fields,
            }
        )

    def run(self, node: Ideogram46DenoiseInvocation) -> torch.Tensor:
        return node._run_diffusion(self.context)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    monkeypatch.setattr(pipeline_module, "_get_text_encoder_hidden_states", stub_hidden_states)
    # The model's 256-pixel minimum would make every case a megapixel one; the pipeline is lowered the same way.
    monkeypatch.setattr(layout, "MIN_IMAGE_SIDE", 16)
    return _World(monkeypatch)


def _features(length: int = 9, seed: int = 0) -> torch.Tensor:
    return torch.randn(length, 26, generator=torch.Generator().manual_seed(seed))


def _encoded(prompt: str, *, with_references: bool = False) -> torch.Tensor:
    """What the encoder stand-in (also patched into the pipeline) makes of a prompt."""
    text = ideogram46_prompt_text(prompt, with_reference_images=with_references)
    ids = torch.tensor([[ord(c) % 50 for c in text]])
    stacked = torch.stack(stub_hidden_states(None, ids, torch.ones_like(ids), ids), dim=0)
    return stacked.permute(1, 2, 3, 0).reshape(ids.shape[1], -1)


def test_text_to_image_is_the_pipelines_latents_in_the_nodes_latent_space(world: _World) -> None:
    """The pipeline's packed output, denormalized and unpacked, is what the node saves for `flux2_vae_decode`."""
    positive = world.conditioning("pos", _encoded("x"))

    latents = world.run(world.node(positive_conditioning=positive))

    pipe = tiny_pipeline(world.transformer, world.vae)
    expected = pipe(
        prompt="x",
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        output_type="latent",
        generator=torch.Generator().manual_seed(5),
        snapback=False,
    ).images
    assert latents.shape == (1, 32, HEIGHT // 8, WIDTH // 8)
    assert latents.dtype is torch.float32
    torch.testing.assert_close(latents, unpack_latents(denormalize_packed(expected), 4, 6), rtol=1e-4, atol=1e-4)
    assert len(world.previews) == STEPS and world.previews[-1].shape == (1, 32, HEIGHT // 8, WIDTH // 8)


def test_img2img_starts_from_the_normalized_init_latents_at_the_window_sigma(world: _World) -> None:
    from invokeai.backend.ideogram46.denoise import run_ideogram46_denoise

    features = _features()
    positive = world.conditioning("pos", features)
    init = torch.randn(1, 32, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(2))
    world.tensors["init"] = init

    latents = world.run(
        world.node(positive_conditioning=positive, latents=LatentsField(latents_name="init"), denoising_start=0.4)
    )

    sigmas = ideogram46_sigmas(STEPS, HEIGHT, WIDTH, denoising_start=0.4)
    assert sigmas[0] == pytest.approx(0.6)
    noise = torch.randn(1, 24, LATENT_DIM, generator=torch.Generator().manual_seed(5))
    start = sigmas[0] * noise + (1 - sigmas[0]) * normalize_packed(pack_latents(init))
    expected = run_ideogram46_denoise(
        transformer=world.transformer, text_features=features, x=start, grid_h=4, grid_w=6, sigmas=sigmas
    )
    torch.testing.assert_close(latents, unpack_latents(denormalize_packed(expected), 4, 6), rtol=1e-5, atol=1e-5)


def test_inpainting_leaves_the_kept_region_at_the_init_latents(world: _World) -> None:
    positive = world.conditioning("pos", _features())
    init = torch.randn(1, 32, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(2))
    world.tensors["init"] = init
    # InvokeAI's denoise mask: 1 keeps the pixel, 0 regenerates it.
    mask = torch.zeros(1, 1, HEIGHT, WIDTH)
    mask[..., : WIDTH // 2] = 1.0
    world.tensors["mask"] = mask

    latents = world.run(
        world.node(
            positive_conditioning=positive,
            latents=LatentsField(latents_name="init"),
            denoise_mask=DenoiseMaskField(mask_name="mask"),
        )
    )

    half = (WIDTH // 8) // 2
    torch.testing.assert_close(latents[..., :half], init[..., :half], rtol=1e-4, atol=1e-4)
    assert (latents[..., half:] - init[..., half:]).abs().mean() > 0.1


def test_references_make_it_an_edit_whose_latents_match_the_pipelines(world: _World) -> None:
    image = Image.fromarray((torch.rand(64, 96, 3, generator=torch.Generator().manual_seed(3)) * 255).byte().numpy())
    world.images["ref"] = image
    positive = world.conditioning("pos", _encoded("x", with_references=True), with_references=True)

    latents = world.run(
        world.node(
            positive_conditioning=positive,
            vae=VAEField(vae=_identifier("vae", ModelType.VAE)),
            reference_images=[FluxKontextConditioningField(image=ImageField(image_name="ref"))],
        )
    )

    pipe = tiny_pipeline(world.transformer, world.vae)
    expected = pipe(
        prompt="x",
        reference_images=[[image]],
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        output_type="latent",
        generator=torch.Generator().manual_seed(5),
        snapback=False,
    ).images
    torch.testing.assert_close(latents, unpack_latents(denormalize_packed(expected), 4, 6), rtol=1e-3, atol=1e-3)


def test_guidance_above_one_runs_the_negative_pass(world: _World) -> None:
    positive = world.conditioning("pos", _features())
    negative = world.conditioning("neg", _features(5, seed=1))

    plain = world.run(world.node(positive_conditioning=positive))
    guided = world.run(world.node(positive_conditioning=positive, negative_conditioning=negative, guidance_scale=2.0))

    assert not torch.allclose(plain, guided, atol=1e-3)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"guidance_scale": 2.0}, "needs a negative prompt"),
        ({"width": 4096, "height": 256 + 16}, "outside the sizes"),
        ({"denoising_start": 0.3}, "denoising_start should be 0"),
        (
            {"reference_images": [FluxKontextConditioningField(image=ImageField(image_name="ref"))]},
            "encoded without `with_reference_images`",
        ),
    ],
)
def test_a_graph_that_cannot_run_is_refused_with_its_reason(world: _World, fields: dict, message: str) -> None:
    positive = world.conditioning("pos", _features())
    world.images["ref"] = Image.new("RGB", (64, 64))

    with pytest.raises(ValueError, match=message):
        world.run(world.node(positive_conditioning=positive, **fields))


def test_references_need_the_vae_and_conditioning_templated_for_them(world: _World) -> None:
    world.images["ref"] = Image.new("RGB", (64, 64))
    edit = world.conditioning("edit", _features(), with_references=True)
    references = [FluxKontextConditioningField(image=ImageField(image_name="ref"))]

    with pytest.raises(ValueError, match="connect `vae`"):
        world.run(world.node(positive_conditioning=edit, reference_images=references))
    with pytest.raises(ValueError, match="encoded for reference images, but none are connected"):
        world.run(world.node(positive_conditioning=edit))


def test_init_latents_of_another_size_are_refused(world: _World) -> None:
    positive = world.conditioning("pos", _features())
    world.tensors["init"] = torch.zeros(1, 32, 4, 4)

    with pytest.raises(ValueError, match="not a 96x64 image"):
        world.run(world.node(positive_conditioning=positive, latents=LatentsField(latents_name="init")))


def test_the_recorded_generation_mode_follows_the_inputs(world: _World) -> None:
    positive = world.conditioning("pos", _features())
    latents = LatentsField(latents_name="init")
    mask = DenoiseMaskField(mask_name="mask")

    modes = {
        "ideogram46_txt2img": world.node(positive_conditioning=positive),
        "ideogram46_img2img": world.node(positive_conditioning=positive, latents=latents),
        "ideogram46_inpaint": world.node(positive_conditioning=positive, latents=latents, denoise_mask=mask),
    }

    for mode, node in modes.items():
        metadata = node._build_metadata().root
        assert metadata["generation_mode"] == mode
        assert metadata["steps"] == STEPS and metadata["cfg_scale"] == 1.0 and metadata["seed"] == 5
        assert metadata["loras"] == []


def test_a_lora_over_the_fused_layout_patches_the_split_projections_and_is_undone(world: _World) -> None:
    """An ai-toolkit LoRA trains the fused `attention.qkv`; the node must apply it to q, k and v as the merged weights
    would, and leave the cached transformer as it found it."""
    from invokeai.app.invocations.model import LoRAField
    from invokeai.backend.ideogram46.denoise import run_ideogram46_denoise
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )
    from invokeai.backend.patches.lora_conversions.ideogram46_lora_conversion_utils import (
        lora_model_from_ideogram46_state_dict,
    )
    from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

    # As the model cache hands the transformer out: its Linears take sidecar patches.
    apply_custom_layers_to_model(world.transformer)
    hidden, rank, weight = 32, 4, 0.5
    generator = torch.Generator().manual_seed(9)
    down = torch.randn(rank, hidden, generator=generator)
    up = torch.randn(3 * hidden, rank, generator=generator)
    patch = lora_model_from_ideogram46_state_dict(
        {
            "diffusion_model.layers.0.attention.qkv.lora_A.weight": down,
            "diffusion_model.layers.0.attention.qkv.lora_B.weight": up,
        }
    )

    class _LoraLoaded(_Loaded):
        def __init__(self) -> None:
            super().__init__(patch)

        @contextmanager
        def model_in_ram(self):
            yield patch

    inner = world.context.models.load.side_effect
    world.context.models.load.side_effect = lambda ident: _LoraLoaded() if ident.key == "lora" else inner(ident)
    assert isinstance(patch, ModelPatchRaw)
    features = _features()
    positive = world.conditioning("pos", features)
    before = {k: v.clone() for k, v in world.transformer.state_dict().items()}
    node = world.node(
        positive_conditioning=positive,
        transformer=TransformerField(
            transformer=_identifier("transformer"),
            loras=[LoRAField(lora=_identifier("lora", ModelType.LoRA), weight=weight)],
        ),
    )

    latents = world.run(node)

    # What the merged weights give: each projection's third of `up @ down`, scaled by the weight.
    merged = tiny_transformer()
    merged.load_state_dict(before)
    with torch.no_grad():
        for i, projection in enumerate(("to_q", "to_k", "to_v")):
            getattr(merged.layers[0].attention, projection).weight += weight * up[i * hidden : (i + 1) * hidden] @ down
    noise = torch.randn(1, 24, LATENT_DIM, generator=torch.Generator().manual_seed(5))
    expected = run_ideogram46_denoise(
        transformer=merged,
        text_features=features,
        x=noise,
        grid_h=4,
        grid_w=6,
        sigmas=ideogram46_sigmas(STEPS, HEIGHT, WIDTH),
    )
    torch.testing.assert_close(latents, unpack_latents(denormalize_packed(expected), 4, 6), rtol=1e-4, atol=1e-4)
    for key, value in world.transformer.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_two_chained_passes_are_one_run_when_the_second_adds_no_noise(world: _World) -> None:
    """Pass A ends where pass B starts, on a sigma of the schedule. B must continue A's sample, not re-noise it."""
    positive = world.conditioning("pos", _features())
    boundary = 1.0 - ideogram46_sigmas(4, HEIGHT, WIDTH)[2]

    whole = world.run(world.node(positive_conditioning=positive, steps=4))
    first = world.run(world.node(positive_conditioning=positive, steps=4, denoising_end=boundary))
    world.tensors["first"] = first
    second_fields = {
        "positive_conditioning": positive,
        "steps": 4,
        "latents": LatentsField(latents_name="first"),
        "denoising_start": boundary,
    }
    chained = world.run(world.node(**second_fields, add_noise=False))
    renoised = world.run(world.node(**second_fields, add_noise=True))

    torch.testing.assert_close(chained, whole, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(renoised, whole, atol=1e-2)


def test_the_noise_is_recorded_in_the_metadata(world: _World) -> None:
    node = world.node(positive_conditioning=world.conditioning("pos", _features()), add_noise=False)

    assert node._build_metadata().root["add_noise"] is False


def test_the_decoded_image_is_the_pipelines_with_statistics_of_their_own(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decodes the node's latents with the VAE and compares the picture with `pipe(..., output_type="pt")`.

    The statistics are random ones, injected on both sides, so the check is of the formula -- which of the two is the
    shift, which the scale, and which way each is applied -- and a normalization wrong in a way its own inverse hides
    (shift and scale swapped in both directions) cannot pass.
    """
    generator = torch.Generator().manual_seed(21)
    stats = (torch.randn(128, generator=generator) * 0.4, 1.2 + torch.rand(128, generator=generator))
    monkeypatch.setattr(layout, "get_latent_norm", lambda: stats)
    world.vae = tiny_vae(stats=stats)
    positive = world.conditioning("pos", _encoded("x"))

    latents = world.run(world.node(positive_conditioning=positive))

    pipe = tiny_pipeline(world.transformer, world.vae)
    expected = pipe(
        prompt="x",
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        generator=torch.Generator().manual_seed(5),
        output_type="pt",
        snapback=False,
    ).images
    with torch.no_grad():
        decoded = world.vae.decode(latents, return_dict=False)[0]
    picture = (decoded / 2 + 0.5).clamp(0, 1)

    assert expected.shape == picture.shape
    torch.testing.assert_close(picture, expected, rtol=1e-3, atol=1e-3)


def test_the_constants_are_the_released_vaes_statistics() -> None:
    """Values read from the released `Ideogram-4.6-dev/vae` bn (shift = running_mean, scale = sqrt(running_var + 1e-4)),
    which equals these constants to 1e-7. Pinned by their sums and ends so a re-ordered or edited table fails."""
    shift, scale = layout.latent_norm()

    assert shift.shape == scale.shape == (128,)
    assert shift[:3].tolist() == pytest.approx([0.01984364, 0.10149707, 0.29689495], abs=1e-7)
    assert scale[:3].tolist() == pytest.approx([1.63933691, 1.70204478, 1.73642566], abs=1e-7)
    assert shift.sum().item() == pytest.approx(-0.92970, abs=1e-4)
    assert scale.sum().item() == pytest.approx(213.5447, abs=1e-3)


def test_inpainting_re_noises_the_kept_region_with_the_runs_own_noise_at_every_step(world: _World) -> None:
    """After each step the kept half is the init latents noised to that step's sigma with the seed's noise. Fresh noise
    per step, or noise that is not the starting noise, leaves the final image unchanged where it is checked (sigma 0) and
    wrong everywhere before."""
    positive = world.conditioning("pos", _features())
    init = torch.randn(1, 32, HEIGHT // 8, WIDTH // 8, generator=torch.Generator().manual_seed(2))
    world.tensors["init"] = init
    mask = torch.zeros(1, 1, HEIGHT, WIDTH)
    mask[..., : WIDTH // 2] = 1.0
    world.tensors["mask"] = mask

    world.run(
        world.node(
            positive_conditioning=positive,
            latents=LatentsField(latents_name="init"),
            denoise_mask=DenoiseMaskField(mask_name="mask"),
        )
    )

    sigmas = ideogram46_sigmas(STEPS, HEIGHT, WIDTH)
    noise = unpack_latents(torch.randn(1, 24, LATENT_DIM, generator=torch.Generator().manual_seed(5)), 4, 6)
    normalized_init = unpack_latents(normalize_packed(pack_latents(init)), 4, 6)
    half = (WIDTH // 8) // 2
    assert len(world.previews) == STEPS
    for step, preview in enumerate(world.previews):
        sigma = sigmas[step + 1]
        expected = sigma * noise + (1 - sigma) * normalized_init
        torch.testing.assert_close(preview[..., :half], expected[..., :half], rtol=1e-4, atol=1e-4)


def test_the_reservation_covers_the_longer_pass_and_the_conditioning_is_not_held_in_float32(world: _World) -> None:
    from invokeai.backend.ideogram46.working_memory import estimate_ideogram46_denoise_working_memory

    positive = world.conditioning("pos", _features(9))
    negative = world.conditioning("neg", _features(40, seed=1))
    seen: list[torch.dtype] = []
    forward = world.transformer.forward

    def recording_forward(*args, **kwargs):
        seen.append(kwargs["encoder_hidden_states"].dtype)
        return forward(*args, **kwargs)

    world.transformer.forward = recording_forward
    world.transformer.to(torch.float64)  # a compute dtype that is not the float32 the conditioning is stored in

    world.run(world.node(positive_conditioning=positive, negative_conditioning=negative, guidance_scale=2.0))

    image_tokens = (HEIGHT // 16) * (WIDTH // 16)

    def estimate(negative_tokens: int) -> int:
        return estimate_ideogram46_denoise_working_memory(
            world.transformer,
            image_tokens=image_tokens,
            text_tokens=9,
            reference_tokens=0,
            negative_tokens=negative_tokens,
            device=torch.device("cpu"),
            dtype=torch.float64,
        ).reservation_bytes

    # The 40-token negative pass is longer than the 9-token positive one, and it is the one reserved.
    assert estimate(40) > estimate(0)
    assert world.loaded["transformer"].locked_with["working_mem_bytes"] == estimate(40)
    assert set(seen) == {torch.float64}
