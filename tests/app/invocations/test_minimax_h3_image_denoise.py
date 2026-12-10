"""The MiniMax-H3-Image denoise node, driven through `invoke` with a tiny real transformer (and VAE) on CPU.

The backend helpers (schedule, Euler step, packing, reference noising) are pinned against diffusers elsewhere; what
is proved here is the wiring: the order of the packed rows, the head index the transformer runs, the reference rows
that are prepended and never written, the generator order, the img2img/inpaint arithmetic, the validation and the
LoRA paths. The context is a fake that records what the node asks of the model cache.
"""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel
from PIL import Image

import invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise as denoise_module
from invokeai.app.invocations.fields import (
    DenoiseMaskField,
    LatentsField,
    MetadataField,
    MiniMaxH3ImageConditioningField,
)
from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise import MiniMaxH3ImageDenoiseInvocation
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, TransformerField, VAEField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.minimax_h3.denoise_working_memory import estimate_dit_working_memory
from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, SAMPLE_SIGMAS, TEXT_TAG
from invokeai.backend.minimax_h3_image.packing import build_layout, pack_latents, unpack_latents
from invokeai.backend.minimax_h3_image.references import draw_generation_inputs, prepare_references
from invokeai.backend.minimax_h3_image.sampling import build_row_timestep_plan, build_schedule
from invokeai.backend.minimax_h3_image.transformer_pruned import MiniMaxH3ImagePrunedTransformer2DModel
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_constants import MINIMAX_H3_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    MiniMaxH3ImageConditioningInfo,
)

CHANNELS = 24
SIZE = 64  # pixels: a 4 x 4 latent, 4 generated rows
LATENT = SIZE // 16
TEXT_DIM = 6
TINY = {
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "hidden_size": 8,
    "num_layers": 1,
    "num_refiner_layers": 1,
    "ffn_dim": 16,
    "in_channels": CHANNELS,
    "text_dim": TEXT_DIM,
    "rope_freq_dim": 1,
    "num_pdd_heads": 6,
}
TIME_EMBED = {"freq_dim": 4, "time_embed_hidden_dim": 8, "time_embed_dim": 3}
NUM_TEXT_ROWS = 5
TEXT_TAGS = torch.tensor([TEXT_TAG] * NUM_TEXT_ROWS)
VISION_TAGS = torch.tensor([TEXT_TAG, IMAGE_TAG, IMAGE_TAG, TEXT_TAG, TEXT_TAG])  # "Picture 1: ", 2 vision rows, prompt
SEED = 7


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tiny model runs on the CPU whatever the machine offers."""
    monkeypatch.setattr(denoise_module.TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cpu")))


def _randomize(model: torch.nn.Module) -> None:
    """Default init leaves parts of the model at zero, which would make every forward comparison vacuous."""
    generator = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)


def _transformer() -> MiniMaxH3ImageTransformer2DModel:
    model = MiniMaxH3ImageTransformer2DModel(**TINY, **TIME_EMBED).eval()
    _randomize(model)
    # What the model cache does to every model it holds, and what LoRA patching (direct or sidecar) relies on.
    apply_custom_layers_to_model(model)
    return model


def _vae() -> AutoencoderKLMiniMaxH3Image:
    torch.manual_seed(0)
    return AutoencoderKLMiniMaxH3Image(
        latent_channels=CHANNELS,
        block_out_channels=(8,) * 6,
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_num_register_tokens=2,
        latents_mean=tuple(0.1 * (i % 5 - 2) for i in range(CHANNELS)),
        latents_std=tuple(1.0 + 0.1 * (i % 3) for i in range(CHANNELS)),
    ).eval()


def _identifier(key: str, type_: ModelType = ModelType.Main, submodel: SubModelType | None = None):
    return ModelIdentifierField(
        key=key, hash=f"hash-{key}", name=key, base=BaseModelType.MiniMaxH3Image, type=type_, submodel_type=submodel
    )


def _conditioning(tags: torch.Tensor = TEXT_TAGS, reference_names: tuple[str, ...] = ()):
    generator = torch.Generator().manual_seed(99)
    return MiniMaxH3ImageConditioningInfo(
        prompt_embeds=torch.randn(1, len(tags), TEXT_DIM, generator=generator),
        text_token_tags=tags,
        reference_image_names=reference_names,
    )


def _lora(model: torch.nn.Module, path: str, scale: float = 3.0, rank: int = 2) -> ModelPatchRaw:
    """A LoRA with one layer on the Linear at `path`, shaped from the module it targets."""
    module = model.get_submodule(path)
    assert isinstance(module, torch.nn.Linear)
    generator = torch.Generator().manual_seed(5)
    layer = LoRALayer(
        up=torch.randn(module.out_features, rank, generator=generator) * scale,
        mid=None,
        down=torch.randn(rank, module.in_features, generator=generator),
        alpha=None,
        bias=None,
    )
    return ModelPatchRaw(layers={MINIMAX_H3_LORA_TRANSFORMER_PREFIX + path: layer})


class _Run:
    """A fake invocation context around one tiny transformer, plus a record of what the node did with it."""

    def __init__(
        self,
        transformer: torch.nn.Module,
        conditioning: MiniMaxH3ImageConditioningInfo,
        *,
        vae: AutoencoderKLMiniMaxH3Image | None = None,
        images: dict[str, Image.Image] | None = None,
        loras: dict[str, ModelPatchRaw] | None = None,
        model_format: ModelFormat = ModelFormat.Diffusers,
        canceled: bool = False,
    ) -> None:
        self.transformer = transformer
        self.calls: list[dict[str, Any]] = []
        self.events: list[str] = []
        self.reservations: dict[str, int] = {}
        self.tensors: dict[str, torch.Tensor] = {}
        self.transformer.register_forward_pre_hook(self._record_forward, with_kwargs=True)

        context = MagicMock()
        context.conditioning.load.return_value = ConditioningFieldData(conditionings=[conditioning])
        context.models.get_config.return_value = SimpleNamespace(format=model_format)
        context.models.load.side_effect = self._load
        context.models.load_remote_model.side_effect = RuntimeError("offline")
        context.util.is_canceled.return_value = canceled
        context.tensors.save.side_effect = self._save
        context.tensors.load.side_effect = self.tensors.__getitem__
        context.images.get_pil.side_effect = (images or {}).__getitem__
        self.context = context
        self._models: dict[str, Any] = {"transformer": transformer, "vae": vae, **(loras or {})}

    def _record_forward(self, module: torch.nn.Module, args: tuple, kwargs: dict[str, Any]):
        self.calls.append({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()})

    def _save(self, tensor: torch.Tensor) -> str:
        name = f"tensor-{len(self.tensors)}"
        self.tensors[name] = tensor
        return name

    def _load(self, identifier: ModelIdentifierField | str):
        key = identifier if isinstance(identifier, str) else identifier.key
        model = self._models[key]

        @contextmanager
        def on_device(working_mem_bytes: int = 0, working_memory: Any = None):
            self.reservations[key] = working_memory.reservation_bytes if working_memory else working_mem_bytes
            self.events.append(f"{key}:enter")
            try:
                yield {}, model
            finally:
                self.events.append(f"{key}:exit")

        return SimpleNamespace(
            model=model, model_on_device=on_device, model_in_ram=nullcontext, compute_device=torch.device("cpu")
        )

    def node(self, **fields: Any) -> MiniMaxH3ImageDenoiseInvocation:
        fields.setdefault("width", SIZE)
        fields.setdefault("height", SIZE)
        fields.setdefault("seed", SEED)
        loras = [LoRAField(lora=_identifier(key, ModelType.LoRA), weight=1.0) for key in self._models if "lora" in key]
        return MiniMaxH3ImageDenoiseInvocation(
            id="denoise",
            transformer=TransformerField(transformer=_identifier("transformer"), loras=loras),
            positive_conditioning=MiniMaxH3ImageConditioningField(conditioning_name="cond"),
            **fields,
        )

    def latents_of(self, output) -> torch.Tensor:
        return self.tensors[output.latents.latents_name]

    def put(self, tensor: torch.Tensor) -> str:
        return self._save(tensor)


def _vae_field() -> VAEField:
    return VAEField(vae=_identifier("vae", ModelType.VAE, SubModelType.VAE))


def _noise(channels: int = CHANNELS) -> torch.Tensor:
    return torch.randn((1, channels, 1, LATENT, LATENT), generator=torch.Generator().manual_seed(SEED))[:, :, 0]


def _manual_denoise(
    model: torch.nn.Module,
    prompt_embeds: torch.Tensor,
    text_tags: torch.Tensor,
    target: torch.Tensor,
    reference_rows: torch.Tensor | None = None,
    reference_grids: list[tuple[int, int]] | None = None,
    steps: range = range(6),
) -> torch.Tensor:
    """The reference loop written out by hand: one forward per step through that step's head, then
    x + (sigma_i - sigma_{i+1}) * v on the generated rows only."""
    reference_rows = torch.empty((0, CHANNELS * 4)) if reference_rows is None else reference_rows
    timesteps, sigmas = build_schedule()
    layout = build_layout(text_tags, reference_grids or [], LATENT, LATENT)
    plan = build_row_timestep_plan(timesteps, len(text_tags), reference_rows.shape[0], (LATENT // 2) ** 2)
    rows = pack_latents(target)
    for step in steps:
        unique, indices = plan[step]
        with torch.no_grad():
            velocity = model(
                hidden_states=torch.cat([reference_rows, rows])[None],
                encoder_hidden_states=prompt_embeds,
                timestep=unique,
                timestep_indices=indices,
                pdd_step_index=step,
                return_dict=False,
                **layout.transformer_kwargs(),
            )[0][0, reference_rows.shape[0] :]
        rows = rows + (sigmas[step] - sigmas[step + 1]) * velocity
    return unpack_latents(rows, LATENT, LATENT, CHANNELS)


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [({}, (SIZE, SIZE)), ({"width": 1024, "height": 768}, (1024, 768))],
    ids=["unrecorded", "recorded-before-a-resize"],
)
def test_the_recorded_size_is_the_images(recorded, expected) -> None:
    """The Generate builder denoises a small request on a larger canvas and resizes back; recall needs that size."""
    run = _Run(_transformer(), _conditioning())

    output = run.node(
        metadata=MetadataField.model_validate({"generation_mode": "minimax_h3_image_txt2img", **recorded})
    ).invoke(run.context)

    assert (output.metadata.root["width"], output.metadata.root["height"]) == expected
    assert (output.width, output.height) == (SIZE, SIZE)


def test_text_to_image_runs_one_head_per_step_on_text_then_generated_rows() -> None:
    conditioning = _conditioning()
    run = _Run(_transformer(), conditioning)

    output = run.node().invoke(run.context)

    latents = run.latents_of(output)
    assert latents.shape == (1, CHANNELS, LATENT, LATENT)
    assert latents.dtype == torch.float32
    assert (output.width, output.height) == (SIZE, SIZE)
    assert output.metadata.root["generation_mode"] == "minimax_h3_image_txt2img"
    assert [call["pdd_step_index"] for call in run.calls] == [0, 1, 2, 3, 4, 5]
    first = run.calls[0]
    # Text rows first, then the generated rows; the head's output is read on the generated rows only.
    assert first["text_indices"].tolist() == list(range(NUM_TEXT_ROWS))
    assert first["image_indices"].tolist() == list(range(NUM_TEXT_ROWS, NUM_TEXT_ROWS + 4))
    assert first["token_tags"][:NUM_TEXT_ROWS].tolist() == TEXT_TAGS.tolist()
    assert first["hidden_states"].shape == (1, 4, CHANNELS * 4)
    # Step 0 starts from the seed's noise itself, drawn from a CPU generator.
    assert torch.equal(first["hidden_states"][0], pack_latents(_noise()))
    # The step's noise level reaches the rows: a text row and a generated row share t = 1 - sigma_0 = 0.
    assert run.calls[0]["timestep"].tolist() == [0.0]

    expected = _manual_denoise(run.transformer, conditioning.prompt_embeds, TEXT_TAGS, _noise())
    assert torch.allclose(latents, expected, atol=1e-6)


def test_a_seed_gives_the_same_latents_and_another_seed_other_ones() -> None:
    run = _Run(_transformer(), _conditioning())

    same = [run.latents_of(run.node(seed=3).invoke(run.context)) for _ in range(2)]
    other = run.latents_of(run.node(seed=4).invoke(run.context))

    assert torch.equal(same[0], same[1])
    assert not torch.allclose(same[0], other)


def test_references_are_encoded_first_prepended_and_never_written() -> None:
    names = ("ref-a",)
    conditioning = _conditioning(VISION_TAGS, names)
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (1024, 1024, 3), dtype=np.uint8))
    vae = _vae()
    run = _Run(_transformer(), conditioning, vae=vae, images={"ref-a": image})

    output = run.node(vae=_vae_field()).invoke(run.context)

    # What the reference recipe draws for this seed: the posterior sample, then the target noise, then the
    # reference's augmentation noise, all from one generator.
    expected = draw_generation_inputs(
        vae,
        [prepare_references([image])[0].vae_image],
        LATENT,
        LATENT,
        torch.Generator("cpu").manual_seed(SEED),
        torch.device("cpu"),
    )
    num_reference_rows = expected.reference_rows.shape[0]
    assert num_reference_rows == 32 * 32 and expected.reference_grids == [(64, 64)]
    # The target noise of a request with references is not the noise of one without: the generator has spent the
    # reference's draws by then.
    assert not torch.equal(expected.target_noise, _noise())

    assert [call["pdd_step_index"] for call in run.calls] == [0, 1, 2, 3, 4, 5]
    for call in run.calls:
        assert call["hidden_states"].shape == (1, num_reference_rows + 4, CHANNELS * 4)
        # Frozen: every step reads the same reference rows, noised once.
        assert torch.equal(call["hidden_states"][0, :num_reference_rows], expected.reference_rows)
        # Reference rows sit between the text rows and the generated rows, tagged as image rows.
        assert call["text_indices"].tolist() == list(range(NUM_TEXT_ROWS))
        assert call["image_indices"].tolist() == list(range(NUM_TEXT_ROWS, NUM_TEXT_ROWS + num_reference_rows + 4))
    # Reference rows and generated rows differ in their noise level: the reference sits at t = 0.999 at every step.
    assert run.calls[3]["timestep"].tolist() == pytest.approx(sorted({float(build_schedule()[0][3]), 0.999}), abs=1e-6)

    manual = _manual_denoise(
        run.transformer,
        conditioning.prompt_embeds,
        VISION_TAGS,
        expected.target_noise,
        expected.reference_rows,
        expected.reference_grids,
    )
    assert torch.allclose(run.latents_of(output), manual, atol=1e-6)


def test_the_vae_is_released_before_the_transformer_is_locked() -> None:
    image = Image.fromarray(np.zeros((1024, 1024, 3), dtype=np.uint8))
    run = _Run(_transformer(), _conditioning(VISION_TAGS, ("ref",)), vae=_vae(), images={"ref": image})

    run.node(vae=_vae_field()).invoke(run.context)

    assert run.events == ["vae:enter", "vae:exit", "transformer:enter", "transformer:exit"]
    assert run.reservations["vae"] > 0


def test_the_reservation_covers_every_row_and_grows_with_references() -> None:
    image = Image.fromarray(np.zeros((1024, 1024, 3), dtype=np.uint8))
    plain = _Run(_transformer(), _conditioning())
    with_reference = _Run(_transformer(), _conditioning(VISION_TAGS, ("ref",)), vae=_vae(), images={"ref": image})

    plain.node().invoke(plain.context)
    with_reference.node(vae=_vae_field()).invoke(with_reference.context)

    assert plain.reservations["transformer"] == estimate_dit_working_memory(NUM_TEXT_ROWS + 4)
    assert with_reference.reservations["transformer"] == estimate_dit_working_memory(NUM_TEXT_ROWS + 32 * 32 + 4)
    assert with_reference.reservations["transformer"] > plain.reservations["transformer"]


def test_image_to_image_starts_at_its_step_with_that_steps_head_and_noise_level() -> None:
    conditioning = _conditioning()
    run = _Run(_transformer(), conditioning)
    init = torch.randn(1, CHANNELS, LATENT, LATENT, generator=torch.Generator().manual_seed(11))
    latents = LatentsField(latents_name=run.put(init))

    output = run.node(latents=latents, denoising_start=0.5).invoke(run.context)

    assert [call["pdd_step_index"] for call in run.calls] == [3, 4, 5]
    sigma = SAMPLE_SIGMAS[3]
    start = sigma * _noise() + (1.0 - sigma) * init
    assert torch.allclose(run.calls[0]["hidden_states"][0], pack_latents(start), atol=1e-6)
    expected = _manual_denoise(run.transformer, conditioning.prompt_embeds, TEXT_TAGS, start, steps=range(3, 6))
    assert torch.allclose(run.latents_of(output), expected, atol=1e-6)
    assert output.metadata.root["generation_mode"] == "minimax_h3_image_img2img"


def test_denoising_end_stops_before_the_last_steps() -> None:
    run = _Run(_transformer(), _conditioning())

    run.node(denoising_end=0.5).invoke(run.context)

    assert [call["pdd_step_index"] for call in run.calls] == [0, 1, 2]


def test_inpaint_keeps_the_unmasked_latents_and_regenerates_the_masked_ones() -> None:
    run = _Run(_transformer(), _conditioning())
    init = torch.randn(1, CHANNELS, LATENT, LATENT, generator=torch.Generator().manual_seed(11))
    # Stored masks are 1 where the image is preserved: the left half is kept, the right half regenerated.
    mask = torch.zeros(1, 1, SIZE, SIZE)
    mask[..., : SIZE // 2] = 1.0
    node = run.node(
        latents=LatentsField(latents_name=run.put(init)),
        denoise_mask=DenoiseMaskField(mask_name=run.put(mask)),
    )

    output = node.invoke(run.context)

    latents = run.latents_of(output)
    half = LATENT // 2
    assert torch.allclose(latents[..., :half], init[..., :half], atol=1e-6)
    assert not torch.allclose(latents[..., half:], init[..., half:], atol=1e-3)
    assert output.metadata.root["generation_mode"] == "minimax_h3_image_inpaint"


def test_more_than_sixteen_references_are_refused_before_anything_loads() -> None:
    run = _Run(_transformer(), _conditioning(VISION_TAGS, tuple(f"ref-{i}" for i in range(17))), vae=_vae())

    with pytest.raises(ValueError, match="At most 16 reference images"):
        run.node(vae=_vae_field()).invoke(run.context)

    run.context.models.load.assert_not_called()


def test_references_need_a_vae() -> None:
    run = _Run(_transformer(), _conditioning(VISION_TAGS, ("ref",)))

    with pytest.raises(ValueError, match="Connect the VAE"):
        run.node().invoke(run.context)

    run.context.models.load.assert_not_called()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"denoising_start": 0.6, "denoising_end": 0.6}, "denoising_start must be less than denoising_end"),
        ({"denoising_start": 0.7, "denoising_end": 0.2}, "denoising_start must be less than denoising_end"),
        ({"denoising_start": 0.5}, "Initial latents are required when denoising_start"),
        ({"denoise_mask": DenoiseMaskField(mask_name="mask")}, "Initial latents are required when a denoise mask"),
        (
            {"denoising_start": 0.01, "denoising_end": 0.02, "latents": LatentsField(latents_name="init")},
            "covers none of the 6 steps",
        ),
    ],
)
def test_an_invalid_range_or_missing_latents_is_refused_before_anything_loads(fields: dict, message: str) -> None:
    run = _Run(_transformer(), _conditioning())

    with pytest.raises(ValueError, match=message):
        run.node(**fields).invoke(run.context)

    run.context.models.load.assert_not_called()


def test_initial_latents_of_another_size_are_refused() -> None:
    run = _Run(_transformer(), _conditioning())
    latents = LatentsField(latents_name=run.put(torch.zeros(1, CHANNELS, LATENT + 2, LATENT)))

    with pytest.raises(ValueError, match="Initial latents are"):
        run.node(latents=latents).invoke(run.context)

    assert run.calls == []


def test_a_canceled_session_stops_before_the_first_forward() -> None:
    run = _Run(_transformer(), _conditioning(), canceled=True)

    with pytest.raises(CanceledException):
        run.node().invoke(run.context)

    assert run.calls == []


def test_every_step_shows_a_preview_of_the_predicted_clean_latents() -> None:
    run = _Run(_transformer(), _conditioning())

    run.node().invoke(run.context)

    states = [call.args[0] for call in run.context.util.sd_step_callback.call_args_list]
    assert [state.step for state in states] == [1, 2, 3, 4, 5, 6]
    assert all(state.total_steps == 6 for state in states)
    assert all(state.latents.shape == (1, CHANNELS, LATENT, LATENT) for state in states)
    assert all(
        call.args[1] is BaseModelType.MiniMaxH3Image for call in run.context.util.sd_step_callback.call_args_list
    )


def test_the_positions_reach_the_transformer_as_float32() -> None:
    run = _Run(_transformer(), _conditioning())

    run.node().invoke(run.context)

    assert {call["position_ids"].dtype for call in run.calls} == {torch.float32}


def _run_with_preview_decoder(size: int) -> list[torch.Size]:
    """The latent shapes a TAE preview decoder is handed over the six steps of a ``size`` x ``size`` image."""
    run = _Run(_transformer(), _conditioning())
    shapes: list[torch.Size] = []
    decoder = MagicMock(spec=denoise_module.TAEH3Decoder)
    decoder.decode_preview_frame.side_effect = lambda latents: (
        shapes.append(latents.shape) or torch.zeros(3, 4, 4, dtype=torch.float32)
    )
    run.context.models.load_remote_model.side_effect = None
    run.context.models.load_remote_model.return_value = nullcontext(decoder)

    run.node(width=size, height=size).invoke(run.context)

    return shapes


def test_a_large_preview_latent_is_reduced_before_the_tae_decode_and_a_small_one_is_not() -> None:
    assert _run_with_preview_decoder(SIZE) == [torch.Size([1, CHANNELS, 1, LATENT, LATENT])] * 6

    large = _run_with_preview_decoder(2048)  # a 128 x 128 latent, 4x the preview cap
    assert len(large) == 6
    assert {shape[:3] for shape in large} == {torch.Size([1, CHANNELS, 1])}
    assert {shape[3:] for shape in large} == {torch.Size([64, 64])}


@pytest.mark.parametrize(
    ("latent", "expected"),
    [
        ((4, 4), (4, 4)),
        ((64, 64), (64, 64)),  # exactly the cap: 1 MP of pixels
        ((128, 128), (64, 64)),
        ((256, 128), (90, 45)),  # keeps the 2:1 aspect ratio (floor of 90.5 x 45.25)
        ((2, 8192), (1, 4096)),  # extreme aspect: never a zero-sized side
    ],
)
def test_the_preview_latent_is_capped_at_one_megapixel_keeping_the_aspect(latent, expected) -> None:
    reduced = denoise_module.downscale_preview_latent(torch.ones(1, CHANNELS, *latent))
    assert reduced.shape == (1, CHANNELS, *expected)
    assert reduced.shape[-1] * reduced.shape[-2] <= 64 * 64
    assert torch.allclose(reduced, torch.ones_like(reduced))


def _pruned_transformer() -> MiniMaxH3ImagePrunedTransformer2DModel:
    model = MiniMaxH3ImagePrunedTransformer2DModel(**TINY, adaln_curve_grid=5, adaln_curve_dim=3).eval()
    _randomize(model)
    return model


@pytest.mark.parametrize("path", ["transformer_blocks.0.adaln_proj.linear", "norm_out.linear"])
def test_an_adaln_lora_is_refused_on_the_pruned_transformer_before_denoising(path: str) -> None:
    pruned = _pruned_transformer()
    run = _Run(pruned, _conditioning(), loras={"lora": _lora(pruned, path)})

    with pytest.raises(ValueError, match="AdaLN time conditioning"):
        run.node().invoke(run.context)

    assert run.calls == []
    assert run.events == []


def test_an_adaln_lora_applies_on_the_full_transformer() -> None:
    model = _transformer()
    path = "transformer_blocks.0.adaln_proj.linear"
    baseline = _Run(model, _conditioning())
    patched = _Run(model, _conditioning(), loras={"lora": _lora(model, path, scale=0.5)})
    original = model.get_submodule(path).weight.detach().clone()

    expected = baseline.latents_of(baseline.node().invoke(baseline.context))
    actual = patched.latents_of(patched.node().invoke(patched.context))

    assert not torch.allclose(actual, expected, atol=1e-3)
    assert torch.equal(model.get_submodule(path).weight, original), "the patch is removed again"


@pytest.mark.parametrize("sidecar", [False, True], ids=["direct", "sidecar"])
def test_an_output_head_lora_applies_to_its_float32_head(sidecar: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        denoise_module, "requires_sidecar_patching", lambda model, model_format, sidecar=sidecar: sidecar
    )
    model = _transformer()
    path = "pdd_proj_out.3"
    baseline = _Run(model, _conditioning())
    patched = _Run(model, _conditioning(), loras={"lora": _lora(model, path)})
    original = model.get_submodule(path).weight.detach().clone()

    expected = baseline.latents_of(baseline.node().invoke(baseline.context))
    actual = patched.latents_of(patched.node().invoke(patched.context))

    # Head 3 runs at step 3 only: steps 0-2 are unchanged, so the difference comes from that head's patch.
    assert not torch.allclose(actual, expected, atol=1e-2)
    assert torch.equal(model.get_submodule(path).weight, original), "the patch is removed again"
    assert isinstance(model.get_submodule(path), torch.nn.Linear), "a sidecar wrapper is unwrapped again"


def test_an_output_head_lora_gives_the_same_latents_on_the_direct_and_the_sidecar_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _transformer()
    results = []
    for sidecar in (False, True):
        monkeypatch.setattr(
            denoise_module, "requires_sidecar_patching", lambda model, model_format, sidecar=sidecar: sidecar
        )
        run = _Run(model, _conditioning(), loras={"lora": _lora(model, "pdd_proj_out.3")})
        results.append(run.latents_of(run.node().invoke(run.context)))

    assert torch.allclose(results[0], results[1], atol=1e-2)
