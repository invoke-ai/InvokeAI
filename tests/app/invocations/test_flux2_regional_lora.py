"""Region LoRAs through the FLUX.2 Klein denoise node and loader."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from invokeai.app.invocations.fields import (
    FluxConditioningField,
    FluxKontextConditioningField,
    ImageField,
    LatentsField,
    TensorField,
)
from invokeai.app.invocations.flux2 import flux2_denoise
from invokeai.app.invocations.flux2.flux2_denoise import Flux2DenoiseInvocation
from invokeai.app.invocations.flux2.flux2_klein_lora_loader import (
    Flux2KleinLoRACollectionLoader,
    Flux2KleinLoRALoaderInvocation,
    Flux2KleinRegionalLoRALoaderInvocation,
)
from invokeai.app.invocations.model import LoRAField, Qwen3EncoderField
from invokeai.backend.flux2.extensions.regional_prompting_extension import Flux2RegionalPromptingExtension
from invokeai.backend.model_manager.taxonomy import BaseModelType, Flux2VariantType, ModelFormat, ModelType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.flux_lora_constants import FLUX_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, FLUXConditioningInfo
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.flux2_regional_lora import tiny_flux2
from tests.fixtures.sequence_regional_lora import (
    ModelInfo,
    assert_two_region_factors,
    model_id,
    node_context,
    random_lora,
    record_token_factors,
    record_two_region_factors,
    regional_lora_field,
    transformer_field,
    two_region_patches,
    two_region_transformer_field,
)

_BASE = BaseModelType.Flux2
_PREFIX = FLUX_LORA_TRANSFORMER_PREFIX
# A 4x4 token grid, of which the region is the left half.
_LEFT = [1.0, 1.0, 0.0, 0.0] * 4
_KONTEXT = FluxKontextConditioningField(image=ImageField(image_name="ref"))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch) -> None:
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(Flux2DenoiseInvocation, "_get_bn_stats", lambda *_args: None)
    # Masked prompts make the attention mask from a matmul in bf16; the stand-in forward does not use it.
    monkeypatch.setattr(Flux2RegionalPromptingExtension, "_prepare_restricted_attn_mask", lambda *_args: None)


def _transformer() -> torch.nn.Module:
    """A tiny FLUX.2 whose forward runs only the layers the tests look at, at float32: the node computes in bf16, in
    which CPU matmuls must not run."""
    transformer = tiny_flux2()

    def forward(hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, **_: Any) -> tuple[torch.Tensor]:
        transformer.context_embedder(encoder_hidden_states.float())
        transformer.x_embedder(hidden_states.float())
        to_k = transformer.transformer_blocks[0].attn.to_k
        to_k(torch.ones(1, hidden_states.shape[1], to_k.in_features))
        return (torch.zeros_like(hidden_states),)

    transformer.forward = forward
    return transformer


def _bf16_lora(transformer: torch.nn.Module, names: list[str]) -> ModelPatchRaw:
    """A random LoRA with weights that bf16 holds exactly. The node casts to bf16, which on copies of the layers would
    leave the recorders with more precise weights than the ones that ran."""
    lora = random_lora(transformer, _PREFIX, 5, names)
    for layer in lora.layers.values():
        layer.to(dtype=torch.bfloat16)
    return lora


def _prompt(name: str, mask: str | None = None) -> FluxConditioningField:
    return FluxConditioningField(conditioning_name=name, mask=TensorField(tensor_name=mask) if mask else None)


def _context(transformer: Any, loras: dict[str, ModelPatchRaw]) -> SimpleNamespace:
    conditionings = {
        name: ConditioningFieldData(
            conditionings=[FLUXConditioningInfo(clip_embeds=torch.ones(1, 8), t5_embeds=torch.ones(1, length, 16))]
        )
        for name, length in (("two", 2), ("three", 3), ("five", 5))
    }
    config = SimpleNamespace(
        base=_BASE, type=ModelType.Main, format=ModelFormat.Checkpoint, variant=Flux2VariantType.Klein4B
    )
    return node_context(
        transformer=ModelInfo(transformer),
        loras=loras,
        config=config,
        conditionings=conditionings,
        tensors={"latents": torch.randn(1, 32, 8, 8, generator=torch.Generator().manual_seed(0))},
    )


def _flux2(**kwargs: Any) -> Flux2DenoiseInvocation:
    values: dict[str, Any] = {
        "transformer": transformer_field(_BASE, regional_lora_field(_BASE)),
        "positive_text_conditioning": [_prompt("two", "left"), _prompt("three", "right")],
        # A global prompt of the same length.
        "negative_text_conditioning": _prompt("five"),
        "cfg_scale": 3.0,
        "width": 64,
        "height": 64,
        "num_steps": 2,
        "vae": {"vae": model_id("vae", _BASE, ModelType.VAE)},
    }
    values.update(kwargs)
    return Flux2DenoiseInvocation(id="1", **values)


def _run(invocation: Flux2DenoiseInvocation, transformer: Any, loras: dict[str, ModelPatchRaw]) -> None:
    with torch.no_grad():
        invocation._run_diffusion(_context(transformer, loras))


def test_passes_get_the_weights_of_their_own_prompts() -> None:
    transformer = _transformer()
    names = ["context_embedder", "x_embedder"]
    lora = _bf16_lora(transformer, names)
    # A fused BFL layer, which the node splits into the diffusers projections. Whole numbers, which survive bf16.
    generator = torch.Generator().manual_seed(6)
    up = torch.randint(-2, 3, (48, 2), generator=generator).float()
    down = torch.randint(-2, 3, (2, 16), generator=generator).float()
    lora.layers[f"{_PREFIX}double_blocks.0.img_attn.qkv"] = LoRALayer(up=up, mid=None, down=down, alpha=None, bias=None)
    text, image = (record_token_factors(transformer.get_submodule(name), lora.layers[_PREFIX + name]) for name in names)
    split = record_token_factors(
        transformer.transformer_blocks[0].attn.to_k,
        LoRALayer(up=up[16:32], mid=None, down=down, alpha=None, bias=None),
    )

    _run(_flux2(), transformer, {"lora": lora})

    assert text == [[1.0, 1.0, 0.0, 0.0, 0.0], [0.0] * 5] * 2
    assert image == split == [_LEFT] * 4


def test_the_manual_euler_loop_sets_the_weights_of_each_pass() -> None:
    transformer = _transformer()
    lora = _bf16_lora(transformer, ["context_embedder"])
    text = record_token_factors(transformer.context_embedder, lora.layers[f"{_PREFIX}context_embedder"])
    # Image-to-image from half way, which steps without a scheduler.
    invocation = _flux2(
        latents=LatentsField(latents_name="latents"),
        denoising_start=0.5,
        num_steps=4,
        negative_text_conditioning=_prompt("three"),
    )

    _run(invocation, transformer, {"lora": lora})

    assert len(text) >= 4
    assert text == [[1.0, 1.0, 0.0, 0.0, 0.0], [0.0] * 3] * (len(text) // 2)


def test_every_lora_reaches_its_own_region_with_its_own_weight() -> None:
    transformer = _transformer()
    loras = two_region_patches(transformer.x_embedder, _PREFIX, "x_embedder")
    records = record_two_region_factors(transformer.x_embedder)
    invocation = _flux2(
        transformer=two_region_transformer_field(_BASE),
        positive_text_conditioning=_prompt("two"),
        negative_text_conditioning=None,
        cfg_scale=1.0,
        width=96,
    )

    _run(invocation, transformer, loras)

    assert_two_region_factors(records)


@pytest.mark.parametrize(("weight", "counted"), [(1.0, 2), (0.0, 1)])
def test_region_loras_count_in_the_working_memory_estimate(monkeypatch, weight: float, counted: int) -> None:
    transformer = _transformer()
    lora = _bf16_lora(transformer, ["context_embedder"])
    estimate = flux2_denoise.estimate_flux2_denoise_working_memory
    counts: list[int] = []

    def record(*args: Any, **kwargs: Any):
        counts.append(kwargs["lora_count"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(flux2_denoise, "estimate_flux2_denoise_working_memory", record)
    field = transformer_field(
        _BASE, regional_lora_field(_BASE, weight), loras=[LoRAField(lora=model_id("global", _BASE), weight=1.0)]
    )

    _run(_flux2(transformer=field), transformer, {"lora": lora, "global": lora})

    assert counts == [counted]


def test_reference_images_are_refused_before_the_model_loads() -> None:
    context = _context(None, {})

    with pytest.raises(ValueError, match="regional LoRAs cannot be combined with reference images"):
        _flux2(kontext_conditioning=_KONTEXT)._run_diffusion(context)

    assert context.models.loads == []


def test_a_region_lora_of_weight_zero_is_not_refused() -> None:
    field = transformer_field(_BASE, regional_lora_field(_BASE, 0.0))

    _flux2(transformer=field, kontext_conditioning=_KONTEXT)._validate_regional_lora_combination()


def _loader_context(lora_variant: Flux2VariantType | None = None) -> SimpleNamespace:
    configs = {
        "lora": SimpleNamespace(name="style", variant=lora_variant),
        "main": SimpleNamespace(variant=Flux2VariantType.Klein9B),
    }
    warnings: list[str] = []
    return SimpleNamespace(
        models=SimpleNamespace(exists=lambda _key: True, get_config=configs.__getitem__),
        logger=SimpleNamespace(warning=warnings.append),
        warnings=warnings,
    )


def _encoder(loras: list[LoRAField]) -> Qwen3EncoderField:
    part = model_id("encoder", BaseModelType.Any, ModelType.Qwen3Encoder)
    return Qwen3EncoderField(tokenizer=part, text_encoder=part, loras=loras)


def _loader(**kwargs: Any) -> Flux2KleinRegionalLoRALoaderInvocation:
    values: dict[str, Any] = {"id": "1", "lora": model_id("lora", _BASE), "weight": 0.5}
    values.update(kwargs)
    return Flux2KleinRegionalLoRALoaderInvocation(mask=TensorField(tensor_name="left"), **values)


def test_loader_adds_a_regional_lora_and_a_plain_one_to_the_encoder() -> None:
    transformer, encoder = transformer_field(_BASE), _encoder([])

    output = _loader(transformer=transformer, qwen3_encoder=encoder).invoke(_loader_context())

    assert output.transformer.loras == []
    assert output.transformer.regional_loras == [regional_lora_field(_BASE, 0.5)]
    assert output.qwen3_encoder.loras == [LoRAField(lora=model_id("lora", _BASE), weight=0.5)]
    assert transformer.regional_loras == [] and encoder.loras == []


def test_loader_refuses_a_lora_the_encoder_already_has() -> None:
    encoder = _encoder([LoRAField(lora=model_id("lora", _BASE), weight=1.0)])

    with pytest.raises(ValueError, match="already applied"):
        _loader(qwen3_encoder=encoder).invoke(_loader_context())


def test_loader_refuses_a_dev_lora() -> None:
    with pytest.raises(ValueError, match=r"is a FLUX.2 \[dev\] LoRA"):
        _loader(transformer=transformer_field(_BASE)).invoke(_loader_context(Flux2VariantType.Dev))


def _global_loader() -> Flux2KleinLoRALoaderInvocation:
    return Flux2KleinLoRALoaderInvocation(id="1", lora=model_id("lora", _BASE), transformer=transformer_field(_BASE))


def _collection_loader() -> Flux2KleinLoRACollectionLoader:
    lora = LoRAField(lora=model_id("lora", _BASE), weight=1.0)
    return Flux2KleinLoRACollectionLoader(id="1", loras=[lora], transformer=transformer_field(_BASE))


@pytest.mark.parametrize(
    "loader", [lambda: _loader(transformer=transformer_field(_BASE)), _global_loader, _collection_loader]
)
@pytest.mark.parametrize(("variant", "warned"), [(Flux2VariantType.Klein4B, True), (Flux2VariantType.Klein9B, False)])
def test_loader_warns_of_a_lora_of_the_other_klein_size(loader, variant: Flux2VariantType, warned: bool) -> None:
    context = _loader_context(variant)

    loader().invoke(context)

    assert bool(context.warnings) is warned


def test_loader_refuses_a_transformer_of_another_family() -> None:
    with pytest.raises(ValueError, match="for flux2 models, but the model 'main' is for flux models"):
        _loader(transformer=transformer_field(BaseModelType.Flux)).invoke(_loader_context())
