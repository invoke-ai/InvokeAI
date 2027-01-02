"""Region LoRAs through the FLUX.1 denoise node and loader."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from invokeai.app.invocations.fields import (
    FluxConditioningField,
    FluxKontextConditioningField,
    FluxReduxConditioningField,
    ImageField,
    TensorField,
)
from invokeai.app.invocations.flux.flux_denoise import FluxDenoiseInvocation
from invokeai.app.invocations.flux.flux_lora_loader import FluxRegionalLoRALoaderInvocation
from invokeai.app.invocations.model import CLIPField, ControlLoRAField, LoRAField, T5EncoderField
from invokeai.backend.flux.extensions.regional_prompting_extension import RegionalPromptingExtension
from invokeai.backend.model_manager.taxonomy import BaseModelType, FluxVariantType, ModelFormat, ModelType
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.flux_control_lora_layer import FluxControlLoRALayer
from invokeai.backend.patches.layers.full_layer import FullLayer
from invokeai.backend.patches.lora_conversions.flux_lora_constants import FLUX_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, FLUXConditioningInfo
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.flux_regional_lora import tiny_flux
from tests.fixtures.sequence_regional_lora import (
    ModelInfo,
    assert_two_region_factors,
    model_id,
    node_context,
    random_lora,
    random_lora_layer,
    record_token_factors,
    record_two_region_factors,
    regional_lora_field,
    transformer_field,
    two_region_patches,
    two_region_transformer_field,
)

_BASE = BaseModelType.Flux
_PREFIX = FLUX_LORA_TRANSFORMER_PREFIX
# A 4x4 token grid, of which the region is the left half.
_LEFT = [1.0, 1.0, 0.0, 0.0] * 4
_KONTEXT = FluxKontextConditioningField(image=ImageField(image_name="ref"))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch) -> None:
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    # Masked prompts make the attention mask from a matmul in bf16; the stand-in forward does not use it.
    monkeypatch.setattr(RegionalPromptingExtension, "_prepare_restricted_attn_mask", lambda *_args: None)


def _transformer() -> torch.nn.Module:
    """A tiny FLUX whose forward runs only the layers the tests look at, at float32: the node computes in bf16, in
    which CPU matmuls must not run."""
    transformer = tiny_flux()

    def forward(img: torch.Tensor, txt: torch.Tensor, **_: Any) -> torch.Tensor:
        transformer.img_in(img.float())
        transformer.txt_in(txt.float())
        joint = transformer.single_blocks[0].linear1
        joint(torch.ones(1, txt.shape[1] + img.shape[1], joint.in_features))
        return img.new_zeros(*img.shape[:2], 64)

    transformer.forward = forward
    return transformer


def _prompt(name: str, mask: str | None = None) -> FluxConditioningField:
    return FluxConditioningField(conditioning_name=name, mask=TensorField(tensor_name=mask) if mask else None)


def _context(transformer: Any, loras: dict[str, ModelPatchRaw]) -> SimpleNamespace:
    conditionings = {
        name: ConditioningFieldData(
            conditionings=[FLUXConditioningInfo(clip_embeds=torch.ones(1, 8), t5_embeds=torch.ones(1, length, 8))]
        )
        for name, length in (("two", 2), ("three", 3))
    }
    config = SimpleNamespace(
        base=_BASE, type=ModelType.Main, format=ModelFormat.Checkpoint, variant=FluxVariantType.Dev
    )
    return node_context(
        transformer=ModelInfo(transformer),
        loras=loras,
        config=config,
        conditionings=conditionings,
        tensors={"redux": torch.ones(1, 2, 8)},
    )


def _flux(**kwargs: Any) -> FluxDenoiseInvocation:
    values: dict[str, Any] = {
        "transformer": transformer_field(_BASE, regional_lora_field(_BASE)),
        "positive_text_conditioning": [_prompt("two", "left"), _prompt("three", "right")],
        # The same total length as the positive prompts, in the other order.
        "negative_text_conditioning": [_prompt("three", "right"), _prompt("two", "left")],
        "cfg_scale": 3.0,
        "width": 64,
        "height": 64,
        "num_steps": 2,
    }
    values.update(kwargs)
    return FluxDenoiseInvocation(id="1", **values)


def _run(invocation: FluxDenoiseInvocation, transformer: Any, loras: dict[str, ModelPatchRaw]) -> None:
    with torch.no_grad():
        invocation._run_diffusion(_context(transformer, loras))


def test_passes_get_the_weights_of_their_own_prompts_and_redux() -> None:
    transformer = _transformer()
    names = ["txt_in", "single_blocks.0.linear1", "img_in"]
    lora = random_lora(transformer, _PREFIX, 5, names)
    text, joint, image = (
        record_token_factors(transformer.get_submodule(name), lora.layers[_PREFIX + name]) for name in names
    )
    redux = FluxReduxConditioningField(
        conditioning=TensorField(tensor_name="redux"), mask=TensorField(tensor_name="left")
    )

    _run(_flux(redux_conditioning=redux), transformer, {"lora": lora})

    # The redux tokens follow the positive prompts, and are not part of the negative pass.
    positive = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    negative = [0.0, 0.0, 0.0, 1.0, 1.0]
    assert text == [positive, negative] * 2
    assert joint == [positive + _LEFT, negative + _LEFT] * 2
    assert image == [_LEFT] * 4


def test_every_lora_reaches_its_own_region_with_its_own_weight() -> None:
    transformer = _transformer()
    loras = two_region_patches(transformer.img_in, _PREFIX, "img_in")
    records = record_two_region_factors(transformer.img_in)
    invocation = _flux(
        transformer=two_region_transformer_field(_BASE),
        positive_text_conditioning=_prompt("two"),
        negative_text_conditioning=None,
        cfg_scale=1.0,
        width=96,
    )

    _run(invocation, transformer, loras)

    assert_two_region_factors(records)


def test_a_region_lora_of_weight_zero_is_not_loaded() -> None:
    transformer = _transformer()
    context = _context(transformer, {"lora": random_lora(transformer, _PREFIX, 5, ["img_in"])})
    field = transformer_field(_BASE, regional_lora_field(_BASE), regional_lora_field(_BASE, 0.0, key="off"))

    with torch.no_grad():
        _flux(transformer=field)._run_diffusion(context)

    assert "lora" in context.models.loads and "off" not in context.models.loads


def test_control_lora_widens_img_in_beside_a_region_lora(monkeypatch) -> None:
    # As on a GPU, where a LoRA applied before every sidecar is merged into the weights.
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _: False))
    monkeypatch.setattr(
        FluxDenoiseInvocation,
        "_prep_structural_control_img_cond",
        lambda *_args: torch.ones(1, 16, 64, dtype=torch.bfloat16),
    )
    transformer = _transformer()
    layer = FluxControlLoRALayer(torch.ones(16, 2), None, torch.ones(2, 128), None, torch.zeros(16))
    control = ModelPatchRaw({f"{_PREFIX}img_in": layer})
    lora = random_lora(transformer, _PREFIX, 5, ["img_in"])
    invocation = _flux(
        control_lora=ControlLoRAField(lora=model_id("control", _BASE), img=ImageField(image_name="c"), weight=1.0)
    )

    _run(invocation, transformer, {"lora": lora, "control": control})

    assert transformer.img_in.weight.shape == (16, 64)


def test_the_node_leaves_out_an_img_in_layer_of_another_width() -> None:
    transformer = _transformer()
    generator = torch.Generator().manual_seed(1)
    lora = ModelPatchRaw(
        {
            f"{_PREFIX}img_in": random_lora_layer(16, 32, generator),
            f"{_PREFIX}txt_in": random_lora_layer(16, 8, generator),
        }
    )
    text = record_token_factors(transformer.txt_in, lora.layers[f"{_PREFIX}txt_in"])

    _run(_flux(), transformer, {"lora": lora})

    assert text[0] == [1.0, 1.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("is_flux_fill", [True, False])
def test_an_img_in_layer_without_an_input_width_is_left_out_on_fill_only(is_flux_fill: bool) -> None:
    patch = ModelPatchRaw({f"{_PREFIX}img_in": FullLayer(torch.zeros(16, 64), None)})
    context = SimpleNamespace(logger=SimpleNamespace(warning=lambda _message: None))

    result = FluxDenoiseInvocation._drop_misfit_img_in(context, patch, "x", 384 if is_flux_fill else 64, is_flux_fill)

    assert bool(result.layers) is not is_flux_fill


def test_kontext_reference_images_are_refused_before_the_model_loads() -> None:
    context = _context(None, {})
    # Global prompts.
    invocation = _flux(
        kontext_conditioning=_KONTEXT, positive_text_conditioning=_prompt("two"), negative_text_conditioning=None
    )

    with pytest.raises(ValueError, match="regional LoRAs cannot be combined with Kontext reference images"):
        invocation._run_diffusion(context)

    assert context.models.loads == []


def test_a_region_lora_of_weight_zero_is_not_refused() -> None:
    field = transformer_field(_BASE, regional_lora_field(_BASE, 0.0))

    _flux(transformer=field, kontext_conditioning=_KONTEXT)._validate_regional_lora_combination()


def _encoders(loras: list[LoRAField]) -> dict[str, Any]:
    part = model_id("encoder", BaseModelType.Any, ModelType.CLIPEmbed)
    return {
        "clip": CLIPField(tokenizer=part, text_encoder=part, loras=loras, skipped_layers=0),
        "t5_encoder": T5EncoderField(tokenizer=part, text_encoder=part, loras=loras),
    }


def _loader(**kwargs: Any) -> FluxRegionalLoRALoaderInvocation:
    values: dict[str, Any] = {"id": "1", "lora": model_id("lora", _BASE), "weight": 0.5}
    values.update(kwargs)
    return FluxRegionalLoRALoaderInvocation(mask=TensorField(tensor_name="left"), **values)


def _loader_context() -> SimpleNamespace:
    return SimpleNamespace(models=SimpleNamespace(exists=lambda _key: True))


def test_loader_adds_a_regional_lora_and_plain_ones_to_the_encoders() -> None:
    transformer, encoders = transformer_field(_BASE), _encoders([])

    output = _loader(transformer=transformer, **encoders).invoke(_loader_context())

    plain = [LoRAField(lora=model_id("lora", _BASE), weight=0.5)]
    assert output.transformer.loras == []
    assert output.transformer.regional_loras == [regional_lora_field(_BASE, 0.5)]
    assert output.clip.loras == plain
    assert output.t5_encoder.loras == plain
    assert transformer.regional_loras == [] and all(encoder.loras == [] for encoder in encoders.values())


@pytest.mark.parametrize("field", ["clip", "t5_encoder"])
def test_loader_refuses_a_lora_an_encoder_already_has(field: str) -> None:
    encoder = _encoders([LoRAField(lora=model_id("lora", _BASE), weight=1.0)])[field]

    with pytest.raises(ValueError, match="already applied"):
        _loader(**{field: encoder}).invoke(_loader_context())


def test_loader_refuses_a_transformer_of_another_family() -> None:
    with pytest.raises(ValueError, match="for flux models, but the model 'main' is for flux2 models"):
        _loader(transformer=transformer_field(BaseModelType.Flux2)).invoke(_loader_context())
