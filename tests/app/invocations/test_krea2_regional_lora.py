from types import SimpleNamespace
from typing import Any

import pytest
import torch

from invokeai.app.invocations.fields import Krea2ConditioningField, LatentsField, TensorField
from invokeai.app.invocations.krea2.krea2_denoise import Krea2DenoiseInvocation
from invokeai.app.invocations.krea2.krea2_lora_loader import Krea2RegionalLoRALoaderInvocation
from invokeai.app.invocations.model import LoRAField, Qwen3VLEncoderField, RegionalLoRAField
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.patches.lora_conversions.krea2_lora_constants import KREA2_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, Krea2ConditioningInfo
from tests.fixtures.krea2_regional_lora import random_krea2_lora, tiny_krea2_transformer
from tests.fixtures.sequence_regional_lora import (
    ModelInfo,
    assert_two_region_factors,
    model_id,
    node_context,
    record_token_factors,
    record_two_region_factors,
    regional_lora_field,
    transformer_field,
    two_region_patches,
    two_region_transformer_field,
)

_GIB = 2**30
_LEFT = [1.0, 1.0, 0.0, 0.0] * 4
_TEXT_LAYER = "txt_in.linear_1"
_JOINT_LAYER = "transformer_blocks.0.attn.to_q"


_BASE = BaseModelType.Krea2


def _regional_lora(weight: float = 1.0, mask: str = "left") -> RegionalLoRAField:
    return regional_lora_field(_BASE, weight, mask)


def _prompt(name: str, mask: str | None = None) -> Krea2ConditioningField:
    return Krea2ConditioningField(conditioning_name=name, mask=TensorField(tensor_name=mask) if mask else None)


def _invocation(**kwargs: Any) -> Krea2DenoiseInvocation:
    values: dict[str, Any] = {
        "transformer": transformer_field(_BASE, _regional_lora()),
        "positive_conditioning": [_prompt("two", "left"), _prompt("three", "right")],
        # The same total length as the positive prompts, in the other order.
        "negative_conditioning": [_prompt("three", "right"), _prompt("two", "left")],
        "cfg_scale": 3.0,
        # A 4x4 token grid.
        "width": 64,
        "height": 64,
        "steps": 2,
        "seed": 1,
        "shift": 1.15,
        "denoising_start": 0.0,
        "denoising_end": 1.0,
    }
    values.update(kwargs)
    return Krea2DenoiseInvocation.model_construct(**values)


def _context(tmp_path, transformer_info: ModelInfo, loras: dict[str, ModelPatchRaw], **kwargs: Any):
    conditionings = {
        name: ConditioningFieldData(conditionings=[Krea2ConditioningInfo(prompt_embeds=torch.ones(1, length, 12, 8))])
        for name, length in (("two", 2), ("three", 3))
    }
    context = node_context(
        transformer=transformer_info,
        loras=loras,
        config=SimpleNamespace(format=ModelFormat.Checkpoint, variant=None),
        conditionings=conditionings,
        **kwargs,
    )
    context.models.get_absolute_path = lambda _config: tmp_path
    return context


@pytest.fixture(autouse=True)
def _cpu_float32(monkeypatch):
    device = "invokeai.app.invocations.krea2.krea2_denoise.TorchDevice"
    monkeypatch.setattr(f"{device}.choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(f"{device}.choose_bfloat16_safe_dtype", lambda _device: torch.float32)


def _run(tmp_path, invocation: Krea2DenoiseInvocation, names: list[str]):
    transformer = tiny_krea2_transformer()
    lora = random_krea2_lora(transformer, seed=5, names=names)
    records = {
        name: record_token_factors(transformer.get_submodule(name), lora.layers[f"lora_transformer-{name}"])
        for name in names
    }
    with torch.no_grad():
        invocation._run_diffusion(_context(tmp_path, ModelInfo(transformer), {"lora": lora}))
    return records


def test_each_pass_gets_the_weights_of_its_own_prompts(tmp_path) -> None:
    records = _run(tmp_path, _invocation(), [_TEXT_LAYER, _JOINT_LAYER])

    # The LoRA's region is the left half. Positive: 2 tokens of the left prompt, then 3 of the right one.
    positive = [1.0, 1.0, 0.0, 0.0, 0.0]
    negative = [0.0, 0.0, 0.0, 1.0, 1.0]
    assert records[_TEXT_LAYER] == [positive, negative] * 2
    assert records[_JOINT_LAYER] == [positive + _LEFT, negative + _LEFT] * 2


def test_passes_of_different_length_and_a_global_negative(tmp_path) -> None:
    records = _run(tmp_path, _invocation(negative_conditioning=_prompt("two")), [_JOINT_LAYER])

    assert records[_JOINT_LAYER] == [[1.0, 1.0, 0.0, 0.0, 0.0, *_LEFT], [0.0, 0.0, *_LEFT]] * 2


def test_every_lora_reaches_its_own_region_with_its_own_weight(tmp_path) -> None:
    transformer = tiny_krea2_transformer()
    loras = two_region_patches(transformer.get_submodule("img_in"), KREA2_LORA_TRANSFORMER_PREFIX, "img_in")
    records = record_two_region_factors(transformer.get_submodule("img_in"))
    invocation = _invocation(transformer=two_region_transformer_field(_BASE), width=96, height=64)

    with torch.no_grad():
        invocation._run_diffusion(_context(tmp_path, ModelInfo(transformer), loras))

    assert_two_region_factors(records)


def test_regional_loras_count_towards_the_working_memory(tmp_path) -> None:
    def working_memory(weight: float) -> int:
        transformer = tiny_krea2_transformer()
        info = ModelInfo(transformer)
        lora = random_krea2_lora(transformer, seed=5, names=[_TEXT_LAYER])
        invocation = _invocation(transformer=transformer_field(_BASE, _regional_lora(weight)), steps=1)
        context = _context(tmp_path, info, {"lora": lora}, lora_file_size=4 * _GIB)
        with torch.no_grad():
            invocation._run_diffusion(context)
        assert ("lora" in context.models.loads) == (weight != 0)
        assert info.working_memory is not None
        return info.working_memory.reservation_bytes

    assert working_memory(1.0) - working_memory(0.0) >= int(0.5 * _GIB)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"style_reference": SimpleNamespace(style_strength=0.5)}, "style reference"),
        # Unmasked: reference latents refuse masked prompts on their own.
        (
            {"reference_latents": LatentsField(latents_name="ref"), "positive_conditioning": _prompt("two")},
            "reference latents",
        ),
        ({"control_lora": SimpleNamespace(weight=1.0)}, "Control LoRA"),
    ],
)
def test_unsupported_combinations_are_refused_before_the_model_loads(tmp_path, kwargs: dict, message: str) -> None:
    context = _context(tmp_path, ModelInfo(None), {})
    if "reference_latents" in kwargs:
        kwargs = {**kwargs, "negative_conditioning": _prompt("two")}

    with pytest.raises(ValueError, match=f"regional LoRAs cannot be combined with.*{message}"):
        _invocation(**kwargs)._run_diffusion(context)

    assert context.models.loads == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"style_reference": SimpleNamespace(style_strength=0.0)},
        {"control_lora": SimpleNamespace(weight=0.0)},
        {
            "transformer": transformer_field(_BASE, _regional_lora(0.0)),
            "control_lora": SimpleNamespace(weight=1.0),
        },
    ],
)
def test_inactive_features_are_not_refused(kwargs: dict) -> None:
    _invocation(**kwargs)._validate_regional_lora_combination()


def _encoder(loras: list[LoRAField]) -> Qwen3VLEncoderField:
    encoder = model_id("encoder", BaseModelType.Any, ModelType.Qwen3VLEncoder)
    return Qwen3VLEncoderField(
        tokenizer=encoder.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
        text_encoder=encoder.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
        loras=loras,
    )


def _loader_context(base: BaseModelType = BaseModelType.Krea2) -> SimpleNamespace:
    return SimpleNamespace(
        models=SimpleNamespace(
            exists=lambda _key: True,
            get_config=lambda _key: SimpleNamespace(base=base, type=ModelType.LoRA),
        )
    )


def _loader(**kwargs: Any) -> Krea2RegionalLoRALoaderInvocation:
    values: dict[str, Any] = {
        "id": "1",
        "lora": model_id("lora", _BASE),
        "weight": 0.5,
        "mask": TensorField(tensor_name="left"),
    }
    values.update(kwargs)
    return Krea2RegionalLoRALoaderInvocation(**values)


def test_node_adds_a_regional_lora_to_the_transformer_and_a_plain_one_to_the_encoder() -> None:
    transformer, encoder = transformer_field(_BASE), _encoder([])

    output = _loader(transformer=transformer, qwen3_vl_encoder=encoder).invoke(_loader_context())

    assert output.transformer.loras == []
    assert output.transformer.regional_loras == [_regional_lora(0.5)]
    assert [(lora.lora.key, lora.weight) for lora in output.qwen3_vl_encoder.loras] == [("lora", 0.5)]
    assert transformer.regional_loras == [] and encoder.loras == []


def test_node_takes_one_lora_for_two_regions_of_the_transformer() -> None:
    transformer = transformer_field(_BASE, _regional_lora())

    output = _loader(transformer=transformer, mask=TensorField(tensor_name="right")).invoke(_loader_context())

    assert [lora.mask.tensor_name for lora in output.transformer.regional_loras] == ["left", "right"]
    assert output.qwen3_vl_encoder is None


def test_node_refuses_a_lora_the_encoder_already_has() -> None:
    encoder = _encoder([LoRAField(lora=model_id("lora", _BASE), weight=1.0)])

    with pytest.raises(ValueError, match="already applied"):
        _loader(qwen3_vl_encoder=encoder).invoke(_loader_context())


def test_node_refuses_a_lora_of_another_base() -> None:
    with pytest.raises(ValueError, match="not Krea-2"):
        _loader(transformer=transformer_field(_BASE)).invoke(_loader_context(BaseModelType.StableDiffusionXL))


def test_node_refuses_a_transformer_of_another_family() -> None:
    with pytest.raises(ValueError, match="for krea-2 models, but the model 'main' is for z-image models"):
        _loader(transformer=transformer_field(BaseModelType.ZImage)).invoke(_loader_context())
