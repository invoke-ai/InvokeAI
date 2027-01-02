from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torchvision.transforms.functional import to_pil_image

from invokeai.app.invocations.anima.anima_denoise import AnimaDenoiseInvocation
from invokeai.app.invocations.anima.anima_ip_adapter import AnimaIPAdapterField
from invokeai.app.invocations.anima.anima_lllite import AnimaLLLiteField
from invokeai.app.invocations.anima.anima_lora_loader import AnimaRegionalLoRALoaderInvocation
from invokeai.app.invocations.fields import AnimaConditioningField, TensorField
from invokeai.app.invocations.model import LoRAField, Qwen3EncoderField, RegionalLoRAField
from invokeai.backend.anima.ip_adapter import AnimaIPAdapter, anima_ip_adapter_lora
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.anima_lora_constants import ANIMA_LORA_TRANSFORMER_PREFIX
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import AnimaConditioningInfo, ConditioningFieldData
from tests.fixtures.anima_regional_lora import (
    anima_linear_names,
    random_anima_lora,
    tiny_anima_transformer,
    tiny_lllite,
)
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

_BASE = BaseModelType.Anima
_MODULE = "invokeai.app.invocations.anima.anima_denoise"
# The left half of a 4x4 token grid, row by row.
_LEFT = [1.0, 1.0, 0.0, 0.0] * 4
_IMAGE_LAYER = "blocks.0.self_attn.q_proj"
_TEXT_LAYER = "blocks.0.cross_attn.k_proj"
_GRID_LAYER = "blocks.0.mlp.layer1"
# Every prompt is one block of this many context tokens.
_PROMPT = 512


def _regional_lora(weight: float = 1.0, mask: str = "left") -> RegionalLoRAField:
    return regional_lora_field(_BASE, weight, mask)


def _prompt(name: str, mask: str | None = None) -> AnimaConditioningField:
    return AnimaConditioningField(conditioning_name=name, mask=TensorField(tensor_name=mask) if mask else None)


def _invocation(**kwargs: Any) -> AnimaDenoiseInvocation:
    values: dict[str, Any] = {
        "latents": None,
        "noise": None,
        "denoise_mask": None,
        "denoising_start": 0.0,
        "denoising_end": 1.0,
        "add_noise": True,
        "transformer": transformer_field(_BASE, _regional_lora()),
        "positive_conditioning": [_prompt("a", "left"), _prompt("b", "right")],
        # The same length as the positive prompts, in the other order.
        "negative_conditioning": [_prompt("b", "right"), _prompt("a", "left")],
        "guidance_scale": 3.0,
        # A 4x4 token grid.
        "width": 64,
        "height": 64,
        "steps": 2,
        "seed": 1,
        "control_lllite": None,
        "ip_adapter": None,
        "scheduler": "euler",
    }
    values.update(kwargs)
    return AnimaDenoiseInvocation.model_construct(**values)


def _conditionings() -> dict[str, ConditioningFieldData]:
    # As many T5 tokens as the context has, so that no context token is zero padding, on which no LoRA shows.
    generator = torch.Generator().manual_seed(3)
    return {
        name: ConditioningFieldData(
            conditionings=[
                AnimaConditioningInfo(
                    qwen3_embeds=torch.randn((length, 16), generator=generator),
                    t5xxl_ids=torch.randint(0, 32, (_PROMPT,), generator=generator),
                )
            ]
        )
        for name, length in (("a", 2), ("b", 3))
    }


def _context(transformer_info: ModelInfo, loras: dict[str, Any], **kwargs: Any) -> SimpleNamespace:
    transformer_info.config.format = ModelFormat.Checkpoint
    context = node_context(
        transformer=transformer_info,
        loras=loras,
        config=SimpleNamespace(format=ModelFormat.Checkpoint),
        conditionings=_conditionings(),
        **kwargs,
    )
    context.logger.info = lambda _message: None
    context.logger.error = lambda message: pytest.fail(message)
    return context


@pytest.fixture(autouse=True)
def _cpu_float32(monkeypatch):
    monkeypatch.setattr(f"{_MODULE}.TorchDevice.choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(f"{_MODULE}.TorchDevice.choose_anima_inference_dtype", lambda _device: torch.float32)


def _denoise(invocation: AnimaDenoiseInvocation, context: SimpleNamespace) -> torch.Tensor:
    with torch.no_grad():
        return invocation._run_diffusion(context)


def _run(invocation: AnimaDenoiseInvocation, names: list[str], num_blocks: int = 2):
    transformer = tiny_anima_transformer(num_blocks)
    lora = random_anima_lora(transformer, seed=5, names=names)
    records = {
        name: record_token_factors(transformer.get_submodule(name), lora.layers[ANIMA_LORA_TRANSFORMER_PREFIX + name])
        for name in names
    }
    _denoise(invocation, _context(ModelInfo(transformer), {"lora": lora}))
    return records


def _text(*weights: float) -> list[float]:
    return [weight for weight in weights for _ in range(_PROMPT)]


def test_each_pass_gets_the_weights_of_its_own_prompts() -> None:
    records = _run(_invocation(), [_TEXT_LAYER, _IMAGE_LAYER, _GRID_LAYER])

    # The LoRA's region is the left half. Positive: the left prompt's tokens, then the right one's.
    assert records[_TEXT_LAYER] == [_text(1.0, 0.0), _text(0.0, 1.0)] * 2
    assert records[_IMAGE_LAYER] == [_LEFT] * 4
    assert records[_GRID_LAYER] == [_LEFT] * 4


def test_passes_of_different_length_and_a_global_negative() -> None:
    records = _run(_invocation(negative_conditioning=_prompt("a")), [_TEXT_LAYER])

    assert records[_TEXT_LAYER] == [_text(1.0, 0.0), _text(0.0)] * 2


def test_the_region_holds_on_the_masked_and_the_unmasked_blocks_of_regional_prompting() -> None:
    names = [f"blocks.{block}.cross_attn.{projection}" for block in (0, 1) for projection in ("q_proj", "v_proj")]
    records = _run(_invocation(steps=1), names)

    for block in (0, 1):
        assert records[f"blocks.{block}.cross_attn.q_proj"] == [_LEFT] * 2
        assert records[f"blocks.{block}.cross_attn.v_proj"] == [_text(1.0, 0.0), _text(0.0, 1.0)]


@pytest.mark.parametrize("scheduler", ["heun", "dpmpp_2m"])
def test_the_scheduler_driven_loop_switches_the_text_weights_too(scheduler: str) -> None:
    records = _run(_invocation(scheduler=scheduler), [_TEXT_LAYER])[_TEXT_LAYER]

    assert records and records == [_text(1.0, 0.0), _text(0.0, 1.0)] * (len(records) // 2)


@pytest.mark.parametrize(
    ("width", "height", "grid_width"),
    # 72 pixels are 9 latent columns, which the transformer pads to 10, so 5 tokens.
    [(96, 64, 6), (72, 64, 5)],
)
def test_the_grid_of_a_non_square_image(width: int, height: int, grid_width: int) -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(1.0, "top_half")),
        positive_conditioning=_prompt("a"),
        negative_conditioning=None,
        guidance_scale=1.0,
        width=width,
        height=height,
        steps=1,
    )
    records = _run(invocation, [_IMAGE_LAYER, _GRID_LAYER, "x_embedder.proj.1", "final_layer.linear"])

    top_half = [1.0] * (2 * grid_width) + [0.0] * (2 * grid_width)
    assert all(record == [top_half] for record in records.values())


def test_every_lora_reaches_its_own_region_with_its_own_weight() -> None:
    transformer = tiny_anima_transformer()
    loras = two_region_patches(transformer.get_submodule(_IMAGE_LAYER), ANIMA_LORA_TRANSFORMER_PREFIX, _IMAGE_LAYER)
    records = record_two_region_factors(transformer.get_submodule(_IMAGE_LAYER))
    invocation = _invocation(transformer=two_region_transformer_field(_BASE), width=96, height=64)

    _denoise(invocation, _context(ModelInfo(transformer), loras))

    assert_two_region_factors(records)


def test_a_lora_of_weight_zero_does_not_shift_the_regions_of_those_after_it() -> None:
    fields = (_regional_lora(0.0, "right"), _regional_lora(1.0, "left"))

    records = _run(_invocation(transformer=transformer_field(_BASE, *fields), steps=1), [_IMAGE_LAYER])

    assert records[_IMAGE_LAYER] == [_LEFT] * 2


def test_loras_that_share_a_mask_keep_their_own_weights() -> None:
    transformer = tiny_anima_transformer()
    loras = two_region_patches(transformer.get_submodule(_IMAGE_LAYER), ANIMA_LORA_TRANSFORMER_PREFIX, _IMAGE_LAYER)
    records = record_two_region_factors(transformer.get_submodule(_IMAGE_LAYER))
    # The two on the shared mask come first: a region per LoRA rather than per mask would give the second the wrong one.
    fields = [
        regional_lora_field(_BASE, weight, mask, key)
        for key, mask, weight in (("top", "top_half", 0.5), ("global", "top_half", 0.75), ("left", "left_third", 1.0))
    ]
    invocation = _invocation(transformer=transformer_field(_BASE, *fields), width=96, height=64, steps=1)

    _denoise(invocation, _context(ModelInfo(transformer), loras))

    # One row per LoRA as `two_region_patches` orders them: left, top, global.
    expected = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 4, [0.5] * 12 + [0.0] * 12, [0.75] * 12 + [0.0] * 12])
    assert records
    for factors in records:
        torch.testing.assert_close(factors, expected, atol=1e-3, rtol=0)


def _latents(
    *,
    regional: list[RegionalLoRAField] | None = None,
    loras: list[LoRAField] | None = None,
    transformer: torch.nn.Module | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    transformer = tiny_anima_transformer() if transformer is None else transformer
    models = {"lora": random_anima_lora(transformer, seed=5), "lllite": tiny_lllite(_LLLITE_MODULES)}
    kwargs.setdefault("positive_conditioning", _prompt("a"))
    kwargs.setdefault("negative_conditioning", _prompt("b"))
    invocation = _invocation(
        transformer=transformer_field(_BASE, *(regional or []), loras=loras), width=96, height=64, **kwargs
    )
    full = torch.ones(1, 64, 96, dtype=torch.bool)
    context = _context(ModelInfo(transformer), models, tensors={"full": full, "ip": torch.ones(1, 3, 4)})
    generator = torch.Generator().manual_seed(9)
    context.images = SimpleNamespace(
        get_pil=lambda _name, _mode: to_pil_image(torch.rand((3, 64, 96), generator=generator))
    )
    _add_ip_adapter_services(context)
    return _denoise(invocation, context)


_LLLITE_MODULES = [
    "lllite_dit_blocks_0_self_attn_q_proj",
    "lllite_dit_blocks_0_cross_attn_q_proj",
    "lllite_dit_blocks_0_mlp_layer1",
]
_LLLITE = AnimaLLLiteField(
    image_name="control", control_model=model_id("lllite", _BASE, ModelType.ControlNet), weight=1.0
)
_IP_ADAPTER = AnimaIPAdapterField(
    tokens_name="ip", image_name="ref", ip_adapter_model=model_id("ipa", _BASE, ModelType.IPAdapter)
)


def _ip_adapter_checkpoint() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    sd: dict[str, torch.Tensor] = {}
    for block in range(2):
        for key, shape in (("ip_k_proj", (32, 4)), ("ip_v_proj", (32, 4)), ("adaln_ip.1", (32, 32))):
            sd[f"blocks.{block}.{key}.weight"] = torch.randn(shape, generator=generator) * 0.3
            sd[f"blocks.{block}.{key}.bias"] = torch.zeros(shape[0])
    sd["lora.base_model.model.blocks.0.cross_attn.q_proj.lora_A.weight"] = torch.randn((2, 32), generator=generator)
    sd["lora.base_model.model.blocks.0.cross_attn.q_proj.lora_B.weight"] = torch.randn((32, 2), generator=generator)
    return sd


def _add_ip_adapter_services(context: SimpleNamespace) -> None:
    load = context.models.load

    def load_with_adapter(identifier):
        if identifier.key != "ipa":
            return load(identifier)
        info = ModelInfo(AnimaIPAdapter.from_state_dict(_ip_adapter_checkpoint()))
        info.config = SimpleNamespace(key="ipa", path="ipa")
        return info

    bundled = anima_ip_adapter_lora(_ip_adapter_checkpoint())
    context.models.load = load_with_adapter
    context.models.get_absolute_path = lambda _config: SimpleNamespace(name="ipa")
    context.models.load_local_model = lambda *_args, **_kwargs: ModelInfo(bundled)


def test_a_full_mask_equals_the_global_lora_bit_for_bit() -> None:
    # Also under both prompts of CFG, which are global and of which the negative has its own text weights.
    plain = _latents()
    global_latents = _latents(loras=[LoRAField(lora=model_id("lora", _BASE), weight=0.8)])

    assert not torch.allclose(global_latents, plain, atol=1e-2)
    assert torch.equal(_latents(regional=[_regional_lora(0.8, "full")]), global_latents)


@pytest.mark.parametrize("extra", ["control_lllite", "ip_adapter"])
def test_a_full_mask_equals_the_global_lora_next_to_another_adapter(extra: str) -> None:
    kwargs = {extra: {"control_lllite": _LLLITE, "ip_adapter": _IP_ADAPTER}[extra]}
    alone = _latents(**kwargs)
    global_latents = _latents(loras=[LoRAField(lora=model_id("lora", _BASE), weight=0.8)], **kwargs)
    effect = (global_latents - alone).abs().amax()
    regional = _latents(regional=[_regional_lora(0.8, "full")], **kwargs)

    assert not torch.allclose(alone, _latents(), atol=1e-3)
    assert effect > 1e-2
    # The IP-Adapter's bundled LoRA is added before a region LoRA and after a global one: the sums differ in rounding.
    torch.testing.assert_close(regional, global_latents, rtol=0, atol=float(effect) * 1e-3)


def test_a_region_lora_leaves_the_other_loras_merged_into_the_weights(monkeypatch) -> None:
    # As on a GPU, where a LoRA applied before every sidecar is merged into the weights.
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _: False))

    def weight_and_sidecars(regional: list[RegionalLoRAField]) -> tuple[torch.Tensor, int]:
        transformer = tiny_anima_transformer()
        # The one module that the user's global LoRA, the IP-Adapter's bundled one and the region LoRA all patch.
        module = transformer.get_submodule("blocks.0.cross_attn.q_proj")
        seen: list[tuple[torch.Tensor, int]] = []
        module.register_forward_pre_hook(lambda m, _: seen.append((m.weight.clone(), m.get_num_patches())))
        loras = [LoRAField(lora=model_id("lora", _BASE), weight=0.8)]
        _latents(loras=loras, regional=regional, ip_adapter=_IP_ADAPTER, transformer=transformer, steps=1)
        return seen[0]

    original = tiny_anima_transformer().get_submodule("blocks.0.cross_attn.q_proj").weight
    merged, none = weight_and_sidecars([])
    merged_beside_region, one = weight_and_sidecars([_regional_lora(0.5, "full")])

    assert not torch.allclose(merged, original, atol=1e-2)
    assert torch.equal(merged_beside_region, merged)
    assert (none, one) == (0, 1)


def test_weight_zero_neither_loads_nor_changes_anything() -> None:
    plain = _latents()

    assert torch.equal(_latents(regional=[_regional_lora(0.0, "full")]), plain)

    context = _context(ModelInfo(tiny_anima_transformer()), {})
    _denoise(_invocation(transformer=transformer_field(_BASE, _regional_lora(0.0)), steps=1), context)
    assert "lora" not in context.models.loads


@pytest.mark.parametrize(
    ("transformer_loras", "expected"),
    [
        (transformer_field(_BASE, _regional_lora()), _LEFT),
        (transformer_field(_BASE, loras=[LoRAField(lora=model_id("lora", _BASE), weight=1.0)]), [1.0] * 16),
    ],
    ids=["region", "global"],
)
def test_a_lora_of_a_shallower_anima_follows_its_blocks(transformer_loras, expected: list[float]) -> None:
    # Anima-2.9B keeps block 2 of the 28-block Anima at position 3.
    transformer = tiny_anima_transformer(40)
    lora = random_anima_lora(transformer, seed=5, names=["blocks.2.self_attn.q_proj"])
    records = record_token_factors(
        transformer.get_submodule("blocks.3.self_attn.q_proj"),
        lora.layers[f"{ANIMA_LORA_TRANSFORMER_PREFIX}blocks.2.self_attn.q_proj"],
    )

    context = _context(ModelInfo(transformer), {"lora": lora})
    load, messages = context.models.load, []

    def load_named(identifier):
        info = load(identifier)
        info.config.name = identifier.key
        return info

    context.models.load, context.logger.info = load_named, messages.append

    _denoise(_invocation(transformer=transformer_loras, steps=1), context)

    assert records == [expected] * 2
    assert any("trained on a 28-block Anima" in message for message in messages)


def test_layers_of_the_llm_adapter_are_not_applied() -> None:
    adapter_layer = "llm_adapter.blocks.0.cross_attn.k_proj"
    transformer = tiny_anima_transformer()
    assert adapter_layer in anima_linear_names(transformer, all_layers=True)
    lora = random_anima_lora(transformer, seed=5, names=[adapter_layer])
    records = record_token_factors(
        transformer.get_submodule(adapter_layer), lora.layers[ANIMA_LORA_TRANSFORMER_PREFIX + adapter_layer]
    )

    _denoise(_invocation(steps=1), _context(ModelInfo(transformer), {"lora": lora}))

    assert records and all(set(record) == {0.0} for record in records)


def _encoder(loras: list[LoRAField]) -> Qwen3EncoderField:
    encoder = model_id("encoder", BaseModelType.Any, ModelType.Qwen3Encoder)
    return Qwen3EncoderField(
        tokenizer=encoder.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
        text_encoder=encoder.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
        loras=loras,
    )


def _loader_context(base: BaseModelType = _BASE, model_type: ModelType = ModelType.LoRA) -> SimpleNamespace:
    return SimpleNamespace(
        models=SimpleNamespace(
            exists=lambda _key: True,
            get_config=lambda _key: SimpleNamespace(base=base, type=model_type),
        )
    )


def _loader(**kwargs: Any) -> AnimaRegionalLoRALoaderInvocation:
    values: dict[str, Any] = {
        "id": "1",
        "lora": model_id("lora", _BASE),
        "weight": 0.5,
        "mask": TensorField(tensor_name="left"),
    }
    values.update(kwargs)
    return AnimaRegionalLoRALoaderInvocation(**values)


def test_node_adds_a_regional_lora_to_the_transformer_and_a_plain_one_to_the_encoder() -> None:
    transformer, encoder = transformer_field(_BASE), _encoder([])

    output = _loader(transformer=transformer, qwen3_encoder=encoder).invoke(_loader_context())

    assert output.transformer.loras == []
    assert output.transformer.regional_loras == [_regional_lora(0.5)]
    assert [(lora.lora.key, lora.weight) for lora in output.qwen3_encoder.loras] == [("lora", 0.5)]
    assert transformer.regional_loras == [] and encoder.loras == []


def test_node_takes_one_lora_for_two_regions_of_the_transformer() -> None:
    transformer = transformer_field(_BASE, _regional_lora())

    output = _loader(transformer=transformer, mask=TensorField(tensor_name="right")).invoke(_loader_context())

    assert [lora.mask.tensor_name for lora in output.transformer.regional_loras] == ["left", "right"]
    assert output.qwen3_encoder is None


def test_node_refuses_a_lora_the_encoder_already_has() -> None:
    encoder = _encoder([LoRAField(lora=model_id("lora", _BASE), weight=1.0)])

    with pytest.raises(ValueError, match="already applied"):
        _loader(qwen3_encoder=encoder).invoke(_loader_context())


@pytest.mark.parametrize(
    ("base", "model_type"), [(BaseModelType.StableDiffusionXL, ModelType.LoRA), (_BASE, ModelType.ControlNet)]
)
def test_node_refuses_a_model_that_is_no_anima_lora(base: BaseModelType, model_type: ModelType) -> None:
    with pytest.raises(ValueError, match="not an Anima LoRA"):
        _loader(transformer=transformer_field(_BASE)).invoke(_loader_context(base, model_type))


def test_node_refuses_a_lora_identifier_of_another_family() -> None:
    with pytest.raises(ValueError, match="for anima models, but the LoRA 'lora' is for z-image models"):
        _loader(lora=model_id("lora", BaseModelType.ZImage)).invoke(_loader_context())


def test_node_refuses_a_transformer_of_another_family() -> None:
    with pytest.raises(ValueError, match="for anima models, but the model 'main' is for z-image models"):
        _loader(transformer=transformer_field(BaseModelType.ZImage)).invoke(_loader_context())
