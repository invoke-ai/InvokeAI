from types import SimpleNamespace
from typing import Any

import pytest
import torch

from invokeai.app.invocations.fields import TensorField, ZImageConditioningField
from invokeai.app.invocations.model import LoRAField, Qwen3EncoderField, RegionalLoRAField
from invokeai.app.invocations.z_image.z_image_denoise import ZImageDenoiseInvocation
from invokeai.app.invocations.z_image.z_image_lora_loader import (
    ZImageLoRACollectionLoader,
    ZImageLoRALoaderInvocation,
    ZImageRegionalLoRALoaderInvocation,
)
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
    ZImageVariantType,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.z_image_lora_constants import Z_IMAGE_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, ZImageConditioningInfo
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
from tests.fixtures.z_image_regional_lora import random_z_image_lora, tiny_z_image_transformer

_GIB = 2**30
_BASE = BaseModelType.ZImage
# The left half of the 6x4 token grid of a 96x64 image, and the 8 tokens that pad it to 32.
_LEFT = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 4 + [0.0] * 8
_IMAGE_LAYERS = ("all_x_embedder.2-1", "noise_refiner.0.attention.to_q")
_TEXT_LAYERS = ("cap_embedder.1", "context_refiner.0.attention.to_q")
_JOINT_LAYERS = ("layers.0.attention.to_q", "layers.1.attention.to_q", "all_final_layer.2-1.linear")


def _text(*weights: float) -> list[float]:
    """The weights of a caption's tokens and of the tokens that pad it to 32."""
    return [*weights, *[0.0] * (32 - len(weights))]


def _regional_lora(weight: float = 1.0, mask: str = "left", **settings: float) -> RegionalLoRAField:
    return regional_lora_field(_BASE, weight, mask).model_copy(update=settings)


def _prompt(name: str, mask: str | None = None) -> ZImageConditioningField:
    return ZImageConditioningField(conditioning_name=name, mask=TensorField(tensor_name=mask) if mask else None)


def _invocation(**kwargs: Any) -> ZImageDenoiseInvocation:
    values: dict[str, Any] = {
        "transformer": transformer_field(_BASE, _regional_lora()),
        "positive_conditioning": [_prompt("two", "left"), _prompt("three", "right")],
        # The same total length as the positive prompts, in the other order.
        "negative_conditioning": [_prompt("three", "right"), _prompt("two", "left")],
        "guidance_scale": 3.0,
        # Not square.
        "width": 96,
        "height": 64,
        "steps": 2,
        "seed": 1,
    }
    values.update(kwargs)
    return ZImageDenoiseInvocation.model_construct(**values)


def _context(transformer_info: ModelInfo, loras: dict[str, ModelPatchRaw], **kwargs: Any):
    generator = torch.Generator().manual_seed(2)
    conditionings = {
        name: ConditioningFieldData(
            conditionings=[ZImageConditioningInfo(prompt_embeds=torch.randn(length, 32, generator=generator))]
        )
        for name, length in (("two", 2), ("three", 3))
    }
    return node_context(
        transformer=transformer_info,
        loras=loras,
        config=SimpleNamespace(format=ModelFormat.Checkpoint, variant=None),
        conditionings=conditionings,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _cpu_float32(monkeypatch):
    device = "invokeai.app.invocations.z_image.z_image_denoise.TorchDevice"
    monkeypatch.setattr(f"{device}.choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(f"{device}.choose_bfloat16_safe_dtype", lambda _device: torch.float32)


def _run(invocation: ZImageDenoiseInvocation, names: tuple[str, ...]):
    transformer = tiny_z_image_transformer()
    lora = random_z_image_lora(transformer, seed=5, names=list(names))
    records = {
        name: record_token_factors(
            transformer.get_submodule(name), lora.layers[f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}{name}"]
        )
        for name in names
    }
    invocation._run_diffusion(_context(ModelInfo(transformer), {"lora": lora}))
    return records


def _columns(*columns: int) -> list[int]:
    """The image tokens in these columns of the 6 wide, 4 high token grid."""
    return [index for index in range(24) if index % 6 in columns]


def _attention_outputs(invocation: ZImageDenoiseInvocation, block: int, disturbed: list[int]) -> list[torch.Tensor]:
    """Per pass, what the attention of main block `block` gives the image tokens, with other values in the image tokens
    `disturbed` at the block's input."""
    transformer = tiny_z_image_transformer()
    outputs: list[torch.Tensor] = []

    def disturb(_module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        unified = args[0].clone()
        noise = torch.randn(unified[:, disturbed].shape, generator=torch.Generator().manual_seed(3))
        unified[:, disturbed] = noise
        return (unified, *args[1:])

    if disturbed:
        transformer.layers[block].register_forward_pre_hook(disturb)
    transformer.layers[block].attention.register_forward_hook(
        lambda _module, _args, output: outputs.append(output[0, :24].clone())
    )
    lora = random_z_image_lora(transformer, seed=5)
    invocation._run_diffusion(_context(ModelInfo(transformer), {"lora": lora}))
    return outputs


def _changed(invocation: ZImageDenoiseInvocation, block: int, disturbed: list[int]) -> list[list[bool]]:
    """Per pass, for each column of the token grid, whether disturbing the tokens `disturbed` changed its attention."""
    plain, changed = (_attention_outputs(invocation, block, tokens) for tokens in ([], disturbed))
    return [
        [bool((after - before)[_columns(column)].abs().amax() > 1e-6) for column in range(6)]
        for before, after in zip(plain, changed, strict=True)
    ]


# The region is the left three columns. Its soft border, by default one token wide, is the columns 2 and 3.
@pytest.mark.parametrize(
    ("transition", "seeing_the_outside", "seeing_the_inside"),
    [(0.0, [], []), (0.1, [2], [3])],
    ids=["hard edge", "default soft border"],
)
@pytest.mark.parametrize(
    ("positive", "negative"),
    [
        (_prompt("two"), _prompt("three")),
        ([_prompt("two", "left"), _prompt("three", "right")], _prompt("three")),
        (_prompt("two"), _prompt("three", "left")),
    ],
    ids=["no regional prompt", "regional positive", "regional negative"],
)
def test_a_region_lora_splits_the_image_self_attention_of_every_other_block(
    positive: Any, negative: Any, transition: float, seeing_the_outside: list[int], seeing_the_inside: list[int]
) -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(transition=transition)),
        positive_conditioning=positive,
        negative_conditioning=negative,
        steps=1,
    )
    inside, outside = _columns(0, 1, 2), _columns(3, 4, 5)

    outside_disturbed = _changed(invocation, 0, outside)
    inside_disturbed = _changed(invocation, 0, inside)

    assert len(outside_disturbed) == len(inside_disturbed) == 2  # both guidance passes
    for columns in outside_disturbed:
        assert [column for column in range(3) if columns[column]] == seeing_the_outside
    for columns in inside_disturbed:
        assert [column for column in range(3, 6) if columns[column]] == seeing_the_inside
    # The next block has no attention mask.
    assert all(all(columns) for columns in _changed(invocation, 1, outside))


def _mask_per_forward(invocation: ZImageDenoiseInvocation) -> list[tuple[bool, bool]]:
    """Per forward, whether the first main block got an attention mask, and whether it splits the image."""
    transformer = tiny_z_image_transformer()
    seen: list[tuple[bool, bool]] = []

    def record(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        bias = args[1]
        seen.append((bias is not None, bias is not None and bool((bias[0, 0, :24, :24] != 0).any())))

    transformer.layers[0].register_forward_pre_hook(record)
    lora = random_z_image_lora(transformer, seed=5)
    invocation._run_diffusion(_context(ModelInfo(transformer), {"lora": lora}))
    return seen


# Heun evaluates each of its four steps twice, but the last one only once: both evaluations belong to the step.
@pytest.mark.parametrize(("scheduler", "evaluations"), [("euler", (1, 1)), ("heun", (2, 2)), ("lcm", (1, 1))])
def test_separation_is_the_share_of_the_steps_that_are_split(scheduler: str, evaluations: tuple[int, int]) -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(separation=0.5)),
        positive_conditioning=_prompt("two"),
        negative_conditioning=_prompt("three"),
        scheduler=scheduler,
        steps=4,
    )

    seen = _mask_per_forward(invocation)

    first_two = 2 * sum(evaluations)  # two passes each
    assert len(seen) > first_two
    assert seen == [(True, True)] * first_two + [(False, False)] * (len(seen) - first_two)


def test_the_prompt_mask_stays_when_the_image_opens_up() -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(separation=0.5)),
        positive_conditioning=[_prompt("two", "left"), _prompt("three", "right")],
        negative_conditioning=_prompt("three"),
        steps=2,
    )

    # Positive, negative, and again.
    assert _mask_per_forward(invocation) == [(True, True), (True, True), (True, False), (False, False)]


@pytest.mark.parametrize(("separation", "split_steps"), [(0.0, 0), (0.1, 1), (1.0, 4)])
def test_separation_ends_and_at_least_one_step(separation: float, split_steps: int) -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(separation=separation)),
        positive_conditioning=_prompt("two"),
        negative_conditioning=None,
        steps=4,
    )

    assert _mask_per_forward(invocation) == [(True, True)] * split_steps + [(False, False)] * (4 - split_steps)


def _image_attention_per_step(*fields: RegionalLoRAField) -> list[torch.Tensor]:
    """Which image token the first main block lets attend to which, per step of two."""
    transformer = tiny_z_image_transformer()
    images: list[torch.Tensor] = []
    transformer.layers[0].register_forward_pre_hook(lambda _m, args: images.append(args[1][0, 0, :24, :24] == 0))
    invocation = _invocation(
        transformer=transformer_field(_BASE, *fields),
        positive_conditioning=_prompt("two"),
        negative_conditioning=None,
        steps=2,
    )
    invocation._run_diffusion(_context(ModelInfo(transformer), {"lora": random_z_image_lora(transformer, seed=5)}))
    return images


# The left third and the top half of the token grid. They overlap, by half of the left third.
_A = torch.tensor([1, 1, 0, 0, 0, 0] * 4).bool()
_B = torch.tensor([1] * 12 + [0] * 12).bool()
# Both borders: tokens in both regions see both, tokens in one see that region.
_BOTH_BORDERS = torch.where(
    (_A & _B)[:, None],
    (_A | _B)[None, :],
    torch.where(_A[:, None], _A[None, :], torch.where(_B[:, None], _B[None, :], ~(_A | _B)[None, :])),
)
# The left third's border alone: the top half is still its partner.
_LEFT_BORDER = (_A[:, None] == _A[None, :]) | (_B[:, None] & _B[None, :])


@pytest.mark.parametrize(
    ("separation", "first_step"),
    [(0.5, _BOTH_BORDERS), (0.0, _LEFT_BORDER)],
    ids=["ends after a step", "never splits"],
)
def test_every_region_keeps_its_own_separation(separation: float, first_step: torch.Tensor) -> None:
    images = _image_attention_per_step(
        _regional_lora(mask="left_third", transition=0.0),
        _regional_lora(mask="top_half", transition=0.0, separation=separation),
    )

    assert torch.equal(images[0], first_step)
    assert torch.equal(images[1], _LEFT_BORDER)
    # Attention only opens.
    assert not (images[0] & ~images[1]).any()


def test_loras_on_a_shared_mask_keep_their_own_settings() -> None:
    images = _image_attention_per_step(
        _regional_lora(mask="left_third", transition=0.0, separation=0.5),
        _regional_lora(mask="top_half", transition=0.0, separation=0.5),
        _regional_lora(mask="left_third", transition=0.0),
    )

    assert torch.equal(images[0], _BOTH_BORDERS)
    assert torch.equal(images[1], _LEFT_BORDER)


# 1.4 and 2.8 of 4 steps.
@pytest.mark.parametrize(("separation", "split_steps"), [(0.35, 1), (0.7, 3)])
def test_the_number_of_split_steps_is_rounded(separation: float, split_steps: int) -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(separation=separation)),
        positive_conditioning=_prompt("two"),
        negative_conditioning=None,
        steps=4,
    )

    assert [split for _, split in _mask_per_forward(invocation)] == [True] * split_steps + [False] * (4 - split_steps)


def test_separation_is_a_share_of_the_steps_that_run() -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, _regional_lora(separation=0.5)),
        positive_conditioning=_prompt("two"),
        negative_conditioning=None,
        steps=4,
        denoising_end=0.5,
    )

    assert [split for _, split in _mask_per_forward(invocation)] == [True, False]


def test_a_weight_zero_region_lora_before_an_active_one() -> None:
    fields = (_regional_lora(0.0, "right"), _regional_lora(1.0, "left"))
    name = "noise_refiner.0.attention.to_q"

    records = _run(_invocation(transformer=transformer_field(_BASE, *fields), steps=1), (name,))

    assert records[name] == [_LEFT] * 2


def test_the_padding_is_outside_a_region_that_holds_the_last_image_token() -> None:
    name = "noise_refiner.0.attention.to_q"

    records = _run(_invocation(transformer=transformer_field(_BASE, _regional_lora(mask="right")), steps=1), (name,))

    assert records[name] == [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0] * 4 + [0.0] * 8] * 2


def test_loras_on_a_shared_mask_keep_their_own_weights() -> None:
    transformer = tiny_z_image_transformer()
    name = "noise_refiner.0.attention.to_q"
    loras = two_region_patches(transformer.get_submodule(name), Z_IMAGE_LORA_TRANSFORMER_PREFIX, name)
    records = record_two_region_factors(transformer.get_submodule(name))
    fields = [
        regional_lora_field(_BASE, weight, mask, key)
        for key, mask, weight in (("left", "left_third", 1.0), ("top", "top_half", 0.5), ("global", "top_half", 0.75))
    ]

    _invocation(transformer=transformer_field(_BASE, *fields), steps=1)._run_diffusion(
        _context(ModelInfo(transformer), loras)
    )

    expected = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 4, [0.5] * 12 + [0.0] * 12, [0.75] * 12 + [0.0] * 12])
    assert records
    for factors in records:
        torch.testing.assert_close(factors[:, :24], expected, atol=1e-3, rtol=0)


def test_region_loras_go_on_after_the_global_ones(monkeypatch) -> None:
    # As on a GPU, where a LoRA applied before every sidecar is merged into the weights.
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _: False))
    transformer = tiny_z_image_transformer()
    module = transformer.get_submodule("layers.0.attention.to_q")
    original = module.weight.detach().clone()
    during: list[torch.Tensor] = []
    module.register_forward_pre_hook(lambda m, _args: during.append(m.weight.detach().clone()))
    field = transformer_field(_BASE, _regional_lora(), loras=[LoRAField(lora=model_id("global", _BASE), weight=1.0)])
    loras = {key: random_z_image_lora(transformer, seed=seed) for key, seed in (("lora", 5), ("global", 6))}

    _invocation(transformer=field, steps=1)._run_diffusion(_context(ModelInfo(transformer), loras))

    assert during and not torch.equal(during[0], original)
    assert torch.equal(module.weight, original)


@pytest.mark.parametrize("regional_loras", [(), (_regional_lora(0.0),), (_regional_lora(mask="full"),)])
def test_without_a_region_that_splits_the_image_no_attention_mask_is_passed(regional_loras: tuple) -> None:
    invocation = _invocation(
        transformer=transformer_field(_BASE, *regional_loras),
        positive_conditioning=_prompt("two"),
        negative_conditioning=_prompt("three"),
        steps=1,
    )
    transformer = tiny_z_image_transformer()
    masks: list[Any] = []
    transformer.layers[0].register_forward_pre_hook(lambda _module, args: masks.append(args[1]))
    tensors = {"full": torch.ones(1, 64, 64, dtype=torch.bool)}
    loras = {"lora": random_z_image_lora(transformer, seed=5)}

    invocation._run_diffusion(_context(ModelInfo(transformer), loras, tensors=tensors))

    assert masks == [None, None]


def test_a_full_region_equals_the_global_lora_bit_for_bit() -> None:
    def latents(transformer_value: Any) -> torch.Tensor:
        transformer = tiny_z_image_transformer()
        invocation = _invocation(
            transformer=transformer_value,
            positive_conditioning=_prompt("two"),
            negative_conditioning=_prompt("three"),
        )
        tensors = {"full": torch.ones(1, 64, 64, dtype=torch.bool)}
        loras = {"lora": random_z_image_lora(transformer, seed=5)}
        return invocation._run_diffusion(_context(ModelInfo(transformer), loras, tensors=tensors))

    plain = latents(transformer_field(_BASE))
    global_latents = latents(transformer_field(_BASE, loras=[LoRAField(lora=model_id("lora", _BASE), weight=1.0)]))

    assert (global_latents - plain).abs().amax() > 1e-2
    assert torch.equal(latents(transformer_field(_BASE, _regional_lora(mask="full"))), global_latents)


def test_the_mask_of_a_region_lora_alone_reaches_the_working_memory() -> None:
    def working_memory(mask: str) -> int:
        transformer = tiny_z_image_transformer()
        info = ModelInfo(transformer)
        invocation = _invocation(
            transformer=transformer_field(_BASE, _regional_lora(mask=mask)),
            positive_conditioning=_prompt("two"),
            negative_conditioning=None,
            steps=1,
        )
        tensors = {"full": torch.ones(1, 64, 64, dtype=torch.bool)}
        lora = random_z_image_lora(transformer, seed=5)
        invocation._run_diffusion(_context(info, {"lora": lora}, tensors=tensors))
        return info.working_memory.reservation_bytes

    assert working_memory("left") > working_memory("full")


# Heun evaluates each of its two steps twice, but the last one only once.
@pytest.mark.parametrize(("scheduler", "evaluations"), [("euler", 2), ("heun", 3), ("lcm", 2)])
def test_each_pass_gets_the_weights_of_its_own_prompts(scheduler: str, evaluations: int) -> None:
    records = _run(_invocation(scheduler=scheduler), (*_IMAGE_LAYERS, *_TEXT_LAYERS, *_JOINT_LAYERS))

    # The LoRA's region is the left half. Positive: 2 tokens of the left prompt, then 3 of the right one.
    positive = _text(1.0, 1.0, 0.0, 0.0, 0.0)
    negative = _text(0.0, 0.0, 0.0, 1.0, 1.0)
    for name in _IMAGE_LAYERS:
        assert records[name] == [_LEFT] * 2 * evaluations
    for name in _TEXT_LAYERS:
        assert records[name] == [positive, negative] * evaluations
    for name in _JOINT_LAYERS:
        assert records[name] == [_LEFT + positive, _LEFT + negative] * evaluations


def test_passes_of_different_length_and_a_global_negative() -> None:
    records = _run(_invocation(negative_conditioning=_prompt("two")), (_JOINT_LAYERS[0],))

    assert records[_JOINT_LAYERS[0]] == [_LEFT + _text(1.0, 1.0), _LEFT + _text()] * 2


def test_every_lora_reaches_its_own_region_with_its_own_weight() -> None:
    transformer = tiny_z_image_transformer()
    name = "noise_refiner.0.attention.to_q"
    loras = two_region_patches(transformer.get_submodule(name), Z_IMAGE_LORA_TRANSFORMER_PREFIX, name)
    records = record_two_region_factors(transformer.get_submodule(name))
    invocation = _invocation(transformer=two_region_transformer_field(_BASE))

    invocation._run_diffusion(_context(ModelInfo(transformer), loras))

    assert_two_region_factors([factors[:, :24] for factors in records])
    # On the padding only the LoRA of the whole image acts.
    for factors in records:
        torch.testing.assert_close(factors[:, 24:], torch.tensor([[0.0], [0.0], [0.75]]).expand(3, 8))


def test_regional_loras_count_towards_the_working_memory() -> None:
    def working_memory(weight: float) -> int:
        transformer = tiny_z_image_transformer()
        info = ModelInfo(transformer)
        lora = random_z_image_lora(transformer, seed=5, names=[_JOINT_LAYERS[0]])
        invocation = _invocation(transformer=transformer_field(_BASE, _regional_lora(weight)), steps=1)
        context = _context(info, {"lora": lora})
        invocation._run_diffusion(context)
        assert ("lora" in context.models.loads) == (weight != 0)
        assert info.working_memory is not None
        return info.working_memory.reservation_bytes

    assert working_memory(1.0) - working_memory(0.0) >= int(0.5 * _GIB)


def _encoder(loras: list[LoRAField]) -> Qwen3EncoderField:
    encoder = model_id("encoder", BaseModelType.Any, ModelType.Qwen3Encoder)
    return Qwen3EncoderField(
        tokenizer=encoder.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
        text_encoder=encoder.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
        loras=loras,
    )


def _loader_context(
    variant: ZImageVariantType | None = None,
    base: BaseModelType = _BASE,
    model_type: ModelType = ModelType.LoRA,
) -> SimpleNamespace:
    """The loaders' services. The stored record of `lora` is what is given, and `main` is a Turbo model."""
    configs = {
        "lora": SimpleNamespace(name="style", variant=variant, base=base, type=model_type),
        "main": SimpleNamespace(variant=ZImageVariantType.Turbo),
    }
    warnings: list[str] = []
    return SimpleNamespace(
        models=SimpleNamespace(exists=lambda _key: True, get_config=configs.__getitem__),
        logger=SimpleNamespace(warning=warnings.append),
        warnings=warnings,
    )


def _loader(**kwargs: Any) -> ZImageRegionalLoRALoaderInvocation:
    values: dict[str, Any] = {
        "id": "1",
        "lora": model_id("lora", _BASE),
        "weight": 0.5,
        "mask": TensorField(tensor_name="left"),
    }
    values.update(kwargs)
    return ZImageRegionalLoRALoaderInvocation(**values)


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
    ("kwargs", "message"),
    [
        ({"lora": model_id("lora", BaseModelType.Krea2)}, "but the LoRA 'lora' is for krea-2 models"),
        ({"transformer": transformer_field(BaseModelType.Krea2)}, "but the model 'main' is for krea-2 models"),
    ],
)
def test_node_refuses_another_family(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _loader(**kwargs).invoke(_loader_context())


@pytest.mark.parametrize(
    "context",
    [_loader_context(base=BaseModelType.Flux), _loader_context(model_type=ModelType.Main)],
    ids=["a FLUX record", "a main model"],
)
def test_node_checks_the_stored_record(context: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="is not a Z-Image LoRA"):
        _loader(transformer=transformer_field(_BASE)).invoke(context)


def test_node_passes_on_the_region_settings() -> None:
    output = _loader(transformer=transformer_field(_BASE), transition=0.3, separation=0.5).invoke(_loader_context())

    assert output.transformer.regional_loras == [_regional_lora(0.5, transition=0.3, separation=0.5)]


@pytest.mark.parametrize("variant", list(ZImageVariantType))
@pytest.mark.parametrize("kind", ["regional", "global", "collection"])
def test_loaders_warn_of_a_lora_of_the_other_variant(kind: str, variant: ZImageVariantType) -> None:
    lora = LoRAField(lora=model_id("lora", _BASE), weight=1.0)
    node = {
        "regional": lambda: _loader(transformer=transformer_field(_BASE)),
        "global": lambda: ZImageLoRALoaderInvocation(id="1", lora=lora.lora, transformer=transformer_field(_BASE)),
        "collection": lambda: ZImageLoRACollectionLoader(id="1", loras=[lora], transformer=transformer_field(_BASE)),
    }[kind]()
    context = _loader_context(variant)

    node.invoke(context)

    assert bool(context.warnings) is (variant is not ZImageVariantType.Turbo)
