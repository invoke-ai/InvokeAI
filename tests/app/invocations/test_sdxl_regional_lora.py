"""The regional LoRA loader node and what the denoise nodes do with its output."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.fields import ConditioningField, LatentsField, TensorField
from invokeai.app.invocations.metadata import unwrap_metadata_value
from invokeai.app.invocations.model import (
    CLIPField,
    LoRAField,
    ModelIdentifierField,
    RegionalLoRAField,
    SDXLRegionalLoRALoaderInvocation,
    UNetField,
)
from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation
from invokeai.app.invocations.sd.tiled_multi_diffusion_denoise_latents import TiledMultiDiffusionDenoiseLatents
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SDXLConditioningInfo
from invokeai.backend.stable_diffusion.diffusion.regional_lora_data import RegionalLoRAData
from invokeai.backend.stable_diffusion.diffusion.unet_attention_patcher import UNetAttentionPatcher
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.regional_lora import CROSS_ATTENTION_DIM, random_lora, tiny_sdxl_unet


def _model(key: str, type: ModelType = ModelType.LoRA) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=key, name=key, base=BaseModelType.StableDiffusionXL, type=type)


def _unet_field(**kwargs) -> UNetField:
    return UNetField(
        unet=_model("unet", ModelType.Main), scheduler=_model("scheduler", ModelType.Main), loras=[], **kwargs
    )


def _clip_field(*lora_keys: str) -> CLIPField:
    return CLIPField(
        tokenizer=_model("tokenizer", ModelType.Main),
        text_encoder=_model("encoder", ModelType.Main),
        skipped_layers=0,
        loras=[LoRAField(lora=_model(key), weight=1.0) for key in lora_keys],
    )


def _loader(**kwargs) -> SDXLRegionalLoRALoaderInvocation:
    return SDXLRegionalLoRALoaderInvocation(
        id="1", lora=_model("style"), weight=0.5, mask=TensorField(tensor_name="mask"), **kwargs
    )


def test_loader_limits_the_unet_lora_to_the_mask_and_leaves_its_inputs_alone():
    unet, clip, clip2 = _unet_field(), _clip_field(), _clip_field()

    output = _loader(unet=unet, clip=clip, clip2=clip2).invoke(MagicMock())

    assert output.unet.loras == []
    assert output.unet.regional_loras == [
        RegionalLoRAField(lora=_model("style"), weight=0.5, mask=TensorField(tensor_name="mask"))
    ]
    assert output.clip.loras == output.clip2.loras == [LoRAField(lora=_model("style"), weight=0.5)]
    assert unet.regional_loras == [] and clip.loras == [] and clip2.loras == []


@pytest.mark.parametrize("field", ["clip", "clip2"])
def test_loader_refuses_a_lora_the_clip_already_has(field):
    with pytest.raises(Exception, match=f"already applied to {field}"):
        _loader(**{field: _clip_field("style")}).invoke(MagicMock())


def test_loader_refuses_an_unknown_lora():
    context = MagicMock()
    context.models.exists.return_value = False

    with pytest.raises(Exception, match="Unknown lora"):
        _loader(unet=_unet_field()).invoke(context)


def test_loras_with_one_mask_share_a_region():
    masks = {"left": torch.zeros(1, 16, 16), "right": torch.ones(16, 16, dtype=torch.bool)}
    # Seven of 16 columns, so that the region ends inside a column of the latent.
    masks["left"][..., :7] = 0.9
    context = MagicMock()
    context.tensors.load.side_effect = masks.__getitem__
    loras = [
        RegionalLoRAField(lora=_model(name), weight=1.0, mask=TensorField(tensor_name=mask))
        for name, mask in [("a", "left"), ("b", "right"), ("c", "left")]
    ]

    data, regions = DenoiseLatentsInvocation._prep_regional_loras(context, loras, 4, 6)

    assert [(lora.lora.key, region) for lora, region in regions] == [("a", 0), ("b", 1), ("c", 0)]
    assert data.num_copies == 3
    left = data.spatial_masks[0].resize(4, 6, torch.device("cpu"), torch.float32)
    assert left[0, 0, 0].tolist() == pytest.approx([1, 1, 2 / 3, 0, 0, 0])
    # The loaded tensor is cached, so the standardization must not have changed it.
    assert masks["left"].max() == pytest.approx(0.9)


def test_hidiffusion_is_refused_before_any_model_loads():
    context = MagicMock()
    lora = RegionalLoRAField(lora=_model("a"), weight=1.0, mask=TensorField(tensor_name="mask"))
    node = DenoiseLatentsInvocation.model_construct(hidiffusion=True, unet=_unet_field(regional_loras=[lora]))

    with pytest.raises(ValueError, match="HiDiffusion"):
        node.invoke(context)

    context.models.load.assert_not_called()


def test_tiled_denoise_refuses_region_loras():
    lora = RegionalLoRAField(lora=_model("a"), weight=1.0, mask=TensorField(tensor_name="mask"))
    node = TiledMultiDiffusionDenoiseLatents.model_construct(unet=_unet_field(regional_loras=[lora]))

    with pytest.raises(ValueError, match="tiled"):
        node.invoke(MagicMock())


def _denoise_context(unet, loras: dict[str, object], saved: dict[str, torch.Tensor]) -> MagicMock:
    conditioning = SDXLConditioningInfo(
        embeds=torch.randn(1, 7, CROSS_ATTENTION_DIM, generator=torch.Generator().manual_seed(1)),
        pooled_embeds=torch.ones(1, 16),
        add_time_ids=torch.tensor([[64.0, 64.0, 0.0, 0.0, 64.0, 64.0]]),
    )
    scheduler_config = SimpleNamespace(
        config={"beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear"}
    )
    tensors = {
        "noise": torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0)),
        "mask": torch.ones(1, 64, 64),
    }

    def load(identifier: ModelIdentifierField):
        if identifier.key == "unet":
            return SimpleNamespace(model_on_device=lambda: nullcontext((None, unet)))
        if identifier.key == "scheduler":
            return nullcontext(scheduler_config)
        return SimpleNamespace(model=loras[identifier.key], model_in_ram=nullcontext)

    context = MagicMock()
    context.models.load.side_effect = load
    context.models.get_config.return_value = SimpleNamespace(
        base=BaseModelType.StableDiffusionXL, prediction_type="epsilon"
    )
    context.tensors.load.side_effect = lambda name: tensors[name]
    context.tensors.save.side_effect = lambda tensor: saved.setdefault("latents", tensor) is None or "latents"
    context.conditioning.load.return_value = SimpleNamespace(conditionings=[conditioning])
    context.config.get.return_value = SimpleNamespace(fp16_accumulation=False)
    return context


def test_denoise_node_applies_region_loras(monkeypatch):
    monkeypatch.setattr(TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cpu")))
    unet = tiny_sdxl_unet()
    loras = {"a": random_lora(unet, seed=2), "b": random_lora(unet, seed=3)}

    def run(global_keys: list[str], region_keys: list[str]) -> torch.Tensor:
        saved: dict[str, torch.Tensor] = {}
        field = _unet_field(
            regional_loras=[
                RegionalLoRAField(lora=_model(key), weight=1.0, mask=TensorField(tensor_name="mask"))
                for key in region_keys
            ]
        )
        field.loras = [LoRAField(lora=_model(key), weight=1.0) for key in global_keys]
        node = DenoiseLatentsInvocation(
            id="1",
            unet=field,
            positive_conditioning=ConditioningField(conditioning_name="positive"),
            negative_conditioning=ConditioningField(conditioning_name="negative"),
            noise=LatentsField(latents_name="noise"),
            steps=2,
        )
        output = node.invoke(_denoise_context(unet, loras, saved))
        # Region LoRAs are not listed among the image's LoRAs: a recall would apply them everywhere.
        assert [entry["model"]["key"] for entry in output.metadata.root.get("loras", [])] == global_keys
        return saved["latents"]

    both_global = run(["a", "b"], [])
    assert (both_global - run(["a"], [])).abs().mean() > 1
    # One way adds the LoRA to the weights, the other to the output. The latents reach 50 here, and the CPUs in CI round
    # them differently by up to 2e-4.
    torch.testing.assert_close(run(["a"], ["b"]), both_global, atol=2e-3, rtol=0)


@pytest.mark.parametrize("dumped", [False, True])
def test_a_unet_with_region_loras_is_unwrapped_for_core_labels_and_kept_for_custom_ones(dumped):
    lora = RegionalLoRAField(lora=_model("a"), weight=1.0, mask=TensorField(tensor_name="mask"))
    plain, regional = _unet_field(), _unet_field(regional_loras=[lora])
    if dumped:
        plain, regional = plain.model_dump(), regional.model_dump()
    unet_id = _unet_field().unet

    def unwrap(value, label: str):
        result = unwrap_metadata_value(value, label=label)
        return ModelIdentifierField.model_validate(result) if result is not value else result

    assert unwrap(regional, "model") == unet_id
    assert unwrap(plain, "my_unet") == unet_id
    assert unwrap(regional, "my_unet") is regional


@pytest.mark.parametrize("field", ["hidiffusion", "tiled"])
def test_a_region_lora_of_weight_zero_is_not_refused(monkeypatch, field: str):
    lora = RegionalLoRAField(lora=_model("a"), weight=0.0, mask=TensorField(tensor_name="mask"))
    unet = _unet_field(regional_loras=[lora])
    context = MagicMock()
    # Past the refusal, the first thing either node does is to load something.
    context.tensors.load.side_effect = context.models.load.side_effect = LookupError
    context.latents.load.side_effect = LookupError
    if field == "hidiffusion":
        node = DenoiseLatentsInvocation.model_construct(hidiffusion=True, unet=unet)
        monkeypatch.setattr(DenoiseLatentsInvocation, "validate_hidiffusion_ratio_order", lambda _self: None)
    else:
        node = TiledMultiDiffusionDenoiseLatents.model_construct(unet=unet, tile_height=64, tile_width=64)

    with pytest.raises(Exception) as error:
        node.invoke(context)

    assert "egional LoRA" not in str(error.value)


@pytest.mark.parametrize("wrong", ["LoRA", "model"])
def test_loader_refuses_another_family(wrong: str):
    unet, lora = _unet_field(), _model("style")
    if wrong == "LoRA":
        lora = lora.model_copy(update={"base": BaseModelType.StableDiffusion1})
    else:
        unet.unet = unet.unet.model_copy(update={"base": BaseModelType.StableDiffusion1})
    node = SDXLRegionalLoRALoaderInvocation(id="1", lora=lora, mask=TensorField(tensor_name="mask"), unet=unet)

    with pytest.raises(ValueError, match=f"for sdxl models, but the {wrong} .* is for sd-1 models"):
        node.invoke(MagicMock())


def _channel_lora(unet: torch.nn.Module, channel: int) -> ModelPatchRaw:
    """A `conv_in` LoRA that adds the sum of the kernel's window to one output channel of its own."""
    up = torch.zeros(unet.conv_in.out_channels, 1, 1, 1)
    up[channel] = 1.0
    layer = LoRALayer(up=up, mid=None, down=torch.ones(1, unet.conv_in.in_channels, 3, 3), alpha=None, bias=None)
    return ModelPatchRaw({"lora_unet_conv_in": layer})


def test_every_lora_reaches_its_own_region_with_its_own_weight(monkeypatch):
    monkeypatch.setattr(TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cpu")))
    unet = tiny_sdxl_unet()
    loras = {key: _channel_lora(unet, channel) for channel, key in enumerate(["left", "top", "global"])}
    records: list[torch.Tensor] = []

    def record(module: torch.nn.Conv2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        x = inputs[0]
        residual = output - module._conv_forward(x, module.weight, module.bias)
        window_sums = torch.nn.functional.conv2d(x, torch.ones(1, x.shape[1], 3, 3), padding=1)
        records.append(residual[:, :3] / window_sums)

    unet.conv_in.register_forward_hook(record)

    # A 96x64 image: a latent 12 wide and 8 high.
    masks = {"left_third": torch.zeros(1, 64, 96), "top_half": torch.zeros(1, 64, 96)}
    masks["left_third"][:, :, :32] = 1.0
    masks["top_half"][:, :32, :] = 1.0
    field = _unet_field(
        regional_loras=[
            RegionalLoRAField(lora=_model("left"), weight=1.0, mask=TensorField(tensor_name="left_third")),
            RegionalLoRAField(lora=_model("top"), weight=0.5, mask=TensorField(tensor_name="top_half")),
            # Not among `loras`, so that loading it fails.
            RegionalLoRAField(lora=_model("off"), weight=0.0, mask=TensorField(tensor_name="top_half")),
        ]
    )
    field.loras = [LoRAField(lora=_model("global"), weight=0.75)]
    node = DenoiseLatentsInvocation(
        id="1",
        unet=field,
        positive_conditioning=ConditioningField(conditioning_name="positive"),
        negative_conditioning=ConditioningField(conditioning_name="negative"),
        noise=LatentsField(latents_name="noise"),
        steps=2,
    )
    context = _denoise_context(unet, loras, {})
    tensors = {"noise": torch.randn(1, 4, 8, 12, generator=torch.Generator().manual_seed(0)), **masks}
    context.tensors.load.side_effect = tensors.__getitem__

    node.invoke(context)

    expected = torch.zeros(3, 8, 12)
    expected[0, :, :4] = 1.0
    expected[1, :4, :] = 0.5
    expected[2] = 0.75
    assert records
    for factors in records:
        torch.testing.assert_close(factors, expected.expand_as(factors), atol=1e-3, rtol=0)


def test_ip_adapter_attention_processors_get_the_region_data():
    data = RegionalLoRAData([torch.ones(1, 1, 8, 8)])
    weights = SimpleNamespace(get_attention_processor_weights=lambda _index: MagicMock())
    ip_adapter = {"ip_adapter": SimpleNamespace(attn_weights=weights), "target_blocks": ["up"], "method": "full"}
    patcher = UNetAttentionPatcher([ip_adapter], regional_lora_data=data)

    processors = patcher._prepare_attention_processors(tiny_sdxl_unet())

    assert any(name.endswith("attn2.processor") for name in processors)
    assert all(processor._regional_lora_data is data for processor in processors.values())
