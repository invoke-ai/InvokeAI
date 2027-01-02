from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.sensenova import sensenova
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo


def test_prompt_loads_only_tokenizer(monkeypatch):
    identifier = ModelIdentifierField(
        key="sensenova",
        hash="test-hash",
        name="SenseNova",
        base=BaseModelType.SenseNova,
        type=ModelType.Main,
    )

    context = MagicMock()
    context.models.get_config.return_value = identifier

    tokenizer = MagicMock()
    tokenizer.init_kwargs = {"sensenova_template": "neo1_0"}

    handle = context.models.load.return_value
    handle.model_in_ram.return_value.__enter__.return_value = tokenizer

    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=torch.tensor([[1, 2, 3]]),
        unconditional_input_ids=torch.tensor([[4, 5]]),
    )

    tokenize = MagicMock(return_value=conditioning)
    monkeypatch.setattr(sensenova, "tokenize_prompt", tokenize)

    context.conditioning.save.return_value = "saved-conditioning"

    invocation = sensenova.SenseNovaPromptInvocation(
        id="prompt",
        model=identifier,
        prompt="A mountain lake",
    )

    result = invocation.invoke(context)

    context.models.load.assert_called_once_with(identifier, SubModelType.Tokenizer)

    handle.model_in_ram.assert_called_once_with()
    tokenize.assert_called_once_with(tokenizer, "A mountain lake", "neo1_0")

    saved = context.conditioning.save.call_args.args[0]
    assert saved.conditionings[0] is conditioning

    assert result.conditioning.conditioning_name == "saved-conditioning"
    assert result.conditioning.model == identifier
    assert result.conditioning.prompt == "A mountain lake"


@pytest.fixture
def editing_prompt():
    identifier = ModelIdentifierField(
        key="sensenova",
        hash="test-hash",
        name="SenseNova",
        base=BaseModelType.SenseNova,
        type=ModelType.Main,
    )
    context = MagicMock()
    context.models.get_config.return_value = identifier
    context.util.is_canceled.return_value = False
    context.images.get_pil.side_effect = [Image.new("RGB", (512, 512)), Image.new("RGB", (640, 512))]
    context.conditioning.save.return_value = "saved-edit"

    tower = MagicMock(spec=NEOVisionModel)
    tower.config = SimpleNamespace(
        patch_size=16,
        max_position_embeddings_vision=128,
        downsample_ratio=[0.5],
        num_channels=3,
        hidden_size=32,
        llm_hidden_size=[64],
    )
    vision_handle = MagicMock()
    vision_handle.model = tower
    vision_handle.compute_device = torch.device("cpu")
    tokenizer = MagicMock()
    tokenizer.init_kwargs = {"sensenova_template": "neo1_0"}
    tokenizer_handle = MagicMock()
    tokenizer_handle.model_in_ram.return_value.__enter__.return_value = tokenizer
    context.models.load.side_effect = lambda _, submodel: (
        vision_handle if submodel is SubModelType.VisionEncoder else tokenizer_handle
    )
    invocation = sensenova.SenseNovaPromptInvocation(
        id="prompt",
        model=identifier,
        prompt="Combine both references",
        reference_images=[ImageField(image_name="first"), ImageField(image_name="second")],
    )
    return invocation, context, tower, vision_handle, tokenizer


def test_edit_prompt_encodes_ordered_references_with_one_vision_lock(editing_prompt, monkeypatch):
    invocation, context, tower, handle, tokenizer = editing_prompt
    events = []

    @contextmanager
    def on_device():
        events.append(("lock",))
        try:
            yield None, tower
        finally:
            events.append(("unlock",))

    handle.model_on_device.side_effect = on_device
    first = torch.full((256, 64), 1, dtype=torch.bfloat16)
    second = torch.full((320, 64), 2, dtype=torch.bfloat16)
    features = iter((first, second))

    def encode(locked_tower, pixels, grid, *, device):
        assert locked_tower is tower
        assert device == torch.device("cpu")
        assert events[0] == ("lock",)
        assert ("unlock",) not in events
        events.append(("encode", grid.tolist()))
        return next(features)

    monkeypatch.setattr(sensenova, "encode_reference_patches", encode)
    saved_conditioning = SenseNovaConditioningInfo(torch.tensor([[1]]), torch.tensor([[2]]))

    def tokenize(actual_tokenizer, prompt, template, embeds, grids):
        assert events[-1] == ("unlock",)
        assert actual_tokenizer is tokenizer
        assert prompt == invocation.prompt
        assert template == "neo1_0"
        torch.testing.assert_close(embeds, torch.cat((first, second)))
        assert grids.tolist() == [[32, 32], [32, 40]]
        return saved_conditioning

    monkeypatch.setattr(sensenova, "tokenize_edit_prompt", tokenize)
    result = invocation.invoke(context)
    assert context.images.get_pil.call_args_list == [
        call("first", mode="RGBA"),
        call("second", mode="RGBA"),
    ]
    assert context.models.load.call_args_list == [
        call(invocation.model, SubModelType.VisionEncoder),
        call(invocation.model, SubModelType.Tokenizer),
    ]
    handle.model_on_device.assert_called_once_with()
    assert [event[0] for event in events] == ["lock", "encode", "encode", "unlock"]
    assert context.conditioning.save.call_args.args[0].conditionings[0] is saved_conditioning
    assert result.conditioning.conditioning_name == "saved-edit"


def test_edit_prompt_enforces_shared_budget_for_large_references(editing_prompt, monkeypatch):
    invocation, context, tower, handle, _ = editing_prompt
    context.images.get_pil.side_effect = [Image.new("RGB", (2048, 2048)), Image.new("RGB", (2048, 2048))]
    handle.model_on_device.return_value.__enter__.return_value = (None, tower)

    def encode(locked_tower, pixels, grid, *, device):
        assert grid.tolist() == [[90, 90]], "shared reference budget must reach the invocation"
        assert pixels.shape[0] == 90 * 90
        return torch.zeros((2025, 64), dtype=torch.bfloat16)

    monkeypatch.setattr(sensenova, "encode_reference_patches", encode)
    tokenize = MagicMock(return_value=SenseNovaConditioningInfo(torch.tensor([[1]]), torch.tensor([[2]])))
    monkeypatch.setattr(sensenova, "tokenize_edit_prompt", tokenize)

    invocation.invoke(context)

    assert context.images.get_pil.call_args_list == [call("first", mode="RGBA"), call("second", mode="RGBA")]
    assert tokenize.call_args.args[4].tolist() == [[90, 90], [90, 90]]
    assert tokenize.call_args.args[3].shape == (4050, 64)
    context.conditioning.save.assert_called_once()


def test_edit_prompt_cancel_between_references_does_not_save(editing_prompt, monkeypatch):
    invocation, context, tower, handle, _ = editing_prompt
    handle.model_on_device.return_value.__enter__.return_value = (None, tower)

    def encode(*args, **kwargs):
        context.util.is_canceled.return_value = True
        return torch.zeros((256, 64), dtype=torch.bfloat16)

    monkeypatch.setattr(sensenova, "encode_reference_patches", encode)
    with pytest.raises(CanceledException):
        invocation.invoke(context)
    context.images.get_pil.assert_called_once_with("first", mode="RGBA")
    handle.model_on_device.return_value.__exit__.assert_called_once()
    context.conditioning.save.assert_not_called()


def test_edit_prompt_encoding_failure_releases_lock(editing_prompt, monkeypatch):
    invocation, context, tower, handle, _ = editing_prompt
    handle.model_on_device.return_value.__enter__.return_value = (None, tower)
    monkeypatch.setattr(sensenova, "encode_reference_patches", MagicMock(side_effect=RuntimeError("encoding failed")))
    with pytest.raises(RuntimeError, match="encoding failed"):
        invocation.invoke(context)
    handle.model_on_device.return_value.__exit__.assert_called_once()
    context.conditioning.save.assert_not_called()


def test_edit_prompt_rejects_too_many_references(editing_prompt):
    invocation, _, _, _, _ = editing_prompt
    with pytest.raises(ValidationError, match="reference_images"):
        sensenova.SenseNovaPromptInvocation(
            id="prompt",
            model=invocation.model,
            reference_images=[ImageField(image_name=str(i)) for i in range(5)],
        )


@pytest.mark.parametrize("mode", ["LA", "P"])
def test_edit_prompt_composites_transparent_reference_on_white(editing_prompt, monkeypatch, mode):
    invocation, context, tower, handle, _ = editing_prompt
    invocation.reference_images = [ImageField(image_name="first")]

    if mode == "LA":
        image = Image.new("LA", (512, 512), (0, 0))
    else:
        image = Image.new("P", (512, 512), 0)
        image.putpalette([255, 0, 0] + [0] * 765)
        image.info["transparency"] = 0

    def get_pil(image_name, mode=None):
        assert image_name == "first"
        return image.convert(mode) if mode else image.copy()

    context.images.get_pil.side_effect = get_pil
    handle.model_on_device.return_value.__enter__.return_value = (None, tower)

    expected, _ = sensenova.preprocess_reference_image(
        Image.new("RGB", (512, 512), "white"),
        reference_count=1,
        max_side=2048,
    )

    def encode(locked_tower, pixels, grid, *, device):
        torch.testing.assert_close(pixels, expected)
        return torch.zeros((256, 64))

    monkeypatch.setattr(sensenova, "encode_reference_patches", encode)
    monkeypatch.setattr(
        sensenova,
        "tokenize_edit_prompt",
        MagicMock(return_value=SenseNovaConditioningInfo(torch.tensor([[1]]), torch.tensor([[2]]))),
    )

    invocation.invoke(context)

    context.images.get_pil.assert_called_once_with("first", mode="RGBA")
    context.conditioning.save.assert_called_once()
