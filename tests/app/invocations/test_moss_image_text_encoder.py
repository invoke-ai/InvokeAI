"""`moss_image_text_encoder` refuses an encoder other than Qwen3.5 9B before loading it, and loads the vision tower only
for a prompt with reference images.

The model loader checks its own selection, but in the workflow editor this node can be wired to any Qwen3.5 encoder
output -- Anima's loader hands out the 4B.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField, Qwen35EncoderField
from invokeai.app.invocations.text_encoder import moss_image_text_encoder as node_module
from invokeai.app.invocations.text_encoder.moss_image_text_encoder import MossImageTextEncoderInvocation
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen35VariantType,
    SubModelType,
)
from invokeai.backend.qwen3_5 import qwen3_5_encoder


class _LoadReached(Exception):
    """Raised by the fake model cache: the node got past its check to loading the encoder."""


def _context(config: SimpleNamespace) -> MagicMock:
    context = MagicMock()
    context.models.get_config.return_value = config
    context.models.load.side_effect = _LoadReached
    return context


def _invoke(context: MagicMock, config: SimpleNamespace, **overrides: Any) -> None:
    identifier = ModelIdentifierField(
        key="encoder", hash="encoder", name=config.name, base=config.base, type=config.type
    )
    invocation = MossImageTextEncoderInvocation(
        prompt="a cat",
        qwen3_5_encoder=Qwen35EncoderField(
            tokenizer=identifier.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
            text_encoder=identifier.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
        ),
        **overrides,
    )
    invocation.invoke(context)


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(
            name="qwen35_4b", base=BaseModelType.Any, type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_4B
        ),
        SimpleNamespace(
            name="Anima-3.8B", base=BaseModelType.Anima, type=ModelType.Main, format=ModelFormat.Checkpoint
        ),
    ],
    ids=["qwen3_5_4b", "another_main_model"],
)
def test_an_encoder_other_than_the_9b_is_refused_before_it_loads(config: SimpleNamespace) -> None:
    context = _context(config)

    with pytest.raises(ValueError, match=f"'{config.name}' is not a Qwen3.5 9B encoder"):
        _invoke(context, config)
    context.models.load.assert_not_called()


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(
            name="qwen35_9b", base=BaseModelType.Any, type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_9B
        ),
        SimpleNamespace(
            name="MOSS-Image Base", base=BaseModelType.MossImage, type=ModelType.Main, format=ModelFormat.Diffusers
        ),
    ],
    ids=["standalone_9b", "moss_image_pipeline"],
)
def test_the_9b_and_the_pipeline_s_own_encoder_go_on_to_load(config: SimpleNamespace) -> None:
    with pytest.raises(_LoadReached):
        _invoke(_context(config), config)


_MOSS_PIPELINE = SimpleNamespace(
    name="MOSS-Image Base", base=BaseModelType.MossImage, type=ModelType.Main, format=ModelFormat.Diffusers
)


def _load_until_the_encoder(loaded: list[SubModelType]):
    """A model cache that records what is loaded, and stops the node at the language model."""

    def load(identifier: ModelIdentifierField) -> Any:
        loaded.append(identifier.submodel_type)
        if identifier.submodel_type is SubModelType.TextEncoder:
            raise _LoadReached
        return nullcontext()

    return load


def test_a_prompt_without_reference_images_never_loads_the_vision_tower() -> None:
    context = _context(_MOSS_PIPELINE)
    loaded: list[SubModelType] = []
    context.models.load.side_effect = _load_until_the_encoder(loaded)

    with pytest.raises(_LoadReached):
        _invoke(context, _MOSS_PIPELINE)
    assert loaded == [SubModelType.Tokenizer, SubModelType.TextEncoder]


def test_reference_images_are_tokenized_then_the_vision_tower_loads_before_the_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cheap failures first: a reference the image processor refuses, then an encoder file without a tower, before
    the language model is read."""
    tokenized: list[Any] = []
    monkeypatch.setattr(node_module, "prepare_moss_vlm_reference", lambda image: image)
    monkeypatch.setattr(
        node_module,
        "tokenize_moss_prompt_with_images",
        lambda prompt, images, tokenizer: tokenized.append(images) or SimpleNamespace(),
    )
    context = _context(_MOSS_PIPELINE)
    context.images.get_pil.side_effect = lambda name: f"image:{name}"
    loaded: list[SubModelType] = []
    context.models.load.side_effect = _load_until_the_encoder(loaded)

    with pytest.raises(_LoadReached):
        _invoke(
            context,
            _MOSS_PIPELINE,
            reference_images=[ImageField(image_name="depth"), ImageField(image_name="pose")],
        )
    assert tokenized == [["image:depth", "image:pose"]]
    assert loaded == [SubModelType.Tokenizer, SubModelType.VisionEncoder, SubModelType.TextEncoder]


@pytest.mark.parametrize("images", [0, 2])
def test_a_prompt_with_reference_images_is_saved_with_its_text_only_encoding_and_their_count(
    monkeypatch: pytest.MonkeyPatch, images: int
) -> None:
    """The denoise conditions on the text-only encoding wherever the edit LoRA is not active."""
    text_only, with_images = torch.ones(3, 4), torch.zeros(5, 4)
    monkeypatch.setattr(qwen3_5_encoder, "Qwen35Encoder", object)
    monkeypatch.setattr(node_module, "PreTrainedTokenizerBase", object)
    monkeypatch.setattr(node_module, "peak_dequant_transient_bytes", lambda model, dtype: 0)
    monkeypatch.setattr(node_module, "prepare_moss_vlm_reference", lambda image: image)
    monkeypatch.setattr(
        node_module,
        "tokenize_moss_prompt_with_images",
        lambda prompt, images, tokenizer: SimpleNamespace(input_ids=torch.zeros(1, 9)),
    )
    monkeypatch.setattr(node_module, "encode_moss_prompt", lambda prompt, tokenizer, encoder, device: text_only)
    monkeypatch.setattr(
        node_module, "encode_moss_prompt_with_images", lambda inputs, encoder, tower, device: with_images
    )

    def load(identifier: ModelIdentifierField) -> Any:
        loaded = MagicMock(compute_device=torch.device("cpu"))
        loaded.model_on_device.return_value = nullcontext((None, object()))
        return loaded

    context = _context(_MOSS_PIPELINE)
    context.models.load.side_effect = load
    context.conditioning.save.return_value = "conditioning"
    _invoke(
        context,
        _MOSS_PIPELINE,
        reference_images=[ImageField(image_name=f"image-{index}") for index in range(images)],
    )

    (saved,) = context.conditioning.save.call_args.args
    (info,) = saved.conditionings
    assert info.num_reference_images == images
    if images:
        assert torch.equal(info.prompt_embeds, with_images) and torch.equal(info.text_only_embeds, text_only)
    else:
        assert torch.equal(info.prompt_embeds, text_only) and info.text_only_embeds is None
