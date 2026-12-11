"""MiniMax-H3-Image LoRA loaders: only a MiniMax-H3-Image LoRA is applied, once, and every applied one is echoed."""

from types import SimpleNamespace

import pytest

from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_lora_loader import (
    MiniMaxH3ImageLoRACollectionLoader,
    MiniMaxH3ImageLoRALoaderInvocation,
)
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, TransformerField
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


def _identifier(key: str, type_: ModelType = ModelType.LoRA) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash=f"hash-{key}", name=key, base=BaseModelType.MiniMaxH3Image, type=type_)


def _transformer() -> TransformerField:
    return TransformerField(transformer=_identifier("transformer", ModelType.Main), loras=[])


def _context(**stored: SimpleNamespace) -> SimpleNamespace:
    """A context whose models are `stored`, by key; the identifiers' own base/type claims are never consulted."""
    return SimpleNamespace(models=SimpleNamespace(exists=lambda key: key in stored, get_config=lambda key: stored[key]))


_IMAGE_LORA = SimpleNamespace(type=ModelType.LoRA, base=BaseModelType.MiniMaxH3Image)
_VIDEO_LORA = SimpleNamespace(type=ModelType.LoRA, base=BaseModelType.MiniMaxH3)


def test_single_loader_applies_the_lora_and_echoes_it() -> None:
    node = MiniMaxH3ImageLoRALoaderInvocation(id="n", lora=_identifier("style"), weight=0.6, transformer=_transformer())

    output = node.invoke(_context(style=_IMAGE_LORA))

    assert output.transformer is not None
    assert [(item.lora.key, item.weight) for item in output.transformer.loras] == [("style", 0.6)]
    assert (output.lora_metadata.model.key, output.lora_metadata.weight) == ("style", 0.6)
    assert node.transformer.loras == [], "the input field is not mutated"


def test_single_loader_refuses_a_duplicate() -> None:
    transformer = _transformer()
    transformer.loras.append(LoRAField(lora=_identifier("style"), weight=1.0))
    node = MiniMaxH3ImageLoRALoaderInvocation(id="n", lora=_identifier("style"), transformer=transformer)

    with pytest.raises(ValueError, match="already applied"):
        node.invoke(_context(style=_IMAGE_LORA))


def test_loaders_refuse_a_video_lora_whatever_the_identifier_claims() -> None:
    single = MiniMaxH3ImageLoRALoaderInvocation(id="n", lora=_identifier("video"), transformer=_transformer())
    collection = MiniMaxH3ImageLoRACollectionLoader(
        id="n", transformer=_transformer(), loras=[LoRAField(lora=_identifier("video"), weight=1.0)]
    )

    for node in (single, collection):
        with pytest.raises(ValueError, match="not a MiniMax-H3-Image LoRA"):
            node.invoke(_context(video=_VIDEO_LORA))


def test_loaders_refuse_an_unknown_lora() -> None:
    node = MiniMaxH3ImageLoRALoaderInvocation(id="n", lora=_identifier("gone"), transformer=_transformer())
    with pytest.raises(ValueError, match="Unknown lora"):
        node.invoke(_context())


def test_collection_loader_echoes_every_applied_lora_and_skips_duplicates() -> None:
    transformer = _transformer()
    transformer.loras.append(LoRAField(lora=_identifier("first"), weight=1.0))
    loras = [LoRAField(lora=_identifier("first"), weight=0.5), LoRAField(lora=_identifier("second"), weight=0.6)]
    node = MiniMaxH3ImageLoRACollectionLoader(id="n", transformer=transformer, loras=loras)

    output = node.invoke(_context(first=_IMAGE_LORA, second=_IMAGE_LORA))

    assert output.transformer is not None
    assert [item.lora.key for item in output.transformer.loras] == ["first", "second"]
    assert [(item.model.key, item.weight) for item in output.lora_metadata] == [("second", 0.6)]


def test_collection_loader_without_a_transformer_or_loras_passes_through() -> None:
    assert MiniMaxH3ImageLoRACollectionLoader(id="n").invoke(_context()).transformer is None
    output = MiniMaxH3ImageLoRACollectionLoader(id="n", transformer=_transformer()).invoke(_context())
    assert output.transformer is not None
    assert output.lora_metadata == []
