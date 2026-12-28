"""`Ideogram46TextEncoderInvocation`: the conditioning it saves, and that a prompt templated for the wrong mode is never
silently used."""

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.ideogram46.ideogram46_model_loader import Ideogram46ModelLoaderInvocation  # noqa: F401
from invokeai.app.invocations.model import ModelIdentifierField, Qwen3VLEncoderField
from invokeai.app.invocations.text_encoder.ideogram46_text_encoder import Ideogram46TextEncoderInvocation
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Ideogram46ConditioningInfo
from tests.backend.model_manager.load.qwen3vl_gguf_fixture import HIDDEN_SIZE, tiny_qwen3vl_config


class _Tokenizer:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, text: str, return_tensors: str, add_special_tokens: bool):
        self.texts.append(text)
        return {"input_ids": torch.arange(7, dtype=torch.long)[None]}


class _Loaded:
    def __init__(self, model) -> None:
        self.model = model
        self.compute_device = torch.device("cpu")

    @contextmanager
    def model_on_device(self, **_kwargs):
        yield None, self.model


def _identifier(kind: SubModelType) -> ModelIdentifierField:
    return ModelIdentifierField(
        key="encoder",
        hash="h",
        name="encoder",
        base=BaseModelType.Any,
        type=ModelType.Qwen3VLEncoder,
        submodel_type=kind,
    )


@pytest.mark.parametrize("with_references", [False, True])
def test_the_saved_conditioning_carries_the_features_and_the_mode_it_was_templated_for(with_references: bool) -> None:
    from transformers import Qwen3VLModel

    torch.manual_seed(0)
    encoder = Qwen3VLModel(tiny_qwen3vl_config(num_hidden_layers=36)).eval()
    tokenizer = _Tokenizer()
    loaded = {SubModelType.TextEncoder: _Loaded(encoder), SubModelType.Tokenizer: _Loaded(tokenizer)}
    saved: list = []
    context = MagicMock()
    context.models.load.side_effect = lambda identifier: loaded[identifier.submodel_type]
    context.conditioning.save.side_effect = lambda data: saved.append(data) or "saved"

    node = Ideogram46TextEncoderInvocation.model_construct(
        prompt="a red fox",
        with_reference_images=with_references,
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=_identifier(SubModelType.Tokenizer), text_encoder=_identifier(SubModelType.TextEncoder)
        ),
    )
    output = node.invoke(context)

    assert output.conditioning.conditioning_name == "saved"
    (info,) = saved[0].conditionings
    assert isinstance(info, Ideogram46ConditioningInfo)
    assert info.prompt_embeds.shape == (7, HIDDEN_SIZE * 13)
    assert info.prompt_embeds.device.type == "cpu"
    assert info.with_reference_images is with_references
    assert tokenizer.texts[0].endswith("<|im_end|>\n") == with_references
    assert tokenizer.texts[0].startswith("<|im_start|>user\na red fox<|im_end|>\n")
