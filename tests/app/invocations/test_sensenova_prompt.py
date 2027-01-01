from unittest.mock import MagicMock

import torch

from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.sensenova import sensenova
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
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
