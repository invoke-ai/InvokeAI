"""The Text LLM nodes take the model's tokenizer from the model loader.

Read from the model's path, the tokenizer of a single-file Text LLM (the FLUX.3 prompt upsampler's ComfyUI build)
cannot load: there is no folder. Its loader serves a vendored one, as a submodel, and both nodes run through
`_run_text_llm`.
"""

from contextlib import nullcontext
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from transformers import PreTrainedTokenizerBase

from invokeai.app.invocations import text_llm as text_llm_module
from invokeai.app.invocations.fields import SystemPromptField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.text_llm import TextLLMInvocation, TextLLMWithPresetInvocation
from invokeai.backend.model_manager.taxonomy import SubModelType


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    pipeline = MagicMock()
    pipeline.return_value.run.return_value = "expanded"
    monkeypatch.setattr(text_llm_module, "TextLLMPipeline", pipeline)
    return pipeline


@pytest.mark.parametrize("with_preset", [False, True])
def test_the_node_uses_the_model_loaders_tokenizer_and_compute_device(pipeline: MagicMock, with_preset: bool) -> None:
    tokenizer = MagicMock(spec=PreTrainedTokenizerBase)
    requested: list[SubModelType | None] = []

    def load(identifier: ModelIdentifierField, submodel_type: SubModelType | None = None) -> Any:
        requested.append(submodel_type)
        loaded = MagicMock()
        if submodel_type is SubModelType.Tokenizer:
            loaded.model_in_ram.return_value = nullcontext(tokenizer)
        else:
            loaded.compute_device = torch.device("meta")
            loaded.model_on_device.return_value.__enter__.return_value = (None, torch.nn.Linear(1, 1))
        return loaded

    context = MagicMock()
    context.models.load.side_effect = load
    model = ModelIdentifierField(key="pup", hash="x", name="pup", base="any", type="text_llm")
    if with_preset:
        context._services.configuration.multiuser = False
        context._services.system_prompt_records.get.return_value.content = "expand"
        node = TextLLMWithPresetInvocation(
            prompt="a fox",
            text_llm_model=model,
            system_prompt=SystemPromptField(system_prompt_id="preset"),
            max_tokens=50,
        )
    else:
        node = TextLLMInvocation(prompt="a fox", text_llm_model=model)

    result = node.invoke(context)

    assert result.value == "expanded"
    # The tokenizer first, so reading it does not hold the model on the device; nothing read from a path.
    assert requested == [SubModelType.Tokenizer, None]
    assert pipeline.call_args.args[1] == tokenizer
    # CPU-resident weights do not imply CPU execution when streaming.
    assert pipeline.return_value.run.call_args.kwargs["device"] == torch.device("meta")
    context.models.get_absolute_path.assert_not_called()


def test_the_node_asks_for_the_model_as_a_text_llm(pipeline: MagicMock) -> None:
    # A Qwen3.5 encoder record whose whole-model file serves as a Text LLM is offered in the field with its own type.
    asked: list[tuple[str, str]] = []

    def load(identifier: ModelIdentifierField, submodel_type: SubModelType | None = None) -> Any:
        asked.append((identifier.key, identifier.type.value))
        loaded = MagicMock()
        if submodel_type is SubModelType.Tokenizer:
            loaded.model_in_ram.return_value = nullcontext(MagicMock(spec=PreTrainedTokenizerBase))
        else:
            loaded.compute_device = torch.device("cpu")
            loaded.model_on_device.return_value.__enter__.return_value = (None, torch.nn.Linear(1, 1))
        return loaded

    context = MagicMock()
    context.models.load.side_effect = load
    node = TextLLMInvocation(
        id="text-llm",
        prompt="a fox",
        text_llm_model=ModelIdentifierField(key="enc", hash="x", name="enc", base="any", type="qwen3_5_encoder"),
        seed=1,
    )

    node.invoke(context)

    assert asked == [("enc", "text_llm"), ("enc", "text_llm")]
