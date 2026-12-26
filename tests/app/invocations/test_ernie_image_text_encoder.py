from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.text_encoder.ernie_image_text_encoder import ErnieImageTextEncoderInvocation


class FakeMistral3Encoder(torch.nn.Module):
    """Reports CPU as `.device`, like a partially loaded `PreTrainedModel` whose token embedding stayed in RAM."""

    def __init__(self):
        super().__init__()
        self.forward_input_device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
        assert output_hidden_states
        self.forward_input_device = input_ids.device
        hidden = input_ids.unsqueeze(-1).float()
        return SimpleNamespace(hidden_states=[hidden, hidden])


class FakeTokenizer:
    def __call__(self, prompt, **kwargs):
        return {"input_ids": [1, 2, 3]}


class FakeLoadedModel:
    def __init__(self, model, compute_device=torch.device("cpu")):
        self.model = model
        self.compute_device = compute_device

    @contextmanager
    def model_on_device(self, working_mem_bytes=None):
        yield (None, self.model)


# "meta" stands in for an accelerator; "cpu" is what a cpu_only encoder reports.
@pytest.mark.parametrize("compute_device", ["meta", "cpu"])
def test_ernie_image_encode_runs_on_compute_device(monkeypatch, compute_device: str):
    module_path = "invokeai.app.invocations.text_encoder.ernie_image_text_encoder"
    monkeypatch.setattr(f"{module_path}.PreTrainedModel", FakeMistral3Encoder)
    monkeypatch.setattr(f"{module_path}.PreTrainedTokenizerBase", FakeTokenizer)

    text_encoder = FakeMistral3Encoder()
    context = MagicMock()
    context.models.load.side_effect = [
        FakeLoadedModel(text_encoder, compute_device=torch.device(compute_device)),
        FakeLoadedModel(FakeTokenizer()),
    ]
    invocation = ErnieImageTextEncoderInvocation.model_construct(
        prompt="test prompt",
        text_encoder=SimpleNamespace(text_encoder=SimpleNamespace(), tokenizer=SimpleNamespace()),
    )

    invocation._encode_prompt(context, invocation.prompt)

    assert text_encoder.forward_input_device == torch.device(compute_device)
