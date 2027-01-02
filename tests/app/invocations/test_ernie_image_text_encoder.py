"""ERNIE-Image encodes on the compute device, wherever partial loading left the encoder's weights."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Ministral3Config,
    Ministral3Model,
    Mistral3Config,
    Mistral3Model,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from invokeai.app.invocations.text_encoder.ernie_image_text_encoder import ErnieImageTextEncoderInvocation
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)

HIDDEN_SIZE = 32
TEXT_CONFIG = {
    "vocab_size": 8,
    "hidden_size": HIDDEN_SIZE,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "pad_token_id": None,
}
VISION_CONFIG = {
    "model_type": "pixtral",
    "hidden_size": HIDDEN_SIZE,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "head_dim": 16,
    "image_size": 28,
    "patch_size": 14,
}


def _standalone_encoder() -> PreTrainedModel:
    """An encoder installed on its own. Its first parameter is the token embedding."""
    return Ministral3Model(Ministral3Config(**TEXT_CONFIG))


def _pipeline_encoder() -> PreTrainedModel:
    """The encoder of the diffusers pipeline. Its first parameter belongs to the vision tower."""
    return Mistral3Model(
        Mistral3Config(text_config={"model_type": "mistral", **TEXT_CONFIG}, vision_config=VISION_CONFIG)
    )


def _tokenizer() -> PreTrainedTokenizerFast:
    words = Tokenizer(WordLevel({"<s>": 0, "a": 1, "fox": 2}, unk_token="<s>"))
    words.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=words, bos_token="<s>")


class _LoadedModel:
    def __init__(self, model: object, compute_device: torch.device) -> None:
        self.model = model
        self.compute_device = compute_device

    @contextmanager
    def model_on_device(self, working_mem_bytes: int | None = None) -> Iterator[tuple[None, object]]:
        yield None, self.model


@pytest.mark.parametrize("prompt", ["a fox", ""])
@pytest.mark.parametrize("build_encoder", [_standalone_encoder, _pipeline_encoder])
def test_encodes_on_the_compute_device_with_the_weights_in_ram(
    monkeypatch: pytest.MonkeyPatch, build_encoder, prompt: str
) -> None:
    encoder = build_encoder().eval()
    apply_custom_layers_to_model(encoder)
    # "meta" stands in for an accelerator: like one, it refuses to compute with tensors from two devices.
    accelerator = torch.device("meta")
    CachedModelWithPartialLoad(encoder, accelerator).partial_load_to_vram(0)
    assert encoder.device.type == "cpu"  # what makes the encoder's own `.device` the wrong answer
    # Without a KV cache transformers reads the position ids to tell packed sequences apart. "meta" has no values to
    # read; the answer for one prompt is None.
    monkeypatch.setattr("transformers.masking_utils.find_packed_sequence_indices", lambda position_ids: None)

    context = MagicMock()
    context.models.load.side_effect = [
        _LoadedModel(encoder, accelerator),
        _LoadedModel(_tokenizer(), torch.device("cpu")),
    ]
    node = ErnieImageTextEncoderInvocation.model_construct(
        prompt=prompt, text_encoder=SimpleNamespace(text_encoder=None, tokenizer=None)
    )

    with torch.no_grad():
        embeds = node._encode_prompt(context, prompt)

    assert embeds.device == accelerator
    assert embeds.shape == (len(prompt.split()) or 1, HIDDEN_SIZE)
