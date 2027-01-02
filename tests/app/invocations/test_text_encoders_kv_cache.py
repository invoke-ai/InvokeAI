"""The causal language models these nodes condition on build a KV cache by default: every layer's keys and values, held
until the forward returns. An encode is one forward and reads only its hidden states, so the nodes turn the cache off."""

from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma2Config,
    Gemma2Model,
    Gemma4TextConfig,
    Gemma4TextModel,
    GlmConfig,
    GlmModel,
    Ministral3Config,
    Ministral3Model,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.utils import ModelOutput

from invokeai.app.invocations.text_encoder.anima_text_encoder import AnimaTextEncoderInvocation
from invokeai.app.invocations.text_encoder.cogview4_text_encoder import CogView4TextEncoderInvocation
from invokeai.app.invocations.text_encoder.ernie_image_text_encoder import ErnieImageTextEncoderInvocation
from invokeai.app.invocations.text_encoder.z_image_text_encoder import ZImageTextEncoderInvocation
from invokeai.backend.ltx2.text_conditioning import encode_hidden_states
from invokeai.backend.pid.decode import encode_caption_for_pid

CPU = torch.device("cpu")
PROMPT = "a fox jumps"
MAX_TOKENS = 16
TINY = {
    "vocab_size": 8,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "pad_token_id": 0,
}


def _tokenizer() -> PreTrainedTokenizerFast:
    words = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "a": 2, "fox": 3, "jumps": 4}, unk_token="<unk>"))
    words.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=words,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template="{{ messages[0]['content'] }}",
    )


class _LoadedModel:
    compute_device = CPU

    def __init__(self, model: object) -> None:
        self.model = model

    @contextmanager
    def model_on_device(self, working_mem_bytes: int | None = None):
        yield None, self.model

    def repair_required_tensors_on_device(self) -> int:
        return 0


def _context(encoder: PreTrainedModel) -> MagicMock:
    context = MagicMock()
    context.models.load.side_effect = [_LoadedModel(encoder), _LoadedModel(_tokenizer())]
    return context


def _submodels() -> SimpleNamespace:
    return SimpleNamespace(text_encoder=None, tokenizer=None, loras=[])


def _ernie_image(encoder: PreTrainedModel) -> None:
    node = ErnieImageTextEncoderInvocation.model_construct(prompt=PROMPT, text_encoder=_submodels())
    node._encode_prompt(_context(encoder), PROMPT)


def _anima(encoder: PreTrainedModel) -> None:
    node = AnimaTextEncoderInvocation.model_construct(prompt=PROMPT, qwen3_encoder=_submodels())
    node._encode_prompt(_context(encoder))


def _z_image(encoder: PreTrainedModel) -> None:
    node = ZImageTextEncoderInvocation.model_construct(prompt=PROMPT, qwen3_encoder=_submodels())
    node._encode_prompt(_context(encoder), max_seq_len=MAX_TOKENS)


def _cogview4(encoder: PreTrainedModel) -> None:
    node = CogView4TextEncoderInvocation.model_construct(prompt=PROMPT, glm_encoder=_submodels())
    node._glm_encode(_context(encoder), max_seq_len=MAX_TOKENS)


def _ltx2(encoder: PreTrainedModel) -> None:
    # Nine tokens, one more than the sliding window. Padding does not count: both masks leave it out.
    prompt = " ".join([PROMPT] * 3)
    encode_hidden_states(encoder, _tokenizer(), prompt, max_sequence_length=MAX_TOKENS, device=CPU)


def _pid(encoder: PreTrainedModel) -> None:
    encode_caption_for_pid(
        [PROMPT],
        tokenizer=_tokenizer(),
        encoder=encoder,
        device=CPU,
        chi_prompt="",
        model_max_length=MAX_TOKENS,
    )


def _states(output: ModelOutput) -> tuple[torch.Tensor, ...]:
    # PiD reads the last state only and does not ask for the others.
    return output.hidden_states or (output.last_hidden_state,)


@pytest.mark.parametrize(
    ("build_encoder", "encode"),
    [
        pytest.param(lambda: Ministral3Model(Ministral3Config(**TINY)), _ernie_image, id="ernie_image"),
        pytest.param(lambda: Qwen3ForCausalLM(Qwen3Config(**TINY)), _anima, id="anima"),
        pytest.param(lambda: Qwen3ForCausalLM(Qwen3Config(**TINY)), _z_image, id="z_image"),
        pytest.param(lambda: GlmModel(GlmConfig(**TINY)), _cogview4, id="cogview4"),
        pytest.param(
            # The prompt is longer than the sliding window, so the two masks of this tower differ.
            lambda: Gemma4TextModel(
                Gemma4TextConfig(
                    **TINY,
                    layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                    sliding_window=MAX_TOKENS // 2,
                    hidden_size_per_layer_input=0,
                )
            ),
            _ltx2,
            id="ltx2",
        ),
        pytest.param(lambda: Gemma2Model(Gemma2Config(**TINY)), _pid, id="pid"),
    ],
)
def test_encodes_without_a_kv_cache_and_to_the_same_hidden_states(
    build_encoder: Callable[[], PreTrainedModel], encode: Callable[[PreTrainedModel], None]
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        encoder = build_encoder().eval()
    forwards = []
    hook = encoder.register_forward_hook(
        lambda _module, args, kwargs, output: forwards.append((args, kwargs, output)), with_kwargs=True
    )

    with torch.no_grad():
        encode(encoder)
        hook.remove()
        [(args, kwargs, output)] = forwards
        by_default = encoder(*args, **{name: value for name, value in kwargs.items() if name != "use_cache"})

    assert by_default.past_key_values is not None
    assert output.past_key_values is None
    for states, expected in zip(_states(output), _states(by_default), strict=True):
        torch.testing.assert_close(states, expected)
