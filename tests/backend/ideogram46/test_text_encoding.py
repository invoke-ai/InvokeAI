"""The Ideogram 4.6 prompt: the template and token layout of `Ideogram46Pipeline.encode_prompt`, and the encoder pass."""

import diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 as pipeline_module
import pytest
import torch

from invokeai.backend.ideogram4.constants import QWEN3_VL_ACTIVATION_LAYERS
from invokeai.backend.ideogram46.text_encoding import encode_ideogram46_prompt, ideogram46_prompt_text
from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer
from tests.backend.ideogram46.tiny import stub_hidden_states, tiny_pipeline
from tests.backend.model_manager.load.qwen3vl_gguf_fixture import HIDDEN_SIZE, tiny_qwen3vl_config


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, text: str, return_tensors: str, add_special_tokens: bool):
        assert return_tensors == "pt" and add_special_tokens is False
        self.texts.append(text)
        return {"input_ids": torch.tensor([[ord(c) % 50 for c in text]])}


@pytest.mark.parametrize("with_references", [False, True])
def test_the_template_is_the_one_the_pipeline_tokenizes(monkeypatch: pytest.MonkeyPatch, with_references: bool) -> None:
    monkeypatch.setattr(pipeline_module, "_get_text_encoder_hidden_states", stub_hidden_states)
    pipe = tiny_pipeline()
    pipe.tokenizer = recorder = _RecordingTokenizer()
    reference = [pipeline_module.PIL.Image.new("RGB", (64, 64))] if with_references else []
    pipe._encode_reference_images = lambda images, device: (  # the VAE is not what is under test
        (torch.zeros(4, 512), [(2, 2)]) if images else (None, [])
    )

    pipe.encode_prompt("a red fox", [reference], 2, 2, 2048, torch.device("cpu"))

    assert recorder.texts == [ideogram46_prompt_text("a red fox", with_reference_images=with_references)]


def test_without_references_the_template_is_the_chat_template_ideogram_4_tokenizes() -> None:
    """The text-only prompt is exactly what Ideogram 4's `apply_chat_template` path produces, so one encoder pass serves
    both; with references the assistant turn stays closed."""
    tokenizer = load_bundled_qwen3_vl_tokenizer()
    messages = [{"role": "user", "content": [{"type": "text", "text": "a red fox"}]}]
    chat = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    assert ideogram46_prompt_text("a red fox", with_reference_images=False) == chat
    assert ideogram46_prompt_text("a red fox", with_reference_images=True) == chat.removesuffix(
        "<|im_start|>assistant\n"
    )
    assert (
        tokenizer(ideogram46_prompt_text("a red fox", with_reference_images=True)).input_ids[:3]
        == tokenizer("<|im_start|>user\n").input_ids[:3]
    )


class _IdTokenizer:
    """Hands the encoder fixed ids, so the encoder pass is compared on identical inputs."""

    def __init__(self, ids: torch.Tensor) -> None:
        self.ids = ids

    def __call__(self, text: str, return_tensors: str, add_special_tokens: bool):
        return {"input_ids": self.ids[None]}


def test_the_encoder_pass_is_the_pipelines_tapped_hidden_states() -> None:
    """The 36-layer tiny Qwen3-VL (taps reach layer 35) run by hand here against the pipeline's `output_hidden_states`
    pass with `tie_last_hidden_states` off: same 13 pre-norm taps, concatenated in the same order."""
    from transformers import Qwen3VLModel

    torch.manual_seed(0)
    model = Qwen3VLModel(tiny_qwen3vl_config(num_hidden_layers=36)).eval()
    ids = torch.randint(0, 60, (11,))

    with torch.no_grad():
        ours = encode_ideogram46_prompt("ignored", _IdTokenizer(ids), model, with_reference_images=False)
        taps = pipeline_module._get_text_encoder_hidden_states(
            model, ids[None], torch.ones(1, 11, dtype=torch.long), torch.arange(11)[None]
        )
    expected = torch.stack(taps, dim=0).permute(1, 2, 3, 0).reshape(1, 11, -1)[0]

    assert len(QWEN3_VL_ACTIVATION_LAYERS) == 13
    assert ours.shape == (11, HIDDEN_SIZE * 13)
    assert expected.abs().max() > 0.01
    torch.testing.assert_close(ours, expected, rtol=1e-4, atol=1e-4)


def test_a_prompt_beyond_the_pipelines_token_cap_is_refused() -> None:
    with pytest.raises(ValueError, match="exceeds max_text_tokens=2048"):
        encode_ideogram46_prompt(
            "x",
            _IdTokenizer(torch.zeros(2049, dtype=torch.long)),
            torch.nn.Identity(),
            with_reference_images=False,
            device=torch.device("cpu"),
        )
