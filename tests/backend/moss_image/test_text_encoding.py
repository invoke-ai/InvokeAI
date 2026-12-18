"""MOSS-Image encodes a prompt as the user turn of a thinking chat, read after Qwen3.5's final norm.

Run with the vendored Qwen3.5 tokenizer -- the one a single-file 9B encoder loads -- and a two-layer
encoder wide enough for its vocabulary, so the template's special tokens embed.
"""

import logging

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from invokeai.backend.moss_image import text_encoding
from invokeai.backend.moss_image.text_encoding import encode_moss_prompt
from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder, load_bundled_qwen3_5_tokenizer

_CPU = torch.device("cpu")
_HIDDEN = 16


def _formatted(prompt: str) -> str:
    """The reference pipeline's rendering of one user message, with the generation prompt and thinking on."""
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"


@pytest.fixture(scope="module")
def encoder() -> Qwen35Encoder:
    config = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=_HIDDEN,
        intermediate_size=16,
        num_hidden_layers=2,
        full_attention_interval=2,  # one linear-attention layer, one full-attention layer
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    encoder = Qwen35Encoder(config, final_norm=True).eval()
    for parameter in encoder.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    return encoder


def _expected(encoder: Qwen35Encoder, ids: list[int]) -> torch.Tensor:
    return encoder.last_hidden_state(torch.tensor([ids]))[0]


def test_the_prompt_is_encoded_as_the_user_turn_of_a_thinking_chat(encoder: Qwen35Encoder) -> None:
    tokenizer = load_bundled_qwen3_5_tokenizer()
    prompt = "A red fox in fresh snow, 雪中的红狐 🦊"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    assert rendered == _formatted(prompt)  # what the vendored template renders, so the ids below are the reference's

    states = encode_moss_prompt(prompt, tokenizer, encoder, device=_CPU)

    ids = tokenizer(_formatted(prompt)).input_ids
    assert states.shape == (len(ids), _HIDDEN)
    torch.testing.assert_close(states, _expected(encoder, ids))


def test_an_empty_prompt_encodes_the_template_alone(encoder: Qwen35Encoder) -> None:
    tokenizer = load_bundled_qwen3_5_tokenizer()

    states = encode_moss_prompt("", tokenizer, encoder, device=_CPU)

    ids = tokenizer(_formatted("")).input_ids
    assert len(ids) > 0
    torch.testing.assert_close(states, _expected(encoder, ids))


def test_a_prompt_longer_than_max_length_keeps_its_head_and_says_so(
    encoder: Qwen35Encoder, caplog: pytest.LogCaptureFixture
) -> None:
    tokenizer = load_bundled_qwen3_5_tokenizer()
    prompt = "a lighthouse on a cliff at dusk"
    ids = tokenizer(_formatted(prompt)).input_ids

    with caplog.at_level(logging.WARNING, logger=text_encoding.__name__):
        exact = encode_moss_prompt(prompt, tokenizer, encoder, max_length=len(ids), device=_CPU)
    assert caplog.text == ""  # filling the budget exactly loses nothing

    with caplog.at_level(logging.WARNING, logger=text_encoding.__name__):
        truncated = encode_moss_prompt(prompt, tokenizer, encoder, max_length=len(ids) - 3, device=_CPU)
    assert "truncated" in caplog.text

    torch.testing.assert_close(exact, _expected(encoder, ids))
    torch.testing.assert_close(truncated, _expected(encoder, ids[:-3]))


def test_reference_images_encode_as_the_transformers_multimodal_model_reads_them() -> None:
    """The image path is `Qwen3_5Model` given pixels: tower embeddings at the image tokens, mRoPE over their grids.

    The expected side is independent of ours: the Qwen3-VL processor expands one `<|image_pad|>` per image into
    its run, and the transformers model embeds the pixels and builds the 3-D positions itself. Two images of
    different shapes, so the height and width axes and the position carried past each image both matter.
    """
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    from invokeai.backend.moss_image.text_encoding import (
        encode_moss_prompt_with_images,
        tokenize_moss_prompt_with_images,
    )
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import build_qwen3_vl_processor

    text_config = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        full_attention_interval=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],  # every axis rotates some frequency
            "mrope_interleaved": True,
        },
    )
    # The patching the vendored image processor produces: 16 px patches, two frames, 2x2 merges.
    vision_config = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=32,
        num_position_embeddings=16,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
    )
    config = Qwen3_5Config(text_config=text_config, vision_config=vision_config)
    config._attn_implementation = "sdpa"
    config.text_config._attn_implementation = "sdpa"
    config.vision_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    reference = Qwen3_5Model(config).eval()
    for parameter in reference.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    encoder = Qwen35Encoder(text_config, final_norm=True).eval()
    prefix = "language_model."
    encoder.load_state_dict(
        {k.removeprefix(prefix): v for k, v in reference.state_dict().items() if k.startswith(prefix)}, strict=True
    )
    tokenizer = load_bundled_qwen3_5_tokenizer()
    images = [torch.rand(3, 256, 384), torch.rand(3, 320, 256)]
    prompt = "turn this depth map into a photo"

    inputs = tokenize_moss_prompt_with_images(prompt, images, tokenizer)
    states = encode_moss_prompt_with_images(inputs, encoder, reference.visual, device=_CPU)

    content = "".join(f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(images)))
    expected_inputs = build_qwen3_vl_processor(tokenizer)(
        text=[_formatted(content + prompt)], images=images, return_tensors="pt", do_rescale=False
    )
    with torch.no_grad():
        expected = reference(
            input_ids=expected_inputs["input_ids"],
            pixel_values=expected_inputs["pixel_values"],
            image_grid_thw=expected_inputs["image_grid_thw"],
            mm_token_type_ids=expected_inputs["mm_token_type_ids"],
            use_cache=False,
        ).last_hidden_state[0]
    assert int(expected_inputs["mm_token_type_ids"].sum()) == (16 * 24 + 20 * 16) // 4
    torch.testing.assert_close(states, expected)
