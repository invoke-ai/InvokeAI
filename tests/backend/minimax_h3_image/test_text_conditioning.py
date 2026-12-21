from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers.modular_pipelines import PipelineState
from diffusers.modular_pipelines.minimax_h3_image.encoders import (
    MiniMaxH3ImageEditTextEncoderStep,
    MiniMaxH3ImageTextEncoderStep,
    get_qwen3vl_prompt_embeds,
)
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

from invokeai.backend.minimax_h3.text_conditioning import estimate_conditioner_working_memory, run_text_conditioner
from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, MAX_TEXT_TOKENS, TEXT_ENCODER_LAYER, TEXT_TAG
from invokeai.backend.minimax_h3_image.text_conditioning import build_presentation, encode_prompt

_VISION_TOKENS = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
_NUM_LAYERS = TEXT_ENCODER_LAYER + 2


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    """A character-level tokenizer: every character is one token, the vision markers are single special tokens."""
    vocab = {"<unk>": 0}
    for character in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :<>.,-":
        vocab[character] = len(vocab)
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": _VISION_TOKENS})
    return tokenizer


@pytest.fixture(scope="module")
def processor(tokenizer) -> Qwen3VLProcessor:
    # patch 4 and 2x2 merging: a vision block of an 8-pixel multiple image has (h/4 * w/4) // 4 tokens.
    image_processor = Qwen2VLImageProcessor(
        patch_size=4, temporal_patch_size=2, merge_size=2, min_pixels=64, max_pixels=10**7
    )
    return Qwen3VLProcessor(
        image_processor=image_processor, tokenizer=tokenizer, video_processor=Qwen3VLVideoProcessor()
    )


def _config(tokenizer, num_layers: int) -> Qwen3VLConfig:
    return Qwen3VLConfig(
        text_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": len(tokenizer),
            "max_position_embeddings": 8192,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "out_hidden_size": 16,
            "depth": 2,
            "num_heads": 2,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        tie_word_embeddings=True,
    )


@pytest.fixture(scope="module")
def full_encoder(tokenizer) -> Qwen3VLForConditionalGeneration:
    """A tiny stand-in for the 64-layer conditioner: deeper than layer 50, so the layer is mid-stack."""
    torch.manual_seed(0)
    return Qwen3VLForConditionalGeneration(_config(tokenizer, _NUM_LAYERS)).eval()


def _images() -> list[Image.Image]:
    rng = np.random.default_rng(0)
    return [
        Image.fromarray(rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)),
        Image.fromarray(rng.integers(0, 256, (40, 24, 3), dtype=np.uint8)),
    ]


def _reference_components(full_encoder, tokenizer, processor) -> SimpleNamespace:
    return SimpleNamespace(
        text_encoder=full_encoder,
        tokenizer=tokenizer,
        processor=processor,
        text_tag=TEXT_TAG,
        image_tag=IMAGE_TAG,
        max_sequence_length=MAX_TEXT_TOKENS,
        text_encoder_layer=50,
        _execution_device=torch.device("cpu"),
    )


def test_text_to_image_equals_the_reference_encoder_step(full_encoder, tokenizer, processor):
    prompt = "A red fox, 2 tags."
    state = PipelineState()
    state.set("prompt", prompt)
    _, state = MiniMaxH3ImageTextEncoderStep()(_reference_components(full_encoder, tokenizer, processor), state)

    embeds, tags = encode_prompt(full_encoder, tokenizer, processor, prompt)

    assert torch.equal(embeds, state.get("prompt_embeds"))
    assert torch.equal(tags, state.get("text_token_tags"))
    assert tags.tolist() == [TEXT_TAG] * len(prompt)
    assert embeds.shape == (1, len(prompt), 16)


def test_edit_with_two_references_equals_the_reference_encoder_step(full_encoder, tokenizer, processor):
    prompt = "Swap Picture 1 and <Picture 2>"
    images = _images()
    state = PipelineState()
    state.set("prompt", prompt)
    state.set("vision_images", images)
    _, state = MiniMaxH3ImageEditTextEncoderStep()(_reference_components(full_encoder, tokenizer, processor), state)

    embeds, tags = encode_prompt(full_encoder, tokenizer, processor, prompt, images)

    assert torch.equal(embeds, state.get("prompt_embeds"))
    assert torch.equal(tags, state.get("text_token_tags"))
    # A vision block is (rows / 4) // 4 merged tokens plus its start and end markers, all tagged image.
    vision_rows = [(32 // 4) * (48 // 4) // 4 + 2, (40 // 4) * (24 // 4) // 4 + 2]
    assert int((tags == IMAGE_TAG).sum()) == sum(vision_rows)
    assert tags[: len("Picture 1: ")].tolist() == [TEXT_TAG] * len("Picture 1: ")
    assert tags[-len(prompt) :].tolist() == [TEXT_TAG] * len(prompt)


def test_presentation_labels_carry_no_angle_brackets_and_vision_blocks_follow_them(tokenizer):
    ids, tags = build_presentation(tokenizer, "go", [3, 1])

    start, end, pad = (tokenizer.convert_tokens_to_ids(token) for token in _VISION_TOKENS[:3])
    label_1 = tokenizer("Picture 1: ", add_special_tokens=False)["input_ids"]
    label_2 = tokenizer("Picture 2: ", add_special_tokens=False)["input_ids"]
    go = tokenizer("go", add_special_tokens=False)["input_ids"]
    assert ids == label_1 + [start, pad, pad, pad, end] + label_2 + [start, pad, end] + go
    assert tags == (
        [TEXT_TAG] * len(label_1) + [IMAGE_TAG] * 5 + [TEXT_TAG] * len(label_2) + [IMAGE_TAG] * 3 + [TEXT_TAG] * 2
    )
    assert "<" not in tokenizer.decode(label_1)


def test_prompt_is_truncated_to_4096_tokens_without_special_tokens(tokenizer):
    ids, tags = build_presentation(tokenizer, "a" * (MAX_TEXT_TOKENS + 100))

    assert ids == tokenizer("a", add_special_tokens=False)["input_ids"] * MAX_TEXT_TOKENS
    assert tags == [TEXT_TAG] * MAX_TEXT_TOKENS


def test_an_encoder_truncated_to_layer_50_with_an_identity_norm_conditions_like_the_full_one(
    full_encoder, tokenizer, processor
):
    torch.manual_seed(1)
    truncated = Qwen3VLForConditionalGeneration(_config(tokenizer, TEXT_ENCODER_LAYER)).eval()
    state_dict = {k: v for k, v in full_encoder.state_dict().items() if not k.startswith("model.language_model.norm.")}
    truncated.load_state_dict(state_dict, strict=False)
    truncated.model.language_model.norm = torch.nn.Identity()
    prompt, images = "Picture 1 looks like this", _images()[:1]

    expected = encode_prompt(full_encoder, tokenizer, processor, prompt, images)
    actual = encode_prompt(truncated, tokenizer, processor, prompt, images)

    assert torch.equal(actual[1], expected[1])
    assert torch.allclose(actual[0], expected[0], atol=1e-6)


def test_encoding_matches_the_reference_forward_for_the_same_tokens(full_encoder, tokenizer, processor):
    images = _images()
    vision = processor.image_processor(images=images, return_tensors="pt")
    token_ids, _ = build_presentation(tokenizer, "hi", [int(grid.prod()) // 4 for grid in vision["image_grid_thw"]])
    expected = get_qwen3vl_prompt_embeds(
        full_encoder,
        processor,
        token_ids,
        {"pixel_values": vision["pixel_values"], "image_grid_thw": vision["image_grid_thw"]},
        text_encoder_layer=50,
        device=torch.device("cpu"),
        dtype=full_encoder.dtype,
    )

    actual, _ = encode_prompt(full_encoder, tokenizer, processor, "hi", images)

    assert torch.equal(actual, expected)


def test_a_too_shallow_encoder_and_an_empty_prompt_are_rejected(tokenizer, processor):
    shallow = Qwen3VLForConditionalGeneration(_config(tokenizer, 4)).eval()

    with pytest.raises(ValueError, match="post-norm"):
        encode_prompt(shallow, tokenizer, processor, "x")
    with pytest.raises(ValueError, match="non-empty string"):
        encode_prompt(shallow, tokenizer, processor, "")


def _all_hidden_states_reference(encoder, processor, token_ids, images) -> torch.Tensor:
    vision = processor.image_processor(images=images, return_tensors="pt")
    input_ids = torch.tensor([token_ids])
    outputs = encoder.model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=torch.tensor(processor.create_mm_token_type_ids([token_ids])),
        use_cache=False,
        output_hidden_states=True,
        pixel_values=vision["pixel_values"],
        image_grid_thw=vision["image_grid_thw"],
    )
    return outputs.hidden_states[TEXT_ENCODER_LAYER]


def _image_presentation_ids(tokenizer, processor, images) -> list[int]:
    grids = processor.image_processor(images=images, return_tensors="pt")["image_grid_thw"]
    return build_presentation(tokenizer, "hi", [int(grid.prod()) // 4 for grid in grids])[0]


def test_the_captured_layer_equals_hidden_states_50_and_the_deeper_layers_never_run(full_encoder, tokenizer, processor):
    images = _images()
    token_ids = _image_presentation_ids(tokenizer, processor, images)
    vision = processor.image_processor(images=images, return_tensors="pt")
    layer = full_encoder.model.language_model.layers[TEXT_ENCODER_LAYER - 1]
    hooks_before = set(layer._forward_hooks)
    ran: list[int] = []
    handles = [
        layer.register_forward_hook(lambda *_args, index=index: ran.append(index))
        for index, layer in enumerate(full_encoder.model.language_model.layers)
    ]
    try:
        actual = run_text_conditioner(
            full_encoder,
            processor,
            token_ids,
            {"pixel_values": vision["pixel_values"], "image_grid_thw": vision["image_grid_thw"]},
        )
    finally:
        for handle in handles:
            handle.remove()
    expected = _all_hidden_states_reference(full_encoder, processor, token_ids, images)

    assert torch.equal(actual, expected)
    assert max(ran) == TEXT_ENCODER_LAYER - 1
    # The forward is left in a usable state: the capture hook is gone.
    assert set(layer._forward_hooks) == hooks_before


def test_the_captured_layer_equals_hidden_states_50_of_a_50_layer_encoder_with_an_identity_norm(tokenizer, processor):
    torch.manual_seed(2)
    truncated = Qwen3VLForConditionalGeneration(_config(tokenizer, TEXT_ENCODER_LAYER)).eval()
    truncated.model.language_model.norm = torch.nn.Identity()
    images = _images()
    token_ids = _image_presentation_ids(tokenizer, processor, images)
    vision = processor.image_processor(images=images, return_tensors="pt")

    actual = run_text_conditioner(
        truncated,
        processor,
        token_ids,
        {"pixel_values": vision["pixel_values"], "image_grid_thw": vision["image_grid_thw"]},
    )

    assert torch.equal(actual, _all_hidden_states_reference(truncated, processor, token_ids, images))


# (tokens, vision patches, peak reserved MiB above the weights) measured on an RTX 4090 with the encoder cut to four
# decoder layers; see the comment on `estimate_conditioner_working_memory`.
_MEASURED_PEAKS = [
    (4000, 0, 1066),
    (1051, 4096, 346),
    (2082, 8192, 754),
    (4144, 16384, 1562),
    (8268, 32768, 3110),
    (12395, 49152, 4444),
    (16523, 65536, 5922),
]


@pytest.mark.parametrize(("num_tokens", "num_patches", "measured_mib"), _MEASURED_PEAKS)
def test_the_working_memory_estimate_covers_each_measured_peak_without_over_reserving(
    num_tokens, num_patches, measured_mib
):
    estimate = estimate_conditioner_working_memory(num_tokens, num_patches)

    assert measured_mib * 1024**2 <= estimate <= 1.3 * measured_mib * 1024**2
