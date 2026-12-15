"""SenseNova reference conditioning preserves the native multimodal prompt layout."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

from invokeai.backend.sensenova.editing_conditioning import encode_reference_patches, tokenize_edit_prompt
from invokeai.backend.sensenova.reference_images import preprocess_reference_image
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo


class _Tokenizer:
    unk_token_id = 0
    special = {"<img>": 11, "</img>": 12, "<IMG_CONTEXT>": 13}

    def __init__(self):
        self.queries = []

    def convert_tokens_to_ids(self, tokens):
        return [self.special.get(token, self.unk_token_id) for token in tokens]

    def __call__(self, query, *, return_tensors):
        assert return_tensors == "pt"
        self.queries.append(query)
        tokens = re.findall(r"<IMG_CONTEXT>|</?img>|.", query, re.DOTALL)
        return {"input_ids": torch.tensor([[self.special.get(token, 1) for token in tokens]])}


def _conditioning(prompt="Combine the images", tokenizer=None):
    tokenizer = _Tokenizer() if tokenizer is None else tokenizer
    grid = torch.tensor([[2, 4], [4, 6]])
    embeds = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    return tokenizer, tokenize_edit_prompt(tokenizer, prompt, "neo1_0", embeds, grid)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_features_are_encoded_on_requested_device_and_returned_on_cpu(dtype):
    tower = MagicMock()
    tower.config = SimpleNamespace(patch_size=16, max_position_embeddings_vision=256)
    tower.embeddings.patch_embedding.weight = torch.empty(1, dtype=dtype)
    features = torch.zeros((256, 4), dtype=dtype)
    tower.return_value = SimpleNamespace(last_hidden_state=features)
    pixels, grid = preprocess_reference_image(Image.new("RGB", (512, 512)), reference_count=1, max_side=4096)
    embeds = encode_reference_patches(tower, pixels, grid, device=torch.device("cpu"))
    tower.assert_called_once()
    inputs = tower.call_args.kwargs
    assert inputs["pixel_values"].shape == (1024, 768)
    assert inputs["pixel_values"].dtype == dtype
    assert embeds.dtype == dtype
    assert inputs["grid_hw"].tolist() == [[32, 32]]
    assert grid.device.type == embeds.device.type == "cpu"
    torch.testing.assert_close(embeds, features)


def test_reference_features_reject_wrong_token_count():
    tower = MagicMock()
    tower.config = SimpleNamespace(patch_size=16, max_position_embeddings_vision=256)
    tower.embeddings.patch_embedding.weight = torch.empty(1, dtype=torch.float32)
    tower.return_value = SimpleNamespace(last_hidden_state=torch.zeros((255, 4)))
    pixels, grid = preprocess_reference_image(Image.new("RGB", (512, 512)), reference_count=1, max_side=4096)
    with pytest.raises(ValueError, match="do not match"):
        encode_reference_patches(tower, pixels, grid, device=torch.device("cpu"))


def test_edit_prefixes_keep_reference_order_and_native_numbering():
    tokenizer, conditioning = _conditioning()
    first = "<img>" + "<IMG_CONTEXT>" * 2 + "</img>"
    second = "<img>" + "<IMG_CONTEXT>" * 6 + "</img>"
    positive, unconditional, image_only = tokenizer.queries
    assert f"Image-1:{first}\nImage-2:{second}\nCombine the images" in positive
    assert positive.endswith("<think>\n\n</think>\n\n<img>")
    assert first + second in image_only
    assert "Combine the images" not in image_only
    assert "<IMG_CONTEXT>" not in unconditional
    assert conditioning.image_input_ids is not None
    assert (conditioning.positive_input_ids == 13).sum().item() == 8
    assert (conditioning.image_input_ids == 13).sum().item() == 8
    assert (conditioning.unconditional_input_ids == 13).sum().item() == 0
    assert conditioning.reference_grid_hw.tolist() == [[2, 4], [4, 6]]
    torch.testing.assert_close(conditioning.reference_embeds, torch.arange(32, dtype=torch.bfloat16).reshape(8, 4))
    assert conditioning.image_start_token_id == 11
    assert conditioning.image_context_token_id == 13


def test_edit_prefixes_preserve_explicit_placeholders():
    tokenizer, _ = _conditioning("Edit <image> using <image>")
    first = "<img>" + "<IMG_CONTEXT>" * 2 + "</img>"
    second = "<img>" + "<IMG_CONTEXT>" * 6 + "</img>"
    assert f"Edit {first} using {second}" in tokenizer.queries[0]


def test_edit_prefixes_prepend_missing_placeholders():
    tokenizer, _ = _conditioning("Edit using <image>")
    first = "<img>" + "<IMG_CONTEXT>" * 2 + "</img>"
    second = "<img>" + "<IMG_CONTEXT>" * 6 + "</img>"
    assert f"{first}\nEdit using {second}" in tokenizer.queries[0]


@pytest.mark.parametrize("prompt", ["<image><image><image>", "Use <IMG_CONTEXT>", "Use <img>", "Use </img>"])
def test_invalid_prompt_markers_are_rejected(prompt):
    with pytest.raises(ValueError, match="image placeholders|internal image tokens"):
        _conditioning(prompt)


def test_missing_special_token_is_rejected():
    tokenizer = _Tokenizer()
    tokenizer.special = {"<img>": 11, "</img>": 12}
    with pytest.raises(ValueError, match="missing distinct image tokens"):
        _conditioning(tokenizer=tokenizer)


@pytest.mark.parametrize("grid", [torch.tensor([[2, 3]]), torch.tensor([[0, 2]]), torch.tensor([[2.0, 4.0]])])
def test_invalid_reference_grid_is_rejected(grid):
    with pytest.raises(ValueError, match="reference grids"):
        tokenize_edit_prompt(_Tokenizer(), "Edit", "neo1_0", torch.zeros((2, 4)), grid)


def test_mismatched_reference_features_are_rejected():
    with pytest.raises(ValueError, match="do not match"):
        tokenize_edit_prompt(_Tokenizer(), "Edit", "neo1_0", torch.zeros((3, 4)), torch.tensor([[2, 4]]))


def test_conditioning_to_keeps_token_ids_and_grids_integer():
    _, conditioning = _conditioning()
    conditioning.to(device=torch.device("cpu"), dtype=torch.float32)
    assert conditioning.reference_embeds.dtype == torch.float32
    for tensor in (
        conditioning.positive_input_ids,
        conditioning.unconditional_input_ids,
        conditioning.image_input_ids,
        conditioning.reference_grid_hw,
    ):
        assert tensor.dtype == torch.long


def test_text_only_conditioning_remains_compatible():
    conditioning = SenseNovaConditioningInfo(torch.tensor([[1]]), torch.tensor([[2]]))
    conditioning.to(device=torch.device("cpu"), dtype=torch.float32)
    assert conditioning.image_input_ids is None
    assert conditioning.reference_embeds is None
    assert conditioning.reference_grid_hw is None
    assert conditioning.positive_input_ids.dtype == torch.long


def test_edit_conditioning_round_trips_with_weights_only(tmp_path):
    _, conditioning = _conditioning()
    path = tmp_path / "conditioning.pt"
    torch.save(conditioning, path)
    with torch.serialization.safe_globals([SenseNovaConditioningInfo]):
        restored = torch.load(path, weights_only=True, map_location="cpu")
    torch.testing.assert_close(restored.reference_embeds, conditioning.reference_embeds)
    torch.testing.assert_close(restored.reference_grid_hw, conditioning.reference_grid_hw)
    torch.testing.assert_close(restored.image_input_ids, conditioning.image_input_ids)
    torch.testing.assert_close(restored.positive_input_ids, conditioning.positive_input_ids)
    torch.testing.assert_close(restored.unconditional_input_ids, conditioning.unconditional_input_ids)
    assert restored.image_context_token_id == conditioning.image_context_token_id
    assert restored.image_start_token_id == conditioning.image_start_token_id
