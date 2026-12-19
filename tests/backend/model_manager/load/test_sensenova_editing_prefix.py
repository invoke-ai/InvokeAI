"""Multimodal prefix positions and reference features follow native SenseNova semantics."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova.sampling import prepare_edit_prefix
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo


def _inputs():
    ids = torch.tensor([[1, 11, 13, 13, 12, 2, 11, 13, 13, 13, 13, 12, 11]])
    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=ids,
        unconditional_input_ids=torch.tensor([[1, 11]]),
        image_input_ids=ids,
        reference_embeds=torch.arange(24, dtype=torch.float32).reshape(6, 4),
        reference_grid_hw=torch.tensor([[2, 4], [4, 4]]),
        image_context_token_id=13,
        image_start_token_id=11,
    )
    embedding = torch.nn.Embedding(32, 4, dtype=torch.bfloat16)
    language_model = MagicMock()
    language_model.get_input_embeddings.return_value = embedding
    cache = object()
    language_model.model.return_value = SimpleNamespace(
        past_key_values=cache, last_hidden_state=torch.zeros((1, 13, 4), dtype=torch.bfloat16)
    )
    model = SimpleNamespace(
        language_model=language_model, downsample_ratio=0.5, img_context_token_id=None, img_start_token_id=151670
    )
    return model, conditioning, embedding, cache


def test_edit_prefix_matches_native_positions_and_preserves_reference_order():
    model, conditioning, embedding, expected_cache = _inputs()
    ids = conditioning.positive_input_ids
    cache, dtype, next_position = prepare_edit_prefix(model, conditioning, ids, device=torch.device("cpu"))
    inputs = model.language_model.model.call_args.kwargs
    indexes = inputs["indexes"]
    expected = torch.tensor(
        [
            [0, 1, 2, 2, 3, 4, 5, 6, 6, 6, 6, 7, 8],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0],
        ]
    )
    torch.testing.assert_close(indexes, expected)
    native = SimpleNamespace(img_start_token_id=11, img_context_token_id=13, downsample_ratio=0.5)
    torch.testing.assert_close(indexes, NEOChatModel.get_thw_indexes(native, ids[0], conditioning.reference_grid_hw))
    selected = ids == 13
    torch.testing.assert_close(inputs["inputs_embeds"][selected], conditioning.reference_embeds.to(dtype))
    torch.testing.assert_close(inputs["inputs_embeds"][~selected], embedding(ids)[~selected])
    assert cache is expected_cache
    assert dtype == torch.bfloat16
    assert next_position == 9
    assert inputs["use_cache"] is True
    assert model.img_context_token_id is None
    assert model.img_start_token_id == 151670
    assert conditioning.reference_embeds.dtype == torch.float32


def test_edit_prefix_attention_is_bidirectional_within_each_image_block_only():
    model, conditioning, _, _ = _inputs()
    prepare_edit_prefix(model, conditioning, conditioning.positive_input_ids, device=torch.device("cpu"))
    mask = model.language_model.model.call_args.kwargs["attention_mask"]["full_attention"][0, 0]
    assert mask[2, 3] == mask[3, 2] == 0
    assert mask[7, 10] == mask[10, 7] == 0
    assert torch.isneginf(mask[2, 7])
    assert torch.isneginf(mask[0, 1])
    assert mask[7, 2] == 0


@pytest.mark.parametrize(
    "field", ["reference_embeds", "reference_grid_hw", "image_context_token_id", "image_start_token_id"]
)
def test_edit_prefix_rejects_missing_conditioning(field):
    model, conditioning, _, _ = _inputs()
    setattr(conditioning, field, None)
    with pytest.raises(ValueError, match="complete reference conditioning"):
        prepare_edit_prefix(model, conditioning, conditioning.positive_input_ids, device=torch.device("cpu"))
    model.language_model.model.assert_not_called()


def test_edit_prefix_rejects_wrong_token_count():
    model, conditioning, _, _ = _inputs()
    ids = conditioning.positive_input_ids.clone()
    ids[0, 2] = 1
    with pytest.raises(ValueError, match="do not match the patch grid"):
        prepare_edit_prefix(model, conditioning, ids, device=torch.device("cpu"))
    model.language_model.model.assert_not_called()


def test_edit_prefix_rejects_wrong_feature_width():
    model, conditioning, _, _ = _inputs()
    conditioning.reference_embeds = torch.zeros((6, 3))
    with pytest.raises(ValueError, match="feature width"):
        prepare_edit_prefix(model, conditioning, conditioning.positive_input_ids, device=torch.device("cpu"))
    model.language_model.model.assert_not_called()
