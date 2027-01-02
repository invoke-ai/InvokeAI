import pytest
import torch
from transformers import CLIPTokenizer

from invokeai.backend.textual_inversion import TextualInversionManager, TextualInversionModelRaw


@pytest.mark.parametrize("dual", [False, True])
def test_transfer_keeps_converted_embeddings(dual: bool) -> None:
    model = TextualInversionModelRaw()
    model.embedding = torch.ones(2, 768)
    if dual:
        model.embedding_2 = torch.full((2, 1280), 2.0)

    model.to(dtype=torch.float16)
    torch.testing.assert_close(model.embedding, torch.ones(2, 768, dtype=torch.float16))
    if dual:
        torch.testing.assert_close(model.embedding_2, torch.full((2, 1280), 2.0, dtype=torch.float16))
    else:
        assert model.embedding_2 is None

    model.to(device=torch.device("meta"))
    assert model.embedding.is_meta and model.embedding.dtype == torch.float16
    if dual:
        assert model.embedding_2 is not None and model.embedding_2.is_meta and model.embedding_2.dtype == torch.float16


def test_failed_second_transfer_preserves_both_embeddings() -> None:
    model = TextualInversionModelRaw()
    model.embedding = first = torch.ones(2, 768)
    model.embedding_2 = second = torch.empty(2, 1280, device="meta")

    with pytest.raises(NotImplementedError, match="meta tensor"):
        model.to(device=torch.device("cpu"), dtype=torch.float16)
    assert model.embedding is first
    assert model.embedding_2 is second


def test_expanding_a_trigger_keeps_every_token_beyond_the_encoder_length() -> None:
    # compel splits a long prompt into chunks itself, and cuts it where it wants only one.
    tokenizer = CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1}, merges=[], model_max_length=4)
    manager = TextualInversionManager(tokenizer)
    manager.pad_tokens = {10: [11, 12]}

    assert manager.expand_textual_inversion_token_ids_if_necessary([5, 10, 6]) == [5, 10, 11, 12, 6]
