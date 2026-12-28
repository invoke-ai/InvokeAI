"""Native SenseNova language inference matches the vendored Qwen3 projection."""

from copy import deepcopy

import pytest
import torch

from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig
from invokeai.backend.sensenova._vendor.modeling_qwen3 import (
    Qwen3ForCausalLM,
    create_block_causal_mask,
)
from invokeai.backend.sensenova.text_generation import forward_text_tokens
from tests.backend.model_manager.load.state_dicts.sensenova_u16_keys import model_config


@pytest.fixture
def language_model():
    declared = deepcopy(model_config)
    declared["llm_config"].update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        max_window_layers=2,
        max_position_embeddings=128,
        max_position_embeddings_hw=128,
        tie_word_embeddings=False,
    )

    config = NEOChatConfig.from_dict(declared).llm_config
    config._attn_implementation = "eager"

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1234)
        return Qwen3ForCausalLM(config).float().eval()


@pytest.mark.parametrize("start_position", [0, 7])
@torch.no_grad()
def test_text_forward_matches_native_cached_generation(language_model, start_position):
    prefix = torch.tensor([[1, 17, 29, 35]])
    continuation = [torch.tensor([[46]]), torch.tensor([[57]])]

    positions = torch.arange(start_position, start_position + prefix.shape[1])
    zeros = torch.zeros_like(positions)

    expected = language_model(
        input_ids=prefix,
        indexes=torch.stack((positions, zeros, zeros)),
        attention_mask={"full_attention": create_block_causal_mask(positions)},
        use_cache=True,
        logits_to_keep=1,
    )

    expected_logits = [expected.logits]
    expected_cache = expected.past_key_values

    position = start_position + prefix.shape[1]

    for token in continuation:
        # The native interleaved implementation sets the last temporal
        # position before each autoregressive token forward.
        language_model.model.current_index = position - 1

        expected = language_model(
            input_ids=token,
            past_key_values=expected_cache,
            use_cache=True,
            logits_to_keep=1,
        )

        expected_cache = expected.past_key_values
        expected_logits.append(expected.logits)
        position += 1

    head = language_model.lm_head
    language_model.lm_head = None

    backbone = language_model.model
    backbone.current_index = -1

    actual, cache = forward_text_tokens(
        backbone,
        head,
        prefix,
        next_position=start_position,
    )

    torch.testing.assert_close(actual, expected_logits[0])
    assert cache.get_seq_length() == prefix.shape[1]
    assert backbone.current_index == -1

    position = start_position + prefix.shape[1]

    for i, token in enumerate(continuation, start=1):
        actual, cache = forward_text_tokens(
            backbone,
            head,
            token,
            next_position=position,
            cache=cache,
        )

        torch.testing.assert_close(actual, expected_logits[i])
        assert cache.get_seq_length() == prefix.shape[1] + i
        assert backbone.current_index == -1
        position += 1

    assert language_model.lm_head is None


@torch.no_grad()
def test_cached_text_block_matches_sequential_tokens(language_model):
    backbone = language_model.model
    head = language_model.lm_head
    language_model.lm_head = None

    prefix = torch.tensor([[1, 17, 29]])
    suffix = torch.tensor([[35, 46, 57]])

    _, cache = forward_text_tokens(backbone, head, prefix, next_position=0)

    block_logits, block_cache = forward_text_tokens(backbone, head, suffix, next_position=3, cache=cache)

    _, cache = forward_text_tokens(backbone, head, prefix, next_position=0)

    for index in range(suffix.shape[1]):
        sequential_logits, cache = forward_text_tokens(
            backbone,
            head,
            suffix[:, index : index + 1],
            next_position=3 + index,
            cache=cache,
        )

    torch.testing.assert_close(block_logits, sequential_logits, rtol=1e-5, atol=1e-6)
    assert block_cache.get_seq_length() == cache.get_seq_length() == 6


def test_text_forward_restores_position_after_failure(language_model, monkeypatch):
    backbone = language_model.model
    backbone.current_index = 12

    def fail(**kwargs):
        backbone.current_index = 99
        raise RuntimeError("Forward failed")

    monkeypatch.setattr(backbone, "forward", fail)

    with pytest.raises(RuntimeError, match="Forward failed"):
        forward_text_tokens(
            backbone,
            language_model.lm_head,
            torch.tensor([[1, 2]]),
            next_position=0,
        )

    assert backbone.current_index == 12


def _token_logits(token_id: int) -> torch.Tensor:
    logits = torch.zeros(1, 1, 128)
    logits[0, 0, token_id] = 1
    return logits


class _ScriptedHead(torch.nn.Module):
    """Provide deterministic next-token choices for stopping tests."""

    def __init__(self, tokens):
        super().__init__()
        self.tokens = iter(tokens)
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        return _token_logits(next(self.tokens)).to(hidden.device)


@pytest.mark.parametrize(
    ("first_token", "following", "budget", "expected", "reason"),
    [
        (2, [], 8, [], "eos"),
        (11, [], 8, [], "image_start"),
        (17, [29, 2], 8, [17, 29], "eos"),
        (17, [29, 11], 8, [17, 29], "image_start"),
        (17, [29, 11], 2, [17, 29], "token_limit"),
        (17, [], 0, [], "token_limit"),
    ],
)
@torch.no_grad()
def test_generate_text_until_stops(
    language_model,
    first_token,
    following,
    budget,
    expected,
    reason,
):
    from invokeai.backend.sensenova.text_generation import generate_text_until

    backbone = language_model.model
    head = language_model.lm_head
    language_model.lm_head = None

    backbone.current_index = -1

    _, cache = forward_text_tokens(
        backbone,
        head,
        torch.tensor([[1, 7, 8]]),
        next_position=5,
    )

    scripted_head = _ScriptedHead(following)

    result = generate_text_until(
        backbone,
        scripted_head,
        _token_logits(first_token),
        cache=cache,
        next_position=8,
        eos_token_id=2,
        image_start_token_id=11,
        max_new_tokens=budget,
    )

    assert result.token_ids == expected
    assert result.stop_reason == reason
    assert result.next_position == 8 + len(expected)
    assert result.cache.get_seq_length() == 3 + len(expected)
    assert scripted_head.calls == len(expected)
    assert backbone.current_index == -1
    assert language_model.lm_head is None


@torch.no_grad()
def test_generate_text_until_checks_cancellation(language_model):
    from invokeai.backend.sensenova.text_generation import generate_text_until

    backbone = language_model.model
    head = language_model.lm_head
    language_model.lm_head = None

    backbone.current_index = -1

    _, cache = forward_text_tokens(
        backbone,
        head,
        torch.tensor([[1, 7, 8]]),
        next_position=0,
    )

    scripted_head = _ScriptedHead([29])
    checks = 0

    def cancel():
        nonlocal checks
        checks += 1

        if checks == 2:
            raise RuntimeError("Cancelled")

    with pytest.raises(RuntimeError, match="Cancelled"):
        generate_text_until(
            backbone,
            scripted_head,
            _token_logits(17),
            cache=cache,
            next_position=3,
            eos_token_id=2,
            image_start_token_id=11,
            max_new_tokens=8,
            cancel_callback=cancel,
        )

    assert checks == 2
    assert scripted_head.calls == 1
    assert cache.get_seq_length() == 4
    assert backbone.current_index == -1


def test_generate_text_until_rejects_negative_budget(language_model):
    from invokeai.backend.sensenova.text_generation import generate_text_until

    with pytest.raises(ValueError, match="budget must be nonnegative"):
        generate_text_until(
            language_model.model,
            language_model.lm_head,
            _token_logits(17),
            cache=None,
            next_position=0,
            eos_token_id=2,
            image_start_token_id=11,
            max_new_tokens=-1,
        )


@pytest.mark.parametrize("query_chunk_size", [2, 512])
@torch.no_grad()
def test_image_feedback_matches_native(language_model, query_chunk_size, monkeypatch):
    from invokeai.backend.sensenova._vendor import modeling_qwen3
    from invokeai.backend.sensenova.text_generation import append_image_feedback

    chunk_calls = []
    original_attention = modeling_qwen3.chunked_eager_attention_forward

    def record_chunked_attention(*args, **kwargs):
        chunk_calls.append(kwargs["query_chunk_size"])
        return original_attention(*args, **kwargs)

    monkeypatch.setattr(
        modeling_qwen3,
        "chunked_eager_attention_forward",
        record_chunked_attention,
    )

    backbone = language_model.model
    head = language_model.lm_head
    prefix = torch.tensor([[1, 7, 11]])

    features = torch.linspace(-1, 1, 6 * 64).reshape(6, 64)

    grid = torch.tensor([[4, 6]])

    _, expected_cache = forward_text_tokens(
        backbone,
        head,
        prefix,
        next_position=5,
    )

    end_embed = backbone.embed_tokens(torch.tensor([[12]]))

    embeds = torch.cat(
        (features.unsqueeze(0), end_embed),
        dim=1,
    )

    # Explicit native temporal and spatial positions for a 2x3
    # merged image grid followed by an image-end token.
    indexes = torch.tensor(
        [
            [8, 8, 8, 8, 8, 8, 9],
            [0, 0, 0, 1, 1, 1, 0],
            [0, 1, 2, 0, 1, 2, 0],
        ]
    )

    mask = torch.zeros(1, 1, 7, 10)
    mask[:, :, :6, -1] = float("-inf")

    expected = language_model(
        inputs_embeds=embeds,
        indexes=indexes,
        attention_mask={"full_attention": mask},
        past_key_values=expected_cache,
        use_cache=True,
        logits_to_keep=1,
    )

    expected_cache = expected.past_key_values

    language_model.lm_head = None
    backbone.current_index = -1

    _, cache = forward_text_tokens(
        backbone,
        head,
        prefix,
        next_position=5,
    )

    actual, cache, position = append_image_feedback(
        backbone,
        head,
        features,
        grid,
        merge_size=2,
        image_end_token_id=12,
        next_position=8,
        cache=cache,
        device=torch.device("cpu"),
        query_chunk_size=query_chunk_size,
    )

    assert chunk_calls == [query_chunk_size] * len(backbone.layers)
    torch.testing.assert_close(actual, expected.logits)

    assert cache.get_seq_length() == 10
    assert position == 10
    assert backbone.current_index == -1
    assert language_model.lm_head is None

    for actual_layer, expected_layer in zip(cache.layers, expected_cache.layers, strict=True):
        torch.testing.assert_close(actual_layer.keys, expected_layer.keys)
        torch.testing.assert_close(actual_layer.values, expected_layer.values)

    # Continue language inference after the generated image.
    token = torch.tensor([[17]])

    actual_logits, cache = forward_text_tokens(
        backbone,
        head,
        token,
        next_position=position,
        cache=cache,
    )

    expected_logits, expected_cache = forward_text_tokens(
        backbone,
        head,
        token,
        next_position=10,
        cache=expected_cache,
    )

    torch.testing.assert_close(actual_logits, expected_logits)
    assert cache.get_seq_length() == 11
    assert backbone.current_index == -1


@torch.no_grad()
def test_compact_prefix_releases_denoising_storage(language_model):
    from invokeai.backend.sensenova.sampling import (
        _prepare_denoise_cache,
        _release_denoise_cache,
        compact_denoise_prefix,
    )

    backbone = language_model.model
    head = language_model.lm_head

    _, cache = forward_text_tokens(
        backbone,
        head,
        torch.tensor([[1, 7, 11]]),
        next_position=0,
    )

    expected = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]

    try:
        _prepare_denoise_cache(cache, 16)

        for layer in cache.layers:
            assert layer.keys.untyped_storage().nbytes() > layer.keys.numel() * layer.keys.element_size()

        compact_denoise_prefix(cache)

        for layer, (keys, values) in zip(cache.layers, expected, strict=True):
            torch.testing.assert_close(layer.keys, keys, rtol=0, atol=0)
            torch.testing.assert_close(layer.values, values, rtol=0, atol=0)

            for tensor in (layer.keys, layer.values):
                assert tensor.is_contiguous()
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()

            for attribute in (
                "flash_k_cache",
                "flash_v_cache",
                "flash_prefix_len",
                "flash_total_len",
            ):
                assert not hasattr(layer, attribute)

        assert cache.get_seq_length() == 3

        _, cache = forward_text_tokens(
            backbone,
            head,
            torch.tensor([[17]]),
            next_position=3,
            cache=cache,
        )

        assert cache.get_seq_length() == 4

    finally:
        _release_denoise_cache(cache)


@torch.no_grad()
def test_image_feedback_without_language_projection(language_model):
    from invokeai.backend.sensenova.text_generation import append_image_feedback

    backbone = language_model.model

    _, cache = forward_text_tokens(
        backbone,
        language_model.lm_head,
        torch.tensor([[1, 11]]),
        next_position=0,
    )

    logits, cache, position = append_image_feedback(
        backbone,
        None,
        torch.zeros(4, 64),
        torch.tensor([[4, 4]]),
        merge_size=2,
        image_end_token_id=12,
        next_position=2,
        cache=cache,
        device=torch.device("cpu"),
    )

    assert logits is None
    assert cache.get_seq_length() == 7
    assert position == 4


@pytest.mark.parametrize("chunk_size", [2, 4, 16])
@pytest.mark.parametrize("broadcast_mask", [False, True])
@torch.no_grad()
def test_chunked_feedback_attention_matches_eager(chunk_size, broadcast_mask):
    from types import SimpleNamespace

    from invokeai.backend.sensenova._vendor.modeling_qwen3 import (
        chunked_eager_attention_forward,
        eager_attention_forward,
    )

    module = SimpleNamespace(
        num_key_value_groups=2,
        training=False,
    )

    generator = torch.Generator().manual_seed(42)

    query = torch.randn((1, 4, 7, 16), generator=generator)
    key = torch.randn((1, 2, 10, 16), generator=generator)
    value = torch.randn((1, 2, 10, 16), generator=generator)

    mask = torch.zeros((1, 1, 1 if broadcast_mask else 7, 10))

    if broadcast_mask:
        mask[..., -1] = float("-inf")
    else:
        mask[:, :, :-1, -1] = float("-inf")

    expected, _ = eager_attention_forward(
        module,
        query,
        key,
        value,
        mask,
        scaling=16**-0.5,
    )

    actual, weights = chunked_eager_attention_forward(
        module,
        query,
        key,
        value,
        mask,
        scaling=16**-0.5,
        query_chunk_size=chunk_size,
    )

    torch.testing.assert_close(actual, expected)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert weights is None


@pytest.mark.parametrize("available", [255, 256])
def test_prefill_refuses_oversized_attention_before_forward(language_model, monkeypatch, available):
    from invokeai.backend.sensenova import text_generation

    backbone = language_model.model
    monkeypatch.setattr(text_generation, "allocation_headroom_bytes", lambda device: available)
    # Four heads, four queries, four keys: the FP32 score tensor is 256 bytes.
    prefix = torch.tensor([[1, 7, 8, 11]])
    if available < 256:
        monkeypatch.setattr(backbone, "forward", lambda **kwargs: pytest.fail("Forward must not run"))
        monkeypatch.setattr(
            text_generation, "create_block_causal_mask", lambda *args: pytest.fail("Mask must not be allocated")
        )
        with pytest.raises(torch.OutOfMemoryError, match="prompt prefill"):
            forward_text_tokens(backbone, language_model.lm_head, prefix, next_position=0)
    else:
        _, cache = forward_text_tokens(backbone, language_model.lm_head, prefix, next_position=0)
        assert cache.get_seq_length() == 4


@pytest.mark.parametrize("query_chunk_size,required", [(1, 280), (2, 320), (512, 1120)])
def test_feedback_refuses_oversized_attention_without_growing_cache(
    language_model, monkeypatch, query_chunk_size, required
):
    from invokeai.backend.sensenova import text_generation

    backbone = language_model.model
    head = language_model.lm_head
    _, cache = forward_text_tokens(backbone, head, torch.tensor([[1, 7, 11]]), next_position=5)
    # Seven queries (six features plus end token), ten keys, four heads.
    # The full mask stays at 280 bytes even when only one query is active.
    monkeypatch.setattr(text_generation, "allocation_headroom_bytes", lambda device: required - 1)
    monkeypatch.setattr(backbone, "forward", lambda **kwargs: pytest.fail("Feedback forward must not run"))
    original_index = backbone.current_index
    features = torch.zeros(6, 64)
    with pytest.raises(torch.OutOfMemoryError, match="image feedback"):
        text_generation.append_image_feedback(
            backbone,
            head,
            features,
            torch.tensor([[4, 6]]),
            merge_size=2,
            image_end_token_id=12,
            next_position=8,
            cache=cache,
            device=torch.device("cpu"),
            query_chunk_size=query_chunk_size,
        )
    assert cache.get_seq_length() == 3
    assert backbone.current_index == original_index


def test_attention_headroom_credits_idle_allocator_without_recounting_live_tensors(monkeypatch):
    from invokeai.backend.model_manager import memory_capacity

    device = torch.device("cuda:1")

    def allocated(actual_device):
        assert actual_device == device
        return 600

    def reserved(actual_device):
        assert actual_device == device
        return 800

    def capacity(actual_device):
        assert actual_device == device
        return 1000  # 400 driver-free + 600 allocated

    monkeypatch.setattr(torch.cuda, "memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", reserved)
    monkeypatch.setattr(memory_capacity.TorchDevice, "memory_available_to_process", capacity)
    assert memory_capacity.allocation_headroom_bytes(device) == 600


def test_allocation_headroom_uses_host_capacity_on_cpu(monkeypatch):
    from invokeai.backend.model_manager import memory_capacity

    monkeypatch.setattr(memory_capacity, "_host_memory_available", lambda: 1024)
    assert memory_capacity.allocation_headroom_bytes(torch.device("cpu")) == 1024
