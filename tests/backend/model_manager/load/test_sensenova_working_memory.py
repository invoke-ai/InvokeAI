from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.sensenova import working_memory
from invokeai.backend.working_memory.platform import Platform


@pytest.fixture
def model():
    return SimpleNamespace(
        patch_size=16,
        downsample_ratio=0.5,
        concat_time_token_num=0,
        use_pixel_head=True,
        config=SimpleNamespace(
            llm_config=SimpleNamespace(
                hidden_size=4096,
                intermediate_size=12288,
                num_hidden_layers=42,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("unconditional_tokens", "slope", "intercept"),
    [
        (0, 431156, 270532608),
        (9, 693863, 190840832),
    ],
)
def test_calibrated_reservation(model, monkeypatch, unconditional_tokens, slope, intercept):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    estimate = working_memory.estimate_sensenova_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=261,
        unconditional_tokens=unconditional_tokens,
        device=torch.device("cpu"),
    )

    assert estimate.reservation_bytes == (slope * (1024 + 261 + unconditional_tokens) + intercept)


def test_attention_allowance_is_added(model, monkeypatch):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: kwargs["seq_len"] ** 2,
    )

    estimate = working_memory.estimate_sensenova_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cpu"),
    )

    baseline = 693863 * (1024 + 261 + 9) + 190840832

    assert estimate.reservation_bytes == baseline + 1285**2


@pytest.mark.parametrize(
    ("backend", "allocator", "width", "tokens", "expected"),
    [
        ("cudnn", "native", 1024, 261, True),
        ("cudnn", "native", 2048, 571, True),
        ("cudnn", "native", 4096, 261, False),
        ("cudnn", "native", 1024, 1024, False),
        ("cudnn", "cudaMallocAsync", 1024, 261, False),
        ("miopen", "native", 1024, 261, False),
        ("cpu", "native", 1024, 261, False),
    ],
)
def test_calibrated_regime(model, monkeypatch, backend, allocator, width, tokens, expected):
    monkeypatch.setattr(
        working_memory,
        "platform_for",
        lambda device: Platform(backend, allocator, "windows"),
    )

    assert (
        working_memory.supports_calibrated_working_memory(
            model,
            width=width,
            height=1024,
            positive_tokens=tokens,
            unconditional_tokens=9,
            device=torch.device("cuda:0"),
        )
        is expected
    )


def test_unmeasured_model_geometry_uses_fallback(model, monkeypatch):
    monkeypatch.setattr(
        working_memory,
        "platform_for",
        lambda device: Platform("cudnn", "native", "windows"),
    )

    model.config.llm_config.num_hidden_layers = 48

    assert not working_memory.supports_calibrated_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )


@pytest.mark.parametrize(
    ("width", "height", "expected_bytes"),
    [
        (1024, 1024, 4 * 2**30),
        (1536, 2720, 4883412256),
        (4096, 4096, 15567615264),
    ],
)
def test_fallback_fused_attention(model, monkeypatch, width, height, expected_bytes):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=width,
        height=height,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )

    assert reservation == expected_bytes


@pytest.mark.parametrize("image_factor", [0, 512])
def test_fallback_reserves_peak_attention_phase(model, monkeypatch, image_factor):
    def score_bytes(**kwargs):
        assert not kwargs["has_attn_mask"]
        assert kwargs["seq_len"] == 4341
        return image_factor * kwargs["seq_len"] ** 2

    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        score_bytes,
    )

    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=1536,
        height=2720,
        positive_tokens=261,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )

    expected_attention = max(
        32 * 261**2 * 17,
        image_factor * 4341**2,
    )

    assert reservation == 4846354432 + expected_attention


def test_fallback_reserves_eager_attention_for_long_prompts(model, monkeypatch):
    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=1024,
        height=1024,
        positive_tokens=8000,
        unconditional_tokens=9,
        device=torch.device("cuda:0"),
    )

    # Fused generation attention does not remove the eager prefix scores.
    assert reservation == 43728846848


@pytest.mark.parametrize("image_conditioned_tokens", [0, 9000, 12000])
def test_editing_fallback_accounts_for_active_prefixes(model, monkeypatch, image_conditioned_tokens):
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    positive_tokens = 9000
    unconditional_tokens = 9
    reference_tokens = 8192
    reservation = working_memory.estimate_working_memory_bytes(
        model,
        width=1024,
        height=1024,
        positive_tokens=positive_tokens,
        unconditional_tokens=unconditional_tokens,
        image_conditioned_tokens=image_conditioned_tokens,
        reference_tokens=reference_tokens,
        device=torch.device("cuda:0"),
    )
    branches = 3 if image_conditioned_tokens else 2
    longest_prefix = max(positive_tokens, image_conditioned_tokens)
    # K and V are retained in both the original prefix and preallocated
    # buffers, plus the generated image's slots for each active branch.
    kv_bytes = (
        2
        * 42
        * 8
        * 128
        * 2
        * (2 * (positive_tokens + unconditional_tokens + image_conditioned_tokens) + branches * 1024)
    )
    assert reservation == (
        2**30
        + kv_bytes
        + (longest_prefix + 1024) * 512 * 1024
        + 32 * longest_prefix**2 * 17
        + reference_tokens * 4096 * 2
    )


def test_editing_fallback_prices_longest_image_conditioned_prefix(model, monkeypatch):
    def score_bytes(**kwargs):
        assert kwargs["seq_len"] == 13024
        assert not kwargs["has_attn_mask"]
        return 32 * kwargs["seq_len"] ** 2 * 17

    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", score_bytes)
    args = {
        "width": 1024,
        "height": 1024,
        "positive_tokens": 9000,
        "unconditional_tokens": 0,
        "image_conditioned_tokens": 12000,
        "reference_tokens": 8192,
        "device": torch.device("cuda:0"),
    }
    math_attention = working_memory.estimate_working_memory_bytes(model, **args)
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: 0)
    fused_attention = working_memory.estimate_working_memory_bytes(model, **args)
    assert math_attention - fused_attention == 32 * (13024**2 - 12000**2) * 17


def test_reference_conditioning_is_outside_calibrated_regime(model, monkeypatch):
    monkeypatch.setattr(working_memory, "platform_for", lambda device: Platform("cudnn", "native", "windows"))
    # A small reference prefix can still fall within the text-only token bounds.
    assert not working_memory.supports_calibrated_working_memory(
        model,
        width=1024,
        height=1024,
        positive_tokens=300,
        unconditional_tokens=9,
        reference_tokens=256,
        device=torch.device("cuda:0"),
    )


@pytest.mark.parametrize("patch_count", [1024, 4096, 16384])
def test_reference_vision_reservation(tower_config, patch_count):
    tower = SimpleNamespace(config=tower_config)
    # Pixel input, FP32 RoPE activations, two projected outputs and four RoPE tables.
    expected = (
        2**30
        + patch_count * 3 * 16**2 * 2
        + 8 * patch_count * 1024 * 4
        + 2 * (patch_count // 4) * 4096 * 2
        + 4 * 256 * 256 * 4
    )
    assert working_memory.estimate_reference_working_memory_bytes(tower, patch_count=patch_count) == expected


@pytest.fixture
def tower_config():
    return SimpleNamespace(
        downsample_ratio=[0.5],
        num_channels=3,
        patch_size=16,
        hidden_size=1024,
        llm_hidden_size=[4096],
        max_position_embeddings_vision=256,
    )
