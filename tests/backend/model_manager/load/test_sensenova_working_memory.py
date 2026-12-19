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
