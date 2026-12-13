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
