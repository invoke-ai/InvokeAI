"""Context budgets for native SenseNova interleaved inference."""

import pytest

from invokeai.backend.sensenova.working_memory import (
    interleaved_prefix_limits,
)


@pytest.mark.parametrize(
    ("max_images", "guidance", "expected"),
    [
        (1, 0, (1537, 0)),
        (1, 32, (1537, 33)),
        (2, 0, (2563, 0)),
        (2, 32, (2563, 1059)),
        (3, 32, (3589, 2085)),
    ],
)
def test_interleaved_prefix_limits(max_images, guidance, expected):
    assert (
        interleaved_prefix_limits(
            positive_tokens=512,
            image_conditioned_tokens=guidance,
            image_tokens=1024,
            max_images=max_images,
            max_new_tokens=1024,
        )
        == expected
    )


def test_interleaved_text_budget_is_cumulative():
    without_text = interleaved_prefix_limits(
        positive_tokens=100,
        image_conditioned_tokens=32,
        image_tokens=256,
        max_images=3,
        max_new_tokens=0,
    )

    with_text = interleaved_prefix_limits(
        positive_tokens=100,
        image_conditioned_tokens=32,
        image_tokens=256,
        max_images=3,
        max_new_tokens=1024,
    )

    assert with_text[0] - without_text[0] == 1024
    assert with_text[1] == without_text[1]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("positive_tokens", 0),
        ("image_conditioned_tokens", -1),
        ("image_tokens", 0),
        ("max_images", 0),
        ("max_new_tokens", -1),
    ],
)
def test_invalid_context_lengths(field, value):
    kwargs = {
        "positive_tokens": 512,
        "image_conditioned_tokens": 32,
        "image_tokens": 1024,
        "max_images": 2,
        "max_new_tokens": 1024,
    }

    kwargs[field] = value

    with pytest.raises(ValueError, match="Invalid SenseNova"):
        interleaved_prefix_limits(**kwargs)


@pytest.fixture
def memory_model():
    from types import SimpleNamespace

    return SimpleNamespace(
        patch_size=16,
        downsample_ratio=0.5,
        config=SimpleNamespace(
            llm_config=SimpleNamespace(
                hidden_size=4096,
                num_hidden_layers=42,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=262144,
                _attn_implementation="eager",
            ),
            vision_config=SimpleNamespace(hidden_size=1024),
        ),
    )


@pytest.fixture
def estimate(memory_model, monkeypatch):
    import torch

    from invokeai.backend.sensenova import working_memory

    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        lambda **kwargs: 0,
    )

    def calculate(*, phase_plan=False, **overrides):
        kwargs = {
            "width": 1024,
            "height": 1024,
            "positive_tokens": 512,
            "image_conditioned_tokens": 32,
            "max_images": 2,
            "max_new_tokens": 1024,
            "device": torch.device("cpu"),
        }

        kwargs.update(overrides)

        estimator = (
            working_memory.estimate_interleaved_memory_plan
            if phase_plan
            else working_memory.estimate_interleaved_working_memory_bytes
        )
        return estimator(memory_model, **kwargs)

    return calculate


def test_interleaved_memory_accounts_for_feedback(estimate):
    # One possible revision, 1024 image tokens and two CFG branches.
    positive_limit = 2563
    image_limit = 1059

    kv_bytes = 172032 * (positive_limit + image_limit + 2048)

    migration_bytes = 2 * positive_limit * 8 * 128 * 2

    activation_bytes = (positive_limit + 1024) * 512 * 1024

    attention_bytes = (
        32 * 17 * 512 * positive_limit
        + 8 * 1025 * positive_limit
        + 2 * 32 * positive_limit * 128 * 2
        + 2 * 1025 * 32 * 128 * 2
    )

    feedback_bytes = 4 * 3 * 1024**2 * 2 + 2 * 4096 * 1024 * 2 + 2 * 1024 * 4096 * 2

    expected = 2**30 + kv_bytes + migration_bytes + activation_bytes + attention_bytes + feedback_bytes

    assert estimate() == expected


def test_interleaved_memory_increases_with_image_limit(estimate):
    assert estimate(max_images=1) < estimate(max_images=2)
    assert estimate(max_images=2) < estimate(max_images=3)


def test_interleaved_memory_increases_with_cfg(estimate):
    assert estimate(image_conditioned_tokens=0) < estimate()


def test_interleaved_memory_increases_with_resolution(estimate):
    assert estimate() < estimate(width=2048, height=2048)


def test_interleaved_memory_increases_with_text_budget(estimate):
    assert estimate() < estimate(max_new_tokens=2048)


def test_interleaved_memory_increases_with_prompt_length(estimate):
    assert estimate() < estimate(positive_tokens=1024)


def test_interleaved_memory_prices_generation_attention(estimate, monkeypatch):
    from invokeai.backend.sensenova import working_memory

    baseline = estimate()

    generation_attention = 10 * 2**30

    def scores(**kwargs):
        assert kwargs["seq_len"] == 3587
        assert not kwargs["has_attn_mask"]
        return generation_attention

    monkeypatch.setattr(
        working_memory,
        "sdpa_score_matrix_bytes",
        scores,
    )

    language_attention = 32 * 17 * 512 * 2563 + 8 * 1025 * 2563 + 2 * 32 * 2563 * 128 * 2 + 2 * 1025 * 32 * 128 * 2

    assert estimate() - baseline == generation_attention - language_attention


def test_interleaved_memory_rejects_context_overflow(estimate, memory_model):
    memory_model.config.llm_config.max_position_embeddings = 2048

    with pytest.raises(ValueError, match="context exceeds"):
        estimate()


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 1024), (1024, 0), (1025, 1024)],
)
def test_interleaved_memory_rejects_invalid_dimensions(estimate, width, height):
    with pytest.raises(ValueError, match="Invalid SenseNova"):
        estimate(width=width, height=height)


def test_interleaved_memory_bounds_4mp_feedback(estimate):
    width, height = 1664, 2496
    image_tokens = 4056

    positive_limit = 5595
    image_limit = 4091

    kv_bytes = 172032 * (positive_limit + image_limit + 2 * image_tokens)

    migration_bytes = 2 * positive_limit * 8 * 128 * 2

    activation_bytes = (positive_limit + image_tokens) * 512 * 1024

    attention_bytes = (
        32 * 17 * 512 * positive_limit
        + 8 * (image_tokens + 1) * positive_limit
        + 2 * 32 * positive_limit * 128 * 2
        + 2 * (image_tokens + 1) * 32 * 128 * 2
    )

    vision_patches = (width // 16) * (height // 16)

    feedback_bytes = 4 * 3 * width * height * 2 + 2 * vision_patches * 1024 * 2 + 2 * image_tokens * 4096 * 2

    expected = 2**30 + kv_bytes + migration_bytes + activation_bytes + attention_bytes + feedback_bytes

    actual = estimate(width=width, height=height)

    assert actual == expected
    assert actual < 12 * 2**30


def test_interleaved_memory_does_not_chunk_initial_prompt(estimate):
    prompt_tokens = 4096

    actual = estimate(
        positive_tokens=prompt_tokens,
        image_conditioned_tokens=0,
        max_images=1,
        max_new_tokens=0,
    )

    # Initial prompt attention is still calculated in full.
    assert actual >= 32 * 17 * prompt_tokens**2


@pytest.mark.parametrize("max_images", [1, 2, 3])
@pytest.mark.parametrize("guidance", [0, 32])
def test_interleaved_phase_plan_preserves_combined_reservation(estimate, max_images, guidance):
    kwargs = {"max_images": max_images, "image_conditioned_tokens": guidance}
    plan = estimate(phase_plan=True, **kwargs)

    assert plan.combined_bytes == estimate(**kwargs)
    phases = [plan.prefill_bytes, plan.denoise_bytes, plan.decode_bytes]
    if max_images > 1:
        assert plan.feedback_bytes is not None
        phases.append(plan.feedback_bytes)
    else:
        assert plan.feedback_bytes is None

    assert all(4 * 2**30 <= phase <= plan.combined_bytes for phase in phases)


def test_interleaved_phase_plan_4mp_decode_uses_single_query(estimate):
    plan = estimate(
        phase_plan=True,
        width=1664,
        height=2496,
        positive_tokens=556,
        image_conditioned_tokens=8,
    )

    assert plan.feedback_bytes is not None
    assert plan.decode_bytes == 4 * 2**30
    assert plan.decode_bytes < plan.feedback_bytes < plan.combined_bytes
    assert plan.decode_bytes < plan.denoise_bytes < plan.combined_bytes


def test_interleaved_phase_plan_prices_large_decode_cache(estimate):
    # A long retained conversation must not be capped at the minimum reserve.
    kwargs = {"phase_plan": True, "max_new_tokens": 32768}
    plan = estimate(**kwargs)
    positive_limit = 512 + 32768 + 2 + 1025
    image_limit = 32 + 2 + 1025
    retained = 172032 * (positive_limit + image_limit)
    migration = 2 * positive_limit * 8 * 128 * 2
    attention = 32 * 17 * positive_limit + 8 * positive_limit + 2 * 32 * positive_limit * 128 * 2 + 2 * 32 * 128 * 2
    feedback = 4 * 3 * 1024**2 * 2 + 2 * 4096 * 1024 * 2 + 2 * 1024 * 4096 * 2

    assert plan.decode_bytes == 2**30 + retained + migration + 512 * 1024 + attention + feedback


def test_interleaved_phase_plan_isolates_denoise_attention(estimate, monkeypatch):
    from invokeai.backend.sensenova import working_memory

    kwargs = {"phase_plan": True, "width": 1664, "height": 2496}
    baseline = estimate(**kwargs)
    extra = 10 * 2**30
    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", lambda **kwargs: extra)
    plan = estimate(**kwargs)

    assert plan.denoise_bytes == baseline.denoise_bytes + extra
    assert plan.prefill_bytes == baseline.prefill_bytes
    assert plan.feedback_bytes == baseline.feedback_bytes
    assert plan.decode_bytes == baseline.decode_bytes


def test_interleaved_phase_plan_does_not_chunk_prompt_attention(estimate):
    plan = estimate(
        phase_plan=True,
        positive_tokens=4096,
        image_conditioned_tokens=0,
        max_images=1,
        max_new_tokens=0,
    )

    assert plan.prefill_bytes >= 32 * 17 * 4096**2


@pytest.mark.parametrize("guidance", [0, 32])
@pytest.mark.parametrize("resolution", [1024, 2048])
def test_live_denoise_reservation_does_not_charge_future_revisions(estimate, guidance, resolution):
    kwargs = {
        "phase_plan": True,
        "width": resolution,
        "height": resolution,
        "image_conditioned_tokens": guidance,
    }
    short = estimate(max_images=2, max_new_tokens=2048, **kwargs)
    long = estimate(max_images=10, max_new_tokens=18432, **kwargs)
    positive_length, image_length = 513, guidance + 1 if guidance else 0
    first = short.denoise_bytes_for_prefixes(positive_length, image_length)
    assert first == long.denoise_bytes_for_prefixes(positive_length, image_length)
    assert first < long.denoise_bytes
    feedback = (resolution // 32) ** 2 + 2
    second = long.denoise_bytes_for_prefixes(
        positive_length + feedback + 1821, image_length + feedback if guidance else 0
    )
    assert first <= second <= long.denoise_bytes


def test_live_denoise_matches_worst_case_at_prefix_limit(estimate):
    plan = estimate(phase_plan=True)
    assert plan.denoise_bytes_for_prefixes(2563, 1059) == plan.denoise_bytes


@pytest.mark.parametrize("positive,image", [(0, 33), (2564, 33), (513, 0), (513, 1060), (513, -1)])
def test_live_denoise_rejects_invalid_prefixes(estimate, positive, image):
    plan = estimate(phase_plan=True)
    with pytest.raises(ValueError, match="prefixes exceed"):
        plan.denoise_bytes_for_prefixes(positive, image)


def test_live_denoise_prices_actual_attention_length(estimate, monkeypatch):
    from invokeai.backend.sensenova import working_memory

    plan = estimate(phase_plan=True)
    lengths = []

    def scores(**kwargs):
        lengths.append(kwargs["seq_len"])
        return 0

    monkeypatch.setattr(working_memory, "sdpa_score_matrix_bytes", scores)
    plan.denoise_bytes_for_prefixes(513, 33)
    plan.denoise_bytes_for_prefixes(1539, 1059)
    assert lengths == [1537, 2563]


@pytest.mark.parametrize("guidance", [0, 32])
@pytest.mark.parametrize("resolution", [1024, 2048])
def test_live_feedback_reservation_does_not_charge_future_revisions(estimate, guidance, resolution):
    kwargs = {
        "phase_plan": True,
        "width": resolution,
        "height": resolution,
        "image_conditioned_tokens": guidance,
    }
    short = estimate(max_images=2, max_new_tokens=2048, **kwargs)
    long = estimate(max_images=10, max_new_tokens=18432, **kwargs)
    positive_length, image_length = 513, guidance + 1 if guidance else 0
    first = short.feedback_bytes_for_prefixes(positive_length, image_length)
    assert first == long.feedback_bytes_for_prefixes(positive_length, image_length)
    assert first <= short.feedback_bytes < long.feedback_bytes
    growth = (resolution // 32) ** 2 + 2
    second = long.feedback_bytes_for_prefixes(positive_length + growth + 1821, image_length + growth if guidance else 0)
    assert first <= second <= long.feedback_bytes


def test_live_feedback_matches_worst_case_at_prefix_limit(estimate):
    plan = estimate(phase_plan=True)
    assert plan.feedback_bytes_for_prefixes(2563 - 1025, 1059 - 1025) == plan.feedback_bytes


@pytest.mark.parametrize("positive,image", [(0, 33), (1539, 33), (513, 0), (513, 35), (513, -1)])
def test_live_feedback_rejects_invalid_prefixes(estimate, positive, image):
    plan = estimate(phase_plan=True)
    with pytest.raises(ValueError, match="prefixes exceed"):
        plan.feedback_bytes_for_prefixes(positive, image)


def test_live_feedback_rejects_single_image(estimate):
    plan = estimate(phase_plan=True, max_images=1)
    assert plan.feedback_bytes is None
    with pytest.raises(ValueError, match="not enabled"):
        plan.feedback_bytes_for_prefixes(513, 33)


def test_live_feedback_prices_appended_tokens(estimate):
    plan = estimate(phase_plan=True, width=2048, height=2048)
    positive, image = 513, 33
    query = 4097
    longest = positive + query
    retained = 172032 * (positive + image + 2 * query)
    migration = 2 * longest * 8 * 128 * 2
    attention = 32 * 17 * 512 * longest + 8 * query * longest
    attention += 2 * 32 * longest * 128 * 2 + 2 * query * 32 * 128 * 2
    features = 4 * 3 * 2048**2 * 2 + 2 * 16384 * 1024 * 2 + 2 * 4096 * 4096 * 2
    expected = max(4 * 2**30, 2**30 + retained + migration + query * 512 * 1024 + attention + features)
    assert plan.feedback_bytes_for_prefixes(positive, image) == expected


@pytest.mark.parametrize("guidance", [0, 32])
@pytest.mark.parametrize("resolution", [1024, 2048])
def test_live_decode_reservation_excludes_future_feedback(estimate, guidance, resolution):
    kwargs = {
        "phase_plan": True,
        "width": resolution,
        "height": resolution,
        "image_conditioned_tokens": guidance,
        "max_new_tokens": 4096,
    }
    short = estimate(max_images=2, **kwargs)
    long = estimate(max_images=10, **kwargs)
    first = short.decode_bytes_for_prefixes(512, guidance, 4096)
    assert first == long.decode_bytes_for_prefixes(512, guidance, 4096)
    assert first <= short.decode_bytes <= long.decode_bytes
    growth = (resolution // 32) ** 2 + 2
    after_feedback = long.decode_bytes_for_prefixes(512 + growth, guidance + growth if guidance else 0, 4096)
    assert first <= after_feedback <= long.decode_bytes


def test_live_decode_matches_worst_case_at_prefix_limit(estimate):
    plan = estimate(phase_plan=True)
    assert plan.decode_bytes_for_prefixes(2563 - 1, 1059 - 1, 0) == plan.decode_bytes


@pytest.mark.parametrize(
    "positive,image,remaining",
    [(0, 32, 1), (2563, 32, 0), (512, 0, 1), (512, 1059, 1), (512, -1, 1), (512, 32, -1), (512, 32, 1025)],
)
def test_live_decode_rejects_invalid_prefixes(estimate, positive, image, remaining):
    plan = estimate(phase_plan=True)
    with pytest.raises(ValueError, match="prefixes exceed"):
        plan.decode_bytes_for_prefixes(positive, image, remaining)


def test_live_decode_reserves_remaining_text_and_start_tokens(estimate):
    plan = estimate(phase_plan=True, max_images=10, max_new_tokens=32768)
    positive, image, remaining = 6000, 4096, 16384
    positive_end, image_end = positive + remaining + 1, image + 1
    retained = 172032 * (positive_end + image_end)
    migration = 2 * positive_end * 8 * 128 * 2
    attention = 32 * 17 * positive_end + 8 * positive_end + 2 * 32 * positive_end * 128 * 2 + 2 * 32 * 128 * 2
    features = 4 * 3 * 1024**2 * 2 + 2 * 4096 * 1024 * 2 + 2 * 1024 * 4096 * 2
    expected = max(4 * 2**30, 2**30 + retained + migration + 512 * 1024 + attention + features)
    assert plan.decode_bytes_for_prefixes(positive, image, remaining) == expected
    assert plan.decode_bytes_for_prefixes(positive, image, 0) < expected
