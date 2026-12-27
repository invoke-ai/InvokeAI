"""Exercise the native interleaved loop across multiple image revisions."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from invokeai.backend.sensenova import interleaved_sampling as sampling
from invokeai.backend.sensenova.text_generation import TextGenerationResult


@pytest.mark.parametrize(
    ("max_images", "segments", "expected_images", "cancel_at"),
    [
        (3, [(0, "image_start"), (2, "image_start"), (3, "image_start")], 3, None),
        (10, [(0, "image_start")] + [(1, "image_start")] * 9, 10, None),
        (10, [(0, "image_start"), (2, "image_start"), (0, "eos")], 2, None),
        (10, [(0, "image_start"), (32, "token_limit")], 1, None),
        (3, [(0, "image_start"), (2, "image_start"), (3, "image_start")], 2, 3),
    ],
    ids=["three-images", "ten-images", "early-eos", "token-limit", "cancel-third-image"],
)
@pytest.mark.parametrize("cfg_scale", [1.0, 4.0])
def test_interleaved_multiple_images(monkeypatch, max_images, segments, expected_images, cancel_at, cfg_scale):
    """Script the model decisions, but execute the production orchestration loop."""
    device = torch.device("cpu")
    backbone = SimpleNamespace(current_index=-1, vocab_size=128)
    expert = SimpleNamespace(
        downsample_ratio=0.5,
        patch_size=16,
        concat_time_token_num=0,
        language_model=SimpleNamespace(model=backbone),
        template="test",
        _build_t2i_image_indexes=Mock(return_value=None),
    )
    tokenizer = SimpleNamespace(unk_token_id=0, convert_tokens_to_ids=lambda _: [2, 3, 4])
    head = torch.nn.Identity()
    tower = object()
    caches = []
    released = []
    feedback = []
    progress = []
    images = []
    decode_budgets = []
    reservation_budgets = []
    phases = []
    scripted = iter(segments)
    logits = torch.zeros((1, 1, 128))

    @contextmanager
    def expert_context(phase, live_bytes, positive_length, image_length, remaining_text_tokens):
        assert not phases
        assert positive_length == (caches[0].tokens if caches else 0)
        assert image_length == (caches[1].tokens if len(caches) > 1 else 0)
        if phase == "decode":
            reservation_budgets.append(remaining_text_tokens)
        else:
            assert remaining_text_tokens == 0
        phases.append(phase)
        try:
            yield expert
        finally:
            phases.pop()

    def forward(_backbone, language_head, input_ids, *, next_position, cache=None):
        assert phases[0] in ("prefill", "decode")
        if cache is None:
            cache = SimpleNamespace(layers=[], tokens=0)
            cache.get_seq_length = lambda cache=cache: cache.tokens
            caches.append(cache)
        cache.tokens += input_ids.shape[1]
        return logits if language_head is not None else None, cache

    def decode(_backbone, _head, _logits, *, cache, next_position, max_new_tokens, **kwargs):
        assert phases == ["decode"]
        assert cache is caches[0]
        decode_budgets.append(max_new_tokens)
        count, reason = next(scripted)
        assert count <= max_new_tokens
        cache.tokens += count
        return TextGenerationResult([5] * count, cache, next_position + count, reason)

    class Cancelled(Exception):
        pass

    def sample(_expert, *, positive_cache, image_cache, step_callback, **kwargs):
        assert phases == ["denoise"]
        assert positive_cache is caches[0]
        assert image_cache is (caches[1] if cfg_scale > 1 else None)
        number = len(images) + 1
        if number == cancel_at:
            raise Cancelled
        pixels = torch.full((1, 3, 64, 64), float(number))
        images.append(pixels)
        step_callback(1, pixels)
        return pixels

    def vision_context(live_bytes, positive_length, image_length):
        assert not phases
        assert positive_length == caches[0].tokens
        assert image_length == (caches[1].tokens if cfg_scale > 1 else 0)
        return nullcontext((tower, device))

    def encode(_tower, pixels, *, device):
        assert not phases
        assert pixels is images[-1]
        return pixels, None

    def append(_backbone, language_head, features, grid_hw, *, cache, next_position, **kwargs):
        assert phases == ["feedback"]
        assert features is images[-1]
        feedback.append((len(images), cache is caches[0]))
        cache.tokens += 5
        return logits if language_head is not None else None, cache, next_position + 2

    monkeypatch.setattr(sampling, "get_conv_template", lambda _: SimpleNamespace(sep="<eos>"))
    monkeypatch.setattr(sampling, "validate_image_size", Mock())
    monkeypatch.setattr(sampling, "validate_vision_image_size", Mock())
    monkeypatch.setattr(sampling, "shifted_timesteps", lambda *args: torch.tensor([1.0, 0.0]))
    monkeypatch.setattr(
        sampling,
        "tokenize_interleaved_prefixes",
        lambda *args, **kwargs: (
            torch.ones((1, 3), dtype=torch.long),
            torch.ones((1, 2), dtype=torch.long) if cfg_scale > 1 else None,
        ),
    )
    monkeypatch.setattr(sampling, "forward_text_tokens", forward)
    monkeypatch.setattr(sampling, "generate_text_until", decode)
    monkeypatch.setattr(sampling, "_prepare_denoise_cache", Mock())
    monkeypatch.setattr(sampling, "compact_denoise_prefix", Mock())
    monkeypatch.setattr(sampling, "_release_denoise_cache", released.append)
    monkeypatch.setattr(sampling, "sample_image_from_prefixes", sample)
    monkeypatch.setattr(sampling, "encode_generated_image", encode)
    monkeypatch.setattr(sampling, "append_image_feedback", append)

    def run():
        return sampling.generate_self_corrected_image(
            None,
            lambda _: nullcontext(head),
            vision_context,
            tokenizer,
            "A test image.",
            width=64,
            height=64,
            steps=1,
            cfg_scale=cfg_scale,
            seed=42,
            device=device,
            max_images=max_images,
            max_new_tokens=32,
            step_callback=lambda number, step, pixels: progress.append((number, step)),
            expert_context=expert_context,
        )

    if cancel_at is not None:
        with pytest.raises(Cancelled):
            run()
    else:
        assert run() is images[-1]

    assert len(images) == expected_images
    assert progress == [(number, 1) for number in range(1, expected_images + 1)]
    feedback_count = expected_images - int(expected_images == max_images)
    assert feedback == [
        (number, positive)
        for number in range(1, feedback_count + 1)
        for positive in ([True, False] if cfg_scale > 1 else [True])
    ]
    assert decode_budgets == [32 - sum(count for count, _ in segments[:i]) for i in range(len(segments))]
    assert reservation_budgets == decode_budgets
    assert released[0] is caches[0]
    assert released[1] is (caches[1] if cfg_scale > 1 else None)
    assert len(released) == 2
    assert not phases
    assert backbone.current_index == -1
