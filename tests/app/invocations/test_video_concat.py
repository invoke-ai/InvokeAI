"""Regression tests for VideoConcatInvocation._iter_joined_frames.

Covers two JPPhoto code-review findings (PR #9163):

1. ``fade_through_black`` claimed to emit ``transition_frames`` frames per boundary but
   used a symmetric ``tf // 2`` split, dropping one frame for odd ``tf``. The fix splits
   asymmetrically: ``tail_half = tf // 2`` consumed from the previous clip's tail,
   ``head_half = tf - tail_half`` from the next clip's head, so the emitted total is
   exactly ``tf`` for both parities.

2. The node fully decoded every input into RAM before encoding, so a long upload (the
   API admits 1 GB compressed) could expand to tens of gigabytes of frames. Joining is
   now a generator that pulls frames lazily and buffers only the transition windows —
   the streaming tests pin that output begins before the inputs are exhausted and that
   look-ahead stays bounded by ``transition_frames``.

We exercise ``_iter_joined_frames`` directly because it is the pure transformation
implementing the contract (the surrounding ``invoke()`` deals with imageio
encode/decode plumbing that isn't germane to the math).
"""

from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from invokeai.app.invocations.fields import VideoField
from invokeai.app.invocations.video_concat import (
    MAX_TRANSITION_MEMORY_BYTES,
    VideoConcatInvocation,
    _crossfade,
    _iter_frames_on_canvas,
)
from invokeai.app.services.session_processor.session_processor_common import CanceledException


def _invocation(transition: str, transition_frames: int) -> VideoConcatInvocation:
    # ``videos`` requires min_length=2 to construct; values are unused by ``_iter_joined_frames``.
    return VideoConcatInvocation(
        videos=[VideoField(video_name="a"), VideoField(video_name="b")],
        transition=transition,  # type: ignore[arg-type]
        transition_frames=transition_frames,
    )


def _clip(value: int, n: int) -> list[np.ndarray]:
    return [np.full((4, 4, 3), value, dtype=np.uint8) for _ in range(n)]


class TestFadeThroughBlackOddTf:
    """fade_through_black must emit exactly tf frames per boundary, even for odd tf."""

    @pytest.mark.parametrize("tf", [1, 2, 3, 4, 5, 7, 8])
    def test_total_length_preserved(self, tf: int) -> None:
        clip_a = _clip(200, 10)
        clip_b = _clip(100, 10)
        v = _invocation("fade_through_black", tf)
        out = list(v._iter_joined_frames([clip_a, clip_b]))
        # fade_through_black: each boundary consumes tf frames (tail_half from A + head_half from B)
        # and emits exactly tf frames in their place, so the total length is preserved.
        assert len(out) == len(clip_a) + len(clip_b)

    def test_three_clip_chain(self) -> None:
        clip_a = _clip(200, 10)
        clip_b = _clip(150, 10)
        clip_c = _clip(100, 10)
        v = _invocation("fade_through_black", 3)
        out = list(v._iter_joined_frames([clip_a, clip_b, clip_c]))
        # 30 input frames - 2 boundaries each consuming 3 + emitting 3 = 30 output frames.
        assert len(out) == 30


class TestFadeThroughBlackTransitionFrames:
    """Validation should accept odd tf when both halves fit within their adjacent clips."""

    def test_odd_tf_validation_uses_correct_halves(self) -> None:
        # tf=5 → tail_half=2, head_half=3. A 5-frame clip would fail with the previous
        # symmetric split (2+2 ≤ 5 was fine, but the math now needs head_half=3 from
        # clip[1] head + tail_half=2 from clip[1] tail = 5 ≤ 5 → still fits).
        clip_a = _clip(200, 5)
        clip_b = _clip(100, 5)
        clip_c = _clip(50, 5)
        v = _invocation("fade_through_black", 5)
        out = list(v._iter_joined_frames([clip_a, clip_b, clip_c]))
        assert len(out) == 15


class TestCrossfadeTransitionLength:
    """Crossfade behaviour is unchanged; pin its length for safety."""

    def test_crossfade_shortens_by_tf_per_boundary(self) -> None:
        clip_a = _clip(200, 10)
        clip_b = _clip(100, 10)
        v = _invocation("crossfade", 5)
        out = list(v._iter_joined_frames([clip_a, clip_b]))
        # 20 input - 5 frames consumed from each side (10 total) + 5 blended emitted = 15.
        assert len(out) == 15

    def test_extension_join_blends_the_sources_last_frame_into_the_new_clips_second(self) -> None:
        # The timeline places an extension's take a - 1 frames into a 2-frame crossfade join of a source tail (a frames)
        # and the new clip (b frames, opening on the source's last frame): that frame must be the source's last frame
        # blended into the new clip's second, two thirds of the way, and the join a + b - 2 frames long.
        a, b = 4, 9
        source = [np.full((4, 4, 3), 10 * i, dtype=np.uint8) for i in range(a)]
        new = [np.full((4, 4, 3), 100 + 10 * j, dtype=np.uint8) for j in range(b)]
        out = list(_invocation("crossfade", 2)._iter_joined_frames([source, new]))
        assert len(out) == a + b - 2
        expected = source[a - 1].astype(float) / 3 + new[1].astype(float) * 2 / 3
        assert np.abs(out[a - 1].astype(float) - expected).max() <= 1


class TestCutNoTransitionFrames:
    """transition='cut' or tf=0 returns the raw concatenation."""

    def test_cut_concatenates_directly(self) -> None:
        clip_a = _clip(200, 4)
        clip_b = _clip(100, 6)
        v = _invocation("cut", 0)
        out = list(v._iter_joined_frames([clip_a, clip_b]))
        assert len(out) == 10

    def test_fade_through_black_tf_zero(self) -> None:
        clip_a = _clip(200, 4)
        clip_b = _clip(100, 6)
        v = _invocation("fade_through_black", 0)
        out = list(v._iter_joined_frames([clip_a, clip_b]))
        assert len(out) == 10


class TestStreamingJoin:
    """Joining must stream: output frames are yielded before the inputs are exhausted,
    and look-ahead into the decoders stays bounded by the transition window."""

    def _tracked_clip(self, value: int, n: int, pulled: list[int]) -> Iterator[np.ndarray]:
        def gen() -> Iterator[np.ndarray]:
            for _ in range(n):
                pulled[0] += 1
                yield np.full((4, 4, 3), value, dtype=np.uint8)

        return gen()

    def test_cut_emits_first_frame_after_single_pull(self) -> None:
        pulled = [0]
        v = _invocation("cut", 0)
        gen = v._iter_joined_frames([self._tracked_clip(200, 100, pulled), self._tracked_clip(100, 100, pulled)])
        next(gen)
        # Producing the first output frame must not decode the rest of either clip.
        assert pulled[0] == 1

    @pytest.mark.parametrize("transition", ["crossfade", "fade_through_black"])
    def test_lookahead_bounded_by_transition_window(self, transition: str) -> None:
        tf = 5
        pulled = [0]
        v = _invocation(transition, tf)
        gen = v._iter_joined_frames([self._tracked_clip(200, 60, pulled), self._tracked_clip(100, 60, pulled)])
        emitted = 0
        max_lookahead = 0
        for _ in gen:
            emitted += 1
            max_lookahead = max(max_lookahead, pulled[0] - emitted)
        # At any moment the generator holds at most the previous clip's tail window plus
        # the next clip's head window — never a whole decoded clip.
        assert max_lookahead <= 2 * tf + 1
        assert pulled[0] == 120  # every input frame was still consumed exactly once

    def test_streamed_output_matches_eager_reference(self) -> None:
        # The join must be frame-for-frame identical whether clips arrive as one-shot
        # iterators (the decoder) or materialized lists — guarding against any accidental
        # reliance on len()/indexing sneaking back into the streaming path.
        clip_a = [np.full((4, 4, 3), 20 + i, dtype=np.uint8) for i in range(12)]
        clip_b = [np.full((4, 4, 3), 120 + i, dtype=np.uint8) for i in range(12)]
        for transition, tf in [("cut", 0), ("crossfade", 4), ("fade_through_black", 5)]:
            v = _invocation(transition, tf)
            streamed = list(v._iter_joined_frames([iter(clip_a), iter(clip_b)]))
            eager = list(v._iter_joined_frames([clip_a, clip_b]))
            assert len(streamed) == len(eager)
            for s, e in zip(streamed, eager, strict=True):
                assert np.array_equal(s, e)

    def test_short_clip_still_raises(self) -> None:
        v = _invocation("crossfade", 8)
        with pytest.raises(ValueError, match="transitions need"):
            list(v._iter_joined_frames([iter(_clip(200, 4)), iter(_clip(100, 20))]))

    def test_crossfade_yields_without_materializing_all_blends(self) -> None:
        a = _clip(200, 8)
        b = _clip(100, 8)
        blended = _crossfade(a, b)
        assert isinstance(blended, Iterator)
        assert next(blended).shape == (4, 4, 3)


class TestResourceBounds:
    def test_rejects_transition_window_over_memory_budget(self) -> None:
        v = _invocation("crossfade", 240)
        with pytest.raises(ValueError, match="memory budget"):
            v._validate_transition_memory(width=8192, height=8192)

    def test_accepts_small_transition_window(self) -> None:
        v = _invocation("crossfade", 8)
        assert v._estimate_transition_memory(width=512, height=512) < MAX_TRANSITION_MEMORY_BYTES
        v._validate_transition_memory(width=512, height=512)

    def test_consumed_crossfade_windows_are_released_before_buffering_the_next_tail(self) -> None:
        v = _invocation("crossfade", 4)
        joined = v._iter_joined_frames([iter(_clip(200, 12)), iter(_clip(100, 12)), iter(_clip(50, 12))])

        for _ in range(13):
            next(joined)

        assert joined.gi_frame is not None
        assert joined.gi_frame.f_locals["a_tail"] == []
        assert joined.gi_frame.f_locals["b_head"] == []

    def test_cancellation_stops_join(self) -> None:
        v = _invocation("cut", 0)
        with pytest.raises(CanceledException):
            next(v._iter_joined_frames([iter(_clip(200, 10)), iter(_clip(100, 10))], is_canceled=lambda: True))


class TestFrameRateValidation:
    def test_matching_source_rates_use_first_rate(self) -> None:
        invocation = _invocation("cut", 0)
        assert invocation._resolve_output_fps([16.0, 16.0]) == 16.0

    def test_mismatched_source_rates_require_explicit_override(self) -> None:
        invocation = _invocation("cut", 0)
        with pytest.raises(ValueError, match="frame rates"):
            invocation._resolve_output_fps([16.0, 24.0])

    def test_unknown_rate_mixed_with_agreeing_known_rates_uses_known_rate(self) -> None:
        # probe_video reports None for metadata-poor containers; that must not fail a
        # concat whose known rates agree — only disagreement between known rates errors.
        invocation = _invocation("cut", 0)
        assert invocation._resolve_output_fps([16.0, None, 16.0]) == 16.0

    def test_all_unknown_rates_fall_back_to_default(self) -> None:
        invocation = _invocation("cut", 0)
        assert invocation._resolve_output_fps([None, None]) == 16.0

    def test_explicit_output_rate_allows_retiming(self) -> None:
        invocation = VideoConcatInvocation(
            videos=[VideoField(video_name="a"), VideoField(video_name="b")],
            transition="cut",
            fps=20,
        )
        assert invocation._resolve_output_fps([16.0, 24.0]) == 20.0


class TestSizeMismatch:
    """Mismatched inputs: refuse by default, resample onto the first clip on request.

    A generated continuation never matches the footage it extends -- video models render
    onto their own fixed canvas family -- so the Extend workflows set `match_first` and let
    the source clip, which is first in the collect order, decide the output canvas.
    """

    @staticmethod
    def _invoke(size_mismatch: str, sizes: list[tuple[int, int]]) -> MagicMock:
        invocation = VideoConcatInvocation(
            videos=[VideoField(video_name=f"v{i}") for i in range(len(sizes))],
            transition="cut",
            size_mismatch=size_mismatch,  # type: ignore[arg-type]
        )
        context = MagicMock()
        context.videos.get_path.side_effect = lambda name: Path(f"{name}.mp4")
        context.util.is_canceled.return_value = False
        probes = [(w, h, 1.0, 16.0) for (w, h) in sizes]
        # Each clip decodes at its own size; the node is what brings them onto one canvas.
        by_path = {f"v{i}.mp4": (w, h) for i, (w, h) in enumerate(sizes)}

        def frames(path: Path, **_: object) -> Iterator[np.ndarray]:
            w, h = by_path[path.name]
            yield from [np.full((h, w, 3), 7, dtype=np.uint8) for _ in range(4)]

        with (
            patch("invokeai.app.invocations.video_concat.probe_video", side_effect=probes),
            patch("invokeai.app.invocations.video_concat.make_mp4_writer", return_value=MagicMock()),
            patch("invokeai.app.invocations.video_concat.iter_video_frames", side_effect=frames),
            patch("invokeai.app.invocations.video_concat.extract_audio_pcm", return_value=None),
            # The inputs are not real files, so there is no sample table to splice from.
            patch("invokeai.app.invocations.video_concat.read_h264_layout", return_value=None),
            patch("invokeai.app.util.video_smart_concat.read_h264_layout", return_value=None),
            patch("invokeai.app.invocations.video_concat.VideoOutput.build", return_value=MagicMock()),
        ):
            invocation.invoke(context)

        return context

    def test_mismatched_inputs_are_refused_by_default(self) -> None:
        with pytest.raises(ValueError, match="must share the same dimensions"):
            self._invoke("error", [(1920, 1080), (848, 480)])

    def test_match_first_saves_the_first_clips_canvas(self) -> None:
        context = self._invoke("match_first", [(1920, 1080), (848, 480)])
        saved = context.videos.save.call_args.kwargs
        assert (saved["width"], saved["height"]) == (1920, 1080)

    def test_matching_inputs_need_no_policy(self) -> None:
        context = self._invoke("error", [(848, 480), (848, 480)])
        saved = context.videos.save.call_args.kwargs
        assert (saved["width"], saved["height"]) == (848, 480)


class TestIterFramesOnCanvas:
    def test_frames_are_resampled_to_the_target(self) -> None:
        frames = _clip(120, 3)
        assert [f.shape for f in _iter_frames_on_canvas(iter(frames), (8, 6))] == [(6, 8, 3)] * 3

    def test_frames_already_on_target_are_untouched(self) -> None:
        frames = _clip(120, 2)
        out = list(_iter_frames_on_canvas(iter(frames), (4, 4)))
        assert all(a is b for a, b in zip(out, frames, strict=True))
