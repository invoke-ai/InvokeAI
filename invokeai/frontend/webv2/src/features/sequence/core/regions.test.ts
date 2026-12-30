import { describe, expect, it } from 'vitest';

import type { Region } from './document';
import type { ModelFrameGrid } from './regions';
import type { FrameRate } from './ticks';

import { parseSequenceDocument } from './document';
import { fitRegionToModel, modelSpanTicks, regionMode, segmentFrameCounts } from './regions';
import { FORMAT_24, makeDocument, makeKeyframe, makeRegion, SECOND } from './sequence.testing';

/** `multiple * k + offset` frames, at least one step, as the Video panel snaps LTX-2 (8k+1) and Wan (4k+1). */
const gridOf = (fps: number, multiple: number, offset: number, maxFrames: number): ModelFrameGrid => ({
  fps,
  maxFrames,
  snap: (frames) => Math.max(1, Math.round((frames - offset) / multiple)) * multiple + offset,
});

const LTX_LIKE = gridOf(24, 8, 1, 121);
const WAN_LIKE = gridOf(16, 4, 1, 81);

describe('regionMode', () => {
  const at = (...ticks: number[]) => ticks.map((tick, index) => makeKeyframe(`k${index}`, tick));
  const cases: [string, Partial<Region>, string][] = [
    ['free, no keyframes', {}, 'txt2vid'],
    ['free, keyframe at start', { keyframes: at(0) }, 'first-frame'],
    ['free, keyframe at end', { keyframes: at(2 * SECOND) }, 'last-frame'],
    ['free, two keyframes', { keyframes: at(0, 2 * SECOND) }, 'first-last'],
    ['extend', { kind: 'extend' }, 'extend'],
    ['bridge', { keyframes: at(0, 2 * SECOND), kind: 'bridge' }, 'first-last'],
  ];

  it.each(cases)('%s', (_, overrides, mode) => {
    expect(regionMode(makeRegion('r', overrides))).toBe(mode);
  });
});

describe('segmentFrameCounts', () => {
  it('rounds each segment to the model frame grid', () => {
    // Segments of 1 s, 2 s and 0.3 s.
    const region = makeRegion('r', {
      duration: 3.3 * SECOND,
      keyframes: [
        makeKeyframe('a', 0),
        makeKeyframe('b', SECOND),
        makeKeyframe('c', 3 * SECOND),
        makeKeyframe('d', 3.3 * SECOND),
      ],
    });
    // 24, 48, 7.2 frames -> nearest 8k+1 (at least one step): 25, 49, 9.
    expect(segmentFrameCounts(region, LTX_LIKE)).toEqual([25, 49, 9]);
    // 16, 32, 4.8 frames -> nearest 4k+1: 17, 33, 5.
    expect(segmentFrameCounts(region, WAN_LIKE)).toEqual([17, 33, 5]);
  });

  it('takes the nearest of fixed frame-count choices', () => {
    // MiniMax H3 offers 90 + 17i frames at 24 fps; 3 s is 72 frames, nearest 90; 5 s is 120, nearest 124.
    const choices = [90, 107, 124, 141];
    const fixed: ModelFrameGrid = {
      fps: 24,
      maxFrames: 141,
      snap: (frames) =>
        choices.reduce((best, choice) => (Math.abs(choice - frames) < Math.abs(best - frames) ? choice : best)),
    };
    expect(segmentFrameCounts(makeRegion('r', { duration: 3 * SECOND }), fixed)).toEqual([90]);
    expect(segmentFrameCounts(makeRegion('r', { duration: 5 * SECOND }), fixed)).toEqual([124]);
  });

  it('caps a segment at the model maximum', () => {
    expect(segmentFrameCounts(makeRegion('r', { duration: 10 * SECOND }), WAN_LIKE)).toEqual([81]);
  });
});

describe('fitRegionToModel', () => {
  const region = makeRegion('r', {
    duration: 9 * SECOND,
    keyframes: [makeKeyframe('a', 0), makeKeyframe('b', 7 * SECOND), makeKeyframe('c', 9 * SECOND)],
  });

  // Max 81 frames at 16 fps = 5.0625 s: 121.5 frames at 24 fps and 151.875 at 30 fps, floored to whole frames.
  it.each([
    [{ den: 1, num: 24 }, 121 * 30_000],
    [{ den: 1, num: 30 }, 151 * 24_000],
  ])('shortens an overlong segment to whole %o frames and moves later keyframes earlier', (fps, kept) => {
    const cut = 7 * SECOND - kept;
    const fitted = fitRegionToModel(region, WAN_LIKE, fps);

    expect(fitted.keyframes.map((keyframe) => keyframe.at)).toEqual([0, kept, 9 * SECOND - cut]);
    expect(fitted.duration).toBe(9 * SECOND - cut);
  });

  const LTX_LIKE_AT_16: ModelFrameGrid = gridOf(16, 8, 1, 81);

  it('cuts a segment that is too long even when its frame count rounds down to the maximum', () => {
    // 126 frames at 24 fps (5.25 s) is 84 model frames, which round to 81; the maximum is 121 sequence frames.
    expect(
      fitRegionToModel(makeRegion('r', { duration: 126 * 30_000 }), LTX_LIKE_AT_16, { den: 1, num: 24 }).duration
    ).toBe(121 * 30_000);
  });

  it('keeps a lone last-frame keyframe at the shortened end', () => {
    const fitted = fitRegionToModel(
      makeRegion('r', { duration: 10 * SECOND, keyframes: [makeKeyframe('k', 10 * SECOND)] }),
      LTX_LIKE_AT_16,
      { den: 1, num: 24 }
    );
    expect(fitted.keyframes[0]!.at).toBe(fitted.duration);
  });

  it('leaves a region that fits unchanged', () => {
    const fits = makeRegion('r', { duration: 4 * SECOND });
    expect(fitRegionToModel(fits, LTX_LIKE, { den: 1, num: 24 })).toBe(fits);
  });
});

describe('fitRegionToModel on the sequence grid', () => {
  const LTX2: ModelFrameGrid = gridOf(24, 8, 1, 257);
  const rates: [string, FrameRate][] = [
    ['23.976', { den: 1001, num: 24000 }],
    ['15', { den: 1, num: 15 }],
  ];
  const grids: [string, ModelFrameGrid][] = [
    ['Wan', WAN_LIKE],
    ['LTX-2', LTX2],
  ];

  it.each(rates.flatMap(([rate, fps]) => grids.map(([model, grid]) => [rate, model, fps, grid] as const)))(
    'keeps %s fps regions valid for %s',
    (_, __, fps, grid) => {
      const frame = (720_000 * fps.den) / fps.num;
      const total = 600;
      for (let middle = 1; middle < total; middle += 7) {
        const region = makeRegion('r', {
          duration: total * frame,
          keyframes: [makeKeyframe('a', 0), makeKeyframe('b', middle * frame), makeKeyframe('c', total * frame)],
        });
        const fitted = fitRegionToModel(region, grid, fps);
        const doc = makeDocument({ format: { ...FORMAT_24, fps }, regions: [fitted] });
        expect(parseSequenceDocument(doc)).toMatchObject({ ok: true });
        expect(segmentFrameCounts(fitted, grid).every((count) => count <= grid.maxFrames)).toBe(true);
      }
    }
  );
});

describe('fitRegionToModel edge shapes', () => {
  const FPS_24 = { den: 1, num: 24 };

  it('shortens a bridge and keeps its last keyframe at the end', () => {
    const bridge = makeRegion('r', {
      duration: 10 * SECOND,
      keyframes: [makeKeyframe('a', 0), makeKeyframe('b', 10 * SECOND)],
      kind: 'bridge',
    });
    const fitted = fitRegionToModel(bridge, WAN_LIKE, FPS_24);

    expect(fitted.keyframes.map((keyframe) => keyframe.at)).toEqual([0, 121 * 30_000]);
    expect(parseSequenceDocument(makeDocument({ format: FORMAT_24, regions: [fitted] }))).toMatchObject({ ok: true });
  });

  it('never shrinks a segment below one sequence frame', () => {
    const tiny: ModelFrameGrid = gridOf(100, 1, 0, 1);
    expect(fitRegionToModel(makeRegion('r', { duration: SECOND }), tiny, FPS_24).duration).toBe(30_000);
  });
});

describe('modelSpanTicks', () => {
  const FPS_24 = { den: 1, num: 24 };
  it('picks the nearest length the model makes that fits the room, in sequence frames', () => {
    // 1 s at 16 fps asks for 16 frames; Wan makes 17 (4n + 1), 17/16 s, 25.5 sequence frames, floored to 25.
    expect(modelSpanTicks(SECOND, 10 * SECOND, WAN_LIKE, FPS_24)).toBe(25 * (SECOND / 24));
    // Too little room for 17 frames: 13 frames, 19.5 sequence frames, floored to 19.
    expect(modelSpanTicks(SECOND, 19.9 * (SECOND / 24), WAN_LIKE, FPS_24)).toBe(19 * (SECOND / 24));
    // Up to the model's shortest run when the request is shorter.
    expect(modelSpanTicks(SECOND / 24, 10 * SECOND, LTX_LIKE, FPS_24)).toBe(9 * (SECOND / 24));
  });

  it('never runs past the end of the video it asks for', () => {
    // Wan's 81 frames at 16 fps last 5.0625 s: 151.875 frames at 30 fps, so 151, not 152 that would show black.
    const fps30 = { den: 1, num: 30 };
    expect(modelSpanTicks(5 * SECOND, 10 * SECOND, WAN_LIKE, fps30)).toBe(151 * (SECOND / 30));
  });

  it('is null when not even the shortest run fits', () => {
    expect(modelSpanTicks(SECOND / 24, SECOND / 4, LTX_LIKE, FPS_24)).toBeNull();
  });
});
