import type { ModelFrameGrid } from '@features/sequence/core/regions';

import { withCandidates } from '@features/sequence/core/document';
import { makeClip, makeDocument, makeRegion, SECOND } from '@features/sequence/core/sequence.testing';
import { createDefaultVideoWidgetValues, resolveVideoMode } from '@features/video';
import { describe, expect, it } from 'vitest';

import {
  clipShownFrames,
  extendGrid,
  extendRun,
  extendSource,
  resampledFrameCount,
  runOnce,
  sameRegionTakes,
  soundtrackValues,
} from './regionGeneration';

/** Accepted counts nearest a request, as the families' rules: Wan 4n + 1 up to 81, LTX-2 8n + 1 up to 257, H3 17n + 90. */
const gridOf = (fps: number, min: number, step: number, max: number): ModelFrameGrid => ({
  fps,
  maxFrames: max,
  snap: (count) => Math.round((Math.min(max, Math.max(min, count)) - min) / step) * step + min,
});
const source = (fps: number, startFrame: number, endFrame: number) => ({
  endFrame,
  fps,
  height: 720,
  numFrames: 300,
  startFrame,
  video_name: 'fox.mp4',
  width: 1280,
});
const FPS_30 = { den: 1, num: 30 };
const WAN = { base: 'wan', variant: 'i2v_a14b' };

describe('extendRun', () => {
  it('Wan: made at 16 fps and resampled to the source rate; the take starts on the second blend frame', () => {
    // 90 source frames at 30 fps; the joined video is 90 + M - 2 frames, M the N new frames resampled, the take from 89.
    const run = extendRun(WAN, gridOf(16, 5, 4, 81), source(30, 0, 89), 17, 2 * SECOND, FPS_30);
    // 60 new frames after the take starts need M - 1 >= 60, M = floor(N × 30 / 16 + 0.5): N = 33 (4 × 7 + 1) gives 62;
    // 29 gives 54.
    expect(run).toEqual({ in: (89 / 30) * SECOND, numFrames: 33 });
  });

  it('Wan at a 16 fps source: no resampling, the counts of a plain join', () => {
    // 80 frames at 16 fps; the take from frame 79; 32 new frames need N - 1 >= 32: 33.
    const run = extendRun(WAN, gridOf(16, 5, 4, 81), source(16, 0, 79), 17, 2 * SECOND, { den: 1, num: 16 });
    expect(run).toEqual({ in: (79 / 16) * SECOND, numFrames: 33 });
  });

  it('LTX-2: plays at the source rate; the context frames replay the source and the take starts after them', () => {
    // 72 source frames at 24 fps from frame 24; 17 context frames crossfade into the source's last 17.
    const run = extendRun({ base: 'ltx-2' }, gridOf(24, 9, 8, 257), source(24, 24, 95), 17, 2 * SECOND, {
      den: 1,
      num: 24,
    });
    // 48 new frames need N - 17 >= 48: 65 is 8 × 8 + 1.
    expect(run).toEqual({ in: 3 * SECOND, numFrames: 65 });
  });

  it('H3: plays at 24 fps whatever the source; the shortest run is longer than needed', () => {
    const run = extendRun({ base: 'minimax-h3' }, gridOf(24, 90, 17, 345), source(30, 0, 89), 17, 2 * SECOND, FPS_30);
    // The take starts 89 frames in at 24 fps, 3.708 s, nearest sequence frame 3.7 s; 49 frames rounds up to 90.
    expect(run).toEqual({ in: 3.7 * SECOND, numFrames: 90 });
  });
});

describe('Wan extension of a 29.97 fps clip', () => {
  // A 150-frame phone clip at 30000/1001, which the gallery reports as 29.97; the sequence runs at 30000/1001, where a
  // frame is 720000 × 1001 / 30000 = 24024 ticks.
  const NTSC = { den: 1001, num: 30000 };
  const FRAME = 24_024;
  const clip2997 = source(29.97, 0, 149);

  it('counts resampled frames as the backend node does', () => {
    // 81 × 29.97 / 16 = 151.72 -> 152; 33 × 29.97 / 16 = 61.81 -> 62; 16 -> 16 is the count itself.
    expect(resampledFrameCount(81, 16, 29.97)).toBe(152);
    expect(resampledFrameCount(33, 16, 29.97)).toBe(62);
    expect(resampledFrameCount(81, 16, 16)).toBe(81);
    expect(resampledFrameCount(1, 30, 1)).toBe(1);
  });

  it('a 5 s region: the take covers it to its last sequence frame', () => {
    const duration = 150 * FRAME;
    const run = extendRun(WAN, gridOf(16, 5, 4, 81), clip2997, 17, duration, NTSC);
    // The take starts on source frame 149, 149 / 29.97 s = 149.0002 sequence frames -> 149.
    expect(run.in).toBe(149 * FRAME);
    // The region ends 299 sequence frames in, 298.9997 frames at 29.97 -> 299, 150 past the take: M - 1 >= 150 needs
    // M >= 151, and 81 frames resample to 152 (80 is not a Wan count, 77 gives 144).
    expect(run.numFrames).toBe(81);
    // Joined: 150 + 152 - 2 = 300 frames at 30000/1001, one sequence frame each: past the region's 299, no black frame.
    expect((150 + 152 - 2) * FRAME).toBeGreaterThanOrEqual(run.in + duration);
  });

  it('a region fits to the resampled frames at the source rate, not to Wan frames retimed', () => {
    const grid = extendGrid(WAN, gridOf(16, 5, 4, 81), clip2997, 17);
    // 81 Wan frames resample to 152, one spent by the join: 151 frames at 29.97, 5.04 s, so a 5 s region fits.
    expect(grid).toMatchObject({ fps: 29.97, maxFrames: 151 });
    // Achievable lengths near 60: 29 -> 54 - 1 = 53, 33 -> 62 - 1 = 61.
    expect(grid.snap(60)).toBe(61);
    expect(grid.snap(151)).toBe(151);
  });
});

describe('Wan TI2V-5B extension', () => {
  it('is made at 24 fps, the rate its motion is for, and resampled from there', () => {
    // The same 90-frame 30 fps source and 2 s region as A14B's 33 frames: 60 new frames need M - 1 >= 60 with
    // M = floor(N × 30 / 24 + 0.5); N = 49 (4 × 11 + 1) gives floor(61.75) = 61, 45 gives floor(56.75) = 56.
    const run = extendRun(
      { base: 'wan', variant: 'ti2v_5b' },
      gridOf(16, 5, 4, 81),
      source(30, 0, 89),
      17,
      2 * SECOND,
      FPS_30
    );
    expect(run).toEqual({ in: (89 / 30) * SECOND, numFrames: 49 });
    // 81 frames at 24 fps resample to floor(81 × 1.25 + 0.5) = 101, one spent by the join.
    expect(extendGrid({ base: 'wan', variant: 'ti2v_5b' }, gridOf(16, 5, 4, 81), source(30, 0, 89), 17).maxFrames).toBe(
      100
    );
  });
});

describe('extendRun at another rate than the sequence', () => {
  it.each([2, 3, 62, 63])('a %i-frame source: the take plays the whole region from its snapped start', (frames) => {
    // A 24 fps sequence, 30 fps media, a 16-frame region; the take's start rounds to a sequence frame.
    const duration = (16 / 24) * SECOND;
    const run = extendRun(WAN, gridOf(16, 5, 4, 81), source(30, 0, frames - 1), 17, duration, { den: 1, num: 24 });
    // Wan's video is the source and the resampled new frames less the two the join blends: it must last to the region's
    // end. Each needs 21 new frames past the take (e.g. 2 frames: take at 1/24 s, region to 17/24 s = 21.25 frames at
    // 30): N = 13 resamples to floor(13 × 30 / 16 + 0.5) = 24 frames, of which 23 follow the take.
    expect(run.numFrames).toBe(13);
    const videoTicks = ((frames + 24 - 2) / 30) * SECOND;
    expect(videoTicks - run.in).toBeGreaterThanOrEqual(duration);
  });
});

describe('runOnce', () => {
  it('runs one task per key and timeline until it settles, whoever asks', async () => {
    const timeline = {};
    let release = () => {};
    const ran: string[] = [];
    const first = runOnce(
      timeline,
      'extend:c',
      () =>
        new Promise<void>((resolve) => {
          release = resolve;
        })
    );
    await runOnce(timeline, 'extend:c', () => Promise.resolve(void ran.push('again')));
    await runOnce(timeline, 'extend:d', () => Promise.resolve(void ran.push('other clip')));
    await runOnce({}, 'extend:c', () => Promise.resolve(void ran.push('other timeline')));
    release();
    await first;
    await runOnce(timeline, 'extend:c', () => Promise.resolve(void ran.push('after')));
    expect(ran).toEqual(['other clip', 'other timeline', 'after']);
  });

  it('frees the key when the task fails', async () => {
    const timeline = {};
    await expect(runOnce(timeline, 'k', () => Promise.reject(new Error('grab')))).rejects.toThrow('grab');
    const ran: string[] = [];
    await runOnce(timeline, 'k', () => Promise.resolve(void ran.push('again')));
    expect(ran).toEqual(['again']);
  });
});

describe('sameRegionTakes', () => {
  const take = (id: string) => ({ id, queueItemId: 'q', seed: 1, videoName: `${id}.mp4` });
  const region = makeRegion('r');
  const withTakes = (ids: string[], accepted: string | null) => ({
    ...region,
    segments: [{ ...region.segments[0]!, acceptedCandidateId: accepted, candidates: ids.map(take) }],
  });

  it('ignores takes arriving but not a different take accepted or the region moving', () => {
    expect(sameRegionTakes(withTakes(['a'], 'a'), withTakes(['a', 'b'], 'a'))).toBe(true);
    expect(sameRegionTakes(withTakes(['a', 'b'], 'a'), withTakes(['a', 'b'], 'b'))).toBe(false);
    expect(sameRegionTakes(withTakes(['a'], 'a'), { ...withTakes(['a'], 'a'), start: SECOND })).toBe(false);
    expect(sameRegionTakes(withTakes(['a'], 'a'), undefined)).toBe(false);
    // As a take arrives in the document: appended and remembered as delivered.
    const before = makeDocument({ regions: [withTakes(['a'], 'a')] });
    const arrived = withCandidates(before, new Map([[region.segments[0]!.id, [take('b')]]]));
    expect(sameRegionTakes(before.regions[0]!, arrived.regions[0])).toBe(true);
  });
});

describe('extendSource', () => {
  const media = source(30, 0, 299);
  const clip = (inSeconds: number, outSeconds: number) =>
    makeClip('c', {
      source: { in: inSeconds * SECOND, out: outSeconds * SECOND, stream: 'video', videoName: 'fox.mp4' },
    });

  describe('clipShownFrames', () => {
    it('is every frame the clip shows, on media at another rate than the sequence', () => {
      // 30 fps media in a 24 fps sequence: 1.02 s-3.02 s shows frames 30 (1.0-1.033 s) to 90 (3.0-3.033 s).
      expect(clipShownFrames(clip(1.02, 3.02), media)).toEqual({ endFrame: 90, startFrame: 30 });
      expect(clipShownFrames(clip(0, 3), media)).toEqual({ endFrame: 89, startFrame: 0 });
    });

    it('stops at the media’s last frame', () => {
      // 10 frames (0-0.333 s) under a clip whose out says 1 s.
      expect(clipShownFrames(clip(0, 1), { ...media, numFrames: 10 })).toEqual({ endFrame: 9, startFrame: 0 });
    });
  });

  it('keeps only the last frames the join blends and a margin of two, ending on the clip’s last shown frame', () => {
    // Wan and H3 blend 2: frames 87-90 of 30-90, and 86-89 of 0-89.
    expect(extendSource(clip(1.02, 3.02), media, 2)).toMatchObject({ endFrame: 90, startFrame: 87 });
    expect(extendSource(clip(0, 3), media, 2)).toMatchObject({ endFrame: 89, startFrame: 86 });
    // LTX-2 with 17 context frames: 19 frames, 71-89.
    expect(extendSource(clip(0, 3), media, 17)).toMatchObject({ endFrame: 89, startFrame: 71 });
  });

  it('reaches back before the clip for the frames the join blends, but no margin', () => {
    // 2.9-3 s shows 87-89; 17 frames back from 89 start at 73.
    expect(extendSource(clip(2.9, 3), media, 17)).toMatchObject({ endFrame: 89, startFrame: 73 });
  });

  it('is null, never reaching past the clip’s last shown frame, when the media has too few frames before it', () => {
    // One frame at the media's start, 17 needed.
    expect(extendSource(clip(0, 1 / 30), media, 17)).toBeNull();
    // Media of 10 frames: 17 cannot be found, 2 end on its last frame.
    const short = { ...media, numFrames: 10 };
    expect(extendSource(clip(0, 1), short, 17)).toBeNull();
    expect(extendSource(clip(0, 1), short, 2)).toMatchObject({ endFrame: 9, startFrame: 6 });
  });

  it('starts the take right after the clip’s last shown frame', () => {
    // Wan on 0-3 s at 30 fps: frames 86-89 joined, the take 3 frames in (0.1 s), 2 s of new frames (60) need 33 at 16
    // fps, resampled to 62.
    const tail = extendSource(clip(0, 3), media, 2)!;
    expect(extendRun(WAN, gridOf(16, 5, 4, 81), tail, 17, 2 * SECOND, FPS_30)).toEqual({
      in: 0.1 * SECOND,
      numFrames: 33,
    });
  });
});

describe('soundtrackValues', () => {
  it('conditions on the frames the clip shows in the video role, leaving out the panel’s own media', () => {
    const model = {
      base: 'ltx-2',
      format: 'checkpoint',
      key: 'ltx2',
      name: 'LTX-2',
      type: 'main',
      variant: 'ltx2_dev',
    };
    const panel = { ...createDefaultVideoWidgetValues([model as never]), model: model as never };
    const clip = makeClip('c', {
      source: { in: SECOND, out: 3 * SECOND, stream: 'video', videoName: 'fox.mp4' },
    });
    const values = soundtrackValues(
      { ...panel, firstFrameImage: { height: 1, image_name: 'a.png', width: 1 }, positivePrompt: 'rain' },
      clip,
      { durationSeconds: 10, fps: 30, height: 720, name: 'fox.mp4', width: 1280 }
    );

    expect(values.conditioningClip).toMatchObject({
      clip: { video_name: 'fox.mp4' },
      role: 'video',
      trim: { endFrame: 89, startFrame: 30 },
    });
    expect(values).toMatchObject({ firstFrameImage: null, positivePrompt: 'rain', references: [], sourceVideo: null });
    expect(resolveVideoMode(values)).toBe('video-to-audio');
    // A whole 5.042 s clip at 24 fps: 121 frames by the gallery's count, the trim ends on the last.
    const whole = soundtrackValues(
      panel,
      makeClip('w', { source: { in: 0, out: 5.042 * SECOND, stream: 'video', videoName: 'fox.mp4' } }),
      { durationSeconds: 5.042, fps: 24, height: 720, name: 'fox.mp4', width: 1280 }
    );
    expect(whole.conditioningClip).toMatchObject({ clip: { numFrames: 121 }, trim: { endFrame: 120, startFrame: 0 } });
  });
});
