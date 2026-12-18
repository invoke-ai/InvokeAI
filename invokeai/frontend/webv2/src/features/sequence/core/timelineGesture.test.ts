import { describe, expect, it } from 'vitest';

import type { SequenceDocument } from './document';

import { FORMAT_24, FRAME_24, makeClip, makeDocument, makeRegion, SECOND } from './sequence.testing';
import { gesturePreview, moveSpanEdge, spanBetween, spanItem, trimRange } from './timelineGesture';

const view = (document: SequenceDocument, overrides = {}) => ({
  document,
  linkedSelection: true,
  mediaTicks: {},
  playhead: 0,
  pps: 40,
  snap: false,
  ...overrides,
});

/** Picture at 2-4 s showing source 1-3 s; its sound starts a second earlier, at 1 s, from source 0. */
const offsetPair = makeDocument({
  clips: [
    makeClip('v', {
      linkId: 'L',
      source: { in: SECOND, out: 3 * SECOND, stream: 'video', videoName: 'v.mp4' },
      start: 2 * SECOND,
    }),
    makeClip(
      'a',
      { linkId: 'L', source: { in: 0, out: 3 * SECOND, stream: 'audio', videoName: 'v.mp4' }, start: SECOND },
      'audio'
    ),
  ],
  format: FORMAT_24,
});

describe('trimRange', () => {
  it('stops a picture’s edge a frame short of the far edge of a sound inside it, and not the sound’s', () => {
    // Sound 0.25 s-1.75 s under a 0-2 s picture.
    const doc = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L' }),
        makeClip(
          'a',
          { linkId: 'L', source: { in: 0, out: 1.5 * SECOND, stream: 'audio', videoName: 'a.mp4' }, start: SECOND / 4 },
          'audio'
        ),
      ],
      format: FORMAT_24,
    });
    const [picture, sound] = doc.clips;
    expect(trimRange(doc, picture!, 'out', {}).min).toBe(SECOND / 4 + FRAME_24 - 2 * SECOND);
    expect(trimRange(doc, picture!, 'in', {}).max).toBe(1.75 * SECOND - FRAME_24);
    // Trimming the sound is limited by the sound alone.
    expect(trimRange(doc, sound!, 'out', {}).min).toBe(FRAME_24 - 1.5 * SECOND);
  });

  it('stops an in-edge at the first source frame of either linked clip lined up there', () => {
    // The sound starts where the picture does, from half a second into its source.
    const aligned = makeDocument({
      clips: [
        makeClip('v', {
          linkId: 'L',
          source: { in: SECOND, out: 3 * SECOND, stream: 'video', videoName: 'v.mp4' },
          start: 2 * SECOND,
        }),
        makeClip(
          'a',
          {
            linkId: 'L',
            source: { in: SECOND / 2, out: 2.5 * SECOND, stream: 'audio', videoName: 'v.mp4' },
            start: 2 * SECOND,
          },
          'audio'
        ),
      ],
      format: FORMAT_24,
    });
    expect(trimRange(aligned, aligned.clips[0]!, 'in', {}).min).toBe(-SECOND / 2);
    // An L-cut's sound starts earlier, so it stays put and only the picture's own source limits the trim.
    expect(trimRange(offsetPair, offsetPair.clips[0]!, 'in', {}).min).toBe(-SECOND);
  });

  it('stops an in-edge at timeline 0 and at the clip before it', () => {
    const late = makeDocument({
      clips: [
        makeClip('v', {
          source: { in: 5 * SECOND, out: 6 * SECOND, stream: 'video', videoName: 'v.mp4' },
          start: 2 * SECOND,
        }),
      ],
      format: FORMAT_24,
    });
    expect(trimRange(late, late.clips[0]!, 'in', {}).min).toBe(-2 * SECOND);

    const behind = {
      ...late,
      clips: [
        ...late.clips,
        makeClip('w', { start: 0, source: { in: 0, out: SECOND, stream: 'video', videoName: 'w.mp4' } }),
      ],
    };
    expect(trimRange(behind, behind.clips[0]!, 'in', {}).min).toBe(-SECOND);
  });

  it('keeps one frame and stops an out-edge at the end of known media', () => {
    const range = trimRange(offsetPair, offsetPair.clips[0]!, 'out', { 'v.mp4': 4 * SECOND });
    expect(range).toEqual({ max: SECOND, min: FRAME_24 - 2 * SECOND });
  });
});

describe('gesturePreview', () => {
  it('moves no linked clip before timeline 0', () => {
    const preview = gesturePreview(view(offsetPair), { clipId: 'v', edge: 'move' }, -400, null);
    expect(preview).toMatchObject({ delta: -SECOND, trackId: 'v1' });
  });

  it('snaps an edge within 8 px of a target and not beyond', () => {
    const doc = makeDocument({ clips: [makeClip('v')], format: FORMAT_24 });
    const state = view(doc, { playhead: 3 * SECOND, snap: true });
    // The clip ends at 2 s, 40 px short of the playhead at 3 s.
    expect(gesturePreview(state, { clipId: 'v', edge: 'move' }, 32, null)!.delta).toBe(SECOND);
    expect(gesturePreview(state, { clipId: 'v', edge: 'move' }, 31, null)!.delta).toBe((31 / 40) * SECOND);
  });

  it('keeps the dragged clip on its track unless a lane of its kind is under the pointer', () => {
    expect(gesturePreview(view(offsetPair), { clipId: 'v', edge: 'move' }, 40, 'v2')!.trackId).toBe('v2');
    expect(gesturePreview(view(offsetPair), { clipId: 'v', edge: 'in' }, 40, 'v2')!.trackId).toBe('v1');
  });
});

describe('range spans', () => {
  const doc = makeDocument({ clips: [makeClip('v', { start: SECOND })], format: FORMAT_24 });
  const clip = spanItem(doc, 'v')!;

  it('snap a drag either way to frames inside the clip, at least a frame long', () => {
    expect(spanBetween(doc, clip, 2.5 * SECOND + 100, 1.5 * SECOND - 100)).toEqual({
      itemId: 'v',
      end: 2.5 * SECOND,
      start: 1.5 * SECOND,
    });
    expect(spanBetween(doc, clip, 0, 9 * SECOND)).toEqual({ itemId: 'v', end: 3 * SECOND, start: SECOND });
    expect(spanBetween(doc, clip, 2 * SECOND, 2 * SECOND)).toEqual({
      itemId: 'v',
      end: 2 * SECOND + FRAME_24,
      start: 2 * SECOND,
    });
  });

  it('lie over a region as over a clip', () => {
    const withRegion = { ...doc, regions: [makeRegion('r', { start: 4 * SECOND })] };
    expect(spanBetween(withRegion, spanItem(withRegion, 'r')!, 0, 5 * SECOND)).toEqual({
      end: 5 * SECOND,
      itemId: 'r',
      start: 4 * SECOND,
    });
  });

  it('move one edge, never past the other or out of the clip', () => {
    const span = { itemId: 'v', end: 2.5 * SECOND, start: 1.5 * SECOND };
    expect(moveSpanEdge(doc, span, 'end', 9 * SECOND)).toEqual({ ...span, end: 3 * SECOND });
    expect(moveSpanEdge(doc, span, 'start', 9 * SECOND)).toEqual({ ...span, start: 2.5 * SECOND - FRAME_24 });
    expect(moveSpanEdge(doc, span, 'start', 0)).toEqual({ ...span, start: SECOND });
  });
});
