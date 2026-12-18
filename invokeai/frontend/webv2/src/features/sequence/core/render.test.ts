import { describe, expect, it } from 'vitest';

import { buildRenderGraph, renderSummary } from './render';
import { FORMAT_24, FRAME_24, makeClip, makeDocument, makeRegion, SECOND } from './sequence.testing';

const doc = makeDocument({
  clips: [makeClip('c1'), makeClip('c2', { start: 2 * SECOND, trackId: 'v2' }), makeClip('s1', { start: 0 }, 'audio')],
  format: { ...FORMAT_24, height: 718, width: 1278 },
  regions: [makeRegion('r1', { start: 4 * SECOND })],
  tracks: [
    { id: 'v1', kind: 'video', locked: false, name: 'V1', off: false, solo: false },
    { id: 'v2', kind: 'video', locked: false, name: 'V2', off: true, solo: false },
    { id: 'a1', kind: 'audio', locked: false, name: 'A1', off: true, solo: false },
  ],
});

describe('renderSummary', () => {
  it('measures the whole sequence to its last clip, regions past it left out, and names what it leaves out', () => {
    expect(renderSummary(doc, null, 'high_quality')).toEqual({
      blocker: null,
      durationTicks: 4 * SECOND,
      fps: { den: 1, num: 24 },
      height: 718,
      hiddenTracks: ['V2'],
      mutedTracks: ['A1'],
      range: null,
      gapRegions: 0,
      unsoloedTracks: [],
      width: 1278,
    });
  });

  it('cuts in/out at the last clip, and refuses one that starts past it', () => {
    expect(renderSummary(doc, { end: 6 * SECOND, start: 3 * SECOND }, 'preview')).toMatchObject({
      blocker: null,
      durationTicks: SECOND,
      range: { end: 4 * SECOND, start: 3 * SECOND },
    });
    expect(renderSummary(doc, { end: 6 * SECOND, start: 4 * SECOND }, 'preview')?.blocker).toBe('emptyRange');
  });

  it('names the audio tracks a solo leaves out, a soloed but muted one among the muted', () => {
    const solo = makeDocument({
      clips: [
        makeClip('s1', {}, 'audio'),
        makeClip('s2', { trackId: 'a2' }, 'audio'),
        makeClip('s3', { trackId: 'a3' }, 'audio'),
      ],
      format: FORMAT_24,
      tracks: [
        { id: 'a1', kind: 'audio', locked: false, name: 'A1', off: false, solo: true },
        { id: 'a2', kind: 'audio', locked: false, name: 'A2', off: false, solo: false },
        { id: 'a3', kind: 'audio', locked: false, name: 'A3', off: true, solo: true },
      ],
    });
    expect(renderSummary(solo, null, 'preview')).toMatchObject({ mutedTracks: ['A3'], unsoloedTracks: ['A2'] });
  });

  it('refuses more clips or a longer render than the backend takes', () => {
    const clips = Array.from({ length: 501 }, (_, index) =>
      makeClip(`c${index}`, {
        source: { in: 0, out: FRAME_24, stream: 'video', videoName: 'c.mp4' },
        start: index * FRAME_24,
      })
    );
    expect(renderSummary(makeDocument({ clips, format: FORMAT_24 }), null, 'preview')?.blocker).toBe('tooManyClips');
    expect(
      renderSummary(makeDocument({ clips: clips.slice(0, 500), format: FORMAT_24 }), null, 'preview')?.blocker
    ).toBe(null);
    const long = (seconds: number) =>
      makeDocument({
        clips: [makeClip('c', { source: { in: 0, out: seconds * SECOND, stream: 'video', videoName: 'c.mp4' } })],
        format: FORMAT_24,
      });
    expect(renderSummary(long(4 * 3600), null, 'preview')?.blocker).toBe(null);
    expect(renderSummary(long(4 * 3600 + 1), null, 'preview')?.blocker).toBe('tooLong');
  });

  it('halves a preview to even sizes and warns only about the range', () => {
    expect(renderSummary(doc, { end: 2 * SECOND, start: SECOND }, 'preview')).toMatchObject({
      durationTicks: SECOND,
      height: 358,
      hiddenTracks: [],
      mutedTracks: ['A1'],
      gapRegions: 0,
      width: 638,
    });
    expect(renderSummary(doc, { end: 5 * SECOND, start: 3 * SECOND }, 'preview')?.gapRegions).toBe(0);
  });

  it('renders accepted segments like clips: a gap only without one, and the end follows them', () => {
    // The clips end at 4 s; a 2 s region at 3 s runs past them.
    const region = makeRegion('r1', { start: 3 * SECOND });
    const take = { id: 'take', queueItemId: 'q', seed: 1, videoName: 'take.mp4' };
    const offered = { ...region, segments: region.segments.map((s) => ({ ...s, candidates: [take] })) };
    const accepted = { ...offered, segments: offered.segments.map((s) => ({ ...s, acceptedCandidateId: 'take' })) };

    expect(renderSummary({ ...doc, regions: [offered] }, null, 'preview')).toMatchObject({ gapRegions: 1 });
    expect(renderSummary({ ...doc, regions: [accepted] }, null, 'preview')).toMatchObject({
      durationTicks: 5 * SECOND,
      gapRegions: 0,
    });
    // A video shorter than its segment ends the render where its picture does, floored to whole frames.
    expect(
      renderSummary({ ...doc, regions: [accepted] }, null, 'preview', { 'take.mp4': 1.5 * SECOND + 100 })?.durationTicks
    ).toBe(4.5 * SECOND);
  });

  it('refuses more rendered video clips playing at once than the backend takes', () => {
    // n clips on their own video tracks, all from 0; a hidden track and clips that only touch do not stack.
    const stack = (count: number, hidden = false) =>
      makeDocument({
        // `after` listed first: it starts as the stack ends, which must not count as both at once.
        clips: [
          makeClip('after', { start: 2 * SECOND, trackId: 'v0' }),
          ...Array.from({ length: count }, (_, index) => makeClip(`c${index}`, { trackId: `v${index}` })),
        ],
        format: FORMAT_24,
        tracks: Array.from({ length: count }, (_, index) => ({
          id: `v${index}`,
          kind: 'video' as const,
          locked: false,
          name: `V${index}`,
          off: hidden && index === 0,
          solo: false,
        })),
      });
    expect(renderSummary(stack(24), null, 'preview')?.blocker).toBe(null);
    expect(renderSummary(stack(25), null, 'preview')?.blocker).toBe('tooManyStacked');
    expect(renderSummary(stack(25, true), null, 'preview')?.blocker).toBe(null);
    // A range past the stack renders only `after`.
    expect(renderSummary(stack(25), { end: 4 * SECOND, start: 2 * SECOND }, 'preview')?.blocker).toBe(null);
  });
});

describe('buildRenderGraph', () => {
  it('sends the document as it is now, with the range, mode and board', () => {
    const graph = buildRenderGraph(doc, { end: 2 * SECOND, start: SECOND }, 'preview', 'board-1');
    const node = graph.nodes.sequence_render!;

    expect(node).toMatchObject({
      board: { board_id: 'board-1' },
      mode: 'preview',
      range_end: 1_440_000,
      range_start: 720_000,
      type: 'sequence_render',
    });
    expect(JSON.parse(node.sequence as string)).toEqual(doc);
    expect(graph.edges).toEqual([]);
  });

  it('renders the whole sequence to Uncategorized without a range or board', () => {
    const node = buildRenderGraph(doc, null, 'high_quality', null).nodes.sequence_render!;

    expect(node).toMatchObject({ range_end: null, range_start: null });
    expect(node).not.toHaveProperty('board');
  });
});
