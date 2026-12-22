import { describe, expect, it } from 'vitest';

import type { Clip, Region, SequenceDocument } from './document';
import type { EditResult } from './edits';

import { addSegmentCandidates } from './document';
import {
  acceptCandidate,
  addGeneratedTransition,
  addInvokeRegion,
  addRegion,
  addTransition,
  convertRegionToClips,
  createFreeRegion,
  detachRegion,
  discardCandidates,
  extendClip,
  fitRegion,
  moveClip,
  generateTransition,
  moveRegion,
  REGION_NOT_ACCEPTED,
  regenerateSpan,
  regenerateSpanProblem,
  removeClip,
  removeKeyframe,
  removeRegion,
  resizeRegion,
  setKeyframe,
  setRegionEdge,
  setRegionHideName,
  setRegionPrompt,
  setTransitionType,
  spanOnClips,
  TAKE_SOUND_BLOCKED,
  TAKE_TOO_SHORT,
  TRANSITION_APART,
  trimClip,
  unlinkKeyframe,
  updateTrack,
} from './edits';
import { sequenceEnd } from './render';
import { FORMAT_24, FRAME_24, makeClip, makeDocument, makeKeyframe, makeRegion, SECOND } from './sequence.testing';

const expectDocument = (result: EditResult): SequenceDocument => {
  if (!result.ok) {
    throw new Error(JSON.stringify(result.error));
  }
  return result.document;
};

const regionOf = (doc: SequenceDocument): Region => doc.regions[0]!;

const MEDIA = { fps: 24, height: 720, width: 1280 };

const take = (id: string) => ({ id, queueItemId: 'q', seed: 1, videoName: `${id}.mp4` });

/** A 2 s region at 1 s on V1 whose one segment holds takes t1 and t2. */
const offered = () => {
  const region = makeRegion('r', { start: SECOND });
  return makeDocument({
    format: FORMAT_24,
    regions: [{ ...region, segments: [{ ...region.segments[0]!, candidates: [take('t1'), take('t2')] }] }],
  });
};

describe('region edits', () => {
  it('creates a free region with one segment, taking the format from the model when it is first', () => {
    const doc = expectDocument(
      addRegion(makeDocument(), createFreeRegion('v1', 0, 5 * SECOND), {
        fps: 16,
        height: 480,
        width: 832,
      })
    );

    expect(doc.format).toMatchObject({ fps: { den: 1, num: 16 }, height: 480, width: 832 });
    expect(regionOf(doc)).toMatchObject({ duration: 5 * SECOND, kind: 'free', prompt: '', start: 0 });
    expect(regionOf(doc).segments).toHaveLength(1);
  });

  it('puts a keyframe at the start or end, replacing the one there, and removes it', () => {
    const doc = makeDocument({ format: FORMAT_24, regions: [makeRegion('r')] });
    const first = expectDocument(setKeyframe(doc, 'r', 'start', { imageName: 'a.png' }));
    const both = expectDocument(setKeyframe(first, 'r', 'end', { imageName: 'b.png' }));
    const replaced = expectDocument(setKeyframe(both, 'r', 'start', { imageName: 'c.png' }));

    expect(regionOf(both).keyframes.map((keyframe) => [keyframe.at, keyframe.image.imageName])).toEqual([
      [0, 'a.png'],
      [2 * SECOND, 'b.png'],
    ]);
    expect(regionOf(replaced).keyframes.map((keyframe) => keyframe.image.imageName)).toEqual(['c.png', 'b.png']);
    expect(regionOf(replaced).segments).toHaveLength(1);

    const removed = expectDocument(removeKeyframe(replaced, 'r', regionOf(replaced).keyframes[0]!.id));
    expect(regionOf(removed).keyframes.map((keyframe) => keyframe.image.imageName)).toEqual(['b.png']);
  });

  it('hides and shows the title, even on a locked track', () => {
    const doc = makeDocument({ format: FORMAT_24, regions: [makeRegion('r')] });
    const locked = expectDocument(updateTrack(doc, 'v1', { locked: true }));
    const hidden = expectDocument(setRegionHideName(locked, 'r', true));

    expect(regionOf(hidden).hideName).toBe(true);
    expect(regionOf(expectDocument(setRegionHideName(hidden, 'r', false)))).not.toHaveProperty('hideName');
  });

  it('sets the prompt, moves, resizes keeping an end keyframe at the end, and refuses a locked track', () => {
    const doc = makeDocument({
      format: FORMAT_24,
      regions: [makeRegion('r', { keyframes: [makeKeyframe('k0', 0), makeKeyframe('k1', 2 * SECOND)] })],
    });
    const prompted = expectDocument(setRegionPrompt(doc, 'r', 'a fox runs'));
    const moved = expectDocument(moveRegion(prompted, 'r', 3 * SECOND));
    const resized = expectDocument(resizeRegion(moved, 'r', 4 * SECOND));

    expect(regionOf(resized)).toMatchObject({ duration: 4 * SECOND, prompt: 'a fox runs', start: 3 * SECOND });
    expect(regionOf(resized).keyframes.map((keyframe) => keyframe.at)).toEqual([0, 4 * SECOND]);
    expect(moveRegion(expectDocument(updateTrack(doc, 'v1', { locked: true })), 'r', SECOND)).toMatchObject({
      error: { code: 'locked', trackId: 'v1' },
    });
  });

  it('refuses a move onto a clip', () => {
    const doc = makeDocument({
      clips: [makeClip('c', { start: 3 * SECOND })],
      format: FORMAT_24,
      regions: [makeRegion('r')],
    });
    expect(moveRegion(doc, 'r', 2 * SECOND)).toMatchObject({ error: { code: 'invalid' } });
  });

  it('fits a region to the model, keeping its keyframes at its ends', () => {
    const doc = makeDocument({
      format: FORMAT_24,
      regions: [
        makeRegion('r', { duration: 10 * SECOND, keyframes: [makeKeyframe('k0', 0), makeKeyframe('k1', 10 * SECOND)] }),
      ],
    });
    // 81 frames at 16 fps is 5.0625 s: 121 whole frames at 24 fps.
    const fitted = expectDocument(fitRegion(doc, 'r', { fps: 16, maxFrames: 81, snap: (frames) => frames }));

    expect(regionOf(fitted).duration).toBe(121 * 30_000);
    expect(regionOf(fitted).keyframes.map((keyframe) => keyframe.at)).toEqual([0, 121 * 30_000]);
  });

  it('accepts a take with its sound on a free audio track, replacing the sound of the take accepted before', () => {
    const doc = { ...offered(), clips: [makeClip('busy', { start: 0 }, 'audio')] };
    const first = expectDocument(acceptCandidate(doc, 'r', 'r-seg0', 't1', 3 * SECOND));
    const sound = first.clips.find((clip) => clip.source.videoName === 't1.mp4')!;

    expect(regionOf(first).segments[0]!.acceptedCandidateId).toBe('t1');
    // A1 holds a clip at 0-2 s, so the 2 s sound at 1 s goes on a new audio track; cut to the segment.
    expect(sound).toMatchObject({ linkId: null, source: { in: 0, out: 2 * SECOND, stream: 'audio' }, start: SECOND });
    expect(first.tracks.map((track) => track.name)).toEqual(['V1', 'A1', 'A2']);

    const second = expectDocument(acceptCandidate(first, 'r', 'r-seg0', 't2', null));
    expect(regionOf(second).segments[0]!.acceptedCandidateId).toBe('t2');
    expect(second.clips.map((clip) => clip.source.videoName)).toEqual(['busy.mp4']);
  });

  it('discards takes; discarding the accepted one un-accepts it and removes its sound', () => {
    const accepted = expectDocument(acceptCandidate(offered(), 'r', 'r-seg0', 't1', 2 * SECOND));
    const other = expectDocument(discardCandidates(accepted, 'r', 'r-seg0', ['t2']));
    const all = expectDocument(discardCandidates(accepted, 'r', 'r-seg0', ['t1', 't2']));

    expect(regionOf(other).segments[0]).toMatchObject({ acceptedCandidateId: 't1', candidates: [take('t1')] });
    expect(other.clips).toHaveLength(1);
    expect(regionOf(all).segments[0]).toMatchObject({ acceptedCandidateId: null, candidates: [] });
    expect(all.clips).toEqual([]);
  });

  it('removes a region, resetting the format once the sequence is empty', () => {
    const removed = expectDocument(removeRegion(offered(), 'r'));
    expect(removed).toMatchObject({ format: null, regions: [] });
  });
});

describe('regenerateSpan', () => {
  const FRAME = SECOND / 24;
  /** A 4 s video with its linked sound, both from 0 s on V1 and A1, fading in and out over half a second. */
  const linked = () =>
    makeDocument({
      clips: [
        makeClip('v', {
          fadeIn: SECOND / 2,
          fadeOut: SECOND / 2,
          linkId: 'l',
          source: { in: 0, out: 4 * SECOND, stream: 'video', videoName: 'v.mp4' },
        }),
        makeClip(
          'a',
          { linkId: 'l', source: { in: 0, out: 4 * SECOND, stream: 'audio', videoName: 'v.mp4' } },
          'audio'
        ),
      ],
      format: FORMAT_24,
    });

  it('cuts the picture out, keeps the sound whole and fills the gap with a region between the frames around it', () => {
    const before = linked();
    const doc = expectDocument(
      regenerateSpan(before, 'v', SECOND, 2 * SECOND, { after: 'after.png', before: 'before.png' })
    );
    const [left, right] = doc.clips.filter((clip) => clip.source.stream === 'video');

    // The sound plays on unchanged; unlinked, so neither picture piece takes it along.
    expect(doc.clips.find((clip) => clip.id === 'a')).toEqual({ ...before.clips[1], linkId: null });
    expect(left).toMatchObject({ fadeIn: SECOND / 2, id: 'v', linkId: null, source: { in: 0, out: SECOND }, start: 0 });
    expect(left!.fadeOut).toBeUndefined();
    expect(right).toMatchObject({
      fadeOut: SECOND / 2,
      linkId: null,
      source: { in: 2 * SECOND, out: 4 * SECOND },
      start: 2 * SECOND,
    });
    expect(regionOf(doc)).toMatchObject({
      duration: SECOND,
      keepsSound: true,
      keyframes: [
        { at: 0, image: { imageName: 'before.png' }, link: { clipId: 'v', edge: 'last', sourceAt: SECOND } },
        {
          at: SECOND,
          image: { imageName: 'after.png' },
          link: { clipId: right!.id, edge: 'first', sourceAt: 2 * SECOND },
        },
      ],
      start: SECOND,
      trackId: 'v1',
    });
    expect(regionOf(doc).segments).toHaveLength(1);
  });

  it('hands what follows the clip to its right piece', () => {
    const doc = linked();
    const next = makeClip('n', { start: 4 * SECOND });
    const withNext = {
      ...doc,
      clips: [...doc.clips, next],
      transitions: [{ duration: 0, fromClipId: 'v', id: 'cut', regionId: null, toClipId: 'n', type: 'cut' as const }],
    };
    const cut = expectDocument(regenerateSpan(withNext, 'v', SECOND, 2 * SECOND, { after: 'b.png', before: 'a.png' }));
    const right = cut.clips.find((clip) => clip.source.in === 2 * SECOND)!;
    expect(cut.transitions[0]!.fromClipId).toBe(right.id);
  });

  it('refuses a span that reaches an edge of the clip or a locked track', () => {
    const images = { after: 'b.png', before: 'a.png' };
    expect(regenerateSpan(linked(), 'v', 0, SECOND, images).ok).toBe(false);
    expect(regenerateSpan(linked(), 'v', 3 * SECOND, 4 * SECOND, images).ok).toBe(false);
    expect(regenerateSpan(linked(), 'v', SECOND, 4 * SECOND - FRAME, images).ok).toBe(true);
    const locked = expectDocument(updateTrack(linked(), 'v1', { locked: true }));
    expect(regenerateSpan(locked, 'v', SECOND, 2 * SECOND, images)).toMatchObject({ error: { code: 'locked' } });
  });

  it('accepts a take in the cut without adding its sound', () => {
    const cut = expectDocument(regenerateSpan(linked(), 'v', SECOND, 2 * SECOND, { after: 'b.png', before: 'a.png' }));
    const region = regionOf(cut);
    const offeredCut = {
      ...cut,
      regions: [{ ...region, segments: [{ ...region.segments[0]!, candidates: [take('t1')] }] }],
    };
    const accepted = expectDocument(acceptCandidate(offeredCut, region.id, region.segments[0]!.id, 't1', SECOND));
    expect(regionOf(accepted).segments[0]!.acceptedCandidateId).toBe('t1');
    expect(accepted.clips).toEqual(cut.clips);
  });
});

describe('setRegionEdge', () => {
  /** Clips at 0-1 s and 5-6 s on V1 around a 2 s region from 2 s keyed at both ends. */
  const between = () =>
    makeDocument({
      clips: [
        makeClip('l', { source: { in: 0, out: SECOND, stream: 'video', videoName: 'l.mp4' } }),
        makeClip('r', { start: 5 * SECOND, source: { in: 0, out: SECOND, stream: 'video', videoName: 'r.mp4' } }),
      ],
      format: FORMAT_24,
      regions: [
        makeRegion('g', {
          duration: 2 * SECOND,
          keyframes: [makeKeyframe('k0', 0), makeKeyframe('k1', 2 * SECOND)],
          start: 2 * SECOND,
        }),
      ],
    });

  it('moves the start edge only, keeping keyframes at both ends', () => {
    const doc = expectDocument(setRegionEdge(between(), 'g', 'start', 1.5 * SECOND));
    expect(regionOf(doc)).toMatchObject({ duration: 2.5 * SECOND, start: 1.5 * SECOND });
    expect(regionOf(doc).keyframes.map((keyframe) => keyframe.at)).toEqual([0, 2.5 * SECOND]);
  });

  it('stops each edge at its neighbour and a frame short of the other edge', () => {
    expect(regionOf(expectDocument(setRegionEdge(between(), 'g', 'start', 0)))).toMatchObject({ start: SECOND });
    expect(regionOf(expectDocument(setRegionEdge(between(), 'g', 'end', 9 * SECOND)))).toMatchObject({
      duration: 3 * SECOND,
    });
    expect(regionOf(expectDocument(setRegionEdge(between(), 'g', 'end', 0)))).toMatchObject({ duration: SECOND / 24 });
  });

  it('is refused on a locked track', () => {
    const locked = expectDocument(updateTrack(between(), 'v1', { locked: true }));
    expect(setRegionEdge(locked, 'g', 'end', 3 * SECOND)).toMatchObject({ error: { code: 'locked' } });
  });
});

describe('regenerateSpan around transitions and later edits', () => {
  const FRAME = SECOND / 24;
  const images = { after: 'b.png', before: 'a.png' };
  const video = (id: string, start: number, length: number, linkId: string) =>
    makeClip(id, { linkId, source: { in: 0, out: length, stream: 'video', videoName: `${id}.mp4` }, start });
  const sound = (id: string, start: number, length: number, linkId: string) =>
    makeClip(id, { linkId, source: { in: 0, out: length, stream: 'audio', videoName: `${id}.mp4` }, start }, 'audio');
  /** A (0-2 s) dissolves into B (1.5-3.5 s) over half a second; each has its linked sound on A1. */
  const dissolving = () =>
    makeDocument({
      clips: [
        video('A', 0, 2 * SECOND, 'la'),
        sound('aA', 0, 2 * SECOND, 'la'),
        video('B', 1.5 * SECOND, 2 * SECOND, 'lb'),
        sound('aB', 1.5 * SECOND, 2 * SECOND, 'lb'),
      ],
      format: FORMAT_24,
      transitions: [
        { duration: SECOND / 2, fromClipId: 'A', id: 't', regionId: null, toClipId: 'B', type: 'dissolve' },
      ],
    });

  it('works before a dissolve, leaving both sounds as they were', () => {
    const before = dissolving();
    const doc = expectDocument(regenerateSpan(before, 'A', 12 * FRAME, 24 * FRAME, images));
    const sounds = (d: SequenceDocument) =>
      d.clips.filter((clip) => clip.source.stream === 'audio').map(({ linkId: _link, ...clip }) => clip);
    expect(sounds(doc)).toEqual(sounds(before));
  });

  it('leaves the sound alone when the piece before the cut is trimmed or deleted', () => {
    const doc = expectDocument(
      regenerateSpan(
        makeDocument({ clips: [video('v', 0, 4 * SECOND, 'l'), sound('a', 0, 4 * SECOND, 'l')], format: FORMAT_24 }),
        'v',
        SECOND,
        2 * SECOND,
        images
      )
    );
    const audio = doc.clips.find((clip) => clip.id === 'a')!;
    const { linkId: _link, ...kept } = audio;
    expect(expectDocument(trimClip(doc, 'v', 'in', 0.5 * SECOND)).clips.find((clip) => clip.id === 'a')).toMatchObject(
      kept
    );
    expect(expectDocument(removeClip(doc, 'v')).clips.find((clip) => clip.id === 'a')).toMatchObject(kept);
  });

  it('names why a span cannot be cut: inside a dissolve, or a clip blending at both ends', () => {
    expect(regenerateSpanProblem(dissolving(), 'A', SECOND, 40 * FRAME)).toBe('transition');
    const both = {
      ...dissolving(),
      clips: [...dissolving().clips, video('C', 3 * SECOND, 2 * SECOND, 'lc')],
      transitions: [
        ...dissolving().transitions,
        { duration: SECOND / 2, fromClipId: 'B', id: 't2', regionId: null, toClipId: 'C', type: 'dissolve' as const },
      ],
    };
    expect(regenerateSpanProblem(both, 'B', 54 * FRAME, 66 * FRAME)).toBe('bothEnds');
    expect(regenerateSpanProblem(dissolving(), 'A', 0, SECOND)).toBe('edge');
    expect(regenerateSpanProblem(dissolving(), 'A', 12 * FRAME, 24 * FRAME)).toBeNull();
    const locked = expectDocument(updateTrack(dissolving(), 'v1', { locked: true }));
    expect(regenerateSpanProblem(locked, 'A', 12 * FRAME, 24 * FRAME)).toBe('locked');
  });
});

describe('a region carries its accepted sound', () => {
  /** A 2 s region at 1 s on V1 with take t1 accepted, its sound on A1 from 1 s. */
  const acceptedWithSound = () => {
    const region = makeRegion('r', { start: SECOND });
    const offered = makeDocument({
      format: FORMAT_24,
      regions: [{ ...region, segments: [{ ...region.segments[0]!, candidates: [take('t1'), take('t2')] }] }],
    });
    return expectDocument(acceptCandidate(offered, 'r', region.segments[0]!.id, 't1', 2 * SECOND));
  };
  const soundOf = (doc: SequenceDocument, name: string) => doc.clips.filter((clip) => clip.source.videoName === name);

  it('moves the sound with the region, and a later accept replaces it there', () => {
    const doc = acceptedWithSound();
    const moved = expectDocument(moveRegion(doc, 'r', 3 * SECOND));
    expect(soundOf(moved, 't1.mp4')).toEqual([expect.objectContaining({ start: 3 * SECOND })]);
    const segmentId = regionOf(moved).segments[0]!.id;
    const replaced = expectDocument(acceptCandidate(moved, 'r', segmentId, 't2', 2 * SECOND));
    expect(soundOf(replaced, 't1.mp4')).toEqual([]);
    expect(soundOf(replaced, 't2.mp4')).toEqual([expect.objectContaining({ start: 3 * SECOND })]);
  });

  it('follows a start edge moved from its field', () => {
    const moved = expectDocument(setRegionEdge(acceptedWithSound(), 'r', 'start', 0.5 * SECOND));
    expect(soundOf(moved, 't1.mp4')).toEqual([expect.objectContaining({ start: 0.5 * SECOND })]);
  });

  it('cannot move while its sound sits on a locked track', () => {
    const doc = acceptedWithSound();
    const trackId = soundOf(doc, 't1.mp4')[0]!.trackId;
    const locked = expectDocument(updateTrack(doc, trackId, { locked: true }));
    expect(moveRegion(locked, 'r', 3 * SECOND)).toMatchObject({ error: { code: 'locked', trackId } });
  });
});

describe('take sound and blend-side sound after later edits', () => {
  const video = (id: string, start: number, length: number, linkId: string) =>
    makeClip(id, { linkId, source: { in: 0, out: length, stream: 'video', videoName: `${id}.mp4` }, start });
  const sound = (id: string, start: number, length: number, linkId: string) =>
    makeClip(id, { linkId, source: { in: 0, out: length, stream: 'audio', videoName: `${id}.mp4` }, start }, 'audio');

  it('trims a blend-side piece at its cut without trimming the sound under the region', () => {
    const doc = makeDocument({
      clips: [
        video('A', 0, 2 * SECOND, 'la'),
        sound('aA', 0, 2 * SECOND, 'la'),
        video('B', 1.5 * SECOND, 3 * SECOND, 'lb'),
        sound('aB', 1.5 * SECOND, 3 * SECOND, 'lb'),
      ],
      format: FORMAT_24,
      transitions: [
        { duration: SECOND / 2, fromClipId: 'A', id: 't', regionId: null, toClipId: 'B', type: 'dissolve' },
      ],
    });
    const cut = expectDocument(regenerateSpan(doc, 'B', 3 * SECOND, 4 * SECOND, { after: 'b.png', before: 'a.png' }));
    // The piece before the cut is B itself, linked to aB across the dissolve.
    const trimmed = expectDocument(trimClip(cut, 'B', 'out', SECOND));
    expect(trimmed.clips.find((clip) => clip.id === 'aB')!.source).toEqual(
      cut.clips.find((clip) => clip.id === 'aB')!.source
    );
    expect(trimmed.clips.find((clip) => clip.id === 'B')!.source.out).toBe(SECOND);
  });

  /** A 2 s region at 1 s with take t1 accepted and its sound at 1 s; the user's own unlinked t1 sound sits at 6 s. */
  const withOwnCopy = () => {
    const region = makeRegion('r', { start: SECOND });
    const offered = makeDocument({
      format: FORMAT_24,
      regions: [{ ...region, segments: [{ ...region.segments[0]!, candidates: [take('t1'), take('t2')] }] }],
    });
    const accepted = expectDocument(acceptCandidate(offered, 'r', region.segments[0]!.id, 't1', 2 * SECOND));
    const own = {
      ...sound('own', 6 * SECOND, SECOND, 'x'),
      linkId: null,
      source: { in: 0, out: SECOND, stream: 'audio' as const, videoName: 't1.mp4' },
    };
    return { ...accepted, clips: [...accepted.clips, own] };
  };

  it('leaves the user’s own copy of a take’s sound alone', () => {
    const doc = withOwnCopy();
    const segmentId = regionOf(doc).segments[0]!.id;
    const own = (d: SequenceDocument) => d.clips.find((clip) => clip.id === 'own');
    expect(own(expectDocument(acceptCandidate(doc, 'r', segmentId, 't2', 2 * SECOND)))).toEqual(own(doc));
    expect(own(expectDocument(moveRegion(doc, 'r', 3 * SECOND)))).toEqual(own(doc));
  });

  it('says in words when the take’s sound would land on another clip', () => {
    const doc = withOwnCopy();
    const trackId = doc.clips.find((clip) => clip.id === 'own')!.trackId;
    const result = moveRegion(doc, 'r', 5.5 * SECOND);
    expect(result).toMatchObject({ error: { code: 'invalid' } });
    expect(!result.ok && result.error.code === 'invalid' && result.error.issues[0]).toBe(
      `${TAKE_SOUND_BLOCKED}: ${trackId}`
    );
  });

  it('shortens the take’s sound with its region, and never lengthens it', () => {
    const doc = withOwnCopy();
    const length = (d: SequenceDocument) => {
      const clip = d.clips.find((candidate) => candidate.source.videoName === 't1.mp4' && candidate.start === SECOND)!;
      return clip.source.out - clip.source.in;
    };
    const shorter = expectDocument(resizeRegion(doc, 'r', SECOND));
    expect(length(shorter)).toBe(SECOND);
    expect(length(expectDocument(resizeRegion(shorter, 'r', 3 * SECOND)))).toBe(SECOND);
  });

  it('refuses a region end past the longest render', () => {
    const doc = makeDocument({ format: FORMAT_24, regions: [makeRegion('r')] });
    expect(setRegionEdge(doc, 'r', 'end', 5 * 3600 * SECOND)).toMatchObject({ error: { code: 'invalid' } });
    expect(setRegionEdge(doc, 'r', 'end', 3 * SECOND).ok).toBe(true);
  });
});

describe('convertRegionToClips', () => {
  /** A 4 s region at 1 s keyed at 0, 2 s and 4 s: two parts, t1 accepted with its sound, t3 accepted without. */
  const twoParts = () => {
    const keyed = makeRegion('r', {
      duration: 4 * SECOND,
      keyframes: [makeKeyframe('k0', 0), makeKeyframe('k1', 2 * SECOND), makeKeyframe('k2', 4 * SECOND)],
      start: SECOND,
    });
    const [first, second] = keyed.segments;
    const offered = makeDocument({
      format: FORMAT_24,
      regions: [
        {
          ...keyed,
          segments: [
            { ...first!, candidates: [take('t1'), take('t2')] },
            { ...second!, candidates: [take('t3')] },
          ],
        },
      ],
    });
    const one = expectDocument(acceptCandidate(offered, 'r', first!.id, 't1', 2 * SECOND));
    return expectDocument(acceptCandidate(one, 'r', second!.id, 't3', null));
  };
  const pictures = (doc: SequenceDocument) => doc.clips.filter((clip) => clip.source.stream === 'video');

  it('makes each accepted part a clip where it played, linked to its take’s sound, and drops the region', () => {
    const doc = twoParts();
    // t3 runs 1.5 s and a bit: its clip plays the whole frames it has, as the region did.
    const converted = expectDocument(convertRegionToClips(doc, 'r', { 't1.mp4': 2 * SECOND, 't3.mp4': 1.51 * SECOND }));

    expect(converted.regions).toEqual([]);
    expect(pictures(converted)).toEqual([
      expect.objectContaining({ source: { in: 0, out: 2 * SECOND, stream: 'video', videoName: 't1.mp4' } }),
      expect.objectContaining({ source: { in: 0, out: 36 * FRAME_24, stream: 'video', videoName: 't3.mp4' } }),
    ]);
    expect(pictures(converted).map((clip) => [clip.start, clip.trackId])).toEqual([
      [SECOND, 'v1'],
      [3 * SECOND, 'v1'],
    ]);
    const t1Sound = converted.clips.find((clip) => clip.source.stream === 'audio')!;
    expect(t1Sound).toMatchObject({ source: { videoName: 't1.mp4' }, start: SECOND });
    expect(t1Sound.linkId).not.toBeNull();
    expect(pictures(converted)[0]!.linkId).toBe(t1Sound.linkId);
    expect(pictures(converted)[1]!.linkId).toBeNull();
  });

  it('drops a transition made for the region, and leaves others as they were', () => {
    const doc = twoParts();
    const a = makeClip('A', { start: 6 * SECOND });
    const b = makeClip('B', { start: 8 * SECOND });
    const withTransition = {
      ...doc,
      clips: [...doc.clips, a, b],
      transitions: [{ duration: 0, fromClipId: 'A', id: 'g', regionId: 'r', toClipId: 'B', type: 'generate' as const }],
    };
    const converted = expectDocument(convertRegionToClips(withTransition, 'r', {}));
    expect(converted.transitions).toEqual([]);
  });

  it('refuses, saying why, a take too short to play one frame', () => {
    expect(convertRegionToClips(twoParts(), 'r', { 't1.mp4': 2 * SECOND, 't3.mp4': FRAME_24 / 2 })).toEqual({
      error: { code: 'invalid', issues: [`${TAKE_TOO_SHORT}: r`] },
      ok: false,
    });
  });

  it('waits for a take in every part, and is refused on a locked track', () => {
    const doc = twoParts();
    const region = regionOf(doc);
    const half = {
      ...doc,
      regions: [{ ...region, segments: [region.segments[0]!, { ...region.segments[1]!, acceptedCandidateId: null }] }],
    };
    expect(convertRegionToClips(half, 'r', {})).toEqual({
      error: { code: 'invalid', issues: [`${REGION_NOT_ACCEPTED}: r`] },
      ok: false,
    });
    const locked = expectDocument(updateTrack(doc, 'v1', { locked: true }));
    expect(convertRegionToClips(locked, 'r', {})).toMatchObject({ error: { code: 'locked', trackId: 'v1' } });
  });
});

describe('linked keyframes and attached regions', () => {
  const link = { clipId: 'c', edge: 'last' as const, sourceAt: 2 * SECOND, videoName: 'c.mp4' };
  /** Clip c (0-2 s) and region r after it, keyed from c's last frame and attached to its end. */
  const following = () =>
    makeDocument({
      clips: [makeClip('c')],
      format: FORMAT_24,
      regions: [
        makeRegion('r', {
          attach: { clipId: 'c', edge: 'end' },
          keyframes: [makeKeyframe('k', 0, link)],
          start: 2 * SECOND,
        }),
      ],
    });

  it('clears out of date when a new take is accepted', () => {
    const doc = offered();
    const stale = {
      ...doc,
      regions: [
        { ...regionOf(doc), segments: [{ ...regionOf(doc).segments[0]!, acceptedCandidateId: 't1', outOfDate: true }] },
      ],
    };
    const accepted = expectDocument(acceptCandidate(stale, 'r', 'r-seg0', 't2', null));
    expect(regionOf(accepted).segments[0]).toMatchObject({ acceptedCandidateId: 't2', outOfDate: false });
  });

  it('unlinks a keyframe, keeping its image, so its clip no longer flags it', () => {
    const unlinked = expectDocument(unlinkKeyframe(following(), 'r', 'k'));
    expect(regionOf(unlinked).keyframes[0]).toMatchObject({
      image: { imageName: 'k.png' },
      link: null,
      sourceChanged: false,
    });
    const trimmed = expectDocument(trimClip(unlinked, 'c', 'out', SECOND));
    expect(regionOf(trimmed).keyframes[0]!.sourceChanged).toBe(false);
  });

  it('says a keyframe lost its source when its clip is deleted', () => {
    const removed = expectDocument(removeClip(following(), 'c'));
    expect(regionOf(removed).keyframes[0]).toMatchObject({ link: null, sourceChanged: true });
  });

  it('detaches a region, which then stays put when its clip is trimmed', () => {
    const detached = expectDocument(detachRegion(following(), 'r'));
    expect(regionOf(detached).attach).toBeNull();
    const trimmed = expectDocument(trimClip(detached, 'c', 'out', SECOND));
    expect(regionOf(trimmed)).toMatchObject({ keyframes: [{ link, sourceChanged: true }], start: 2 * SECOND });
  });
});

describe('extending a clip', () => {
  // c shows 0-1.5 s of its 2 s video; the extension continues from its out point.
  const trimmed = () =>
    makeDocument({
      clips: [makeClip('c', { source: { in: 0, out: 1.5 * SECOND, stream: 'video', videoName: 'c.mp4' } })],
      format: FORMAT_24,
    });

  it('adds an extend region attached at the end of a trimmed clip', () => {
    const doc = expectDocument(extendClip(trimmed(), 'c', 3 * SECOND));
    expect(regionOf(doc)).toMatchObject({
      attach: { clipId: 'c', edge: 'end' },
      duration: 3 * SECOND,
      keyframes: [],
      kind: 'extend',
      start: 1.5 * SECOND,
      trackId: 'v1',
    });
    expect(regionOf(doc).segments).toHaveLength(1);
    expect(extendClip(expectDocument(updateTrack(trimmed(), 'v1', { locked: true })), 'c', SECOND)).toMatchObject({
      error: { code: 'locked' },
    });
  });

  it('plays a take from its offset: in the region, once converted, and in the render length', () => {
    const extended = expectDocument(extendClip(trimmed(), 'c', 3 * SECOND));
    const region = regionOf(extended);
    // The run's video is the source up to 1.5 s, then 2 s of new frames.
    const arrived = addSegmentCandidates(
      extended,
      { in: 1.5 * SECOND, regionId: region.id, segmentId: region.segments[0]!.id, sequenceId: extended.id },
      'q',
      [{ index: 0, videoName: 'ext.mp4' }],
      () => 1
    ) as SequenceDocument;
    const candidate = regionOf(arrived).segments[0]!.candidates[0]!;
    expect(candidate.in).toBe(1.5 * SECOND);
    const accepted = expectDocument(acceptCandidate(arrived, region.id, region.segments[0]!.id, candidate.id, null));

    expect(sequenceEnd(accepted, { 'ext.mp4': 3.5 * SECOND })).toBe(3.5 * SECOND);
    const converted = expectDocument(convertRegionToClips(accepted, region.id, { 'ext.mp4': 3.5 * SECOND }));
    expect(converted.clips[1]).toMatchObject({
      source: { in: 1.5 * SECOND, out: 3.5 * SECOND, videoName: 'ext.mp4' },
      start: 1.5 * SECOND,
    });
  });
});

describe('a stale extension', () => {
  // c shows 0-1.5 s; its extension's take t was made continuing from 1.5 s.
  const accepted = (sourceOut: number) => {
    const extended = expectDocument(
      extendClip(
        makeDocument({
          clips: [makeClip('c', { source: { in: 0, out: 1.5 * SECOND, stream: 'video', videoName: 'c.mp4' } })],
          format: FORMAT_24,
        }),
        'c',
        SECOND
      )
    );
    const region = regionOf(extended);
    const segment = region.segments[0]!;
    const offered = {
      ...extended,
      regions: [{ ...region, segments: [{ ...segment, candidates: [{ ...take('t'), in: SECOND, sourceOut }] }] }],
    };
    return expectDocument(acceptCandidate(offered, region.id, segment.id, 't', null));
  };

  it('goes out of date once its clip no longer ends where the take continued from', () => {
    expect(regionOf(accepted(1.5 * SECOND)).segments[0]!.outOfDate).toBe(false);
    const trimmed = expectDocument(trimClip(accepted(1.5 * SECOND), 'c', 'out', SECOND));
    expect(regionOf(trimmed)).toMatchObject({ segments: [{ outOfDate: true }], start: SECOND });
  });

  it('is up to date again once its clip is trimmed back to where the take continued from', () => {
    const trimmed = expectDocument(trimClip(accepted(1.5 * SECOND), 'c', 'out', SECOND));
    const back = expectDocument(trimClip(trimmed, 'c', 'out', 1.5 * SECOND));
    expect(regionOf(back).segments[0]!.outOfDate).toBe(false);
    // An edit that leaves the clip's out alone keeps the mark of a take made before a trim.
    const early = accepted(2 * SECOND);
    const renamed = expectDocument(setRegionHideName(early, regionOf(early).id, true));
    expect(regionOf(renamed).segments[0]!.outOfDate).toBe(true);
  });

  it('is out of date when accepted, if made before its clip was trimmed', () => {
    expect(regionOf(accepted(2 * SECOND)).segments[0]!.outOfDate).toBe(true);
  });
});

describe('generated transitions', () => {
  // v and w (2 s each) with linked sound, joined by a 1 s dissolve: w starts at 1 s.
  const joined = () =>
    makeDocument({
      clips: [
        makeClip('v', { linkId: 'L1' }),
        makeClip('a', { linkId: 'L1' }, 'audio'),
        makeClip('w', { linkId: 'L2', start: 2 * SECOND }),
        makeClip('b', { linkId: 'L2', start: 2 * SECOND }, 'audio'),
      ],
      format: FORMAT_24,
    });
  const blended = () => expectDocument(addTransition(joined(), 'v', 'dissolve'));

  it('opens a gap the length of the blend with a bridge between the frames either side, and blends again exactly', () => {
    const doc = blended();
    const transition = doc.transitions[0]!;
    const generated = expectDocument(generateTransition(doc, transition.id, { after: 'w0.png', before: 'v1.png' }));

    expect(generated.clips.map((clip) => [clip.id, clip.start])).toEqual([
      ['v', 0],
      ['a', 0],
      ['w', 3 * SECOND],
      ['b', 3 * SECOND],
    ]);
    const bridge = regionOf(generated);
    expect(bridge).toMatchObject({
      attach: { clipId: 'v', edge: 'end' },
      duration: SECOND,
      keyframes: [
        { at: 0, image: { imageName: 'v1.png' }, link: { clipId: 'v', edge: 'last', sourceAt: 2 * SECOND } },
        { at: SECOND, image: { imageName: 'w0.png' }, link: { clipId: 'w', edge: 'first', sourceAt: 0 } },
      ],
      kind: 'bridge',
      start: 2 * SECOND,
      trackId: 'v1',
    });
    expect(generated.transitions).toEqual([{ ...transition, regionId: bridge.id, type: 'generate' }]);

    expect(expectDocument(setTransitionType(generated, transition.id, 'dip'))).toEqual({
      ...doc,
      transitions: [{ ...transition, type: 'dip' }],
    });
  });

  it('is refused when the later clips cannot move on, or the track is locked', () => {
    const doc = blended();
    const transition = doc.transitions[0]!;
    const images = { after: 'w0.png', before: 'v1.png' };
    const crowded = { ...doc, clips: [...doc.clips, makeClip('x', { start: 3 * SECOND }, 'audio')] };
    expect(generateTransition(crowded, transition.id, images)).toMatchObject({ error: { code: 'invalid' }, ok: false });
    const locked = expectDocument(updateTrack(doc, 'v1', { locked: true }));
    expect(generateTransition(locked, transition.id, images)).toMatchObject({ error: { code: 'locked' } });
  });

  it('is added outright as a dissolve then Generate would leave it, and refused where either would be', () => {
    const images = { after: 'w0.png', before: 'v1.png' };
    const withoutIds = (result: EditResult) =>
      JSON.parse(JSON.stringify(expectDocument(result)).replaceAll(/-[\da-f]{8}(-[\da-f]{4}){3}-[\da-f]{12}/g, ''));
    const doc = blended();

    expect(withoutIds(addGeneratedTransition(joined(), 'v', images))).toEqual(
      withoutIds(generateTransition(doc, doc.transitions[0]!.id, images))
    );
    expect(addGeneratedTransition(doc, 'v', images)).toMatchObject({ error: { code: 'invalid' }, ok: false });
    // The dissolve fits, but the sound after b cannot move on for the gap.
    const crowded = { ...joined(), clips: [...joined().clips, makeClip('x', { start: 4 * SECOND }, 'audio')] };
    expect(expectDocument(addTransition(crowded, 'v', 'dissolve')).transitions).toHaveLength(1);
    expect(addGeneratedTransition(crowded, 'v', images)).toMatchObject({ error: { code: 'invalid' }, ok: false });
    const locked = expectDocument(updateTrack(joined(), 'v1', { locked: true }));
    expect(addGeneratedTransition(locked, 'v', images)).toMatchObject({ error: { code: 'locked' } });
  });
});

describe('spanOnClips', () => {
  it('puts a span over a region on the clip its take becomes, unless no take plays there', () => {
    const doc = offered();
    const accepted = expectDocument(acceptCandidate(doc, 'r', 'r-seg0', 't1', null));
    const span = { end: 2 * SECOND, itemId: 'r', start: 1.5 * SECOND };

    expect(spanOnClips(doc, span, {})).toEqual({ problem: 'noTake' });
    // t1 runs 0.5 s: nothing of it plays at 1.5 s.
    expect(spanOnClips(accepted, span, { 't1.mp4': 0.5 * SECOND })).toEqual({ problem: 'noTake' });
    const on = spanOnClips(accepted, span, { 't1.mp4': 2 * SECOND });
    if ('problem' in on) {
      throw new Error(on.problem);
    }
    expect(on.document.regions).toEqual([]);
    expect(on.document.clips.find((clip) => clip.id === on.clipId)).toMatchObject({
      source: { videoName: 't1.mp4' },
      start: SECOND,
    });
  });
});

describe('generated transitions and their region, after later edits', () => {
  // v and w (2 s each, linked sound) generated across: w at 3 s, the 1 s bridge at 2 s.
  const generated = () => {
    const blended = expectDocument(
      addTransition(
        makeDocument({
          clips: [
            makeClip('v', { linkId: 'L1' }),
            makeClip('a', { linkId: 'L1' }, 'audio'),
            makeClip('w', { linkId: 'L2', start: 2 * SECOND }),
            makeClip('b', { linkId: 'L2', start: 2 * SECOND }, 'audio'),
          ],
          format: FORMAT_24,
          tracks: [
            ...makeDocument().tracks,
            { id: 'v2', kind: 'video' as const, locked: false, name: 'V2', off: false, solo: false },
          ].sort((x, y) => (x.kind === y.kind ? 0 : x.kind === 'video' ? -1 : 1)),
        }),
        'v',
        'dissolve'
      )
    );
    return expectDocument(generateTransition(blended, blended.transitions[0]!.id, { after: 'w.png', before: 'v.png' }));
  };
  const withTake = (doc: SequenceDocument, regionId: string, sound: number | null) => {
    const region = doc.regions.find((candidate) => candidate.id === regionId)!;
    const segment = region.segments[0]!;
    const offered = {
      ...doc,
      regions: doc.regions.map((other) =>
        other.id === regionId ? { ...other, segments: [{ ...segment, candidates: [take('t')] }] } : other
      ),
    };
    return expectDocument(acceptCandidate(offered, regionId, segment.id, 't', sound));
  };
  const soundOf = (doc: SequenceDocument) => doc.clips.find((clip) => clip.source.videoName === 't.mp4');

  it('drops the transition with its bridge when the bridge is deleted', () => {
    const doc = generated();
    const removed = expectDocument(removeRegion(doc, regionOf(doc).id));
    expect(removed).toMatchObject({ regions: [], transitions: [] });
  });

  it('removes the bridge take’s sound when the transition blends again', () => {
    const bridged = generated();
    const doc = withTake(bridged, regionOf(bridged).id, SECOND);
    expect(soundOf(doc)).toMatchObject({ start: 2 * SECOND });
    const blended = expectDocument(setTransitionType(doc, doc.transitions[0]!.id, 'wipe'));
    expect(soundOf(blended)).toBeUndefined();
  });

  it('removes the bridge and its take’s sound when either clip is deleted, keeping other sound', () => {
    const bridged = generated();
    const doc = withTake(bridged, regionOf(bridged).id, SECOND);
    for (const clipId of ['v', 'w']) {
      const removed = expectDocument(removeClip(doc, clipId));
      expect(removed).toMatchObject({ regions: [], transitions: [] });
      expect(soundOf(removed)).toBeUndefined();
      // Only the deleted clip's own linked sound goes besides.
      expect(removed.clips.map((clip) => clip.id).sort()).toEqual(clipId === 'v' ? ['b', 'w'] : ['a', 'v']);
    }
  });

  it('leaves the bridge take’s sound on a locked track as an ordinary clip, rather than refuse', () => {
    const bridged = generated();
    const taken = withTake(bridged, regionOf(bridged).id, SECOND);
    // The take's sound alone on a locked A2.
    const a2 = { id: 'a2', kind: 'audio' as const, locked: true, name: 'A2', off: false, solo: false };
    const doc = {
      ...taken,
      clips: taken.clips.map((clip) => (clip.id === soundOf(taken)!.id ? { ...clip, trackId: a2.id } : clip)),
      tracks: [...taken.tracks, a2],
    };
    const removed = expectDocument(removeClip(doc, 'w'));
    expect(removed.regions).toEqual([]);
    expect(soundOf(removed)).toEqual(soundOf(doc));
    const blended = expectDocument(setTransitionType(doc, doc.transitions[0]!.id, 'wipe'));
    expect(blended.regions).toEqual([]);
    expect(soundOf(blended)).toEqual(soundOf(doc));
  });

  it('moves a take’s sound with its region when a ripple or its clip moves the region', () => {
    const doc = generated();
    const later = createFreeRegion('v1', 6 * SECOND, SECOND);
    const added = withTake(expectDocument(addRegion(doc, later, MEDIA)), later.id, SECOND);
    expect(soundOf(added)).toMatchObject({ start: 6 * SECOND });
    const blended = expectDocument(setTransitionType(added, added.transitions[0]!.id, 'dissolve'));
    expect(soundOf(blended)).toMatchObject({ start: 4 * SECOND });
    // Other sound where it would land: the blend still happens, and the sound stays where it was.
    // The take's sound alone on A2, with y where it would land.
    const crowded = {
      ...added,
      clips: [
        ...added.clips.map((clip) => (clip.id === soundOf(added)!.id ? { ...clip, trackId: 'a2' } : clip)),
        makeClip(
          'y',
          {
            source: { in: 0, out: 0.5 * SECOND, stream: 'audio', videoName: 'y.mp4' },
            start: 4.25 * SECOND,
            trackId: 'a2',
          },
          'audio'
        ),
      ],
      tracks: [
        ...added.tracks,
        { id: 'a2', kind: 'audio' as const, locked: false, name: 'A2', off: false, solo: false },
      ],
    };
    const stays = expectDocument(setTransitionType(crowded, crowded.transitions[0]!.id, 'dissolve'));
    expect(stays.regions.find((region) => region.id === later.id)!.start).toBe(4 * SECOND);
    expect(soundOf(stays)).toMatchObject({ start: 6 * SECOND });

    const attached = { ...later, attach: { clipId: 'w', edge: 'end' as const }, id: 'att', start: 5 * SECOND };
    const following = withTake(expectDocument(addRegion(generated(), attached, MEDIA)), 'att', SECOND);
    const trimmed = expectDocument(trimClip(following, 'w', 'out', SECOND));
    expect(trimmed.regions.find((region) => region.id === 'att')!.start).toBe(4 * SECOND);
    expect(soundOf(trimmed)).toMatchObject({ start: 4 * SECOND });
  });

  it('is not held to a blend’s overlap rules', () => {
    const doc = generated();
    // w is now shorter than the transition, and a span near v's end no longer counts as inside a blend.
    expect(trimClip(doc, 'w', 'out', 0.5 * SECOND).ok).toBe(true);
    expect(regenerateSpanProblem(doc, 'v', 1.2 * SECOND, 1.8 * SECOND)).toBeNull();
  });

  it('cannot blend again once the later clip has left the track', () => {
    const moved = expectDocument(moveClip(generated(), 'w', 3 * SECOND, 'v2'));
    const result = setTransitionType(moved, moved.transitions[0]!.id, 'dissolve');
    expect(result.ok ? [] : (result.error as { issues: string[] }).issues[0]).toMatch(
      new RegExp(`^${TRANSITION_APART}`)
    );
  });
});

describe('a take’s sound that cannot follow its region', () => {
  // c on V1 0-2 s, its 1 s extension with an accepted take whose sound sits on A1 at 2-3 s, other sound x at 1.25 s.
  const extendedWithSound = (x: Partial<Clip>) => {
    const extended = expectDocument(
      extendClip(
        makeDocument({
          clips: [
            makeClip('c'),
            makeClip(
              'x',
              { source: { in: 0, out: 0.5 * SECOND, stream: 'audio', videoName: 'x.mp4' }, start: 1.25 * SECOND, ...x },
              'audio'
            ),
          ],
          format: FORMAT_24,
        }),
        'c',
        SECOND
      )
    );
    const region = regionOf(extended);
    const segment = region.segments[0]!;
    const offered = { ...extended, regions: [{ ...region, segments: [{ ...segment, candidates: [take('t')] }] }] };
    return expectDocument(acceptCandidate(offered, region.id, segment.id, 't', SECOND));
  };
  const soundOf = (doc: SequenceDocument) => doc.clips.find((clip) => clip.source.videoName === 't.mp4')!;

  it('blocks the attached region, not the trim, when its sound would land on other sound', () => {
    const doc = extendedWithSound({});
    expect(soundOf(doc)).toMatchObject({ start: 2 * SECOND, trackId: 'a1' });
    const result = trimClip(doc, 'c', 'out', 1.5 * SECOND);
    expect(result.ok && result.blockedRegionIds).toEqual([regionOf(doc).id]);
    const trimmed = expectDocument(result);
    expect(regionOf(trimmed).start).toBe(2 * SECOND);
    expect(soundOf(trimmed).start).toBe(2 * SECOND);
  });

  it('blocks the attached region when its sound is on a locked track', () => {
    const doc = extendedWithSound({ start: 4 * SECOND });
    const locked = {
      ...doc,
      tracks: doc.tracks.map((track) => (track.id === 'a1' ? { ...track, locked: true } : track)),
    };
    const result = trimClip(locked, 'c', 'out', 1.5 * SECOND);
    expect(result.ok && result.blockedRegionIds).toEqual([regionOf(doc).id]);
  });
});

describe('addInvokeRegion', () => {
  // A Wan-like rule: 24 fps, 4n + 1 frames, at most 121.
  const run = {
    grid: { fps: 24, maxFrames: 121, snap: (frames: number) => Math.round((frames - 1) / 4) * 4 + 1 },
    model: MEDIA,
    numFrames: 81,
  };
  const noImages = { first: null, last: null };
  const v2 = { id: 'v2', kind: 'video' as const, locked: false, name: 'V2', off: false, solo: false };

  it('goes on the first empty video track from the playhead on the frame grid, as long as the run', () => {
    const doc = makeDocument({
      clips: [makeClip('c1')],
      format: FORMAT_24,
      tracks: [...makeDocument().tracks, v2],
    });

    const region = expectDocument(addInvokeRegion(doc, 'r', SECOND + 20_000, run, noImages)).regions[0]!;

    expect(region).toMatchObject({
      duration: 81 * FRAME_24,
      id: 'r',
      keyframes: [],
      kind: 'free',
      start: 25 * FRAME_24,
    });
    expect(region.trackId).toBe('v2');
  });

  it('adds a video track after the last one when every video track holds something or is locked', () => {
    const [v1, a1] = makeDocument().tracks;
    const doc = makeDocument({
      clips: [makeClip('c1')],
      format: FORMAT_24,
      tracks: [v1!, { ...v2, locked: true }, a1!],
    });

    const next = expectDocument(addInvokeRegion(doc, 'r', 0, run, noImages));

    expect(next.tracks.map((track) => track.name)).toEqual(['V1', 'V2', 'V3', 'A1']);
    expect(next.regions[0]!.trackId).toBe(next.tracks[2]!.id);
  });

  it("takes the panel's frames as keyframes at its ends and sets the format of an empty sequence", () => {
    const next = expectDocument(addInvokeRegion(makeDocument(), 'r', 0, run, { first: 'a.png', last: 'b.png' }));

    expect(next.format).toMatchObject({ fps: { den: 1, num: 24 }, height: 720, width: 1280 });
    expect(next.regions[0]!.trackId).toBe('v1');
    expect(next.regions[0]!.keyframes.map(({ at, image }) => ({ at, image: image.imageName }))).toEqual([
      { at: 0, image: 'a.png' },
      { at: 81 * FRAME_24, image: 'b.png' },
    ]);
    expect(next.regions[0]!.segments).toHaveLength(1);
  });
});
