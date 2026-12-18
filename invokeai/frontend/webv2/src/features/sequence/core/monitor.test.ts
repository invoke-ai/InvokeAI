import { describe, expect, it } from 'vitest';

import type { Track } from './document';

import { acceptCandidate } from './edits';
import {
  lastFrame,
  monitorFrame,
  nextLoopChange,
  nextPictureChange,
  playRange,
  takeDocument,
  withStagedTakes,
} from './monitor';
import { FORMAT_24, FRAME_24, makeClip, makeDocument, makeKeyframe, makeRegion, SECOND } from './sequence.testing';

const track = (id: string, kind: Track['kind'], flags: Partial<Track> = {}): Track => ({
  id,
  kind,
  locked: false,
  name: id.toUpperCase(),
  off: false,
  solo: false,
  ...flags,
});
const TRACKS = [track('v1', 'video'), track('v2', 'video'), track('a1', 'audio'), track('a2', 'audio')];

const picture = (doc: ReturnType<typeof makeDocument>, t: number, media = {}) => {
  const shown = monitorFrame(doc, t, media).picture;
  return shown && (shown.kind === 'video' ? [shown.videoName, shown.at] : [shown.imageName]);
};

describe('monitorFrame', () => {
  it('shows the topmost shown track, a trimmed clip at its source time, and black in a gap', () => {
    const doc = makeDocument({
      clips: [
        makeClip('top', {
          source: { in: SECOND, out: 2 * SECOND, stream: 'video', videoName: 'top.mp4' },
          start: SECOND,
        }),
        makeClip('under', { start: 0, trackId: 'v2' }),
      ],
      format: FORMAT_24,
      tracks: TRACKS,
    });
    expect(picture(doc, SECOND / 2)).toEqual(['under.mp4', SECOND / 2]);
    // One and a half seconds in: half a second into the top clip, which starts one second into its source.
    expect(picture(doc, 1.5 * SECOND)).toEqual(['top.mp4', 1.5 * SECOND]);
    expect(picture(doc, 3 * SECOND)).toBeNull();

    const hidden = { ...doc, tracks: [track('v1', 'video', { off: true }), ...TRACKS.slice(1)] };
    expect(picture(hidden, 1.5 * SECOND)).toEqual(['under.mp4', 1.5 * SECOND]);
  });

  it("plays a region's accepted take from its candidate in, cut to the take's length", () => {
    const region = makeRegion('r', { duration: 2 * SECOND, start: 4 * SECOND });
    const accepted = {
      ...region,
      segments: [
        {
          ...region.segments[0]!,
          acceptedCandidateId: 'take',
          candidates: [
            { id: 'take', in: SECOND, queueItemId: 'q', seed: 1, videoName: 'take.mp4' },
            { id: 'other', in: SECOND, queueItemId: 'q', seed: 2, videoName: 'other.mp4' },
          ],
        },
      ],
    };
    const doc = makeDocument({
      clips: [
        makeClip('under', {
          source: { in: 0, out: 8 * SECOND, stream: 'video', videoName: 'under.mp4' },
          trackId: 'v2',
        }),
      ],
      format: FORMAT_24,
      regions: [accepted],
      tracks: TRACKS,
    });
    expect(picture(doc, 5 * SECOND)).toEqual(['take.mp4', 2 * SECOND]);
    // A 2.5 s video from 1 s plays 1.5 s of the region; past that the track below shows, as in the render.
    expect(picture(doc, 5.5 * SECOND, { 'take.mp4': 2.5 * SECOND })).toEqual(['under.mp4', 5.5 * SECOND]);

    // Accepting another take of the same segment from the same `in` is a new source for the player.
    const other = {
      ...doc,
      regions: [{ ...accepted, segments: [{ ...accepted.segments[0]!, acceptedCandidateId: 'other' }] }],
    };
    expect(monitorFrame(other, 5 * SECOND).picture?.key).not.toBe(monitorFrame(doc, 5 * SECOND).picture?.key);
  });

  it('shows an unaccepted region by its keyframe, and the tracks below where it has none yet', () => {
    const withFirst = makeRegion('r', { keyframes: [makeKeyframe('k', 0)], start: SECOND });
    const withLast = makeRegion('r', { keyframes: [makeKeyframe('k', 2 * SECOND)], start: SECOND });
    const under = makeClip('under', { trackId: 'v2' });
    expect(picture(makeDocument({ clips: [under], regions: [withFirst], tracks: TRACKS }), 1.5 * SECOND)).toEqual([
      'k.png',
    ]);
    expect(picture(makeDocument({ clips: [under], regions: [withLast], tracks: TRACKS }), 1.5 * SECOND)).toEqual([
      'under.mp4',
      1.5 * SECOND,
    ]);
  });

  it('cuts a dissolve at the middle frame of its overlap', () => {
    const doc = makeDocument({
      clips: [makeClip('out'), makeClip('in', { start: 1.5 * SECOND })],
      format: FORMAT_24,
      tracks: TRACKS,
    });
    // A 12-frame overlap from 36 frames hands over at frame 42.
    expect(picture(doc, 41 * FRAME_24)).toEqual(['out.mp4', 41 * FRAME_24]);
    expect(picture(doc, 42 * FRAME_24)).toEqual(['in.mp4', 6 * FRAME_24]);
    expect(nextPictureChange(doc, 0)).toBe(42 * FRAME_24);
    expect(nextPictureChange(doc, 42 * FRAME_24)).toBe(3.5 * SECOND);
    expect(nextPictureChange(doc, 3.5 * SECOND)).toBeNull();
  });

  it('preloads to the next picture, past sound edges and a gap shorter than a frame', () => {
    const doc = makeDocument({
      clips: [
        makeClip('a'),
        // 48 ticks after A: a rounded media length, not a gap worth showing.
        makeClip('b', { start: 2 * SECOND + 48 }),
        makeClip('s', { source: { in: 0, out: 1.9 * SECOND, stream: 'audio', videoName: 's.mp4' } }, 'audio'),
      ],
      format: FORMAT_24,
      tracks: TRACKS,
    });
    expect(nextPictureChange(doc, 0)).toBe(2 * SECOND + 48);
    // A sound ending inside that gap is one more edge there, not a reason to stop in it.
    const soundInGap = {
      ...doc,
      clips: [
        ...doc.clips.slice(0, 2),
        makeClip('s', { source: { in: 0, out: 2 * SECOND + 20, stream: 'audio', videoName: 's.mp4' } }, 'audio'),
      ],
    };
    expect(nextPictureChange(soundInGap, 0)).toBe(2 * SECOND + 48);
  });

  it('stops on the start of the last frame, also when the content ends off the frame grid', () => {
    const onGrid = makeDocument({ clips: [makeClip('a')], format: FORMAT_24, tracks: TRACKS });
    expect(lastFrame(onGrid)).toBe(2 * SECOND - FRAME_24);
    const offGrid = makeDocument({ clips: [makeClip('a', { start: 48 })], format: FORMAT_24, tracks: TRACKS });
    expect(lastFrame(offGrid)).toBe(2 * SECOND);
    expect(lastFrame(makeDocument())).toBe(0);
  });

  it('plays the outgoing clip first when a dissolve as long as it starts both clips together', () => {
    const doc = makeDocument({
      clips: [
        makeClip('in', { source: { in: 0, out: 3 * SECOND, stream: 'video', videoName: 'in.mp4' } }),
        makeClip('out'),
      ],
      format: FORMAT_24,
      tracks: TRACKS,
      transitions: [
        { duration: 2 * SECOND, fromClipId: 'out', id: 't', regionId: null, toClipId: 'in', type: 'dissolve' },
      ],
    });
    expect(picture(doc, SECOND / 2)).toEqual(['out.mp4', SECOND / 2]);
    expect(picture(doc, SECOND)).toEqual(['in.mp4', SECOND]);
  });

  it('sounds the topmost audible audio clip, as mute and solo leave them', () => {
    const doc = makeDocument({
      clips: [makeClip('s1', {}, 'audio'), makeClip('s2', { start: SECOND / 2, trackId: 'a2' }, 'audio')],
      format: FORMAT_24,
      tracks: TRACKS,
    });
    const sound = (tracks: Track[]) => monitorFrame({ ...doc, tracks }, SECOND).sound;
    expect(sound(TRACKS)).toMatchObject({ at: SECOND, videoName: 's1.mp4' });
    expect(sound([...TRACKS.slice(0, 2), track('a1', 'audio', { off: true }), TRACKS[3]!])).toMatchObject({
      at: SECOND / 2,
      videoName: 's2.mp4',
    });
    expect(sound([...TRACKS.slice(0, 3), track('a2', 'audio', { solo: true })])).toMatchObject({ videoName: 's2.mp4' });
    expect(sound([...TRACKS.slice(0, 3), track('a2', 'audio', { off: true, solo: true })])).toBeNull();
  });

  it('plays a sound clip at its gain, a boost at full volume', () => {
    const volume = (gainDb: number) =>
      monitorFrame(makeDocument({ clips: [makeClip('s', { gainDb }, 'audio')], format: FORMAT_24 }), 0).sound!.volume;
    expect(volume(-20)).toBeCloseTo(0.1);
    expect(volume(6)).toBe(1);
  });
});

describe('takeDocument', () => {
  const take = { in: SECOND, queueItemId: 'q', seed: 1, videoName: 'take.mp4' };
  const withTake = (overrides: Parameters<typeof makeRegion>[1]) => {
    const region = makeRegion('r', { duration: 4 * SECOND, start: 3 * SECOND, trackId: 'v2', ...overrides });
    return makeDocument({
      clips: [
        makeClip('cover', { source: { in: 0, out: 9 * SECOND, stream: 'video', videoName: 'cover.mp4' } }),
        makeClip('s', { source: { in: 0, out: 9 * SECOND, stream: 'audio', videoName: 's.mp4' } }, 'audio'),
      ],
      format: FORMAT_24,
      inOut: { end: SECOND, start: 0 },
      regions: [{ ...region, segments: [{ ...region.segments[0]!, candidates: [{ ...take, id: 'c' }] }] }],
      tracks: [TRACKS[0]!, track('v2', 'video', { off: true }), track('a1', 'audio')],
    });
  };
  const ref = { candidateId: 'c', itemId: 'r', segmentId: 'r-seg0' };
  // 2.5 s of the video follow its in offset, in a region of 4 s.
  const media = { 'take.mp4': 3.5 * SECOND };

  it('plays the take alone, under a covering and on a hidden track, from its in offset with its own sound', () => {
    const alone = takeDocument(withTake({}), ref, true, media)!;
    const at = { at: 2 * SECOND, videoName: 'take.mp4' };
    expect(monitorFrame(alone, 4 * SECOND, media)).toMatchObject({ picture: at, sound: at });
    expect(playRange(alone)).toEqual({ end: 5.5 * SECOND, start: 3 * SECOND });
    expect(monitorFrame(takeDocument(withTake({}), ref, false, media)!, 4 * SECOND, media).sound).toBeNull();
  });

  it("keeps the sequence's sound under a take of a region that keeps it", () => {
    const kept = takeDocument(withTake({ keepsSound: true }), ref, true, media)!;
    expect(monitorFrame(kept, 4 * SECOND, media)).toMatchObject({
      picture: { videoName: 'take.mp4' },
      sound: { at: 4 * SECOND, videoName: 's.mp4' },
    });
    expect(playRange(kept)).toEqual({ end: 5.5 * SECOND, start: 3 * SECOND });
  });

  it('lines a soundtrack take up with the in point its run saw', () => {
    const soundtrack = {
      ...makeRegion('x').segments[0]!,
      candidates: [{ id: 'c', queueItemId: 'q', seed: 1, sourceIn: SECOND, videoName: 'take.mp4' }],
    };
    // Trimmed half a second further in since the run.
    const clip = makeClip('v', {
      soundtrack,
      source: { in: 1.5 * SECOND, out: 3 * SECOND, stream: 'video', videoName: 'v.mp4' },
      start: 2 * SECOND,
    });
    const doc = makeDocument({ clips: [clip], format: FORMAT_24 });
    const alone = takeDocument(doc, { candidateId: 'c', itemId: 'v', segmentId: soundtrack.id }, true, media)!;
    const at = { at: 0.5 * SECOND, videoName: 'take.mp4' };
    expect(monitorFrame(alone, 2 * SECOND, media)).toMatchObject({ picture: at, sound: at });
    expect(playRange(alone)).toEqual({ end: 3.5 * SECOND, start: 2 * SECOND });
  });
});

describe('withStagedTakes', () => {
  const take = (id: string, from?: number) => ({ id, in: from, queueItemId: 'q', seed: 1, videoName: `${id}.mp4` });
  const media = { 'a.mp4': 9 * SECOND, 'b.mp4': 2.5 * SECOND };
  const sounds = { 'a.mp4': true, 'b.mp4': true };
  const withRegion = (overrides: Parameters<typeof makeRegion>[1] = {}, segment = {}) => {
    const region = makeRegion('r', { start: SECOND, ...overrides });
    return makeDocument({
      format: FORMAT_24,
      regions: [
        { ...region, segments: [{ ...region.segments[0]!, candidates: [take('a'), take('b', SECOND)], ...segment }] },
      ],
      // Locked, so the sound goes on a track of its own, as on Accept, whose own checks this does without.
      tracks: [track('v1', 'video', { locked: true }), track('a1', 'audio', { locked: true })],
    });
  };
  const at = (doc: ReturnType<typeof makeDocument>, t: number, known = media as Record<string, number>) => {
    const { picture: shown, sound } = monitorFrame(doc, t, known);
    return [shown?.kind === 'video' ? [shown.videoName, shown.at] : shown?.kind, sound && [sound.videoName, sound.at]];
  };

  it('plays the highlighted take and its sound from its in offset, cut to its video', () => {
    const doc = withRegion();
    const newest = withStagedTakes(doc, {}, media, sounds);
    expect(at(newest, 2 * SECOND)).toEqual([
      ['b.mp4', 2 * SECOND],
      ['b.mp4', 2 * SECOND],
    ]);
    expect(at(newest, 2.5 * SECOND)).toEqual([undefined, null]);
    expect(at(withStagedTakes(doc, { 'r-seg0': 'a' }, media, sounds), 2 * SECOND)).toEqual([
      ['a.mp4', SECOND],
      ['a.mp4', SECOND],
    ]);
    // Not looked up yet: the picture for the whole part, without sound.
    expect(at(withStagedTakes(doc, {}, {}, {}), 2.9 * SECOND, {})).toEqual([['b.mp4', 2.9 * SECOND], null]);
    expect(at(withStagedTakes(withRegion({ keepsSound: true }), {}, media, sounds), 2 * SECOND)).toEqual([
      ['b.mp4', 2 * SECOND],
      null,
    ]);
  });

  it('sounds as the same source once the take is accepted, so a player does not reload it', () => {
    const base = withRegion();
    const doc = { ...base, tracks: base.tracks.map((other) => ({ ...other, locked: false })) };
    const accepted = acceptCandidate(doc, 'r', 'r-seg0', 'b', media['b.mp4']);
    const heard = accepted.ok ? monitorFrame(accepted.document, 2 * SECOND, media).sound : null;
    expect(heard?.key).toBeDefined();
    expect(monitorFrame(withStagedTakes(doc, {}, media, sounds), 2 * SECOND, media).sound?.key).toBe(heard?.key);
  });

  it('leaves an accepted take, and a part whose highlighted take has no video, as they are', () => {
    const accepted = withRegion({}, { acceptedCandidateId: 'a' });
    expect(withStagedTakes(accepted, { 'r-seg0': 'b' }, media, sounds)).toBe(accepted);
    const pending = withRegion({}, { candidates: [take('a'), { ...take('b'), videoName: null }] });
    expect(withStagedTakes(pending, {}, media, sounds)).toBe(pending);
    expect(
      withStagedTakes(withRegion(), {}, media, { 'b.mp4': null }).regions[0]!.segments[0]!.acceptedCandidateId
    ).toBeNull();
  });
});

describe('play range', () => {
  // Clips at 0-2 s and 4-6 s.
  const doc = makeDocument({
    clips: [makeClip('a'), makeClip('b', { start: 4 * SECOND })],
    format: FORMAT_24,
    tracks: TRACKS,
  });

  it('is in to out cut to the content, else the whole content', () => {
    const at = (start: number, end: number) => playRange({ ...doc, inOut: { end, start } });
    expect(at(SECOND, 3 * SECOND)).toEqual({ end: 3 * SECOND, start: SECOND });
    expect(at(SECOND, 9 * SECOND)).toEqual({ end: 6 * SECOND, start: SECOND });
    // In to out left past the content after it shrank encloses nothing.
    expect(at(7 * SECOND, 9 * SECOND)).toEqual({ end: 6 * SECOND, start: 0 });
    expect(playRange(doc)).toEqual({ end: 6 * SECOND, start: 0 });
    expect(playRange(makeDocument())).toBeNull();
  });

  it('counts the wrap at the range end as the next picture change, showing the range start', () => {
    const range = { end: 5 * SECOND, start: SECOND };
    expect(nextLoopChange(doc, SECOND, range)).toEqual({ at: 2 * SECOND, shows: 2 * SECOND, wraps: false });
    expect(nextLoopChange(doc, 4 * SECOND, range)).toEqual({ at: 5 * SECOND, shows: SECOND, wraps: true });
    // Looping inside one clip, where the picture would never change.
    expect(nextLoopChange(doc, 4.5 * SECOND, { end: 6 * SECOND, start: 4 * SECOND })).toEqual({
      at: 6 * SECOND,
      shows: 4 * SECOND,
      wraps: true,
    });
    expect(nextLoopChange(doc, 4.5 * SECOND, null)).toEqual({ at: 6 * SECOND, shows: 6 * SECOND, wraps: false });
  });
});
