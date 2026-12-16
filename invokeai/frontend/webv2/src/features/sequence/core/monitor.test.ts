import { describe, expect, it } from 'vitest';

import type { Track } from './document';

import { lastFrame, loopRange, monitorFrame, nextLoopChange, nextPictureChange } from './monitor';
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
});

describe('loop range', () => {
  // Clips at 0-2 s and 4-6 s.
  const doc = makeDocument({
    clips: [makeClip('a'), makeClip('b', { start: 4 * SECOND })],
    format: FORMAT_24,
    tracks: TRACKS,
  });

  it('repeats in to out cut to the content, else the whole content', () => {
    const at = (start: number, end: number) => loopRange({ ...doc, inOut: { end, start } });
    expect(at(SECOND, 3 * SECOND)).toEqual({ end: 3 * SECOND, start: SECOND });
    expect(at(SECOND, 9 * SECOND)).toEqual({ end: 6 * SECOND, start: SECOND });
    // In to out left past the content after it shrank encloses nothing.
    expect(at(7 * SECOND, 9 * SECOND)).toEqual({ end: 6 * SECOND, start: 0 });
    expect(loopRange(doc)).toEqual({ end: 6 * SECOND, start: 0 });
    expect(loopRange(makeDocument())).toBeNull();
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
