import { describe, expect, it } from 'vitest';

import type { SequenceDocument } from './document';
import type { EditResult } from './edits';

import { parseSequenceDocument, withCandidates } from './document';
import {
  acceptCandidate,
  addClip,
  addRegion,
  addSoundtrack,
  addTrack,
  addTransition,
  discardCandidates,
  fitTransitionDuration,
  linkClips,
  markInOut,
  moveClip,
  moveTrack,
  placeVideo,
  placeVideos,
  removeClip,
  removeTrack,
  removeTrackBlocker,
  removeTransition,
  setClipAppearance,
  setClipSound,
  setInOut,
  setTransitionDuration,
  soundBlend,
  setTransitionType,
  splitClip,
  trimClip,
  unlinkClip,
  updateKeyframeFromSource,
  updateTrack,
} from './edits';
import { FORMAT_24, FRAME_24, makeClip, makeDocument, makeKeyframe, makeRegion, SECOND } from './sequence.testing';
import { createTimelineStore } from './timelineStore';

const MEDIA_24 = { fps: 24, height: 720, width: 1280 };

const expectDocument = (result: EditResult): SequenceDocument => {
  if (!result.ok) {
    throw new Error(JSON.stringify(result.error));
  }
  return result.document;
};

const clipById = (doc: SequenceDocument, id: string) => doc.clips.find((clip) => clip.id === id)!;

const linkedPair = makeDocument({
  clips: [makeClip('v', { linkId: 'L' }), makeClip('a', { linkId: 'L' }, 'audio')],
  format: FORMAT_24,
});

describe('addClip', () => {
  it('lets only the first clip set the format, and snaps to its frames', () => {
    const first = expectDocument(addClip(makeDocument(), makeClip('v', { start: 44_000 }), MEDIA_24));
    const second = expectDocument(
      addClip(first, makeClip('w', { start: 3 * SECOND }), { fps: 30, height: 1080, width: 1920 })
    );

    expect(first.format).toEqual({ fps: { den: 1, num: 24 }, height: 720, width: 1280 });
    expect(clipById(first, 'v').start).toBe(30_000);
    expect(second.format).toEqual(first.format);
  });
});

describe('linked clips', () => {
  it('move, trim and delete alone when asked to, linked still while both are there', () => {
    const links = (doc: SequenceDocument) => doc.clips.map((clip) => [clip.id, clip.linkId]);
    const moved = expectDocument(moveClip(linkedPair, 'v', 3 * SECOND, undefined, true));
    expect([clipById(moved, 'v').start, clipById(moved, 'a').start]).toEqual([3 * SECOND, 0]);
    expect(links(moved)).toEqual(links(linkedPair));

    const trimmed = expectDocument(trimClip(linkedPair, 'v', 'out', SECOND, true));
    expect(clipById(trimmed, 'a')).toEqual(clipById(linkedPair, 'a'));

    expect(links(expectDocument(removeClip(linkedPair, 'v', true)))).toEqual([['a', null]]);
  });

  it('move and trim together', () => {
    const moved = expectDocument(moveClip(linkedPair, 'v', 3 * SECOND));
    const trimmed = expectDocument(trimClip(moved, 'a', 'in', SECOND));

    expect([clipById(moved, 'v').start, clipById(moved, 'a').start]).toEqual([3 * SECOND, 3 * SECOND]);
    for (const id of ['v', 'a']) {
      expect(clipById(trimmed, id)).toMatchObject({ source: { in: SECOND, out: 2 * SECOND }, start: 4 * SECOND });
    }
  });

  it('cut a shorter partner where a shrinking edge passes it, and leave one reaching past the clip', () => {
    // Sound 0.25 s-1.75 s inside a 0-2 s picture, as a take's sound cut to its model's frames.
    const inside = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L' }),
        makeClip(
          'a',
          {
            linkId: 'L',
            source: { in: 0, out: 1.5 * SECOND, stream: 'audio', videoName: 'a.mp4' },
            start: SECOND / 4,
          },
          'audio'
        ),
      ],
      format: FORMAT_24,
    });
    const out = expectDocument(trimClip(inside, 'v', 'out', SECOND));
    const into = expectDocument(trimClip(inside, 'v', 'in', SECOND / 2));
    // Shrinking short of the sound's edge leaves it alone.
    const short = expectDocument(trimClip(inside, 'v', 'out', 1.875 * SECOND));

    expect(clipById(out, 'a')).toMatchObject({ source: { in: 0, out: 0.75 * SECOND }, start: SECOND / 4 });
    expect(clipById(into, 'a')).toMatchObject({ source: { in: SECOND / 4, out: 1.5 * SECOND }, start: SECOND / 2 });
    expect(clipById(short, 'a')).toEqual(clipById(inside, 'a'));
    // Past the sound's far edge the trim is refused, as the drag stops a frame short, not the sound left whole.
    expect(trimClip(inside, 'v', 'out', SECOND / 8)).toMatchObject({ ok: false });
    expect(trimClip(inside, 'v', 'in', 1.9 * SECOND)).toMatchObject({ ok: false });
    // Trimming the sound never cuts its picture.
    expect(clipById(expectDocument(trimClip(inside, 'a', 'in', SECOND)), 'v')).toEqual(clipById(inside, 'v'));
    // On a locked track the cut sound refuses the trim, as an aligned partner there does.
    const lockedSound = expectDocument(updateTrack(inside, 'a1', { locked: true }));
    expect(trimClip(lockedSound, 'v', 'out', SECOND)).toMatchObject({ error: { code: 'locked', trackId: 'a1' } });
    const lockedAligned = expectDocument(updateTrack(linkedPair, 'a1', { locked: true }));
    expect(trimClip(lockedAligned, 'v', 'out', SECOND)).toMatchObject({ error: { code: 'locked', trackId: 'a1' } });
    // An L-cut: the sound runs on 1 s past the picture, and keeps doing so.
    const lCut = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L' }),
        makeClip(
          'a',
          { linkId: 'L', source: { in: 0, out: 3 * SECOND, stream: 'audio', videoName: 'a.mp4' } },
          'audio'
        ),
      ],
      format: FORMAT_24,
    });
    expect(clipById(expectDocument(trimClip(lCut, 'v', 'out', SECOND)), 'a')).toEqual(clipById(lCut, 'a'));
  });

  it('split into two linked pairs', () => {
    const split = expectDocument(splitClip(linkedPair, 'v', SECOND));
    const rights = split.clips.filter((clip) => clip.start === SECOND);

    expect(split.clips).toHaveLength(4);
    expect([clipById(split, 'v').source.out, clipById(split, 'a').source.out]).toEqual([SECOND, SECOND]);
    expect(rights.map((clip) => clip.source)).toEqual([
      { in: SECOND, out: 2 * SECOND, stream: 'video', videoName: 'v.mp4' },
      { in: SECOND, out: 2 * SECOND, stream: 'audio', videoName: 'a.mp4' },
    ]);
    expect(rights[0]!.linkId).toBe(rights[1]!.linkId);
    expect(rights[0]!.linkId).not.toBe('L');
  });

  it('keep a keyframe linked to the half that still shows its frame', () => {
    const link = { clipId: 'v', edge: 'last' as const, sourceAt: 2 * SECOND, videoName: 'v.mp4' };
    const doc = {
      ...linkedPair,
      regions: [makeRegion('r', { keyframes: [makeKeyframe('k', 0, link)], start: 2 * SECOND })],
    };
    const split = expectDocument(splitClip(doc, 'v', SECOND));
    const right = split.clips.find((clip) => clip.start === SECOND && clip.source.stream === 'video')!;

    expect(split.regions[0]!.keyframes[0]).toMatchObject({ link: { clipId: right.id }, sourceChanged: false });
  });
});

describe('attached regions', () => {
  const lastFrameOf = (clipId: string, sourceAt: number) =>
    makeKeyframe('k0', 0, { clipId, edge: 'last', sourceAt, videoName: `${clipId}.mp4` });

  it('follow their clip end and flag a changed linked frame', () => {
    const doc = makeDocument({
      clips: [makeClip('v')],
      format: FORMAT_24,
      regions: [
        makeRegion('r', {
          attach: { clipId: 'v', edge: 'end' },
          keyframes: [lastFrameOf('v', 2 * SECOND)],
          start: 2 * SECOND,
        }),
      ],
    });
    const result = trimClip(doc, 'v', 'out', 1.5 * SECOND);
    const region = expectDocument(result).regions[0]!;

    expect(result).toMatchObject({ blockedRegionIds: [] });
    expect(region.start).toBe(1.5 * SECOND);
    expect(region.keyframes[0]!.sourceChanged).toBe(true);
  });

  it('stay put when the new place is taken, keeping the clip edit and flagging the first keyframe', () => {
    const doc = makeDocument({
      clips: [
        makeClip('c', { start: SECOND, trackId: 'v2' }),
        makeClip('x', { source: { ...makeClip('x').source, out: 2.5 * SECOND } }),
      ],
      format: FORMAT_24,
      regions: [
        makeRegion('r', {
          attach: { clipId: 'c', edge: 'end' },
          keyframes: [lastFrameOf('c', 2 * SECOND)],
          start: 3 * SECOND,
        }),
      ],
      tracks: [
        ...makeDocument().tracks.slice(0, 1),
        { id: 'v2', kind: 'video', locked: false, name: 'V2', off: false, solo: false },
        ...makeDocument().tracks.slice(1),
      ],
    });
    const free = { ...doc, clips: doc.clips.filter((clip) => clip.id !== 'x') };

    const followed = expectDocument(moveClip(free, 'c', 0)).regions[0]!;
    expect(followed).toMatchObject({ keyframes: [{ sourceChanged: false }], start: 2 * SECOND });

    const result = moveClip(doc, 'c', 0);
    const blocked = expectDocument(result);
    expect(result).toMatchObject({ blockedRegionIds: ['r'] });
    expect(clipById(blocked, 'c').start).toBe(0);
    expect(blocked.regions[0]).toMatchObject({ keyframes: [{ sourceChanged: true }], start: 3 * SECOND });
  });
});

describe('attached regions on their clip track', () => {
  it('refuse a clip edit that would run into a region that could not move', () => {
    const doc = makeDocument({
      clips: [
        makeClip('c', { source: { ...makeClip('c').source, out: SECOND } }),
        makeClip('y', { start: 3 * SECOND }),
      ],
      format: FORMAT_24,
      regions: [makeRegion('r', { attach: { clipId: 'c', edge: 'end' }, duration: 2 * SECOND, start: SECOND })],
    });
    expect(trimClip(doc, 'c', 'out', 2 * SECOND)).toMatchObject({
      error: { code: 'invalid', issues: [expect.stringMatching(/overlaps/)] },
      ok: false,
    });
  });
});

describe('updateKeyframeFromSource', () => {
  it('clears sourceChanged and outdates only accepted segments that use the keyframe', () => {
    const keyframes = [0, 1, 2, 3].map((second) => makeKeyframe(`k${second}`, second * SECOND));
    keyframes[1] = {
      ...keyframes[1]!,
      link: { clipId: 'v', sourceAt: SECOND, videoName: 'v.mp4' },
      sourceChanged: true,
    };
    const region = makeRegion('r', { duration: 3 * SECOND, keyframes, start: 2 * SECOND });
    const accepted = (index: number) => ({
      ...region.segments[index]!,
      acceptedCandidateId: `cand${index}`,
      candidates: [{ id: `cand${index}`, queueItemId: 'q', seed: 1, videoName: `take${index}.mp4` }],
    });
    const doc = makeDocument({
      clips: [makeClip('v')],
      format: FORMAT_24,
      regions: [{ ...region, segments: [accepted(0), region.segments[1]!, accepted(2)] }],
    });

    const updated = expectDocument(updateKeyframeFromSource(doc, 'r', 'k1', 'fresh.png')).regions[0]!;

    expect(updated.keyframes[1]).toMatchObject({ image: { imageName: 'fresh.png' }, sourceChanged: false });
    expect(updated.segments.map((segment) => segment.outOfDate)).toEqual([true, false, false]);
  });
});

describe('removeClip', () => {
  it('resets the format only when no clips or regions remain', () => {
    expect(expectDocument(removeClip(linkedPair, 'v'))).toMatchObject({ clips: [], format: null });

    const withRegion = { ...linkedPair, regions: [makeRegion('r', { start: 2 * SECOND })] };
    expect(expectDocument(removeClip(withRegion, 'v')).format).toEqual(FORMAT_24);
  });

  it('resets the format when only sound remains', () => {
    const doc = { ...linkedPair, clips: [...linkedPair.clips, makeClip('m', { start: 4 * SECOND }, 'audio')] };
    expect(expectDocument(removeClip(doc, 'v'))).toMatchObject({ clips: [{ id: 'm' }], format: null });
  });
});

describe('sound before picture', () => {
  it('keeps a sound sliver on a locked track', () => {
    const sliver = makeClip('s', { source: { ...makeClip('s', {}, 'audio').source, out: 10_000 } }, 'audio');
    const doc = makeDocument({ clips: [sliver] });
    const locked = { ...doc, tracks: doc.tracks.map((track) => ({ ...track, locked: track.id === 'a1' })) };
    const pictured = expectDocument(addClip(locked, makeClip('v', { start: 4 * SECOND }), MEDIA_24));
    expect(clipById(pictured, 's').source.out).toBe(FRAME_24);
  });

  it('lets the first picture snap sound on a locked track', () => {
    const doc = makeDocument({ clips: [makeClip('m', { start: 10_000 }, 'audio')] });
    const locked = { ...doc, tracks: doc.tracks.map((track) => ({ ...track, locked: track.id === 'a1' })) };
    const pictured = expectDocument(addClip(locked, makeClip('v', { start: 4 * SECOND }), MEDIA_24));
    expect(clipById(pictured, 'm').start).toBe(0);
  });

  it('drops a sound sliver under half a frame when the first picture snaps, and keeps fades inside the length', () => {
    const sound = expectDocument(splitClip(makeDocument({ clips: [makeClip('m', {}, 'audio')] }), 'm', 10_000));
    const faded = makeClip(
      'f',
      {
        fadeIn: 5.5 * FRAME_24,
        fadeOut: 4.5 * FRAME_24,
        source: { ...makeClip('f', {}, 'audio').source, out: 10 * FRAME_24 },
        start: 3 * SECOND,
      },
      'audio'
    );
    const pictured = expectDocument(
      addClip({ ...sound, clips: [...sound.clips, faded] }, makeClip('v', { start: 4 * SECOND }), MEDIA_24)
    );
    expect(pictured.clips.filter((clip) => clip.source.stream === 'audio').map((clip) => clip.start)).toEqual([
      0,
      3 * SECOND,
    ]);
    const { fadeIn = 0, fadeOut = 0, source } = clipById(pictured, 'f');
    expect(fadeIn + fadeOut).toBeLessThanOrEqual(source.out - source.in);
  });

  it('leaves the format unset, then snaps the sound to the first picture without parting touching clips', () => {
    const odd = { ...makeClip('m', {}, 'audio').source, out: 50_000 };
    const first = expectDocument(addClip(makeDocument(), makeClip('m', { source: odd }, 'audio'), MEDIA_24));
    const second = expectDocument(addClip(first, makeClip('n', { source: odd, start: 50_000 }, 'audio'), MEDIA_24));
    expect(second.format).toBeNull();

    const pictured = expectDocument(addClip(second, makeClip('v', { start: 4 * SECOND }), MEDIA_24));
    expect(pictured.format).toEqual(FORMAT_24);
    expect(clipById(pictured, 'n').start).toBe(clipById(pictured, 'm').start + clipById(pictured, 'm').source.out);
    expect(pictured.clips.every((clip) => clip.start % FRAME_24 === 0 && clip.source.out % FRAME_24 === 0)).toBe(true);
  });
});

describe('locked tracks', () => {
  const lockedV1 = (doc: SequenceDocument): SequenceDocument => ({
    ...doc,
    tracks: doc.tracks.map((track) => (track.id === 'v1' ? { ...track, locked: true } : track)),
  });
  const doc = lockedV1(linkedPair);

  it.each([
    ['move', () => moveClip(doc, 'a', SECOND)],
    ['trim', () => trimClip(doc, 'v', 'out', SECOND)],
    ['split', () => splitClip(doc, 'v', SECOND)],
    ['remove', () => removeClip(doc, 'a')],
  ])('reject a %s that reaches them', (_, edit) => {
    expect(edit()).toEqual({ error: { code: 'locked', trackId: 'v1' }, ok: false });
  });

  it('block an attached region instead of failing its clip edit', () => {
    const link = { clipId: 'c', sourceAt: 0, videoName: 'c.mp4' };
    const attached = lockedV1(
      makeDocument({
        clips: [makeClip('c', { trackId: 'v2' })],
        format: FORMAT_24,
        regions: [
          makeRegion('r', {
            attach: { clipId: 'c', edge: 'end' },
            keyframes: [makeKeyframe('k0', 0, link)],
            start: 2 * SECOND,
          }),
        ],
        tracks: [
          ...makeDocument().tracks.slice(0, 1),
          { id: 'v2', kind: 'video', locked: false, name: 'V2', off: false, solo: false },
          ...makeDocument().tracks.slice(1),
        ],
      })
    );
    const result = trimClip(attached, 'c', 'out', SECOND);
    const trimmed = expectDocument(result);

    expect(result).toMatchObject({ blockedRegionIds: ['r'] });
    expect(clipById(trimmed, 'c').source.out).toBe(SECOND);
    expect(trimmed.regions[0]).toMatchObject({ keyframes: [{ sourceChanged: true }], start: 2 * SECOND });
  });
});

const withV2 = (doc: SequenceDocument): SequenceDocument => ({
  ...doc,
  tracks: [
    ...doc.tracks.slice(0, 1),
    { id: 'v2', kind: 'video', locked: false, name: 'V2', off: false, solo: false },
    ...doc.tracks.slice(1),
  ],
});

describe('edits on linked, attached and removed items', () => {
  it('link and unlink clips on a locked track', () => {
    const locked = {
      ...linkedPair,
      tracks: linkedPair.tracks.map((track) => ({ ...track, locked: true })),
    };
    const unlinked = expectDocument(unlinkClip(locked, 'v'));

    expect(unlinked.clips.map((clip) => clip.linkId)).toEqual([null, null]);
    expect(expectDocument(linkClips(unlinked, 'v', 'a')).clips[0]!.linkId).not.toBeNull();
  });

  it('reject linking a clip to itself', () => {
    expect(linkClips(linkedPair, 'v', 'v')).toMatchObject({ error: { code: 'invalid' }, ok: false });
  });

  it('mark the first linked keyframe of a blocked region', () => {
    const link = { clipId: 'c', sourceAt: 0, videoName: 'c.mp4' };
    const doc = withV2(
      makeDocument({
        clips: [makeClip('c', { trackId: 'v2' })],
        format: FORMAT_24,
        regions: [
          makeRegion('r', {
            attach: { clipId: 'c', edge: 'end' },
            keyframes: [makeKeyframe('k0', 0), makeKeyframe('k1', 2 * SECOND, link)],
            start: 2 * SECOND,
          }),
        ],
        tracks: makeDocument().tracks.map((track) => ({ ...track, locked: track.id === 'v1' })),
      })
    );
    const region = expectDocument(trimClip(doc, 'c', 'out', SECOND)).regions[0]!;

    expect(region.keyframes.map((keyframe) => keyframe.sourceChanged)).toEqual([false, true]);
  });

  it('move every region attached to one clip together', () => {
    const doc = withV2(
      makeDocument({
        clips: [makeClip('c', { trackId: 'v2' })],
        format: FORMAT_24,
        regions: [
          makeRegion('r1', { attach: { clipId: 'c', edge: 'end' }, duration: SECOND, start: 2 * SECOND }),
          makeRegion('r2', { attach: { clipId: 'c', edge: 'end' }, duration: SECOND, start: 3 * SECOND }),
        ],
      })
    );
    const result = trimClip(doc, 'c', 'out', SECOND);

    expect(result).toMatchObject({ blockedRegionIds: [] });
    expect(expectDocument(result).regions.map((region) => region.start)).toEqual([SECOND, 2 * SECOND]);
  });

  it('remove a bridge region with its transition and unlink keyframes from the removed clip', () => {
    const link = { clipId: 'v', edge: 'last' as const, sourceAt: 2 * SECOND, videoName: 'v.mp4' };
    const doc = makeDocument({
      clips: [makeClip('v'), makeClip('w', { start: 4 * SECOND })],
      format: FORMAT_24,
      regions: [
        makeRegion('bridge', { kind: 'bridge', start: 2 * SECOND }),
        makeRegion('r', { keyframes: [makeKeyframe('k', 0, link)], start: 6 * SECOND }),
      ],
      transitions: [{ duration: 0, fromClipId: 'v', id: 't', regionId: 'bridge', toClipId: 'w', type: 'generate' }],
    });
    const removed = expectDocument(removeClip(doc, 'v'));

    expect(removed.regions.map((region) => region.id)).toEqual(['r']);
    expect(removed.regions[0]!.keyframes[0]).toMatchObject({
      image: { imageName: 'k.png' },
      link: null,
      sourceChanged: true,
    });
  });

  it('clamp a fade to the split half that keeps it', () => {
    const doc = { ...linkedPair, clips: [makeClip('v', { fadeIn: 1.5 * SECOND, fadeOut: 0.5 * SECOND })] };
    const split = expectDocument(splitClip(doc, 'v', 0.5 * SECOND));

    expect(clipById(split, 'v').fadeIn).toBe(0.5 * SECOND);
  });
});

describe('integer frame grid', () => {
  const NTSC = { den: 1001, num: 30000 };
  const FRAME = 24_024;

  it('lets an attached region with a gap follow its clip by any number of 29.97 frames', () => {
    const doc = makeDocument({
      clips: [makeClip('v', { source: { in: 0, out: 60 * FRAME, stream: 'video', videoName: 'v.mp4' } })],
      format: { ...FORMAT_24, fps: NTSC },
      regions: [makeRegion('r', { attach: { clipId: 'v', edge: 'end' }, duration: 30 * FRAME, start: 70 * FRAME })],
    });
    for (let frames = 1; frames < 60; frames++) {
      const result = moveClip(doc, 'v', frames * FRAME);
      expect(result).toMatchObject({ blockedRegionIds: [] });
      expect(expectDocument(result).regions[0]!.start).toBe((70 + frames) * FRAME);
    }
  });

  it('lets a region sit flush against a clip', () => {
    const doc = makeDocument({
      clips: [makeClip('v', { source: { in: 0, out: 61 * FRAME, stream: 'video', videoName: 'v.mp4' } })],
      format: { ...FORMAT_24, fps: NTSC },
      regions: [makeRegion('r', { duration: 30 * FRAME, start: 61 * FRAME })],
    });
    expect(parseSequenceDocument(doc).ok).toBe(true);
  });

  it('lets a first region set the format, which a later clip keeps', () => {
    const withRegion = expectDocument(
      addRegion(makeDocument(), makeRegion('r', { duration: 44_000 }), { fps: 16, height: 480, width: 832 })
    );
    const withClip = expectDocument(addClip(withRegion, makeClip('v', { start: 4 * SECOND }), MEDIA_24));

    expect(withRegion.format).toEqual({ fps: { den: 1, num: 16 }, height: 480, width: 832 });
    expect(withRegion.regions[0]!.duration).toBe(45_000);
    expect(withClip.format).toEqual(withRegion.format);
  });
});

describe('attached groups', () => {
  it("move together when one group moves out of the other group's way", () => {
    const doc = withV2(
      makeDocument({
        clips: linkedPair.clips,
        format: FORMAT_24,
        regions: [
          makeRegion('r1', {
            attach: { clipId: 'v', edge: 'end' },
            duration: SECOND,
            start: 2 * SECOND,
            trackId: 'v2',
          }),
          makeRegion('r2', {
            attach: { clipId: 'a', edge: 'end' },
            duration: SECOND,
            start: 3 * SECOND,
            trackId: 'v2',
          }),
        ],
      })
    );
    const result = moveClip(doc, 'v', 0.5 * SECOND);

    expect(result).toMatchObject({ blockedRegionIds: [] });
    expect(expectDocument(result).regions.map((region) => region.start)).toEqual([2.5 * SECOND, 3.5 * SECOND]);
  });
});

describe('format lifecycle and snapping', () => {
  it('clear in/out with the format so the next first item may use another rate', () => {
    const doc = { ...makeDocument({ clips: [makeClip('v')], format: FORMAT_24 }), inOut: { end: SECOND, start: 0 } };
    const emptied = expectDocument(removeClip(doc, 'v'));
    const readded = expectDocument(addClip(emptied, makeClip('w'), { fps: 29.97, height: 1080, width: 1920 }));

    expect(emptied.inOut).toBeNull();
    expect(readded.format?.fps).toEqual({ den: 1001, num: 30000 });
  });

  it('refuse a media rate that is not positive and finite', () => {
    for (const fps of [Number.NaN, 0, -24, Infinity]) {
      expect(addClip(makeDocument(), makeClip('v'), { ...MEDIA_24, fps })).toMatchObject({
        error: { code: 'invalid' },
      });
      expect(addRegion(makeDocument(), makeRegion('r'), { ...MEDIA_24, fps })).toMatchObject({
        error: { code: 'invalid' },
      });
    }
  });

  it('snap fades and keyframe source times when adding', () => {
    const clip = expectDocument(addClip(makeDocument(), makeClip('v', { fadeIn: 44_000, fadeOut: 46_000 }), MEDIA_24));
    const link = { clipId: 'v', sourceAt: 44_000, videoName: 'v.mp4' };
    const region = makeRegion('r', { keyframes: [makeKeyframe('k', 0, link)], start: 2 * SECOND });
    const withRegion = expectDocument(addRegion(clip, region, MEDIA_24));

    expect(clipById(clip, 'v')).toMatchObject({ fadeIn: 30_000, fadeOut: 60_000 });
    expect(withRegion.regions[0]!.keyframes[0]!.link?.sourceAt).toBe(30_000);
  });
});

describe('tracks', () => {
  it('add where asked, the end by default, and move to any place among tracks of either kind', () => {
    const doc = expectDocument(addTrack(expectDocument(addTrack(makeDocument(), 'video', 'v2')), 'audio', 'a2', 1));
    const ids = (result: ReturnType<typeof moveTrack>) => expectDocument(result).tracks.map((track) => track.id);

    expect(doc.tracks.map((track) => track.name)).toEqual(['V1', 'A2', 'A1', 'V2']);
    expect(ids(moveTrack(doc, 'v2', 0))).toEqual(['v2', 'v1', 'a2', 'a1']);
    expect(ids(moveTrack(doc, 'v1', 3))).toEqual(['a2', 'a1', 'v2', 'v1']);
    expect(ids(moveTrack(doc, 'a1', 1))).toEqual(['v1', 'a1', 'a2', 'v2']);
    expect(moveTrack(doc, 'v2', 4)).toMatchObject({ error: { code: 'invalid' }, ok: false });
    expect(moveTrack(doc, 'gone', 0)).toMatchObject({ error: { code: 'not-found' }, ok: false });
  });

  it('are removed only when empty, unlocked and not the last of their kind', () => {
    const doc = expectDocument(addTrack(expectDocument(addTrack(linkedPair, 'video', 'v2')), 'audio', 'a2'));

    expect(expectDocument(removeTrack(doc, 'v2')).tracks.map((track) => track.id)).toEqual(['v1', 'a1', 'a2']);
    expect(expectDocument(removeTrack(doc, 'a2')).tracks.map((track) => track.id)).toEqual(['v1', 'a1', 'v2']);
    expect(removeTrack(doc, 'v1')).toMatchObject({ error: { code: 'invalid' }, ok: false });
    expect(doc.tracks.map((track) => removeTrackBlocker(doc, track))).toEqual(['notEmpty', 'notEmpty', null, null]);
    expect(removeTrack(expectDocument(updateTrack(doc, 'v2', { locked: true })), 'v2')).toMatchObject({
      error: { code: 'locked', trackId: 'v2' },
      ok: false,
    });
    const emptied = expectDocument(removeClip(linkedPair, 'v'));
    expect(removeTrack(emptied, 'v1')).toMatchObject({ error: { code: 'invalid' }, ok: false });
    expect(removeTrackBlocker(emptied, emptied.tracks[0]!)).toBe('last');
    expect(removeTrack(doc, 'gone')).toMatchObject({ error: { code: 'not-found' }, ok: false });
  });

  it('change flags on a locked track while its clips stay locked', () => {
    const locked = expectDocument(updateTrack(linkedPair, 'v1', { locked: true }));
    expect(expectDocument(updateTrack(locked, 'v1', { off: true })).tracks[0]).toMatchObject({
      locked: true,
      off: true,
    });
    expect(moveClip(locked, 'v', SECOND)).toMatchObject({ error: { code: 'locked', trackId: 'v1' }, ok: false });
  });
});

describe('soundtracks', () => {
  /** linkedPair with `v` trimmed to start `trimmedIn` into its video, and a soundtrack take made for it then. */
  const offered = (trimmedIn = 0) => {
    const trimmed = trimmedIn ? expectDocument(trimClip(linkedPair, 'v', 'in', trimmedIn)) : linkedPair;
    const withSegment = expectDocument(addSoundtrack(trimmed, 'v'));
    const segmentId = clipById(withSegment, 'v').soundtrack!.id;
    const take = { id: 't', queueItemId: 'q', seed: 1, sourceIn: trimmedIn, sourceOut: 2 * SECOND, videoName: 't.mp4' };
    return { doc: withCandidates(withSegment, new Map([[segmentId, [take]]])), segmentId };
  };
  const takeSound = (doc: SequenceDocument) => doc.clips.find((clip) => clip.source.videoName === 't.mp4');

  it('accepts a take in place of the clip’s linked sound, lined up with the frames the clip shows now', () => {
    const { doc, segmentId } = offered();
    const accepted = expectDocument(acceptCandidate(doc, 'v', segmentId, 't', 2 * SECOND));

    expect(accepted.clips.map((clip) => clip.id)).not.toContain('a');
    expect(takeSound(accepted)).toMatchObject({
      linkId: 'L',
      source: { in: 0, out: 2 * SECOND },
      start: 0,
      trackId: 'a1',
    });
    expect(clipById(accepted, 'v').soundtrack!.acceptedCandidateId).toBe('t');

    // Trimmed in by half a second after the run: the take's sound starts that far in.
    const trimmed = expectDocument(trimClip(doc, 'v', 'in', SECOND / 2));
    const later = expectDocument(acceptCandidate(trimmed, 'v', segmentId, 't', 2 * SECOND));
    const v = clipById(later, 'v');
    expect(takeSound(later)).toMatchObject({ source: { in: SECOND / 2, out: 2 * SECOND }, start: v.start });
  });

  it('keeps the gain and fades of the sound a take replaces, its fades cut to the take', () => {
    const { doc, segmentId } = offered();
    const levelled = expectDocument(setClipSound(doc, 'v', { fadeIn: 1.5 * SECOND, gainDb: -6 }));
    // The take's sound lasts 1 s, so the 1.5 s fade in stops at its end.
    const accepted = expectDocument(acceptCandidate(levelled, 'v', segmentId, 't', SECOND));
    expect(takeSound(accepted)).toMatchObject({ fadeIn: SECOND, gainDb: -6, source: { in: 0, out: SECOND } });
    expect(takeSound(accepted)!.fadeOut).toBeUndefined();
  });

  it('removes the accepted take’s sound and unlinks the clip when that take is discarded', () => {
    const { doc, segmentId } = offered();
    const accepted = expectDocument(acceptCandidate(doc, 'v', segmentId, 't', 2 * SECOND));
    const discarded = expectDocument(discardCandidates(accepted, 'v', segmentId, ['t']));

    expect(takeSound(discarded)).toBeUndefined();
    expect(clipById(discarded, 'v')).toMatchObject({
      linkId: null,
      soundtrack: { acceptedCandidateId: null, candidates: [] },
    });
  });

  it('finds the accepted take’s sound after Unlink: accepting another replaces it, discarding it removes it', () => {
    const { doc, segmentId } = offered();
    const second = { id: 't2', queueItemId: 'q', seed: 2, sourceIn: 0, sourceOut: 2 * SECOND, videoName: 't2.mp4' };
    const both = withCandidates(doc, new Map([[segmentId, [second]]]));
    const unlinked = expectDocument(
      unlinkClip(expectDocument(acceptCandidate(both, 'v', segmentId, 't', 2 * SECOND)), 'v')
    );
    const sounds = (next: SequenceDocument) =>
      next.clips.filter((clip) => clip.source.stream === 'audio').map((clip) => clip.source.videoName);

    expect(sounds(expectDocument(acceptCandidate(unlinked, 'v', segmentId, 't2', 2 * SECOND)))).toEqual(['t2.mp4']);
    expect(sounds(expectDocument(discardCandidates(unlinked, 'v', segmentId, ['t'])))).toEqual([]);
  });

  it('after Unlink, leaves alone a copy of the take placed elsewhere and the piece of its sound split off', () => {
    const { doc, segmentId } = offered();
    const accepted = expectDocument(acceptCandidate(doc, 'v', segmentId, 't', 2 * SECOND));
    // The same take placed again at 3 s on its own track.
    const copy = makeClip(
      'copy',
      { source: { in: 0, out: 2 * SECOND, stream: 'audio', videoName: 't.mp4' }, start: 3 * SECOND, trackId: 'a1' },
      'audio'
    );
    // First in the document, so a match by name alone would take it.
    const withCopy = { ...accepted, clips: [copy, ...accepted.clips] };
    const unlinked = expectDocument(unlinkClip(withCopy, 'v'));
    expect(expectDocument(discardCandidates(unlinked, 'v', segmentId, ['t'])).clips.map((clip) => clip.id)).toContain(
      'copy'
    );

    // Split at 1 s, then the right sound unlinked from the right picture: discarding the left's take spares it.
    const split = expectDocument(splitClip(accepted, 'v', SECOND));
    const rightSound = split.clips.find((clip) => clip.source.stream === 'audio' && clip.start === SECOND)!;
    const rightUnlinked = expectDocument(unlinkClip(expectDocument(unlinkClip(split, 'v')), rightSound.id));
    // The right piece first, so a match by name alone would take it.
    const ordered = {
      ...rightUnlinked,
      clips: [...rightUnlinked.clips].sort((a, b) => Number(b.id === rightSound.id) - Number(a.id === rightSound.id)),
    };
    const discarded = expectDocument(discardCandidates(ordered, 'v', segmentId, ['t']));
    expect(discarded.clips.map((clip) => clip.id)).toContain(rightSound.id);
    expect(discarded.clips.filter((clip) => clip.source.videoName === 't.mp4')).toHaveLength(1);
  });

  it('goes out of date when the clip shows more than the take was made for, not less', () => {
    const { doc, segmentId } = offered(SECOND / 2);
    const accepted = expectDocument(acceptCandidate(doc, 'v', segmentId, 't', 2 * SECOND));
    const outOfDate = (next: SequenceDocument) => clipById(next, 'v').soundtrack!.outOfDate;

    expect(outOfDate(accepted)).toBe(false);
    expect(outOfDate(expectDocument(trimClip(accepted, 'v', 'in', SECOND)))).toBe(false);
    // Unlinked first: the take's sound starts at its own start, so a linked in point cannot move earlier.
    const unlinked = expectDocument(unlinkClip(accepted, 'v'));
    expect(outOfDate(expectDocument(trimClip(unlinked, 'v', 'in', SECOND / 4)))).toBe(true);
  });

  it('stays with the left piece of a split clip', () => {
    const { doc } = offered();
    const split = expectDocument(splitClip(doc, 'v', SECOND));
    const pictures = split.clips.filter((clip) => clip.source.stream === 'video');

    expect(pictures.map((clip) => clip.soundtrack !== undefined)).toEqual([true, false]);
  });
});

describe('placeVideo', () => {
  const VIDEO = { audio: 'linked' as const, durationSeconds: 2, fps: 24, height: 720, name: 'fox.mp4', width: 1280 };

  it('puts the picture on the target track and its linked sound on a free audio track, setting the format', () => {
    const doc = expectDocument(placeVideo(makeDocument(), VIDEO, { start: SECOND, trackId: 'v1' }));
    const [video, audio] = doc.clips;

    expect(doc.format).toMatchObject({ fps: { den: 1, num: 24 }, height: 720, width: 1280 });
    expect(video).toMatchObject({ source: { out: 2 * SECOND, stream: 'video' }, start: SECOND, trackId: 'v1' });
    expect(audio).toMatchObject({ source: { stream: 'audio', videoName: 'fox.mp4' }, start: SECOND, trackId: 'a1' });
    expect(video!.linkId).not.toBeNull();
    expect(audio!.linkId).toBe(video!.linkId);
  });

  it('makes new tracks at the end for a drop below the tracks, the sound right below the picture', () => {
    const doc = expectDocument(placeVideo(linkedPair, VIDEO, { start: 0, trackId: null }));

    expect(doc.tracks.map((track) => track.name)).toEqual(['V1', 'A1', 'V2', 'A2']);
    expect(doc.clips.slice(2).map((clip) => clip.trackId)).toEqual([doc.tracks[2]!.id, doc.tracks[3]!.id]);
  });

  it('puts the sound on the free audio track among those right below the picture, else a new one after them', () => {
    const tracks = makeDocument().tracks;
    const [v1, a1] = tracks;
    const interleaved = makeDocument({
      clips: [makeClip('busy', { start: 0, trackId: 'a2' }, 'audio')],
      format: FORMAT_24,
      tracks: [
        v1!,
        a1!,
        { ...v1!, id: 'v2', name: 'V2' },
        { ...a1!, id: 'a2', name: 'A2' },
        { ...a1!, id: 'a3', name: 'A3' },
      ],
    });
    const soundTrackOf = (doc: SequenceDocument) =>
      doc.clips.find((clip) => clip.source.stream === 'audio' && clip.id !== 'busy')!.trackId;

    // a2 is busy where the video lands, so the sound skips it for a3, not the free a1 above the picture.
    expect(soundTrackOf(expectDocument(placeVideo(interleaved, VIDEO, { start: 0, trackId: 'v2' })))).toBe('a3');
    const noAudioBelow = makeDocument({ tracks: [v1!, { ...v1!, id: 'v2', name: 'V2' }, a1!] });
    const placed = expectDocument(placeVideo(noAudioBelow, VIDEO, { start: 0, trackId: 'v1' }));
    expect(placed.tracks.map((track) => track.name)).toEqual(['V1', 'A2', 'V2', 'A1']);
    expect(soundTrackOf(placed)).toBe(placed.tracks[1]!.id);
  });

  it('passes over muted audio tracks, and unsoloed ones while another is soloed, for the sound', () => {
    const [v1, a1] = makeDocument().tracks;
    const below = (a1Flags: Partial<typeof a1>, a2Flags: Partial<typeof a1> = {}) =>
      makeDocument({ tracks: [v1!, { ...a1!, ...a1Flags }, { ...a1!, id: 'a2', name: 'A2', ...a2Flags }] });
    const soundOn = (doc: SequenceDocument) =>
      expectDocument(placeVideo(doc, VIDEO, { start: 0, trackId: 'v1' })).clips[1]!.trackId;

    expect(soundOn(below({ off: true }))).toBe('a2');
    expect(soundOn(below({}, { solo: true }))).toBe('a2');
    expect(soundOn(below({ solo: true }))).toBe('a1');
    // A track elsewhere soloed: a new track would be as unheard as a1, so a1 takes the sound.
    const soloElsewhere = makeDocument({
      tracks: [v1!, a1!, { ...v1!, id: 'v2', name: 'V2' }, { ...a1!, id: 'a2', name: 'A2', solo: true }],
    });
    const placed = expectDocument(placeVideo(soloElsewhere, VIDEO, { start: 0, trackId: 'v1' }));
    expect(placed.tracks).toHaveLength(4);
    expect(placed.clips[1]!.trackId).toBe('a1');
  });

  it('passes over a hidden video track for a picture dropped on audio', () => {
    const [v1, a1] = makeDocument().tracks;
    const doc = makeDocument({ tracks: [{ ...v1!, off: true }, a1!] });
    const placed = expectDocument(placeVideo(doc, VIDEO, { start: 0, trackId: 'a1' }));

    expect(placed.tracks.map((track) => track.name)).toEqual(['V1', 'V2', 'A1']);
    expect(placed.clips[0]!.trackId).toBe(placed.tracks[1]!.id);
  });

  it('puts an audio upload dropped on a video track beside it, and a picture dropped on audio above that run', () => {
    const [v1, a1] = makeDocument().tracks;
    const doc = makeDocument({ tracks: [a1!, v1!, { ...a1!, id: 'a2', name: 'A2' }] });
    const audioOnly = expectDocument(placeVideo(doc, { ...VIDEO, audio: 'only' }, { start: 0, trackId: 'v1' }));
    expect(audioOnly.clips[0]!.trackId).toBe('a2');

    const busyVideo = makeDocument({
      clips: [makeClip('v')],
      format: FORMAT_24,
      tracks: [v1!, a1!, { ...a1!, id: 'a2', name: 'A2' }],
    });
    const placed = expectDocument(placeVideo(busyVideo, VIDEO, { start: 0, trackId: 'a2' }));
    expect(placed.tracks.map((track) => track.name)).toEqual(['V1', 'V2', 'A1', 'A2']);
    expect(placed.clips.slice(1).map((clip) => clip.trackId)).toEqual([placed.tracks[1]!.id, 'a2']);
  });

  it('lays several videos end to end on one new track for a drop below the tracks', () => {
    const doc = expectDocument(
      placeVideos(makeDocument(), [VIDEO, { ...VIDEO, durationSeconds: 3 }, VIDEO], { start: SECOND, trackId: null })
    );
    const pictures = doc.clips.filter((clip) => clip.source.stream === 'video');

    expect(pictures.map((clip) => clip.start)).toEqual([SECOND, 3 * SECOND, 6 * SECOND]);
    expect(new Set(pictures.map((clip) => clip.trackId))).toEqual(new Set([doc.tracks[2]!.id]));
  });

  it('lands a drop onto a clip right after it, on the same tracks, so the two abut', () => {
    const occupied = makeDocument({
      clips: [makeClip('v', { linkId: 'L' }), makeClip('a', { linkId: 'L' }, 'audio')],
      format: FORMAT_24,
    });
    // Dropped at 1 s onto v (0-2 s): the first lands at 2 s and the second follows it.
    const doc = expectDocument(placeVideos(occupied, [VIDEO, VIDEO], { start: SECOND, trackId: 'v1' }));

    expect(doc.tracks.map((track) => track.id)).toEqual(['v1', 'a1']);
    expect(doc.clips.slice(2).map((clip) => [clip.source.stream, clip.trackId, clip.start])).toEqual([
      ['video', 'v1', 2 * SECOND],
      ['audio', 'a1', 2 * SECOND],
      ['video', 'v1', 4 * SECOND],
      ['audio', 'a1', 4 * SECOND],
    ]);
  });

  it('lands a drop onto a clip in the first gap after it that fits', () => {
    const occupied = makeDocument({
      clips: [makeClip('v'), makeClip('w', { start: 2.5 * SECOND })],
      format: FORMAT_24,
    });
    const doc = expectDocument(placeVideos(occupied, [{ ...VIDEO, audio: 'none' }], { start: SECOND, trackId: 'v1' }));

    // The half-second gap between v and w is too short for a 2 s clip, so it lands after w.
    expect(doc.clips[2]).toMatchObject({ start: 4.5 * SECOND, trackId: 'v1' });
  });

  it('puts an audio upload only on audio', () => {
    const doc = expectDocument(placeVideo(makeDocument(), { ...VIDEO, audio: 'only' }, { start: 0, trackId: 'v1' }));
    expect(doc.clips).toMatchObject([{ linkId: null, source: { stream: 'audio' }, trackId: 'a1' }]);
  });

  it('puts a silent video only on video', () => {
    const doc = expectDocument(placeVideo(makeDocument(), { ...VIDEO, audio: 'none' }, { start: 0, trackId: 'v1' }));
    expect(doc.clips).toMatchObject([{ linkId: null, source: { stream: 'video' }, trackId: 'v1' }]);
  });
});

describe('blending transitions', () => {
  // v (1.5 s) abuts w, then x and an unattached region; v and w have linked sound on a1.
  const doc = makeDocument({
    clips: [
      makeClip('v', { linkId: 'L1', source: { in: 0, out: 1.5 * SECOND, stream: 'video', videoName: 'v.mp4' } }),
      makeClip(
        'va',
        { linkId: 'L1', source: { in: 0, out: 1.5 * SECOND, stream: 'audio', videoName: 'v.mp4' } },
        'audio'
      ),
      makeClip('w', { linkId: 'L2', start: 1.5 * SECOND }),
      makeClip('wa', { linkId: 'L2', start: 1.5 * SECOND }, 'audio'),
      makeClip('x', { start: 3.5 * SECOND }),
    ],
    format: FORMAT_24,
    regions: [makeRegion('r', { start: 6 * SECOND })],
  });
  const added = expectDocument(addTransition(doc, 'v', 'dissolve'));
  const transitionId = added.transitions[0]!.id;
  /** Where a duration typed far past either end lands. */
  const limitsOf = (sequence: SequenceDocument, id: string) =>
    [0, 60 * SECOND].map((wanted) => fitTransitionDuration(sequence, id, wanted)?.duration);

  it('overlap the next clip by half the shorter clip at most, sliding it, later items and partners left', () => {
    expect(added.transitions).toEqual([
      { duration: 540_000, fromClipId: 'v', id: transitionId, regionId: null, toClipId: 'w', type: 'dissolve' },
    ]);
    expect(added.clips.map((clip) => [clip.id, clip.start])).toEqual([
      ['v', 0],
      ['va', 0],
      ['w', 540_000],
      ['wa', 540_000],
      ['x', 1_980_000],
    ]);
    expect(added.regions[0]!.start).toBe(3_780_000);
  });

  it('slide everything back when removed, and change type in place', () => {
    expect(expectDocument(removeTransition(added, transitionId))).toEqual(doc);
    expect(expectDocument(setTransitionType(added, transitionId, 'wipe')).transitions[0]!.type).toBe('wipe');
  });

  it('refuse a clip with no abutting next clip, or a second transition on either side', () => {
    expect(addTransition(doc, 'x', 'dip')).toMatchObject({ error: { code: 'invalid' } });
    expect(addTransition(added, 'v', 'dip')).toMatchObject({ error: { code: 'invalid' } });
  });

  it('refuse a move, trim or split that changes the overlap, naming the transition', () => {
    for (const result of [
      moveClip(added, 'w', SECOND),
      trimClip(added, 'v', 'out', SECOND),
      trimClip(added, 'w', 'in', 0.25 * SECOND),
      splitClip(added, 'w', SECOND),
    ]) {
      expect(result).toMatchObject({
        error: { issues: expect.arrayContaining([expect.stringMatching(/^transition /)]) },
      });
    }
  });

  it('refuse a removal whose slide back would overlap an item, saying so', () => {
    // wa now ends at 1_980_000; unlinked y sits there, where wa would slide back over it.
    const blocked = { ...added, clips: [...added.clips, makeClip('y', { start: 1_980_000 }, 'audio')] };
    expect(removeTransition(blocked, transitionId)).toEqual({
      error: { code: 'invalid', issues: ['slide back blocked: y overlaps wa'] },
      ok: false,
    });
  });

  it('refuse an edit of one linked clip that leaves blended sounds overlapping out of order or unblended', () => {
    // The next sound starts at 540_000; a frame past that, the trimmed one would lie inside it.
    for (const result of [trimClip(added, 'va', 'in', 570_000, true), removeClip(added, 'v', true)]) {
      expect(result).toMatchObject({ error: { issues: [expect.stringMatching(/^transition /)] } });
    }
    expect(trimClip(added, 'va', 'in', 540_000, true).ok).toBe(true);
  });

  it('unlink a clip a transition joins when no linked sounds overlap', () => {
    const silent = expectDocument(removeClip(added, 'wa', true));
    const unlinked = expectDocument(unlinkClip(silent, 'v'));
    expect(unlinked.clips.map((clip) => clip.linkId)).not.toContain('L');
    expect(unlinked.transitions).toHaveLength(1);
  });

  it('refuse a link change on a clip a transition joins, naming the transition', () => {
    for (const result of [unlinkClip(added, 'w'), unlinkClip(added, 'va'), linkClips(added, 'x', 'wa')]) {
      expect(result).toEqual({
        error: { code: 'invalid', issues: [`transition ${transitionId} joins a clip whose link would change`] },
        ok: false,
      });
    }
  });

  it('refuse a type change on a locked track', () => {
    const locked = { ...added, tracks: added.tracks.map((track) => ({ ...track, locked: track.id === 'v1' })) };
    expect(setTransitionType(locked, transitionId, 'wipe')).toEqual({
      error: { code: 'locked', trackId: 'v1' },
      ok: false,
    });
  });

  it('refuse a default blend under one frame, and never take a whole clip', () => {
    const pair = (frames: number) =>
      makeDocument({
        clips: [
          makeClip('p', { source: { in: 0, out: frames * FRAME_24, stream: 'video', videoName: 'p.mp4' } }),
          makeClip('q', {
            source: { in: 0, out: frames * FRAME_24, stream: 'video', videoName: 'q.mp4' },
            start: frames * FRAME_24,
          }),
        ],
        format: FORMAT_24,
      });
    expect(addTransition(pair(1), 'p', 'dissolve')).toMatchObject({ error: { code: 'invalid' }, ok: false });
    const three = expectDocument(addTransition(pair(3), 'p', 'dissolve'));
    expect(three.transitions[0]!.duration).toBe(FRAME_24);
    expect(clipById(three, 'q').start).toBe(2 * FRAME_24);
  });

  it('grow and shrink, sliding the later clip, items after it and partners by the change', () => {
    const starts = (result: EditResult) => {
      const next = expectDocument(result);
      return [...next.clips.map((clip) => clip.start), next.regions[0]!.start, next.transitions[0]!.duration];
    };
    // From 540_000: grown to 1 s everything after slides 180_000 left; shrunk to 0.5 s, 180_000 right.
    expect(starts(setTransitionDuration(added, transitionId, SECOND))).toEqual([
      0,
      0,
      360_000,
      360_000,
      1_800_000,
      3_600_000,
      SECOND,
    ]);
    expect(starts(setTransitionDuration(added, transitionId, 0.5 * SECOND))).toEqual([
      0,
      0,
      720_000,
      720_000,
      2_160_000,
      3_960_000,
      0.5 * SECOND,
    ]);
    // Off the grid, a duration snaps to the nearest frame.
    expect(starts(setTransitionDuration(added, transitionId, SECOND + 10_000)).at(-1)).toBe(SECOND);
  });

  it('refuse a duration under a frame, past the shorter clip, or on a generated transition', () => {
    for (const duration of [10_000, 1.5 * SECOND + FRAME_24, Number.NaN]) {
      expect(setTransitionDuration(added, transitionId, duration)).toMatchObject({ error: { code: 'invalid' } });
    }
    expect(setTransitionDuration(added, transitionId, 1.5 * SECOND).ok).toBe(true);
    const generated = { ...added, transitions: [{ ...added.transitions[0]!, type: 'generate' as const }] };
    expect(setTransitionDuration(generated, transitionId, SECOND)).toMatchObject({ error: { code: 'invalid' } });
  });

  it('stop a shrink where the slid sound would reach the next item on its track', () => {
    // wa ends at 1_980_000; unlinked y starts two frames on, so the blend can shrink by two frames at most.
    const near = { ...added, clips: [...added.clips, makeClip('y', { start: 1_980_000 + 2 * FRAME_24 }, 'audio')] };
    expect(fitTransitionDuration(near, transitionId, 0)).toEqual({ duration: 540_000 - 2 * FRAME_24, stopped: true });
    expect(setTransitionDuration(near, transitionId, 540_000 - 2 * FRAME_24).ok).toBe(true);
    expect(setTransitionDuration(near, transitionId, 540_000 - 3 * FRAME_24)).toMatchObject({
      error: { code: 'invalid' },
    });
  });

  it('cap a duration so a joined later sound never starts before the earlier one, as the render requires', () => {
    // va keeps only its last 0.5 s, still joined to wa by the 0.25 s blend: a longer blend than va would start wa first.
    const pair = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L1' }),
        makeClip('va', { linkId: 'L1' }, 'audio'),
        makeClip('w', { linkId: 'L2', start: 2 * SECOND }),
        makeClip('wa', { linkId: 'L2', start: 2 * SECOND }, 'audio'),
      ],
      format: FORMAT_24,
    });
    const trimmed = expectDocument(trimClip(pair, 'va', 'in', 1.5 * SECOND, true));
    const blended = expectDocument(addTransition(trimmed, 'v', 'dissolve', 0.25 * SECOND));
    const id = blended.transitions[0]!.id;
    expect(limitsOf(blended, id)).toEqual([FRAME_24, 0.5 * SECOND]);
    expect(clipById(expectDocument(setTransitionDuration(blended, id, 0.5 * SECOND)), 'wa').start).toBe(1.5 * SECOND);
    expect(setTransitionDuration(blended, id, SECOND)).toMatchObject({ error: { code: 'invalid' } });
  });

  it('bound a transition among a thousand clips', () => {
    const clips = Array.from({ length: 1000 }, (_, index) =>
      makeClip(`c${index}`, {
        source: { in: 0, out: FRAME_24, stream: 'video', videoName: 'c.mp4' },
        start: 8 * SECOND + index * FRAME_24,
      })
    );
    const many = { ...added, clips: [...added.clips, ...clips] };
    expect(limitsOf(many, transitionId)).toEqual([FRAME_24, 1.5 * SECOND]);
  });

  it('cap a duration where a slid sound would reach an unjoined sound before it', () => {
    // va is trimmed to end at 1.5 s, so after a 0.25 s blend wa starts 0.25 s after it: the sounds are not joined.
    const pair = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L1' }),
        makeClip('va', { linkId: 'L1' }, 'audio'),
        makeClip('w', { linkId: 'L2', start: 2 * SECOND }),
        makeClip('wa', { linkId: 'L2', start: 2 * SECOND }, 'audio'),
      ],
      format: FORMAT_24,
    });
    const trimmed = expectDocument(trimClip(pair, 'va', 'out', 1.5 * SECOND, true));
    const blended = expectDocument(addTransition(trimmed, 'v', 'dissolve', 0.25 * SECOND));
    const id = blended.transitions[0]!.id;
    expect(limitsOf(blended, id)).toEqual([FRAME_24, 0.5 * SECOND]);
    expect(setTransitionDuration(blended, id, 0.5 * SECOND).ok).toBe(true);
    expect(setTransitionDuration(blended, id, 0.5 * SECOND + FRAME_24)).toMatchObject({ error: { code: 'invalid' } });
  });

  it("cap a duration at what a blend on either clip's other side leaves", () => {
    // a, b and c are 4 s each, joined by 1 s dissolves: a's blend into b can take at most b's 4 s less its 1 s into c.
    const four = (id: string, start: number) =>
      makeClip(id, { source: { in: 0, out: 4 * SECOND, stream: 'video', videoName: `${id}.mp4` }, start });
    const chain = [
      (d: SequenceDocument) => addTransition(d, 'a', 'dissolve', SECOND),
      (d: SequenceDocument) => addTransition(d, 'b', 'dissolve', SECOND),
    ].reduce(
      (d, step) => expectDocument(step(d)),
      makeDocument({ clips: [four('a', 0), four('b', 4 * SECOND), four('c', 8 * SECOND)], format: FORMAT_24 })
    );
    const first = chain.transitions.find((transition) => transition.fromClipId === 'a')!.id;
    expect(limitsOf(chain, first)).toEqual([FRAME_24, 3 * SECOND]);
    expect(setTransitionDuration(chain, first, 3 * SECOND + FRAME_24)).toMatchObject({ error: { code: 'invalid' } });
    const grown = expectDocument(setTransitionDuration(chain, first, 3 * SECOND));
    expect(grown.clips.map((clip) => clip.start)).toEqual([0, SECOND, 4 * SECOND]);
  });

  it('keep the transition on the overlapping half of a split, and drop it with either clip', () => {
    const split = expectDocument(splitClip(added, 'w', 2 * SECOND));
    expect(split.transitions[0]).toMatchObject({ fromClipId: 'v', toClipId: 'w' });

    const removed = expectDocument(removeClip(added, 'v'));
    expect(removed.transitions).toEqual([]);
    expect(clipById(removed, 'w').start).toBe(540_000);
  });
});

describe('setClipAppearance', () => {
  it("sets a clip's frames and hidden name, leaving its linked partner alone, and clears them back", () => {
    const set = expectDocument(setClipAppearance(linkedPair, 'v', { frames: 'filmstrip', hideName: true }));
    expect(clipById(set, 'v')).toMatchObject({ frames: 'filmstrip', hideName: true });
    expect(clipById(set, 'a')).toEqual(clipById(linkedPair, 'a'));

    const cleared = expectDocument(setClipAppearance(set, 'v', { frames: undefined, hideName: false }));
    expect(clipById(cleared, 'v')).toEqual(clipById(linkedPair, 'v'));
  });

  it('changes only the setting it names', () => {
    const set = expectDocument(setClipAppearance(linkedPair, 'v', { frames: 'none', hideName: true }));
    expect(clipById(expectDocument(setClipAppearance(set, 'v', { hideName: false })), 'v').frames).toBe('none');
    expect(clipById(expectDocument(setClipAppearance(set, 'v', { frames: 'head' })), 'v').hideName).toBe(true);
  });

  it('applies on a locked track', () => {
    const locked = {
      ...linkedPair,
      tracks: linkedPair.tracks.map((track) => (track.id === 'v1' ? { ...track, locked: true } : track)),
    };
    expect(clipById(expectDocument(setClipAppearance(locked, 'v', { hideName: true })), 'v').hideName).toBe(true);
  });

  it('is kept by both halves of a split', () => {
    const set = expectDocument(setClipAppearance(linkedPair, 'v', { frames: 'headTail', hideName: true }));
    const split = expectDocument(splitClip(set, 'v', SECOND));
    expect(split.clips.filter((clip) => clip.source.stream === 'video')).toMatchObject([
      { frames: 'headTail', hideName: true },
      { frames: 'headTail', hideName: true },
    ]);
  });
});

describe('setClipSound', () => {
  it("sets a picture's gain on its linked sound, and 0 removes the key", () => {
    const set = expectDocument(setClipSound(linkedPair, 'v', { gainDb: -6 }));
    expect(clipById(set, 'a').gainDb).toBe(-6);
    expect(clipById(set, 'v')).toEqual(clipById(linkedPair, 'v'));
    expect(expectDocument(setClipSound(set, 'a', { gainDb: 0 }))).toEqual(linkedPair);
  });

  it('refuses gain outside -60 to +12 dB or not finite, and a clip without sound', () => {
    for (const gainDb of [12.5, -61, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(setClipSound(linkedPair, 'a', { gainDb })).toMatchObject({ error: { code: 'invalid' } });
    }
    const silent = makeDocument({ clips: [makeClip('v')], format: FORMAT_24 });
    expect(setClipSound(silent, 'v', { gainDb: -6 })).toMatchObject({ error: { code: 'invalid' } });
  });

  it('snaps fades to the frame grid and keeps both within the clip', () => {
    const fadeOf = (doc: SequenceDocument) => [clipById(doc, 'a').fadeIn, clipById(doc, 'a').fadeOut];
    expect(fadeOf(expectDocument(setClipSound(linkedPair, 'a', { fadeIn: 40_000 })))).toEqual([FRAME_24, undefined]);
    expect(fadeOf(expectDocument(setClipSound(linkedPair, 'a', { fadeIn: 3 * SECOND })))).toEqual([
      2 * SECOND,
      undefined,
    ]);
    // The 2 s clip leaves the fade out 0.5 s beside a 1.5 s fade in; set together, the fade in comes first.
    const faded = expectDocument(setClipSound(linkedPair, 'a', { fadeIn: 1.5 * SECOND }));
    expect(fadeOf(expectDocument(setClipSound(faded, 'a', { fadeOut: SECOND })))).toEqual([1.5 * SECOND, 0.5 * SECOND]);
    expect(fadeOf(expectDocument(setClipSound(linkedPair, 'a', { fadeIn: 2 * SECOND, fadeOut: SECOND })))).toEqual([
      2 * SECOND,
      undefined,
    ]);
  });

  it('adds no history entry when nothing changes', () => {
    const set = expectDocument(setClipSound(linkedPair, 'a', { fadeIn: SECOND, gainDb: -6 }));
    const store = createTimelineStore(set);
    expect(store.edit((doc) => setClipSound(doc, 'v', { fadeIn: SECOND, gainDb: -6 }))).toBeNull();
    expect(store.getSnapshot().past).toHaveLength(0);
  });

  it("refuses a fade on a side a transition blends, as the render fades it by the blend's length", () => {
    // v and w blend for 540_000 ticks, and so do their sounds va and wa on a1.
    const blended = expectDocument(
      addTransition(
        makeDocument({
          clips: [
            makeClip('v', { linkId: 'L1' }),
            makeClip('va', { linkId: 'L1' }, 'audio'),
            makeClip('w', { linkId: 'L2', start: 2 * SECOND }),
            makeClip('wa', { linkId: 'L2', start: 2 * SECOND }, 'audio'),
          ],
          format: FORMAT_24,
        }),
        'v',
        'dissolve',
        0.75 * SECOND
      )
    );
    expect(soundBlend(blended, clipById(blended, 'va'))).toEqual({ fadeOut: 540_000 });
    expect(soundBlend(blended, clipById(blended, 'wa'))).toEqual({ fadeIn: 540_000 });
    expect(setClipSound(blended, 'w', { fadeIn: SECOND })).toMatchObject({ error: { code: 'invalid' } });
    expect(setClipSound(blended, 'v', { fadeOut: SECOND })).toMatchObject({ error: { code: 'invalid' } });
    expect(clipById(expectDocument(setClipSound(blended, 'w', { fadeOut: SECOND })), 'wa').fadeOut).toBe(SECOND);
  });

  it('drops a stored fade on a side a transition comes to blend only once it would limit the other', () => {
    // a's 2 s fade out fills the clip; then v blends into w, so the render fades a's end by the blend instead.
    const faded = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L1' }),
        makeClip('a', { fadeOut: 2 * SECOND, linkId: 'L1' }, 'audio'),
        makeClip('w', { linkId: 'L2', start: 2 * SECOND }),
        makeClip('wa', { linkId: 'L2', start: 2 * SECOND }, 'audio'),
      ],
      format: FORMAT_24,
    });
    const blended = expectDocument(addTransition(faded, 'v', 'dissolve', 0.75 * SECOND));
    const set = clipById(expectDocument(setClipSound(blended, 'a', { fadeIn: SECOND })), 'a');
    expect([set.fadeIn, set.fadeOut]).toEqual([SECOND, undefined]);
    // A change that does not need its room leaves it, for when the transition goes.
    const louder = expectDocument(setClipSound(blended, 'a', { gainDb: -6 }));
    expect(clipById(louder, 'a').fadeOut).toBe(2 * SECOND);
    // Nor does it hold back a trim it no longer fits after.
    const trimmed = clipById(expectDocument(trimClip(louder, 'v', 'in', SECOND)), 'a');
    expect([trimmed.source.in, trimmed.fadeOut]).toEqual([SECOND, undefined]);
  });

  it('is refused on a locked track', () => {
    const locked = {
      ...linkedPair,
      tracks: linkedPair.tracks.map((track) => (track.id === 'a1' ? { ...track, locked: true } : track)),
    };
    expect(setClipSound(locked, 'v', { fadeIn: SECOND })).toEqual({
      error: { code: 'locked', trackId: 'a1' },
      ok: false,
    });
  });
});

describe('in to out', () => {
  // A clip from 0 to 4 s.
  const doc = makeDocument({
    clips: [makeClip('v', { source: { in: 0, out: 4 * SECOND, stream: 'video', videoName: 'v.mp4' } })],
    format: FORMAT_24,
  });
  const inOut = (result: EditResult) => expectDocument(result).inOut;

  it('marks in or out around the frame at the playhead, keeping the other end only on its own side', () => {
    const marked = expectDocument(markInOut(doc, 'start', 10.5 * FRAME_24));
    // In alone runs to the content's end; out alone from zero.
    expect(marked.inOut).toEqual({ end: 4 * SECOND, start: 10 * FRAME_24 });
    expect(inOut(markInOut(doc, 'end', 2 * SECOND))).toEqual({ end: 2 * SECOND + FRAME_24, start: 0 });
    expect(inOut(markInOut(marked, 'end', 2 * SECOND))).toEqual({ end: 2 * SECOND + FRAME_24, start: 10 * FRAME_24 });
    // In and out at the same playhead mark its one frame; out on the last frame runs to the content's end.
    expect(inOut(markInOut(marked, 'end', 10.5 * FRAME_24))).toEqual({ end: 11 * FRAME_24, start: 10 * FRAME_24 });
    expect(inOut(markInOut(marked, 'end', 4 * SECOND - FRAME_24))).toEqual({ end: 4 * SECOND, start: 10 * FRAME_24 });
    // Out before in drops in to zero; in after out runs to the end.
    expect(inOut(markInOut(marked, 'end', 5 * FRAME_24))).toEqual({ end: 6 * FRAME_24, start: 0 });
    const out = expectDocument(markInOut(doc, 'end', SECOND));
    expect(inOut(markInOut(out, 'start', 2 * SECOND))).toEqual({ end: 4 * SECOND, start: 2 * SECOND });
  });

  it('leaves the document alone for an empty range or a sequence without content, and clears to null', () => {
    expect(expectDocument(markInOut(doc, 'start', 4 * SECOND))).toBe(doc);
    const empty = makeDocument();
    expect(expectDocument(markInOut(empty, 'start', 0))).toBe(empty);
    // A clip's span off the frame grid is snapped onto it, which the document requires.
    const set = expectDocument(setInOut(doc, { end: 2 * SECOND + 48, start: FRAME_24 }));
    expect(set.inOut).toEqual({ end: 2 * SECOND, start: FRAME_24 });
    expect(inOut(setInOut(set, null))).toBeNull();
  });
});
