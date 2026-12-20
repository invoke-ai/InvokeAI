import { describe, expect, it } from 'vitest';

import type { SequenceDocument } from './document';

import { parseSequenceDocument } from './document';
import { FORMAT_24, makeClip, makeDocument, makeKeyframe, makeRegion, SECOND } from './sequence.testing';

const valid = makeDocument({
  clips: [
    makeClip('v', { linkId: 'L' }),
    makeClip('a', { linkId: 'L' }, 'audio'),
    makeClip('v2', { start: 2 * SECOND }),
  ],
  regions: [
    makeRegion('r', {
      keyframes: [
        makeKeyframe('k0', 0, { clipId: 'v', edge: 'last', sourceAt: 2 * SECOND, videoName: 'v.mp4' }),
        makeKeyframe('k1', SECOND),
        makeKeyframe('k2', 2 * SECOND),
      ],
      start: 4 * SECOND,
    }),
  ],
  format: FORMAT_24,
  transitions: [{ duration: 0, fromClipId: 'v', id: 't', regionId: null, toClipId: 'v2', type: 'cut' }],
});

describe('parseSequenceDocument', () => {
  it('accepts a consistent document, its video and audio tracks in any order', () => {
    expect(parseSequenceDocument(valid)).toEqual({ document: valid, ok: true });
    const audioFirst = { ...valid, tracks: [...valid.tracks].reverse() };
    expect(parseSequenceDocument(audioFirst)).toEqual({ document: audioFirst, ok: true });
  });

  it('rejects a zero-length region', () => {
    expect(parseSequenceDocument({ ...valid, regions: [makeRegion('r', { duration: 0, start: 4 * SECOND })] }).ok).toBe(
      false
    );
  });

  it("keeps a clip's own frames and hidden name, and rejects values it does not know", () => {
    const shown = {
      ...valid,
      clips: [{ ...valid.clips[0]!, frames: 'filmstrip', hideName: true }, ...valid.clips.slice(1)],
    };
    expect(parseSequenceDocument(shown)).toEqual({ document: shown, ok: true });
    const clip = valid.clips[0]!;
    expect(parseSequenceDocument({ ...valid, clips: [{ ...clip, frames: 'tail' }, ...valid.clips.slice(1)] }).ok).toBe(
      false
    );
    expect(parseSequenceDocument({ ...valid, clips: [{ ...clip, hideName: false }, ...valid.clips.slice(1)] }).ok).toBe(
      false
    );
  });

  it('tells a newer schema version from a broken document', () => {
    expect(parseSequenceDocument({ ...valid, schemaVersion: 2 })).toMatchObject({
      ok: false,
      reason: 'unsupported-version',
    });
    expect(parseSequenceDocument({ ...valid, schemaVersion: 0 })).toMatchObject({ ok: false, reason: 'invalid' });
  });

  it('refuses fields it does not know, so saving never drops them', () => {
    const clips = valid.clips.map((clip) => (clip.id === 'v2' ? { ...clip, speed: 2 } : clip));
    expect(parseSequenceDocument({ ...valid, clips })).toMatchObject({ ok: false, reason: 'invalid' });
  });

  it('lets a blend overlap its clips and their linked sound, and a generated transition hold its bridge region', () => {
    const blend = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L' }),
        makeClip('a', { linkId: 'L' }, 'audio'),
        makeClip('w', { linkId: 'M', start: SECOND }),
        makeClip('b', { linkId: 'M', start: SECOND }, 'audio'),
      ],
      format: FORMAT_24,
      transitions: [{ duration: SECOND, fromClipId: 'v', id: 't', regionId: null, toClipId: 'w', type: 'dissolve' }],
    });
    expect(parseSequenceDocument(blend).ok).toBe(true);

    const bridge = makeRegion('r', {
      keyframes: [makeKeyframe('k0', 0), makeKeyframe('k1', SECOND)],
      duration: SECOND,
      kind: 'bridge',
      start: 2 * SECOND,
    });
    const generated = makeDocument({
      clips: [makeClip('v'), makeClip('w', { start: 3 * SECOND })],
      format: FORMAT_24,
      regions: [bridge],
      transitions: [{ duration: SECOND, fromClipId: 'v', id: 't', regionId: 'r', toClipId: 'w', type: 'generate' }],
    });
    expect(parseSequenceDocument(generated).ok).toBe(true);
  });

  it('accepts sound without a format', () => {
    const doc = makeDocument({ clips: [makeClip('a', {}, 'audio')] });
    expect(parseSequenceDocument(doc).ok).toBe(true);
  });

  const region = valid.regions[0]!;
  const later = { start: 8 * SECOND };
  const violations: [RegExp, SequenceDocument][] = [
    [/duplicate id v$/, { ...valid, clips: [...valid.clips, makeClip('v', later)] }],
    [/clip x needs a track/, { ...valid, clips: [...valid.clips, makeClip('x', { ...later, trackId: 'nope' })] }],
    [/clip x needs a track/, { ...valid, clips: [...valid.clips, makeClip('x', { ...later, trackId: 'a1' })] }],
    [
      /clip x needs a track/,
      { ...valid, clips: [...valid.clips, makeClip('x', { ...later, trackId: 'v1' }, 'audio')] },
    ],
    [/region r needs a video track/, { ...valid, regions: [{ ...region, trackId: 'a1' }] }],
    [
      /clip x source in must precede out/,
      {
        ...valid,
        clips: [
          ...valid.clips,
          makeClip('x', { ...later, source: { ...makeClip('x').source, in: SECOND, out: SECOND } }),
        ],
      },
    ],
    [
      /link M must pair one video and one audio clip/,
      {
        ...valid,
        clips: [
          ...valid.clips,
          makeClip('x', { ...later, linkId: 'M' }),
          makeClip('y', { linkId: 'M', start: 10 * SECOND }),
        ],
      },
    ],
    [/keyframe k1 is out of order/, { ...valid, regions: [{ ...region, keyframes: [...region.keyframes].reverse() }] }],
    [
      /keyframe k is out of order or outside region r/,
      { ...valid, regions: [makeRegion('r', { keyframes: [makeKeyframe('k', 3 * SECOND)], start: 4 * SECOND })] },
    ],
    [
      /region r keyframes must sit at its start and end/,
      {
        ...valid,
        regions: [{ ...region, keyframes: region.keyframes.map((k) => (k.id === 'k0' ? { ...k, at: 1 } : k)) }],
      },
    ],
    [/region r keyframes must sit at its start and end/, { ...valid, regions: [{ ...region, duration: 3 * SECOND }] }],
    [
      /region r keyframes must sit at its start and end/,
      { ...valid, regions: [makeRegion('r', { keyframes: [makeKeyframe('k', SECOND)], start: 4 * SECOND })] },
    ],
    [
      /clip x is off the sequence frame grid/,
      { ...valid, clips: [...valid.clips, makeClip('x', { start: 8 * SECOND + 1 })] },
    ],
    [/region r is off the sequence frame grid/, { ...valid, regions: [{ ...region, start: 4 * SECOND + 1 }] }],
    [
      /keyframe k0 links a missing clip/,
      {
        ...valid,
        regions: [
          {
            ...region,
            keyframes: region.keyframes.map((k) => (k.link ? { ...k, link: { ...k.link, clipId: 'gone' } } : k)),
          },
        ],
      },
    ],
    [
      /clip x fades are longer than the clip/,
      { ...valid, clips: [...valid.clips, makeClip('x', { ...later, fadeIn: SECOND, fadeOut: 1.5 * SECOND })] },
    ],
    [
      /transition t is longer than a clip it joins/,
      { ...valid, transitions: [{ ...valid.transitions[0]!, duration: 3 * SECOND }] },
    ],
    [/frame rate 14\/1 has no whole-tick frame/, { ...valid, format: { ...FORMAT_24, fps: { den: 1, num: 14 } } }],
    [/needs a format/, { ...valid, format: null }],
    [
      /region r belongs to more than one transition/,
      {
        ...valid,
        transitions: [
          { ...valid.transitions[0]!, regionId: 'r' },
          { ...valid.transitions[0]!, id: 't2', regionId: 'r' },
        ],
      },
    ],
    [
      /in\/out needs a format/,
      { ...valid, clips: [], format: null, inOut: { end: SECOND, start: 0 }, regions: [], transitions: [] },
    ],
    [
      /region r has the wrong keyframes for a bridge region/,
      { ...valid, regions: [{ ...region, kind: 'bridge', segments: region.segments.slice(1) }] },
    ],
    [
      /region r has the wrong keyframes for a extend region/,
      {
        ...valid,
        regions: [makeRegion('r', { keyframes: [makeKeyframe('k', 0)], kind: 'extend', start: 4 * SECOND })],
      },
    ],
    [/region r needs 2 segments/, { ...valid, regions: [{ ...region, segments: region.segments.slice(1) }] }],
    [/x overlaps v$/, { ...valid, clips: [...valid.clips, makeClip('x', { start: SECOND })] }],
    [
      /segment r-seg0 accepts a missing candidate/,
      {
        ...valid,
        regions: [
          { ...region, segments: region.segments.map((seg, i) => (i ? seg : { ...seg, acceptedCandidateId: 'c' })) },
        ],
      },
    ],
    [/in must precede out/, { ...valid, inOut: { end: SECOND, start: SECOND } }],
    [/in must precede out/, { ...valid, inOut: { end: 0, start: SECOND } }],
    [/format.width/, { ...valid, format: { ...FORMAT_24, width: 1280.5 } }],
    [
      /transition t needs its clips to touch on one track/,
      { ...valid, clips: valid.clips.map((c) => (c.id === 'v2' ? { ...c, start: 3 * SECOND } : c)) },
    ],
    [/transition t needs two video clips/, { ...valid, transitions: [{ ...valid.transitions[0]!, toClipId: 'v' }] }],
    [/transition t needs two video clips/, { ...valid, transitions: [{ ...valid.transitions[0]!, fromClipId: 'a' }] }],
    [
      /transition t needs its clips to overlap on one video track by its duration/,
      { ...valid, transitions: [{ ...valid.transitions[0]!, duration: SECOND / 2, type: 'dissolve' }] },
    ],
    [
      /transition t2 joins a clip that already has a transition on that side/,
      { ...valid, transitions: [...valid.transitions, { ...valid.transitions[0]!, id: 't2' }] },
    ],
    [
      /transition t references a missing clip/,
      { ...valid, transitions: [{ ...valid.transitions[0]!, toClipId: 'gone' }] },
    ],
    [
      /transition d needs its clips to overlap on one video track by its duration/,
      { ...valid, transitions: [{ ...valid.transitions[0]!, duration: SECOND, id: 'd', type: 'dissolve' }] },
    ],
    [
      /transition d needs its clips to overlap on one video track by its duration/,
      {
        ...valid,
        clips: [valid.clips[0]!, valid.clips[1]!, makeClip('v2', { start: 1.5 * SECOND })],
        transitions: [{ ...valid.transitions[0]!, duration: SECOND, id: 'd', type: 'dissolve' }],
      },
    ],
    [
      /transition d needs its clips to overlap on one video track by its duration/,
      { ...valid, transitions: [{ ...valid.transitions[0]!, id: 'd', type: 'dissolve' }] },
    ],
    [
      /transition d needs two video clips/,
      {
        ...valid,
        clips: [
          ...valid.clips,
          makeClip(
            'b',
            { source: { in: 0, out: 2 * SECOND, stream: 'audio', videoName: 'b.mp4' }, start: SECOND },
            'audio'
          ),
        ],
        transitions: [{ duration: SECOND, fromClipId: 'a', id: 'd', regionId: null, toClipId: 'b', type: 'dissolve' }],
      },
    ],
    [
      // Start order v, v2, z: z overlaps v, which is not its neighbour.
      /^z overlaps v$/,
      {
        ...valid,
        clips: [
          valid.clips[0]!,
          valid.clips[1]!,
          makeClip('v2', { start: SECOND }),
          makeClip('z', {
            source: { in: 0, out: 0.25 * SECOND, stream: 'video', videoName: 'z.mp4' },
            start: 1.5 * SECOND,
          }),
        ],
        transitions: [{ ...valid.transitions[0]!, duration: SECOND, id: 'd', type: 'dissolve' }],
      },
    ],
    [
      /transition t2 joins a clip that already has a transition on that side/,
      { ...valid, transitions: [...valid.transitions, { ...valid.transitions[0]!, id: 't2' }] },
    ],
  ];

  it('accepts clips and their linked partners overlapping by a blending transition', () => {
    const blended = makeDocument({
      clips: [
        makeClip('v', { linkId: 'L' }),
        makeClip('a', { linkId: 'L' }, 'audio'),
        makeClip('w', { linkId: 'M', start: SECOND }),
        makeClip('b', { linkId: 'M', start: SECOND }, 'audio'),
      ],
      format: FORMAT_24,
      transitions: [{ duration: SECOND, fromClipId: 'v', id: 'd', regionId: null, toClipId: 'w', type: 'dip' }],
    });
    expect(parseSequenceDocument(blended).ok).toBe(true);
    expect(parseSequenceDocument({ ...blended, transitions: [] })).toMatchObject({
      issues: ['w overlaps v', 'b overlaps a'],
    });
  });

  it.each(violations)('reports %s', (issue, document) => {
    const result = parseSequenceDocument(document);
    expect(result.ok).toBe(false);
    expect(result.ok ? [] : result.issues).toContainEqual(expect.stringMatching(issue));
  });
});
