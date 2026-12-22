import { describe, expect, it } from 'vitest';

import type { Clip, SequenceDocument } from './document';
import type { EditResult } from './edits';

import { clipEnd, isBlending, validateSequence } from './document';
import {
  addRegion,
  addTransition,
  extendClip,
  fitTransitionDuration,
  moveClip,
  setTransitionDuration,
  trimClip,
} from './edits';
import { FORMAT_24, FRAME_24 as F, makeClip, makeDocument, makeRegion } from './sequence.testing';

/** parse_sequence's join, order and overlap rules (sequence_render_graph.py), for accepted takes and clips alike. */
const renderIssues = (doc: SequenceDocument): string[] => {
  const takes: Clip[] = doc.regions.flatMap((region) => {
    const ats = region.keyframes.length >= 2 ? region.keyframes.map((k) => k.at) : [0, region.duration];
    return region.segments.flatMap((segment, i) => {
      const take = segment.candidates.find((c) => c.id === segment.acceptedCandidateId);
      const sourceIn = take?.in ?? 0;
      return take?.videoName
        ? [
            makeClip(segment.id, {
              source: {
                in: sourceIn,
                out: sourceIn + ats[i + 1]! - ats[i]!,
                stream: 'video',
                videoName: take.videoName,
              },
              start: region.start + ats[i]!,
              trackId: region.trackId,
            }),
          ]
        : [];
    });
  });
  const all = [...doc.clips, ...takes];
  const byId = new Map(all.map((c) => [c.id, c]));
  const length = (c: Clip) => c.source.out - c.source.in;
  const sound = (c: Clip) =>
    c.linkId === null ? undefined : all.find((o) => o.linkId === c.linkId && o.source.stream === 'audio');
  const issues = all.some((c) => c.start < 0) ? ['negative start'] : [];
  const joins: { from: string; to: string }[] = [];
  for (const t of doc.transitions.filter((t) => isBlending(t) && t.duration > 0)) {
    const [a, b] = [byId.get(t.fromClipId)!, byId.get(t.toClipId)!];
    if (t.duration > Math.min(length(a), length(b)) || b.start !== clipEnd(a) - t.duration) {
      issues.push(`${t.id} does not match its clips`);
    }
    joins.push({ from: a.id, to: b.id });
    const [as, bs] = [sound(a), sound(b)];
    if (as && bs && as.trackId === bs.trackId && bs.start === clipEnd(as) - t.duration) {
      joins.push({ from: as.id, to: bs.id });
    }
  }
  const joined = new Set(joins.map((j) => `${j.from}|${j.to}`));
  const toIds = new Set(joins.map((j) => j.to));
  for (const track of doc.tracks) {
    const on = all
      .filter((c) => c.trackId === track.id)
      .sort((x, y) => x.start - y.start || Number(toIds.has(x.id)) - Number(toIds.has(y.id)));
    let earlierEnd = 0;
    on.forEach((clip, i) => {
      const prev = on[i - 1];
      if (clip.start < earlierEnd || (prev && clip.start < clipEnd(prev) && !joined.has(`${prev.id}|${clip.id}`))) {
        issues.push(`${clip.id} overlaps on ${track.id}`);
      }
      earlierEnd = prev ? Math.max(earlierEnd, clipEnd(prev)) : earlierEnd;
    });
  }
  return issues;
};

const tracks = ['v1', 'v2', 'a1', 'a2'].map((id) => ({
  id,
  kind: id.startsWith('v') ? ('video' as const) : ('audio' as const),
  locked: false,
  name: id.toUpperCase(),
  off: false,
  solo: false,
}));
const sequence = (clips: Clip[]) => makeDocument({ clips, format: FORMAT_24, tracks });
const picture = (id: string, start: number, frames: number, trackId = 'v1', linkId: string | null = null) =>
  makeClip(id, { linkId, source: { in: 0, out: frames * F, stream: 'video', videoName: `${id}.mp4` }, start, trackId });
const sound = (id: string, start: number, frames: number, trackId = 'a1', linkId: string | null = null) =>
  makeClip(
    id,
    { linkId, source: { in: 0, out: frames * F, stream: 'audio', videoName: `${id}.mp4` }, start, trackId },
    'audio'
  );
const ok = (result: EditResult) => {
  if (!result.ok) {
    throw new Error(JSON.stringify(result.error));
  }
  return result.document;
};

/** Every way a fitted duration can be wrong, as messages, for each duration a blend can be asked for. */
const fitProblems = (doc: SequenceDocument, transitionId: string): string[] => {
  const problems: string[] = [];
  const { duration: current, fromClipId, toClipId } = doc.transitions.find((t) => t.id === transitionId)!;
  const longest = Math.min(
    ...doc.clips.filter((c) => c.id === fromClipId || c.id === toClipId).map((c) => c.source.out - c.source.in)
  );
  const accepted = new Set<number>();
  for (let duration = 0; duration <= longest + F; duration += F) {
    const result = setTransitionDuration(doc, transitionId, duration);
    if (result.ok) {
      accepted.add(duration);
      const issues = [...validateSequence(result.document), ...renderIssues(result.document)];
      problems.push(...issues.map((issue) => `${duration} made ${issue}`));
    }
  }
  for (let wanted = 0; wanted <= longest + F; wanted += F) {
    const target = Math.max(F, Math.min(longest, wanted));
    const fit = fitTransitionDuration(doc, transitionId, wanted);
    // Met where it can be; else on the way there, against a duration that is refused.
    const met = fit && !fit.stopped && fit.duration === target && accepted.has(target);
    const way = Math.sign(target - current) * F;
    const stopped =
      fit?.stopped &&
      !accepted.has(target) &&
      accepted.has(fit.duration) &&
      !accepted.has(fit.duration + way) &&
      Math.min(current, target) <= fit.duration &&
      fit.duration <= Math.max(current, target);
    if (!met && !stopped) {
      problems.push(`${wanted} fitted to ${JSON.stringify(fit)}`);
    }
  }
  return problems;
};

const seeded = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

/** Linked pairs on V1 (touching or apart, some sounds on A2), stray clips, then a random run of edits. */
const randomDocument = (random: () => number): SequenceDocument | null => {
  const below = (n: number) => Math.floor(random() * n);
  const clips: Clip[] = [];
  let at = below(3) * 4 * F;
  for (let i = 0; i < 2 + below(3); i += 1) {
    const frames = 4 + below(30);
    const link = random() < 0.75 ? `L${i}` : null;
    clips.push(picture(`c${i}`, at, frames, 'v1', link));
    if (link) {
      clips.push(sound(`s${i}`, at, frames, random() < 0.8 ? 'a1' : 'a2', link));
    }
    at += frames * F + (random() < 0.6 ? 0 : below(6) * F);
  }
  if (random() < 0.4) {
    const start = below(40) * F;
    const frames = 4 + below(20);
    clips.push(picture('x', start, frames, 'v2', 'LX'), sound('xs', start, frames, 'a2', 'LX'));
  }
  if (random() < 0.3) {
    clips.push(sound('u', below(60) * F, 2 + below(10), random() < 0.5 ? 'a1' : 'a2'));
  }
  // Placed in any order, as clips dropped out of time order are.
  clips.sort(() => random() - 0.5);
  let doc = sequence(
    clips.filter(
      (c, i) => !clips.slice(0, i).some((o) => o.trackId === c.trackId && o.start < clipEnd(c) && c.start < clipEnd(o))
    )
  );
  if (validateSequence(doc).length > 0) {
    return null;
  }
  for (let step = 0; step < 4 + below(8); step += 1) {
    const clip = doc.clips[below(doc.clips.length)]!;
    const transition = doc.transitions[below(doc.transitions.length)];
    const edits = [
      () => addTransition(doc, clip.id, 'dissolve', random() < 0.5 ? undefined : (1 + below(8)) * F),
      () => {
        const edge = random() < 0.5 ? 'in' : 'out';
        return trimClip(doc, clip.id, edge, clip.source[edge] + (below(9) - 4) * F, random() < 0.5);
      },
      () =>
        clip.source.stream === 'audio'
          ? moveClip(
              doc,
              clip.id,
              Math.max(0, clip.start + (below(13) - 6) * F),
              random() < 0.3 ? 'a2' : undefined,
              true
            )
          : null,
      () => (transition ? setTransitionDuration(doc, transition.id, (1 + below(12)) * F) : null),
      () => (clip.source.stream === 'video' ? extendClip(doc, clip.id, (2 + below(6)) * F) : null),
      () =>
        addRegion(
          doc,
          makeRegion(`r${step}`, {
            duration: (2 + below(6)) * F,
            start: below(60) * F,
            trackId: random() < 0.5 ? 'v1' : 'v2',
          }),
          { fps: 24, height: 720, width: 1280 }
        ),
    ];
    const result = edits[below(edits.length)]!();
    if (result?.ok) {
      doc = result.document;
    }
  }
  return doc;
};

describe('fitTransitionDuration', () => {
  it('finds what setTransitionDuration accepts, and that renders, across random sequences', () => {
    const random = seeded(20261217);
    const problems: string[] = [];
    let probed = 0;
    for (let run = 0; run < 1000; run += 1) {
      const doc = randomDocument(random);
      // Every edit keeps a document the render takes; a blend is probed from there.
      expect(doc && renderIssues(doc)).not.toEqual(expect.arrayContaining([expect.any(String)]));
      for (const transition of doc?.transitions.filter(isBlending) ?? []) {
        probed += 1;
        problems.push(...fitProblems(doc!, transition.id).map((problem) => `run ${run}: ${problem}`));
      }
    }
    expect(probed).toBeGreaterThan(120);
    expect(problems).toEqual([]);
  });

  const only = (doc: SequenceDocument) => fitProblems(doc, doc.transitions[0]!.id);

  it('takes a duration past a gap where the slid sound sits on a shorter one, and stops before the gap', () => {
    const doc = ok(
      addTransition(
        sequence([
          picture('a', 0, 48, 'v1', 'L1'),
          sound('as', 0, 48, 'a1', 'L1'),
          picture('b', 48 * F, 48, 'v1', 'L2'),
          sound('bs', 48 * F, 4, 'a2', 'L2'),
          sound('x', 44 * F, 2, 'a2'),
        ]),
        'a',
        'dissolve',
        F
      )
    );
    const fit = (frames: number) => fitTransitionDuration(doc, doc.transitions[0]!.id, frames * F);
    expect(fit(5)).toEqual({ duration: 2 * F, stopped: true });
    expect(fit(8)).toEqual({ duration: 8 * F, stopped: false });
    expect(only(doc)).toEqual([]);
  });

  it('holds when the later clip comes first in the document and the blend spans the earlier clip', () => {
    expect(
      only(ok(addTransition(sequence([picture('b', 48 * F, 48), picture('a', 0, 48)]), 'a', 'dissolve', 48 * F)))
    ).toEqual([]);
  });

  it('holds when the later clip’s sound, moved alone near the start, would slide before 0', () => {
    const base = sequence([
      picture('a', 0, 48, 'v1', 'L1'),
      sound('as', 0, 48, 'a1', 'L1'),
      picture('b', 48 * F, 48, 'v1', 'L2'),
      sound('bs', 48 * F, 48, 'a1', 'L2'),
    ]);
    const moved = ok(moveClip(base, 'bs', 12 * F, 'a2', true));
    expect(only(ok(addTransition(moved, 'a', 'dissolve', 6 * F)))).toEqual([]);
  });

  it.each([
    ['boxed in by a sound after it', 'a2', [sound('x', 100 * F, 10, 'a2')]],
    ['touching the slid sound', 'a1', []],
  ])('holds with a take’s sound of a region attached to the later clip, %s', (_, trackId, extra) => {
    const base = sequence([
      picture('a', 0, 48, 'v1', 'L1'),
      sound('as', 0, 48, 'a1', 'L1'),
      picture('b', 48 * F, 48, 'v1', 'L2'),
      sound('bs', 48 * F, 48, 'a1', 'L2'),
    ]);
    const blended = ok(addTransition(base, 'a', 'dissolve', 8 * F));
    const take = { id: 'k', in: 0, queueItemId: 'q', seed: 0, videoName: 'take.mp4' };
    const region = makeRegion('r', {
      attach: { clipId: 'b', edge: 'end' },
      duration: 12 * F,
      kind: 'extend',
      segments: [{ acceptedCandidateId: 'k', candidates: [take], id: 'r-seg0', outOfDate: false }],
      start: 88 * F,
    });
    const doc = {
      ...blended,
      clips: [
        ...blended.clips,
        makeClip(
          'take',
          { source: { in: 0, out: 12 * F, stream: 'audio', videoName: 'take.mp4' }, start: 88 * F, trackId },
          'audio'
        ),
        ...extra,
      ],
      regions: [region],
    };
    expect([...validateSequence(doc), ...renderIssues(doc)]).toEqual([]);
    expect(only(doc)).toEqual([]);
  });

  it('holds with a region attached to the later clip on another track, boxed in', () => {
    const blended = ok(
      addTransition(
        sequence([picture('a', 0, 48), picture('b', 48 * F, 48), picture('z', 70 * F, 18, 'v2')]),
        'a',
        'dissolve',
        8 * F
      )
    );
    const region = makeRegion('r', {
      attach: { clipId: 'b', edge: 'end' },
      duration: 12 * F,
      kind: 'extend',
      start: 88 * F,
      trackId: 'v2',
    });
    expect(only({ ...blended, regions: [region] })).toEqual([]);
  });

  it('refuses a blend that would start the later sound before the earlier one, as a trim would', () => {
    const base = sequence([
      picture('c0', 4 * F, 7, 'v1', 'L0'),
      sound('s0', 4 * F, 7, 'a1', 'L0'),
      picture('c1', 11 * F, 19, 'v1', 'L1'),
      sound('s1', 11 * F, 19, 'a1', 'L1'),
    ]);
    const trimmed = ok(trimClip(base, 's0', 'in', 3 * F, true));
    expect(addTransition(trimmed, 'c0', 'dissolve', 7 * F)).toMatchObject({
      error: { issues: [expect.stringMatching(/blends the sound s0 up to its end$/)] },
    });
  });
});
