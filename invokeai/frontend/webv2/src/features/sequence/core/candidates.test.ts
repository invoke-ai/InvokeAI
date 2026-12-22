import { describe, expect, it } from 'vitest';

import type { SequenceDocument } from './document';

import { candidateArrivals } from './candidates';
import { addSegmentCandidates, parseSequenceDocument, withCandidates } from './document';
import { addClip, discardCandidates, type EditResult } from './edits';
import { createTimelineProjectSync, type SequenceProjectPort } from './projectSync';
import { FORMAT_24, makeClip, makeDocument, makeRegion, SECOND } from './sequence.testing';
import { createTimelineStore } from './timelineStore';

const TARGET = { regionId: 'r', segmentId: 'r-seg0', sequenceId: 'seq' };
const seedAt = (index: number) => 100 + index;
const videos = (...names: string[]) => names.map((videoName) => ({ index: null, videoName }));

const withRegion = () => makeDocument({ format: FORMAT_24, regions: [makeRegion('r', { start: 4 * SECOND })] });

const expectDocument = (result: EditResult): SequenceDocument => {
  if (!result.ok) {
    throw new Error(JSON.stringify(result.error));
  }
  return result.document;
};

const candidatesOf = (value: unknown) => (value as SequenceDocument).regions[0]!.segments[0]!.candidates;

describe('addSegmentCandidates', () => {
  it('never brings a discarded take back, and gives the next one its own id and its batch seed', () => {
    const offered = addSegmentCandidates(withRegion(), TARGET, 'q1', [{ index: 0, videoName: 'a.mp4' }], seedAt);
    const region = (offered as SequenceDocument).regions[0]!;
    const discarded = expectDocument(
      discardCandidates(offered as SequenceDocument, 'r', region.segments[0]!.id, ['candidate-a.mp4'])
    );
    const next = addSegmentCandidates(discarded, TARGET, 'q1', [{ index: 1, videoName: 'b.mp4' }], seedAt);
    // The run's end hands over every video it made again.
    const redelivered = addSegmentCandidates(next, TARGET, 'q1', videos('a.mp4', 'b.mp4'), seedAt);

    expect(candidatesOf(redelivered)).toEqual([
      { id: 'candidate-b.mp4', queueItemId: 'q1', seed: 101, videoName: 'b.mp4' },
    ]);
    expect(redelivered).toBe(next);
  });

  it('appends a run’s videos to its segment with stepped seeds, once each', () => {
    const first = addSegmentCandidates(withRegion(), TARGET, 'q1', videos('a.mp4'), seedAt);
    const again = addSegmentCandidates(first, TARGET, 'q1', videos('a.mp4', 'b.mp4'), seedAt);

    expect(candidatesOf(again)).toEqual([
      { id: 'candidate-a.mp4', queueItemId: 'q1', seed: 100, videoName: 'a.mp4' },
      { id: 'candidate-b.mp4', queueItemId: 'q1', seed: 101, videoName: 'b.mp4' },
    ]);
  });

  it('leaves the stored value alone when the segment or sequence is gone', () => {
    const stored = withRegion();
    expect(addSegmentCandidates(stored, { ...TARGET, segmentId: 'gone' }, 'q1', videos('a.mp4'), seedAt)).toBe(stored);
    expect(addSegmentCandidates(stored, { ...TARGET, sequenceId: 'other' }, 'q1', videos('a.mp4'), seedAt)).toBe(
      stored
    );
    expect(addSegmentCandidates(undefined, TARGET, 'q1', videos('a.mp4'), seedAt)).toBeUndefined();
  });

  it('reach an open timeline without an undo step or losing its history', () => {
    let value: unknown = withRegion();
    const listeners = new Set<() => void>();
    const port: SequenceProjectPort = {
      blockingWorkflow: () => null,
      read: () => value,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      write: (document) => {
        value = document;
      },
    };
    const store = createTimelineStore();
    createTimelineProjectSync(store, port, () => Promise.resolve(null)).start();
    store.edit((doc) => addClip(doc, makeClip('c'), { fps: 24, height: 720, width: 1280 }));
    store.select('r');

    value = addSegmentCandidates(value, TARGET, 'q1', videos('a.mp4'), seedAt);
    listeners.forEach((listener) => listener());

    expect(candidatesOf(store.getSnapshot().document)).toHaveLength(1);
    expect(store.getSnapshot().selectedId).toBe('r');
    store.undo();
    expect(store.getSnapshot().document.clips).toEqual([]);
    expect(candidatesOf(store.getSnapshot().document)).toHaveLength(1);
  });
});

describe('candidates arriving while the timeline is hidden', () => {
  it('still writes an edit made meanwhile', () => {
    let value: unknown = withRegion();
    let writes = 0;
    const listeners = new Set<() => void>();
    const port: SequenceProjectPort = {
      blockingWorkflow: () => null,
      read: () => value,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      write: (document) => {
        writes += 1;
        value = document;
      },
    };
    const store = createTimelineStore();
    const sync = createTimelineProjectSync(store, port, () => Promise.resolve(null));
    store.edit((doc) => addClip(doc, makeClip('c'), { fps: 24, height: 720, width: 1280 }));
    value = addSegmentCandidates(value, TARGET, 'q1', videos('a.mp4'), seedAt);
    sync.start();

    expect(writes).toBe(1);
    expect((value as SequenceDocument).clips.map((clip) => clip.id)).toEqual(['c']);
    expect(candidatesOf(value)).toHaveLength(1);
  });
});

describe('candidateArrivals', () => {
  it('sees only the new candidates when the stored value lists keys in another order', () => {
    const current = makeDocument({
      clips: [{ ...makeClip('c'), hideName: true as const }],
      format: FORMAT_24,
      regions: [makeRegion('r', { start: 4 * SECOND })],
    });
    // A routed value comes back through the schema, which orders keys its own way.
    const reordered = parseSequenceDocument(JSON.parse(JSON.stringify(current)));
    if (!reordered.ok) {
      throw new Error(reordered.issues.join());
    }
    const next = addSegmentCandidates(reordered.document, TARGET, 'q1', videos('a.mp4'), seedAt) as SequenceDocument;
    expect(Object.keys(next.clips[0]!)).not.toEqual(Object.keys(current.clips[0]!));
    expect(candidateArrivals(current, next)?.get('r-seg0')).toHaveLength(1);
  });

  it('routes a soundtrack run to its clip, with the in and out it was made for, as an arrival', () => {
    const soundtrack = { acceptedCandidateId: null, candidates: [], id: 's', outOfDate: false };
    const current = makeDocument({ clips: [{ ...makeClip('c'), soundtrack }], format: FORMAT_24 });
    const target = { regionId: 'c', segmentId: 's', sequenceId: 'seq', sourceIn: 0, sourceOut: 2 * SECOND };
    const next = addSegmentCandidates(current, target, 'q1', videos('a.mp4'), seedAt) as SequenceDocument;

    expect(next.clips[0]!.soundtrack!.candidates).toEqual([
      { id: 'candidate-a.mp4', queueItemId: 'q1', seed: 100, sourceIn: 0, sourceOut: 2 * SECOND, videoName: 'a.mp4' },
    ]);
    expect(parseSequenceDocument(next).ok).toBe(true);
    expect(candidateArrivals(current, next)?.get('s')).toHaveLength(1);
  });

  it('adds nothing, and keeps the document, when a value repeats', () => {
    const doc = withRegion();
    expect(withCandidates(doc, new Map([['r-seg0', []]]))).toBe(doc);
  });
});
