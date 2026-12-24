import { describe, expect, it, vi } from 'vitest';

import type { SequenceDocument } from './document';

import { addClip, addTrack, moveClip, removeClip } from './edits';
import { createTimelineProjectSync, type SequenceProjectPort } from './projectSync';
import { FORMAT_24, makeClip, makeDocument, SECOND } from './sequence.testing';
import { createTimelineStore } from './timelineStore';

const MEDIA = { fps: 24, height: 720, width: 1280 };

/** A project holding `initial`, as the workbench would: a write stores the object itself. */
const projectWith = (initial: unknown) => {
  let value = initial;
  let blocker: string | null = null;
  const listeners = new Set<() => void>();
  const writes: SequenceDocument[] = [];
  const port: SequenceProjectPort = {
    blockingWorkflow: () => blocker,
    read: () => value,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    write: (document) => {
      writes.push(document);
      value = document;
      listeners.forEach((listener) => listener());
    },
  };
  const replace = (next: unknown) => {
    value = next;
    listeners.forEach((listener) => listener());
  };
  const setBlocker = (next: string | null) => {
    blocker = next;
    listeners.forEach((listener) => listener());
  };
  return { port, replace, setBlocker, writes };
};

const open = (initial: unknown, measure = vi.fn((_name: string) => Promise.resolve<number | null>(null))) => {
  const project = projectWith(initial);
  const store = createTimelineStore();
  const sync = createTimelineProjectSync(store, project.port, measure);
  const stop = sync.start();
  return { ...project, measure, stop, store };
};

describe('timeline project sync', () => {
  it('writes nothing for an empty timeline, then every change once it has held a clip', () => {
    const { store, writes } = open(undefined);

    store.edit((doc) => addTrack(doc, 'video'));
    store.edit((doc) => addClip(doc, makeClip('a', { trackId: doc.tracks[0]!.id }), MEDIA));
    store.edit((doc) => removeClip(doc, 'a'));

    expect(writes.map((doc) => doc.clips.length)).toEqual([1, 0]);
  });

  it('loads the stored sequence and reloads it when a server copy is applied to this tab, without writing it back', () => {
    const stored = makeDocument({ clips: [makeClip('a')], format: FORMAT_24 });
    const { replace, store, writes } = open(structuredClone(stored));
    store.edit((doc) => moveClip(doc, 'a', SECOND));

    const elsewhere = makeDocument({ clips: [makeClip('b', { start: 3 * SECOND })], format: FORMAT_24 });
    replace(structuredClone(elsewhere));

    expect(store.getSnapshot().document).toEqual(elsewhere);
    expect(store.getSnapshot().past).toEqual([]);
    expect(writes).toHaveLength(1);
  });

  it('never writes over a sequence it cannot read, and opens one it can when it arrives', () => {
    const unreadable = { schemaVersion: 2, tracks: 'newer' };
    const { replace, store, writes } = open(unreadable);

    expect(store.getSnapshot().refusal).toBe('unreadable');
    store.edit((doc) => addClip(doc, makeClip('a', { trackId: doc.tracks[0]!.id }), MEDIA));
    expect(writes).toEqual([]);

    replace(makeDocument({ clips: [makeClip('a')], format: FORMAT_24 }));
    expect(store.getSnapshot()).toMatchObject({ document: { clips: [{ id: 'a' }] }, refusal: null });
  });

  it('writes an edit made while stopped as soon as it starts again', () => {
    const project = projectWith(undefined);
    const store = createTimelineStore();
    const sync = createTimelineProjectSync(store, project.port, () => Promise.resolve(null));
    sync.start()();
    store.edit((doc) => addTrack(doc, 'video'));
    store.edit((doc) => addClip(doc, makeClip('a', { trackId: doc.tracks[0]!.id }), MEDIA));
    expect(project.writes).toEqual([]);

    sync.start();

    expect(project.writes.map((doc) => doc.clips.map((clip) => clip.id))).toEqual([['a']]);
  });

  it('refuses edits while the project is saved whole, and opens the sequence once it can be saved', () => {
    const stored = makeDocument({ clips: [makeClip('a')], format: FORMAT_24 });
    const project = projectWith(structuredClone(stored));
    project.setBlocker('Old upscale');
    const store = createTimelineStore();
    createTimelineProjectSync(store, project.port, () => Promise.resolve(null)).start();

    expect(store.getSnapshot()).toMatchObject({
      document: { clips: [] },
      blockingWorkflow: 'Old upscale',
      refusal: 'wholeProject',
    });
    store.edit((doc) => addTrack(doc, 'video'));
    expect(project.writes).toEqual([]);

    project.setBlocker('Older upscale');
    expect(store.getSnapshot()).toMatchObject({ blockingWorkflow: 'Older upscale', refusal: 'wholeProject' });

    project.setBlocker(null);
    expect(store.getSnapshot()).toMatchObject({ document: { clips: [{ id: 'a' }] }, refusal: null });
  });

  it('measures each clip source once, and leaves media it cannot find unbounded', async () => {
    const stored = makeDocument({
      clips: [
        makeClip('a'),
        makeClip('b', { source: { ...makeClip('a').source }, start: 4 * SECOND }),
        makeClip('c', { start: 8 * SECOND }),
      ],
      format: FORMAT_24,
    });
    const measure = vi.fn((name: string) => Promise.resolve(name === 'a.mp4' ? 5 * SECOND : null));
    const { store } = open(stored, measure);

    await vi.waitFor(() => expect(store.getSnapshot().mediaTicks).toEqual({ 'a.mp4': 5 * SECOND }));
    expect(measure.mock.calls.map(([name]) => name).sort()).toEqual(['a.mp4', 'c.mp4']);
  });
});
