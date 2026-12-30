import { describe, expect, it } from 'vitest';

import { moveClip, removeClip, updateTrack } from './edits';
import { FORMAT_24, makeClip, makeDocument, SECOND } from './sequence.testing';
import { createTimelineStore } from './timelineStore';

const twoClips = makeDocument({
  clips: [makeClip('v'), makeClip('w', { start: 4 * SECOND })],
  format: FORMAT_24,
});

describe('timeline store', () => {
  it('drops redo once a new edit is made', () => {
    const store = createTimelineStore(twoClips);
    store.edit((doc) => moveClip(doc, 'v', SECOND));
    store.undo();
    store.edit((doc) => moveClip(doc, 'w', 5 * SECOND));

    expect(store.getSnapshot().future).toEqual([]);
    store.redo();
    expect(store.getSnapshot().document.clips[0]!.start).toBe(0);
  });

  it('keeps the selection only while the selected clip exists', () => {
    const store = createTimelineStore(twoClips);
    store.select('v');
    store.edit((doc) => removeClip(doc, 'v'));
    expect(store.getSnapshot().selectedId).toBeNull();

    store.select('w');
    store.undo();
    expect(store.getSnapshot().selectedId).toBe('w');
  });

  it('records no history for an edit that changes nothing', () => {
    const store = createTimelineStore(twoClips);
    store.edit((doc) => updateTrack(doc, 'v1', { locked: false }));
    expect(store.getSnapshot().past).toEqual([]);
  });

  it('keeps a range span through edits that leave its clip, and drops it with the clip or a tool switch', () => {
    const store = createTimelineStore(twoClips);
    const span = { clipId: 'v', end: SECOND, start: SECOND / 2 };
    store.setSpan(span);
    store.edit((doc) => moveClip(doc, 'w', 5 * SECOND));
    expect(store.getSnapshot().span).toEqual(span);
    store.edit((doc) => removeClip(doc, 'v'));
    expect(store.getSnapshot().span).toBeNull();
    store.undo();
    store.setSpan(span);
    store.setTool('split');
    expect(store.getSnapshot().span).toBeNull();
  });
});
