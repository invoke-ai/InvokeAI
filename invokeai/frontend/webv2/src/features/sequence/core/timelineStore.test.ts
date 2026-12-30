import { describe, expect, it } from 'vitest';

import { moveClip, moveRegion, removeClip, updateTrack } from './edits';
import { highlightedTake } from './regions';
import { FORMAT_24, makeClip, makeDocument, makeRegion, SECOND } from './sequence.testing';
import { createTimelineStore, monitoredDocument } from './timelineStore';

const twoClips = makeDocument({
  clips: [makeClip('v'), makeClip('w', { start: 4 * SECOND })],
  format: FORMAT_24,
});

describe('timeline store', () => {
  it('keeps the selection through a load that still holds the selected item, and drops it otherwise', () => {
    const store = createTimelineStore();
    const withRegion = makeDocument({ format: FORMAT_24, regions: [makeRegion('r')] });
    store.load(withRegion);
    store.select('r');

    store.load({ ...withRegion, regions: [makeRegion('r', { prompt: 'from another tab' })] });
    expect(store.getSnapshot().selectedId).toBe('r');
    store.load(makeDocument({ format: FORMAT_24 }));
    expect(store.getSnapshot().selectedId).toBeNull();
  });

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
    const span = { itemId: 'v', end: SECOND, start: SECOND / 2 };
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

  const take = (id: string) => ({ id, queueItemId: 'q', seed: 1, videoName: `${id}.mp4` });
  const staged = (acceptedCandidateId: string | null) => {
    const region = makeRegion('r', { start: 6 * SECOND });
    const segments = [{ ...region.segments[0]!, acceptedCandidateId, candidates: [take('a'), take('b')] }];
    return createTimelineStore({ ...twoClips, regions: [{ ...region, segments }] });
  };

  it('highlights the newest take as it arrives, whatever was highlighted, and lets a preview play on', () => {
    const store = staged('a');
    const highlighted = () => {
      const { chosenTakes, document } = store.getSnapshot();
      return highlightedTake(document.regions[0]!.segments[0]!, chosenTakes['r-seg0'])!.id;
    };
    expect(highlighted()).toBe('a');
    store.absorbCandidates(new Map([['r-seg0', [take('c'), take('d')]]]));
    expect(highlighted()).toBe('d');

    store.chooseTake('r-seg0', 'b');
    store.requestAudition({ candidateId: 'b', itemId: 'r', segmentId: 'r-seg0' });
    store.absorbCandidates(new Map([['r-seg0', [take('e')]]]));
    expect(highlighted()).toBe('e');
    expect(store.getSnapshot().audition?.candidateId).toBe('b');
  });

  it('gives up a preview still looked up on a seek, but not on playback moving the playhead', () => {
    const store = staged(null);
    store.requestAudition({ candidateId: 'a', itemId: 'r', segmentId: 'r-seg0' });
    store.setPlayhead(SECOND, true);
    expect(store.getSnapshot().audition).not.toBeNull();
    store.setPlayhead(2 * SECOND);
    expect(store.getSnapshot().audition).toBeNull();
  });

  it('previews a take until something ends it, also while it is looked up, and through unrelated edits', () => {
    type Store = ReturnType<typeof staged>;
    const ask = (store: Store) => store.requestAudition({ candidateId: 'a', itemId: 'r', segmentId: 'r-seg0' })!;
    const ends: ((store: Store) => unknown)[] = [
      (store) => store.select('v'),
      (store) => store.select(null),
      (store) => store.chooseTake('r-seg0', 'b'),
      (store) => store.edit((doc) => moveRegion(doc, 'r', 7 * SECOND)),
      (store) => store.undo(),
      (store) => store.load(twoClips),
      (store) => store.endAudition(),
    ];
    for (const end of ends) {
      for (const isLookedUp of [true, false]) {
        const store = staged(null);
        // Something for undo to take back: the region's place.
        store.edit((doc) => moveRegion(doc, 'r', 8 * SECOND));
        store.select('r');
        const request = ask(store);
        if (isLookedUp) {
          store.startAudition(request, true);
          expect(store.getSnapshot().playhead).toBe(8 * SECOND);
          store.edit((doc) => updateTrack(doc, 'v1', { off: true }));
          store.select('r');
          expect(store.getSnapshot().audition?.document).toBeTruthy();
          store.undo();
        }
        end(store);
        store.startAudition(request, true);
        expect(store.getSnapshot().audition, String(end)).toBeNull();
      }
    }
  });

  it('monitors the same document until the sequence, a highlight or what is known of a video changes', () => {
    const store = staged(null);
    const monitored = () => monitoredDocument(store.getSnapshot());
    const first = monitored();
    expect(first).not.toBe(store.getSnapshot().document);
    store.setPlayhead(SECOND);
    store.select('r');
    expect(monitored()).toBe(first);
    store.chooseTake('r-seg0', 'a');
    const chosen = monitored();
    expect(chosen).not.toBe(first);
    store.rememberMedia('a.mp4', SECOND, true);
    expect(monitored().clips).toHaveLength(chosen.clips.length + 1);
  });
});
