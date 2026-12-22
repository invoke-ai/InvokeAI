import { createItemId } from '@platform/browser/randomUuid';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';

import type { candidateArrivals } from './candidates';
import type { EditError, EditResult } from './edits';

import { type ClipFramesMode, type SequenceDocument, withCandidates } from './document';
import { spanItem } from './timelineGesture';
import { clampPps } from './timelineScale';

export type TimelineTool = 'select' | 'split' | 'range';

/** A stretch of one clip's or region's timeline time, picked with the range tool. */
export interface TimelineSpan {
  itemId: string;
  start: number;
  end: number;
}
export type TimelineRefusal = 'unreadable' | 'wholeProject';

/** Where a clip being dragged or trimmed would land; drawn in place of the clip until the gesture commits. */
export interface ClipPreview {
  clipId: string;
  delta: number;
  edge: 'move' | 'in' | 'out';
  trackId: string;
}

export interface TimelineState {
  document: SequenceDocument;
  past: readonly SequenceDocument[];
  future: readonly SequenceDocument[];
  pps: number;
  playhead: number;
  /** The selected clip, transition or region. */
  selectedId: string | null;
  collapsedTrackIds: readonly string[];
  tool: TimelineTool;
  /** The range tool's span; workspace state, so neither saved nor undone. */
  span: TimelineSpan | null;
  snap: boolean;
  /** Pictures drawn in video clips; view state, not saved. */
  clipFrames: ClipFramesMode;
  /** The lanes' scrolled-into-view span in px from time zero, so clips draw pictures only where they can be seen. */
  viewport: { left: number; width: number };
  linkedSelection: boolean;
  preview: ClipPreview | null;
  /** Source lengths by video name, so trims stop at the end of the file; a name not yet resolved trims unbounded. */
  mediaTicks: Readonly<Record<string, number>>;
  /**
   * Why the timeline shows and edits nothing, so nothing is written: the project holds a sequence this build cannot
   * read, or the project is saved whole (`wholeProject`), where no document floor keeps older builds from dropping one.
   */
  refusal: TimelineRefusal | null;
  /** The workflow that keeps the project saved whole, for a `wholeProject` refusal. */
  blockingWorkflow: string | null;
}

const HISTORY_LIMIT = 100;

export const createEmptySequence = (): SequenceDocument => ({
  clips: [],
  format: null,
  id: createItemId('sequence'),
  inOut: null,
  regions: [],
  schemaVersion: 1,
  tracks: [
    { id: createItemId('track'), kind: 'video', locked: false, name: 'V1', off: false, solo: false },
    { id: createItemId('track'), kind: 'audio', locked: false, name: 'A1', off: false, solo: false },
  ],
  transitions: [],
});

/** A span outlives an edit only while its clip or region still holds it. */
const keepSpan = (state: TimelineState, document: SequenceDocument) => {
  const { span } = state;
  const item = span && spanItem(document, span.itemId);
  return item && span && item.start <= span.start && span.end <= item.end ? span : null;
};

const keepSelection = (state: TimelineState, document: SequenceDocument) =>
  [...document.clips, ...document.transitions, ...document.regions].some((item) => item.id === state.selectedId)
    ? state.selectedId
    : null;

/** One sequence document with its edit history and view state; `load` swaps in another document and drops history. */
export const createTimelineStore = (document: SequenceDocument = createEmptySequence()) => {
  const store = createExternalStoreCore<TimelineState>({
    clipFrames: 'head',
    collapsedTrackIds: [],
    document,
    future: [],
    linkedSelection: true,
    mediaTicks: {},
    past: [],
    playhead: 0,
    pps: 40,
    preview: null,
    selectedId: null,
    snap: true,
    span: null,
    tool: 'select',
    refusal: null,
    viewport: { left: 0, width: 0 },
    blockingWorkflow: null,
  });
  const patch = store.patchSnapshot;
  const step = (from: 'past' | 'future') => {
    const state = store.getSnapshot();
    const target = state[from].at(-1);
    if (!target) {
      return;
    }
    const to = from === 'past' ? 'future' : 'past';
    patch({
      document: target,
      [from]: state[from].slice(0, -1),
      [to]: [...state[to], state.document].slice(-HISTORY_LIMIT),
      preview: null,
      selectedId: keepSelection(state, target),
      span: keepSpan(state, target),
    });
  };

  return {
    getSnapshot: store.getSnapshot,
    subscribe: store.subscribe,
    /** Applies a core edit command; returns its error, leaving the document unchanged, when it refuses. */
    edit: (command: (document: SequenceDocument) => EditResult): EditError | null => {
      const state = store.getSnapshot();
      if (state.refusal) {
        return null;
      }
      const result = command(state.document);
      if (!result.ok) {
        patch({ preview: null });
        return result.error;
      }
      // A command that changes nothing (a flag set to its current value) leaves history alone.
      if (JSON.stringify(result.document) === JSON.stringify(state.document)) {
        patch({ preview: null });
        return null;
      }
      patch({
        document: result.document,
        future: [],
        past: [...state.past, state.document].slice(-HISTORY_LIMIT),
        preview: null,
        selectedId: keepSelection(state, result.document),
        span: keepSpan(state, result.document),
      });
      return null;
    },
    /** Adds run results to every document in the history too, so neither undo nor redo drops them. */
    absorbCandidates: (arrivals: NonNullable<ReturnType<typeof candidateArrivals>>) => {
      const { document, future, past } = store.getSnapshot();
      const add = (doc: SequenceDocument) => withCandidates(doc, arrivals);
      const next = add(document);
      // Nothing new (an echo of what is shown): no notification, so no write back to the project.
      if (next !== document) {
        patch({ document: next, future: future.map(add), past: past.map(add) });
      }
    },
    load: (next: SequenceDocument) =>
      patch({ document: next, future: [], past: [], preview: null, refusal: null, selectedId: null, span: null }),
    /** Shows nothing and refuses edits, for `refusal`, until a document loads. */
    refuse: (refusal: TimelineRefusal, blockingWorkflow: string | null = null) =>
      patch({
        blockingWorkflow,
        document: createEmptySequence(),
        future: [],
        past: [],
        preview: null,
        refusal,
        selectedId: null,
        span: null,
      }),
    redo: () => step('future'),
    rememberMedia: (videoName: string, ticks: number) =>
      patch({ mediaTicks: { ...store.getSnapshot().mediaTicks, [videoName]: ticks } }),
    undo: () => step('past'),
    select: (selectedId: string | null) => patch({ selectedId }),
    setLinkedSelection: (linkedSelection: boolean) => patch({ linkedSelection }),
    setPlayhead: (ticks: number) => patch({ playhead: Math.max(0, Math.round(ticks)) }),
    setPps: (pps: number) => patch({ pps: clampPps(pps) }),
    setPreview: (preview: ClipPreview | null) => patch({ preview }),
    setClipFrames: (clipFrames: ClipFramesMode) => patch({ clipFrames }),
    setSnap: (snap: boolean) => patch({ snap }),
    setSpan: (span: TimelineSpan | null) => patch({ span }),
    setTool: (tool: TimelineTool) => patch({ span: null, tool }),
    setViewport: (left: number, width: number) => patch({ viewport: { left, width } }),
    toggleCollapsed: (trackId: string) => {
      const { collapsedTrackIds } = store.getSnapshot();
      patch({
        collapsedTrackIds: collapsedTrackIds.includes(trackId)
          ? collapsedTrackIds.filter((id) => id !== trackId)
          : [...collapsedTrackIds, trackId],
      });
    },
  };
};

export type TimelineStore = ReturnType<typeof createTimelineStore>;
