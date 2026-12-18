import { createItemId } from '@platform/browser/randomUuid';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';

import type { SequenceDocument } from './document';
import type { EditError, EditResult } from './edits';

import { clampPps } from './timelineScale';

export type TimelineTool = 'select' | 'split';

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
  selectedClipId: string | null;
  collapsedTrackIds: readonly string[];
  tool: TimelineTool;
  snap: boolean;
  linkedSelection: boolean;
  preview: ClipPreview | null;
  /**
   * Source lengths of media placed in this session, by video name, so trims stop at the end of the file.
   * shortcut: the document does not record source length, so clips loaded from elsewhere trim unbounded until it does.
   */
  mediaTicks: Readonly<Record<string, number>>;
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

const keepSelection = (state: TimelineState, document: SequenceDocument) =>
  document.clips.some((clip) => clip.id === state.selectedClipId) ? state.selectedClipId : null;

/** One sequence document with its edit history and view state; `load` swaps in another document and drops history. */
export const createTimelineStore = (document: SequenceDocument = createEmptySequence()) => {
  const store = createExternalStoreCore<TimelineState>({
    collapsedTrackIds: [],
    document,
    future: [],
    linkedSelection: true,
    mediaTicks: {},
    past: [],
    playhead: 0,
    pps: 40,
    preview: null,
    selectedClipId: null,
    snap: true,
    tool: 'select',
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
      selectedClipId: keepSelection(state, target),
    });
  };

  return {
    getSnapshot: store.getSnapshot,
    subscribe: store.subscribe,
    /** Applies a core edit command; returns its error, leaving the document unchanged, when it refuses. */
    edit: (command: (document: SequenceDocument) => EditResult): EditError | null => {
      const state = store.getSnapshot();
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
        selectedClipId: keepSelection(state, result.document),
      });
      return null;
    },
    load: (next: SequenceDocument) =>
      patch({ document: next, future: [], past: [], preview: null, selectedClipId: null }),
    redo: () => step('future'),
    rememberMedia: (videoName: string, ticks: number) =>
      patch({ mediaTicks: { ...store.getSnapshot().mediaTicks, [videoName]: ticks } }),
    undo: () => step('past'),
    select: (selectedClipId: string | null) => patch({ selectedClipId }),
    setLinkedSelection: (linkedSelection: boolean) => patch({ linkedSelection }),
    setPlayhead: (ticks: number) => patch({ playhead: Math.max(0, Math.round(ticks)) }),
    setPps: (pps: number) => patch({ pps: clampPps(pps) }),
    setPreview: (preview: ClipPreview | null) => patch({ preview }),
    setSnap: (snap: boolean) => patch({ snap }),
    setTool: (tool: TimelineTool) => patch({ tool }),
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
