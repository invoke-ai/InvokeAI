import { createItemId } from '@platform/browser/randomUuid';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';

import type { candidateArrivals } from './candidates';
import type { EditError, EditResult } from './edits';

import { allSegments, type ClipFramesMode, type SequenceDocument, withCandidates } from './document';
import { monitorFrame, stagedTakes, takeDocument, type TakeRef, withStagedTakes } from './monitor';
import { spanItem } from './timelineGesture';
import { clampPps } from './timelineScale';

export type TimelineTool = 'select' | 'split' | 'range';

/** A stretch of one clip's or region's timeline time, picked with the range tool. */
export interface TimelineSpan {
  itemId: string;
  start: number;
  end: number;
}

/** A press that marks in to out, until it ends; `range` is what its release would set, null before it is a drag. */
export interface TimelineMarking {
  /** The handle it drags; null for a new range. */
  edge: 'start' | 'end' | null;
  range: { start: number; end: number } | null;
}

/** A take played alone in the monitor, accepted or not. */
export interface TimelineAudition extends TakeRef {
  /** What the monitor plays in place of the sequence; null while the take is looked up. */
  document: SequenceDocument | null;
  hasSound: boolean;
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
  /** Playback repeats in to out, or the whole content without it; view state, not saved. */
  loop: boolean;
  /** The selected clip, transition or region. */
  selectedId: string | null;
  collapsedTrackIds: readonly string[];
  tool: TimelineTool;
  /** The range tool's span; workspace state, so neither saved nor undone. */
  span: TimelineSpan | null;
  /** Null mid-press means the press was cancelled, so its handler must drop it. */
  marking: TimelineMarking | null;
  /** The take highlighted in the staging strip, by segment; workspace state, read through `highlightedTake`. */
  chosenTakes: Readonly<Record<string, string>>;
  /** Workspace state, so neither saved nor undone. */
  audition: TimelineAudition | null;
  snap: boolean;
  /** Pictures drawn in video clips; view state, not saved. */
  clipFrames: ClipFramesMode;
  /** The panel that edits the selected item is shown; view state, not saved. */
  inspector: boolean;
  /** Counts `load`s, so a draft typed before one is not committed onto the document it brought. */
  loads: number;
  /** The lanes' scrolled-into-view span in px from time zero, so clips draw pictures only where they can be seen. */
  viewport: { left: number; width: number };
  /** Off: a linked clip is moved, trimmed and deleted without its partner, which stays linked; a split still cuts both. */
  linkedSelection: boolean;
  preview: ClipPreview | null;
  /** Source lengths by video name, so trims stop at the end of the file; a name not yet resolved trims unbounded. */
  mediaTicks: Readonly<Record<string, number>>;
  /** Whether a video has sound, by name, once looked up for the monitor; null when it could not be played. */
  mediaSound: Readonly<Record<string, boolean | null>>;
  /**
   * Why the timeline shows and edits nothing, so nothing is written: the project holds a sequence this build cannot
   * read, or the project is saved whole (`wholeProject`), where no document floor keeps older builds from dropping one.
   */
  refusal: TimelineRefusal | null;
  /** The workflow that keeps the project saved whole, for a `wholeProject` refusal. */
  blockingWorkflow: string | null;
}

const HISTORY_LIMIT = 100;
/** How long after an edit another with its `coalesce` key still folds into it: a pause in typing starts a new step. */
const COALESCE_MS = 1000;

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

/** A drag that marks in to out goes on through an edit, a handle's with the other end as the edit left it. */
const keepMarking = ({ marking }: TimelineState, { format, inOut }: SequenceDocument): TimelineMarking | null => {
  if (!marking || !format || (marking.edge && !inOut)) {
    return null;
  }
  const { edge, range } = marking;
  return edge && range && inOut ? { edge, range: { ...inOut, [edge]: range[edge] } } : marking;
};

/** What of `doc` a take's preview stands on: where its item lies, and whether the take is there and accepted. */
const auditionBasis = (doc: SequenceDocument, { candidateId, itemId, segmentId }: TakeRef) => {
  const segment = allSegments(doc).find((candidate) => candidate.id === segmentId);
  const isThere = segment?.candidates.some((candidate) => candidate.id === candidateId);
  return JSON.stringify([spanItem(doc, itemId), segment?.acceptedCandidateId, isThere]);
};

/** A preview outlives an edit only while its take stays where it was; the sequence's sound under it follows the edit. */
const keepAudition = (state: TimelineState, document: SequenceDocument): TimelineAudition | null => {
  const { audition } = state;
  if (!audition || auditionBasis(state.document, audition) !== auditionBasis(document, audition)) {
    return null;
  }
  const shown = audition.document;
  if (!shown) {
    return audition;
  }
  const next = takeDocument(document, audition, audition.hasSound, state.mediaTicks);
  return next && JSON.stringify(next.clips[0]) === JSON.stringify(shown.clips[0])
    ? { ...audition, document: { ...next, inOut: shown.inOut } }
    : null;
};

type StagedInputs = Pick<TimelineState, 'chosenTakes' | 'mediaSound' | 'mediaTicks'>;
/** The last derivation per document: the player reads it several times a frame and reloads when it changes. */
const staged = new WeakMap<SequenceDocument, StagedInputs & { result: SequenceDocument }>();

/** What the monitor plays: the take being previewed, else the sequence with the highlighted takes in their places. */
export const monitoredDocument = (state: TimelineState): SequenceDocument => {
  const { audition, chosenTakes, document, mediaSound, mediaTicks } = state;
  if (audition?.document) {
    return audition.document;
  }
  const last = staged.get(document);
  if (last?.chosenTakes === chosenTakes && last.mediaSound === mediaSound && last.mediaTicks === mediaTicks) {
    return last.result;
  }
  const result = withStagedTakes(document, chosenTakes, mediaTicks, mediaSound);
  staged.set(document, { chosenTakes, mediaSound, mediaTicks, result });
  return result;
};

/** The take the monitor plays without it being part of the sequence: the one previewed, or a staged one on show. */
export const monitoredTake = (state: TimelineState): TakeRef | null => {
  const { audition, chosenTakes, document, mediaTicks, playhead } = state;
  if (audition?.document) {
    return audition;
  }
  const monitored = monitoredDocument(state);
  if (monitored === document) {
    return null;
  }
  const { picture } = monitorFrame(monitored, playhead, mediaTicks);
  return (
    (picture?.kind === 'video' &&
      stagedTakes(document, chosenTakes).find((take) => take.segmentId === picture.itemId)) ||
    null
  );
};

const keepSelection = (state: TimelineState, document: SequenceDocument) =>
  [...document.clips, ...document.transitions, ...document.regions].some((item) => item.id === state.selectedId)
    ? state.selectedId
    : null;

/** One sequence document with its edit history and view state; `load` swaps in another document and drops history. */
export const createTimelineStore = (document: SequenceDocument = createEmptySequence()) => {
  const store = createExternalStoreCore<TimelineState>({
    audition: null,
    chosenTakes: {},
    clipFrames: 'head',
    collapsedTrackIds: [],
    document,
    future: [],
    inspector: true,
    loads: 0,
    linkedSelection: true,
    loop: false,
    marking: null,
    mediaSound: {},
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
  // The last keyed edit, which the next with its key folds into while the document is still the one it made.
  let merging: { at: number; document: SequenceDocument; key: string } | null = null;
  const step = (from: 'past' | 'future') => {
    const state = store.getSnapshot();
    const target = state[from].at(-1);
    if (!target) {
      return;
    }
    const to = from === 'past' ? 'future' : 'past';
    patch({
      audition: keepAudition(state, target),
      document: target,
      marking: null,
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
    /**
     * Applies a core edit command; returns its error, leaving the document unchanged, when it refuses. Edits with the
     * same `coalesce` key in quick succession, with nothing else between them, are one undo step.
     */
    edit: (command: (document: SequenceDocument) => EditResult, coalesce?: string): EditError | null => {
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
      const now = Date.now();
      const folds =
        coalesce !== undefined &&
        merging?.key === coalesce &&
        merging.document === state.document &&
        now - merging.at < COALESCE_MS;
      merging = coalesce === undefined ? null : { at: now, document: result.document, key: coalesce };
      patch({
        audition: keepAudition(state, result.document),
        document: result.document,
        future: [],
        marking: keepMarking(state, result.document),
        past: folds ? state.past : [...state.past, state.document].slice(-HISTORY_LIMIT),
        preview: null,
        selectedId: keepSelection(state, result.document),
        span: keepSpan(state, result.document),
      });
      return null;
    },
    /**
     * Adds run results to every document in the history too, so neither undo nor redo drops them. The newest take is
     * highlighted, so that Play take plays what was just made; a preview under way plays on.
     */
    absorbCandidates: (arrivals: NonNullable<ReturnType<typeof candidateArrivals>>) => {
      const state = store.getSnapshot();
      const { document, future, past } = state;
      const add = (doc: SequenceDocument) => withCandidates(doc, arrivals);
      const next = add(document);
      // Nothing new (an echo of what is shown): no notification, so no write back to the project.
      if (next !== document) {
        const chosenTakes = { ...state.chosenTakes };
        for (const segment of allSegments(document)) {
          const known = new Set(segment.candidates.map((candidate) => candidate.id));
          const newest = arrivals
            .get(segment.id)
            ?.filter((candidate) => !known.has(candidate.id))
            .at(-1);
          if (newest) {
            chosenTakes[segment.id] = newest.id;
          }
        }
        patch({
          audition: keepAudition(state, next),
          chosenTakes,
          document: next,
          future: future.map(add),
          past: past.map(add),
        });
      }
    },
    load: (next: SequenceDocument) =>
      patch({
        audition: null,
        chosenTakes: {},
        document: next,
        future: [],
        loads: store.getSnapshot().loads + 1,
        marking: null,
        past: [],
        preview: null,
        refusal: null,
        // A pull from another tab keeps the selection, and the Video panel editing it, while the item is still there.
        selectedId: [...next.clips, ...next.regions, ...next.transitions].some(
          (item) => item.id === store.getSnapshot().selectedId
        )
          ? store.getSnapshot().selectedId
          : null,
        span: null,
      }),
    /** Shows nothing and refuses edits, for `refusal`, until a document loads. */
    refuse: (refusal: TimelineRefusal, blockingWorkflow: string | null = null) =>
      patch({
        audition: null,
        blockingWorkflow,
        chosenTakes: {},
        document: createEmptySequence(),
        future: [],
        marking: null,
        past: [],
        preview: null,
        refusal,
        selectedId: null,
        span: null,
      }),
    redo: () => step('future'),
    rememberMedia: (videoName: string, ticks: number, hasSound?: boolean) => {
      const { mediaSound, mediaTicks } = store.getSnapshot();
      patch({
        mediaSound: hasSound === undefined ? mediaSound : { ...mediaSound, [videoName]: hasSound },
        mediaTicks: { ...mediaTicks, [videoName]: ticks },
      });
    },
    /** The monitor leaves a staged take of this video out until `rememberMedia` reports its sound. */
    markUnplayable: (videoName: string) =>
      patch({ mediaSound: { ...store.getSnapshot().mediaSound, [videoName]: null } }),
    undo: () => step('past'),
    setLoop: (loop: boolean) => patch({ loop }),
    select: (selectedId: string | null) => {
      const { audition } = store.getSnapshot();
      patch({ audition: audition?.itemId === selectedId ? audition : null, selectedId });
    },
    chooseTake: (segmentId: string, candidateId: string) => {
      const { audition, chosenTakes } = store.getSnapshot();
      patch({
        audition: audition?.candidateId === candidateId ? audition : null,
        chosenTakes: { ...chosenTakes, [segmentId]: candidateId },
      });
    },
    /**
     * Asks for a take's preview; `startAudition` plays it once the take is looked up, unless anything that ends a
     * preview came first. Null when the take is already previewed: it starts over at once.
     */
    requestAudition: (take: TakeRef): TimelineAudition | null => {
      const { audition } = store.getSnapshot();
      patch({ audition: null });
      if (audition?.document?.inOut && audition.candidateId === take.candidateId) {
        patch({ audition: { ...audition }, playhead: audition.document.inOut.start });
        return null;
      }
      const request = { ...take, document: null, hasSound: false };
      patch({ audition: request });
      return request;
    },
    /** Plays the take from its start; its length is in `mediaTicks`. */
    startAudition: (request: TimelineAudition, hasSound: boolean) => {
      const { audition, document, mediaTicks, playhead } = store.getSnapshot();
      if (audition === request) {
        const take = takeDocument(document, request, hasSound, mediaTicks);
        patch({ audition: take && { ...request, document: take, hasSound }, playhead: take?.inOut?.start ?? playhead });
      }
    },
    endAudition: () => patch({ audition: null }),
    setLinkedSelection: (linkedSelection: boolean) => patch({ linkedSelection }),
    setMarking: (marking: TimelineMarking | null) => patch({ marking }),
    /** `isPlayback` when the player moves it: only the user's own seek gives up a preview still being looked up. */
    setPlayhead: (ticks: number, isPlayback = false) => {
      const { audition } = store.getSnapshot();
      const playhead = Math.max(0, Math.round(ticks));
      const extent = audition?.document?.inOut;
      const isLeft = extent ? playhead < extent.start || playhead >= extent.end : !isPlayback;
      patch({ audition: isLeft ? null : audition, playhead });
    },
    setPps: (pps: number) => patch({ pps: clampPps(pps) }),
    setPreview: (preview: ClipPreview | null) => patch({ preview }),
    setClipFrames: (clipFrames: ClipFramesMode) => patch({ clipFrames }),
    setInspector: (inspector: boolean) => patch({ inspector }),
    setSnap: (snap: boolean) => patch({ snap }),
    setSpan: (span: TimelineSpan | null) => patch({ span }),
    setTool: (tool: TimelineTool) => patch({ marking: null, span: null, tool }),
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
