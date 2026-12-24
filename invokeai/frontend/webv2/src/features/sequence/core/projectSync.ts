import { createLogger } from '@platform/logging/logger';

import type { SequenceDocument } from './document';
import type { TimelineStore } from './timelineStore';

import { candidateArrivals } from './candidates';
import { parseSequenceDocument, withCandidates } from './document';
import { acceptedSegments } from './regions';
import { createEmptySequence } from './timelineStore';

/** One project's stored sequence. Bound to that project: a write lands there even after another becomes active. */
export interface SequenceProjectPort {
  /** The stored value, unparsed; undefined while the project has none. */
  read(): unknown;
  /**
   * The name of the workflow that keeps the project saved whole, where no document floor would keep older builds from
   * dropping a sequence; null when the sequence can be saved.
   */
  blockingWorkflow(): string | null;
  subscribe(listener: () => void): () => void;
  write(document: SequenceDocument): void;
}

/** A clip's source length in ticks, or null when its media cannot be measured. */
export type MeasureMedia = (videoName: string) => Promise<number | null>;

const log = createLogger({ area: 'sequence', namespace: 'persistence' });

const hasContent = (document: SequenceDocument): boolean => document.clips.length > 0 || document.regions.length > 0;

/**
 * Keeps a timeline store and its project's stored sequence in step. Construction loads what the project holds;
 * `start` writes the store's edits through the port and reloads when a server copy is applied to this tab (conflict
 * resolution, a load), which drops the undo history. A project without a sequence gets one only once it has a clip or
 * region, so opening the timeline never raises the project's document floor. A stored value that does not parse is
 * never written over.
 */
export const createTimelineProjectSync = (store: TimelineStore, port: SequenceProjectPort, measure: MeasureMedia) => {
  // What the project holds as far as this store knows: what it loaded or last wrote.
  let held: unknown;
  let blocker: string | null;
  // The store document that matches `held`; a different one is an edit to write.
  let synced: SequenceDocument | undefined;

  const accept = (value: unknown) => {
    const shown = store.getSnapshot().refusal ? undefined : synced;
    held = value;
    blocker = port.blockingWorkflow();
    if (blocker !== null) {
      store.refuse('wholeProject', blocker);
      synced = store.getSnapshot().document;
      return;
    }
    if (value === undefined) {
      synced = createEmptySequence();
      store.load(synced);
      return;
    }
    const parsed = parseSequenceDocument(value);
    const arrivals = parsed.ok && shown ? candidateArrivals(shown, parsed.document) : null;
    if (arrivals && shown) {
      // Run results only: the open timeline keeps its document, selection and undo history.
      const pendingEdit = store.getSnapshot().document !== shown;
      store.absorbCandidates(arrivals);
      // With an edit made while stopped, `synced` is the stored value as it now is, so `push` still writes the edit.
      synced = pendingEdit ? withCandidates(shown, arrivals) : store.getSnapshot().document;
      return;
    }
    if (!parsed.ok) {
      log.warn({ context: { issues: parsed.issues }, message: 'The stored sequence cannot be read by this build' });
      store.refuse('unreadable');
      synced = store.getSnapshot().document;
      return;
    }
    synced = parsed.document;
    store.load(synced);
    const known = store.getSnapshot().mediaTicks;
    const names = new Set([
      ...parsed.document.clips.map((clip) => clip.source.videoName),
      ...parsed.document.regions.flatMap(acceptedSegments).map((segment) => segment.videoName),
    ]);
    for (const name of names) {
      if (!Object.hasOwn(known, name)) {
        void measure(name).then((ticks) => {
          if (ticks !== null) {
            store.rememberMedia(name, ticks);
          }
        });
      }
    }
  };

  accept(port.read());

  return {
    start: (): (() => void) => {
      const pull = () => {
        const next = port.read();
        if (next !== held || port.blockingWorkflow() !== blocker) {
          accept(next);
        }
      };
      // The project may have changed between construction and start.
      pull();
      const stopPort = port.subscribe(pull);
      const push = () => {
        const { document, refusal } = store.getSnapshot();
        if (refusal || document === synced) {
          return;
        }
        synced = document;
        if (held === undefined && !hasContent(document)) {
          return;
        }
        held = document;
        port.write(document);
      };
      const stopStore = store.subscribe(push);
      // An edit made while stopped (a drop resolving while the widget was hidden) is written now.
      push();
      return () => {
        stopStore();
        stopPort();
      };
    },
  };
};
