/**
 * Reference-counted engine leases. The engine leased last keeps everything, however long its canvas is hidden. Other idle
 * engines give up their pixels once another canvas opens and are disposed after a grace period. One engine is prepared
 * ahead of its first lease; it holds no pixels. Closing the project disposes its engine, and closing the Workbench
 * retires it.
 */

import type {
  CanvasDocumentContractV3,
  CanvasEngine as PublicCanvasEngine,
  ToolId,
} from '@workbench/canvas-engine/api';
import type { LiveCanvasEngines } from '@workbench/projects/projectAssets';

import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { getDocumentLeaves, resetMaskFillColors } from '@workbench/canvas-engine/api';

import type { createCanvasEngine, CanvasEngine, CanvasEngineOptions } from './createCanvasEngine';

export type EngineDeps = Omit<CanvasEngineOptions, 'droppedHistorySteps' | 'projectId'> & {
  /** Identifies the Workbench: a released engine is replaced rather than reused by the next one. */
  liveEngines?: LiveCanvasEngines;
};

export const DEFAULT_GRACE_PERIOD_MS = 30_000;

const MAX_CARRIES = 32;

interface EngineCarry {
  activeTool: ToolId;
  bookmarkedLayerId: string | null;
  droppedHistorySteps: number;
}

export const isBlankCanvasDocument = (document: CanvasDocumentContractV3 | null): boolean =>
  getDocumentLeaves(document).every((layer) => layer.type === 'inpaint_mask' && layer.mask.bitmap === null);

/** A selected empty mask opens on View, so a first stroke never paints the mask by surprise. */
const initialTool = (carry: EngineCarry | undefined, document: CanvasDocumentContractV3 | null): ToolId =>
  carry?.activeTool ?? (isBlankCanvasDocument(document) && !document?.selectedLayerId ? 'brush' : 'view');

export interface RegistryTimers {
  setTimeout(handler: () => void, ms: number): number;
  clearTimeout(handle: number): void;
}

export interface EngineRegistry {
  disposeAll(): void;
  getOrCreateEngine(projectId: string, deps: EngineDeps, createEngine: typeof createCanvasEngine): CanvasEngine;
  /** A prepared engine stays out of it until a canvas opens: until then edits go straight to the project. */
  getEngine(projectId: string): CanvasEngine | undefined;
  /** The engine `getOrCreateEngine` would reuse, without a lease. */
  peekEngine(projectId: string, liveEngines: LiveCanvasEngines | undefined): CanvasEngine | undefined;
  /** Has an idle engine ready for `peekEngine` to find, creating one unless the project has it. */
  prepareEngine(projectId: string, deps: EngineDeps, createEngine: typeof createCanvasEngine): void;
  releaseEngine(projectId: string): void;
}

interface RegistryEntry {
  engine: CanvasEngine;
  liveEngines: LiveCanvasEngines | undefined;
  disconnect: () => void;
  refCount: number;
  disposeHandle: number | null;
  generation: number;
  cooldown: Promise<'cooled' | 'dirty'> | null;
  /** Set until a prepared engine's first lease, which picks the opening tool. */
  unopened: { carry: EngineCarry | undefined } | null;
}

const defaultTimers: RegistryTimers = {
  clearTimeout: (handle) => globalThis.clearTimeout(handle),
  setTimeout: (handler, ms) => globalThis.setTimeout(handler, ms),
};

export const createEngineRegistry = (
  options: {
    gracePeriodMs?: number;
    timers?: RegistryTimers;
  } = {}
): EngineRegistry => {
  const gracePeriodMs = options.gracePeriodMs ?? DEFAULT_GRACE_PERIOD_MS;
  const timers = options.timers ?? defaultTimers;
  const entries = new Map<string, RegistryEntry>();
  const carries = new Map<string, EngineCarry>();
  let latest: RegistryEntry | null = null;

  const keepCarry = (projectId: string, { engine, unopened }: RegistryEntry): void => {
    if (unopened) {
      if (unopened.carry) {
        carries.set(projectId, unopened.carry);
      }
      return;
    }
    const { dropped = 0, evicted, future, past } = engine.history.getEntries();
    const activeTool = engine.interaction.get('activeTool');
    carries.delete(projectId);
    carries.set(projectId, {
      // Select Object's operation ended with the engine; Transform would open an edit session nobody asked for.
      activeTool: activeTool === 'sam' || activeTool === 'transform' ? 'view' : activeTool,
      bookmarkedLayerId: engine.interaction.get('layerQuickSwitch').bookmarkedLayerId,
      droppedHistorySteps: past.length + future.length + evicted + dropped,
    });
    if (carries.size > MAX_CARRIES) {
      carries.delete(carries.keys().next().value!);
    }
  };

  const cancelDisposal = (entry: RegistryEntry): void => {
    if (entry.disposeHandle !== null) {
      timers.clearTimeout(entry.disposeHandle);
      entry.disposeHandle = null;
    }
  };

  const discard = (projectId: string, entry: RegistryEntry): void => {
    entries.delete(projectId);
    latest = latest === entry ? null : latest;
    cancelDisposal(entry);
    keepCarry(projectId, entry);
    entry.disconnect();
    entry.engine.lifecycle.dispose();
  };

  /** Once its pixels are persisted; an engine leased again by then is no longer cool and ignores it. */
  const releasePixels = (entry: RegistryEntry): void => {
    void entry.cooldown?.then(() => entry.engine.lifecycle.releaseReconstructible());
  };

  const isIdleSince = (projectId: string, entry: RegistryEntry, generation: number): boolean =>
    entry.refCount === 0 && entry.generation === generation && entries.get(projectId) === entry;

  const scheduleGrace = (projectId: string, entry: RegistryEntry): void => {
    if (entry.disposeHandle !== null) {
      return;
    }
    const { generation } = entry;
    entry.disposeHandle = timers.setTimeout(() => {
      entry.disposeHandle = null;
      void entry.cooldown?.then((result) => {
        if (!isIdleSince(projectId, entry, generation)) {
          return;
        }
        if (result === 'dirty') {
          coolDown(projectId, entry);
        } else if (entry !== latest) {
          discard(projectId, entry);
        }
      });
    }, gracePeriodMs);
  };

  /** Pixels go once another canvas is open, the rest after a grace period. */
  const retire = (projectId: string, entry: RegistryEntry): void => {
    if ([...entries.values()].some(({ refCount }) => refCount > 0)) {
      releasePixels(entry);
    }
    scheduleGrace(projectId, entry);
  };

  /** Starts an idle spell, or retries one whose pixels could not be persisted. */
  const coolDown = (projectId: string, entry: RegistryEntry): void => {
    cancelDisposal(entry);
    entry.generation += 1;
    const { generation } = entry;
    entry.cooldown = entry.engine.lifecycle.beginCooldown();
    if (entry !== latest && !entry.unopened) {
      retire(projectId, entry);
    }
    void entry.cooldown.then((result) => {
      if (result === 'dirty' && isIdleSince(projectId, entry, generation)) {
        scheduleGrace(projectId, entry);
      }
    });
  };

  const discardUnopened = (): void => {
    for (const [projectId, entry] of entries) {
      if (entry.unopened) {
        discard(projectId, entry);
      }
    }
  };

  const makeLatest = (leased: RegistryEntry): void => {
    latest = leased;
    discardUnopened();
    for (const [projectId, entry] of entries) {
      if (entry !== leased && entry.refCount === 0) {
        retire(projectId, entry);
      }
    }
  };

  const addEntry = (
    projectId: string,
    { liveEngines, ...deps }: EngineDeps,
    createEngine: typeof createCanvasEngine
  ): { carry: EngineCarry | undefined; entry: RegistryEntry } => {
    const carry = carries.get(projectId);
    carries.delete(projectId);
    const engine = createEngine({ projectId, ...deps, droppedHistorySteps: carry?.droppedHistorySteps ?? 0 });
    engine.tools.setTool(initialTool(carry, engine.document.getDocument()));
    if (carry?.bookmarkedLayerId) {
      engine.interaction.set('layerQuickSwitch', {
        bookmarkedLayerId: carry.bookmarkedLayerId,
        previousLayerId: null,
      });
    }
    const unregister =
      liveEngines?.register(projectId, {
        commitFrame: (from, to, label) =>
          entry.unopened === null &&
          engine.layers.commitStructural(
            label,
            { bbox: to, type: 'setCanvasBbox' },
            { bbox: from, type: 'setCanvasBbox' }
          ).status === 'committed',
        // Document pushes cannot wait on an edit the user may never finish.
        flushPendingPixels: () => engine.lifecycle.flushPendingUploads({ waitForHeldPixels: false }),
        heldAssets: () => engine.history.getHeldAssetRefs(),
        subscribe: (listener) => engine.interaction.subscribe('historyEpoch', listener),
        workbenchClosed: () => {
          latest = latest === entry ? null : latest;
          if (entry.refCount === 0) {
            retire(projectId, entry);
          }
        },
      }) ?? (() => undefined);
    const unsubscribe = deps.mutationPort.subscribe(() => {
      if (entry.refCount === 0 && deps.mutationPort.getCanvasState() === null) {
        discard(projectId, entry);
      }
    });
    const entry: RegistryEntry = {
      cooldown: null,
      disconnect: () => {
        unsubscribe();
        unregister();
      },
      disposeHandle: null,
      engine,
      generation: 0,
      liveEngines,
      refCount: 0,
      unopened: null,
    };
    entries.set(projectId, entry);
    return { carry, entry };
  };

  return {
    disposeAll: () => {
      const ownedEntries = [...entries.values()];
      let firstError: unknown;

      entries.clear();
      latest = null;
      carries.clear();
      for (const entry of ownedEntries) {
        cancelDisposal(entry);
        entry.disconnect();
        try {
          entry.engine.lifecycle.dispose();
        } catch (error) {
          firstError ??= error;
        }
      }

      if (firstError !== undefined) {
        throw new Error(firstError instanceof Error ? firstError.message : 'A canvas engine failed to dispose.', {
          cause: firstError,
        });
      }
    },
    getEngine: (projectId) => {
      const entry = entries.get(projectId);
      return entry?.unopened ? undefined : entry?.engine;
    },
    getOrCreateEngine: (projectId, deps, createEngine) => {
      const existing = entries.get(projectId);
      if (existing && existing.liveEngines !== deps.liveEngines && existing.refCount > 0) {
        // Its edits and held media belong to the Workbench still using it; sharing it would cross that boundary.
        throw new Error(`The canvas engine for project ${projectId} is still in use by another Workbench.`);
      }
      if (existing && existing.liveEngines === deps.liveEngines) {
        cancelDisposal(existing);
        existing.generation += 1;
        existing.refCount += 1;
        existing.engine.lifecycle.activate();
        existing.cooldown = null;
        if (existing.unopened) {
          existing.engine.tools.setTool(initialTool(existing.unopened.carry, existing.engine.document.getDocument()));
          existing.unopened = null;
        }
        makeLatest(existing);
        return existing.engine;
      }
      if (existing) {
        // A released engine still writes through the Workbench that created it; a new Workbench gets its own.
        discard(projectId, existing);
      }
      const { entry } = addEntry(projectId, deps, createEngine);
      entry.refCount = 1;
      makeLatest(entry);
      return entry.engine;
    },
    peekEngine: (projectId, liveEngines) => {
      const entry = entries.get(projectId);
      return entry?.liveEngines === liveEngines ? entry?.engine : undefined;
    },
    prepareEngine: (projectId, deps, createEngine) => {
      const existing = entries.get(projectId);
      if (existing && (existing.refCount > 0 || existing.liveEngines === deps.liveEngines)) {
        return;
      }
      if (existing) {
        discard(projectId, existing);
      }
      discardUnopened();
      const { carry, entry } = addEntry(projectId, deps, createEngine);
      entry.unopened = { carry };
      coolDown(projectId, entry);
    },
    releaseEngine: (projectId) => {
      const entry = entries.get(projectId);
      if (!entry || entry.refCount === 0) {
        return;
      }
      entry.refCount -= 1;
      if (entry.refCount > 0) {
        return;
      }
      if (entry.engine.document.getDocument()) {
        coolDown(projectId, entry);
      } else {
        discard(projectId, entry);
      }
    },
  };
};

const defaultRegistry = createEngineRegistry();

registerAccountOwnedResource({
  clear: defaultRegistry.disposeAll,
  name: 'canvas-engine-registry',
});
registerAccountOwnedResource({ clear: resetMaskFillColors, name: 'canvas-mask-fill-colors' });

export const getOrCreateEngine = defaultRegistry.getOrCreateEngine;
export const peekEngine = defaultRegistry.peekEngine;
export const prepareEngine = defaultRegistry.prepareEngine;
export const releaseEngine = defaultRegistry.releaseEngine;

/** Queries the default registry without constructing an engine or acquiring a lease. */
export const getCanvasEngine = (projectId: string): PublicCanvasEngine | undefined =>
  defaultRegistry.getEngine(projectId);
