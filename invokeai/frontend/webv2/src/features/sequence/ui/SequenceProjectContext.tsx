import type { SegmentTarget } from '@features/sequence/core/document';
import type { SequenceProjectPort } from '@features/sequence/core/projectSync';
import type { SequenceRenderPort } from '@features/sequence/core/render';
import type { syncVideoWidgetValuesWithModels, VideoRegionBinding, VideoWidgetValues } from '@features/video';

import { createContext, use, useCallback, useSyncExternalStore } from 'react';

const SequenceProjectContext = createContext<SequenceProjectPort | null>(null);

/** App supplies the active project's port; a new port (another project) remounts the timeline on it. */
export const SequenceProjectProvider = SequenceProjectContext.Provider;

export const useSequenceProject = (): SequenceProjectPort => {
  const port = use(SequenceProjectContext);
  if (!port) {
    throw new Error('The timeline needs an App-composed SequenceProjectProvider.');
  }
  return port;
};

const SequenceRenderContext = createContext<SequenceRenderPort | null>(null);

export const SequenceRenderProvider = SequenceRenderContext.Provider;

export const useSequenceRender = (): SequenceRenderPort => {
  const port = use(SequenceRenderContext);
  if (!port) {
    throw new Error('Rendering needs an App-composed SequenceRenderProvider.');
  }
  return port;
};

/** One segment's run: the region's Video panel values with its frames and length. */
export interface SegmentRequest {
  target: SegmentTarget;
  values: VideoWidgetValues;
}

/** A region run as the queue shows it: waiting to start, or running with its latest message and preview, if any yet. */
export interface RunProgress {
  /** 0 to 1, or null while the run cannot say (loading a model, decoding). */
  fraction: number | null;
  waiting: boolean;
  message: string | null;
  image: { dataUrl: string; height: number; width: number } | null;
}

export interface RunProgressSource {
  get(queueItemId: string): RunProgress | undefined;
  subscribeKey(queueItemId: string, listener: () => void): () => void;
}

/** The model catalog the Video panel's values are synced with. */
export type VideoModelCatalog = Parameters<typeof syncVideoWidgetValuesWithModels>[1];

/** The Video panel and queue as region generation sees them; App supplies the active project's. */
export interface SequenceGenerationPort {
  /** The Video panel's own values (a new run's), synced with the model catalog; null while it has none or no model. */
  videoValues: VideoWidgetValues | null;
  /** The installed models, once loaded. */
  models: VideoModelCatalog | undefined;
  /** Hands the Video panel the selected region to edit, or null to give it back its own values. */
  bindPanel(binding: VideoRegionBinding | null): void;
  /** The Video panel's values now, for a run to read as it starts: `videoValues` trails typing while it renders. */
  readVideoValues(): VideoWidgetValues | null;
  /** Why the Video panel would refuse to run `values`; empty when it would run them. */
  validate(values: VideoWidgetValues): string[];
  /** Region runs still queued or running. */
  pending: readonly { queueItemId: string; segmentId: string }[];
  /** `prepend` queues them ahead of the user's other pending work (Invoke Front). */
  submit(requests: readonly SegmentRequest[], prepend?: boolean): void;
  /** `quiet` stops without the queue's own notice. */
  cancel(queueItemIds: readonly string[], quiet?: boolean): void;
  /** Each queued run's progress by queue item id; a run without any yet has none. */
  runProgress: RunProgressSource;
  /** Makes the main Invoke (on the Video route) run `claim` instead of the panel, until the returned release. */
  claimInvoke(claim: {
    description: string;
    unavailableReason: string | undefined;
    run: (prepend: boolean) => Promise<void>;
  }): () => void;
}

const SequenceGenerationContext = createContext<SequenceGenerationPort | null>(null);

export const SequenceGenerationProvider = SequenceGenerationContext.Provider;

export const useSequenceGeneration = (): SequenceGenerationPort => {
  const port = use(SequenceGenerationContext);
  if (!port) {
    throw new Error('Region generation needs an App-composed SequenceGenerationProvider.');
  }
  return port;
};

const unsubscribed = () => {};

/** One run's progress, null for none; follows that run alone, so progress re-renders only what shows it. */
export const useRunProgress = (queueItemId: string | null): RunProgress | null => {
  const source = useSequenceGeneration().runProgress;
  const subscribe = useCallback(
    (listener: () => void) => (queueItemId === null ? unsubscribed : source.subscribeKey(queueItemId, listener)),
    [queueItemId, source]
  );
  const read = useCallback(
    () => (queueItemId === null ? null : (source.get(queueItemId) ?? null)),
    [queueItemId, source]
  );
  return useSyncExternalStore(subscribe, read, read);
};

/**
 * Which of a segment's runs to show (the queue lists the newest first): one that is running, else the oldest, which
 * starts next.
 */
export const useShownRun = (queueItemIds: readonly string[]): string | null => {
  const source = useSequenceGeneration().runProgress;
  const key = queueItemIds.join('\n');
  const subscribe = useCallback(
    (listener: () => void) => {
      const offs = (key ? key.split('\n') : []).map((id) => source.subscribeKey(id, listener));
      return () => offs.forEach((off) => off());
    },
    [key, source]
  );
  const read = useCallback(() => {
    const ids = key ? key.split('\n') : [];
    return ids.find((id) => source.get(id)?.waiting === false) ?? ids.at(-1) ?? null;
  }, [key, source]);
  return useSyncExternalStore(subscribe, read, read);
};
