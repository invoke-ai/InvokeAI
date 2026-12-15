import type { SegmentTarget } from '@features/sequence/core/document';
import type { SequenceProjectPort } from '@features/sequence/core/projectSync';
import type { SequenceRenderPort } from '@features/sequence/core/render';
import type { VideoWidgetValues } from '@features/video';

import { createContext, use } from 'react';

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

/** One segment's run: Video panel values with the region's prompt, frames and length. */
export interface SegmentRequest {
  target: SegmentTarget;
  values: VideoWidgetValues;
}

/** The Video panel and queue as region generation sees them; App supplies the active project's. */
export interface SequenceGenerationPort {
  /** The Video panel's values, synced with the model catalog; null while it has none or no model. */
  videoValues: VideoWidgetValues | null;
  /** Why the Video panel would refuse to run `values`; empty when it would run them. */
  validate(values: VideoWidgetValues): string[];
  /** Region runs still queued or running. */
  pending: readonly { queueItemId: string; segmentId: string }[];
  submit(requests: readonly SegmentRequest[]): void;
  /** `quiet` stops without the queue's own notice. */
  cancel(queueItemIds: readonly string[], quiet?: boolean): void;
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
