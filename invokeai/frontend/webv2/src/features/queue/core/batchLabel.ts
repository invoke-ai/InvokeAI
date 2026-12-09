import type { QueueBatchSummary } from './lane';

import {
  extractGenerationMeta,
  NEGATIVE_PROMPT_NODE_PATH,
  POSITIVE_PROMPT_NODE_PATH,
  SEED_NODE_PATH,
} from './generationMeta';
import { shortenQueueLabel } from './itemLabels';

export type QueueBatchTitle = { kind: 'prompt' | 'workflow'; text: string } | { kind: 'none' };

export interface QueueBatchVarietyAxes {
  negativePrompts?: number;
  otherValues?: number;
  prompts?: number;
  seeds?: number;
}

export interface QueueBatchVariety {
  /** Null when the server did not record what the batch varies; show the total alone. */
  axes: QueueBatchVarietyAxes | null;
  runs: number;
  total: number;
}

export interface QueueBatchDescription {
  averageSeconds: number | null;
  error: { itemId: number; line: string } | null;
  progress: { done: number; total: number };
  remainingSeconds: number | null;
  title: QueueBatchTitle;
  variety: QueueBatchVariety;
}

const getTitle = ({ sampleFieldValues, workflowName }: QueueBatchSummary): QueueBatchTitle => {
  const workflow = shortenQueueLabel(workflowName ?? '');

  if (workflow) {
    return { kind: 'workflow', text: workflow };
  }

  const prompt = shortenQueueLabel(extractGenerationMeta({ fieldValues: sampleFieldValues }).positivePrompt ?? '');

  return prompt ? { kind: 'prompt', text: prompt } : { kind: 'none' };
};

const getAxis = (nodePath: string, fieldName: string): keyof QueueBatchVarietyAxes =>
  nodePath === POSITIVE_PROMPT_NODE_PATH
    ? 'prompts'
    : nodePath === NEGATIVE_PROMPT_NODE_PATH
      ? 'negativePrompts'
      : nodePath === SEED_NODE_PATH || fieldName === 'seed'
        ? 'seeds'
        : 'otherValues';

const getVariety = ({ counts, runs, variations }: QueueBatchSummary): QueueBatchVariety => {
  if (variations === null) {
    return { axes: null, runs, total: counts.total };
  }

  const axes: QueueBatchVarietyAxes = {};

  for (const { distinct, fieldName, nodePath } of variations) {
    const axis = getAxis(nodePath, fieldName);

    if (distinct > 1 && distinct > (axes[axis] ?? 0)) {
      axes[axis] = distinct;
    }
  }

  return { axes, runs, total: counts.total };
};

const getErrorLine = ({ firstError }: QueueBatchSummary): QueueBatchDescription['error'] => {
  if (!firstError) {
    return null;
  }

  const line = (firstError.errorMessage ?? '')
    .split('\n')
    .map((candidate) => candidate.trim())
    .find(Boolean);

  return { itemId: firstError.itemId, line: line ?? firstError.errorType ?? '' };
};

export const describeQueueBatch = (batch: QueueBatchSummary): QueueBatchDescription => {
  const { avgDurationSeconds, counts } = batch;
  const open = counts.pending + counts.waiting + counts.inProgress;

  return {
    averageSeconds: avgDurationSeconds,
    error: getErrorLine(batch),
    progress: { done: counts.completed + counts.failed + counts.canceled, total: counts.total },
    remainingSeconds:
      avgDurationSeconds === null || open === 0 ? null : (avgDurationSeconds * open) / Math.max(1, counts.inProgress),
    title: getTitle(batch),
    variety: getVariety(batch),
  };
};

/** The server's preview holds up to this many live results; its total also counts media deleted since. */
const RESULT_PREVIEW_CAP = 6;

/** What a "+N" after `shown` thumbnails stands for: within the cap, a missing preview was deleted, not left out. */
export const getMoreResultsCount = ({ refs, total }: QueueBatchSummary['resultPreview'], shown: number): number =>
  Math.max(0, (total <= RESULT_PREVIEW_CAP ? refs.length : total) - shown);
