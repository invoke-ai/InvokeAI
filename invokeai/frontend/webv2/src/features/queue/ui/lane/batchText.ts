import type { QueueBatchDescription, QueueBatchVariety } from '@features/queue/core/batchLabel';
import type { QueueBatchSummary } from '@features/queue/core/lane';
import type { TFunction } from 'i18next';

import { isUtilityQueueItemOrigin } from '@features/queue/data/events';

export const getBatchTitle = (t: TFunction, { title }: QueueBatchDescription): string =>
  title.kind === 'none' ? t('widgets.queue.lane.untitled') : title.text;

export const formatBatchVariety = (t: TFunction, { axes }: QueueBatchVariety): string | null => {
  if (!axes) {
    return null;
  }

  const parts = [
    axes.prompts ? t('widgets.queue.lane.variety.prompts', { count: axes.prompts }) : null,
    axes.negativePrompts ? t('widgets.queue.lane.variety.negativePrompts', { count: axes.negativePrompts }) : null,
    axes.seeds ? t('widgets.queue.lane.variety.seeds', { count: axes.seeds }) : null,
    axes.otherValues ? t('widgets.queue.lane.variety.values', { count: axes.otherValues }) : null,
  ].filter((part) => part !== null);

  return parts.length > 0 ? parts.join(' × ') : null;
};

export const formatBatchSize = (t: TFunction, description: QueueBatchDescription): string | null => {
  const { title, variety } = description;

  if (title.kind === 'workflow') {
    return t('widgets.queue.lane.workflow');
  }

  if (variety.axes?.prompts) {
    return t('widgets.queue.lane.variety.prompts', { count: variety.axes.prompts });
  }

  return variety.total > 1 ? t('widgets.queue.lane.times', { count: variety.total }) : null;
};

export const getOwnerName = (t: TFunction, batch: QueueBatchSummary, viewerUserId: string | null): string =>
  batch.userId === viewerUserId
    ? t('widgets.queue.lane.owner.you')
    : batch.userDisplayName || batch.userEmail || t('widgets.queue.lane.owner.unknown');

export const hasFailedOutright = ({ counts }: QueueBatchSummary): boolean =>
  counts.failed > 0 && counts.completed === 0;

/** Retries clone a root session, so utility work, which its caller awaits, has nothing to retry into. */
export const canRetryBatch = (batch: QueueBatchSummary): boolean => !isUtilityQueueItemOrigin(batch.origin);
