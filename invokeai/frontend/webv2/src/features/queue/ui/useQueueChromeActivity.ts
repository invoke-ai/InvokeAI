import type { TFunction } from 'i18next';

import {
  getQueueActivity,
  getQueueChipParts,
  type QueueActivity,
  type QueueChipPart,
} from '@features/queue/core/queueActivity';
import { useTranslation } from 'react-i18next';

import { useIsProcessorPaused, useQueueOpenCounts } from './queueDataStore';
import { useLoadingModelLabel, useQueueUi } from './QueueUiContext';

// One literal key per part, visible to search and key scans.
const formatPart = (t: TFunction, part: QueueChipPart, loadingModel: string | null): string => {
  switch (part.kind) {
    case 'finishing':
      return t('widgets.queue.chip.finishing', { count: part.count });
    case 'idle':
      return t('widgets.queue.chip.idle');
    case 'loading':
      return loadingModel
        ? t('widgets.queue.chip.loading', { model: loadingModel })
        : t('widgets.queue.chip.loadingUnnamed');
    case 'paused':
      return t('widgets.queue.chip.paused');
    case 'queued':
      return t('widgets.queue.chip.queued', { count: part.count });
    case 'reconnecting':
      return t('widgets.queue.chip.reconnecting');
    case 'running':
      return t('widgets.queue.chip.running', { count: part.count });
  }
};

export interface QueueChromeActivity {
  activity: QueueActivity;
  /** The chip's words, e.g. "2 running · 33 queued"; the top bar names its button with them too. */
  label: string;
  loadingModel: string | null;
  queued: number;
  running: number;
}

/** The top bar's, status chips' and peek's reading of the queue scope, counted as the lane counts it. */
export const useQueueChromeActivity = (): QueueChromeActivity => {
  const { t } = useTranslation();
  const { isConnected } = useQueueUi();
  const open = useQueueOpenCounts();
  const isPaused = useIsProcessorPaused();
  const loadingModel = useLoadingModelLabel();
  const activity = getQueueActivity({
    hasOpenWork: open.queued + open.running > 0,
    isConnected,
    isLoadingModels: loadingModel !== null,
    isPaused,
  });

  return {
    activity,
    label: getQueueChipParts(activity, open)
      .map((part) => formatPart(t, part, loadingModel))
      .join(' · '),
    loadingModel,
    ...open,
  };
};
