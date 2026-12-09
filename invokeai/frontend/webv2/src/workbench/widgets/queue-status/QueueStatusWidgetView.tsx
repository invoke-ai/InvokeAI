import type { WidgetViewProps } from '@workbench/widgetContracts';

import { chakra } from '@chakra-ui/react';
import { getDeterminateProgressFraction } from '@features/queue/contracts';
import {
  loadQueuePeek,
  QueuePeekTooltip,
  useItemProgress,
  useQueueChromeActivity,
  useScopedRunningItemId,
} from '@features/queue/react';
import { StatusWidgetChip } from '@workbench/widget-frame';
import { CloudOffIcon, ListOrderedIcon, PauseIcon } from 'lucide-react';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

/** The tooltip mounts only while shown, so the peek's Now and Next reads wait for a hover. */
export const QueueStatusWidgetView = ({ presentation }: WidgetViewProps) =>
  presentation === 'tooltip' ? <QueuePeekTooltip /> : <QueueStatusChip />;

const QueueStatusChip = () => {
  const { t } = useTranslation();
  const { activity, label } = useQueueChromeActivity();
  const isRunning = activity === 'running' || activity === 'loading-model';
  // The scope's own running item: progress arrives for every item the account may watch.
  const percentage = useItemProgress(useScopedRunningItemId(isRunning))?.percentage;
  // Only while running: a paused or offline bar looks stalled.
  const progress = useMemo(
    () => (isRunning ? { value: getDeterminateProgressFraction(percentage) } : undefined),
    [isRunning, percentage]
  );

  // The status bar's tooltip shows the peek; pointing at the chip starts loading it.
  return (
    <chakra.span display="contents" onPointerOver={loadQueuePeek}>
      <StatusWidgetChip
        hiddenLabel={t('widgets.labels.queueStatus')}
        icon={activity === 'paused' ? PauseIcon : activity === 'offline' ? CloudOffIcon : ListOrderedIcon}
        progress={progress}
        tone={activity === 'offline' ? 'warning' : undefined}
      >
        {label}
      </StatusWidgetChip>
    </chakra.span>
  );
};
