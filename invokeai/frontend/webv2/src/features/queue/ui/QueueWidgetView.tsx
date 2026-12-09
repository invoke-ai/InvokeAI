import type { QueueActivity } from '@features/queue/core/queueActivity';

import { StatusWidgetChip } from '@platform/ui/StatusWidgetChip';
import { CloudOffIcon, ListOrderedIcon, PauseIcon, type LucideIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import { QueueLaneView } from './lane/QueueLaneView';
import { useQueueUi, type QueueWidgetRuntime } from './QueueUiContext';
import { useQueueChromeActivity } from './useQueueChromeActivity';

type QueueWidgetRegion = 'bottom' | 'center' | 'dialog' | 'floating' | 'left' | 'popover' | 'right';

export const QueueWidgetView = ({
  presentation,
  region,
  runtime,
}: {
  presentation?: 'compact' | 'expanded' | 'tooltip';
  region: QueueWidgetRegion;
  runtime: QueueWidgetRuntime;
}) => {
  if (region === 'bottom' && presentation !== 'expanded') {
    return <QueueStatusChip />;
  }

  return <QueueLane region={region} runtime={runtime} />;
};

/** Remounted per project and language so the lane's state and registered commands follow them. */
const QueueLane = ({ region, runtime }: { region: QueueWidgetRegion; runtime: QueueWidgetRuntime }) => {
  const { i18n } = useTranslation();
  const { activeProjectId } = useQueueUi();
  const key = `${activeProjectId}:${region}:${i18n.language}`;

  return <QueueLaneView key={key} runtime={runtime} />;
};

const chipIcons = {
  idle: ListOrderedIcon,
  'loading-model': ListOrderedIcon,
  offline: CloudOffIcon,
  paused: PauseIcon,
  running: ListOrderedIcon,
} satisfies Record<QueueActivity, LucideIcon>;

const QueueStatusChip = () => {
  const { activity, label } = useQueueChromeActivity();

  return (
    <StatusWidgetChip
      icon={chipIcons[activity]}
      tone={
        activity === 'offline'
          ? 'warning'
          : activity === 'running' || activity === 'loading-model'
            ? 'accent'
            : undefined
      }
    >
      {label}
    </StatusWidgetChip>
  );
};
