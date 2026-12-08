import type { MouseEvent as ReactMouseEvent } from 'react';

import { Icon } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { Tooltip } from '@platform/ui/Tooltip';
import { RotateCcwIcon } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { retryQueueItem } from './queueDataStore';
import { useQueueUi } from './QueueUiContext';

/** Re-queues a failed or canceled root item from its saved session (see `retryQueueItem`). */
export const RetryQueueItemButton = ({
  isProjectClosedHere = false,
  itemId,
}: {
  isProjectClosedHere?: boolean;
  itemId: number;
}) => {
  const { t } = useTranslation();
  const { notify } = useQueueUi();
  const [busy, setBusy] = useState(false);

  const onRetry = useCallback(
    async (event: ReactMouseEvent) => {
      event.stopPropagation();
      setBusy(true);

      try {
        await retryQueueItem({ isProjectClosedHere, itemId, notify, t });
      } finally {
        setBusy(false);
      }
    },
    [isProjectClosedHere, itemId, notify, t]
  );

  return (
    <Tooltip content={t('widgets.queue.retryItem', { id: itemId })}>
      <IconButton
        aria-label={t('widgets.queue.retryItem', { id: itemId })}
        color="fg.muted"
        loading={busy}
        size="sm"
        variant="ghost"
        onClick={onRetry}
      >
        <Icon as={RotateCcwIcon} boxSize="3.5" />
      </IconButton>
    </Tooltip>
  );
};
