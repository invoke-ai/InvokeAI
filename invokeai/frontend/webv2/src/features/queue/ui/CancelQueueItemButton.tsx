import type { MouseEvent as ReactMouseEvent } from 'react';

import { Icon } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { Tooltip } from '@platform/ui/Tooltip';
import { XIcon } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { cancelQueueItem } from './queueDataStore';
import { useQueueUi } from './QueueUiContext';

export const CancelQueueItemButton = ({ itemId }: { itemId: number }) => {
  const { t } = useTranslation();
  const { notify } = useQueueUi();
  const [busy, setBusy] = useState(false);

  const onCancel = useCallback(
    async (event: ReactMouseEvent) => {
      event.stopPropagation();
      setBusy(true);

      try {
        await cancelQueueItem({ itemId, notify, t });
      } finally {
        setBusy(false);
      }
    },
    [itemId, notify, t]
  );

  return (
    <Tooltip content={t('widgets.queue.cancelItem', { id: itemId })}>
      <IconButton
        aria-label={t('widgets.queue.cancelItem', { id: itemId })}
        color="fg.muted"
        loading={busy}
        size="sm"
        variant="ghost"
        onClick={onCancel}
      >
        <Icon as={XIcon} boxSize="3.5" />
      </IconButton>
    </Tooltip>
  );
};
