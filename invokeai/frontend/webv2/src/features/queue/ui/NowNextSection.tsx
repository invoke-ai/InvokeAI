import type { QueueItemReadModel } from '@features/queue/core/types';

import { Stack } from '@chakra-ui/react';
import { ListSectionHeader } from '@platform/ui/list/ListSectionHeader';
import { ListStack } from '@platform/ui/list/ListStack';
import { useTranslation } from 'react-i18next';

import type { QueueItemRevealRequest } from './queueUiStore';

import { QueueItemRow } from './QueueItemRow';

export const CurrentBatchSection = ({
  count = 0,
  items,
  revealRequest = null,
}: {
  /** The whole batch's rows in the tab, beyond the ones shown. */
  count?: number;
  items: readonly QueueItemReadModel[];
  revealRequest?: QueueItemRevealRequest | null;
}) => {
  const { t } = useTranslation();

  if (items.length === 0) {
    return null;
  }

  return (
    // Row surfaces bleed into the widget padding so their content lines up with the controls above.
    <Stack gap="1" mx="-2">
      <ListSectionHeader count={Math.max(count, items.length)} label={t('widgets.queue.currentBatch')} />
      <ListStack dividers label={t('widgets.queue.currentBatch')}>
        {items.map((item) => (
          <QueueItemRow
            key={item.id}
            item={item}
            revealRequest={item.id === revealRequest?.itemId ? revealRequest : null}
          />
        ))}
      </ListStack>
    </Stack>
  );
};
