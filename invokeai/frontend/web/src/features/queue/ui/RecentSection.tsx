import type { QueueFilterId, QueueTabRows } from '@features/queue/core/queueTabs';

import { Stack, Text, VisuallyHidden } from '@chakra-ui/react';
import { QUEUE_TAB_PAGE } from '@features/queue/core/queueTabs';
import { useMountEffect } from '@platform/react/useMountEffect';
import { segmentTabsPanelId, segmentTabsTabId } from '@platform/ui';
import { ListSectionHeader } from '@platform/ui/list/ListSectionHeader';
import { ListStack } from '@platform/ui/list/ListStack';
import { useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useQueueLoadState } from './queueDataStore';
import { QUEUE_FILTER_TABS_ID } from './QueueFilterTabs';
import { QueueItemRow } from './QueueItemRow';
import { findQueueListItem, refreshQueueList, type QueueListLoadState } from './queueListStore';
import { QueueLoadMore } from './QueueLoadMore';
import { useQueueQueryScope } from './queueScope';
import { useQueueUi } from './QueueUiContext';
import { clearPendingQueueItemReveal, type QueueItemRevealRequest } from './queueUiStore';

/** The tab's rows outside its current batch: Active's queued work in run order, the others newest first. */
export const RecentSection = ({
  filter,
  loadState: listLoadState = 'idle',
  onLoadMore,
  revealRequest = null,
  revealUnavailable = false,
  rows,
}: {
  filter: QueueFilterId;
  loadState?: QueueListLoadState;
  onLoadMore?: (auto: boolean) => void;
  revealRequest?: QueueItemRevealRequest | null;
  /** The listing is read and does not hold the requested item. */
  revealUnavailable?: boolean;
  rows: QueueTabRows | null;
}) => {
  const { t } = useTranslation();
  const { error, loadState } = useQueueLoadState();
  const items = rows?.rest ?? [];
  const label = filter === 'active' ? t('widgets.queue.upNext') : t('common.recent');
  const shownRows = (rows?.currentBatch.length ?? 0) + items.length;
  // Said once a requested page lands, and only then: rows that come and go as jobs run stay silent.
  const [previousLoadState, setPreviousLoadState] = useState(listLoadState);
  const [landedPage, setLandedPage] = useState<{ filter: QueueFilterId; rows: number } | null>(null);

  if (listLoadState !== previousLoadState) {
    setPreviousLoadState(listLoadState);
    if (previousLoadState === 'loading' && listLoadState === 'idle' && shownRows > QUEUE_TAB_PAGE) {
      setLandedPage({ filter, rows: shownRows });
    }
  }

  return (
    <Stack
      aria-labelledby={segmentTabsTabId(QUEUE_FILTER_TABS_ID, filter)}
      gap="1"
      id={segmentTabsPanelId(QUEUE_FILTER_TABS_ID)}
      // Row surfaces bleed into the widget padding so their content lines up with the tabs above.
      mx="-2"
      role="tabpanel"
    >
      {revealUnavailable && revealRequest && loadState === 'loaded' ? (
        <UnavailableRevealConsumer key={revealRequest.requestId} request={revealRequest} />
      ) : null}
      <ListSectionHeader count={rows?.restCount ?? 0} label={label} />
      {items.length > 0 ? (
        <ListStack dividers label={label}>
          {items.map((item) => (
            <QueueItemRow
              key={item.id}
              item={item}
              revealRequest={item.id === revealRequest?.itemId ? revealRequest : null}
            />
          ))}
        </ListStack>
      ) : rows?.hasMore ? null : (
        <Text color={loadState === 'error' ? 'fg.error' : 'fg.subtle'} fontSize="xs" px="2">
          {loadState === 'loading'
            ? t('widgets.queue.loading')
            : loadState === 'error'
              ? error
              : t('common.nothingHereYet')}
        </Text>
      )}
      {rows?.hasMore && onLoadMore ? <QueueLoadMore loadState={listLoadState} onLoadMore={onLoadMore} /> : null}
      <VisuallyHidden aria-live="polite" role="status">
        {landedPage?.filter === filter ? t('widgets.queue.rowsShown', { count: landedPage.rows }) : null}
      </VisuallyHidden>
    </Stack>
  );
};

/** The item is not in the loaded list (cleared, or outside the queue's scope): say so rather than do nothing. */
const UnavailableRevealConsumer = ({ request }: { request: QueueItemRevealRequest }) => {
  const { t } = useTranslation();
  const { notify } = useQueueUi();
  const client = useQueryClient();
  const scope = useQueueQueryScope();

  useMountEffect(() => {
    let isMounted = true;

    void refreshQueueList(client, scope).then(() => {
      if (
        !isMounted ||
        findQueueListItem(client, scope, request.itemId) ||
        !clearPendingQueueItemReveal(request.requestId)
      ) {
        return;
      }

      notify.info(
        t('widgets.queue.revealUnavailable', { id: request.itemId }),
        t('widgets.queue.revealUnavailableDescription')
      );
    });

    return () => {
      isMounted = false;
    };
  });

  return null;
};
