/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { QueueBatchItem } from '@features/queue/core/lane';
import type { QueueItemDetailReadModel } from '@features/queue/core/types';

import { HStack, Icon, Portal, Spinner, Stack, Text } from '@chakra-ui/react';
import { useQueueItemDetail } from '@features/queue/ui/queueDataStore';
import { Button, CloseButton, IconButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { JsonPreview } from '@platform/ui/JsonPreview';
import { Tabs } from '@platform/ui/Tabs';
import { ChevronLeftIcon, ChevronRightIcon } from 'lucide-react';
import { useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

export type RawDataView = 'error' | 'graph' | 'item' | 'results' | 'workflow';

const hasErrorDetail = (detail: QueueItemDetailReadModel): boolean =>
  Boolean(detail.errorTraceback || detail.errorMessage);

/** A failure leads with what went wrong; the raw data follows. */
const getDetailViews = (detail: QueueItemDetailReadModel): RawDataView[] => [
  ...(hasErrorDetail(detail) ? (['error'] as const) : []),
  'item',
  'graph',
  'results',
  ...(detail.workflow ? (['workflow'] as const) : []),
];

const ErrorView = ({ detail, itemId }: { detail: QueueItemDetailReadModel; itemId: number }) => {
  const { t } = useTranslation();

  return (
    <Stack gap="2">
      <Stack gap="0.5">
        {detail.errorType ? (
          <Text fontFamily="mono" fontSize="sm" fontWeight="600">
            {detail.errorType}
          </Text>
        ) : null}
        {detail.errorMessage ? (
          <Text color="fg.error" fontSize="sm" overflowWrap="anywhere">
            {detail.errorMessage}
          </Text>
        ) : null}
      </Stack>
      {detail.errorTraceback ? (
        <JsonPreview
          copyFailedLabel={t('widgets.queue.copyTracebackFailed')}
          copyLabel={t('widgets.queue.copyTraceback')}
          label={t('widgets.queue.tracebackLabel', { id: itemId })}
          maxH="50vh"
          text={detail.errorTraceback}
        />
      ) : null}
    </Stack>
  );
};

const getDetailValue = (
  item: QueueBatchItem | undefined,
  detail: QueueItemDetailReadModel,
  view: RawDataView
): unknown => {
  switch (view) {
    case 'graph':
      return detail.graph;
    case 'results':
      return detail.results;
    case 'workflow':
      return detail.workflow;
    default:
      return { ...(item ?? { id: detail.id }), priority: detail.priority };
  }
};

/** The saved execution data, read once the dialog shows an item, so a failed or outputless job can be inspected. */
const DetailBody = ({
  item,
  itemId,
  view,
  onViewChange,
}: {
  item: QueueBatchItem | undefined;
  itemId: number;
  view: RawDataView | null;
  onViewChange: (view: RawDataView) => void;
}) => {
  const { t } = useTranslation();
  const { detail, error, loadState, retry, retrying } = useQueueItemDetail(itemId, true);
  // A successful retry replaces the focused Retry button with the views; focus follows onto the selected one.
  const focusAfterRetryRef = useRef(false);
  const onRetry = useCallback(() => {
    focusAfterRetryRef.current = true;
    retry();
  }, [retry]);
  const focusRestoredViews = useCallback((node: HTMLDivElement | null) => {
    if (node && focusAfterRetryRef.current) {
      focusAfterRetryRef.current = false;
      node.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')?.focus();
    }
  }, []);
  const onTabChange = useCallback(
    (details: { value: string }) => onViewChange(details.value as RawDataView),
    [onViewChange]
  );

  if (loadState === 'error') {
    return (
      <Stack align="start" gap="2">
        <Stack gap="2" role="alert">
          <Text color="fg.error" fontSize="sm">
            {t('widgets.queue.detailLoadFailed')}
          </Text>
          {error ? (
            <Text color="fg.muted" fontSize="sm">
              {error}
            </Text>
          ) : null}
        </Stack>
        <Button loading={retrying} size="sm" variant="surface" onClick={onRetry}>
          {t('common.retry')}
        </Button>
      </Stack>
    );
  }

  if (!detail) {
    return (
      <Stack align="center" aria-busy="true" minH="24" justify="center" role="status">
        <Spinner size="md" />
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.queue.detailLoading')}
        </Text>
      </Stack>
    );
  }

  const views = getDetailViews(detail);
  const activeView = view && views.includes(view) ? view : views[0]!;

  return (
    <Tabs.Root lazyMount size="lg" value={activeView} variant="line" onValueChange={onTabChange}>
      <Tabs.List ref={focusRestoredViews}>
        {views.map((candidate) => (
          <Tabs.Trigger key={candidate} value={candidate}>
            {t(`widgets.queue.detailViews.${candidate}`)}
          </Tabs.Trigger>
        ))}
      </Tabs.List>
      {views.map((candidate) => (
        <Tabs.Content key={candidate} value={candidate} pt="2">
          {candidate === 'error' ? (
            <ErrorView detail={detail} itemId={itemId} />
          ) : (
            <JsonPreview
              copyFailedLabel={t('widgets.queue.copyFailed')}
              copyLabel={t('widgets.queue.copyJson')}
              label={t('widgets.queue.itemJsonLabel', { id: itemId })}
              maxH="55vh"
              value={getDetailValue(item, detail, candidate)}
            />
          )}
        </Tabs.Content>
      ))}
    </Tabs.Root>
  );
};

export interface RawDataTarget {
  itemId: number;
  /** Null opens on the item's first view: its error when it has one. */
  view: RawDataView | null;
}

export const RawDataDialog = ({
  items,
  target,
  title,
  onChange,
}: {
  items: readonly QueueBatchItem[];
  target: RawDataTarget | null;
  /** The batch's title, after the item number. */
  title: string;
  onChange: (target: RawDataTarget | null) => void;
}) => {
  const { t } = useTranslation();
  const index = target ? items.findIndex((item) => item.id === target.itemId) : -1;
  const step = (offset: -1 | 1) => {
    const next = items[index + offset];

    if (target && next) {
      onChange({ itemId: next.id, view: target.view });
    }
  };

  return (
    <Dialog.Root
      open={target !== null}
      scrollBehavior="inside"
      size="lg"
      onOpenChange={(details) => {
        if (!details.open) {
          onChange(null);
        }
      }}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header>
              <HStack gap="1" pe="8" w="full">
                <Dialog.Title flex="1" minW="0" truncate>
                  {target ? t('widgets.queue.lane.rawDataTitle', { id: target.itemId, title }) : null}
                </Dialog.Title>
                <IconButton
                  aria-label={t('widgets.queue.lane.previousItem')}
                  disabled={index <= 0}
                  size="sm"
                  tooltip={t('widgets.queue.lane.previousItem')}
                  variant="ghost"
                  onClick={() => step(-1)}
                >
                  <Icon as={ChevronLeftIcon} boxSize="4" />
                </IconButton>
                <IconButton
                  aria-label={t('widgets.queue.lane.nextItem')}
                  disabled={index < 0 || index >= items.length - 1}
                  size="sm"
                  tooltip={t('widgets.queue.lane.nextItem')}
                  variant="ghost"
                  onClick={() => step(1)}
                >
                  <Icon as={ChevronRightIcon} boxSize="4" />
                </IconButton>
              </HStack>
            </Dialog.Header>
            <Dialog.Body>
              {target ? (
                <DetailBody
                  key={target.itemId}
                  item={items[index]}
                  itemId={target.itemId}
                  view={target.view}
                  onViewChange={(view) => onChange({ itemId: target.itemId, view })}
                />
              ) : null}
            </Dialog.Body>
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
