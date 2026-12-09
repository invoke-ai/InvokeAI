/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { QueueBand, QueueBatchSummary } from '@features/queue/core/lane';
import type { TFunction } from 'i18next';
import type { ReactNode } from 'react';

import { Box, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { IconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent, useContextMenu } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { MoreHorizontalIcon } from 'lucide-react';
import { Fragment, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { BatchLaneRow, BatchRowContext } from './BatchRow';

import { canRetryBatch } from './batchText';
import { getDemoteTarget, getOpenCount, getPromoteTarget } from './laneActions';

/** One name per band move, on its button, tooltip, menu item and drag preview. */
export const BAND_ACTION_KEYS = {
  first: 'widgets.queue.lane.promote',
  last: 'widgets.queue.lane.runLast',
  normal: 'widgets.queue.lane.backToNormal',
} satisfies Record<QueueBand, string>;

export const getRetryFailedLabel = (t: TFunction, { counts }: QueueBatchSummary): string =>
  counts.total === 1
    ? t('widgets.queue.lane.retryItem')
    : t('widgets.queue.lane.retryFailed', { count: counts.failed });

export interface BatchMenuItem {
  count?: number;
  disabled?: boolean;
  label: string;
  separated?: boolean;
  shortcut?: string;
  tone?: 'danger';
  value: string;
  onSelect: () => void;
}

export const useBatchMenuItems = (row: BatchLaneRow, context: BatchRowContext): BatchMenuItem[] => {
  const { t } = useTranslation();
  const { actions, canPause } = context;
  const { batch, section } = row;

  return useMemo(() => {
    const items: BatchMenuItem[] = [];
    const pauseAfter: BatchMenuItem | null = canPause
      ? batch.pauseAfter
        ? {
            label: t('widgets.queue.lane.clearPauseAfter'),
            onSelect: () => void actions.setPauseAfter(null),
            value: 'clear-pause-after',
          }
        : {
            label: t('widgets.queue.lane.pauseAfter'),
            onSelect: () => void actions.setPauseAfter(batch.batchId),
            value: 'pause-after',
          }
      : null;
    const cancelBatch: BatchMenuItem = {
      count: getOpenCount(batch),
      label: t('widgets.queue.cancelBatch'),
      onSelect: () => actions.cancelBatch(batch),
      separated: true,
      tone: 'danger',
      value: 'cancel-batch',
    };

    if (section === 'now') {
      return [
        ...(pauseAfter ? [pauseAfter] : []),
        {
          count: batch.counts.pending,
          disabled: batch.counts.pending === 0,
          label: t('widgets.queue.lane.cancelQueued'),
          onSelect: () => actions.cancelQueued(batch),
          separated: pauseAfter !== null,
          value: 'cancel-queued',
        },
        { ...cancelBatch, separated: false },
      ];
    }

    if (section === 'next') {
      const promote = getPromoteTarget(row.band, row.firstRank);
      const demote = getDemoteTarget(row.band);

      if (promote) {
        items.push({
          label: t(BAND_ACTION_KEYS[promote]),
          onSelect: () => void actions.setBand(batch, promote),
          shortcut: t('widgets.queue.lane.promoteKeys'),
          value: 'promote',
        });
      }

      if (demote) {
        items.push({
          label: t(BAND_ACTION_KEYS[demote]),
          onSelect: () => void actions.setBand(batch, demote),
          shortcut: t('widgets.queue.lane.demoteKeys'),
          value: 'demote',
        });
      }

      return [...items, ...(pauseAfter ? [pauseAfter] : []), cancelBatch];
    }

    if (canRetryBatch(batch) && batch.counts.failed > 0) {
      items.push({
        label: getRetryFailedLabel(t, batch),
        onSelect: () => void actions.retry(batch, 'failed'),
        value: 'retry-failed',
      });
    }

    if (canRetryBatch(batch) && batch.counts.canceled > 0) {
      items.push({
        label: t('widgets.queue.lane.retryCanceled', { count: batch.counts.canceled }),
        onSelect: () => void actions.retry(batch, 'canceled'),
        value: 'retry-canceled',
      });
    }

    return items;
  }, [actions, batch, canPause, row.band, row.firstRank, section, t]);
};

const BatchMenuItems = ({ items }: { items: readonly BatchMenuItem[] }) =>
  items.map((item, index) => (
    <Fragment key={item.value}>
      {item.separated && index > 0 ? <Menu.Separator /> : null}
      <MenuActionItem
        disabled={item.disabled}
        label={item.label}
        shortcut={
          item.shortcut !== undefined || item.count !== undefined ? (
            <Text
              color={item.tone === 'danger' ? undefined : 'fg.muted'}
              fontSize="sm"
              fontVariantNumeric="tabular-nums"
            >
              {item.shortcut ?? item.count}
            </Text>
          ) : undefined
        }
        tone={item.tone}
        value={item.value}
        onSelect={item.onSelect}
      />
    </Fragment>
  ));

const MENU_POSITIONING = { placement: 'bottom-end' } as const;

export const BatchMenuButton = ({ items }: { items: readonly BatchMenuItem[] }) => {
  const { t } = useTranslation();
  const triggerIds = useTooltipTriggerIds();
  const [isOpen, setIsOpen] = useState(false);
  const label = t('widgets.queue.lane.batchActions');

  return (
    <Menu.Root
      ids={triggerIds}
      lazyMount
      positioning={MENU_POSITIONING}
      unmountOnExit
      onOpenChange={(details) => setIsOpen(details.open)}
    >
      {/* Shut while open: the tip would cover the menu's first item. */}
      <Tooltip content={label} disabled={isOpen} ids={triggerIds}>
        <Menu.Trigger asChild>
          <IconButton aria-label={label} color="fg.muted" disabled={items.length === 0} size="xs" variant="ghost">
            <Icon as={MoreHorizontalIcon} boxSize="3.5" />
          </IconButton>
        </Menu.Trigger>
      </Tooltip>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="13rem" py="1">
            <BatchMenuItems items={items} />
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

export const BatchContextMenu = ({ children, items }: { children: ReactNode; items: readonly BatchMenuItem[] }) => {
  const { t } = useTranslation();
  const menu = useContextMenu();
  const { release, value: shownAnchor } = useExitRetainedValue(menu.anchor);

  if (items.length === 0) {
    return children;
  }

  return (
    <Box
      onContextMenu={(event) => {
        event.preventDefault();
        const trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;

        menu.open({ restoreFocus: () => trigger?.focus(), x: event.clientX, y: event.clientY });
      }}
    >
      {children}
      {shownAnchor ? (
        <Menu.Root
          lazyMount
          open={menu.anchor !== null}
          positioning={{
            getAnchorRect: () => ({ height: 1, width: 1, x: shownAnchor.x, y: shownAnchor.y }),
            placement: 'bottom-start',
          }}
          unmountOnExit
          onExitComplete={release}
          onOpenChange={(details) => {
            if (!details.open) {
              menu.close();
            }
          }}
          onRequestDismiss={menu.onRequestDismiss}
        >
          <Portal>
            <Menu.Positioner>
              <MenuContent aria-label={t('widgets.queue.lane.batchActions')} minW="13rem" py="1">
                <BatchMenuItems items={items} />
              </MenuContent>
            </Menu.Positioner>
          </Portal>
        </Menu.Root>
      ) : null}
    </Box>
  );
};
