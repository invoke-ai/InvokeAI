/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { QueueJobsScope } from '@features/queue/core/lane';
import type { QueueQueryScope } from '@features/queue/core/types';

import { HStack, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { getPersonalQueueActivity } from '@features/queue/core/types';
import { buildProjectQueueItemOriginPrefix } from '@features/queue/data/events';
import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueStatusOptions } from '@features/queue/data/queries';
import { queueCommands } from '@features/queue/publicApi';
import { requestQueueConfirmation } from '@features/queue/ui/queueConfirmationStore';
import { refreshQueue, useIsProcessorPaused } from '@features/queue/ui/queueDataStore';
import { QueueHeaderActions } from '@features/queue/ui/QueueHeaderActions';
import {
  getKeptRunningItemIds,
  getQueueAction,
  useQueueActionCounts,
  useQueueActions,
  withCancelNote,
} from '@features/queue/ui/queueMenuActions';
import {
  translateScoped,
  useQueueActionScope,
  useQueueQueryScope,
  useScopedLocalRuns,
} from '@features/queue/ui/queueScope';
import { useQueueUi } from '@features/queue/ui/QueueUiContext';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, IconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ChevronDownIcon, PauseIcon, PlayIcon } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useRetryableFailedCount } from './useLaneData';

const SCOPE_LABEL_KEYS = {
  'active-project': 'widgets.queue.lane.scope.project',
  everyone: 'widgets.queue.lane.scope.everyone',
  mine: 'widgets.queue.lane.scope.mine',
} satisfies Record<QueueJobsScope, string>;

const SCOPE_SHORT_KEYS = {
  'active-project': 'widgets.queue.lane.scope.projectShort',
  everyone: 'widgets.queue.lane.scope.everyone',
  mine: 'widgets.queue.lane.scope.mineShort',
} satisfies Record<QueueJobsScope, string>;

const WHOLE_QUEUE: QueueQueryScope = {};
const MENU_POSITIONING = { placement: 'bottom-start' } as const;

const ScopeCount = ({ personal, scope }: { personal: boolean; scope: QueueQueryScope }) => {
  const counts = useQuery(queueStatusOptions(queueBackend, scope)).data?.queue;
  const open = counts
    ? personal
      ? getPersonalQueueActivity(counts).pending + getPersonalQueueActivity(counts).inProgress
      : counts.pending + counts.inProgress
    : null;

  return open === null ? null : (
    <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums">
      {open}
    </Text>
  );
};

const ScopeMenuItems = () => {
  const { t } = useTranslation();
  const { activeProjectId, queueJobsScope, setQueueJobsScope, viewer } = useQueueUi();
  const projectScope = useMemo<QueueQueryScope>(
    () => (activeProjectId ? { originPrefix: buildProjectQueueItemOriginPrefix(activeProjectId) } : WHOLE_QUEUE),
    [activeProjectId]
  );
  const options: { personal: boolean; scope: QueueQueryScope; value: QueueJobsScope }[] = [
    ...(activeProjectId ? [{ personal: true, scope: projectScope, value: 'active-project' as const }] : []),
    { personal: true, scope: WHOLE_QUEUE, value: 'mine' },
    ...(viewer === 'admin' ? [{ personal: false, scope: WHOLE_QUEUE, value: 'everyone' as const }] : []),
  ];

  return (
    <Menu.RadioItemGroup
      value={queueJobsScope}
      onValueChange={(details) => setQueueJobsScope(details.value as QueueJobsScope)}
    >
      {options.map((option) => (
        <Menu.RadioItem key={option.value} value={option.value}>
          <Menu.ItemText flex="1" fontSize="md">
            {t(SCOPE_LABEL_KEYS[option.value])}
          </Menu.ItemText>
          <ScopeCount personal={option.personal} scope={option.scope} />
          <Menu.ItemIndicator />
        </Menu.RadioItem>
      ))}
    </Menu.RadioItemGroup>
  );
};

export const QueueLaneHeaderLabel = () => {
  const { t } = useTranslation();
  const { activeProjectId, queueJobsScope, viewer } = useQueueUi();
  const triggerIds = useTooltipTriggerIds();
  const [isOpen, setIsOpen] = useState(false);
  // A member's Everyone reads as their own work, and without a project the project scope shows every project.
  const shown =
    (queueJobsScope === 'everyone' && viewer === 'member') || (queueJobsScope === 'active-project' && !activeProjectId)
      ? 'mine'
      : queueJobsScope;
  const label = t('widgets.queue.lane.scope.label');

  return (
    <HStack gap="0.5" minW="0">
      <Text fontWeight="700" lineHeight="1.15">
        {t('widgets.labels.queue')}
      </Text>
      <Text aria-hidden color="fg.subtle" px="0.5">
        /
      </Text>
      <Menu.Root
        ids={triggerIds}
        lazyMount
        positioning={MENU_POSITIONING}
        unmountOnExit
        onOpenChange={(details) => setIsOpen(details.open)}
      >
        <Tooltip content={label} disabled={isOpen} ids={triggerIds}>
          <Menu.Trigger asChild>
            <Button
              aria-label={`${label}: ${t(SCOPE_SHORT_KEYS[shown])}`}
              color="fg.muted"
              fontWeight="500"
              gap="0.5"
              minW="0"
              px="1"
              size="xs"
              variant="ghost"
            >
              <Text as="span" truncate>
                {t(SCOPE_SHORT_KEYS[shown])}
              </Text>
              <Icon as={ChevronDownIcon} boxSize="3" />
            </Button>
          </Menu.Trigger>
        </Tooltip>
        <Portal>
          <Menu.Positioner>
            <MenuContent minW="12rem" py="1">
              <ScopeMenuItems />
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
    </HStack>
  );
};

const PauseToggle = () => {
  const { t } = useTranslation();
  const { canManageProcessor, isConnected, viewer } = useQueueUi();
  const isPaused = useIsProcessorPaused();
  const toggle = getQueueAction(useQueueActions(), 'toggle-processor');

  if (!canManageProcessor || !toggle) {
    return null;
  }

  const forEveryone = viewer === 'admin';
  const label = isPaused
    ? t(forEveryone ? 'widgets.queue.lane.resumeEveryone' : 'widgets.queue.lane.resume')
    : t(forEveryone ? 'widgets.queue.lane.pauseEveryone' : 'widgets.queue.lane.pause');

  return (
    <IconButton
      aria-label={label}
      aria-pressed={isPaused}
      color={isPaused ? 'bg' : 'fg.muted'}
      disabled={!isConnected}
      size="sm"
      tooltip={
        isPaused ? label : t(forEveryone ? 'widgets.queue.lane.pauseEveryoneHint' : 'widgets.queue.lane.pauseHint')
      }
      variant={isPaused ? 'solid' : 'ghost'}
      {...(isPaused ? { _hover: { bg: 'fg.warning', opacity: 0.85 }, bg: 'fg.warning' } : {})}
      onClick={() => void toggle.trigger()}
    >
      <Icon as={isPaused ? PlayIcon : PauseIcon} boxSize="3.5" fill={isPaused ? 'currentColor' : 'none'} />
    </IconButton>
  );
};

export const QueueLaneHeaderActions = () => (
  <HStack gap="0.5">
    <QueueHeaderActions />
    <PauseToggle />
  </HStack>
);

const MenuCount = ({ count, danger = false }: { count: number | null; danger?: boolean }) =>
  count === null ? undefined : (
    <Text color={danger ? undefined : 'fg.muted'} fontSize="sm" fontVariantNumeric="tabular-nums">
      {count}
    </Text>
  );

export const QueueLaneHeaderMenu = () => {
  const { t } = useTranslation();
  const { activeProjectId, cancelLocalRuns, isConnected, notify } = useQueueUi();
  const queryScope = useQueueQueryScope();
  const scope = useQueueActionScope();
  const queryClient = useQueryClient();
  const counts = useQueueActionCounts();
  const serverQueued = isConnected ? counts.pending : 0;
  const queuedCount = serverQueued + useScopedLocalRuns().length;
  // The server retries only the caller's own failures, utility jobs left out, and so does the count.
  const failedBatches = useRetryableFailedCount(queryScope);
  const historyCount = counts.history
    ? counts.history.completed + counts.history.canceled + counts.history.failed
    : null;
  const originPrefix = queryScope.originPrefix;

  const retryFailed = () =>
    requestQueueConfirmation({
      body: translateScoped(t, 'widgets.queue.lane.retryAllFailedBody', scope, failedBatches),
      cancelLabel: t('widgets.queue.lane.notNow'),
      confirmLabel: t('widgets.queue.lane.retryAllFailed'),
      onConfirm: () =>
        queueCommands
          .retryBySelector({ originPrefix, statuses: ['failed'] })
          .then(async (itemIds) => {
            await refreshQueue();
            notify.success(t('widgets.queue.retryQueued'), t('widgets.queue.lane.retried', { count: itemIds.length }));
          })
          .catch((error: unknown) =>
            notify.error(
              t('widgets.queue.retryFailed'),
              getApiErrorMessage(error, t('widgets.queue.couldNotRetryItem'))
            )
          ),
      title: t('widgets.queue.lane.retryAllFailedTitle'),
    });

  const clearHistory = () =>
    requestQueueConfirmation({
      body: translateScoped(t, 'widgets.queue.clearFinishedConfirmationBody', scope, historyCount),
      cancelLabel: t('widgets.queue.lane.keepHistory'),
      confirmLabel: t('widgets.queue.lane.clearHistory'),
      onConfirm: () =>
        queueCommands
          .clearHistory(queryScope)
          .then(() =>
            notify.success(
              t('widgets.queue.finishedItemsCleared'),
              translateScoped(t, 'widgets.queue.finishedItemsClearedDescription', scope, historyCount)
            )
          )
          .catch((error: unknown) =>
            notify.error(
              t('widgets.queue.failedToClearItems'),
              getApiErrorMessage(error, t('widgets.queue.couldNotClearFinishedItems'))
            )
          )
          .finally(() => refreshQueue()),
      title: t('widgets.queue.lane.clearHistoryTitle'),
    });

  // Offline, only this tab's unaccepted runs can stop; bulk cancels stop all of them, as the top bar's do.
  const cancelAllQueued = () =>
    requestQueueConfirmation({
      body: translateScoped(t, 'widgets.queue.cancelAllExceptCurrentConfirmationBody', scope, queuedCount),
      cancelLabel: t('widgets.queue.keepRunning'),
      confirmLabel: t('widgets.queue.lane.cancelAllQueued'),
      onConfirm: async () => {
        cancelLocalRuns(scope.kind === 'project' ? activeProjectId : null);

        try {
          if (serverQueued > 0) {
            await withCancelNote(
              {
                exceptItemIds: await getKeptRunningItemIds(queryClient, queryScope),
                kind: 'scope',
                originPrefix: originPrefix ?? null,
              },
              () => queueCommands.cancelScopedItems(queryScope, { keepCurrent: true })
            );
            await refreshQueue();
          }

          notify.success(
            t('widgets.queue.queueCancellationRequested'),
            translateScoped(t, 'widgets.queue.cancelAllExceptCurrentRequested', scope, queuedCount)
          );
        } catch (error) {
          notify.error(
            t('widgets.queue.failedToCancelItems'),
            getApiErrorMessage(error, t('widgets.queue.couldNotCancelItems'))
          );
        }
      },
      title: t('widgets.queue.lane.cancelAllQueuedTitle'),
    });

  return (
    <>
      <MenuActionItem
        disabled={!isConnected || failedBatches === 0}
        label={t('widgets.queue.lane.retryAllFailed')}
        shortcut={<MenuCount count={failedBatches} />}
        value="lane-retry-failed"
        onSelect={retryFailed}
      />
      <MenuActionItem
        disabled={!isConnected || (counts.history ? historyCount === 0 : !counts.hasHistory)}
        label={t('widgets.queue.lane.clearHistory')}
        value="lane-clear-history"
        onSelect={clearHistory}
      />
      <Menu.Separator />
      <MenuActionItem
        disabled={queuedCount === 0}
        label={t('widgets.queue.lane.cancelAllQueued')}
        shortcut={<MenuCount count={queuedCount} danger />}
        tone="danger"
        value="lane-cancel-queued"
        onSelect={cancelAllQueued}
      />
    </>
  );
};
