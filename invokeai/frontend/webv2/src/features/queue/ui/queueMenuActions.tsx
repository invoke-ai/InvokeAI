import type { QueueLaneScope } from '@features/queue/core/lane';
import type { QueueCounts } from '@features/queue/core/types';
import type { TFunction } from 'i18next';

import { Icon, Menu, Text } from '@chakra-ui/react';
import { describeQueueBatch } from '@features/queue/core/batchLabel';
import { getPersonalQueueActivity } from '@features/queue/core/types';
import { getActiveProgressItemIds } from '@features/queue/data/itemProgressStore';
import { queueCommands } from '@features/queue/publicApi';
import { noteQueueCancelRequested, type QueueCancelRequest } from '@features/queue/runtime/cancelRequests';
import { getApiErrorMessage } from '@platform/transport/http';
import { useQueryClient, type QueryClient } from '@tanstack/react-query';
import { ListOrderedIcon, PauseIcon, PlayIcon, XIcon, type LucideIcon } from 'lucide-react';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import type { QueueUiNotificationPort, QueueViewer } from './QueueUiContext';

import {
  cancelCurrentQueueItem,
  getCancelCurrentKind,
  readRunningItemIds,
  type CancelCurrentTarget,
} from './cancelCurrent';
import { requestQueueConfirmation, type QueueConfirmation } from './queueConfirmationStore';
import { refreshQueue, useIsProcessorPaused, useQueueStatusData } from './queueDataStore';
import {
  translateScoped,
  useQueueActionScope,
  useQueueQueryScope,
  useScopedLocalRuns,
  type QueueActionScope,
} from './queueScope';
import { useQueueUi } from './QueueUiContext';

export type QueueActionId =
  | 'cancel-current'
  | 'cancel-all'
  | 'cancel-all-except-current'
  | 'toggle-processor'
  | 'open-queue';

export type QueueActionGroup = 'cancel' | 'processor';

export interface QueueAction {
  id: QueueActionId;
  group: QueueActionGroup;
  label: string;
  hint?: string;
  icon: LucideIcon;
  disabled: boolean;
  destructive: boolean;
  /** Asks first when the action is bulk or permanent; otherwise runs it. Every surface calls this, never `run`. */
  trigger: () => Promise<void>;
}

type QueueActionConfirmationCopy = Omit<QueueConfirmation, 'onConfirm'>;

interface QueueActionDescriptor extends Omit<QueueAction, 'trigger'> {
  /** Null runs at once. */
  confirmation: QueueActionConfirmationCopy | null;
}

/**
 * Unfinished work is the viewer's own, everyone's only in an administrator's Everyone scope; history is null where the
 * server cannot count it.
 */
export interface QueueActionCounts {
  history: { canceled: number; completed: number; failed: number; total: number } | null;
  hasHistory: boolean;
  inProgress: number;
  pending: number;
}

export const getQueueActionCounts = (
  counts: QueueCounts,
  scope: QueueActionScope,
  viewer: QueueViewer
): QueueActionCounts => {
  const unfinished =
    viewer === 'member' || scope.kind === 'mine'
      ? getPersonalQueueActivity(counts)
      : { inProgress: counts.inProgress, pending: counts.pending };

  return {
    ...unfinished,
    hasHistory: counts.total > 0,
    // Without an origin prefix the status counts every user's history, which a clear in the Mine scope does not reach.
    history:
      scope.kind === 'mine'
        ? null
        : { canceled: counts.canceled, completed: counts.completed, failed: counts.failed, total: counts.total },
  };
};

const withRunningItemKept = (t: TFunction, text: string, keepsRunningItem: boolean): string =>
  keepsRunningItem ? `${text} ${t('widgets.queue.runningItemKeepsGoing')}` : text;

/**
 * Cancelling the running item never asks (Retry brings it back); bulk stops and deletes ask with scope and count.
 * Bulk cancels also stop this tab's unaccepted runs, so they stay available offline.
 */
export const getQueueActionDescriptors = ({
  canManageProcessor,
  counts,
  cancelCurrentTarget,
  hasRunningItem,
  includeOpenQueue,
  isConnected,
  isPaused,
  localUnsubmitted,
  scope,
  t,
}: {
  canManageProcessor: boolean;
  counts: QueueActionCounts;
  cancelCurrentTarget: 'in_progress' | 'pending' | null;
  hasRunningItem: boolean;
  includeOpenQueue: boolean;
  isConnected: boolean;
  isPaused: boolean;
  localUnsubmitted: number;
  scope: QueueActionScope;
  t: TFunction;
}): QueueActionDescriptor[] => {
  // Offline, the server's counts are a stale reading and its items out of reach; only local runs can stop.
  const unfinished = (isConnected ? counts.pending + counts.inProgress : 0) + localUnsubmitted;
  const queued = (isConnected ? counts.pending : 0) + localUnsubmitted;
  const keepRunning = t('widgets.queue.keepRunning');
  const cancelAllLabel = t('widgets.queue.cancelAllItems');
  const cancelAllExceptCurrentLabel = t('widgets.queue.cancelAllExceptCurrent');

  return [
    {
      confirmation: null,
      destructive: true,
      disabled: !isConnected || cancelCurrentTarget === null,
      group: 'cancel',
      icon: XIcon,
      id: 'cancel-current',
      label:
        cancelCurrentTarget === 'pending' ? t('widgets.queue.cancelNextItem') : t('widgets.queue.cancelCurrentItem'),
    },
    {
      confirmation: {
        body: translateScoped(t, 'widgets.queue.cancelAllConfirmationBody', scope, unfinished),
        cancelLabel: keepRunning,
        confirmLabel: cancelAllLabel,
        title: t('widgets.queue.actionConfirmationTitle', { action: cancelAllLabel }),
      },
      destructive: true,
      disabled: unfinished === 0,
      group: 'cancel',
      icon: XIcon,
      id: 'cancel-all',
      label: cancelAllLabel,
    },
    {
      confirmation: {
        body: withRunningItemKept(
          t,
          translateScoped(t, 'widgets.queue.cancelAllExceptCurrentConfirmationBody', scope, queued),
          isConnected && hasRunningItem
        ),
        cancelLabel: keepRunning,
        confirmLabel: cancelAllExceptCurrentLabel,
        title: t('widgets.queue.actionConfirmationTitle', { action: cancelAllExceptCurrentLabel }),
      },
      destructive: true,
      disabled: queued === 0,
      group: 'cancel',
      icon: XIcon,
      id: 'cancel-all-except-current',
      label: cancelAllExceptCurrentLabel,
    },
    {
      confirmation: null,
      destructive: false,
      disabled: !isConnected || !canManageProcessor,
      group: 'processor',
      ...(isPaused
        ? {
            hint: t('widgets.queue.processorPausedWaiting', { count: counts.pending }),
            icon: PlayIcon,
            label: t('widgets.queue.resumeProcessor'),
          }
        : { icon: PauseIcon, label: t('widgets.queue.pauseProcessor') }),
      id: 'toggle-processor',
    },
    ...(includeOpenQueue
      ? [
          {
            confirmation: null,
            destructive: false,
            disabled: false,
            group: 'processor' as const,
            icon: ListOrderedIcon,
            id: 'open-queue' as const,
            label: t('widgets.queue.openQueue'),
          },
        ]
      : []),
  ];
};

const reportFailure = (notify: QueueUiNotificationPort, title: string, fallback: string) => (error: unknown) =>
  notify.error(title, getApiErrorMessage(error, fallback));

/** Dropped when the request fails, so a later cancel by someone else still reports. */
export const withCancelNote = async (request: QueueCancelRequest, send: () => Promise<void>): Promise<void> => {
  const drop = noteQueueCancelRequested(request);

  try {
    await send();
  } catch (error) {
    drop();
    throw error;
  }
};

/** The running items a cancel-all-but-current keeps: the scope's Now, and any with live progress. */
export const getKeptRunningItemIds = async (client: QueryClient, scope: QueueLaneScope): Promise<number[]> => [
  ...new Set([...(await readRunningItemIds(client, scope).catch(() => [])), ...getActiveProgressItemIds()]),
];

const NO_COUNTS: QueueCounts = {
  canceled: 0,
  completed: 0,
  failed: 0,
  inProgress: 0,
  pending: 0,
  queueId: 'default',
  total: 0,
  waiting: 0,
};

export const useQueueActionCounts = (): QueueActionCounts => {
  const serverCounts = useQueueStatusData()?.queue ?? NO_COUNTS;
  const scope = useQueueActionScope();
  const { viewer } = useQueueUi();

  return useMemo(() => getQueueActionCounts(serverCounts, scope, viewer), [scope, serverCounts, viewer]);
};

export const useQueueActions = ({ includeOpenQueue = false }: { includeOpenQueue?: boolean } = {}): QueueAction[] => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const status = useQueueStatusData();
  const isPaused = useIsProcessorPaused();
  const queryScope = useQueueQueryScope();
  const scope = useQueueActionScope();
  const { activeProjectId, canManageProcessor, cancelLocalRuns, isConnected, notify, openQueue } = useQueueUi();
  const counts = useQueueActionCounts();
  const hasRunningItem = counts.inProgress > 0;
  const cancelCurrentTarget = getCancelCurrentKind(status, queryScope.owner);
  const localProjectId = scope.kind === 'project' ? activeProjectId : null;
  const localUnsubmitted = useScopedLocalRuns().length;

  const runners = useMemo<Record<QueueActionId, () => Promise<void>>>(() => {
    // Each result repeats the counts its confirmation named: both come from the model the trigger was built with.
    const originPrefix = queryScope.originPrefix ?? null;
    /** Local runs are never the current item, so every bulk cancel stops all of them. */
    const cancelInBulk = async (
      serverCount: number,
      cancelOnServer: () => Promise<void>,
      describeRequested: (count: number) => string
    ): Promise<void> => {
      cancelLocalRuns(localProjectId);
      await (serverCount > 0 ? cancelOnServer().then(() => refreshQueue()) : Promise.resolve())
        .then(() =>
          notify.success(
            t('widgets.queue.queueCancellationRequested'),
            describeRequested(serverCount + localUnsubmitted)
          )
        )
        .catch(reportFailure(notify, t('widgets.queue.failedToCancelItems'), t('widgets.queue.couldNotCancelItems')));
    };

    return {
      'cancel-all': () =>
        cancelInBulk(
          isConnected ? counts.pending + counts.inProgress : 0,
          () => withCancelNote({ kind: 'scope', originPrefix }, () => queueCommands.cancelScopedItems(queryScope)),
          (count) => translateScoped(t, 'widgets.queue.cancelAllRequested', scope, count)
        ),
      'cancel-all-except-current': () =>
        cancelInBulk(
          isConnected ? counts.pending : 0,
          () =>
            getKeptRunningItemIds(queryClient, queryScope).then((exceptItemIds) =>
              withCancelNote({ exceptItemIds, kind: 'scope', originPrefix }, () =>
                queueCommands.cancelScopedItems(queryScope, { keepCurrent: true })
              )
            ),
          (count) =>
            withRunningItemKept(
              t,
              translateScoped(t, 'widgets.queue.cancelAllExceptCurrentRequested', scope, count),
              isConnected && hasRunningItem
            )
        ),
      'cancel-current': async () => {
        const outcome = await cancelCurrentQueueItem({ client: queryClient, scope: queryScope });
        const targetLabel = ({ batch, itemId }: CancelCurrentTarget) => {
          const { title } = describeQueueBatch(batch);
          return title.kind === 'none' ? t('widgets.queue.itemTitle', { id: itemId }) : title.text;
        };

        switch (outcome.kind) {
          case 'canceled':
            notify.success(t('widgets.queue.cancellationRequested'), targetLabel(outcome.target));
            return;
          case 'finished':
            notify.info(t('widgets.queue.itemAlreadyFinished'), targetLabel(outcome.target));
            return;
          case 'nothing':
            notify.info(
              t('widgets.queue.noCurrentItem'),
              translateScoped(t, 'widgets.queue.noCurrentItemDescription', scope)
            );
            return;
          case 'failed':
            reportFailure(
              notify,
              t('widgets.queue.failedToCancelCurrentItem'),
              t('widgets.queue.couldNotCancelCurrentItem')
            )(outcome.error);
            return;
          // A press while one is in flight, or one an account change overtook, reports nothing.
          case 'busy':
          case 'superseded':
            return;
        }
      },
      'open-queue': () => {
        openQueue();
        return Promise.resolve();
      },
      'toggle-processor': async () => {
        const pause = !isPaused;

        await (pause ? queueCommands.pauseProcessor() : queueCommands.resumeProcessor())
          .then(() =>
            pause
              ? notify.success(
                  t('widgets.queue.processorPaused'),
                  t('widgets.queue.processorPausedDescription', { count: counts.pending })
                )
              : notify.success(t('widgets.queue.processorResumed'))
          )
          .then(() => refreshQueue())
          .catch(
            reportFailure(
              notify,
              pause ? t('widgets.queue.failedToPauseProcessor') : t('widgets.queue.failedToResumeProcessor'),
              t('widgets.queue.couldNotChangeProcessor')
            )
          );
      },
    };
  }, [
    cancelLocalRuns,
    counts,
    hasRunningItem,
    isConnected,
    isPaused,
    localProjectId,
    localUnsubmitted,
    notify,
    openQueue,
    queryClient,
    queryScope,
    scope,
    t,
  ]);

  return useMemo(
    () =>
      getQueueActionDescriptors({
        canManageProcessor,
        counts,
        cancelCurrentTarget,
        hasRunningItem,
        includeOpenQueue,
        isConnected,
        isPaused,
        localUnsubmitted,
        scope,
        t,
      }).map(({ confirmation, ...action }) => {
        const run = runners[action.id];

        return {
          ...action,
          trigger: confirmation
            ? () => {
                requestQueueConfirmation({ ...confirmation, onConfirm: run });
                return Promise.resolve();
              }
            : run,
        };
      }),
    [
      cancelCurrentTarget,
      canManageProcessor,
      counts,
      hasRunningItem,
      includeOpenQueue,
      isConnected,
      isPaused,
      localUnsubmitted,
      runners,
      scope,
      t,
    ]
  );
};

export const getQueueAction = (actions: readonly QueueAction[], id: QueueActionId): QueueAction | undefined =>
  actions.find((action) => action.id === id);

const QueueActionMenuItem = ({ action }: { action: QueueAction }) => (
  <Menu.Item
    data-danger={action.destructive ? '' : undefined}
    disabled={action.disabled}
    value={action.id}
    onClick={action.trigger}
  >
    <Icon as={action.icon} boxSize="3" />
    <Menu.ItemText>
      {action.label}
      {action.hint ? (
        <Text as="span" color="fg.muted" display="block" fontSize="xs">
          {action.hint}
        </Text>
      ) : null}
    </Menu.ItemText>
  </Menu.Item>
);

const GroupLabel = ({ children }: { children: string }) => (
  <Menu.ItemGroupLabel color="fg.subtle" fontSize="xs" textTransform="uppercase">
    {children}
  </Menu.ItemGroupLabel>
);

export const QueueMenuItems = ({ actions, label }: { actions: QueueAction[]; label?: string }) => {
  const inGroup = (group: QueueActionGroup) => actions.filter((action) => action.group === group);

  return (
    <>
      <Menu.ItemGroup>
        {label ? <GroupLabel>{label}</GroupLabel> : null}
        {inGroup('cancel').map((action) => (
          <QueueActionMenuItem key={action.id} action={action} />
        ))}
      </Menu.ItemGroup>
      <Menu.Separator />
      <Menu.ItemGroup>
        {inGroup('processor').map((action) => (
          <QueueActionMenuItem key={action.id} action={action} />
        ))}
      </Menu.ItemGroup>
    </>
  );
};
