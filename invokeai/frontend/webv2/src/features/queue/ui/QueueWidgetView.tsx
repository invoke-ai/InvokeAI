import type { QueueActivity } from '@features/queue/core/queueActivity';
import type { QueueQueryScope } from '@features/queue/core/types';

import { Box, Stack, VisuallyHidden } from '@chakra-ui/react';
import {
  getQueueTabRows,
  getQueueTabSequence,
  listsLocalRuns,
  QUEUE_TAB_PAGE,
  type QueueFilterId,
} from '@features/queue/core/queueTabs';
import { getShownRowCount } from '@features/queue/data/queueList';
import { useMountEffect } from '@platform/react/useMountEffect';
import { LIST_ROW_GAP_PX } from '@platform/ui/list/listLayout';
import { ListSectionHeader } from '@platform/ui/list/ListSectionHeader';
import { RetryBoundary } from '@platform/ui/RetryBoundary';
import { Scrollable } from '@platform/ui/Scrollable';
import { StatusWidgetChip } from '@platform/ui/StatusWidgetChip';
import { useQueryClient } from '@tanstack/react-query';
import { CloudOffIcon, ListOrderedIcon, PauseIcon, type LucideIcon } from 'lucide-react';
import {
  lazy,
  Suspense,
  useCallback,
  useEffectEvent,
  useMemo,
  useState,
  useSyncExternalStore,
  type ComponentProps,
  type ComponentType,
} from 'react';
import { useTranslation } from 'react-i18next';

import type * as LocalRunListExports from './LocalRunList';
import type { QueueLocalRun } from './QueueUiContext';

import { CurrentBatchSection } from './NowNextSection';
import { QueueFilterTabs } from './QueueFilterTabs';
import { findQueueListItem, loadMoreQueueRows, showQueueRows, useQueueList } from './queueListStore';
import { useQueueQueryScope, useShownLocalRuns } from './queueScope';
import { useQueueUi } from './QueueUiContext';
import { usePendingQueueItemReveal } from './queueUiStore';
import { RecentSection } from './RecentSection';
import { useQueueWidgetActivity } from './useQueueWidgetActivity';

type LocalRunListModule = Pick<typeof LocalRunListExports, 'LocalRunList'>;

type LocalRunListRows = ComponentType<ComponentProps<typeof LocalRunListExports.LocalRunList>>;

export interface LocalRunListLoader {
  /** Replaced on Retry, since `React.lazy` keeps its first rejection. */
  getSnapshot(): { Rows: LocalRunListRows };
  preload(): void;
  retry(): Promise<unknown>;
  subscribe(listener: () => void): () => void;
}

/** Loads with the first unaccepted run, not the widget; a failed import stays failed until Retry. */
export const createLocalRunListLoader = (importer: () => Promise<LocalRunListModule>): LocalRunListLoader => {
  const listeners = new Set<() => void>();
  let failed = false;
  let rows: Promise<{ default: typeof LocalRunListExports.LocalRunList }> | null = null;
  const load = () => {
    if (!rows) {
      const next = importer().then((module) => ({ default: module.LocalRunList }));
      rows = next;
      next.catch(() => {
        if (rows === next) {
          failed = true;
        }
      });
    }

    return rows;
  };
  let snapshot: { Rows: LocalRunListRows } = { Rows: lazy(load) };

  return {
    getSnapshot: () => snapshot,
    preload: () => {
      void load().catch(() => undefined);
    },
    retry: () => {
      if (failed) {
        failed = false;
        rows = null;
        snapshot = { Rows: lazy(load) };
        listeners.forEach((listener) => listener());
      }

      return load();
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
};

const localRunList = createLocalRunListLoader(() => import('./LocalRunList'));

/** Queue cannot import Workbench. */
export interface QueueWidgetRuntime {
  commands: {
    register(command: { handler: () => unknown; id: string; title: string }): () => void;
  };
}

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

  return <QueueContent region={region} runtime={runtime} />;
};

/** The Workbench's hotkey catalog binds `queue.recallAll` (A) to it, claimed only on a row offering recall. */
const QUEUE_RECALL_ALL_COMMAND = 'queue.recallAll';

/** The key goes to the focused element, so that is the row it names. */
const QueueRecallAllCommand = ({ runtime }: { runtime: QueueWidgetRuntime }) => {
  const { t } = useTranslation();
  const { recallAllFromItem } = useQueueUi();
  const scope = useQueueQueryScope();
  const client = useQueryClient();
  const recallFocusedItem = useEffectEvent(() => {
    const itemId = Number(
      document.activeElement?.closest('[data-queue-recall-item]')?.getAttribute('data-queue-recall-item')
    );
    const item = findQueueListItem(client, scope, itemId);

    if (item) {
      recallAllFromItem(item);
    }
  });

  /* eslint-disable react-hooks/rules-of-hooks -- useMountEffect is the repository's explicit useEffect wrapper */
  useMountEffect(() =>
    runtime.commands.register({
      handler: () => recallFocusedItem(),
      id: QUEUE_RECALL_ALL_COMMAND,
      title: t('widgets.queue.recallAll'),
    })
  );
  /* eslint-enable react-hooks/rules-of-hooks */

  return null;
};

const QueueContent = ({ region, runtime }: { region: QueueWidgetRegion; runtime: QueueWidgetRuntime }) => {
  const { i18n, t } = useTranslation();
  const [filter, setFilter] = useState<QueueFilterId>('all');
  const revealRequest = usePendingQueueItemReveal();
  const { activeProjectId, localRuns } = useQueueUi();
  const shownLocalRuns = useShownLocalRuns();
  const scope = useQueueQueryScope();
  const client = useQueryClient();
  const { extension, listing, loadState } = useQueueList();
  const shown = listing ? getShownRowCount(listing, extension, filter) : QUEUE_TAB_PAGE;
  const rows = useMemo(
    () => (listing ? getQueueTabRows(listing, filter, shown, shownLocalRuns.length) : null),
    [filter, listing, shown, shownLocalRuns.length]
  );
  const [handledRevealRequestId, setHandledRevealRequestId] = useState<number | null>(null);
  const changeFilter = useCallback(
    (next: QueueFilterId) => {
      setFilter(next);
      showQueueRows(client, scope, next, QUEUE_TAB_PAGE);
    },
    [client, scope]
  );
  // Stable per tab, so the end-of-list observer outlives each page.
  const loadMore = useCallback(
    (auto: boolean) => loadMoreQueueRows(client, scope, filter, auto),
    [client, filter, scope]
  );

  // Adjust the active tab during render so it cannot hide a requested item.
  if (revealRequest !== null && revealRequest.requestId !== handledRevealRequestId) {
    setHandledRevealRequestId(revealRequest.requestId);
    setFilter('all');
  }

  // Where All lists the requested item, once the widget's listing is read; -1 when it does not hold it.
  const revealIndex =
    revealRequest && listing && extension && filter === 'all'
      ? Object.values(getQueueTabSequence(listing, 'all'))
          .flat()
          .findIndex((item) => item.id === revealRequest.itemId)
      : null;

  // Sections bleed out of the list padding, so the extra row gap keeps row surfaces off the panel edges.
  return (
    <Stack gap="2" h="full" minH="0" pt="2">
      <QueueRecallAllCommand key={`${activeProjectId}:${region}:${i18n.language}`} runtime={runtime} />
      {localRuns.length > 0 ? <LocalRunListPreload rows={localRunList} /> : null}
      <Box flexShrink={0} px="2">
        <QueueFilterTabs localRunCount={shownLocalRuns.length} value={filter} onChange={changeFilter} />
      </Box>
      {revealRequest && revealIndex !== null && revealIndex >= shown ? (
        <ShowRevealedRow key={revealRequest.requestId} count={revealIndex + 1} scope={scope} />
      ) : null}
      <Scrollable flex="1" label={t('widgets.queue.items')} minH="0" overflowX="hidden">
        <Stack gap="3" pb="2" px={`calc(0.5rem + ${LIST_ROW_GAP_PX}px)`}>
          <LocalRunsSection filter={filter} rows={localRunList} runs={shownLocalRuns} />
          <CurrentBatchSection
            count={rows?.currentBatchCount}
            items={rows?.currentBatch ?? NO_ITEMS}
            revealRequest={revealRequest}
          />
          <RecentSection
            filter={filter}
            loadState={loadState}
            revealRequest={revealRequest}
            revealUnavailable={revealIndex === -1}
            rows={rows}
            onLoadMore={loadMore}
          />
        </Stack>
      </Scrollable>
    </Stack>
  );
};

const NO_ITEMS: never[] = [];

/** A revealed item past the rows All shows: show enough rows to reach it. */
const ShowRevealedRow = ({ count, scope }: { count: number; scope: QueueQueryScope }) => {
  const client = useQueryClient();

  useMountEffect(() => showQueueRows(client, scope, 'all', Math.ceil(count / QUEUE_TAB_PAGE) * QUEUE_TAB_PAGE));
  return null;
};

const LocalRunListPreload = ({ rows }: { rows: LocalRunListLoader }) => {
  useMountEffect(rows.preload);
  return null;
};

/** The backend has no row for these, so this is the only place to see why they wait and cancel them. */
export const LocalRunsSection = ({
  filter,
  rows,
  runs,
}: {
  filter: QueueFilterId;
  rows: LocalRunListLoader;
  runs: readonly QueueLocalRun[];
}) => {
  const { t } = useTranslation();
  const current = useSyncExternalStore(rows.subscribe, rows.getSnapshot, rows.getSnapshot);
  const isListed = runs.length > 0 && listsLocalRuns(filter);

  return (
    <>
      <LocalRunAnnouncements runs={runs} />
      {isListed ? (
        // Row surfaces bleed into the widget padding so their content lines up with the controls above.
        <Stack gap="1" mx="-2">
          <ListSectionHeader count={runs.length} label={t('widgets.queue.localRuns.title')} />
          <RetryBoundary
            message={t('widgets.queue.localRuns.loadFailed')}
            retry={rows.retry}
            retryLabel={t('common.retry')}
          >
            <Suspense fallback={null}>
              <current.Rows filter={filter} runs={runs} />
            </Suspense>
          </RetryBoundary>
        </Stack>
      ) : null}
    </>
  );
};

const RETRY_ANNOUNCEMENT_KEYS = {
  error: 'widgets.queue.localRuns.announcement.error',
  'server-error': 'widgets.queue.localRuns.announcement.serverError',
  unavailable: 'widgets.queue.localRuns.announcement.unavailable',
  unreachable: 'widgets.queue.localRuns.announcement.unreachable',
} satisfies Record<NonNullable<QueueLocalRun['retry']>['reason'], string>;

/**
 * One line per retried run keyed by its reason, so it speaks only when retrying starts or the reason changes.
 * Stays mounted whatever the filter: a region inserted with its text is not announced.
 */
const LocalRunAnnouncements = ({ runs }: { runs: readonly QueueLocalRun[] }) => {
  const { t } = useTranslation();

  return (
    <VisuallyHidden aria-atomic="false" aria-live="polite" as="div" role="status">
      {runs.map((run) =>
        run.retry ? (
          <div key={`${run.projectId}:${run.id}:${run.retry.reason}`}>
            {t(RETRY_ANNOUNCEMENT_KEYS[run.retry.reason], {
              name: run.label || t('widgets.queue.localRuns.untitled'),
            })}
          </div>
        ) : null
      )}
    </VisuallyHidden>
  );
};

const chipIcons = {
  idle: ListOrderedIcon,
  'loading-model': ListOrderedIcon,
  offline: CloudOffIcon,
  paused: PauseIcon,
  running: ListOrderedIcon,
} satisfies Record<QueueActivity, LucideIcon>;

const QueueStatusChip = () => {
  const { t } = useTranslation();
  const { activity, inProgress, loadingModel, pending } = useQueueWidgetActivity();
  const openCount = inProgress + pending;
  const label =
    activity === 'offline'
      ? t('widgets.queueStatus.offline', { count: openCount })
      : activity === 'paused'
        ? t('widgets.queueStatus.paused', { count: openCount })
        : activity === 'loading-model'
          ? t('widgets.queue.loadingModel', { model: loadingModel })
          : inProgress > 0
            ? t('widgets.queue.generating', { count: inProgress })
            : t('widgets.queue.queued', { count: pending });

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
