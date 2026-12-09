import { Stack, VisuallyHidden } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { ListSectionHeader } from '@platform/ui/list/ListSectionHeader';
import { RetryBoundary } from '@platform/ui/RetryBoundary';
import { lazy, Suspense, useSyncExternalStore, type ComponentProps, type ComponentType } from 'react';
import { useTranslation } from 'react-i18next';

import type * as LocalRunListExports from './LocalRunList';
import type { QueueLocalRun } from './QueueUiContext';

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

export const localRunList = createLocalRunListLoader(() => import('./LocalRunList'));

export const LocalRunListPreload = ({ rows }: { rows: LocalRunListLoader }) => {
  useMountEffect(rows.preload);
  return null;
};

/** The backend has no row for these, so this is the only place to see why they wait and cancel them. */
export const LocalRunsSection = ({
  getFallbackFocus,
  rows,
  runs,
}: {
  getFallbackFocus?: () => HTMLElement | null;
  rows: LocalRunListLoader;
  runs: readonly QueueLocalRun[];
}) => {
  const { t } = useTranslation();
  const current = useSyncExternalStore(rows.subscribe, rows.getSnapshot, rows.getSnapshot);

  return runs.length > 0 ? (
    // Row surfaces bleed into the lane padding so their content lines up with the rows below.
    <Stack gap="1" mx="-2">
      <ListSectionHeader count={runs.length} label={t('widgets.queue.localRuns.title')} />
      <RetryBoundary
        message={t('widgets.queue.localRuns.loadFailed')}
        retry={rows.retry}
        retryLabel={t('common.retry')}
      >
        <Suspense fallback={null}>
          <current.Rows getFallbackFocus={getFallbackFocus} runs={runs} />
        </Suspense>
      </RetryBoundary>
    </Stack>
  ) : null;
};

const RETRY_ANNOUNCEMENT_KEYS = {
  error: 'widgets.queue.localRuns.announcement.error',
  'server-error': 'widgets.queue.localRuns.announcement.serverError',
  unavailable: 'widgets.queue.localRuns.announcement.unavailable',
  unreachable: 'widgets.queue.localRuns.announcement.unreachable',
} satisfies Record<NonNullable<QueueLocalRun['retry']>['reason'], string>;

/**
 * One line per retried run keyed by its reason, so it speaks only when retrying starts or the reason changes.
 * Stays mounted while the rows scroll or collapse away: a region inserted with its text is not announced.
 */
export const LocalRunAnnouncements = ({ runs }: { runs: readonly QueueLocalRun[] }) => {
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
