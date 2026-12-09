/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { QueueBand, QueueBatchSummary, QueueHistoryFilter, QueueLaneSection } from '@features/queue/core/lane';

import { Box, HStack, Icon, Portal, Stack, Text, VisuallyHidden, type BoxProps } from '@chakra-ui/react';
import {
  DndContext,
  DragOverlay,
  getClientRect,
  MouseSensor,
  pointerWithin,
  useDroppable,
  useSensor,
  useSensors,
  type Announcements,
  type DragEndEvent,
  type DragOverEvent,
  type DragStartEvent,
  type MeasuringConfiguration,
} from '@dnd-kit/core';
import { getQueueBatchIdentity } from '@features/queue/core/lane';
import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueKeys } from '@features/queue/data/queries';
import {
  LocalRunAnnouncements,
  LocalRunListPreload,
  LocalRunsSection,
  localRunList,
} from '@features/queue/ui/LocalRunsSection';
import { useIsProcessorPaused } from '@features/queue/ui/queueDataStore';
import { useQueueQueryScope, useShownLocalRuns } from '@features/queue/ui/queueScope';
import { useQueueUi, type QueueWidgetRuntime } from '@features/queue/ui/QueueUiContext';
import {
  clearPendingQueueItemReveal,
  usePendingQueueItemReveal,
  type QueueItemRevealRequest,
} from '@features/queue/ui/queueUiStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import { LoadError } from '@platform/ui/LoadError';
import { useMenuPart } from '@platform/ui/Menu';
import { Scrollable } from '@platform/ui/Scrollable';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { CloudOffIcon } from 'lucide-react';
import {
  useCallback,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from 'react';
import { defaultRangeExtractor, useVirtualizer, type Range } from 'react-hook-tanstack-virtual';
import { useTranslation } from 'react-i18next';

import type { BatchActions } from './laneActions';

import { BAND_ACTION_KEYS } from './BatchMenus';
import {
  BatchRow,
  openedBatch,
  RAIL_INDENT,
  type BatchDragData,
  type BatchLaneRow,
  type BatchRowContext,
} from './BatchRow';
import { getBatchRecallTarget, getDemoteTarget, getPromoteTarget, useBatchActions } from './laneActions';
import { formatTimeAgo } from './laneFormat';
import { buildLaneRows, type LaneRow, type LaneSectionData } from './laneRows';
import { LaneSectionHeader, PausedBadge } from './LaneSectionHeader';
import { readQueueLaneState, type QueueLaneState } from './laneState';
import { ThinProgress, useRunningItemLine } from './RunningItemRow';
import { findLoadedBatchItem } from './useBatchItems';
import { useLaneQueuedCounts, useLaneSection, useStickyNowIds, type LaneSection } from './useLaneData';

const PAUSED_KEYS = {
  admin: 'widgets.queue.lane.paused.everyone',
  member: 'widgets.queue.lane.paused.byAdmin',
  single: 'widgets.queue.lane.paused.single',
} as const;

const EMPTY_KEYS = {
  history: 'widgets.queue.lane.empty.history',
  next: 'widgets.queue.lane.empty.next',
  now: 'widgets.queue.lane.empty.now',
} satisfies Record<QueueLaneSection, string>;

const ESTIMATED_HEIGHTS: Record<LaneRow['kind'], number> = {
  'band-label': 24,
  'band-zone': 26,
  batch: 44,
  header: 36,
  'local-runs': 80,
  more: 36,
  others: 24,
  owner: 24,
  state: 28,
};

const RAIL_ROWS: readonly LaneRow['kind'][] = ['batch', 'band-label', 'band-zone'];

const rowSection = (row: LaneRow): QueueLaneSection | null =>
  'section' in row
    ? row.section
    : row.kind === 'others' ||
        row.kind === 'owner' ||
        row.kind === 'band-label' ||
        row.kind === 'band-zone' ||
        row.kind === 'local-runs'
      ? 'next'
      : null;

/** The board's breakpoint is 720px; a right panel at its 720px maximum gives the widget a little less. */
const INSPECTOR_MIN_WIDTH_PX = 680;
const LANE_COLUMN_WIDTH = '340px';

const BAND_LABEL_KEYS = {
  first: 'widgets.queue.lane.firstBand',
  last: 'widgets.queue.lane.lastBand',
  normal: 'widgets.queue.lane.normalBand',
} satisfies Record<QueueBand, string>;

const NO_PENDING_BANDS: ReadonlyMap<string, QueueBand> = new Map();

// Virtual rows are placed by transform, which dnd-kit's default droppable measure removes.
const MEASURING: MeasuringConfiguration = { droppable: { measure: (element) => getClientRect(element) } };

/** Dropping on its own band moves a batch only when it can rise within First. */
const isBandMove = (row: BatchLaneRow, band: QueueBand): boolean =>
  band !== row.band || getPromoteTarget(row.band, row.firstRank) === band;

const dragDataOf = (entity: { data: { current?: unknown } } | null): BatchDragData | null =>
  (entity?.data.current as BatchDragData | undefined) ?? null;

const dropBandOf = (entity: { data: { current?: unknown } } | null): QueueBand | null =>
  (entity?.data.current as { band?: QueueBand | null } | undefined)?.band ?? null;

const estimateRowHeight = (row: LaneRow | undefined): number => {
  if (row?.kind !== 'batch') {
    return row ? ESTIMATED_HEIGHTS[row.kind] : 0;
  }

  return row.section === 'now' ? 44 + row.batch.running.length * 40 : row.section === 'history' ? 84 : 44;
};

const isRailRow = (row: LaneRow | undefined, section: QueueLaneSection | null): boolean =>
  row !== undefined && RAIL_ROWS.includes(row.kind) && rowSection(row) === section;

const RAIL_LINE = { bg: 'border', content: '""', left: '6px', position: 'absolute', w: '1px' } as const;

const railCss = (isFirst: boolean, isLast: boolean, hasMarker: boolean) => ({
  '&::before': isFirst ? undefined : { ...RAIL_LINE, height: hasMarker ? '2px' : '100%', top: '0' },
  '&::after': isLast || !hasMarker ? undefined : { ...RAIL_LINE, bottom: '0', top: '15px' },
});

const MINUTE_MS = 60_000;
const subscribeToMinutes = (notify: () => void) => {
  const timer = setInterval(notify, MINUTE_MS / 2);
  return () => clearInterval(timer);
};
const getMinute = () => Math.floor(Date.now() / MINUTE_MS) * MINUTE_MS;

interface ZoneEdge {
  isFirst: boolean;
  isLast: boolean;
  isTarget: boolean;
}

/** A virtual row; while a batch is dragged, rows of its owner's Up next are drop targets for their band. */
const LaneRowSlot = ({
  children,
  dropBand,
  measureRef,
  rowKey,
  zone,
  ...boxProps
}: BoxProps & {
  dropBand: QueueBand | null;
  measureRef: (node: HTMLDivElement | null) => void;
  rowKey: string;
  zone: ZoneEdge | null;
}) => {
  const { setNodeRef } = useDroppable({ data: { band: dropBand }, disabled: dropBand === null, id: rowKey });
  const ref = useCallback(
    (node: HTMLDivElement | null) => {
      measureRef(node);
      setNodeRef(node);
    },
    [measureRef, setNodeRef]
  );

  return (
    <Box ref={ref} {...boxProps}>
      {zone ? (
        <Box
          aria-hidden
          borderBottomWidth={zone.isLast ? '1px' : '0'}
          borderColor={zone.isTarget ? 'accent.solid' : 'border.emphasized'}
          borderStyle={zone.isTarget ? 'solid' : 'dashed'}
          borderTopWidth={zone.isFirst ? '1px' : '0'}
          borderXWidth="1px"
          bottom={zone.isLast ? '1' : '0'}
          left="-1.5"
          pointerEvents="none"
          position="absolute"
          right="-1.5"
          roundedBottom={zone.isLast ? 'md' : undefined}
          roundedTop={zone.isFirst ? 'md' : undefined}
          top="0"
        />
      ) : null}
      {children}
    </Box>
  );
};

const BandLabel = ({ band, isTarget = false }: { band: QueueBand; isTarget?: boolean }) => {
  const { t } = useTranslation();

  return (
    <Text color={isTarget ? 'accent.fg' : 'fg.muted'} fontSize="sm" pb="1" pt="1">
      {t(BAND_LABEL_KEYS[band])}
    </Text>
  );
};

const DragGhost = ({ data, overBand }: { data: BatchDragData; overBand: QueueBand | null }) => {
  const { t } = useTranslation();
  const action = overBand && isBandMove(data.row, overBand) ? t(BAND_ACTION_KEYS[overBand]) : null;

  return (
    <Stack
      bg="bg.panel"
      borderColor="accent.solid"
      borderWidth="1px"
      boxShadow="md"
      cursor="grabbing"
      gap="0"
      px="2"
      py="1.5"
      rounded="md"
    >
      <Text fontSize="md" fontWeight="600" truncate>
        {data.title}
      </Text>
      {action ? (
        <Text color="accent.fg" fontSize="sm" truncate>
          {action}
        </Text>
      ) : null}
    </Stack>
  );
};

const RunningSummary = ({ isPaused, item }: { isPaused: boolean; item: QueueBatchSummary['running'][number] }) => {
  const { line, ratio } = useRunningItemLine(item, isPaused);

  return (
    <HStack flexShrink={0} gap="1.5">
      <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" whiteSpace="nowrap">
        {line}
      </Text>
      <Box w="8">
        <ThinProgress label={line} ratio={ratio} />
      </Box>
    </HStack>
  );
};

const NowSummary = ({ batches, isPaused }: { batches: readonly QueueBatchSummary[]; isPaused: boolean }) => {
  const items = batches.flatMap((batch) => batch.running);

  return items.length > 0 ? (
    <HStack gap="3" overflow="hidden">
      {items.map((item) => (
        <RunningSummary key={item.itemId} isPaused={isPaused} item={item} />
      ))}
    </HStack>
  ) : null;
};

const SummaryText = ({ children }: { children: ReactNode }) => (
  <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" truncate>
    {children}
  </Text>
);

/** Collapsed Up next reads nothing, so it summarizes only what the status read knows. */
const NextSummary = ({ others }: { others: number }) => {
  const { t } = useTranslation();

  return others > 0 ? <SummaryText>{t('widgets.queue.lane.others', { count: others })}</SummaryText> : null;
};

const HistorySummary = ({ history, isFiltered }: { history: LaneSection; isFiltered: boolean }) => {
  const { i18n, t } = useTranslation();
  const minute = useSyncExternalStore(subscribeToMinutes, getMinute, getMinute);
  // A filtered list's newest batch is not the last one to finish.
  const finishedAt = isFiltered ? null : history.data.batches[0]?.completedAt;
  const ago = finishedAt ? formatTimeAgo(finishedAt, i18n.language, minute) : null;
  const failed = history.totals?.failed ?? 0;

  return (
    <SummaryText>
      {failed > 0 ? (
        <Text as="span" color="fg.error">
          {t('widgets.queue.lane.summary.failed', { count: failed })}
        </Text>
      ) : null}
      {failed > 0 && ago ? ' · ' : null}
      {ago ? t('widgets.queue.lane.summary.lastFinished', { time: ago }) : null}
    </SummaryText>
  );
};

/** Every section that failed to load, in lane order; the first one speaks and retries for all of them. */
const ErrorRow = ({
  failed,
  section,
  sections,
}: {
  failed: readonly QueueLaneSection[];
  section: QueueLaneSection;
  sections: Record<QueueLaneSection, LaneSection>;
}) => {
  const { t } = useTranslation();
  const [isRetrying, setIsRetrying] = useState(false);

  if (failed[0] !== section) {
    return (
      <Text color="fg.muted" fontSize="sm" pb="2" ps={RAIL_INDENT}>
        {t('widgets.queue.lane.loadFailed')}
      </Text>
    );
  }

  return (
    <Box pb="2" ps={RAIL_INDENT}>
      <LoadError
        isRetrying={isRetrying}
        layout="inline"
        message={t(failed.length > 1 ? 'widgets.queue.lane.laneLoadFailed' : 'widgets.queue.lane.loadFailed')}
        size="sm"
        onRetry={() => {
          setIsRetrying(true);
          void Promise.all(failed.map((name) => sections[name].refetch())).finally(() => setIsRetrying(false));
        }}
      />
    </Box>
  );
};

const LoadingRow = () => {
  const { t } = useTranslation();

  return (
    <Stack aria-busy="true" aria-label={t('common.loading')} gap="1.5" pb="2" ps={RAIL_INDENT} role="status">
      <Box bg="bg.muted" h="2.5" rounded="sm" w="60%" />
      <Box bg="bg.muted" h="2" rounded="sm" w="35%" />
    </Stack>
  );
};

const EmptyRow = ({ isWholeLaneEmpty, section }: { isWholeLaneEmpty: boolean; section: QueueLaneSection }) => {
  const { t } = useTranslation();

  return (
    <Text color="fg.muted" fontSize="sm" pb="2" ps={RAIL_INDENT}>
      {t(isWholeLaneEmpty && section === 'next' ? 'widgets.queue.lane.empty.lane' : EMPTY_KEYS[section])}
    </Text>
  );
};

const MoreRow = ({ section }: { section: LaneSection }) => {
  const { t } = useTranslation();

  if (section.isNextPageError) {
    return (
      <Box pb="2" ps={RAIL_INDENT}>
        <LoadError
          isRetrying={section.isFetchingNextPage}
          layout="inline"
          message={t('widgets.queue.lane.moreFailed')}
          size="sm"
          onRetry={section.fetchNextPage}
        />
      </Box>
    );
  }

  return (
    <Box pb="2" ps={RAIL_INDENT}>
      {/* Mounts again once the section is idle, so a page a reset or refetch displaced is asked for after it. */}
      {section.isFetching ? null : <MoreTrigger onReach={section.fetchNextPage} />}
      <Button
        color="fg.muted"
        loading={section.isFetchingNextPage}
        size="xs"
        variant="ghost"
        onClick={section.fetchNextPage}
      >
        {t('widgets.queue.lane.loadMore')}
      </Button>
    </Box>
  );
};

const MoreTrigger = ({ onReach }: { onReach: () => void }) => {
  useMountEffect(onReach);
  return null;
};

type RevealTarget = { identity: string; itemId: number | null; section: QueueLaneSection };

/** The earliest section holding the batch; a legacy id two owners share resolves to the viewer's. */
const locateBatch = (
  batchId: string,
  viewerUserId: string | null,
  sections: readonly (readonly [QueueLaneSection, readonly QueueBatchSummary[]])[]
): Omit<RevealTarget, 'itemId'> | null => {
  const found = sections.flatMap(([section, batches]) =>
    batches.filter((batch) => batch.batchId === batchId).map((batch) => ({ batch, section }))
  );
  const pick = found.find(({ batch }) => batch.userId === viewerUserId) ?? found[0];

  return pick ? { identity: getQueueBatchIdentity(pick.batch), section: pick.section } : null;
};

const SettleReveal = ({ onSettle, requestId }: { onSettle: () => void; requestId: number }) => {
  useMountEffect(() => {
    if (clearPendingQueueItemReveal(requestId)) {
      onSettle();
    }
  });

  return null;
};

const RevealConsumer = ({
  history,
  next,
  now,
  nowBatches,
  request,
  onReveal,
}: {
  history: LaneSectionData;
  next: LaneSectionData;
  now: LaneSectionData;
  nowBatches: readonly QueueBatchSummary[];
  request: QueueItemRevealRequest;
  onReveal: (target: RevealTarget) => void;
}) => {
  const { t } = useTranslation();
  const { currentUserId, notify } = useQueueUi();
  const { itemId } = request;
  const batchQuery = useQuery({
    enabled: itemId !== undefined,
    queryFn: async () => (itemId === undefined ? null : ((await queueBackend.getItem(itemId)).batchId ?? null)),
    queryKey: [...queueKeys.all, 'reveal-batch', itemId],
    retry: false,
    staleTime: Number.POSITIVE_INFINITY,
  });
  const batchId = request.batchId ?? batchQuery.data ?? null;
  const isBatchKnown = request.batchId !== undefined || batchQuery.isSuccess;
  const located = batchId
    ? locateBatch(batchId, currentUserId, [
        ['now', nowBatches],
        ['next', next.batches],
        ['history', history.batches],
      ])
    : null;
  const isSettled = [now, next, history].every((data) => data.status !== 'pending');

  if (located) {
    return (
      <SettleReveal requestId={request.requestId} onSettle={() => onReveal({ ...located, itemId: itemId ?? null })} />
    );
  }

  if (batchQuery.isError || (isBatchKnown && (batchId === null || isSettled))) {
    return (
      <SettleReveal
        requestId={request.requestId}
        onSettle={() =>
          notify.info(
            itemId === undefined
              ? t('widgets.queue.revealBatchUnavailable')
              : t('widgets.queue.revealUnavailable', { id: itemId }),
            t('widgets.queue.revealUnavailableDescription')
          )
        }
      />
    );
  }

  return null;
};

const ScrollToRow = ({
  index,
  onDone,
  scrollToIndex,
}: {
  index: number;
  onDone: () => void;
  scrollToIndex: (index: number) => void;
}) => {
  useMountEffect(() => {
    scrollToIndex(index);
    onDone();
  });

  return null;
};

const useBandMoves = (actions: BatchActions) => {
  const [pendingBands, setPendingBands] = useState(NO_PENDING_BANDS);
  const latestMoves = useRef(new Map<string, number>());
  const moveCount = useRef(0);
  const laneActions = useMemo<BatchActions>(
    () => ({
      ...actions,
      setBand: (batch, band) => {
        const move = ++moveCount.current;
        const identity = getQueueBatchIdentity(batch);

        latestMoves.current.set(identity, move);
        setPendingBands((current) => new Map(current).set(identity, band));

        return actions.setBand(batch, band).finally(() => {
          if (latestMoves.current.get(identity) === move) {
            latestMoves.current.delete(identity);
            setPendingBands((current) => {
              const remaining = new Map(current);
              remaining.delete(identity);
              return remaining;
            });
          }
        });
      },
    }),
    [actions]
  );

  return { laneActions, pendingBands };
};

/** The batch the Alt+arrow keys move: the focused one when focus is in a batch, else the open one; Up next only. */
const findKeyboardBatch = (rows: readonly LaneRow[], openIdentity: string | null): BatchLaneRow | undefined => {
  const focusedKey = document.activeElement?.closest('[data-lane-row]')?.getAttribute('data-lane-row');
  const focused = rows.find((row): row is BatchLaneRow => row.kind === 'batch' && row.key === focusedKey);
  const row =
    focused ??
    rows.find(
      (candidate): candidate is BatchLaneRow =>
        candidate.kind === 'batch' && getQueueBatchIdentity(candidate.batch) === openIdentity
    );

  return row?.section === 'next' ? row : undefined;
};

const titleOf = (viewport: HTMLElement | null, rowKey: string): HTMLElement | null =>
  viewport?.querySelector<HTMLElement>(`[data-lane-row="${CSS.escape(rowKey)}"] button[aria-expanded]`) ?? null;

const focusBatchTitle = (viewport: HTMLElement | null, rowKey: string) =>
  titleOf(viewport, rowKey)?.focus({ preventScroll: true });

interface FocusedRow {
  index: number;
  key: string;
  section: QueueLaneSection | null;
}

const OVERLAY_SELECTOR = '[role="dialog"], [role="alertdialog"], [role="menu"]';

/** Where focus goes when its row left: the row's neighbour in its section, else the section's header. */
const fallbackFocusOf = (viewport: HTMLElement | null, rows: readonly LaneRow[], lost: FocusedRow) => {
  const isNeighbour = (row: LaneRow) => row.kind === 'batch' && row.section === lost.section;
  const neighbour = rows.slice(lost.index).find(isNeighbour) ?? rows.slice(0, lost.index).reverse().find(isNeighbour);

  return (
    (neighbour ? titleOf(viewport, neighbour.key) : null) ??
    viewport?.querySelector<HTMLElement>(`[data-lane-section-header="${lost.section}"]`) ??
    null
  );
};

export const QueueLaneView = ({ runtime }: { runtime: QueueWidgetRuntime }) => {
  const { t } = useTranslation();
  const { canManageProcessor, currentUserId, isConnected, localRuns, recallBatch, viewer } = useQueueUi();
  const queryClient = useQueryClient();
  const scope = useQueueQueryScope();
  const [laneState, setLaneState] = useState(() => readQueueLaneState(runtime.state.getSnapshot()));
  // Open batch and scroll target, by `getQueueBatchIdentity`: Everyone's view can show one legacy id per owner.
  const [pickedIdentity, setPickedIdentity] = useState<string | null>(null);
  const openedPart = useMenuPart(openedBatch);
  const opened = openedPart.status === 'loaded' ? openedPart.part : null;
  // A batch shows open once its card has loaded, so it never opens empty.
  const openIdentity = opened ? pickedIdentity : null;
  const [selectedItemId, setSelectedItemId] = useState<number | null>(null);
  const [scrollTarget, setScrollTarget] = useState<string | null>(null);
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  // The last row focus was in; kept when focus leaves for a dialog, so focus has somewhere to land if the row goes.
  const lastFocused = useRef<FocusedRow | null>(null);
  // A focused row that left while the lane's confirmation held focus; the confirmation places focus as it closes.
  const lostToDialog = useRef<FocusedRow | null>(null);
  const shownRows = useRef<readonly LaneRow[]>([]);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const returnFocus = useCallback(() => {
    const lost = lostToDialog.current ?? lastFocused.current;

    lostToDialog.current = null;

    if (!lost) {
      return null;
    }

    return shownRows.current.some((row) => row.key === lost.key)
      ? titleOf(viewportRef.current, lost.key)
      : fallbackFocusOf(viewportRef.current, shownRows.current, lost);
  }, []);
  // Collapsed Now and History keep reading: their summaries and the History total have no live source but their reads.
  const now = useLaneSection('now', scope);
  const next = useLaneSection('next', scope, null, { enabled: !laneState.collapsed.includes('next') });
  const history = useLaneSection('history', scope, laneState.historyFilter);
  const nowIds = useStickyNowIds(scope);
  const queued = useLaneQueuedCounts(scope, viewer !== 'single');
  const shownLocalRuns = useShownLocalRuns();
  const isPaused = useIsProcessorPaused();
  const { laneActions: actions, pendingBands } = useBandMoves(useBatchActions(returnFocus));
  const reveal = usePendingQueueItemReveal();
  const inspectorId = useId();
  const [isWide, setIsWide] = useState(false);
  const [drag, setDrag] = useState<BatchDragData | null>(null);
  const [overBand, setOverBand] = useState<QueueBand | null>(null);
  const announcedBand = useRef<QueueBand | null>(null);
  const sensors = useSensors(useSensor(MouseSensor, { activationConstraint: { distance: 6 } }));
  const observeWidth = useCallback((node: HTMLDivElement | null) => {
    if (!node) {
      return undefined;
    }

    const observer = new ResizeObserver(([entry]) => {
      if (entry) {
        setIsWide(entry.contentRect.width >= INSPECTOR_MIN_WIDTH_PX);
      }
    });

    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const groupByOwner = scope.owner === 'all';
  const { collapsed, historyFilter } = laneState;

  const updateLaneState = (nextState: QueueLaneState) => {
    setLaneState(nextState);
    runtime.state.patch({ collapsed: [...nextState.collapsed], historyFilter: nextState.historyFilter });
  };
  const toggleSection = (section: QueueLaneSection) =>
    updateLaneState({
      ...laneState,
      collapsed: collapsed.includes(section) ? collapsed.filter((value) => value !== section) : [...collapsed, section],
    });
  const setHistoryFilter = (value: QueueHistoryFilter | null) =>
    updateLaneState({ ...laneState, historyFilter: value });
  // The toggled title's row, held in place while the batch open above it closes.
  const heldRowKey = useRef<string | null>(null);
  const toggleBatch = useCallback((batch: QueueBatchSummary, title: HTMLElement) => {
    const identity = getQueueBatchIdentity(batch);

    heldRowKey.current = title.closest<HTMLElement>('[data-lane-row]')?.dataset.laneRow ?? null;
    openedBatch.load();
    // A click while the card loads, or after it failed to, opens rather than closes.
    setPickedIdentity((current) =>
      current === identity && openedBatch.getSnapshot().status === 'loaded' ? null : identity
    );
    setSelectedItemId(null);
  }, []);

  const dragOwner = drag?.row.batch.userId ?? null;
  const rows = useMemo(
    () =>
      buildLaneRows({
        bandZonesFor: dragOwner,
        collapsed,
        groupByOwner,
        hasLocalRuns: shownLocalRuns.length > 0,
        history: history.data,
        next: next.data,
        now: now.data,
        nowIds,
        othersCount: queued.others,
        pendingBands,
        viewerUserId: currentUserId,
      }),
    [
      collapsed,
      currentUserId,
      dragOwner,
      groupByOwner,
      history.data,
      next.data,
      now.data,
      nowIds,
      pendingBands,
      queued.others,
      shownLocalRuns.length,
    ]
  );
  const openRow = openIdentity
    ? rows.find((row): row is BatchLaneRow => row.kind === 'batch' && getQueueBatchIdentity(row.batch) === openIdentity)
    : undefined;
  const inspectorRow = isWide ? openRow : undefined;
  const rowContext = useMemo<BatchRowContext>(
    () => ({
      actions,
      canPause: canManageProcessor,
      inspectorId: isWide ? inspectorId : null,
      isPaused,
      opened,
      showOwner: groupByOwner,
      viewer,
      viewerUserId: currentUserId,
      onSelectItem: setSelectedItemId,
      onToggle: toggleBatch,
    }),
    [
      actions,
      canManageProcessor,
      currentUserId,
      groupByOwner,
      inspectorId,
      isPaused,
      isWide,
      opened,
      toggleBatch,
      viewer,
    ]
  );

  const keptIndexes = useMemo(
    () =>
      [openRow?.key ?? null, drag?.row.key ?? null, focusedKey]
        .map((key) => (key ? rows.findIndex((row) => row.key === key) : -1))
        .filter((index) => index >= 0),
    [drag, focusedKey, openRow, rows]
  );
  // The virtualizer re-renders whenever an option's identity changes, so each one is stable.
  const estimateSize = useCallback((index: number) => estimateRowHeight(rows[index]), [rows]);
  const getItemKey = useCallback((index: number) => rows[index]?.key ?? index, [rows]);
  const getScrollElement = useCallback(() => viewportRef.current, []);
  const rangeExtractor = useCallback(
    (range: Range) =>
      [...new Set([...defaultRangeExtractor(range), ...keptIndexes])].sort((left, right) => left - right),
    [keptIndexes]
  );
  const virtualizer = useVirtualizer({
    count: rows.length,
    estimateSize,
    getItemKey,
    getScrollElement,
    overscan: 6,
    rangeExtractor,
    useFlushSync: false,
  });

  const moveKeyboardBatch = useEffectEvent((direction: 'promote' | 'demote') => {
    const row = findKeyboardBatch(rows, openIdentity);

    if (!row) {
      return;
    }

    const band = direction === 'promote' ? getPromoteTarget(row.band, row.firstRank) : getDemoteTarget(row.band);

    if (band) {
      void actions.setBand(row.batch, band);
    }
  });

  // The catalog sends A here only while focus is inside the open batch, which carries `data-queue-recall-item`.
  const recallOpenBatch = useEffectEvent(() => {
    const row = openRow;

    if (row) {
      const picked =
        selectedItemId === null ? null : findLoadedBatchItem(queryClient, row.batch.batchId, selectedItemId);

      recallBatch(getBatchRecallTarget(row.batch, picked), 'all');
    }
  });

  /* eslint-disable react-hooks/rules-of-hooks -- useMountEffect is the repository's explicit useEffect wrapper */
  useMountEffect(() => {
    const unregister = [
      runtime.commands.register({
        handler: () => recallOpenBatch(),
        id: 'queue.recallAll',
        title: t('widgets.queue.lane.recall.all'),
      }),
      runtime.commands.register({
        handler: () => moveKeyboardBatch('promote'),
        id: 'queue.promoteBatch',
        title: t('widgets.queue.lane.promote'),
      }),
      runtime.commands.register({
        handler: () => moveKeyboardBatch('demote'),
        id: 'queue.demoteBatch',
        title: t('widgets.queue.lane.demoteShort'),
      }),
    ];

    return () => unregister.forEach((dispose) => dispose());
  });
  /* eslint-enable react-hooks/rules-of-hooks */

  const revealBatch = ({ identity, itemId, section }: RevealTarget) => {
    openedBatch.load();
    setPickedIdentity(identity);
    setSelectedItemId(itemId);
    setScrollTarget(identity);

    if (collapsed.includes(section)) {
      updateLaneState({ ...laneState, collapsed: collapsed.filter((value) => value !== section) });
    }
  };
  const scrollIndex = scrollTarget
    ? rows.findIndex((row) => row.kind === 'batch' && getQueueBatchIdentity(row.batch) === scrollTarget)
    : -1;

  // Rows above the view arrive, leave and resize while a reader is scrolled into the lane, and opening a batch closes
  // the one open above it: the row at the top of the view, or the toggled title, stays where it was. One correction per
  // commit, before paint, from the virtualizer's measurements; virtual-core absorbs later re-measures above the fold.
  const lastView = useRef<{ items: typeof virtualizer.virtualItems; rows: readonly LaneRow[]; scrollTop: number }>(
    null
  );
  const isScrollPending = scrollIndex >= 0 || reveal !== null;
  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    const previous = lastView.current;
    const held = heldRowKey.current;

    heldRowKey.current = null;

    // The render before the virtualizer takes new rows lays out the old ones, at the old height: correcting there clamps.
    if (!viewport || virtualizer.options.getItemKey !== getItemKey) {
      return;
    }

    const scrollTop = viewport.scrollTop;

    // A scroll since the last commit is the reader's or a reveal's, and wins.
    if (
      previous &&
      scrollTop > 0 &&
      scrollTop === previous.scrollTop &&
      !isScrollPending &&
      (held !== null || previous.rows !== rows)
    ) {
      const anchor = previous.items.find((item) => (held === null ? item.end > scrollTop : item.key === held));

      if (anchor) {
        if (held !== null && previous.rows === rows) {
          // The batch that closed shrank in this commit; measure it now, not after paint.
          viewport.querySelectorAll<HTMLElement>('[data-lane-row]').forEach((node) => virtualizer.measureElement(node));
        }

        const moved = virtualizer.takeSnapshot().find((item) => item.key === anchor.key);
        const target = moved ? moved.start + scrollTop - anchor.start : scrollTop;

        // Measuring may already have scrolled by the same amount, which virtual-core does for rows wholly above the fold.
        // A plain write, not `scrollToOffset`: that command keeps reconciling to its target and would undo a reader's scroll.
        if (Math.abs(target - viewport.scrollTop) >= 1) {
          viewport.scrollTop = target;
        }
      }
    }

    lastView.current = { items: virtualizer.virtualItems, rows, scrollTop: viewport.scrollTop };
  });

  // When the focused row leaves, focus that fell to the page goes to its neighbour now; focus elsewhere stays put.
  // Decided once the virtualizer lays out these rows: until then a kept slot can still hold the focused button.
  useLayoutEffect(() => {
    if (virtualizer.options.getItemKey !== getItemKey || shownRows.current === rows) {
      return;
    }

    shownRows.current = rows;
    const lost = lastFocused.current;

    if (!lost || rows.some((row) => row.key === lost.key)) {
      return;
    }

    const active = document.activeElement;

    lastFocused.current = null;

    if (active && active !== document.body) {
      lostToDialog.current = active.closest(OVERLAY_SELECTOR) ? lost : null;
      return;
    }

    fallbackFocusOf(viewportRef.current, rows, lost)?.focus({ preventScroll: true });
  });

  const sections: Record<QueueLaneSection, LaneSection> = { history, next, now };
  const failedSections = rows.flatMap((row) => (row.kind === 'state' && row.state === 'error' ? [row.section] : []));
  const nowBatches = useMemo(
    () => now.data.batches.filter((batch) => nowIds.includes(getQueueBatchIdentity(batch))),
    [now.data.batches, nowIds]
  );
  const pausedLabel = isPaused ? t(PAUSED_KEYS[viewer]) : null;
  const isWholeLaneEmpty =
    !historyFilter &&
    shownLocalRuns.length === 0 &&
    [now, next, history].every((section) => section.data.status === 'success' && section.data.batches.length === 0);
  const counts: Record<QueueLaneSection, number | null> = {
    history: history.totals?.all ?? null,
    next: queued.queued === null ? null : queued.queued + shownLocalRuns.length,
    now:
      collapsed.includes('now') && queued.running !== null
        ? queued.running
        : now.data.status === 'success'
          ? now.data.batches.reduce((sum, batch) => sum + batch.running.length, 0)
          : null,
  };
  const summaries: Record<QueueLaneSection, ReactNode> = {
    history: <HistorySummary history={history} isFiltered={historyFilter !== null} />,
    next: <NextSummary others={queued.others} />,
    now: <NowSummary batches={nowBatches} isPaused={isPaused} />,
  };

  const closeBatch = () => {
    if (openRow) {
      focusBatchTitle(viewportRef.current, openRow.key);
    }
    setPickedIdentity(null);
    setSelectedItemId(null);
  };

  const accessibility = useMemo(() => {
    const canceled = () => t('widgets.queue.lane.drag.canceled');
    const announcements: Announcements = {
      onDragCancel: canceled,
      // A drop that moves the batch is reported by its undo notice.
      onDragEnd: ({ active, over }) => {
        const data = dragDataOf(active);
        const band = dropBandOf(over);

        return data && band && isBandMove(data.row, band) ? undefined : canceled();
      },
      onDragOver: ({ over }) => {
        const band = dropBandOf(over);

        if (!band || band === announcedBand.current) {
          return undefined;
        }

        announcedBand.current = band;
        return t('widgets.queue.lane.drag.over', { band: t(BAND_LABEL_KEYS[band]) });
      },
      onDragStart: ({ active }) => {
        const data = dragDataOf(active);

        announcedBand.current = null;
        return data ? t('widgets.queue.lane.drag.pickedUp', { title: data.title }) : undefined;
      },
    };

    return { announcements, screenReaderInstructions: { draggable: t('widgets.queue.lane.drag.instructions') } };
  }, [t]);
  const endDrag = () => {
    setDrag(null);
    setOverBand(null);
  };
  const handleDragEnd = ({ active, over }: DragEndEvent) => {
    const data = dragDataOf(active);
    const band = dropBandOf(over);

    endDrag();

    if (data && band && isBandMove(data.row, band)) {
      void actions.setBand(data.row.batch, band);
    }
    if (data) {
      focusBatchTitle(viewportRef.current, data.row.key);
    }
  };
  const zoneBandOf = (row: LaneRow | undefined): QueueBand | null =>
    !drag || !row
      ? null
      : row.kind === 'band-zone'
        ? row.band
        : row.kind === 'batch' && row.section === 'next' && row.batch.userId === drag.row.batch.userId
          ? row.band
          : null;

  const renderRow = (row: LaneRow): ReactNode => {
    switch (row.kind) {
      case 'header':
        return (
          <LaneSectionHeader
            badge={row.section === 'now' && pausedLabel ? <PausedBadge label={pausedLabel} /> : null}
            collapsed={collapsed.includes(row.section)}
            count={counts[row.section]}
            filter={
              row.section === 'history'
                ? { totals: history.totals, value: historyFilter, onChange: setHistoryFilter }
                : undefined
            }
            section={row.section}
            summary={summaries[row.section]}
            onToggle={toggleSection}
          />
        );
      case 'state':
        return row.state === 'loading' ? (
          <LoadingRow />
        ) : row.state === 'error' ? (
          <ErrorRow failed={failedSections} section={row.section} sections={sections} />
        ) : (
          <EmptyRow isWholeLaneEmpty={isWholeLaneEmpty} section={row.section} />
        );
      case 'local-runs':
        return (
          <Box pb="2">
            <LocalRunsSection
              getFallbackFocus={() =>
                viewportRef.current?.querySelector<HTMLElement>('[data-lane-section-header="next"]') ?? null
              }
              rows={localRunList}
              runs={shownLocalRuns}
            />
          </Box>
        );
      case 'band-zone':
        return <BandLabel band={row.band} isTarget={row.band === overBand} />;
      case 'band-label':
        return <BandLabel band={row.band} />;
      case 'owner':
        return (
          <Text color="fg.muted" fontSize="sm" fontWeight="600" pb="1" pt="1" truncate>
            {row.isViewer ? t('widgets.queue.lane.owner.you') : (row.name ?? t('widgets.queue.lane.owner.unknown'))}
          </Text>
        );
      case 'batch':
        return row === openRow ? (
          <BatchRow context={rowContext} isOpen row={row} selectedItemId={selectedItemId} />
        ) : (
          <BatchRow context={rowContext} isOpen={false} row={row} selectedItemId={null} />
        );
      case 'others':
        return (
          <Text color="fg.muted" fontSize="sm" pb="2" ps={RAIL_INDENT}>
            {t('widgets.queue.lane.others', { count: row.count })}
          </Text>
        );
      case 'more':
        return <MoreRow section={sections[row.section]} />;
    }
  };

  return (
    <Stack
      ref={observeWidth}
      gap="0"
      h="full"
      minH="0"
      onKeyDown={(event) => {
        if (
          event.key === 'Escape' &&
          openRow &&
          !event.defaultPrevented &&
          event.currentTarget.contains(event.target as Node)
        ) {
          event.preventDefault();
          closeBatch();
        }
      }}
    >
      {localRuns.length > 0 ? <LocalRunListPreload rows={localRunList} /> : null}
      <LocalRunAnnouncements runs={shownLocalRuns} />
      <VisuallyHidden aria-live="polite" as="div" role="status">
        {pausedLabel}
      </VisuallyHidden>
      {reveal ? (
        <RevealConsumer
          key={reveal.requestId}
          history={history.data}
          next={next.data}
          now={now.data}
          nowBatches={nowBatches}
          request={reveal}
          onReveal={revealBatch}
        />
      ) : null}
      {scrollIndex >= 0 ? (
        <ScrollToRow
          key={scrollTarget}
          index={scrollIndex}
          scrollToIndex={(index) => virtualizer.scrollToIndex(index, { align: 'start' })}
          onDone={() => setScrollTarget(null)}
        />
      ) : null}
      {isConnected ? null : (
        <HStack bg="bg.warning" color="fg.warning" flexShrink={0} gap="1.5" mx="2" mt="2" px="2" py="1" rounded="sm">
          <Icon as={CloudOffIcon} boxSize="3.5" />
          <Text fontSize="sm">{t('widgets.queue.lane.offline')}</Text>
        </HStack>
      )}
      <DndContext
        accessibility={accessibility}
        collisionDetection={pointerWithin}
        measuring={MEASURING}
        sensors={sensors}
        onDragCancel={endDrag}
        onDragEnd={handleDragEnd}
        onDragOver={({ over }: DragOverEvent) => setOverBand(dropBandOf(over))}
        onDragStart={({ active }: DragStartEvent) => setDrag(dragDataOf(active))}
      >
        <HStack align="stretch" flex="1" gap="0" minH="0">
          {/* The list keeps its place in the tree when the inspector opens, so the virtualizer keeps its measurements. */}
          <Stack flex={inspectorRow ? 'none' : '1'} gap="0" minW="0" w={inspectorRow ? LANE_COLUMN_WIDTH : undefined}>
            <Scrollable
              flex="1"
              label={t('widgets.queue.lane.label')}
              minH="0"
              overflowX="hidden"
              viewportRef={viewportRef}
            >
              <Box
                data-queue-lane=""
                mx="3"
                position="relative"
                style={{ height: virtualizer.totalSize }}
                onBlurCapture={(event) => {
                  const next = event.relatedTarget as Element | null;

                  if (!event.currentTarget.contains(next)) {
                    setFocusedKey(null);
                  }
                  // Focus off to a dialog or menu, or lost with its removed row, still needs a place to come back to.
                  if (
                    !event.currentTarget.contains(next) &&
                    (next ? !next.closest(OVERLAY_SELECTOR) : (event.target as Element).isConnected)
                  ) {
                    lastFocused.current = null;
                  }
                }}
                onFocusCapture={(event) => {
                  const key =
                    (event.target as Element).closest('[data-lane-row]')?.getAttribute('data-lane-row') ?? null;
                  const index = key ? rows.findIndex((row) => row.key === key) : -1;

                  setFocusedKey(key);
                  lastFocused.current = key && index >= 0 ? { index, key, section: rowSection(rows[index]!) } : null;
                  lostToDialog.current = null;
                }}
              >
                {virtualizer.virtualItems.map((item) => {
                  const row = rows[item.index];

                  if (!row) {
                    return null;
                  }

                  const section = rowSection(row);
                  const isRail = isRailRow(row, section);
                  const dropBand = zoneBandOf(row);

                  return (
                    <LaneRowSlot
                      key={item.key}
                      css={
                        isRail
                          ? railCss(
                              !isRailRow(rows[item.index - 1], section),
                              !isRailRow(rows[item.index + 1], section),
                              row.kind === 'batch'
                            )
                          : undefined
                      }
                      data-index={item.index}
                      data-lane-row={row.key}
                      dropBand={dropBand}
                      left="0"
                      measureRef={virtualizer.measureElement}
                      pb={row.kind === 'batch' ? '2.5' : undefined}
                      position="absolute"
                      ps={isRail ? RAIL_INDENT : undefined}
                      rowKey={row.key}
                      style={{ transform: `translateY(${item.start}px)` }}
                      top="0"
                      transition="opacity var(--wb-motion-duration-fast) ease"
                      w="full"
                      zone={
                        dropBand
                          ? {
                              isFirst: row.kind === 'band-zone',
                              isLast:
                                zoneBandOf(rows[item.index + 1]) !== dropBand ||
                                rows[item.index + 1]?.kind === 'band-zone',
                              isTarget: dropBand === overBand,
                            }
                          : null
                      }
                    >
                      {renderRow(row)}
                    </LaneRowSlot>
                  );
                })}
              </Box>
            </Scrollable>
          </Stack>
          {inspectorRow && opened ? (
            <opened.BatchInspector
              context={rowContext}
              id={inspectorId}
              row={inspectorRow}
              selectedItemId={selectedItemId}
              onClose={closeBatch}
            />
          ) : null}
        </HStack>
        <Portal>
          <DragOverlay dropAnimation={null}>{drag ? <DragGhost data={drag} overBand={overBand} /> : null}</DragOverlay>
        </Portal>
      </DndContext>
    </Stack>
  );
};
