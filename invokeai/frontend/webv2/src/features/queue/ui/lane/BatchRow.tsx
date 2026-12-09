/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { QueueBatchSummary } from '@features/queue/core/lane';
import type { QueueViewer } from '@features/queue/ui/QueueUiContext';
import type { MouseEvent } from 'react';

import { Box, chakra, HStack, Icon, Stack, Text, VisuallyHidden } from '@chakra-ui/react';
import { useDraggable } from '@dnd-kit/core';
import { describeQueueBatch, getMoreResultsCount } from '@features/queue/core/batchLabel';
import { formatSecondsShort } from '@platform/i18n/languages';
import { IconButton } from '@platform/ui/Button';
import { createMenuPartLoader } from '@platform/ui/Menu';
import { ArrowDownIcon, ArrowUpIcon, PauseIcon, RotateCcwIcon, TriangleAlertIcon, XIcon } from 'lucide-react';
import { memo, useId, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import type { openedBatchParts } from './BatchInspector';
import type { BatchActions } from './laneActions';
import type { LaneRow } from './laneRows';

import { ResultThumb } from './batchMedia';
import {
  BAND_ACTION_KEYS,
  BatchContextMenu,
  BatchMenuButton,
  getRetryFailedLabel,
  useBatchMenuItems,
} from './BatchMenus';
import { canRetryBatch, formatBatchSize, getBatchTitle, getOwnerName, hasFailedOutright } from './batchText';
import { getDemoteTarget, getPromoteTarget } from './laneActions';
import { RunningItemRow } from './RunningItemRow';

export type BatchLaneRow = Extract<LaneRow, { kind: 'batch' }>;

export type OpenedBatchParts = typeof openedBatchParts;

/** An opened batch's card and inspector load on its first open, or as a batch title is pointed at or focused. */
export const openedBatch = createMenuPartLoader(() =>
  import('./BatchInspector').then((module) => module.openedBatchParts)
);

export interface BatchRowContext {
  actions: BatchActions;
  canPause: boolean;
  /** Set when the open batch shows in the inspector beside the lane instead of under its row. */
  inspectorId: string | null;
  isPaused: boolean;
  /** Loaded before any batch shows open. */
  opened: OpenedBatchParts | null;
  showOwner: boolean;
  viewer: QueueViewer;
  viewerUserId: string | null;
  onSelectItem: (itemId: number | null) => void;
  /** `title` is the clicked title, kept in place while the lane reflows. */
  onToggle: (batch: QueueBatchSummary, title: HTMLElement) => void;
}

/** An administrator sees other people's batches, whose results are not in their gallery. */
export const isForeignBatch = (batch: QueueBatchSummary, { viewer, viewerUserId }: BatchRowContext): boolean =>
  viewer === 'admin' && viewerUserId !== null && batch.userId !== viewerUserId;

/** A member's view holds only their own batches; the server refuses band moves on anyone else's. */
const canMoveBatch = (batch: QueueBatchSummary, { viewer, viewerUserId }: BatchRowContext): boolean =>
  viewer !== 'member' || batch.userId === viewerUserId;

export interface BatchDragData {
  row: BatchLaneRow;
  title: string;
}

export const RAIL_INDENT = '22px';

const NO_MENU_ITEMS: readonly never[] = [];
const TITLE_FOCUS_RING = { outline: '2px solid', outlineColor: 'accent.focusRing', outlineOffset: '1px' } as const;
const TITLE_HOVER = { color: 'accent.fg' } as const;

const HOVER_REVEAL_CSS = {
  '& [data-lane-reveal]': { opacity: 0 },
  '&:hover [data-lane-reveal], &:focus-within [data-lane-reveal], &[data-open] [data-lane-reveal]': { opacity: 1 },
} as const;

const RailMarker = ({ row }: { row: BatchLaneRow }) => {
  const { batch, firstRank, section } = row;

  if (firstRank !== null) {
    return (
      <Text
        aria-hidden
        color="accent.fg"
        fontSize="xs"
        fontWeight="700"
        left="-22px"
        lineHeight="1"
        position="absolute"
        textAlign="center"
        top="1"
        w="13px"
      >
        {firstRank}
      </Text>
    );
  }

  const tone =
    section === 'now' ? 'accent.solid' : section === 'history' && hasFailedOutright(batch) ? 'fg.error' : 'fg.subtle';

  return (
    <Box
      aria-hidden
      borderColor={tone}
      borderWidth="1.5px"
      boxSize="8px"
      left="-19.5px"
      position="absolute"
      rounded="full"
      top="1"
    />
  );
};

const RESULT_STRIP_LIMIT = 5;

const ResultStrip = ({ batch, isForeign }: { batch: QueueBatchSummary; isForeign: boolean }) => {
  const { t } = useTranslation();
  const shown = batch.resultPreview.refs.slice(0, RESULT_STRIP_LIMIT);
  const more = getMoreResultsCount(batch.resultPreview, shown.length);

  if (shown.length === 0) {
    return hasFailedOutright(batch) ? (
      <Box
        alignItems="center"
        aria-hidden
        borderColor="fg.error"
        borderWidth="1px"
        boxSize="34px"
        color="fg.error"
        display="flex"
        justifyContent="center"
        rounded="sm"
      >
        <Icon as={TriangleAlertIcon} boxSize="3.5" />
      </Box>
    ) : null;
  }

  return (
    <HStack gap="1">
      {shown.map((ref) => (
        <ResultThumb key={`${ref.kind}:${ref.name}`} boxSize="34px" isForeign={isForeign} resultRef={ref} />
      ))}
      {more > 0 ? (
        <Text color="fg.muted" fontSize="sm" ms="1">
          {t('widgets.queue.lane.moreResults', { count: more })}
        </Text>
      ) : null}
    </HStack>
  );
};

/** The first sentence of an error, as a collapsed failure shows it: "CUDA out of memory". */
const getErrorHeadline = (line: string): string => line.split(/\.(?:\s|$)/)[0]!.trim();

interface MetaPart {
  isError?: boolean;
  text: string;
}

const isShown = (part: MetaPart | null): part is MetaPart => part !== null && part.text !== '';

const renderMeta = (parts: readonly (MetaPart | null)[]) => {
  const shown = parts.filter(isShown);

  return shown.length > 0 ? (
    <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" truncate>
      {shown.map((part, index) => (
        <Text key={part.text} as="span" color={part.isError ? 'fg.error' : undefined}>
          {index > 0 ? ' · ' : ''}
          {part.text}
        </Text>
      ))}
    </Text>
  ) : null;
};

const text = (value: string | null): MetaPart | null => (value ? { text: value } : null);

export const MetaLine = ({
  batch,
  context,
  isOpen,
  row,
}: {
  batch: QueueBatchSummary;
  context: BatchRowContext;
  isOpen: boolean;
  row: BatchLaneRow;
}) => {
  const { i18n, t } = useTranslation();
  const description = useMemo(() => describeQueueBatch(batch), [batch]);
  const owner = context.showOwner && row.section !== 'next' ? getOwnerName(t, batch, context.viewerUserId) : null;
  const { counts } = batch;
  const each =
    description.averageSeconds !== null
      ? t('widgets.queue.lane.each', { duration: formatSecondsShort(description.averageSeconds, i18n.language) })
      : null;

  if (row.section === 'history' && hasFailedOutright(batch)) {
    // Opened, the card leads with the error, so the line says how long the failed item ran and where.
    return isOpen && context.opened ? (
      <context.opened.BatchItemFacts batch={batch} prefix={owner} />
    ) : (
      renderMeta([
        text(owner),
        {
          isError: true,
          text: description.error?.line
            ? getErrorHeadline(description.error.line)
            : t('widgets.queue.lane.failed', { count: counts.failed }),
        },
      ])
    );
  }

  if (row.section === 'now') {
    return renderMeta([
      text(owner),
      text(t('widgets.queue.lane.progress', { done: description.progress.done, total: description.progress.total })),
      text(each),
      text(
        isOpen && description.remainingSeconds !== null
          ? t('widgets.queue.lane.left', {
              duration: formatSecondsShort(description.remainingSeconds, i18n.language),
            })
          : null
      ),
    ]);
  }

  if (row.section === 'next') {
    return renderMeta([text(formatBatchSize(t, description))]);
  }

  const size = description.variety.axes?.prompts ? formatBatchSize(t, description) : null;

  return renderMeta([
    text(owner),
    text(
      isOpen ? String(counts.total) : counts.total > 1 ? t('widgets.queue.lane.times', { count: counts.total }) : null
    ),
    isOpen ? text(size) : null,
    counts.failed > 0 ? { isError: true, text: t('widgets.queue.lane.failed', { count: counts.failed }) } : null,
    counts.canceled > 0 ? text(t('widgets.queue.lane.canceled', { count: counts.canceled })) : null,
    isOpen ? text(each) : null,
  ]);
};

const PauseAfterMarker = ({ actions, canPause }: { actions: BatchActions; canPause: boolean }) => {
  const { t } = useTranslation();

  return (
    <HStack color="fg.warning" gap="1">
      <Icon as={PauseIcon} boxSize="3" />
      <Text fontSize="sm" fontWeight="600">
        {t('widgets.queue.lane.pausesAfter')}
      </Text>
      {canPause ? (
        <IconButton
          aria-label={t('widgets.queue.lane.clearPauseAfter')}
          color="fg.muted"
          size="xs"
          tooltip={t('widgets.queue.lane.clearPauseAfter')}
          variant="ghost"
          onClick={() => void actions.setPauseAfter(null)}
        >
          <Icon as={XIcon} boxSize="3" />
        </IconButton>
      ) : null}
    </HStack>
  );
};

/** Focus stays on the batch's title as its row moves or a confirmation opens; a double click acts once. */
const onRowAction = (run: () => void) => (event: MouseEvent<HTMLButtonElement>) => {
  if (event.detail > 1) {
    return;
  }

  event.currentTarget
    .closest('[data-queue-batch-id]')
    ?.querySelector<HTMLElement>('button[aria-expanded]')
    ?.focus({ preventScroll: true });
  run();
};

const QueuedControls = ({ context, isOpen, row }: { context: BatchRowContext; isOpen: boolean; row: BatchLaneRow }) => {
  const { t } = useTranslation();
  const { actions } = context;
  const promote = getPromoteTarget(row.band, row.firstRank);
  const demote = getDemoteTarget(row.band);
  const shownDemote = isOpen || row.band === 'first' ? demote : null;
  const promoteLabel = promote ? t(BAND_ACTION_KEYS[promote]) : '';
  const demoteLabel = demote ? t(BAND_ACTION_KEYS[demote]) : '';

  return (
    <HStack flexShrink={0} gap="0">
      {promote ? (
        <IconButton
          aria-label={promoteLabel}
          color="fg.muted"
          data-lane-reveal=""
          size="xs"
          tooltip={t('widgets.queue.lane.promoteHint', { action: promoteLabel })}
          variant="ghost"
          onClick={onRowAction(() => void actions.setBand(row.batch, promote))}
        >
          <Icon as={ArrowUpIcon} boxSize="3.5" />
        </IconButton>
      ) : null}
      {shownDemote ? (
        <IconButton
          aria-label={demoteLabel}
          color="fg.muted"
          data-lane-reveal=""
          size="xs"
          tooltip={t('widgets.queue.lane.demoteHint', { action: demoteLabel })}
          variant="ghost"
          onClick={onRowAction(() => void actions.setBand(row.batch, shownDemote))}
        >
          <Icon as={ArrowDownIcon} boxSize="3.5" />
        </IconButton>
      ) : null}
      <IconButton
        aria-label={t('widgets.queue.cancelBatch')}
        color="fg.muted"
        size="xs"
        tooltip={t('widgets.queue.cancelBatch')}
        variant="ghost"
        onClick={onRowAction(() => actions.cancelBatch(row.batch))}
      >
        <Icon as={XIcon} boxSize="3.5" />
      </IconButton>
    </HStack>
  );
};

const RetryButton = ({ actions, batch }: { actions: BatchActions; batch: QueueBatchSummary }) => {
  const { t } = useTranslation();
  const label = getRetryFailedLabel(t, batch);

  return (
    <IconButton
      aria-label={label}
      color="fg.muted"
      size="xs"
      tooltip={label}
      variant="ghost"
      onClick={() => void actions.retry(batch, 'failed')}
    >
      <Icon as={RotateCcwIcon} boxSize="3.5" />
    </IconButton>
  );
};

export const BatchRow = memo(
  ({
    context,
    isOpen,
    row,
    selectedItemId,
  }: {
    context: BatchRowContext;
    isOpen: boolean;
    row: BatchLaneRow;
    selectedItemId: number | null;
  }) => {
    const { t } = useTranslation();
    const cardId = useId();
    const rankId = useId();
    const { batch, section } = row;
    const title = getBatchTitle(t, describeQueueBatch(batch));
    const menuItems = useBatchMenuItems(row, context);
    const retryable = section === 'history' && batch.counts.failed > 0 && canRetryBatch(batch);
    const isMovable = section === 'next' && canMoveBatch(batch, context);
    const { attributes, isDragging, listeners, setNodeRef } = useDraggable({
      data: { row, title } satisfies BatchDragData,
      disabled: !isMovable,
      id: row.key,
    });
    const isInline = isOpen && context.inspectorId === null;
    const describedBy = [
      row.firstRank !== null ? rankId : null,
      isMovable ? attributes['aria-describedby'] : null,
    ].filter(Boolean);
    const toggle = (event: MouseEvent<HTMLButtonElement>) => {
      // Safari does not focus a clicked button; the Alt+arrow keys act on the focused batch.
      if (document.activeElement !== event.currentTarget) {
        event.currentTarget.focus({ focusVisible: false, preventScroll: true });
      }
      context.onToggle(batch, event.currentTarget);
    };

    return (
      <Box
        css={HOVER_REVEAL_CSS}
        data-open={isOpen ? '' : undefined}
        data-queue-batch-id={batch.batchId}
        data-queue-recall-item={isOpen ? batch.batchId : undefined}
        data-queue-batch-section={section}
        opacity={isDragging ? 0.4 : undefined}
        position="relative"
      >
        <BatchContextMenu items={section === 'next' ? menuItems : NO_MENU_ITEMS}>
          <Stack
            ref={setNodeRef}
            bg={isOpen ? 'bg.muted' : undefined}
            borderColor={isOpen ? 'border' : 'transparent'}
            borderWidth="1px"
            gap="1.5"
            me={isOpen ? '-8px' : undefined}
            ms={isOpen ? `calc(-1 * ${RAIL_INDENT} - 8px)` : undefined}
            pe={isOpen ? '7px' : undefined}
            ps={isOpen ? `calc(${RAIL_INDENT} + 7px)` : undefined}
            py={isOpen ? (isInline ? '2' : '1') : undefined}
            position="relative"
            rounded="md"
            transition="background-color var(--wb-motion-duration-fast) ease"
          >
            <Box
              left={isOpen ? `calc(${RAIL_INDENT} + 8px)` : '0'}
              position="absolute"
              top={isOpen ? (isInline ? '2' : '1') : '0'}
            >
              <RailMarker row={row} />
            </Box>
            <HStack align="flex-start" gap="1" {...(isMovable ? listeners : undefined)}>
              <Stack flex="1" gap="0" minW="0">
                <chakra.button
                  aria-controls={isOpen ? (context.inspectorId ?? cardId) : undefined}
                  aria-describedby={describedBy.length > 0 ? describedBy.join(' ') : undefined}
                  aria-expanded={isOpen}
                  // Paused, Up next reads as waiting; colour keeps its text readable where opacity would not.
                  color={context.isPaused && section === 'next' ? 'fg.muted' : 'fg'}
                  cursor="pointer"
                  fontSize="md"
                  fontWeight="600"
                  lineHeight="1.35"
                  overflow="hidden"
                  rounded="sm"
                  textAlign="start"
                  textOverflow="ellipsis"
                  type="button"
                  whiteSpace="nowrap"
                  w="full"
                  _focusVisible={TITLE_FOCUS_RING}
                  _hover={TITLE_HOVER}
                  onClick={toggle}
                  onFocus={openedBatch.load}
                  onPointerEnter={openedBatch.load}
                >
                  {title}
                </chakra.button>
                {row.firstRank !== null ? (
                  <VisuallyHidden id={rankId}>
                    {t('widgets.queue.lane.firstRank', { rank: row.firstRank })}
                  </VisuallyHidden>
                ) : null}
                <MetaLine batch={batch} context={context} isOpen={isInline} row={row} />
                {batch.pauseAfter ? <PauseAfterMarker actions={context.actions} canPause={context.canPause} /> : null}
              </Stack>
              {section === 'next' ? <QueuedControls context={context} isOpen={isOpen} row={row} /> : null}
              {retryable && !isInline ? <RetryButton actions={context.actions} batch={batch} /> : null}
              {section !== 'next' ? <BatchMenuButton items={menuItems} /> : null}
            </HStack>
            {section === 'now'
              ? batch.running.map((item) => (
                  <RunningItemRow key={item.itemId} isPaused={context.isPaused} item={item} />
                ))
              : null}
            {section === 'history' && !isInline ? (
              <ResultStrip batch={batch} isForeign={isForeignBatch(batch, context)} />
            ) : null}
            {isInline && context.opened ? (
              <context.opened.BatchCard
                actions={context.actions}
                batch={batch}
                id={cardId}
                isForeign={isForeignBatch(batch, context)}
                menu={section === 'next' ? <BatchMenuButton items={menuItems} /> : null}
                section={section}
                selectedItemId={selectedItemId}
                title={title}
                onSelectItem={context.onSelectItem}
              />
            ) : null}
          </Stack>
        </BatchContextMenu>
      </Box>
    );
  }
);
