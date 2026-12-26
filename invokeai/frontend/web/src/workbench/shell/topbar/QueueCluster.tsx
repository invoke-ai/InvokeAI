import type { ModelLoadInfo } from '@features/models';
import type { QueueActivity, QueueItem } from '@features/queue/contracts';
import type { QueueItemProgress } from '@features/queue/react';

import { Badge, chakra, HStack, Icon, Menu, Portal, Progress, Stack, Text } from '@chakra-ui/react';
import {
  getDeterminateProgressFraction,
  getFinishedImageCount,
  getQueueItemExpectedImageCount,
  getQueueItemSnapshotPositivePrompt,
} from '@features/queue/contracts';
import { getQueueAction, QueueMenuItems, useQueueActions } from '@features/queue/menu';
import { useActiveProgressTargets, useQueueItemSlotProgress } from '@features/queue/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, IconButton } from '@platform/ui/Button';
import { Group } from '@platform/ui/Group';
import { MenuContent } from '@platform/ui/Menu';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { Tooltip } from '@platform/ui/Tooltip';
import { getDestinationLabel, getSourceLabel } from '@workbench/invocation';
import { useQueueChromeActivity } from '@workbench/queue-integration/useActiveQueueProgress';
import { useOpenWorkbenchWidget } from '@workbench/useOpenWorkbenchWidget';
import { CloudOffIcon, ListOrderedIcon, ListXIcon, PauseIcon, XIcon } from 'lucide-react';
import {
  useCallback,
  useMemo,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  type ReactNode,
} from 'react';
import { useTranslation } from 'react-i18next';

import { TopbarMenuChevron } from './TopbarMenuChevron';

const TOOLTIP_CONTENT_PROPS = { maxW: '22rem', p: '0' };

const activityPalettes: Record<QueueActivity, string | undefined> = {
  idle: undefined,
  'loading-model': 'accent',
  offline: 'orange',
  paused: 'orange',
  running: 'accent',
};

const activityIcons = {
  idle: ListOrderedIcon,
  'loading-model': ListOrderedIcon,
  offline: CloudOffIcon,
  paused: PauseIcon,
  running: ListOrderedIcon,
} satisfies Record<QueueActivity, typeof ListOrderedIcon>;

/** Local queue item statuses, worded as the queue widget words backend ones. */
const itemStatusLabelKeys: Record<QueueItem['status'], string> = {
  cancelled: 'common.status.canceled',
  completed: 'common.status.completed',
  failed: 'common.status.failed',
  pending: 'common.status.pending',
  running: 'common.generating',
};

export const QueueCluster = () => {
  const { t } = useTranslation();
  const openWorkbenchWidget = useOpenWorkbenchWidget();
  const actions = useQueueActions({ includeOpenQueue: true });
  const cancelCurrent = getQueueAction(actions, 'cancel-current');
  const cancelAll = getQueueAction(actions, 'cancel-all');
  const [isCancelHovered, setIsCancelHovered] = useState(false);
  const [isShiftHeld, setIsShiftHeld] = useState(false);

  const {
    activity,
    elsewhere,
    isConcurrentProgress,
    modelLoads,
    progress: runningProgress,
    queueItems,
    remaining,
    summary,
  } = useQueueChromeActivity();
  const { current, total } = summary;
  const runningItem = summary.runningQueueItemId
    ? queueItems.find((item) => item.id === summary.runningQueueItemId)
    : undefined;
  const activeProgressTargets = useActiveProgressTargets();
  const terminalBackendItemIds = useMemo(
    () => new Set([...(runningItem?.completedBackendItemIds ?? []), ...(runningItem?.cancelledBackendItemIds ?? [])]),
    [runningItem]
  );
  // A batch has several independent backend executions. Preserve each identity,
  // rather than letting whichever GPU sent its last frame own the queue tooltip.
  const activeBackendItemIds = useMemo(
    () =>
      runningItem?.backendItemIds?.filter(
        (backendItemId, index) =>
          !terminalBackendItemIds.has(backendItemId) &&
          activeProgressTargets.some(
            (target) => target.queueItemId === runningItem?.id && target.itemIndex === index + 1
          )
      ) ?? [],
    [activeProgressTargets, runningItem, terminalBackendItemIds]
  );
  const finishedCount = runningItem ? getFinishedImageCount(runningItem, runningProgress) : 0;

  const progressValue = getDeterminateProgressFraction(runningProgress?.percentage);
  const isCancellable = !cancelCurrent?.disabled;
  const [lastCancellable, setLastCancellable] = useState(isCancellable);

  // Hover is tracked only while the "x" is enabled, so the shift gesture cannot arm a button that does nothing.
  if (isCancellable !== lastCancellable) {
    setLastCancellable(isCancellable);

    if (!isCancellable) {
      setIsCancelHovered(false);
      setIsShiftHeld(false);
    }
  }

  const isCancelAllArmed = isCancelHovered && isShiftHeld && cancelAll !== undefined && !cancelAll.disabled;

  const handleOpenQueue = useCallback(() => openWorkbenchWidget('queue'), [openWorkbenchWidget]);
  const handleCancelPointerEnter = useCallback((event: PointerEvent<HTMLButtonElement>) => {
    setIsCancelHovered(true);
    setIsShiftHeld(event.shiftKey);
  }, []);
  const handleCancelPointerLeave = useCallback(() => {
    setIsCancelHovered(false);
    setIsShiftHeld(false);
  }, []);
  // Shift-click reaches every item, so it confirms first; a plain click stops one item, the running one or between
  // items the next one waiting (the button's name says which), and does not. The later clicks of a double click are one
  // gesture with the first, however long the system lets it take; the command's own settle window covers double taps
  // from the keyboard and the palette.
  const handleCancelClick = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      if (event.detail > 1) {
        return;
      }

      if (event.shiftKey && cancelAll && !cancelAll.disabled) {
        void cancelAll.trigger();
        return;
      }

      void cancelCurrent?.trigger();
    },
    [cancelAll, cancelCurrent]
  );
  // A held Enter clicks on every auto-repeat, and the repeats outlast the command's settle window; one press stops one
  // item. Space clicks on release, so it never repeats. Enter alone: a held Tab moving through must not stop here.
  const handleCancelKeyDown = useCallback((event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (event.repeat && event.key === 'Enter') {
      event.preventDefault();
    }
  }, []);

  // Mounted only while open: the tooltip and menu otherwise re-render, hidden, on every progress step.
  return (
    <Menu.Root lazyMount unmountOnExit>
      <Group attached colorPalette={activityPalettes[activity]} flexShrink={0}>
        <QueueButtonTooltip
          activity={activity}
          activeBackendItemIds={activeBackendItemIds}
          current={current}
          elsewhere={elsewhere}
          isConcurrentProgress={isConcurrentProgress}
          item={runningItem}
          modelLoads={modelLoads}
          progress={runningProgress}
          remaining={remaining}
          total={total}
        >
          <Button
            aria-label={t(activity === 'offline' ? 'topbar.queue.remainingOffline' : 'topbar.queue.remaining', {
              count: remaining,
            })}
            fontVariantNumeric="tabular-nums"
            overflow="hidden"
            position="relative"
            size="lg"
            px={2}
            variant={activity === 'idle' ? 'outline' : 'subtle'}
            onClick={handleOpenQueue}
          >
            <Icon as={activityIcons[activity]} position="relative" zIndex="1" />
            <chakra.span fontVariantNumeric="tabular-nums" position="relative" textAlign="center" zIndex="1">
              {remaining}
            </chakra.span>
          </Button>
        </QueueButtonTooltip>

        {/* Always present, so the cluster keeps its width and the control its place; disabled with nothing to stop. */}
        {cancelCurrent ? (
          <Tooltip
            content={
              isCancelAllArmed && cancelAll
                ? cancelAll.label
                : isCancellable
                  ? `${cancelCurrent.label} · ${t('topbar.queue.shiftCancelsAll')}`
                  : cancelCurrent.label
            }
            showArrow
          >
            <IconButton
              aria-label={isCancelAllArmed && cancelAll ? cancelAll.label : cancelCurrent.label}
              color={isCancellable ? 'fg.error' : undefined}
              disabled={!isCancellable}
              size="lg"
              variant="outline"
              onClick={handleCancelClick}
              onKeyDown={handleCancelKeyDown}
              onPointerEnter={isCancellable ? handleCancelPointerEnter : undefined}
              onPointerLeave={isCancellable ? handleCancelPointerLeave : undefined}
            >
              <Icon as={isCancelAllArmed ? ListXIcon : XIcon} />
            </IconButton>
          </Tooltip>
        ) : null}
        {/* Shift over the hovered button swaps it to cancel-all live; pointer events alone cannot see a bare shift
            press, so watch the keyboard only while hovered. */}
        {isCancelHovered ? <ShiftKeyWatcher onChange={setIsShiftHeld} /> : null}

        <Menu.Trigger asChild>
          <IconButton
            aria-label={t('topbar.queue.actions')}
            className="group"
            size="lg"
            minW="0"
            w="6"
            variant="outline"
          >
            <TopbarMenuChevron fillTrigger />
          </IconButton>
        </Menu.Trigger>
      </Group>

      <QueueProgressAnnouncement
        activity={activity}
        batchTotal={runningItem ? getQueueItemExpectedImageCount(runningItem) : total}
        current={current}
        finishedCount={finishedCount}
        isConcurrentProgress={isConcurrentProgress}
        progress={progressValue}
        remaining={remaining}
        total={total}
      />

      <Portal>
        <Menu.Positioner>
          <MenuContent>
            <QueueMenuItems actions={actions} />
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const ShiftKeyWatcher = ({ onChange }: { onChange: (isShiftHeld: boolean) => void }) => {
  useMountEffect(() => {
    const readShift = (event: KeyboardEvent) => onChange(event.shiftKey);
    const clearShift = () => onChange(false);

    window.addEventListener('keydown', readShift);
    window.addEventListener('keyup', readShift);
    window.addEventListener('blur', clearShift);
    return () => {
      window.removeEventListener('keydown', readShift);
      window.removeEventListener('keyup', readShift);
      window.removeEventListener('blur', clearShift);
    };
  });

  return null;
};

const QueueButtonTooltip = ({
  activity,
  activeBackendItemIds,
  children,
  current,
  elsewhere,
  isConcurrentProgress,
  item,
  modelLoads,
  progress,
  remaining,
  total,
}: {
  activity: QueueActivity;
  activeBackendItemIds: number[];
  children: ReactNode;
  current: number;
  elsewhere: number;
  isConcurrentProgress: boolean;
  item?: QueueItem;
  modelLoads: ModelLoadInfo[];
  progress: QueueItemProgress | null;
  remaining: number;
  total: number;
}) => {
  const content = useMemo(
    () => (
      <QueueTooltip
        activity={activity}
        activeBackendItemIds={activeBackendItemIds}
        current={current}
        elsewhere={elsewhere}
        isConcurrentProgress={isConcurrentProgress}
        item={item}
        modelLoads={modelLoads}
        progress={progress}
        remaining={remaining}
        total={total}
      />
    ),
    [
      activity,
      activeBackendItemIds,
      current,
      elsewhere,
      isConcurrentProgress,
      item,
      modelLoads,
      progress,
      remaining,
      total,
    ]
  );

  return (
    <Tooltip content={content} contentProps={TOOLTIP_CONTENT_PROPS} lazyMount openDelay={200} showArrow unmountOnExit>
      {children}
    </Tooltip>
  );
};

// Quantize screen-reader announcements so progress events do not flood the live region.
const QueueProgressAnnouncement = ({
  activity,
  batchTotal,
  current,
  finishedCount,
  isConcurrentProgress,
  progress,
  remaining,
  total,
}: {
  activity: QueueActivity;
  batchTotal: number;
  current: number;
  finishedCount: number;
  isConcurrentProgress: boolean;
  progress: number | null;
  remaining: number;
  total: number;
}) => {
  const { t } = useTranslation();
  const decile = progress === null ? null : Math.round(progress * 10) * 10;
  const message =
    activity === 'idle'
      ? t('topbar.queue.idle')
      : activity === 'offline'
        ? t('topbar.queue.offlineWaiting', { count: remaining })
        : activity === 'paused'
          ? t('widgets.queue.processorPausedWaiting', { count: remaining })
          : // The live region names no source: whether work is elsewhere flickers while the queue catches up.
            total === 0
            ? t('widgets.queueStatus.queued', { count: remaining })
            : isConcurrentProgress
              ? t('topbar.queue.imagesFinished', { current: finishedCount, total: batchTotal })
              : decile === null
                ? t('topbar.queue.imageProgress', { current, total })
                : t('topbar.queue.imageProgressPercent', { current, percent: decile, total });

  return (
    <chakra.span aria-live="polite" srOnly>
      {message}
    </chakra.span>
  );
};

const QueueTooltip = ({
  activity,
  activeBackendItemIds,
  current,
  elsewhere,
  isConcurrentProgress,
  item,
  modelLoads,
  progress,
  remaining,
  total,
}: {
  activity: QueueActivity;
  activeBackendItemIds: number[];
  current: number;
  /** Open work in the queue scope beyond the project's runs, which `remaining` includes. */
  elsewhere: number;
  isConcurrentProgress: boolean;
  item?: QueueItem;
  modelLoads: ModelLoadInfo[];
  progress: QueueItemProgress | null;
  remaining: number;
  total: number;
}) => {
  const { t } = useTranslation();
  const alsoElsewhere =
    elsewhere > 0 ? (
      <Text color="fg.subtle" fontSize="xs">
        {t('topbar.queue.alsoQueuedElsewhere', { count: elsewhere })}
      </Text>
    ) : null;
  if (modelLoads.length > 0 && total === 0) {
    return <ModelLoadsTooltipContent modelLoads={modelLoads} />;
  }

  if (activity === 'offline' || activity === 'paused') {
    return (
      <Stack gap="1" p="3">
        <Text fontSize="md" fontWeight="800">
          {activity === 'offline' ? t('widgets.queue.reconnecting') : t('widgets.queue.processorPaused')}
        </Text>
        <Text color="fg.subtle" fontSize="xs">
          {activity === 'offline'
            ? t('topbar.queue.offlineDescription', { count: remaining })
            : t('topbar.queue.pausedDescription', { count: remaining })}
        </Text>
      </Stack>
    );
  }

  if (activity === 'idle') {
    return (
      <Stack gap="1" p="3">
        <Text fontSize="md" fontWeight="800" fontVariantNumeric="tabular-nums">
          {t('topbar.queue.idle')}
        </Text>
        <Text color="fg.subtle" fontSize="xs">
          {t('topbar.queue.noActiveBatches')}
        </Text>
      </Stack>
    );
  }

  // Work in the queue scope that this project's runs do not account for: another project's, or another tab's.
  if (total === 0) {
    return (
      <Stack gap="1" p="3">
        <Text fontSize="md" fontWeight="800" fontVariantNumeric="tabular-nums">
          {t('widgets.queueStatus.queued', { count: remaining })}
        </Text>
        <Text color="fg.subtle" fontSize="xs">
          {t('topbar.queue.queuedElsewhere', { count: remaining })}
        </Text>
      </Stack>
    );
  }

  if (!item) {
    return (
      <Stack gap="2" p="3">
        <Text fontSize="md" fontWeight="800" fontVariantNumeric="tabular-nums">
          {modelLoads[0]
            ? t('widgets.queue.loadingModel', { model: modelLoads[0].label })
            : t('topbar.queue.waitingToStart')}
        </Text>
        <Text color="fg.subtle" fontSize="xs">
          {t('topbar.queue.queuedImages', { count: total })}
        </Text>
        {alsoElsewhere}
        {modelLoads.length > 1 ? <ModelLoadList modelLoads={modelLoads} /> : null}
      </Stack>
    );
  }

  const prompt = getQueueItemSnapshotPositivePrompt(item).trim();
  const expectedCount = getQueueItemExpectedImageCount(item);
  const finishedCount = getFinishedImageCount(item, progress);
  const activeItemIndex = Math.min(
    expectedCount,
    Math.max(1, progress?.activeItemIndex ?? (progress?.completedItemCount ?? 0) + 1)
  );
  const activeBackendItemId = item.backendItemIds?.[activeItemIndex - 1];
  const progressLabel = modelLoads[0]
    ? t('widgets.queue.loadingModel', { model: modelLoads[0].label })
    : (isConcurrentProgress ? '' : progress?.message?.trim()) || t('topbar.queue.waitingForProgress');

  return (
    <Stack gap="2" p="3" minW="18rem">
      <HStack justify="space-between" gap="3">
        <Text fontSize="md" fontWeight="800">
          {isConcurrentProgress
            ? t('topbar.queue.imagesFinished', { current: finishedCount, total: expectedCount })
            : t('topbar.queue.generatingImage', { current, total })}
        </Text>
        <Badge colorPalette="blue" fontSize="xs">
          {t(itemStatusLabelKeys[item.status])}
        </Badge>
      </HStack>
      <Stack gap="1">
        {isConcurrentProgress && activeBackendItemIds.length > 0 ? (
          <>
            {modelLoads.length === 1 ? (
              <Text color="fg.subtle" fontSize="xs">
                {progressLabel}
              </Text>
            ) : null}
            {activeBackendItemIds.slice(0, 4).map((backendItemId) => (
              <ConcurrentIterationProgress
                key={backendItemId}
                backendItemId={backendItemId}
                index={(item.backendItemIds?.indexOf(backendItemId) ?? 0) + 1}
                queueItemId={item.id}
                total={expectedCount}
              />
            ))}
            {activeBackendItemIds.length > 4 ? (
              <Text color="fg.subtle" fontSize="xs">
                {t('topbar.queue.more', { count: activeBackendItemIds.length - 4 })}
              </Text>
            ) : null}
          </>
        ) : (
          <>
            <Text color="fg.subtle" fontSize="xs">
              {progressLabel}
            </Text>
            <Progress.Root
              aria-label={t('topbar.queue.currentImageProgress')}
              max={1}
              value={isConcurrentProgress ? null : getDeterminateProgressFraction(progress?.percentage)}
            >
              <Progress.Track>
                <Progress.Range />
              </Progress.Track>
            </Progress.Root>
          </>
        )}
        {modelLoads.length > 1 ? <ModelLoadList modelLoads={modelLoads} /> : null}
      </Stack>
      <Stack gap="1" color="fg.subtle" fontSize="xs">
        {!isConcurrentProgress ? (
          <Text fontVariantNumeric="tabular-nums">
            {t('topbar.queue.batchImage', { current: activeItemIndex, total: expectedCount })}
            {activeBackendItemId !== undefined
              ? ` · ${t('topbar.queue.backendItem', { id: activeBackendItemId })}`
              : ''}
          </Text>
        ) : null}
        <MiddleTruncate fontFamily="mono" text={t('topbar.queue.queueItem', { id: item.id })} />
        {item.backendBatchId ? (
          <MiddleTruncate fontFamily="mono" text={t('topbar.queue.backendBatch', { id: item.backendBatchId })} />
        ) : null}
        <Text truncate>
          {t('topbar.queue.route', {
            destination: getDestinationLabel(item.snapshot.destination),
            graph: item.snapshot.graph.label || item.snapshot.graph.id,
            source: getSourceLabel(item.snapshot.sourceId),
          })}
        </Text>
      </Stack>
      {prompt ? (
        <Text color="fg.muted" fontSize="xs" lineClamp={2}>
          {prompt}
        </Text>
      ) : null}
      {alsoElsewhere}
    </Stack>
  );
};

/** Follow the same local iteration as Canvas, including progress from a called workflow's child. */
const ConcurrentIterationProgress = ({
  backendItemId,
  index,
  queueItemId,
  total,
}: {
  backendItemId: number;
  index: number;
  queueItemId: string;
  total: number;
}) => {
  const { t } = useTranslation();
  const progress = useQueueItemSlotProgress(queueItemId, index);
  const imageLabel = t('topbar.queue.batchImage', { current: index, total });

  return (
    <Stack data-queue-backend-progress={backendItemId} gap="1">
      <HStack gap="2" justify="space-between">
        <Text fontSize="xs" fontVariantNumeric="tabular-nums">
          {imageLabel}
        </Text>
        <Text color="fg.subtle" fontSize="xs" truncate>
          {progress?.message?.trim() || t('topbar.queue.waitingForProgress')}
        </Text>
      </HStack>
      <Progress.Root aria-label={imageLabel} max={1} value={getDeterminateProgressFraction(progress?.percentage)}>
        <Progress.Track>
          <Progress.Range />
        </Progress.Track>
      </Progress.Root>
    </Stack>
  );
};

const ModelLoadsTooltipContent = ({ modelLoads }: { modelLoads: ModelLoadInfo[] }) => {
  const { t } = useTranslation();

  return (
    <Stack gap="2" p="3" minW="18rem">
      <Text fontSize="md" fontWeight="800">
        {t('topbar.queue.loadingModelsCount', { count: modelLoads.length })}
      </Text>
      <ModelLoadList modelLoads={modelLoads} />
    </Stack>
  );
};

const ModelLoadList = ({ modelLoads }: { modelLoads: ModelLoadInfo[] }) => {
  const { t } = useTranslation();

  return (
    <Stack gap="0.5" color="fg.muted" fontSize="xs">
      {modelLoads.slice(0, 3).map((modelLoad, index) => (
        <MiddleTruncate key={`${modelLoad.label}:${index}`} text={modelLoad.label} />
      ))}
      {modelLoads.length > 3 ? <Text>{t('topbar.queue.more', { count: modelLoads.length - 3 })}</Text> : null}
    </Stack>
  );
};
