/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { QueueBatchSettings } from '@features/queue/core/batchDetails';
import type { QueueBatchItem, QueueBatchSummary, QueueLaneSection } from '@features/queue/core/lane';
import type { QueueBatchRecallState } from '@features/queue/ui/QueueUiContext';
import type { TFunction } from 'i18next';

import { Box, HStack, Icon, Stack, Text } from '@chakra-ui/react';
import {
  describeItemVariations,
  describeWorkflowInputs,
  extractBatchSettings,
} from '@features/queue/core/batchDetails';
import { describeQueueBatch } from '@features/queue/core/batchLabel';
import { extractGenerationMeta } from '@features/queue/core/generationMeta';
import { useQueueItemDetail } from '@features/queue/ui/queueDataStore';
import { useQueueUi } from '@features/queue/ui/QueueUiContext';
import { copyText } from '@platform/browser/clipboard';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, IconButton } from '@platform/ui/Button';
import { createMenuPartLoader, useMenuPart } from '@platform/ui/Menu';
import { ScrollTextIcon } from 'lucide-react';
import { useMemo, useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import type { BatchActions } from './laneActions';
import type { RawDataTarget } from './RawDataDialog';

import {
  Divider,
  getErrorSummary,
  ITEM_LINES_SHOWN,
  PickedItemBlock,
  QueuedItemLines,
  RESULT_TILES_SHOWN,
  ResultGrid,
  ResultStripTiles,
  SHOW_MORE_STEP,
  type ItemCallbacks,
} from './BatchItems';
import { BatchRecallButton, withSeedPick } from './BatchRecall';
import { canRetryBatch, formatBatchVariety, hasFailedOutright } from './batchText';
import { getBatchRecallTarget } from './laneActions';
import { useBatchItemGroup } from './useBatchItems';

// The raw data dialog loads on its first open.
const rawDataDialog = createMenuPartLoader(() => import('./RawDataDialog').then((module) => module.RawDataDialog));

const formatSettings = (
  t: TFunction,
  settings: QueueBatchSettings,
  formatScheduler: (scheduler: string) => string
): string =>
  [
    settings.model,
    settings.width && settings.height
      ? t('widgets.queue.lane.settings.size', { height: settings.height, width: settings.width })
      : null,
    settings.steps !== undefined ? t('widgets.queue.lane.settings.steps', { count: settings.steps }) : null,
    settings.cfgScale !== undefined ? t('widgets.queue.lane.settings.cfg', { value: settings.cfgScale }) : null,
    settings.scheduler ? formatScheduler(settings.scheduler) : null,
    settings.loraCount ? t('widgets.queue.lane.settings.loras', { count: settings.loraCount }) : null,
  ]
    .filter(Boolean)
    .join(' · ');

const keepScheduler = (scheduler: string) => scheduler;

/** This browser's snapshot when it kept one; otherwise the settings one item's graph records, read only then. */
const SettingsLine = ({
  detailItemId,
  recall,
}: {
  detailItemId: number | null;
  recall: QueueBatchRecallState | null;
}) => {
  const { t } = useTranslation();
  const needsGraph = recall !== null && !recall.isPending && recall.submission === null && detailItemId !== null;
  const { detail } = useQueueItemDetail(detailItemId ?? 0, needsGraph);
  const settings = recall?.submission?.settings ?? (detail ? extractBatchSettings(detail.graph) : null);
  const line = settings ? formatSettings(t, settings, recall?.formatScheduler ?? keepScheduler) : '';

  return line ? (
    <Text color="fg.muted" fontSize="sm">
      {line}
    </Text>
  ) : null;
};

const WorkflowBlock = ({
  batch,
  detailItemId,
  picked,
}: {
  batch: QueueBatchSummary;
  detailItemId: number | null;
  picked: QueueBatchItem | null;
}) => {
  const { t } = useTranslation();
  const { openWorkflow } = useQueueUi();
  const { detail } = useQueueItemDetail(detailItemId ?? 0, detailItemId !== null);
  const workflow = detail?.workflow ?? null;
  const inputs = useMemo(
    () => describeWorkflowInputs(picked?.fieldValues ?? batch.sampleFieldValues, workflow),
    [batch.sampleFieldValues, picked, workflow]
  );

  return (
    <Stack gap="1.5">
      {inputs.length > 0 ? (
        <Stack as="dl" gap="0.5">
          {inputs.map((input) => (
            <HStack key={`${input.node}:${input.field}`} align="baseline" fontSize="sm" gap="1.5" minW="0">
              <Text as="dt" color="fg.muted" flexShrink={0} maxW="50%" truncate>
                {t('widgets.queue.lane.workflowInput', { field: input.field, node: input.node })}
              </Text>
              <Text as="dd" minW="0" truncate>
                {input.value}
              </Text>
            </HStack>
          ))}
        </Stack>
      ) : null}
      <HStack>
        <Button
          colorPalette="accent"
          disabled={!workflow}
          size="xs"
          variant="outline"
          onClick={() => workflow && openWorkflow(workflow, batch.workflowName ?? '')}
        >
          {t('widgets.queue.lane.openWorkflow')}
        </Button>
      </HStack>
    </Stack>
  );
};

const FailureBlock = ({
  actions,
  batch,
  onRawData,
}: {
  actions: BatchActions;
  batch: QueueBatchSummary;
  onRawData: (target: RawDataTarget) => void;
}) => {
  const { t } = useTranslation();
  const { notify } = useQueueUi();
  const error = batch.firstError;

  if (!error) {
    return null;
  }

  const message = error.errorMessage ? getErrorSummary(error.errorMessage) : null;
  const copyError = () =>
    void copyText([error.errorType, message].filter(Boolean).join(': ')).then(
      () => notify.success(t('widgets.queue.lane.errorCopied')),
      () => notify.error(t('widgets.queue.copyFailed'))
    );

  return (
    <Stack gap="1.5">
      {error.errorType ? (
        <Text fontFamily="mono" fontSize="sm" overflowWrap="anywhere">
          {error.errorType}
        </Text>
      ) : null}
      {message ? (
        <Text color="fg.error" fontSize="md" lineHeight="1.4" overflowWrap="anywhere">
          {message}
        </Text>
      ) : null}
      <HStack gap="1.5">
        {canRetryBatch(batch) ? (
          <Button size="xs" variant="outline" onClick={() => void actions.retry(batch, 'failed')}>
            {t('common.retry')}
          </Button>
        ) : null}
        <Button size="xs" variant="outline" onClick={copyError}>
          {t('widgets.queue.lane.copyError')}
        </Button>
        <IconButton
          aria-label={t('widgets.queue.lane.traceback')}
          color="fg.muted"
          size="xs"
          tooltip={t('widgets.queue.lane.traceback')}
          variant="ghost"
          onClick={() => onRawData({ itemId: error.itemId, view: 'error' })}
        >
          <Icon as={ScrollTextIcon} boxSize="3.5" />
        </IconButton>
      </HStack>
      <Divider />
    </Stack>
  );
};

export interface BatchCardProps {
  actions: BatchActions;
  batch: QueueBatchSummary;
  id: string;
  isForeign: boolean;
  /** The inspector shows the meta line here, after the settings, rather than under the title. */
  meta?: ReactNode;
  /** A "…" for the batch, at the end of the Recall row. */
  menu?: ReactNode;
  section: QueueLaneSection;
  selectedItemId: number | null;
  title: string;
  onSelectItem: (itemId: number | null) => void;
}

export const BatchCard = ({
  actions,
  batch,
  id,
  isForeign,
  menu,
  meta,
  section,
  selectedItemId,
  title,
  onSelectItem,
}: BatchCardProps) => {
  const { t } = useTranslation();
  const { batchRecall, recallBatch } = useQueueUi();
  const recallPart = useMenuPart(batchRecall);
  const rawDataPart = useMenuPart(rawDataDialog);
  const [lineCount, setLineCount] = useState(ITEM_LINES_SHOWN);
  const [tileCount, setTileCount] = useState(RESULT_TILES_SHOWN);
  const [rawData, setRawData] = useState<RawDataTarget | null>(null);
  const isQueued = section === 'next';
  const isInspector = meta !== undefined;
  const open = useBatchItemGroup(batch, 'open', isQueued);
  const finished = useBatchItemGroup(batch, 'finished', !isQueued);
  const items = isQueued ? open.items : finished.items;
  const description = useMemo(() => describeQueueBatch(batch), [batch]);
  const isWorkflow = description.title.kind === 'workflow';
  const picked = selectedItemId === null ? null : (items.find((item) => item.id === selectedItemId) ?? null);
  const target = useMemo(() => getBatchRecallTarget(batch, picked), [batch, picked]);
  const sample = useMemo(() => extractGenerationMeta({ fieldValues: batch.sampleFieldValues }), [batch]);
  const failedOutright = section === 'history' && hasFailedOutright(batch);
  const { counts } = batch;
  // A running batch has no finished item yet; its running one records the same graph.
  const detailItemId = batch.firstError?.itemId ?? items[0]?.id ?? batch.running[0]?.itemId ?? null;

  useMountEffect(() => {
    if (!isWorkflow) {
      batchRecall.load();
    }
  });

  const results = useMemo(
    () => items.filter((item) => item.status === 'completed' || item.status === 'failed'),
    [items]
  );
  const resultTotal = counts.completed + counts.failed;
  const selectedIndex = results.findIndex((item) => item.id === selectedItemId);
  const shownResults = results.slice(0, Math.max(tileCount, selectedIndex + 1));
  const lineIndex = open.items.findIndex((item) => item.id === selectedItemId);
  const shownLines = open.items.slice(0, Math.max(lineCount, lineIndex + 1));
  const openTotal = counts.pending + counts.waiting + counts.inProgress;
  // Labelled against every loaded item, so a line and the picked item never name the same item differently.
  const variations = useMemo(() => describeItemVariations(items, batch.variations), [batch.variations, items]);
  const pickedVariation = picked ? (variations[items.indexOf(picked)] ?? null) : null;

  const showMore = (group: typeof open, shown: number, setShown: (count: number) => void) => {
    setShown(shown + SHOW_MORE_STEP);

    if (group.items.length < shown + SHOW_MORE_STEP) {
      group.fetchNextPage();
    }
  };
  const callbacks: ItemCallbacks = {
    onRawData: (itemId) => openRawData({ itemId, view: null }),
    onRetry: (itemId) => void actions.retryItem(itemId),
    onSelect: onSelectItem,
    onUseSeed: (item) => recallBatch(getBatchRecallTarget(batch, item), 'seed'),
  };
  const openRawData = (next: RawDataTarget) => {
    rawDataDialog.load();
    setRawData(next);
  };
  const changeRawData = (next: RawDataTarget | null) => {
    // Stepping through items in the dialog moves the pick in the lane with it.
    if (next && rawData && next.itemId !== rawData.itemId) {
      onSelectItem(next.itemId);
    }
    setRawData(next);
  };

  const prompt = (recallState: QueueBatchRecallState | null) =>
    (recallState?.submission?.positivePrompt ?? sample.positivePrompt)?.trim();
  const negative = (recallState: QueueBatchRecallState | null) =>
    (recallState?.submission ? recallState.submission.negativePrompt : sample.negativePrompt)?.trim();

  const renderBody = (recallState: QueueBatchRecallState | null) => {
    const positive = prompt(recallState);
    const negativeText = negative(recallState);
    const seedPickReason =
      !picked && counts.total > 1
        ? t(isQueued ? 'widgets.queue.lane.recall.pickItem' : 'widgets.queue.lane.recall.pickResult')
        : null;
    const variety = isQueued ? formatBatchVariety(t, description.variety) : null;
    const cancelQueued =
      section === 'now' && counts.pending > 0 ? (
        <Button size="xs" variant="outline" onClick={() => actions.cancelQueued(batch)}>
          {t('widgets.queue.lane.cancelQueuedCount', { count: counts.pending })}
        </Button>
      ) : null;
    const recallRow = isWorkflow ? (
      <HStack align="flex-end" gap="1.5">
        <Box flex="1" minW="0">
          <WorkflowBlock batch={batch} detailItemId={detailItemId} picked={picked} />
        </Box>
        {cancelQueued}
        {menu}
      </HStack>
    ) : (
      <HStack flexWrap="wrap" gap="1.5">
        {recallState ? (
          <BatchRecallButton options={withSeedPick(recallState.options, seedPickReason)} target={target} />
        ) : null}
        {/* Only beside a Recall that can act on it: without kept settings Recall itself is unavailable. */}
        {recallState?.submission &&
        picked &&
        counts.total > 1 &&
        recallState.options.all.available &&
        recallState.options.seed.available ? (
          <Text color="fg.muted" fontSize="sm">
            {t('widgets.queue.lane.recall.seedReady')}
          </Text>
        ) : null}
        {section === 'history' && !failedOutright && counts.failed > 0 && canRetryBatch(batch) ? (
          <Button size="xs" variant="outline" onClick={() => void actions.retry(batch, 'failed')}>
            {t('widgets.queue.lane.retryFailed', { count: counts.failed })}
          </Button>
        ) : null}
        {section === 'history' && counts.canceled > 0 && canRetryBatch(batch) ? (
          <Button size="xs" variant="outline" onClick={() => void actions.retry(batch, 'canceled')}>
            {t('widgets.queue.lane.retryCanceled', { count: counts.canceled })}
          </Button>
        ) : null}
        <Box flex="1" />
        {cancelQueued}
        {menu}
      </HStack>
    );
    const promptBlock = (
      <Stack gap="0.5">
        {positive ? (
          <Text fontSize="md" lineHeight="1.4" overflowWrap="anywhere" whiteSpace="pre-wrap">
            {positive}
          </Text>
        ) : null}
        {negativeText ? (
          <Text color="fg.muted" fontSize="sm" overflowWrap="anywhere" whiteSpace="pre-wrap">
            {t('widgets.queue.lane.negative', { prompt: negativeText })}
          </Text>
        ) : null}
        {isWorkflow ? null : <SettingsLine detailItemId={detailItemId} recall={recallState} />}
        {meta}
      </Stack>
    );
    const notKept =
      recallState && !recallState.isPending && !recallState.submission && !isWorkflow ? (
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.queue.lane.settingsNotKept')}
        </Text>
      ) : null;
    const running =
      section === 'now' ? (
        <HStack flexWrap="wrap" gap="1">
          <ResultStripTiles
            isForeign={isForeign}
            items={shownResults}
            selectedItemId={selectedItemId}
            onSelect={onSelectItem}
          />
          <Text
            color="fg.muted"
            fontSize="sm"
            fontVariantNumeric="tabular-nums"
            ms={shownResults.length > 0 ? '1' : '0'}
          >
            {t('widgets.queue.lane.doneQueued', {
              done: description.progress.done,
              queued: counts.pending + counts.waiting,
            })}
          </Text>
        </HStack>
      ) : null;
    const resultGrid =
      section === 'history' && (!failedOutright || counts.failed > 1) && shownResults.length > 0 ? (
        <ResultGrid
          isForeign={isForeign}
          items={shownResults}
          more={resultTotal - shownResults.length}
          selectedItemId={selectedItemId}
          onSelect={onSelectItem}
          onShowMore={() => showMore(finished, tileCount, setTileCount)}
        />
      ) : null;
    const canceledNote =
      section === 'history' && counts.canceled > 0 ? (
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.queue.lane.canceledDone', { done: counts.completed, total: counts.total })}
        </Text>
      ) : null;
    const pickedBlock =
      picked && !isQueued ? (
        <PickedItemBlock
          callbacks={callbacks}
          canRetry={canRetryBatch(batch)}
          isForeign={isForeign}
          item={picked}
          variation={pickedVariation}
        />
      ) : null;
    const lines =
      isQueued && shownLines.length > 0 ? (
        <>
          <Divider />
          {variety ? (
            <Text color="fg.muted" fontSize="sm">
              {variety}
            </Text>
          ) : null}
          <QueuedItemLines
            callbacks={callbacks}
            items={shownLines}
            more={openTotal - shownLines.length}
            selectedItemId={selectedItemId}
            variations={variations}
            onShowMore={() => showMore(open, lineCount, setLineCount)}
          />
        </>
      ) : null;
    const failure = failedOutright ? <FailureBlock actions={actions} batch={batch} onRawData={openRawData} /> : null;

    // The inspector reads what was asked and acts on it first, then shows what came back (Details-Final-Wide).
    if (isInspector) {
      return (
        <>
          {failure}
          {promptBlock}
          {notKept}
          <Box pt="0.5">{recallRow}</Box>
          {running}
          {resultGrid}
          {canceledNote}
          {pickedBlock}
          {lines}
        </>
      );
    }

    // Inline, a finished batch leads with its results; a queued or running one with what it asks for (Journey 7–12).
    return isQueued || section === 'now' ? (
      <>
        {promptBlock}
        {running}
        {lines}
        {notKept}
        <Box pt="0.5">{recallRow}</Box>
      </>
    ) : (
      <>
        {failure}
        {resultGrid}
        {canceledNote}
        {pickedBlock}
        {promptBlock}
        {notKept}
        <Box pt="0.5">{recallRow}</Box>
      </>
    );
  };

  const Scope = recallPart.status === 'loaded' && !isWorkflow ? recallPart.part : null;

  return (
    <Stack gap="2" id={id}>
      {Scope ? <Scope target={target}>{renderBody}</Scope> : renderBody(null)}
      {rawDataPart.status === 'loaded' ? (
        <rawDataPart.part items={items} target={rawData} title={title} onChange={changeRawData} />
      ) : null}
    </Stack>
  );
};
