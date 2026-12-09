import type { QueueBand, QueueBatchItem, QueueBatchSummary, QueueHistoryFilter } from '@features/queue/core/lane';
import type { QueueBatchRecallTarget, QueueUiNotificationPort } from '@features/queue/ui/QueueUiContext';
import type { TFunction } from 'i18next';

import { bandOfPriority, getDemotedBand, getPromotedBand } from '@features/queue/core/lane';
import { queueCommands } from '@features/queue/publicApi';
import { noteQueueCancelRequested } from '@features/queue/runtime/cancelRequests';
import { requestQueueConfirmation } from '@features/queue/ui/queueConfirmationStore';
import { refreshQueue } from '@features/queue/ui/queueDataStore';
import { useQueueUi } from '@features/queue/ui/QueueUiContext';
import { getApiErrorMessage } from '@platform/transport/http';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

const BAND_NOTICE_KEYS = {
  first: 'widgets.queue.lane.movedFirst',
  last: 'widgets.queue.lane.movedLast',
  normal: 'widgets.queue.lane.movedNormal',
} satisfies Record<QueueBand, string>;

export const getOpenCount = ({ counts }: QueueBatchSummary): number =>
  counts.pending + counts.waiting + counts.inProgress;

export const getPromoteTarget = (band: QueueBand, firstRank: number | null): QueueBand | null =>
  band === 'first' ? (firstRank === 1 ? null : 'first') : getPromotedBand(band);

export const getDemoteTarget = (band: QueueBand): QueueBand | null => getDemotedBand(band);

export const getBatchRecallTarget = (
  batch: Pick<QueueBatchSummary, 'origin' | 'sampleFieldValues' | 'workflowName'>,
  picked: Pick<QueueBatchItem, 'fieldValues' | 'origin'> | null
): QueueBatchRecallTarget => ({
  fieldValues: picked?.fieldValues ?? batch.sampleFieldValues,
  origin: picked?.origin ?? batch.origin,
  workflowName: batch.workflowName,
});

const createBatchActions = (
  t: TFunction,
  notify: QueueUiNotificationPort,
  returnFocus: (() => HTMLElement | null) | undefined
) => {
  const report = (title: string, fallback: string) => (error: unknown) =>
    notify.error(title, getApiErrorMessage(error, fallback));

  const moveBatch = async (batchId: string, band: QueueBand): Promise<void> => {
    await queueCommands.setBatchBand(batchId, band);
    await refreshQueue();
  };

  const cancelBatch = async (batch: QueueBatchSummary, queuedOnly: boolean): Promise<void> => {
    const dropNote = noteQueueCancelRequested({ batchId: batch.batchId, kind: 'batch' });

    try {
      const canceled = queuedOnly
        ? await queueCommands.cancelBatchQueued(batch.batchId)
        : await queueCommands.cancelBatch(batch.batchId);

      await refreshQueue();

      if (canceled === 0) {
        dropNote();
        notify.info(t('widgets.queue.batchNothingToCancel'), t('widgets.queue.batchNothingToCancelDescription'));
      } else {
        notify.success(
          t('widgets.queue.batchCancellationRequested'),
          t('widgets.queue.batchCanceledCount', { count: canceled })
        );
      }
    } catch (error) {
      dropNote();
      report(t('widgets.queue.failedToCancelBatch'), t('widgets.queue.couldNotCancelBatch'))(error);
    }
  };

  const announceRetry = async (itemIds: readonly number[]): Promise<void> => {
    await refreshQueue();

    if (itemIds.length === 0) {
      notify.info(t('widgets.queue.retryNotQueued'), t('widgets.queue.lane.nothingToRetry'));
    } else {
      notify.success(t('widgets.queue.retryQueued'), t('widgets.queue.lane.retried', { count: itemIds.length }));
    }
  };
  const reportRetry = report(t('widgets.queue.retryFailed'), t('widgets.queue.couldNotRetryItem'));

  return {
    /**
     * Undo moves the batch back to its band; the server sets no rank, so a batch that was further down First returns
     * to its top, and a move within First offers no undo.
     */
    setBand: (batch: QueueBatchSummary, band: QueueBand): Promise<void> => {
      const previous = bandOfPriority(batch.priority);
      const title = t(BAND_NOTICE_KEYS[band]);

      return moveBatch(batch.batchId, band)
        .then(() =>
          previous === band
            ? notify.success(title)
            : notify.undoable(title, {
                message: previous === 'first' ? t('widgets.queue.lane.undoToTopOfFirst') : undefined,
                onUndo: () =>
                  void moveBatch(batch.batchId, previous).catch(report(t('widgets.queue.lane.moveFailed'), '')),
                supersedes: `queue-batch-band:${batch.batchId}`,
              })
        )
        .catch(report(t('widgets.queue.lane.moveFailed'), t('widgets.queue.lane.couldNotMove')));
    },
    cancelBatch: (batch: QueueBatchSummary): void => {
      if (getOpenCount(batch) <= 1) {
        void cancelBatch(batch, false);
        return;
      }

      requestQueueConfirmation({
        body: t('widgets.queue.cancelBatchConfirmationBody'),
        cancelLabel: t('widgets.queue.keepRunning'),
        confirmLabel: t('widgets.queue.cancelBatch'),
        onConfirm: () => cancelBatch(batch, false),
        returnFocus,
        title: t('widgets.queue.cancelBatchTitle'),
      });
    },
    cancelQueued: (batch: QueueBatchSummary): void => {
      // The server cancels waiting items with pending ones.
      const count = batch.counts.pending + batch.counts.waiting;

      if (count <= 1) {
        void cancelBatch(batch, true);
        return;
      }

      requestQueueConfirmation({
        body: t('widgets.queue.lane.cancelQueuedBatchBody', { count }),
        cancelLabel: t('widgets.queue.keepRunning'),
        confirmLabel: t('widgets.queue.lane.cancelQueued'),
        onConfirm: () => cancelBatch(batch, true),
        returnFocus,
        title: t('widgets.queue.lane.cancelQueuedTitle'),
      });
    },
    setPauseAfter: (batchId: string | null): Promise<void> =>
      queueCommands
        .pauseAfterBatch(batchId)
        .then(() => refreshQueue())
        .catch(report(t('widgets.queue.failedToPauseProcessor'), t('widgets.queue.couldNotChangeProcessor'))),
    retry: (batch: QueueBatchSummary, status: QueueHistoryFilter): Promise<void> =>
      queueCommands
        .retryBySelector({ batchId: batch.batchId, statuses: [status] })
        .then(announceRetry)
        .catch(reportRetry),
    retryItem: (itemId: number): Promise<void> =>
      queueCommands.retryItems([itemId]).then(announceRetry).catch(reportRetry),
  };
};

export type BatchActions = ReturnType<typeof createBatchActions>;

/** `returnFocus` places focus as a confirmation closes, for a lane whose focused batch may leave meanwhile. */
export const useBatchActions = (returnFocus?: () => HTMLElement | null): BatchActions => {
  const { t } = useTranslation();
  const { notify } = useQueueUi();

  return useMemo(() => createBatchActions(t, notify, returnFocus), [notify, returnFocus, t]);
};
