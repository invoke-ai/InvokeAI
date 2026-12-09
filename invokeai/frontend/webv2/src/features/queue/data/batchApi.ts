import type {
  QueueBand,
  QueueBatchBandResult,
  QueueBatchItemGroup,
  QueueBatchItemPage,
  QueueBatchPage,
  QueueHistoryFilter,
  QueueLaneScope,
  QueueLaneSection,
  QueueRetrySelector,
} from '@features/queue/core/lane';

import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { apiFetchJson } from '@platform/transport/http';

import type {
  BatchBandResultDTO,
  BatchItemListResultDTO,
  BatchListResultDTO,
  CancelByBatchIdsResultDTO,
  RetryItemsResultDTO,
} from './serverTypes';

import { UTILITY_QUEUE_ITEM_ORIGIN_PREFIX } from './events';
import { mapBatchItemListDTO, mapBatchListDTO } from './mappers';

const QUEUE_URL = '/api/v1/queue/default/';

/** A lane read that hangs would hold its refresh group, so every one has a deadline. */
export const QUEUE_BATCH_READ_TIMEOUT_MS = 10_000;

const withReadDeadline = (signal?: AbortSignal): AbortSignal =>
  signal
    ? AbortSignal.any([signal, AbortSignal.timeout(QUEUE_BATCH_READ_TIMEOUT_MS)])
    : AbortSignal.timeout(QUEUE_BATCH_READ_TIMEOUT_MS);

const withQuery = (path: string, params: Record<string, string | null | undefined>): string => {
  const query = new URLSearchParams();

  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null) {
      query.set(key, value);
    }
  }

  const queryString = query.toString();

  return `${QUEUE_URL}${path}${queryString ? `?${queryString}` : ''}`;
};

const putForAccount = async <T>(url: string, body?: unknown): Promise<T> => {
  const owner = captureAccountScope();
  const result = await apiFetchJson<T>(url, {
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    method: 'PUT',
    signal: owner.signal,
  });

  assertAccountScopeCurrent(owner);

  return result;
};

export interface QueueBatchListRequest {
  cursor: string | null;
  limit: number;
  scope: QueueLaneScope;
  section: QueueLaneSection;
  status?: QueueHistoryFilter;
}

export const readQueueBatches = async (
  { cursor, limit, scope, section, status }: QueueBatchListRequest,
  signal?: AbortSignal
): Promise<QueueBatchPage> =>
  mapBatchListDTO(
    await apiFetchJson<BatchListResultDTO>(
      withQuery('batches', {
        cursor,
        limit: String(limit),
        origin_prefix: scope.originPrefix,
        owner: scope.owner,
        section,
        status: section === 'history' ? status : undefined,
      }),
      { signal: withReadDeadline(signal) }
    )
  );

/** `userId` names the row's owner for an administrator: a legacy batch id can be shared by two accounts. */
export const readQueueBatchItems = async (
  batchId: string,
  {
    cursor,
    group,
    limit,
    userId,
  }: { cursor: string | null; group: QueueBatchItemGroup; limit: number; userId?: string | null },
  signal?: AbortSignal
): Promise<QueueBatchItemPage> =>
  mapBatchItemListDTO(
    await apiFetchJson<BatchItemListResultDTO>(
      withQuery(`b/${encodeURIComponent(batchId)}/items`, { cursor, group, limit: String(limit), user_id: userId }),
      { signal: withReadDeadline(signal) }
    )
  );

export const setQueueBatchBand = async (batchId: string, band: QueueBand): Promise<QueueBatchBandResult> => {
  const result = await putForAccount<BatchBandResultDTO>(`${QUEUE_URL}b/${encodeURIComponent(batchId)}/band`, {
    band,
  });

  return { band: result.band, batchId: result.batch_id, priority: result.priority, updated: result.updated };
};

export const cancelQueueBatchesQueued = async (batchIds: string[]): Promise<number> =>
  (
    await putForAccount<CancelByBatchIdsResultDTO>(`${QUEUE_URL}cancel_by_batch_ids`, {
      batch_ids: batchIds,
      include_in_progress: false,
    })
  ).canceled;

/** Utility jobs are never retried, so a selector never reaches them. */
export const retryQueueItemsBySelector = ({
  batchId,
  originPrefix,
  statuses,
}: QueueRetrySelector): Promise<RetryItemsResultDTO> =>
  putForAccount<RetryItemsResultDTO>(`${QUEUE_URL}retry_by_selector`, {
    batch_id: batchId ?? null,
    except_origin_prefixes: [UTILITY_QUEUE_ITEM_ORIGIN_PREFIX],
    origin_prefix: originPrefix ?? null,
    statuses: statuses ?? ['failed'],
  });

/** `owner: 'me'` keeps an administrator's clear to their own history; the server's default reaches everyone's. */
export const pruneQueueHistory = async ({ originPrefix, owner }: QueueLaneScope): Promise<void> => {
  await putForAccount(withQuery('prune', { origin_prefix: originPrefix, owner }));
};

export const setQueuePauseAfterBatch = async (batchId: string | null): Promise<void> => {
  await putForAccount(`${QUEUE_URL}processor/pause_after`, { batch_id: batchId });
};
