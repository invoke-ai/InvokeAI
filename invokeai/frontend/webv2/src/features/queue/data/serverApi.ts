import type { QueueProgressPreviewPayload, QueueQueryScope } from '@features/queue/core/types';
import type {
  CancelByBatchIdsResultDTO,
  InvocationCacheStatusDTO,
  QueueAndProcessorStatusDTO,
  QueueItemDeliveryResultDTO,
  QueueItemIdsResultDTO,
  QueueServerItemDTO,
  RetryItemsResultDTO,
} from '@features/queue/data/serverTypes';

import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { ApiError, apiFetch, apiFetchJson } from '@platform/transport/http';

const QUEUE_ID = 'default';
const QUEUE_MUTATION_CONCURRENCY = 8;
/** The backend's per-request cap on hydrating items by id (`MAX_QUEUE_ITEM_IDS_PER_REQUEST`). */
const QUEUE_ITEM_IDS_PER_REQUEST = 1000;
const buildQueueUrl = (path = ''): string => `/api/v1/queue/${QUEUE_ID}/${path}`;

const buildQueryString = (params: Record<string, string | undefined>): string => {
  const searchParams = new URLSearchParams();

  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) {
      searchParams.set(key, value);
    }
  }

  const queryString = searchParams.toString();

  return queryString ? `?${queryString}` : '';
};

const runConcurrent = async <T>(items: readonly T[], visit: (item: T) => Promise<unknown>): Promise<void> => {
  let nextIndex = 0;
  const worker = async (): Promise<void> => {
    while (nextIndex < items.length) {
      const item = items[nextIndex];
      nextIndex += 1;
      if (item !== undefined) {
        await visit(item);
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(QUEUE_MUTATION_CONCURRENCY, items.length) }, worker));
};

export const getQueueStatus = (
  scope: QueueQueryScope = {},
  signal?: AbortSignal
): Promise<QueueAndProcessorStatusDTO> =>
  apiFetchJson<QueueAndProcessorStatusDTO>(
    buildQueueUrl(`status${buildQueryString({ origin_prefix: scope.originPrefix })}`),
    { signal }
  );

/** The latest `invocation_progress` payload of each running item the user owns, with revisions. */
export const getProgressPreviews = (signal?: AbortSignal): Promise<QueueProgressPreviewPayload[]> =>
  apiFetchJson<QueueProgressPreviewPayload[]>(buildQueueUrl('previews'), { signal });

export const getQueueItem = (itemId: number, signal?: AbortSignal): Promise<QueueServerItemDTO> =>
  apiFetchJson<QueueServerItemDTO>(buildQueueUrl(`i/${itemId}`), { signal });

export const listAllQueueItems = (signal?: AbortSignal): Promise<QueueServerItemDTO[]> =>
  apiFetchJson<QueueServerItemDTO[]>(buildQueueUrl('list_all'), { signal });

/**
 * Fetch active ids separately; older servers may return a 404 or the app's HTML shell.
 * Probe again on the next read so a transient proxy error cannot permanently hide executing jobs.
 */
export const getActiveQueueItemIds = async (
  scope: QueueQueryScope = {},
  signal?: AbortSignal
): Promise<QueueItemIdsResultDTO> => {
  const owner = captureAccountScope();
  const requestSignal = signal ? AbortSignal.any([signal, owner.signal]) : owner.signal;
  requestSignal.throwIfAborted();

  let result: QueueItemIdsResultDTO;
  try {
    const response = await apiFetch(
      buildQueueUrl(`active_ids${buildQueryString({ origin_prefix: scope.originPrefix })}`),
      { signal: requestSignal }
    );
    const contentType = response.headers.get('content-type')?.split(';')[0]?.trim().toLowerCase();
    // Older packaged servers may serve their HTML shell for an unknown GET route.
    const unsupported = response.status === 200 && contentType === 'text/html';
    result = unsupported ? { item_ids: [] } : ((await response.json()) as QueueItemIdsResultDTO);
  } catch (error) {
    // Older servers may instead return 404. Only this optional endpoint falls back.
    if (!(error instanceof ApiError) || error.status !== 404) {
      throw error;
    }
    result = { item_ids: [] };
  }
  assertAccountScopeCurrent(owner);
  requestSignal.throwIfAborted();

  return result;
};

/** Hydrates items in request order, one bounded request per page of ids. */
export const getQueueItemsByIds = async (itemIds: number[], signal?: AbortSignal): Promise<QueueServerItemDTO[]> => {
  const results: QueueServerItemDTO[] = [];

  for (let start = 0; start < itemIds.length; start += QUEUE_ITEM_IDS_PER_REQUEST) {
    const page = await apiFetchJson<QueueServerItemDTO[]>(buildQueueUrl('items_by_ids'), {
      body: JSON.stringify({ item_ids: itemIds.slice(start, start + QUEUE_ITEM_IDS_PER_REQUEST) }),
      method: 'POST',
      signal,
    });
    results.push(...page);
  }

  return results;
};

export const cancelQueueItems = async (itemIds: number[], signal?: AbortSignal): Promise<void> => {
  await runConcurrent(itemIds, (itemId) => cancelQueueItem(itemId, signal));
};

/** `owner: 'all'` reaches other users' items for an administrator; anything else keeps the cancel to the caller's. */
export type QueueCancelScope = QueueQueryScope & { owner?: 'all' | 'me' };

const cancelAllQuery = ({ originPrefix, owner }: QueueCancelScope): string =>
  buildQueryString({ origin_prefix: originPrefix, owner: owner === 'all' ? 'all' : 'me' });

const cancelAllExceptCurrent = (scope: QueueCancelScope, signal?: AbortSignal): Promise<unknown> =>
  apiFetchJson(buildQueueUrl(`cancel_all_except_current${cancelAllQuery(scope)}`), { method: 'PUT', signal });

const cancelAll = (scope: QueueCancelScope, signal?: AbortSignal): Promise<unknown> =>
  apiFetchJson(buildQueueUrl(`cancel_all${cancelAllQuery(scope)}`), { method: 'PUT', signal });

/** The item as the cancel left it: unchanged, and so not canceled, when it had already finished. */
export const cancelQueueItem = (itemId: number, signal?: AbortSignal): Promise<QueueServerItemDTO> =>
  apiFetchJson<QueueServerItemDTO>(buildQueueUrl(`i/${itemId}/cancel`), { method: 'PUT', signal });

/** Cancels the scope in one server-side sweep; `keepCurrent` spares whatever is in progress. */
export const cancelScopedQueueItems = async (
  scope: QueueCancelScope = {},
  options: { keepCurrent?: boolean } = {}
): Promise<void> => {
  const owner = captureAccountScope();

  await (options.keepCurrent ? cancelAllExceptCurrent(scope, owner.signal) : cancelAll(scope, owner.signal));
  assertAccountScopeCurrent(owner);
};

export const cancelByBatchIds = async (batchIds: string[]): Promise<CancelByBatchIdsResultDTO> => {
  const owner = captureAccountScope();
  const result = await apiFetchJson<CancelByBatchIdsResultDTO>(buildQueueUrl('cancel_by_batch_ids'), {
    body: JSON.stringify({ batch_ids: batchIds }),
    method: 'PUT',
    signal: owner.signal,
  });

  assertAccountScopeCurrent(owner);

  return result;
};

export const retryItemsById = async (itemIds: number[]): Promise<RetryItemsResultDTO> => {
  const owner = captureAccountScope();
  const result = await apiFetchJson<RetryItemsResultDTO>(buildQueueUrl('retry_items_by_id'), {
    body: JSON.stringify(itemIds),
    method: 'PUT',
    signal: owner.signal,
  });

  assertAccountScopeCurrent(owner);

  return result;
};

export const claimQueueItemDelivery = async (
  itemId: number,
  action: 'claim' | 'confirm' | 'release',
  claimant: string
): Promise<QueueItemDeliveryResultDTO> => {
  const owner = captureAccountScope();
  const result = await apiFetchJson<QueueItemDeliveryResultDTO>(buildQueueUrl(`i/${itemId}/delivery`), {
    body: JSON.stringify({ action, claimant }),
    method: 'POST',
    signal: AbortSignal.any([owner.signal, AbortSignal.timeout(10_000)]),
  });

  assertAccountScopeCurrent(owner);

  return result;
};

const INVOCATION_CACHE_URL = '/api/v1/app/invocation_cache';

/** The invocation (node output) cache, distinct from the model cache. Members read it; changes are admin-only. */
export const getInvocationCacheStatus = (signal?: AbortSignal): Promise<InvocationCacheStatusDTO> =>
  apiFetchJson<InvocationCacheStatusDTO>(`${INVOCATION_CACHE_URL}/status`, { signal });

export const clearInvocationCache = (signal?: AbortSignal): Promise<unknown> =>
  apiFetchJson(INVOCATION_CACHE_URL, { method: 'DELETE', signal });

export const setInvocationCacheEnabled = (enabled: boolean, signal?: AbortSignal): Promise<unknown> =>
  apiFetchJson(`${INVOCATION_CACHE_URL}/${enabled ? 'enable' : 'disable'}`, { method: 'PUT', signal });

export const pauseQueueProcessor = (): Promise<unknown> =>
  apiFetchJson(buildQueueUrl('processor/pause'), { method: 'PUT' });

export const resumeQueueProcessor = (): Promise<unknown> =>
  apiFetchJson(buildQueueUrl('processor/resume'), { method: 'PUT' });
