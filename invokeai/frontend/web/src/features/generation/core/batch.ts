export const MIN_BATCH_COUNT = 1;
/** The queue's cap on one submission (`MAX_QUEUE_BATCH_ITEMS`). */
export const MAX_BATCH_COUNT = 10_000;

export const sanitizeBatchCount = (batchCount: unknown): number =>
  typeof batchCount === 'number' && Number.isFinite(batchCount)
    ? Math.min(MAX_BATCH_COUNT, Math.max(MIN_BATCH_COUNT, Math.round(batchCount)))
    : MIN_BATCH_COUNT;
