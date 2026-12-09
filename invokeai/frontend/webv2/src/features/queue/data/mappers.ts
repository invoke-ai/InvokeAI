import type {
  QueueBatchItem,
  QueueBatchItemPage,
  QueueBatchPage,
  QueueBatchSummary,
  QueueResultRef,
} from '@features/queue/core/lane';
import type {
  QueueBackendItem,
  QueueCounts,
  QueueItemDetailReadModel,
  QueueItemIdsReadModel,
  QueueItemReadModel,
  QueueNodeFieldValue,
  QueueStatusReadModel,
} from '@features/queue/core/types';

import { getOutputImageNames } from '@platform/core/outputImages';
import { normalizeServerTimestamp } from '@platform/time/serverTimestamp';

import type {
  BatchItemListResultDTO,
  BatchItemSummaryDTO,
  BatchListResultDTO,
  BatchSummaryDTO,
  QueueAndProcessorStatusDTO,
  QueueItemIdsResultDTO,
  QueueNodeFieldValueDTO,
  QueueResultRefDTO,
  QueueServerItemDTO,
  QueueStatusCountsDTO,
} from './serverTypes';

const mapNodeFieldValue = (dto: QueueNodeFieldValueDTO): QueueNodeFieldValue => ({
  fieldName: dto.field_name,
  nodePath: dto.node_path,
  value: dto.value && typeof dto.value === 'object' ? { imageName: dto.value.image_name } : dto.value,
});

/** The server sends naive UTC; absent and null stay as they are. */
const normalizeOptionalTimestamp = <T extends string | null | undefined>(value: T): T =>
  (typeof value === 'string' ? normalizeServerTimestamp(value) : value) as T;

const getResultImageNames = (dto: QueueServerItemDTO): string[] => {
  return Object.values(dto.session?.results ?? {}).flatMap(getOutputImageNames);
};

export const mapQueueItemDTO = (dto: QueueServerItemDTO): QueueItemReadModel => ({
  batchId: dto.batch_id,
  completedAt: normalizeOptionalTimestamp(dto.completed_at),
  createdAt: normalizeServerTimestamp(dto.created_at),
  destination: dto.destination,
  device: dto.device,
  errorMessage: dto.error_message,
  errorTraceback: dto.error_traceback,
  errorType: dto.error_type,
  fieldValues:
    dto.field_values === null || dto.field_values === undefined
      ? dto.field_values
      : dto.field_values.map(mapNodeFieldValue),
  id: dto.item_id,
  origin: dto.origin,
  parentItemId: dto.parent_item_id,
  priority: dto.priority,
  resultImageNames: getResultImageNames(dto),
  retriedFromItemId: dto.retried_from_item_id,
  sessionId: dto.session_id,
  startedAt: normalizeOptionalTimestamp(dto.started_at),
  status: dto.status,
  statusSequence: dto.status_sequence,
  updatedAt: normalizeServerTimestamp(dto.updated_at),
  userDisplayName: dto.user_display_name,
  userEmail: dto.user_email,
  userId: dto.user_id,
  workflowName: typeof dto.workflow?.name === 'string' ? dto.workflow.name : undefined,
});

/** The saved execution data alone; the live row keeps its own narrower mapping. */
export const mapQueueItemDetailDTO = (dto: QueueServerItemDTO): QueueItemDetailReadModel => ({
  errorMessage: dto.error_message ?? null,
  errorTraceback: dto.error_traceback ?? null,
  errorType: dto.error_type ?? null,
  fieldValues: dto.field_values?.map(mapNodeFieldValue) ?? null,
  graph: dto.session?.graph ?? {},
  id: dto.item_id,
  priority: dto.priority ?? null,
  results: dto.session?.results ?? {},
  sessionId: dto.session_id,
  status: dto.status,
  workflow: dto.workflow ?? null,
});

export const mapQueueBackendItemDTO = (dto: QueueServerItemDTO): QueueBackendItem => ({
  batchId: dto.batch_id,
  destination: dto.destination,
  errorMessage: dto.error_message,
  errorType: dto.error_type,
  id: dto.item_id,
  origin: dto.origin,
  status: dto.status,
});

export const mapQueueItemIdsDTO = (dto: QueueItemIdsResultDTO): QueueItemIdsReadModel => ({
  itemIds: dto.item_ids,
  ...(dto.executing_root_item_ids === undefined ? {} : { executingRootItemIds: dto.executing_root_item_ids }),
});

const mapQueueCountsDTO = (dto: QueueStatusCountsDTO): QueueCounts => ({
  batchId: dto.batch_id,
  canceled: dto.canceled,
  completed: dto.completed,
  failed: dto.failed,
  inProgress: dto.in_progress,
  itemId: dto.item_id,
  pending: dto.pending,
  queueId: dto.queue_id,
  sessionId: dto.session_id,
  total: dto.total,
  userInProgress: dto.user_in_progress,
  userPending: dto.user_pending,
  waiting: dto.waiting,
});

export const mapQueueStatusDTO = (dto: QueueAndProcessorStatusDTO): QueueStatusReadModel => ({
  processor: {
    isProcessing: dto.processor.is_processing,
    isStarted: dto.processor.is_started,
    ...(dto.processor.pause_after_batch_id === undefined
      ? {}
      : { pauseAfterBatchId: dto.processor.pause_after_batch_id }),
  },
  queue: mapQueueCountsDTO(dto.queue),
  ...(dto.mode === undefined ? {} : { mode: dto.mode }),
  ...(dto.multiuser === undefined ? {} : { multiuser: dto.multiuser }),
});

const mapResultRefDTO = (dto: QueueResultRefDTO): QueueResultRef => ({ kind: dto.kind, name: dto.name });

const mapNodeFieldValues = (values: QueueNodeFieldValueDTO[] | null | undefined) =>
  values ? values.map(mapNodeFieldValue) : null;

export const mapBatchSummaryDTO = (dto: BatchSummaryDTO): QueueBatchSummary => ({
  avgDurationSeconds: dto.avg_duration_s,
  batchId: dto.batch_id,
  completedAt: normalizeOptionalTimestamp(dto.completed_at),
  counts: {
    canceled: dto.counts.canceled,
    completed: dto.counts.completed,
    failed: dto.counts.failed,
    inProgress: dto.counts.in_progress,
    pending: dto.counts.pending,
    total: dto.counts.total,
    waiting: dto.counts.waiting,
  },
  createdAt: normalizeServerTimestamp(dto.created_at),
  destination: dto.destination,
  firstError: dto.first_error
    ? {
        errorMessage: dto.first_error.error_message,
        errorType: dto.first_error.error_type,
        itemId: dto.first_error.item_id,
      }
    : null,
  origin: dto.origin,
  pauseAfter: dto.pause_after,
  priority: dto.priority,
  projectId: dto.project_id,
  queueId: dto.queue_id,
  resultPreview: { refs: dto.result_preview.refs.map(mapResultRefDTO), total: dto.result_preview.total },
  running: dto.running.map((item) => ({
    device: item.device,
    itemId: item.item_id,
    startedAt: normalizeOptionalTimestamp(item.started_at),
  })),
  runs: dto.runs,
  sampleFieldValues: mapNodeFieldValues(dto.sample_field_values),
  startedAt: normalizeOptionalTimestamp(dto.started_at),
  userDisplayName: dto.user_display_name,
  userEmail: dto.user_email,
  userId: dto.user_id,
  variations:
    dto.variations?.map((variation) => ({
      distinct: variation.distinct,
      fieldName: variation.field_name,
      nodePath: variation.node_path,
    })) ?? null,
  workflowName: dto.workflow_name,
});

export const mapBatchListDTO = (dto: BatchListResultDTO): QueueBatchPage => ({
  items: dto.items.map(mapBatchSummaryDTO),
  nextCursor: dto.next_cursor,
  totals: { all: dto.totals.all, canceled: dto.totals.canceled, failed: dto.totals.failed },
});

export const mapBatchItemSummaryDTO = (dto: BatchItemSummaryDTO): QueueBatchItem => ({
  batchId: dto.batch_id,
  completedAt: normalizeOptionalTimestamp(dto.completed_at),
  createdAt: normalizeServerTimestamp(dto.created_at),
  destination: dto.destination,
  device: dto.device ?? null,
  errorMessage: dto.error_message ?? null,
  errorType: dto.error_type ?? null,
  fieldValues: mapNodeFieldValues(dto.field_values),
  id: dto.item_id,
  origin: dto.origin,
  parentItemId: dto.parent_item_id,
  priority: dto.priority ?? null,
  resultRefs: dto.result_refs?.map(mapResultRefDTO) ?? null,
  retriedFromItemId: dto.retried_from_item_id ?? null,
  sessionId: dto.session_id ?? null,
  startedAt: normalizeOptionalTimestamp(dto.started_at),
  status: dto.status,
  userDisplayName: dto.user_display_name,
  userEmail: dto.user_email,
  userId: dto.user_id,
});

export const mapBatchItemListDTO = (dto: BatchItemListResultDTO): QueueBatchItemPage => ({
  items: dto.items.map(mapBatchItemSummaryDTO),
  nextCursor: dto.next_cursor,
  total: dto.total,
});
