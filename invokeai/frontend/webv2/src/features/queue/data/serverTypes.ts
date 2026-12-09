import type { QueueItemStatus, QueueResultVideo } from '@features/queue/core/types';

/** Private HTTP wire contracts. These names and fields mirror backend JSON. */
export interface QueueNodeFieldValueDTO {
  field_name: string;
  node_path: string;
  value: string | number | { image_name?: string } | null;
}

export interface QueueServerItemDTO {
  batch_id: string;
  completed_at?: string | null;
  created_at: string;
  destination?: string | null;
  /** The accelerator that processed this item, e.g. `cuda:1` or `xpu:1`. Null for older or unindexed rows. */
  device?: string | null;
  error_message?: string | null;
  error_traceback?: string | null;
  error_type?: string | null;
  field_values?: QueueNodeFieldValueDTO[] | null;
  item_id: number;
  origin?: string | null;
  /** Set on a workflow-call child; its outputs reach the user through the parent's results. */
  parent_item_id?: number | null;
  priority?: number | null;
  retried_from_item_id?: number | null;
  root_item_id?: number | null;
  session?: {
    graph?: Record<string, unknown>;
    prepared_source_mapping?: Record<string, string>;
    results?: Record<string, unknown>;
  };
  session_id: string;
  started_at?: string | null;
  status: QueueItemStatus;
  status_sequence?: number | null;
  updated_at: string;
  user_display_name?: string | null;
  user_email?: string | null;
  user_id?: string;
  workflow?: Record<string, unknown> | null;
}

export interface RetryItemsResultDTO {
  queue_id: string;
  retried_item_ids: number[];
  /** Each retried root paired with the item that re-runs it; absent from servers that predate the pairing. */
  retried_items?: { item_id: number; source_item_id: number }[];
}

export interface QueueItemDeliveryResultDTO {
  retry_after_ms?: number | null;
  status: 'claimed' | 'delivered' | 'held' | 'released';
}

export interface CancelByBatchIdsResultDTO {
  canceled: number;
}

export interface InvocationCacheStatusDTO {
  enabled: boolean;
  hits: number;
  max_size: number;
  misses: number;
  size: number;
}

export interface QueueImageDTO {
  board_id: string | null;
  created_at: string;
  height: number;
  image_name: string;
  image_url: string;
  is_intermediate: boolean;
  thumbnail_url: string;
  width: number;
}

export interface QueueVideoDTO {
  board_id?: string | null;
  created_at: string;
  duration: number;
  fps?: number | null;
  height: number;
  is_intermediate: boolean;
  media_origin?: string | null;
  video_category: QueueResultVideo['category'];
  thumbnail_url: string;
  video_name: string;
  video_url: string;
  width: number;
}

export interface QueueStatusCountsDTO {
  batch_id?: string | null;
  canceled: number;
  completed: number;
  failed: number;
  in_progress: number;
  item_id?: number | null;
  pending: number;
  queue_id: string;
  session_id?: string | null;
  total: number;
  user_in_progress?: number | null;
  user_pending?: number | null;
  waiting: number;
}

export interface QueueProcessorStatusDTO {
  is_processing: boolean;
  is_started: boolean;
  pause_after_batch_id?: string | null;
}

export interface QueueAndProcessorStatusDTO {
  mode?: 'FIFO' | 'round_robin';
  multiuser?: boolean;
  processor: QueueProcessorStatusDTO;
  queue: QueueStatusCountsDTO;
}

export interface QueueItemIdsResultDTO {
  item_ids: number[];
  executing_root_item_ids?: number[] | null;
}

export interface QueueResultRefDTO {
  kind: 'image' | 'video';
  name: string;
}

export interface BatchSummaryDTO {
  avg_duration_s: number | null;
  batch_id: string;
  completed_at: string | null;
  counts: {
    canceled: number;
    completed: number;
    failed: number;
    in_progress: number;
    pending: number;
    total: number;
    waiting: number;
  };
  created_at: string;
  destination: string | null;
  first_error: { error_message: string | null; error_type: string | null; item_id: number } | null;
  origin: string | null;
  pause_after: boolean;
  priority: number;
  project_id: string | null;
  queue_id: string;
  result_preview: { refs: QueueResultRefDTO[]; total: number };
  running: { device: string | null; item_id: number; started_at: string | null }[];
  runs: number;
  sample_field_values: QueueNodeFieldValueDTO[] | null;
  started_at: string | null;
  user_display_name: string | null;
  user_email: string | null;
  user_id: string;
  variations: { distinct: number; field_name: string; node_path: string }[] | null;
  workflow_name: string | null;
}

export interface BatchListResultDTO {
  items: BatchSummaryDTO[];
  next_cursor: string | null;
  totals: { all: number; canceled: number; failed: number };
}

export interface BatchItemSummaryDTO {
  batch_id: string;
  completed_at: string | null;
  created_at: string;
  destination: string | null;
  device?: string | null;
  error_message?: string | null;
  error_type?: string | null;
  field_values: QueueNodeFieldValueDTO[] | null;
  item_id: number;
  origin: string | null;
  parent_item_id: number | null;
  priority?: number | null;
  result_refs?: QueueResultRefDTO[] | null;
  retried_from_item_id?: number | null;
  session_id?: string | null;
  started_at: string | null;
  status: QueueItemStatus;
  user_display_name: string | null;
  user_email: string | null;
  user_id: string;
}

export interface BatchItemListResultDTO {
  items: BatchItemSummaryDTO[];
  next_cursor: string | null;
  total: number;
}

export interface BatchBandResultDTO {
  band: 'first' | 'normal' | 'last';
  batch_id: string;
  priority: number;
  updated: number;
}
