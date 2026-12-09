import type { QueueItemStatus, QueueNodeFieldValue, QueueQueryScope } from './types';

export type QueueLaneSection = 'now' | 'next' | 'history';
export type QueueBand = 'first' | 'normal' | 'last';
export type QueueBatchOwner = 'me' | 'all';
export type QueueJobsScope = 'active-project' | 'mine' | 'everyone';
export type QueueHistoryFilter = 'failed' | 'canceled';
export type QueueBatchItemGroup = 'open' | 'finished';

export interface QueueLaneScope extends QueueQueryScope {
  owner: QueueBatchOwner;
}

export interface QueueResultRef {
  kind: 'image' | 'video';
  name: string;
}

export interface QueueBatchVariation {
  distinct: number;
  fieldName: string;
  nodePath: string;
}

export interface QueueBatchCounts {
  canceled: number;
  completed: number;
  failed: number;
  inProgress: number;
  pending: number;
  total: number;
  waiting: number;
}

export interface QueueBatchRunningItem {
  device: string | null;
  itemId: number;
  startedAt: string | null;
}

export interface QueueBatchError {
  errorMessage: string | null;
  errorType: string | null;
  itemId: number;
}

export interface QueueBatchSummary {
  avgDurationSeconds: number | null;
  batchId: string;
  completedAt: string | null;
  counts: QueueBatchCounts;
  createdAt: string;
  destination: string | null;
  firstError: QueueBatchError | null;
  origin: string | null;
  pauseAfter: boolean;
  priority: number;
  projectId: string | null;
  queueId: string;
  resultPreview: { refs: QueueResultRef[]; total: number };
  running: QueueBatchRunningItem[];
  runs: number;
  sampleFieldValues: QueueNodeFieldValue[] | null;
  startedAt: string | null;
  userDisplayName: string | null;
  userEmail: string | null;
  userId: string;
  variations: QueueBatchVariation[] | null;
  workflowName: string | null;
}

export interface QueueBatchPage {
  items: QueueBatchSummary[];
  nextCursor: string | null;
  totals: { all: number; canceled: number; failed: number };
}

export interface QueueBatchItem {
  batchId: string;
  completedAt: string | null;
  createdAt: string;
  destination: string | null;
  device: string | null;
  errorMessage: string | null;
  errorType: string | null;
  fieldValues: QueueNodeFieldValue[] | null;
  id: number;
  origin: string | null;
  parentItemId: number | null;
  priority: number | null;
  resultRefs: QueueResultRef[] | null;
  retriedFromItemId: number | null;
  sessionId: string | null;
  startedAt: string | null;
  status: QueueItemStatus;
  userDisplayName: string | null;
  userEmail: string | null;
  userId: string;
}

export interface QueueBatchItemPage {
  items: QueueBatchItem[];
  nextCursor: string | null;
  total: number;
}

export interface QueueBatchBandResult {
  band: QueueBand;
  batchId: string;
  priority: number;
  updated: number;
}

export interface QueueRetrySelector {
  batchId?: string;
  originPrefix?: string;
  statuses?: readonly QueueHistoryFilter[];
}

export interface QueueLaneCommands {
  /** Leaves the batch's running items alone; resolves with how many it canceled. */
  cancelBatchQueued(batchId: string): Promise<number>;
  clearHistory(scope: QueueLaneScope): Promise<void>;
  pauseAfterBatch(batchId: string | null): Promise<void>;
  retryBySelector(selector: QueueRetrySelector): Promise<number[]>;
  setBatchBand(batchId: string, band: QueueBand): Promise<QueueBatchBandResult>;
}

/** Legacy batch ids can repeat across accounts, so a batch is its owner plus its id wherever several owners show. */
export const getQueueBatchIdentity = (batch: { batchId: string; userId: string }): string =>
  `${batch.userId}\u0000${batch.batchId}`;

export const bandOfPriority = (priority: number): QueueBand =>
  priority > 0 ? 'first' : priority < 0 ? 'last' : 'normal';

const BANDS_BY_RANK: readonly QueueBand[] = ['last', 'normal', 'first'];

const stepBand = (band: QueueBand, step: 1 | -1): QueueBand | null =>
  BANDS_BY_RANK[BANDS_BY_RANK.indexOf(band) + step] ?? null;

export const getPromotedBand = (band: QueueBand): QueueBand | null => stepBand(band, 1);

export const getDemotedBand = (band: QueueBand): QueueBand | null => stepBand(band, -1);

export const STICKY_NOW_GRACE_MS = 1_500;

export interface QueueStickyNow {
  /** What Now shows: the server's Now batches and the held ones, in the order each first appeared. */
  batches: readonly QueueBatchSummary[];
  /** When each held batch lets go, by `getQueueBatchIdentity`. */
  heldUntil: ReadonlyMap<string, number>;
}

/**
 * Holds a batch that left the server's Now in Now for the grace, unless History already shows it: between two of its
 * items it is briefly in Up next, and the reads of Now, Up next and History land in any order. A held batch shows its
 * Up next summary when that read has it, else its last Now summary. `history` holds batch identities.
 */
export const resolveStickyNow = (
  previous: QueueStickyNow | null,
  reads: { history: ReadonlySet<string>; next: readonly QueueBatchSummary[]; now: readonly QueueBatchSummary[] },
  clock: number
): QueueStickyNow & { expiresAt: number | null } => {
  const serverNow = new Map(reads.now.map((batch) => [getQueueBatchIdentity(batch), batch]));
  const inNext = new Map(reads.next.map((batch) => [getQueueBatchIdentity(batch), batch]));
  const heldUntil = new Map<string, number>();
  const kept: QueueBatchSummary[] = [];

  for (const batch of previous?.batches ?? []) {
    const identity = getQueueBatchIdentity(batch);
    const current = serverNow.get(identity);
    const until = previous?.heldUntil.get(identity) ?? clock + STICKY_NOW_GRACE_MS;

    if (current) {
      kept.push(current);
    } else if (!reads.history.has(identity) && until > clock) {
      heldUntil.set(identity, until);
      kept.push(inNext.get(identity) ?? batch);
    }
  }

  const keptIds = new Set(kept.map(getQueueBatchIdentity));
  const batches = [...kept, ...reads.now.filter((batch) => !keptIds.has(getQueueBatchIdentity(batch)))];
  const expiresAt = heldUntil.size === 0 ? null : Math.min(...heldUntil.values());

  return { batches, expiresAt, heldUntil };
};
