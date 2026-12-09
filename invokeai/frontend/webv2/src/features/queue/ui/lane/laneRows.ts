import type { QueueBand, QueueBatchSummary, QueueLaneSection } from '@features/queue/core/lane';

import { bandOfPriority, getQueueBatchIdentity } from '@features/queue/core/lane';

export interface LaneSectionData {
  batches: readonly QueueBatchSummary[];
  hasNextPage: boolean;
  pageCount: number;
  status: 'error' | 'pending' | 'success';
}

export type LaneRow =
  | { key: string; kind: 'header'; section: QueueLaneSection }
  | { key: string; kind: 'state'; section: QueueLaneSection; state: 'empty' | 'error' | 'loading' }
  | { key: string; kind: 'local-runs' }
  | { band: 'first' | 'last'; key: string; kind: 'band-label' }
  | { band: QueueBand; key: string; kind: 'band-zone'; ownerId: string }
  | { isViewer: boolean; key: string; kind: 'owner'; name: string | null }
  | {
      band: QueueBand;
      batch: QueueBatchSummary;
      firstRank: number | null;
      key: string;
      kind: 'batch';
      section: QueueLaneSection;
    }
  | { count: number; key: string; kind: 'others' }
  | { key: string; kind: 'more'; section: QueueLaneSection };

export interface LaneRowsInput {
  collapsed: readonly QueueLaneSection[];
  groupByOwner: boolean;
  hasLocalRuns: boolean;
  history: LaneSectionData;
  next: LaneSectionData;
  now: LaneSectionData;
  /** Now's batches, by `getQueueBatchIdentity`. */
  nowIds: readonly string[];
  othersCount: number;
  viewerUserId: string | null;
  /** While a batch is dragged, its owner's Up next shows a drop zone per band, empty ones included. */
  bandZonesFor?: string | null;
  /** In-flight band moves by `getQueueBatchIdentity`, shown where they land until the server's order arrives. */
  pendingBands?: ReadonlyMap<string, QueueBand>;
}

const BANDS: readonly QueueBand[] = ['first', 'normal', 'last'];
const NO_PENDING_BANDS: ReadonlyMap<string, QueueBand> = new Map();

const ownerName = (batch: QueueBatchSummary): string | null => batch.userDisplayName || batch.userEmail || null;

/** Everyone's view can hold one legacy batch id per owner, so its row keys tell owners apart too. */
const batchKey = (batch: QueueBatchSummary, groupByOwner: boolean): string =>
  groupByOwner ? `${batch.userId}:${batch.batchId}` : batch.batchId;

const batchRow = (
  section: QueueLaneSection,
  batch: QueueBatchSummary,
  groupByOwner: boolean,
  band = bandOfPriority(batch.priority),
  firstRank: number | null = null
): LaneRow => ({
  band,
  batch,
  firstRank,
  key: `batch:${batchKey(batch, groupByOwner)}`,
  kind: 'batch',
  section,
});

const sectionTail = (section: QueueLaneSection, data: LaneSectionData, rows: LaneRow[]): void => {
  if (data.hasNextPage) {
    rows.push({ key: `more:${section}:${data.pageCount}`, kind: 'more', section });
  }
};

const ownerRuns = (batches: readonly QueueBatchSummary[]): QueueBatchSummary[][] => {
  const runs: QueueBatchSummary[][] = [];

  for (const batch of batches) {
    const run = runs.at(-1);

    if (run && run[0]!.userId === batch.userId) {
      run.push(batch);
    } else {
      runs.push([batch]);
    }
  }

  return runs;
};

/** Mirrors the server's order for a pending move: the newest promotion tops First; Normal and Last run oldest first. */
const bandMembers = (
  run: readonly QueueBatchSummary[],
  band: QueueBand,
  pendingBands: ReadonlyMap<string, QueueBand>
): QueueBatchSummary[] => {
  const pendingBand = (batch: QueueBatchSummary) => pendingBands.get(getQueueBatchIdentity(batch));
  const members = run.filter((batch) => (pendingBand(batch) ?? bandOfPriority(batch.priority)) === band);
  const isMoved = (batch: QueueBatchSummary) => pendingBand(batch) === band;

  if (!members.some(isMoved)) {
    return members;
  }

  return band === 'first'
    ? [...members.filter(isMoved), ...members.filter((batch) => !isMoved(batch))]
    : [...members].sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt));
};

const nextRows = (
  batches: readonly QueueBatchSummary[],
  {
    bandZonesFor,
    groupByOwner,
    pendingBands,
    viewerUserId,
  }: Required<Pick<LaneRowsInput, 'bandZonesFor' | 'groupByOwner' | 'pendingBands' | 'viewerUserId'>>
) => {
  const rows: LaneRow[] = [];
  let isZoned = false;

  for (const run of ownerRuns(batches)) {
    const { userId } = run[0]!;
    const showZones: boolean = !isZoned && userId === bandZonesFor;
    let firstRank = 0;

    isZoned ||= showZones;

    if (groupByOwner) {
      rows.push({ isViewer: userId === viewerUserId, key: `owner:${userId}`, kind: 'owner', name: ownerName(run[0]!) });
    }

    for (const band of BANDS) {
      const members = bandMembers(run, band, pendingBands);

      if (showZones) {
        rows.push({ band, key: `band-zone:${userId}:${band}`, kind: 'band-zone', ownerId: userId });
      } else if (band !== 'normal' && members.length > 0) {
        rows.push({ band, key: `band:${userId}:${band}`, kind: 'band-label' });
      }

      rows.push(
        ...members.map((batch) => batchRow('next', batch, groupByOwner, band, band === 'first' ? ++firstRank : null))
      );
    }
  }

  return rows;
};

export const buildLaneRows = ({
  bandZonesFor = null,
  collapsed,
  groupByOwner,
  hasLocalRuns,
  history,
  next,
  now,
  nowIds,
  othersCount,
  pendingBands = NO_PENDING_BANDS,
  viewerUserId,
}: LaneRowsInput): LaneRow[] => {
  const rows: LaneRow[] = [];
  const byIdentity = new Map([...next.batches, ...now.batches].map((batch) => [getQueueBatchIdentity(batch), batch]));
  // Sections refetch separately, so a batch moving between them can briefly be in two; it shows in the earlier one.
  // A collapsed section claims nothing: it is not shown, and its read may be paused and stale.
  const claimed = new Set<string>();
  const unclaimed = (section: QueueLaneSection, batches: readonly QueueBatchSummary[]) =>
    batches.filter((batch) => {
      if (collapsed.includes(section)) {
        return false;
      }

      const identity = getQueueBatchIdentity(batch);

      if (claimed.has(identity)) {
        return false;
      }

      claimed.add(identity);
      return true;
    });
  const nowBatches = unclaimed(
    'now',
    nowIds.flatMap((identity) => byIdentity.get(identity) ?? [])
  );
  const nextBatches = unclaimed('next', next.batches);
  const historyBatches = unclaimed('history', history.batches);
  const sections: Record<QueueLaneSection, () => LaneRow[]> = {
    history: () => historyBatches.map((batch) => batchRow('history', batch, groupByOwner)),
    next: () => [
      ...(hasLocalRuns ? [{ key: 'local-runs', kind: 'local-runs' } as const] : []),
      ...nextRows(nextBatches, { bandZonesFor, groupByOwner, pendingBands, viewerUserId }),
    ],
    now: () => nowBatches.map((batch) => batchRow('now', batch, groupByOwner)),
  };
  const data: Record<QueueLaneSection, LaneSectionData> = { history, next, now };

  for (const section of ['now', 'next', 'history'] as const) {
    rows.push({ key: `header:${section}`, kind: 'header', section });

    if (collapsed.includes(section)) {
      continue;
    }

    const sectionRows = sections[section]();
    const hasBatches = sectionRows.some((row) => row.kind === 'batch');

    if (!hasBatches && data[section].status !== 'success') {
      // This tab's own unaccepted runs need no server read.
      rows.push(...sectionRows, {
        key: `state:${section}`,
        kind: 'state',
        section,
        state: data[section].status === 'error' ? 'error' : 'loading',
      });
      continue;
    }

    rows.push(...sectionRows);

    if (!hasBatches && !(section === 'next' && hasLocalRuns)) {
      rows.push({ key: `state:${section}`, kind: 'state', section, state: 'empty' });
    }

    if (section === 'next' && othersCount > 0) {
      rows.push({ count: othersCount, key: 'others', kind: 'others' });
    }

    sectionTail(section, data[section], rows);
  }

  return rows;
};
