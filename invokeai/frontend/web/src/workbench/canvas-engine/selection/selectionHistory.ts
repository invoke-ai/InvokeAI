/**
 * Snapshots selection-changing calls into individual engine-history steps. Unchanged selections record nothing; replay
 * restores snapshots directly without recording again. A change is refused while a replay runs. One whose step history
 * could never keep is refused before it allocates when it is known to move the mask's extent, else rolled back to the
 * exact prior snapshot.
 */

import type { History } from '@workbench/canvas-engine/history/history';
import type { Rect, SelectionOp } from '@workbench/canvas-engine/types';

import { NO_HELD_ASSET_REFS } from '@workbench/canvas-engine/history/history';
import { isEmpty, roundOut } from '@workbench/canvas-engine/math/rect';

import type { ApplyMaskOutcome, SelectionCommit, SelectionSnapshot, SelectionState } from './selectionState';

const COMMIT_LABELS: Record<SelectionOp, string> = {
  add: 'Add to selection',
  intersect: 'Intersect selection',
  replace: 'Select',
  subtract: 'Subtract from selection',
};

const sameRect = (left: Rect | null, right: Rect | null): boolean =>
  left === right ||
  (left !== null &&
    right !== null &&
    left.x === right.x &&
    left.y === right.y &&
    left.width === right.width &&
    left.height === right.height);

const sameAlpha = (left: Uint8ClampedArray | null, right: Uint8ClampedArray | null): boolean => {
  if (left === null || right === null) {
    return left === right;
  }
  if (left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index += 1) {
    if (left[index] !== right[index]) {
      return false;
    }
  }
  return true;
};

const sameSnapshot = (left: SelectionSnapshot, right: SelectionSnapshot): boolean =>
  left.selected === right.selected &&
  left.commits.length === right.commits.length &&
  sameRect(left.rect, right.rect) &&
  sameRect(left.bounds, right.bounds) &&
  sameAlpha(left.alpha, right.alpha);

/** A degenerate replace (a lasso too small to close) deselects rather than selects. */
const commitLabel = (commit: SelectionCommit): string =>
  commit.op === 'replace' && isEmpty(commit.bounds) ? 'Deselect' : COMMIT_LABELS[commit.op];

/** Wraps `selection` so its mutations record on `history`; reads and replay pass through untouched. */
export const withSelectionHistory = (
  selection: SelectionState,
  history: Pick<History, 'admit' | 'isReplaying'>
): SelectionState => {
  // Consecutive steps share their boundary capture; charge a plane once.
  let lastAfter: SelectionSnapshot | null = null;
  /**
   * The refusal when the change did not stand, or null when it was recorded or changed nothing. `extent` is the mask
   * extent `mutate` will produce, when known.
   */
  const record = (label: string, mutate: () => void, extent: Rect | null = null): 'busy' | 'over-budget' | null => {
    if (history.isReplaying()) {
      return 'busy';
    }
    const before = selection.snapshot();
    const beforeBytes = before === lastAfter ? 0 : (before.alpha?.byteLength ?? 0);
    // Over an unmoved extent the change may cost nothing (no difference, or all erased) and needs no surface larger than
    // the current mask, so it is admitted afterwards.
    const reserves = extent !== null && !sameRect(extent, before.rect);
    const reserved = reserves ? history.admit(beforeBytes + extent.width * extent.height) : null;
    if (reserves && !reserved) {
      return 'over-budget';
    }
    try {
      mutate();
      const after = selection.snapshot();
      if (sameSnapshot(before, after)) {
        return null;
      }
      const bytes = beforeBytes + (after.alpha?.byteLength ?? 0);
      const admission = reserved ?? history.admit(bytes);
      if (!admission) {
        selection.restore(before);
        return 'over-budget';
      }
      lastAfter = after;
      admission.publish({
        bytes,
        heldAssetRefs: NO_HELD_ASSET_REFS,
        label,
        redo: () => selection.restore(after),
        undo: () => selection.restore(before),
      });
      return null;
    } finally {
      reserved?.release();
    }
  };

  return {
    ...selection,
    applyMask: (mask, op) => {
      let outcome: ApplyMaskOutcome = 'empty';
      const refusal = record(
        COMMIT_LABELS[op],
        () => {
          outcome = selection.applyMask(mask, op);
        },
        selection.applyMaskExtent(mask, op)
      );
      return refusal ?? outcome;
    },
    clear: () => record('Deselect', () => selection.clear()),
    commit: (commit) => record(commitLabel(commit), () => selection.commit(commit)),
    invert: (domain) => {
      const extent = roundOut(domain);
      record('Invert selection', () => selection.invert(extent), extent);
    },
    replaceMask: (mask) => record('Select object', () => selection.replaceMask(mask)),
    selectAll: (domain) => {
      const extent = roundOut(domain);
      record('Select all', () => selection.selectAll(extent), extent);
    },
  };
};
