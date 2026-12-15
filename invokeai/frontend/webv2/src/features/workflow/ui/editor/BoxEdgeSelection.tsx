import type { XYPosition } from '@features/workflow/contracts';

import { useMountEffect } from '@platform/react/useMountEffect';
import { useReactFlow, useStoreApi, type EdgeSelectionChange, type Rect, type SelectionRect } from '@xyflow/react';

import { getDrawnEdgeHits } from './drawnEdgeHits';

/** Liang–Barsky: whether segment ab has a point inside `rect`. */
const segmentCrossesRect = (a: XYPosition, b: XYPosition, rect: Rect): boolean => {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  let enter = 0;
  let exit = 1;

  for (let side = 0; side < 4; side += 1) {
    const p = side === 0 ? -dx : side === 1 ? dx : side === 2 ? -dy : dy;
    const q =
      side === 0
        ? a.x - rect.x
        : side === 1
          ? rect.x + rect.width - a.x
          : side === 2
            ? a.y - rect.y
            : rect.y + rect.height - a.y;

    if (p === 0) {
      if (q < 0) {
        return false;
      }
    } else if (p < 0) {
      enter = Math.max(enter, q / p);
    } else {
      exit = Math.min(exit, q / p);
    }

    if (enter > exit) {
      return false;
    }
  }

  return true;
};

/**
 * Owns the edge selection of XYFlow's box: the caught nodes' edges, or, when the box catches no node, the drawn edges it
 * crosses. So Delete after a node selection never cuts a wire that only passes through the box.
 */
export const BoxEdgeSelection = () => {
  const store = useStoreApi();
  const { getIntersectingNodes } = useReactFlow();

  useMountEffect(() => {
    let lastRect: SelectionRect | null = null;
    let caughtKey: string | null = null;
    let selectedEdgeIds = new Set<string>();

    // XYFlow commits a move's node and edge changes before it stores the rect, so changes made here land after its own.
    return store.subscribe(
      ({ connectionLookup, domNode, transform, triggerEdgeChanges, userSelectionActive, userSelectionRect }) => {
        if (!userSelectionActive || !userSelectionRect) {
          lastRect = null;
          caughtKey = null;
          selectedEdgeIds.clear();
          return;
        }

        if (userSelectionRect === lastRect || !domNode) {
          return;
        }

        lastRect = userSelectionRect;
        const [tx, ty, zoom] = transform;
        const bounds = {
          height: userSelectionRect.height / zoom,
          width: userSelectionRect.width / zoom,
          x: (userSelectionRect.x - tx) / zoom,
          y: (userSelectionRect.y - ty) / zoom,
        };
        // A zero-area rect reads as intersecting every node; XYFlow's own partial test catches none.
        const caughtNodeIds =
          bounds.width > 0 && bounds.height > 0
            ? getIntersectingNodes(bounds, true)
                .filter((node) => !node.hidden && node.selectable !== false)
                .map((node) => node.id)
            : [];
        const nextCaughtKey = caughtNodeIds.join('\u0000');
        const nextEdgeIds = new Set<string>();

        if (caughtNodeIds.length > 0) {
          for (const nodeId of caughtNodeIds) {
            for (const { edgeId } of connectionLookup.get(nodeId)?.values() ?? []) {
              nextEdgeIds.add(edgeId);
            }
          }
        } else {
          for (const edgeId of getDrawnEdgeHits({
            bounds,
            container: domNode,
            crosses: (a, b) => segmentCrossesRect(a, b, bounds),
            zoom,
          })) {
            nextEdgeIds.add(edgeId);
          }
        }

        // XYFlow emits edge changes only when its caught nodes change, diffed against a render that may be stale, so
        // those moves restate the whole edge selection.
        let isUnchanged = nextCaughtKey === caughtKey && nextEdgeIds.size === selectedEdgeIds.size;

        for (const id of nextEdgeIds) {
          if (!isUnchanged) {
            break;
          }
          isUnchanged = selectedEdgeIds.has(id);
        }

        if (isUnchanged) {
          return;
        }

        const changes: EdgeSelectionChange[] = [];

        for (const id of nextEdgeIds) {
          changes.push({ id, selected: true, type: 'select' });
        }

        for (const id of selectedEdgeIds) {
          if (!nextEdgeIds.has(id)) {
            changes.push({ id, selected: false, type: 'select' });
          }
        }

        caughtKey = nextCaughtKey;
        selectedEdgeIds = nextEdgeIds;
        if (changes.length > 0) {
          triggerEdgeChanges(changes);
        }
      }
    );
  });

  return null;
};
