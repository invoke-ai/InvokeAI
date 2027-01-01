import type { XYPosition } from '@features/workflow/contracts';

import { useMountEffect } from '@platform/react/useMountEffect';
import {
  useRef,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react';

import type { WorkflowFlowInstance } from './flowInstanceStore';

/**
 * Capture pointer events before pane dragging; hit-test flow-coordinate node corners/centers against the lasso and draw
 * a pointer-transparent overlay.
 */

const MIN_POLYGON_POINTS = 3;

/** Shown and drawn through refs, so pointer moves never render the editor. */
export const POINTER_TOOL_OVERLAY_STYLE: CSSProperties = {
  display: 'none',
  height: '100%',
  inset: 0,
  overflow: 'visible',
  pointerEvents: 'none',
  position: 'absolute',
  width: '100%',
  zIndex: 4,
};

/** Ray-casting point-in-polygon. */
const isInsidePolygon = (point: XYPosition, polygon: XYPosition[]): boolean => {
  let isInside = false;

  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
    const a = polygon[i] as XYPosition;
    const b = polygon[j] as XYPosition;

    if (a.y > point.y !== b.y > point.y && point.x < ((b.x - a.x) * (point.y - a.y)) / (b.y - a.y) + a.x) {
      isInside = !isInside;
    }
  }

  return isInside;
};

export const useLasso = ({
  enabled,
  flowInstance,
  onSelect,
}: {
  enabled: boolean;
  flowInstance: WorkflowFlowInstance | null;
  onSelect: (nodeIds: string[]) => void;
}): {
  /** Spread onto the flow wrapper (capture phase, so the pane never sees the drag). */
  lassoHandlers: {
    onClickCapture: (event: ReactMouseEvent<HTMLDivElement>) => void;
    onPointerDownCapture: (event: ReactPointerEvent<HTMLDivElement>) => void;
  };
  /** Render inside the (position: relative) flow wrapper. */
  lassoOverlay: ReactNode;
} => {
  const overlayRef = useRef<SVGSVGElement>(null);
  const polygonRef = useRef<SVGPolygonElement>(null);
  const screenPointsRef = useRef({ count: 0, points: '' });
  const selectedKeyRef = useRef<string | null>(null);
  const flowPointsRef = useRef<XYPosition[]>([]);
  const frameRef = useRef<number | null>(null);
  const cleanupRef = useRef<(() => void) | null>(null);
  const suppressClickRef = useRef(false);

  const drawOverlay = () => {
    const { count, points } = screenPointsRef.current;

    polygonRef.current?.setAttribute('points', points);

    if (overlayRef.current) {
      overlayRef.current.style.display = count >= 2 ? 'block' : 'none';
    }
  };

  const addScreenPoint = (point: XYPosition) => {
    const current = screenPointsRef.current;

    screenPointsRef.current = { count: current.count + 1, points: `${current.points}${point.x},${point.y} ` };
    drawOverlay();
  };

  const clearScreenPoints = () => {
    screenPointsRef.current = { count: 0, points: '' };
    drawOverlay();
  };

  useMountEffect(() => {
    // A kept editor can be hidden in the middle of a drag; the overlay is attached again only when it returns.
    clearScreenPoints();

    return () => {
      cleanupRef.current?.();

      if (frameRef.current !== null) {
        cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    };
  });

  const applySelection = () => {
    const polygon = flowPointsRef.current;

    if (!flowInstance || polygon.length < MIN_POLYGON_POINTS) {
      return;
    }

    const selectedIds: string[] = [];

    for (const node of flowInstance.getNodes()) {
      const width = node.measured?.width ?? 0;
      const height = node.measured?.height ?? 0;
      const { x, y } = node.position;
      const probes: XYPosition[] = [
        { x, y },
        { x: x + width, y },
        { x, y: y + height },
        { x: x + width, y: y + height },
        { x: x + width / 2, y: y + height / 2 },
      ];

      if (probes.some((probe) => isInsidePolygon(probe, polygon))) {
        selectedIds.push(node.id);
      }
    }

    // Each frame re-tests the whole polygon; only a changed result selects again.
    const selectedKey = selectedIds.join('\n');

    if (selectedKey !== selectedKeyRef.current) {
      selectedKeyRef.current = selectedKey;
      onSelect(selectedIds);
    }
  };

  const onPointerDownCapture = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!enabled || !flowInstance || event.button !== 0) {
      return;
    }

    // Let clicks inside nodes/controls behave normally; the lasso only owns drags that start on the pane itself.
    if (!(event.target instanceof Element) || !event.target.classList.contains('react-flow__pane')) {
      return;
    }

    event.preventDefault();
    event.stopPropagation();

    const container = event.currentTarget;
    const bounds = container.getBoundingClientRect();
    const toLocal = (clientX: number, clientY: number): XYPosition => ({
      x: clientX - bounds.left,
      y: clientY - bounds.top,
    });

    flowPointsRef.current = [flowInstance.screenToFlowPosition({ x: event.clientX, y: event.clientY })];
    selectedKeyRef.current = null;
    clearScreenPoints();
    addScreenPoint(toLocal(event.clientX, event.clientY));

    const onPointerMove = (moveEvent: globalThis.PointerEvent) => {
      flowPointsRef.current.push(flowInstance.screenToFlowPosition({ x: moveEvent.clientX, y: moveEvent.clientY }));
      addScreenPoint(toLocal(moveEvent.clientX, moveEvent.clientY));

      if (frameRef.current === null) {
        frameRef.current = requestAnimationFrame(() => {
          frameRef.current = null;
          applySelection();
        });
      }
    };

    const onPointerUp = () => {
      suppressClickRef.current = flowPointsRef.current.length >= MIN_POLYGON_POINTS;
      cleanupRef.current?.();
      applySelection();
      flowPointsRef.current = [];
      clearScreenPoints();
    };

    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    cleanupRef.current = () => {
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      cleanupRef.current = null;
    };
  };

  const onClickCapture = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (!suppressClickRef.current) {
      return;
    }

    suppressClickRef.current = false;
    event.preventDefault();
    event.stopPropagation();
  };

  const lassoOverlay = (
    <svg ref={overlayRef} aria-hidden style={POINTER_TOOL_OVERLAY_STYLE}>
      <polygon
        ref={polygonRef}
        fill="var(--xy-selection-background-color)"
        stroke="var(--xy-edge-stroke-selected)"
        strokeDasharray="4 2"
        strokeWidth="1"
      />
    </svg>
  );

  return { lassoHandlers: { onClickCapture, onPointerDownCapture }, lassoOverlay };
};
