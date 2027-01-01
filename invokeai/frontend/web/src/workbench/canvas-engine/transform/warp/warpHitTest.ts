/** What the pointer is over in the quad and warp modes, and the layer-local geometry the overlay draws. */

import type { Mat2d, Rect, Vec2 } from '@workbench/canvas-engine/types';

import { applyToPoint } from '@workbench/canvas-engine/math/mat2d';
import { TRANSFORM_HANDLE_HIT_PX } from '@workbench/canvas-engine/transform/transformMath';

import type { LayerWarp, TransformMode, WarpMesh } from './warpContracts';
import type { WarpAxis } from './warpMesh';
import type { WarpCorner, WarpEdge } from './warpQuad';

import { applyHomography } from './homography';
import { warpHomography, warpMeshOrIdentity, warpSurfaceFrameAt } from './warpMap';
import {
  anchorControlIndex,
  anchorHandles,
  controlAnchor,
  controlKind,
  evaluateMesh,
  meshCols,
  meshRows,
} from './warpMesh';
import { quadEdgeMidpoint, WARP_CORNERS, WARP_EDGES } from './warpQuad';

/** Screen px from a split line. */
const LINE_HIT_PX = 4;

/** Above this many anchors only the selected anchors show handles (more than 3 × 3 patches). */
const ALL_HANDLES_MAX_ANCHORS = 16;

const LINE_SAMPLES_PER_PATCH = 12;

export type WarpTarget =
  | { kind: 'corner'; corner: WarpCorner }
  | { kind: 'edge'; edge: WarpEdge }
  | { kind: 'inside' }
  | { kind: 'handle'; controlIndex: number }
  | { kind: 'anchor'; anchorIndex: number }
  | { kind: 'line'; axis: WarpAxis; lineIndex: number; frame: Vec2 }
  | { kind: 'surface'; frame: Vec2 };

/** Handle control indices the overlay shows and hit tests consider, ascending. */
export const visibleHandleIndices = (mesh: WarpMesh, selection: readonly number[]): number[] => {
  const anchorCount = (meshCols(mesh) + 1) * (meshRows(mesh) + 1);
  if (anchorCount <= ALL_HANDLES_MAX_ANCHORS) {
    return mesh.points.flatMap((_, k) => (controlKind(mesh, k) === 'handle' ? [k] : []));
  }
  return [...new Set(selection.flatMap((a) => anchorHandles(mesh, a)))].sort((a, b) => a - b);
};

export interface WarpOverlayAnchor {
  index: number;
  point: Vec2;
  selected: boolean;
  independent: boolean;
}

export interface WarpOverlayHandle {
  controlIndex: number;
  point: Vec2;
  /** The handle's anchor, for the stem line. */
  anchor: Vec2;
}

/** Layer-local. `corners` in quad order, `edgeMidpoints` n, e, s, w; anchors and handles only in warp mode. */
export interface WarpOverlayGeometry {
  corners: Vec2[];
  edgeMidpoints: Vec2[];
  anchors: WarpOverlayAnchor[];
  handles: WarpOverlayHandle[];
}

export const warpOverlayGeometry = (
  warp: LayerWarp,
  mode: TransformMode,
  selection: readonly number[]
): WarpOverlayGeometry => {
  const corners = [...warp.quad];
  const edgeMidpoints = WARP_EDGES.map((edge) => quadEdgeMidpoint(warp.quad, edge));
  if (mode !== 'warp') {
    return { anchors: [], corners, edgeMidpoints, handles: [] };
  }
  const mesh = warpMeshOrIdentity(warp);
  const h = warpHomography(warp);
  const local = (control: number): Vec2 => applyHomography(h, mesh.points[control]!);
  const selected = new Set(selection);
  return {
    anchors: mesh.independent.map((independent, index) => ({
      independent,
      index,
      point: local(anchorControlIndex(mesh, index)),
      selected: selected.has(index),
    })),
    corners,
    edgeMidpoints,
    handles: visibleHandleIndices(mesh, selection).map((controlIndex) => ({
      anchor: local(anchorControlIndex(mesh, controlAnchor(mesh, controlIndex))),
      controlIndex,
      point: local(controlIndex),
    })),
  };
};

export interface WarpHitTestParams {
  warp: LayerWarp;
  mode: Exclude<TransformMode, 'free'>;
  /** Layer-local → CSS px. */
  toScreen: Mat2d;
  /** CSS px. */
  point: Vec2;
  /** Selected anchor indices. */
  selection: readonly number[];
  handleHitPx?: number;
}

const pointInPolygon = (poly: readonly Vec2[], p: Vec2): boolean => {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i]!;
    const b = poly[j]!;
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) {
      inside = !inside;
    }
  }
  return inside;
};

/** Index of the nearest candidate whose hit square contains `point`, or null. */
const nearestInSquare = (candidates: readonly Vec2[], point: Vec2, half: number): number | null => {
  let best: number | null = null;
  let bestDistance = Infinity;
  candidates.forEach((s, k) => {
    const distance = Math.hypot(point.x - s.x, point.y - s.y);
    if (Math.abs(point.x - s.x) <= half && Math.abs(point.y - s.y) <= half && distance < bestDistance) {
      best = k;
      bestDistance = distance;
    }
  });
  return best;
};

const quadTarget = (params: WarpHitTestParams, half: number): WarpTarget | null => {
  const { point, toScreen, warp } = params;
  const corners = warp.quad.map((p) => applyToPoint(toScreen, p));
  const corner = nearestInSquare(corners, point, half);
  if (corner !== null) {
    return { corner: WARP_CORNERS[corner]!, kind: 'corner' };
  }
  const midpoints = WARP_EDGES.map((edge) => applyToPoint(toScreen, quadEdgeMidpoint(warp.quad, edge)));
  const edge = nearestInSquare(midpoints, point, half);
  if (edge !== null) {
    return { edge: WARP_EDGES[edge]!, kind: 'edge' };
  }
  return pointInPolygon(corners, point) || warpSurfaceFrameAt(warp, toScreen, point) ? { kind: 'inside' } : null;
};

const lineTarget = (params: WarpHitTestParams, mesh: WarpMesh, screenOf: (frame: Vec2) => Vec2): WarpTarget | null => {
  const { point } = params;
  let best: WarpTarget | null = null;
  let bestDistance = LINE_HIT_PX;
  const scan = (axis: WarpAxis, lines: readonly number[], across: readonly number[]): void => {
    const params1D: number[] = [];
    for (let k = 0; k < across.length - 1; k++) {
      for (let s = 0; s < LINE_SAMPLES_PER_PATCH; s++) {
        params1D.push(across[k]! + ((across[k + 1]! - across[k]!) * s) / LINE_SAMPLES_PER_PATCH);
      }
    }
    params1D.push(1);
    for (let line = 1; line < lines.length - 1; line++) {
      const at = (t: number): Vec2 => (axis === 'u' ? { x: lines[line]!, y: t } : { x: t, y: lines[line]! });
      const screen = params1D.map((t) => screenOf(at(t)));
      for (let k = 0; k < screen.length - 1; k++) {
        const a = screen[k]!;
        const b = screen[k + 1]!;
        const abx = b.x - a.x;
        const aby = b.y - a.y;
        const len2 = abx * abx + aby * aby;
        const f = len2 > 0 ? Math.max(0, Math.min(1, ((point.x - a.x) * abx + (point.y - a.y) * aby) / len2)) : 0;
        const distance = Math.hypot(point.x - (a.x + f * abx), point.y - (a.y + f * aby));
        if (distance <= bestDistance) {
          bestDistance = distance;
          best = {
            axis,
            frame: at(params1D[k]! + (params1D[k + 1]! - params1D[k]!) * f),
            kind: 'line',
            lineIndex: line,
          };
        }
      }
    }
  };
  scan('u', mesh.us, mesh.vs);
  scan('v', mesh.vs, mesh.us);
  return best;
};

/** Warp priority: handles of selected anchors, anchors, other visible handles, split lines, then the surface. */
export const warpTargetAt = (params: WarpHitTestParams): WarpTarget | null => {
  const { mode, point, selection, toScreen, warp } = params;
  const half = (params.handleHitPx ?? TRANSFORM_HANDLE_HIT_PX) / 2;
  if (mode !== 'warp') {
    return quadTarget(params, half);
  }
  const mesh = warpMeshOrIdentity(warp);
  const h = warpHomography(warp);
  const screenOf = (frame: Vec2): Vec2 => applyToPoint(toScreen, applyHomography(h, frame));
  const controlAt = (controls: readonly number[]): number | null => {
    const hit = nearestInSquare(
      controls.map((k) => screenOf(mesh.points[k]!)),
      point,
      half
    );
    return hit === null ? null : controls[hit]!;
  };

  const selectedHandles = [...new Set(selection.flatMap((a) => anchorHandles(mesh, a)))];
  const selectedHandle = controlAt(selectedHandles);
  if (selectedHandle !== null) {
    return { controlIndex: selectedHandle, kind: 'handle' };
  }
  const anchors = mesh.independent.map((_, a) => anchorControlIndex(mesh, a));
  const anchor = controlAt(anchors);
  if (anchor !== null) {
    return { anchorIndex: anchors.indexOf(anchor), kind: 'anchor' };
  }
  const handle = controlAt(visibleHandleIndices(mesh, selection));
  if (handle !== null) {
    return { controlIndex: handle, kind: 'handle' };
  }
  const line = lineTarget(params, mesh, (frame) => screenOf(evaluateMesh(mesh, frame.x, frame.y)));
  if (line) {
    return line;
  }
  const frame = warpSurfaceFrameAt(warp, toScreen, point);
  return frame ? { frame, kind: 'surface' } : null;
};

/** Marquee selection: anchors whose screen position lies in `screenRect` (any sign of width/height). */
export const anchorsInRect = (warp: LayerWarp, toScreen: Mat2d, screenRect: Rect): number[] => {
  const mesh = warpMeshOrIdentity(warp);
  const h = warpHomography(warp);
  const x0 = Math.min(screenRect.x, screenRect.x + screenRect.width);
  const x1 = Math.max(screenRect.x, screenRect.x + screenRect.width);
  const y0 = Math.min(screenRect.y, screenRect.y + screenRect.height);
  const y1 = Math.max(screenRect.y, screenRect.y + screenRect.height);
  return mesh.independent.flatMap((_, a) => {
    const s = applyToPoint(toScreen, applyHomography(h, mesh.points[anchorControlIndex(mesh, a)]!));
    return s.x >= x0 && s.x <= x1 && s.y >= y0 && s.y <= y1 ? [a] : [];
  });
};
