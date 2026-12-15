/** Warp-level commands. Every mesh change clears `preset`, so a manually edited style becomes Custom. */

import type { Vec2 } from '@workbench/canvas-engine/types';

import type { LayerWarp, WarpMesh, WarpPreset } from './warpContracts';

import { createWarp, warpMeshOrIdentity } from './warpMap';
import {
  anchorCell,
  dragMeshSurface,
  identityMesh,
  isCornerAnchor,
  meshCols,
  meshRows,
  moveMeshAnchors,
  moveMeshHandle,
  removeMeshSplit,
  setAnchorsIndependent,
  splitMesh,
  toggleAnchorIndependent,
} from './warpMesh';
import { presetMesh } from './warpPresets';

export type WarpSplitKind = 'crosswise' | 'vertical' | 'horizontal';

export interface WarpSelectionFacts {
  /** Some selected anchor lies on an interior split line. */
  readonly canRemoveSplit: boolean;
  /** Some selected anchor is not a corner (corners are always independent). */
  readonly canLink: boolean;
  /** Whether the selected non-corner anchors move their handles in unison. */
  readonly linked: boolean | 'mixed';
}

/** Anchors are row-major over `(cols + 1) × (rows + 1)`. */
export const warpSelectionFacts = (warp: LayerWarp, selection: readonly number[]): WarpSelectionFacts => {
  const mesh = warpMeshOrIdentity(warp);
  const cols = meshCols(mesh);
  const rows = meshRows(mesh);
  let canRemoveSplit = false;
  let unison = 0;
  let independent = 0;
  for (const anchor of selection) {
    const { col, row } = anchorCell(mesh, anchor);
    canRemoveSplit ||= (col > 0 && col < cols) || (row > 0 && row < rows);
    if (!isCornerAnchor(mesh, anchor)) {
      if (mesh.independent[anchor]) {
        independent += 1;
      } else {
        unison += 1;
      }
    }
  }
  return {
    canLink: unison + independent > 0,
    canRemoveSplit,
    linked: unison > 0 && independent > 0 ? 'mixed' : unison > 0,
  };
};

const UNIFORM_TOLERANCE = 1e-9;

const isUniform = (splits: readonly number[]): boolean =>
  splits.every((split, index) => Math.abs(split - index / (splits.length - 1)) < UNIFORM_TOLERANCE);

/** Patch counts, and whether both axes' split lines are evenly spaced. */
export const warpGridOf = (warp: LayerWarp): { cols: number; rows: number; uniform: boolean } => {
  const mesh = warpMeshOrIdentity(warp);
  return { cols: meshCols(mesh), rows: meshRows(mesh), uniform: isUniform(mesh.us) && isUniform(mesh.vs) };
};

const withMesh = (warp: LayerWarp, mesh: WarpMesh): LayerWarp => ({ ...warp, mesh, preset: null });

/** Deltas are frame-space. */
export const moveWarpAnchors = (warp: LayerWarp, anchors: readonly number[], delta: Vec2): LayerWarp =>
  withMesh(warp, moveMeshAnchors(warpMeshOrIdentity(warp), anchors, delta));

export const moveWarpHandle = (warp: LayerWarp, control: number, delta: Vec2): LayerWarp =>
  withMesh(warp, moveMeshHandle(warpMeshOrIdentity(warp), control, delta));

/** `frame` is a mesh parameter (as `warpTargetAt` reports a surface hit); pass the gesture-start warp. */
export const dragWarpSurface = (startWarp: LayerWarp, frame: Vec2, delta: Vec2): LayerWarp =>
  withMesh(startWarp, dragMeshSurface(warpMeshOrIdentity(startWarp), frame, delta));

export const toggleWarpAnchorsIndependent = (warp: LayerWarp, anchors: readonly number[]): LayerWarp => {
  const mesh = warpMeshOrIdentity(warp);
  const next = toggleAnchorIndependent(mesh, anchors);
  return next === mesh ? warp : withMesh(warp, next);
};

/** Unlinks the selection's handles when all are linked; otherwise (none or some linked) links them all. */
export const toggleWarpSelectionLink = (warp: LayerWarp, selection: readonly number[]): LayerWarp => {
  const mesh = warpMeshOrIdentity(warp);
  const next = setAnchorsIndependent(mesh, selection, warpSelectionFacts(warp, selection).linked === true);
  return next === mesh ? warp : withMesh(warp, next);
};

/** Resets the mesh to an identity grid (null for 1 × 1); the quad stays. */
export const setWarpGrid = (warp: LayerWarp, cols: number, rows: number): LayerWarp => {
  const mesh = identityMesh(cols, rows);
  return { ...warp, mesh: meshCols(mesh) === 1 && meshRows(mesh) === 1 ? null : mesh, preset: null };
};

/** `frame` is a mesh parameter. Vertical lines sit at `frame.x`, horizontal at `frame.y`; the surface is unchanged. */
export const splitWarp = (warp: LayerWarp, frame: Vec2, kind: WarpSplitKind): LayerWarp => {
  const start = warpMeshOrIdentity(warp);
  let mesh = start;
  if (kind !== 'horizontal') {
    mesh = splitMesh(mesh, 'u', frame.x);
  }
  if (kind !== 'vertical') {
    mesh = splitMesh(mesh, 'v', frame.y);
  }
  return mesh === start ? warp : withMesh(warp, mesh);
};

/** Removes every interior line through the given anchors; the same warp when none is removable. */
export const removeWarpSplits = (warp: LayerWarp, anchors: readonly number[]): LayerWarp => {
  if (!warp.mesh) {
    return warp;
  }
  const start = warp.mesh;
  const columns = new Set<number>();
  const rows = new Set<number>();
  for (const anchor of anchors) {
    const { col, row } = anchorCell(start, anchor);
    if (col > 0 && col < meshCols(start)) {
      columns.add(col);
    }
    if (row > 0 && row < meshRows(start)) {
      rows.add(row);
    }
  }
  let mesh = start;
  for (const col of [...columns].sort((a, b) => b - a)) {
    mesh = removeMeshSplit(mesh, 'u', col);
  }
  for (const row of [...rows].sort((a, b) => b - a)) {
    mesh = removeMeshSplit(mesh, 'v', row);
  }
  return mesh === start ? warp : withMesh(warp, mesh);
};

/** A style replaces the mesh with its single patch; null keeps the mesh and makes it Custom. */
export const applyWarpPreset = (warp: LayerWarp, preset: WarpPreset | null): LayerWarp =>
  preset ? { ...warp, mesh: presetMesh(preset, warp.domain), preset } : { ...warp, preset: null };

export const resetWarp = (warp: LayerWarp): LayerWarp => createWarp(warp.domain);
