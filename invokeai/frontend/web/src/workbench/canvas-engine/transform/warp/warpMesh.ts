/**
 * Bicubic Bezier mesh over the unit frame. Net point `(i, j)` (column, row) is `points[j · (3 · cols + 1) + i]`; anchors
 * sit where both are multiples of 3. Every other point belongs to the anchor nearest along each axis: a handle when it
 * shares a grid line with that anchor, a twist point when it is diagonal to it.
 */

import type { Vec2 } from '@workbench/canvas-engine/types';

import type { WarpMesh } from './warpContracts';

export const MAX_WARP_GRID = 16;

const MIN_SPLIT_GAP = 0.02;

/** `u`: a line of constant u (vertical in the frame); `v`: constant v (horizontal). */
export type WarpAxis = 'u' | 'v';

export type MeshControlKind = 'anchor' | 'handle' | 'twist';

export const meshCols = (mesh: WarpMesh): number => mesh.us.length - 1;

export const meshRows = (mesh: WarpMesh): number => mesh.vs.length - 1;

const netWidth = (mesh: WarpMesh): number => 3 * meshCols(mesh) + 1;

const netHeight = (mesh: WarpMesh): number => 3 * meshRows(mesh) + 1;

export const anchorIndex = (mesh: WarpMesh, col: number, row: number): number => row * (meshCols(mesh) + 1) + col;

export const anchorCell = (mesh: WarpMesh, anchor: number): { col: number; row: number } => {
  const across = meshCols(mesh) + 1;
  return { col: anchor % across, row: Math.floor(anchor / across) };
};

export const anchorControlIndex = (mesh: WarpMesh, anchor: number): number => {
  const { col, row } = anchorCell(mesh, anchor);
  return 3 * row * netWidth(mesh) + 3 * col;
};

export const isCornerAnchor = (mesh: WarpMesh, anchor: number): boolean => {
  const { col, row } = anchorCell(mesh, anchor);
  return (col === 0 || col === meshCols(mesh)) && (row === 0 || row === meshRows(mesh));
};

export const controlKind = (mesh: WarpMesh, control: number): MeshControlKind => {
  const width = netWidth(mesh);
  const onColumn = (control % width) % 3 === 0;
  const onRow = Math.floor(control / width) % 3 === 0;
  return onColumn && onRow ? 'anchor' : onColumn || onRow ? 'handle' : 'twist';
};

const nearestMultipleOf3 = (k: number): number => 3 * Math.round(k / 3);

/** The anchor a control point belongs to (itself for an anchor). */
export const controlAnchor = (mesh: WarpMesh, control: number): number => {
  const width = netWidth(mesh);
  const i = nearestMultipleOf3(control % width);
  const j = nearestMultipleOf3(Math.floor(control / width));
  return anchorIndex(mesh, i / 3, j / 3);
};

const anchorNeighbourhood = (mesh: WarpMesh, anchor: number, kind: 'handles' | 'all'): number[] => {
  const width = netWidth(mesh);
  const height = netHeight(mesh);
  const { col, row } = anchorCell(mesh, anchor);
  const out: number[] = [];
  for (let dj = -1; dj <= 1; dj++) {
    for (let di = -1; di <= 1; di++) {
      const i = 3 * col + di;
      const j = 3 * row + dj;
      const isHandle = (di === 0) !== (dj === 0);
      if (i >= 0 && i < width && j >= 0 && j < height && (kind === 'all' || isHandle)) {
        out.push(j * width + i);
      }
    }
  }
  return out;
};

/** Control indices of the anchor's handles (two to four). */
export const anchorHandles = (mesh: WarpMesh, anchor: number): number[] => anchorNeighbourhood(mesh, anchor, 'handles');

const lerp = (a: Vec2, b: Vec2, t: number): Vec2 => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

const latticeCoord = (splits: readonly number[], k: number): number => {
  const patch = Math.min(Math.floor(k / 3), splits.length - 2);
  const r = k - 3 * patch;
  const a = splits[patch]!;
  const b = splits[patch + 1]!;
  return r === 0 ? a : r === 3 ? b : a + ((b - a) * r) / 3;
};

/** The identity mesh on the given split positions; only the corner anchors are independent. */
export const identityMeshWithSplits = (us: readonly number[], vs: readonly number[]): WarpMesh => {
  const cols = us.length - 1;
  const rows = vs.length - 1;
  const points: Vec2[] = [];
  for (let j = 0; j <= 3 * rows; j++) {
    for (let i = 0; i <= 3 * cols; i++) {
      points.push({ x: latticeCoord(us, i), y: latticeCoord(vs, j) });
    }
  }
  const independent: boolean[] = [];
  for (let row = 0; row <= rows; row++) {
    for (let col = 0; col <= cols; col++) {
      independent.push((col === 0 || col === cols) && (row === 0 || row === rows));
    }
  }
  return { independent, points, us: [...us], vs: [...vs] };
};

const gridSize = (n: number): number => Math.min(MAX_WARP_GRID, Math.max(1, Math.round(n)));

const uniformSplits = (n: number): number[] => Array.from({ length: n + 1 }, (_, k) => (k === n ? 1 : k / n));

export const identityMesh = (cols: number, rows: number): WarpMesh =>
  identityMeshWithSplits(uniformSplits(gridSize(cols)), uniformSplits(gridSize(rows)));

export const isMeshIdentity = (mesh: WarpMesh): boolean => {
  const width = netWidth(mesh);
  return mesh.points.every((p, k) => {
    const i = k % width;
    const j = Math.floor(k / width);
    return Math.abs(p.x - latticeCoord(mesh.us, i)) <= 1e-9 && Math.abs(p.y - latticeCoord(mesh.vs, j)) <= 1e-9;
  });
};

/** The patch containing `t` (edge patches extend past [0, 1]) and the local parameter in it. */
const locate = (splits: readonly number[], t: number): { patch: number; s: number } => {
  let patch = 0;
  while (patch < splits.length - 2 && t > splits[patch + 1]!) {
    patch++;
  }
  return { patch, s: (t - splits[patch]!) / (splits[patch + 1]! - splits[patch]!) };
};

const bernstein = (s: number): [number, number, number, number] => {
  const r = 1 - s;
  return [r * r * r, 3 * s * r * r, 3 * s * s * r, s * s * s];
};

/** Outside [0, 1] the edge patches' polynomials extrapolate. */
export const evaluateMesh = (mesh: WarpMesh, u: number, v: number): Vec2 => {
  const width = netWidth(mesh);
  const cu = locate(mesh.us, u);
  const cv = locate(mesh.vs, v);
  const bu = bernstein(cu.s);
  const bv = bernstein(cv.s);
  let x = 0;
  let y = 0;
  for (let j = 0; j < 4; j++) {
    const base = (3 * cv.patch + j) * width + 3 * cu.patch;
    for (let i = 0; i < 4; i++) {
      const p = mesh.points[base + i]!;
      const w = bv[j]! * bu[i]!;
      x += w * p.x;
      y += w * p.y;
    }
  }
  return { x, y };
};

const transpose = (mesh: WarpMesh): WarpMesh => {
  const width = netWidth(mesh);
  const height = netHeight(mesh);
  const points: Vec2[] = [];
  for (let i = 0; i < width; i++) {
    for (let j = 0; j < height; j++) {
      const p = mesh.points[j * width + i]!;
      points.push({ x: p.y, y: p.x });
    }
  }
  const across = meshCols(mesh) + 1;
  const down = meshRows(mesh) + 1;
  const independent: boolean[] = [];
  for (let col = 0; col < across; col++) {
    for (let row = 0; row < down; row++) {
      independent.push(mesh.independent[row * across + col]!);
    }
  }
  return { independent, points, us: mesh.vs, vs: mesh.us };
};

const onAxis = (mesh: WarpMesh, axis: WarpAxis, edit: (m: WarpMesh) => WarpMesh): WarpMesh => {
  if (axis === 'u') {
    return edit(mesh);
  }
  const t = transpose(mesh);
  const edited = edit(t);
  return edited === t ? mesh : transpose(edited);
};

const rowsOf = (mesh: WarpMesh): Vec2[][] => {
  const width = netWidth(mesh);
  return Array.from({ length: netHeight(mesh) }, (_, j) => mesh.points.slice(j * width, (j + 1) * width));
};

const anchorRowsOf = (mesh: WarpMesh): boolean[][] => {
  const across = meshCols(mesh) + 1;
  return Array.from({ length: meshRows(mesh) + 1 }, (_, r) => mesh.independent.slice(r * across, (r + 1) * across));
};

const splitColumns = (mesh: WarpMesh, t: number): WarpMesh => {
  if (meshCols(mesh) >= MAX_WARP_GRID || !(t > 0 && t < 1) || mesh.us.some((x) => Math.abs(x - t) < MIN_SPLIT_GAP)) {
    return mesh;
  }
  const { patch, s } = locate(mesh.us, t);
  const at = 3 * patch;
  const points = rowsOf(mesh).flatMap((row) => {
    const [p0, p1, p2, p3] = [row[at]!, row[at + 1]!, row[at + 2]!, row[at + 3]!];
    const a = lerp(p0, p1, s);
    const b = lerp(p1, p2, s);
    const c = lerp(p2, p3, s);
    const d = lerp(a, b, s);
    const e = lerp(b, c, s);
    return [...row.slice(0, at + 1), a, d, lerp(d, e, s), e, c, ...row.slice(at + 3)];
  });
  const independent = anchorRowsOf(mesh).flatMap((row) => [...row.slice(0, patch + 1), false, ...row.slice(patch + 1)]);
  const us = [...mesh.us.slice(0, patch + 1), t, ...mesh.us.slice(patch + 1)];
  return { independent, points, us, vs: mesh.vs };
};

/**
 * Inserts a line at frame position `t` by de Casteljau subdivision, so the surface is unchanged. Returns the same mesh
 * when `t` is within 0.02 of an existing line or the axis is full.
 */
export const splitMesh = (mesh: WarpMesh, axis: WarpAxis, t: number): WarpMesh =>
  onAxis(mesh, axis, (m) => splitColumns(m, t));

const removeColumnLine = (mesh: WarpMesh, line: number): WarpMesh => {
  if (!(line > 0 && line < meshCols(mesh))) {
    return mesh;
  }
  const s = (mesh.us[line]! - mesh.us[line - 1]!) / (mesh.us[line + 1]! - mesh.us[line - 1]!);
  const left = 3 * (line - 1);
  // Inverse de Casteljau: exact for a split of an unedited mesh; otherwise keeps the outer handles' directions.
  const points = rowsOf(mesh).flatMap((row) => {
    const a0 = row[left]!;
    const b3 = row[left + 6]!;
    return [
      ...row.slice(0, left + 1),
      lerp(a0, row[left + 1]!, 1 / s),
      lerp(b3, row[left + 5]!, 1 / (1 - s)),
      ...row.slice(left + 6),
    ];
  });
  const independent = anchorRowsOf(mesh).flatMap((row) => [...row.slice(0, line), ...row.slice(line + 1)]);
  const us = [...mesh.us.slice(0, line), ...mesh.us.slice(line + 1)];
  return { independent, points, us, vs: mesh.vs };
};

/** Removes interior line `line` (an index into `us` or `vs`); boundary lines stay. */
export const removeMeshSplit = (mesh: WarpMesh, axis: WarpAxis, line: number): WarpMesh =>
  onAxis(mesh, axis, (m) => removeColumnLine(m, line));

const withPoints = (mesh: WarpMesh, moves: ReadonlyMap<number, Vec2>): WarpMesh => ({
  ...mesh,
  points: mesh.points.map((p, k) => moves.get(k) ?? p),
});

/** Each anchor moves with its handles and twist points; a point shared by two moved anchors moves once. */
export const moveMeshAnchors = (mesh: WarpMesh, anchors: readonly number[], delta: Vec2): WarpMesh => {
  const moves = new Map<number, Vec2>();
  for (const anchor of anchors) {
    for (const k of anchorNeighbourhood(mesh, anchor, 'all')) {
      const p = mesh.points[k]!;
      moves.set(k, { x: p.x + delta.x, y: p.y + delta.y });
    }
  }
  return withPoints(mesh, moves);
};

/** A unison anchor's opposite handle on the same grid line turns to stay collinear, keeping its own length. */
export const moveMeshHandle = (mesh: WarpMesh, control: number, delta: Vec2): WarpMesh => {
  const start = mesh.points[control]!;
  const next = { x: start.x + delta.x, y: start.y + delta.y };
  const moves = new Map<number, Vec2>([[control, next]]);
  const anchor = controlAnchor(mesh, control);
  if (controlKind(mesh, control) === 'handle' && !mesh.independent[anchor]) {
    const width = netWidth(mesh);
    const pivotIndex = anchorControlIndex(mesh, anchor);
    const oi = 2 * (pivotIndex % width) - (control % width);
    const oj = 2 * Math.floor(pivotIndex / width) - Math.floor(control / width);
    const pivot = mesh.points[pivotIndex]!;
    const dx = pivot.x - next.x;
    const dy = pivot.y - next.y;
    const len = Math.hypot(dx, dy);
    if (oi >= 0 && oi < width && oj >= 0 && oj < netHeight(mesh) && len > 0) {
      const opposite = mesh.points[oj * width + oi]!;
      const keep = Math.hypot(opposite.x - pivot.x, opposite.y - pivot.y) / len;
      moves.set(oj * width + oi, { x: pivot.x + dx * keep, y: pivot.y + dy * keep });
    }
  }
  return withPoints(mesh, moves);
};

/** Corner anchors stay independent. */
export const toggleAnchorIndependent = (mesh: WarpMesh, anchors: readonly number[]): WarpMesh => {
  const toggled = new Set(anchors.filter((a) => !isCornerAnchor(mesh, a)));
  return toggled.size === 0 ? mesh : { ...mesh, independent: mesh.independent.map((v, a) => v !== toggled.has(a)) };
};

/** Corner anchors stay independent. */
export const setAnchorsIndependent = (mesh: WarpMesh, anchors: readonly number[], independent: boolean): WarpMesh => {
  const targets = new Set(anchors.filter((a) => !isCornerAnchor(mesh, a) && mesh.independent[a] !== independent));
  return targets.size === 0
    ? mesh
    : { ...mesh, independent: mesh.independent.map((v, a) => (targets.has(a) ? independent : v)) };
};

// Caps any control point's move at 1/(2·sqrt(λ)) ≈ 3.5 × delta near an anchor; the patch centre follows by ~0.83.
const SURFACE_DRAG_DAMPING = 0.02;

const isPatchCorner = (i: number, j: number): boolean => i % 3 === 0 && j % 3 === 0;

/**
 * Direct manipulation of the patch under `uv`: its anchors stay pinned and the handles and twist points move by damped
 * least squares, so the surface point follows `delta` closely except near an anchor. Pass the gesture-start mesh and
 * the total delta.
 */
export const dragMeshSurface = (startMesh: WarpMesh, uv: Vec2, delta: Vec2): WarpMesh => {
  const width = netWidth(startMesh);
  const cu = locate(startMesh.us, uv.x);
  const cv = locate(startMesh.vs, uv.y);
  const bu = bernstein(Math.min(1, Math.max(0, cu.s)));
  const bv = bernstein(Math.min(1, Math.max(0, cv.s)));
  let norm = SURFACE_DRAG_DAMPING;
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) {
      if (!isPatchCorner(i, j)) {
        norm += (bu[i]! * bv[j]!) ** 2;
      }
    }
  }
  const moves = new Map<number, Vec2>();
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) {
      if (isPatchCorner(i, j)) {
        continue;
      }
      const k = (3 * cv.patch + j) * width + 3 * cu.patch + i;
      const f = (bu[i]! * bv[j]!) / norm;
      const p = startMesh.points[k]!;
      moves.set(k, { x: p.x + delta.x * f, y: p.y + delta.y * f });
    }
  }
  return withPoints(startMesh, moves);
};
