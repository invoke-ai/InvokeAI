/**
 * Warp styles as single bicubic patches, modelled on Photoshop's menu (shapes are our own; parity is not a goal). Built
 * in a `w × h` pixel box, y down, then normalized to the frame. Every style at zero bend and distortion is the identity.
 */

import type { Vec2 } from '@workbench/canvas-engine/types';

import type { WarpMesh, WarpPreset, WarpStyle } from './warpContracts';

/** Photoshop menu order. */
export const WARP_STYLES: readonly WarpStyle[] = [
  'arc',
  'arcLower',
  'arcUpper',
  'arch',
  'bulge',
  'shellLower',
  'shellUpper',
  'flag',
  'wave',
  'fish',
  'rise',
  'fisheye',
  'inflate',
  'squeeze',
  'twist',
];

export const DEFAULT_WARP_PRESET_VALUES: Omit<WarpPreset, 'style'> = {
  bend: 50,
  horizontal: 0,
  orientation: 'horizontal',
  vertical: 0,
};

type Row = [Vec2, Vec2, Vec2, Vec2];

/** Row-major 4 × 4 control net. */
type Net = Row[];

const lerp = (a: Vec2, b: Vec2, t: number): Vec2 => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

const straightRow = (ax: number, bx: number, y: number): Row => [
  { x: ax, y },
  { x: ax + (bx - ax) / 3, y },
  { x: bx - (bx - ax) / 3, y },
  { x: bx, y },
];

const lattice = (w: number, h: number): Net => [0, 1, 2, 3].map((r) => straightRow(0, w, (r * h) / 3));

/**
 * A circular arc of half-angle `theta` over the chord, bulging up (`sign` 1) or down (−1). `L = (4/3)·tan(θ/2)·R`
 * with `R = chord / (2 sin θ)` simplifies to `chord / (3 cos²(θ/2))`, which stays finite at θ = 0.
 */
const arcRow = (ax: number, bx: number, y: number, theta: number, sign: 1 | -1): Row => {
  const half = Math.cos(theta / 2);
  const l = (bx - ax) / (3 * half * half);
  const dy = -sign * l * Math.sin(theta);
  return [
    { x: ax, y },
    { x: ax + l * Math.cos(theta), y: y + dy },
    { x: bx - l * Math.cos(theta), y: y + dy },
    { x: bx, y },
  ];
};

/** `b` in [−1, 1]: positive bulges in `positive`'s direction. */
const bentRow = (ax: number, bx: number, y: number, b: number, positive: 1 | -1): Row =>
  arcRow(ax, bx, y, (Math.abs(b) * Math.PI) / 2, b >= 0 ? positive : (-positive as 1 | -1));

/** Missing rows interpolate between the nearest given rows by frame position. */
const fillRows = (rows: (Row | null)[]): Net =>
  rows.map((row, r) => {
    if (row) {
      return row;
    }
    let lo = r - 1;
    while (!rows[lo]) {
      lo--;
    }
    let hi = r + 1;
    while (!rows[hi]) {
      hi++;
    }
    const t = (r - lo) / (hi - lo);
    return rows[lo]!.map((p, c) => lerp(p, rows[hi]![c]!, t)) as Row;
  });

const mirrorVertically = (net: Net, h: number): Net =>
  [3, 2, 1, 0].map((r) => net[r]!.map((p) => ({ x: p.x, y: h - p.y })) as Row);

const offsetColumns = (net: Net, perRow: (r: number) => readonly number[]): Net =>
  net.map((row, r) => row.map((p, c) => ({ x: p.x, y: p.y + perRow(r)[c]! })) as Row);

const arc = (b: number, w: number, h: number): Net => {
  if (b < 0) {
    return mirrorVertically(arc(-b, w, h), h);
  }
  const theta = (b * Math.PI) / 2;
  const spread = h * Math.sin(theta);
  return fillRows([
    arcRow(-spread, w + spread, h * (1 - Math.cos(theta)), theta, 1),
    null,
    null,
    arcRow(0, w, h, theta, 1),
  ]);
};

const arcLower = (b: number, w: number, h: number): Net =>
  fillRows([straightRow(0, w, 0), null, null, bentRow(0, w, h, b, -1)]);

const shellLower = (b: number, w: number, h: number): Net => {
  const theta = (b * Math.PI) / 2;
  const spread = h * Math.sin(theta);
  const y = h * Math.cos(theta);
  return fillRows([
    straightRow(0, w, 0),
    straightRow(0, w, h / 3),
    null,
    arcRow(-spread, w + spread, y, Math.abs(theta), b >= 0 ? -1 : 1),
  ]);
};

/** Each interior point moves toward its nearest corner by `k` of the way. */
const fisheye = (b: number, w: number, h: number): Net => {
  const k = 2 * b;
  const net = lattice(w, h);
  return net.map(
    (row, r) =>
      row.map((p, c) =>
        (r === 1 || r === 2) && (c === 1 || c === 2) ? lerp(p, { x: c === 1 ? 0 : w, y: r === 1 ? 0 : h }, k) : p
      ) as Row
  );
};

/** Edge midpoints move by `w·b/2` and `h·b/2`; a cubic's two inner controls move 4/3 of that. */
const inflate = (b: number, w: number, h: number, sides: 1 | -1): Net => {
  const kh = ((4 / 3) * (h * b)) / 2;
  const kw = (((4 / 3) * (w * b)) / 2) * sides;
  const inner = (k: number): number => (k === 1 || k === 2 ? 1 : 0);
  return lattice(w, h).map(
    (row, r) =>
      row.map((p, c) => ({
        x: p.x + inner(r) * kw * ((c / 3) * 2 - 1),
        y: p.y + inner(c) * kh * ((r / 3) * 2 - 1),
      })) as Row
  );
};

/** Interior points in clockwise order (screen, y down). */
const TWIST_CYCLE: readonly (readonly [number, number])[] = [
  [1, 1],
  [1, 2],
  [2, 2],
  [2, 1],
];

const twist = (b: number, w: number, h: number): Net => {
  const net = lattice(w, h);
  const m = Math.abs(b);
  const step = b >= 0 ? 1 : 3;
  const out = net.map((row) => [...row] as Row);
  TWIST_CYCLE.forEach(([r, c], k) => {
    const [nr, nc] = TWIST_CYCLE[(k + step) % 4]!;
    const p = net[r]![c]!;
    out[r]![c] = { x: p.x + Math.sign(nc - c) * w * m, y: p.y + Math.sign(nr - r) * h * m };
  });
  return out;
};

const styleNet = (style: WarpStyle, b: number, w: number, h: number): Net => {
  const d = 2 * h * b;
  switch (style) {
    case 'arc':
      return arc(b, w, h);
    case 'arcLower':
      return arcLower(b, w, h);
    case 'arcUpper':
      return mirrorVertically(arcLower(b, w, h), h);
    case 'arch':
      return fillRows([bentRow(0, w, 0, b, 1), null, null, bentRow(0, w, h, b, 1)]);
    case 'bulge':
      return fillRows([bentRow(0, w, 0, b, 1), null, null, bentRow(0, w, h, b, -1)]);
    case 'shellLower':
      return shellLower(b, w, h);
    case 'shellUpper':
      return mirrorVertically(shellLower(b, w, h), h);
    case 'flag':
      return offsetColumns(lattice(w, h), () => [0, -d, d, 0]);
    case 'wave':
      return offsetColumns(lattice(w, h), (r) => (r === 1 || r === 2 ? [0, d, -d, 0] : [0, 0, 0, 0]));
    case 'fish':
      return offsetColumns(lattice(w, h), (r) => {
        const k = 1 - (2 * r) / 3;
        return [0, -d * k, d * k, 0];
      });
    case 'rise':
      return offsetColumns(lattice(w, h), () => [d, d, 0, 0]);
    case 'fisheye':
      return fisheye(b, w, h);
    case 'inflate':
      return inflate(b, w, h, 1);
    case 'squeeze':
      return inflate(b, w, h, -1);
    case 'twist':
      return twist(b, w, h);
  }
};

const transposeNet = (net: Net): Net =>
  [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => ({ x: net[c]![r]!.y, y: net[c]![r]!.x })) as Row);

const scaleAbout = (points: readonly Vec2[], f: number): Vec2[] => {
  const a = points[0]!;
  const b = points[points.length - 1]!;
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  return points.map((p) => ({ x: mx + (p.x - mx) * f, y: my + (p.y - my) * f }));
};

/** Vertical first: each row scales about its end points' midpoint, then each column does. */
const distort = (net: Net, horizontal: number, vertical: number): Net => {
  const rows = net.map((row, r) => scaleAbout(row, 1 + ((2 * r) / 3 - 1) * vertical) as Row);
  const columns = [0, 1, 2, 3].map((c) =>
    scaleAbout(
      rows.map((row) => row[c]!),
      1 + ((2 * c) / 3 - 1) * horizontal
    )
  );
  return [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => columns[c]![r]!) as Row);
};

/** One patch over the frame, normalized by `domainSize`. */
export const presetMesh = (preset: WarpPreset, domainSize: { width: number; height: number }): WarpMesh => {
  const { height: h, width: w } = domainSize;
  const b = Math.max(-1, Math.min(1, preset.bend / 100));
  const vertical = preset.orientation === 'vertical' && preset.style !== 'twist';
  const styled = vertical ? transposeNet(styleNet(preset.style, b, h, w)) : styleNet(preset.style, b, w, h);
  const net = distort(styled, preset.horizontal / 100, preset.vertical / 100);
  return {
    independent: [true, true, true, true],
    points: net.flat().map((p) => ({ x: p.x / w, y: p.y / h })),
    us: [0, 1],
    vs: [0, 1],
  };
};
