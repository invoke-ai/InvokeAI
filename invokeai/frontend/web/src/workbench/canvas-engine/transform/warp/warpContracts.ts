/**
 * A transform session's non-affine part: `document = M(transform) · H(quad) · mesh(u, v)`. The layer's TRS transform
 * stays outside; everything here is layer-local and lives only in the session until Apply bakes it into pixels.
 */

import type { Rect, Vec2 } from '@workbench/canvas-engine/types';

export type TransformMode = 'free' | 'skew' | 'distort' | 'perspective' | 'warp';

/** Where the domain's corners land, layer-local, in the order nw, ne, se, sw. */
export type WarpQuad = readonly [Vec2, Vec2, Vec2, Vec2];

/** A grid of bicubic Bezier patches over the unit square; the identity mesh maps (u, v) to itself. */
export interface WarpMesh {
  /** Split positions in [0, 1], ascending, from 0 to 1; one patch column between neighbours. */
  readonly us: readonly number[];
  /** As `us`, for patch rows. */
  readonly vs: readonly number[];
  /** Control net, row-major, `(3 · cols + 1) × (3 · rows + 1)` points in normalized frame coordinates. */
  readonly points: readonly Vec2[];
  /** Per anchor, row-major `(cols + 1) × (rows + 1)`: its handles move independently, not in unison. */
  readonly independent: readonly boolean[];
}

export type WarpStyle =
  | 'arc'
  | 'arcLower'
  | 'arcUpper'
  | 'arch'
  | 'bulge'
  | 'shellLower'
  | 'shellUpper'
  | 'flag'
  | 'wave'
  | 'fish'
  | 'rise'
  | 'fisheye'
  | 'inflate'
  | 'squeeze'
  | 'twist';

/** Percentages run from −100 to 100. */
export interface WarpPreset {
  readonly style: WarpStyle;
  readonly bend: number;
  readonly horizontal: number;
  readonly vertical: number;
  readonly orientation: 'horizontal' | 'vertical';
}

export interface LayerWarp {
  /** The layer-local source rect the warp maps, fixed when the warp is created. */
  readonly domain: Rect;
  readonly quad: WarpQuad;
  /** Null is the identity mesh. */
  readonly mesh: WarpMesh | null;
  /** Set while `mesh` is generated from a style; a manual mesh edit clears it. */
  readonly preset: WarpPreset | null;
}

/**
 * The one interchange between warp geometry and rasterization. Destination positions are homogeneous so the projective
 * part interpolates exactly; the mesh part is piecewise linear at the tessellation's density.
 */
export interface WarpTriangles {
  /** `x · w, y · w, w` per vertex, in the caller's destination pixel space. */
  readonly positions: Float32Array;
  /** `u, v` per vertex, in source pixels from the source buffer's origin. */
  readonly uvs: Float32Array;
  readonly indices: Uint32Array;
}
