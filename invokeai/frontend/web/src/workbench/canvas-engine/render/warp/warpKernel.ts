// SPDX-License-Identifier: Apache-2.0
/**
 * CPU triangle rasterizer for warp previews and bakes. Coverage is decided per sample (`supersample²` per pixel, top-left
 * fill rule on a snapped integer grid); texture is evaluated once per pixel and triangle at the pixel centre, so a 1:1
 * mapping reproduces its source exactly at any supersample. Interpolation and averaging happen in premultiplied space.
 * Taps clamp to the source's edge texels, so a warped edge is geometric: its antialiasing is supersampled coverage alone.
 */

import type { WarpTriangles } from '@workbench/canvas-engine/transform/warp/warpContracts';

/** Straight (unpremultiplied) RGBA8, `width * height * 4` bytes. */
export interface WarpSource {
  readonly width: number;
  readonly height: number;
  readonly pixels: Uint8ClampedArray;
}

export type WarpKernelFilter = 'bilinear' | 'bicubic';

export interface WarpRasterJob {
  readonly triangles: WarpTriangles;
  /** Output size in destination pixels. */
  readonly width: number;
  readonly height: number;
  readonly filter: WarpKernelFilter;
  readonly supersample: 1 | 2 | 3;
}

/** Straight RGBA8 texels packed one per word; every target platform is little-endian, so red is the low byte. */
export interface WarpMipLevel {
  readonly width: number;
  readonly height: number;
  readonly texels: Uint32Array;
}

/** Level 0 views the source pixels; each further level halves the previous one, rounding up, down to 1×1. */
export interface PreparedWarpSource {
  readonly levels: readonly WarpMipLevel[];
}

export interface WarpRasterPass {
  readonly bandCount: number;
  /** Renders one horizontal band; bands are independent and each must be rendered once before `finish`. */
  renderBand(index: number): void;
  /** Straight RGBA8, `width * height * 4` bytes owning its buffer. */
  finish(): Uint8ClampedArray;
}

const SUBPIXEL_PER_SAMPLE_HALF = 16;
const MAX_BAND_ROWS = 64;
const MAX_BAND_SAMPLES = 1 << 20;
const TRIANGLE_STRIDE = 32;

// Triangle setup slots: three edges of (ax, ay, dx, dy, bias) in grid units, then attribute planes in pixels.
const X0 = 15;
const Y0 = 16;
const Q0 = 17;
const QX = 18;
const QY = 19;
const U0 = 20;
const UX = 21;
const UY = 22;
const V0 = 23;
const VX = 24;
const VY = 25;
const MIN_X = 26;
const MAX_X = 27;
const MIN_Y = 28;
const MAX_Y = 29;
/** Squared source pixels per destination pixel for affine triangles, -1 when it varies (perspective). */
const RHO2 = 30;

const assertSize = (width: number, height: number) => {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    throw new RangeError('Warp raster sizes must be positive integers.');
  }
};

/** Builds the premultiplied-average mip pyramid, stored straight like level 0. */
export const prepareWarpSource = ({ height, pixels, width }: WarpSource): PreparedWarpSource => {
  assertSize(width, height);
  if (pixels.length !== width * height * 4) {
    throw new RangeError('Warp source pixels must hold width * height RGBA8 pixels.');
  }
  const texels =
    pixels.byteOffset % 4 === 0
      ? new Uint32Array(pixels.buffer, pixels.byteOffset, width * height)
      : new Uint32Array(pixels.slice().buffer);
  let previous: WarpMipLevel = { height, texels, width };
  const levels = [previous];
  while (previous.width > 1 || previous.height > 1) {
    previous = halveLevel(previous);
    levels.push(previous);
  }
  return { levels };
};

const halveLevel = ({ height, texels, width }: WarpMipLevel): WarpMipLevel => {
  const nextWidth = Math.ceil(width / 2);
  const nextHeight = Math.ceil(height / 2);
  const next = new Uint32Array(nextWidth * nextHeight);
  const average = new Float64Array(4);
  for (let y = 0; y < nextHeight; y++) {
    const rows = 2 * y + 1 < height ? 2 : 1;
    for (let x = 0; x < nextWidth; x++) {
      const cols = 2 * x + 1 < width ? 2 : 1;
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      for (let j = 0; j < rows; j++) {
        for (let i = 0; i < cols; i++) {
          const texel = texels[(2 * y + j) * width + 2 * x + i]!;
          const alpha = texel >>> 24;
          r += (texel & 255) * alpha;
          g += ((texel >>> 8) & 255) * alpha;
          b += ((texel >>> 16) & 255) * alpha;
          a += alpha;
        }
      }
      // Past an odd edge the edge texel repeats (clamp-to-edge), which averages like the texels present.
      const count = rows * cols;
      average[0] = r / count;
      average[1] = g / count;
      average[2] = b / count;
      average[3] = a / count;
      next[y * nextWidth + x] = pack(average);
    }
  }
  return { height: nextHeight, texels: next, width: nextWidth };
};

const toByte = (value: number) => (value >= 255 ? 255 : value > 0 ? (value + 0.5) | 0 : 0);

/**
 * Packs premultiplied colour (`rgba[0]` = Σ weight·alpha·red) and alpha as a straight texel; alpha rounding to 0 packs
 * 0. Alpha divides unclamped, so bicubic overshoot keeps its hue and the colour clamps instead.
 */
const pack = (rgba: Float64Array): number => {
  const a = rgba[3]!;
  const alpha = toByte(a);
  if (alpha === 0) {
    return 0;
  }
  const inv = 1 / a;
  return toByte(rgba[0]! * inv) | (toByte(rgba[1]! * inv) << 8) | (toByte(rgba[2]! * inv) << 16) | (alpha << 24);
};

// Sampler point slots: level-0 sample position, the weight of the next accumulation and the squared footprint.
const POINT_U = 0;
const POINT_V = 1;
const POINT_WEIGHT = 2;
const POINT_RHO2 = 3;
// The current pixel's 1/w, u/w and v/w while a row is drawn.
const POINT_Q = 4;
const POINT_UQ = 5;
const POINT_VQ = 6;

/** Doubles cross helper calls through `point`, so a call V8 declines to inline boxes nothing. */
interface Sampler {
  readonly levels: readonly WarpMipLevel[];
  /** `2^-level` per level. */
  readonly scales: Float64Array;
  readonly bicubic: boolean;
  readonly point: Float64Array;
  /** Premultiplied r, g, b (alpha × colour, 0..65025) and alpha (0..255) of the last shaded pixel. */
  readonly acc: Float64Array;
  /** Catmull-Rom weights, x then y. */
  readonly weights: Float64Array;
}

const tap = (texel: number, weight: number, acc: Float64Array) => {
  const alpha = (texel >>> 24) * weight;
  if (alpha !== 0) {
    acc[0]! += alpha * (texel & 255);
    acc[1]! += alpha * ((texel >>> 8) & 255);
    acc[2]! += alpha * ((texel >>> 16) & 255);
    acc[3]! += alpha;
  }
};

/** Adds the point's weight × its bilinear sample on `levelIndex`, clamped to the level's edge texels. */
const accumulateBilinear = (sampler: Sampler, levelIndex: number) => {
  const { acc, point } = sampler;
  const { height, texels, width } = sampler.levels[levelIndex]!;
  const scale = sampler.scales[levelIndex]!;
  const tx = point[POINT_U]! * scale - 0.5;
  const ty = point[POINT_V]! * scale - 0.5;
  const fx0 = Math.floor(tx);
  const fy0 = Math.floor(ty);
  const weight = point[POINT_WEIGHT]!;
  const fx = tx - fx0;
  const fy = ty - fy0;
  const x0 = fx0 < 0 ? 0 : fx0 >= width ? width - 1 : fx0;
  const y0 = fy0 < 0 ? 0 : fy0 >= height ? height - 1 : fy0;
  const x1 = fx0 + 1 < 0 ? 0 : fx0 + 1 >= width ? width - 1 : fx0 + 1;
  const y1 = fy0 + 1 < 0 ? 0 : fy0 + 1 >= height ? height - 1 : fy0 + 1;
  const t00 = texels[y0 * width + x0]!;
  const t10 = texels[y0 * width + x1]!;
  const t01 = texels[y1 * width + x0]!;
  const t11 = texels[y1 * width + x1]!;
  const a00 = (t00 >>> 24) * (1 - fx) * (1 - fy) * weight;
  const a10 = (t10 >>> 24) * fx * (1 - fy) * weight;
  const a01 = (t01 >>> 24) * (1 - fx) * fy * weight;
  const a11 = (t11 >>> 24) * fx * fy * weight;
  for (let channel = 0, shift = 0; channel < 3; channel++, shift += 8) {
    acc[channel]! +=
      a00 * ((t00 >>> shift) & 255) +
      a10 * ((t10 >>> shift) & 255) +
      a01 * ((t01 >>> shift) & 255) +
      a11 * ((t11 >>> shift) & 255);
  }
  acc[3]! += a00 + a10 + a01 + a11;
};

const catmullRom = (t: number, weights: Float64Array, offset: number) => {
  const t2 = t * t;
  const t3 = t2 * t;
  weights[offset] = (-t3 + 2 * t2 - t) / 2;
  weights[offset + 1] = (3 * t3 - 5 * t2 + 2) / 2;
  weights[offset + 2] = (-3 * t3 + 4 * t2 + t) / 2;
  weights[offset + 3] = (t3 - t2) / 2;
};

/** Adds the point's Catmull-Rom sample on level 0, clamped to its edge texels. */
const accumulateBicubic = (sampler: Sampler) => {
  const { acc, point, weights } = sampler;
  const { height, texels, width } = sampler.levels[0]!;
  const tx = point[POINT_U]! - 0.5;
  const ty = point[POINT_V]! - 0.5;
  const x0 = Math.floor(tx);
  const y0 = Math.floor(ty);
  catmullRom(tx - x0, weights, 0);
  catmullRom(ty - y0, weights, 4);
  const inside = x0 >= 1 && y0 >= 1 && x0 + 2 < width && y0 + 2 < height;
  for (let j = 0; j < 4; j++) {
    const wy = weights[4 + j]!;
    if (wy === 0) {
      continue;
    }
    const y = y0 - 1 + j;
    const row = (inside ? y : y < 0 ? 0 : y >= height ? height - 1 : y) * width;
    for (let i = 0; i < 4; i++) {
      const x = x0 - 1 + i;
      tap(texels[row + (inside ? x : x < 0 ? 0 : x >= width ? width - 1 : x)]!, weights[i]! * wy, acc);
    }
  }
};

/** Shades the sampler's point into `acc`, choosing filter and mip levels from its footprint. */
const shade = (sampler: Sampler) => {
  const { acc, levels, point } = sampler;
  acc[0] = 0;
  acc[1] = 0;
  acc[2] = 0;
  acc[3] = 0;
  const rho2 = point[POINT_RHO2]!;
  if (rho2 <= 1) {
    point[POINT_WEIGHT] = 1;
    if (sampler.bicubic) {
      accumulateBicubic(sampler);
    } else {
      accumulateBilinear(sampler, 0);
    }
    return;
  }
  const lambda = 0.5 * Math.log2(rho2);
  const last = levels.length - 1;
  const level = Math.min(last, Math.floor(lambda));
  const t = level === last ? 0 : lambda - level;
  point[POINT_WEIGHT] = 1 - t;
  accumulateBilinear(sampler, level);
  if (t > 0) {
    point[POINT_WEIGHT] = t;
    accumulateBilinear(sampler, level + 1);
  }
};

const isTopLeft = (dx: number, dy: number) => dy < 0 || (dy === 0 && dx > 0);

/** Fills `setups` from the job's triangles in index order and returns how many can draw. */
const setupTriangles = (job: WarpRasterJob, grid: number, setups: Float64Array): number => {
  const { indices, positions, uvs } = job.triangles;
  // Per vertex: grid x, grid y, 1/w, u/w, v/w.
  const vertex = new Float64Array(15);
  let count = 0;
  triangles: for (let t = 0; t + 2 < indices.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const i = indices[t + k]!;
      const w = positions[i * 3 + 2]!;
      const x = positions[i * 3]! / w;
      const y = positions[i * 3 + 1]! / w;
      const u = uvs[i * 2]!;
      const v = uvs[i * 2 + 1]!;
      if (!(w > 0) || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(u) || !Number.isFinite(v)) {
        continue triangles;
      }
      // Snapped integer grid coordinates keep edge functions exact, so shared edges never gap or double.
      vertex[k * 5] = Math.round(x * grid);
      vertex[k * 5 + 1] = Math.round(y * grid);
      vertex[k * 5 + 2] = 1 / w;
      vertex[k * 5 + 3] = u / w;
      vertex[k * 5 + 4] = v / w;
    }
    const area =
      (vertex[5]! - vertex[0]!) * (vertex[11]! - vertex[1]!) - (vertex[6]! - vertex[1]!) * (vertex[10]! - vertex[0]!);
    if (area === 0) {
      continue;
    }
    if (area < 0) {
      for (let slot = 0; slot < 5; slot++) {
        const swap = vertex[5 + slot]!;
        vertex[5 + slot] = vertex[10 + slot]!;
        vertex[10 + slot] = swap;
      }
    }
    const minX = Math.max(0, Math.floor(Math.min(vertex[0]!, vertex[5]!, vertex[10]!) / grid));
    const maxX = Math.min(job.width - 1, Math.floor(Math.max(vertex[0]!, vertex[5]!, vertex[10]!) / grid));
    const minY = Math.max(0, Math.floor(Math.min(vertex[1]!, vertex[6]!, vertex[11]!) / grid));
    const maxY = Math.min(job.height - 1, Math.floor(Math.max(vertex[1]!, vertex[6]!, vertex[11]!) / grid));
    if (minX > maxX || minY > maxY) {
      continue;
    }
    const s = count * TRIANGLE_STRIDE;
    for (let e = 0; e < 3; e++) {
      const a = e * 5;
      const b = ((e + 1) % 3) * 5;
      const dx = vertex[b]! - vertex[a]!;
      const dy = vertex[b + 1]! - vertex[a + 1]!;
      setups[s + e * 5] = vertex[a]!;
      setups[s + e * 5 + 1] = vertex[a + 1]!;
      setups[s + e * 5 + 2] = dx;
      setups[s + e * 5 + 3] = dy;
      setups[s + e * 5 + 4] = isTopLeft(dx, dy) ? 0 : 1;
    }
    const x0 = vertex[0]! / grid;
    const y0 = vertex[1]! / grid;
    const ex1 = vertex[5]! / grid - x0;
    const ey1 = vertex[6]! / grid - y0;
    const ex2 = vertex[10]! / grid - x0;
    const ey2 = vertex[11]! / grid - y0;
    const det = ex1 * ey2 - ex2 * ey1;
    setups[s + X0] = x0;
    setups[s + Y0] = y0;
    for (let plane = 0; plane < 3; plane++) {
      const slot = Q0 + plane * 3;
      const f0 = vertex[2 + plane]!;
      const d1 = vertex[7 + plane]! - f0;
      const d2 = vertex[12 + plane]! - f0;
      setups[s + slot] = f0;
      setups[s + slot + 1] = (d1 * ey2 - d2 * ey1) / det;
      setups[s + slot + 2] = (d2 * ex1 - d1 * ex2) / det;
    }
    if (setups[s + QX] === 0 && setups[s + QY] === 0) {
      const q = setups[s + Q0]!;
      const dudx = setups[s + UX]! / q;
      const dvdx = setups[s + VX]! / q;
      const dudy = setups[s + UY]! / q;
      const dvdy = setups[s + VY]! / q;
      setups[s + RHO2] = Math.max(dudx * dudx + dvdx * dvdx, dudy * dudy + dvdy * dvdy);
    } else {
      setups[s + RHO2] = -1;
    }
    setups[s + MIN_X] = minX;
    setups[s + MAX_X] = maxX;
    setups[s + MIN_Y] = minY;
    setups[s + MAX_Y] = maxY;
    count++;
  }
  return count;
};

/** Shades the pixel at the point's row interpolants into `sampler.acc`; false when it lies behind the eye. */
const shadePixel = (sampler: Sampler, setups: Float64Array, s: number): boolean => {
  const { point } = sampler;
  const q = point[POINT_Q]!;
  if (!(q > 0)) {
    return false;
  }
  const inv = 1 / q;
  const u = point[POINT_UQ]! * inv;
  const v = point[POINT_VQ]! * inv;
  let rho2 = setups[s + RHO2]!;
  if (rho2 < 0) {
    const qx = setups[s + QX]!;
    const qy = setups[s + QY]!;
    const dudx = (setups[s + UX]! - u * qx) * inv;
    const dvdx = (setups[s + VX]! - v * qx) * inv;
    const dudy = (setups[s + UY]! - u * qy) * inv;
    const dvdy = (setups[s + VY]! - v * qy) * inv;
    rho2 = Math.max(dudx * dudx + dvdx * dvdx, dudy * dudy + dvdy * dvdy);
  }
  point[POINT_U] = u;
  point[POINT_V] = v;
  point[POINT_RHO2] = rho2;
  shade(sampler);
  return true;
};

/** Starts the point's row interpolants at pixel `(x, y)` of the triangle at `s`. */
const startRow = (point: Float64Array, setups: Float64Array, s: number, x: number, y: number) => {
  const cx = x + 0.5 - setups[s + X0]!;
  const cy = y + 0.5 - setups[s + Y0]!;
  point[POINT_Q] = setups[s + Q0]! + setups[s + QX]! * cx + setups[s + QY]! * cy;
  point[POINT_UQ] = setups[s + U0]! + setups[s + UX]! * cx + setups[s + UY]! * cy;
  point[POINT_VQ] = setups[s + V0]! + setups[s + VX]! * cx + setups[s + VY]! * cy;
};

/**
 * Narrows the triangle's column range on a row to the pixels that may hold an inside sample (widened by one, the
 * exact edge test decides), given each edge's value at grid x = 0 (`base`) plus its largest in-pixel sample offset.
 */
const rowSpan = (
  setups: Float64Array,
  s: number,
  base: Float64Array,
  reach: Float64Array,
  grid: number,
  span: Int32Array
): boolean => {
  let xs = setups[s + MIN_X]!;
  let xe = setups[s + MAX_X]!;
  for (let e = 0; e < 3; e++) {
    const dy = setups[s + e * 5 + 3]!;
    const c = base[e]! + reach[e]!;
    if (dy === 0) {
      if (c < 0) {
        return false;
      }
    } else if (dy < 0) {
      xs = Math.max(xs, Math.ceil(c / dy / grid) - 1);
    } else {
      xe = Math.min(xe, Math.floor(c / dy / grid) + 1);
    }
  }
  span[0] = xs;
  span[1] = xe;
  return xs <= xe;
};

/** Edge values at grid `(0, gy)`, biased by the fill rule so that a sample is inside when all three are ≥ 0. */
const edgeBases = (setups: Float64Array, s: number, gy: number, base: Float64Array) => {
  for (let e = 0; e < 3; e++) {
    const o = s + e * 5;
    base[e] = setups[o + 2]! * (gy - setups[o + 1]!) + setups[o + 3]! * setups[o]! - setups[o + 4]!;
  }
};

export const createWarpRasterPass = (prepared: PreparedWarpSource, job: WarpRasterJob): WarpRasterPass => {
  const { filter, height, supersample, width } = job;
  assertSize(width, height);
  if (supersample !== 1 && supersample !== 2 && supersample !== 3) {
    throw new RangeError('Warp supersample must be 1, 2 or 3.');
  }
  const samples = supersample * supersample;
  const half = SUBPIXEL_PER_SAMPLE_HALF;
  const grid = 2 * half * supersample;
  // 256 bytes per triangle; the tessellation's per-axis segment cap bounds a warp at about 131k triangles (34 MB).
  const setups = new Float64Array(Math.floor(job.triangles.indices.length / 3) * TRIANGLE_STRIDE);
  const count = setupTriangles(job, grid, setups);

  const bandRows =
    supersample === 1
      ? MAX_BAND_ROWS
      : Math.max(1, Math.min(MAX_BAND_ROWS, Math.floor(MAX_BAND_SAMPLES / (samples * width))));
  const bandCount = Math.ceil(height / bandRows);
  const binStarts = new Int32Array(bandCount + 1);
  for (let t = 0; t < count; t++) {
    const last = Math.floor(setups[t * TRIANGLE_STRIDE + MAX_Y]! / bandRows);
    for (let band = Math.floor(setups[t * TRIANGLE_STRIDE + MIN_Y]! / bandRows); band <= last; band++) {
      binStarts[band + 1]!++;
    }
  }
  for (let band = 0; band < bandCount; band++) {
    binStarts[band + 1]! += binStarts[band]!;
  }
  const bins = new Int32Array(binStarts[bandCount]!);
  const fill = binStarts.slice(0, bandCount);
  for (let t = 0; t < count; t++) {
    const last = Math.floor(setups[t * TRIANGLE_STRIDE + MAX_Y]! / bandRows);
    for (let band = Math.floor(setups[t * TRIANGLE_STRIDE + MIN_Y]! / bandRows); band <= last; band++) {
      bins[fill[band]!++] = t * TRIANGLE_STRIDE;
    }
  }

  const out = new Uint32Array(width * height);
  const sampler: Sampler = {
    acc: new Float64Array(4),
    bicubic: filter === 'bicubic',
    levels: prepared.levels,
    point: new Float64Array(7),
    scales: Float64Array.from(prepared.levels, (_, level) => 1 / 2 ** level),
    weights: new Float64Array(8),
  };
  // Per sample, premultiplied r, g, b, a of the last triangle covering it; uncovered samples stay transparent.
  const scratch = supersample === 1 ? null : new Float32Array(bandRows * width * samples * 4);
  const base = new Float64Array(3);
  const reach = new Float64Array(3);
  const span = new Int32Array(2);
  // Per edge, each sample's offset from its pixel's grid origin (row-major samples), and their minimum.
  const offsets = new Float64Array(3 * samples);
  const minOffset = new Float64Array(3);
  const { acc, point } = sampler;

  const drawSingle = (s: number, firstRow: number, lastRow: number) => {
    reach.fill(0);
    for (let y = firstRow; y <= lastRow; y++) {
      edgeBases(setups, s, y * grid + half, base);
      for (let e = 0; e < 3; e++) {
        base[e]! -= setups[s + e * 5 + 3]! * half;
      }
      if (!rowSpan(setups, s, base, reach, grid, span)) {
        continue;
      }
      const xs = span[0]!;
      const xe = span[1]!;
      const step0 = -setups[s + 3]! * grid;
      const step1 = -setups[s + 8]! * grid;
      const step2 = -setups[s + 13]! * grid;
      let e0 = base[0]! + step0 * xs;
      let e1 = base[1]! + step1 * xs;
      let e2 = base[2]! + step2 * xs;
      startRow(point, setups, s, xs, y);
      const qx = setups[s + QX]!;
      const ux = setups[s + UX]!;
      const vx = setups[s + VX]!;
      for (let x = xs; x <= xe; x++, e0 += step0, e1 += step1, e2 += step2) {
        if (e0 >= 0 && e1 >= 0 && e2 >= 0) {
          out[y * width + x] = shadePixel(sampler, setups, s) ? pack(acc) : 0;
        }
        point[POINT_Q]! += qx;
        point[POINT_UQ]! += ux;
        point[POINT_VQ]! += vx;
      }
    }
  };

  const drawMulti = (scratch: Float32Array, s: number, firstRow: number, lastRow: number, bandStart: number) => {
    for (let e = 0; e < 3; e++) {
      const dx = setups[s + e * 5 + 2]!;
      const dy = setups[s + e * 5 + 3]!;
      let min = Infinity;
      let max = -Infinity;
      for (let k = 0; k < samples; k++) {
        const offset = dx * (2 * Math.floor(k / supersample) + 1) * half - dy * (2 * (k % supersample) + 1) * half;
        offsets[e * samples + k] = offset;
        min = Math.min(min, offset);
        max = Math.max(max, offset);
      }
      minOffset[e] = min;
      reach[e] = max;
    }
    const min0 = minOffset[0]!;
    const min1 = minOffset[1]!;
    const min2 = minOffset[2]!;
    const max0 = reach[0]!;
    const max1 = reach[1]!;
    const max2 = reach[2]!;
    for (let y = firstRow; y <= lastRow; y++) {
      edgeBases(setups, s, y * grid, base);
      if (!rowSpan(setups, s, base, reach, grid, span)) {
        continue;
      }
      const xs = span[0]!;
      const xe = span[1]!;
      const step0 = -setups[s + 3]! * grid;
      const step1 = -setups[s + 8]! * grid;
      const step2 = -setups[s + 13]! * grid;
      let e0 = base[0]! + step0 * xs;
      let e1 = base[1]! + step1 * xs;
      let e2 = base[2]! + step2 * xs;
      startRow(point, setups, s, xs, y);
      const qx = setups[s + QX]!;
      const ux = setups[s + UX]!;
      const vx = setups[s + VX]!;
      const rowIndex = (y - bandStart) * width;
      for (
        let x = xs;
        x <= xe;
        x++,
          e0 += step0,
          e1 += step1,
          e2 += step2,
          point[POINT_Q]! += qx,
          point[POINT_UQ]! += ux,
          point[POINT_VQ]! += vx
      ) {
        if (e0 + max0 < 0 || e1 + max1 < 0 || e2 + max2 < 0) {
          continue;
        }
        let mask = 0;
        if (e0 + min0 >= 0 && e1 + min1 >= 0 && e2 + min2 >= 0) {
          mask = (1 << samples) - 1;
        } else {
          for (let k = 0; k < samples; k++) {
            if (e0 + offsets[k]! >= 0 && e1 + offsets[samples + k]! >= 0 && e2 + offsets[2 * samples + k]! >= 0) {
              mask |= 1 << k;
            }
          }
          if (mask === 0) {
            continue;
          }
        }
        const visible = shadePixel(sampler, setups, s);
        const r = visible ? acc[0]! : 0;
        const g = visible ? acc[1]! : 0;
        const b = visible ? acc[2]! : 0;
        const a = visible ? acc[3]! : 0;
        let index = (rowIndex + x) * samples * 4;
        for (let k = 0; k < samples; k++, index += 4) {
          if (mask & (1 << k)) {
            scratch[index] = r;
            scratch[index + 1] = g;
            scratch[index + 2] = b;
            scratch[index + 3] = a;
          }
        }
      }
    }
  };

  const resolve = (scratch: Float32Array, bandStart: number, bandEnd: number) => {
    const scale = 1 / samples;
    const pixelCount = (bandEnd - bandStart) * width;
    for (let p = 0; p < pixelCount; p++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      for (let k = 0, index = p * samples * 4; k < samples; k++, index += 4) {
        r += scratch[index]!;
        g += scratch[index + 1]!;
        b += scratch[index + 2]!;
        a += scratch[index + 3]!;
      }
      acc[0] = r * scale;
      acc[1] = g * scale;
      acc[2] = b * scale;
      acc[3] = a * scale;
      out[bandStart * width + p] = pack(acc);
    }
  };

  return {
    bandCount,
    finish: () => new Uint8ClampedArray(out.buffer),
    renderBand: (index) => {
      const bandStart = index * bandRows;
      const bandEnd = Math.min(height, bandStart + bandRows);
      scratch?.fill(0, 0, (bandEnd - bandStart) * width * samples * 4);
      for (let i = binStarts[index]!; i < binStarts[index + 1]!; i++) {
        const s = bins[i]!;
        const firstRow = Math.max(bandStart, setups[s + MIN_Y]!);
        const lastRow = Math.min(bandEnd - 1, setups[s + MAX_Y]!);
        if (scratch) {
          drawMulti(scratch, s, firstRow, lastRow, bandStart);
        } else {
          drawSingle(s, firstRow, lastRow);
        }
      }
      if (scratch) {
        resolve(scratch, bandStart, bandEnd);
      }
    },
  };
};

export const rasterizeWarp = (prepared: PreparedWarpSource, job: WarpRasterJob): Uint8ClampedArray => {
  const pass = createWarpRasterPass(prepared, job);
  for (let band = 0; band < pass.bandCount; band++) {
    pass.renderBand(band);
  }
  return pass.finish();
};
