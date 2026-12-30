/**
 * Samples composited layer pixels into a translated scratch (the averaged square for a pick, a larger square for the
 * picker's loupe) using normal ordering and display effects. Excludes background/checkerboard and staged previews so
 * uncovered points return null.
 */

import type { CanvasDocumentContractV3 } from '@workbench/canvas-engine/contracts';
import type { Mat2d, Vec2 } from '@workbench/canvas-engine/types';

import type { LayerCacheStore } from './layerCache';
import type { RasterBackend, RasterSurface } from './raster';

import { compositeDocument, reusePreparation, type CompositeOptions, type CompositePreparation } from './compositor';

/** An RGBA sample, channels in `[0, 255]`. */
export interface RgbaSample {
  r: number;
  g: number;
  b: number;
  a: number;
}

export type ColorSampleProviders = Pick<
  CompositeOptions,
  'adjustedSurface' | 'derivedSurfaces' | 'groupSurface' | 'showOverlayStacks'
>;

const RAW_PIXELS: ColorSampleProviders = {};

/** A square of composited document pixels centered on a sampled pixel. */
export interface ColorSampleArea {
  /** At least `size`×`size` pixels; the sampled pixel is the center one. Reused by the next area sample. */
  readonly pixels: RasterSurface;
  /** The pick: the average of the `sampleSize` square around the center. */
  readonly color: RgbaSample | null;
}

export interface ColorSampler {
  /**
   * Floors document coordinates to a pixel; transformed content remains pickable outside document dimensions. Averages
   * the odd `sampleSize` square centered there (1, the default, reads the pixel alone). Returns null for zero-alpha
   * coverage. Repeating a pixel of an unchanged document and cache revision reuses the previous result.
   */
  sample(
    doc: CanvasDocumentContractV3,
    layers: LayerCacheStore,
    docPoint: Vec2,
    providers?: ColorSampleProviders,
    sampleSize?: number
  ): RgbaSample | null;
  /** The pixels around `docPoint` (odd `size`), with the same pick, coverage rules and reuse as {@link sample}. */
  sampleArea(
    doc: CanvasDocumentContractV3,
    layers: LayerCacheStore,
    docPoint: Vec2,
    size: number,
    providers?: ColorSampleProviders,
    sampleSize?: number
  ): ColorSampleArea | null;
}

const toOdd = (size: number): number => Math.max(1, Math.floor(size / 2) * 2 + 1);

/** Alpha-weighted, so empty pixels (past a layer or document edge) add no black; alpha is the square's mean. */
const averageOf = (data: Uint8ClampedArray): RgbaSample | null => {
  let r = 0;
  let g = 0;
  let b = 0;
  let alpha = 0;
  for (let offset = 0; offset < data.length; offset += 4) {
    const a = data[offset + 3] ?? 0;
    r += (data[offset] ?? 0) * a;
    g += (data[offset + 1] ?? 0) * a;
    b += (data[offset + 2] ?? 0) * a;
    alpha += a;
  }
  if (alpha === 0) {
    return null;
  }
  const a = Math.max(1, Math.round(alpha / (data.length / 4)));
  return { a, b: Math.round(b / alpha), g: Math.round(g / alpha), r: Math.round(r / alpha) };
};

/** A sampler that keeps its scratch, draw plan and last sample across a picking gesture. */
export const createColorSampler = (backend: RasterBackend): ColorSampler => {
  let preparation: CompositePreparation | null = null;
  const scratches = new Map<number, RasterSurface>();
  interface Last {
    doc: CanvasDocumentContractV3;
    layers: LayerCacheStore;
    revision: number;
    providers: ColorSampleProviders;
    sampleSize: number;
    px: number;
    py: number;
    area: ColorSampleArea;
  }
  const lastBySize = new Map<number, Last>();

  /** Composites the `size`-square around a pixel; the canonical compositor keeps placement and display effects. */
  const composite = (
    doc: CanvasDocumentContractV3,
    layers: LayerCacheStore,
    docPoint: Vec2,
    areaSize: number,
    sampleSize: number,
    providers: ColorSampleProviders
  ): ColorSampleArea | null => {
    const px = Math.floor(docPoint.x);
    const py = Math.floor(docPoint.y);
    if (!Number.isFinite(px) || !Number.isFinite(py)) {
      return null;
    }
    const size = Math.max(areaSize, sampleSize);
    const revision = layers.revision();
    const last = lastBySize.get(size);
    if (
      last?.doc === doc &&
      last.layers === layers &&
      last.revision === revision &&
      last.providers === providers &&
      last.sampleSize === sampleSize &&
      last.px === px &&
      last.py === py
    ) {
      return last.area;
    }

    let scratch = scratches.get(size);
    if (!scratch) {
      scratch = backend.createSurface(size, size, { willReadFrequently: true });
      scratches.set(size, scratch);
    }
    const half = (size - 1) / 2;
    preparation = reusePreparation(preparation, doc, { backend, ...providers });
    const view: Mat2d = { a: 1, b: 0, c: 0, d: 1, e: half - px, f: half - py };
    // Omitting checkerboard and staged previews keeps empty space transparent.
    compositeDocument(scratch, doc, layers, view, { backend, ...providers, preparation });

    const start = half - (sampleSize - 1) / 2;
    const { data } = scratch.ctx.getImageData(start, start, sampleSize, sampleSize);
    const area: ColorSampleArea = { color: averageOf(data), pixels: scratch };
    lastBySize.set(size, { area, doc, layers, providers, px, py, revision, sampleSize });
    return area;
  };

  return {
    sample: (doc, layers, docPoint, providers = RAW_PIXELS, sampleSize = 1) =>
      composite(doc, layers, docPoint, 1, toOdd(sampleSize), providers)?.color ?? null,
    sampleArea: (doc, layers, docPoint, size, providers = RAW_PIXELS, sampleSize = 1) =>
      composite(doc, layers, docPoint, toOdd(size), toOdd(sampleSize), providers),
  };
};
