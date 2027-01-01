import type { CanvasEditRefusal, LayerExportGuard } from '@workbench/canvas-engine/capabilities';
import type { RasterMemoryLease } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import type { AdjustmentRefusalReason, ExactAdjustmentResult } from '@workbench/canvas-engine/render/exactAdjustments';
import type { WarpRasterService } from '@workbench/canvas-engine/render/warp/warpRasterService';
import type { LayerWarp, WarpTriangles } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Mat2d, Rect } from '@workbench/canvas-engine/types';

import { intersect, isEmpty } from '@workbench/canvas-engine/math/rect';
import { imageDataOf } from '@workbench/canvas-engine/render/exactAdjustments';
import {
  isWarpSizeWithinLimits,
  MAX_WARP_OUTPUT_PIXELS,
  MAX_WARP_SOURCE_PIXELS,
} from '@workbench/canvas-engine/transform/warp/warpLimits';
import { tessellateWarp, warpSourceRect } from '@workbench/canvas-engine/transform/warp/warpMap';

import type { ExportLayerPixelsResult } from './rasterExportController';
import type { WarpBakePlan } from './transformBakePlan';

const TOLERANCE = 0.25;
const SUPERSAMPLE = 3;

/** An output the kernel cannot hold refuses before admission. */
export const isWarpBakeWithinLimits = (rect: Rect): boolean =>
  !isEmpty(rect) && isWarpSizeWithinLimits(rect.width, rect.height, MAX_WARP_OUTPUT_PIXELS);

export interface TransformWarpBakeDeps {
  /** The guarded lease read the export path uses: waits for fonts, refuses unreadable or stale pixels. */
  readonly readLayerPixels: (layerId: string, signal: AbortSignal) => Promise<ExportLayerPixelsResult>;
  readonly raster: Pick<WarpRasterService, 'load' | 'render' | 'reserve' | 'unload'>;
  /** The refusal naming the layer whose stack could not be baked exactly. */
  readonly adjustmentRefusal: (reason: AdjustmentRefusalReason) => CanvasEditRefusal;
}

export interface TransformWarpBakeRequest {
  readonly key: string;
  readonly layerId: string;
  readonly plan: WarpBakePlan;
  /** Bakes the layer's stack exactly into its layer-local pixels at `origin`; null when the plan keeps the stack. */
  readonly adjust: ((pixels: ImageData, origin: Rect, signal: AbortSignal) => Promise<ExactAdjustmentResult>) | null;
  readonly warp: LayerWarp;
  readonly toDestination: Mat2d;
  readonly rect: Rect;
  readonly signal: AbortSignal;
  /**
   * The worker's bytes, reserved from the raster service at admission: the source at `warpSourceRect(warp)` and the
   * output at `rect`. The bake owns both from the call on.
   */
  readonly reserved: {
    readonly source: RasterMemoryLease;
    readonly output: RasterMemoryLease;
  };
  /** Admits the main-thread bytes a leased source larger than the cached extent adds; false refuses the bake. */
  readonly admitSource: (rect: Rect) => boolean;
  /** The source was read at `cacheVersion`; the worker renders now. */
  readonly onRendering: (cacheVersion: number) => void;
}

export interface TransformWarpBakeOutput {
  readonly status: 'ok';
  readonly guard: LayerExportGuard;
  /** The raw source, for an undo that cannot rebuild it from the before-contract. */
  readonly before: { readonly rect: Rect; readonly pixels: ImageData } | null;
  readonly after: ImageData;
  /** Keeps `after`'s bytes reserved, the caller's to release once they are published or dropped. */
  readonly lease: RasterMemoryLease;
}

export type TransformWarpBakeResult =
  | TransformWarpBakeOutput
  | { readonly status: 'aborted' }
  | { readonly status: 'refused'; readonly refusal: CanvasEditRefusal }
  | { readonly status: 'failed'; readonly error: Error };

const refused = (refusal: CanvasEditRefusal): TransformWarpBakeResult => ({ refusal, status: 'refused' });

/** A transfer moves the whole buffer, so the pixels must own exactly theirs. */
const owned = (data: Uint8ClampedArray): Uint8ClampedArray =>
  data.byteOffset === 0 && data.byteLength === data.buffer.byteLength ? data : data.slice();

const sameRect = (a: Rect, b: Rect): boolean =>
  a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

/** `pixels` at layer-local `rect` inside a transparent `target`-sized buffer, cropped to it; as is when they coincide. */
const placeInRect = (pixels: Uint8ClampedArray, rect: Rect, target: Rect): Uint8ClampedArray => {
  if (sameRect(rect, target)) {
    return pixels;
  }
  const out = new Uint8ClampedArray(target.width * target.height * 4);
  const overlap = intersect(rect, target);
  if (overlap) {
    const rowBytes = overlap.width * 4;
    for (let y = overlap.y; y < overlap.y + overlap.height; y++) {
      const from = ((y - rect.y) * rect.width + overlap.x - rect.x) * 4;
      out.set(pixels.subarray(from, from + rowBytes), ((y - target.y) * target.width + overlap.x - target.x) * 4);
    }
  }
  return out;
};

/**
 * Reads the layer's raw layer-local pixels once through a lease, bakes a position-dependent or spatial stack exactly,
 * then rasterizes the warp in the worker under `request.key`, which is unloaded whatever happens. The worker's source
 * covers exactly the warp's source rect, transparent where the cache has no pixels, so edge clamping never smears the
 * cache's edge across it; a read buffer that already covers it moves to the worker as is.
 */
export const renderTransformWarpBake = async (
  deps: TransformWarpBakeDeps,
  request: TransformWarpBakeRequest
): Promise<TransformWarpBakeResult> => {
  const { plan, rect, signal } = request;
  const domain = warpSourceRect(request.warp);
  let sourceLease: RasterMemoryLease | null = request.reserved.source;
  let outputLease: RasterMemoryLease | null = request.reserved.output;
  try {
    if (!isWarpSizeWithinLimits(domain.width, domain.height, MAX_WARP_SOURCE_PIXELS)) {
      return refused('over-budget');
    }
    const leased = await deps.readLayerPixels(request.layerId, signal);
    if (leased.status !== 'ok') {
      if (leased.status === 'aborted' || signal.aborted) {
        return { status: 'aborted' };
      }
      // An unreadable source has no edit-refusal of its own yet; `not-ready` keeps the session for a retry.
      return refused(leased.status === 'over-budget' ? 'over-budget' : 'not-ready');
    }
    let source: Uint8ClampedArray;
    let before: TransformWarpBakeOutput['before'] = null;
    const sourceRect = { ...leased.rect };
    try {
      if (!request.admitSource(sourceRect)) {
        return refused('over-budget');
      }
      const raw = leased.surface.ctx.getImageData(0, 0, sourceRect.width, sourceRect.height);
      before = plan.undoKeepsPixels
        ? { pixels: imageDataOf(raw.data.slice(), sourceRect.width, sourceRect.height), rect: sourceRect }
        : null;
      source = raw.data;
    } finally {
      leased.release();
    }
    if (request.adjust) {
      const adjusted = await request.adjust(
        imageDataOf(source, sourceRect.width, sourceRect.height),
        sourceRect,
        signal
      );
      if (adjusted.status !== 'ok') {
        return adjusted.status === 'aborted' ? { status: 'aborted' } : refused(deps.adjustmentRefusal(adjusted.status));
      }
      source = adjusted.data;
    }
    const triangles: WarpTriangles = tessellateWarp(request.warp, {
      sourceOrigin: { x: domain.x, y: domain.y },
      sourceScale: 1,
      toDestination: {
        ...request.toDestination,
        e: request.toDestination.e - rect.x,
        f: request.toDestination.f - rect.y,
      },
      tolerance: TOLERANCE,
    });
    const loadReservation = sourceLease;
    sourceLease = null;
    const loaded = await deps.raster.load(
      request.key,
      { height: domain.height, pixels: owned(placeInRect(source, sourceRect, domain)), width: domain.width },
      { reservation: loadReservation, signal }
    );
    if (loaded !== 'ok') {
      return loaded === 'aborted'
        ? { status: 'aborted' }
        : loaded === 'error'
          ? { error: new Error('Warp source could not be loaded'), status: 'failed' }
          : refused('over-budget');
    }
    request.onRendering(leased.guard.cacheVersion);
    const renderReservation = outputLease;
    outputLease = null;
    const rendered = await deps.raster.render(request.key, {
      filter: plan.filter,
      height: rect.height,
      priority: 'bake',
      reservation: renderReservation,
      signal,
      supersample: SUPERSAMPLE,
      triangles,
      width: rect.width,
    });
    switch (rendered.status) {
      case 'ok':
        try {
          return {
            after: imageDataOf(rendered.pixels, rect.width, rect.height),
            before,
            guard: leased.guard,
            lease: rendered.lease,
            status: 'ok',
          };
        } catch (error) {
          rendered.lease.release();
          throw error;
        }
      case 'aborted':
      case 'superseded':
        return { status: 'aborted' };
      case 'too-large':
      case 'over-budget':
        return refused('over-budget');
      case 'missing':
        return refused('not-ready');
      case 'error':
        return { error: new Error('Warp rasterization failed'), status: 'failed' };
    }
  } finally {
    sourceLease?.release();
    outputLease?.release();
    deps.raster.unload(request.key);
  }
};
