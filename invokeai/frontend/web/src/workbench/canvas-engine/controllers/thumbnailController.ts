import type { LayerThumbnailRequestResult } from '@workbench/canvas-engine/capabilities';
import type {
  CanvasAdjustmentsContract,
  CanvasDocumentContractV3,
  CanvasLayerContract,
  CanvasLayerSourceContract,
} from '@workbench/canvas-engine/contracts';
import type { LayerCacheEntry } from '@workbench/canvas-engine/render/layerCache';
import type { RasterBackend, RasterSurface } from '@workbench/canvas-engine/render/raster';

import { lookupDocumentLayer } from '@workbench/canvas-engine/document-model/documentModel';
import { getSourceContentRect, renderableSourceOf } from '@workbench/canvas-engine/document/sources';
import { applyAdjustments, isIdentityAdjustments, noiseGrainSpan } from '@workbench/canvas-engine/render/adjustments';
import { renderControlTransparency } from '@workbench/canvas-engine/render/controlTransparency';
import { colorizeMask } from '@workbench/canvas-engine/render/maskFill';
import { cachedPattern } from '@workbench/canvas-engine/render/raster';
import { fitThumbnailSize } from '@workbench/canvas-engine/render/thumbnail';

export interface ThumbnailControllerOptions {
  readonly backend: RasterBackend;
  readonly projectId: string;
  readonly getDocument: () => CanvasDocumentContractV3 | null;
  readonly getActiveProjectId: () => string | null;
  readonly getEntry: (layerId: string) => LayerCacheEntry | undefined;
  readonly getCheckerboard: () => RasterSurface;
  readonly getMaskPattern: (style: string, color: string) => RasterSurface | null;
  readonly isDisposed: () => boolean;
  readonly isSupportedSource: (source: CanvasLayerSourceContract) => boolean;
  /**
   * What the display shows for a raster layer's cache (a spatial interim included), or null; never builds a layer-sized
   * surface.
   */
  readonly peekDisplayedSurface: (layer: CanvasLayerContract, entry: LayerCacheEntry) => RasterSurface | null;
  readonly rasterize: (
    layer: CanvasLayerContract,
    document: CanvasDocumentContractV3
  ) => Promise<'published' | 'stale' | 'error'>;
  readonly setStatus: (layerId: string, status: 'loading' | 'ready' | 'error' | null) => void;
  readonly reportError: (layerId: string, error: unknown) => void;
  readonly reserve?: (
    bytes: number
  ) =>
    | { status: 'ok'; lease: { release(): void } }
    | { status: 'over-budget'; requestedBytes: number; availableBytes: number };
  readonly pin?: (layerId: string) => { release(): void };
}

/**
 * Bounded fallback without a display copy: the stack's per-pixel part adjusts the downscaled pixels (spatial entries
 * read whole-layer neighborhoods a thumbnail cannot reproduce, so it leaves them out), its noise on the thumbnail's own
 * grid. A downscale box-averages about 1/scale × 1/scale pixels, which leaves grain spanning `noiseGrainSpan` pixels
 * `scale × span` of its σ once blocks are larger than the grain (exact for white noise), and keeps it when they are
 * smaller; the grain itself shrinks to `size × scale` thumbnail pixels, at least one. An approximation: exact only in
 * those limits, and it ignores how resampling actually weights pixels.
 */
const atThumbnailScale = (adjustments: CanvasAdjustmentsContract, scale: number): CanvasAdjustmentsContract =>
  scale >= 1
    ? adjustments
    : adjustments.map((entry) =>
        entry.type === 'noise'
          ? {
              ...entry,
              amount: entry.amount * Math.min(1, scale * noiseGrainSpan(entry.size)),
              size: Math.max(1, entry.size * scale),
            }
          : entry
      );

/** Thumbnail rasterizations in flight; a panel of image layers would otherwise decode every one at once. */
const MAX_CONCURRENT_RASTERIZATIONS = 3;

/** Owns bounded thumbnail rendering and lazy rasterization status. */
export class ThumbnailController {
  private disposed = false;
  // Draws are synchronous, so one pair of thumbnail-sized scratch surfaces serves every layer.
  private scratch: RasterSurface | null = null;
  private effectScratch: RasterSurface | null = null;
  private rasterizing = 0;
  private readonly waiting: (() => void)[] = [];

  constructor(private readonly deps: ThumbnailControllerOptions) {}

  private scratchSurface(width: number, height: number): RasterSurface {
    if (!this.scratch) {
      this.scratch = this.deps.backend.createSurface(width, height);
    } else if (this.scratch.width !== width || this.scratch.height !== height) {
      this.scratch.resize(width, height);
    }
    return this.scratch;
  }

  private effectSurface(): RasterSurface {
    this.effectScratch ??= this.deps.backend.createSurface(0, 0);
    return this.effectScratch;
  }

  /** Null when a slot was free and is now held; otherwise resolves once a release hands one over. */
  private acquireRasterSlot(): Promise<void> | null {
    if (this.rasterizing < MAX_CONCURRENT_RASTERIZATIONS) {
      this.rasterizing += 1;
      return null;
    }
    return new Promise((resolve) => {
      this.waiting.push(resolve);
    });
  }

  private releaseRasterSlot(): void {
    const next = this.waiting.shift();
    if (next) {
      next();
    } else {
      this.rasterizing -= 1;
    }
  }

  draw(layerId: string, target: HTMLCanvasElement, maxSize: number): boolean {
    if (this.disposed) {
      return false;
    }
    const entry = this.deps.getEntry(layerId);
    const document = this.deps.getDocument();
    const layer = document ? lookupDocumentLayer(document, layerId) : null;
    if (!entry?.hasPublishedPixels || !layer) {
      return false;
    }
    const { height, width } = fitThumbnailSize(entry.surface.width, entry.surface.height, maxSize);
    const context = target.getContext('2d');
    if (width === 0 || height === 0 || !context) {
      return false;
    }
    const reservation = this.deps.reserve?.(width * height * 12);
    if (reservation?.status === 'over-budget') {
      return false;
    }
    const pinLease = this.deps.pin?.(layerId);
    try {
      // Assigning a canvas size reallocates its backing store even when unchanged.
      if (target.width !== width || target.height !== height) {
        target.width = width;
        target.height = height;
      }
      context.clearRect(0, 0, width, height);
      context.globalAlpha = 1;
      const thumbnail = this.scratchSurface(width, height);
      thumbnail.ctx.setTransform(1, 0, 0, 1, 0, 0);
      thumbnail.ctx.clearRect(0, 0, width, height);
      thumbnail.ctx.globalAlpha = 1;
      thumbnail.ctx.globalCompositeOperation = 'source-over';
      const adjusted = layer.type === 'raster' && !isIdentityAdjustments(layer.adjustments) ? layer.adjustments : null;
      // Downscale what the display shows when it is current, so the thumbnail matches the canvas's grain, color and
      // spatial adjustments; a spatial result landing republishes the thumbnail.
      const displayed = adjusted ? this.deps.peekDisplayedSurface(layer, entry) : null;
      thumbnail.ctx.drawImage((displayed ?? entry.surface).canvas, 0, 0, width, height);
      const checker = cachedPattern(context, this.deps.getCheckerboard());
      if (checker) {
        context.fillStyle = checker;
        context.fillRect(0, 0, width, height);
      }
      let display = thumbnail;
      if (adjusted && !displayed) {
        const pixels = thumbnail.ctx.getImageData(0, 0, width, height);
        applyAdjustments(pixels, atThumbnailScale(adjusted, width / entry.surface.width), { x: 0, y: 0 });
        thumbnail.ctx.putImageData(pixels, 0, 0);
      } else if (layer.type === 'control' && layer.withTransparencyEffect) {
        display = renderControlTransparency(this.deps.backend, thumbnail, width, height, this.effectSurface());
      } else if (layer.type === 'inpaint_mask' || layer.type === 'regional_guidance') {
        const { fill } = layer.mask;
        display = colorizeMask(
          this.deps.backend,
          thumbnail,
          width,
          height,
          fill,
          this.deps.getMaskPattern(fill.style, fill.color),
          this.effectSurface()
        );
      }
      context.globalAlpha = layer.opacity;
      context.drawImage(display.canvas as CanvasImageSource, 0, 0);
      return true;
    } finally {
      pinLease?.release();
      if (reservation?.status === 'ok') {
        reservation.lease.release();
      }
    }
  }

  async request(layerId: string): Promise<LayerThumbnailRequestResult> {
    if (this.disposed || this.deps.isDisposed() || this.deps.getActiveProjectId() !== this.deps.projectId) {
      this.deps.setStatus(layerId, null);
      return this.disposed || this.deps.isDisposed() ? 'missing' : 'stale';
    }
    const document = this.deps.getDocument();
    const layer = document ? lookupDocumentLayer(document, layerId) : null;
    if (!document || !layer) {
      this.deps.setStatus(layerId, null);
      return 'missing';
    }
    const source = renderableSourceOf(layer);
    if (!source || !this.deps.isSupportedSource(source)) {
      this.deps.setStatus(layerId, null);
      return 'unsupported';
    }
    if (this.isReady(layerId)) {
      this.deps.setStatus(layerId, 'ready');
      return 'ready';
    }
    this.deps.setStatus(layerId, 'loading');
    // A free slot starts at once, so a request still begins rasterizing synchronously.
    const queued = this.acquireRasterSlot();
    if (queued) {
      await queued;
    }
    try {
      return await this.rasterize(layerId);
    } finally {
      this.releaseRasterSlot();
    }
  }

  private isReady(layerId: string): boolean {
    const entry = this.deps.getEntry(layerId);
    return !!entry?.hasPublishedPixels && !entry.stale;
  }

  /** Revalidates after waiting for a slot: the project, the layer or its pixels may have changed meanwhile. */
  private async rasterize(layerId: string): Promise<LayerThumbnailRequestResult> {
    if (this.disposed || this.deps.isDisposed() || this.deps.getActiveProjectId() !== this.deps.projectId) {
      this.deps.setStatus(layerId, null);
      return this.disposed || this.deps.isDisposed() ? 'missing' : 'stale';
    }
    const document = this.deps.getDocument();
    const layer = document ? lookupDocumentLayer(document, layerId) : null;
    const source = layer ? renderableSourceOf(layer) : null;
    if (!document || !layer || !source || !this.deps.isSupportedSource(source)) {
      this.deps.setStatus(layerId, null);
      return !document || !layer ? 'missing' : 'unsupported';
    }
    if (this.isReady(layerId)) {
      this.deps.setStatus(layerId, 'ready');
      return 'ready';
    }
    const rect = getSourceContentRect(layer, document);
    const reservation = this.deps.reserve?.(rect.width * rect.height * 8);
    if (reservation?.status === 'over-budget') {
      this.deps.setStatus(layerId, null);
      return 'over-budget';
    }
    const pinLease = this.deps.pin?.(layerId);
    try {
      const result = await this.deps.rasterize(layer, document);
      return result === 'published' ? 'ready' : result;
    } catch (error) {
      this.deps.setStatus(layerId, 'error');
      this.deps.reportError(layerId, error);
      return 'error';
    } finally {
      pinLease?.release();
      if (reservation?.status === 'ok') {
        reservation.lease.release();
      }
    }
  }

  dispose(): void {
    this.disposed = true;
    // Queued requests wake holding a slot, as a release hands one over, and find the controller disposed.
    for (const wake of this.waiting.splice(0)) {
      this.rasterizing += 1;
      wake();
    }
    this.scratch?.resize(0, 0);
    this.effectScratch?.resize(0, 0);
    this.scratch = null;
    this.effectScratch = null;
  }
}
