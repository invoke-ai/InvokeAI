import type {
  LayerExportGuard,
  ReplaceSelectionFromImageResult,
  SelectLayerPixelsOp,
  SelectLayerPixelsResult,
} from '@workbench/canvas-engine/capabilities';
import type { CanvasDocumentContractV3, CanvasImageRef } from '@workbench/canvas-engine/contracts';
import type { DecodeImageResult } from '@workbench/canvas-engine/controllers/rasterController';
import type { CanvasEditConcurrency } from '@workbench/canvas-engine/editConcurrency';
import type { LayerUnreadable } from '@workbench/canvas-engine/layerExportGuards';
import type { AdjustmentRefusal } from '@workbench/canvas-engine/render/exactAdjustments';
import type { RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { SelectionState } from '@workbench/canvas-engine/selection/selectionState';
import type { Rect } from '@workbench/canvas-engine/types';

import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';

type BakedLayerPixels =
  | { status: 'ok'; surface: RasterSurface; rect: Rect; guard: LayerExportGuard; release(): void }
  | { status: 'missing' | 'disabled' | 'unsupported' | 'empty' | 'not-ready' | 'over-budget' }
  | LayerUnreadable
  | AdjustmentRefusal;

export interface SelectionImageControllerOptions {
  readonly concurrency: CanvasEditConcurrency;
  readonly getDocument: () => CanvasDocumentContractV3 | null;
  readonly decodeImage: (
    image: CanvasImageRef,
    options: {
      signal?: AbortSignal;
      isCurrent?: () => boolean;
      scaleToImage?: boolean;
      validateDecoded?: (width: number, height: number) => void;
    }
  ) => Promise<DecodeImageResult>;
  readonly exportBaked: (layerId: string) => Promise<BakedLayerPixels>;
  readonly isGuardCurrent: (guard: LayerExportGuard) => boolean;
  readonly selection: SelectionState;
}

interface PixelsRequest {
  readonly op: SelectLayerPixelsOp;
  /** The selection revision the request applies to; null once a later replace or disposal retires it. */
  revision: number | null;
}

const failedResult = (error: unknown): { status: 'failed'; message: string } => ({
  message: error instanceof Error ? error.message : String(error),
  status: 'failed',
});

/** Loads guarded application results and layer coverage into the transient selection mask. */
export class SelectionImageController {
  private readonly pending = new Set<PixelsRequest>();
  private latest: Promise<unknown> | null = null;

  constructor(private readonly options: SelectionImageControllerOptions) {}

  async replace(
    guard: LayerExportGuard,
    image: CanvasImageRef,
    rect: Rect,
    signal?: AbortSignal,
    owner?: symbol
  ): Promise<ReplaceSelectionFromImageResult> {
    const permit = this.options.concurrency.capturePermit(owner);
    if (!permit) {
      return { status: 'busy' };
    }
    if (signal?.aborted) {
      return { status: 'aborted' };
    }
    try {
      const decoded = await this.options.decodeImage(image, {
        isCurrent: () => this.options.concurrency.isPermitCurrent(permit),
        signal,
      });
      if (decoded.status !== 'ok') {
        return { status: decoded.status === 'aborted' ? 'aborted' : 'busy' };
      }
      const pixels = decoded.surface;
      const document = this.options.getDocument();
      if (!document) {
        return { status: 'missing' };
      }
      const layer = getDocumentLayer(document, guard.layerId);
      if (!layer) {
        return { status: 'missing' };
      }
      if (layer.isLocked) {
        return { status: 'locked' };
      }
      if (layer.type !== 'raster' && layer.type !== 'control') {
        return { status: 'unsupported' };
      }
      if (!this.options.concurrency.isPermitCurrent(permit) || this.options.concurrency.isGestureActive()) {
        return { status: 'busy' };
      }
      if (!this.options.isGuardCurrent(guard)) {
        return { status: 'stale' };
      }
      if (signal?.aborted) {
        return { status: 'aborted' };
      }
      this.options.selection.replaceMask({ rect: { ...rect }, surface: pixels });
      return { status: 'selected' };
    } catch (error) {
      if (signal?.aborted || (error instanceof Error && error.name === 'AbortError')) {
        return { status: 'aborted' };
      }
      return failedResult(error);
    }
  }

  fromLayer(layerId: string, op: SelectLayerPixelsOp): Promise<SelectLayerPixelsResult> {
    const { concurrency, selection } = this.options;
    if (!concurrency.capturePermit()) {
      return Promise.resolve({ status: 'busy' });
    }
    if (op === 'replace') {
      this.retirePending();
    }
    const request: PixelsRequest = { op, revision: selection.revision() };
    // Live requests export one at a time, so waiting costs no raster memory. A retired export still running cannot
    // land and frees its pixels on return, so a new request does not wait for it.
    const earlier = [...this.pending].some(({ revision }) => revision === request.revision) ? this.latest : null;
    this.pending.add(request);
    const result = this.applyLayer(layerId, request, earlier)
      .catch(failedResult)
      .finally(() => this.pending.delete(request));
    this.latest = result;
    return result;
  }

  private async applyLayer(
    layerId: string,
    request: PixelsRequest,
    earlier: Promise<unknown> | null
  ): Promise<SelectLayerPixelsResult> {
    const { concurrency, exportBaked, isGuardCurrent, selection } = this.options;
    // Any selection change other than Select pixels retires a pending request, Add and Subtract included: the user
    // made it after asking, so landing late would bring back what they just deselected or alter what they selected.
    const isRetired = (): boolean => request.revision !== selection.revision();
    if (earlier) {
      await earlier;
      if (isRetired()) {
        return { status: 'superseded' };
      }
    }
    // The permit fences the pixels read below; a lock that came and went while waiting touched none of them.
    const permit = concurrency.capturePermit();
    if (!permit) {
      return { status: 'busy' };
    }
    const baked = await exportBaked(layerId).catch(failedResult);
    try {
      if (isRetired()) {
        return { status: 'superseded' };
      }
      if (baked.status !== 'ok') {
        if (baked.status === 'unreadable' || baked.status === 'adjustment-refused' || baked.status === 'failed') {
          return baked;
        }
        return { status: baked.status === 'disabled' ? 'not-ready' : baked.status };
      }
      if (!concurrency.isPermitCurrent(permit) || concurrency.isGestureActive()) {
        return { status: 'busy' };
      }
      if (!isGuardCurrent(baked.guard)) {
        return { status: 'not-ready' };
      }
      const requestedAgainst = request.revision;
      const outcome = selection.applyMask({ rect: baked.rect, surface: baked.surface }, request.op);
      this.carryPendingPast(requestedAgainst);
      return { status: outcome === 'applied' ? 'selected' : outcome };
    } finally {
      if (baked.status === 'ok') {
        baked.release();
      }
    }
  }

  /** An applied request is what the requests after it build on, not a change that retires them. */
  private carryPendingPast(previous: number | null): void {
    const revision = this.options.selection.revision();
    for (const later of this.pending) {
      if (later.revision === previous) {
        later.revision = revision;
      }
    }
  }

  private retirePending(): void {
    for (const request of this.pending) {
      request.revision = null;
    }
  }

  dispose(): void {
    this.retirePending();
    this.pending.clear();
    this.latest = null;
  }
}
