import type { CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { TransformOptions } from '@workbench/canvas-engine/engineStores';
import type { WarpKernelFilter } from '@workbench/canvas-engine/render/warp/warpKernel';
import type { LayerTransform } from '@workbench/canvas-engine/transform/transformMath';
import type { Rect } from '@workbench/canvas-engine/types';

import { detachControlDerivation } from '@workbench/canvas-engine/document/controlDerivation';
import { isMaskLayer } from '@workbench/canvas-engine/document/sources';
import { hasSpatialAdjustments, isPositionDependentAdjustments } from '@workbench/canvas-engine/render/adjustments';

/** How a warped session lands. */
export interface WarpBakePlan {
  readonly kind: 'warp';
  /** `document` bakes the layer matrix too (identity transform after); `layer` keeps the session's transform. */
  readonly space: 'document' | 'layer';
  readonly filter: WarpKernelFilter;
  /** A mask keeps its mask contract with new coverage; everything else becomes a paint source. */
  readonly result: 'paint' | 'mask';
  /** A position-dependent or spatial stack is baked before the warp and leaves the contract. */
  readonly bakesAdjustments: boolean;
  readonly detachesOriginal: boolean;
  /** The layer loses an editable source (text, shape, gradient). */
  readonly rasterizes: boolean;
  /** Undo needs the before-pixels: the before-contract's own source cannot rebuild them (paint, masks). */
  readonly undoKeepsPixels: boolean;
}

export type TransformBakePlan =
  /** One structural transform patch. */
  | { readonly kind: 'patch' }
  /** The layer matrix baked into document space with Canvas2D, synchronously. */
  | { readonly kind: 'paint' }
  /** The paint bake run asynchronously: through the resample adapter (`resampleMode`), or for an exact adjustment bake. */
  | {
      readonly kind: 'resample';
      readonly resampleMode: TransformOptions['resampleMode'] | null;
      readonly bakesAdjustments: boolean;
    }
  | WarpBakePlan;

export interface TransformBakeOptions {
  readonly warped: boolean;
  readonly smoothing: boolean;
  readonly resampleMode: TransformOptions['resampleMode'];
  readonly canResample: boolean;
}

/** Control maps and masks always warp bilinearly. */
export const warpHonoursSmoothing = (layer: CanvasLayerContract): boolean => layer.type === 'raster';

/** The kernel a smoothed warp samples with: the backend's Hamming and Lanczos do not exist for a warp. */
export const smoothedWarpFilter = (resampleMode: TransformOptions['resampleMode']): WarpKernelFilter =>
  resampleMode === 'bilinear' ? 'bilinear' : 'bicubic';

/** The kernel Apply samples a warped `layer` with. */
export const warpBakeFilter = (
  layer: CanvasLayerContract,
  options: Pick<TransformBakeOptions, 'resampleMode' | 'smoothing'>
): WarpKernelFilter =>
  options.smoothing && warpHonoursSmoothing(layer) ? smoothedWarpFilter(options.resampleMode) : 'bilinear';

/** Which Apply a session takes, by layer source and whether the session warps. Vector layers never warp. */
export const planTransformBake = (layer: CanvasLayerContract, options: TransformBakeOptions): TransformBakePlan => {
  if (layer.type === 'vector') {
    return { kind: 'patch' };
  }
  if (isMaskLayer(layer)) {
    return options.warped
      ? {
          bakesAdjustments: false,
          detachesOriginal: false,
          filter: warpBakeFilter(layer, options),
          kind: 'warp',
          rasterizes: false,
          result: 'mask',
          space: 'layer',
          undoKeepsPixels: true,
        }
      : { kind: 'patch' };
  }
  const { source } = layer;
  const pixels = source.type === 'paint' || source.type === 'image';
  const bakesAdjustments =
    layer.type === 'raster' &&
    (isPositionDependentAdjustments(layer.adjustments) || hasSpatialAdjustments(layer.adjustments));
  if (options.warped) {
    return {
      bakesAdjustments,
      detachesOriginal: layer.type === 'control' && layer.original !== undefined,
      filter: warpBakeFilter(layer, options),
      kind: 'warp',
      rasterizes: !pixels,
      result: 'paint',
      space: source.type === 'image' ? 'layer' : 'document',
      undoKeepsPixels: source.type === 'paint',
    };
  }
  if (options.smoothing && options.canResample && pixels) {
    return { bakesAdjustments, kind: 'resample', resampleMode: options.resampleMode };
  }
  if (source.type !== 'paint') {
    return { kind: 'patch' };
  }
  return bakesAdjustments ? { bakesAdjustments, kind: 'resample', resampleMode: null } : { kind: 'paint' };
};

/** Whether Apply would turn the layer's editable source into pixels; the Properties form says so before Apply. */
export const willTransformApplyRasterize = (layer: CanvasLayerContract, warped: boolean): boolean => {
  const plan = planTransformBake(layer, { canResample: false, resampleMode: 'bilinear', smoothing: false, warped });
  return plan.kind === 'warp' && plan.rasterizes;
};

/** The layer after a warp bake places its pixels at `rect` (destination space of `plan.space`). */
export const warpBakeContract = (
  layer: CanvasLayerContract,
  plan: WarpBakePlan,
  transform: LayerTransform,
  rect: Rect
): CanvasLayerContract => {
  const offset = { x: rect.x, y: rect.y };
  const kept: LayerTransform =
    plan.space === 'layer' ? { ...transform } : { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 };
  if (isMaskLayer(layer)) {
    return { ...layer, mask: { ...layer.mask, bitmap: null, offset }, transform: kept };
  }
  if (layer.type === 'vector') {
    return layer;
  }
  let next: CanvasLayerContract = { ...layer, source: { bitmap: null, offset, type: 'paint' }, transform: kept };
  if (next.type === 'raster' && plan.bakesAdjustments) {
    delete next.adjustments;
  }
  if (next.type === 'control' && plan.detachesOriginal) {
    next = detachControlDerivation(next);
  }
  return next;
};
