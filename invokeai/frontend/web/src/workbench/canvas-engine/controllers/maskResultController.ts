import type { CommitMaskImageResult, CommitMaskImageResultOptions } from '@workbench/canvas-engine/capabilities';

import { getDocumentLayer, getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import {
  advanceMaskFillColors,
  createInpaintMaskFromImage,
  createRegionalGuidanceFromImage,
  DEFAULT_INPAINT_MASK_FILL,
  nextInpaintMaskName,
  nextMaskFillColor,
  nextNumberedName,
  nextRegionalGuidanceName,
} from '@workbench/canvas-engine/document/layerFactories';
import { collectHistoryMediaRefs, HISTORY_ENTRY_OVERHEAD_BYTES } from '@workbench/canvas-engine/history/history';

import type { CanvasMutationContext } from './mutationContext';

import { addLayersStep, guardedResultRefusal, layerEditRefusal, removeLayersStep } from './editSteps';

export type {
  CommitMaskImageResult,
  CommitMaskImageResultOptions,
  MaskImageResultTarget,
} from '@workbench/canvas-engine/capabilities';

export interface MaskResultControllerOptions {
  readonly ctx: Pick<
    CanvasMutationContext,
    | 'applyStep'
    | 'begin'
    | 'canEdit'
    | 'captureInsertionAnchor'
    | 'createLayerId'
    | 'getDocument'
    | 'installPrepared'
    | 'isGestureActive'
    | 'isGuardCurrent'
    | 'preparePixels'
    | 'reserveRaster'
  >;
}

/** "face" → "Face 1", numbered against the names already taken. */
const maskNameFrom = (label: string | undefined, fallback: string, names: readonly string[]): string => {
  const prefix = label?.trim();
  return prefix ? nextNumberedName(`${prefix.charAt(0).toUpperCase()}${prefix.slice(1)}`, names) : fallback;
};

/** Converts a guarded object-selection result into structural mask layers. */
export class MaskResultController {
  constructor(private readonly options: MaskResultControllerOptions) {}

  commit(options: CommitMaskImageResultOptions, owner?: symbol): Promise<CommitMaskImageResult> {
    const o = this.options;
    if (!o.ctx.canEdit(owner)) {
      return Promise.resolve({ status: 'busy' });
    }
    if (options.signal?.aborted) {
      return Promise.resolve({ status: 'aborted' });
    }
    const document = o.ctx.getDocument();
    if (!document) {
      return Promise.resolve({ status: 'missing' });
    }
    const liveLayer = getDocumentLayer(document, options.guard.layerId);
    if (!liveLayer) {
      return Promise.resolve({ status: 'missing' });
    }
    if (liveLayer.isLocked) {
      return Promise.resolve({ status: 'locked' });
    }
    if (liveLayer.type !== 'raster' && liveLayer.type !== 'control') {
      return Promise.resolve({ status: 'unsupported' });
    }
    if (o.ctx.isGestureActive()) {
      return Promise.resolve({ status: 'busy' });
    }
    if (!o.ctx.isGuardCurrent(options.guard)) {
      return Promise.resolve({ status: 'stale' });
    }
    if (options.signal?.aborted) {
      return Promise.resolve({ status: 'aborted' });
    }
    const layers = getDocumentLeaves(document);
    const names = layers.map((layer) => layer.name);
    const added = options.images.map(({ image, name, rect }, index) => {
      const id = o.ctx.createLayerId();
      const layer =
        options.target === 'inpaint_mask'
          ? createInpaintMaskFromImage({
              fill: { ...DEFAULT_INPAINT_MASK_FILL, color: nextMaskFillColor('inpaint_mask', index, layers) },
              id,
              image,
              name: maskNameFrom(name, nextInpaintMaskName(names), names),
              rect,
            })
          : createRegionalGuidanceFromImage({
              fill: { color: nextMaskFillColor('regional_guidance', index, layers), style: 'solid' },
              id,
              image,
              name: maskNameFrom(name, nextRegionalGuidanceName(names), names),
              rect,
            });
      names.push(layer.name);
      return layer;
    });
    const layerId = added[0]!.id;
    const selectedLayerId = document.selectedLayerId;
    const anchor = o.ctx.captureInsertionAnchor(options.target, liveLayer.id);
    const txn = o.ctx.begin({ historyBytes: HISTORY_ENTRY_OVERHEAD_BYTES, owner });
    if (!('publish' in txn)) {
      return Promise.resolve({ status: layerEditRefusal(txn.status) });
    }
    try {
      const add = () => addLayersStep(added, anchor, selectedLayerId);
      const single =
        options.target === 'inpaint_mask' ? 'Create inpaint mask from object' : 'Create region from object';
      const several =
        options.target === 'inpaint_mask' ? 'Create inpaint masks from objects' : 'Create regions from objects';
      const result = txn.publish(added.length === 1 ? single : several, add(), {
        bytes: HISTORY_ENTRY_OVERHEAD_BYTES,
        heldAssetRefs: collectHistoryMediaRefs(...added),
        redo: () => o.ctx.applyStep(add()),
        undo: () =>
          o.ctx.applyStep(
            removeLayersStep(
              added.map(({ id }) => id),
              selectedLayerId
            )
          ),
      });
      if (result.status === 'committed') {
        advanceMaskFillColors(options.target, added.length);
        return Promise.resolve({ layerId, status: 'committed' });
      }
      return Promise.resolve({ status: guardedResultRefusal(result) });
    } finally {
      txn.end();
    }
  }

  dispose(): void {}
}
