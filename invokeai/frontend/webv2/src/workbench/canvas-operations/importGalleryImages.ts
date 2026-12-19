import type { GalleryImage } from '@features/gallery';
import type {
  CanvasDocumentContractV3,
  CanvasLayerConfigPatch,
  CanvasNodeContract,
  CanvasNodeInsertion,
  CanvasLayerStackKind,
  CanvasDocumentCapability,
  CanvasLayerCapability,
  LayerStackKind,
} from '@workbench/canvas-engine/api';
import type {
  CanvasControlAdapterContract,
  CanvasControlDetectionContract,
  CanvasControlLayerContract,
  CanvasImageRef,
  CanvasLayerContract,
  ControlType,
} from '@workbench/canvas-engine/contracts';
import type { Rect } from '@workbench/canvas-engine/types';
import type { CanvasProjectMutation } from '@workbench/canvasProjectMutations';
import type { CanvasRecallPlan, CanvasRecallTarget } from '@workbench/image-actions/canvasRecall';
import type { Project } from '@workbench/projectContracts';
import type { LiveCanvasEngines } from '@workbench/projects/projectAssets';
import type { RestorePointEngine } from '@workbench/widgets/canvas/canvasRestorePoints';

import { galleryImageUrls } from '@features/gallery/utility';
import {
  calculateNewSize,
  getGenerationDimensions,
  isArchitectureDescribed,
  normalizeGenerateWidgetValues,
} from '@features/generation/settings';
import { getArchitectureCapabilitiesSnapshot } from '@features/models/architecturesStore';
import { createItemId } from '@platform/browser/randomUuid';
import { mapWithConcurrency } from '@platform/core/concurrency';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  registerAccountOwnedResource,
  type AccountScope,
} from '@platform/state/accountLifecycle';
import {
  advanceMaskFillColors,
  captureInsertionAnchor,
  createControlLayer,
  getDocumentLeaves,
  isHideableLayer,
  isNodeHidden,
  nextControlLayerName,
  nextMaskFillColor,
  withDetectedMap,
} from '@workbench/canvas-engine/api';
import { hasPendingCanvasResults } from '@workbench/canvasStagingView';
import {
  createEmptyPaintLayer,
  createInpaintMaskFromImage,
  createLayerId,
  createRegionalGuidanceFromImage,
  createRegionalGuidanceLayerWithRefImage,
  DEFAULT_INPAINT_MASK_FILL,
  nextControlTypeLayerName,
  nextInpaintMaskName,
  nextRegionalGuidanceName,
} from '@workbench/widgets/layers/layerOps';
import { getSelectedModelBase } from '@workbench/widgets/layers/selectedModel';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { nextLayerName } from '@workbench/workbenchState';

import { uploadCanvasImage } from './backend/canvasImages';
import { getCanvasEngine, isBlankCanvasDocument } from './engineRegistry';

/** Keep the legacy raster renderer out of Canvas startup and current-record recall. */
export const prepareLegacyCanvasMetadata = async (
  metadata: Record<string, unknown>,
  owner: AccountScope,
  isCurrent?: () => boolean
) => (await import('./legacyCanvasMetadata')).convertLegacyCanvasMetadata(metadata, owner, isCurrent);

export type GalleryCanvasImportDestination =
  | 'raster'
  | 'control'
  | 'inpaint-mask'
  | 'regional-guidance'
  | 'regional-reference'
  | 'control-resized';

export type ImportGalleryImagesResult =
  | { status: 'imported'; layerIds: string[]; failedImageNames: string[] }
  | { status: 'blocked' | 'capabilities-unavailable' | 'empty' | 'stale-document' | 'stale-project' };

interface BuildLayerContext {
  bbox: Project['canvas']['document']['bbox'];
  existingLayers: readonly CanvasLayerContract[];
  modelBase: string | null;
  colorOffset: number;
  paletteLayers: readonly CanvasLayerContract[];
}

type LayerImage = CanvasImageRef | GalleryImage;

const activeImports = new Set<string>();

registerAccountOwnedResource({
  clear: () => {
    activeImports.clear();
  },
  name: 'canvas-gallery-imports',
});

const imageRef = (image: LayerImage): CanvasImageRef => ({
  height: image.height,
  imageName: image.imageName,
  width: image.width,
});

const isGeneratedImage = (image: LayerImage): image is GalleryImage => 'imageUrl' in image;

const withBboxOrigin = <T extends CanvasLayerContract>(layer: T, bbox: BuildLayerContext['bbox']): T => ({
  ...layer,
  transform: { ...layer.transform, x: bbox.x, y: bbox.y },
});

const buildLayer = (
  image: LayerImage,
  destination: GalleryCanvasImportDestination,
  context: BuildLayerContext
): CanvasLayerContract => {
  const id = createLayerId();
  const names = context.existingLayers.map((layer) => layer.name);
  const ref = imageRef(image);

  switch (destination) {
    case 'raster':
      return withBboxOrigin(
        { ...createEmptyPaintLayer(nextLayerName(names), id), source: { image: ref, type: 'image' } },
        context.bbox
      );
    case 'control':
    case 'control-resized':
      return withBboxOrigin(
        createControlLayer({
          base: context.modelBase,
          id,
          name: nextControlLayerName(names),
          source: { image: ref, type: 'image' },
        }),
        context.bbox
      );
    case 'inpaint-mask':
      return createInpaintMaskFromImage({
        fill: {
          ...DEFAULT_INPAINT_MASK_FILL,
          color: nextMaskFillColor('inpaint_mask', context.colorOffset, context.paletteLayers),
        },
        id,
        image: ref,
        name: nextInpaintMaskName(names),
        rect: context.bbox,
      });
    case 'regional-guidance': {
      return createRegionalGuidanceFromImage({
        fill: {
          color: nextMaskFillColor('regional_guidance', context.colorOffset, context.paletteLayers),
          style: 'solid',
        },
        id,
        image: ref,
        name: nextRegionalGuidanceName(names),
        rect: context.bbox,
      });
    }
    case 'regional-reference': {
      const layer = createRegionalGuidanceLayerWithRefImage(
        nextRegionalGuidanceName(names),
        nextMaskFillColor('regional_guidance', context.colorOffset, context.paletteLayers),
        context.modelBase,
        id
      );
      const referenceImage = layer.referenceImages[0];
      if (!referenceImage) {
        throw new Error('Regional reference factory did not create a reference image');
      }
      if (!isGeneratedImage(image)) {
        throw new Error('Regional reference imports require a gallery image');
      }
      return {
        ...layer,
        referenceImages: [{ ...referenceImage, config: { ...referenceImage.config, image } }],
      };
    }
  }
};

const buildLayers = (
  images: readonly LayerImage[],
  destination: GalleryCanvasImportDestination,
  project: Project
): CanvasLayerContract[] => {
  const layers: CanvasLayerContract[] = [];
  const modelBase = getSelectedModelBase(project);
  const paletteLayers = getDocumentLeaves(project.canvas.document);
  for (const image of images) {
    layers.push(
      buildLayer(image, destination, {
        bbox: project.canvas.document.bbox,
        colorOffset: layers.length,
        existingLayers: [...paletteLayers, ...layers],
        paletteLayers,
        modelBase,
      })
    );
  }
  return layers;
};

type ResizeResult =
  | { status: 'fulfilled'; image: LayerImage }
  | { status: 'rejected'; imageName: string; reason: unknown };

const resizeImages = async (
  images: readonly GalleryImage[],
  project: Project,
  fetchImage: typeof fetch,
  uploadImage: typeof uploadCanvasImage,
  signal: AbortSignal
): Promise<{ images: LayerImage[]; failedImageNames: string[] }> => {
  const generateValues = normalizeGenerateWidgetValues(getProjectWidgetValues(project, 'generate'));
  const dimensions = getGenerationDimensions(generateValues?.model);
  const results = await mapWithConcurrency(images, 4, async (image): Promise<ResizeResult> => {
    try {
      // Derived from the name, never the caller's cached URL: a URL saved at another origin is a cross-origin fetch.
      const response = await fetchImage(galleryImageUrls.full(image.imageName), { signal });

      signal.throwIfAborted();
      if (!response.ok) {
        throw new Error(`Failed to fetch ${image.imageName}: ${response.status} ${response.statusText}`);
      }
      const blob = await response.blob();

      signal.throwIfAborted();
      const resizeTo = calculateNewSize(
        image.width / image.height,
        dimensions.optimal ** 2,
        dimensions.grid,
        dimensions.max
      );
      const uploaded = await uploadImage(blob, {
        fileName: image.imageName,
        imageCategory: 'other',
        isIntermediate: false,
        resizeTo,
        signal,
      });

      signal.throwIfAborted();
      return { image: uploaded, status: 'fulfilled' };
    } catch (reason) {
      return { imageName: image.imageName, reason, status: 'rejected' };
    }
  });
  const successful = results.filter(
    (result): result is Extract<ResizeResult, { status: 'fulfilled' }> => result.status === 'fulfilled'
  );
  const failed = results.filter(
    (result): result is Extract<ResizeResult, { status: 'rejected' }> => result.status === 'rejected'
  );
  if (successful.length === 0 && failed.length > 0) {
    throw new AggregateError(
      failed.map((result) => result.reason),
      `Failed to resize ${String(failed.length)} gallery image${failed.length === 1 ? '' : 's'}`
    );
  }
  return {
    failedImageNames: failed.map((result) => result.imageName),
    images: successful.map((result) => result.image),
  };
};

export type GalleryImportEngine = {
  readonly projectId: string;
  readonly document: Pick<CanvasDocumentCapability, 'captureInsertionAnchor'>;
  readonly layers: CanvasLayerCapability;
};

export const importGalleryImagesToCanvas = async (options: {
  applyCanvasMutation: (projectId: string, mutation: CanvasProjectMutation) => boolean | void;
  destination: GalleryCanvasImportDestination;
  engine: GalleryImportEngine | null;
  getProject: (projectId: string) => Project | null;
  isActiveProject: (projectId: string) => boolean;
  images: readonly GalleryImage[];
  project: Project;
  fetchImage?: typeof fetch;
  uploadImage?: typeof uploadCanvasImage;
}): Promise<ImportGalleryImagesResult> => {
  const owner = captureAccountScope();
  const {
    applyCanvasMutation,
    destination,
    engine,
    fetchImage = globalThis.fetch,
    getProject,
    images,
    isActiveProject,
    project,
    uploadImage = uploadCanvasImage,
  } = options;
  if (images.length === 0) {
    return { status: 'empty' };
  }
  const importKey = `${owner.epoch}:${project.id}`;

  if (activeImports.has(importKey)) {
    return { status: 'blocked' };
  }
  activeImports.add(importKey);

  try {
    const capturedDocument = project.canvas.document;
    const matchingProjectEngine = engine !== null && engine.projectId === project.id ? engine : null;
    if (matchingProjectEngine && isActiveProject(project.id) && !matchingProjectEngine.layers.canCommitStructural()) {
      return { status: 'blocked' };
    }

    let layerImages: readonly LayerImage[] = images;
    let failedImageNames: string[] = [];
    if (destination === 'control-resized') {
      // Refuse resize uploads without policy for the selected architecture: fallback size/grid would persist an
      // incorrectly sized asset that cannot be re-derived later.
      const targetModel = normalizeGenerateWidgetValues(getProjectWidgetValues(project, 'generate'))?.model;
      if (
        getArchitectureCapabilitiesSnapshot().revision === 0 ||
        (targetModel !== undefined && !isArchitectureDescribed(targetModel))
      ) {
        return { status: 'capabilities-unavailable' };
      }

      const resized = await resizeImages(images, project, fetchImage, uploadImage, owner.signal);

      assertAccountScopeCurrent(owner);
      layerImages = resized.images;
      failedImageNames = resized.failedImageNames;
    }

    const layers = buildLayers(layerImages, destination, project);
    const previousSelectedLayerId = capturedDocument.selectedLayerId;
    const anchorFor = (stack: LayerStackKind) =>
      matchingProjectEngine
        ? matchingProjectEngine.document.captureInsertionAnchor(stack, null)
        : captureInsertionAnchor(capturedDocument.stacks, {
            aboveId: null,
            editRevision: project.canvas.documentRevision,
            projectId: project.id,
            stack,
          });
    const forward: CanvasProjectMutation = {
      add: [...new Set(layers.map((layer) => layer.type))].map((stack) => ({
        anchor: anchorFor(stack),
        nodes: layers.filter((layer) => layer.type === stack),
      })),
      enabledUpdates: [],
      selectedLayerId: layers.at(-1)?.id ?? previousSelectedLayerId,
      type: 'applyCanvasLayerStackMutation',
    };
    const inverse: CanvasProjectMutation = {
      enabledUpdates: [],
      removeIds: layers.map((layer) => layer.id),
      selectedLayerId: previousSelectedLayerId,
      type: 'applyCanvasLayerStackMutation',
    };

    const latestProject = getProject(project.id);

    assertAccountScopeCurrent(owner);
    if (!latestProject) {
      return { status: 'stale-project' };
    }
    if (latestProject.canvas.document !== capturedDocument) {
      return { status: 'stale-document' };
    }

    if (matchingProjectEngine && isActiveProject(project.id)) {
      const committed = matchingProjectEngine.layers.commitStructural('Import gallery images', forward, inverse);
      if (committed.status !== 'committed') {
        return { status: 'blocked' };
      }
    } else if (applyCanvasMutation(project.id, forward) === false) {
      // Without a live canvas session, import through ingestion; `false` means the project refused the layers.
      return { status: 'blocked' };
    }
    const layerKind = layers[0]?.type;
    if (layerKind === 'inpaint_mask' || layerKind === 'regional_guidance') {
      advanceMaskFillColors(layerKind, layers.length);
    }
    return { failedImageNames, layerIds: layers.map((layer) => layer.id), status: 'imported' };
  } finally {
    activeImports.delete(importKey);
  }
};

export interface CanvasLayerRecallPlacement {
  readonly image: CanvasImageRef;
  readonly x: number;
  readonly y: number;
  /** The layer's name; the next default name for its kind when null. */
  readonly name: string | null;
}

/** A resolved control layer: `image` is its source, or with `detected` the original its map was detected from. */
export interface CanvasLayerRecallControl extends CanvasLayerRecallPlacement {
  readonly scaleX: number;
  readonly scaleY: number;
  readonly adapter: CanvasControlAdapterContract;
  readonly detected: {
    readonly controlType: ControlType;
    readonly detection: CanvasControlDetectionContract;
    readonly map: { readonly image: CanvasImageRef; readonly rect: Rect };
    /** The type's display name, which names the layer as the Properties panel does when `name` is null. */
    readonly typeLabel: string;
  } | null;
}

/** Layers an external request places on the canvas; each list runs bottom to top, its last entry ending topmost. */
export interface CanvasLayerRecallRequest {
  readonly mode: 'append' | 'replace';
  readonly bbox: { x: number; y: number; width: number; height: number } | null;
  readonly raster: readonly (CanvasLayerRecallPlacement & { readonly scaleX: number; readonly scaleY: number })[];
  readonly regionalGuidance: readonly (CanvasLayerRecallPlacement & {
    readonly positivePrompt: string | null;
    readonly negativePrompt: string | null;
    /** `#rrggbb`; null takes the next rotation color. An explicit color leaves the rotation where it was. */
    readonly fillColor: string | null;
  })[];
  readonly inpaintMasks: readonly CanvasLayerRecallPlacement[];
  readonly control: readonly CanvasLayerRecallControl[];
  /**
   * Layers an append removes in the same undo step as its additions; ids absent from the canvas are skipped. A listed
   * group goes with its children. Ignored by a replace, which clears everything.
   */
  readonly removeLayerIds: readonly string[];
  /** Changes an append makes to layers already on the canvas, in the same undo step; absent ids are skipped. */
  readonly updateLayers: readonly CanvasLayerRecallUpdate[];
}

/** Null fields stay as they are. */
export interface CanvasLayerRecallUpdate {
  readonly id: string;
  /** Overlay layers and overlay groups only; raster layers and raster groups cannot be hidden. */
  readonly isHidden: boolean | null;
  readonly isEnabled: boolean | null;
  /** Regional guidance only, as are the negative prompt and color; an empty prompt clears it. */
  readonly positivePrompt: string | null;
  readonly negativePrompt: string | null;
  /** `#rrggbb`. */
  readonly fillColor: string | null;
}

export type CanvasLayerRecallOutcome =
  /**
   * `restorePointId` keeps the replaced canvas (null when it was blank or for an append). `bboxRefused`: the layers
   * landed but the canvas refused the requested frame, which stays as it was. `layersRemoved` counts the distinct
   * requested ids that were on the canvas. `layersUpdated` counts the updates whose layer was on the canvas and now
   * holds the requested values; `layersMissing` lists the others' ids in request order.
   */
  | {
      status: 'applied';
      layerIds: string[];
      layersRemoved: number;
      layersUpdated: number;
      layersMissing: string[];
      restorePointId: string | null;
      bboxRefused: boolean;
    }
  /** An operation holds the document, so nothing changed. */
  | { status: 'editing-locked' }
  /** A layer to remove, or a region whose prompt or color to change, is locked; nothing changed. */
  | { status: 'layers-locked' }
  /** An update asks a layer for a change its type does not have (a prompt on a raster layer); nothing changed. */
  | { status: 'layer-type-mismatch' }
  /** The canvas refused the layers or the frame (limits, contention); nothing changed. */
  | { status: 'refused' }
  /** The latest strokes could not be saved, so replacing would lose them; nothing changed. */
  | { status: 'unsaved' }
  /** The project closed or stopped being active before the canvas changed. */
  | { status: 'gone' }
  /** An append needs this Workbench's canvas engine, whose history holds its Undo; none was available. */
  | { status: 'canvas-unavailable' };

export type CanvasLayerRecallCommitted = (committed: {
  layerIds: string[];
  layersRemoved: number;
  layersUpdated: number;
  layersMissing: string[];
  restorePointId: string | null;
}) => void;

const RECALL_STACKS = ['raster', 'regional_guidance', 'inpaint_mask', 'control'] as const;

/** Builds the request's layers against `document`'s names and mask colors, in request order. */
const buildRecallLayers = (request: CanvasLayerRecallRequest, document: CanvasDocumentContractV3) => {
  const paletteLayers = getDocumentLeaves(document);
  const layers: CanvasLayerContract[] = [];
  const context = (placement: CanvasLayerRecallPlacement, colorOffset: number): BuildLayerContext => ({
    bbox: { height: placement.image.height, width: placement.image.width, x: placement.x, y: placement.y },
    colorOffset,
    existingLayers: [...paletteLayers, ...layers],
    modelBase: null,
    paletteLayers,
  });
  for (const entry of request.raster) {
    const layer = buildLayer(entry.image, 'raster', context(entry, 0));
    layers.push({
      ...layer,
      name: entry.name ?? layer.name,
      transform: { rotation: 0, scaleX: entry.scaleX, scaleY: entry.scaleY, x: entry.x, y: entry.y },
    });
  }
  let rotatedRegions = 0;
  for (const entry of request.regionalGuidance) {
    const layer = buildLayer(entry.image, 'regional-guidance', context(entry, rotatedRegions));
    if (entry.fillColor === null) {
      rotatedRegions += 1;
    }
    layers.push(
      layer.type === 'regional_guidance'
        ? {
            ...layer,
            mask:
              entry.fillColor === null
                ? layer.mask
                : { ...layer.mask, fill: { ...layer.mask.fill, color: entry.fillColor } },
            name: entry.name ?? layer.name,
            negativePrompt: entry.negativePrompt,
            positivePrompt: entry.positivePrompt,
          }
        : layer
    );
  }
  request.inpaintMasks.forEach((entry, index) => {
    const layer = buildLayer(entry.image, 'inpaint-mask', context(entry, index));
    layers.push({ ...layer, name: entry.name ?? layer.name });
  });
  for (const entry of request.control) {
    const built = buildLayer(entry.image, 'control', context(entry, 0));
    if (built.type !== 'control') {
      throw new Error('A recalled control layer was not built as one');
    }
    const layer: CanvasControlLayerContract = {
      ...built,
      adapter: structuredClone(entry.adapter),
      transform: { rotation: 0, scaleX: entry.scaleX, scaleY: entry.scaleY, x: entry.x, y: entry.y },
    };
    const { detected } = entry;
    if (!detected) {
      layers.push({ ...layer, name: entry.name ?? layer.name });
      continue;
    }
    // The same layer a hand-made detection leaves: the image as its original, the map as its pixels.
    const typed = withDetectedMap(
      { ...layer, controlType: detected.controlType },
      structuredClone(detected.map),
      structuredClone(detected.detection)
    );
    if (!typed) {
      throw new Error('A recalled control map has no original to derive from');
    }
    const names = [...paletteLayers, ...layers].map((existing) => existing.name);
    layers.push({ ...typed, name: entry.name ?? nextControlTypeLayerName(detected.typeLabel, names) });
  }
  return layers;
};

/** Stacks list topmost first, so the request's bottom-to-top lists land reversed. */
const topFirst = (layers: readonly CanvasLayerContract[], stack: (typeof RECALL_STACKS)[number]) =>
  layers.filter((layer) => layer.type === stack).reverse();

/** Advances each mask rotation past the colors `request` took from it; explicit region colors took none. */
const advanceRecalledMaskColors = (request: CanvasLayerRecallRequest): void => {
  const counts = {
    inpaint_mask: request.inpaintMasks.length,
    regional_guidance: request.regionalGuidance.filter((entry) => entry.fillColor === null).length,
  };
  for (const kind of ['inpaint_mask', 'regional_guidance'] as const) {
    if (counts[kind] > 0) {
      advanceMaskFillColors(kind, counts[kind]);
    }
  }
};

/** The fresh canvas a replacing recall leaves: `blank` with the frame and layers; new masks supersede its empty one. */
const composeRecallDocument = (
  blank: CanvasDocumentContractV3,
  request: CanvasLayerRecallRequest,
  bbox: CanvasDocumentContractV3['bbox']
): { document: CanvasDocumentContractV3; layers: CanvasLayerContract[] } => {
  const base: CanvasDocumentContractV3 =
    request.inpaintMasks.length > 0 ? { ...blank, stacks: { ...blank.stacks, inpaint_mask: [] } } : blank;
  const layers = buildRecallLayers(request, base);
  const stacks = { ...base.stacks };
  for (const stack of RECALL_STACKS) {
    stacks[stack] = [...topFirst(layers, stack), ...stacks[stack]];
  }
  return {
    document: { ...base, bbox, selectedLayerId: layers.at(-1)?.id ?? base.selectedLayerId, stacks },
    layers,
  };
};

type RecallEngine = NonNullable<ReturnType<typeof getCanvasEngine>>;

type RecallRemoval =
  | { status: 'none' }
  | { status: 'locked' }
  | { status: 'refused' }
  | {
      status: 'prepared';
      count: number;
      removeIds: string[];
      restore: CanvasNodeInsertion[];
      selectionAfter: string | null;
    };

/**
 * The requested ids still on the canvas, prepared as one removal that restores them in place on undo. An engine
 * without a document no longer holds this project, so its removal is refused.
 */
const prepareRecallRemoval = (request: CanvasLayerRecallRequest, engine: RecallEngine): RecallRemoval => {
  if (request.removeLayerIds.length === 0) {
    return { status: 'none' };
  }
  const model = engine.document.model();
  if (!model) {
    return { status: 'refused' };
  }
  const ids = [...new Set(request.removeLayerIds)].filter((id) => model.getEntry(id) !== null);
  if (ids.length === 0) {
    return { status: 'none' };
  }
  const prepared = model.prepare({ ids, type: 'remove' });
  if (prepared.status === 'locked') {
    return { status: 'locked' };
  }
  if (prepared.status !== 'prepared') {
    return { status: 'refused' };
  }
  const { forward, inverse, selectionAfter } = prepared.edit;
  if (forward.type !== 'removeCanvasLayers' || inverse.type !== 'applyCanvasLayerStackMutation') {
    return { status: 'refused' };
  }
  return {
    count: ids.length,
    removeIds: [...forward.ids],
    restore: [...(inverse.add ?? [])],
    selectionAfter,
    status: 'prepared',
  };
};

type RecallUpdates =
  | { status: 'locked' }
  | { status: 'mismatch' }
  | { status: 'refused' }
  | {
      status: 'prepared';
      updated: number;
      missing: string[];
      forward: RecallValueChanges;
      inverse: RecallValueChanges;
    };

interface RecallValueChanges {
  configUpdates: { id: string; config: CanvasLayerConfigPatch }[];
  enabledUpdates: { id: string; isEnabled: boolean }[];
  hiddenUpdates: { id: string; isHidden: boolean }[];
}

const hasValueChanges = (changes: RecallValueChanges): boolean =>
  changes.configUpdates.length > 0 || changes.enabledUpdates.length > 0 || changes.hiddenUpdates.length > 0;

/**
 * The request's updates as value changes and their inverse. A layer gone from the canvas, or leaving it with a removed
 * group, is missing. A change the layer's type lacks, or a prompt or color on a locked region, refuses the whole
 * request; flags are organizational and change on locked layers too.
 */
const prepareRecallUpdates = (
  request: CanvasLayerRecallRequest,
  engine: RecallEngine,
  removedIds: readonly string[]
): RecallUpdates => {
  const forward: RecallValueChanges = { configUpdates: [], enabledUpdates: [], hiddenUpdates: [] };
  const inverse: RecallValueChanges = { configUpdates: [], enabledUpdates: [], hiddenUpdates: [] };
  if (request.updateLayers.length === 0) {
    return { forward, inverse, missing: [], status: 'prepared', updated: 0 };
  }
  const model = engine.document.model();
  if (!model) {
    return { status: 'refused' };
  }
  const removed = new Set(removedIds);
  const missing: string[] = [];
  for (const update of request.updateLayers) {
    const entry = model.getEntry(update.id);
    if (!entry || removed.has(update.id) || entry.path.some((ancestorId) => removed.has(ancestorId))) {
      missing.push(update.id);
      continue;
    }
    const { node } = entry;
    const regionChange = update.positivePrompt !== null || update.negativePrompt !== null || update.fillColor !== null;
    if (regionChange) {
      if (node.type !== 'regional_guidance') {
        return { status: 'mismatch' };
      }
      if (node.isLocked || entry.ancestorsLocked) {
        return { status: 'locked' };
      }
    }
    if (update.isHidden !== null && !(node.type === 'group' ? entry.stack !== 'raster' : isHideableLayer(node))) {
      return { status: 'mismatch' };
    }
    if (node.type === 'regional_guidance') {
      const config: Extract<CanvasLayerConfigPatch, { layerType: 'regional_guidance' }> = {
        layerType: 'regional_guidance',
      };
      const before: typeof config = { layerType: 'regional_guidance' };
      for (const key of ['positivePrompt', 'negativePrompt'] as const) {
        const requested = update[key];
        const next = requested === '' ? null : requested;
        if (requested !== null && next !== node[key]) {
          config[key] = next;
          before[key] = node[key];
        }
      }
      if (update.fillColor !== null && update.fillColor !== node.mask.fill.color) {
        config.mask = { fill: { ...node.mask.fill, color: update.fillColor } };
        before.mask = { fill: node.mask.fill };
      }
      if (Object.keys(config).length > 1) {
        forward.configUpdates.push({ config, id: node.id });
        inverse.configUpdates.push({ config: before, id: node.id });
      }
    }
    if (update.isEnabled !== null && update.isEnabled !== node.isEnabled) {
      forward.enabledUpdates.push({ id: node.id, isEnabled: update.isEnabled });
      inverse.enabledUpdates.push({ id: node.id, isEnabled: node.isEnabled });
    }
    if (update.isHidden !== null && update.isHidden !== isNodeHidden(node)) {
      forward.hiddenUpdates.push({ id: node.id, isHidden: update.isHidden });
      inverse.hiddenUpdates.push({ id: node.id, isHidden: isNodeHidden(node) });
    }
  }
  return { forward, inverse, missing, status: 'prepared', updated: request.updateLayers.length - missing.length };
};

const appendRecallLayers = (
  request: CanvasLayerRecallRequest,
  project: Project,
  engine: RecallEngine,
  labels: { layers: string; bbox: string },
  onCommitted: CanvasLayerRecallCommitted | undefined
): CanvasLayerRecallOutcome => {
  const document = project.canvas.document;
  const removal = prepareRecallRemoval(request, engine);
  if (removal.status === 'locked') {
    return { status: 'layers-locked' };
  }
  if (removal.status === 'refused') {
    return { status: 'refused' };
  }
  const removed = removal.status === 'prepared' ? removal : null;
  const layersRemoved = removed?.count ?? 0;
  const updates = prepareRecallUpdates(request, engine, removed?.removeIds ?? []);
  if (updates.status === 'locked') {
    return { status: 'layers-locked' };
  }
  if (updates.status === 'mismatch') {
    return { status: 'layer-type-mismatch' };
  }
  if (updates.status === 'refused') {
    return { status: 'refused' };
  }
  const counts = { layersMissing: updates.missing, layersRemoved, layersUpdated: updates.updated };
  const layers = buildRecallLayers(request, document);
  const layerIds = layers.map((layer) => layer.id);
  const commit = (label: string, forward: CanvasProjectMutation, inverse: CanvasProjectMutation): boolean =>
    engine.layers.commitStructural(label, forward, inverse).status === 'committed';
  const changesLayers = layers.length > 0 || removed !== null || hasValueChanges(updates.forward);
  if (changesLayers) {
    // One undo step: the new layers land at their stacks' tops, the removed ones leave and the updated ones change in
    // the same mutation; undo restores the removed layers at their original places, reverts the updated values, then
    // drops the new ones.
    const forward: CanvasProjectMutation = {
      add: RECALL_STACKS.filter((stack) => layers.some((layer) => layer.type === stack)).map((stack) => ({
        anchor: engine.document.captureInsertionAnchor(stack, null),
        nodes: topFirst(layers, stack),
      })),
      ...updates.forward,
      ...(removed ? { removeIds: removed.removeIds } : {}),
      selectedLayerId: layers.at(-1)?.id ?? (removed ? removed.selectionAfter : document.selectedLayerId),
      type: 'applyCanvasLayerStackMutation',
    };
    const inverse: CanvasProjectMutation = {
      ...(removed ? { add: removed.restore } : {}),
      ...updates.inverse,
      removeIds: layerIds,
      selectedLayerId: document.selectedLayerId,
      type: 'applyCanvasLayerStackMutation',
    };
    if (!commit(labels.layers, forward, inverse)) {
      return { status: 'refused' };
    }
    onCommitted?.({ layerIds, ...counts, restorePointId: null });
    advanceRecalledMaskColors(request);
  }
  // A separate undo step: no mutation carries both a stack edit and the frame. It follows the layers so a refused
  // layer commit (limits) leaves the frame untouched as well.
  if (
    request.bbox &&
    !commit(labels.bbox, { bbox: request.bbox, type: 'setCanvasBbox' }, { bbox: document.bbox, type: 'setCanvasBbox' })
  ) {
    // Layer changes already on the canvas stay applied; only a request that changed nothing is refused.
    return changesLayers
      ? { bboxRefused: true, layerIds, ...counts, restorePointId: null, status: 'applied' }
      : { status: 'refused' };
  }
  return { bboxRefused: false, layerIds, ...counts, restorePointId: null, status: 'applied' };
};

const roundBbox = (bbox: NonNullable<CanvasLayerRecallRequest['bbox']>): CanvasDocumentContractV3['bbox'] => ({
  height: Math.max(1, Math.round(bbox.height)),
  width: Math.max(1, Math.round(bbox.width)),
  x: Math.round(bbox.x),
  y: Math.round(bbox.y),
});

/** Replacing the document now would discard work the engine holds unfinished (see `holdsUnfinishedEdit`). */
const holdsDocument = (engine: RecallEngine | null | undefined): boolean =>
  !!engine && engine.document.holdsUnfinishedEdit();

/** The document swap without a mounted canvas: the project owns its document, and nothing paints to flush. */
export const createProjectDocumentEngine = (
  apply: (mutation: CanvasProjectMutation) => boolean
): RestorePointEngine => ({
  document: {
    replaceDocument: (document) => apply({ document, type: 'replaceCanvasDocument' }),
    restoreSnapshot: (snapshotId, keepCurrentAs) =>
      apply({ snapshotId, type: 'restoreCanvasSnapshot', ...(keepCurrentAs ? { keepCurrentAs } : {}) }),
  },
  lifecycle: { flushPendingUploads: () => Promise.resolve() },
});

/**
 * Places an external request's layers through the canvas's own commits: an append is one undo step (plus one for the
 * frame), a replace is a Clear canvas into the new layers, behind the same restore point and stopping the same runs.
 * Only `owner`'s engine is used: another Workbench's released engine for the same project writes to that Workbench.
 * An append needs that engine, whose history keeps its Undo; a replace, undone from its restore point, does not.
 */
export const commitCanvasLayerRecall = async (options: {
  request: CanvasLayerRecallRequest;
  projectId: string;
  owner: LiveCanvasEngines;
  getProject: (projectId: string) => Project | null;
  isActiveProject: (projectId: string) => boolean;
  applyCanvasMutation: (projectId: string, mutation: CanvasProjectMutation) => boolean;
  cancelQueueItem: (projectId: string, queueItemId: string) => void;
  labels: { layers: string; bbox: string; restorePoint: string };
  /** Called once the layers are on the canvas, so a caller can tell a later failure from one that changed nothing. */
  onCommitted?: CanvasLayerRecallCommitted;
}): Promise<CanvasLayerRecallOutcome> => {
  const { applyCanvasMutation, getProject, isActiveProject, labels, onCommitted, owner, projectId, request } = options;
  // Restore points belong to the Canvas chunk; loaded before reading anything, so the checks below stay synchronous.
  const restorePoints =
    request.mode === 'replace' ? await import('@workbench/widgets/canvas/canvasRestorePoints') : null;
  const liveProject = (): Project | null => (isActiveProject(projectId) ? getProject(projectId) : null);
  const apply = (mutation: CanvasProjectMutation): boolean => applyCanvasMutation(projectId, mutation);
  const project = liveProject();
  if (!project) {
    return { status: 'gone' };
  }
  const engine = getCanvasEngine(projectId, owner) ?? null;
  if (engine && (engine.interaction.get('documentEditingLocked') || !engine.layers.canCommitStructural())) {
    return { status: 'editing-locked' };
  }
  if (!restorePoints) {
    // An append: only the engine's history can undo it; a replace keeps its restore point instead.
    return engine
      ? appendRecallLayers(request, project, engine, labels, onCommitted)
      : { status: 'canvas-unavailable' };
  }
  if (request.updateLayers.length > 0) {
    // A replace leaves no layer to update; the server refuses this combination before it reaches a tab.
    return { status: 'refused' };
  }
  if (holdsDocument(engine)) {
    return { status: 'editing-locked' };
  }
  // The engine that owns the document is the one the swap goes through; a canvas mounted or closed meanwhile is not.
  const sameEngine = (): boolean => (getCanvasEngine(projectId, owner) ?? null) === engine;
  const { clearCanvasWithRestorePoint, getInFlightCanvasItems } = restorePoints;

  let layers: CanvasLayerContract[] = [];
  const outcome = await clearCanvasWithRestorePoint({
    cancelQueueItem: (queueItemId) => options.cancelQueueItem(projectId, queueItemId),
    compose: (blank) => {
      const current = liveProject()?.canvas.document.bbox ?? blank.bbox;
      const composed = composeRecallDocument(blank, request, request.bbox ? roundBbox(request.bbox) : current);
      layers = composed.layers;
      return composed.document;
    },
    name: labels.restorePoint,
    ports: {
      apply,
      createId: () => createItemId('restore-point'),
      engine: () => (liveProject() ? (engine ?? createProjectDocumentEngine(apply)) : null),
      isBlank: () => {
        const current = liveProject();
        return (
          !!current &&
          current.canvas.stagingArea.pendingImages.length === 0 &&
          isBlankCanvasDocument(current.canvas.document)
        );
      },
      lockReason: () => (holdsDocument(engine) ? 'editing' : null),
      now: () => new Date().toISOString(),
    },
    // Read after the paint barrier, before the restore point and the stopped runs: a draft opened meanwhile refuses.
    readTarget: () => {
      const current = liveProject();
      if (!current || !sameEngine() || holdsDocument(engine)) {
        return null;
      }
      return {
        document: current.canvas.document,
        stop: getInFlightCanvasItems(current.canvas, current.queue.items).map((item) => item.id),
      };
    },
  });
  switch (outcome.status) {
    case 'cleared':
      onCommitted?.({
        layerIds: layers.map((layer) => layer.id),
        layersMissing: [],
        layersRemoved: 0,
        layersUpdated: 0,
        restorePointId: outcome.restorePointId,
      });
      advanceRecalledMaskColors(request);
      return {
        bboxRefused: false,
        layerIds: layers.map((layer) => layer.id),
        layersMissing: [],
        layersRemoved: 0,
        layersUpdated: 0,
        restorePointId: outcome.restorePointId,
        status: 'applied',
      };
    case 'failed':
      return { status: 'refused' };
    case 'unsaved':
      return { status: 'unsaved' };
    case 'gone':
      return holdsDocument(engine) ? { status: 'editing-locked' } : { status: 'gone' };
  }
};

/** Commit synchronously only to the captured project/document. Preserve replaced work in the existing restore-point UI. */
export const commitCanvasRecall = ({
  plan,
  target,
  expectedDocument,
  append = false,
  restorePointName,
}: {
  plan: CanvasRecallPlan;
  target: CanvasRecallTarget;
  expectedDocument: CanvasDocumentContractV3;
  append?: boolean;
  restorePointName: string;
}): boolean => {
  const project = target.getProject();
  if (!project || project.id !== target.projectId || project.canvas.document !== expectedDocument) {
    plan.problems.push('canvas-changed');
    return false;
  }
  const engine = getCanvasEngine(target.projectId, target.liveEngines);
  if (engine?.interaction.get('documentEditingLocked')) {
    plan.problems.push('canvas-busy');
    return false;
  }
  let applied = false;
  if (plan.document) {
    const document = structuredClone(plan.document);
    if (plan.fitControlsToFrame) {
      const frame = project.canvas.document.bbox;
      for (const control of document.stacks.control) {
        if (control.type === 'control' && control.source.type === 'image') {
          control.transform = {
            x: frame.x,
            y: frame.y,
            rotation: 0,
            scaleX: frame.width / control.source.image.width,
            scaleY: frame.height / control.source.image.height,
          };
        }
      }
    }
    // Fresh ids avoid collisions in partial/append recalls and old engine caches on wholesale replacement.
    const remappedIds = new Map<string, string>();
    const remap = (nodes: CanvasNodeContract[]): void => {
      for (const node of nodes) {
        const newId = createItemId('recalled-layer');
        remappedIds.set(node.id, newId);
        node.id = newId;
        if (node.type === 'group') {
          remap(node.children);
        }
      }
    };
    Object.values(document.stacks).forEach(remap);
    document.selectedLayerId = remappedIds.get(document.selectedLayerId ?? '') ?? null;
    if (hasPendingCanvasResults(project.canvas, project.queue.items)) {
      plan.partial = true;
      plan.problems.push('canvas-pending-results');
    }
    if (plan.controlsOnly && !append && !plan.partial) {
      document.stacks = { ...project.canvas.document.stacks, control: document.stacks.control };
      document.width = project.canvas.document.width;
      document.height = project.canvas.document.height;
      document.bbox = project.canvas.document.bbox;
      document.background = project.canvas.document.background;
      document.selectedLayerId = project.canvas.document.selectedLayerId;
    }
    if (append || plan.partial) {
      const add: CanvasNodeInsertion[] = Object.entries(document.stacks).map(([stack, nodes]) => ({
        nodes,
        anchor: {
          projectId: target.projectId,
          stack: stack as CanvasLayerStackKind,
          parentPath: [],
          beforeId: null,
          afterId: null,
          capturedEditRevision: engine?.document.getEditRevision() ?? 0,
        },
      }));
      const forward: CanvasProjectMutation = { type: 'applyCanvasLayerStackMutation', add, enabledUpdates: [] };
      const inverse: CanvasProjectMutation = {
        type: 'applyCanvasLayerStackMutation',
        removeIds: add.flatMap((insertion) => insertion.nodes.map((node) => node.id)),
        enabledUpdates: [],
        selectedLayerId: expectedDocument.selectedLayerId,
      };
      const hasAdditions = add.some((insertion) => insertion.nodes.length > 0);
      applied =
        hasAdditions &&
        (engine
          ? engine.layers.commitStructural(restorePointName, forward, inverse).status === 'committed'
          : target.commands.canvas.apply(target.projectId, forward));
      if (hasAdditions && !applied) {
        plan.problems.push('canvas-limit');
      }
    } else if (holdsDocument(engine)) {
      // Replacing the document would discard the open draft, transform or floating selection.
      plan.problems.push('canvas-busy');
    } else {
      const snapshotId = createItemId('canvas-recall');
      target.commands.canvas.apply(target.projectId, {
        type: 'saveCanvasSnapshot',
        id: snapshotId,
        name: restorePointName,
        createdAt: new Date().toISOString(),
      });
      applied = engine
        ? engine.document.replaceDocument(document)
        : target.commands.canvas.apply(target.projectId, { type: 'replaceCanvasDocument', document });
      if (!applied) {
        target.commands.canvas.apply(target.projectId, { type: 'deleteCanvasSnapshot', snapshotId });
        plan.problems.push('canvas-busy');
      }
    }
  }
  if (Object.keys(plan.settings).length > 0) {
    target.commands.widgets.patchValues('canvas', plan.settings, target.projectId);
    applied = true;
  }
  return applied;
};
