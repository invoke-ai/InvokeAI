import type { RunUtilityGraphOptions, UtilityGraphResult } from '@features/queue/utility';
import type { AdjustmentRefusal } from '@workbench/canvas-engine/api';
import type { CanvasImageRef } from '@workbench/canvas-engine/contracts';
import type { ExportBakedLayerBlobResult, LayerExportGuard } from '@workbench/canvas-engine/engine';
import type { Rect } from '@workbench/canvas-engine/types';
import type { SamSessionErrorCode } from '@workbench/canvas-operations/operationTypes';
import type { SamInput, SamModel } from '@workbench/canvas-operations/samGraph';

import { UtilityQueueError } from '@features/queue/utility';
import { buildSamGraph, documentToExportLocalSamInput, isSamInputValid } from '@workbench/canvas-operations/samGraph';

/** One detected object: its mask image cut to the painted area, and where it sits in the document. */
export interface SelectedObject {
  image: CanvasImageRef;
  rect: Rect;
  label: string | null;
}

export interface SelectObjectReadyResult {
  status: 'ready';
  image: CanvasImageRef;
  rect: Rect;
  guard: LayerExportGuard;
  /** Detect mode only: the objects the union `image` is made of. */
  objects?: readonly SelectedObject[];
}

export type SelectObjectRunResult =
  | SelectObjectReadyResult
  | {
      status: 'aborted' | 'missing' | 'disabled' | 'unsupported' | 'empty' | 'not-ready' | 'unreadable' | 'over-budget';
    }
  | AdjustmentRefusal
  | { status: 'invalid-input' }
  | { status: 'nothing-found' }
  | { status: 'dimension-mismatch'; message: string }
  | { status: 'failed'; message: string; code: SamSessionErrorCode };

export interface SelectObjectRunnerDeps {
  exportSource(): Promise<ExportBakedLayerBlobResult>;
  uploadIntermediate(blob: Blob, signal?: AbortSignal): Promise<{ height: number; imageName: string; width: number }>;
  runGraph(
    options: Pick<RunUtilityGraphOptions, 'graph' | 'outputNodeId' | 'resultNodeIds' | 'signal'>
  ): Promise<Pick<UtilityGraphResult, 'height' | 'imageName' | 'results' | 'width'>>;
}

const isAbortError = (error: unknown): boolean => error instanceof Error && error.name === 'AbortError';
const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

export interface SelectObjectPreparedSource {
  guard: LayerExportGuard;
  imageName: string;
  height: number;
  rect: Rect;
  width: number;
}

export type PrepareSelectObjectSourceResult =
  | { status: 'ready'; source: SelectObjectPreparedSource }
  | Exclude<SelectObjectRunResult, SelectObjectReadyResult>;

export const prepareSelectObjectSource = async (
  deps: Pick<SelectObjectRunnerDeps, 'exportSource' | 'uploadIntermediate'>,
  signal?: AbortSignal,
  onPhase?: (phase: 'uploading') => void
): Promise<PrepareSelectObjectSourceResult> => {
  if (signal?.aborted) {
    return { status: 'aborted' };
  }
  let exported: ExportBakedLayerBlobResult;
  try {
    exported = await deps.exportSource();
    if (signal?.aborted) {
      return { status: 'aborted' };
    }
    if (exported.status !== 'ok') {
      return exported;
    }
  } catch (error) {
    if (signal?.aborted || isAbortError(error)) {
      return { status: 'aborted' };
    }
    return { code: 'unknown', message: errorMessage(error), status: 'failed' };
  }

  try {
    onPhase?.('uploading');
    const uploaded = await deps.uploadIntermediate(exported.blob, signal);
    if (signal?.aborted) {
      return { status: 'aborted' };
    }
    if (!hasExactDimensions(uploaded, exported.rect)) {
      return {
        message: `Uploaded Select Object source dimensions ${String(uploaded.width)}x${String(uploaded.height)} do not match ${exported.rect.width}x${exported.rect.height}.`,
        status: 'dimension-mismatch',
      };
    }
    return {
      source: {
        guard: exported.guard,
        height: uploaded.height,
        imageName: uploaded.imageName,
        rect: exported.rect,
        width: uploaded.width,
      },
      status: 'ready',
    };
  } catch (error) {
    if (signal?.aborted || isAbortError(error)) {
      return { status: 'aborted' };
    }
    return { code: 'upload', message: errorMessage(error), status: 'failed' };
  }
};

export interface ProcessSelectObjectSourceOptions {
  source: SelectObjectPreparedSource;
  input: SamInput;
  model: SamModel;
  invert: boolean;
  applyPolygonRefinement: boolean;
  signal?: AbortSignal;
  runGraph: SelectObjectRunnerDeps['runGraph'];
  onPhase?: (phase: 'processing-sam') => void;
}

const hasExactDimensions = (
  value: { height: number; width: number },
  expected: { height: number; width: number }
): boolean =>
  Number.isFinite(value.width) &&
  Number.isInteger(value.width) &&
  value.width > 0 &&
  Number.isFinite(value.height) &&
  Number.isInteger(value.height) &&
  value.height > 0 &&
  value.width === expected.width &&
  value.height === expected.height;

/**
 * The `crop_masks` result as document-space objects, or null when any part of it is wrong: a partial set of masks is
 * never returned.
 */
const parseSelectedObjects = (result: unknown, source: Rect): SelectedObject[] | null => {
  const output = result as { bounding_boxes?: unknown; collection?: unknown } | null | undefined;
  const images = output?.collection;
  const boxes = output?.bounding_boxes;
  if (!Array.isArray(images) || !Array.isArray(boxes) || images.length !== boxes.length) {
    return null;
  }
  const objects: SelectedObject[] = [];
  for (const [index, box] of boxes.entries()) {
    const imageName = (images[index] as { image_name?: unknown } | null)?.image_name;
    const { label, x_max, x_min, y_max, y_min } = (box ?? {}) as Record<string, unknown>;
    if (
      typeof imageName !== 'string' ||
      !imageName ||
      !(label === undefined || label === null || typeof label === 'string') ||
      !Number.isInteger(x_min) ||
      !Number.isInteger(y_min) ||
      !Number.isInteger(x_max) ||
      !Number.isInteger(y_max)
    ) {
      return null;
    }
    const [left, top, right, bottom] = [x_min, y_min, x_max, y_max] as number[] as [number, number, number, number];
    if (left < 0 || top < 0 || right <= left || bottom <= top || right > source.width || bottom > source.height) {
      return null;
    }
    const width = right - left;
    const height = bottom - top;
    objects.push({
      image: { height, imageName, width },
      label: label ?? null,
      rect: { height, width, x: source.x + left, y: source.y + top },
    });
  }
  return objects;
};

export const processSelectObjectSource = async (
  options: ProcessSelectObjectSourceOptions
): Promise<SelectObjectRunResult> => {
  if (options.signal?.aborted) {
    return { status: 'aborted' };
  }
  try {
    if (!hasExactDimensions(options.source, options.source.rect)) {
      return {
        message: `Uploaded Select Object source dimensions ${String(options.source.width)}x${String(options.source.height)} do not match ${options.source.rect.width}x${options.source.rect.height}.`,
        status: 'dimension-mismatch',
      };
    }
    const input = documentToExportLocalSamInput(options.input, options.source.rect);
    if (!isSamInputValid(input)) {
      return { status: 'invalid-input' };
    }
    const built = buildSamGraph({
      applyPolygonRefinement: options.applyPolygonRefinement,
      imageName: options.source.imageName,
      input,
      invert: options.invert,
      model: options.model,
    });
    options.onPhase?.('processing-sam');
    const output = await options.runGraph({
      graph: built.graph,
      outputNodeId: built.outputNodeId,
      ...(built.resultNodeIds ? { resultNodeIds: built.resultNodeIds } : {}),
      signal: options.signal,
    });
    if (options.signal?.aborted) {
      return { status: 'aborted' };
    }
    if (!hasExactDimensions(output, options.source.rect)) {
      return {
        message: `SAM output dimensions ${String(output.width)}x${String(output.height)} do not match ${options.source.rect.width}x${options.source.rect.height}.`,
        status: 'dimension-mismatch',
      };
    }
    let objects: SelectedObject[] | undefined;
    if (built.resultNodeIds) {
      const parsed = parseSelectedObjects(output.results?.[built.resultNodeIds[0]!], options.source.rect);
      if (!parsed) {
        return { code: 'no-output', message: 'The detected objects came back malformed.', status: 'failed' };
      }
      if (parsed.length === 0) {
        return { status: 'nothing-found' };
      }
      objects = parsed;
    }
    return {
      guard: options.source.guard,
      image: {
        height: output.height,
        imageName: output.imageName,
        width: output.width,
      },
      ...(objects ? { objects } : {}),
      rect: options.source.rect,
      status: 'ready',
    };
  } catch (error) {
    if (options.signal?.aborted || isAbortError(error)) {
      return { status: 'aborted' };
    }
    const code: SamSessionErrorCode =
      error instanceof UtilityQueueError
        ? error.reason === 'no-output'
          ? 'no-output'
          : error.reason === 'reconcile'
            ? 'reconcile'
            : 'queue'
        : 'queue';
    return { code, message: errorMessage(error), status: 'failed' };
  }
};
