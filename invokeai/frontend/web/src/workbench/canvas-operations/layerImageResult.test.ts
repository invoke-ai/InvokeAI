import type { CanvasRasterLayerContractV2 } from '@workbench/canvas-engine/contracts';
import type { LayerExportGuard } from '@workbench/canvas-engine/engine';

import { describe, expect, it, vi } from 'vitest';

import { prepareSelectObjectSource, processSelectObjectSource } from './layerImageResult';

const rect = { height: 12, width: 16, x: -5, y: 7 };
const layer: CanvasRasterLayerContractV2 = {
  blendMode: 'normal',
  id: 'source',
  isEnabled: true,
  isLocked: false,
  name: 'Source',
  opacity: 1,
  source: { fill: '#fff', height: 12, kind: 'rect', stroke: null, strokeWidth: 0, type: 'shape', width: 16 },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: -5, y: 7 },
  type: 'raster',
};
const guard = {
  cacheVersion: 1,
  documentGeneration: 1,
  layer,
  layerId: layer.id,
  projectId: 'p1',
} satisfies LayerExportGuard;

describe('Select Object image processing', () => {
  it('carries exact upload dimensions into the prepared source', async () => {
    await expect(
      prepareSelectObjectSource({
        exportSource: () => Promise.resolve({ blob: new Blob(), guard, rect, status: 'ok' }),
        uploadIntermediate: () => Promise.resolve({ height: 12, imageName: 'source.png', width: 16 }),
      })
    ).resolves.toEqual({
      source: { guard, height: 12, imageName: 'source.png', rect, width: 16 },
      status: 'ready',
    });
  });

  it.each([
    { height: 12, width: 15 },
    { height: 12.5, width: 16 },
    { height: 0, width: 16 },
    { height: Number.NaN, width: 16 },
  ])('rejects upload dimensions that do not exactly match the bbox: $width x $height', async (dimensions) => {
    await expect(
      prepareSelectObjectSource({
        exportSource: () => Promise.resolve({ blob: new Blob(), guard, rect, status: 'ok' }),
        uploadIntermediate: () => Promise.resolve({ ...dimensions, imageName: 'source.png' }),
      })
    ).resolves.toMatchObject({ status: 'dimension-mismatch' });
  });

  it('rejects a visual input made empty by export-local conversion before enqueue', async () => {
    const runGraph = vi.fn();
    await expect(
      processSelectObjectSource({
        applyPolygonRefinement: false,
        input: {
          bbox: null,
          excludePoints: [],
          includePoints: [{ x: 100, y: 100 }],
          type: 'visual',
        },
        invert: false,
        model: 'segment-anything-2-large',
        runGraph,
        source: { guard, height: 12, imageName: 'source.png', rect, width: 16 },
      })
    ).resolves.toEqual({ status: 'invalid-input' });
    expect(runGraph).not.toHaveBeenCalled();
  });

  it('rejects a prepared source whose threaded upload dimensions no longer match its bbox', async () => {
    const runGraph = vi.fn();
    await expect(
      processSelectObjectSource({
        applyPolygonRefinement: false,
        input: { prompt: 'cat', type: 'prompt' },
        invert: false,
        model: 'segment-anything-2-large',
        runGraph,
        source: { guard, height: 12, imageName: 'source.png', rect, width: 15 },
      })
    ).resolves.toMatchObject({ status: 'dimension-mismatch' });
    expect(runGraph).not.toHaveBeenCalled();
  });

  it.each([
    { height: 12, width: 15 },
    { height: 11.5, width: 16 },
    { height: Number.POSITIVE_INFINITY, width: 16 },
  ])('rejects mismatched SAM ImageOutput metadata without returning a stretchable preview', async (dimensions) => {
    await expect(
      processSelectObjectSource({
        applyPolygonRefinement: false,
        input: { prompt: 'cat', type: 'prompt' },
        invert: false,
        model: 'segment-anything-2-large',
        runGraph: () => Promise.resolve({ ...dimensions, imageName: 'mask.png', origin: 'test' }),
        source: { guard, height: 12, imageName: 'source.png', rect, width: 16 },
      })
    ).resolves.toMatchObject({ status: 'dimension-mismatch' });
  });
});

describe('Select Object detected objects', () => {
  const source = { guard, height: 12, imageName: 'source.png', rect, width: 16 };
  const input = {
    detector: {
      base: 'any',
      hash: 'h',
      key: 'k',
      labels: ['face'],
      name: 'Faces',
      type: 'object_detector' as const,
    },
    labels: ['face'],
    outline: false,
    scoreThreshold: 0.4,
    text: '',
    type: 'detect' as const,
  };
  const box = { label: 'face', score: 0.9, x_max: 16, x_min: 2, y_max: 12, y_min: 3 };
  const process = (objects: unknown) =>
    processSelectObjectSource({
      applyPolygonRefinement: false,
      input,
      invert: false,
      model: 'segment-anything-2-large',
      runGraph: ({ resultNodeIds }) =>
        Promise.resolve({
          height: 12,
          imageName: 'union.png',
          results: resultNodeIds?.includes('sam-objects') ? { 'sam-objects': objects } : {},
          width: 16,
        }),
      source,
    });

  it('places each object in document space', async () => {
    await expect(process({ bounding_boxes: [box], collection: [{ image_name: 'one.png' }] })).resolves.toMatchObject({
      objects: [
        {
          image: { height: 9, imageName: 'one.png', width: 14 },
          label: 'face',
          rect: { height: 9, width: 14, x: -3, y: 10 },
        },
      ],
      status: 'ready',
    });
  });

  it('reports nothing found for empty lists', async () => {
    await expect(process({ bounding_boxes: [], collection: [] })).resolves.toEqual({ status: 'nothing-found' });
  });

  const good = { image_name: 'one.png' };
  it.each<[string, unknown]>([
    ['no result', undefined],
    ['no lists', {}],
    ['unaligned lists', { bounding_boxes: [box, box], collection: [good] }],
    ['a missing image name', { bounding_boxes: [box, box], collection: [good, {}] }],
    ['a non-string label', { bounding_boxes: [{ ...box, label: 3 }], collection: [good] }],
    ['a fractional box', { bounding_boxes: [{ ...box, x_min: 2.5 }], collection: [good] }],
    ['an empty box', { bounding_boxes: [{ ...box, x_max: 2 }], collection: [good] }],
    ['a box left of the source', { bounding_boxes: [{ ...box, x_min: -1 }], collection: [good] }],
    ['a box right of the source', { bounding_boxes: [{ ...box, x_max: 17 }], collection: [good] }],
    ['a box below the source', { bounding_boxes: [{ ...box, y_max: 13 }], collection: [good] }],
    ['one bad box among good ones', { bounding_boxes: [box, null], collection: [good, good] }],
  ])('fails on %s instead of returning some of the objects', async (_name, objects) => {
    await expect(process(objects)).resolves.toMatchObject({ code: 'no-output', status: 'failed' });
  });
});
