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

  it('queues the BiRefNet graph at the front, ignoring a leftover invert, and leaves Segment Anything on the normal queue', async () => {
    const runGraph = vi.fn((_options: object) =>
      Promise.resolve({ height: 12, imageName: 'cut.png', origin: 'test', width: 16 })
    );
    const source = { guard, height: 12, imageName: 'source.png', rect, width: 16 };

    await expect(
      processSelectObjectSource({
        applyPolygonRefinement: false,
        input: {
          model: { base: 'any', hash: 'h1', key: 'bg-1', name: 'BiRefNet General', type: 'birefnet' as const },
          type: 'automatic',
        },
        invert: true,
        model: 'segment-anything-2-large',
        runGraph,
        source,
      })
    ).resolves.toMatchObject({ image: { imageName: 'cut.png' }, status: 'ready' });
    expect(runGraph).toHaveBeenCalledWith(expect.objectContaining({ outputNodeId: 'birefnet-output', prepend: true }));

    runGraph.mockClear();
    await processSelectObjectSource({
      applyPolygonRefinement: false,
      input: { prompt: 'cat', type: 'prompt' },
      invert: false,
      model: 'segment-anything-2-large',
      runGraph,
      source,
    });
    expect(runGraph.mock.calls[0]?.[0]).not.toHaveProperty('prepend');
  });

  it('runs a SAM 3 model through the SAM 3 node on the normal queue', async () => {
    const runGraph = vi.fn((_options: object) =>
      Promise.resolve({ height: 12, imageName: 'cut.png', origin: 'test', width: 16 })
    );
    const model = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'SAM 3', type: 'sam3' as const };

    await processSelectObjectSource({
      applyPolygonRefinement: true,
      input: { prompt: 'dog', type: 'prompt' },
      invert: false,
      model,
      runGraph,
      source: { guard, height: 12, imageName: 'source.png', rect, width: 16 },
    });

    const options = runGraph.mock.calls[0]?.[0] as { graph: { nodes: Record<string, unknown> } };
    expect(options).not.toHaveProperty('prepend');
    expect(options.graph.nodes['sam-segment']).toMatchObject({ model, prompt: 'dog', type: 'sam3_segment' });
  });

  it('reports a mask that matched nothing like any other result: no empty-result state exists, for SAM 1/2 or SAM 3', async () => {
    // The graph's output is an image the size of the layer (fully transparent, or fully kept when inverted);
    // the frontend has no way to tell, so a prompt that finds nothing yields a ready, blank preview.
    const runGraph = vi.fn((_options: object) =>
      Promise.resolve({ height: 12, imageName: 'blank.png', origin: 'test', width: 16 })
    );
    const source = { guard, height: 12, imageName: 'source.png', rect, width: 16 };
    const sam3 = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'SAM 3', type: 'sam3' as const };

    for (const model of ['segment-anything-2-large', sam3] as const) {
      await expect(
        processSelectObjectSource({
          applyPolygonRefinement: false,
          input: { prompt: 'zebra', type: 'prompt' },
          invert: true,
          model,
          runGraph,
          source,
        })
      ).resolves.toMatchObject({ image: { imageName: 'blank.png' }, status: 'ready' });
    }
  });

  it('rejects automatic input without a model before any graph is built', async () => {
    const runGraph = vi.fn();
    await expect(
      processSelectObjectSource({
        applyPolygonRefinement: false,
        input: { model: null, type: 'automatic' },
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
