import type { LayerExportGuard } from '@workbench/canvas-engine/capabilities';

import { documentFrom, layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import { describe, expect, it } from 'vitest';

import { createLayerOperationHarness } from './layerOperationHarness.testing';
import { MaskResultController } from './maskResultController';

const createHarness = () => {
  const h = createLayerOperationHarness(documentFrom([layerContract('source', 'raster')], 'source'));
  const controller = new MaskResultController({ ctx: h.ctx });
  const commit = () =>
    controller.commit({
      guard: { layerId: 'source' } as LayerExportGuard,
      images: [{ image: { height: 8, imageName: 'mask.png', width: 8 }, rect: { height: 8, width: 8, x: 0, y: 0 } }],
      target: 'inpaint_mask',
    });
  const leafIds = () => getDocumentLeaves(h.document()).map((layer) => layer.id);
  return { ...h, commit, leafIds };
};

describe('MaskResultController (a guarded result)', () => {
  it('adds and selects the mask layer as one step that undo and redo replay', async () => {
    const h = createHarness();

    await expect(h.commit()).resolves.toEqual({ layerId: 'new-1', status: 'committed' });
    expect(h.document().selectedLayerId).toBe('new-1');
    expect(h.history.entries().past).toEqual(['Create inpaint mask from object']);
    await h.history.undo();
    expect(h.leafIds()).toEqual(['source']);
    expect(h.document().selectedLayerId).toBe('source');
    await h.history.redo();
    expect(h.leafIds()).toContain('new-1');
  });

  it('reports a reducer refusal as stale, recording nothing and holding nothing', async () => {
    const h = createHarness();
    const before = h.document();
    h.state.refuse = () => true;

    await expect(h.commit()).resolves.toEqual({ status: 'stale' });
    expect(h.document()).toBe(before);
    expect(h.history.canUndo()).toBe(false);
    expect(h.reservedBytes()).toBe(0);
  });

  it('rolls back an addition whose postconditions fail and reports it as stale', async () => {
    const h = createHarness();
    h.state.interleave = (mutation) =>
      mutation.type === 'applyCanvasLayerStackMutation' && mutation.add
        ? { id: mutation.selectedLayerId!, patch: { name: 'Interleaved' }, type: 'updateCanvasLayer' }
        : null;

    await expect(h.commit()).resolves.toEqual({ status: 'stale' });
    expect(h.leafIds()).toEqual(['source']);
    expect(h.document().selectedLayerId).toBe('source');
    expect(h.history.canUndo()).toBe(false);
    expect(h.reservedBytes()).toBe(0);
  });
});

describe('MaskResultController (several objects)', () => {
  const item = (name: string | undefined) => ({
    image: { height: 2, imageName: `${name ?? 'union'}.png`, width: 2 },
    rect: { height: 2, width: 2, x: 0, y: 0 },
    ...(name ? { name } : {}),
  });
  const commitAll = (h: ReturnType<typeof createHarness>, first: string | undefined, ...rest: string[]) =>
    new MaskResultController({ ctx: h.ctx }).commit({
      guard: { layerId: 'source' } as LayerExportGuard,
      images: [item(first), ...rest.map(item)],
      target: 'inpaint_mask',
    });
  const masks = (h: ReturnType<typeof createHarness>) =>
    getDocumentLeaves(h.document()).flatMap((layer) => (layer.type === 'inpaint_mask' ? [layer] : []));

  it('adds all masks as one step, selects the first, and undo and redo replay them together', async () => {
    const h = createHarness();

    await expect(commitAll(h, 'face', 'face', 'hand')).resolves.toEqual({ layerId: 'new-1', status: 'committed' });

    expect(masks(h).map((layer) => layer.name)).toEqual(['Face 1', 'Face 2', 'Hand 1']);
    expect(new Set(masks(h).map((layer) => layer.mask.fill.color)).size).toBe(3);
    expect(h.document().selectedLayerId).toBe('new-1');
    expect(h.history.entries().past).toEqual(['Create inpaint masks from objects']);
    await h.history.undo();
    expect(h.leafIds()).toEqual(['source']);
    expect(h.document().selectedLayerId).toBe('source');
    await h.history.redo();
    expect(masks(h).map((layer) => layer.id)).toEqual(['new-1', 'new-2', 'new-3']);
    expect(h.document().selectedLayerId).toBe('new-1');
  });

  it('gives the next result a color none of the masks just added has', async () => {
    const h = createHarness();
    await commitAll(h, 'face', 'face', 'hand');
    const colors = masks(h).map((layer) => layer.mask.fill.color);
    // Gone from the document, so only the running position can keep their colors apart from the next one.
    await h.history.undo();
    await commitAll(h, 'face');

    expect(colors).not.toContain(masks(h)[0]!.mask.fill.color);
  });

  it('adds none of them when the reducer refuses', async () => {
    const h = createHarness();
    h.state.refuse = () => true;

    await expect(commitAll(h, 'face', 'hand')).resolves.toEqual({ status: 'stale' });
    expect(h.leafIds()).toEqual(['source']);
    expect(h.history.canUndo()).toBe(false);
  });

  it('numbers names holding RegExp characters and keeps the default name without a label', async () => {
    const h = createHarness();
    await commitAll(h, 'c++ (a|b', 'c++ (a|b');
    await commitAll(h, undefined);

    expect(masks(h).map((layer) => layer.name)).toEqual(
      expect.arrayContaining(['C++ (a|b 1', 'C++ (a|b 2', 'Inpaint Mask 1'])
    );
  });
});
