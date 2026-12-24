import type { GalleryImage } from '@features/gallery';
import type { ProjectGraphState } from '@features/workflow/contracts';
import type { WorkflowImageBinding } from '@features/workflow/graph';
import type { InvocationTemplatesSnapshot } from '@features/workflow/react';
import type { CommitGeneratedImageResult, LayerExportGuard } from '@workbench/canvas-engine/engine';

import { createProjectGraph } from '@features/workflow/utility';
import { describe, expect, it, vi } from 'vitest';

import {
  runLayerWorkflow,
  type LayerWorkflowDestination,
  type RunLayerWorkflowDeps,
  type RunLayerWorkflowOptions,
} from './runLayerWorkflow';

const guard = {
  cacheVersion: 1,
  documentGeneration: 2,
  layer: { id: 'layer-1' },
  layerId: 'layer-1',
  projectId: 'project-1',
} as LayerExportGuard;
const document = createProjectGraph('workflow-1');
const templatesSnapshot = { error: null, status: 'loaded', templates: {} } as InvocationTemplatesSnapshot;
const input: WorkflowImageBinding = { fieldName: 'image', label: 'Input · Image', nodeId: 'input-node' };
const output: WorkflowImageBinding = { fieldName: 'image', label: 'Output · Image', nodeId: 'output-node' };
const sourceBlob = new Blob(['source'], { type: 'image/png' });
const image: GalleryImage = {
  boardId: 'none',
  height: 160,
  imageCategory: 'other',
  imageName: 'workflow-output.png',
  imageUrl: '/full/workflow-output.png',
  queuedAt: '2026-07-09T12:00:00.000Z',
  sourceQueueItemId: 'backend-gallery',
  starred: false,
  thumbnailUrl: '/thumb/workflow-output.png',
  width: 240,
};

const createDeps = () => {
  const order: string[] = [];
  const deps: RunLayerWorkflowDeps = {
    appendStaging: vi.fn(() => order.push('append-staging')),
    buildGraph: vi.fn(() => {
      order.push('build-graph');
      return { graph: { edges: [], id: 'layer-workflow', nodes: {} }, outputNodeId: 'capture' };
    }),
    commitGenerated: vi.fn(() => {
      order.push('commit-generated');
      return Promise.resolve<CommitGeneratedImageResult>({ layerId: 'result-layer', status: 'committed' });
    }),
    createRequestId: vi.fn(() => 'request-7'),
    exportLayer: vi.fn<RunLayerWorkflowDeps['exportLayer']>(() => {
      order.push('export');
      return Promise.resolve({ blob: sourceBlob, guard, rect: { height: 60, width: 80, x: 11, y: 22 }, status: 'ok' });
    }),
    getImage: vi.fn(() => {
      order.push('get-image');
      return Promise.resolve(image);
    }),
    isGuardCurrent: vi.fn(() => true),
    getTemplatesSnapshot: () => templatesSnapshot,
    getWorkflowDocument: () => document,
    makeDurable: vi.fn(() => {
      order.push('make-durable');
      return Promise.resolve();
    }),
    runGraph: vi.fn<RunLayerWorkflowDeps['runGraph']>(() => {
      order.push('run-graph');
      return Promise.resolve({ imageName: image.imageName, origin: 'webv2:util:test' });
    }),
    saveToGallery: vi.fn<RunLayerWorkflowDeps['saveToGallery']>(() => {
      order.push('save-gallery');
      return Promise.resolve({ ...image, imageCategory: 'general' as const });
    }),
    touchGallery: vi.fn(() => order.push('touch-gallery')),
    uploadIntermediate: vi.fn(() => {
      order.push('upload');
      return Promise.resolve({ imageName: 'layer-input.png' });
    }),
  };
  return { deps, order };
};

const createOptions = (
  destination: LayerWorkflowDestination,
  deps: RunLayerWorkflowDeps,
  signal?: AbortSignal
): RunLayerWorkflowOptions => ({
  deps,
  destination,
  document,
  input,
  layerId: 'layer-1',
  output,
  projectId: 'project-1',
  signal,
  templatesSnapshot,
});

describe('runLayerWorkflow', () => {
  it.each(['edited', 'removed', 'new templates'] as const)(
    'does not build or submit when the workflow becomes stale during upload (%s)',
    async (change) => {
      const { deps } = createDeps();
      let currentDocument: ProjectGraphState | undefined = document;
      let currentTemplates = templatesSnapshot;
      deps.getWorkflowDocument = () => currentDocument;
      deps.getTemplatesSnapshot = () => currentTemplates;
      vi.mocked(deps.uploadIntermediate).mockImplementation(() => {
        if (change === 'new templates') {
          currentTemplates = { ...templatesSnapshot };
        } else {
          currentDocument = change === 'removed' ? undefined : { ...document, name: 'Edited workflow' };
        }
        return Promise.resolve({ imageName: 'layer-input.png' });
      });

      await expect(runLayerWorkflow(createOptions('gallery', deps))).resolves.toEqual({ status: 'workflow-changed' });
      expect(deps.uploadIntermediate).toHaveBeenCalledOnce();
      expect(deps.buildGraph).not.toHaveBeenCalled();
      expect(deps.runGraph).not.toHaveBeenCalled();
    }
  );

  it('runs the captured output to Gallery and refreshes the captured project', async () => {
    const { deps, order } = createDeps();

    await expect(runLayerWorkflow(createOptions('gallery', deps))).resolves.toEqual({
      imageName: image.imageName,
      status: 'completed',
    });

    expect(order).toEqual([
      'export',
      'upload',
      'build-graph',
      'run-graph',
      'get-image',
      'save-gallery',
      'touch-gallery',
    ]);
    expect(deps.buildGraph).toHaveBeenCalledWith({
      document,
      imageName: 'layer-input.png',
      input,
      output,
      seeds: [],
      templatesSnapshot,
    });
    expect(deps.touchGallery).toHaveBeenCalledWith('project-1');
    expect(deps.makeDurable).not.toHaveBeenCalled();
  });

  it('builds the graph with the authored stepping seed', async () => {
    const { deps } = createDeps();
    const seedInput = {
      fieldKind: 'input',
      input: 'any',
      maximum: 4_294_967_295,
      minimum: 0,
      name: 'seed',
      type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
    };
    const seeded = {
      ...document,
      nodes: [
        {
          data: { inputs: { seed: { label: '', name: 'seed', seedMode: 'decrement', value: 42 } }, type: 'noise' },
          id: 'noise-1',
          type: 'invocation',
        },
      ],
    } as unknown as ProjectGraphState;
    const seededTemplates = {
      error: null,
      status: 'loaded',
      templates: { noise: { inputs: { seed: seedInput }, type: 'noise' } },
    } as unknown as InvocationTemplatesSnapshot;

    deps.getWorkflowDocument = () => seeded;
    deps.getTemplatesSnapshot = () => seededTemplates;
    await runLayerWorkflow({ ...createOptions('gallery', deps), document: seeded, templatesSnapshot: seededTemplates });

    expect(deps.buildGraph).toHaveBeenCalledWith(
      expect.objectContaining({ seeds: [{ fieldName: 'seed', nodeId: 'noise-1', seed: 42, seedStep: -1 }] })
    );
  });

  it('appends a durable orphan staging candidate at the source origin and native result dimensions', async () => {
    const { deps, order } = createDeps();

    await expect(runLayerWorkflow(createOptions('staging', deps))).resolves.toEqual({
      imageName: image.imageName,
      status: 'completed',
    });

    expect(order).toEqual([
      'export',
      'upload',
      'build-graph',
      'run-graph',
      'get-image',
      'make-durable',
      'append-staging',
    ]);
    expect(deps.appendStaging).toHaveBeenCalledWith('project-1', {
      ...image,
      placement: { height: 160, opacity: 1, width: 240, x: 11, y: 22 },
      sourceQueueItemId: 'layer-workflow:request-7',
    });
  });

  it.each([
    ['replace', 'replace'],
    ['copy-raster', 'copy-raster'],
  ] as const)('promotes then commits the %s destination', async (destination, target) => {
    const { deps, order } = createDeps();

    await expect(runLayerWorkflow(createOptions(destination, deps))).resolves.toEqual({
      imageName: image.imageName,
      status: 'completed',
    });

    expect(order).toEqual([
      'export',
      'upload',
      'build-graph',
      'run-graph',
      'get-image',
      'make-durable',
      'commit-generated',
    ]);
    expect(deps.commitGenerated).toHaveBeenCalledWith({
      guard,
      image: { height: image.height, imageName: image.imageName, width: image.width },
      origin: { x: 11, y: 22 },
      signal: undefined,
      target,
    });
  });

  it.each(['missing', 'disabled', 'unsupported', 'empty', 'not-ready'] as const)(
    'maps an export %s result without starting the workflow',
    async (status) => {
      const { deps } = createDeps();
      vi.mocked(deps.exportLayer).mockResolvedValue({ status });

      await expect(runLayerWorkflow(createOptions('gallery', deps))).resolves.toEqual({ status });

      expect(deps.uploadIntermediate).not.toHaveBeenCalled();
    }
  );

  it('stops with stale after hydration when the source guard changed', async () => {
    const { deps } = createDeps();
    vi.mocked(deps.isGuardCurrent).mockReturnValueOnce(true).mockReturnValueOnce(true).mockReturnValueOnce(false);

    await expect(runLayerWorkflow(createOptions('staging', deps))).resolves.toEqual({ status: 'stale' });

    expect(deps.makeDurable).not.toHaveBeenCalled();
    expect(deps.appendStaging).not.toHaveBeenCalled();
  });

  it('checks cancellation at every async boundary and forwards the signal', async () => {
    const controller = new AbortController();
    const { deps } = createDeps();
    vi.mocked(deps.getImage).mockImplementation((_imageName, signal) => {
      expect(signal).toBe(controller.signal);
      controller.abort();
      return Promise.resolve(image);
    });

    await expect(runLayerWorkflow(createOptions('staging', deps, controller.signal))).resolves.toEqual({
      status: 'aborted',
    });

    expect(deps.uploadIntermediate).toHaveBeenCalledWith(sourceBlob, controller.signal);
    expect(deps.runGraph).toHaveBeenCalledWith(
      expect.objectContaining({ outputNodeId: 'capture', signal: controller.signal })
    );
    expect(deps.makeDurable).not.toHaveBeenCalled();
  });

  it.each(['export', 'upload', 'run', 'hydrate', 'durability'] as const)(
    'stops routing when canceled during %s',
    async (boundary) => {
      const controller = new AbortController();
      const { deps } = createDeps();

      if (boundary === 'export') {
        vi.mocked(deps.exportLayer).mockImplementation(() => {
          controller.abort();
          return Promise.resolve({
            blob: sourceBlob,
            guard,
            rect: { height: 60, width: 80, x: 11, y: 22 },
            status: 'ok',
          });
        });
      } else if (boundary === 'upload') {
        vi.mocked(deps.uploadIntermediate).mockImplementation(() => {
          controller.abort();
          return Promise.resolve({ imageName: 'layer-input.png' });
        });
      } else if (boundary === 'run') {
        vi.mocked(deps.runGraph).mockImplementation(() => {
          controller.abort();
          return Promise.resolve({ imageName: image.imageName, origin: 'webv2:util:test' });
        });
      } else if (boundary === 'hydrate') {
        vi.mocked(deps.getImage).mockImplementation(() => {
          controller.abort();
          return Promise.resolve(image);
        });
      } else {
        vi.mocked(deps.makeDurable).mockImplementation(() => {
          controller.abort();
          return Promise.resolve();
        });
      }

      await expect(runLayerWorkflow(createOptions('staging', deps, controller.signal))).resolves.toEqual({
        status: 'aborted',
      });
      expect(deps.appendStaging).not.toHaveBeenCalled();
      expect(deps.commitGenerated).not.toHaveBeenCalled();
    }
  );

  it('does not route when durability promotion fails', async () => {
    const { deps } = createDeps();
    vi.mocked(deps.makeDurable).mockRejectedValue(new Error('promotion failed'));

    await expect(runLayerWorkflow(createOptions('staging', deps))).resolves.toEqual({
      message: 'promotion failed',
      stage: 'durability',
      status: 'failed',
    });
    expect(deps.appendStaging).not.toHaveBeenCalled();
  });

  it('preserves an authoritative successful engine commit after a late abort', async () => {
    const controller = new AbortController();
    const { deps } = createDeps();
    vi.mocked(deps.commitGenerated).mockImplementation(() => {
      controller.abort();
      return Promise.resolve({ layerId: 'result-layer', status: 'committed' });
    });

    await expect(runLayerWorkflow(createOptions('replace', deps, controller.signal))).resolves.toEqual({
      imageName: image.imageName,
      status: 'completed',
    });
  });

  it.each(['missing', 'locked', 'stale', 'unsupported', 'busy', 'aborted'] as const)(
    'maps a generated-image commit %s result',
    async (status) => {
      const { deps } = createDeps();
      vi.mocked(deps.commitGenerated).mockResolvedValue({ status });

      await expect(runLayerWorkflow(createOptions('replace', deps))).resolves.toEqual({ status });
    }
  );
});
