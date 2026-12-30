import type { ToolContext } from '@workbench/canvas-engine/tools/tool';
import type { PointerInput } from '@workbench/canvas-engine/types';
import type { CanvasProjectMutation } from '@workbench/canvasProjectMutations';
/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type * as WorkbenchContextModule from '@workbench/WorkbenchContext';

import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { createBboxTool } from '@workbench/canvas-engine/tools/bboxTool';
import { createCanvasDimsSync } from '@workbench/canvasDimsSync';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';

const harness = vi.hoisted(() => ({ store: null as ReturnType<typeof createWorkbenchStore> | null }));

vi.mock('@workbench/WorkbenchContext', async (importOriginal) => ({
  ...(await importOriginal<typeof WorkbenchContextModule>()),
  useWorkbenchQueries: () => harness.store!.queries,
  useWorkbenchSubscription: () => harness.store!.subscribe,
}));

import { CanvasFrameLockFeed } from './CanvasFrameLockFeed';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let root: Root | null = null;
let host: HTMLDivElement | null = null;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  root = null;
  host = null;
  harness.store = null;
});

const mount = async () => {
  const store = createWorkbenchStore();
  harness.store = store;
  const stores = createEngineStores();
  const engine = {
    interaction: {
      get: (key: 'bboxOptions') => stores[key].get(),
      set: (key: 'bboxOptions', value: { aspectLocked: boolean; aspectRatio: number }) => stores[key].set(value),
    },
  } as never;
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() => root!.render(<CanvasFrameLockFeed engine={engine} projectId={store.getState().activeProjectId} />));
  return { bboxOptions: () => stores.bboxOptions.get(), store, stores };
};

const pointer = (x: number, y: number): PointerInput => ({
  buttons: 1,
  documentPoint: { x, y },
  modifiers: { alt: false, ctrl: false, meta: false, shift: false },
  pointerType: 'mouse',
  pressure: 0.5,
  screenPoint: { x, y },
  timeStamp: 0,
});

describe('CanvasFrameLockFeed', () => {
  seedArchitectureCapabilities();

  it('gives the Frame tool Generate’s own lock while the canvas drives Generate, and leaves it alone when pinned elsewhere', async () => {
    const { bboxOptions, store } = await mount();
    store.commands.generation.setSource('generate');
    store.commands.generation.toggleSourceLock();
    store.commands.generation.patchSettings({
      aspectRatioId: '16:9',
      aspectRatioIsLocked: true,
      aspectRatioValue: 16 / 9,
    });
    expect(bboxOptions()).toEqual({ aspectLocked: false, aspectRatio: 1 });

    await act(() => store.commands.generation.setSource('canvas'));
    expect(bboxOptions()).toEqual({ aspectLocked: true, aspectRatio: 16 / 9 });

    await act(() =>
      store.commands.generation.patchSettings({ aspectRatioId: '1:1', aspectRatioIsLocked: false, aspectRatioValue: 1 })
    );
    expect(bboxOptions()).toEqual({ aspectLocked: false, aspectRatio: 1 });
  });

  it.each([
    [
      'holds an explicit lock',
      true,
      { aspectRatioId: '16:9', aspectRatioIsLocked: true, aspectRatioValue: 16 / 9 },
      16 / 9,
    ],
    ['leaves a label-only preset free', false, { aspectRatioId: 'Free', aspectRatioIsLocked: false }, 1424 / 1024],
  ])('%s through the frame drag that hands Generate to the canvas', async (_label, isLocked, aspect, frameRatio) => {
    const { store, stores } = await mount();
    const sync = createCanvasDimsSync(store);
    const projectId = store.getState().activeProjectId;
    const project = () => store.getState().projects.find((candidate) => candidate.id === projectId)!;
    const model = { base: 'sdxl', key: 'sdxl', name: 'SDXL', type: 'main' } as const;
    await act(() =>
      store.commands.generation.patchSettings({
        aspectRatioId: '16:9',
        aspectRatioIsLocked: isLocked,
        aspectRatioValue: 16 / 9,
        height: 768,
        model,
        modelKey: model.key,
        width: 1344,
      })
    );
    expect(project().invocation.sourceId).toBe('generate');

    const ctx = {
      commitStructural: (_label: string, forward: CanvasProjectMutation) => {
        store.commands.canvas.apply(projectId, forward);
        return { status: 'committed' };
      },
      getDocument: () => project().canvas.document,
      invalidate: () => undefined,
      stores,
      updateCursor: () => undefined,
      viewport: { documentToScreen: (point: { x: number; y: number }) => point },
    } as unknown as ToolContext;
    const tool = createBboxTool();
    const { height, width } = project().canvas.document.bbox;
    await act(() => {
      tool.onPointerDown?.(ctx, pointer(width, height / 2));
      tool.onPointerMove?.(ctx, pointer(width + 400, height / 2), []);
      tool.onPointerUp?.(ctx, pointer(width + 400, height / 2));
    });

    const frame = project().canvas.document.bbox;
    expect(frame.width / frame.height).toBeCloseTo(frameRatio, 2);
    expect(project().invocation.sourceId).toBe('canvas');
    expect(getProjectWidgetValues(project(), 'generate')).toMatchObject(aspect);
    sync.dispose();
  });
});
