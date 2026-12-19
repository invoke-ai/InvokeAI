import type { ModelConfig } from '@features/models';

import {
  resetArchitectureCapabilities,
  setArchitectureCapabilities,
} from '@features/models/core/architectureCapabilities';
import { architectureCapabilitiesFixture } from '@features/models/core/architectureCapabilities.testing';
import { normalizeVideoWidgetValues } from '@features/video';
import { afterEach, describe, expect, it } from 'vitest';

import { createWidgetModelSyncRuntime, type WidgetModelSyncProject } from './widgetModelSync';

const createStore = <Snapshot>(initial: Snapshot) => {
  let snapshot = initial;
  const listeners = new Set<() => void>();

  return {
    getSnapshot: () => snapshot,
    set: (next: Snapshot) => {
      snapshot = next;
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
};

const model = (key: string, type: string, base: string, variant?: string): ModelConfig => ({
  base,
  file_size: 1,
  format: 'diffusers',
  hash: `${key}-hash`,
  key,
  name: key,
  path: key,
  source: key,
  source_type: 'path',
  type,
  ...(variant ? { variant } : {}),
});

const MODELS = [
  model('z-turbo', 'main', 'z-image'),
  model('h3', 'main', 'minimax-h3', 'fl2va'),
  model('first-upscaler', 'spandrel_image_to_image', 'any'),
  model('chosen-upscaler', 'spandrel_image_to_image', 'any'),
];

afterEach(() => {
  resetArchitectureCapabilities();
});

describe('createWidgetModelSyncRuntime', () => {
  it('stores what Upscale and Video resolve to once their inputs load, keeping installed choices', () => {
    const project = createStore<WidgetModelSyncProject>({
      id: 'p1',
      upscaleValues: { cfgScale: 2 },
      videoValues: { batchCount: 3 },
    });
    const models = createStore<readonly ModelConfig[] | null>(null);
    const capabilitiesRevision = createStore(0);
    let writes = 0;
    const runtime = createWidgetModelSyncRuntime({
      capabilitiesRevision,
      models,
      patchValues: (widgetId, values, projectId) => {
        const current = project.getSnapshot();
        const key = widgetId === 'upscale' ? 'upscaleValues' : 'videoValues';

        writes += 1;
        project.set({ ...current, id: projectId, [key]: { ...current[key], ...values } });
      },
      project,
    });

    models.set(MODELS);
    // The topbar's iteration count is kept; nothing the models do changes it.
    expect(project.getSnapshot().videoValues).toMatchObject({ batchCount: 3, model: { key: 'h3' } });
    // Picked before the served table, Turbo would keep CFG 2 for good.
    expect(project.getSnapshot().upscaleValues).toEqual({ cfgScale: 2 });

    setArchitectureCapabilities(architectureCapabilitiesFixture);
    capabilitiesRevision.set(1);
    // Turbo is distilled for CFG 1, the default the backend serves for it.
    expect(project.getSnapshot().upscaleValues).toMatchObject({
      cfgScale: 1,
      model: { key: 'z-turbo' },
      upscaleModel: { key: 'first-upscaler' },
    });

    const settledWrites = writes;
    models.set([...MODELS]);
    expect(writes).toBe(settledWrites);

    project.set({ ...project.getSnapshot(), upscaleValues: { upscaleModel: MODELS[3] } });
    expect(project.getSnapshot().upscaleValues).toMatchObject({ upscaleModel: { key: 'chosen-upscaler' } });
    runtime.dispose();
  });

  it("pins a new Video record's prompt expansion before any model is installed, so a partial edit keeps it", () => {
    const project = createStore<WidgetModelSyncProject>({ id: 'p1', upscaleValues: null, videoValues: {} });
    const runtime = createWidgetModelSyncRuntime({
      capabilitiesRevision: createStore(0),
      models: createStore<readonly ModelConfig[] | null>([]),
      patchValues: (_widgetId, values) => {
        const current = project.getSnapshot();

        project.set({ ...current, videoValues: { ...current.videoValues, ...values } });
      },
      project,
    });
    const current = project.getSnapshot();

    // A prompt resize: the first field a panel stores, written alone, would otherwise make the record read as saved.
    project.set({ ...current, videoValues: { ...current.videoValues, positivePromptHeightPx: 150 } });

    expect(normalizeVideoWidgetValues(project.getSnapshot().videoValues)?.dynamicPromptsEnabled).toBe(true);
    runtime.dispose();
  });
});
