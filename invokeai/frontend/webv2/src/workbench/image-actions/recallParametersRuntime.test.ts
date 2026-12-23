import type { ComponentModelConfig } from '@features/generation/contracts';
import type { ModelsSnapshot } from '@features/models';
import type { SocketHub } from '@platform/transport/socketHub';
import type { TFunction } from 'i18next';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const galleryApi = vi.hoisted(() => ({
  GALLERY_REQUEST_MAX_NAMES: 1000,
  galleryImages: {
    metadata: vi.fn(),
    resolveMany: vi.fn(),
  },
}));
const modelsApi = vi.hoisted(() => ({
  ensureModelsLoaded: vi.fn(),
  getModelsSnapshot: vi.fn(),
}));

const invocationApi = vi.hoisted(() => ({ submitActiveInvocation: vi.fn() }));

vi.mock('@features/gallery', () => galleryApi);
vi.mock('@features/models', () => modelsApi);
vi.mock('@workbench/activeInvocationSubmission', () => invocationApi);

import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';

import { INVOKE_DEADLINE_MS } from './recallEventRuntime';
import { createRecallParametersRuntime } from './recallParametersRuntime';

type SocketHandler = (payload: never) => void;

const createFakeSocketHub = () => {
  const handlers = new Map<string, Set<SocketHandler>>();
  /** What the code under test sent to the backend. */
  const sent: { event: string; payload: unknown }[] = [];
  const hub: Pick<SocketHub, 'emit' | 'on'> = {
    emit: (event, payload) => {
      sent.push({ event, payload });
    },
    on: (event, handler) => {
      const eventHandlers = handlers.get(event) ?? new Set<SocketHandler>();
      eventHandlers.add(handler);
      handlers.set(event, eventHandlers);
      return () => eventHandlers.delete(handler);
    },
  };

  return {
    emit: (event: string, payload: unknown) => {
      for (const handler of handlers.get(event) ?? []) {
        handler(payload as never);
      }
    },
    handlerCount: () => [...handlers.values()].reduce((count, eventHandlers) => count + eventHandlers.size, 0),
    hub,
    sent,
  };
};

const sdxl = { base: 'sdxl', hash: 'h', key: 'sdxl-main', name: 'SDXL', type: 'main' } as ComponentModelConfig;
const image = (imageName: string) => ({ height: 512, image_name: imageName, width: 512 });
const event = (parameters: Record<string, unknown>, userId = 'owner') => ({
  parameters,
  queue_id: 'default',
  user_id: userId,
});

const flush = () =>
  new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });

const snapshot = (overrides: Partial<ModelsSnapshot> = {}): ModelsSnapshot =>
  ({ error: null, models: [sdxl], status: 'loaded', ...overrides }) as ModelsSnapshot;

const referenceNames = (values: Record<string, unknown>) =>
  (values.referenceImages as { config: { image: { original: { image: { image_name: string } } } } }[]).map(
    (reference) => reference.config.image.original.image.image_name
  );

const promptOf = (store: ReturnType<typeof createWorkbenchStore>, projectId: string) => {
  const project = store.queries.getProject(projectId);
  return project ? getProjectWidgetValues(project, 'generate').positivePrompt : 'project missing';
};

const createRuntime = (
  store: ReturnType<typeof createWorkbenchStore>,
  hub: Pick<SocketHub, 'emit' | 'on'>,
  options: Partial<Parameters<typeof createRecallParametersRuntime>[0]> = {}
  // Nothing registers in this suite, so a reveal can only select or raise an instance already in the layout.
) =>
  createRecallParametersRuntime({
    commands: store.commands,
    hub,
    queries: store.queries,
    reveal: { getWidgetsForRegion: () => [], isEditingText: () => false },
    t,
    ...options,
  });

const t = ((key: string) => key) as unknown as TFunction;

seedArchitectureCapabilities();

describe('createRecallParametersRuntime', () => {
  beforeEach(() => {
    accountLifecycle.activate('owner');
    galleryApi.galleryImages.resolveMany.mockReset();
    galleryApi.galleryImages.resolveMany.mockImplementation((imageNames: string[]) =>
      Promise.resolve(imageNames.map((imageName) => ({ height: 512, imageName, width: 512 })))
    );
    modelsApi.ensureModelsLoaded.mockReset();
    modelsApi.ensureModelsLoaded.mockResolvedValue(undefined);
    modelsApi.getModelsSnapshot.mockReset();
    modelsApi.getModelsSnapshot.mockReturnValue(snapshot());
    invocationApi.submitActiveInvocation.mockReset();
  });

  it('queues a generation under the invoke id after applying the parameters it came with', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const promptsAtSubmit: unknown[] = [];
    invocationApi.submitActiveInvocation.mockImplementation(() => {
      promptsAtSubmit.push(promptOf(store, projectId));
      return Promise.resolve();
    });
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'plain recall' }));
    socket.emit('recall_parameters_updated', { ...event({ positive_prompt: 'a fox' }), invoke_id: 'mcp-1' });
    await flush();
    await flush();

    expect(invocationApi.submitActiveInvocation).toHaveBeenCalledOnce();
    expect(invocationApi.submitActiveInvocation).toHaveBeenCalledWith(
      expect.objectContaining({ queueItemId: 'mcp-1', sourceId: 'generate' })
    );
    expect(promptsAtSubmit).toEqual(['a fox']);

    runtime.dispose();
  });

  it('queues nothing for an invoke whose project is no longer on screen, and says so', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    let releaseModels: () => void = () => {};
    modelsApi.ensureModelsLoaded.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          releaseModels = resolve;
        })
    );
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', { ...event({ positive_prompt: 'a fox' }), invoke_id: 'mcp-1' });
    store.commands.projects.create();
    await flush();
    releaseModels();
    await flush();
    await flush();

    expect(invocationApi.submitActiveInvocation).not.toHaveBeenCalled();
    expect(store.queries.getSnapshot().notifications).toContainEqual(
      expect.objectContaining({ kind: 'error', message: 'widgets.gallery.itemActions.recall.invokeProjectChanged' })
    );
    // Reported once: the error the runtime then catches does not overwrite the reason.
    expect(socket.sent).toEqual([
      { event: 'invoke_failed', payload: { invoke_id: 'mcp-1', reason: 'project_changed', skipped: [] } },
    ]);

    runtime.dispose();
  });

  it('refuses the generation when a requested image is missing, listing only what refused it', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    galleryApi.galleryImages.resolveMany.mockResolvedValue([]);
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', {
      ...event({ positive_prompt: 'a fox', reference_images: [{ image: image('deleted.png') }], vae_model: 'nope' }),
      invoke_id: 'mcp-1',
    });
    await flush();
    await flush();

    expect(invocationApi.submitActiveInvocation).not.toHaveBeenCalled();
    expect(socket.sent).toEqual([
      {
        event: 'invoke_failed',
        payload: {
          invoke_id: 'mcp-1',
          reason: 'not_applied',
          skipped: [{ field: 'reference_images', reason: 'unresolved: deleted.png' }],
        },
      },
    ]);

    runtime.dispose();
  });

  it('queues with what applied, reporting what was adjusted, and leaves the canvas alone', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const canvasBefore = store.queries.getProject(projectId)?.canvas;
    // The submission's queue item, accepted by the backend as item 7.
    let submitted = false;
    invocationApi.submitActiveInvocation.mockImplementation(() => {
      submitted = true;
      return Promise.resolve();
    });
    const getProject = (id: string) => {
      const project = store.queries.getProject(id);
      return project && submitted
        ? {
            ...project,
            queue: { ...project.queue, items: [{ backendItemIds: [7], id: 'mcp-1', status: 'pending' } as never] },
          }
        : project;
    };
    const runtime = createRuntime(store, socket.hub, { queries: { ...store.queries, getProject } });

    socket.emit('recall_parameters_updated', {
      ...event({ denoise_strength: 0.4, positive_prompt: 'a fox', steps: 12, vae_model: 'nope' }),
      invoke_id: 'mcp-1',
    });
    await flush();
    await flush();
    await flush();

    expect(invocationApi.submitActiveInvocation).toHaveBeenCalledOnce();
    expect(socket.sent).toEqual([
      {
        event: 'invoke_queued',
        payload: {
          adjusted: [
            { field: 'vae_model', reason: 'unresolved: nope' },
            { field: 'denoise_strength', reason: 'unsupported' },
          ],
          invoke_id: 'mcp-1',
          item_ids: [7],
        },
      },
    ]);
    expect(store.queries.getProject(projectId)?.canvas).toBe(canvasBefore);

    runtime.dispose();
  });

  it('fails closed: a recall that errors, before or after resolving, generates nothing', async () => {
    // A lookup that fails before anything resolves, and a panel write that fails after.
    for (const breakRecall of ['lookup', 'write'] as const) {
      const store = createWorkbenchStore();
      const socket = createFakeSocketHub();
      galleryApi.galleryImages.resolveMany.mockReset();
      if (breakRecall === 'lookup') {
        galleryApi.galleryImages.resolveMany.mockRejectedValue(new Error('network down'));
      }
      const setSettings = () => {
        throw new Error('write failed');
      };
      const runtime = createRuntime(store, socket.hub, {
        commands:
          breakRecall === 'write'
            ? { ...store.commands, generation: { ...store.commands.generation, setSettings } }
            : store.commands,
      });

      socket.emit('recall_parameters_updated', {
        ...event({
          positive_prompt: 'a fox',
          ...(breakRecall === 'lookup' ? { reference_images: [{ image: image('ref.png') }] } : {}),
        }),
        invoke_id: 'mcp-1',
      });
      await flush();
      await flush();

      expect(invocationApi.submitActiveInvocation, breakRecall).not.toHaveBeenCalled();
      expect(socket.sent, breakRecall).toEqual([
        { event: 'invoke_failed', payload: { invoke_id: 'mcp-1', reason: 'failed', skipped: [] } },
      ]);

      runtime.dispose();
    }
  });

  it('reports an expired request instead of queueing it late', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const runtime = createRuntime(store, socket.hub, {
      replay: [
        {
          payload: { ...event({ positive_prompt: 'a fox' }), invoke_id: 'mcp-1' },
          projectId,
          receivedAt: performance.now() - INVOKE_DEADLINE_MS - 1,
        },
      ],
    });
    await flush();
    await flush();

    expect(invocationApi.submitActiveInvocation).not.toHaveBeenCalled();
    expect(socket.sent).toEqual([
      { event: 'invoke_failed', payload: { invoke_id: 'mcp-1', reason: 'expired', skipped: [] } },
    ]);

    runtime.dispose();
  });

  it('generates again as the panel stands for an invoke without parameters', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', { ...event({}), invoke_id: 'mcp-1' });
    await flush();
    await flush();

    expect(invocationApi.submitActiveInvocation).toHaveBeenCalledWith(
      expect.objectContaining({ destinationOverride: 'gallery', queueItemId: 'mcp-1' })
    );
    // The mocked submission made no queue item, which is reported like any submission that ended early.
    expect(socket.sent).toEqual([
      { event: 'invoke_failed', payload: { invoke_id: 'mcp-1', reason: 'not_submitted', skipped: [] } },
    ]);

    runtime.dispose();
  });

  it('sends the results where the request asks, without reporting the destination as a skipped field', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', { ...event({ invoke_destination: 'board-1' }), invoke_id: 'mcp-1' });
    socket.emit('recall_parameters_updated', { ...event({ invoke_destination: 'canvas' }), invoke_id: 'mcp-2' });
    for (let i = 0; i < 4; i++) {
      await flush();
    }

    expect(invocationApi.submitActiveInvocation).toHaveBeenCalledWith(
      expect.objectContaining({ destinationOverride: 'gallery', galleryBoardId: 'board-1', queueItemId: 'mcp-1' })
    );
    const toCanvas = invocationApi.submitActiveInvocation.mock.calls
      .map(([args]) => args as { galleryBoardId?: string; destinationOverride: string; queueItemId: string })
      .find((args) => args.queueItemId === 'mcp-2');
    expect(toCanvas).toMatchObject({ destinationOverride: 'canvas' });
    expect(toCanvas).not.toHaveProperty('galleryBoardId');
    expect(socket.sent.map(({ payload }) => (payload as { skipped: unknown }).skipped)).toEqual([[], []]);

    runtime.dispose();
  });

  it('tells the backend why the panel did not submit', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    invocationApi.submitActiveInvocation.mockImplementation(
      ({ onSkipped }: { onSkipped: (reason: string) => void }) => {
        onSkipped('invalid');
        return Promise.resolve();
      }
    );
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', { ...event({ positive_prompt: 'a fox' }), invoke_id: 'mcp-1' });
    await flush();
    await flush();

    expect(socket.sent).toEqual([
      { event: 'invoke_failed', payload: { invoke_id: 'mcp-1', reason: 'invalid', skipped: [] } },
    ]);

    runtime.dispose();
  });

  it('applies the event to the project that was active when it arrived', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const firstProjectId = store.queries.getSnapshot().activeProject.id;
    let releaseModels: () => void = () => {};
    modelsApi.ensureModelsLoaded.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          releaseModels = resolve;
        })
    );
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'for the first project' }));
    const secondProject = store.commands.projects.create();
    expect(store.queries.getSnapshot().activeProject.id).toBe(secondProject.id);

    await flush();
    releaseModels();
    await flush();

    expect(promptOf(store, firstProjectId)).toBe('for the first project');
    expect(promptOf(store, secondProject.id)).toBeUndefined();
    expect(store.queries.getSnapshot().notifications.at(-1)).toEqual(
      expect.objectContaining({ kind: 'success', title: 'widgets.gallery.itemActions.recall.parameters.applied' })
    );

    runtime.dispose();
  });

  it('applies replayed events first, each to the project recorded for it', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const firstProjectId = store.queries.getSnapshot().activeProject.id;
    const secondProject = store.commands.projects.create();
    const runtime = createRuntime(store, socket.hub, {
      replay: [
        { payload: event({ positive_prompt: 'buffered' }), projectId: firstProjectId, receivedAt: performance.now() },
      ],
    });

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'live' }));
    await flush();

    expect(promptOf(store, firstProjectId)).toBe('buffered');
    expect(promptOf(store, secondProject.id)).toBe('live');

    runtime.dispose();
  });

  it('applies events in arrival order so an append sees the replace before it', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ reference_images: [{ image: image('replace.png') }] }));
    socket.emit(
      'recall_parameters_updated',
      event({ append: true, reference_images: [{ image: image('append.png') }] })
    );
    await flush();

    const project = store.queries.getProject(projectId);
    expect(project && referenceNames(getProjectWidgetValues(project, 'generate'))).toEqual([
      'replace.png',
      'append.png',
    ]);

    runtime.dispose();
  });

  it('ignores other users’ events in multi-user mode', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const runtime = createRuntime(store, socket.hub, { getSessionUserId: () => 'owner' });

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'someone else' }, 'other-user'));
    socket.emit('recall_parameters_updated', event({ positive_prompt: 'mine' }, 'owner'));
    await flush();

    expect(promptOf(store, projectId)).toBe('mine');
    expect(store.queries.getSnapshot().notifications).toHaveLength(1);

    runtime.dispose();
  });

  it('ignores malformed payloads', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', { queue_id: 'default', user_id: 'owner' });
    await flush();

    expect(promptOf(store, projectId)).toBeUndefined();
    expect(store.queries.getSnapshot().notifications).toEqual([]);

    runtime.dispose();
  });

  it('drops work for an account scope that expired before it ran', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'stale' }));
    accountLifecycle.activate('other-account');
    await flush();

    expect(promptOf(store, projectId)).toBeUndefined();
    expect(store.queries.getSnapshot().notifications).toEqual([]);

    runtime.dispose();
  });

  it('detaches on dispose and ignores later events', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    const runtime = createRuntime(store, socket.hub);

    expect(socket.handlerCount()).toBe(1);
    runtime.dispose();
    runtime.dispose();
    expect(socket.handlerCount()).toBe(0);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'after dispose' }));
    await flush();

    expect(promptOf(store, projectId)).toBeUndefined();
  });

  it('reports a model catalog failure and still applies the next event', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    modelsApi.getModelsSnapshot.mockReturnValueOnce(
      snapshot({ error: 'catalog offline', models: [], status: 'error' })
    );
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'unreachable' }));
    await flush();

    expect(promptOf(store, projectId)).toBeUndefined();
    expect(store.queries.getSnapshot().notifications.at(-1)).toEqual(
      expect.objectContaining({ kind: 'error', message: 'catalog offline' })
    );

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'after recovery' }));
    await flush();

    expect(promptOf(store, projectId)).toBe('after recovery');

    runtime.dispose();
  });

  it('keeps the chain alive when applying one event throws', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    modelsApi.ensureModelsLoaded.mockRejectedValueOnce(new Error('unexpected'));
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'first' }));
    socket.emit('recall_parameters_updated', event({ positive_prompt: 'second' }));
    await flush();

    expect(store.queries.getSnapshot().notifications).toContainEqual(
      expect.objectContaining({ kind: 'error', message: 'unexpected' })
    );
    expect(promptOf(store, projectId)).toBe('second');

    runtime.dispose();
  });

  it('brings the Generate widget to the front once a recall applies', async () => {
    const store = createWorkbenchStore();
    const socket = createFakeSocketHub();
    const projectId = store.queries.getSnapshot().activeProject.id;
    store.commands.widgets.open({ projectId, region: 'left', widgetId: 'generate' });
    store.commands.widgets.open({ projectId, region: 'left', widgetId: 'video' });
    const activeType = () => {
      const project = store.queries.getProject(projectId)!;
      const active = project.widgetRegions.left.activeInstanceId;
      return active ? project.widgetInstances[active]?.typeId : undefined;
    };
    expect(activeType()).toBe('video');
    const runtime = createRuntime(store, socket.hub);

    socket.emit('recall_parameters_updated', event({ positive_prompt: 'a lighthouse' }));
    await flush();

    expect(activeType()).toBe('generate');

    runtime.dispose();
  });
});
