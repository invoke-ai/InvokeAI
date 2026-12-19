import type { SocketHub } from '@platform/transport/socketHub';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { createLiveCanvasEngines } from '@workbench/projects/projectAssets';
import { describe, expect, it, vi } from 'vitest';

import {
  attachCanvasRecallRequestRuntime,
  attachRecallParametersRuntime,
  attachVideoRecallRuntime,
} from './recallParametersBridge';

type SocketHandler = (payload: never) => void;

const createFakeSocketHub = () => {
  const handlers = new Map<string, Set<SocketHandler>>();
  const hub: Pick<SocketHub, 'on'> = {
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
  };
};

type RuntimeOptions = { hub: Pick<SocketHub, 'on'>; replay?: readonly { payload: unknown; projectId: string }[] };

const createDeps = () => {
  const reportError = vi.fn();
  const received: { payload: unknown; projectId: string }[] = [];
  const dispose = vi.fn();
  const active = { id: 'project-1' };
  const createRecallParametersRuntime = vi.fn(({ hub, replay = [] }: RuntimeOptions) => {
    received.push(...replay);
    const detach = hub.on('recall_parameters_updated', (payload: unknown) => {
      received.push({ payload, projectId: active.id });
    });
    dispose.mockImplementation(detach);
    return { dispose };
  });

  return {
    active,
    commands: {
      canvas: {} as WorkbenchCommands['canvas'],
      generation: {} as WorkbenchCommands['generation'],
      notifications: { add: vi.fn(), reportError } as unknown as WorkbenchCommands['notifications'],
      widgets: {} as WorkbenchCommands['widgets'],
    },
    createRecallParametersRuntime,
    dispose,
    liveEngines: createLiveCanvasEngines(),
    queries: {
      getProject: () => null,
      getSnapshot: () => ({ activeProject: active }),
    } as unknown as Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>,
    received,
    reveal: { getWidgetsForRegion: () => [], isEditingText: () => false },
    t: ((key: string) => key) as unknown as TFunction,
    reportError,
  };
};

const event = (parameters: Record<string, unknown>) => ({ parameters, queue_id: 'default', user_id: 'owner' });
const stepsOf = (entry: { payload: unknown }) => (entry.payload as { parameters: { steps: number } }).parameters.steps;

const flush = () =>
  new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });

describe('attachRecallParametersRuntime', () => {
  it('loads the runtime on the first event and hands over buffered events with their arrival project', async () => {
    const socket = createFakeSocketHub();
    const deps = createDeps();
    let release: (module: {
      createRecallParametersRuntime: typeof deps.createRecallParametersRuntime;
    }) => void = () => {};
    const load = vi.fn(
      () =>
        new Promise<{ createRecallParametersRuntime: typeof deps.createRecallParametersRuntime }>((resolve) => {
          release = resolve;
        })
    );
    const getSessionUserId = () => 'owner';
    const bridge = attachRecallParametersRuntime({ ...deps, getSessionUserId, hub: socket.hub, load });

    expect(load).not.toHaveBeenCalled();

    socket.emit('recall_parameters_updated', event({ steps: 1 }));
    deps.active.id = 'project-2';
    socket.emit('recall_parameters_updated', event({ steps: 2 }));
    expect(load).toHaveBeenCalledTimes(1);

    release({ createRecallParametersRuntime: deps.createRecallParametersRuntime });
    await flush();
    // The multi-user fence must survive the lazy hand-over: admins receive other users' recall events.
    expect(deps.createRecallParametersRuntime).toHaveBeenCalledWith(expect.objectContaining({ getSessionUserId }));
    socket.emit('recall_parameters_updated', event({ steps: 3 }));

    expect(deps.received.map((entry) => [stepsOf(entry), entry.projectId])).toEqual([
      [1, 'project-1'],
      [2, 'project-2'],
      [3, 'project-2'],
    ]);
    expect(socket.handlerCount()).toBe(1);

    bridge.dispose();
    expect(deps.dispose).toHaveBeenCalledTimes(1);
    expect(socket.handlerCount()).toBe(0);
  });

  it('never creates the runtime when disposed while the module is loading', async () => {
    const socket = createFakeSocketHub();
    const deps = createDeps();
    const bridge = attachRecallParametersRuntime({
      ...deps,
      hub: socket.hub,
      load: () => Promise.resolve({ createRecallParametersRuntime: deps.createRecallParametersRuntime }),
    });

    socket.emit('recall_parameters_updated', event({ steps: 1 }));
    bridge.dispose();
    await flush();

    expect(deps.createRecallParametersRuntime).not.toHaveBeenCalled();
    expect(socket.handlerCount()).toBe(0);
  });

  it('reports a failed load and retries it on the next event', async () => {
    const socket = createFakeSocketHub();
    const deps = createDeps();
    const load = vi
      .fn()
      .mockRejectedValueOnce(new Error('chunk unavailable'))
      .mockResolvedValueOnce({ createRecallParametersRuntime: deps.createRecallParametersRuntime });
    const bridge = attachRecallParametersRuntime({ ...deps, hub: socket.hub, load });

    socket.emit('recall_parameters_updated', event({ steps: 1 }));
    await flush();

    expect(deps.reportError).toHaveBeenCalledWith(
      expect.objectContaining({ area: 'recall-parameters', message: 'chunk unavailable', projectId: 'project-1' })
    );

    socket.emit('recall_parameters_updated', event({ steps: 2 }));
    await flush();

    expect(load).toHaveBeenCalledTimes(2);
    expect(deps.received.map(stepsOf)).toEqual([2]);

    bridge.dispose();
  });
});

describe('attachVideoRecallRuntime', () => {
  it('loads the video runtime on its own event only, handing over the arrival project', async () => {
    const socket = createFakeSocketHub();
    const deps = createDeps();
    const createVideoRecallRuntime = vi.fn(({ replay = [] }: RuntimeOptions) => {
      deps.received.push(...replay);
      return { dispose: deps.dispose };
    });
    const load = vi.fn(() => Promise.resolve({ createVideoRecallRuntime }));
    const getSessionUserId = () => 'owner';
    const bridge = attachVideoRecallRuntime({
      ...deps,
      getSessionUserId,
      hub: socket.hub,
      load,
    });

    socket.emit('recall_parameters_updated', event({ steps: 1 }));
    expect(load).not.toHaveBeenCalled();

    socket.emit('video_recall_requested', { action: 'initial_video', user_id: 'owner' });
    await flush();

    expect(load).toHaveBeenCalledTimes(1);
    expect(createVideoRecallRuntime).toHaveBeenCalledWith(
      expect.objectContaining({ getSessionUserId, reveal: deps.reveal })
    );
    expect(deps.received).toEqual([{ payload: { action: 'initial_video', user_id: 'owner' }, projectId: 'project-1' }]);

    bridge.dispose();
    expect(deps.dispose).toHaveBeenCalledTimes(1);
  });
});

describe('attachCanvasRecallRequestRuntime', () => {
  const createEditor = () => {
    const socket = createFakeSocketHub();
    const emit = vi.fn();
    let setStatus: (status: 'connected' | 'connecting' | 'disconnected') => void = () => undefined;
    const hub: Pick<SocketHub, 'emit' | 'on' | 'onConnectionChange'> = {
      emit,
      on: socket.hub.on,
      onConnectionChange: (handler) => {
        setStatus = handler;
        handler('connecting');
        return () => {
          setStatus = () => undefined;
        };
      },
    };
    const page = new EventTarget();
    const tab = Object.assign(new EventTarget(), {
      hasFocus: (): boolean => false,
      visibilityState: 'visible' as DocumentVisibilityState,
    });
    const clock = { now: 0 };
    const deps = createDeps();
    const attach = (load: Parameters<typeof attachCanvasRecallRequestRuntime>[0]['load']) =>
      attachCanvasRecallRequestRuntime({
        ...deps,
        commands: deps.commands as unknown as Parameters<typeof attachCanvasRecallRequestRuntime>[0]['commands'],
        editor: { document: tab as unknown as Document, now: () => clock.now, window: page as unknown as Window },
        hub,
        liveEngines: createLiveCanvasEngines(),
        load,
        queries: deps.queries as unknown as Parameters<typeof attachCanvasRecallRequestRuntime>[0]['queries'],
      });
    return {
      attach,
      clock,
      emit,
      page,
      setStatus: (status: 'connected' | 'disconnected') => setStatus(status),
      socket,
      tab,
    };
  };
  const loading = () =>
    new Promise<never>(() => {
      // Still loading when the bridge closes.
    });

  it('answers buffered requests the runtime never received, after a failed load or a close', async () => {
    const { attach, emit, socket } = createEditor();
    const bridge = attach(() => Promise.reject(new Error('chunk unavailable')));

    socket.emit('canvas_recall_requested', { request_id: 'request-1', user_id: 'owner' });
    await flush();

    expect(emit).toHaveBeenCalledWith('canvas_recall_result', {
      reason: 'error',
      request_id: 'request-1',
      status: 'failed',
    });
    bridge.dispose();

    const pending = attach(loading);
    socket.emit('canvas_recall_requested', { request_id: 'request-2', user_id: 'owner' });
    pending.dispose();

    expect(emit).toHaveBeenLastCalledWith('canvas_recall_result', {
      reason: 'error',
      request_id: 'request-2',
      status: 'failed',
    });
    // Never connected, so never registered: nothing to unregister.
    expect(emit).toHaveBeenCalledTimes(2);
  });

  it('rejects requests beyond its bound at once, buffered while loading, and hands the rest over in order', async () => {
    const { attach, emit, socket } = createEditor();
    let release: (module: { createCanvasRecallRequestRuntime: never }) => void = () => undefined;
    const createCanvasRecallRequestRuntime = vi.fn(() => ({ dispose: () => undefined }));
    const bridge = attach(
      () =>
        new Promise((resolve) => {
          release = resolve;
        })
    );

    for (let index = 1; index <= 10; index += 1) {
      socket.emit('canvas_recall_requested', { request_id: `request-${index}`, user_id: 'owner' });
    }

    expect(emit.mock.calls).toEqual(
      [9, 10].map((index) => [
        'canvas_recall_result',
        { reason: 'editor_busy', request_id: `request-${index}`, status: 'failed' },
      ])
    );
    release({ createCanvasRecallRequestRuntime: createCanvasRecallRequestRuntime as never });
    await flush();
    expect(createCanvasRecallRequestRuntime).toHaveBeenCalledWith(
      expect.objectContaining({
        maxOutstanding: 8,
        replay: Array.from({ length: 8 }, (_, index) => ({
          payload: { request_id: `request-${index + 1}`, user_id: 'owner' },
          projectId: 'project-1',
        })),
      })
    );
    expect(emit).toHaveBeenCalledTimes(2);
    bridge.dispose();
  });

  it('answers pending requests before unregistering the editor on close', () => {
    const { attach, emit, setStatus, socket } = createEditor();
    const bridge = attach(loading);
    setStatus('connected');
    socket.emit('canvas_recall_requested', { request_id: 'request-1', user_id: 'owner' });

    bridge.dispose();

    expect(emit.mock.calls).toEqual([
      ['register_editor', { features: ['control_layers', 'update_layers'], focused: false, last_focused_at: null }],
      ['canvas_recall_result', { reason: 'error', request_id: 'request-1', status: 'failed' }],
      ['unregister_editor'],
    ]);
  });

  it('registers on each connect and focus change with when the tab last gained focus, kept across reconnects', () => {
    const { attach, clock, emit, page, setStatus, tab } = createEditor();
    tab.hasFocus = () => true;
    clock.now = 100;
    const bridge = attach(loading);
    page.dispatchEvent(new Event('focus'));
    expect(emit).not.toHaveBeenCalled();

    setStatus('connected');
    expect(emit).toHaveBeenLastCalledWith('register_editor', {
      features: ['control_layers', 'update_layers'],
      focused: true,
      last_focused_at: 100,
    });

    clock.now = 200;
    tab.hasFocus = () => false;
    page.dispatchEvent(new Event('blur'));
    expect(emit).toHaveBeenLastCalledWith('register_editor', {
      features: ['control_layers', 'update_layers'],
      focused: false,
      last_focused_at: 100,
    });

    clock.now = 300;
    tab.hasFocus = () => true;
    page.dispatchEvent(new Event('focus'));
    expect(emit).toHaveBeenLastCalledWith('register_editor', {
      features: ['control_layers', 'update_layers'],
      focused: true,
      last_focused_at: 300,
    });

    clock.now = 400;
    tab.visibilityState = 'hidden';
    tab.dispatchEvent(new Event('visibilitychange'));
    expect(emit).toHaveBeenLastCalledWith('register_editor', {
      features: ['control_layers', 'update_layers'],
      focused: false,
      last_focused_at: 300,
    });

    setStatus('disconnected');
    clock.now = 500;
    setStatus('connected');
    expect(emit).toHaveBeenLastCalledWith('register_editor', {
      features: ['control_layers', 'update_layers'],
      focused: false,
      last_focused_at: 300,
    });
    expect(emit).toHaveBeenCalledTimes(5);

    bridge.dispose();
    expect(emit).toHaveBeenLastCalledWith('unregister_editor');
    page.dispatchEvent(new Event('focus'));
    expect(emit).toHaveBeenCalledTimes(6);
  });

  it('does not unregister an editor whose socket is down', () => {
    const { attach, emit, setStatus } = createEditor();
    const bridge = attach(loading);
    setStatus('connected');
    setStatus('disconnected');

    bridge.dispose();

    expect(emit.mock.calls).toEqual([
      ['register_editor', { features: ['control_layers', 'update_layers'], focused: false, last_focused_at: null }],
    ]);
  });
});
