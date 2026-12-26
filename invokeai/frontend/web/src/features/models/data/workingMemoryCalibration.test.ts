import type { ModelConfig } from '@features/models/core/types';
import type {
  CalibrationGraphCompiler,
  WorkingMemoryPlan,
  WorkingMemoryRunCreated,
} from '@features/models/core/workingMemory';
import type { ConnectionListener } from '@platform/transport/socketHub';

import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type * as ModelsApi from './api';
import type { CalibrateRequest } from './workingMemoryApi';

const hub = vi.hoisted(() => ({ statusChanged: null as ((payload: unknown) => void) | null }));

vi.mock('@platform/transport/socketHub', () => ({
  socketHub: {
    on: (event: string, listener: (payload: unknown) => void) => {
      if (event === 'queue_item_status_changed') {
        hub.statusChanged = listener;
      }
      return () => {
        hub.statusChanged = null;
      };
    },
    onConnectionChange: (listener: ConnectionListener) => {
      listener('connected');
      return () => undefined;
    },
  },
}));

const api = vi.hoisted(() => ({
  acknowledgeCalibrationEnqueue: vi.fn((_idempotencyKey: string, _signal?: AbortSignal) => Promise.resolve()),
  calibrateWorkingMemory:
    vi.fn<(modelKey: string, request: CalibrateRequest, signal?: AbortSignal) => Promise<WorkingMemoryRunCreated>>(),
  cancelCalibrationRun: vi.fn(),
  getWorkingMemoryPlan: vi.fn(),
  getWorkingMemoryStatus: vi.fn(),
  getWorkingMemorySummary: vi.fn(),
  resetWorkingMemory: vi.fn(),
}));

vi.mock('./workingMemoryApi', () => api);

const library = vi.hoisted(() => ({ models: [] as unknown[] }));

vi.mock('./api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  listMissingModels: () => Promise.resolve([]),
  listModels: () => Promise.resolve(library.models),
}));

const { attachWorkingMemoryRealtime, compileWorkingMemoryPlan, startCalibration } =
  await import('./workingMemoryCalibration');
const { workingMemoryKeys } = await import('./workingMemoryQueries');
const { setModelsSnapshotForTests } = await import('./modelsStore');
const { calibrationRunOrigin } = await import('@features/models/core/workingMemory');
const { accountLifecycle, captureAccountScope } = await import('@platform/state/accountLifecycle');
const { ApiError } = await import('@platform/transport/http');

let queryClient: QueryClient;
let detach: () => void;

beforeEach(() => {
  accountLifecycle.activate('wm-realtime-test', ':user:wm-realtime-test');
  queryClient = new QueryClient();
  detach = attachWorkingMemoryRealtime(queryClient);
});

afterEach(() => {
  detach();
  queryClient.clear();
  accountLifecycle.invalidate();
  vi.useRealTimers();
  vi.clearAllMocks();
});

it("marks every model's plan stale when a calibration item changes status, without reading one then", () => {
  const owner = captureAccountScope();
  const plans = [workingMemoryKeys.plan(owner, 'sdxl'), workingMemoryKeys.plan(owner, 'flux')];
  const read = vi.fn(() => Promise.resolve({}));
  const unsubscribe = plans.map((key) => {
    queryClient.setQueryData(key, { supported: true });
    return new QueryObserver(queryClient, { queryFn: read, queryKey: key, staleTime: Infinity }).subscribe(
      () => undefined
    );
  });

  hub.statusChanged?.({ origin: 'generation' });
  expect(plans.map((key) => queryClient.getQueryState(key)?.isInvalidated)).toEqual([false, false]);

  hub.statusChanged?.({ origin: calibrationRunOrigin('run-1'), status: 'completed' });

  expect(plans.map((key) => queryClient.getQueryState(key)?.isInvalidated)).toEqual([true, true]);
  expect(read).not.toHaveBeenCalled();
  for (const stop of unsubscribe) {
    stop();
  }
});

/** Shows a plan, a summary and the status, as an open section does, and counts their reads. */
const showWorkingMemory = (status: object = { device_classes: [] }) => {
  const owner = captureAccountScope();
  const shown = [
    { data: { supported: true }, key: workingMemoryKeys.plan(owner, 'sdxl') },
    { data: { runs: [] }, key: workingMemoryKeys.summary(owner, 'sdxl') },
    { data: status, key: workingMemoryKeys.status(owner) },
  ].map(({ data, key }) => {
    const read = vi.fn(() => Promise.resolve(data));
    queryClient.setQueryData(key, data);
    const stop = new QueryObserver(queryClient, { queryFn: read, queryKey: key, staleTime: Infinity }).subscribe(
      () => undefined
    );

    return { key, read, stop };
  });

  return {
    isPlanStale: () => queryClient.getQueryState(shown[0]!.key)?.isInvalidated,
    reads: () => shown.map(({ read }) => read.mock.calls.length),
    stop: () => shown.forEach(({ stop }) => stop()),
  };
};

const changeLibrary = () => setModelsSnapshotForTests({ models: [] });

it('reads plans, summaries and status again when the model library changes', async () => {
  const shown = showWorkingMemory();

  changeLibrary();

  await vi.waitFor(() => expect(shown.reads()).toEqual([1, 1, 1]));
  shown.stop();
});

it('leaves a plan stale and unread when the library changes while the status lists a running run', async () => {
  const shown = showWorkingMemory({ device_classes: [{ is_current: true, runs: [{ status: 'running' }] }] });

  changeLibrary();

  await vi.waitFor(() => expect(shown.reads()).toEqual([0, 1, 1]));
  expect(shown.isPlanStale()).toBe(true);
  shown.stop();
});

describe('posting the steps of a calibration', () => {
  const MODEL_KEY = 'sdxl';
  // One case, one warm-up and two measured runs: three steps.
  const PLAN: WorkingMemoryPlan = {
    calibrated_through: null,
    cases: [
      {
        components: {},
        estimator: 'sdxl_vae_decode',
        height: 512,
        id: 'sdxl_vae_decode-decode-fp16-512x512',
        line: 'decode_fp16',
        mode: 'txt2img',
        model_key: MODEL_KEY,
        negative_prompt: '',
        positive_prompt: 'a lake',
        seed: 1,
        settings: { vaePrecision: 'fp16' },
        steps: 2,
        width: 512,
      },
    ],
    device_class: { id: '0123456789abcdef', name: 'Fixture GPU' },
    estimated_seconds: 60,
    estimators: ['sdxl_vae_decode'],
    model_key: MODEL_KEY,
    not_covered: [],
    reason: null,
    repetitions: { measured: 2, warm_up: 1 },
    shared_with: [],
    supported: true,
  };
  const graphs = PLAN.cases.map((item) => ({ caseId: item.id, data: [], graph: { id: item.id }, models: {} }));

  const serve = (failure: InstanceType<typeof ApiError>, times = 1) => {
    const queued = new Map<string, WorkingMemoryRunCreated>();
    let firstKeyRequests = 0;
    api.calibrateWorkingMemory.mockImplementation((_modelKey, request) => {
      const known = queued.get(request.idempotencyKey);
      const created = known ?? {
        device_class_id: PLAN.device_class!.id,
        item_ids: [queued.size + 1],
        run_id: `run-${String(queued.size + 1)}`,
      };
      queued.set(request.idempotencyKey, created);

      if (queued.size === 1) {
        firstKeyRequests += 1;
      }
      return queued.size === 1 && firstKeyRequests <= times ? Promise.reject(failure) : Promise.resolve(created);
    });
    return queued;
  };

  const postedKeys = () => api.calibrateWorkingMemory.mock.calls.map(([, request]) => request.idempotencyKey);

  it('leaves a plan unread when the library changes while this tab is still queuing a run', async () => {
    const shown = showWorkingMemory();
    api.calibrateWorkingMemory.mockImplementation(() => new Promise(() => {}));
    void startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });

    changeLibrary();

    await vi.waitFor(() => expect(shown.reads()).toEqual([0, 1, 1]));
    expect(shown.isPlanStale()).toBe(true);
    shown.stop();
  });

  it('names the attempt and the step count it plans on every step, so the server can tell an aborted attempt', async () => {
    serve(new ApiError('{"detail":"unused"}', 503), 0);

    await startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });

    const requests = api.calibrateWorkingMemory.mock.calls.map(([, request]) => request);
    expect(requests).toHaveLength(3);
    expect(requests.map((request) => request.attemptSteps)).toEqual([3, 3, 3]);
    expect(new Set(requests.map((request) => request.attemptId)).size).toBe(1);
  });

  it('posts the identities of the records the graphs compiled over, not of a later read', async () => {
    serve(new ApiError('{"detail":"unused"}', 503), 0);
    const record = (variant: string) =>
      ({
        base: 'flux2',
        format: 'diffusers',
        hash: 'blake3:flux2',
        key: MODEL_KEY,
        name: 'FLUX.2',
        type: 'main',
        variant,
      }) as ModelConfig;
    const compile: CalibrationGraphCompiler = async (cases, models) => {
      const [model] = await models;
      const named = { base: model!.base, hash: model!.hash, key: model!.key, name: model!.name, type: model!.type };
      library.models = [record('klein_9b')];

      return cases.map((item) => ({
        caseId: item.id,
        data: [],
        graph: { id: item.id, nodes: { loader: { id: 'loader', model: named, type: 'flux2_model_loader' } } },
      }));
    };
    library.models = [record('klein_4b')];
    const compiled = await compileWorkingMemoryPlan(compile, PLAN);
    await startCalibration({ graphs: compiled, modelKey: MODEL_KEY, plan: PLAN, queryClient });

    const posted = api.calibrateWorkingMemory.mock.calls.map(([, request]) => request.graphModels);
    const compiledIdentity = {
      base: 'flux2',
      format: 'diffusers',
      hash: 'blake3:flux2',
      type: 'main',
      variant: 'klein_4b',
    };
    expect(posted).toEqual([1, 2, 3].map(() => ({ [MODEL_KEY]: compiledIdentity })));
  });

  it('repeats a step the server answered with 503 after queuing it, with the same key, then posts the later steps', async () => {
    vi.useFakeTimers();
    const queued = serve(new ApiError('{"detail":"The calibration store is locked"}', 503));

    const started = startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });
    await vi.runAllTimersAsync();
    await started;

    const keys = postedKeys();
    expect(keys).toHaveLength(4);
    expect(keys[1]).toBe(keys[0]);
    expect(new Set(keys).size).toBe(3);
    expect(queued.size).toBe(3);
    expect(api.acknowledgeCalibrationEnqueue.mock.calls.map(([key]) => key)).toEqual([...new Set(keys)]);
  });

  it('gives up on a step the server keeps answering with 503 after three requests, posting no later step', async () => {
    vi.useFakeTimers();
    serve(new ApiError('{"detail":"The calibration store is locked"}', 503), Infinity);

    const started = startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });
    await vi.runAllTimersAsync();
    await started;

    const keys = postedKeys();
    expect(keys).toHaveLength(3);
    expect(new Set(keys).size).toBe(1);
    expect(api.acknowledgeCalibrationEnqueue).not.toHaveBeenCalled();
  });

  it('stops at any other answer of the server without repeating it or posting the later steps', async () => {
    vi.useFakeTimers();
    serve(new ApiError('{"detail":"The queue has no room for the run"}', 409));

    const started = startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });
    await vi.runAllTimersAsync();
    await started;

    expect(postedKeys()).toHaveLength(1);
    expect(api.acknowledgeCalibrationEnqueue).not.toHaveBeenCalled();
  });
});
