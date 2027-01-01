import type { ModelConfig } from '@features/models/core/types';
import type {
  CalibrationGraphCompiler,
  WorkingMemoryPlan,
  WorkingMemoryRunCreated,
} from '@features/models/core/workingMemory';
import type { ConnectionListener } from '@platform/transport/socketHub';

import { environmentManager, QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type * as ModelsApi from './api';
import type { CalibrateRequest } from './workingMemoryApi';

const hub = vi.hoisted(() => ({
  connection: null as ConnectionListener | null,
  statusChanged: null as ((payload: unknown) => void) | null,
  subscriptions: 0,
}));

vi.mock('@platform/transport/socketHub', () => ({
  socketHub: {
    on: (event: string, listener: (payload: unknown) => void) => {
      if (event === 'queue_item_status_changed') {
        hub.statusChanged = listener;
        hub.subscriptions += 1;
      }
      return () => {
        hub.statusChanged = null;
      };
    },
    onConnectionChange: (listener: ConnectionListener) => {
      hub.connection = listener;
      listener('connected');
      return () => {
        hub.connection = null;
      };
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

const {
  calibrationOnGpuNow,
  compileWorkingMemoryPlan,
  fetchCurrentWorkingMemoryPlan,
  refreshWorkingMemoryPlan,
  startCalibration,
  stopCalibration,
  watchWorkingMemory,
} = await import('./workingMemoryCalibration');
const {
  workingMemoryKeys,
  workingMemoryPlanQueryOptions,
  workingMemoryStatusQueryOptions,
  workingMemorySummaryQueryOptions,
} = await import('./workingMemoryQueries');
const { setModelsSnapshotForTests } = await import('./modelsStore');
const { calibrationRunOrigin } = await import('@features/models/core/workingMemory');
const { accountLifecycle, captureAccountScope } = await import('@platform/state/accountLifecycle');
const { queryClient: appQueryClient } = await import('@platform/query/client');
const { ApiError, sleep } = await import('@platform/transport/http');

let queryClient: QueryClient;

beforeEach(() => {
  hub.subscriptions = 0;
  accountLifecycle.activate('wm-realtime-test', ':user:wm-realtime-test');
  queryClient = new QueryClient();
  watchWorkingMemory(queryClient);
});

afterEach(() => {
  queryClient.clear();
  accountLifecycle.invalidate();
  vi.useRealTimers();
  environmentManager.setIsServer(() => typeof window === 'undefined');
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

/** What the fake server answers: `told` names the state it was asked in. */
const server = {
  isPlanBroken: false,
  isStatusBroken: false,
  running: [] as string[],
  /** The model whose attempt the status lists those runs under, on the current device class. */
  holder: null as string | null,
  /** The summary's runs, newest last. */
  runs: [] as { run_id: string; status: string }[],
  told: 'before',
};
const held: { reject: (error: Error) => void; resolve: () => void }[] = [];

const answerOf = {
  plan: () => ({ told: server.told }),
  status: () => ({
    device_classes: [
      {
        is_current: server.holder !== null,
        runs: server.running.map((run_id) => ({
          attempt_id: 'attempt-1',
          model_key: server.holder,
          run_id,
          status: 'running',
        })),
      },
    ],
    told: server.told,
  }),
  summary: () => ({
    runs: server.runs.map((run, index) => ({ ...run, created_at: `2026-01-01T00:00:0${index}Z` })),
    told: server.told,
  }),
};
const reads = {
  plan: api.getWorkingMemoryPlan,
  status: api.getWorkingMemoryStatus,
  summary: api.getWorkingMemorySummary,
};
type Read = keyof typeof reads;

const serve = (read: Read) =>
  reads[read].mockImplementation(() => {
    // Stops answering a read that repeats without bound, so that the test fails instead of the worker hanging.
    if (reads[read].mock.calls.length > 30) {
      return new Promise(() => {});
    }
    return (read === 'plan' && server.isPlanBroken) || (read === 'status' && server.isStatusBroken)
      ? Promise.reject(new ApiError('{"detail":"away"}', 503))
      : Promise.resolve(answerOf[read]());
  });
/** Answers with the state at the time of the request, once the test releases it. */
const hold = (read: Read) =>
  reads[read].mockImplementation(() => {
    const answer = answerOf[read]();

    return new Promise((resolve, reject) => {
      held.push({ reject, resolve: () => resolve(answer) });
    });
  });

beforeEach(() => {
  Object.assign(server, {
    isPlanBroken: false,
    isStatusBroken: false,
    running: [],
    holder: null,
    runs: [],
    told: 'before',
  });
  held.length = 0;
  serve('plan');
  serve('status');
  serve('summary');
});

const optionsOf = (read: Read, isConnected = true) =>
  read === 'plan'
    ? workingMemoryPlanQueryOptions('sdxl')
    : read === 'status'
      ? workingMemoryStatusQueryOptions({ isConnected })
      : workingMemorySummaryQueryOptions('sdxl', { isConnected, isSubmitting: false });

/** Observes queries as an open section does. */
const show = (shown: readonly Read[] = ['plan', 'summary', 'status'], isConnected = true) => {
  const observers = shown.map((read) => new QueryObserver(queryClient, optionsOf(read, isConnected) as never));
  const stops = observers.map((observer) => observer.subscribe(() => undefined));

  return {
    stop: () => stops.forEach((stop) => stop()),
    told: () => observers.map((observer) => (observer.getCurrentResult().data as { told?: string })?.told),
  };
};

const settle = async () => {
  for (let round = 0; round < 3; round += 1) {
    await sleep(0);
    await vi.waitFor(() => expect(queryClient.isFetching()).toBe(0));
  }
};
/** Requests since the last call, as [plan, summary, status]. */
const requests = () => {
  const counts = [reads.plan, reads.summary, reads.status].map((read) => read.mock.calls.length);

  Object.values(reads).forEach((read) => read.mockClear());
  return counts;
};
const changeLibrary = () => setModelsSnapshotForTests({ models: [] });
const reconnect = () => {
  hub.connection?.('disconnected');
  hub.connection?.('connected');
};

it('sends one request per query for a library change, and one for a reopened plan', async () => {
  const shown = show();
  await settle();
  requests();

  changeLibrary();
  await settle();
  expect(requests()).toEqual([1, 1, 1]);

  await refreshWorkingMemoryPlan(queryClient, 'sdxl');
  await settle();
  expect(requests()).toEqual([1, 0, 0]);
  shown.stop();
});

it.each([
  { change: changeLibrary, trigger: 'a library change' },
  { change: reconnect, trigger: 'a reconnect' },
])('defers the plan during a run and reads it outside one, after $trigger', async ({ change }) => {
  server.running = ['run-1'];
  const shown = show();
  await settle();
  requests();

  change();
  await settle();
  expect(requests()).toEqual([0, 1, 1]);

  server.running = [];
  await queryClient.refetchQueries(optionsOf('status'));
  await settle();
  requests();
  change();
  await settle();
  expect(requests()).toEqual([1, 1, 1]);
  shown.stop();
});

it('does not read a plan before the status has been read since the change', async () => {
  const shown = show(['plan', 'status']);
  await settle();
  requests();

  server.running = ['run-1'];
  hold('status');
  hub.statusChanged?.({ origin: calibrationRunOrigin('run-1') });
  await sleep(0);
  expect(reads.plan).not.toHaveBeenCalled();

  held[0]!.resolve();
  await settle();
  expect(reads.plan).not.toHaveBeenCalled();
  shown.stop();
});

it('asks again when the library changes before the first reads are answered, for every waiting reader', async () => {
  hold('plan');
  hold('summary');
  const shown = show(['summary']);
  const plan = fetchCurrentWorkingMemoryPlan(queryClient, 'sdxl');

  server.told = 'after';
  for (let change = 0; change < 20; change += 1) {
    changeLibrary();
  }
  serve('plan');
  serve('summary');
  held.forEach(({ resolve }) => resolve());

  expect(await plan).toEqual({ told: 'after' });
  await settle();
  expect(shown.told()).toEqual(['after']);
  expect(requests()).toEqual([2, 2, 0]);
  shown.stop();
});

it('asks again when the request that a change overtook fails, for a waiting reader too', async () => {
  hold('plan');
  const plan = fetchCurrentWorkingMemoryPlan(queryClient, 'sdxl');

  server.told = 'after';
  changeLibrary();
  serve('plan');
  held[0]!.reject(new ApiError('{"detail":"gone"}', 503));

  expect(await plan).toEqual({ told: 'after' });
});

it.each([1, 2, 3, 4])(
  'replaces an answer that arrived %i microtasks before a change, with and without cached data',
  async (ticks) => {
    for (const cached of [false, true]) {
      queryClient.removeQueries();
      held.length = 0;
      server.told = 'before';
      if (cached) {
        serve('plan');
        serve('summary');
      } else {
        hold('plan');
        hold('summary');
      }
      const shown = show();
      if (cached) {
        await settle();
        hold('plan');
        hold('summary');
        void queryClient.refetchQueries(optionsOf('plan'));
        void queryClient.refetchQueries(optionsOf('summary'));
      }

      held.forEach(({ resolve }) => resolve());
      for (let tick = 0; tick < ticks; tick += 1) {
        await Promise.resolve();
      }
      server.told = 'after';
      serve('plan');
      serve('summary');
      changeLibrary();
      held.forEach(({ resolve }) => resolve());
      await settle();

      expect(shown.told()).toEqual(['after', 'after', 'after']);
      shown.stop();
    }
  }
);

it.each([
  { abandoned: 'never answers', answers: false },
  { abandoned: 'answers all the same', answers: true },
])(
  'reads again what a section left behind with a change it had not seen, when its request $abandoned',
  async ({ answers }) => {
    server.running = ['run-1'];
    show().stop();
    await settle();
    const first = show();
    await settle();
    first.stop();

    hold('status');
    void calibrationOnGpuNow(queryClient).catch(() => undefined);
    server.running = [];
    server.told = 'after';
    hub.statusChanged?.({ origin: calibrationRunOrigin('run-1') });
    // Attaching to the request under way and leaving it restores the query as it was before that request.
    show(['status']).stop();
    serve('status');
    if (answers) {
      held[0]!.resolve();
      await settle();
    }

    const shown = show();
    await settle();
    expect(shown.told()).toEqual(['after', 'after', 'after']);
    shown.stop();
  }
);

it.each([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])(
  'keeps no restored answer as current when a section leaves %i microtasks after the repeated one',
  async (ticks) => {
    const first = show(['status']);
    await settle();
    first.stop();
    hold('status');
    void calibrationOnGpuNow(queryClient).catch(() => undefined);
    server.told = 'after';
    changeLibrary();
    const left = show(['status']);
    held[0]!.resolve();
    await vi.waitFor(() => expect(held).toHaveLength(2));
    held[1]!.resolve();
    for (let tick = 0; tick < ticks; tick += 1) {
      await Promise.resolve();
    }
    left.stop();
    serve('status');
    await settle();

    const shown = show(['status']);
    await settle();
    expect(shown.told()).toEqual(['after']);
    shown.stop();
  }
);

it.each([
  { answer: 'an answer', fails: false },
  { answer: 'a failure', fails: true },
])('does not repeat an abandoned request that ends in $answer', async ({ fails }) => {
  hold('summary');
  show(['summary']).stop();
  changeLibrary();
  if (fails) {
    held[0]!.reject(new ApiError('{"detail":"gone"}', 503));
  } else {
    held[0]!.resolve();
  }
  await settle();

  expect(reads.summary).toHaveBeenCalledTimes(1);
});

it('treats a run that ended as a change, though another one has started since', async () => {
  server.running = ['run-b'];
  const shown = show();
  await settle();
  changeLibrary();
  await settle();
  requests();

  server.running = ['run-c'];
  server.told = 'after';
  hold('status');
  void queryClient.refetchQueries(optionsOf('status'));
  serve('status');
  held[0]!.resolve();
  await settle();
  expect(shown.told()).toEqual(['before', 'after', 'after']);
  expect(reads.plan).not.toHaveBeenCalled();

  server.running = [];
  await queryClient.refetchQueries(optionsOf('status'));
  await settle();
  expect(shown.told()).toEqual(['after', 'after', 'after']);
  expect(reads.plan).toHaveBeenCalledTimes(1);
  shown.stop();
});

it('reads no plan while the last status read has failed', async () => {
  const shown = show(['plan', 'status']);
  await settle();
  requests();

  server.isStatusBroken = true;
  changeLibrary();
  await settle();

  expect(reads.plan).not.toHaveBeenCalled();
  shown.stop();
});

it.each([
  { change: changeLibrary, trigger: 'a library change' },
  { change: reconnect, trigger: 'a reconnect' },
])('reads a failed plan again, once, after $trigger', async ({ change }) => {
  server.isPlanBroken = true;
  const shown = show();
  await settle();
  requests();

  change();
  await settle();
  expect(requests()).toEqual([1, 1, 1]);
  change();
  await settle();
  expect(requests()).toEqual([1, 1, 1]);

  server.isPlanBroken = false;
  server.told = 'after';
  change();
  await settle();
  expect(shown.told()).toEqual(['after', 'after', 'after']);
  shown.stop();
});

it.each([
  { end: 'its queue event', isConnected: true },
  { end: 'a status poll alone, without a socket', isConnected: false },
])('reads summaries and plan once a run has ended: $end', async ({ isConnected }) => {
  // Outside a browser TanStack Query runs no poll; its interval is stepped rather than waited out.
  environmentManager.setIsServer(() => false);
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
  server.running = ['run-1'];
  const shown = show(['plan', 'summary', 'status'], isConnected);
  await settle();
  changeLibrary();
  await settle();
  requests();

  server.running = [];
  server.told = 'after';
  if (isConnected) {
    hub.statusChanged?.({ origin: calibrationRunOrigin('run-1') });
  } else {
    await vi.advanceTimersByTimeAsync(2_000);
  }
  await settle();

  expect(shown.told()).toEqual(['after', 'after', 'after']);
  expect(reads.plan).toHaveBeenCalledTimes(1);
  shown.stop();
});

it('cancels the runs left, newest first, when one ends while Stop waits for the summary', async () => {
  const running = (run_id: string) => ({ run_id, status: 'running' });
  server.runs = [running('run-1'), running('run-2'), running('run-3')];
  server.running = ['run-1', 'run-2', 'run-3'];
  const shown = show(['summary', 'status']);
  await settle();

  hold('summary');
  const stopped = stopCalibration({ modelKey: 'sdxl', queryClient });
  server.runs = [{ run_id: 'run-1', status: 'completed' }, running('run-2'), running('run-3')];
  server.running = ['run-2', 'run-3'];
  // The event is one change; the status it has read again, without run-1, is a second.
  hub.statusChanged?.({ origin: calibrationRunOrigin('run-1'), status: 'completed' });
  await sleep(0);
  serve('summary');
  held.forEach(({ resolve }) => resolve());

  await stopped;
  expect(api.cancelCalibrationRun.mock.calls.map(([runId]) => runId)).toEqual(['run-3', 'run-2']);
  shown.stop();
});

it('answers the running check before a start though two changes arrive during its status read', async () => {
  const shown = show(['status']);
  await settle();

  hold('status');
  const busy = calibrationOnGpuNow(queryClient);
  // A run that starts once that request is under way, so only a later one lists it.
  server.running = ['run-1'];
  server.holder = 'flux';
  changeLibrary();
  // In separate tasks: a restart per change would reject the reader only then.
  await sleep(0);
  changeLibrary();
  serve('status');
  held.forEach(({ resolve }) => resolve());

  await expect(busy).resolves.toBe('flux');
  shown.stop();
});

/** Three running steps of one attempt, cached as an open section holds them. */
const showThreeRuns = async () => {
  const running = (run_id: string) => ({ run_id, status: 'running' });
  server.runs = [running('run-1'), running('run-2'), running('run-3')];
  server.running = ['run-1', 'run-2', 'run-3'];
  const shown = show(['summary', 'status']);
  await settle();
  return shown;
};
const canceledRuns = () => api.cancelCalibrationRun.mock.calls.map(([runId]) => runId);
/** Retries as in the app, which the recovery of a read that no change ends relies on. */
const useAppRetries = () => {
  queryClient.clear();
  queryClient = new QueryClient({ defaultOptions: appQueryClient.getDefaultOptions() });
  watchWorkingMemory(queryClient);
};
const stopAndNote = () => {
  const stop = { isSettled: false };
  void stopCalibration({ modelKey: 'sdxl', queryClient }).then(() => {
    stop.isSettled = true;
  });
  return stop;
};

it.each(['summary', 'status'] as const)(
  'cancels each running run at once, newest first, though a %s poll from before a reconnect never answers',
  async (stalled) => {
    const shown = await showThreeRuns();

    vi.useFakeTimers();
    hold(stalled);
    void queryClient.refetchQueries(optionsOf(stalled));
    serve(stalled);
    expect(held).toHaveLength(1);
    reconnect();
    const stop = stopAndNote();
    // Runs what is due now; the clock does not move, so no deadline can end the held poll.
    await vi.advanceTimersByTimeAsync(0);

    expect(canceledRuns()).toEqual(['run-3', 'run-2', 'run-1']);
    expect(stop.isSettled).toBe(true);
    shown.stop();
  }
);

it('gives up on a summary poll that never answers and that no change ends, so Stop cancels the runs', async () => {
  useAppRetries();
  const shown = await showThreeRuns();

  vi.useFakeTimers();
  hold('summary');
  void queryClient.refetchQueries(optionsOf('summary'));
  serve('summary');
  const stop = stopAndNote();
  await vi.advanceTimersByTimeAsync(30_000);
  expect(canceledRuns()).toEqual([]);

  await vi.advanceTimersByTimeAsync(30_000);
  expect(canceledRuns()).toEqual(['run-3', 'run-2', 'run-1']);
  expect(stop.isSettled).toBe(true);
  shown.stop();
});

it.each(['summary', 'status'] as const)(
  'waits for the %s read after the cancels, and gives up on one that never answers',
  async (stalled) => {
    useAppRetries();
    const shown = await showThreeRuns();

    vi.useFakeTimers();
    api.cancelCalibrationRun.mockImplementationOnce(() => {
      hold(stalled);
      return Promise.resolve();
    });
    const stop = stopAndNote();
    await vi.advanceTimersByTimeAsync(0);
    serve(stalled);
    expect(held).toHaveLength(1);
    expect(canceledRuns()).toEqual(['run-3', 'run-2', 'run-1']);
    expect(stop.isSettled).toBe(false);

    await vi.advanceTimersByTimeAsync(60_000);
    expect(stop.isSettled).toBe(true);
    expect(canceledRuns()).toEqual(['run-3', 'run-2', 'run-1']);
    shown.stop();
  }
);

it('answers the running check before a start once a status poll that never answers is given up', async () => {
  useAppRetries();
  server.running = ['run-1'];
  server.holder = 'flux';
  const shown = show(['status']);
  await settle();

  vi.useFakeTimers();
  hold('status');
  void queryClient.refetchQueries(optionsOf('status'));
  serve('status');
  let busy: string | null | undefined;
  void calibrationOnGpuNow(queryClient).then((modelKey) => {
    busy = modelKey;
  });
  await vi.advanceTimersByTimeAsync(60_000);

  expect(busy).toBe('flux');
  shown.stop();
});

it('ends a plan read from before a reconnect that never answers, and asks again at once', async () => {
  const shown = show(['plan', 'status']);
  await settle();

  vi.useFakeTimers();
  server.told = 'after';
  hold('plan');
  let answer: unknown;
  void fetchCurrentWorkingMemoryPlan(queryClient, 'sdxl').then((plan) => {
    answer = plan;
  });
  serve('plan');
  reconnect();
  await vi.advanceTimersByTimeAsync(0);

  expect(answer).toEqual({ told: 'after' });
  shown.stop();
});

it('gives up on a plan read that never answers and that no change ends, and asks again', async () => {
  useAppRetries();
  vi.useFakeTimers();
  hold('plan');
  let answer: unknown;
  void fetchCurrentWorkingMemoryPlan(queryClient, 'sdxl').then((plan) => {
    answer = plan;
  });
  serve('plan');
  await vi.advanceTimersByTimeAsync(180_000);

  expect(answer).toEqual({ told: 'before' });
});

// The server answers 503 only after 30 s on a locked calibration store, and a plan also after that wait and a look over
// every model's files: reads that old are still alive.
it.each([
  { age: 31_000, read: 'status' },
  { age: 61_000, read: 'plan' },
] as const)('still waits for a $read that has been out for $age ms', async ({ age, read }) => {
  vi.useFakeTimers();
  hold(read);
  let answer: unknown;
  void queryClient.fetchQuery(optionsOf(read) as never).then((data) => {
    answer = data;
  });
  await vi.advanceTimersByTimeAsync(age);
  held[0]!.resolve();
  await vi.advanceTimersByTimeAsync(0);

  expect(answer).toMatchObject({ told: 'before' });
  expect(reads[read]).toHaveBeenCalledTimes(1);
});

// The request is over by then, so ending it does nothing: only the repeat keeps its answer from the caller.
it('repeats a request whose answer arrived just before a change and was not processed yet', async () => {
  hold('status');
  const busy = calibrationOnGpuNow(queryClient);
  server.running = ['run-1'];
  server.holder = 'flux';
  serve('status');
  held[0]!.resolve();
  await Promise.resolve();
  changeLibrary();

  await expect(busy).resolves.toBe('flux');
});

it('aborts a read under way when its query is cancelled or the account changes, and does not repeat it', async () => {
  hold('status');
  const signalOfRead = (read: number) => reads.status.mock.calls[read]![0] as AbortSignal;
  const fetchStatus = () => void queryClient.fetchQuery(workingMemoryStatusQueryOptions()).catch(() => undefined);

  fetchStatus();
  await queryClient.cancelQueries();
  expect(signalOfRead(0).aborted).toBe(true);
  await sleep(0);
  expect(reads.status).toHaveBeenCalledTimes(1);

  fetchStatus();
  accountLifecycle.invalidate();
  expect(signalOfRead(1).aborted).toBe(true);
  await sleep(0);
  expect(reads.status).toHaveBeenCalledTimes(2);
});

it('listens once per query client, and not at all after the account changed', () => {
  watchWorkingMemory(queryClient);
  expect(hub.subscriptions).toBe(1);

  accountLifecycle.invalidate();

  expect(hub.statusChanged).toBeNull();
  expect(hub.connection).toBeNull();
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
        planned_decode: { dtype: 'fp16', vae_key: 'sdxl-vae' },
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

  const failFirstStep = (failure: InstanceType<typeof ApiError>, times = 1) => {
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
    const shown = show();
    await settle();
    requests();
    api.calibrateWorkingMemory.mockImplementation(() => new Promise(() => {}));
    void startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });

    changeLibrary();
    await settle();

    expect(requests()).toEqual([0, 1, 1]);
    shown.stop();
  });

  it('names the attempt and the step count it plans on every step, so the server can tell an aborted attempt', async () => {
    failFirstStep(new ApiError('{"detail":"unused"}', 503), 0);

    await startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });

    const requests = api.calibrateWorkingMemory.mock.calls.map(([, request]) => request);
    expect(requests).toHaveLength(3);
    expect(requests.map((request) => request.attemptSteps)).toEqual([3, 3, 3]);
    expect(new Set(requests.map((request) => request.attemptId)).size).toBe(1);
  });

  it('sends every step with the decode dtype and VAE its case was sized for, so the server can refuse a stale one', async () => {
    failFirstStep(new ApiError('{"detail":"unused"}', 503), 0);

    await startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });

    const posted = api.calibrateWorkingMemory.mock.calls.map(([, request]) => request.plannedDecode);
    expect(posted).toEqual([1, 2, 3].map(() => ({ dtype: 'fp16', vae_key: 'sdxl-vae' })));
  });

  it('posts the identities of the records the graphs compiled over, not of a later read', async () => {
    failFirstStep(new ApiError('{"detail":"unused"}', 503), 0);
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
    const queued = failFirstStep(new ApiError('{"detail":"The calibration store is locked"}', 503));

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
    failFirstStep(new ApiError('{"detail":"The calibration store is locked"}', 503), Infinity);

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
    failFirstStep(new ApiError('{"detail":"The queue has no room for the run"}', 409));

    const started = startCalibration({ graphs, modelKey: MODEL_KEY, plan: PLAN, queryClient });
    await vi.runAllTimersAsync();
    await started;

    expect(postedKeys()).toHaveLength(1);
    expect(api.acknowledgeCalibrationEnqueue).not.toHaveBeenCalled();
  });
});
