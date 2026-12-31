import type { WorkingMemoryStatus, WorkingMemorySummary } from '@features/models/core/workingMemory';

import { assertAccountScopeCurrent, captureAccountScope, type AccountScope } from '@platform/state/accountLifecycle';
import { ApiError, withRequestDeadline } from '@platform/transport/http';
import { type Query, type QueryFunctionContext, queryOptions } from '@tanstack/react-query';

import { getWorkingMemoryPlan, getWorkingMemoryStatus, getWorkingMemorySummary } from './workingMemoryApi';

/** Polls while a run is pending or running and the socket is down, which includes a backend without one (the mock). */
export const WORKING_MEMORY_POLL_MS = 2_000;
/** With a socket, its events drive updates; this only catches a missed one. */
export const WORKING_MEMORY_FALLBACK_POLL_MS = 30_000;
/**
 * When a request for a summary or the status is given up; a read is joined, not replaced, so it needs an end. Longer
 * than one wait for the server's calibration store lock (`LOCK_TIMEOUT_S`, 30 s, then 503). Reads queued behind each
 * other there can take longer and are then given up here.
 */
const READ_TIMEOUT_MS = 45_000;
/**
 * Longer for a plan: the server answers one even after waiting at that lock, and only then looks over the installed
 * models' files, which is slow on a sleeping disk. Plan reads queued there can outlast this too.
 */
const PLAN_TIMEOUT_MS = 120_000;

const accountKey = (owner: AccountScope) => ({ accountId: owner.accountId, epoch: owner.epoch });

/** The second part of every key below; no other query has it there. */
export const WORKING_MEMORY_SCOPE = 'workingMemory';

/** Keys carry the account so a sign-out never serves one account's calibration to the next. */
export const workingMemoryKeys = {
  forAccount: (owner: AccountScope) => ['models', WORKING_MEMORY_SCOPE, accountKey(owner)] as const,
  plan: (owner: AccountScope, modelKey: string) => [...workingMemoryKeys.plans(owner), modelKey] as const,
  plans: (owner: AccountScope) => [...workingMemoryKeys.forAccount(owner), 'plan'] as const,
  status: (owner: AccountScope) => [...workingMemoryKeys.forAccount(owner), 'status'] as const,
  summaries: (owner: AccountScope) => [...workingMemoryKeys.forAccount(owner), 'summary'] as const,
  summary: (owner: AccountScope, modelKey: string) => [...workingMemoryKeys.summaries(owner), modelKey] as const,
};

/**
 * The one record of whether a cached answer is out of date: `changes` counts what may have changed the server's answers,
 * and `askedAt` holds that count as it was when the answer, or failure, a query holds was requested. It is taken over
 * only once TanStack Query stores the answer (`markWorkingMemoryAnswerStored`), so data a cancelled request restores
 * keeps its own count. An answer asked for before the last change is outdated, whatever TanStack Query's
 * `isInvalidated` says: a success clears that flag even for an answer older than the change, and a cancelled request
 * restores the flag of before it.
 */
let changes = 0;
/** Aborted and replaced at every change, which ends the requests then under way. */
let untilNextChange = new AbortController();
const askedAt = new WeakMap<Query, number>();
/** The count at which each query's latest answer was requested, until it is stored. */
const answeredAt = new WeakMap<Query, number>();

/** What the server answers may have changed, so no answer to a request under way can count any more. */
export const markWorkingMemoryChanged = (): void => {
  const overtaken = untilNextChange;

  changes += 1;
  // Replaced first, so that no request starts on an aborted signal.
  untilNextChange = new AbortController();
  overtaken.abort();
};

export const markWorkingMemoryAnswerStored = (query: Query): void => {
  askedAt.set(query, answeredAt.get(query) ?? changes);
};

export const isWorkingMemoryOutdated = (query: Query): boolean => (askedAt.get(query) ?? changes) < changes;

/**
 * Repeats a request that a change overtook, also one whose answer or failure was not processed yet, so that whoever
 * waits for it gets a current one: at most changes + 1 requests. An abandoned request is not repeated, and one
 * unanswered after `timeoutMs` fails like any other.
 */
const fenced = async <T>(
  owner: AccountScope,
  { client, queryKey, signal }: Pick<QueryFunctionContext, 'client' | 'queryKey' | 'signal'>,
  timeoutMs: number,
  request: (signal: AbortSignal) => Promise<T>
) => {
  const query = client.getQueryCache().find({ exact: true, queryKey })!;
  const abort = AbortSignal.any([signal, owner.signal]);

  for (;;) {
    const requestedAt = changes;

    try {
      const attempt = AbortSignal.any([abort, untilNextChange.signal]);
      const result = await withRequestDeadline(request, timeoutMs, attempt);

      assertAccountScopeCurrent(owner);
      if (abort.aborted || requestedAt === changes) {
        answeredAt.set(query, requestedAt);
        return result;
      }
    } catch (error) {
      if (abort.aborted || requestedAt === changes) {
        answeredAt.set(query, requestedAt);
        throw error;
      }
    }
  }
};

export const hasRunningRun = (summary: WorkingMemorySummary | null | undefined): boolean =>
  summary?.runs.some((run) => run.status === 'running') ?? false;

export const runningDeviceRunIds = (status: WorkingMemoryStatus | undefined): string[] =>
  status?.device_classes.flatMap((entry) =>
    entry.runs.filter((run) => run.status === 'running').map((run) => run.run_id)
  ) ?? [];

const runPollMs = (isConnected: boolean): number =>
  isConnected ? WORKING_MEMORY_FALLBACK_POLL_MS : WORKING_MEMORY_POLL_MS;

/**
 * The plan sizes its cases for the GPU memory free on the server when it is read and for the measurements stored by
 * then. It is read again whenever the section opens and right before a calibration starts (`refreshWorkingMemoryPlan`,
 * `fetchCurrentWorkingMemoryPlan`). A change (`watchWorkingMemory`) does not read it at once: a shown plan is read once
 * no run is active.
 */
export const workingMemoryPlanQueryOptions = (modelKey: string, owner = captureAccountScope()) =>
  queryOptions({
    queryFn: (context) => fenced(owner, context, PLAN_TIMEOUT_MS, (signal) => getWorkingMemoryPlan(modelKey, signal)),
    queryKey: workingMemoryKeys.plan(owner, modelKey),
    staleTime: 60_000,
  });

/** Null when the server has no current device class to summarise; the status then says why. */
export const workingMemorySummaryQueryOptions = (
  modelKey: string,
  { isConnected, isSubmitting }: { isConnected: boolean; isSubmitting: boolean },
  owner = captureAccountScope()
) =>
  queryOptions({
    queryFn: (context) =>
      fenced(owner, context, READ_TIMEOUT_MS, (signal) =>
        getWorkingMemorySummary(modelKey, signal).catch((error: unknown) => {
          if (error instanceof ApiError && error.status === 409) {
            return null;
          }
          throw error;
        })
      ),
    queryKey: workingMemoryKeys.summary(owner, modelKey),
    refetchInterval: (query) => (isSubmitting || hasRunningRun(query.state.data) ? runPollMs(isConnected) : false),
    staleTime: 5_000,
  });

/** Polls while it lists a running run, so that a run's end is seen without the socket event. */
export const workingMemoryStatusQueryOptions = (
  { isConnected }: { isConnected: boolean } = { isConnected: true },
  owner = captureAccountScope()
) =>
  queryOptions({
    queryFn: (context) => fenced(owner, context, READ_TIMEOUT_MS, (signal) => getWorkingMemoryStatus(signal)),
    queryKey: workingMemoryKeys.status(owner),
    refetchInterval: (query) => (runningDeviceRunIds(query.state.data).length > 0 ? runPollMs(isConnected) : false),
    staleTime: 15_000,
  });
