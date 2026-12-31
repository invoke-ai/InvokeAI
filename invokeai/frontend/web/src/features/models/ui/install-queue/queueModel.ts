import type { ModelInstallDownloadPart, ModelInstallJob } from '@features/models/core/types';

import { getModelSourceHref } from '@features/models/core/taxonomy';
import { getInstallSourceLabel, type InstallDownloadProgress } from '@features/models/data/installsStore';

/** Row-level status: backend statuses folded into what the queue shows and offers actions for. */
export type InstallRowStatus =
  | 'downloading'
  | 'installing'
  | 'queued'
  | 'paused'
  | 'installed'
  | 'failed'
  | 'unauthorized'
  | 'cancelled';

export const isQuantizedCopyJob = (job: ModelInstallJob): boolean => job.operation === 'quantized_copy';

export const STATUS_PRESENTATION: Record<InstallRowStatus, { labelKey: string; palette: string }> = {
  cancelled: { labelKey: 'models.statusCancelled', palette: 'gray' },
  downloading: { labelKey: 'models.statusDownloading', palette: 'blue' },
  failed: { labelKey: 'common.failed', palette: 'red' },
  installed: { labelKey: 'models.installed', palette: 'green' },
  installing: { labelKey: 'models.installing', palette: 'blue' },
  paused: { labelKey: 'models.statusPaused', palette: 'gray' },
  queued: { labelKey: 'models.statusQueued', palette: 'gray' },
  unauthorized: { labelKey: 'models.statusUnauthorized', palette: 'orange' },
};

const UNAUTHORIZED_REASONS = new Set(['GatedRepoError', 'HfHubHTTPError', 'UnauthorizedError']);
// HTTPError reasons are bare phrases ("Unauthorized"); HF client errors carry the status code.
const UNAUTHORIZED_TEXT = /^(unauthorized|forbidden)\b|\b40[13] client error\b|\bgated repo\b/i;

/** Credential failures are fixable from the queue; the backend only reports them as generic errors. */
export const isUnauthorizedFailure = (job: ModelInstallJob): boolean =>
  UNAUTHORIZED_REASONS.has(job.error_reason ?? '') ||
  UNAUTHORIZED_TEXT.test(job.error ?? '') ||
  (job.error_traceback ?? '').includes('GatedRepoError');

// 403 means the token was accepted but the account lacks access to the gated repo; 401 means no valid token.
const ACCESS_DENIED_TEXT = /^forbidden\b|\b403 (client error|forbidden)\b|\bnot in the authorized list\b/i;
const TOKEN_REQUIRED_TEXT = /^unauthorized\b|\b401 client error\b/i;

/** Error text decides 401 vs 403; the traceback is only a fallback. */
const getUnauthorizedKind = (job: ModelInstallJob): 'token' | 'access' =>
  ACCESS_DENIED_TEXT.test(job.error ?? '')
    ? 'access'
    : TOKEN_REQUIRED_TEXT.test(job.error ?? '')
      ? 'token'
      : ACCESS_DENIED_TEXT.test(job.error_traceback ?? '')
        ? 'access'
        : 'token';

const isHuggingFaceSource = (
  job: ModelInstallJob
): job is ModelInstallJob & { source: Exclude<ModelInstallJob['source'], string> } =>
  typeof job.source === 'object' && job.source.type === 'hf';

/** What an unauthorized row says; a repo link is offered only where requesting access is the fix. */
export const getUnauthorizedPresentation = (job: ModelInstallJob): { messageKey: string; repoUrl: string | null } => {
  if (!isHuggingFaceSource(job)) {
    return { messageKey: 'models.accessTokenRequiredMessage', repoUrl: null };
  }

  if (getUnauthorizedKind(job) === 'token') {
    return { messageKey: 'models.gatedRepoMessage', repoUrl: null };
  }

  return {
    messageKey: 'models.gatedRepoAccessMessage',
    repoUrl: job.source.repo_id ? getModelSourceHref(job.source.repo_id, 'hf_repo_id') : null,
  };
};

export const getInstallRowStatus = (job: ModelInstallJob): InstallRowStatus => {
  switch (job.status) {
    case 'downloading':
      return 'downloading';
    case 'downloads_done':
    case 'running':
      return 'installing';
    case 'paused':
      return 'paused';
    case 'completed':
      return 'installed';
    case 'cancelled':
      return 'cancelled';
    case 'error':
      return !isQuantizedCopyJob(job) && isUnauthorizedFailure(job) ? 'unauthorized' : 'failed';
    default:
      return 'queued';
  }
};

export const isActiveRowStatus = (status: InstallRowStatus): status is 'downloading' | 'installing' =>
  status === 'downloading' || status === 'installing';

export const isSettledRowStatus = (status: InstallRowStatus): boolean =>
  status === 'installed' || status === 'failed' || status === 'unauthorized' || status === 'cancelled';

/** The `source` string the install endpoint accepts, so a settled job can be resubmitted as-is. */
export const getInstallJobSourceString = (job: ModelInstallJob): string => {
  const { source } = job;

  if (typeof source === 'string') {
    return source;
  }

  switch (source.type) {
    case 'hf':
      return `${source.repo_id ?? ''}${source.variant ? `:${source.variant}` : ''}${
        source.subfolder ? `::${source.subfolder}` : ''
      }`;
    case 'external':
      return `external://${source.provider_id ?? ''}/${source.provider_model_id ?? ''}`;
    default:
      return getInstallSourceLabel(source);
  }
};

const lastSegment = (value: string): string => value.split(/[\\/]/).filter(Boolean).at(-1) ?? value;

/** Where the model comes from: repo id (with subfolder), URL, or path. */
export const getInstallJobSourceLabel = (job: ModelInstallJob): string => {
  const { source } = job;

  if (typeof source === 'object' && source.type === 'hf' && source.repo_id && source.subfolder) {
    return `${source.repo_id} :: ${source.subfolder}`;
  }

  return getInstallSourceLabel(source);
};

/** Configured name first, then the file or folder the source points at. */
export const getInstallJobDisplayName = (job: ModelInstallJob): string => {
  const configured = isQuantizedCopyJob(job)
    ? (job.config_in?.name ?? job.config_out?.name)
    : (job.config_out?.name ?? job.config_in?.name);

  if (configured) {
    return configured;
  }

  const { source } = job;

  if (typeof source === 'object' && source.type === 'hf') {
    return source.subfolder ? lastSegment(source.subfolder) : (source.repo_id ?? getInstallSourceLabel(source));
  }

  return lastSegment(getInstallSourceLabel(source));
};

const partFileName = (part: { source?: string; local_path?: string }): string =>
  lastSegment(part.source ?? part.local_path ?? 'file');

export interface ProblemDownloadPart {
  key: string;
  fileName: string;
  /** The part's download URL, which `restart_file` matches against; null for parts without one. */
  url: string | null;
  resumeRequired: boolean;
  /** Why the part failed or cannot resume, when the backend says. */
  message: string | null;
}

const nonEmptyLines = (text: string | null | undefined): string[] =>
  (text ?? '')
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);

/** `error_type` names the exception and its message; `error` is a traceback whose last line does the same. */
const describePartError = (part: ModelInstallDownloadPart): string | null =>
  nonEmptyLines(part.error_type)[0] ?? nonEmptyLines(part.error).at(-1) ?? null;

/** Parts the backend could not resume or that errored. */
export const getProblemDownloadParts = (job: ModelInstallJob): ProblemDownloadPart[] =>
  (isQuantizedCopyJob(job) ? [] : (job.download_parts ?? []))
    .filter((part) => part.resume_required === true || part.status === 'error')
    .map((part) => ({
      fileName: partFileName(part),
      key: part.source ?? part.local_path ?? partFileName(part),
      message: (part.resume_required === true ? null : describePartError(part)) ?? part.resume_message ?? null,
      resumeRequired: part.resume_required === true,
      url: typeof part.source === 'string' ? part.source : null,
    }));

/**
 * `restart_failed` only acts on errored or paused jobs with restartable parts; a cancelled job's temp dir is gone, so
 * it and anything else must be resubmitted. Restarting discards every incomplete part's partial file.
 */
export const canRestartFailedParts = (job: ModelInstallJob): boolean =>
  !isQuantizedCopyJob(job) && job.status !== 'cancelled' && getProblemDownloadParts(job).length > 0;

/**
 * Resume keeps partial files and re-requests the rest by range, which also recovers parts that failed transiently. Only
 * a part whose server refused the range needs a restart instead.
 */
export const canResumeInstall = (job: ModelInstallJob): boolean =>
  !isQuantizedCopyJob(job) &&
  job.status === 'paused' &&
  !(job.download_parts ?? []).some((part) => part.resume_required === true);

/** A one-off token saved with the source wins over the stored provider key. */
export const getInstallJobAccessToken = (job: ModelInstallJob): string | undefined =>
  typeof job.source === 'object' && typeof job.source.access_token === 'string' && job.source.access_token
    ? job.source.access_token
    : undefined;

export interface InstallQueueRow {
  job: ModelInstallJob;
  status: InstallRowStatus;
  /** 1-based position among waiting jobs; null unless queued. */
  queuePosition: number | null;
}

const STATUS_RANK: Record<InstallRowStatus, number> = {
  cancelled: 6,
  downloading: 0,
  failed: 4,
  installed: 5,
  installing: 1,
  paused: 3,
  queued: 2,
  unauthorized: 4,
};

/** Live downloads first, then installs, queued in run order, paused, attention, installed, cancelled. */
export const buildInstallQueueRows = (
  jobs: readonly ModelInstallJob[],
  dismissedJobIds: ReadonlySet<number>
): InstallQueueRow[] => {
  const visible = jobs.filter((job) => !dismissedJobIds.has(job.id));
  const waitingIds = visible
    .filter((job) => job.status === 'waiting')
    .map((job) => job.id)
    .sort((left, right) => left - right);

  return visible
    .map((job) => {
      const status = getInstallRowStatus(job);

      return {
        job,
        queuePosition: status === 'queued' ? waitingIds.indexOf(job.id) + 1 : null,
        status,
      };
    })
    .sort((left, right) => {
      const rank = STATUS_RANK[left.status] - STATUS_RANK[right.status];

      if (rank !== 0) {
        return rank;
      }

      return left.status === 'queued' ? left.job.id - right.job.id : right.job.id - left.job.id;
    });
};

export interface InstallQueueSummary {
  downloading: number;
  installing: number;
  queued: number;
  paused: number;
  attention: number;
  installed: number;
  settled: number;
}

/** Terminal jobs the backend still holds, dismissed or not: what "Clear finished" would prune. */
export const countFinishedInstallJobs = (jobs: readonly ModelInstallJob[]): number =>
  jobs.filter((job) => isSettledRowStatus(getInstallRowStatus(job))).length;

export const summarizeInstallQueue = (rows: readonly InstallQueueRow[]): InstallQueueSummary => {
  const summary: InstallQueueSummary = {
    attention: 0,
    downloading: 0,
    installed: 0,
    installing: 0,
    paused: 0,
    queued: 0,
    settled: 0,
  };

  for (const { job, status } of rows) {
    if (status === 'downloading') {
      summary.downloading += 1;
    } else if (status === 'installing') {
      summary.installing += 1;
    } else if (status === 'queued') {
      summary.queued += 1;
    } else if (status === 'paused' && getProblemDownloadParts(job).length === 0) {
      summary.paused += 1;
    } else if (status === 'paused' || status === 'failed' || status === 'unauthorized') {
      // A paused job with a failed or unresumable file was stopped by the backend and needs a decision.
      summary.attention += 1;
    } else if (status === 'installed') {
      summary.installed += 1;
    }

    if (isSettledRowStatus(status)) {
      summary.settled += 1;
    }
  }

  return summary;
};

const MIN_ETA_RATE_BYTES_PER_SECOND = 8 * 1024;

export interface InstallByteProgress {
  bytes: number;
  totalBytes: number;
  ratio: number | null;
  bytesPerSecond: number | null;
  /** Seconds until done at the smoothed rate; null without a rate or total. */
  etaSeconds: number | null;
}

/** Live socket bytes win over the REST snapshot; the snapshot still carries paused/settled totals. */
export const resolveInstallProgress = (
  job: ModelInstallJob,
  live: InstallDownloadProgress | null
): InstallByteProgress => {
  const bytes = live?.bytes ?? job.bytes ?? 0;
  const totalBytes = live?.totalBytes ?? job.total_bytes ?? 0;
  const ratio = totalBytes > 0 ? Math.min(1, bytes / totalBytes) : null;
  const bytesPerSecond = live?.bytesPerSecond ?? null;
  // A decayed or stalled rate would print an absurd ETA; below the floor the estimate is unknown.
  const etaSeconds =
    bytesPerSecond !== null && bytesPerSecond >= MIN_ETA_RATE_BYTES_PER_SECOND && totalBytes > bytes
      ? Math.ceil((totalBytes - bytes) / bytesPerSecond)
      : null;

  return { bytes, bytesPerSecond, etaSeconds, ratio, totalBytes };
};

export type EtaLabel = { unit: 'seconds' | 'minutes' | 'hours'; count: number };

/** Coarse, rounded-up buckets: a download ETA is an estimate, not a countdown. */
export const describeEta = (etaSeconds: number): EtaLabel => {
  if (etaSeconds < 60) {
    return { count: Math.max(1, Math.ceil(etaSeconds / 5) * 5), unit: 'seconds' };
  }

  if (etaSeconds < 3600) {
    return { count: Math.ceil(etaSeconds / 60), unit: 'minutes' };
  }

  return { count: Math.ceil(etaSeconds / 3600), unit: 'hours' };
};
