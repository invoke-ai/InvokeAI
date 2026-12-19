import type { AccountScope } from '@platform/state/accountLifecycle';
import type { QueryClient } from '@tanstack/react-query';

import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { apiFetchJson } from '@platform/transport/http';
import { queryOptions } from '@tanstack/react-query';

import { invalidateGallery, refreshGalleryThumbnails } from './queryCache';

/**
 * Server image storage: the subfolder layout new images are written to, and the admin-only move/recovery job that
 * relocates existing files into it. Both routes are admin-only, so callers gate reads on the capability.
 */

export const IMAGE_STORAGE_LAYOUTS = ['flat', 'date', 'type', 'hash'] as const;

export type ImageStorageLayout = (typeof IMAGE_STORAGE_LAYOUTS)[number];

export const isImageStorageLayout = (value: unknown): value is ImageStorageLayout =>
  IMAGE_STORAGE_LAYOUTS.includes(value as ImageStorageLayout);

/** Where the server keeps image files. Layouts, moves, recovery and gallery maintenance need a local disk. */
export type ImageStorageBackend = 'disk' | 's3';

type ImageMoveOperation = 'move_all' | 'recovery';

export type ImageMoveJobState = 'planned' | 'moving' | 'moved' | 'committed' | 'error';

export interface ImageMoveStatus {
  isRunning: boolean;
  operation: ImageMoveOperation | null;
  /** A journaled job that has not committed; with `isRunning` false it needs recovery. */
  activeJobId: number | null;
  latestJob: { id: number; state: ImageMoveJobState; errorMessage: string | null } | null;
  lastError: string | null;
  /** Images still stored under a layout other than the configured one. */
  needsMoveCount: number;
}

/** `GET/PATCH /app/runtime_config` nest the settings under `config`; only the storage fields are read here. */
interface RuntimeConfigDTO {
  config?: { image_subfolder_strategy?: unknown; storage_backend?: unknown } | null;
}

interface ImageMoveStatusDTO {
  is_running: boolean;
  operation?: ImageMoveOperation | null;
  active_job_id?: number | null;
  latest_job?: { id: number; state: ImageMoveJobState; error_message?: string | null } | null;
  last_error?: string | null;
  needs_move_count: number;
}

/** An unrecognised server value is kept, not coerced: the editor shows it as unknown instead of lying. */
const readImageStorageLayout = (dto: RuntimeConfigDTO | null): string =>
  typeof dto?.config?.image_subfolder_strategy === 'string' ? dto.config.image_subfolder_strategy : 'flat';

const readImageStorageBackend = (dto: RuntimeConfigDTO | null): ImageStorageBackend =>
  dto?.config?.storage_backend === 's3' ? 's3' : 'disk';

const toImageMoveStatus = (dto: ImageMoveStatusDTO): ImageMoveStatus => ({
  activeJobId: dto.active_job_id ?? null,
  isRunning: dto.is_running,
  lastError: dto.last_error ?? null,
  latestJob: dto.latest_job
    ? { errorMessage: dto.latest_job.error_message ?? null, id: dto.latest_job.id, state: dto.latest_job.state }
    : null,
  needsMoveCount: dto.needs_move_count,
  operation: dto.operation ?? null,
});

const getAccountKey = (owner: AccountScope) => ({ accountId: owner.accountId, epoch: owner.epoch });

export const imageStorageKeys = {
  all: ['gallery', 'image-storage'] as const,
  backend: (owner: AccountScope) => [...imageStorageKeys.all, 'backend', getAccountKey(owner)] as const,
  layout: (owner: AccountScope) => [...imageStorageKeys.all, 'layout', getAccountKey(owner)] as const,
  moveStatus: (owner: AccountScope) => [...imageStorageKeys.all, 'move-status', getAccountKey(owner)] as const,
};

const fenced = <T>(owner: AccountScope, request: (signal: AbortSignal) => Promise<T>, signal: AbortSignal) =>
  request(AbortSignal.any([signal, owner.signal])).then((result) => {
    assertAccountScopeCurrent(owner);
    return result;
  });

const getImageStorageLayout = (signal?: AbortSignal): Promise<string> =>
  apiFetchJson<RuntimeConfigDTO>('/api/v1/app/runtime_config', { signal }).then(readImageStorageLayout);

export const imageStorageLayoutQueryOptions = (owner = captureAccountScope()) =>
  queryOptions<string>({
    queryFn: ({ signal }) => fenced(owner, getImageStorageLayout, signal),
    queryKey: imageStorageKeys.layout(owner),
    staleTime: 30_000,
  });

const getImageStorageBackend = (signal?: AbortSignal): Promise<ImageStorageBackend> =>
  apiFetchJson<RuntimeConfigDTO>('/api/v1/app/runtime_config', { signal }).then(readImageStorageBackend);

/** The backend is fixed for the life of the server process. */
export const imageStorageBackendQueryOptions = (owner = captureAccountScope()) =>
  queryOptions<ImageStorageBackend>({
    queryFn: ({ signal }) => fenced(owner, getImageStorageBackend, signal),
    queryKey: imageStorageKeys.backend(owner),
    staleTime: Infinity,
  });

/** Takes effect for new images at once; existing files move only through {@link startImageMove}. */
export const updateImageStorageLayout = async (
  client: QueryClient,
  layout: ImageStorageLayout,
  owner = captureAccountScope()
): Promise<void> => {
  const response = await apiFetchJson<RuntimeConfigDTO>('/api/v1/app/runtime_config', {
    body: JSON.stringify({ image_subfolder_strategy: layout }),
    method: 'PATCH',
    signal: owner.signal,
  });

  assertAccountScopeCurrent(owner);
  client.setQueryData(imageStorageKeys.layout(owner), readImageStorageLayout(response));
  // The count of images outside the layout changes with it.
  await client.invalidateQueries({ queryKey: imageStorageKeys.moveStatus(owner) });
};

const getImageMoveStatus = (signal?: AbortSignal): Promise<ImageMoveStatus> =>
  apiFetchJson<ImageMoveStatusDTO>('/api/v1/image_moves/status', { signal }).then(toImageMoveStatus);

/**
 * The move relocated files and answered thumbnail reads with 409, so a gallery that saw it rereads listings and thumbs.
 */
const refreshGalleryAfterMove = (client: QueryClient, owner: AccountScope): void => {
  void invalidateGallery(client, owner);
  refreshGalleryThumbnails(owner);
};

/**
 * Polls while a job runs; the read that first sees it stop refreshes the gallery (files moved), whoever holds it.
 */
export const imageMoveStatusQueryOptions = (owner = captureAccountScope()) =>
  queryOptions<ImageMoveStatus>({
    queryFn: async ({ client, signal }) => {
      const previous = client.getQueryData<ImageMoveStatus>(imageStorageKeys.moveStatus(owner));
      const status = await fenced(owner, getImageMoveStatus, signal);

      if (previous?.isRunning && !status.isRunning) {
        refreshGalleryAfterMove(client, owner);
      }

      return status;
    },
    queryKey: imageStorageKeys.moveStatus(owner),
    refetchInterval: (query) => (query.state.data?.isRunning ? 2_000 : false),
    // A move pauses the whole server; keep following it from a background tab so its end is not missed.
    refetchIntervalInBackground: true,
    staleTime: 5_000,
  });

const postImageMove = async (
  client: QueryClient,
  route: 'start' | 'recover',
  owner: AccountScope
): Promise<ImageMoveStatus> => {
  const queryKey = imageStorageKeys.moveStatus(owner);
  let status: ImageMoveStatus;

  try {
    status = await apiFetchJson<ImageMoveStatusDTO>(`/api/v1/image_moves/${route}`, {
      method: 'POST',
      signal: owner.signal,
    }).then(toImageMoveStatus);
  } catch (error) {
    // A refusal usually means the cached status is stale (another admin's job, finished queue work): re-read it before
    // the caller unlocks, so the editor's controls follow what the server says now rather than the stale status. A
    // failed re-read leaves the status query in error (which keeps the controls locked) and never replaces the refusal:
    // invalidation does not reject on refetch errors.
    if (isAccountScopeCurrent(owner)) {
      await client.invalidateQueries({ queryKey });
    }
    throw error;
  }

  assertAccountScopeCurrent(owner);
  // A status read already in flight could answer "idle" after this POST and stop the polling mid-move.
  await client.cancelQueries({ queryKey });
  // The accepted status says the job is running, which starts the status query polling.
  client.setQueryData(queryKey, status);

  if (!status.isRunning) {
    // A tiny move can finish before the 202 goes out; nothing will poll, so the gallery refresh happens here.
    refreshGalleryAfterMove(client, owner);
  }

  return status;
};

/** Moves every image into the configured layout; the server refuses (409) while queue work or a job is active. */
export const startImageMove = (client: QueryClient, owner = captureAccountScope()): Promise<ImageMoveStatus> =>
  postImageMove(client, 'start', owner);

/** Resumes or finalizes a journaled job the server stopped in; refused (409) while a job runs. */
export const startImageMoveRecovery = (client: QueryClient, owner = captureAccountScope()): Promise<ImageMoveStatus> =>
  postImageMove(client, 'recover', owner);
