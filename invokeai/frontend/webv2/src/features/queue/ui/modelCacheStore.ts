import type { TFunction } from 'i18next';

import { queueKeys } from '@features/queue/data/queries';
import { formatBytes } from '@platform/i18n/languages';
import { queryClient } from '@platform/query/client';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { apiFetchJson } from '@platform/transport/http';
import { queryOptions } from '@tanstack/react-query';

/** The backend sizes the model cache in binary gigabytes (GiB). */
export const formatModelCacheBytes = (bytes: number | null | undefined): string => formatBytes(bytes, { binary: true });

/** `used/total` sharing one unit when both sizes read in the same one ("6.2/12.0 GiB"), each with its own otherwise. */
export const formatModelCacheRange = (used: number, total: number): string => {
  const usedText = formatModelCacheBytes(used);
  const totalText = formatModelCacheBytes(total);
  const unitStart = usedText.lastIndexOf(' ');

  return unitStart >= 0 && totalText.endsWith(usedText.slice(unitStart))
    ? `${usedText.slice(0, unitStart)}/${totalText}`
    : `${usedText}/${totalText}`;
};

interface ModelCacheTotalsDTO {
  model_count: number;
  ram_limit_bytes: number;
  ram_used_bytes: number;
  stale: boolean;
}

interface ModelCacheDeviceDTO {
  device: string;
  held_cache_key: string | null;
  held_name: string | null;
  name: string;
  vram_limit_bytes: number | null;
  vram_used_bytes: number;
}

interface ModelCacheEntryDTO {
  cache_device: string;
  cache_key: string;
  device: string | null;
  idle_since: string | null;
  model_key: string | null;
  name: string;
  size_bytes: number;
  state: 'idle' | 'in_use';
  submodel: string | null;
  vram_bytes: number;
}

interface ModelCacheStateDTO extends ModelCacheTotalsDTO {
  devices: ModelCacheDeviceDTO[];
  idle_bytes: number;
  idle_count: number;
  models: ModelCacheEntryDTO[];
}

interface UnloadModelsResultDTO {
  bytes_freed: number;
  models_unloaded: number;
  skipped_in_use: string[];
  vram_release_refused: boolean;
}

export interface ModelCacheTotals {
  modelCount: number;
  ramLimitBytes: number;
  ramUsedBytes: number;
  /** A device cache was busy, so the model list is its last snapshot; RAM figures stay live. */
  stale: boolean;
}

export interface ModelCacheDevice {
  device: string;
  heldName: string | null;
  name: string;
  /** Null on devices that report no limit (MPS, integrated GPUs). */
  vramLimitBytes: number | null;
  vramUsedBytes: number;
}

export interface ModelCacheEntry {
  cacheDevice: string;
  cacheKey: string;
  /** The GPU holding some of the weights; null when all of them sit in RAM. */
  device: string | null;
  idleSince: string | null;
  inUse: boolean;
  name: string;
  sizeBytes: number;
  submodel: string | null;
  vramBytes: number;
}

export interface ModelCacheState extends ModelCacheTotals {
  devices: ModelCacheDevice[];
  idleCount: number;
  models: ModelCacheEntry[];
}

export interface UnloadModelsResult {
  bytesFreed: number;
  modelsUnloaded: number;
  skippedInUse: number;
  vramReleaseRefused: boolean;
}

const mapTotals = (dto: ModelCacheTotalsDTO): ModelCacheTotals => ({
  modelCount: dto.model_count,
  ramLimitBytes: dto.ram_limit_bytes,
  ramUsedBytes: dto.ram_used_bytes,
  stale: dto.stale,
});

const mapState = (dto: ModelCacheStateDTO): ModelCacheState => ({
  ...mapTotals(dto),
  devices: dto.devices.map((device) => ({
    device: device.device,
    heldName: device.held_name,
    name: device.name,
    vramLimitBytes: device.vram_limit_bytes,
    vramUsedBytes: device.vram_used_bytes,
  })),
  idleCount: dto.idle_count,
  models: dto.models.map((model) => ({
    cacheDevice: model.cache_device,
    cacheKey: model.cache_key,
    device: model.device,
    idleSince: model.idle_since,
    inUse: model.state === 'in_use',
    name: model.name,
    sizeBytes: model.size_bytes,
    submodel: model.submodel,
    vramBytes: model.vram_bytes,
  })),
});

const MODEL_CACHE_URL = '/api/v2/models/model_cache';

// Under the queue's key, so every queue refresh (an item starting or finishing) also rereads which models are in use.
const modelCacheKeys = {
  all: [...queueKeys.all, 'model-cache'] as const,
  state: [...queueKeys.all, 'model-cache', 'state'] as const,
  totals: [...queueKeys.all, 'model-cache', 'totals'] as const,
};

const readModelCache = <DTO, T>(path: string, map: (dto: DTO) => T) => {
  const owner = captureAccountScope();

  return async ({ signal }: { signal: AbortSignal }): Promise<T> => {
    const dto = await apiFetchJson<DTO>(path, { signal: AbortSignal.any([signal, owner.signal]) });

    assertAccountScopeCurrent(owner);

    return map(dto);
  };
};

/** Administrators only: members get a 403 and read the totals instead. */
export const modelCacheStateOptions = () =>
  queryOptions({ queryFn: readModelCache(MODEL_CACHE_URL, mapState), queryKey: modelCacheKeys.state });

export const modelCacheTotalsOptions = () =>
  queryOptions({ queryFn: readModelCache(`${MODEL_CACHE_URL}/totals`, mapTotals), queryKey: modelCacheKeys.totals });

/** The realtime runtime's model-load hook; only a mounted (open) popover's reads refetch. */
export const refreshWatchedModelCacheStats = (): Promise<void> =>
  queryClient.invalidateQueries({ queryKey: modelCacheKeys.all });

/** Unloads the named idle models, or every idle one for null; resolves null when the account changed meanwhile. */
export const unloadIdleModels = async (cacheKeys: readonly string[] | null): Promise<UnloadModelsResult | null> => {
  const owner = captureAccountScope();
  let result: UnloadModelsResultDTO;

  try {
    result = await apiFetchJson<UnloadModelsResultDTO>(`${MODEL_CACHE_URL}/unload`, {
      body: JSON.stringify({ cache_keys: cacheKeys }),
      method: 'POST',
      signal: owner.signal,
    });
  } catch (error) {
    if (!isAccountScopeCurrent(owner)) {
      return null;
    }
    throw error;
  }
  if (!isAccountScopeCurrent(owner)) {
    return null;
  }
  await refreshWatchedModelCacheStats();

  return {
    bytesFreed: result.bytes_freed,
    modelsUnloaded: result.models_unloaded,
    skippedInUse: result.skipped_in_use.length,
    vramReleaseRefused: result.vram_release_refused,
  };
};

export interface CacheNotice {
  lines: string[];
  tone: 'error' | 'info' | 'warning';
}

export const describeUnloadResult = (
  { bytesFreed, modelsUnloaded, skippedInUse, vramReleaseRefused }: UnloadModelsResult,
  t: TFunction
): CacheNotice => ({
  lines: [
    modelsUnloaded > 0
      ? t('widgets.queue.caches.unloaded', { bytes: formatModelCacheBytes(bytesFreed), count: modelsUnloaded })
      : t('widgets.queue.caches.nothingUnloaded'),
    ...(skippedInUse > 0 ? [t('widgets.queue.caches.skippedInUse', { count: skippedInUse })] : []),
    ...(vramReleaseRefused ? [t('widgets.queue.caches.vramKept')] : []),
  ],
  tone: vramReleaseRefused ? 'warning' : 'info',
});
