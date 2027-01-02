import type { components } from '@api/schema';
import type {
  BulkDeleteModelsResponse,
  BulkReidentifyModelsResponse,
  DeleteOrphanedModelsResponse,
  EmptyModelCacheResponse,
  FoundModel,
  HFTokenStatus,
  HuggingFaceModels,
  ModelConfig,
  ModelIdentification,
  ModelIdentificationOutcome,
  ModelInstallJob,
  ModelRecordChanges,
  OrphanedModelInfo,
  StarterModelResponse,
  WeightStorage,
} from '@features/models/core/types';

import { ApiError } from '@platform/transport/http';

import { browserModelsDataPort } from './transport';

/** REST client for the backend model manager (`/api/v2/models`). */

const MODELS_BASE = '/api/v2/models';
const WEIGHT_STORAGE_API = 'weight_storage_api=2';
const withWeightStorageApi = (url: string): string => `${url}${url.includes('?') ? '&' : '?'}${WEIGHT_STORAGE_API}`;
const { buildUrl, request, requestJson } = browserModelsDataPort;

export const listModels = async (signal?: AbortSignal): Promise<ModelConfig[]> => {
  const body = await requestJson<{ models?: ModelConfig[] }>(withWeightStorageApi(`${MODELS_BASE}/`), { signal });

  return body.models ?? [];
};

/** Model keys in install order, oldest first. Records carry no timestamp, so this listing's order is the only source. */
export const listModelKeysByDateAdded = async (signal?: AbortSignal): Promise<string[]> => {
  const body = await requestJson<{ models?: Pick<ModelConfig, 'key'>[] }>(
    withWeightStorageApi(`${MODELS_BASE}/?order_by=created_at`),
    {
      signal,
    }
  );

  return (body.models ?? []).map((model) => model.key);
};

/** Models whose database record points at a file that no longer exists. */
export const listMissingModels = async (signal?: AbortSignal): Promise<ModelConfig[]> => {
  const body = await requestJson<{ models?: ModelConfig[] }>(withWeightStorageApi(`${MODELS_BASE}/missing`), {
    signal,
  });

  return body.models ?? [];
};

/** Absolute server path of the models directory; relative model `path`s resolve against it. */
export const getModelsDir = (signal?: AbortSignal): Promise<string> =>
  requestJson<string>(`${MODELS_BASE}/models_dir`, { signal });

/** One `(base, type, format)` loader key and whether FP8 Storage reaches it. */
export interface Fp8StorageSupportRow {
  base: string;
  type: string;
  format: string;
  supported: boolean;
  weight_storage?: WeightStorage[];
}

/**
 * The loader keys FP8 Storage does something for, static per backend build; the answer differs along all three parts
 * (see `fp8StorageSupportStore`). A key the backend does not serve is not supported.
 */
export const getFp8StorageSupport = (signal?: AbortSignal): Promise<Fp8StorageSupportRow[]> =>
  requestJson<Fp8StorageSupportRow[]>(withWeightStorageApi(`${MODELS_BASE}/fp8_storage_support`), { signal });

export const updateModel = (key: string, changes: ModelRecordChanges, signal?: AbortSignal): Promise<ModelConfig> =>
  requestJson<ModelConfig>(withWeightStorageApi(`${MODELS_BASE}/i/${encodeURIComponent(key)}`), {
    body: JSON.stringify(changes),
    method: 'PATCH',
    signal,
  });

export const deleteModel = async (key: string, signal?: AbortSignal): Promise<void> => {
  await request(`${MODELS_BASE}/i/${encodeURIComponent(key)}`, { method: 'DELETE', signal });
};

export const bulkDeleteModels = (keys: string[], signal?: AbortSignal): Promise<BulkDeleteModelsResponse> =>
  requestJson<BulkDeleteModelsResponse>(`${MODELS_BASE}/i/bulk_delete`, {
    body: JSON.stringify({ keys }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    signal,
  });

/** Re-probe the model files to refresh auto-detected base/type/format. */
export const reidentifyModel = (key: string, signal?: AbortSignal): Promise<ModelConfig> =>
  requestJson<ModelConfig>(withWeightStorageApi(`${MODELS_BASE}/i/${encodeURIComponent(key)}/reidentify`), {
    method: 'POST',
    signal,
  });

/** Re-probe many models; returns keys only, so callers must refresh the library for the new configs. */
export const bulkReidentifyModels = (keys: string[], signal?: AbortSignal): Promise<BulkReidentifyModelsResponse> =>
  requestJson<BulkReidentifyModelsResponse>(`${MODELS_BASE}/i/bulk_reidentify`, {
    body: JSON.stringify({ keys }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    signal,
  });

/** Wire shape of `ModelIdentificationPreview`. */
interface ModelIdentificationWire {
  changed: boolean;
  proposed?: ModelConfig | null;
  refusal?: string | null;
}

const toModelIdentification = (wire: ModelIdentificationWire): ModelIdentification => ({
  changed: wire.changed,
  proposed: wire.proposed ?? null,
  refusal: wire.refusal ?? null,
});

/** Preview what re-identifying the model would do, without writing anything. Administrators only. */
export const getModelIdentification = async (key: string, signal?: AbortSignal): Promise<ModelIdentification> =>
  toModelIdentification(
    await requestJson<ModelIdentificationWire>(
      withWeightStorageApi(`${MODELS_BASE}/i/${encodeURIComponent(key)}/identification`),
      { signal }
    )
  );

/**
 * Preview several models at once; the backend accepts at most 100 keys per request. A key that cannot be previewed
 * fails alone.
 */
export const bulkGetModelIdentification = async (
  keys: string[],
  signal?: AbortSignal
): Promise<ModelIdentificationOutcome[]> => {
  const body = await requestJson<{
    results?: { error?: string | null; key: string; preview?: ModelIdentificationWire | null }[];
  }>(withWeightStorageApi(`${MODELS_BASE}/i/bulk_identification`), {
    body: JSON.stringify({ keys }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    signal,
  });

  return (body.results ?? []).map((result): ModelIdentificationOutcome =>
    result.preview
      ? { identification: toModelIdentification(result.preview), key: result.key, status: 'identified' }
      : { error: result.error ?? '', key: result.key, status: 'failed' }
  );
};

export const convertModelToDiffusers = (key: string, signal?: AbortSignal): Promise<ModelConfig> =>
  requestJson<ModelConfig>(withWeightStorageApi(`${MODELS_BASE}/convert/${encodeURIComponent(key)}`), {
    method: 'PUT',
    signal,
  });

/** Stable URL for a model's cover image; cache-busted via updated marker. */
export const getModelImageUrl = (key: string, cacheKey?: string): string =>
  buildUrl(`${MODELS_BASE}/i/${encodeURIComponent(key)}/image${cacheKey ? `?t=${encodeURIComponent(cacheKey)}` : ''}`);

export const updateModelImage = async (key: string, image: Blob, signal?: AbortSignal): Promise<void> => {
  const formData = new FormData();

  formData.append('image', image);
  await request(`${MODELS_BASE}/i/${encodeURIComponent(key)}/image`, { body: formData, method: 'PATCH', signal });
};

export const deleteModelImage = async (key: string, signal?: AbortSignal): Promise<void> => {
  await request(`${MODELS_BASE}/i/${encodeURIComponent(key)}/image`, { method: 'DELETE', signal });
};

export interface InstallModelRequest {
  source: string;
  inplace?: boolean;
  /** Ask the backend to skip an unsupported storage choice after it identifies the downloaded model. */
  weightStorageIfSupported?: boolean;
  /** Access token for protected remote sources (e.g. Civitai API key). */
  accessToken?: string;
  /** Overrides for auto-probed config fields (name, base, type, ...). */
  config?: ModelRecordChanges;
}

export type QuantizedCopyWeightStorage = components['schemas']['QuantizedCopyRequest']['weight_storage'];
export type QuantizedCopyChoice = components['schemas']['QuantizedCopyChoice'];
export type QuantizedCopyOptions = components['schemas']['QuantizedCopyOptions'];
export type SaveQuantizedCopyRequest = components['schemas']['QuantizedCopyRequest'];

export const getQuantizedCopyOptions = (key: string, signal?: AbortSignal): Promise<QuantizedCopyOptions> =>
  requestJson<QuantizedCopyOptions>(`${MODELS_BASE}/i/${encodeURIComponent(key)}/quantized-copy/options`, { signal });

export const saveQuantizedCopy = (
  key: string,
  { name, weight_storage }: SaveQuantizedCopyRequest,
  signal?: AbortSignal
): Promise<ModelInstallJob> =>
  requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/i/${encodeURIComponent(key)}/quantized-copy`), {
    body: JSON.stringify({ name, weight_storage }),
    method: 'POST',
    signal,
  });

export const installModel = (
  { accessToken, config, inplace, source, weightStorageIfSupported }: InstallModelRequest,
  signal?: AbortSignal
): Promise<ModelInstallJob> => {
  const params = new URLSearchParams({ source });
  const headers: HeadersInit = {};

  if (inplace !== undefined) {
    params.set('inplace', String(inplace));
  }

  if (weightStorageIfSupported) {
    params.set('weight_storage_if_supported', 'true');
  }

  if (accessToken) {
    headers['X-Model-Source-Access-Token'] = accessToken;
  }

  return requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/install?${params.toString()}`), {
    body: JSON.stringify(config ?? {}),
    headers,
    method: 'POST',
    signal,
  });
};

export const listModelInstalls = (signal?: AbortSignal): Promise<ModelInstallJob[]> =>
  requestJson<ModelInstallJob[]>(withWeightStorageApi(`${MODELS_BASE}/install`), { signal });

export const getModelInstallJob = (id: number, signal?: AbortSignal): Promise<ModelInstallJob> =>
  requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/install/${id}`), { signal });

export const cancelModelInstall = async (id: number, signal?: AbortSignal): Promise<ModelInstallJob | null> => {
  await request(withWeightStorageApi(`${MODELS_BASE}/install/${id}`), { method: 'DELETE', signal });
  try {
    return await getModelInstallJob(id, signal);
  } catch (error) {
    // A successful DELETE may prune a settled job before this follow-up GET reaches it.
    if (error instanceof ApiError && error.status === 404) {
      return null;
    }

    throw error;
  }
};

export const pauseModelInstall = (id: number, signal?: AbortSignal): Promise<ModelInstallJob> =>
  requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/install/${id}/pause`), { method: 'POST', signal });

export const resumeModelInstall = (id: number, signal?: AbortSignal): Promise<ModelInstallJob> =>
  requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/install/${id}/resume`), { method: 'POST', signal });

export const restartFailedModelInstall = (id: number, signal?: AbortSignal): Promise<ModelInstallJob> =>
  requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/install/${id}/restart_failed`), {
    method: 'POST',
    signal,
  });

/** Restart a single download part (by its file URL) of an install job. */
export const restartModelInstallFile = (
  id: number,
  fileSource: string,
  signal?: AbortSignal
): Promise<ModelInstallJob> =>
  requestJson<ModelInstallJob>(withWeightStorageApi(`${MODELS_BASE}/install/${id}/restart_file`), {
    body: JSON.stringify(fileSource),
    method: 'POST',
    signal,
  });

export const pruneCompletedModelInstalls = (signal?: AbortSignal): Promise<number[]> =>
  requestJson<number[]>(`${MODELS_BASE}/install`, { method: 'DELETE', signal });

export const scanFolderForModels = (scanPath: string, signal?: AbortSignal): Promise<FoundModel[]> =>
  requestJson<FoundModel[]>(`${MODELS_BASE}/scan_folder?scan_path=${encodeURIComponent(scanPath)}`, { signal });

export const getHuggingFaceModels = (repo: string, signal?: AbortSignal): Promise<HuggingFaceModels> =>
  requestJson<HuggingFaceModels>(`${MODELS_BASE}/hugging_face?hugging_face_repo=${encodeURIComponent(repo)}`, {
    signal,
  });

export const getStarterModels = (signal?: AbortSignal): Promise<StarterModelResponse> =>
  requestJson<StarterModelResponse>(`${MODELS_BASE}/starter_models`, { signal });

export const getHFTokenStatus = (signal?: AbortSignal): Promise<HFTokenStatus> =>
  requestJson<HFTokenStatus>(`${MODELS_BASE}/hf_login`, { signal });

export const setHFToken = (token: string, signal?: AbortSignal): Promise<HFTokenStatus> =>
  requestJson<HFTokenStatus>(`${MODELS_BASE}/hf_login`, {
    body: JSON.stringify({ token }),
    method: 'POST',
    signal,
  });

export const resetHFToken = (signal?: AbortSignal): Promise<HFTokenStatus> =>
  requestJson<HFTokenStatus>(`${MODELS_BASE}/hf_login`, { method: 'DELETE', signal });

export const getOrphanedModels = (signal?: AbortSignal): Promise<OrphanedModelInfo[]> =>
  requestJson<OrphanedModelInfo[]>(`${MODELS_BASE}/sync/orphaned`, { signal });

export const deleteOrphanedModels = (paths: string[], signal?: AbortSignal): Promise<DeleteOrphanedModelsResponse> =>
  requestJson<DeleteOrphanedModelsResponse>(`${MODELS_BASE}/sync/orphaned`, {
    body: JSON.stringify({ paths }),
    headers: { 'Content-Type': 'application/json' },
    method: 'DELETE',
    signal,
  });

export const emptyModelCache = (signal?: AbortSignal): Promise<EmptyModelCacheResponse> =>
  requestJson<EmptyModelCacheResponse>(`${MODELS_BASE}/empty_model_cache`, { method: 'POST', signal });

/** External image-provider credentials (OpenAI, Gemini, ...). */

const EXTERNAL_PROVIDERS_BASE = '/api/v1/app/external_providers';

export interface ExternalProviderConfig {
  provider_id: string;
  name: string;
  /** Null when a provider file gives none. */
  description: string | null;
  /** False for a provider that authenticates with nothing (a local server): the card has no key field. */
  requires_api_key: boolean;
  api_key_configured: boolean;
  /** The admin's override; null when the provider's own URL is used. */
  base_url: string | null;
  /** Null for a provider without a shared endpoint; see `requires_base_url`. */
  default_base_url: string | null;
  /** True when the provider has no default URL: the admin must set one before it can be used. */
  requires_base_url: boolean;
  /** Why the stored override is not used (it breaks the base-URL rule); null when it is fine or unset. */
  base_url_error: string | null;
}

export const getExternalProviderConfigs = (signal?: AbortSignal): Promise<ExternalProviderConfig[]> =>
  requestJson<ExternalProviderConfig[]>(`${EXTERNAL_PROVIDERS_BASE}/config`, { signal });

export const setExternalProviderConfig = (
  providerId: string,
  config: { api_key?: string; base_url?: string | null },
  signal?: AbortSignal
): Promise<ExternalProviderConfig> =>
  requestJson<ExternalProviderConfig>(`${EXTERNAL_PROVIDERS_BASE}/config/${encodeURIComponent(providerId)}`, {
    body: JSON.stringify(config),
    method: 'POST',
    signal,
  });

export const resetExternalProviderConfig = (
  providerId: string,
  signal?: AbortSignal
): Promise<ExternalProviderConfig> =>
  requestJson<ExternalProviderConfig>(`${EXTERNAL_PROVIDERS_BASE}/config/${encodeURIComponent(providerId)}`, {
    method: 'DELETE',
    signal,
  });

/** The external models folder: its files, and the models they define. */

export type ExternalCatalogFileKind = 'official' | 'official_modified' | 'official_removed' | 'user' | 'online';

export type ExternalCatalogFileStatus =
  | 'current'
  | 'update_available'
  | 'modified'
  | 'modified_update_available'
  | 'needs_newer_invoke'
  | 'new'
  | 'removed'
  | 'removed_online'
  | 'broken'
  | 'own';

export interface ExternalCatalogFile {
  name: string;
  kind: ExternalCatalogFileKind;
  status: ExternalCatalogFileStatus;
  /** A newer revision exists, bundled or online, that this Invoke can apply. */
  update_available: boolean;
  local_revision?: number | null;
  online_revision?: number | null;
  /** Where the newer revision comes from: this Invoke release, or the online catalog. */
  update_source?: 'bundled' | 'online' | null;
  /** The revision that applying `update_source` would install; null when there is no such action. */
  update_revision?: number | null;
  /** The revision a restore would install; null when no restore is possible. */
  restore_revision?: number | null;
  /** The revision the file is recorded at; a restore of a lower `restore_revision` replaces it with an older one. */
  installed_revision?: number | null;
  /** With `needs_newer_invoke`: the Invoke version the online file asks for. */
  required_version?: string | null;
  errors: { location: string; message: string }[];
}

export interface ExternalCatalogStatus {
  /** Why the folder is unusable (the shipped catalog runs read-only instead); null when it works. */
  folder_error?: string | null;
  files: ExternalCatalogFile[];
  /** When the online catalog was last read successfully. */
  online_checked_at?: string | null;
  /** When the latest online check ran, successful or not. */
  online_attempted_at?: string | null;
  /** Why the latest online check failed. */
  online_error?: string | null;
}

export interface ExternalCatalogUpdateResult {
  name: string;
  outcome: 'updated' | 'added' | 'skipped' | 'failed';
  message: string;
  /** The revision written. */
  revision?: number | null;
  /** Set when a restore installed an older revision: the revision it replaced. */
  replaced_revision?: number | null;
}

export interface ExternalCatalogUpdate {
  results: ExternalCatalogUpdateResult[];
  status: ExternalCatalogStatus;
}

const EXTERNAL_CATALOG_BASE = '/api/v1/app/external_models/catalog';

export const getExternalCatalogStatus = (signal?: AbortSignal): Promise<ExternalCatalogStatus> =>
  requestJson<ExternalCatalogStatus>(EXTERNAL_CATALOG_BASE, { signal });

/**
 * Writes the newest usable version of an official file over the folder's copy; the backend reloads the catalog. Only
 * with `allowOlder` (the admin confirmed it) may that be the shipped file at a lower revision than the installed one.
 */
export const restoreExternalCatalogFile = (
  fileName: string,
  allowOlder = false,
  signal?: AbortSignal
): Promise<ExternalCatalogUpdate> =>
  requestJson<ExternalCatalogUpdate>(
    `${EXTERNAL_CATALOG_BASE}/files/${encodeURIComponent(fileName)}/restore${allowOlder ? '?allow_older=true' : ''}`,
    { method: 'POST', signal }
  );

/** Reads the online catalog's index (the only network access); a network failure still answers 200 with `online_error`. */
export const checkExternalCatalog = (signal?: AbortSignal): Promise<ExternalCatalogStatus> =>
  requestJson<ExternalCatalogStatus>(`${EXTERNAL_CATALOG_BASE}/check`, { method: 'POST', signal });

/** `files: null` applies every untouched official file with an update; names also add and restore. */
export const updateExternalCatalog = (
  request: { files: string[] | null; overwrite_modified: string[] },
  signal?: AbortSignal
): Promise<ExternalCatalogUpdate> =>
  requestJson<ExternalCatalogUpdate>(`${EXTERNAL_CATALOG_BASE}/update`, {
    body: JSON.stringify(request),
    method: 'POST',
    signal,
  });

/** Deletes a file the online catalog added and no longer lists. */
export const removeExternalCatalogFile = (fileName: string, signal?: AbortSignal): Promise<ExternalCatalogStatus> =>
  requestJson<ExternalCatalogStatus>(`${EXTERNAL_CATALOG_BASE}/files/${encodeURIComponent(fileName)}/remove`, {
    method: 'POST',
    signal,
  });
