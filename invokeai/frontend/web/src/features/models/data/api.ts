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
  default_base_url: string;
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

export type ExternalCatalogFileKind = 'official' | 'official_modified' | 'official_removed' | 'user';

export interface ExternalCatalogFile {
  name: string;
  kind: ExternalCatalogFileKind;
  /** An `official_modified` file whose shipped version has changed since the admin started from it. */
  update_available: boolean;
  errors: { location: string; message: string }[];
}

export interface ExternalCatalogStatus {
  /** Why the folder is unusable (the shipped catalog runs read-only instead); null when it works. */
  folder_error: string | null;
  files: ExternalCatalogFile[];
}

const EXTERNAL_CATALOG_BASE = '/api/v1/app/external_models/catalog';

export const getExternalCatalogStatus = (signal?: AbortSignal): Promise<ExternalCatalogStatus> =>
  requestJson<ExternalCatalogStatus>(EXTERNAL_CATALOG_BASE, { signal });

/** Writes the shipped version of an official file over the folder's copy; the backend reloads the catalog. */
export const restoreExternalCatalogFile = (fileName: string, signal?: AbortSignal): Promise<ExternalCatalogStatus> =>
  requestJson<ExternalCatalogStatus>(`${EXTERNAL_CATALOG_BASE}/files/${encodeURIComponent(fileName)}/restore`, {
    method: 'POST',
    signal,
  });
