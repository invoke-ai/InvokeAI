import { ApiError } from '@platform/transport/http';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { ModelsDataPort } from './transport';

const mocks = vi.hoisted(() => ({
  request: vi.fn(),
  apiFetchJson: vi.fn(),
}));

vi.mock('./transport', () => ({
  browserModelsDataPort: {
    buildUrl: (path: string) => path,
    request: mocks.request,
    requestJson: mocks.apiFetchJson,
  } satisfies ModelsDataPort,
}));

vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...((await importOriginal()) as Record<string, unknown>),
  apiFetch: mocks.request,
  apiFetchJson: mocks.apiFetchJson,
}));

describe('installModel', () => {
  beforeEach(() => {
    mocks.apiFetchJson.mockReset();
    mocks.apiFetchJson.mockResolvedValue({
      id: 1,
      source: 'https://example.test/model.safetensors',
      status: 'waiting',
    });
  });

  it('sends remote source credentials in a header instead of the URL', async () => {
    const { installModel } = await import('./api');
    const controller = new AbortController();

    await installModel(
      {
        accessToken: 'secret-token',
        config: { name: 'Model' },
        source: 'https://example.test/model',
      },
      controller.signal
    );

    const [url, init] = mocks.apiFetchJson.mock.calls[0] as [string, RequestInit];

    expect(url).toBe('/api/v2/models/install?source=https%3A%2F%2Fexample.test%2Fmodel&weight_storage_api=2');
    expect(url).not.toContain('secret-token');
    expect(init.headers).toEqual({ 'X-Model-Source-Access-Token': 'secret-token' });
    expect(JSON.parse(init.body as string)).toEqual({ name: 'Model' });
    expect(init.signal).toBe(controller.signal);
  });

  it('asks supported loaders to apply modern storage to the identified model', async () => {
    const { installModel } = await import('./api');

    await installModel({ source: '/models/candidates', weightStorageIfSupported: true });

    expect(mocks.apiFetchJson.mock.calls[0]?.[0]).toBe(
      '/api/v2/models/install?source=%2Fmodels%2Fcandidates&weight_storage_if_supported=true&weight_storage_api=2'
    );
  });
});

describe('cancelModelInstall', () => {
  it('returns the job state after the delete so a completed no-op is visible', async () => {
    mocks.request.mockReset().mockResolvedValue(new Response());
    const completed = { id: 4, source: 'org/model', status: 'completed' };
    mocks.apiFetchJson.mockReset().mockResolvedValue(completed);
    const { cancelModelInstall } = await import('./api');
    const controller = new AbortController();

    await expect(cancelModelInstall(4, controller.signal)).resolves.toEqual(completed);

    expect(mocks.request).toHaveBeenCalledWith('/api/v2/models/install/4?weight_storage_api=2', {
      method: 'DELETE',
      signal: controller.signal,
    });
    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v2/models/install/4?weight_storage_api=2', {
      signal: controller.signal,
    });
  });

  it('treats a post-delete 404 as a successfully pruned job', async () => {
    mocks.request.mockReset().mockResolvedValue(new Response());
    mocks.apiFetchJson.mockReset().mockRejectedValue(new ApiError('Not found', 404));
    const { cancelModelInstall } = await import('./api');

    await expect(cancelModelInstall(4)).resolves.toBeNull();
  });
});

describe('weight storage API negotiation', () => {
  beforeEach(() => {
    mocks.request.mockReset().mockResolvedValue(new Response());
    mocks.apiFetchJson.mockReset().mockResolvedValue({ models: [] });
  });

  it('uses API 2 for model reads, capability reads, updates, installs, and job responses', async () => {
    const {
      bulkGetModelIdentification,
      convertModelToDiffusers,
      getFp8StorageSupport,
      getModelIdentification,
      listMissingModels,
      listModelInstalls,
      listModelKeysByDateAdded,
      listModels,
      pauseModelInstall,
      resumeModelInstall,
      restartFailedModelInstall,
      restartModelInstallFile,
      reidentifyModel,
      updateModel,
    } = await import('./api');

    await listModels();
    await listModelKeysByDateAdded();
    await listMissingModels();
    await getFp8StorageSupport();
    await updateModel('model-a', { default_settings: { weight_storage: 'nvfp4' } });
    await getModelIdentification('model-a');
    await bulkGetModelIdentification(['model-a']);
    await reidentifyModel('model-a');
    await convertModelToDiffusers('model-a');
    await listModelInstalls();
    await pauseModelInstall(3);
    await resumeModelInstall(3);
    await restartFailedModelInstall(3);
    await restartModelInstallFile(3, 'https://example.test/model.safetensors');

    expect(mocks.apiFetchJson.mock.calls.map(([url]) => url)).toEqual([
      '/api/v2/models/?weight_storage_api=2',
      '/api/v2/models/?order_by=created_at&weight_storage_api=2',
      '/api/v2/models/missing?weight_storage_api=2',
      '/api/v2/models/fp8_storage_support?weight_storage_api=2',
      '/api/v2/models/i/model-a?weight_storage_api=2',
      '/api/v2/models/i/model-a/identification?weight_storage_api=2',
      '/api/v2/models/i/bulk_identification?weight_storage_api=2',
      '/api/v2/models/i/model-a/reidentify?weight_storage_api=2',
      '/api/v2/models/convert/model-a?weight_storage_api=2',
      '/api/v2/models/install?weight_storage_api=2',
      '/api/v2/models/install/3/pause?weight_storage_api=2',
      '/api/v2/models/install/3/resume?weight_storage_api=2',
      '/api/v2/models/install/3/restart_failed?weight_storage_api=2',
      '/api/v2/models/install/3/restart_file?weight_storage_api=2',
    ]);
  });
});

describe('quantized-copy API', () => {
  beforeEach(() => {
    mocks.request.mockReset().mockResolvedValue(new Response());
    mocks.apiFetchJson.mockReset().mockResolvedValue({ id: 0, source: 'model-a', status: 'waiting' });
  });

  it('loads source-backed options without a preference API projection', async () => {
    const { getQuantizedCopyOptions } = await import('./api');
    const controller = new AbortController();

    await getQuantizedCopyOptions('model/a', controller.signal);

    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v2/models/i/model%2Fa/quantized-copy/options', {
      signal: controller.signal,
    });
  });

  it('queues the selected storage through API 2 and reads job ID zero', async () => {
    const { getModelInstallJob, saveQuantizedCopy } = await import('./api');
    const controller = new AbortController();

    await saveQuantizedCopy('model/a', { name: 'Dense copy', weight_storage: 'nvfp4' }, controller.signal);
    await getModelInstallJob(0, controller.signal);

    expect(mocks.apiFetchJson.mock.calls[0]).toEqual([
      '/api/v2/models/i/model%2Fa/quantized-copy?weight_storage_api=2',
      {
        body: JSON.stringify({ name: 'Dense copy', weight_storage: 'nvfp4' }),
        method: 'POST',
        signal: controller.signal,
      },
    ]);
    expect(mocks.apiFetchJson).toHaveBeenLastCalledWith('/api/v2/models/install/0?weight_storage_api=2', {
      signal: controller.signal,
    });
  });
});

describe('account-owned model requests', () => {
  beforeEach(() => {
    mocks.request.mockReset().mockResolvedValue(new Response());
    mocks.apiFetchJson.mockReset().mockResolvedValue([]);
  });

  it('forwards one account signal through lookup, credentials, relationships, maintenance, and image requests', async () => {
    const {
      deleteOrphanedModels,
      getExternalProviderConfigs,
      getHuggingFaceModels,
      pruneCompletedModelInstalls,
      updateModelImage,
    } = await import('./api');
    const { addModelRelationship } = await import('./relationshipsApi');
    const controller = new AbortController();
    const image = new Blob(['image'], { type: 'image/png' });

    await getHuggingFaceModels('owner/repo', controller.signal);
    await getExternalProviderConfigs(controller.signal);
    await deleteOrphanedModels(['/models/orphan'], controller.signal);
    await addModelRelationship('model-a', 'model-b', controller.signal);
    await expect(pruneCompletedModelInstalls(controller.signal)).resolves.toEqual([]);
    await updateModelImage('model-a', image, controller.signal);

    expect(mocks.apiFetchJson).toHaveBeenNthCalledWith(
      1,
      '/api/v2/models/hugging_face?hugging_face_repo=owner%2Frepo',
      { signal: controller.signal }
    );
    expect(mocks.apiFetchJson).toHaveBeenNthCalledWith(2, '/api/v1/app/external_providers/config', {
      signal: controller.signal,
    });
    expect(mocks.apiFetchJson).toHaveBeenNthCalledWith(3, '/api/v2/models/sync/orphaned', {
      body: JSON.stringify({ paths: ['/models/orphan'] }),
      headers: { 'Content-Type': 'application/json' },
      method: 'DELETE',
      signal: controller.signal,
    });
    expect(mocks.request).toHaveBeenNthCalledWith(1, '/api/v1/model_relationships/', {
      body: JSON.stringify({ model_key_1: 'model-a', model_key_2: 'model-b' }),
      headers: { 'Content-Type': 'application/json' },
      method: 'POST',
      signal: controller.signal,
    });
    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v2/models/install', {
      method: 'DELETE',
      signal: controller.signal,
    });
    expect(mocks.request).toHaveBeenNthCalledWith(
      2,
      '/api/v2/models/i/model-a/image',
      expect.objectContaining({ method: 'PATCH', signal: controller.signal })
    );
  });
});

describe('bulkReidentifyModels', () => {
  it('POSTs the key list as JSON and forwards the abort signal', async () => {
    mocks.apiFetchJson.mockReset().mockResolvedValue({ failed: [], succeeded: ['a', 'b'] });
    const { bulkReidentifyModels } = await import('./api');
    const controller = new AbortController();

    const result = await bulkReidentifyModels(['a', 'b'], controller.signal);

    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v2/models/i/bulk_reidentify', {
      body: JSON.stringify({ keys: ['a', 'b'] }),
      headers: { 'Content-Type': 'application/json' },
      method: 'POST',
      signal: controller.signal,
    });
    expect(result).toEqual({ failed: [], succeeded: ['a', 'b'] });
  });
});
