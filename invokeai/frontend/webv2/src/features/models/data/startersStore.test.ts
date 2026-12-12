import type { ModelConfig, StarterModelResponse } from '@features/models/core/types';

import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({ getStarterModels: vi.fn() }));

vi.mock('./api', () => api);

const response = { starter_bundles: {}, starter_models: [] };

describe('starters store', () => {
  beforeEach(() => {
    vi.resetModules();
    api.getStarterModels.mockReset();
  });

  it('dedupes concurrent refreshes and keeps the catalog when the trailing rerun fails', async () => {
    api.getStarterModels.mockResolvedValueOnce(response).mockRejectedValueOnce(new Error('outage'));
    const store = await import('./startersStore');

    const first = store.refreshStarters();
    expect(store.refreshStarters()).toBe(first);
    await first;
    expect(store.getStartersSnapshot()).toMatchObject({ response, status: 'loaded' });

    await new Promise((resolve) => {
      setTimeout(resolve, 0);
    });
    expect(api.getStarterModels).toHaveBeenCalledTimes(2);
    expect(store.getStartersSnapshot()).toMatchObject({ error: 'outage', response, status: 'loaded' });
  });

  it('ensures once and skips invalidation before the first request', async () => {
    api.getStarterModels.mockResolvedValue(response);
    const store = await import('./startersStore');

    store.refreshStartersIfLoaded();
    expect(api.getStarterModels).not.toHaveBeenCalled();

    store.ensureStartersLoaded();
    store.ensureStartersLoaded();
    await Promise.resolve();
    expect(api.getStarterModels).toHaveBeenCalledTimes(1);
  });

  it('refreshes an install that lands during the initial read without offering the stale plan', async () => {
    const fresh = { ...response, starter_models: [{ source: 'main', is_installed: true }] };
    let finish!: (value: typeof fresh) => void;
    const second = new Promise<typeof fresh>((resolve) => {
      finish = resolve;
    });
    api.getStarterModels.mockResolvedValueOnce(response).mockReturnValueOnce(second);
    const store = await import('./startersStore');
    const first = store.refreshStarters();
    store.refreshStartersIfLoaded();
    await first;
    expect(store.getStartersSnapshot().response).toBeNull();
    finish(fresh);
    await vi.waitFor(() => expect(store.getStartersSnapshot().response).toEqual(fresh));
  });

  it('blocks superseded plans immediately, through a failed read and after retry', async () => {
    const store = await import('./startersStore');
    api.getStarterModels
      .mockResolvedValueOnce(response)
      .mockRejectedValueOnce(new Error('outage'))
      .mockResolvedValueOnce(response);
    await store.refreshStarters();
    const previewRevision = store.getStartersSnapshot().revision;
    expect(store.isStarterPlanCurrent(previewRevision)).toBe(true);

    store.invalidateStarterPlan();
    expect(store.getStartersSnapshot().response).toBe(response);
    expect(store.isStarterPlanCurrent(previewRevision)).toBe(false);

    await store.refreshStarters();
    expect(store.getStartersSnapshot()).toMatchObject({ error: 'outage', response, isCurrent: false });
    store.ensureStartersLoaded();
    await vi.waitFor(() => expect(store.isStarterPlanCurrent()).toBe(true));
    expect(store.isStarterPlanCurrent(previewRevision)).toBe(false);
  });

  it('retries a failed load on the next ensure instead of sticking in error', async () => {
    api.getStarterModels.mockRejectedValueOnce(new Error('outage')).mockResolvedValueOnce(response);
    const store = await import('./startersStore');

    store.ensureStartersLoaded();
    await vi.waitFor(() => {
      expect(store.getStartersSnapshot().status).toBe('error');
    });

    store.ensureStartersLoaded();
    await vi.waitFor(() => {
      expect(store.getStartersSnapshot()).toMatchObject({ response, status: 'loaded' });
    });
    expect(api.getStarterModels).toHaveBeenCalledTimes(2);
  });

  it('clears the catalog on account switch', async () => {
    const account = await import('@platform/state/accountLifecycle');
    account.accountLifecycle.activate('user-a');
    api.getStarterModels.mockResolvedValue(response);
    const store = await import('./startersStore');

    await store.refreshStarters();
    expect(store.getStartersSnapshot().status).toBe('loaded');
    const previous = store.getStartersSnapshot().revision;

    account.accountLifecycle.invalidate();
    account.accountLifecycle.activate('user-b');

    expect(store.getStartersSnapshot()).toMatchObject({ response: null, status: 'idle' });
    await store.refreshStarters();
    expect(store.isStarterPlanCurrent(previous)).toBe(false);
  });
});

it('does not count registered refiners, component-only mains or missing files as custom generators', async () => {
  const { hasGenerator, resolveStarterPreset } = await import('./startersStore');
  const model = { key: 'primary', type: 'main', base: 'sdxl' } as ModelConfig;
  const file = {
    source: 'source',
    role: 'model',
    size_bytes: 1,
    installed_key: model.key,
    missing_key: null as string | null,
  };
  const catalog: NonNullable<StarterModelResponse['catalog']> = {
    devices: [],
    ram_bytes: null,
    free_bytes: null,
    offer: { source: file.source, steps: 10, width: 512, height: 512, evidence: 'Test' },
    rows: [
      {
        name: 'component',
        task: 'Shared',
        scope: 'components',
        summary: '',
        license: null,
        builds: [
          {
            source: file.source,
            label: 'full',
            meaning: 'full',
            memory_bytes: null,
            download_bytes: 0,
            fit: 'fits',
            reason: null,
            estimated: false,
            gated: false,
            files: [file],
          },
        ],
      },
    ],
  };
  const data = { ...response, catalog };
  expect(hasGenerator([{ ...model, base: 'sdxl-refiner' }], null)).toBe(false);
  expect(hasGenerator([model], data)).toBe(false);
  expect(hasGenerator([{ ...model, key: 'custom' }], data)).toBe(true);
  catalog.rows[0]!.scope = 'models';
  expect(hasGenerator([model], data)).toBe(true);
  expect(resolveStarterPreset(model.key, data, new Map([[model.key, { ...model, is_missing: true }]]))).toBeNull();
  file.missing_key = model.key;
  expect(hasGenerator([model], data)).toBe(false);
  expect(resolveStarterPreset(model.key, data, new Map([[model.key, model]]))).toBeNull();
});
