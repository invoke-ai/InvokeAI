/* eslint-disable react-perf/jsx-no-new-object-as-prop */
import type { InvocationCacheStatusDTO } from '@features/queue/data/serverTypes';
import type * as Http from '@platform/transport/http';

import { ChakraProvider } from '@chakra-ui/react';
import { queryClient } from '@platform/query/client';
import { QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { refreshWatchedModelCacheStats } from './modelCacheStore';
import { QueueHeaderActions } from './QueueHeaderActions';
import { createTestQueueUiAdapter } from './queueUiAdapter.testing';
import { QueueUiProvider, type QueueUiAdapter } from './QueueUiContext';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    i18n: { language: 'en' },
    t: (key: string, values?: Record<string, unknown>) => (values ? `${key} ${JSON.stringify(values)}` : key),
  }),
}));

/** One fake server behind `apiFetchJson`: both caches' reads and commands, by path and method. */
const server = vi.hoisted(() => ({
  clearInvocations: vi.fn<() => Promise<unknown>>(),
  invocationStatus: vi.fn<() => Promise<unknown>>(),
  modelState: vi.fn<() => Promise<unknown>>(),
  modelTotals: vi.fn<() => Promise<unknown>>(),
  setInvocationsEnabled: vi.fn<(enabled: boolean) => Promise<unknown>>(),
  unload: vi.fn<(body: unknown) => Promise<unknown>>(),
}));
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<typeof Http>()),
  apiFetchJson: (path: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    if (path === '/api/v1/app/invocation_cache/status') {
      return server.invocationStatus();
    }
    if (path === '/api/v1/app/invocation_cache' && method === 'DELETE') {
      return server.clearInvocations();
    }
    if (path === '/api/v1/app/invocation_cache/enable' || path === '/api/v1/app/invocation_cache/disable') {
      return server.setInvocationsEnabled(path.endsWith('enable'));
    }
    if (path === '/api/v2/models/model_cache') {
      return server.modelState();
    }
    if (path === '/api/v2/models/model_cache/totals') {
      return server.modelTotals();
    }
    if (path === '/api/v2/models/model_cache/unload' && method === 'POST') {
      return server.unload(JSON.parse(init?.body as string));
    }
    throw new Error(`Unexpected request ${method} ${path}`);
  },
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const GIB = 1024 ** 3;

const invocationStatus = (overrides: Partial<InvocationCacheStatusDTO> = {}): InvocationCacheStatusDTO => ({
  enabled: true,
  hits: 41,
  max_size: 512,
  misses: 9,
  size: 214,
  ...overrides,
});

const modelState = (overrides: Record<string, unknown> = {}) => ({
  devices: [
    {
      device: 'cuda:0',
      held_cache_key: 'flux:transformer',
      held_name: 'FLUX.1 dev',
      name: 'NVIDIA GeForce RTX 4090',
      vram_limit_bytes: 24 * GIB,
      vram_used_bytes: 10 * GIB,
    },
  ],
  idle_bytes: GIB / 4,
  idle_count: 1,
  model_count: 2,
  models: [
    {
      cache_device: 'cuda:0',
      cache_key: 'flux:transformer',
      device: 'cuda:0',
      idle_since: null,
      model_key: 'flux',
      name: 'FLUX.1 dev',
      size_bytes: 10 * GIB,
      state: 'in_use',
      submodel: 'transformer',
      vram_bytes: 10 * GIB,
    },
    {
      cache_device: 'cuda:0',
      cache_key: 'sdxl:vae',
      device: null,
      idle_since: '2026-12-08T17:00:00Z',
      model_key: 'sdxl',
      name: 'SDXL',
      size_bytes: GIB / 4,
      state: 'idle',
      submodel: 'vae',
      vram_bytes: 0,
    },
  ],
  ram_limit_bytes: 32 * GIB,
  ram_used_bytes: 16 * GIB,
  stale: false,
  ...overrides,
});

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  queryClient.clear();
  vi.clearAllMocks();
  server.invocationStatus.mockResolvedValue(invocationStatus());
  server.modelState.mockResolvedValue(modelState());
  server.modelTotals.mockResolvedValue({
    model_count: 2,
    ram_limit_bytes: 32 * GIB,
    ram_used_bytes: 16 * GIB,
    stale: false,
  });
  server.clearInvocations.mockResolvedValue(null);
  server.setInvocationsEnabled.mockResolvedValue(null);
  server.unload.mockResolvedValue({
    bytes_freed: GIB / 4,
    models_unloaded: 1,
    skipped_in_use: [],
    vram_release_refused: false,
  });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const ADMIN: Partial<QueueUiAdapter> = { canManageInvocationCache: true, canManageModelCache: true };
const MEMBER: Partial<QueueUiAdapter> = { viewer: 'member' };

const render = async (access: Partial<QueueUiAdapter> = ADMIN) => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={queryClient}>
          <QueueUiProvider adapter={createTestQueueUiAdapter(access)}>
            <QueueHeaderActions />
          </QueueUiProvider>
        </QueryClientProvider>
      </ChakraProvider>
    )
  );

  return host.querySelector<HTMLButtonElement>('button')!;
};

const dialog = () => document.querySelector<HTMLElement>('[role="dialog"]');

const open = async (access?: Partial<QueueUiAdapter>) => {
  const trigger = await render(access);
  await act(() => userEvent.click(trigger));
  await vi.waitFor(() => expect(dialog()).not.toBeNull());
  await vi.waitFor(() => expect(dialog()!.textContent).not.toContain('widgets.queue.caches.loading'));

  return trigger;
};

const buttonNamed = (prefix: string, includes = '') =>
  [...dialog()!.querySelectorAll('button')].find((candidate) => {
    const name = candidate.getAttribute('aria-label') ?? candidate.textContent ?? '';
    return name.startsWith(prefix) && name.includes(includes);
  })!;

describe('QueueHeaderActions', () => {
  it("shows an administrator the server's RAM, each GPU and a busy cache's last reading, moving focus in and out", async () => {
    server.modelState.mockResolvedValue(modelState({ stale: true }));
    const trigger = await open();
    const text = dialog()!.textContent;

    expect(trigger.getAttribute('aria-label')).toBe('widgets.queue.caches.title');
    await vi.waitFor(() => expect(document.activeElement).toBe(dialog()));
    expect(text).toContain('16.0/32.0 GiB');
    expect(text).toContain('"model":"FLUX.1 dev"');
    expect(text).toContain('10.0/24.0 GiB');
    expect(text).toContain('widgets.queue.caches.stale');
    expect(text).not.toContain('widgets.queue.caches.unavailable');
    expect(server.modelTotals).not.toHaveBeenCalled();

    await act(() => userEvent.keyboard('{Escape}'));
    await vi.waitFor(() => expect(dialog()).toBeNull());
    expect(document.activeElement).toBe(trigger);
  });

  it('shows a member read-only totals without reading the admin-only model list', async () => {
    await open(MEMBER);
    const text = dialog()!.textContent;

    expect(text).toContain('16.0/32.0 GiB');
    expect(text).toContain('widgets.queue.caches.onReused {"percent":82}');
    expect(dialog()!.querySelectorAll('button, input')).toHaveLength(0);
    expect(server.modelTotals).toHaveBeenCalledOnce();
    expect(server.modelState).not.toHaveBeenCalled();
  });

  it('unloads every idle model or one named idle model, keeps an in-use model, and rereads the cache', async () => {
    await open();

    await act(() => buttonNamed('widgets.queue.caches.unloadIdleCount').click());
    await vi.waitFor(() => expect(dialog()!.textContent).toContain('widgets.queue.caches.unloaded'));
    expect(server.unload).toHaveBeenLastCalledWith({ cache_keys: null });
    expect(server.modelState).toHaveBeenCalledTimes(2);

    await act(() => buttonNamed('widgets.queue.caches.ram').click());
    const inUse = buttonNamed('widgets.queue.caches.unloadModel', 'FLUX.1 dev');
    expect(inUse.getAttribute('aria-disabled')).toBe('true');
    expect(document.getElementById(inUse.getAttribute('aria-describedby')!)?.textContent).toBe(
      'widgets.queue.caches.inUseReason'
    );
    await act(() => inUse.click());
    expect(server.unload).toHaveBeenCalledOnce();

    await act(() => buttonNamed('widgets.queue.caches.unloadModel', 'SDXL').click());
    await vi.waitFor(() => expect(server.unload).toHaveBeenLastCalledWith({ cache_keys: ['sdxl:vae'] }));
  });

  it('reads no cache while closed, and follows model loads only while open', async () => {
    const trigger = await render();
    // What the realtime runtime does on a model load or reconnect.
    await refreshWatchedModelCacheStats();

    expect(server.modelState).not.toHaveBeenCalled();
    expect(server.invocationStatus).not.toHaveBeenCalled();

    await act(() => userEvent.click(trigger));
    await vi.waitFor(() => expect(server.modelState).toHaveBeenCalledOnce());
    await act(() => refreshWatchedModelCacheStats());
    expect(server.modelState).toHaveBeenCalledTimes(2);

    await act(() => userEvent.keyboard('{Escape}'));
    await vi.waitFor(() => expect(dialog()).toBeNull());
    await refreshWatchedModelCacheStats();
    expect(server.modelState).toHaveBeenCalledTimes(2);
  });

  it('clears the invocation cache and switches it off', async () => {
    await open();

    await act(() => buttonNamed('widgets.queue.caches.clearInvocations').click());
    await vi.waitFor(() => expect(dialog()!.textContent).toContain('widgets.queue.caches.invocationCleared'));
    expect(server.clearInvocations).toHaveBeenCalledOnce();

    const toggle = dialog()!.querySelector<HTMLInputElement>(
      'input[aria-label="widgets.queue.caches.useInvocationCache"]'
    )!;
    expect(toggle.checked).toBe(true);
    await act(() => userEvent.click(toggle.closest('label')!));
    await vi.waitFor(() => expect(server.setInvocationsEnabled).toHaveBeenCalledWith(false));
  });
});
