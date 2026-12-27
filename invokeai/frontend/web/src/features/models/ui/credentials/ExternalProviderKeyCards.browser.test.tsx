import type * as ModelsApi from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import { setExternalProvidersSnapshotForTests } from '@features/models/data/externalProvidersStore';
import { getMiniMaxStatus, useMiniMaxStatus } from '@features/models/data/modelsStore';
import { queryClient } from '@platform/query/client';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { focusManager, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { ExternalProviderKeyCards } from './ExternalProviderKeyCards';

const { configs, save, status } = vi.hoisted(() => ({ configs: vi.fn(), save: vi.fn(), status: vi.fn() }));
vi.mock('@features/models/data/api', async (original) => ({
  ...(await original<typeof ModelsApi>()),
  getExternalProviderConfigs: configs,
  setExternalProviderConfig: save,
  fetchMiniMaxStatus: status,
}));
vi.mock('@features/models/data/installsStore', () => ({ refreshInstalls: () => undefined }));
vi.mock('@features/models/data/startersStore', () => ({ refreshStartersIfLoaded: () => undefined }));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

it('preserves a custom image endpoint on key rotation and requires a fresh key to switch endpoints', async () => {
  accountLifecycle.activate('admin');
  const config = { api_key_configured: true, base_url: 'https://images.example.test', provider_id: 'minimax' };
  configs.mockResolvedValue([config]);
  save.mockResolvedValueOnce(config).mockResolvedValueOnce({ ...config, base_url: 'https://api.minimax.cn' });
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  try {
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <ExternalProviderKeyCards onError={vi.fn()} />
        </ChakraProvider>
      )
    );
    const region = host.querySelector('select')!;
    const password = host.querySelector<HTMLInputElement>('input[type="password"]')!;
    const button = [...host.querySelectorAll('button')].find((candidate) => candidate.textContent === 'common.save')!;
    expect(region.value).toBe('custom');
    await act(() => userEvent.fill(password, 'rotated'));
    await act(() => userEvent.click(button));
    expect(save.mock.calls[0]?.slice(0, 2)).toEqual([
      'minimax',
      { api_key: 'rotated', base_url: 'https://images.example.test' },
    ]);
    await act(() => userEvent.selectOptions(region, 'https://api.minimax.cn'));
    expect(button.disabled).toBe(true);
    await act(() => userEvent.fill(password, 'cn-key'));
    await act(() => userEvent.click(button));
    expect(save.mock.calls[1]?.slice(0, 2)).toEqual([
      'minimax',
      { api_key: 'cn-key', base_url: 'https://api.minimax.cn' },
    ]);
    await act(() => userEvent.selectOptions(region, 'custom'));
    expect(host.querySelector<HTMLInputElement>('[aria-label="models.baseUrlFor"]')?.value).toBe('');
    expect(button.disabled).toBe(true);
  } finally {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  }
});

it('refreshes a cached MiniMax card on open and focus without redirecting an in-progress key edit', async () => {
  accountLifecycle.activate('admin');
  const global = { api_key_configured: true, base_url: null, provider_id: 'minimax' };
  const china = { ...global, base_url: 'https://api.minimax.cn' };
  setExternalProvidersSnapshotForTests({ configs: [global], status: 'loaded' });
  configs.mockResolvedValue([china]);
  save.mockResolvedValueOnce(china);
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const refocus = () =>
    act(() => {
      window.dispatchEvent(new Event('focus'));
    });
  try {
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <ExternalProviderKeyCards onError={vi.fn()} />
        </ChakraProvider>
      )
    );
    const region = host.querySelector('select')!;
    const password = host.querySelector<HTMLInputElement>('input[type="password"]')!;
    const button = [...host.querySelectorAll('button')].find((candidate) => candidate.textContent === 'common.save')!;
    expect(region.value).toBe(china.base_url);
    configs.mockResolvedValue([global]);
    await refocus();
    expect(region.value).toBe('https://api.minimax.io');
    configs.mockResolvedValue([china]);
    await refocus();
    expect(region.value).toBe(china.base_url);
    await act(() => userEvent.fill(password, 'china-secret'));
    configs.mockResolvedValue([global]);
    await refocus();
    expect(region.value).toBe(china.base_url);
    expect(password.value).toBe('china-secret');
    await act(() => userEvent.click(button));
    expect(save.mock.lastCall?.slice(0, 2)).toEqual(['minimax', { api_key: 'china-secret', base_url: china.base_url }]);
    await refocus();
    expect(region.value).toBe('https://api.minimax.io');
    await act(() => userEvent.selectOptions(region, 'custom'));
    const url = host.querySelector<HTMLInputElement>('[aria-label="models.baseUrlFor"]')!;
    await act(() => userEvent.fill(url, 'https://draft.example.test'));
    configs.mockResolvedValue([china]);
    await refocus();
    expect(region.value).toBe('custom');
    expect(url.value).toBe('https://draft.example.test');
  } finally {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  }
});

it('updates the displayed and queued MiniMax region when another client edits the key', async () => {
  accountLifecycle.activate('viewer');
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
  const host = document.createElement('div');
  const root = createRoot(host);
  const Region = () => <span>{useMiniMaxStatus(true).data?.region}</span>;
  const checkRegion = async (region: string) => {
    await act(() => vi.advanceTimersByTimeAsync(10));
    expect(host.textContent).toBe(region);
    expect(getMiniMaxStatus()?.region).toBe(region);
  };
  try {
    status.mockResolvedValue({ configured: true, region: 'global' });
    await act(() =>
      root.render(
        <QueryClientProvider client={queryClient}>
          <Region />
        </QueryClientProvider>
      )
    );
    await checkRegion('global');
    status.mockResolvedValue({ configured: true, region: 'cn' });
    await act(() => vi.advanceTimersByTimeAsync(30_000));
    await checkRegion('cn');
    await act(() => focusManager.setFocused(false));
    status.mockResolvedValue({ configured: true, region: 'global' });
    await act(() => focusManager.setFocused(true));
    await checkRegion('global');
  } finally {
    await act(() => root.unmount());
    focusManager.setFocused(undefined);
    queryClient.clear();
    vi.useRealTimers();
    accountLifecycle.invalidate();
  }
});
