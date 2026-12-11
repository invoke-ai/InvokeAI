import type * as ModelsApi from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import {
  refreshExternalProviders,
  setExternalProvidersSnapshotForTests,
} from '@features/models/data/externalProvidersStore';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ExternalProviderKeyCards } from './ExternalProviderKeyCards';

const api = vi.hoisted(() => ({ getExternalProviderConfigs: vi.fn(), setExternalProviderConfig: vi.fn() }));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  ...api,
}));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: { title?: string }) => (values?.title ? `${key}:${values.title}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const config = (providerId: string, overrides: Record<string, unknown> = {}) => ({
  api_key_configured: false,
  base_url: null,
  base_url_error: null,
  requires_base_url: false,
  default_base_url: `https://${providerId}.example`,
  description: `About ${providerId}`,
  name: `Name of ${providerId}`,
  provider_id: providerId,
  requires_api_key: true,
  ...overrides,
});

describe('ExternalProviderKeyCards', () => {
  let host: HTMLDivElement;
  let root: Root;

  const render = async (configs: unknown[]) => {
    api.getExternalProviderConfigs.mockResolvedValue(configs);
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ExternalProviderKeyCards onError={vi.fn()} />
        </ChakraProvider>
      );
    });
    await act(async () => {
      await refreshExternalProviders();
    });
  };

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    api.getExternalProviderConfigs.mockReset();
    api.setExternalProviderConfig.mockReset();
    setExternalProvidersSnapshotForTests({ configs: null, error: null, status: 'idle' });
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
  });

  it('draws a card from the catalog for a provider Invoke has never heard of, with no key field when none is needed', async () => {
    await render([
      config('mystery'),
      config('localserver', { default_base_url: 'http://localhost:8080', requires_api_key: false }),
    ]);

    expect(host.textContent).toContain('Name of mystery');
    expect(host.textContent).toContain('About mystery');
    expect(host.querySelectorAll('input[type="password"]')).toHaveLength(1);
    expect(host.textContent).toContain('models.keyStatus.notNeeded');
  });

  it('shows the server reason beside the base URL field when it rejects the override', async () => {
    api.setExternalProviderConfig.mockRejectedValue(
      new (await import('@platform/transport/http')).ApiError(JSON.stringify({ detail: 'base_url must be https' }), 400)
    );
    await render([config('localserver', { base_url: 'http://x.example', requires_api_key: false })]);

    await vi.waitFor(() => expect(host.querySelector('input[aria-label^="models.baseUrlFor"]')).not.toBeNull());
    const input = host.querySelector<HTMLInputElement>('input[aria-label^="models.baseUrlFor"]')!;
    expect(input.placeholder).toBe('https://localserver.example');
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')!.set!;

    await act(() => {
      setter.call(input, 'http://y.example');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await act(() => {
      host.querySelector<HTMLButtonElement>('button:not([disabled])')!.click();
    });

    await vi.waitFor(() => expect(host.querySelector('[role="alert"]')?.textContent).toBe('base_url must be https'));
  });

  it('shows why a stored base URL is rejected even while the override field is collapsed', async () => {
    await render([config('seedream', { base_url_error: 'base_url must be https', base_url: null })]);

    expect(host.querySelector('input[aria-label^="models.baseUrlFor"]')).toBeNull();
    expect(host.querySelector('[role="alert"]')?.textContent).toBe('base_url must be https');
  });

  it('asks for the base URL of a provider without a default and clears the state once one is saved', async () => {
    api.setExternalProviderConfig.mockResolvedValue(
      config('azure', {
        api_key_configured: true,
        base_url: 'https://res.services.example',
        default_base_url: null,
        requires_base_url: true,
      })
    );
    await render([config('azure', { default_base_url: null, requires_base_url: true })]);

    const input = host.querySelector<HTMLInputElement>('input[aria-label^="models.baseUrlFor"]')!;
    expect(input.placeholder).toBe('models.baseUrlRequired');
    expect(host.querySelector('[role="switch"], input[type="checkbox"]')).toBeNull();
    expect(host.textContent).toContain('models.keyStatus.baseUrlMissing');
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')!.set!;

    await act(() => {
      setter.call(input, 'https://res.services.example');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await act(() => {
      host.querySelector<HTMLButtonElement>('button:not([disabled])')!.click();
    });

    await vi.waitFor(() => expect(host.textContent).not.toContain('models.keyStatus.baseUrlMissing'));
    expect(api.setExternalProviderConfig).toHaveBeenCalledWith(
      'azure',
      { base_url: 'https://res.services.example' },
      expect.anything()
    );
  });
});
