import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type * as GateModule from './SessionExpiryNotice';

const harness = vi.hoisted(() => ({
  listeners: new Set<() => void>(),
  loaded: vi.fn(),
  session: { proxyAuthEnabled: false, proxySignInRequired: false },
}));

vi.mock('./ProxySignInNotice', () => {
  harness.loaded();

  return { ProxySignInNotice: () => <div data-testid="proxy-notice" /> };
});
vi.mock('@features/identity/session', () => ({
  getAuthSession: () => harness.session,
  subscribeAuthSession: (listener: () => void) => {
    harness.listeners.add(listener);

    return () => harness.listeners.delete(listener);
  },
  useAuthSession: () => harness.session,
  watchSessionExpiry: () => () => undefined,
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

let ProxySignInGate: typeof GateModule.ProxySignInGate;

beforeEach(async () => {
  ({ ProxySignInGate } = await import('./SessionExpiryNotice'));
  harness.loaded.mockReset();
  harness.listeners.clear();
  harness.session = { proxyAuthEnabled: false, proxySignInRequired: false };
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

describe('proxy sign-in gate', () => {
  // One scenario in order: the module cache (the mocked notice and the gate's lazy()) lives for the whole file, so the
  // load can be observed only once, and splitting it across tests would make them depend on their order.
  it('fetches the notice ahead of need once the session uses a proxy, and renders it when the proxy asks', async () => {
    await act(() => root.render(<ProxySignInGate />));
    expect(harness.loaded).not.toHaveBeenCalled();

    harness.session = { proxyAuthEnabled: true, proxySignInRequired: false };
    await act(() => {
      for (const listener of harness.listeners) {
        listener();
      }
    });

    await vi.waitFor(() => expect(harness.loaded).toHaveBeenCalledOnce());
    expect(host.querySelector('[data-testid="proxy-notice"]')).toBeNull();

    harness.session = { proxyAuthEnabled: true, proxySignInRequired: true };
    await act(() => root.render(<ProxySignInGate />));

    await vi.waitFor(() => expect(host.querySelector('[data-testid="proxy-notice"]')).not.toBeNull());
    expect(harness.loaded).toHaveBeenCalledOnce();
  });
});
