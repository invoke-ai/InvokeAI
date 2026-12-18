import { getStartersSnapshot, isStarterPlanCurrent, refreshStarters } from '@features/models/data/startersStore';
import { useStarterPreview } from '@features/models/data/useStarterPreview';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { setConnectionStatus } from '@platform/transport/connectionStore';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, it, vi } from 'vitest';

import { ModelInstallRuntime } from './ModelInstallRuntime';

const api = vi.hoisted(() => ({ getStarterModels: vi.fn() }));
vi.mock('@features/models/data/api', async (importOriginal) => ({ ...(await importOriginal<object>()), ...api }));
vi.mock('./useInstallOutcomeToasts', () => ({ useInstallOutcomeToasts: () => undefined }));
vi.mock('@platform/transport/socketHub', () => ({ socketHub: { on: () => () => undefined } }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const Preview = () => {
  const { response } = useStarterPreview('cuda:0');
  return response?.starter_models[0]?.name ?? null;
};

it('revalidates a loaded catalog and its selected device after losing completion events offline', async () => {
  const host = document.createElement('div');
  const root = createRoot(host);
  accountLifecycle.activate('reconnect-test');
  setConnectionStatus('disconnected');
  const catalog = (name: string) => ({ starter_bundles: {}, starter_models: [{ name }] });
  let reconnect!: (response: ReturnType<typeof catalog>) => void;
  const pending = new Promise<ReturnType<typeof catalog>>((resolve) => {
    reconnect = resolve;
  });
  let offline = true;
  api.getStarterModels.mockImplementation((_signal: AbortSignal, device?: string) =>
    device
      ? Promise.resolve(catalog(offline ? 'Missing' : 'Installed'))
      : offline
        ? Promise.resolve(catalog('Initial'))
        : pending
  );
  try {
    await refreshStarters();
    const previous = getStartersSnapshot().revision;
    await act(() =>
      root.render(
        <>
          <ModelInstallRuntime />
          <Preview />
        </>
      )
    );
    await expect.poll(() => host.textContent).toBe('Missing');

    offline = false;
    await act(() => setConnectionStatus('connected'));
    expect(isStarterPlanCurrent()).toBe(false);
    await act(() => reconnect(catalog('Updated')));
    await expect.poll(() => host.textContent).toBe('Installed');
    expect(isStarterPlanCurrent(previous)).toBe(false);
    expect(isStarterPlanCurrent()).toBe(true);
  } finally {
    await act(() => root.unmount());
    accountLifecycle.invalidate();
    setConnectionStatus('connecting');
  }
});
