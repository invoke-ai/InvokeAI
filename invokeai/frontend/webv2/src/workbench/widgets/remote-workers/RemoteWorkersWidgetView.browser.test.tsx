import type * as HttpModule from '@platform/transport/http';
import type { WidgetViewProps } from '@workbench/widgetContracts';

import { ChakraProvider } from '@chakra-ui/react';
import { loadRemoteWorkersSettings, getRemoteWorkersSettings } from '@features/queue/data/remoteWorkersStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { RemoteWorkersWidgetView } from './RemoteWorkersWidgetView';

const mocks = vi.hoisted(() => ({ apiFetchJson: vi.fn() }));
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<typeof HttpModule>()),
  apiFetchJson: (...args: unknown[]) => mocks.apiFetchJson(...args),
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const workerUrl = 'http://192.168.1.101:9090';
const widgetProps = {} as WidgetViewProps;

const getSettingsButton = () =>
  document.querySelector<HTMLButtonElement>('[aria-label="widgets.remoteWorkers.worker.settings"]');
const getRemoveButton = () =>
  [...document.querySelectorAll<HTMLButtonElement>('button')].find(
    (button) => button.textContent === 'widgets.remoteWorkers.login.remove'
  );
const getEmail = () => document.querySelector<HTMLInputElement>('input[type="email"]')?.value;

const countHealthRequests = () =>
  mocks.apiFetchJson.mock.calls.filter(([path]) => String(path).startsWith('/api/v1/remote_workers/status?')).length;

describe('Remote Workers credential lifecycle', () => {
  it('hides only model transfer controls when the administrator disables transfers', async () => {
    let allowed = false;
    mocks.apiFetchJson.mockReset().mockImplementation((path: string) => {
      if (path === '/api/v1/remote_workers/settings') {
        return Promise.resolve({ enabled: true, autoTransferMissingModels: true, adminAutoTransferEnabled: allowed });
      }
      return Promise.reject(new Error(`Unexpected request: ${path}`));
    });
    const host = document.createElement('div');
    document.body.append(host);
    const root = createRoot(host);
    try {
      await act(async () => {
        accountLifecycle.activate('remote-worker-transfer-policy');
        await loadRemoteWorkersSettings();
        root.render(
          <ChakraProvider value={system}>
            <RemoteWorkersWidgetView {...widgetProps} />
          </ChakraProvider>
        );
      });
      expect(host.textContent).toContain('widgets.remoteWorkers.title');
      expect(host.textContent).toContain('widgets.remoteWorkers.media.keepCopies');
      expect(host.textContent).not.toContain('widgets.remoteWorkers.modelTransfer.title');
      expect(getRemoteWorkersSettings().autoTransferMissingModels).toBe(true);

      allowed = true;
      await act(() => loadRemoteWorkersSettings());
      expect(host.textContent).toContain('widgets.remoteWorkers.modelTransfer.title');
      expect(host.textContent).toContain('widgets.remoteWorkers.modelTransfer.transferMissing');

      allowed = false;
      await act(() => loadRemoteWorkersSettings());
      expect(host.textContent).not.toContain('widgets.remoteWorkers.modelTransfer.title');
      expect(host.textContent).toContain('widgets.remoteWorkers.media.keepCopies');
      expect(getRemoteWorkersSettings().autoTransferMissingModels).toBe(true);
      expect(mocks.apiFetchJson.mock.calls.some(([, init]) => init?.method === 'PUT')).toBe(false);
    } finally {
      await act(() => root.unmount());
      accountLifecycle.invalidate();
      host.remove();
    }
  });

  it('ignores a credential removal that finishes after the same account signs in again', async () => {
    let email = 'original@example.test';
    let finishRemove!: (value: { saved: boolean; email: null }) => void;
    let removeSignal: AbortSignal | null | undefined;
    mocks.apiFetchJson.mockReset().mockImplementation((path: string, init?: RequestInit) => {
      if (path === '/api/v1/remote_workers/settings') {
        return Promise.resolve({ enabled: true, workerUrls: workerUrl });
      }
      if (path.startsWith('/api/v1/remote_workers/status?')) {
        return Promise.resolve({ status: 'online' });
      }
      if (path.startsWith('/api/v1/remote_workers/credentials?')) {
        if (init?.method === 'DELETE') {
          removeSignal = init.signal;
          return new Promise((resolve) => {
            finishRemove = resolve;
          });
        }
        return Promise.resolve({ saved: true, email });
      }
      return Promise.reject(new Error(`Unexpected request: ${path}`));
    });

    const host = document.createElement('div');
    document.body.append(host);
    const root = createRoot(host);
    try {
      await act(() => {
        accountLifecycle.activate('remote-worker-user');
        root.render(
          <ChakraProvider value={system}>
            <RemoteWorkersWidgetView {...widgetProps} />
          </ChakraProvider>
        );
      });
      await expect.poll(getSettingsButton).not.toBeNull();
      await act(() => userEvent.click(getSettingsButton()!));
      await expect.poll(getEmail).toBe(email);
      await expect.poll(() => getRemoveButton()?.disabled).toBe(false);
      await act(() => userEvent.click(getRemoveButton()!));
      await expect.poll(() => removeSignal).toBeDefined();

      email = 'new@example.test';
      await act(() => {
        accountLifecycle.activate('remote-worker-user');
      });
      expect(removeSignal?.aborted).toBe(true);
      await expect.poll(getSettingsButton).not.toBeNull();
      await act(() => userEvent.click(getSettingsButton()!));
      await expect.poll(getEmail).toBe(email);
      await expect.poll(() => getRemoveButton()?.disabled).toBe(false);
      await expect.poll(countHealthRequests).toBe(2);

      await act(() => {
        finishRemove({ saved: false, email: null });
      });
      expect(getEmail()).toBe(email);
      expect(getRemoveButton()?.disabled).toBe(false);
      expect(countHealthRequests()).toBe(2);
      expect(host.textContent).not.toContain('widgets.remoteWorkers.login.removedMessage');
    } finally {
      await act(() => root.unmount());
      accountLifecycle.invalidate();
      host.remove();
    }
  });
});
