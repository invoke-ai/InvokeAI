import type * as HttpModule from '@platform/transport/http';
import type { WidgetViewProps } from '@workbench/widgetContracts';

import { ChakraProvider } from '@chakra-ui/react';
import { loadRemoteWorkersSettings, getRemoteWorkersSettings } from '@features/queue/data/remoteWorkersStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { RemoteWorkersWidgetView } from './RemoteWorkersWidgetView';

const mocks = vi.hoisted(() => ({ apiFetchJson: vi.fn(), translate: vi.fn((key: string) => key) }));
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<typeof HttpModule>()),
  apiFetchJson: (...args: unknown[]) => mocks.apiFetchJson(...args),
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: mocks.translate }) }));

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

  it('retains rejected address drafts and repairs both revoked destinations in one save', async () => {
    const response = await fetch('/locales/de.json');
    expect(response.ok).toBe(true);
    const locale = (await response.json()) as {
      widgets: { remoteWorkers: { workers: { invalidAddresses: string; saveError: string } } };
    };
    const german = locale.widgets.remoteWorkers.workers;
    const i18n = createInstance();
    await i18n.init({ lng: 'de', fallbackLng: false, resources: { de: { translation: locale } } });
    mocks.translate.mockImplementation((key) => i18n.t(key));
    let savedUrls = workerUrl;
    let savedHost = '192.168.1.200';
    const approvedHost = '192.168.1.201';
    const writes = () => mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT');
    mocks.apiFetchJson.mockReset().mockImplementation((path: string, init?: RequestInit) => {
      if (path === '/api/v1/remote_workers/settings') {
        if (init?.method === 'PUT') {
          const settings = JSON.parse(String(init.body));
          if (settings.workerUrls !== 'https://worker.test/A' || settings.modelTransferHost !== approvedHost) {
            return Promise.reject(new ApiError(JSON.stringify({ detail: 'Address not authorized' }), 422));
          }
          savedUrls = settings.workerUrls;
          savedHost = settings.modelTransferHost;
          return Promise.resolve(settings);
        }
        return Promise.resolve({
          enabled: true,
          workerUrls: savedUrls,
          modelTransferHost: savedHost,
          adminAutoTransferEnabled: true,
        });
      }
      if (path.startsWith('/api/v1/remote_workers/status?')) {
        return Promise.resolve({ status: 'online' });
      }
      if (path.startsWith('/api/v1/remote_workers/credentials?')) {
        return Promise.resolve({ saved: false, email: null });
      }
      return Promise.reject(new Error(`Unexpected request: ${path}`));
    });
    const host = document.createElement('div');
    document.body.append(host);
    const root = createRoot(host);
    const button = (key: string) =>
      [...host.querySelectorAll('button')].find((item) =>
        item.textContent?.includes(`widgets.remoteWorkers.workers.${key}`)
      );
    const editor = () =>
      host.querySelector<HTMLTextAreaElement>('textarea[aria-label="widgets.remoteWorkers.workers.urlsLabel"]');
    const transferHost = page.getByRole('textbox', { name: i18n.t('widgets.remoteWorkers.modelTransfer.hostLabel') });
    try {
      await act(async () => {
        accountLifecycle.activate('remote-worker-address-editor');
        await loadRemoteWorkersSettings();
        root.render(
          <ChakraProvider value={system}>
            <RemoteWorkersWidgetView {...widgetProps} />
          </ChakraProvider>
        );
      });
      await act(() => userEvent.click(button('editAddresses')!));
      await act(async () => {
        await userEvent.fill(editor()!, 'https://');
        // Reproduce the old 250 ms autosave while a URL is incomplete.
        await new Promise<void>((resolve) => {
          setTimeout(resolve, 300);
        });
      });
      expect(editor()?.value).toBe('https://');
      expect(writes()).toHaveLength(0);
      expect(getRemoteWorkersSettings().workerUrls).toBe(workerUrl);
      await act(() => userEvent.click(button('doneEditingAddresses')!));
      await expect.poll(() => host.querySelector('[role="alert"]')?.textContent).toBe(german.invalidAddresses);
      expect(editor()?.value).toBe('https://');
      expect(writes()).toHaveLength(0);
      const draft = 'https://Worker.test:443/A/';
      await act(() => userEvent.fill(editor()!, draft));
      await act(() => userEvent.click(button('doneEditingAddresses')!));
      await expect.poll(() => host.querySelector('[role="alert"]')?.textContent).toBe(german.saveError);
      expect(editor()?.value).toBe(draft);
      expect(getRemoteWorkersSettings().workerUrls).toBe(workerUrl);
      await expect.element(transferHost).toHaveValue(savedHost);
      await act(() => userEvent.fill(transferHost, approvedHost));
      expect(getRemoteWorkersSettings().modelTransferHost).toBe(savedHost);
      expect(writes()).toHaveLength(1);
      await act(() => userEvent.click(button('doneEditingAddresses')!));
      await expect.poll(editor).toBeNull();
      expect(getRemoteWorkersSettings()).toMatchObject({
        workerUrls: 'https://worker.test/A',
        modelTransferHost: approvedHost,
      });
      expect(writes()).toHaveLength(2);
      expect(JSON.parse(String(writes()[1]?.[1]?.body))).toMatchObject({
        workerUrls: 'https://worker.test/A',
        modelTransferHost: approvedHost,
      });
    } finally {
      mocks.translate.mockImplementation((key) => key);
      await act(() => root.unmount());
      accountLifecycle.invalidate();
      host.remove();
    }
  });

  it('announces a rejected preference save and clears the alert after a successful retry', async () => {
    let enabled = true;
    let rejectSave = true;
    mocks.apiFetchJson.mockReset().mockImplementation((path: string, init?: RequestInit) => {
      if (path === '/api/v1/remote_workers/settings') {
        if (init?.method === 'PUT') {
          if (rejectSave) {
            return Promise.reject(new ApiError(JSON.stringify({ detail: 'Settings rejected' }), 422));
          }
          const settings = JSON.parse(String(init.body));
          enabled = settings.enabled;
          return Promise.resolve(settings);
        }
        return Promise.resolve({ enabled, adminAutoTransferEnabled: false });
      }
      return Promise.reject(new Error(`Unexpected request: ${path}`));
    });
    const host = document.createElement('div');
    document.body.append(host);
    const root = createRoot(host);
    try {
      await act(async () => {
        accountLifecycle.activate('remote-worker-preference-error');
        await loadRemoteWorkersSettings();
        root.render(
          <ChakraProvider value={system}>
            <RemoteWorkersWidgetView {...widgetProps} />
          </ChakraProvider>
        );
      });
      const toggle = page.getByText('widgets.remoteWorkers.enable', { exact: true });
      await act(() => userEvent.click(toggle));
      await expect
        .poll(() => host.querySelector('[role="alert"]')?.textContent)
        .toBe('widgets.remoteWorkers.errors.settingsSaveFailed');
      await expect.poll(() => getRemoteWorkersSettings().enabled).toBe(true);
      rejectSave = false;
      await act(() => userEvent.click(toggle));
      await expect.poll(() => enabled).toBe(false);
      await expect.poll(() => host.querySelector('[role="alert"]')).toBeNull();
      await act(() => loadRemoteWorkersSettings());
      expect(getRemoteWorkersSettings().enabled).toBe(false);
    } finally {
      await act(() => root.unmount());
      accountLifecycle.invalidate();
      host.remove();
    }
  });

  it('keeps dispatch, worker login and transfer host controls named after entry', async () => {
    mocks.apiFetchJson.mockReset().mockImplementation((path: string, init?: RequestInit) => {
      if (path === '/api/v1/remote_workers/settings') {
        return Promise.resolve(
          init?.method === 'PUT'
            ? JSON.parse(String(init.body))
            : { enabled: true, workerUrls: workerUrl, autoTransferMissingModels: true, adminAutoTransferEnabled: true }
        );
      }
      if (path.startsWith('/api/v1/remote_workers/status?')) {
        return Promise.resolve({ status: 'online' });
      }
      if (path.startsWith('/api/v1/remote_workers/credentials?')) {
        return Promise.resolve({ saved: false, email: null });
      }
      return Promise.reject(new Error(`Unexpected request: ${path}`));
    });
    const host = document.createElement('div');
    document.body.append(host);
    const root = createRoot(host);
    try {
      await act(async () => {
        accountLifecycle.activate('remote-worker-accessible-fields');
        await loadRemoteWorkersSettings();
        root.render(
          <ChakraProvider value={system}>
            <RemoteWorkersWidgetView {...widgetProps} />
          </ChakraProvider>
        );
      });
      await act(() => userEvent.click(getSettingsButton()!));
      const dispatch = page.getByRole('combobox', { name: 'widgets.remoteWorkers.dispatch.title' });
      const email = page.getByRole('textbox', { name: 'widgets.remoteWorkers.login.emailLabel' });
      const password = page.getByLabelText('widgets.remoteWorkers.login.passwordLabel');
      await expect.element(email).toBeEnabled();
      await act(async () => {
        await userEvent.selectOptions(dispatch, 'remote_only');
        await userEvent.fill(email, 'worker@example.test');
        await userEvent.fill(password, 'test-password');
        await userEvent.click(page.getByRole('button', { name: 'widgets.remoteWorkers.workers.editAddresses' }));
      });
      const transferHost = page.getByRole('textbox', { name: 'widgets.remoteWorkers.modelTransfer.hostLabel' });
      await act(() => userEvent.fill(transferHost, '192.168.1.200'));
      await expect.element(dispatch).toHaveValue('remote_only');
      await expect.element(email).toHaveValue('worker@example.test');
      await expect.element(password).toHaveValue('test-password');
      await expect.element(transferHost).toHaveValue('192.168.1.200');
      await expect.element(dispatch).toHaveAccessibleName('widgets.remoteWorkers.dispatch.title');
      await expect.element(email).toHaveAccessibleName('widgets.remoteWorkers.login.emailLabel');
      await expect.element(password).toHaveAccessibleName('widgets.remoteWorkers.login.passwordLabel');
      await expect.element(transferHost).toHaveAccessibleName('widgets.remoteWorkers.modelTransfer.hostLabel');
    } finally {
      await act(() => {
        root.unmount();
        accountLifecycle.invalidate();
      });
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
