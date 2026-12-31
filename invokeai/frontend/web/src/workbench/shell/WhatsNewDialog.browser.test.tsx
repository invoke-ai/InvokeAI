import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { isModalPresent } from '@platform/ui/modalPresence';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { WhatsNewDialog } from './WhatsNewDialog';
import * as store from './whatsNewStore';

type Snapshot = {
  preferences: { whatsNewSeenVersion: string | null; customHotkeys?: Record<string, string[]>; hotkeyLayout?: 'us' };
  status: 'idle' | 'ready';
};

const settings = vi.hoisted(() => ({
  snapshot: {
    preferences: { whatsNewSeenVersion: null },
    status: 'idle',
  } as Snapshot,
  listeners: new Set<() => void>(),
  patchWorkbenchPreferences: vi.fn(),
}));

vi.mock('@workbench/settings/store', async () => {
  const { useSyncExternalStore } = await import('react');

  return {
    patchWorkbenchPreferences: settings.patchWorkbenchPreferences,
    useWorkbenchSettingsSelector: (selector: (snapshot: Snapshot) => unknown) =>
      useSyncExternalStore(
        (listener) => {
          settings.listeners.add(listener);
          return () => settings.listeners.delete(listener);
        },
        () => selector(settings.snapshot)
      ),
  };
});

const session = vi.hoisted(() => ({ multiuserEnabled: false }));
vi.mock('@features/identity', () => ({ useAuthSession: () => session }));

vi.mock('@workbench/WorkbenchContext', () => ({ useOptionalWorkbenchExtensions: () => null }));

vi.mock('@platform/transport/http', () => ({
  apiFetchJson: vi.fn((path: string) =>
    path === '/api/v1/app/version'
      ? Promise.resolve({ version: '7.0.0-rc1' })
      : Promise.reject(new Error(`unexpected request ${path}`))
  ),
}));

const catalog = (await fetch('/locales/en.json').then((response) => response.json())) as {
  whatsNew: {
    highlights: Record<string, { description: string; title: string }>;
    items: string[];
    multiuserItems: string[];
  };
};

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  lng: 'en',
  resources: { en: { translation: catalog } },
  interpolation: { escapeValue: false },
});

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const setSnapshot = (next: Snapshot) =>
  act(() => {
    settings.snapshot = next;
    settings.listeners.forEach((listener) => listener());
  });

const ready = (preferences: Snapshot['preferences']): Snapshot => ({ preferences, status: 'ready' });

const title = () => i18n.t('whatsNew.whatsNewInInvoke');

describe('WhatsNewDialog', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(async () => {
    settings.patchWorkbenchPreferences.mockReset();
    session.multiuserEnabled = false;
    settings.snapshot = { preferences: { whatsNewSeenVersion: null }, status: 'idle' };
    accountLifecycle.invalidate();
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <WhatsNewDialog />
          </I18nextProvider>
        </ChakraProvider>
      )
    );
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  it('shows once for an unseen version after preferences load, then records the version on dismissal', async () => {
    await act(() => store.loadAppVersion());
    expect(document.querySelector('[role="dialog"]')).toBeNull();

    await setSnapshot(ready({ whatsNewSeenVersion: '6.14.2' }));
    await expect.element(page.getByRole('dialog', { name: title() })).toBeVisible();
    await expect.element(page.getByText('v7.0.0-rc1')).toBeVisible();
    await expect.element(page.getByRole('dialog', { name: title() })).toHaveFocus();
    expect(isModalPresent()).toBe(true);

    const { sharing, ...singleAccountHighlights } = catalog.whatsNew.highlights;
    await expect.element(page.getByText(sharing!.title, { exact: true })).not.toBeInTheDocument();
    for (const { description, title } of Object.values(singleAccountHighlights)) {
      await expect.element(page.getByText(title, { exact: true })).toBeVisible();
      await expect.element(page.getByText(description, { exact: true })).toBeVisible();
    }
    expect(
      page
        .getByRole('listitem')
        .elements()
        .map((item) => item.textContent)
    ).toEqual(catalog.whatsNew.items);

    expect(page.getByRole('link', { name: i18n.t('whatsNew.readReleaseNotes') }).element()).toHaveAttribute(
      'href',
      'https://github.com/invoke-ai/InvokeAI/releases/tag/v7.0.0-rc1'
    );
    expect(page.getByRole('link', { name: i18n.t('whatsNew.readTheDocs') }).element()).toHaveAttribute(
      'href',
      'https://invoke.ai/'
    );

    await page.getByRole('button', { name: /close/i }).click();
    expect(settings.patchWorkbenchPreferences).toHaveBeenCalledExactlyOnceWith({ whatsNewSeenVersion: '7.0.0-rc1' });

    await setSnapshot(ready({ whatsNewSeenVersion: '7.0.0-rc1' }));
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
    expect(isModalPresent()).toBe(false);
  });

  it('confirms legacy migration on the saved US QWERTY profile without changing layouts', async () => {
    await act(() => store.loadAppVersion());
    await setSnapshot(
      ready({ whatsNewSeenVersion: null, hotkeyLayout: 'us', customHotkeys: { 'canvas.brushSizeDown': ['х'] } })
    );
    const layout = page.getByRole('combobox', { name: 'Keyboard layout' });
    const ok = page.getByRole('button', { name: 'OK' });
    await expect.element(layout).toHaveTextContent('US QWERTY');
    await expect.element(ok).toBeEnabled();
    expect(settings.patchWorkbenchPreferences).not.toHaveBeenCalled();

    await ok.click();
    const migrated = { hotkeyLayout: 'us', customHotkeys: { 'canvas.brushSizeDown': ['@1::BracketLeft:х'] } } as const;
    expect(settings.patchWorkbenchPreferences).toHaveBeenCalledExactlyOnceWith(migrated);
    await setSnapshot(
      ready({
        whatsNewSeenVersion: null,
        hotkeyLayout: migrated.hotkeyLayout,
        customHotkeys: { 'canvas.brushSizeDown': [...migrated.customHotkeys['canvas.brushSizeDown']] },
      })
    );
    await expect.element(ok).toBeDisabled();
  });

  it('previews legacy shortcuts without saving until the profile is confirmed', async () => {
    await act(() => store.loadAppVersion());
    await setSnapshot(ready({ whatsNewSeenVersion: null, customHotkeys: { 'canvas.brushSizeDown': ['ß'] } }));
    const layout = page.getByRole('combobox', { name: 'Keyboard layout' });
    const warning = page.getByRole('button', { name: /Shortcut conflicts detected/ });
    await expect.element(warning).toBeVisible();
    await layout.click();
    await page.getByRole('option', { name: 'German QWERTZ', exact: true }).click();
    await expect.element(warning).not.toBeInTheDocument();
    expect(settings.patchWorkbenchPreferences).not.toHaveBeenCalled();
    await page.getByRole('button', { name: 'OK' }).click();
    expect(settings.patchWorkbenchPreferences).toHaveBeenCalledExactlyOnceWith({
      hotkeyLayout: 'de',
      customHotkeys: { 'canvas.brushSizeDown': ['@1::Minus:ß'] },
    });
  });

  it.each([1280, 661])('keeps the layout selector and footer actions aligned at %i px', async (width) => {
    await page.viewport(width, 860);
    await act(() => store.loadAppVersion());
    await setSnapshot(ready({ whatsNewSeenVersion: null }));
    const layout = page.getByRole('combobox', { name: 'Keyboard layout' });
    await layout.click();
    await page.getByRole('option', { name: 'German QWERTZ', exact: true }).click();
    const ok = page.getByRole('button', { name: 'OK' });
    const docs = page.getByRole('link', { name: i18n.t('whatsNew.readTheDocs') });
    const notes = page.getByRole('link', { name: i18n.t('whatsNew.readReleaseNotes') });
    const elements = await Promise.all([layout.element(), ok.element(), docs.element(), notes.element()]);
    const value = elements[0]!.querySelector('[data-part="value-text"]')!;
    expect(value.textContent).toBe('German QWERTZ');
    expect(value.scrollWidth).toBeLessThanOrEqual(value.clientWidth);
    const tops = elements.map((element) => element.getBoundingClientRect().top);
    expect(Math.max(...tops) - Math.min(...tops)).toBeLessThan(1);
    const label = page
      .getByText('Keyboard layout', { exact: true })
      .elements()
      .find((element) => element.tagName === 'P')!
      .getBoundingClientRect();
    const select = elements[0]!.getBoundingClientRect();
    expect(label.right).toBeLessThan(select.left);
    expect(label.top).toBeGreaterThan(select.top);
    expect(label.bottom).toBeLessThan(select.bottom);
  });

  it('opens the layout menu below the footer when there is room in the viewport', async () => {
    await page.viewport(900, 1200);
    await act(() => store.loadAppVersion());
    await setSnapshot(ready({ whatsNewSeenVersion: null }));
    const layout = page.getByRole('combobox', { name: 'Keyboard layout' });
    await userEvent.hover(layout);
    const hint = page.getByRole('tooltip', { name: i18n.t('hotkeys.layoutHint') });
    await expect.element(hint).toBeVisible();
    await layout.click();
    const menu = page.getByRole('listbox');
    await expect
      .poll(() =>
        page
          .getByText(i18n.t('hotkeys.layoutHint'), { exact: true })
          .elements()
          .some((element) => element.checkVisibility())
      )
      .toBe(false);
    await expect
      .poll(() => menu.element().getBoundingClientRect().top - layout.element().getBoundingClientRect().bottom)
      .toBeGreaterThanOrEqual(0);
    await expect
      .poll(() =>
        Math.abs(menu.element().getBoundingClientRect().width - layout.element().getBoundingClientRect().width)
      )
      .toBeLessThan(1);
    await page.getByRole('option', { name: 'French AZERTY', exact: true }).click();
    await expect.element(layout).toHaveTextContent('French AZERTY');
  });

  it('tells a server with other accounts about sharing boards', async () => {
    session.multiuserEnabled = true;
    await act(() => store.loadAppVersion());
    await setSnapshot(ready({ whatsNewSeenVersion: '6.14.2' }));

    await expect.element(page.getByText(catalog.whatsNew.highlights.sharing!.title, { exact: true })).toBeVisible();
    expect(
      page
        .getByRole('listitem')
        .elements()
        .map((item) => item.textContent)
    ).toEqual([...catalog.whatsNew.multiuserItems, ...catalog.whatsNew.items]);
  });

  it('stays closed for a seen version until the app menu opens it, and reopening writes nothing', async () => {
    await act(() => store.loadAppVersion());
    await setSnapshot(ready({ whatsNewSeenVersion: '7.0.0-rc1' }));
    expect(document.querySelector('[role="dialog"]')).toBeNull();

    await act(() => store.openWhatsNew());
    await expect.element(page.getByRole('dialog', { name: title() })).toBeVisible();

    await page.getByRole('button', { name: /close/i }).click();
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
    expect(settings.patchWorkbenchPreferences).not.toHaveBeenCalled();
  });

  it('shows an unseen version again for the next account after one dismissed it', async () => {
    await act(() => store.loadAppVersion());
    await setSnapshot(ready({ whatsNewSeenVersion: null }));
    await page.getByRole('button', { name: /close/i }).click();
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();

    await act(() => {
      accountLifecycle.invalidate();
    });
    await expect.element(page.getByRole('dialog', { name: title() })).toBeVisible();
  });
});
