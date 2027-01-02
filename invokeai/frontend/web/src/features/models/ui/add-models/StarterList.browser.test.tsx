/* oxlint-disable react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-object-as-prop -- Test fixtures deliberately vary for each render. */
import type { StarterModel } from '@features/models/core/types';
import type { ComponentProps } from 'react';

import { ChakraProvider } from '@chakra-ui/react';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { StarterList } from './StarterList';

const translations = vi.hoisted(() => ({ overrides: {} as Record<string, string> }));

vi.mock('react-i18next', () => {
  const labels: Record<string, string> = {
    'models.install': 'Install',
    'models.visitSource': 'Visit source',
    'models.weightStorageNoOverride': 'No override',
    'models.weightStorageOption.default': 'Default',
    'models.weightStorageOption.dense': 'Dense',
    'models.weightStorageOption.fp8_invokeai': 'FP8 (scaled)',
    'models.weightStorageOption.nvfp4': 'NVFP4',
  };
  return { useTranslation: () => ({ t: (key: string) => translations.overrides[key] ?? labels[key] ?? key }) };
});
vi.mock('./starterWeightStorage', () => ({
  getStarterWeightStorageOptions: () => ['default', 'dense', 'fp8_invokeai', 'nvfp4'],
  getStarterWeightStorageSelection: (_snapshot: unknown, _model: unknown, selection: unknown) => selection,
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const SOURCE = 'https://example.com/model.safetensors';
const PAGE = 'https://example.com/model';
const MODEL_NAME = 'Z-Image Turbo (NVFP4)';
const noop = () => undefined;

const contextMenuEvent = () =>
  new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 100, clientY: 100 });

type StarterListProps = ComponentProps<typeof StarterList>;

const StarterListWithStorage = (props: Omit<StarterListProps, 'storageBySource' | 'setStorageBySource'>) => {
  const [storageBySource, setStorageBySource] = useState<StarterListProps['storageBySource']>({});

  return <StarterList {...props} setStorageBySource={setStorageBySource} storageBySource={storageBySource} />;
};

describe('starter row source context menus', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    accountLifecycle.activate('starter-list-test', ':user:starter-list-test');
    setModelsSnapshotForTests({ models: [], status: 'loaded' });
    host = document.createElement('div');
    host.style.width = '390px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    setModelsSnapshotForTests({ models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  const render = (source_urls: string[], { installed = false, pending = false } = {}) => {
    const model: StarterModel = {
      base: 'z-image',
      description: 'Example model',
      format: 'checkpoint',
      is_installed: installed,
      name: MODEL_NAME,
      source: SOURCE,
      source_urls,
      type: 'main',
    };
    const models = [model];
    const response = { starter_bundles: {}, starter_models: models };
    return act(() =>
      root.render(
        <ChakraProvider value={system}>
          <StarterListWithStorage
            configuredExternalProviders={new Set()}
            canPull
            loadError={null}
            models={models}
            onConfigureExternalProvider={noop}
            onInstall={noop}
            pendingSources={pending ? new Set([SOURCE]) : new Set()}
            response={response}
            selectedBundleSources={undefined}
            status="loaded"
          />
        </ChakraProvider>
      )
    );
  };

  it('keeps native link actions while row right-click still opens the install menu', async () => {
    await render([PAGE]);
    const link = host.querySelector('a')!;
    const linkEvent = contextMenuEvent();
    await act(() => link.dispatchEvent(linkEvent));
    expect(linkEvent.defaultPrevented).toBe(false);
    expect(document.querySelector('[role="menuitem"]')).toBeNull();

    const rowEvent = contextMenuEvent();
    await act(() => host.querySelector('[data-list-row]')!.dispatchEvent(rowEvent));
    expect(rowEvent.defaultPrevented).toBe(true);
    await expect.poll(() => document.querySelector('[role="menuitem"]')?.textContent).toContain('Install');
  });

  it('keeps native link actions for links in the source menu', async () => {
    await render([PAGE, 'https://example.org/quantized']);
    const trigger = host.querySelector<HTMLButtonElement>('button[aria-label="models.visitModelSource"]')!;
    await userEvent.click(trigger);
    await expect.poll(() => document.querySelectorAll('a[role="menuitem"]').length).toBe(2);
    const linkEvent = contextMenuEvent();
    await act(() => document.querySelector('a[role="menuitem"]')!.dispatchEvent(linkEvent));
    expect(linkEvent.defaultPrevented).toBe(false);
    expect(document.querySelector('[role="menuitem"][data-value="install"]')).toBeNull();
    expect(host.querySelector('[data-list-row]')?.hasAttribute('data-menu-open')).toBe(false);
  });

  it('offers a deleted starter of a configured provider for install instead of Configure', async () => {
    const onInstall = vi.fn();
    const model: StarterModel = {
      base: 'external',
      description: 'Hosted',
      is_installed: false,
      name: 'Hosted',
      source: 'external://localserver/model',
      type: 'external_image_generator',
    };
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <StarterListWithStorage
            configuredExternalProviders={new Set(['localserver'])}
            canPull
            loadError={null}
            models={[model]}
            onConfigureExternalProvider={noop}
            onInstall={onInstall}
            pendingSources={new Set()}
            response={{ starter_bundles: {}, starter_models: [model] }}
            selectedBundleSources={undefined}
            status="loaded"
          />
        </ChakraProvider>
      )
    );

    expect(host.textContent).not.toContain('common.configure');
    await userEvent.click([...host.querySelectorAll('button')].find((button) => button.textContent === 'Install')!);
    expect(onInstall).toHaveBeenCalledWith(model);
  });

  it.each([
    ['installed', { installed: true }],
    ['pending', { pending: true }],
  ] as const)('hides the storage selector for a %s starter', async (_label, state) => {
    await render([PAGE], state);

    expect(host.querySelector('button[aria-haspopup="listbox"]')).toBeNull();
  });

  it('selects storage by clicking a visible option at a narrow manager width', async () => {
    await render([PAGE]);
    const trigger = page.getByRole('combobox', { name: 'models.installWeightStorageFor' });
    await act(() => trigger.click());

    const option = page.getByRole('option', { name: 'NVFP4' });
    await vi.waitFor(() => {
      const element = option.element();
      const { x, y, width, height } = element.getBoundingClientRect();
      expect(y).toBeGreaterThanOrEqual(0);
      expect(element.contains(document.elementFromPoint(x + width / 2, y + height / 2))).toBe(true);
    });

    await act(() => option.click());
    await expect.element(trigger).toHaveTextContent('NVFP4');
    await expect.element(trigger).toHaveFocus();

    await expect.element(option).not.toBeInTheDocument();
    await act(() => trigger.click());
    await expect.element(option).toBeVisible();

    await vi.waitFor(() => {
      const rect = document.querySelector('[role="listbox"]')!.getBoundingClientRect();
      expect(rect.top).toBeGreaterThanOrEqual(0);
      expect(rect.left).toBeGreaterThanOrEqual(0);
      expect(rect.right).toBeLessThanOrEqual(window.innerWidth);
    });
    for (const item of document.querySelectorAll<HTMLElement>('[role="option"]')) {
      const text = item.querySelector('[data-part="item-text"]')!;
      const range = document.createRange();
      range.selectNodeContents(text);
      expect(range.getClientRects(), text.textContent ?? '').toHaveLength(1);
      expect(item.scrollWidth, text.textContent ?? '').toBeLessThanOrEqual(item.clientWidth);
    }
  });

  it('keeps localized storage and install actions inside a narrow starter row', async () => {
    translations.overrides = {
      'models.install': 'Installieren',
      'models.weightStorageNoOverride': 'Keine Überschreibung',
    };
    onTestFinished(() => {
      translations.overrides = {};
    });
    host.style.width = '291px';
    await render([PAGE, 'https://example.org/quantized']);

    const storage = page.getByRole('combobox', { name: 'models.installWeightStorageFor' });
    const actions = [
      storage,
      page.getByRole('button', { name: 'models.visitModelSource' }),
      page.getByRole('button', { name: 'models.installNamed' }),
    ];
    const row = page.getByRole('listitem').element().getBoundingClientRect();
    for (const action of actions) {
      await expect.element(action).toBeVisible();
      const bounds = action.element().getBoundingClientRect();
      expect(bounds.left).toBeGreaterThanOrEqual(row.left);
      expect(bounds.right).toBeLessThanOrEqual(row.right);
    }

    const value = storage.element().querySelector<HTMLElement>('[data-part="value-text"]')!;
    expect(value.textContent).toBe('Keine Überschreibung');
    expect(value.scrollWidth).toBeLessThanOrEqual(value.clientWidth);
    expect(value.scrollHeight).toBeLessThanOrEqual(value.clientHeight);
  });

  it('keeps the variant name readable as the starter panel gets narrow', async () => {
    const { innerWidth, innerHeight } = window;
    onTestFinished(() => page.viewport(innerWidth, innerHeight));
    await page.viewport(700, 896);
    host.style.width = '361px';
    await render([PAGE]);

    const primary = host.querySelector('[data-list-primary]')!;
    const title = primary.querySelector(`[title="${MODEL_NAME}"]`)!;
    const trigger = page.getByRole('combobox', { name: 'models.installWeightStorageFor' });
    const button = trigger.element();
    const titleText = document.createRange();
    titleText.selectNodeContents(title);

    expect(titleText.getBoundingClientRect().width).toBeLessThanOrEqual(title.getBoundingClientRect().width + 1);
    expect(button.getBoundingClientRect().top).toBeGreaterThanOrEqual(primary.getBoundingClientRect().bottom);

    await act(() => userEvent.tab());
    await expect.element(trigger).toHaveFocus();

    host.style.width = '620px';
    expect(button.getBoundingClientRect().left).toBeGreaterThanOrEqual(primary.getBoundingClientRect().right);
  });
});
