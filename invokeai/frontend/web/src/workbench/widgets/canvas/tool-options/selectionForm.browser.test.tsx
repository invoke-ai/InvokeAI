import type { ToolFormProps } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { IS_MAC_OS } from '@workbench/hotkeys/keys';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { expect, it } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { maskLassoForm } from './selectionForm';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const createEngine = () => {
  const { maskLassoOptions } = createEngineStores();
  const engine = {
    interaction: {
      get: () => maskLassoOptions.get(),
      set: (_key: 'maskLassoOptions', value: ReturnType<typeof maskLassoOptions.get>) => maskLassoOptions.set(value),
      subscribe: (_key: 'maskLassoOptions', listener: () => void) => maskLassoOptions.subscribe(listener),
    },
  } as unknown as ToolFormProps['engine'];
  return { engine, maskLassoOptions };
};

it('highlights the effective Mask Lasso mode while its modifier is held', async () => {
  const translation = await fetch('/locales/en.json').then((response) => response.json());
  const i18n = createInstance();
  await i18n.use(initReactI18next).init({ initAsync: false, lng: 'en', resources: { en: { translation } } });
  const { engine, maskLassoOptions } = createEngine();
  const Settings = maskLassoForm.groups[0]!.body;
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const modifier = IS_MAC_OS ? 'Meta' : 'Control';
  const press = () => userEvent.keyboard(`{${modifier}>}`);
  const release = () => userEvent.keyboard(`{/${modifier}}`);
  try {
    await act(() =>
      root.render(
        <I18nextProvider i18n={i18n}>
          <ChakraProvider value={system}>
            <Settings engine={engine} />
          </ChakraProvider>
        </I18nextProvider>
      )
    );
    const add = page.getByRole('button', { name: 'Add', exact: true });
    const subtract = page.getByRole('button', { name: 'Subtract', exact: true });
    const modeButtons = page.getByRole('group', { name: 'Selection mode', exact: true });
    expect(Array.from(modeButtons.element().querySelectorAll('button'), (button) => button.ariaLabel)).toEqual([
      'Add',
      'Subtract',
      'Replace',
      'Intersect',
    ]);

    await expect.element(add).toHaveAttribute('aria-pressed', 'true');
    await act(press);
    await expect.element(subtract).toHaveAttribute('aria-pressed', 'true');
    expect(maskLassoOptions.get().mode).toBe('add');
    await act(release);
    await expect.element(add).toHaveAttribute('aria-pressed', 'true');

    await act(() => subtract.click());
    await act(press);
    await expect.element(add).toHaveAttribute('aria-pressed', 'true');
    expect(maskLassoOptions.get().mode).toBe('subtract');
    await act(release);
    await expect.element(subtract).toHaveAttribute('aria-pressed', 'true');

    for (const [label, mode] of [
      ['Replace', 'replace'],
      ['Intersect', 'intersect'],
    ] as const) {
      const button = page.getByRole('button', { name: label, exact: true });
      await act(() => button.click());
      await act(press);
      await expect.element(subtract).toHaveAttribute('aria-pressed', 'true');
      expect(maskLassoOptions.get().mode).toBe(mode);
      await act(release);
      await expect.element(button).toHaveAttribute('aria-pressed', 'true');
    }
  } finally {
    await act(release);
    await act(() => root.unmount());
    host.remove();
  }
});
