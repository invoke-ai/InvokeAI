import type * as projectsApi from '@workbench/projects/api';

import { ChakraProvider, HStack } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import {
  closeCommandPalette,
  getCommandPaletteReturnFocusElement,
  openCommandPaletteFrom,
} from '@workbench/palette/paletteStore';
import { patchWorkbenchPreferences } from '@workbench/settings/store';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { TopBar } from './TopBar';

vi.mock('@workbench/projects/api', async (importOriginal) => ({
  ...(await importOriginal<typeof projectsApi>()),
  setClientStateValue: async () => {},
}));
vi.mock('./AppMenu', () => ({ AppMenu: () => <button type="button">App menu</button> }));
vi.mock('./ProjectSwitcher', () => ({ ProjectSwitcher: () => <button type="button">Project</button> }));
vi.mock('@workbench/palette/PaletteButton', () => ({ PaletteButton: () => <button type="button">Search</button> }));
vi.mock('./LayoutPresetStrip', () => ({ LayoutPresetStrip: () => <button type="button">Presets</button> }));
vi.mock('./InvocationCluster', () => ({
  InvocationCluster: () => (
    <HStack justify="end">
      <button type="button">Iterations</button>
      <button type="button">Invoke</button>
      <button type="button">Queue</button>
    </HStack>
  ),
}));
vi.mock('./LayoutPresetManagerDialog', () => ({ LayoutPresetManagerDialog: () => null }));
vi.mock('./LayoutPresetAdminDialogs', () => ({ LayoutPresetAdminDialogs: () => null }));
vi.mock('@workbench/settings/SettingsDialogHost', () => ({ SettingsDialogHost: () => null }));
vi.mock('@workbench/shell/WidgetsDialog', () => ({ WidgetsDialog: () => null }));
vi.mock('./TopbarProgressRail', () => ({ TopbarProgressRail: () => null }));

let host: HTMLDivElement;
let root: Root;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(async () => {
  await page.viewport(1280, 900);
  accountLifecycle.activate('topbar-test');
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <TopBar />
      </ChakraProvider>
    )
  );
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  accountLifecycle.invalidate();
});

const buttonOrder = () => Array.from(host.querySelectorAll('header button'), (button) => button.textContent);
const presetCenter = () => {
  const rect = page.getByRole('button', { name: 'Presets', exact: true }).element().getBoundingClientRect();
  return rect.left + rect.width / 2;
};

describe('top bar controls', () => {
  it('swaps both groups in visual and keyboard order without moving the centred presets', async () => {
    const defaultOrder = ['App menu', 'Project', 'Search', 'Presets', 'Iterations', 'Invoke', 'Queue'];
    const swappedOrder = ['App menu', 'Iterations', 'Invoke', 'Queue', 'Presets', 'Project', 'Search'];
    const center = presetCenter();
    expect(buttonOrder()).toEqual(defaultOrder);
    await page.getByRole('button', { name: 'App menu', exact: true }).click();
    await userEvent.keyboard('{Tab}');
    await expect.element(page.getByRole('button', { name: 'Project', exact: true })).toHaveFocus();

    await act(() => patchWorkbenchPreferences({ swapTopBarControls: true }));
    expect(buttonOrder()).toEqual(swappedOrder);
    expect(presetCenter()).toBeCloseTo(center, 0);
    const invoke = page.getByRole('button', { name: 'Invoke', exact: true }).element().getBoundingClientRect();
    const project = page.getByRole('button', { name: 'Project', exact: true }).element().getBoundingClientRect();
    expect(invoke.right).toBeLessThan(center);
    expect(project.left).toBeGreaterThan(center);
    await page.getByRole('button', { name: 'App menu', exact: true }).click();
    for (const name of swappedOrder.slice(1)) {
      await userEvent.keyboard('{Tab}');
      await expect.element(page.getByRole('button', { name, exact: true })).toHaveFocus();
    }

    await act(() => patchWorkbenchPreferences({ swapTopBarControls: false }));
    expect(buttonOrder()).toEqual(defaultOrder);
    expect(presetCenter()).toBeCloseTo(center, 0);
  });

  it('keeps the command palette return-focus target connected across both swaps', async () => {
    const controls = Array.from(host.querySelectorAll('header button'));
    const search = page.getByRole('button', { name: 'Search', exact: true }).element() as HTMLButtonElement;

    for (const swapped of [true, false]) {
      openCommandPaletteFrom(search);
      await act(() => patchWorkbenchPreferences({ swapTopBarControls: swapped }));
      closeCommandPalette();

      expect(getCommandPaletteReturnFocusElement()).toBe(search);
      expect(controls.every((control) => host.contains(control))).toBe(true);
    }
  });
});
