import type { CanvasOperationCapability, SamSessionSnapshot } from '@workbench/canvas-operations/api';

import { ChakraProvider } from '@chakra-ui/react';
import { ensureModelsLoaded, setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { system } from '@theme/system';
import { attachCanvasOperations } from '@workbench/canvas-operations/operationAccess';
import { createOperationSection } from '@workbench/widgets/layers/panes/OperationSection';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { selectObjectOperationForm } from './SamOptions';

const { patchWorkbenchPreferences } = vi.hoisted(() => ({ patchWorkbenchPreferences: vi.fn(() => Promise.resolve()) }));
vi.mock('@workbench/settings/store', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  patchWorkbenchPreferences,
}));

const SamSection = createOperationSection(selectObjectOperationForm);

const enCatalog: Record<string, unknown> = await fetch('/locales/en.json').then((response) => response.json());

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const SESSION: SamSessionSnapshot = {
  applyPolygonRefinement: false,
  autoProcess: true,
  error: { code: 'queue', detail: 'AttributeError' },
  hasPreview: false,
  input: { prompt: 'cat', type: 'prompt' },
  invert: false,
  isolatedPreview: true,
  layerName: 'Portrait',
  layerType: 'raster',
  model: 'segment-anything-2-large',
  pointLabel: 'include',
  retrying: false,
  sourceRect: { height: 768, width: 1024, x: 0, y: 0 },
  status: 'error',
};

const engineWith = (operations: object): object => {
  const engine = {};
  attachCanvasOperations(engine, operations as never);
  return engine;
};

describe('Select Object retry focus', () => {
  let root: Root | null = null;
  let container: HTMLDivElement | null = null;

  afterEach(() => {
    setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
    patchWorkbenchPreferences.mockClear();
    act(() => root?.unmount());
    container?.remove();
    root = null;
    container = null;
  });

  type SetSession = (next: Partial<SamSessionSnapshot>) => void;
  type ProcessResult = Awaited<ReturnType<CanvasOperationCapability['processSelectObjectSession']>>;

  const startRetry = (set: SetSession): ProcessResult => {
    set({ error: null, retrying: true, status: 'processing-sam' });
    return 'published';
  };

  const renderFailedSession = async (process: (set: SetSession) => ProcessResult = startRetry) => {
    const i18n = createInstance();
    await i18n.use(initReactI18next).init({ lng: 'en', resources: { en: { translation: enCatalog } } });
    let state = SESSION;
    const listeners = new Set<() => void>();
    const set: SetSession = (next) => {
      state = { ...state, ...next };
      listeners.forEach((listener) => listener());
    };
    const operations = {
      getSamSessionState: () => state,
      processSelectObjectSession: vi.fn(() => Promise.resolve(process(set))),
      subscribeSamSession: (listener: () => void) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      updateSelectObjectSession: vi.fn(() => 'updated' as const),
    };
    const engine = engineWith(operations);
    container = document.createElement('div');
    container.style.width = '450px';
    document.body.append(container);
    root = createRoot(container);
    act(() =>
      root!.render(
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <SamSection engine={engine as never} />
          </I18nextProvider>
        </ChakraProvider>
      )
    );
    const findObject = page.getByRole('button', { name: 'Find object' });
    await expect.element(findObject).toBeEnabled();
    return {
      fail: () => act(() => set({ error: { code: 'queue' }, retrying: false, status: 'error' })),
      findObject,
      operations,
      set,
      succeed: async () => {
        await expect.element(findObject).toBeDisabled();
        act(() => set({ hasPreview: true, retrying: false, status: 'ready' }));
        expect(findObject.query()).toBeNull();
      },
    };
  };

  it('moves focus to Apply when a keyboard retry succeeds and Find object leaves', async () => {
    const { findObject, operations, succeed } = await renderFailedSession();
    findObject.element().focus();
    await userEvent.keyboard('{Enter}');
    expect(operations.processSelectObjectSession).toHaveBeenCalledOnce();

    await succeed();

    await expect.element(page.getByRole('button', { exact: true, name: 'Apply' })).toHaveFocus();
  });

  it('does not move focus when Find object leaves later, after the keyboard retry failed', async () => {
    const { fail, findObject, set } = await renderFailedSession();
    findObject.element().focus();
    await userEvent.keyboard('{Enter}');
    await expect.element(findObject).toBeDisabled();
    fail();
    await expect.element(findObject).toBeEnabled();
    (document.activeElement as HTMLElement | null)?.blur();

    act(() => set({ error: null, hasPreview: true, status: 'ready' }));
    expect(findObject.query()).toBeNull();
    await act(
      () =>
        new Promise<void>((resolve) => {
          setTimeout(resolve);
        })
    );

    expect(document.activeElement).toBe(document.body);
  });

  it('moves focus to Apply when a keyboard retry succeeds before it renders as running', async () => {
    const { findObject } = await renderFailedSession((set) => {
      set({ error: null, hasPreview: true, status: 'ready' });
      return 'published';
    });
    findObject.element().focus();
    await userEvent.keyboard('{Enter}');
    expect(findObject.query()).toBeNull();

    await expect.element(page.getByRole('button', { exact: true, name: 'Apply' })).toHaveFocus();
  });

  it.each([
    { name: 'is refused', process: (): ProcessResult => 'deduped' },
    {
      name: 'fails before it renders as running',
      process: (set: SetSession): ProcessResult => {
        startRetry(set);
        set({ error: { code: 'queue' }, retrying: false, status: 'error' });
        return 'error';
      },
    },
  ])('does not move focus when Find object leaves later, after a keyboard retry that $name', async ({ process }) => {
    const { findObject, operations, set } = await renderFailedSession(process);
    findObject.element().focus();
    await userEvent.keyboard('{Enter}');
    expect(operations.processSelectObjectSession).toHaveBeenCalledOnce();
    await expect.element(findObject).toBeEnabled();
    (document.activeElement as HTMLElement | null)?.blur();

    act(() => set({ error: null, hasPreview: true, status: 'ready' }));
    expect(findObject.query()).toBeNull();
    await act(
      () =>
        new Promise<void>((resolve) => {
          setTimeout(resolve);
        })
    );

    expect(document.activeElement).toBe(document.body);
  });

  it('leaves focus where the user moved it during the retry', async () => {
    const { findObject, succeed } = await renderFailedSession();
    findObject.element().focus();
    await userEvent.keyboard('{Enter}');
    const prompt = page.getByRole('textbox', { name: 'Prompt' });
    prompt.element().focus();

    await succeed();

    await expect.element(prompt).toHaveFocus();
  });

  it('keeps focus in the prompt for a retry started by Enter there', async () => {
    const { operations, succeed } = await renderFailedSession();
    const prompt = page.getByRole('textbox', { name: 'Prompt' });
    await userEvent.click(prompt);
    await userEvent.keyboard('{Enter}');
    expect(operations.processSelectObjectSession).toHaveBeenCalledOnce();

    await succeed();

    await expect.element(prompt).toHaveFocus();
  });

  it('explains automatic mode, offers a model with its purpose instead of Invert', async () => {
    const model = { base: 'any', hash: 'h', key: 'bg-1', name: 'BiRefNet General', type: 'birefnet' } as const;
    setModelsSnapshotForTests({
      error: null,
      models: [{ ...model, description: 'Soft edges such as hair. 1024 px, Swin-L.' } as never],
      status: 'loaded',
    });
    const { set } = await renderFailedSession();
    await expect.element(page.getByText('Invert')).toBeVisible();
    expect(page.getByText('Cuts out the main subject', { exact: false }).query()).toBeNull();

    act(() => set({ input: { model, type: 'automatic' } }));

    await expect.element(page.getByText('Cuts out the main subject', { exact: false })).toBeVisible();
    await expect.element(page.getByText('Model', { exact: true })).toBeVisible();
    await expect.element(page.getByText('Soft edges such as hair.')).toBeVisible();
    expect(page.getByText('1024 px').query()).toBeNull();
    expect(page.getByText('Invert').query()).toBeNull();
  });

  const SAM3_MODEL = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'sam3', type: 'sam3' };

  /** An earlier test's picker may still have a library fetch in flight, which would overwrite the seeded models. */
  const seedModels = async (models: never[]) => {
    setModelsSnapshotForTests({ status: 'loaded' });
    await ensureModelsLoaded();
    setModelsSnapshotForTests({ error: null, models, status: 'loaded' });
  };

  /** The group remembers being open between tests, so only open it when it is closed. */
  const openSettings = async () => {
    if (!page.getByText('Refine edges').query()) {
      await userEvent.click(page.getByRole('button', { name: 'Settings' }));
    }
  };

  it('points to the gated SAM 3 install in prompt mode while none is installed, and not in visual mode', async () => {
    await seedModels([]);
    const { set } = await renderFailedSession();
    await openSettings();

    await expect.element(page.getByText(/request it on Hugging Face/)).toBeVisible();

    act(() => set({ input: { bbox: null, excludePoints: [], includePoints: [], type: 'visual' } }));
    expect(page.getByText(/request it on Hugging Face/).query()).toBeNull();
  });

  it('lists an installed SAM 3 model in prompt mode only and remembers the pick', async () => {
    await seedModels([SAM3_MODEL] as never[]);
    const { operations, set } = await renderFailedSession();
    await openSettings();

    expect(page.getByText(/request it on Hugging Face/).query()).toBeNull();
    await userEvent.click(page.getByRole('combobox', { name: 'Model' }));
    await userEvent.click(page.getByRole('option', { name: 'SAM 3', exact: true }));

    const model = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'sam3', type: 'sam3' };
    expect(operations.updateSelectObjectSession).toHaveBeenCalledWith({ model });
    expect(patchWorkbenchPreferences).toHaveBeenCalledExactlyOnceWith({ selectObjectPromptModel: model });

    act(() => set({ input: { bbox: null, excludePoints: [], includePoints: [], type: 'visual' } }));
    await userEvent.click(page.getByRole('combobox', { name: 'Model' }));
    expect(page.getByRole('option', { name: 'SAM 3', exact: true }).query()).toBeNull();
    await expect.element(page.getByRole('option', { name: 'SAM Huge' })).toBeVisible();
  });
});
