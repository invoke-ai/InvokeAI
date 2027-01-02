import type { CanvasOperationCapability, SamSessionSnapshot } from '@workbench/canvas-operations/api';

import { ChakraProvider } from '@chakra-ui/react';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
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

// The model picker links to the Model Manager, and there is no router here.
vi.mock('@tanstack/react-router', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  Link: () => null,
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
  objectCount: null,
  pointLabel: 'include',
  retrying: false,
  separateObjects: true,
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
});

describe('Select Object detect mode in a 280 px pane', () => {
  let root: Root | null = null;
  let container: HTMLDivElement | null = null;

  afterEach(() => {
    act(() => root?.unmount());
    container?.remove();
    root = null;
    container = null;
    setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
  });

  const classes = ['person', 'face', 'hand', ...Array.from({ length: 77 }, (_, index) => `class ${index}`)];
  const detector = {
    base: 'any',
    hash: 'h',
    key: 'faces',
    labels: classes,
    name: 'Face Detector',
    type: 'object_detector' as const,
  };
  const sam3 = { base: 'any', hash: 's', key: 'sam3', labels: null, name: 'SAM 3', type: 'sam3' as const };
  const detectInput = {
    detector,
    labels: ['face'],
    outline: false,
    scoreThreshold: 0.4,
    text: '',
    type: 'detect' as const,
  };

  const render = async (patch: Partial<SamSessionSnapshot>, width = 280) => {
    setModelsSnapshotForTests({
      error: null,
      models: [detector, sam3].map(
        (model) => ({ ...model, description: null, file_size: 1, format: 'diffusers', path: '', source: '' }) as never
      ),
      status: 'loaded',
    });
    const i18n = createInstance();
    await i18n.use(initReactI18next).init({ lng: 'en', resources: { en: { translation: enCatalog } } });
    let state: SamSessionSnapshot = {
      ...SESSION,
      autoProcess: false,
      error: null,
      input: detectInput,
      status: 'ready',
      ...patch,
    };
    const listeners = new Set<() => void>();
    const set = (next: Partial<SamSessionSnapshot>) => {
      state = { ...state, ...next };
      listeners.forEach((listener) => listener());
    };
    const operations = {
      getSamSessionState: () => state,
      processSelectObjectSession: vi.fn(() => Promise.resolve('published' as const)),
      subscribeSamSession: (listener: () => void) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      updateSelectObjectSession: vi.fn((changes: Partial<SamSessionSnapshot>) => {
        set(changes);
        return 'updated' as const;
      }),
    };
    container = document.createElement('div');
    container.style.width = `${width}px`;
    document.body.append(container);
    root = createRoot(container);
    await act(() =>
      root!.render(
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <SamSection engine={engineWith(operations) as never} />
          </I18nextProvider>
        </ChakraProvider>
      )
    );
    return { operations, set: (next: Partial<SamSessionSnapshot>) => act(() => set(next)) };
  };

  it('toggles classes by keyboard and keeps picked ones while filtering', async () => {
    const { operations } = await render({});
    const group = page.getByRole('group', { name: 'Classes' });
    await expect.element(group.getByRole('button', { exact: true, name: 'face', pressed: true })).toBeVisible();

    group.getByRole('button', { exact: true, name: 'person', pressed: false }).element().focus();
    await userEvent.keyboard(' ');

    expect(operations.updateSelectObjectSession).toHaveBeenLastCalledWith({
      input: { ...detectInput, labels: ['face', 'person'] },
    });
    await expect.element(group.getByRole('button', { exact: true, name: 'person', pressed: true })).toHaveFocus();

    await userEvent.fill(page.getByRole('textbox', { name: 'Filter classes' }), 'hand');

    expect(
      group
        .getByRole('button')
        .elements()
        .map((element) => element.textContent)
    ).toEqual(['person', 'face', 'hand']);
  });

  it('says how many objects and masks, without the controls detection ignores', async () => {
    const { set } = await render({ hasPreview: true, objectCount: 3 });

    await expect.element(page.getByRole('status').filter({ hasText: '3 objects found' })).toBeVisible();
    await expect.element(page.getByRole('button', { exact: true, name: 'Add 3 masks' })).toBeEnabled();
    await expect.element(page.getByRole('button', { name: /Detector.*Face Detector/ })).toBeVisible();
    await expect.element(page.getByRole('checkbox', { name: 'Invert' })).not.toBeInTheDocument();
    // Every verb stays inside the pane.
    expect(container!.scrollWidth).toBeLessThanOrEqual(280);

    // Whether the group is open is remembered across sessions.
    const settings = page.getByRole('button', { name: 'Settings' });
    if (settings.element().getAttribute('aria-expanded') !== 'true') {
      await userEvent.click(settings);
    }
    await expect.element(page.getByRole('checkbox', { name: 'Auto-update preview' })).toBeVisible();
    await expect.element(page.getByRole('checkbox', { name: 'Show only the object' })).not.toBeInTheDocument();
    await expect.element(page.getByRole('checkbox', { name: 'Refine edges' })).not.toBeInTheDocument();

    await set({ input: { ...detectInput, outline: true } });
    await expect.element(page.getByRole('combobox', { exact: true, name: 'Model' })).toBeVisible();
    await expect.element(page.getByRole('checkbox', { name: 'Refine edges' })).not.toBeInTheDocument();

    await set({ objectCount: 32 });
    await expect
      .element(page.getByRole('status').filter({ hasText: '32 objects found, the most one run returns.' }))
      .toBeVisible();

    await set({ separateObjects: false });
    await expect.element(page.getByRole('button', { exact: true, name: 'Add mask' })).toBeEnabled();
  });

  it('keeps an un-picked class the filter hides, and says when nothing matches', async () => {
    await render({});
    const group = page.getByRole('group', { name: 'Classes' });
    await userEvent.fill(page.getByRole('textbox', { name: 'Filter classes' }), 'hand');

    group.getByRole('button', { exact: true, name: 'face' }).element().focus();
    await userEvent.keyboard(' ');

    await expect.element(group.getByRole('button', { exact: true, name: 'face', pressed: false })).toHaveFocus();
    await userEvent.fill(page.getByRole('textbox', { name: 'Filter classes' }), 'nothing like it');
    await expect.element(page.getByText('No classes match')).toBeVisible();
    await expect.element(group.getByRole('button', { exact: true, name: 'face' })).not.toBeInTheDocument();
  });

  it('keeps every verb readable while the run is manual', async () => {
    await render({ hasPreview: true, objectCount: 32 });

    for (const name of ['Reset', 'Cancel', 'Find objects', 'Add 32 masks']) {
      const button = page.getByRole('button', { exact: true, name }).element();
      const label = button.querySelector('span') ?? button;
      expect(label.scrollWidth, name).toBeLessThanOrEqual(label.clientWidth || label.scrollWidth);
      expect(button.scrollWidth, name).toBeLessThanOrEqual(button.clientWidth);
    }
    expect(page.getByText('Find objects').element().clientWidth).toBeGreaterThan(50);
    expect(container!.scrollWidth).toBeLessThanOrEqual(280);
  });

  it('keeps the verbs together at the right of a wide pane, with Reset at the left', async () => {
    await render({ hasPreview: true, objectCount: 3 }, 425);
    const box = (name: string) => page.getByRole('button', { exact: true, name }).element().getBoundingClientRect();
    const [reset, cancel, find, apply] = ['Reset', 'Cancel', 'Find objects', 'Add 3 masks'].map(box);

    expect(find!.left - cancel!.right).toBeLessThan(8);
    expect(apply!.left - find!.right).toBeLessThan(8);
    expect(cancel!.left - reset!.right).toBeGreaterThan(8);
    // Reset lines up with the section's left edge, as the rows above it do.
    const row = page.getByRole('button', { exact: true, name: 'Reset' }).element().parentElement!;
    expect(reset!.left - row.getBoundingClientRect().left).toBeLessThan(1);
  });

  it('answers a run that found nothing calmly', async () => {
    await render({ error: { code: 'nothing-found' }, status: 'error' });

    await expect
      .element(page.getByRole('status').filter({ hasText: 'Nothing was found.' }))
      .toHaveTextContent('Nothing was found. Lower the minimum score, or look for something else.');
    await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
  });

  it('offers SAM 3 as a detector, with a text to find and nothing to trace outlines with', async () => {
    const { operations, set } = await render({});
    await userEvent.click(page.getByRole('button', { name: /Detector.*Face Detector/ }));
    // Two model types, and still named after what they are for.
    await expect.element(page.getByRole('listbox', { name: 'Available object detectors' })).toBeVisible();
    await expect.element(page.getByPlaceholder('Search object detectors…')).toBeVisible();
    await userEvent.click(page.getByRole('option', { name: /SAM 3/ }));
    expect(operations.updateSelectObjectSession).toHaveBeenLastCalledWith({
      input: { ...detectInput, detector: sam3 },
    });

    await set({ input: { ...detectInput, detector: sam3, labels: [], outline: true } });
    const settings = page.getByRole('button', { name: 'Settings' });
    if (settings.element().getAttribute('aria-expanded') !== 'true') {
      await userEvent.click(settings);
    }

    await expect.element(page.getByRole('textbox', { name: 'Find' })).toBeVisible();
    await expect.element(page.getByRole('checkbox', { name: 'Auto-update preview' })).toBeVisible();
    await expect.element(page.getByRole('checkbox', { name: 'Exact outline' })).not.toBeInTheDocument();
    await expect.element(page.getByRole('combobox', { exact: true, name: 'Model' })).not.toBeInTheDocument();
  });

  it('runs a text detector with Enter', async () => {
    const { operations } = await render({
      input: { ...detectInput, detector: { ...detector, labels: null }, labels: [], text: 'face' },
    });

    await userEvent.click(page.getByRole('textbox', { name: 'Find' }));
    await userEvent.keyboard('{Enter}');

    expect(operations.processSelectObjectSession).toHaveBeenCalledOnce();
  });
});
