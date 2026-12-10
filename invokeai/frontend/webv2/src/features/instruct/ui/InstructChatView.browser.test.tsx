import type * as GalleryUtility from '@features/gallery/utility';
import type { InstructNode, InstructTreeView } from '@features/instruct/core/types';

/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { GalleryHostProvider, type GalleryHost } from '@features/gallery/picker';
import { satisfiedSettingsFor } from '@features/generation/core/graphCoverage.testing';
import { requestInstructEntry, takeInstructEntry } from '@features/instruct/core/entryRequests';
import { normalizeInstructValues } from '@features/instruct/core/values';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import type { InstructNodeProgress, InstructUiAdapter } from './InstructUiContext';

import { InstructChatView } from './InstructChatView';
import { InstructUiProvider } from './InstructUiContext';

seedArchitectureCapabilities();

/** Image URLs a test serves itself, by image name; every other name keeps the gallery's URL. */
const servedImages = vi.hoisted(() => new Map<string, string>());

vi.mock('@features/gallery/utility', async (importOriginal) => {
  const actual = await importOriginal<typeof GalleryUtility>();

  return {
    ...actual,
    galleryImageUrls: {
      ...actual.galleryImageUrls,
      full: (name: string) => servedImages.get(name) ?? actual.galleryImageUrls.full(name),
    },
  };
});

/** Live progress by backend item id, as the workbench's port would report it. */
const itemProgress = new Map<number, InstructNodeProgress>();

const i18n = createInstance();

void i18n.use(initReactI18next).init({ fallbackLng: 'en', initAsync: false, lng: 'en', resources: { en: {} } });

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const { model, settings } = satisfiedSettingsFor('flux2', {
  label: 'dev',
  overrides: { format: 'diffusers', variant: 'dev' },
});
const EDIT_VALUES = { instruction: '', model, seedMode: 'fixed', settings, variants: 1 };

const node = (
  id: string,
  parentId: string | null,
  stepId: string,
  extra: Partial<InstructNode> = {}
): InstructNode => ({
  height: 64,
  id,
  imageName: `${id}.png`,
  instruction: `instruction ${stepId}`,
  parentId,
  referenceImages: [],
  seed: 1,
  status: 'completed',
  stepId,
  width: 64,
  ...extra,
});

const createTree = (nodes: InstructNode[], pathIds: string[]): InstructTreeView => ({
  nodes,
  path: pathIds.map((id) => nodes.find((candidate) => candidate.id === id)!),
  rootNodeId: nodes[0]!.id,
  selection: {},
});

const galleryHost: GalleryHost = {
  galleryValues: {} as GalleryHost['galleryValues'],
  notifications: { add: vi.fn(), reportError: vi.fn() },
  projectName: '',
};
const queryClient = new QueryClient();

let container: HTMLDivElement;
let root: Root;
let adapter: InstructUiAdapter;

const values = (extra: Record<string, unknown> = {}) => normalizeInstructValues({ ...EDIT_VALUES, ...extra });

const createAdapter = (overrides: Partial<InstructUiAdapter> = {}): InstructUiAdapter => ({
  abandonStep: vi.fn(),
  canReset: false,
  cancelStep: vi.fn(),
  discardMask: vi.fn(),
  antialiasProgressImages: false,
  hasUnreadableHistory: false,
  ItemProgress: ({ children, itemId }) => children(itemId === undefined ? null : (itemProgress.get(itemId) ?? null)),
  missingImages: new Set<string>(),
  nodeItemIds: {},
  openImage: vi.fn(),
  patchValues: vi.fn(),
  projectId: 'project-1',
  pasteShortcut: 'Ctrl+V',
  readValues: () => values(),
  reportError: vi.fn(),
  reset: vi.fn(),
  runAgain: vi.fn(() => Promise.resolve()),
  selectChild: vi.fn(),
  startFromImage: vi.fn(),
  stepRuns: {},
  submit: vi.fn(() => Promise.resolve()),
  tree: null,
  uploadFile: vi.fn(() => Promise.resolve(null)),
  uploadMask: vi.fn(() => Promise.resolve(null)),
  values: values(),
  ...overrides,
});

const render = (overrides: Partial<InstructUiAdapter> = {}) => {
  adapter = createAdapter(overrides);
  act(() => {
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={queryClient}>
            <GalleryHostProvider host={galleryHost}>
              <InstructUiProvider adapter={adapter}>
                <DndContext>
                  <InstructChatView />
                </DndContext>
              </InstructUiProvider>
            </GalleryHostProvider>
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    );
  });
};

const getComposer = () => container.querySelector<HTMLTextAreaElement>('textarea')!;

const type = (textarea: HTMLTextAreaElement, text: string) => {
  const setValue = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!;

  act(() => {
    setValue.call(textarea, text);
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
  });
};

const press = (textarea: HTMLTextAreaElement, init: KeyboardEventInit) =>
  act(() => {
    textarea.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }));
  });

beforeEach(() => {
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
});

describe('Edit composer', () => {
  const finished = [node('root', null, 'root'), node('a', 'root', 's1')];

  it('sends the typed instruction on Enter and keeps Shift+Enter for a new line', () => {
    render({ tree: createTree(finished, ['root', 'a']) });
    const textarea = getComposer();

    type(textarea, 'make it red');
    press(textarea, { key: 'Enter', shiftKey: true });

    expect(adapter.submit).not.toHaveBeenCalled();

    press(textarea, { key: 'Enter' });

    // The instruction reaches the project before the step is queued.
    expect(adapter.patchValues).toHaveBeenCalledWith({ instruction: 'make it red' });
    expect(adapter.submit).toHaveBeenCalledTimes(1);
    expect(vi.mocked(adapter.patchValues).mock.invocationCallOrder[0]).toBeLessThan(
      vi.mocked(adapter.submit).mock.invocationCallOrder[0]!
    );
  });

  const single = satisfiedSettingsFor('flux2', {
    label: 'klein',
    overrides: { format: 'gguf_quantized', variant: 'klein_9b' },
  });

  it('does not send while a component the model needs is missing', () => {
    render({
      tree: createTree(finished, ['root', 'a']),
      values: values({ model: single.model, settings: { ...single.settings, qwen3EncoderModel: null, vae: null } }),
    });
    const textarea = getComposer();

    type(textarea, 'make it red');
    press(textarea, { key: 'Enter' });

    expect(adapter.submit).not.toHaveBeenCalled();
    const send = container.querySelector('button[aria-label="widgets.instruct.send"]')!;
    expect(send.getAttribute('aria-disabled')).toBe('true');
    expect(document.getElementById(send.getAttribute('aria-describedby')!)?.textContent).toMatch(/^Edit needs a /);
  });

  it('is locked while the step at the end of the branch runs, with its progress and a way to cancel', () => {
    render({
      stepRuns: { s1: 'running' },
      tree: createTree([finished[0]!, node('a', 'root', 's1', { imageName: null, status: 'pending' })], ['root', 'a']),
    });
    const textarea = getComposer();

    type(textarea, 'ignored');
    press(textarea, { key: 'Enter' });

    expect(textarea.readOnly).toBe(true);
    expect(adapter.submit).not.toHaveBeenCalled();

    const cancel = Array.from(container.querySelectorAll('button')).filter(
      (button) => button.textContent === 'common.cancel'
    );

    expect(cancel.length).toBeGreaterThan(0);
    act(() => cancel[0]!.click());
    expect(adapter.cancelStep).toHaveBeenCalledWith('s1');
  });

  it('shows a running variant its own item preview and progress, and a queued one keeps the placeholder', () => {
    itemProgress.clear();
    itemProgress.set(11, {
      image: { dataUrl: 'data:image/png;base64,AAAA', height: 64, width: 64 },
      percentage: 0.4,
    });
    // An item that has not reported a percentage yet (the port reports zero as none): preview, indeterminate bar.
    itemProgress.set(12, {
      image: { dataUrl: 'data:image/png;base64,BBBB', height: 64, width: 64 },
      percentage: null,
    });
    const nodes = [
      finished[0]!,
      node('a', 'root', 's1', { imageName: null, status: 'pending' }),
      node('b', 'root', 's1', { imageName: null, status: 'pending' }),
      node('c', 'root', 's1', { imageName: null, status: 'pending' }),
    ];

    render({
      nodeItemIds: { a: 11, b: 12 },
      stepRuns: { s1: 'running' },
      tree: createTree(nodes, ['root', 'a']),
    });

    const live = Array.from(container.querySelectorAll('img[alt="In-progress diffusion preview"]'));
    const bars = Array.from(container.querySelectorAll('[role="progressbar"]'));

    expect(live.map((image) => image.getAttribute('src'))).toEqual([
      'data:image/png;base64,AAAA',
      'data:image/png;base64,BBBB',
    ]);
    expect(bars).toHaveLength(3);
    expect(bars.map((bar) => bar.getAttribute('aria-valuenow'))).toEqual(['40', null, null]);
    expect(bars[0]!.getAttribute('aria-label')).toBe('widgets.instruct.generating 40%');
    // The third variant has no item: no preview, the placeholder's spinner label stays.
    expect(bars[2]!.getAttribute('aria-label')).toBe('widgets.instruct.generating');
    itemProgress.clear();
  });

  it('stops waiting for a step this browser holds no run for only after a confirmation', async () => {
    render({
      tree: createTree([finished[0]!, node('a', 'root', 's1', { imageName: null, status: 'pending' })], ['root', 'a']),
    });
    const cancel = Array.from(container.querySelectorAll('button')).find(
      (button) => button.textContent === 'common.cancel'
    )!;

    act(() => cancel.click());
    expect(adapter.cancelStep).not.toHaveBeenCalled();
    expect(adapter.abandonStep).not.toHaveBeenCalled();

    await vi.waitFor(() =>
      expect(
        Array.from(document.querySelectorAll('button')).some(
          (button) => button.textContent === 'widgets.instruct.abandonConfirm'
        )
      ).toBe(true)
    );
    const confirm = Array.from(document.querySelectorAll('button')).find(
      (button) => button.textContent === 'widgets.instruct.abandonConfirm'
    )!;

    act(() => confirm.click());
    expect(adapter.abandonStep).toHaveBeenCalledWith('s1');
  });

  it('stays unlocked on another branch while a different step runs', () => {
    const nodes = [
      node('root', null, 'root'),
      node('a', 'root', 's1'),
      node('b', 'root', 's2', { imageName: null, status: 'pending' }),
    ];

    render({ values: values({ continueFromNodeId: 'a' }), tree: createTree(nodes, ['root', 'a']) });

    expect(getComposer().readOnly).toBe(false);
  });
});

describe('Edit history', () => {
  it("opens at the end of the history, in the app's scroll area", async () => {
    const nodes = [node('root', null, 'root')];

    for (let index = 1; index <= 8; index += 1) {
      nodes.push(node(`n${index}`, index === 1 ? 'root' : `n${index - 1}`, `s${index}`));
    }
    // A docked center view: as tall as its region, so the history scrolls inside it.
    container.style.cssText = 'display: flex; flex-direction: column; height: 400px;';
    render({
      tree: createTree(
        nodes,
        nodes.map((entry) => entry.id)
      ),
    });
    const viewport = container.querySelector<HTMLElement>('[data-instruct-history] [data-part="viewport"]')!;

    await vi.waitFor(() => {
      expect(viewport.scrollHeight).toBeGreaterThan(viewport.clientHeight);
      // Scrolled to the end anchor; only the history's bottom padding stays below it.
      expect(viewport.scrollTop + viewport.clientHeight).toBeGreaterThanOrEqual(viewport.scrollHeight - 16);
    });
  });

  it('moves among the steps under one image with the switcher', () => {
    const nodes = [node('root', null, 'root'), node('a', 'root', 's1'), node('b', 'root', 's2')];

    render({ tree: createTree(nodes, ['root', 'b']) });
    const previous = container.querySelector<HTMLButtonElement>('[aria-label="widgets.instruct.previousStep"]')!;

    expect(container.textContent).toContain('2 / 2');
    act(() => previous.click());
    expect(adapter.selectChild).toHaveBeenCalledWith('root', 'a');
  });

  it('shows a failed variant with its error and runs it again from its parent', () => {
    const nodes = [
      node('root', null, 'root'),
      node('a', 'root', 's1', { error: 'out of memory', imageName: null, status: 'failed' }),
    ];

    render({ tree: createTree(nodes, ['root', 'a']) });
    const again = Array.from(container.querySelectorAll('button')).find((button) =>
      button.textContent?.includes('widgets.instruct.runAgain')
    )!;

    expect(container.textContent).toContain('out of memory');
    act(() => again.click());
    expect(adapter.runAgain).toHaveBeenCalledWith('a');
  });
});

describe('Edit empty state', () => {
  it('starts the history from a pasted image', async () => {
    const image = { height: 480, image_name: 'pasted.png', width: 640 };

    render({ uploadFile: vi.fn(() => Promise.resolve(image)) });
    const transfer = new DataTransfer();

    transfer.items.add(new File(['x'], 'pasted.png', { type: 'image/png' }));
    await act(async () => {
      document.body.dispatchEvent(
        new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: transfer })
      );
      await Promise.resolve();
    });

    expect(adapter.uploadFile).toHaveBeenCalledTimes(1);
    expect(adapter.startFromImage).toHaveBeenCalledWith(image);
  });
});

describe('Edit entry requests', () => {
  const image = { height: 480, image_name: 'sent.png', width: 640 };
  const nodes = [node('root', null, 'root'), node('a', 'root', 's1'), node('b', 'a', 's2')];
  /** The dialog opens in a portal a moment after the request. */
  const clickButton = async (label: string) => {
    const find = () => Array.from(document.querySelectorAll('button')).find((button) => button.textContent === label);

    await vi.waitFor(() => expect(find()).toBeDefined());
    act(() => find()!.click());
  };

  afterEach(() => {
    takeInstructEntry('project-1');
  });

  it('starts the history from an image sent before the view mounted', () => {
    requestInstructEntry({ image, projectId: 'project-1' });
    render();

    expect(adapter.startFromImage).toHaveBeenCalledExactlyOnceWith(image);
  });

  it('starts it from an image sent while the view shows', () => {
    render();
    act(() => requestInstructEntry({ image, projectId: 'project-1' }));

    expect(adapter.startFromImage).toHaveBeenCalledExactlyOnceWith(image);
  });

  it('drops a request for another project: its project was left', () => {
    requestInstructEntry({ image, projectId: 'project-2' });
    render();

    expect(adapter.startFromImage).not.toHaveBeenCalled();
    expect(takeInstructEntry('project-2')).toBeNull();
  });

  it('lets a newer request replace one waiting on the replace dialog, with only its own values', async () => {
    const tree = createTree(nodes, ['root', 'a', 'b']);

    requestInstructEntry({ image, projectId: 'project-1', values: { instruction: 'first' } });
    render({ tree });
    await vi.waitFor(() => expect(document.querySelector('[role="alertdialog"]')).not.toBeNull());
    act(() =>
      requestInstructEntry({
        image: { height: 480, image_name: 'other.png', width: 640 },
        projectId: 'project-1',
        values: { instruction: 'second' },
      })
    );
    await clickButton('widgets.instruct.replaceConfirm');

    expect(adapter.startFromImage).toHaveBeenCalledExactlyOnceWith({
      height: 480,
      image_name: 'other.png',
      width: 640,
    });
    expect(adapter.patchValues).toHaveBeenCalledExactlyOnceWith({ instruction: 'second' });
  });

  it('applies the values meant for keeping the old history when the user does', async () => {
    requestInstructEntry({
      image,
      projectId: 'project-1',
      values: { instruction: 'recalled', sizeMode: 'auto' },
      valuesIfKept: { instruction: 'recalled', sizeMode: 'manual' },
    });
    render({ tree: createTree(nodes, ['root', 'a', 'b']) });
    await clickButton('common.cancel');

    expect(adapter.patchValues).toHaveBeenCalledExactlyOnceWith({ instruction: 'recalled', sizeMode: 'manual' });
  });

  it('asks before replacing a history that does not hold the image, and replaces it once confirmed', async () => {
    requestInstructEntry({ image, projectId: 'project-1' });
    render({ tree: createTree(nodes, ['root', 'a', 'b']) });

    expect(adapter.startFromImage).not.toHaveBeenCalled();
    await clickButton('widgets.instruct.replaceConfirm');
    expect(adapter.startFromImage).toHaveBeenCalledExactlyOnceWith(image);
  });

  it('jumps to the node of an image the history already holds, without asking', () => {
    requestInstructEntry({ image: { height: 64, image_name: 'a.png', width: 64 }, projectId: 'project-1' });
    render({ tree: createTree(nodes, ['root', 'a', 'b']) });

    expect(adapter.startFromImage).not.toHaveBeenCalled();
    expect(adapter.selectChild).toHaveBeenCalledWith('root', 'a');
    // A node with steps below it is where the next step branches off.
    expect(adapter.patchValues).toHaveBeenCalledWith({ continueFromNodeId: 'a' });
  });

  it('marks the continue point at the end of a branch when a recall asks for it', () => {
    requestInstructEntry({
      continueFromImage: true,
      image: { height: 64, image_name: 'b.png', width: 64 },
      projectId: 'project-1',
      values: { instruction: 'recalled' },
    });
    render({ tree: createTree(nodes, ['root', 'a', 'b']) });

    expect(adapter.patchValues).toHaveBeenCalledWith({ continueFromNodeId: 'b' });
    expect(adapter.patchValues).toHaveBeenCalledWith({ instruction: 'recalled' });
  });

  it('applies the recalled values after the restart, and also when the user keeps the old history', async () => {
    const recalled = { instruction: 'recalled' };

    requestInstructEntry({ continueFromImage: true, image, projectId: 'project-1', values: recalled });
    render({ tree: createTree(nodes, ['root', 'a', 'b']) });
    await clickButton('widgets.instruct.replaceConfirm');

    expect(adapter.patchValues).toHaveBeenCalledExactlyOnceWith(recalled);
    expect(vi.mocked(adapter.startFromImage).mock.invocationCallOrder[0]).toBeLessThan(
      vi.mocked(adapter.patchValues).mock.invocationCallOrder[0]!
    );

    act(() => root.unmount());
    root = createRoot(container);
    requestInstructEntry({ continueFromImage: true, image, projectId: 'project-1', values: recalled });
    render({ tree: createTree(nodes, ['root', 'a', 'b']) });
    await clickButton('common.cancel');

    expect(adapter.startFromImage).not.toHaveBeenCalled();
    expect(adapter.patchValues).toHaveBeenCalledExactlyOnceWith(recalled);
  });
});

describe('Edit history with images this session could not find', () => {
  const nodes = [node('root', null, 'root'), node('a', 'root', 's1')];

  it('shows them as not available, apart from deleted ones, and does not continue from one', () => {
    render({ missingImages: new Set(['a.png']), tree: createTree(nodes, ['root', 'a']) });

    expect(container.textContent).toContain('widgets.instruct.unavailable');
    expect(container.textContent).not.toContain('widgets.instruct.deleted');
    expect(container.textContent).toContain('widgets.instruct.tipUnavailable');

    const textarea = getComposer();

    type(textarea, 'make it red');
    press(textarea, { key: 'Enter' });
    expect(adapter.submit).not.toHaveBeenCalled();
  });
});

describe('Edit composer references this session could not find', () => {
  it('does not send while one is unavailable, and names it', () => {
    const reference = { height: 64, image_name: 'gone.png', width: 64 };

    render({
      missingImages: new Set(['gone.png']),
      tree: createTree([node('root', null, 'root'), node('a', 'root', 's1')], ['root', 'a']),
      values: values({ references: [reference] }),
    });
    const textarea = getComposer();

    type(textarea, 'make it red');
    press(textarea, { key: 'Enter' });

    expect(adapter.submit).not.toHaveBeenCalled();
    const send = container.querySelector('button[aria-label="widgets.instruct.send"]')!;

    expect(document.getElementById(send.getAttribute('aria-describedby')!)?.textContent).toBe(
      'widgets.instruct.referenceUnavailable'
    );
  });
});

describe('Edit empty state over an unreadable history', () => {
  it('says so and offers no way to upload, drop or paste an image', async () => {
    const uploadFile = vi.fn(() => Promise.resolve(null));

    render({ hasUnreadableHistory: true, uploadFile });
    const transfer = new DataTransfer();

    transfer.items.add(new File(['x'], 'pasted.png', { type: 'image/png' }));
    await act(async () => {
      document.body.dispatchEvent(
        new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: transfer })
      );
      await Promise.resolve();
    });

    expect(container.textContent).toContain('widgets.instruct.historyUnreadable');
    expect(container.querySelector('input[type="file"]')).toBeNull();
    expect(uploadFile).not.toHaveBeenCalled();
  });
});

describe('Edit area to change', () => {
  const finished = [node('root', null, 'root'), node('a', 'root', 's1')];
  const MASK = { height: 64, image_name: 'mask.png', width: 64 };

  const getCanvas = () => document.querySelector<HTMLCanvasElement>('[data-testid="instruct-mask-canvas"]');
  const clickButton = async (label: string) => {
    const button = [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (candidate) => candidate.textContent === label || candidate.getAttribute('aria-label') === label
    )!;

    await act(async () => {
      button.click();
      await Promise.resolve();
    });
  };
  const openPainter = async () => {
    await clickButton('widgets.instruct.maskPaint');
    await vi.waitFor(() => expect(getCanvas()).not.toBeNull());
  };
  /** Presses the brush at a point given in image pixels. */
  const paintAt = (x: number, y: number) => {
    const canvas = getCanvas()!;
    const rect = canvas.getBoundingClientRect();
    const init = {
      bubbles: true,
      button: 0,
      clientX: rect.left + (x / canvas.width) * rect.width,
      clientY: rect.top + (y / canvas.height) * rect.height,
      pointerId: 1,
    };

    act(() => {
      canvas.dispatchEvent(new PointerEvent('pointerdown', init));
      canvas.dispatchEvent(new PointerEvent('pointerup', init));
    });
  };
  /** The uploaded mask's gray value at a pixel: 0 changes, 255 keeps. */
  const grayAt = async (blob: Blob, x: number, y: number) => {
    const bitmap = await createImageBitmap(blob);
    const canvas = document.createElement('canvas');

    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d')!;
    context.drawImage(bitmap, 0, 0);
    const [r, g, b, a] = context.getImageData(x, y, 1, 1).data;

    expect([r, a]).toEqual([g, 255]);
    expect(b).toBe(r);

    return r;
  };

  it('stores the painted area as a mask over the image the step continues from: black changes, white keeps', async () => {
    const uploadMask = vi.fn((_blob: Blob) => Promise.resolve(MASK));

    render({ tree: createTree(finished, ['root', 'a']), uploadMask });
    await openPainter();
    expect(getCanvas()).toMatchObject({ height: 64, width: 64 });
    paintAt(32, 32);
    await clickButton('widgets.instruct.maskApply');

    await vi.waitFor(() =>
      expect(adapter.patchValues).toHaveBeenCalledWith({ mask: { ...MASK, sourceImageName: 'a.png' } })
    );
    const blob = uploadMask.mock.calls[0]![0];

    expect(await grayAt(blob, 32, 32)).toBe(0);
    expect(await grayAt(blob, 2, 2)).toBe(255);
    expect(getCanvas()).toBeNull();
  });

  it('inverts the painted area, and stores no mask once it is cleared', async () => {
    const uploadMask = vi.fn((_blob: Blob) => Promise.resolve(MASK));

    render({ tree: createTree(finished, ['root', 'a']), uploadMask });
    await openPainter();
    paintAt(32, 32);
    await clickButton('widgets.instruct.maskInvert');
    await clickButton('widgets.instruct.maskApply');
    await vi.waitFor(() => expect(uploadMask).toHaveBeenCalledTimes(1));
    const inverted = uploadMask.mock.calls[0]![0];

    expect(await grayAt(inverted, 32, 32)).toBe(255);
    expect(await grayAt(inverted, 2, 2)).toBe(0);

    await openPainter();
    paintAt(10, 10);
    await clickButton('widgets.instruct.maskClear');
    await clickButton('widgets.instruct.maskApply');

    await vi.waitFor(() => expect(adapter.patchValues).toHaveBeenLastCalledWith({ mask: null }));
    expect(uploadMask).toHaveBeenCalledTimes(1);
  });

  it('repaints from the stored area: what was painted before is painted again', async () => {
    const stored = document.createElement('canvas');

    stored.width = 64;
    stored.height = 64;
    const context = stored.getContext('2d')!;
    context.fillStyle = 'white';
    context.fillRect(0, 0, 64, 64);
    context.fillStyle = 'black';
    context.fillRect(0, 0, 32, 64);
    servedImages.set('stored.png', stored.toDataURL('image/png'));
    const uploadMask = vi.fn((_blob: Blob) => Promise.resolve(MASK));

    render({
      tree: createTree(finished, ['root', 'a']),
      uploadMask,
      values: values({ mask: { ...MASK, image_name: 'stored.png', sourceImageName: 'a.png' } }),
    });
    await clickButton('widgets.instruct.maskEdit');
    const apply = () =>
      [...document.querySelectorAll<HTMLButtonElement>('button')].find(
        (button) => button.textContent === 'widgets.instruct.maskApply'
      );

    // Paint and Apply wait for the stored area, which would otherwise replace them once it arrives.
    await vi.waitFor(() => expect(apply()?.disabled).toBe(false));
    await clickButton('widgets.instruct.maskApply');
    await vi.waitFor(() => expect(uploadMask).toHaveBeenCalledTimes(1));
    const blob = uploadMask.mock.calls[0]![0];

    expect(await grayAt(blob, 10, 32)).toBe(0);
    expect(await grayAt(blob, 50, 32)).toBe(255);
  });

  it('shows the brush at its real size under the pointer, and hides it when the pointer leaves', async () => {
    render({ tree: createTree(finished, ['root', 'a']) });
    await openPainter();
    // Measured once the dialog has scaled in, as a user's pointer would meet it.
    await Promise.all(document.getAnimations().map((animation) => animation.finished));
    const canvas = getCanvas()!;
    const rect = canvas.getBoundingClientRect();
    const brush = () => document.querySelector<HTMLElement>('[data-testid="instruct-mask-brush"]')!;
    const isShown = () => getComputedStyle(brush()).display !== 'none';

    expect(isShown()).toBe(false);
    act(() => {
      canvas.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, clientX: rect.left + 10, clientY: rect.top + 10 })
      );
    });

    // The default brush is a twentieth of the long side: 3 of the 64 image pixels, scaled to the screen.
    const expected = 3 * (rect.width / 64);

    expect(isShown()).toBe(true);
    expect(brush().getBoundingClientRect().width).toBeCloseTo(expected, 0);
    expect(brush().getBoundingClientRect().left - rect.left + expected / 2).toBeCloseTo(10, 0);

    act(() => {
      // React derives leave from `pointerout` towards an element outside.
      canvas.dispatchEvent(new PointerEvent('pointerout', { bubbles: true, relatedTarget: document.body }));
    });
    expect(isShown()).toBe(false);
  });

  it('lets the adapter discard the mask the composer held once it is replaced or removed', async () => {
    const held = values({ mask: { ...MASK, image_name: 'old.png', sourceImageName: 'a.png' } });
    const uploadMask = vi.fn((_blob: Blob) => Promise.resolve(MASK));

    servedImages.set('old.png', document.createElement('canvas').toDataURL('image/png'));
    render({ readValues: () => held, tree: createTree(finished, ['root', 'a']), uploadMask, values: held });
    await clickButton('widgets.instruct.maskEdit');
    const apply = () =>
      [...document.querySelectorAll<HTMLButtonElement>('button')].find(
        (button) => button.textContent === 'widgets.instruct.maskApply'
      );

    await vi.waitFor(() => expect(apply()?.disabled).toBe(false));
    paintAt(32, 32);
    await clickButton('widgets.instruct.maskApply');
    await vi.waitFor(() =>
      expect(adapter.patchValues).toHaveBeenCalledWith({ mask: { ...MASK, sourceImageName: 'a.png' } })
    );
    expect(adapter.discardMask).toHaveBeenCalledWith('old.png');

    vi.mocked(adapter.discardMask).mockClear();
    await clickButton('widgets.instruct.maskRemove');

    expect(adapter.patchValues).toHaveBeenLastCalledWith({ mask: null });
    expect(adapter.discardMask).toHaveBeenCalledWith('old.png');
  });

  it('applies a painted area only while the step continues from the image it was painted over', () => {
    const tree = createTree(finished, ['root', 'a']);

    render({ tree, values: values({ mask: { ...MASK, sourceImageName: 'root.png' } }) });
    expect(container.textContent).not.toContain('widgets.instruct.mask');
    expect(container.textContent).not.toContain('widgets.instruct.maskEdit');

    render({ tree, values: values({ mask: { ...MASK, sourceImageName: 'a.png' } }) });
    expect(container.textContent).toContain('widgets.instruct.maskEdit');
  });
});

describe('Edit boxes', () => {
  const finished = [node('root', null, 'root'), node('a', 'root', 's1')];
  const klein = satisfiedSettingsFor('flux3', {
    label: 'klein',
    overrides: { format: 'diffusers', variant: 'flux3_klein' },
  });
  const kleinValues = (extra: Record<string, unknown> = {}) =>
    values({ model: klein.model, settings: klein.settings, ...extra });
  const getSurface = () => document.querySelector<HTMLElement>('[data-testid="instruct-boxes-surface"]');

  // Labels of the real width: untranslated keys would make the dialog wider than the test page.
  i18n.addResourceBundle('en', 'translation', {
    widgets: { instruct: { boxAction: { change: 'Change', keep: 'Keep', move: 'Move', remove: 'Remove' } } },
  });
  const button = (label: string) =>
    [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (candidate) => candidate.textContent === label || candidate.getAttribute('aria-label') === label
    );
  const click = async (label: string) => {
    await act(async () => {
      button(label)!.click();
      await Promise.resolve();
    });
  };
  /** Drags across the image between two points given as fractions of it. */
  const drag = (from: [number, number], to: [number, number]) => {
    const surface = getSurface()!;
    const rect = surface.getBoundingClientRect();
    const at = ([x, y]: [number, number]) => ({
      bubbles: true,
      button: 0,
      clientX: rect.left + x * rect.width,
      clientY: rect.top + y * rect.height,
      pointerId: 1,
    });

    act(() => surface.dispatchEvent(new PointerEvent('pointerdown', at(from))));
    act(() => surface.dispatchEvent(new PointerEvent('pointermove', at(to))));
    act(() => surface.dispatchEvent(new PointerEvent('pointerup', at(to))));
  };
  const typeInto = (input: HTMLInputElement, text: string) => {
    const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;

    act(() => {
      setValue.call(input, text);
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
  };

  it('offers boxes only for FLUX.3', () => {
    render({ tree: createTree(finished, ['root', 'a']) });
    expect(button('widgets.instruct.boxesPlace')).toBeUndefined();

    render({ tree: createTree(finished, ['root', 'a']), values: kleinValues() });
    expect(button('widgets.instruct.boxesPlace')).toBeDefined();
  });

  it('draws a box, moves it to a second box and keeps both over the image the step continues from', async () => {
    render({ tree: createTree(finished, ['root', 'a']), values: kleinValues() });
    await click('widgets.instruct.boxesPlace');
    await vi.waitFor(() => expect(getSurface()).not.toBeNull());

    drag([0.25, 0.25], [0.5, 0.5]);
    await userEvent.click(page.getByText('Move', { exact: true }));
    // Choosing Move asks for the target next.
    drag([0.5, 0.5], [0.75, 0.75]);
    typeInto(
      document.querySelector<HTMLInputElement>('input[aria-label="widgets.instruct.boxDescriptionLabel"]')!,
      ' a grey cat '
    );
    await click('widgets.instruct.boxesApply');

    expect(adapter.patchValues).toHaveBeenCalledWith({
      boxes: {
        boxes: [
          {
            action: 'move',
            box: [250, 250, 500, 500],
            description: 'a grey cat',
            id: 'box_1',
            target: [500, 500, 750, 750],
          },
        ],
        sourceImageName: 'a.png',
      },
    });
    expect(getSurface()).toBeNull();
  });

  const openBoxes = async (boxes: unknown[]) => {
    render({
      tree: createTree(finished, ['root', 'a']),
      values: kleinValues({ boxes: { boxes, sourceImageName: 'a.png' } }),
    });
    await click('widgets.instruct.boxesEdit');
    await vi.waitFor(() => expect(getSurface()).not.toBeNull());
  };
  /** A press and release without moving. */
  const press = (at: [number, number]) => drag(at, at);
  const applied = async () => {
    await click('widgets.instruct.boxesApply');

    return vi.mocked(adapter.patchValues).mock.lastCall?.[0];
  };

  it('moves the selected box by its body, resizes it by a corner and moves a move target the same way', async () => {
    await openBoxes([
      { action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' },
      { action: 'move', box: [600, 600, 700, 700], description: 'a dog', id: 'box_2', target: [800, 100, 900, 200] },
    ]);

    // A click selects; then the body moves the whole box, its size kept.
    press([0.3, 0.3]);
    drag([0.3, 0.3], [0.5, 0.4]);
    // Its lower right corner resizes it.
    drag([0.7, 0.6], [0.8, 0.8]);
    // A move's target is selected and moved like any box.
    press([0.15, 0.85]);
    drag([0.15, 0.85], [0.25, 0.85]);

    expect(await applied()).toEqual({
      boxes: {
        boxes: [
          { action: 'change', box: [200, 300, 800, 800], description: 'a hat', id: 'box_1' },
          {
            action: 'move',
            box: [600, 600, 700, 700],
            description: 'a dog',
            id: 'box_2',
            target: [800, 200, 900, 300],
          },
        ],
        sourceImageName: 'a.png',
      },
    });
  });

  it('draws a new box over one that is not selected; a click selects it and a second click lets it go', async () => {
    // A box over the whole image, as nothing else could be drawn if pressing it always grabbed it.
    await openBoxes([{ action: 'keep', box: [0, 0, 1000, 1000], description: 'the room', id: 'box_1' }]);

    drag([0.2, 0.2], [0.4, 0.4]);
    press([0.8, 0.8]);
    // Selected, it would move; a second click lets it go, and the next drag draws again.
    press([0.8, 0.8]);
    drag([0.6, 0.6], [0.7, 0.7]);

    expect(await applied()).toEqual({
      boxes: {
        boxes: [
          { action: 'keep', box: [0, 0, 1000, 1000], description: 'the room', id: 'box_1' },
          { action: 'change', box: [200, 200, 400, 400], description: '', id: 'box_2' },
          { action: 'change', box: [600, 600, 700, 700], description: '', id: 'box_3' },
        ],
        sourceImageName: 'a.png',
      },
    });
  });

  it('grabs the selected box where boxes overlap, by its edge before its body, and the topmost one otherwise', async () => {
    await openBoxes([
      { action: 'change', box: [100, 100, 600, 600], description: 'a hat', id: 'box_1' },
      { action: 'change', box: [400, 400, 900, 900], description: 'a cat', id: 'box_2' },
    ]);

    // In the overlap a click selects the box drawn last, which the drag then moves.
    press([0.5, 0.5]);
    drag([0.5, 0.5], [0.55, 0.5]);
    // Once box_1 is selected, the overlap and its edge are box_1's, though box_2 lies above it.
    press([0.2, 0.2]);
    drag([0.5, 0.5], [0.5, 0.45]);
    drag([0.6, 0.3], [0.7, 0.3]);

    expect(await applied()).toEqual({
      boxes: {
        boxes: [
          { action: 'change', box: [50, 100, 550, 700], description: 'a hat', id: 'box_1' },
          { action: 'change', box: [400, 450, 900, 950], description: 'a cat', id: 'box_2' },
        ],
        sourceImageName: 'a.png',
      },
    });
  });

  it('turns a box over when a corner is dragged past the opposite one, and never resizes it to nothing', async () => {
    await openBoxes([{ action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' }]);

    press([0.3, 0.3]);
    drag([0.1, 0.1], [0.7, 0.7]);
    // The right edge dragged onto the left one keeps one grid step.
    drag([0.7, 0.6], [0.5, 0.6]);

    expect(await applied()).toEqual({
      boxes: {
        boxes: [{ action: 'change', box: [500, 500, 700, 501], description: 'a hat', id: 'box_1' }],
        sourceImageName: 'a.png',
      },
    });
  });

  it('nudges the selected box with the arrow keys and deletes it with Delete or Backspace', async () => {
    const key = (init: KeyboardEventInit) =>
      act(() =>
        getSurface()!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }))
      );

    await openBoxes([{ action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' }]);
    // A press gives the surface the keys and selects the box under it, which stays where it is.
    press([0.3, 0.3]);
    expect(document.activeElement).toBe(getSurface());
    key({ key: 'ArrowRight' });
    key({ key: 'ArrowDown', shiftKey: true });

    expect(await applied()).toEqual({
      boxes: {
        boxes: [{ action: 'change', box: [150, 105, 550, 505], description: 'a hat', id: 'box_1' }],
        sourceImageName: 'a.png',
      },
    });

    for (const name of ['Delete', 'Backspace']) {
      await click('widgets.instruct.boxesEdit');
      await vi.waitFor(() => expect(getSurface()).not.toBeNull());
      press([0.3, 0.3]);
      key({ key: name });

      expect(await applied()).toEqual({ boxes: null });
    }
  });

  it('puts a box back where it was when the browser takes the drag away', async () => {
    await openBoxes([{ action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' }]);
    press([0.3, 0.3]);
    const surface = getSurface()!;
    const rect = surface.getBoundingClientRect();
    const at = (x: number, y: number) => ({
      bubbles: true,
      button: 0,
      clientX: rect.left + x * rect.width,
      clientY: rect.top + y * rect.height,
      pointerId: 1,
    });

    act(() => surface.dispatchEvent(new PointerEvent('pointerdown', at(0.3, 0.3))));
    act(() => surface.dispatchEvent(new PointerEvent('pointermove', at(0.6, 0.6))));
    act(() => surface.dispatchEvent(new PointerEvent('pointercancel', at(0.6, 0.6))));

    expect(await applied()).toEqual({
      boxes: {
        boxes: [{ action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' }],
        sourceImageName: 'a.png',
      },
    });
  });

  it('follows only the pointer that began a drag, as a second finger or pen presses in between', async () => {
    await openBoxes([{ action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' }]);
    press([0.3, 0.3]);
    const surface = getSurface()!;
    const rect = surface.getBoundingClientRect();
    const at = (pointerId: number, x: number, y: number) => ({
      bubbles: true,
      button: 0,
      clientX: rect.left + x * rect.width,
      clientY: rect.top + y * rect.height,
      pointerId,
    });
    const send = (type: string, pointerId: number, x: number, y: number) =>
      act(() => surface.dispatchEvent(new PointerEvent(type, at(pointerId, x, y))));

    send('pointerdown', 1, 0.3, 0.3);
    send('pointerdown', 2, 0.9, 0.9);
    send('pointermove', 2, 0.9, 0.1);
    send('pointercancel', 2, 0.9, 0.1);
    send('pointermove', 1, 0.4, 0.3);
    send('pointerup', 2, 0.9, 0.1);
    send('pointerup', 1, 0.4, 0.3);

    expect(await applied()).toEqual({
      boxes: {
        boxes: [{ action: 'change', box: [100, 200, 500, 600], description: 'a hat', id: 'box_1' }],
        sourceImageName: 'a.png',
      },
    });
  });

  it('keeps the box selected when its selected move target goes with a change of action', async () => {
    await openBoxes([
      { action: 'move', box: [100, 100, 300, 300], description: 'a dog', id: 'box_1', target: [600, 600, 800, 800] },
    ]);
    press([0.7, 0.7]);
    await userEvent.click(page.getByText('Keep', { exact: true }));
    // The target is gone; the keys act on the box itself.
    act(() => getSurface()!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowRight' })));

    expect(await applied()).toEqual({
      boxes: {
        boxes: [{ action: 'keep', box: [100, 105, 300, 305], description: 'a dog', id: 'box_1' }],
        sourceImageName: 'a.png',
      },
    });
  });

  it('inserts a box tag where the cursor is and shows the boxes only while the step continues from their image', () => {
    const boxes = [{ action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' }];
    const tree = createTree(finished, ['root', 'a']);

    render({ tree, values: kleinValues({ boxes: { boxes, sourceImageName: 'root.png' } }) });
    expect(button('widgets.instruct.boxInsertTag')).toBeUndefined();

    render({ tree, values: kleinValues({ boxes: { boxes, sourceImageName: 'a.png' }, instruction: 'Add a hat.' }) });
    const composer = getComposer();

    act(() => {
      composer.focus();
      composer.setSelectionRange(9, 9);
    });
    act(() => button('widgets.instruct.boxInsertTag')!.click());

    expect(adapter.patchValues).toHaveBeenCalledWith({ instruction: 'Add a hat<box_1>.' });
  });

  it("offers a model's image tags, the source first, and inserts one where the cursor is", () => {
    const tree = createTree(finished, ['root', 'a']);
    const imageTagButtons = () => [
      ...document.querySelectorAll<HTMLButtonElement>('button[aria-label="widgets.instruct.imageInsertTag"]'),
    ];

    // Models that name images "Image N" get no tags.
    render({ tree });
    expect(imageTagButtons()).toEqual([]);

    render({
      tree,
      values: kleinValues({
        instruction: 'Put the hat from  on the cat.',
        references: [{ height: 64, image_name: 'hat.png', width: 64 }],
      }),
    });
    expect(imageTagButtons().map((element) => element.textContent)).toEqual(['<ref_image_0>', '<ref_image_1>']);

    const composer = getComposer();

    act(() => {
      composer.focus();
      composer.setSelectionRange(17, 17);
    });
    act(() => imageTagButtons()[1]!.click());

    expect(adapter.patchValues).toHaveBeenCalledWith({ instruction: 'Put the hat from <ref_image_1> on the cat.' });
  });
});
