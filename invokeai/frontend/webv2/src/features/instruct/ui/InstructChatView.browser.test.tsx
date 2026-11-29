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

import type { InstructUiAdapter } from './InstructUiContext';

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
  hasUnreadableHistory: false,
  missingImages: new Set<string>(),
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
