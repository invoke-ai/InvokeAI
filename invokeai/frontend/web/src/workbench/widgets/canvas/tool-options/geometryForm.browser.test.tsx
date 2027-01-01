import type {
  CanvasDocumentContractV3,
  CanvasInteractionState,
  CanvasLayerContract,
  LayerTransform,
  LayerWarp,
  Rect,
  TransformSession,
} from '@workbench/canvas-engine/api';
import type { ToolFormProps } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { layerContract, stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { patchWorkbenchPreferences } from '@workbench/settings/store';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { bboxForm, transformForm } from './geometryForm';
import { TransformModeSettings } from './TransformModeSettings';

const frame = vi.hoisted(() => ({
  bbox: { height: 1024, width: 1024, x: 0, y: 0 },
  commitEdit: vi.fn(),
  document: null as unknown,
  patchSettings: vi.fn(),
  sourceId: 'canvas',
  sourceLocked: false,
}));

vi.mock('@workbench/WorkbenchContext', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useActiveProjectSelector: (selector: (project: unknown) => unknown) =>
    selector({
      canvas: { document: frame.document ?? { bbox: frame.bbox } },
      invocation: { sourceId: frame.sourceId, sourceLocked: frame.sourceLocked },
    }),
  useActiveProjectId: () => 'project',
  useOptionalWorkbenchCommands: () => null,
  useWorkbenchCommands: () => ({
    canvas: { commitEdit: frame.commitEdit },
    generation: { patchSettings: frame.patchSettings },
  }),
}));
vi.mock('@workbench/projects/api', async (importOriginal) => {
  const clientState = new Map<string, string>();
  return {
    ...(await importOriginal<object>()),
    getClientStateValue: (key: string) => Promise.resolve(clientState.get(key) ?? null),
    setClientStateValue: (key: string, value: string) => Promise.resolve(void clientState.set(key, value)),
  };
});

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const i18n = createInstance();
let root: Root | null = null;
let host: HTMLDivElement | null = null;

beforeAll(async () => {
  const translation = await fetch('/locales/en.json').then((response) => response.json());
  await i18n.use(initReactI18next).init({ initAsync: false, lng: 'en', resources: { en: { translation } } });
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  root = null;
  host = null;
});

const createEngine = () => {
  const state: Partial<CanvasInteractionState> = {
    hasFloatingSelection: false,
    pendingTransformLayerId: null,
    transformSession: null,
    transformWarp: null,
  };
  const listeners = new Map<string, Set<() => void>>();
  const engine = {
    interaction: {
      get: (key: keyof CanvasInteractionState) => state[key],
      subscribe: (key: string, listener: () => void) => {
        const keyListeners = listeners.get(key) ?? new Set();
        keyListeners.add(listener);
        listeners.set(key, keyListeners);
        return () => keyListeners.delete(listener);
      },
    },
    layers: { applyTransform: vi.fn(), cancelTransform: vi.fn() },
  };
  const setPending = (layerId: string | null) =>
    act(() => {
      state.pendingTransformLayerId = layerId;
      listeners.get('pendingTransformLayerId')?.forEach((listener) => listener());
    });
  const setSession = (session: TransformSession | null) =>
    act(() => {
      state.transformSession = session;
      listeners.get('transformSession')?.forEach((listener) => listener());
    });
  return { engine: engine as unknown as ToolFormProps['engine'], setPending, setSession };
};

const renderActions = async (engine: ToolFormProps['engine'], width = 320) => {
  const Actions = transformForm.actions!;
  host = document.createElement('div');
  host.style.width = `${width}px`;
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root!.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <Actions engine={engine} />
        </ChakraProvider>
      </I18nextProvider>
    )
  );
};

describe('Transform actions', () => {
  const transform = { rotation: 0, scaleX: 2, scaleY: 2, x: 40, y: 10 };
  const session: TransformSession = {
    canRedo: false,
    canUndo: false,
    layerId: 'layer-1',
    mode: 'free',
    startTransform: { ...transform, scaleX: 1, scaleY: 1 },
    transform,
  };

  it('announces queued and running resampling with Cancel available throughout', async () => {
    const h = createEngine();
    await renderActions(h.engine);
    await h.setSession({ ...session, processing: true, processingPhase: 'preparing' });
    await expect.element(page.getByRole('status')).toHaveTextContent('Preparing transform…');
    await expect.element(page.getByRole('button', { name: 'Apply', exact: true })).toBeDisabled();
    await h.setSession({ ...session, processing: true, processingPhase: 'queued' });
    await expect.element(page.getByRole('status')).toHaveTextContent('Waiting for processing…');
    await expect.element(page.getByRole('button', { name: 'Cancel', exact: true })).toBeEnabled();
    await h.setSession({ ...session, processing: true, processingPhase: 'resampling' });
    await expect.element(page.getByRole('status')).toHaveTextContent('Resampling…');
    await userEvent.click(page.getByRole('button', { name: 'Cancel', exact: true }));
    expect(h.engine.layers.cancelTransform).toHaveBeenCalledOnce();
  });

  it('offers Retry after a failed apply, and returns to progress for the next attempt', async () => {
    const h = createEngine();
    await renderActions(h.engine);
    await h.setSession({ ...session, processing: false, applyFailed: true });
    await expect.element(page.getByRole('status')).toHaveTextContent('Transform could not be applied. Try again.');
    await expect.element(page.getByRole('button', { name: 'Retry', exact: true })).toBeEnabled();
    await expect.element(page.getByRole('button', { name: 'Cancel', exact: true })).toBeEnabled();
    await userEvent.click(page.getByRole('button', { name: 'Retry', exact: true }));
    expect(h.engine.layers.applyTransform).toHaveBeenCalledOnce();
    await h.setSession({ ...session, processing: true, processingPhase: 'preparing', applyFailed: false });
    await expect.element(page.getByRole('button', { name: 'Apply', exact: true })).toBeDisabled();
    await expect.element(page.getByRole('status')).toHaveTextContent('Preparing transform…');
  });

  it('says while a transform waits for its stroke to save, in a polite live region, and clears after', async () => {
    const { engine, setPending } = createEngine();
    await renderActions(engine);
    const status = page.getByRole('status');
    await expect.element(status).toBeInTheDocument();
    await expect.element(status).toHaveTextContent('');

    await setPending('layer-1');
    await expect.element(status).toHaveTextContent('Waiting for the stroke to save…');
    await expect.element(page.getByRole('button', { name: 'Apply' })).toBeDisabled();

    await setPending(null);
    await expect.element(status).toHaveTextContent('');
  });

  it('shows the whole status in a tooltip where a narrow pane truncates it', async () => {
    const { engine, setPending } = createEngine();
    await renderActions(engine, 180);
    await setPending('layer-1');
    const status = page.getByRole('status');
    const line = status.element() as HTMLElement;
    expect(line.scrollWidth).toBeGreaterThan(line.clientWidth);

    await status.getByText('Waiting for the stroke to save…').hover();

    await expect.element(page.getByRole('tooltip')).toHaveTextContent('Waiting for the stroke to save…');
  });
});

const createFrameEngine = (bboxOptions = { aspectLocked: false, aspectRatio: 1 }) => {
  const state: Partial<CanvasInteractionState> = { bboxGrid: 8, bboxOptions };
  const listeners = new Map<string, Set<() => void>>();
  const commits: Rect[] = [];
  const engine = {
    interaction: {
      get: (key: keyof CanvasInteractionState) => state[key],
      set: (key: keyof CanvasInteractionState, value: never) => {
        state[key] = value;
        listeners.get(key)?.forEach((listener) => listener());
      },
      subscribe: (key: string, listener: () => void) => {
        const keyListeners = listeners.get(key) ?? new Set();
        keyListeners.add(listener);
        listeners.set(key, keyListeners);
        return () => keyListeners.delete(listener);
      },
    },
    layers: { commitStructural: (_label: string, change: { bbox: Rect }) => commits.push(change.bbox) },
  };
  return { commits, engine: engine as unknown as ToolFormProps['engine'], state };
};

describe('Frame aspect ratio', () => {
  const FrameSize = bboxForm.groups.find((group) => group.id === 'frame-size')!.body;

  const renderFrame = async (bboxOptions?: { aspectLocked: boolean; aspectRatio: number }) => {
    accountLifecycle.activate('frame-aspect-ratio');
    await patchWorkbenchPreferences({
      aspectRatioPresets: [{ height: 1, id: 'cinema', label: 'Cinema', width: 2.39 }],
    });
    const frameEngine = createFrameEngine(bboxOptions);
    host = document.createElement('div');
    host.style.width = '320px';
    document.body.append(host);
    root = createRoot(host);
    await act(() =>
      root!.render(
        <I18nextProvider i18n={i18n}>
          <ChakraProvider value={system}>
            <FrameSize engine={frameEngine.engine} />
          </ChakraProvider>
        </I18nextProvider>
      )
    );
    await userEvent.click(page.getByRole('button', { name: /^Aspect ratio/ }));
    return frameEngine;
  };

  afterEach(() => {
    frame.bbox = { height: 1024, width: 1024, x: 0, y: 0 };
    frame.commitEdit.mockReset();
    frame.patchSettings.mockReset();
    accountLifecycle.invalidate();
  });

  // 1024×1024 holds 1,048,576 pixels. At 2.39:1 that is 1583.1×662.4, snapped to the 8px grid as 1584×664 (what
  // Generate sets), centred on the old frame's centre (512, 512).
  const CINEMA_FRAME = { height: 664, width: 1584, x: -280, y: 180 };

  it('keeps the pixel count when a saved ratio is picked, locking it on the frame and on Generate', async () => {
    const { commits, state } = await renderFrame();

    await userEvent.click(page.getByRole('button', { name: 'Cinema, 2.39:1, 1584×664' }));

    expect(commits).toEqual([CINEMA_FRAME]);
    expect(state.bboxOptions).toEqual({ aspectLocked: true, aspectRatio: 2.39 });
    expect(frame.patchSettings).toHaveBeenCalledExactlyOnceWith({
      aspectRatioId: 'Free',
      aspectRatioIsLocked: true,
      aspectRatioValue: 2.39,
    });
    await expect
      .element(page.getByRole('button', { name: /^Aspect ratio/ }))
      .toHaveAccessibleName('Aspect ratio Cinema 2.39:1');
  });

  it('resizes the same way when Generate is pinned as the source, leaving Generate alone', async () => {
    frame.sourceId = 'generate';
    frame.sourceLocked = true;
    try {
      const { commits, state } = await renderFrame();

      await userEvent.click(page.getByRole('button', { name: 'Cinema, 2.39:1, 1584×664' }));

      expect(commits).toEqual([CINEMA_FRAME]);
      expect(state.bboxOptions).toEqual({ aspectLocked: true, aspectRatio: 2.39 });
      expect(frame.patchSettings).not.toHaveBeenCalled();
    } finally {
      frame.sourceId = 'canvas';
      frame.sourceLocked = false;
    }
  });

  it('hands Generate to the canvas as a frame edit before locking, when the next frame edit would', async () => {
    frame.sourceId = 'upscale';
    try {
      await renderFrame();
      await userEvent.keyboard('{Escape}');

      await userEvent.click(page.getByRole('button', { name: 'Lock aspect ratio' }));

      expect(frame.commitEdit).toHaveBeenCalledExactlyOnceWith('project', {
        kind: 'mutation',
        mutation: { bbox: frame.bbox, type: 'setCanvasBbox' },
      });
      expect(frame.patchSettings).toHaveBeenCalledExactlyOnceWith({
        aspectRatioId: '1:1',
        aspectRatioIsLocked: true,
        aspectRatioValue: 1,
      });
      expect(frame.commitEdit.mock.invocationCallOrder[0]).toBeLessThan(
        frame.patchSettings.mock.invocationCallOrder[0]!
      );
    } finally {
      frame.sourceId = 'canvas';
    }
  });

  it('keeps the pixel count for a built-in ratio too', async () => {
    const { commits, state } = await renderFrame();

    await userEvent.click(page.getByRole('radio', { exact: true, name: '16:9' }));

    // 1024² at 16:9 is 1365.3×768, snapped to 1368×768, centred on (512, 512).
    expect(commits).toEqual([{ height: 768, width: 1368, x: -172, y: 128 }]);
    expect(state.bboxOptions).toEqual({ aspectLocked: true, aspectRatio: 16 / 9 });
    expect(frame.patchSettings).toHaveBeenCalledExactlyOnceWith({
      aspectRatioId: '16:9',
      aspectRatioIsLocked: true,
      aspectRatioValue: 16 / 9,
    });
  });

  it('keeps the ratio and pixel count of a frame larger than any one generation', async () => {
    frame.bbox = { height: 6144, width: 6144, x: 0, y: 0 };
    const { commits } = await renderFrame();

    await userEvent.click(page.getByRole('radio', { exact: true, name: '16:9' }));

    // 6144² at 16:9 is exactly 8192×4608: no 4096 cap on the frame, centred on (3072, 3072).
    expect(commits).toEqual([{ height: 4608, width: 8192, x: -1024, y: 768 }]);
  });

  it('keeps a tiny frame at least one grid step on each side', async () => {
    frame.bbox = { height: 8, width: 8, x: 0, y: 0 };
    const { commits } = await renderFrame();

    await userEvent.click(page.getByRole('radio', { exact: true, name: '9:21' }));

    // 8² at 9:21 is 5.2×12.2; scaled up so the narrow side is 8, then 18.7 snaps to 16. Centred on (4, 4).
    expect(commits).toEqual([{ height: 16, width: 8, x: 0, y: -4 }]);
  });

  it('unlocks with Free, leaving the frame as it is', async () => {
    const { commits, state } = await renderFrame({ aspectLocked: true, aspectRatio: 16 / 9 });

    await userEvent.click(page.getByRole('radio', { exact: true, name: 'Free' }));

    expect(commits).toEqual([]);
    expect(state.bboxOptions).toEqual({ aspectLocked: false, aspectRatio: 1 });
    expect(frame.patchSettings).toHaveBeenCalledExactlyOnceWith({
      aspectRatioId: 'Free',
      aspectRatioIsLocked: false,
      aspectRatioValue: 1,
    });
  });

  it('unlocks from the lock button, leaving the frame as it is', async () => {
    const { commits, state } = await renderFrame({ aspectLocked: true, aspectRatio: 16 / 9 });
    await userEvent.keyboard('{Escape}');

    await userEvent.click(page.getByRole('button', { name: 'Unlock aspect ratio' }));

    expect(commits).toEqual([]);
    expect(state.bboxOptions).toEqual({ aspectLocked: false, aspectRatio: 1 });
  });

  it('locks the ratio the frame has without resizing it', async () => {
    const { commits, state } = await renderFrame();
    await userEvent.keyboard('{Escape}');

    await userEvent.click(page.getByRole('button', { name: 'Lock aspect ratio' }));

    expect(commits).toEqual([]);
    expect(state.bboxOptions).toEqual({ aspectLocked: true, aspectRatio: 1 });
  });
});

const DOMAIN = { height: 50, width: 100, x: 0, y: 0 };
const IDENTITY_WARP: LayerWarp = {
  domain: DOMAIN,
  mesh: null,
  preset: null,
  quad: [
    { x: 0, y: 0 },
    { x: 100, y: 0 },
    { x: 100, y: 50 },
    { x: 0, y: 50 },
  ],
};

/** An identity mesh with `n` evenly spaced patches each way. */
const uniformMesh = (n: number): NonNullable<LayerWarp['mesh']> => {
  const net = 3 * n + 1;
  const splits = Array.from({ length: n + 1 }, (_, index) => index / n);
  return {
    independent: Array.from({ length: (n + 1) ** 2 }, () => false),
    points: Array.from({ length: net * net }, (_, k) => ({
      x: (k % net) / (net - 1),
      y: Math.floor(k / net) / (net - 1),
    })),
    us: splits,
    vs: splits,
  };
};

const createModeEngine = (layer: CanvasLayerContract, mode: TransformSession['mode'], warp: LayerWarp | null) => {
  frame.document = {
    bbox: frame.bbox,
    height: 512,
    selectedLayerId: layer.id,
    stacks: stacksFrom([layer]),
    width: 512,
  } as CanvasDocumentContractV3;
  const state: Partial<CanvasInteractionState> = {
    documentEditingLocked: false,
    hasFloatingSelection: false,
    pendingTransformLayerId: null,
    transformOptions: {
      aspectLinked: true,
      fitMode: 'contain',
      referencePoint: 'center',
      resampleMode: 'bilinear',
      smoothing: false,
      warpGuides: true,
    },
    transformSession: {
      canRedo: false,
      canUndo: false,
      layerId: layer.id,
      mode,
      startTransform: layer.transform,
      transform: layer.transform,
    },
    transformWarp: warp,
    transformWarpEdit: { armedSplit: null, selection: [] },
  };
  const listeners = new Map<string, Set<() => void>>();
  const write = <K extends keyof CanvasInteractionState>(key: K, value: CanvasInteractionState[K]) => {
    state[key] = value;
    listeners.get(key)?.forEach((listener) => listener());
  };
  const set = <K extends keyof CanvasInteractionState>(key: K, value: CanvasInteractionState[K]) =>
    act(() => write(key, value));
  const transformEdit = {
    armWarpSplit: vi.fn(() => true),
    removeSelectedWarpSplits: vi.fn(() => true),
    resetWarp: vi.fn(() => true),
    setMode: vi.fn(() => true),
    setWarpGrid: vi.fn(() => true),
    setWarpPreset: vi.fn((preset: LayerWarp['preset'], _options?: { coalesceKey?: string }) => {
      write('transformWarp', { ...state.transformWarp!, preset });
      return true;
    }),
    toggleSelectedWarpAnchors: vi.fn(() => true),
  };
  const updateTransformSession = vi.fn((_transform: LayerTransform) => undefined);
  const engine = {
    document: { getDocument: () => frame.document },
    interaction: {
      get: (key: keyof CanvasInteractionState) => state[key],
      set: write,
      subscribe: (key: string, listener: () => void) => {
        const keyListeners = listeners.get(key) ?? new Set();
        keyListeners.add(listener);
        listeners.set(key, keyListeners);
        return () => keyListeners.delete(listener);
      },
    },
    layers: { applyTransform: vi.fn(), cancelTransform: vi.fn(), transformEdit, updateTransformSession },
  };
  return { engine: engine as unknown as ToolFormProps['engine'], set, state, transformEdit, updateTransformSession };
};

const renderModeForm = async (engine: ToolFormProps['engine']) => {
  const Actions = transformForm.actions!;
  const Resampling = transformForm.groups.find((group) => group.id === 'transform-resampling')!.body;
  host = document.createElement('div');
  host.style.width = '320px';
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root!.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <TransformModeSettings engine={engine} />
          <Resampling engine={engine} />
          <Actions engine={engine} />
        </ChakraProvider>
      </I18nextProvider>
    )
  );
};

const pickOption = async (combobox: string, option: string) => {
  await userEvent.click(page.getByRole('combobox', { name: combobox }));
  await userEvent.click(page.getByRole('option', { exact: true, name: option }));
};

describe('Transform modes and warp', () => {
  afterEach(() => {
    frame.document = null;
  });

  it('reflects and sets the mode, and offers only Free on a layer that cannot warp', async () => {
    const h = createModeEngine(layerContract('paint'), 'skew', IDENTITY_WARP);
    await renderModeForm(h.engine);
    const modes = page.getByRole('radiogroup', { name: 'Mode' });

    await expect.element(modes.getByRole('radio', { exact: true, name: 'Skew' })).toBeChecked();
    // The icon sits over the segment's hidden radio.
    await userEvent.click(modes.getByRole('radio', { exact: true, name: 'Warp' }), { force: true });
    expect(h.transformEdit.setMode).toHaveBeenCalledExactlyOnceWith('warp');

    await h.set('transformWarp', null);
    await expect.element(modes.getByRole('radio', { exact: true, name: 'Free' })).toBeEnabled();
    for (const name of ['Skew', 'Distort', 'Perspective', 'Warp']) {
      await expect.element(modes.getByRole('radio', { exact: true, name })).toBeDisabled();
    }
    await expect.element(modes).toHaveAccessibleDescription('Vector layers and floating selections can only use Free.');
  });

  it('shows the Warp group only in Warp mode, its grid read from the mesh and set through a reset', async () => {
    const h = createModeEngine(layerContract('paint'), 'free', { ...IDENTITY_WARP, mesh: uniformMesh(3) });
    await renderModeForm(h.engine);
    expect(page.getByRole('group', { name: 'Warp' }).query()).toBeNull();

    await h.set('transformSession', { ...h.state.transformSession!, mode: 'warp' });
    await expect.element(page.getByRole('group', { name: 'Warp' })).toBeVisible();
    await expect.element(page.getByRole('combobox', { name: 'Grid' })).toHaveTextContent('3 × 3');
    await pickOption('Grid', '5 × 5');
    expect(h.transformEdit.setWarpGrid).toHaveBeenCalledExactlyOnceWith(5, 5);

    await h.set('transformWarp', { ...IDENTITY_WARP, mesh: { ...uniformMesh(3), us: [0, 0.2, 0.7, 1] } });
    await expect.element(page.getByRole('combobox', { name: 'Grid' })).toHaveTextContent('Custom');
    await expect.element(page.getByRole('spinbutton', { name: 'Columns' })).toHaveValue('3');
  });

  it('reflects and toggles the armed split', async () => {
    const h = createModeEngine(layerContract('paint'), 'warp', IDENTITY_WARP);
    await renderModeForm(h.engine);
    await h.set('transformWarpEdit', { armedSplit: 'vertical', selection: [] });

    const vertical = page.getByRole('button', { name: 'Split vertically' });
    await expect.element(vertical).toHaveAttribute('aria-pressed', 'true');
    await expect
      .element(page.getByRole('button', { name: 'Split crosswise' }))
      .toHaveAttribute('aria-pressed', 'false');
    await userEvent.click(vertical);
    await userEvent.click(page.getByRole('button', { name: 'Split crosswise' }));
    expect(h.transformEdit.armWarpSplit.mock.calls).toEqual([[null], ['crosswise']]);
  });

  it('starts a style at the default values and keys each Bend scrub as its own step', async () => {
    const h = createModeEngine(layerContract('paint'), 'warp', IDENTITY_WARP);
    await renderModeForm(h.engine);
    await expect.element(page.getByRole('slider', { name: 'Bend' })).toBeDisabled();

    await pickOption('Style', 'Arc Lower');
    expect(h.transformEdit.setWarpPreset).toHaveBeenLastCalledWith({
      bend: 50,
      horizontal: 0,
      orientation: 'horizontal',
      style: 'arcLower',
      vertical: 0,
    });

    const slider = page.getByRole('slider', { name: 'Bend' }).element();
    const track = slider.closest<HTMLElement>('[data-scope="scrubber"]')!;
    const { left, width } = track.getBoundingClientRect();
    const fire = (target: EventTarget, type: string, fraction: number) =>
      act(() =>
        target.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, clientX: left + width * fraction }))
      );
    const scrub = async (from: number, to: number) => {
      h.transformEdit.setWarpPreset.mockClear();
      await fire(track, 'pointerdown', from);
      await fire(window, 'pointermove', (from + to) / 2);
      await fire(window, 'pointermove', to);
      await fire(window, 'pointerup', to);
      const keys = h.transformEdit.setWarpPreset.mock.calls.map(([, options]) => options?.coalesceKey);
      expect(keys.length).toBeGreaterThan(1);
      expect(new Set(keys).size).toBe(1);
      expect(keys[0]).toBeTruthy();
      return keys[0];
    };
    const first = await scrub(0.5, 0.7);
    expect(h.state.transformWarp?.preset?.bend).toBeGreaterThan(50);
    expect(await scrub(0.7, 0.8)).not.toBe(first);
  });

  const textLayer = () =>
    layerContract('text', 'raster', {
      source: {
        align: 'left',
        color: '#000000',
        content: 'Text',
        fontFamily: 'sans-serif',
        fontSize: 12,
        fontWeight: 400,
        lineHeight: 1,
        type: 'text',
      },
    });
  const [, NE, SE, SW] = IDENTITY_WARP.quad;
  const BENT: LayerWarp = { ...IDENTITY_WARP, quad: [{ x: 10, y: 0 }, NE, SE, SW] };

  it('says before Apply that a warped text layer becomes pixels, in space kept for it so Apply never moves', async () => {
    const h = createModeEngine(textLayer(), 'distort', IDENTITY_WARP);
    await renderModeForm(h.engine);
    const notice = page.getByText('Apply converts this text layer to pixels.');
    const applyTop = () =>
      page.getByRole('button', { exact: true, name: 'Apply' }).element().getBoundingClientRect().top;
    await expect.element(notice).not.toBeVisible();
    const before = applyTop();

    await h.set('transformWarp', BENT);
    await expect.element(notice).toBeVisible();
    expect(applyTop()).toBe(before);
  });

  it('offers Bilinear and Bicubic for a warped text layer, which it cannot resample unwarped', async () => {
    const h = createModeEngine(textLayer(), 'distort', IDENTITY_WARP);
    await renderModeForm(h.engine);
    const smoothing = page.getByRole('checkbox', { name: 'Smoothing' });
    await expect.element(smoothing).toBeDisabled();

    await h.set('transformWarp', BENT);
    await expect.element(smoothing).toBeEnabled();
    const mode = page.getByRole('combobox', { name: 'Resample Mode' });
    await expect.element(mode).toBeDisabled();

    await h.set('transformOptions', { ...h.state.transformOptions!, resampleMode: 'lanczos', smoothing: true });
    await expect.element(mode).toBeEnabled();
    await expect.element(mode).toHaveTextContent('Bicubic');
    await userEvent.click(mode);
    for (const name of ['Hamming', 'Lanczos']) {
      await expect.element(page.getByRole('option', { exact: true, name })).toHaveAttribute('aria-disabled', 'true');
    }
    await userEvent.click(page.getByRole('option', { exact: true, name: 'Bilinear' }));
    expect(h.state.transformOptions).toMatchObject({ resampleMode: 'bilinear', smoothing: true });
    await expect.element(mode).toHaveTextContent('Bilinear');
  });

  it.each([
    ['a raster layer with Smoothing off', layerContract('paint'), false],
    ['a control layer', layerContract('control', 'control'), true],
  ])('shows the Bilinear that Apply samples with once %s is warped', async (_, layer, smoothing) => {
    const h = createModeEngine(layer, 'distort', IDENTITY_WARP);
    await renderModeForm(h.engine);
    await h.set('transformOptions', { ...h.state.transformOptions!, resampleMode: 'lanczos', smoothing });
    const mode = page.getByRole('combobox', { name: 'Resample Mode' });
    await expect.element(mode).toHaveTextContent('Lanczos');

    await h.set('transformWarp', BENT);
    await expect.element(mode).toHaveTextContent('Bilinear');
    await expect.element(mode).toBeDisabled();
  });

  it('fits a warped layer to the generation frame by its warped bounds', async () => {
    const image = layerContract('image', 'raster', {
      source: { image: { height: 50, imageName: 'image', width: 100 }, type: 'image' },
    });
    // Local bounds of the warped layer: x −20…120, y −10…50.
    const grown: LayerWarp = {
      ...IDENTITY_WARP,
      quad: [
        { x: -20, y: -10 },
        { x: 120, y: 0 },
        { x: 100, y: 50 },
        { x: 0, y: 50 },
      ],
    };
    const h = createModeEngine(image, 'warp', grown);
    await renderModeForm(h.engine);

    await userEvent.click(page.getByRole('button', { exact: true, name: 'Fit to Frame' }));

    expect(h.updateTransformSession).toHaveBeenCalledOnce();
    const fit = h.updateTransformSession.mock.calls[0]![0];
    // Contain in the 1024 × 1024 frame at the origin: the 140 px wide warped frame spans its full width.
    expect(fit.rotation).toBe(0);
    expect(fit.x + fit.scaleX * -20).toBeCloseTo(0);
    expect(fit.x + fit.scaleX * 120).toBeCloseTo(1024);
    expect(fit.y + fit.scaleY * -10).toBeGreaterThanOrEqual(0);
    expect(fit.y + fit.scaleY * 50).toBeLessThanOrEqual(1024);
    expect(fit.scaleY).toBeCloseTo(fit.scaleX);
  });
});
