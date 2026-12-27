/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type * as fonts from '@features/fonts';
import type {
  CanvasDocumentContractV3,
  CanvasLayerSourceContract,
  PreparedDocumentEdit,
} from '@workbench/canvas-engine/api';
import type * as CanvasOperationsApi from '@workbench/canvas-operations/api';
import type { CanvasOperationState, SamSessionSnapshot } from '@workbench/canvas-operations/api';
import type { FilterOperationSessionState } from '@workbench/canvas-operations/filterOperationSession';
import type { CanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import type { Project } from '@workbench/projectContracts';

import { Box, ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createDocumentModel, getDocumentLayer, getDocumentLeaves } from '@workbench/canvas-engine/api';
import {
  groupContract,
  layerContract,
  stacksFrom,
} from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { IDLE_CONTROL_DETECTION_STATUS } from '@workbench/canvas-operations/api';
import { createCanvasEngine, type CanvasEngine } from '@workbench/canvas-operations/createCanvasEngine';
import {
  createEngineRegistry,
  type EngineDeps,
  type EngineRegistry,
} from '@workbench/canvas-operations/engineRegistry';
import { attachCanvasOperations } from '@workbench/canvas-operations/operationAccess';
import { createEmptyCanvasDocument, createEmptyCanvasState } from '@workbench/canvasMigration';
import { applyCanvasProjectMutation } from '@workbench/canvasProjectMutations';
import { resetPropertyGroupCollapse } from '@workbench/widgets/canvas/tool-presentation/propertyGroupStore';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createInstance } from 'i18next';
import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider } from 'react-i18next';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const harness = vi.hoisted(() => ({
  appliesMutations: false,
  engine: null as unknown,
  listeners: new Set<() => void>(),
  project: null as Project | null,
}));

vi.mock('@features/fonts', async (importOriginal) => ({
  ...(await importOriginal<typeof fonts>()),
  fontsInfiniteQueryOptions: () => ({
    getNextPageParam: () => undefined,
    initialPageParam: 0,
    queryFn: () => Promise.resolve({ items: [], limit: 100, offset: 0, total: 0 }),
    queryKey: ['font-catalog-pane-test'],
  }),
}));
vi.mock('@workbench/WorkbenchContext', async () => {
  const { useSyncExternalStore } = await import('react');
  const subscribe = (listener: () => void) => {
    harness.listeners.add(listener);
    return () => harness.listeners.delete(listener);
  };
  const patchValues = (typeId: string, values: Record<string, unknown>) => {
    const project = harness.project!;
    const entry = Object.entries(project.widgetInstances).find(([, instance]) => instance.typeId === typeId);
    if (!entry) {
      return;
    }
    const [instanceId, instance] = entry;
    harness.project = {
      ...project,
      widgetInstances: {
        ...project.widgetInstances,
        [instanceId]: { ...instance, state: { ...instance.state, values: { ...instance.state.values, ...values } } },
      },
    };
    harness.listeners.forEach((listener) => listener());
  };
  const { applyCanvasProjectMutation } = await import('@workbench/canvasProjectMutations');
  const applyCanvas = (projectId: string, mutation: Parameters<typeof applyCanvasProjectMutation>[1]) => {
    const project = harness.project;
    if (!project || project.id !== projectId) {
      return false;
    }
    harness.project = applyCanvasProjectMutation(project, mutation);
    harness.listeners.forEach((listener) => listener());
    return harness.project.canvas !== project.canvas;
  };
  const commands = { canvas: { apply: applyCanvas }, widgets: { patchValues } };
  const queries = {
    getProject: (projectId: string) => (harness.project?.id === projectId ? harness.project : undefined),
    getSnapshot: () => ({ activeProject: harness.project! }),
  };
  return {
    useActiveProjectId: () => harness.project!.id,
    useActiveProjectSelector: (selector: (project: Project) => unknown) => {
      const project = useSyncExternalStore(subscribe, () => harness.project!);
      return selector(project);
    },
    useOptionalWorkbenchCommands: () => null,
    useWorkbenchCommands: () => commands,
    useWorkbenchQueries: () => queries,
  };
});
vi.mock('@workbench/useCanvasProjectMutationDispatch', () => ({
  useCanvasProjectMutationDispatch: () => () => true,
}));
vi.mock('@workbench/canvas-operations/react', () => ({ useCanvasEngine: () => harness.engine }));
vi.mock('@workbench/canvas-operations/api', async (importOriginal) => ({
  ...(await importOriginal<typeof CanvasOperationsApi>()),
  getCanvasEngine: () => harness.engine,
}));

import { revealLayerSection } from '@workbench/widgets/layers/revealLayerProperties';

import type { LayerEditorPaneLayout } from './editorPaneLayout';

import { ColorPane } from './ColorPane';
import { LAYER_EDITOR_PANE_DEFAULTS } from './editorPaneLayout';
import { HistoryPane } from './HistoryPane';
import { LayerEditorPanes } from './LayerEditorPanes';
import { OverviewPane } from './OverviewPane';
import { PropertiesPane } from './PropertiesPane';
import { SwatchesPane } from './SwatchesPane';
import { TransformPane } from './TransformPane';

const i18n = createInstance();
beforeAll(async () => {
  const translation = (await (await fetch('/locales/en.json')).json()) as Record<string, unknown>;
  await i18n.init({ initAsync: false, lng: 'en', resources: { en: { translation } } });
});

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const createEngineDeps = (): EngineDeps => {
  const mutationPort: CanvasProjectMutationPort = {
    commitEdit: () => undefined,
    dispatch: (mutation) => {
      if (!harness.appliesMutations || !harness.project) {
        return false;
      }
      const before = harness.project.canvas;
      harness.project = applyCanvasProjectMutation(harness.project, mutation);
      harness.listeners.forEach((listener) => listener());
      return harness.project.canvas !== before;
    },
    getCanvasState: () => harness.project?.canvas ?? createEmptyCanvasState(64, 64),
    subscribe: (listener) => {
      harness.listeners.add(listener);
      return () => harness.listeners.delete(listener);
    },
  };
  return {
    getMainModelBase: () => null,
    ensureProjectOnServer: () => Promise.resolve(),
    imageResolver: () => Promise.resolve(new Blob()),
    mutationPort,
    reportError: () => undefined,
  };
};

const filterSession = (): FilterOperationSessionState => ({
  autoProcess: true,
  draft: { settings: { high_threshold: 200, low_threshold: 100 }, type: 'canny_edge_detection' },
  error: null,
  initialFilter: null,
  layerId: 'layer-1',
  layerName: 'Portrait',
  layerType: 'raster',
  preview: null,
  status: 'ready',
});

const samSession = (patch: Partial<SamSessionSnapshot> = {}): SamSessionSnapshot => ({
  applyPolygonRefinement: false,
  autoProcess: true,
  error: null,
  hasPreview: false,
  input: { bbox: null, excludePoints: [], includePoints: [], type: 'visual' },
  invert: false,
  isolatedPreview: true,
  layerName: 'Portrait',
  layerType: 'raster',
  model: 'segment-anything-2-large',
  pointLabel: 'include',
  retrying: false,
  sourceRect: { height: 768, width: 1024, x: 0, y: 0 },
  status: 'ready',
  ...patch,
});

const createFakeOperations = () => {
  const listeners = new Set<() => void>();
  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  };
  let filter: FilterOperationSessionState | null = null;
  let sam: SamSessionSnapshot | null = null;
  let state: CanvasOperationState = { status: 'idle' };
  return {
    applySelectObjectSession: vi.fn(),
    cancelFilterOperation: vi.fn(),
    cancelSelectObjectSession: vi.fn(),
    commitFilterOperation: vi.fn(),
    getFilterSessionState: () => filter,
    getOperationState: () => state,
    getSamSessionState: () => sam,
    processFilterOperation: vi.fn(),
    processSelectObjectSession: vi.fn(() => Promise.resolve('completed' as const)),
    resetFilterOperation: vi.fn(),
    resetSelectObjectSession: vi.fn(() => 'updated' as const),
    saveSelectObjectSession: vi.fn(),
    setFilterOperationAutoProcess: vi.fn(),
    startSam: (patch: Partial<SamSessionSnapshot> = {}) => {
      sam = samSession(patch);
      state = {
        error: null,
        identity: { kind: 'select-object', layerId: 'layer-1', projectId: 'p' },
        phase: 'ready',
        status: 'active',
      };
      listeners.forEach((listener) => listener());
    },
    setSam: (patch: Partial<SamSessionSnapshot>) => {
      sam = { ...sam!, ...patch };
      listeners.forEach((listener) => listener());
    },
    updateSelectObjectSession: vi.fn(() => 'updated' as const),
    start: (running: boolean) => {
      filter = running ? filterSession() : null;
      state = running
        ? {
            error: null,
            identity: { kind: 'filter', layerId: 'layer-1', projectId: 'p' },
            phase: 'ready',
            status: 'active',
          }
        : { status: 'idle' };
      listeners.forEach((listener) => listener());
    },
    subscribeFilterSession: subscribe,
    subscribeOperation: subscribe,
    subscribeSamSession: subscribe,
    updateFilterOperation: vi.fn(),
    getControlDetectionStatus: () => IDLE_CONTROL_DETECTION_STATUS,
    subscribeControlDetectionStatus: () => () => undefined,
  };
};

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
let host: HTMLDivElement | null = null;
let root: Root | null = null;
let registry: EngineRegistry | null = null;
let engine: CanvasEngine | null = null;
let operations: ReturnType<typeof createFakeOperations> | null = null;

const settle = () =>
  act(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      })
  );

const IDENTITY = { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 };

type Selection = 'none' | 'layer' | 'group' | 'mask' | 'control' | 'shape' | 'stroked-shape' | 'gradient' | 'text';

const SHAPE_SOURCE = {
  fill: '#ff0000',
  height: 10,
  kind: 'rect',
  stroke: null,
  strokeWidth: 2,
  type: 'shape',
  width: 10,
} satisfies Extract<CanvasLayerSourceContract, { type: 'shape' }>;
const TEXT_SOURCE = {
  align: 'center',
  color: '#123456',
  content: 'Hello there\nsecond line',
  fontFamily: 'system-ui, sans-serif',
  fontSize: 72,
  fontWeight: 700,
  lineHeight: 1.5,
  type: 'text',
} satisfies Extract<CanvasLayerSourceContract, { type: 'text' }>;
const GRADIENT_SOURCE = {
  angle: 0,
  height: 10,
  kind: 'linear',
  stops: [
    { color: '#000000ff', offset: 0 },
    { color: '#ffffffff', offset: 1 },
  ],
  type: 'gradient',
  width: 10,
} satisfies Extract<CanvasLayerSourceContract, { type: 'gradient' }>;

const mount = async (
  View: typeof PropertiesPane,
  selection: Selection = 'none',
  {
    extraNodes = [],
    height = 600,
    width = 450,
  }: { extraNodes?: Parameters<typeof stacksFrom>[0]; height?: number; width?: number } = {}
) => {
  const base = { ...createInitialWorkbenchState().projects[0]!, id: 'p' };
  const nodes =
    selection === 'none'
      ? []
      : selection === 'layer'
        ? [layerContract('l0', 'raster', { name: 'Paint', transform: { ...IDENTITY, rotation: 0.5, x: 10.4 } })]
        : selection === 'shape' || selection === 'stroked-shape'
          ? [
              layerContract('l0', 'raster', {
                name: 'My Shape',
                source: selection === 'shape' ? SHAPE_SOURCE : { ...SHAPE_SOURCE, stroke: '#00ff00', strokeWidth: 4 },
              }),
            ]
          : selection === 'gradient'
            ? [layerContract('l0', 'raster', { name: 'My Gradient', source: GRADIENT_SOURCE })]
            : selection === 'text'
              ? [layerContract('l0', 'raster', { name: 'My Text', source: TEXT_SOURCE })]
              : selection === 'mask'
                ? [layerContract('m0', 'inpaint_mask', { name: 'Mask' })]
                : selection === 'control'
                  ? [layerContract('l0', 'control', { name: 'Control Layer 1' })]
                  : [groupContract('g0', [layerContract('l0', 'raster', { name: 'Paint' })], { name: 'Folder' })];
  harness.project = applyCanvasProjectMutation(base, {
    document: {
      ...createEmptyCanvasDocument(),
      selectedLayerId: selection === 'none' ? null : selection === 'mask' ? 'm0' : selection === 'group' ? 'g0' : 'l0',
      stacks: stacksFrom([...nodes, ...extraNodes]),
    },
    type: 'replaceCanvasDocument',
  });
  host = document.createElement('div');
  host.style.cssText = `width:${width}px;height:${height}px;`;
  document.body.append(host);
  root = createRoot(host);
  registry = createEngineRegistry({ gracePeriodMs: 0 });
  engine = registry.getOrCreateEngine('p', createEngineDeps(), createCanvasEngine);
  operations = createFakeOperations();
  attachCanvasOperations(engine, operations as never);
  harness.engine = engine;
  await act(() => {
    root?.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={queryClient}>
            <View />
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    );
  });
  await settle();
};

afterEach(async () => {
  harness.appliesMutations = false;
  await act(() => root?.unmount());
  host?.remove();
  registry?.releaseEngine('p');
  host = null;
  root = null;
  registry = null;
  engine = null;
  harness.engine = null;
});

/** Fires on the dial at `degrees` clockwise from 12 o'clock, outside its rim. */
const turnDial = (name: string, type: 'pointerdown' | 'pointermove' | 'pointerup', degrees: number) => {
  const dial = page.getByRole('slider', { exact: true, name }).element().parentElement!;
  const rect = dial.getBoundingClientRect();
  const radians = (degrees * Math.PI) / 180;
  return act(() =>
    (type === 'pointerdown' ? dial : window).dispatchEvent(
      new PointerEvent(type, {
        bubbles: true,
        button: 0,
        clientX: rect.left + rect.width / 2 + Math.sin(radians) * 40,
        clientY: rect.top + rect.height / 2 - Math.cos(radians) * 40,
      })
    )
  );
};

let paneHarnessLayout: LayerEditorPaneLayout = { ...LAYER_EDITOR_PANE_DEFAULTS };
const LayerEditorPanesHarness = () => {
  const [layout, setLayout] = useState(paneHarnessLayout);
  return <LayerEditorPanes layout={layout} onLayoutChange={setLayout} />;
};

describe('Properties pane', () => {
  // Collapse overrides persist in localStorage, which the browser session shares across test FILES; reset around every
  // test so no order dependence leaks in either direction.
  beforeEach(() => resetPropertyGroupCollapse());
  afterEach(() => resetPropertyGroupCollapse());

  it('shows the active tool as a grouped form and swaps it with the tool', async () => {
    await mount(PropertiesPane);
    await act(() => engine!.tools.setTool('brush'));
    await settle();
    expect(host!.textContent).toContain('Brush');
    await expect.element(page.getByRole('slider', { exact: true, name: 'Brush size' })).toBeVisible();
    await expect.element(page.getByRole('slider', { exact: true, name: 'Opacity' })).toBeVisible();
    await expect.element(page.getByRole('button', { exact: true, name: 'Brush color' })).toBeVisible();
    const dynamics = page.getByRole('button', { exact: true, name: 'Dynamics' });
    await expect.element(dynamics).toHaveAttribute('aria-expanded', 'false');
    expect(page.getByRole('checkbox', { exact: true, name: 'Pen pressure affects width' }).query()).toBeNull();
    await act(() => userEvent.click(dynamics));
    await expect.element(page.getByRole('checkbox', { exact: true, name: 'Pen pressure affects width' })).toBeVisible();
    await expect
      .element(page.getByRole('checkbox', { exact: true, name: 'Pen pressure affects opacity' }))
      .toBeVisible();

    await act(() => engine!.tools.setTool('eraser'));
    await settle();
    const eraserWidth = page.getByRole('checkbox', { exact: true, name: 'Pen pressure affects width' });
    await expect.element(eraserWidth).toBeChecked();
    expect(page.getByRole('checkbox', { exact: true, name: 'Pen pressure affects opacity' }).query()).toBeNull();
    await act(() => userEvent.click(page.getByText('Pen pressure affects width', { exact: true })));
    expect(engine!.interaction.get('eraserOptions').pressureAffectsWidth).toBe(false);
    expect(engine!.interaction.get('brushOptions').pressureAffectsWidth).toBe(true);

    await act(() => engine!.tools.setTool('view'));
    await settle();
    expect(page.getByRole('slider', { exact: true, name: 'Brush size' }).query()).toBeNull();
    expect(host!.textContent).not.toContain('Pan the canvas.');
    expect(host!.textContent).not.toContain('Hold Space');
    expect(host!.textContent).not.toContain('Tool');
    expect(host!.textContent).toContain('Layer');
  });

  it('edits only the selected shape appearance, with one undo step per gesture', async () => {
    harness.appliesMutations = true;
    await mount(PropertiesPane, 'stroked-shape');
    await act(() => engine!.tools.setTool('view'));
    const optionsBefore = engine!.interaction.get('shapeOptions');
    const colorsBefore = harness.project!.widgetInstances.canvas!.state.values;
    const layer = page.getByRole('group', { exact: true, name: 'Layer' });
    const source = () => {
      const selected = getDocumentLayer(harness.project!.canvas.document, 'l0');
      if (selected?.type !== 'raster' || selected.source.type !== 'shape') {
        throw new Error('Expected selected shape');
      }
      return selected.source;
    };
    const toggle = (name: string) =>
      act(() => layer.element().querySelector<HTMLElement>(`button[aria-label="${name}"][aria-pressed]`)!.click());

    await toggle('Fill');
    expect(source().fill).toBeNull();
    expect(engine!.history.getEntries().past).toHaveLength(1);
    const width = layer.getByRole('slider', { exact: true, name: 'Stroke width' });
    await act(async () => {
      (width.element() as HTMLElement).focus();
      await userEvent.keyboard('{ArrowRight>3/}');
    });
    expect(source().strokeWidth).toBe(7);
    expect(engine!.history.getEntries().past).toHaveLength(2);
    await act(() => engine!.history.undo());
    expect(source().strokeWidth).toBe(4);
    expect(source().fill).toBeNull();
    await toggle('Stroke');
    expect(source().stroke).toBeNull();
    await expect.element(width).toHaveAttribute('aria-disabled', 'true');
    expect(source().kind).toBe('rect');
    expect(source().width).toBe(10);
    expect(engine!.interaction.get('shapeOptions')).toBe(optionsBefore);
    expect(harness.project!.widgetInstances.canvas!.state.values).toBe(colorsBefore);

    await act(() => operations!.start(true));
    expect(layer.element().hasAttribute('inert')).toBe(true);
    await act(() => operations!.start(false));
    expect(layer.element().hasAttribute('inert')).toBe(false);
  });

  it('remembers a group collapse per user across remounts', async () => {
    await mount(PropertiesPane);
    await act(() => engine!.tools.setTool('brush'));
    await settle();
    await act(() => userEvent.click(page.getByRole('button', { exact: true, name: 'Dynamics' })));
    await expect
      .element(page.getByRole('button', { exact: true, name: 'Dynamics' }))
      .toHaveAttribute('aria-expanded', 'true');

    await act(() => root?.unmount());
    await mount(PropertiesPane);
    await act(() => engine!.tools.setTool('brush'));
    await settle();
    await expect
      .element(page.getByRole('button', { exact: true, name: 'Dynamics' }))
      .toHaveAttribute('aria-expanded', 'true');
    expect(JSON.parse(window.localStorage.getItem('invokeai:v7:webv2:tool-property-collapsed') ?? '{}')).toMatchObject({
      'paint-dynamics': false,
    });
  });

  it('puts a running operation first with Cancel, locks the tool rows in place and hands them focus over', async () => {
    await mount(PropertiesPane);
    await act(() => engine!.tools.setTool('brush'));
    await settle();
    const slider = page.getByRole('slider', { exact: true, name: 'Brush size' }).element();
    await act(() => slider.focus());
    const viewport = [...host!.querySelectorAll<HTMLElement>('*')].find(
      (element) => element.scrollHeight > element.clientHeight && getComputedStyle(element).overflowY !== 'visible'
    );
    if (viewport) {
      viewport.scrollTop = viewport.scrollHeight;
    }
    await act(() => operations!.start(true));
    await settle();
    const operationSection = host!.querySelector('[role="group"][aria-label="Operation"]')!;
    const toolSection = host!.querySelector('[role="group"][aria-label="Tool"]')!;
    expect(operationSection.compareDocumentPosition(toolSection) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const cancel = page.getByRole('button', { exact: true, name: 'Cancel' });
    await expect.element(cancel).toBeEnabled();
    await expect.element(page.getByRole('button', { exact: true, name: 'Apply' })).toBeDisabled();
    expect(document.activeElement).toBe(cancel.element());
    const hostRect = host!.getBoundingClientRect();
    const cancelRect = cancel.element().getBoundingClientRect();
    expect(cancelRect.top).toBeGreaterThanOrEqual(hostRect.top);
    expect(cancelRect.bottom).toBeLessThanOrEqual(hostRect.bottom);
    expect(host!.querySelector('[role="group"][inert]')?.getAttribute('aria-label')).toBe('Tool');
    await act(() => operations!.start(false));
    await settle();
    expect(host!.querySelector('[inert]')).toBeNull();
  });
});

describe('Select Object properties', () => {
  beforeEach(() => resetPropertyGroupCollapse());
  const startSam = async (patch: Partial<SamSessionSnapshot> = {}, width?: number) => {
    await mount(PropertiesPane, 'none', width ? { width } : undefined);
    await act(() => operations!.startSam(patch));
    await settle();
  };

  it('lays points, box and settings on pane rows and switches input type by intent', async () => {
    await startSam();

    await expect.element(page.getByRole('radiogroup', { name: 'Select by' })).toBeVisible();
    await expect.element(page.getByRole('radio', { name: 'Include 0' })).toBeChecked();
    await expect.element(page.getByText('Drag on the canvas')).toBeVisible();
    expect(page.getByRole('radiogroup', { name: 'Points' }).element().getAttribute('aria-describedby')).toBeTruthy();
    await userEvent.click(page.getByText('Settings'));
    await expect.element(page.getByRole('combobox', { name: 'Model' })).toBeVisible();
    for (const name of ['Refine edges', 'Auto-update preview', 'Show only the object']) {
      await expect.element(page.getByRole('checkbox', { name })).toBeVisible();
    }

    await userEvent.click(page.getByText('Prompt', { exact: true }));
    expect(operations!.updateSelectObjectSession).toHaveBeenCalledExactlyOnceWith({ inputType: 'prompt' });
  });

  it('finds the prompted object on Enter whatever auto-update says, and offers Find object while manual', async () => {
    await startSam({ input: { prompt: 'cat', type: 'prompt' } });
    const prompt = page.getByRole('textbox', { name: 'Prompt' });
    expect(page.getByRole('button', { name: 'Find object' }).query()).toBeNull();

    await userEvent.click(prompt);
    await userEvent.keyboard('{Enter}');
    expect(operations!.processSelectObjectSession).toHaveBeenCalledOnce();

    await act(() => operations!.setSam({ autoProcess: false }));
    await userEvent.click(page.getByRole('button', { name: 'Find object' }));
    expect(operations!.processSelectObjectSession).toHaveBeenCalledTimes(2);
  });
});

describe('Layer section reveal', () => {
  it('scrolls the Layer section below the tool settings into view', async () => {
    await mount(PropertiesPane, 'control', { height: 240 });
    await act(() => engine!.tools.setTool('brush'));
    await settle();
    const section = host!.querySelector<HTMLElement>('[data-properties-section="layer"]')!;
    const inView = () => section.getBoundingClientRect().top < host!.getBoundingClientRect().bottom;
    expect(inView()).toBe(false);

    revealLayerSection();

    await expect.poll(inView).toBe(true);
    await expect.element(page.getByRole('combobox', { exact: true, name: 'Type' })).toBeInViewport();
  });

  it('brings the start of a tall Layer section back into view after the user scrolled down within it', async () => {
    await mount(PropertiesPane, 'control', { height: 160 });
    await act(() => engine!.tools.setTool('brush'));
    await settle();
    const section = host!.querySelector<HTMLElement>('[data-properties-section="layer"]')!;
    let scroller = section.parentElement;
    while (scroller && scroller.scrollHeight <= scroller.clientHeight) {
      scroller = scroller.parentElement;
    }
    const viewTop = () => scroller!.getBoundingClientRect().top;
    const startInView = () => Math.abs(section.getBoundingClientRect().top - viewTop()) < 2;
    expect(section.getBoundingClientRect().height).toBeGreaterThan(scroller!.clientHeight);

    revealLayerSection();
    await expect.poll(startInView).toBe(true);

    scroller!.scrollTop += 80;
    expect(section.getBoundingClientRect().top).toBeLessThan(viewTop());

    revealLayerSection();
    await expect.poll(startInView).toBe(true);
    await expect.element(page.getByRole('combobox', { exact: true, name: 'Type' })).toBeInViewport();
  });
});

describe('Tool property scrubbers', () => {
  beforeEach(() => resetPropertyGroupCollapse());
  afterEach(() => resetPropertyGroupCollapse());

  const scrubber = async (name: string, section: 'Tool' | 'Layer' = 'Tool') => {
    const slider = page.getByRole('group', { exact: true, name: section }).getByRole('slider', { exact: true, name });

    await expect.element(slider).toBeInTheDocument();
    return slider.element() as HTMLElement;
  };

  const drag = async (slider: HTMLElement, from: number, ...to: number[]) => {
    const frame = slider.closest<HTMLElement>('[data-scope="scrubber"]')!;
    const { left, width } = frame.getBoundingClientRect();
    let last = from;
    const fire = (target: EventTarget, type: string, fraction: number) => {
      last = fraction;
      return act(() =>
        target.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, clientX: left + width * fraction }))
      );
    };
    const move = async (...fractions: number[]) => {
      for (const fraction of fractions) {
        await fire(window, 'pointermove', fraction);
      }
    };
    await fire(frame, 'pointerdown', from);
    await move(...to);
    return { move, release: () => fire(window, 'pointerup', last) };
  };

  const holdKey = async (slider: HTMLElement, key: string, repeats: number) => {
    for (let index = 0; index < repeats; index += 1) {
      await act(() => slider.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key, repeat: index > 0 })));
    }
    return () => act(() => slider.dispatchEvent(new KeyboardEvent('keyup', { bubbles: true, key })));
  };

  const observe = (optionsKey: 'gradientOptions' | 'shapeOptions' | 'textOptions') => {
    let live: CanvasDocumentContractV3 = harness.project!.canvas.document;
    vi.spyOn(engine!.document, 'model').mockImplementation(() =>
      createDocumentModel(live, { editRevision: 0, projectId: 'p' })
    );
    const commits: PreparedDocumentEdit[] = [];
    vi.spyOn(engine!.layers, 'commitPrepared').mockImplementation((_label, edit) => {
      commits.push(edit);
      return { status: 'committed' };
    });
    const set = vi.spyOn(engine!.interaction, 'set');
    return {
      commits,
      committedSources: () =>
        commits.map(
          (edit) => (edit.forward as { source: CanvasLayerSourceContract }).source as Record<string, unknown>
        ),
      previews: () => set.mock.calls.filter(([key]) => key === optionsKey).length,
      setLiveSource: (source: CanvasLayerSourceContract) => {
        live = applyCanvasProjectMutation(harness.project!, { id: 'l0', source, type: 'updateCanvasLayerSource' })
          .canvas.document;
      },
    };
  };

  it.each([
    ['text', 'Font size', 'textOptions'],
    ['stroked-shape', 'Stroke width', 'shapeOptions'],
  ] as const)(
    'shows draft steps and commits once per drag or held key (%s, %s)',
    async (selection, name, optionsKey) => {
      await mount(PropertiesPane, selection);
      await act(() => engine!.tools.setTool(selection === 'stroked-shape' ? 'shape' : selection));
      await settle();
      const { commits, previews } = observe(optionsKey);
      const slider = await scrubber(name, selection === 'stroked-shape' ? 'Layer' : 'Tool');

      const gesture = await drag(slider, 0.5, 0.55, 0.6);
      expect(previews()).toBe(selection === 'stroked-shape' ? 0 : 2);
      expect(commits).toHaveLength(0);
      await gesture.release();
      expect(commits).toHaveLength(1);

      const settled = previews();
      const releaseKey = await holdKey(slider, 'ArrowRight', 3);
      expect(previews() - settled).toBe(selection === 'stroked-shape' ? 0 : 3);
      expect(commits).toHaveLength(1);
      await releaseKey();
      expect(commits).toHaveLength(2);
    }
  );

  it('keeps an undone colour in the font-size commit when the undo lands mid-drag', async () => {
    await mount(PropertiesPane, 'text');
    await act(() => engine!.tools.setTool('text'));
    await settle();
    const { committedSources, setLiveSource } = observe('textOptions');

    const { release } = await drag(await scrubber('Font size'), 0.5, 0.6);
    setLiveSource({ ...TEXT_SOURCE, color: '#abcdef' });
    await release();

    const [committed] = committedSources();
    expect(committed?.color).toBe('#abcdef');
    expect(committed?.fontSize).toBeGreaterThan(TEXT_SOURCE.fontSize);
    expect(committed?.content).toBe(TEXT_SOURCE.content);
  });
});

describe('Gradient angle', () => {
  it('previews a dial drag, records one step, and leaves an equivalent stored angle alone', async () => {
    await mount(PropertiesPane, 'gradient');
    harness.appliesMutations = true;
    const source = () => {
      const layer = getDocumentLayer(engine!.document.getDocument()!, 'l0');
      return layer?.type === 'raster' && layer.source.type === 'gradient' ? layer.source : null;
    };
    await act(() => {
      harness.project = applyCanvasProjectMutation(harness.project!, {
        id: 'l0',
        source: { ...GRADIENT_SOURCE, angle: -90 },
        type: 'updateCanvasLayerSource',
      });
      harness.listeners.forEach((listener) => listener());
      engine!.tools.setTool('gradient');
    });
    await settle();
    const field = page.getByRole('spinbutton', { exact: true, name: 'Angle' });
    await expect.element(field).toHaveValue('270');
    await act(async () => {
      await userEvent.fill(field, '270');
      await userEvent.keyboard('{Enter}');
    });
    expect(source()?.angle).toBe(-90);

    await turnDial('Angle', 'pointerdown', 0);
    await turnDial('Angle', 'pointermove', 120);
    await expect.element(field).toHaveValue('30');
    expect(engine!.interaction.get('gradientOptions').angle).toBe(30);
    expect(source()?.angle).toBe(-90);
    await turnDial('Angle', 'pointerup', 120);
    expect(source()?.angle).toBe(30);
    expect(engine!.history.getEntries().past).toHaveLength(1);
  });
});

describe('Transform tool options', () => {
  const selectPixelLayer = async (width = 450) => {
    await mount(PropertiesPane, 'layer', { width });
    await act(() => {
      harness.project = applyCanvasProjectMutation(harness.project!, {
        type: 'updateCanvasLayerSource',
        id: 'l0',
        source: { type: 'paint', bitmap: { imageName: 'test.png', width: 100, height: 50 } },
      });
      harness.listeners.forEach((listener) => listener());
      engine!.tools.setTool('transform');
    });
    await settle();
  };

  it.each([450, 320])('aligns Transform geometry rows and keeps full labels at %s pixels', async (width) => {
    await selectPixelLayer(width);
    const tool = page.getByRole('group', { name: 'Tool', exact: true }).element();
    const visibleLabel = (text: string) => {
      const labels = [...tool.querySelectorAll<HTMLElement>('p')].filter(
        (element) => element.textContent === text && element.getClientRects().length > 0
      );
      expect(labels, `one visible ${text} label, without a duplicate heading`).toHaveLength(1);
      return labels[0]!;
    };
    const rows = ['Position', 'Size', 'Rotation'].map(visibleLabel);
    const resample = visibleLabel('Resample mode');
    const fields = ['X', 'W', 'Rotation'].map((name) =>
      page.getByRole('spinbutton', { exact: true, name }).element().getBoundingClientRect()
    );
    const centerY = (rect: DOMRect) => rect.top + rect.height / 2;
    fields.forEach((field, index) => {
      expect(Math.abs(field.left - fields[0]!.left)).toBeLessThan(1);
      expect(Math.abs(centerY(rows[index]!.getBoundingClientRect()) - centerY(field))).toBeLessThan(1);
    });
    const gaps = fields.slice(1).map((rect, index) => rect.top - fields[index]!.bottom);
    expect(gaps[0]).toBeGreaterThan(0);
    for (const gap of gaps) {
      expect(Math.abs(gap - gaps[0]!), 'equal space between the geometry rows').toBeLessThan(1);
    }
    expect(resample.scrollWidth).toBeLessThanOrEqual(resample.clientWidth);
    const right = tool.getBoundingClientRect().right;
    const rightEdges = [
      ...['Y', 'H'].map((name) => page.getByRole('spinbutton', { exact: true, name })),
      ...[/^Reference point/, /aspect ratio$/, /^Flip vertical$/].map((name) => page.getByRole('button', { name })),
    ].map((control) => control.element().getBoundingClientRect().right);
    for (const edge of rightEdges) {
      expect(edge).toBeLessThanOrEqual(right);
    }
  });

  it('turns the open session live from the dial, recording nothing until Apply', async () => {
    await selectPixelLayer();
    const start = engine!.interaction.get('transformSession')!.transform;
    await turnDial('Rotation', 'pointerdown', 0);
    await turnDial('Rotation', 'pointermove', 31);
    expect(engine!.interaction.get('transformSession')!.transform.rotation).toBeCloseTo((60 * Math.PI) / 180);
    await act(() => userEvent.keyboard('{Escape}'));
    expect(engine!.interaction.get('transformSession')!.transform).toEqual(start);
    expect(engine!.history.getEntries().past).toEqual([]);
  });

  it('places resampling above Position in the actual tool form and edits the active session', async () => {
    await selectPixelLayer();
    const tool = page.getByRole('group', { name: 'Tool', exact: true });
    expect(tool.element().textContent!.indexOf('Resampling')).toBeLessThan(
      tool.element().textContent!.indexOf('Position')
    );
    const smoothing = tool.getByRole('checkbox', { name: 'Smoothing' });
    const resample = tool.getByRole('combobox', { name: 'Resample mode' });
    await expect.element(smoothing).toBeEnabled();
    await expect.element(resample).toBeDisabled();
    await act(() => userEvent.click(tool.getByText('Smoothing', { exact: true })));
    await act(async () => {
      await userEvent.click(resample);
      await userEvent.click(page.getByRole('option', { name: 'Lanczos' }));
    });
    expect(engine!.interaction.get('transformOptions')).toMatchObject({ smoothing: true, resampleMode: 'lanczos' });
    await expect.element(page.getByRole('button', { exact: true, name: 'Apply' })).toBeEnabled();
    const direct = vi.spyOn(engine!.layers, 'commitPrepared');
    await act(async () => {
      await userEvent.fill(tool.getByRole('spinbutton', { exact: true, name: 'X' }), '40');
      await userEvent.keyboard('{Enter}');
    });
    expect(engine!.interaction.get('transformSession')).toMatchObject({ layerId: 'l0', transform: { x: 8, y: 0 } });
    expect(direct).not.toHaveBeenCalled();
    await act(() => userEvent.click(tool.getByRole('button', { name: 'Fit to frame', exact: true })));
    expect(engine!.interaction.get('transformSession')).toMatchObject({
      layerId: 'l0',
      transform: { rotation: 0, scaleX: 10.24, scaleY: 10.24, x: 0, y: 256 },
    });
    expect(engine!.history.getEntries().past).toEqual([]);
    await act(() => userEvent.click(page.getByRole('button', { exact: true, name: 'Cancel' })));
    expect(engine!.interaction.get('transformSession')).toBeNull();
    expect(engine!.document.getDocument()!.stacks.raster[0]).toMatchObject({ transform: { x: 10.4 } });
  });

  it('disables numeric and Fit edits while a Transform session is pending', async () => {
    await mount(PropertiesPane, 'layer');
    await act(() => {
      engine!.tools.setTool('transform');
      engine!.stores.pendingTransformLayerId.set('l0');
    });
    await settle();
    await expect.element(page.getByRole('spinbutton', { exact: true, name: 'X' })).toBeDisabled();
    await expect.element(page.getByRole('button', { exact: true, name: 'Fit to frame' })).toBeDisabled();
    await expect.element(page.getByRole('checkbox', { name: 'Smoothing' })).toBeDisabled();
    await expect.element(page.getByRole('button', { exact: true, name: 'Apply' })).toBeDisabled();
    await expect.element(page.getByRole('status')).toHaveTextContent('Waiting for the stroke to save…');
    expect(engine!.history.getEntries().past).toEqual([]);
  });

  it('disables Transform inputs while processing while leaving Cancel live', async () => {
    await selectPixelLayer();
    await act(() =>
      engine!.stores.transformSession.set({ ...engine!.interaction.get('transformSession')!, processing: true })
    );
    await expect.element(page.getByRole('spinbutton', { exact: true, name: 'X' })).toBeDisabled();
    await expect.element(page.getByRole('spinbutton', { exact: true, name: 'W' })).toBeDisabled();
    await expect.element(page.getByRole('button', { exact: true, name: 'Fit to frame' })).toBeDisabled();
    await expect.element(page.getByRole('button', { exact: true, name: 'Apply' })).toBeDisabled();
    await expect.element(page.getByRole('button', { exact: true, name: 'Cancel' })).toBeEnabled();
    await act(() => userEvent.click(page.getByRole('button', { exact: true, name: 'Cancel' })));
    expect(engine!.interaction.get('transformSession')).toBeNull();
  });

  it('fits a native shape in its tool preview and preserves its editable source on Apply', async () => {
    await mount(PropertiesPane, 'shape');
    harness.appliesMutations = true;
    await act(() => engine!.tools.setTool('transform'));
    await settle();
    await expect.element(page.getByRole('checkbox', { name: 'Smoothing' })).toBeDisabled();
    await act(async () => {
      await userEvent.click(page.getByRole('combobox', { name: 'Fit mode' }));
      await userEvent.click(page.getByRole('option', { name: 'Fill', exact: true }));
      await userEvent.click(page.getByRole('button', { name: 'Fit to frame', exact: true }));
    });
    expect(engine!.history.getEntries().past).toEqual([]);
    expect(engine!.interaction.get('transformSession')?.transform.rotation).toBe(0);
    await act(() => userEvent.click(page.getByRole('button', { exact: true, name: 'Apply' })));
    expect(engine!.document.getDocument()!.stacks.raster[0]).toMatchObject({
      source: { type: 'shape' },
      transform: { rotation: 0 },
    });
    expect(engine!.history.getEntries().past).toEqual(['Transform layer']);
  });
});

describe('Transform pane', () => {
  it('sizes by expression with the aspect link, reads X and Y at the reference point, and flips in place', async () => {
    await mount(TransformPane, 'layer');
    harness.appliesMutations = true;
    await act(() => {
      harness.project = applyCanvasProjectMutation(harness.project!, {
        type: 'updateCanvasLayerSource',
        id: 'l0',
        source: { type: 'paint', bitmap: { imageName: 'test.png', width: 100, height: 50 } },
      });
      harness.listeners.forEach((listener) => listener());
    });
    const width = page.getByRole('spinbutton', { exact: true, name: 'W' });
    const height = page.getByRole('spinbutton', { exact: true, name: 'H' });
    const x = page.getByRole('spinbutton', { exact: true, name: 'X' });
    const y = page.getByRole('spinbutton', { exact: true, name: 'Y' });
    const typeInto = (field: typeof width, text: string) =>
      act(async () => {
        await userEvent.tripleClick(field);
        await userEvent.keyboard(`${text}{Enter}`);
      });
    await expect.element(height).toHaveValue('50');
    await expect.element(x).toHaveValue('42.29');
    await expect.element(y).toHaveValue('45.91');

    await typeInto(width, '50%');
    await expect.element(width).toHaveValue('50');
    await expect.element(height).toHaveValue('25');
    await typeInto(height, '*4');
    await expect.element(height).toHaveValue('100');
    await expect.element(width).toHaveValue('200');
    const layer = () => getDocumentLayer(engine!.document.getDocument()!, 'l0')!;
    expect(layer().transform).toMatchObject({ rotation: 0.5, scaleX: 2, scaleY: 2 });
    expect(engine!.history.getEntries().past).toEqual(['Transform layer', 'Transform layer']);
    const { x: originX, y: originY } = layer().transform;
    const centre = (t: { rotation: number; scaleX: number; scaleY: number; x: number; y: number }) => ({
      x: t.x + Math.cos(t.rotation) * 50 * t.scaleX - Math.sin(t.rotation) * 25 * t.scaleY,
      y: t.y + Math.sin(t.rotation) * 50 * t.scaleX + Math.cos(t.rotation) * 25 * t.scaleY,
    });
    expect(centre(layer().transform).x).toBeCloseTo(42.2935, 3);
    expect(centre(layer().transform).y).toBeCloseTo(45.9109, 3);
    await expect.element(x).toHaveValue('42.29');
    await expect.element(y).toHaveValue('45.91');

    await act(() => userEvent.click(page.getByRole('button', { name: 'Reference point: Center' })));
    await act(() => userEvent.click(page.getByRole('radio', { name: 'Top left' })));
    await expect.element(x).toHaveValue(String(Math.round(originX * 100) / 100));
    await expect.element(y).toHaveValue(String(Math.round(originY * 100) / 100));

    await act(() => userEvent.click(page.getByRole('button', { name: 'Flip horizontal' })));
    expect(layer().transform).toMatchObject({ rotation: -0.5, scaleX: -2, scaleY: 2 });

    await act(async () => {
      await userEvent.tripleClick(width);
      const clipboardData = new DataTransfer();
      clipboardData.setData('text', '50%');
      width.element().dispatchEvent(new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData }));
    });
    await expect.element(width).toHaveValue('50');
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(width).toHaveValue('100');
  });

  it('turns the layer live from the dial about its centre, as one undo step or none', async () => {
    await mount(TransformPane, 'layer');
    harness.appliesMutations = true;
    await act(() => {
      harness.project = applyCanvasProjectMutation(harness.project!, {
        type: 'updateCanvasLayerSource',
        id: 'l0',
        source: { type: 'paint', bitmap: { imageName: 'test.png', width: 100, height: 50 } },
      });
      harness.listeners.forEach((listener) => listener());
    });
    const transform = () => getDocumentLayer(harness.project!.canvas.document, 'l0')!.transform;
    const start = transform();
    const x = page.getByRole('spinbutton', { exact: true, name: 'X' });
    await turnDial('Rotation', 'pointerdown', 0);
    await turnDial('Rotation', 'pointermove', 31);
    await settle();
    expect(transform().rotation).toBeCloseTo((60 * Math.PI) / 180);
    await expect.element(page.getByRole('spinbutton', { exact: true, name: 'Rotation' })).toHaveValue('60');
    await expect.element(x).toHaveValue('42.29');
    expect(engine!.history.getEntries().past).toEqual([]);

    await act(() => userEvent.keyboard('{Escape}'));
    await settle();
    expect(transform()).toEqual(start);
    expect(engine!.history.getEntries().past).toEqual([]);

    await turnDial('Rotation', 'pointerdown', 0);
    await turnDial('Rotation', 'pointermove', 20);
    await turnDial('Rotation', 'pointermove', 31);
    await turnDial('Rotation', 'pointerup', 31);
    await settle();
    expect(transform().rotation).toBeCloseTo((60 * Math.PI) / 180);
    expect(engine!.history.getEntries().past).toEqual(['Transform layer']);
    await act(() => engine!.history.undo());
    expect(transform()).toEqual(start);
  });

  it('keeps resampling controls in the tool options rather than layer properties', async () => {
    await mount(TransformPane, 'layer');
    expect(page.getByRole('checkbox', { name: 'Smoothing' }).query()).toBeNull();
    expect(page.getByRole('button', { name: 'Fit to frame', exact: true }).query()).toBeNull();
  });

  it('disables its fields with nothing selected and commits one patch per field for a selected layer', async () => {
    await mount(TransformPane);
    expect(host!.textContent).toContain('No layer selected');
    await expect.element(page.getByRole('spinbutton', { exact: true, name: 'X' })).toBeDisabled();

    await act(() => root?.unmount());
    host?.remove();
    registry?.releaseEngine('p');
    await mount(TransformPane, 'layer');
    const commit = vi.spyOn(engine!.layers, 'commitPrepared');
    const x = page.getByRole('spinbutton', { exact: true, name: 'X' });
    await expect.element(x).toBeEnabled();
    await expect.element(x).toHaveValue('10');
    await act(async () => {
      await userEvent.click(x);
      await userEvent.tab();
      await userEvent.tab();
    });
    expect(commit, 'focus and blur must not commit the rounded display over 10.4').not.toHaveBeenCalled();
    await act(async () => {
      await userEvent.fill(x, '40');
      await userEvent.keyboard('{Enter}');
    });
    expect(commit).toHaveBeenCalledTimes(1);
    expect(commit.mock.calls[0]?.[1]).toMatchObject({ forward: expect.anything() });
    expect(host!.textContent).toContain('Paint');
    expect(page.getByRole('button', { exact: true, name: 'Apply' }).query()).toBeNull();
  });
});

describe('Layer editor panes host', () => {
  it('preserves a running operation draft across pane tab switches', async () => {
    paneHarnessLayout = { ...LAYER_EDITOR_PANE_DEFAULTS };
    await mount(LayerEditorPanesHarness);
    await act(() => engine!.tools.setTool('brush'));
    await act(() => operations!.start(true));
    await settle();
    const draft = operations!.getFilterSessionState()!.draft;
    expect(host!.querySelector('[role="group"][aria-label="Operation"]')).not.toBeNull();

    await act(async () => {
      await userEvent.click(page.getByRole('tab', { exact: true, name: 'Overview' }));
    });
    await settle();
    await act(async () => {
      await userEvent.click(page.getByRole('tab', { exact: true, name: 'Properties' }));
    });
    await settle();

    expect(operations!.getFilterSessionState()!.draft).toBe(draft);
    expect(operations!.resetFilterOperation).not.toHaveBeenCalled();
    expect(operations!.cancelFilterOperation).not.toHaveBeenCalled();
    expect(operations!.commitFilterOperation).not.toHaveBeenCalled();
    expect(host!.querySelector('[role="group"][aria-label="Operation"]')).not.toBeNull();
    await expect.element(page.getByRole('button', { exact: true, name: 'Cancel' })).toBeEnabled();
  });

  it('collapses from the separator keyboard floor and hands focus to the expand button', async () => {
    paneHarnessLayout = { ...LAYER_EDITOR_PANE_DEFAULTS, sizePx: 140 };
    await mount(LayerEditorPanesHarness);
    const separator = host!.querySelector<HTMLElement>('[role="separator"]')!;
    await act(() => separator.focus());
    await act(() => separator.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowDown' })));
    await settle();
    const expand = page.getByRole('button', { exact: true, name: 'Expand editor panes' });
    await expect.element(expand).toBeVisible();
    expect(document.activeElement).toBe(expand.element());
  });
});

describe('Color pane', () => {
  const canvasValues = () => harness.project!.widgetInstances.canvas!.state.values as Record<string, unknown>;

  it('shows the pair on the wheel and switches the editing target', async () => {
    await mount(ColorPane);
    await expect.element(page.getByRole('slider', { exact: true, name: 'Hue' })).toBeVisible();
    const foreground = page.getByRole('button', { exact: true, name: 'Foreground color' });
    const background = page.getByRole('button', { exact: true, name: 'Background color' });
    await expect.element(foreground).toHaveAttribute('aria-pressed', 'true');
    await act(async () => {
      await userEvent.click(background);
    });
    await expect.element(background).toHaveAttribute('aria-pressed', 'true');
    await expect.element(foreground).toHaveAttribute('aria-pressed', 'false');
  });

  it('marks a picked default mask swatch as selected', async () => {
    await mount(SwatchesPane);
    const swatch = page.getByRole('button', { exact: true, name: '#f59e42' }).first();
    await act(async () => {
      await userEvent.click(swatch);
    });
    await expect.element(swatch).toHaveAttribute('aria-pressed', 'true');
  });

  it('adds the current color to the project palette and removes it by right-click', async () => {
    await mount(SwatchesPane);
    await act(async () => {
      await userEvent.click(page.getByRole('button', { exact: true, name: 'Add current color to palette' }));
    });
    expect(canvasValues().colorPalette).toEqual(['#000000']);
    const paletteSwatch = page.getByRole('button', { exact: true, name: '#000000' }).last();
    await act(() =>
      paletteSwatch.element().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }))
    );
    await settle();
    expect(canvasValues().colorPalette).toEqual([]);
  });
});

const OverviewHarness = () => (
  <Box h="260px" w="300px">
    <OverviewPane />
  </Box>
);

describe('History pane', () => {
  const steps = () =>
    [...page.getByRole('list', { name: 'Edit history' }).element().querySelectorAll('button')].map(
      (button) => button.textContent
    );

  it('jumps back to the start, and clears history only once that is confirmed', async () => {
    harness.appliesMutations = true;
    await mount(HistoryPane, 'layer');
    const bbox = harness.project!.canvas.document.bbox;
    await act(() => {
      engine!.layers.commitStructural(
        'Move frame',
        { bbox: { ...bbox, x: 8 }, type: 'setCanvasBbox' },
        {
          bbox,
          type: 'setCanvasBbox',
        }
      );
    });
    expect(steps()).toEqual(['Start', 'Move frame']);

    await act(() => userEvent.click(page.getByRole('button', { exact: true, name: 'Start' })));
    await expect.poll(() => engine!.history.getEntries().future).toEqual(['Move frame']);

    await act(() => userEvent.click(page.getByRole('button', { exact: true, name: 'Clear history' })));
    const dialog = page.getByRole('alertdialog');
    await expect.element(dialog).toBeVisible();
    expect(dialog.element().textContent).toContain('Discards the 1 undo step for this canvas.');
    await act(() => userEvent.click(dialog.getByRole('button', { exact: true, name: 'Clear history' })));
    await expect.poll(() => engine!.history.getEntries().future).toEqual([]);
    expect(steps()).toEqual(['Start']);
  });

  it('restores a canvas point, keeping the canvas it replaced as a point in its place', async () => {
    harness.appliesMutations = true;
    await mount(HistoryPane, 'layer');
    const document = {
      ...harness.project!.canvas.document,
      selectedLayerId: 'restored',
      stacks: stacksFrom([layerContract('restored', 'raster', { name: 'Restored' })]),
    };
    await act(() => {
      harness.project = {
        ...harness.project!,
        canvas: {
          ...harness.project!.canvas,
          snapshots: [
            { createdAt: new Date().toISOString(), document, id: 'a', kind: 'clear-canvas', name: 'Earlier' },
          ],
        },
      };
      harness.listeners.forEach((listener) => listener());
    });

    await act(() =>
      userEvent.click(page.getByRole('list', { name: 'Restore points' }).getByRole('button', { name: 'Restore' }))
    );
    await expect
      .poll(() => getDocumentLeaves(harness.project!.canvas.document).map((layer) => layer.id))
      .toEqual(['restored']);
    const kept = harness.project!.canvas.snapshots;
    expect(kept.map((point) => point.name)).toEqual(['Before restoring “Earlier”']);
    expect(getDocumentLeaves(kept[0]!.document).map((layer) => layer.id)).toEqual(['l0']);
  });
});

describe('Overview pane', () => {
  it('draws the document composite and pans the viewport from a click', async () => {
    await mount(OverviewHarness, 'layer');
    const pan = page.getByRole('button', { exact: true, name: 'Pan the canvas view' });
    await expect.element(pan).toBeVisible();
    const canvasWidth = await pan.element().querySelector('canvas')!.width;
    expect(canvasWidth).toBeGreaterThan(0);
    const viewport = (
      harness.engine as { viewport: { getViewport: () => { getState: () => { pan: { x: number; y: number } } } } }
    ).viewport.getViewport();
    const before = viewport.getState().pan;
    await act(async () => {
      await userEvent.click(pan);
    });
    await settle();
    const after = viewport.getState().pan;
    expect(after.x === before.x && after.y === before.y).toBe(false);
  });
});
