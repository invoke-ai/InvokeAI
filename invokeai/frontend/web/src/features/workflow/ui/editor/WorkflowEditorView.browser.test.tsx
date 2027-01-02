import type { ProjectGraphState, WorkflowInvocationNode } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';

/* eslint-disable react-perf/jsx-no-new-object-as-prop -- each test mounts a fresh editor on purpose */
import { ChakraProvider } from '@chakra-ui/react';
import { WorkflowUiProvider } from '@features/workflow/ui/WorkflowUiContext';
import { createProjectGraph, projectGraphReducer } from '@features/workflow/utility';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act, Activity } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { commands, userEvent } from 'vitest/browser';
import '@xyflow/react/dist/style.css';

import { clearWorkflowClipboard, copyNodesToClipboard } from './clipboard';
import { getWorkflowFlowInstance, requestWorkflowFitView } from './flowInstanceStore';
import { CONTENT_VISIBILITY_ZOOM } from './InvocationFlowNode';
import { WorkflowEditorView } from './WorkflowEditorView';
import { useWorkflowPngExportState } from './workflowPngExport';
import { clearWorkflowViewports, getWorkflowViewport, getWorkflowViewportKey } from './workflowViewportStore';

const templatesSnapshot = vi.hoisted(() => {
  const field = { batch: false, cardinality: 'SINGLE', name: 'IntegerField' } as const;
  const integerInput = {
    default: 0,
    description: '',
    exclusiveMaximum: null,
    exclusiveMinimum: null,
    fieldKind: 'input',
    maximum: null,
    minimum: null,
    multipleOf: null,
    options: null,
    required: false,
    type: field,
    uiChoiceLabels: null,
    uiComponent: null,
    uiHidden: false,
    uiModelBase: null,
    uiModelFormat: null,
    uiModelType: null,
    uiOrder: null,
  };

  return {
    status: 'loaded',
    templates: {
      add: {
        category: 'math',
        classification: 'stable',
        description: '',
        inputs: {
          a: { ...integerInput, input: 'any', name: 'a', title: 'A' },
          b: { ...integerInput, input: 'connection', name: 'b', title: 'B' },
        },
        nodePack: 'invokeai',
        outputType: 'integer_output',
        outputs: { value: { description: '', name: 'value', title: 'Value', type: field } },
        tags: [],
        title: 'Add',
        type: 'add',
        useCache: true,
        version: '1.0.0',
      },
    },
  };
});

vi.mock('@features/workflow/react', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureInvocationTemplatesLoaded: () => {},
  getInvocationTemplatesSnapshot: () => templatesSnapshot,
  subscribeInvocationTemplates: () => () => {},
  useInvocationTemplatesSelector: (selector: (snapshot: unknown) => unknown) => selector(templatesSnapshot),
}));

const exportMocks = vi.hoisted(() => ({ rasterize: vi.fn() }));
vi.mock('./workflowImageRaster', () => ({ rasterizeWorkflowImage: exportMocks.rasterize }));
vi.mock('@platform/browser/downloadBlob', () => ({ downloadBlob: vi.fn() }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  initAsync: false,
  lng: 'en',
  resources: { en: { translation: {} } },
});

const PROJECT_ID = 'project-1';
const INSTANCE_ID = 'workflow:center';

const addNode = (id: string, x: number, y: number): WorkflowInvocationNode => ({
  data: {
    inputs: { a: { label: '', name: 'a', value: 0 }, b: { label: '', name: 'b', value: 0 } },
    isIntermediate: true,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    type: 'add',
    useCache: true,
    version: '1.0.0',
  },
  id,
  position: { x, y },
  type: 'invocation',
});

const projectSnapshotFor = (graph: ProjectGraphState) => ({
  activeWorkflow: { document: graph },
  activeWorkflowId: graph.id,
  galleryValues: {},
  id: PROJECT_ID,
  isWorkflowRunning: false,
  projectGraph: graph,
  workflowValues: {},
  workflows: [{ document: graph }],
});

/** The editor's project port over a graph the test can replace, as switching the active workflow does. */
const createProjectStore = (graph: ProjectGraphState) => {
  let snapshot = projectSnapshotFor(graph);
  const listeners = new Set<() => void>();

  return {
    getSnapshot: () => snapshot,
    setGraph: (next: ProjectGraphState) => {
      snapshot = projectSnapshotFor(next);
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);

      return () => listeners.delete(listener);
    },
  };
};

const createAdapter = (
  project: ReturnType<typeof createProjectStore>,
  {
    nodeExecution,
    showMinimap = false,
  }: { nodeExecution?: WorkflowUiAdapter['nodeExecution']; showMinimap?: boolean } = {}
): WorkflowUiAdapter => {
  const subscribe = () => () => {};

  return {
    CommandShortcut: () => null,
    capabilities: { getSnapshot: () => ({ canUseCache: true }), subscribe },
    commands: {
      addWorkflow: vi.fn(),
      createWorkflow: vi.fn(),
      duplicateWorkflow: vi.fn(),
      editGraph: vi.fn(),
      redo: vi.fn(),
      removeWorkflow: vi.fn(),
      renameWorkflow: vi.fn(),
      selectWorkflow: vi.fn(),
      setWorkflowSource: vi.fn(),
      undo: vi.fn(),
    },
    getProjectGraph: () => project.getSnapshot().projectGraph,
    nodeExecution: nodeExecution ?? { get: () => null, getOrigin: () => null, subscribe, subscribeOrigin: subscribe },
    notifications: { error: vi.fn(), info: vi.fn(), success: vi.fn() },
    openAddModels: vi.fn(),
    performance: {
      mark: vi.fn(),
      measure: vi.fn(),
      time: <T,>(_name: string, _source: unknown, callback: () => T) => callback(),
    },
    preferences: {
      getSnapshot: () => ({
        reduceMotion: true,
        themeId: 'classic',
        workflowEdgeStyle: 'curved',
        workflowEdgesBehindNodes: false,
        workflowShowMinimap: showMinimap,
        workflowSnapToGrid: false,
        workflowValidateConnections: true,
      }),
      subscribe,
    },
    project: { getSnapshot: project.getSnapshot, subscribe: project.subscribe },
    setPreferences: vi.fn(),
    widgets: { open: vi.fn(), patchValues: vi.fn() },
  } as unknown as WorkflowUiAdapter;
};

/** The editor's registered command handlers, so a test can run a command as the palette or a hotkey would. */
const commandHandlers = new Map<string, () => void>();

const runtime = {
  commands: {
    register: ({ handler, id }: { handler: () => void; id: string }) => {
      commandHandlers.set(id, handler);
      return () => commandHandlers.delete(id);
    },
  },
  hotkeys: { register: () => () => {} },
  instanceId: INSTANCE_ID,
  region: 'center',
  typeId: 'workflow',
} as const;

const PngExportAvailability = () => {
  const { isAvailable } = useWorkflowPngExportState();
  return <output hidden data-png-export-available={String(isAvailable)} />;
};

/** Mounts the editor over the project port and returns the adapter, whose commands the test inspects. */
const renderEditor = async (
  root: Root,
  project: ReturnType<typeof createProjectStore>,
  options?: Parameters<typeof createAdapter>[1]
) => {
  const adapter = createAdapter(project, options);

  await renderEditorWith(root, adapter);

  return adapter;
};

const renderEditorWith = (root: Root, adapter: WorkflowUiAdapter, mode: 'hidden' | 'visible' = 'visible') =>
  act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={new QueryClient()}>
            <WorkflowUiProvider adapter={adapter}>
              <PngExportAvailability />
              <Activity mode={mode}>
                <WorkflowEditorView runtime={runtime} />
              </Activity>
            </WorkflowUiProvider>
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    )
  );

const boxSelectNodes = async (host: HTMLElement, firstId: string, lastId: string) => {
  await userEvent.click(host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.boxSelect"]')!);
  const pane = host.querySelector<HTMLElement>('.react-flow__pane')!;
  const paneRect = pane.getBoundingClientRect();
  const bounds = (id: string) =>
    host.querySelector<HTMLElement>(`.react-flow__node[data-id="${id}"]`)!.getBoundingClientRect();
  const first = bounds(firstId);
  const last = bounds(lastId);
  await userEvent.dragAndDrop(pane, pane, {
    sourcePosition: { x: first.left - paneRect.left - 4, y: first.top - paneRect.top - 4 },
    targetPosition: { x: last.left - paneRect.left + last.width / 2, y: last.bottom - paneRect.top + 4 },
  });
};

const getSelectedNodes = () =>
  getWorkflowFlowInstance()
    ?.getNodes()
    .filter((node) => node.selected)
    .map(({ id }) => id);

describe('WorkflowEditorView first open', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'width: 480px; height: 520px;';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    clearWorkflowViewports();
  });

  /** Opens the graph, waits for its mount fit, and counts every field input ever added to a node. */
  const openFitted = async (graph: ProjectGraphState) => {
    let addedFieldInputs = 0;
    const observer = new MutationObserver((records) => {
      for (const record of records) {
        for (const added of record.addedNodes) {
          if (added instanceof Element && added.closest('.react-flow__node')) {
            addedFieldInputs += added.matches('input') ? 1 : added.querySelectorAll('input').length;
          }
        }
      }
    });
    observer.observe(host, { childList: true, subtree: true });

    await renderEditor(root, createProjectStore(graph));

    const viewportKey = getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID);
    await expect.poll(() => getWorkflowViewport(viewportKey)).not.toBeNull();
    observer.disconnect();

    return { addedFieldInputs, zoom: getWorkflowViewport(viewportKey)!.zoom };
  };

  it('keeps PNG export unavailable while a large workflow prepares, then enables it after flow initialization', async () => {
    const frames: FrameRequestCallback[] = [];
    const frame = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => frames.push(callback));

    try {
      const graph = {
        ...createProjectGraph('large'),
        nodes: Array.from({ length: 300 }, (_, index) => addNode(`node-${index}`, index * 300, 0)),
      };
      await renderEditor(root, createProjectStore(graph));

      expect(getWorkflowFlowInstance()).toBeNull();
      expect(host.querySelector('[data-png-export-available]')?.getAttribute('data-png-export-available')).toBe(
        'false'
      );
      frame.mockRestore();
      await act(() => frames.forEach((callback) => callback(performance.now())));

      await expect.poll(getWorkflowFlowInstance).not.toBeNull();
      await expect
        .poll(() => host.querySelector('[data-png-export-available]')?.getAttribute('data-png-export-available'))
        .toBe('true');
    } finally {
      frame.mockRestore();
    }
  });

  it('never mounts field controls for a graph whose fit lands zoomed out', async () => {
    const nodes = Array.from({ length: 6 }, (_, index) => addNode(`node-${index}`, index * 600, (index % 2) * 400));
    const fitted = await openFitted({ ...createProjectGraph('wide'), nodes });

    expect(fitted.zoom).toBeLessThan(CONTENT_VISIBILITY_ZOOM);
    expect(host.querySelectorAll('.react-flow__node')).toHaveLength(6);
    expect(fitted.addedFieldInputs).toBe(0);
  });

  it('mounts field controls for a graph that fits at a readable zoom', async () => {
    const nodes = [addNode('node-a', 0, 0), addNode('node-b', 0, 220)];
    const fitted = await openFitted({ ...createProjectGraph('compact'), nodes });

    expect(fitted.zoom).toBeGreaterThanOrEqual(CONTENT_VISIBILITY_ZOOM);
    expect(host.querySelectorAll('.react-flow__node input')).toHaveLength(2);
  });

  it('fits a graph clear of the floating toolbar, so the nodes beside it take their own clicks', async () => {
    const nodes = [addNode('left', 0, 0), addNode('right', 700, 0)];
    await openFitted({ ...createProjectGraph('beside-toolbar'), nodes });
    const toolbar = host.querySelector<HTMLElement>('[role="toolbar"]')!.getBoundingClientRect();
    const left = host.querySelector<HTMLElement>('.react-flow__node[data-id="left"]')!;
    const rect = left.getBoundingClientRect();

    // The fitted graph's left column sits level with the toolbar's column.
    expect(rect.top).toBeLessThan(toolbar.bottom);
    expect(rect.left).toBeGreaterThanOrEqual(toolbar.right);
    const hit = document.elementFromPoint(rect.left + 4, rect.top + rect.height / 2);
    expect(hit !== null && left.contains(hit)).toBe(true);
  });

  it('shows the enabled minimap only once the graph has a node', async () => {
    const empty = createProjectGraph('workflow-empty');
    const project = createProjectStore(empty);
    const minimap = () => host.querySelector('.react-flow__minimap');

    await renderEditor(root, project, { showMinimap: true });
    await expect.poll(getWorkflowFlowInstance).toBeTruthy();

    expect(minimap()).toBeNull();

    await act(() => project.setGraph({ ...empty, nodes: [addNode('only', 0, 0)] }));

    await expect.poll(minimap).not.toBeNull();
  });

  it('flips the minimap preference from its command', async () => {
    const adapter = await renderEditor(root, createProjectStore(createProjectGraph('minimap-toggle')), {
      showMinimap: true,
    });

    await act(() => commandHandlers.get('workflows.toggleMinimap')!());

    expect(adapter.setPreferences).toHaveBeenCalledWith({ workflowShowMinimap: false });
  });

  it('gives the next workflow its own flow, without errors from the outgoing one', async () => {
    const workflowA = {
      ...createProjectGraph('workflow-a'),
      nodes: Array.from({ length: 12 }, (_, index) => addNode(`a-${index}`, index * 300, 0)),
    };
    const workflowB = { ...createProjectGraph('workflow-b'), nodes: [addNode('b-0', 0, 0)] };
    const project = createProjectStore(workflowA);
    const nodeIds = () => [...host.querySelectorAll('.react-flow__node')].map((node) => node.getAttribute('data-id'));

    await renderEditor(root, project);
    await expect.poll(nodeIds).toHaveLength(12);
    // The flow registers its instance on init, which can land after the nodes are in the DOM.
    await expect.poll(getWorkflowFlowInstance).toBeTruthy();
    const outgoingFlow = getWorkflowFlowInstance();

    const consoleError = vi.spyOn(console, 'error');
    const consoleWarn = vi.spyOn(console, 'warn');
    const uncaught: unknown[] = [];
    const onError = (event: ErrorEvent) => uncaught.push(event.error);
    window.addEventListener('error', onError);

    try {
      await act(() => project.setGraph(workflowB));
      await expect.poll(nodeIds).toEqual(['b-0']);
      await new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      });
    } finally {
      window.removeEventListener('error', onError);
    }

    // Unrelated act() notices from the fit's frame callbacks are not what this guards.
    const logged = [...consoleError.mock.calls, ...consoleWarn.mock.calls]
      .map((args) => String(args[0]))
      .filter((message) => !message.includes('not wrapped in act('));
    consoleError.mockRestore();
    consoleWarn.mockRestore();

    // Each workflow owns its flow store: a shared one notifies the outgoing nodes of the incoming graph while they
    // unmount, and each fails to find itself in it.
    expect(getWorkflowFlowInstance()).not.toBe(outgoingFlow);
    expect(outgoingFlow?.getNodes().map((node) => node.id)).not.toContain('b-0');
    expect(uncaught).toEqual([]);
    expect(logged).toEqual([]);
  });
});

describe('WorkflowEditorView fit selection', () => {
  let host: HTMLDivElement;
  let root: Root;
  const nodeIds = ['node-a', 'node-b', 'outside'];
  const graph = {
    ...createProjectGraph('fit-selection'),
    nodes: [addNode('node-a', 0, 0), addNode('node-b', 360, 0), addNode('outside', 1300, 0)],
  } satisfies ProjectGraphState;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'width: 480px; height: 520px;';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    clearWorkflowViewports();
  });

  const getNode = (id: string) => host.querySelector<HTMLElement>(`.react-flow__node[data-id="${id}"]`)!;
  const getFullyVisibleNodes = () => {
    const viewport = host.getBoundingClientRect();
    return nodeIds.filter((id) => {
      const node = getNode(id)?.getBoundingClientRect();
      return (
        node &&
        node.left >= viewport.left - 1 &&
        node.right <= viewport.right + 1 &&
        node.top >= viewport.top - 1 &&
        node.bottom <= viewport.bottom + 1
      );
    });
  };

  it('creates a named frame, drags its members together, and ungroups them in place', async () => {
    const project = createProjectStore(graph);
    const adapter = await renderEditor(root, project);
    vi.mocked(adapter.commands.editGraph).mockImplementation((action) =>
      project.setGraph(projectGraphReducer(project.getSnapshot().projectGraph, action))
    );
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID)))
      .not.toBeNull();
    await userEvent.click(host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.boxSelect"]')!);
    const pane = host.querySelector<HTMLElement>('.react-flow__pane')!;
    const bounds = pane.getBoundingClientRect();
    const first = getNode('node-a').getBoundingClientRect();
    const second = getNode('node-b').getBoundingClientRect();
    await userEvent.dragAndDrop(pane, pane, {
      sourcePosition: { x: first.left - bounds.left - 4, y: first.top - bounds.top - 4 },
      targetPosition: { x: second.right - bounds.left + 4, y: second.bottom - bounds.top + 4 },
    });
    await expect.poll(getSelectedNodes).toEqual(['node-a', 'node-b']);
    await userEvent.click(
      host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.groupSelectedNodes"]')!
    );
    const input = document.querySelector<HTMLInputElement>('input[name="renameValue"]')!;
    await userEvent.fill(input, 'Reference prep');
    await userEvent.keyboard('{Enter}');
    const handle = () => host.querySelector<HTMLButtonElement>('[aria-label="widgets.workflow.toolbar.moveGroup"]');
    await expect.poll(handle).not.toBeNull();
    const rect = handle()!.getBoundingClientRect();
    const start = { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    await commands.mouseDragPath(
      [start, { x: start.x + 15, y: start.y + 15 }, { x: start.x + 60, y: start.y + 30 }],
      window.innerWidth
    );
    const positions = () => project.getSnapshot().projectGraph.nodes.map((node) => node.position);
    await expect.poll(() => positions()[0]!.x).toBeGreaterThan(20);
    const moved = positions();
    expect(moved[1]!.x - moved[0]!.x).toBeCloseTo(360);
    expect(moved[1]!.y).toBeCloseTo(moved[0]!.y);
    expect(moved[2]).toEqual(graph.nodes[2]!.position);

    handle()!.focus();
    await userEvent.keyboard('{ArrowRight}');
    await expect.poll(() => positions()[0]!.x).toBeCloseTo(moved[0]!.x + 10);
    const nudged = positions();
    expect(nudged[1]!.x).toBeCloseTo(moved[1]!.x + 10);
    expect(nudged[2]).toEqual(moved[2]);

    await userEvent.click(host.querySelector<HTMLElement>('[aria-label="widgets.workflow.toolbar.ungroup"]')!);
    await expect.poll(handle).toBeNull();
    expect(positions()).toEqual(nudged);
  });

  const loopSelections = [['body'], ['item'], ['link'], ['item', 'link']].map((selected) => ({ selected }));
  it.each(loopSelections)('moves the whole loop from $selected without its consumer', async ({ selected }) => {
    const start = addNode('start', 0, 0);
    start.data.type = 'for';
    const end = addNode('end', 760, 0);
    end.data.type = 'for_return';
    const loop: ProjectGraphState = {
      ...createProjectGraph('loop'),
      nodes: [
        start,
        addNode('body', 380, 0),
        end,
        { id: 'item', type: 'connector', position: { x: 340, y: -200 }, data: { label: '' } },
        { id: 'link', type: 'connector', position: { x: 720, y: 420 }, data: { label: '' } },
        addNode('outside', 1200, 0),
      ],
      edges: [
        { id: 'iteration', type: 'default', source: 'start', sourceHandle: 'item', target: 'item', targetHandle: 'in' },
        { id: 'input', type: 'default', source: 'item', sourceHandle: 'out', target: 'body', targetHandle: 'a' },
        { id: 'output', type: 'default', source: 'body', sourceHandle: 'value', target: 'end', targetHandle: 'output' },
        {
          id: 'pair',
          type: 'default',
          source: 'start',
          sourceHandle: 'loop_linkage',
          target: 'link',
          targetHandle: 'in',
        },
        {
          id: 'return',
          type: 'default',
          source: 'link',
          sourceHandle: 'out',
          target: 'end',
          targetHandle: 'loop_linkage',
        },
        {
          id: 'consumer',
          type: 'default',
          source: 'start',
          sourceHandle: 'collection',
          target: 'outside',
          targetHandle: 'a',
        },
      ],
    };
    const project = createProjectStore(loop);
    const adapter = await renderEditor(root, project);
    vi.mocked(adapter.commands.editGraph).mockImplementation((action) =>
      project.setGraph(projectGraphReducer(project.getSnapshot().projectGraph, action))
    );
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, loop.id, INSTANCE_ID)))
      .not.toBeNull();
    for (const [index, id] of selected.entries()) {
      await userEvent.click(getNode(id), { modifiers: index === 0 ? [] : ['ControlOrMeta'] });
    }
    await expect.poll(getSelectedNodes).toEqual(selected);
    await userEvent.click(
      host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.groupSelectedNodes"]')!
    );
    await userEvent.fill(document.querySelector<HTMLInputElement>('input[name="renameValue"]')!, 'Iteration');
    await userEvent.keyboard('{Enter}');
    const frame = () => host.querySelector<HTMLElement>('[data-workflow-visual-group]');
    await expect.poll(frame).not.toBeNull();
    const outer = frame()!.getBoundingClientRect();
    const inner = host.querySelector<HTMLElement>('[data-loop-body-boundary="start"]')!.getBoundingClientRect();
    expect(outer.left).toBeLessThan(inner.left);
    expect(outer.top).toBeLessThan(inner.top);
    expect(outer.right).toBeGreaterThan(inner.right);
    expect(outer.bottom).toBeGreaterThan(inner.bottom);
    expect(outer.top).toBeLessThan(getNode('item').getBoundingClientRect().top);
    expect(outer.bottom).toBeGreaterThan(getNode('link').getBoundingClientRect().bottom);
    const handle = host.querySelector<HTMLButtonElement>('[aria-label="widgets.workflow.toolbar.moveGroup"]')!;
    handle.focus();
    await userEvent.keyboard('{ArrowRight}');
    await expect
      .poll(() => project.getSnapshot().projectGraph.nodes.map((node) => node.position.x))
      .toEqual([10, 390, 770, 350, 730, 1200]);
    await expect.poll(() => frame()!.getBoundingClientRect().left).toBeGreaterThan(outer.left);
  });

  it('keeps empty frames visible and changes membership once when a pointer drag ends', async () => {
    const a = { id: 'a', label: 'References', x: 0, y: 0, width: 420, height: 360 };
    const b = { ...a, id: 'b', label: 'Compositing', x: 650 };
    const node = { ...addNode('node-a', 50, 80), visualGroup: { id: a.id, label: a.label } };
    const project = createProjectStore({ ...createProjectGraph('drop'), nodes: [node], visualGroups: [a, b] });
    const adapter = await renderEditor(root, project);
    vi.mocked(adapter.commands.editGraph).mockImplementation((action) =>
      project.setGraph(projectGraphReducer(project.getSnapshot().projectGraph, action))
    );
    const frame = (id: string) => host.querySelector<HTMLElement>(`[data-workflow-visual-group="${id}"]`)!;
    await expect.poll(() => frame('b')).not.toBeNull();
    await act(() => getWorkflowFlowInstance()!.setViewport({ x: 0, y: 0, zoom: 1 }));
    expect(frame('b').getBoundingClientRect().left).toBeGreaterThan(host.getBoundingClientRect().right);
    await userEvent.click(host.querySelector<HTMLElement>('[aria-label="widgets.workflow.toolbar.fitView"]')!);
    await expect
      .poll(() => frame('b').getBoundingClientRect().right)
      .toBeLessThanOrEqual(host.getBoundingClientRect().right);
    const start = getNode('node-a').getBoundingClientRect();
    const from = { x: start.x + start.width / 2, y: start.top + 4 };
    const zoom = getWorkflowFlowInstance()!.getZoom();
    const to = { x: from.x + 650 * zoom, y: from.y };
    const initial = frame('a').getBoundingClientRect().toJSON();
    await commands.mouseDragPath([from, { x: from.x + 12, y: from.y }, to], window.innerWidth);
    await expect.poll(() => project.getSnapshot().projectGraph.nodes[0]?.visualGroup?.id).toBe('b');
    expect(project.getSnapshot().projectGraph.visualGroups).toEqual([a, b]);
    expect(frame('a').getBoundingClientRect().toJSON()).toEqual(initial);
    expect(
      vi
        .mocked(adapter.commands.editGraph)
        .mock.calls.filter(([action]) => action.type === 'setNodePositions' && action.fromDrag)
    ).toHaveLength(1);
  });

  it('fits a distant frame on template replacement and on the Fit view command', async () => {
    const project = createProjectStore(graph);
    await renderEditor(root, project);
    await expect.poll(getFullyVisibleNodes).toEqual(nodeIds);

    const frame = { id: 'f', label: 'Empty', x: 8000, y: 4000, width: 400, height: 300 };
    const replacement = { ...graph, nodes: [], visualGroups: [frame] };
    await act(() => {
      project.setGraph(replacement);
      requestWorkflowFitView({ projectId: PROJECT_ID, workflowId: graph.id }, replacement);
    });

    const viewport = host.getBoundingClientRect();
    const frameInView = () => {
      const rect = host.querySelector<HTMLElement>('[data-workflow-visual-group="f"]')?.getBoundingClientRect();
      return (
        rect &&
        rect.width > 0 &&
        rect.height > 0 &&
        rect.left >= viewport.left &&
        rect.top >= viewport.top &&
        rect.right <= viewport.right &&
        rect.bottom <= viewport.bottom
      );
    };
    await expect.poll(frameInView).toBe(true);

    await act(() => getWorkflowFlowInstance()!.setViewport({ x: 0, y: 0, zoom: 1 }));
    expect(frameInView()).toBe(false);
    await act(() => commandHandlers.get('workflows.fitView')!());
    await expect.poll(frameInView).toBe(true);
  });

  it('arranges nodes and their membership together, leaving the frame in place', async () => {
    const frame = { id: 'f', label: 'Far frame', x: 1400, y: 0, width: 500, height: 420 };
    const member = { ...addNode('node-b', 1450, 60), visualGroup: { id: frame.id, label: frame.label } };
    const project = createProjectStore({
      ...createProjectGraph('arrange'),
      nodes: [addNode('node-a', 0, 0), member],
      visualGroups: [frame],
    });
    const adapter = await renderEditor(root, project);
    vi.mocked(adapter.commands.editGraph).mockImplementation((action) =>
      project.setGraph(projectGraphReducer(project.getSnapshot().projectGraph, action))
    );
    await expect.poll(() => getWorkflowFlowInstance()?.getInternalNode(member.id)?.measured.width).toBeGreaterThan(0);
    await userEvent.click(host.querySelector<HTMLElement>('[aria-label="widgets.workflow.toolbar.arrangeNodes"]')!);
    const document = project.getSnapshot().projectGraph;
    expect(document.nodes[1]?.position.x).toBeLessThan(frame.x);
    expect(document.nodes[1]?.visualGroup).toBeUndefined();
    expect(document.visualGroups).toEqual([frame]);
    expect(
      vi.mocked(adapter.commands.editGraph).mock.calls.filter(([action]) => action.type === 'setNodePositions')
    ).toHaveLength(1);
  });

  it.each([
    ['the selection rectangle', ['node-a', 'node-b']],
    ['a selected node', ['node-a', 'node-b']],
    ['an unselected node', ['outside']],
  ])('fits the nodes targeted by the menu on %s without editing the graph', async (target, expectedNodes) => {
    const adapter = await renderEditor(root, createProjectStore(graph));
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID)))
      .not.toBeNull();
    expect(getFullyVisibleNodes()).toEqual(nodeIds);

    await boxSelectNodes(host, 'node-a', 'node-b');
    await expect.poll(getSelectedNodes).toEqual(['node-a', 'node-b']);

    const element =
      target === 'the selection rectangle'
        ? host.querySelector<HTMLElement>('.react-flow__nodesselection-rect')!
        : getNode(target === 'a selected node' ? 'node-a' : 'outside');
    const rect = element.getBoundingClientRect();
    await act(() =>
      element.dispatchEvent(
        new MouseEvent('contextmenu', {
          bubbles: true,
          cancelable: true,
          clientX: rect.left + 10,
          clientY: rect.top + 10,
        })
      )
    );
    const menuItem = document.querySelector<HTMLElement>('[role="menuitem"][data-value="fit-selection"]')!;
    await userEvent.click(menuItem);

    await expect.poll(getFullyVisibleNodes).toEqual(expectedNodes);
    expect(getSelectedNodes()).toEqual(['node-a', 'node-b']);
    expect(adapter.commands.editGraph).not.toHaveBeenCalled();

    await userEvent.click(host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.fitView"]')!);
    await expect.poll(getFullyVisibleNodes).toEqual(nodeIds);
  });

  it('pans on a Space-held drag that starts on a node, instead of box-selecting or moving it', async () => {
    const adapter = await renderEditor(root, createProjectStore(graph));
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID)))
      .not.toBeNull();
    await userEvent.click(host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.boxSelect"]')!);
    const node = getNode('node-a');
    const before = getWorkflowFlowInstance()!.getViewport();

    await userEvent.hover(node);
    await userEvent.keyboard('[Space>]');
    // From a point on the node: while Space is held the node lets the drag through to the pane.
    const pane = host.querySelector<HTMLElement>('.react-flow__pane')!;
    const paneRect = pane.getBoundingClientRect();
    const nodeRect = node.getBoundingClientRect();
    await userEvent.dragAndDrop(pane, pane, {
      sourcePosition: { x: nodeRect.left - paneRect.left + 8, y: nodeRect.top - paneRect.top + 8 },
      targetPosition: { x: 40, y: 400 },
    });
    await userEvent.keyboard('[/Space]');

    await expect.poll(() => getWorkflowFlowInstance()!.getViewport().y).not.toBe(before.y);
    expect(getSelectedNodes()).toEqual([]);
    expect(adapter.commands.editGraph).not.toHaveBeenCalled();
  });

  it('lets a node be dragged again when the editor was hidden while Space was held', async () => {
    const adapter = await renderEditor(root, createProjectStore(graph));
    await expect.poll(getFullyVisibleNodes).toEqual(nodeIds);
    await userEvent.hover(getNode('node-a'));
    await userEvent.keyboard('[Space>]');

    await renderEditorWith(root, adapter, 'hidden');
    await userEvent.keyboard('[/Space]');
    await renderEditorWith(root, adapter);

    const start = getNode('node-a').getBoundingClientRect();
    const from = { x: start.x + start.width / 2, y: start.top + 4 };
    await commands.mouseDragPath(
      [from, { x: from.x, y: from.y + 12 }, { x: from.x, y: from.y + 80 }],
      window.innerWidth
    );

    await expect
      .poll(() => vi.mocked(adapter.commands.editGraph).mock.calls.map(([action]) => action.type))
      .toContain('setNodePositions');
  });

  it.each(['lasso', 'eraser'])('drops a %s drag the editor was hidden in the middle of', async (tool) => {
    const adapter = await renderEditor(root, createProjectStore(graph));
    await expect.poll(getFullyVisibleNodes).toEqual(nodeIds);
    await userEvent.click(host.querySelector<HTMLElement>(`button[aria-label="widgets.workflow.toolbar.${tool}"]`)!);
    const pane = host.querySelector<HTMLElement>('.react-flow__pane')!;
    const { left, top } = pane.getBoundingClientRect();
    const firePointer = (type: string, x: number, y: number) =>
      act(() => {
        pane.dispatchEvent(new PointerEvent(type, { bubbles: true, button: 0, clientX: left + x, clientY: top + y }));
      });
    const overlays = () =>
      [...host.querySelectorAll<SVGSVGElement>('svg[aria-hidden][style*="z-index: 4"]')].map(
        ({ style }) => style.display
      );

    await firePointer('pointerdown', 20, 400);
    await firePointer('pointermove', 60, 440);
    expect(overlays()).toContain('block');

    await renderEditorWith(root, adapter, 'hidden');
    await firePointer('pointerup', 60, 440);
    await renderEditorWith(root, adapter);

    expect(overlays()).not.toContain('block');
  });

  it('fits the whole graph from the Fit view command', async () => {
    await renderEditor(root, createProjectStore(graph));
    await expect.poll(getFullyVisibleNodes).toEqual(nodeIds);
    await act(() => getWorkflowFlowInstance()!.setViewport({ x: 0, y: 0, zoom: 2 }));
    expect(getFullyVisibleNodes()).not.toEqual(nodeIds);

    await act(() => commandHandlers.get('workflows.fitView')!());

    await expect.poll(getFullyVisibleNodes).toEqual(nodeIds);
  });
});

describe('WorkflowEditorView context menus', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'width: 480px; height: 520px;';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    clearWorkflowViewports();
  });

  it('leaves a right-click inside a popover opened from a node to the browser', async () => {
    await renderEditor(root, createProjectStore({ ...createProjectGraph('portal'), nodes: [addNode('only', 0, 0)] }));
    // Row actions mount on the node's first pointer visit.
    await userEvent.hover(
      await vi.waitFor(() => {
        const element = host.querySelector<HTMLElement>('.react-flow__node[data-id="only"] [data-workflow-node-shell]');
        expect(element).not.toBeNull();
        return element!;
      })
    );
    const trigger = await vi.waitFor(() => {
      const element = host.querySelector<HTMLElement>('button[aria-label="nodes.editFieldDescription"]');
      expect(element).not.toBeNull();
      return element!;
    });
    await userEvent.click(trigger);
    const textarea = await vi.waitFor(() => {
      const element = document.querySelector<HTMLElement>('textarea[aria-label="nodes.fieldDescription"]');
      expect(element).not.toBeNull();
      return element!;
    });
    expect(host.contains(textarea)).toBe(false);

    const event = new MouseEvent('contextmenu', { bubbles: true, cancelable: true });
    await act(() => textarea.dispatchEvent(event));

    expect(event.defaultPrevented).toBe(false);
    expect(document.querySelector('[role="menu"]')).toBeNull();
  });

  it('opens no node menu over a right-click the node’s content handled, as its media does', async () => {
    await renderEditor(root, createProjectStore({ ...createProjectGraph('media'), nodes: [addNode('only', 0, 0)] }));
    const content = await vi.waitFor(() => {
      const element = host.querySelector<HTMLElement>('.react-flow__node[data-id="only"] input');
      expect(element).not.toBeNull();
      return element!;
    });
    content.addEventListener('contextmenu', (event) => event.preventDefault());

    await act(() => content.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));

    expect(document.querySelector('[role="menu"]')).toBeNull();
  });
});

describe('WorkflowEditorView paste', () => {
  let host: HTMLDivElement;
  let outside: HTMLButtonElement;
  let root: Root;
  const graph = {
    ...createProjectGraph('paste'),
    edges: [
      {
        id: 'outside-to-a',
        source: 'outside',
        sourceHandle: 'value',
        target: 'node-a',
        targetHandle: 'a',
        type: 'default',
      },
    ],
    nodes: [addNode('node-a', 0, 0), addNode('node-b', 100, 50), addNode('outside', -300, 0)],
  } satisfies ProjectGraphState;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'width: 480px; height: 520px;';
    outside = document.createElement('button');
    outside.textContent = 'Side panel control';
    document.body.append(host, outside);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    outside.remove();
    clearWorkflowViewports();
    clearWorkflowClipboard();
  });

  /** Opens the editor with nodes A and B copied, and reports the pasted node positions of the next paste. */
  const openWithCopiedNodes = async (nodeIds = ['node-a', 'node-b']) => {
    const adapter = await renderEditor(root, createProjectStore(graph));
    await expect.poll(getWorkflowFlowInstance).toBeTruthy();
    await expect.poll(() => host.querySelectorAll('.react-flow__node').length).toBe(3);
    // The mount fit moves the view once; points are read in the view it settles on.
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID)))
      .not.toBeNull();
    copyNodesToClipboard(graph, nodeIds);

    const pasted = () => {
      const action = vi
        .mocked(adapter.commands.editGraph)
        .mock.calls.map(([call]) => call)
        .find((call) => call.type === 'addGraphElements');

      return action?.type === 'addGraphElements' ? action : null;
    };

    return { pasted };
  };

  /** Moves the real pointer over an empty corner of the pane and returns where it landed. */
  const hoverPane = async (): Promise<{ x: number; y: number }> => {
    let pointer = { x: 0, y: 0 };
    const record = (event: PointerEvent) => {
      pointer = { x: event.clientX, y: event.clientY };
    };
    document.addEventListener('pointermove', record);
    await userEvent.hover(host.querySelector('.react-flow__pane')!, { position: { x: 440, y: 480 } });
    document.removeEventListener('pointermove', record);

    return pointer;
  };

  const viewCenter = () => {
    const rect = host.getBoundingClientRect();

    return getWorkflowFlowInstance()!.screenToFlowPosition({
      x: rect.left + rect.width / 2,
      y: rect.top + rect.height / 2,
    });
  };

  it("puts the group's top-left at the pointer when the editor has focus and the pointer is over it", async () => {
    const { pasted } = await openWithCopiedNodes();
    const pointer = await hoverPane();
    host.querySelector<HTMLElement>('.react-flow__node[data-id="node-a"]')!.focus();

    await act(() => commandHandlers.get('workflows.pasteSelection')!());

    const anchor = getWorkflowFlowInstance()!.screenToFlowPosition(pointer);
    expect(pasted()?.nodes.map((node) => node.position)).toEqual([
      { x: anchor.x, y: anchor.y },
      { x: anchor.x + 100, y: anchor.y + 50 },
    ]);
  });

  it('centers the group in the visible view when focus is outside the editor', async () => {
    const { pasted } = await openWithCopiedNodes();
    await hoverPane();
    outside.focus();

    await act(() => commandHandlers.get('workflows.pasteSelection')!());

    const center = viewCenter();
    expect(pasted()?.nodes.map((node) => node.position)).toEqual([
      { x: center.x - 50, y: center.y - 25 },
      { x: center.x + 50, y: center.y + 25 },
    ]);
  });

  it('centers the group when the pointer has left the editor, even with focus inside it', async () => {
    const { pasted } = await openWithCopiedNodes();
    await hoverPane();
    await userEvent.hover(outside);
    host.querySelector<HTMLElement>('.react-flow__node[data-id="node-a"]')!.focus();

    await act(() => commandHandlers.get('workflows.pasteSelection')!());

    const center = viewCenter();
    expect(pasted()?.nodes[0]?.position).toEqual({ x: center.x - 50, y: center.y - 25 });
  });

  /** Picks a context menu item the way a hand does, which also moves focus into the menu. */
  const chooseMenuItem = async (value: string) => {
    const item = await vi.waitFor(() => {
      const element = document.querySelector<HTMLElement>(`[role="menuitem"][data-value="${value}"]`);
      expect(element).not.toBeNull();
      expect(element?.getAttribute('aria-disabled')).not.toBe('true');
      return element!;
    });
    await userEvent.click(item);
  };

  /** A node menu offers no paste point of its own: the group lands centered in the view, not where it was opened. */
  const expectCenteredPaste = (pasted: () => { nodes: { position: { x: number; y: number } }[] } | null) => {
    const center = viewCenter();
    expect(pasted()?.nodes.map((node) => node.position)).toEqual([
      { x: center.x - 50, y: center.y - 25 },
      { x: center.x + 50, y: center.y + 25 },
    ]);
  };

  it('centers a paste chosen from a node’s own menu instead of anchoring it at the node', async () => {
    const { pasted } = await openWithCopiedNodes();
    const node = host.querySelector<HTMLElement>('.react-flow__node[data-id="node-b"]')!;
    const rect = node.getBoundingClientRect();

    await act(() =>
      node.dispatchEvent(
        new MouseEvent('contextmenu', {
          bubbles: true,
          cancelable: true,
          clientX: rect.left + 10,
          clientY: rect.top + 10,
        })
      )
    );
    await chooseMenuItem('paste');

    expectCenteredPaste(pasted);
  });

  it('centers a paste chosen from the selection’s menu instead of anchoring it where the menu opened', async () => {
    const { pasted } = await openWithCopiedNodes();
    const pane = host.querySelector<HTMLElement>('.react-flow__pane')!;
    const paneRect = pane.getBoundingClientRect();

    // Box-select every node, so the selection's own rectangle (and its menu) appears.
    await userEvent.click(host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.toolbar.boxSelect"]')!);
    await userEvent.dragAndDrop(pane, pane, {
      sourcePosition: { x: paneRect.width - 4, y: 4 },
      targetPosition: { x: 60, y: paneRect.height - 4 },
    });
    const selection = await vi.waitFor(() => {
      const element = host.querySelector<HTMLElement>('.react-flow__nodesselection-rect');
      expect(element).not.toBeNull();
      return element!;
    });
    const rect = selection.getBoundingClientRect();

    await act(() =>
      selection.dispatchEvent(
        new MouseEvent('contextmenu', {
          bubbles: true,
          cancelable: true,
          clientX: rect.left + 10,
          clientY: rect.top + 10,
        })
      )
    );
    await chooseMenuItem('paste');

    expectCenteredPaste(pasted);
  });

  it('anchors a paste chosen from the empty canvas menu at the point the menu was opened on', async () => {
    const { pasted } = await openWithCopiedNodes();
    const pane = host.querySelector<HTMLElement>('.react-flow__pane')!;
    const paneRect = pane.getBoundingClientRect();
    const point = { x: paneRect.left + paneRect.width - 40, y: paneRect.top + paneRect.height - 40 };

    // Read before the menu opens: focusing it can scroll the test page, which moves every client point.
    const anchor = getWorkflowFlowInstance()!.screenToFlowPosition(point);

    await act(() =>
      pane.dispatchEvent(
        new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: point.x, clientY: point.y })
      )
    );
    await chooseMenuItem('paste');

    expect(pasted()?.nodes.map((node) => node.position)).toEqual([
      { x: anchor.x, y: anchor.y },
      { x: anchor.x + 100, y: anchor.y + 50 },
    ]);
  });

  it('keeps the copied node fed by its outside source only when pasting with connections', async () => {
    const { pasted } = await openWithCopiedNodes(['node-a']);

    await act(() => commandHandlers.get('workflows.pasteSelectionWithEdges')!());

    const action = pasted();
    expect(action?.edges).toEqual([expect.objectContaining({ source: 'outside', target: action?.nodes[0]?.id })]);
  });
});

describe('WorkflowEditorView edges and minimap', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'width: 480px; height: 520px;';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    clearWorkflowViewports();
  });

  const edge = (id: string, source: string, target: string, targetHandle = 'a') => ({
    id,
    source,
    sourceHandle: 'value',
    target,
    targetHandle,
    type: 'default' as const,
  });
  // XYFlow keys connections by their handle pair, so identical endpoints would shadow the drawn edge.
  const mergedEdges = [edge('e1', 'a', 'b'), edge('e2', 'a', 'b', 'b')];
  const collapsed = (node: WorkflowInvocationNode): WorkflowInvocationNode => ({
    ...node,
    data: { ...node.data, isOpen: false },
  });
  const edgeElement = (id: string) => host.querySelector<SVGGElement>(`.react-flow__edge[data-id="${id}"]`);
  const edgeOpacity = (id: string) =>
    getComputedStyle(edgeElement(id)!.querySelector<SVGPathElement>('.react-flow__edge-path')!).opacity;
  const editor = () => host.querySelector<HTMLElement>('.react-flow')!.parentElement!;

  it('keeps a selected node’s edges at full strength and dims the rest to a quarter', async () => {
    const graph = {
      ...createProjectGraph('emphasis'),
      edges: [edge('ab', 'a', 'b'), edge('cd', 'c', 'd')],
      nodes: [addNode('a', 0, 0), addNode('b', 400, 0), addNode('c', 0, 300), addNode('d', 400, 300)],
    };
    await renderEditor(root, createProjectStore(graph));
    await expect.poll(() => edgeElement('cd')).not.toBeNull();
    const restingOpacity = edgeOpacity('cd');

    await act(() => userEvent.click(host.querySelector<HTMLElement>('.react-flow__node[data-id="a"]')!));
    await expect.poll(() => editor().hasAttribute('data-node-selected')).toBe(true);
    expect(edgeElement('ab')!.classList.contains('workflow-selected-node-edge')).toBe(true);
    await expect.poll(() => edgeOpacity('cd')).toBe('0.25');
    await expect.poll(() => edgeOpacity('ab')).toBe('1');

    await act(() =>
      userEvent.click(host.querySelector<HTMLElement>('.react-flow__pane')!, { position: { x: 460, y: 500 } })
    );
    await expect.poll(() => editor().hasAttribute('data-node-selected')).toBe(false);
    await expect.poll(() => edgeOpacity('cd')).toBe(restingOpacity);
    expect(restingOpacity).not.toBe('0.25');
  });

  it('exports edges at the same strength whether or not a node is selected in the editor', async () => {
    const graph = {
      ...createProjectGraph('emphasis-export'),
      edges: [edge('ab', 'a', 'b'), edge('cd', 'c', 'd')],
      nodes: [addNode('a', 0, 0), addNode('b', 400, 0), addNode('c', 0, 300), addNode('d', 400, 300)],
    };
    await renderEditor(root, createProjectStore(graph));
    await expect.poll(() => edgeElement('cd')).not.toBeNull();
    const exportedOpacities = async () => {
      let opacities: string[] = [];
      exportMocks.rasterize.mockReset();
      exportMocks.rasterize.mockImplementation((clone: HTMLElement) => {
        opacities = [...clone.querySelectorAll<SVGPathElement>('.react-flow__edge .react-flow__edge-path')].map(
          (path) => getComputedStyle(path).opacity
        );
        return Promise.resolve(new Blob(['png'], { type: 'image/png' }));
      });
      await act(() =>
        userEvent.click(host.querySelector<HTMLElement>('button[aria-label="widgets.workflow.exportAsPng"]')!)
      );
      await expect.poll(() => exportMocks.rasterize.mock.calls.length).toBe(1);
      await expect
        .poll(() => host.querySelector('button[aria-label="widgets.workflow.exportAsPng"]:disabled'))
        .toBeNull();
      return opacities;
    };

    const unselected = await exportedOpacities();
    expect(unselected).toHaveLength(2);
    await act(() => userEvent.click(host.querySelector<HTMLElement>('.react-flow__node[data-id="a"]')!));
    await expect.poll(() => editor().hasAttribute('data-node-selected')).toBe(true);

    expect(await exportedOpacities()).toEqual(unselected);
  });

  it('selects and deletes every edge a collapsed edge stands for, and draws them again when they return', async () => {
    const graph = {
      ...createProjectGraph('collapsed-edges'),
      edges: mergedEdges,
      nodes: [collapsed(addNode('a', 0, 0)), collapsed(addNode('b', 400, 160))],
    };
    const project = createProjectStore(graph);
    const adapter = await renderEditor(root, project);
    const drawn = () =>
      [...host.querySelectorAll('.react-flow__edge')].map((element) => element.getAttribute('data-id'));
    await expect.poll(drawn).toEqual(['e1']);
    const selectMergedEdge = async () => {
      await act(() => userEvent.click(edgeElement('e1')!.querySelector('.react-flow__edge-interaction')!));
      await expect.poll(() => edgeElement('e1')!.classList.contains('selected')).toBe(true);
    };

    // Its ends cannot be dragged: a reconnection would move one of the edges it stands for.
    expect(edgeElement('e1')!.querySelector('.react-flow__edgeupdater')).toBeNull();

    // The Delete command (palette or hotkey) and the Delete key delete the same set.
    await selectMergedEdge();
    await act(() => commandHandlers.get('workflows.deleteSelection')!());
    expect(adapter.commands.editGraph).toHaveBeenCalledWith({ edgeIds: ['e1', 'e2'], type: 'removeEdges' });
    vi.mocked(adapter.commands.editGraph).mockClear();
    // Clicking the merged line again must leave every underlying edge selected.
    await selectMergedEdge();
    await act(() => userEvent.keyboard('{Delete}'));
    expect(adapter.commands.editGraph).toHaveBeenCalledWith({ edgeIds: ['e1', 'e2'], type: 'removeEdges' });

    // Undo hands the editor the same edges again: they draw as one collapsed edge with its count.
    await act(() => project.setGraph({ ...graph, edges: [] }));
    await expect.poll(drawn).toEqual([]);
    await act(() => project.setGraph(graph));
    await expect.poll(drawn).toEqual(['e1']);
    expect(host.querySelector('[data-collapsed-edge-count]')?.getAttribute('data-collapsed-edge-count')).toBe('2');
  });

  it('selects and deletes both edges of a merged line when box-selecting its nodes', async () => {
    const graph = {
      ...createProjectGraph('collapsed-box'),
      edges: [...mergedEdges, edge('cd', 'c', 'd')],
      nodes: [
        collapsed(addNode('a', 0, 0)),
        collapsed(addNode('b', 400, 160)),
        addNode('c', 0, 320),
        addNode('d', 400, 480),
      ],
    };
    const adapter = await renderEditor(root, createProjectStore(graph));
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID)))
      .not.toBeNull();

    await expect.poll(() => edgeElement('e1')?.querySelector('[data-collapsed-edge-count="2"]')).toBeTruthy();
    expect(edgeElement('e2')).toBeNull();
    await boxSelectNodes(host, 'a', 'b');
    await expect.poll(getSelectedNodes).toEqual(['a', 'b']);
    expect(
      getWorkflowFlowInstance()
        ?.getEdges()
        .filter((edge) => edge.selected)
        .map(({ id }) => id)
    ).toEqual(['e1', 'e2']);

    await act(() => commandHandlers.get('workflows.deleteSelection')!());
    expect(adapter.commands.editGraph).toHaveBeenCalledWith({ nodeIds: ['a', 'b'], type: 'removeNodes' });
    expect(adapter.commands.editGraph).toHaveBeenCalledWith({ edgeIds: ['e1', 'e2'], type: 'removeEdges' });
  });

  it('lets only the open end of an edge from a collapsed node be dragged', async () => {
    const graph = {
      ...createProjectGraph('collapsed-to-open'),
      edges: [edge('ac', 'a', 'c')],
      nodes: [collapsed(addNode('a', 0, 0)), addNode('c', 400, 160)],
    };
    await renderEditor(root, createProjectStore(graph));
    await expect.poll(() => edgeElement('ac')).not.toBeNull();

    expect(edgeElement('ac')!.querySelector('.react-flow__edgeupdater-source')).toBeNull();
    expect(edgeElement('ac')!.querySelector('.react-flow__edgeupdater-target')).not.toBeNull();
  });

  it('tints invalid and failed nodes in the error tone and the running node in the accent tone on the minimap', async () => {
    const graph = {
      ...createProjectGraph('minimap-states'),
      nodes: [
        addNode('idle', 0, 0),
        { ...addNode('unknown', 300, 0), data: { ...addNode('unknown', 300, 0).data, type: 'not_installed' } },
        addNode('running', 0, 300),
        addNode('failed', 300, 300),
      ],
    };
    const runState = (status: 'failed' | 'running') => ({
      error: null,
      latestOutput: null,
      outputImageName: null,
      progress: null,
      progressMessage: null,
      status,
    });
    // Stable snapshots, as the real port keeps them between changes.
    const origin = { projectId: PROJECT_ID, workflowId: graph.id };
    const states: Record<string, ReturnType<typeof runState>> = {
      failed: runState('failed'),
      running: runState('running'),
    };
    const subscribe = () => () => {};
    await renderEditor(root, createProjectStore(graph), {
      nodeExecution: {
        get: (nodeId) => states[nodeId] ?? null,
        getOrigin: () => origin,
        subscribe,
        subscribeOrigin: subscribe,
      },
      showMinimap: true,
    });

    const minimapNodes = () => [...host.querySelectorAll<SVGRectElement>('.react-flow__minimap-node')];
    await expect.poll(() => minimapNodes().length).toBe(4);
    const classes = minimapNodes().map((rect) =>
      rect.classList.contains('workflow-minimap-error')
        ? 'error'
        : rect.classList.contains('workflow-minimap-running')
          ? 'running'
          : 'plain'
    );
    expect(classes).toEqual(['plain', 'error', 'running', 'error']);
    const fills = minimapNodes().map((rect) => getComputedStyle(rect).fill);
    expect(fills[1]).not.toBe(fills[0]);
    expect(fills[2]).not.toBe(fills[0]);
    expect(fills[2]).not.toBe(fills[1]);
    expect(fills[3]).toBe(fills[1]);
  });
});
