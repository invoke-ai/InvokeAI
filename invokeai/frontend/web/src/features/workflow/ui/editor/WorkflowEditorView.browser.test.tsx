import type { ProjectGraphState, WorkflowInvocationNode } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';

/* eslint-disable react-perf/jsx-no-new-object-as-prop -- each test mounts a fresh editor on purpose */
import openapi from '@api/openapi.json';
import { ChakraProvider } from '@chakra-ui/react';
import { parseOpenApiToTemplates } from '@features/workflow/data/templates';
import { WorkflowUiProvider } from '@features/workflow/ui/WorkflowUiContext';
import { buildInvocationNode, createProjectGraph, projectGraphReducer } from '@features/workflow/utility';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest';
import { commands, page, userEvent } from 'vitest/browser';
import '@xyflow/react/dist/style.css';

import { clearWorkflowClipboard, copyNodesToClipboard } from './clipboard';
import { getWorkflowFlowInstance, requestWorkflowFitView } from './flowInstanceStore';
import { CONTENT_VISIBILITY_ZOOM } from './InvocationFlowNode';
import { requestNodeSelection } from './selectionStore';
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

const { branch, branch_return } = parseOpenApiToTemplates(openapi);
Object.assign(templatesSnapshot.templates, { branch, branch_return });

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
const english = (await fetch('/locales/en.json').then((response) => response.json())) as {
  nodes: { branchAssignmentUnavailable: string };
};
void i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        nodes: {
          assignBranch: 'Assign branch',
          branchNumber: 'Branch {{number}}',
          branchTrue: '{{branch}} · True',
          branchFalse: '{{branch}} · False',
          branchOutside: 'Outside any branch',
          branchAssignmentUnavailable: english.nodes.branchAssignmentUnavailable,
        },
      },
    },
  },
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

  await act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={new QueryClient()}>
            <WorkflowUiProvider adapter={adapter}>
              <PngExportAvailability />
              <WorkflowEditorView runtime={runtime} />
            </WorkflowUiProvider>
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    )
  );

  return adapter;
};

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

  const openBranchEditor = async (duplicateLabel?: string) => {
    const entry = { ...buildInvocationNode(branch!, { x: 0, y: 0 }), id: 'entry' };
    entry.data.label = duplicateLabel ?? 'Lighting';
    const join = { ...buildInvocationNode(branch_return!, { x: 360, y: 0 }), id: 'join' };
    const graph = {
      ...createProjectGraph('branch'),
      branches: {
        ...(!duplicateLabel ? { broken: { false_members: [], return_id: 'missing', true_members: ['member'] } } : {}),
        entry: { false_members: duplicateLabel ? ['leaf'] : [], return_id: 'join', true_members: [] },
        ...(duplicateLabel ? { other: { false_members: [], return_id: 'other-join', true_members: [] } } : {}),
      },
      nodes: [
        entry,
        join,
        addNode('member', 0, 250),
        addNode('leaf', 360, 250),
        ...(duplicateLabel
          ? [
              { ...entry, id: 'other', position: { x: 0, y: 500 } },
              { ...join, id: 'other-join', position: { x: 360, y: 500 } },
            ]
          : []),
      ],
    };
    const project = createProjectStore(graph);
    const adapter = await renderEditor(root, project);
    vi.mocked(adapter.commands.editGraph).mockImplementation((action) =>
      project.setGraph(projectGraphReducer(project.getSnapshot().projectGraph, action))
    );
    await expect
      .poll(() => getWorkflowViewport(getWorkflowViewportKey(PROJECT_ID, graph.id, INSTANCE_ID)))
      .not.toBeNull();
    const member = host.querySelector<HTMLElement>('.react-flow__node[data-id="member"]')!;
    return { adapter, member, project };
  };

  const getBranchTrigger = (name = 'Assign branch') => page.getByRole('combobox', { name });

  const focusBranchTrigger = async (name?: string) => {
    await act(() => requestNodeSelection(['member']));
    await expect.poll(getSelectedNodes).toEqual(['member']);
    const trigger = getBranchTrigger(name);
    await expect.element(trigger).toBeEnabled();
    (trigger.element() as HTMLElement).focus();
    return trigger;
  };

  it.each(['Delete', 'Backspace'])('keeps the selection when %s is pressed on the branch picker', async (key) => {
    const { adapter } = await openBranchEditor();
    const trigger = await focusBranchTrigger();
    await act(() => userEvent.keyboard('{Enter}'));
    const list = page.getByRole('listbox', { name: 'Assign branch' });
    await expect.element(list).toHaveFocus();
    await act(() => userEvent.keyboard(`{${key}}`));
    expect(adapter.commands.editGraph).not.toHaveBeenCalled();
    await expect.element(list).toHaveFocus();
    await act(() => userEvent.keyboard('{Escape}'));
    await expect.element(trigger).toHaveFocus();
    await act(() => userEvent.keyboard(`{${key}}`));
    expect(getSelectedNodes()).toEqual(['member']);
    expect(adapter.commands.editGraph).not.toHaveBeenCalled();
  });

  it.each(['ArrowRight', 'Home', 'ArrowLeft', 'End'])(
    'keeps branch membership on a closed picker with %s',
    async (key) => {
      const { adapter } = await openBranchEditor();
      const trigger = await focusBranchTrigger();
      await act(() => userEvent.keyboard(`{${key}}`));
      await expect.element(trigger).toHaveAttribute('aria-expanded', 'false');
      expect(adapter.commands.editGraph).not.toHaveBeenCalled();
    }
  );

  it.each([false, true])('closes a stale branch picker on a selection change (cleared first: %s)', async (clear) => {
    await openBranchEditor();
    const trigger = await focusBranchTrigger();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(page.getByRole('listbox', { name: 'Assign branch' })).toHaveFocus();
    if (clear) {
      await act(() => requestNodeSelection([]));
      await expect.element(trigger).not.toBeInTheDocument();
    }
    await act(() => requestNodeSelection(['leaf']));
    await expect.poll(getSelectedNodes).toEqual(['leaf']);
    await expect.element(trigger).toHaveAttribute('aria-expanded', 'false');
  });

  it('offers live pairs, reassigns a surviving member by keyboard and follows the owner title', async () => {
    const { adapter, member, project } = await openBranchEditor();
    const owner = host.querySelector('.react-flow__node[data-id="entry"]')!;
    expect(owner.textContent).toContain('#2');
    member.focus();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.poll(getSelectedNodes).toEqual(['member']);
    const trigger = host.querySelector<HTMLElement>('[data-branch-assignment] [role="combobox"]')!;
    trigger.focus();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(page.getByRole('listbox')).toHaveFocus();
    expect([...document.querySelectorAll('[role="option"]')].map((option) => option.textContent)).toEqual([
      'Branch 2 · True · Lighting',
      'Branch 2 · False · Lighting',
      'Outside any branch',
    ]);
    await act(() => userEvent.keyboard('{Home}{Enter}'));
    await expect.poll(() => document.activeElement).toBe(trigger);
    await expect.poll(() => project.getSnapshot().projectGraph.branches?.entry?.true_members).toEqual(['member']);
    expect(project.getSnapshot().projectGraph.branches?.broken).toBeUndefined();
    await expect.poll(() => member.textContent).toContain('Branch 1 · True · Lighting');
    await act(() => commandHandlers.get('workflows.copySelection')!());
    expect(adapter.notifications.success).toHaveBeenCalledWith('widgets.workflow.copiedNodes');
    await act(() => adapter.commands.editGraph({ type: 'setNodeLabel', nodeId: 'entry', label: 'Sunlight' }));
    await act(async () => {
      await getWorkflowFlowInstance()!.zoomTo(CONTENT_VISIBILITY_ZOOM / 2);
    });
    expect(owner.textContent).toContain('#1');
    expect(member.textContent).toContain('Branch 1 · True · Sunlight');
    expect(host.querySelector('[data-branch-arm="true"]')?.textContent).toBe('Branch 1 · True · Sunlight');
  });

  it.each([
    {
      kind: 'duplicate custom names',
      label: 'Lighting for the active layer and its reflected foreground',
      auto: false,
    },
    { kind: 'a custom name matching a numbered branch', label: 'Branch 1', auto: true },
  ])('keeps $kind distinguishable and clickable in a narrow editor', async ({ label, auto }) => {
    const { innerWidth, innerHeight } = window;
    const fieldLabel = 'Zugehörigen Verzweigungszweig auswählen';
    onTestFinished(async () => {
      i18n.addResource('en', 'translation', 'nodes.assignBranch', 'Assign branch');
      await page.viewport(innerWidth, innerHeight);
    });
    i18n.addResource('en', 'translation', 'nodes.assignBranch', fieldLabel);
    await page.viewport(320, 560);
    host.style.width = '100%';
    const { adapter, project } = await openBranchEditor(label);
    if (auto) {
      await act(() => adapter.commands.editGraph({ type: 'setNodeLabel', nodeId: 'entry', label: '' }));
    }
    const trigger = await focusBranchTrigger(fieldLabel);
    const expectTriggerInsideEditor = () => {
      const editor = host.getBoundingClientRect();
      const bounds = trigger.element().getBoundingClientRect();
      expect(bounds.left).toBeGreaterThanOrEqual(editor.left);
      expect(bounds.right).toBeLessThanOrEqual(editor.right);
    };
    expectTriggerInsideEditor();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(page.getByRole('listbox', { name: fieldLabel })).toHaveFocus();
    const firstLabel = auto ? 'Branch 1 · False' : `Branch 1 · False · ${label}`;
    await expect.element(page.getByRole('option', { name: firstLabel, exact: true })).toBeVisible();
    const pickedLabel = `Branch 2 · False · ${label}`;
    const choice = page.getByRole('option', { name: pickedLabel, exact: true });
    await expect.element(choice).toBeVisible();
    const option = choice.element();
    const { left, right, top, bottom } = option.getBoundingClientRect();
    expect(left).toBeGreaterThanOrEqual(0);
    expect(right).toBeLessThanOrEqual(document.documentElement.clientWidth);
    expect(option.contains(document.elementFromPoint((left + right) / 2, (top + bottom) / 2))).toBe(true);
    await act(() => userEvent.click(choice));
    await expect.element(trigger).toHaveFocus();
    expectTriggerInsideEditor();
    expect(project.getSnapshot().projectGraph.branches?.entry?.false_members).toEqual(['leaf']);
    expect(project.getSnapshot().projectGraph.branches?.other?.false_members).toEqual(['member']);
    await expect.element(page.getByRole('img', { name: firstLabel, exact: true })).toHaveTextContent(firstLabel);
    await expect.element(page.getByRole('img', { name: pickedLabel, exact: true })).toHaveTextContent(pickedLabel);
    expect(host.querySelector('.react-flow__node[data-id="leaf"]')?.textContent).toContain(firstLabel);
    expect(host.querySelector('.react-flow__node[data-id="member"]')?.textContent).toContain(pickedLabel);
    await expect.element(trigger).toHaveTextContent(pickedLabel);
    const valueText = trigger.element().querySelector('[data-part="value-text"]')!;
    const identifier = document.createRange();
    identifier.setStart(valueText.firstChild!, 0);
    identifier.setEnd(valueText.firstChild!, 'Branch 2 · False'.length);
    expect(identifier.getBoundingClientRect().right).toBeLessThanOrEqual(valueText.getBoundingClientRect().right);
  });

  const openBranchPickerFromMenu = async (member: HTMLElement) => {
    member.focus();
    await act(() => userEvent.keyboard('{Shift>}{F10}{/Shift}'));
    await expect.element(page.getByRole('menu')).toHaveFocus();
    await act(() => userEvent.keyboard('a{Enter}'));
    await expect.element(page.getByRole('listbox')).toHaveFocus();
  };

  it('assigns the selection from a node’s keyboard menu and releases both members together', async () => {
    const { member, project } = await openBranchEditor();
    await boxSelectNodes(host, 'member', 'leaf');
    await expect.poll(getSelectedNodes).toEqual(['member', 'leaf']);
    const trigger = getBranchTrigger();
    expect(trigger.element().textContent).toBe('');
    await openBranchPickerFromMenu(member);
    await act(() => userEvent.keyboard('{Home}{ArrowDown}{Enter}'));
    await expect
      .poll(() => project.getSnapshot().projectGraph.branches?.entry?.false_members)
      .toEqual(['member', 'leaf']);
    await expect.element(trigger).toHaveTextContent('Branch 1 · False · Lighting');
    await act(() => userEvent.click(trigger));
    await expect
      .element(page.getByRole('option', { name: 'Branch 1 · False · Lighting' }))
      .toHaveAttribute('aria-selected', 'true');
    await act(() => userEvent.click(page.getByRole('option', { name: 'Outside any branch' })));
    await expect.poll(() => project.getSnapshot().projectGraph.branches?.entry?.false_members).toEqual([]);
    await expect.poll(() => host.querySelector('[data-branch-arm]')).toBeNull();
    await expect.element(trigger).toHaveTextContent('Outside any branch');
  });

  it('can release a broken pair’s member directly from its context menu', async () => {
    const { member, project } = await openBranchEditor();
    await openBranchPickerFromMenu(member);
    await act(() => userEvent.keyboard('{End}{Enter}'));
    await expect.poll(() => project.getSnapshot().projectGraph.branches?.broken).toBeUndefined();
  });

  it('explains why a mixed selection cannot be assigned and blocks copying a lone endpoint', async () => {
    const { adapter } = await openBranchEditor();
    await boxSelectNodes(host, 'entry', 'member');
    await expect.poll(getSelectedNodes).toEqual(['entry', 'member']);
    await expect.element(page.getByRole('combobox', { name: 'Assign branch' })).toBeDisabled();
    await expect
      .element(page.getByText(/Deselect notes, connectors, Current Image, Branch and Branch Return, loop/))
      .toBeVisible();
    await act(() => commandHandlers.get('workflows.copySelection')!());
    expect(adapter.notifications.error).toHaveBeenCalledWith('nodes.branchCopyWhole');
  });

  it('hides branch assignment for a selection with no eligible nodes', async () => {
    await openBranchEditor();
    await act(() => requestNodeSelection(['entry']));
    await expect.poll(getSelectedNodes).toEqual(['entry']);
    await expect.element(getBranchTrigger()).not.toBeInTheDocument();
    host.querySelector<HTMLElement>('.react-flow__node[data-id="entry"]')!.focus();
    await act(() => userEvent.keyboard('{Shift>}{F10}{/Shift}'));
    await expect.element(page.getByRole('menu')).toHaveFocus();
    await expect.element(page.getByRole('menuitem', { name: 'Assign branch' })).not.toBeInTheDocument();
  });

  it('outlines only measured arm members, following detached nodes, zoom and reassignment', async () => {
    const graph = {
      ...createProjectGraph('branch-outlines'),
      branches: {
        first: { false_members: [], return_id: 'end', true_members: [] },
        entry: { false_members: ['other'], return_id: 'join', true_members: ['member', 'leaf'] },
      },
      nodes: [
        addNode('first', 0, -500),
        addNode('end', 440, -500),
        addNode('entry', 0, -250),
        addNode('join', 440, -250),
        addNode('member', 0, 0),
        addNode('leaf', 0, 250),
        addNode('other', 440, 0),
      ],
    };
    const project = createProjectStore(graph);
    await renderEditor(root, project);
    const outline = (arm: string) => host.querySelector<HTMLElement>(`[aria-label="Branch 2 · ${arm}"]`);
    const bounds = (id: string) => host.querySelector(`.react-flow__node[data-id="${id}"]`)!.getBoundingClientRect();
    await expect.poll(() => host.querySelectorAll('[data-branch-arm]')).toHaveLength(2);
    const yes = outline('True')!;
    const no = outline('False')!;
    expect(yes.textContent).toBe('Branch 2 · True');
    expect(no.textContent).toBe('Branch 2 · False');
    expect(getComputedStyle(yes).pointerEvents).toBe('none');
    expect(getComputedStyle(yes).borderColor).not.toBe(getComputedStyle(no).borderColor);
    await expect.poll(getWorkflowFlowInstance).toBeTruthy();
    const flow = getWorkflowFlowInstance()!;
    await act(async () => {
      await flow.zoomTo(0.5);
    });
    expect(yes.getBoundingClientRect().top).toBeGreaterThan(bounds('entry').bottom);
    expect(yes.getBoundingClientRect().top).toBeLessThan(bounds('member').top);
    expect(yes.getBoundingClientRect().bottom).toBeGreaterThan(bounds('leaf').bottom);
    expect(yes.getBoundingClientRect().right).toBeLessThan(no.getBoundingClientRect().left);
    const caption = (box: HTMLElement) => box.firstElementChild!.getBoundingClientRect();
    const leftInset = (box: HTMLElement) => caption(box).left - box.getBoundingClientRect().left;
    const topInset = (box: HTMLElement) => box.getBoundingClientRect().top - caption(box).top;
    expect(leftInset(no)).toBeCloseTo(leftInset(yes), 0);
    expect(topInset(no)).toBeCloseTo(topInset(yes), 0);
    expect(caption(no).bottom).toBeLessThan(no.getBoundingClientRect().top);
    const label = 'Sehr lange benutzerdefinierte Verzweigungsbeschriftung '.repeat(8).trim();
    await act(() => project.setGraph(projectGraphReducer(graph, { type: 'setNodeLabel', nodeId: 'entry', label })));
    expect(no.getAttribute('aria-label')).toBe(`Branch 2 · False · ${label}`);
    expect(caption(no).right).toBeLessThanOrEqual(no.getBoundingClientRect().right);
    await act(() => project.setGraph(graph));
    await act(() => flow.updateNode('other', { position: { x: 0, y: 0 } }));
    await expect.poll(() => no.getBoundingClientRect().left).toBeCloseTo(yes.getBoundingClientRect().left, 0);
    expect(caption(no).bottom).toBeLessThanOrEqual(caption(yes).top);
    await act(() => flow.updateNode('other', { position: { x: 440, y: 0 } }));
    await expect.poll(() => topInset(no)).toBeCloseTo(topInset(yes), 0);
    await act(() => flow.updateNode('leaf', { position: { x: 900, y: 250 } }));
    await expect.poll(() => yes.getBoundingClientRect().right).toBeGreaterThan(bounds('other').right);
    expect(yes.getBoundingClientRect().right).toBeGreaterThan(bounds('leaf').right);
    await act(() =>
      project.setGraph(
        projectGraphReducer(graph, {
          arm: 'true',
          nodeIds: ['other'],
          ownerId: 'entry',
          type: 'setBranchMembership',
        })
      )
    );
    await expect.poll(() => outline('False')).toBeNull();
    expect(outline('True')!.getBoundingClientRect().right).toBeGreaterThan(bounds('other').right);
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

  it('groups a branch from one arm and moves both outlines with the frame', async () => {
    const graph = {
      ...createProjectGraph('grouped-branch'),
      branches: { entry: { false_members: ['shade'], return_id: 'join', true_members: ['light'] } },
      nodes: [
        { ...buildInvocationNode(branch!, { x: 0, y: 0 }), id: 'entry' },
        { ...buildInvocationNode(branch_return!, { x: 360, y: 0 }), id: 'join' },
        addNode('light', 0, 250),
        addNode('shade', 360, 250),
      ],
    };
    const project = createProjectStore(graph);
    const adapter = await renderEditor(root, project);
    vi.mocked(adapter.commands.editGraph).mockImplementation((action) =>
      project.setGraph(projectGraphReducer(project.getSnapshot().projectGraph, action))
    );
    const outlines = () => [...host.querySelectorAll('[data-branch-arm]')];
    await expect.poll(outlines).toHaveLength(2);
    await act(() => requestNodeSelection(['light']));
    await expect.poll(getSelectedNodes).toEqual(['light']);
    const group = page.getByRole('button', { name: 'widgets.workflow.toolbar.groupSelectedNodes' });
    await act(() => userEvent.click(group));
    await act(() => userEvent.fill(document.querySelector<HTMLInputElement>('input[name="renameValue"]')!, 'Lighting'));
    await act(() => userEvent.keyboard('{Enter}'));

    const frame = () => host.querySelector('[data-workflow-visual-group]')?.getBoundingClientRect();
    await expect.poll(frame).toBeDefined();
    const before = frame()!;
    const outlineBounds = outlines().map((outline) => outline.getBoundingClientRect());
    for (const bounds of outlineBounds) {
      expect(bounds.left).toBeGreaterThan(before.left);
      expect(bounds.top).toBeGreaterThan(before.top);
      expect(bounds.right).toBeLessThan(before.right);
      expect(bounds.bottom).toBeLessThan(before.bottom);
    }
    const handle = page.getByRole('button', { name: 'widgets.workflow.toolbar.moveGroup' });
    (handle.element() as HTMLElement).focus();
    await act(() => userEvent.keyboard('{ArrowRight}'));
    await expect
      .poll(() => project.getSnapshot().projectGraph.nodes.map((node) => node.position.x))
      .toEqual([10, 370, 10, 370]);
    const dx = frame()!.left - before.left;
    expect(dx).toBeGreaterThan(0);
    expect(
      outlines().map((outline, index) => outline.getBoundingClientRect().left - outlineBounds[index]!.left)
    ).toEqual([expect.closeTo(dx, 1), expect.closeTo(dx, 1)]);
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

  it('keeps the Branch link attached and non-interactive beside the connectable final output', async () => {
    const entry = buildInvocationNode(branch!, { x: 0, y: 0 });
    const join = buildInvocationNode(branch_return!, { x: 500, y: 0 });
    const graph = {
      ...createProjectGraph('branch-link'),
      branches: { [entry.id]: { false_members: [], return_id: join.id, true_members: [] } },
      nodes: [entry, join],
    };
    const project = createProjectStore(graph);
    await renderEditor(root, project);
    await expect.poll(getWorkflowFlowInstance).toBeTruthy();
    const flow = getWorkflowFlowInstance()!;
    await act(async () => {
      await flow.zoomTo(1);
    });
    const ports = '[data-handleid="branch_linkage"]';
    await expect.poll(() => host.querySelectorAll(ports)).toHaveLength(2);
    expect(host.querySelector(`${ports}.connectable`)).toBeNull();
    expect(host.querySelector(`[data-id="${entry.id}"] [data-handleid="value"].connectable`)).not.toBeNull();
    expect(host.querySelector(`[data-id="${join.id}"] .react-flow__handle.source`)).toBeNull();
    const path = () => host.querySelector<SVGPathElement>('.react-flow__edge-path[aria-label="nodes.branchLinkage"]');
    await expect.poll(path).not.toBeNull();
    expect(getComputedStyle(path()!).pointerEvents).toBe('none');
    expect(path()!.querySelector('title')).toBeNull();
    expect(host.querySelector('.react-flow__edge-interaction')).toBeNull();
    const before = path()!.getAttribute('d');
    await act(() => flow.updateNode(join.id, { position: { x: 540, y: 220 } }));
    await expect.poll(() => path()?.getAttribute('d')).not.toBe(before);
    await act(async () => {
      await flow.zoomTo(CONTENT_VISIBILITY_ZOOM / 2);
    });
    expect(host.querySelector(`${ports}.connectable`)).toBeNull();
    expect(host.querySelector('[data-handleid="selected"]')).toBeNull();
    expect(host.querySelector(`[data-id="${join.id}"] .react-flow__handle.source`)).toBeNull();
    expect(path()).not.toBeNull();
    await act(() => project.setGraph({ ...graph, nodes: [entry, collapsed(join)] }));
    const returnNode = host.querySelector<HTMLElement>(`.react-flow__node[data-id="${join.id}"]`)!;
    await expect.poll(() => returnNode.querySelector('[data-collapsed-port="left"]')).not.toBeNull();
    expect(returnNode.querySelector('[data-collapsed-port="right"]')).toBeNull();
  });

  it('exports arm outlines, the structural link and full-strength edges regardless of selection', async () => {
    const entry = buildInvocationNode(branch!, { x: 0, y: -260 });
    const join = buildInvocationNode(branch_return!, { x: 400, y: -260 });
    const graph = {
      ...createProjectGraph('emphasis-export'),
      branches: { [entry.id]: { false_members: ['d'], return_id: join.id, true_members: ['b'] } },
      edges: [edge('ab', 'a', 'b'), edge('cd', 'c', 'd')],
      nodes: [entry, join, addNode('a', 0, 0), addNode('b', 400, 0), addNode('c', 0, 300), addNode('d', 400, 300)],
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
      const clone = exportMocks.rasterize.mock.calls[0]![0] as HTMLElement;
      expect(clone.querySelector('.react-flow__edge-path[aria-label="nodes.branchLinkage"]')).not.toBeNull();
      expect([...clone.querySelectorAll('[data-branch-arm]')].map((box) => box.textContent)).toEqual([
        'Branch 1 · True',
        'Branch 1 · False',
      ]);
      await expect
        .poll(() => host.querySelector('button[aria-label="widgets.workflow.exportAsPng"]:disabled'))
        .toBeNull();
      return opacities;
    };

    const unselected = await exportedOpacities();
    expect(unselected).toHaveLength(3);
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
