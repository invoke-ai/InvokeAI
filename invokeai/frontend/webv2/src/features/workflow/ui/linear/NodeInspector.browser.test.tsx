import type { InvocationTemplate, ProjectGraphState, WorkflowInvocationNode } from '@features/workflow/contracts';
import type { WorkflowNodeExecutionState } from '@features/workflow/ui/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';

import { ChakraProvider } from '@chakra-ui/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { workflowSelectionStore } from '@features/workflow/ui/editor/selectionStore';
import { WorkflowUiProvider } from '@features/workflow/ui/WorkflowUiContext';
import { createProjectGraph } from '@features/workflow/utility';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { NodeInspector } from './NodeInspector';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const template: InvocationTemplate = {
  category: 'test',
  classification: 'stable',
  description: '',
  inputs: {},
  nodePack: 'invokeai',
  outputType: 'test',
  outputs: {
    height: {
      description: '',
      name: 'height',
      title: 'Height',
      type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
    },
    width: {
      description: '',
      name: 'width',
      title: 'Width',
      type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
    },
  },
  tags: [],
  title: 'Resize',
  type: 'resize',
  useCache: true,
  version: '1.0.0',
};

// A holder rather than the template itself: a test swaps in a new object, which memoized tabs notice.
const templatesState = vi.hoisted(() => ({ templates: {} as Record<string, unknown> }));

templatesState.templates = { resize: template };

vi.mock('@features/workflow/react', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useInvocationTemplatesSelector: (selector: (snapshot: unknown) => unknown) =>
    selector({ error: null, status: 'loaded', templates: templatesState.templates }),
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: Record<string, string | number>) =>
      ({
        'widgets.workflow.nodeImageHistoryEntry': `Run #${values?.item} · Image ${values?.output}`,
        'widgets.workflow.findHistoryImage': `Find in Gallery: ${values?.label}`,
        'widgets.workflow.historyImageUnavailable': 'Image unavailable',
        'widgets.workflow.inspectorTabs.outputs': 'Outputs',
        'widgets.workflow.latestOutput': 'Latest output',
        'widgets.workflow.noRunRecorded': 'This node has not run in this session.',
        'widgets.workflow.runStatus.completed': 'Completed',
        'widgets.workflow.runStatus.failed': 'Failed',
        'widgets.workflow.status': 'Status',
      })[key] ?? key,
  }),
}));

const node: WorkflowInvocationNode = {
  data: {
    inputs: {},
    isIntermediate: true,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    type: 'resize',
    useCache: true,
    version: '1.0.0',
  },
  id: 'node-1',
  position: { x: 0, y: 0 },
  type: 'invocation',
};
const projectGraph: ProjectGraphState = { ...createProjectGraph('inspector-test'), nodes: [node] };
const PROJECT_ID = 'project-1';
const projectSnapshot = {
  activeWorkflow: { document: projectGraph },
  activeWorkflowId: projectGraph.id,
  galleryValues: {},
  id: PROJECT_ID,
  isWorkflowRunning: false,
  projectGraph,
  workflowValues: { inspectorTab: 'outputs' },
  workflows: [{ document: projectGraph }],
};

/** A node-execution port the test can advance between renders. */
const createExecutionPort = () => {
  const listeners = new Set<() => void>();
  let state: WorkflowNodeExecutionState | null = null;

  return {
    port: {
      get: (nodeId: string) => (nodeId === node.id ? state : null),
      // The run originates from this editor's own workflow; another copy's progress would be hidden.
      getOrigin: () => ({ projectId: PROJECT_ID, workflowId: projectGraph.id }),
      subscribe: (_nodeId: string, listener: () => void) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      subscribeOrigin: () => () => {},
    },
    set(next: WorkflowNodeExecutionState | null) {
      state = next;
      listeners.forEach((listener) => listener());
    },
  };
};

const findInGalleryMock = vi.fn();
const emptyNodeHistory: ReturnType<WorkflowUiAdapter['nodeImageHistory']['get']> = [];
const emptyHistory = { get: () => emptyNodeHistory, subscribe: () => () => {} };

const createAdapter = (nodeExecution: WorkflowUiAdapter['nodeExecution']): WorkflowUiAdapter =>
  ({
    capabilities: { getSnapshot: () => ({ canUseCache: true }), subscribe: () => () => {} },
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
    findInGallery: findInGalleryMock,
    getProjectGraph: () => projectGraph,
    nodeExecution,
    nodeImageHistory: emptyHistory,
    notifications: { error: vi.fn(), info: vi.fn(), success: vi.fn() },
    openAddModels: vi.fn(),
    performance: {
      mark: vi.fn(),
      measure: vi.fn(),
      time: <T,>(_name: string, _source: unknown, callback: () => T) => callback(),
    },
    preferences: { getSnapshot: () => ({}), subscribe: () => () => {} },
    project: { getSnapshot: () => projectSnapshot, subscribe: () => () => {} },
    widgets: { open: vi.fn(), patchValues: vi.fn() },
  }) as unknown as WorkflowUiAdapter;

const createHistoryAdapter = () => {
  const entries = [
    { imageName: 'second.jpg', invocationId: 'second', itemId: 42, sequence: 2 },
    { imageName: 'first.jpg', invocationId: 'first', itemId: 42, sequence: 1 },
  ];
  return { ...createAdapter(createExecutionPort().port), nodeImageHistory: { ...emptyHistory, get: () => entries } };
};

describe('NodeInspector outputs tab', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    workflowSelectionStore.patchSnapshot({ hoveredNodeId: null, selectedNodeIds: [node.id], selectionRequest: null });
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    await act(() => root.unmount());
    host.remove();
  });

  it('opens a chosen earlier output in the gallery and reports an unavailable image without changing the workflow', async () => {
    vi.spyOn(galleryImageUrls, 'thumbnail').mockImplementation((name) =>
      name === 'first.jpg'
        ? 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"/>'
        : 'data:image/png,unavailable'
    );
    const adapter = createHistoryAdapter();
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <WorkflowUiProvider adapter={adapter}>
            <NodeInspector projectGraph={projectGraph} />
          </WorkflowUiProvider>
        </ChakraProvider>
      )
    );
    await act(async () => {
      await vi.dynamicImportSettled();
    });
    const cards = host.querySelectorAll<HTMLButtonElement>('button[aria-label^="Find in Gallery: Run"]');
    expect(cards).toHaveLength(2);
    await act(() => cards[1]!.click());
    expect(findInGalleryMock).toHaveBeenLastCalledWith({ kind: 'image', name: 'first.jpg' });
    await vi.waitFor(() =>
      expect(
        host.querySelector('[aria-label="Find in Gallery: Run #42 · Image 2"]')?.getAttribute('aria-disabled')
      ).toBe('true')
    );
    expect(host.textContent).toContain('Image unavailable');
    expect(adapter.commands.editGraph).not.toHaveBeenCalled();
  });

  it('shows the latest run: status, each declared output value, the saved image, and the raw result', async () => {
    const execution = createExecutionPort();

    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <WorkflowUiProvider adapter={createAdapter(execution.port)}>
            <NodeInspector projectGraph={projectGraph} />
          </WorkflowUiProvider>
        </ChakraProvider>
      )
    );

    expect(host.textContent).toContain('This node has not run in this session.');
    expect(host.textContent).toContain('IntegerField');

    await act(() =>
      execution.set({
        error: null,
        latestOutput: { height: 768, type: 'image_output', width: 1024 },
        outputImageName: 'result.png',
        progress: null,
        progressMessage: null,
        status: 'completed',
      })
    );

    expect(host.textContent).not.toContain('This node has not run in this session.');
    expect(host.textContent).toContain('Completed');
    expect(host.textContent).toContain('1024');
    expect(host.textContent).toContain('768');
    expect(host.querySelector('img')?.getAttribute('src')).toContain('/images/i/result.png/thumbnail');
    await act(() => host.querySelector<HTMLButtonElement>('button[aria-label*="InGallery"]')!.click());
    expect(findInGalleryMock).toHaveBeenLastCalledWith({ kind: 'image', name: 'result.png' });
    expect(host.querySelector('[aria-label="Latest output"]')?.textContent).toContain('"type": "image_output"');

    // The store carries the previous run's result through a failure; the tab must not pass it off as this run's.
    await act(() =>
      execution.set({
        error: 'Out of memory',
        latestOutput: { height: 768, type: 'image_output', width: 1024 },
        outputImageName: 'result.png',
        progress: null,
        progressMessage: null,
        status: 'failed',
      })
    );

    expect(host.textContent).toContain('Failed — Out of memory');
    expect(host.textContent).not.toContain('1024');
    expect(host.querySelector('img')).toBeNull();
  });
});

// Module scope: an adapter built inside the describe reads as a per-render object to the JSX prop lint.
const detailsSnapshot = { ...projectSnapshot, workflowValues: { inspectorTab: 'details' } };
const baseAdapter = createAdapter(createExecutionPort().port);
const detailsAdapter = {
  ...baseAdapter,
  project: { ...baseAdapter.project, getSnapshot: () => detailsSnapshot },
} as unknown as WorkflowUiAdapter;

describe('NodeInspector details tab node updates', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    workflowSelectionStore.patchSnapshot({ hoveredNodeId: null, selectedNodeIds: [node.id], selectionRequest: null });
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    templatesState.templates = { resize: template };
  });

  const renderDetails = () =>
    act(() =>
      root.render(
        <ChakraProvider value={system}>
          <WorkflowUiProvider adapter={detailsAdapter}>
            <NodeInspector projectGraph={projectGraph} />
          </WorkflowUiProvider>
        </ChakraProvider>
      )
    );
  const updateButton = () =>
    Array.from(host.querySelectorAll('button')).find((button) => button.textContent === 'nodes.updateNodeTo');

  it('offers an in-place update for a newer same-major template and explains an incompatible one', async () => {
    await renderDetails();
    expect(updateButton()).toBeUndefined();

    const newer = { ...template, version: '1.2.0' };

    templatesState.templates = { resize: newer };
    await renderDetails();

    updateButton()!.focus();
    await act(() => updateButton()!.click());
    expect(document.activeElement?.getAttribute('role')).toBe('tab');
    expect(detailsAdapter.commands.editGraph).toHaveBeenCalledWith({
      nodeIds: [node.id],
      templates: { resize: newer },
      type: 'updateNodes',
    });

    templatesState.templates = { resize: { ...template, version: '2.0.0' } };
    await renderDetails();
    expect(updateButton()).toBeUndefined();
    expect(host.textContent).toContain('nodes.nodeVersionIncompatible');
  });
});
