import type { InvocationTemplatesSnapshot } from '@features/workflow/react';

import { useMountEffect } from '@platform/react/useMountEffect';
import { ReactFlowProvider, useStoreApi, type Node, type Rect } from '@xyflow/react';
/* eslint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-array-as-prop -- test injects stable fakes into the runtime */
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { requestWorkflowFitView, workflowFitViewRequestStore, type WorkflowFlowInstance } from './flowInstanceStore';
import { UNMEASURED_WORKFLOW_NODE_SIZE } from './performanceConstants';
import { revealWorkflowNode, workflowSelectionStore } from './selectionStore';
import { WorkflowSelectionRequestRuntime } from './WorkflowSelectionRequestRuntime';

const templates = vi.hoisted(() => ({
  catalog: {} as Record<string, unknown>,
  listeners: new Set<() => void>(),
  status: 'loaded' as InvocationTemplatesSnapshot['status'],
}));

vi.mock('@features/workflow/react', () => ({
  getInvocationTemplatesSnapshot: () => ({ error: null, status: templates.status, templates: templates.catalog }),
  subscribeInvocationTemplates: (listener: () => void) => {
    templates.listeners.add(listener);
    return () => templates.listeners.delete(listener);
  },
}));

// The fits' padding is the editor view's concern; here a fit is the bounds it was asked for.
vi.mock('./fitWorkflowBounds', () => ({
  fitWorkflowBounds: (instance: WorkflowFlowInstance, bounds: unknown, _flow: unknown, duration: number) =>
    instance.fitBounds(bounds as Parameters<WorkflowFlowInstance['fitBounds']>[0], { duration }),
}));

const SCOPE = { projectId: 'project-1', workflowId: 'workflow-1' };

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const waitForPendingSelection = () =>
  new Promise<void>((resolve) => {
    window.setTimeout(resolve, 0);
  });

/** A ready fit lands two frames later, after the resize observer has measured the rebuilt nodes. */
const settleFrames = () =>
  act(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
      })
  );

describe('WorkflowSelectionRequestRuntime', () => {
  let host: HTMLDivElement;
  let root: Root | null;

  beforeEach(() => {
    workflowSelectionStore.patchSnapshot({ hoveredNodeId: null, selectedNodeIds: [], selectionRequest: null });
    workflowFitViewRequestStore.setSnapshot({ request: null });
    templates.status = 'loaded';
    templates.catalog = {};
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    if (root) {
      await act(() => root?.unmount());
    }
    host.remove();
  });

  const target = (id: string, x: number, y: number) => ({ id, position: { x, y } });
  const flowNode = (id: string, x: number, y: number, measured = true): Node => ({
    data: {},
    id,
    measured: measured ? { height: 40, width: 80 } : undefined,
    position: { x, y },
  });
  const fakeFlow = () => {
    const fitBounds = vi.fn(() => Promise.resolve(true));

    return { fitBounds, flowInstance: { fitBounds } as unknown as WorkflowFlowInstance };
  };

  let providerKey = 0;
  const captured: { store: ReturnType<typeof useStoreApi> | null } = { store: null };
  const CaptureStore = () => {
    const store = useStoreApi();
    useMountEffect(() => {
      captured.store = store;
    });
    return null;
  };

  // `initialNodes` only seed a provider on mount, so each step renders a fresh provider.
  const renderFit = async (
    flowInstance: WorkflowFlowInstance,
    initialNodes: Node[],
    {
      documentNodes = initialNodes,
      fitOnMount = null,
      frames,
      isLargeGraph = false,
      projectId = SCOPE.projectId,
      reduceMotion = true,
      workflowId = SCOPE.workflowId,
    }: {
      documentNodes?: { id: string }[];
      fitOnMount?: ReturnType<typeof target>[] | null;
      frames?: Rect[];
      isLargeGraph?: boolean;
      projectId?: string;
      reduceMotion?: boolean;
      workflowId?: string;
    } = {}
  ) => {
    providerKey += 1;
    await act(() => {
      root?.render(
        <ReactFlowProvider key={providerKey} initialNodes={initialNodes}>
          <CaptureStore />
          <WorkflowSelectionRequestRuntime
            documentNodes={documentNodes}
            region="center"
            fitOnMount={fitOnMount}
            frames={frames}
            flowInstance={flowInstance}
            isLargeGraph={isLargeGraph}
            projectId={projectId}
            reduceMotion={reduceMotion}
            selectNodes={vi.fn()}
            workflowId={workflowId}
          />
        </ReactFlowProvider>
      );
    });
    await act(waitForPendingSelection);
    await settleFrames();
  };

  it.each([{ workflowId: 'another-copy' }, { projectId: 'another-project' }])(
    'drops a pending reveal when a different document opens (%o)',
    async (other) => {
      const { fitBounds, flowInstance } = fakeFlow();
      const nodes = [flowNode('failed', 100, 50)];
      revealWorkflowNode('failed', SCOPE);
      await renderFit(flowInstance, nodes, {
        ...other,
        fitOnMount: nodes,
        frames: [{ x: 300, y: 150, width: 400, height: 300 }],
      });
      await renderFit(flowInstance, nodes);
      expect(fitBounds).toHaveBeenCalledExactlyOnceWith({ x: 100, y: 50, width: 600, height: 400 }, { duration: 0 });
      expect(workflowSelectionStore.getSnapshot().selectionRequest).toBeNull();
    }
  );

  it('reveals only the failed node in a grouped workflow once its template and measurements settle', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    const other = flowNode('other', 0, 0);
    const placeholder = {
      ...flowNode('failed', 800, 400),
      data: { documentNode: { data: { type: 'noise' } }, template: null },
      type: 'invocation',
    };
    templates.status = 'loading';
    revealWorkflowNode('failed', SCOPE);
    await renderFit(flowInstance, [other, placeholder], {
      fitOnMount: [target('other', 0, 0), target('failed', 800, 400)],
      frames: [{ x: 720, y: 320, width: 480, height: 520 }],
      reduceMotion: false,
    });
    expect(fitBounds).not.toHaveBeenCalled();

    templates.status = 'loaded';
    templates.catalog = { noise: {} };
    await act(() => templates.listeners.forEach((listener) => listener()));
    await settleFrames();
    expect(fitBounds).not.toHaveBeenCalled();

    // The card rebuilds one frame after a placeholder update. Its measured size changes only on the following frame.
    const rebuilt = { ...placeholder, data: { ...placeholder.data, template: {} } };
    await act(async () => {
      const flow = captured.store!.getState();
      flow.setNodes([other, { ...placeholder }]);
      await new Promise(requestAnimationFrame);
      flow.setNodes([other, rebuilt]);
      await new Promise(requestAnimationFrame);
      flow.setNodes([other, { ...rebuilt, measured: { height: 240, width: 160 } }]);
    });
    await settleFrames();
    expect(fitBounds).toHaveBeenCalledExactlyOnceWith({ x: 800, y: 400, width: 160, height: 240 }, { duration: 300 });
  });

  it('resumes a pending reveal when templates settle without rebuilding the node', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    templates.status = 'loading';
    revealWorkflowNode('failed', SCOPE);
    await renderFit(flowInstance, [flowNode('failed', 10, 20)]);
    expect(fitBounds).not.toHaveBeenCalled();
    templates.status = 'error';
    await act(() => templates.listeners.forEach((listener) => listener()));
    await settleFrames();
    expect(fitBounds).toHaveBeenCalledOnce();
  });

  it('reveals an offscreen failed node only in its originating editor, after that node mounts', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    revealWorkflowNode('failed', SCOPE);
    const offscreen = flowNode('failed', 4000, 60, false);

    await renderFit(flowInstance, [flowNode('other', 0, 0)], { documentNodes: [offscreen], isLargeGraph: true });
    expect(fitBounds).not.toHaveBeenCalled();
    expect(workflowSelectionStore.getSnapshot().selectionRequest?.nodeId).toBe('failed');

    await act(() => captured.store?.getState().setNodes([flowNode('other', 0, 0), offscreen]));
    await settleFrames();
    expect(fitBounds).toHaveBeenCalledExactlyOnceWith(
      { x: 4000, y: 60, ...UNMEASURED_WORKFLOW_NODE_SIZE },
      { duration: 0 }
    );
    expect(workflowSelectionStore.getSnapshot().selectionRequest).toBeNull();
  });

  it('sends a scoped reveal to the center when a bottom editor shows the same workflow', async () => {
    const node = flowNode('failed', 200, 100);
    const bottom = fakeFlow();
    const center = fakeFlow();
    const bottomSelection = vi.fn();
    const centerSelection = vi.fn();

    await act(() =>
      root?.render(
        <>
          <ReactFlowProvider initialNodes={[node]}>
            <WorkflowSelectionRequestRuntime
              {...SCOPE}
              documentNodes={[node]}
              fitOnMount={null}
              flowInstance={bottom.flowInstance}
              isLargeGraph={false}
              reduceMotion
              region="bottom"
              selectNodes={bottomSelection}
            />
          </ReactFlowProvider>
          <ReactFlowProvider initialNodes={[node]}>
            <WorkflowSelectionRequestRuntime
              {...SCOPE}
              documentNodes={[node]}
              fitOnMount={null}
              flowInstance={center.flowInstance}
              isLargeGraph={false}
              reduceMotion
              region="center"
              selectNodes={centerSelection}
            />
          </ReactFlowProvider>
        </>
      )
    );
    act(() => revealWorkflowNode('failed', SCOPE));
    await settleFrames();
    expect(bottom.fitBounds).not.toHaveBeenCalled();
    expect(bottomSelection).not.toHaveBeenCalled();
    expect(centerSelection).toHaveBeenCalledExactlyOnceWith(['failed']);
    expect(center.fitBounds).toHaveBeenCalledOnce();
  });

  it('drops a pending target when deleted from the document before XYFlow mounts it', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    const showDocument = (documentNodes: { id: string }[]) =>
      act(() =>
        root?.render(
          <ReactFlowProvider>
            <WorkflowSelectionRequestRuntime
              {...SCOPE}
              documentNodes={documentNodes}
              fitOnMount={null}
              flowInstance={flowInstance}
              isLargeGraph
              reduceMotion
              region="center"
              selectNodes={vi.fn()}
            />
          </ReactFlowProvider>
        )
      );
    await showDocument([{ id: 'failed' }]);
    act(() => revealWorkflowNode('failed', SCOPE));
    expect(workflowSelectionStore.getSnapshot().selectionRequest).not.toBeNull();
    await showDocument([]);
    expect(workflowSelectionStore.getSnapshot().selectionRequest).toBeNull();
    await renderFit(flowInstance, [flowNode('failed', 0, 0)]);
    expect(fitBounds).not.toHaveBeenCalled();
  });

  it('supersedes a scheduled whole-document fit only for the workflow being revealed', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    const nodes = [flowNode('a', 0, 0), flowNode('b', 800, 400)];
    await renderFit(flowInstance, nodes);
    act(() => {
      requestWorkflowFitView(SCOPE, { nodes });
      revealWorkflowNode('b', SCOPE);
    });
    await settleFrames();
    expect(fitBounds).toHaveBeenCalledExactlyOnceWith({ x: 800, y: 400, width: 80, height: 40 }, { duration: 0 });
    act(() => {
      requestWorkflowFitView({ ...SCOPE, workflowId: 'other' }, { nodes });
      revealWorkflowNode('a', SCOPE);
    });
    expect(workflowFitViewRequestStore.getSnapshot().request?.scope.workflowId).toBe('other');
  });

  it('fits a request once the flow shows the requested nodes measured at their positions, then clears it', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    requestWorkflowFitView(SCOPE, { nodes: [target('a', 0, 0), target('b', 100, 60)] });

    await renderFit(flowInstance, [flowNode('a', 0, 0), flowNode('b', 100, 60)]);

    expect(fitBounds).toHaveBeenCalledWith({ height: 100, width: 180, x: 0, y: 0 }, { duration: 0 });
    expect(workflowFitViewRequestStore.getSnapshot().request).toBeNull();
  });

  it('waits while the flow still shows other nodes, stale positions, or unmeasured nodes', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    requestWorkflowFitView(SCOPE, {
      nodes: [target('a', 10, 10)],
      visualGroups: [{ x: -100, y: -50, width: 120, height: 80 }],
    });

    await renderFit(flowInstance, [flowNode('a', 0, 0)]);
    expect(fitBounds).not.toHaveBeenCalled();

    await renderFit(flowInstance, [flowNode('a', 10, 10, false)]);
    expect(fitBounds).not.toHaveBeenCalled();

    await renderFit(flowInstance, [flowNode('a', 10, 10), flowNode('b', 0, 0)]);
    expect(fitBounds).not.toHaveBeenCalled();
    expect(workflowFitViewRequestStore.getSnapshot().request).not.toBeNull();

    await renderFit(flowInstance, [flowNode('a', 10, 10)]);
    expect(fitBounds).toHaveBeenCalledExactlyOnceWith({ x: -100, y: -50, width: 190, height: 100 }, { duration: 0 });
  });

  // The editor being replaced can show the same ids and positions (another copy of the same template).
  it('leaves a request for another workflow to that workflow’s editor', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    requestWorkflowFitView(SCOPE, { nodes: [target('a', 0, 0)] });

    await renderFit(flowInstance, [flowNode('a', 0, 0)], { workflowId: 'workflow-2' });

    expect(fitBounds).not.toHaveBeenCalled();
    expect(workflowFitViewRequestStore.getSnapshot().request).not.toBeNull();
  });

  it('fits empty frames on mount and replacement without waiting for node templates', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    const frame = { x: 1000, y: 500, width: 400, height: 300 };
    templates.status = 'loading';
    await renderFit(flowInstance, [], { fitOnMount: [], frames: [frame] });
    expect(fitBounds).toHaveBeenCalledExactlyOnceWith(frame, { duration: 0 });

    const replacement = { ...frame, x: -500 };
    act(() => requestWorkflowFitView(SCOPE, { nodes: [], visualGroups: [replacement] }));
    await settleFrames();
    expect(fitBounds).toHaveBeenCalledTimes(2);
    expect(fitBounds).toHaveBeenLastCalledWith(replacement, { duration: 0 });
    expect(workflowFitViewRequestStore.getSnapshot().request).toBeNull();
  });

  it('drops a fit request for an empty document instead of leaving it armed', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    requestWorkflowFitView(SCOPE, { nodes: [] });

    await renderFit(flowInstance, []);

    expect(fitBounds).not.toHaveBeenCalled();
    expect(workflowFitViewRequestStore.getSnapshot().request).toBeNull();
  });

  it('fits a newly shown workflow once on mount without animating, and not again as the flow changes', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    // A zero-duration fit moves the viewport synchronously, so the flow store notifies before the fit returns.
    fitBounds.mockImplementation(() => {
      templates.listeners.forEach((listener) => listener());
      return Promise.resolve(true);
    });

    await renderFit(flowInstance, [flowNode('a', 0, 0)], { fitOnMount: [target('a', 0, 0)] });

    expect(fitBounds).toHaveBeenCalledExactlyOnceWith({ height: 40, width: 80, x: 0, y: 0 }, { duration: 0 });

    await act(() => templates.listeners.forEach((listener) => listener()));
    await settleFrames();

    expect(fitBounds).toHaveBeenCalledTimes(1);
  });

  // Nodes rendered before templates arrive are placeholder cards that grow once their template is known.
  it('holds the fit until the node templates have settled', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    templates.status = 'loading';

    await renderFit(flowInstance, [flowNode('a', 0, 0)], { fitOnMount: [target('a', 0, 0)] });
    expect(fitBounds).not.toHaveBeenCalled();

    templates.status = 'error';
    await act(() => templates.listeners.forEach((listener) => listener()));
    await settleFrames();

    expect(fitBounds).toHaveBeenCalledTimes(1);
  });

  // Templates load before the rebuilt nodes carry them; the placeholder's size must not be what gets fitted.
  it('waits for a node with a known template to be rebuilt with it', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    const invocation = (template: object | null): Node => ({
      ...flowNode('a', 0, 0),
      data: { documentNode: { data: { type: 'noise' } }, template },
      type: 'invocation',
    });
    templates.catalog = { noise: {} };

    await renderFit(flowInstance, [invocation(null)], { fitOnMount: [target('a', 0, 0)] });
    expect(fitBounds).not.toHaveBeenCalled();

    await renderFit(flowInstance, [invocation({})], { fitOnMount: [target('a', 0, 0)] });
    expect(fitBounds).toHaveBeenCalledTimes(1);
  });

  it('gives up the mount fit once the user moves the view first', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    templates.status = 'loading';
    await act(() => {
      root?.render(
        <ReactFlowProvider initialNodes={[flowNode('a', 0, 0)]}>
          <CaptureStore />
          <WorkflowSelectionRequestRuntime
            documentNodes={[{ id: 'a' }]}
            region="center"
            fitOnMount={[target('a', 0, 0)]}
            flowInstance={flowInstance}
            isLargeGraph={false}
            projectId={SCOPE.projectId}
            reduceMotion
            selectNodes={vi.fn()}
            workflowId={SCOPE.workflowId}
          />
        </ReactFlowProvider>
      );
    });
    await act(waitForPendingSelection);
    // No pane is mounted here, so the move is written where a pan would land: the flow store's transform.
    await act(() => captured.store?.setState({ transform: [200, 100, 1.5] }));

    templates.status = 'loaded';
    await act(() => templates.listeners.forEach((listener) => listener()));
    await settleFrames();

    expect(fitBounds).not.toHaveBeenCalled();
  });

  it('counts the unmeasured nodes of a large graph at a typical node size', async () => {
    const { fitBounds, flowInstance } = fakeFlow();
    const nodes = [flowNode('a', 0, 0), flowNode('far', 5000, 3000, false)];
    const targets = [target('a', 0, 0), target('far', 5000, 3000)];

    await renderFit(flowInstance, nodes, { fitOnMount: targets });
    expect(fitBounds).not.toHaveBeenCalled();

    await renderFit(flowInstance, nodes, { fitOnMount: targets, isLargeGraph: true });
    expect(fitBounds).toHaveBeenCalledWith({ height: 3160, width: 5288, x: 0, y: 0 }, { duration: 0 });
  });
});
