import type {
  InvocationTemplates,
  ProjectGraphState,
  WorkflowEdge as WorkflowDocumentEdge,
  WorkflowRect,
  XYPosition,
} from '@features/workflow/contracts';
import type { WorkflowPerfSource, WorkflowRuntimeApi } from '@features/workflow/ui/contracts';

import { Box, Flex, HStack, Spinner, Stack, Text, createListCollection } from '@chakra-ui/react';
import { getArrangedLayout } from '@features/workflow/core/graphLayout';
import '@xyflow/react/dist/style.css';
import { ensureInvocationTemplatesLoaded, useInvocationTemplatesSelector } from '@features/workflow/react';
import { flowThemeCss, getFlowColorMode } from '@features/workflow/ui/graph-preview/flowTheme';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import {
  useWorkflowCapabilitiesSelector,
  useWorkflowNotifications,
  useWorkflowPreferencesSelector,
  useWorkflowProjectSelector,
  useWorkflowUi,
} from '@features/workflow/ui/WorkflowUiContext';
import { setAddNodeOpen } from '@features/workflow/ui/workflowUiStore';
import {
  buildConnectorNode,
  countBranchAssignableNodes,
  createWorkflowGraphIndex,
  createWorkflowId,
  getGroupSelection,
  getNodeUpdateStatus,
  getUpdatableNodeIds,
  getWorkflowBranchPairs,
  getWorkflowSourceFieldType,
  getWorkflowTargetFieldType,
  isNamedAutoBoard,
  LOOP_LINKAGE_FIELD,
  validateConnection,
  withWorkflowGroupBounds,
  WORKFLOW_BRANCH_ARMS,
} from '@features/workflow/utility';
import { createDeferredModule } from '@platform/react/deferredModule';
import { useModifierHeld } from '@platform/react/useModifierHeld';
import { useMountEffect } from '@platform/react/useMountEffect';
import { shallowEqual } from '@platform/state/selectors';
import { Field } from '@platform/ui/Field';
import { MenuActionItem } from '@platform/ui/Menu';
import { RenameDialog } from '@platform/ui/RenameDialog';
import { Select } from '@platform/ui/Select';
import {
  Background,
  BackgroundVariant,
  ConnectionLineType,
  ReactFlow,
  ReactFlowProvider,
  SelectionMode,
  applyEdgeChanges,
  applyNodeChanges,
  getViewportForBounds,
  useStoreApi,
  type Connection,
  type EdgeChange,
  type EdgeTypes,
  type FinalConnectionState,
  type HandleType,
  type IsValidConnection,
  type NodeChange,
  type NodeTypes,
  type OnConnectEnd,
  type Viewport,
} from '@xyflow/react';
import { WorkflowIcon } from 'lucide-react';
import {
  useCallback,
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  startTransition,
  type ComponentProps,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import type * as WorkflowGroupFramesModule from './WorkflowGroupFrames';
import type { WorkflowImageExportView } from './WorkflowImageExportView';

import {
  buildDuplicateElements,
  buildPasteElements,
  copyNodesToClipboard,
  useHasClipboardNodes,
  type WorkflowPastePlacement,
} from './clipboard';
import { ConnectorFlowNode } from './ConnectorFlowNode';
import { CurrentImageFlowNode } from './CurrentImageFlowNode';
import { EditorToolbar, type EditorTool } from './EditorToolbar';
import { fitWorkflowBounds } from './fitWorkflowBounds';
import {
  getBranchArmLabel,
  getGroupBounds,
  toFlowEdges,
  toFlowNodes,
  withCollapsedGroupSelection,
  withCollapsedEdgeSiblings,
  withNodeSelection,
  type FlowEdgeType,
  type InvocationTemplateStatus,
  type WorkflowFlowEdge,
  type WorkflowFlowNode,
} from './flowAdapters';
import {
  registerWorkflowFlowInstance,
  registerWorkflowViewElement,
  releaseWorkflowFlowInstance,
  WORKFLOW_FIT_PADDING,
  WORKFLOW_TOOLBAR_CLEARANCE_PX,
  type WorkflowFitViewTarget,
  type WorkflowFlowInstance,
} from './flowInstanceStore';
import { CONTENT_VISIBILITY_ZOOM, InvocationFlowNode } from './InvocationFlowNode';
import LoopBodyBoundaryOverlay from './LoopBodyBoundaryOverlay';
import { NodeContextMenu, type WorkflowContextMenuPaste, type WorkflowContextMenuState } from './NodeContextMenu';
import { NotesFlowNode } from './NotesFlowNode';
import {
  isLargeWorkflowGraph,
  UNMEASURED_WORKFLOW_NODE_SIZE,
  WORKFLOW_INITIAL_RENDER_NODE_COUNT,
  WORKFLOW_MINIMAP_DELAY_MS,
} from './performanceConstants';
import { reportNodeHover, reportNodeSelection, workflowSelectionStore } from './selectionStore';
import { useEraser } from './useEraser';
import { useLasso } from './useLasso';
import { WorkflowEdge } from './WorkflowEdge';
import { WorkflowEditorMiniMap } from './WorkflowEditorMiniMap';
import { WORKFLOW_HOTKEYS } from './workflowHotkeys';
import { registerWorkflowPngExportHost } from './workflowPngExport';
import { WorkflowSelectionRequestRuntime } from './WorkflowSelectionRequestRuntime';
import { getWorkflowViewport, getWorkflowViewportKey, setWorkflowViewport } from './workflowViewportStore';

const getSelectionBounds = (flowInstance: WorkflowFlowInstance, ids: string[]) => {
  const nodes = ids.flatMap((id) => {
    const node = flowInstance.getInternalNode(id);
    if (!node) {
      return [];
    }

    // A selection can include offscreen nodes that XYFlow has never rendered or measured.
    return [node.measured.width && node.measured.height ? node : { ...node, measured: UNMEASURED_WORKFLOW_NODE_SIZE }];
  });
  return nodes.length ? flowInstance.getNodesBounds(nodes) : null;
};

const groupFrames = createDeferredModule(() => import('./WorkflowGroupFrames'));

const nodeTypes: NodeTypes = {
  connector: ConnectorFlowNode,
  current_image: CurrentImageFlowNode,
  invocation: InvocationFlowNode,
  notes: NotesFlowNode,
};

const edgeTypes: EdgeTypes = {
  branch_linkage: WorkflowEdge,
  default: WorkflowEdge,
  loop_linkage: WorkflowEdge,
  step: WorkflowEdge,
};

// 25px matches v6 so workflows aligned there stay on the grid here.
const GRID_SIZE = 25;
const SNAP_GRID: [number, number] = [GRID_SIZE, GRID_SIZE];

const DELETE_KEY_CODES = ['Backspace', 'Delete'];
const RECONNECT_DISCONNECT_DISTANCE_PX = 5;

const toDocumentEdge = (connection: Connection): WorkflowDocumentEdge | null =>
  connection.sourceHandle && connection.targetHandle
    ? {
        id: createWorkflowId('edge'),
        source: connection.source,
        sourceHandle: connection.sourceHandle,
        target: connection.target,
        targetHandle: connection.targetHandle,
        type:
          connection.sourceHandle === LOOP_LINKAGE_FIELD && connection.targetHandle === LOOP_LINKAGE_FIELD
            ? 'loop_linkage'
            : 'default',
      }
    : null;

const DEFAULT_EDGE_OPTIONS = { style: { strokeWidth: 2 } };
// Offset fresh graphs so the floating left toolbar does not cover their first column.
const DEFAULT_VIEWPORT = { x: WORKFLOW_TOOLBAR_CLEARANCE_PX, y: 0, zoom: 1 } as const;
const MIN_ZOOM = 0.1;
const MAX_ZOOM = 2;

/**
 * Where a newly shown graph opens until its mount fit lands, or null for the default. Positions that alone fit below
 * the content-visibility zoom open there, so nodes mount as skeletons, not full controls the fit then replaces.
 */
export const getZoomedOutMountViewport = (
  targets: readonly WorkflowFitViewTarget[],
  container: { height: number; width: number }
): Viewport | null => {
  if (targets.length < 2) {
    return null;
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const { position } of targets) {
    minX = Math.min(minX, position.x);
    minY = Math.min(minY, position.y);
    maxX = Math.max(maxX, position.x);
    maxY = Math.max(maxY, position.y);
  }

  const bounds = { height: maxY - minY, width: maxX - minX, x: minX, y: minY };
  // The fit's zoom with its padding, as XYFlow resolves a fractional side; node sizes only lower it.
  const fractionalSide = (size: number, padding: number) => Math.floor((size - size / (1 + padding)) * 0.5);
  const { bottom, right, top } = WORKFLOW_FIT_PADDING;
  const paddedWidth = container.width - WORKFLOW_TOOLBAR_CLEARANCE_PX - fractionalSide(container.width, right);
  const paddedHeight =
    container.height - fractionalSide(container.height, top) - fractionalSide(container.height, bottom);
  const zoomUpperBound = Math.min(paddedWidth / bounds.width, paddedHeight / bounds.height);

  return zoomUpperBound < CONTENT_VISIBILITY_ZOOM
    ? getViewportForBounds(bounds, container.width, container.height, MIN_ZOOM, MAX_ZOOM, WORKFLOW_FIT_PADDING)
    : null;
};

interface WorkflowFlowModel {
  edges: WorkflowFlowEdge[];
  nodes: WorkflowFlowNode[];
}

interface LastBuiltFlowModel {
  edgeType: FlowEdgeType;
  hasAutoBoard: boolean;
  invocationTemplates: InvocationTemplates | undefined;
  projectGraph: ProjectGraphState;
  reduceMotion: boolean;
  selectedNodeIds: string[];
  templateStatus: InvocationTemplateStatus;
}

const NODE_OPACITY_PROPERTY = '--wb-node-opacity';

/** Owns the node opacity, which only the editor's CSS reads, so a slider tick renders the toolbar alone. */
const WorkflowEditorToolbar = ({
  getEditorElement,
  ...props
}: Omit<ComponentProps<typeof EditorToolbar>, 'nodeOpacity' | 'onNodeOpacityChange'> & {
  getEditorElement: () => HTMLElement | null;
}) => {
  const [nodeOpacity, setNodeOpacity] = useState(1);
  const onNodeOpacityChange = useCallback(
    (opacity: number) => {
      setNodeOpacity(opacity);
      getEditorElement()?.style.setProperty(NODE_OPACITY_PROPERTY, String(opacity));
    },
    [getEditorElement]
  );

  return <EditorToolbar {...props} nodeOpacity={nodeOpacity} onNodeOpacityChange={onNodeOpacityChange} />;
};

const EMPTY_FLOW_EDGES: WorkflowFlowEdge[] = [];
const EMPTY_FLOW_NODES: WorkflowFlowNode[] = [];

const buildWorkflowFlowModel = ({
  document,
  edgeType,
  invocationTemplates,
  previousEdges = [],
  previousNodes = [],
  reduceMotion,
  selectedNodeIds = new Set<string>(),
  isCompact = false,
  canUseCache = false,
  hasAutoBoard,
  perfSource,
  templateStatus,
  time,
}: {
  canUseCache?: boolean;
  document: ProjectGraphState;
  edgeType: FlowEdgeType;
  hasAutoBoard: boolean;
  isCompact?: boolean;
  invocationTemplates?: Parameters<typeof toFlowNodes>[2];
  perfSource: WorkflowPerfSource;
  templateStatus: InvocationTemplateStatus;
  previousEdges?: WorkflowFlowEdge[];
  previousNodes?: WorkflowFlowNode[];
  reduceMotion: boolean;
  selectedNodeIds?: Set<string>;
  time: <T>(name: string, source: WorkflowPerfSource, callback: () => T) => T;
}): WorkflowFlowModel => {
  const index = time('workflow:create-graph-index', perfSource, () =>
    createWorkflowGraphIndex(document.nodes, document.edges)
  );

  return time('workflow:build-flow-model', perfSource, () => ({
    edges: time('workflow:to-flow-edges', perfSource, () =>
      toFlowEdges(document, previousEdges, edgeType, selectedNodeIds, invocationTemplates, reduceMotion, index)
    ),
    nodes: time('workflow:to-flow-nodes', perfSource, () =>
      toFlowNodes(
        document,
        previousNodes,
        invocationTemplates,
        index,
        isCompact,
        canUseCache,
        templateStatus,
        hasAutoBoard
      )
    ),
  }));
};

const getEventClientPosition = (event: MouseEvent | TouchEvent): { x: number; y: number } | null => {
  if (event instanceof MouseEvent) {
    return { x: event.clientX, y: event.clientY };
  }

  const touch = event.changedTouches[0];

  return touch ? { x: touch.clientX, y: touch.clientY } : null;
};

export const WorkflowEditorPreparingState = ({ edgeCount, nodeCount }: { edgeCount: number; nodeCount: number }) => {
  const { t } = useTranslation();

  return (
    <Flex align="center" bg="bg.inset" h="full" justify="center" p="6" w="full">
      <Stack align="center" gap="3" textAlign="center">
        <HStack color="fg.muted" gap="2">
          <Spinner size="lg" />
          <Text fontSize="lg" fontWeight="700">
            {t('widgets.workflow.preparingGraph')}
          </Text>
        </HStack>
        <Text color="fg.subtle" fontSize="md">
          {t('widgets.workflow.loadingGraph', { edgeCount, nodeCount })}
        </Text>
      </Stack>
    </Flex>
  );
};

const getSelectedNodeIdSet = (nodes: WorkflowFlowNode[]): Set<string> =>
  new Set(nodes.filter((node) => node.selected).map((node) => node.id));

const getNodeDistanceFromViewportOrigin = (node: WorkflowFlowNode, viewport: Viewport): number => {
  const zoom = viewport.zoom || 1;
  const originX = -viewport.x / zoom;
  const originY = -viewport.y / zoom;
  const dx = node.position.x - originX;
  const dy = node.position.y - originY;

  return dx * dx + dy * dy;
};

export const getInitialRenderFlowModel = (model: WorkflowFlowModel, viewport: Viewport): WorkflowFlowModel => {
  if (model.nodes.length <= WORKFLOW_INITIAL_RENDER_NODE_COUNT) {
    return model;
  }

  const nodes = [...model.nodes]
    .sort(
      (left, right) =>
        getNodeDistanceFromViewportOrigin(left, viewport) - getNodeDistanceFromViewportOrigin(right, viewport)
    )
    .slice(0, WORKFLOW_INITIAL_RENDER_NODE_COUNT);
  const nodeIds = new Set(nodes.map((node) => node.id));
  const edges = model.edges.filter((edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target));

  return { edges, nodes };
};

export const getRenderedFlowModel = (
  model: WorkflowFlowModel | null,
  viewport: Viewport,
  { isFullGraphMounted, isLargeGraph }: { isFullGraphMounted: boolean; isLargeGraph: boolean }
): WorkflowFlowModel | null =>
  model && isLargeGraph && !isFullGraphMounted ? getInitialRenderFlowModel(model, viewport) : model;

const NO_BRANCH_SELECTION: string[] = [];

// React events from the portalled list bubble here before the graph's global shortcuts.
const stopGraphDelete = (event: ReactKeyboardEvent) => {
  if (DELETE_KEY_CODES.includes(event.key)) {
    event.stopPropagation();
  }
};

const BranchAssignment = ({
  disabled,
  graph,
  nodeIds,
  open,
  onOpenChange,
}: {
  disabled: boolean;
  graph: ProjectGraphState;
  nodeIds: string[];
  open: boolean;
  onOpenChange: (details: { open: boolean }) => void;
}) => {
  const { editGraph } = useProjectGraphCommands();
  const { t } = useTranslation();
  const { collection, memberships } = useMemo(() => {
    const memberships = new Map<string, string>();
    const items = getWorkflowBranchPairs(graph).flatMap(({ ownerId, pair, branchName, position, complete }) => {
      const arms = WORKFLOW_BRANCH_ARMS.map((arm) => {
        const value = `${arm}:${ownerId}`;
        for (const id of pair[`${arm}_members`]) {
          memberships.set(id, memberships.has(id) ? '' : value);
        }
        return { ownerId, arm, value, label: getBranchArmLabel(t, position, arm, branchName) };
      });
      return complete ? arms : [];
    });
    const collection = createListCollection({
      items: [...items, { ownerId: null, arm: 'false' as const, value: 'outside', label: t('nodes.branchOutside') }],
    });
    return { collection, memberships };
  }, [graph, t]);
  const value = useMemo(() => {
    const membership = (id: string) => memberships.get(id) ?? 'outside';
    const current = membership(nodeIds[0] ?? '');
    return !disabled && collection.find(current) && nodeIds.every((id) => membership(id) === current)
      ? [current]
      : NO_BRANCH_SELECTION;
  }, [collection, disabled, memberships, nodeIds]);
  const assign = useCallback(
    ({ value }: { value: string }) => {
      const choice = collection.find(value);
      if (choice) {
        editGraph({ type: 'setBranchMembership', nodeIds, ownerId: choice.ownerId, arm: choice.arm });
      }
    },
    [collection, editGraph, nodeIds]
  );

  return (
    <Field
      data-branch-assignment
      label={t('nodes.assignBranch')}
      disabled={disabled}
      helpText={disabled ? t('nodes.branchAssignmentUnavailable') : undefined}
      p="1"
      bg="bg.panel"
      bottom="2"
      left="50%"
      transform="translateX(-50%)"
      position="absolute"
      rounded="md"
      w="13rem"
      maxW="80%"
      zIndex="5"
      onKeyDown={stopGraphDelete}
    >
      <Select
        collection={collection}
        open={open && !disabled}
        value={value}
        onOpenChange={onOpenChange}
        onSelect={assign}
      />
    </Field>
  );
};

const WorkflowFlow = ({ runtime }: { runtime: WorkflowRuntimeApi }) => {
  const projectGraph = useWorkflowProjectSelector((project) => project.projectGraph);
  const hasAutoBoard = useWorkflowProjectSelector((project) => isNamedAutoBoard(project.autoBoardId));
  const projectId = useWorkflowProjectSelector((project) => project.id);
  const workflowId = useWorkflowProjectSelector((project) => project.activeWorkflowId);
  const ui = useWorkflowUi();
  const { mark: markWorkbenchPerf, measure: measureWorkbenchPerf, time: timeWorkbenchPerf } = ui.performance;
  const { editGraph, redo, undo } = useProjectGraphCommands();
  const flowStore = useStoreApi<WorkflowFlowNode, WorkflowFlowEdge>();
  const notify = useWorkflowNotifications();
  const { t } = useTranslation();
  const {
    reduceMotion,
    themeId,
    workflowEdgeStyle,
    workflowEdgesBehindNodes,
    workflowShowMinimap,
    workflowSnapToGrid,
    workflowValidateConnections,
  } = useWorkflowPreferencesSelector(
    (preferences) => ({
      reduceMotion: preferences.reduceMotion,
      themeId: preferences.themeId,
      workflowEdgeStyle: preferences.workflowEdgeStyle,
      workflowEdgesBehindNodes: preferences.workflowEdgesBehindNodes,
      workflowShowMinimap: preferences.workflowShowMinimap,
      workflowSnapToGrid: preferences.workflowSnapToGrid,
      workflowValidateConnections: preferences.workflowValidateConnections,
    }),
    shallowEqual
  );
  const templatesStatus = useInvocationTemplatesSelector((snapshot) => snapshot.status);
  const templates = useInvocationTemplatesSelector((snapshot) => snapshot.templates);
  const invocationTemplates = templatesStatus === 'loaded' ? templates : undefined;
  const templateStatus: InvocationTemplateStatus =
    templatesStatus === 'loaded' || templatesStatus === 'error' ? templatesStatus : 'loading';
  const canUseCache = useWorkflowCapabilitiesSelector((capabilities) => capabilities.canUseCache);
  const edgeType: FlowEdgeType = workflowEdgeStyle === 'square' ? 'step' : 'default';
  const isLargeGraph = isLargeWorkflowGraph({
    edgeCount: projectGraph.edges.length,
    nodeCount: projectGraph.nodes.length,
  });
  const viewportKey = useMemo(
    () => getWorkflowViewportKey(projectId, workflowId, runtime.instanceId),
    [projectId, runtime.instanceId, workflowId]
  );
  const [fitOnMount] = useState(() =>
    getWorkflowViewport(viewportKey) === null ? projectGraph.nodes.map(({ id, position }) => ({ id, position })) : null
  );
  // Undefined until measured; large graphs choose their first nodes from the default viewport.
  const [mountViewport, setMountViewport] = useState<Viewport | null | undefined>(() =>
    fitOnMount && !isLargeGraph ? undefined : null
  );
  const mountContainerRef = useRef<HTMLDivElement>(null);
  // XYFlow recreates its controller when React Activity reveals this view and reads this object on reconnect, so it is
  // a mutable copy that tracks the view, never the state it starts from.
  const defaultViewport = useMemo(
    () => getWorkflowViewport(viewportKey) ?? { ...(mountViewport ?? DEFAULT_VIEWPORT) },
    [mountViewport, viewportKey]
  );
  const perfSource = useMemo<WorkflowPerfSource>(
    () => ({
      area: 'editor',
      namespace: 'workflows',
      projectId,
      widget: { instanceId: runtime.instanceId, region: runtime.region, typeId: runtime.typeId },
    }),
    [projectId, runtime.instanceId, runtime.region, runtime.typeId]
  );
  const selectedNodeIds = workflowSelectionStore.useSelector((snapshot) => snapshot.selectedNodeIds);
  // A small graph builds its first model here. With nothing selected the rebuild below then finds it current; a
  // remembered selection is applied by that rebuild, after XYFlow has mounted the nodes unselected.
  const [initialBuild] = useState<{ builtFrom: LastBuiltFlowModel | null; model: WorkflowFlowModel } | null>(() =>
    isLargeGraph
      ? null
      : {
          builtFrom:
            selectedNodeIds.length === 0
              ? {
                  edgeType,
                  hasAutoBoard,
                  invocationTemplates,
                  projectGraph,
                  reduceMotion,
                  selectedNodeIds,
                  templateStatus,
                }
              : null,
          model: buildWorkflowFlowModel({
            canUseCache,
            document: projectGraph,
            edgeType,
            hasAutoBoard,
            invocationTemplates,
            isCompact: isLargeGraph,
            perfSource,
            reduceMotion,
            templateStatus,
            time: timeWorkbenchPerf,
          }),
        }
  );
  // What the flow model was last built from, so the rebuild below skips inputs the model already reflects.
  const lastBuiltModelRef = useRef<LastBuiltFlowModel | null>(initialBuild?.builtFrom ?? null);
  const [flowModel, setFlowModel] = useState<WorkflowFlowModel | null>(initialBuild?.model ?? null);
  const flowNodes = flowModel?.nodes ?? EMPTY_FLOW_NODES;
  const flowEdges = flowModel?.edges ?? EMPTY_FLOW_EDGES;
  const isPreparing = flowModel === null;
  const shouldDeferInitialBuild = isLargeGraph && flowModel === null;
  const [flowInstance, setFlowInstance] = useState<WorkflowFlowInstance | null>(null);
  const [isFullGraphMounted, setIsFullGraphMounted] = useState(!isLargeGraph);
  const [ExportView, setExportView] = useState<typeof WorkflowImageExportView | null>(null);
  const exportRef = useRef<HTMLDivElement>(null);
  const onExportPrepare = useCallback(async () => {
    const { WorkflowImageExportView } = await import('./WorkflowImageExportView');
    flushSync(() => setExportView(() => WorkflowImageExportView));
    const element = exportRef.current?.querySelector<HTMLElement>('.react-flow');
    if (!element) {
      throw new Error('Workflow export view did not mount');
    }
    return element;
  }, []);
  const getExportBounds = useCallback(
    (bounds: WorkflowRect | null) => withWorkflowGroupBounds(bounds, ui.getProjectGraph().visualGroups),
    [ui]
  );
  const onExportComplete = useCallback(() => setExportView(null), []);
  const [tool, setTool] = useState<EditorTool>('pan');
  const [isMinimapReady, setIsMinimapReady] = useState(!isLargeGraph);
  const [branchPickerSelection, setBranchPickerSelection] = useState<string[] | null>(null);
  const onBranchPickerChange = useCallback(
    ({ open }: { open: boolean }) =>
      setBranchPickerSelection(open ? workflowSelectionStore.getSnapshot().selectedNodeIds : null),
    []
  );
  const [contextMenu, setContextMenu] = useState<WorkflowContextMenuState | null>(null);
  const frames = projectGraph.visualGroups;
  const [groupMembers, setGroupMembers] = useState<ReturnType<typeof getGroupSelection>>(null);
  const [groupDrag, setGroupDrag] = useState<WorkflowGroupFramesModule.GroupOffset | null>(null);
  const groupableSelection = useMemo(
    () => getGroupSelection(projectGraph, selectedNodeIds),
    [projectGraph, selectedNodeIds]
  );
  const openGroup = useCallback(() => setGroupMembers(groupableSelection), [groupableSelection]);
  const closeGroup = useCallback(() => setGroupMembers(null), []);
  const createGroup = useCallback(
    (label: string) => {
      const bounds =
        groupMembers && flowInstance && getGroupBounds(groupMembers, (ids) => getSelectionBounds(flowInstance, ids));
      if (bounds && groupMembers) {
        editGraph({
          bounds,
          type: 'groupNodes',
          groupId: createWorkflowId('group'),
          nodeIds: groupMembers.nodeIds,
          label,
        });
      }
    },
    [editGraph, groupMembers, flowInstance]
  );
  const groupActions = useMemo(
    () => ({
      onPreview: setGroupDrag,
      onMove: (move: WorkflowGroupFramesModule.GroupOffset) => editGraph({ type: 'moveGroup', ...move }),
      onUngroup: (groupId: string) => editGraph({ type: 'ungroupNodes', groupId }),
    }),
    [editGraph]
  );
  const renderGroupFrames = useCallback(
    ({ WorkflowGroupFrames }: typeof WorkflowGroupFramesModule) =>
      frames && <WorkflowGroupFrames frames={frames} actions={groupActions} preview={groupDrag} />,
    [frames, groupActions, groupDrag]
  );
  const isSnapHeld = useModifierHeld('Control');
  const hasClipboardNodes = useHasClipboardNodes();
  const backgroundId = useId().replace(/:/g, '');
  const perfMountMarkRef = useRef(`workflow:${runtime.instanceId}:editor-mounted`);
  const perfReadyMarkRef = useRef(`workflow:${runtime.instanceId}:editor-ready`);
  const hasScheduledFullGraphMountRef = useRef(false);
  const pendingSelectionRef = useRef<string[] | null>(null);
  const editorRef = useRef<HTMLDivElement>(null);
  // The frame also tells actions outside the flow (the header's Add node) where the visible graph is.
  const attachEditorElement = useCallback((element: HTMLDivElement | null) => {
    editorRef.current = element;
    const release = registerWorkflowViewElement(element);

    return () => {
      editorRef.current = null;
      release?.();
    };
  }, []);
  const getEditorElement = useCallback(() => editorRef.current, []);
  const pointerRef = useRef<{ client: XYPosition | null; isOverEditor: boolean }>({
    client: null,
    isOverEditor: false,
  });

  /**
   * Applies a selection to the current model and reports it. When it also sets the nodes, the model shows that
   * selection, so the rebuild the reported selection would trigger is skipped. A selection XYFlow reports keeps that
   * rebuild: XYFlow can report a box selection its node changes have not yet reached the model with.
   */
  const applySelectionToModel = useCallback(
    (selectedNodeIdSet: Set<string>, nodeIds: string[], withNodes: boolean) => {
      setFlowModel((current) => {
        if (!current) {
          return current;
        }

        const edges = toFlowEdges(
          projectGraph,
          current.edges,
          edgeType,
          selectedNodeIdSet,
          invocationTemplates,
          reduceMotion,
          createWorkflowGraphIndex(projectGraph.nodes, projectGraph.edges)
        );
        const nodes = withNodes ? withNodeSelection(current.nodes, selectedNodeIdSet) : current.nodes;

        return edges === current.edges && nodes === current.nodes ? current : { edges, nodes };
      });
      reportNodeSelection(nodeIds);

      const lastBuiltModel = lastBuiltModelRef.current;

      if (lastBuiltModel && withNodes) {
        lastBuiltModelRef.current = {
          ...lastBuiltModel,
          selectedNodeIds: workflowSelectionStore.getSnapshot().selectedNodeIds,
        };
      }
    },
    [edgeType, invocationTemplates, projectGraph, reduceMotion]
  );

  const selectNodes = useCallback(
    (nodeIds: string[]) => applySelectionToModel(new Set(nodeIds), nodeIds, true),
    [applySelectionToModel]
  );

  const { lassoHandlers, lassoOverlay } = useLasso({
    enabled: tool === 'lasso',
    flowInstance,
    onSelect: selectNodes,
  });
  const eraseElements = useCallback(
    ({ edgeIds, nodeIds }: { edgeIds: string[]; nodeIds: string[] }) => {
      const requestedNodeIds = new Set(nodeIds);
      const existingNodeIds = projectGraph.nodes.filter((node) => requestedNodeIds.has(node.id)).map((node) => node.id);

      if (existingNodeIds.length > 0) {
        editGraph({ nodeIds: existingNodeIds, type: 'removeNodes' });
      }

      const removedNodeIds = new Set(existingNodeIds);
      const requestedEdgeIds = new Set(
        withCollapsedEdgeSiblings({ edges: projectGraph.edges, nodes: projectGraph.nodes }, edgeIds)
      );
      const existingEdgeIds = projectGraph.edges
        .filter(
          (edge) =>
            requestedEdgeIds.has(edge.id) && !removedNodeIds.has(edge.source) && !removedNodeIds.has(edge.target)
        )
        .map((edge) => edge.id);

      if (existingEdgeIds.length > 0) {
        editGraph({ edgeIds: existingEdgeIds, type: 'removeEdges' });
      }
    },
    [editGraph, projectGraph.edges, projectGraph.nodes]
  );
  const { eraserHandlers, eraserOverlay } = useEraser({
    enabled: tool === 'eraser',
    flowInstance,
    onErase: eraseElements,
  });
  const pointerToolHandlers = tool === 'lasso' ? lassoHandlers : tool === 'eraser' ? eraserHandlers : {};
  const renderedFlowModel = useMemo(
    () => getRenderedFlowModel(flowModel, defaultViewport, { isFullGraphMounted, isLargeGraph }),
    [defaultViewport, flowModel, isFullGraphMounted, isLargeGraph]
  );
  const renderedFlowNodes = renderedFlowModel?.nodes ?? EMPTY_FLOW_NODES;
  const displayedNodes = useMemo(() => {
    if (!groupDrag) {
      return renderedFlowNodes;
    }
    return renderedFlowNodes.map((node) =>
      node.data.documentNode.visualGroup?.id === groupDrag.groupId
        ? { ...node, position: { x: node.position.x + groupDrag.x, y: node.position.y + groupDrag.y } }
        : node
    );
  }, [groupDrag, renderedFlowNodes]);
  const renderedFlowEdges = renderedFlowModel?.edges ?? EMPTY_FLOW_EDGES;

  // Measured before paint, so the flow mounts once at the viewport its nodes first render for.
  useLayoutEffect(() => {
    if (mountViewport !== undefined || !fitOnMount) {
      return;
    }

    const height = mountContainerRef.current?.clientHeight ?? 0;
    const width = mountContainerRef.current?.clientWidth ?? 0;

    setMountViewport(width > 0 && height > 0 ? getZoomedOutMountViewport(fitOnMount, { height, width }) : null);
  }, [fitOnMount, mountViewport]);

  useEffect(() => {
    markWorkbenchPerf(perfMountMarkRef.current, perfSource);
  }, [markWorkbenchPerf, perfSource]);

  useEffect(() => {
    if (isPreparing) {
      return;
    }

    markWorkbenchPerf(perfReadyMarkRef.current, perfSource);
    measureWorkbenchPerf(
      'workflow:editor-mounted-to-ready',
      perfMountMarkRef.current,
      perfSource,
      perfReadyMarkRef.current
    );
  }, [isPreparing, markWorkbenchPerf, measureWorkbenchPerf, perfSource]);

  useEffect(() => {
    if (!isFullGraphMounted || !isLargeGraph) {
      return;
    }

    markWorkbenchPerf('workflow:full-graph-mounted', perfSource);
    measureWorkbenchPerf(
      'workflow:full-graph-expand',
      'workflow:full-graph-expand-start',
      perfSource,
      'workflow:full-graph-mounted'
    );
  }, [isFullGraphMounted, isLargeGraph, markWorkbenchPerf, measureWorkbenchPerf, perfSource]);

  useEffect(() => {
    if (!workflowShowMinimap || !isLargeGraph || isPreparing) {
      return undefined;
    }

    const timeoutId = window.setTimeout(() => {
      markWorkbenchPerf('workflow:minimap-ready', perfSource);
      setIsMinimapReady(true);
    }, WORKFLOW_MINIMAP_DELAY_MS);

    return () => window.clearTimeout(timeoutId);
  }, [isLargeGraph, isPreparing, markWorkbenchPerf, perfSource, workflowShowMinimap]);

  useEffect(() => {
    const pendingSelection = pendingSelectionRef.current;

    pendingSelectionRef.current = null;
    const nextSelectedNodeIds = pendingSelection ?? selectedNodeIds;
    const nextSelectedNodeIdSet = new Set(nextSelectedNodeIds);
    let frameId: number | null = null;

    const lastBuiltModel = lastBuiltModelRef.current;

    if (
      pendingSelection === null &&
      !shouldDeferInitialBuild &&
      lastBuiltModel?.projectGraph === projectGraph &&
      lastBuiltModel.edgeType === edgeType &&
      lastBuiltModel.hasAutoBoard === hasAutoBoard &&
      lastBuiltModel.invocationTemplates === invocationTemplates &&
      lastBuiltModel.reduceMotion === reduceMotion &&
      lastBuiltModel.selectedNodeIds === nextSelectedNodeIds &&
      lastBuiltModel.templateStatus === templateStatus
    ) {
      return undefined;
    }

    const updateModel = () => {
      lastBuiltModelRef.current = {
        edgeType,
        hasAutoBoard,
        invocationTemplates,
        projectGraph,
        reduceMotion,
        selectedNodeIds: nextSelectedNodeIds,
        templateStatus,
      };

      startTransition(() => {
        setFlowModel((current) => {
          const next = buildWorkflowFlowModel({
            document: projectGraph,
            edgeType,
            hasAutoBoard,
            canUseCache,
            isCompact: isLargeGraph,
            invocationTemplates,
            perfSource,
            previousEdges: current?.edges,
            previousNodes: current?.nodes,
            reduceMotion,
            selectedNodeIds: nextSelectedNodeIdSet,
            templateStatus,
            time: timeWorkbenchPerf,
          });

          return { ...next, nodes: withNodeSelection(next.nodes, nextSelectedNodeIdSet) };
        });
      });
    };

    if (shouldDeferInitialBuild) {
      frameId = window.requestAnimationFrame(updateModel);
    } else {
      updateModel();
    }

    if (pendingSelection) {
      reportNodeSelection(pendingSelection);
    }

    return () => {
      if (frameId !== null) {
        window.cancelAnimationFrame(frameId);
      }
    };
  }, [
    canUseCache,
    edgeType,
    hasAutoBoard,
    invocationTemplates,
    isLargeGraph,
    perfSource,
    projectGraph,
    reduceMotion,
    selectedNodeIds,
    shouldDeferInitialBuild,
    templateStatus,
    timeWorkbenchPerf,
  ]);

  useEffect(() => {
    if (!flowInstance) {
      return undefined;
    }

    registerWorkflowFlowInstance(flowInstance);

    return () => {
      releaseWorkflowFlowInstance(flowInstance);
    };
  }, [flowInstance]);

  /** The context-menu node acts alone unless it is part of the current selection. */
  const getActionNodeIds = useCallback(
    (nodeId?: string): string[] => {
      const selectedIds = flowNodes.filter((node) => node.selected).map((node) => node.id);

      if (nodeId && !selectedIds.includes(nodeId)) {
        return [nodeId];
      }

      return selectedIds;
    },
    [flowNodes]
  );

  const copyNodes = useCallback(
    (nodeId?: string) => {
      const copiedCount = copyNodesToClipboard(projectGraph, getActionNodeIds(nodeId));

      if (copiedCount === null) {
        notify.error(t('nodes.branchCopyWhole'));
      } else if (copiedCount > 0) {
        notify.success(t('widgets.workflow.copiedNodes', { count: copiedCount }));
      }
    },
    [getActionNodeIds, notify, projectGraph, t]
  );

  /** At the pointer while it is over the editor and focus is not elsewhere (a palette, menu), else centered. */
  const getPastePlacement = useCallback((): WorkflowPastePlacement | undefined => {
    const container = editorRef.current;

    if (!flowInstance || !container) {
      return undefined;
    }

    const { client, isOverEditor } = pointerRef.current;
    const focused = document.activeElement;
    const isFocusFree = !focused || focused === document.body || container.contains(focused);

    if (client && isOverEditor && isFocusFree) {
      return { align: 'top-left', point: flowInstance.screenToFlowPosition(client) };
    }

    const rect = container.getBoundingClientRect();

    return {
      align: 'center',
      point: flowInstance.screenToFlowPosition({ x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 }),
    };
  }, [flowInstance]);

  const insertSelection = useCallback(
    (elements: ReturnType<typeof buildPasteElements>) => {
      if (elements.nodes.length === 0) {
        return;
      }
      pendingSelectionRef.current = elements.nodes.map((node) => node.id);
      editGraph({ ...elements, type: 'addGraphElements' });
    },
    [editGraph]
  );

  const pasteNodes = useCallback(
    (withConnections: boolean, at?: XYPosition) => {
      insertSelection(
        buildPasteElements({
          placement: at ? { align: 'top-left', point: at } : getPastePlacement(),
          withConnections,
        })
      );
    },
    [insertSelection, getPastePlacement]
  );

  const duplicateNodes = useCallback(
    (nodeId?: string) => {
      const elements = buildDuplicateElements(projectGraph, getActionNodeIds(nodeId));

      if (!elements) {
        notify.error(t('nodes.branchCopyWhole'));
        return;
      }
      insertSelection(elements);
    },
    [insertSelection, getActionNodeIds, notify, projectGraph, t]
  );

  const deleteNodes = useCallback(
    (nodeId?: string) => {
      const nodeIds = getActionNodeIds(nodeId);

      if (nodeIds.length > 0) {
        editGraph({ nodeIds, type: 'removeNodes' });
      }
    },
    [editGraph, getActionNodeIds]
  );

  const addConnector = useCallback(
    (position: XYPosition) => {
      editGraph({ node: buildConnectorNode(position), type: 'addNode' });
    },
    [editGraph]
  );

  const selectAll = () => {
    selectNodes(projectGraph.nodes.map((node) => node.id));
  };

  const deleteSelection = () => {
    const nodeIds = flowNodes.filter((node) => node.selected).map((node) => node.id);
    // Widened as the Delete key's path is, so both delete exactly the edges a selected collapsed edge stands for.
    const edgeIds = withCollapsedEdgeSiblings(
      projectGraph,
      flowEdges.filter((edge) => edge.selected).map((edge) => edge.id)
    );

    if (nodeIds.length > 0) {
      editGraph({ nodeIds, type: 'removeNodes' });
    }

    if (edgeIds.length > 0) {
      editGraph({ edgeIds, type: 'removeEdges' });
    }
  };

  const fitView = useCallback(() => {
    if (!flowInstance) {
      return;
    }
    const duration = reduceMotion ? 0 : 300;
    if (!frames?.length) {
      void flowInstance.fitView({ duration, padding: WORKFLOW_FIT_PADDING });
      return;
    }
    const nodes = flowInstance.getNodes();
    const bounds = withWorkflowGroupBounds(nodes.length ? flowInstance.getNodesBounds(nodes) : null, frames);
    if (bounds) {
      void fitWorkflowBounds(flowInstance, bounds, flowStore.getState(), duration);
    }
  }, [flowInstance, flowStore, frames, reduceMotion]);

  const executeWorkflowHotkey = useEffectEvent((commandId: string) => {
    switch (commandId) {
      case 'workflows.addNode': {
        setAddNodeOpen(true);
        return;
      }
      case 'workflows.copySelection': {
        copyNodes();
        return;
      }
      case 'workflows.pasteSelection': {
        pasteNodes(false);
        return;
      }
      case 'workflows.pasteSelectionWithEdges': {
        pasteNodes(true);
        return;
      }
      case 'workflows.duplicateSelection': {
        duplicateNodes();
        return;
      }
      case 'workflows.selectAll': {
        selectAll();
        return;
      }
      case 'workflows.deleteSelection': {
        deleteSelection();
        return;
      }
      case 'workflows.undo': {
        undo();
        return;
      }
      case 'workflows.redo': {
        redo();
        return;
      }
      case 'workflows.fitView': {
        fitView();
        return;
      }
      case 'workflows.toggleMinimap': {
        ui.setPreferences({ workflowShowMinimap: !workflowShowMinimap });
        return;
      }
    }
  });

  useEffect(() => {
    const disposers = WORKFLOW_HOTKEYS.flatMap(({ defaultKeys, id, ignoreRepeat, titleKey }) => {
      const title = t(titleKey);

      return [
        runtime.commands.register({ handler: () => executeWorkflowHotkey(id), id, title }),
        runtime.hotkeys.register({ commandId: id, defaultKeys: [...defaultKeys], id, ignoreRepeat, title }),
      ];
    });

    return () => {
      disposers.forEach((dispose) => dispose());
    };
  }, [runtime.commands, runtime.hotkeys, t]);

  const getDropBounds = useCallback(
    (id: string, position: XYPosition): WorkflowRect => {
      const size = flowStore.getState().nodeLookup.get(id)?.measured;
      return {
        ...position,
        width: size?.width || UNMEASURED_WORKFLOW_NODE_SIZE.width,
        height: size?.height || UNMEASURED_WORKFLOW_NODE_SIZE.height,
      };
    },
    [flowStore]
  );
  const onNodesChange = useCallback(
    (changes: NodeChange<WorkflowFlowNode>[]) => {
      const removedNodeIds = changes.flatMap((change) => (change.type === 'remove' ? [change.id] : []));

      if (removedNodeIds.length > 0) {
        editGraph({ nodeIds: removedNodeIds, type: 'removeNodes' });
      }

      let droppedPositions: Record<string, XYPosition> | null = null;

      for (const change of changes) {
        if (change.type === 'position' && change.dragging === false && change.position) {
          droppedPositions ??= Object.create(null) as Record<string, XYPosition>;
          droppedPositions[change.id] = frames?.length ? getDropBounds(change.id, change.position) : change.position;
        }
      }

      // One edit for a dragged selection, so the document and the model rebuild once, not once per node.
      if (droppedPositions) {
        editGraph({ fromDrag: true, positions: droppedPositions, type: 'setNodePositions' });
      }

      setFlowModel((current) => (current ? { ...current, nodes: applyNodeChanges(changes, current.nodes) } : current));
    },
    [editGraph, frames, getDropBounds]
  );

  const onEdgesChange = useCallback(
    (changes: EdgeChange<WorkflowFlowEdge>[]) => {
      // Selection changes already keep collapsed siblings together before XYFlow removes the selected edges.
      const removedEdgeIds = changes.flatMap((change) => (change.type === 'remove' ? [change.id] : []));
      if (removedEdgeIds.length > 0) {
        editGraph({ edgeIds: removedEdgeIds, type: 'removeEdges' });
      }

      setFlowModel((current) =>
        current
          ? {
              ...current,
              edges: applyEdgeChanges(
                withCollapsedGroupSelection(projectGraph, changes, current.edges) as EdgeChange<WorkflowFlowEdge>[],
                current.edges
              ),
            }
          : current
      );
    },
    [editGraph, projectGraph]
  );

  // The edge whose end is being dragged; it must not count against its own reconnection.
  const reconnectingEdgeRef = useRef<{ edgeId: string; didReconnect: boolean; startPosition: XYPosition } | null>(null);

  const isValidConnection: IsValidConnection<WorkflowFlowEdge> = useCallback(
    (connection) => {
      if (!connection.sourceHandle || !connection.targetHandle) {
        return false;
      }

      if (!workflowValidateConnections) {
        return true;
      }

      return (
        validateConnection(
          {
            sourceHandle: connection.sourceHandle,
            sourceNodeId: connection.source,
            targetHandle: connection.targetHandle,
            targetNodeId: connection.target,
          },
          projectGraph,
          templates,
          { ignoredEdgeId: reconnectingEdgeRef.current?.edgeId }
        ) === null
      );
    },
    [projectGraph, templates, workflowValidateConnections]
  );

  const onConnect = useCallback(
    (connection: Connection) => {
      const edge = toDocumentEdge(connection);

      if (edge) {
        editGraph({ edge, type: 'addEdge' });
      }
    },
    [editGraph]
  );

  const onReconnectStart = useCallback((event: ReactMouseEvent, edge: WorkflowFlowEdge) => {
    reconnectingEdgeRef.current = {
      didReconnect: false,
      edgeId: edge.id,
      startPosition: { x: event.clientX, y: event.clientY },
    };
  }, []);

  const onReconnect = useCallback(
    (oldEdge: WorkflowFlowEdge, connection: Connection) => {
      const edge = toDocumentEdge(connection);

      // A collapsed edge is never reconnectable (see toFlowEdges); moving it would move one of the edges it draws for.
      if (!edge || oldEdge.data?.collapsedEdgeIds) {
        return;
      }

      if (reconnectingEdgeRef.current?.edgeId === oldEdge.id) {
        reconnectingEdgeRef.current.didReconnect = true;
      }

      const isSameConnection =
        oldEdge.source === edge.source &&
        oldEdge.sourceHandle === edge.sourceHandle &&
        oldEdge.target === edge.target &&
        oldEdge.targetHandle === edge.targetHandle;

      if (!isSameConnection) {
        editGraph({ edge, edgeId: oldEdge.id, type: 'reconnectEdge' });
      }
    },
    [editGraph]
  );

  const onReconnectEnd = useCallback(
    (event: MouseEvent | TouchEvent, edge: WorkflowFlowEdge, _handleType: HandleType, state: FinalConnectionState) => {
      const reconnecting = reconnectingEdgeRef.current;

      reconnectingEdgeRef.current = null;

      if (
        !reconnecting ||
        reconnecting.edgeId !== edge.id ||
        reconnecting.didReconnect ||
        state.toHandle ||
        edge.data?.collapsedEdgeIds
      ) {
        return;
      }

      // Dropping a dragged end on empty canvas disconnects; a click or a rejected handle drop leaves the edge alone.
      const position = getEventClientPosition(event);
      const didMove =
        position !== null &&
        Math.hypot(position.x - reconnecting.startPosition.x, position.y - reconnecting.startPosition.y) >
          RECONNECT_DISCONNECT_DISTANCE_PX;

      if (didMove) {
        editGraph({ edgeIds: [edge.id], type: 'removeEdges' });
      }
    },
    [editGraph]
  );

  const onConnectEnd = useCallback<OnConnectEnd>(
    (event, connectionState) => {
      // xyflow also raises connect-end for a reconnect drag; that gesture is settled by onReconnectEnd.
      if (reconnectingEdgeRef.current) {
        return;
      }

      if (!flowInstance || !(event.target instanceof Element) || !event.target.closest('.react-flow__pane')) {
        return;
      }

      if (connectionState.isValid || connectionState.toHandle || connectionState.toNode) {
        return;
      }

      const handle = connectionState.fromHandle;
      const handleId = handle?.id;
      const nodeId = handle?.nodeId ?? connectionState.fromNode?.id;

      if (!handleId || !nodeId) {
        return;
      }

      const position = getEventClientPosition(event);

      if (!position) {
        return;
      }

      if (handle.type === 'source') {
        const sourceType = getWorkflowSourceFieldType(projectGraph, templates, nodeId, handleId);

        if (sourceType === undefined) {
          return;
        }

        setAddNodeOpen(true, flowInstance.screenToFlowPosition(position), {
          kind: 'source',
          sourceHandle: handleId,
          sourceNodeId: nodeId,
          sourceType,
        });
        return;
      }

      if (handle.type === 'target') {
        const targetType = getWorkflowTargetFieldType(projectGraph, templates, nodeId, handleId);

        if (targetType === undefined) {
          return;
        }

        setAddNodeOpen(true, flowInstance.screenToFlowPosition(position), {
          kind: 'target',
          targetHandle: handleId,
          targetNodeId: nodeId,
          targetType,
        });
      }
    },
    [flowInstance, projectGraph, templates]
  );

  const onNodeContextMenu = useCallback((event: ReactMouseEvent, node: WorkflowFlowNode) => {
    // Media inside the node handled it (with the item menu). React also bubbles events up from portals: a popover,
    // menu or dialog opened from the node keeps its own menu, and the browser's.
    if (event.defaultPrevented || !(event.target instanceof Node && event.currentTarget.contains(event.target))) {
      return;
    }

    event.preventDefault();
    setContextMenu({
      kind: 'node',
      canUpdate:
        node.type === 'invocation' &&
        node.data.template !== null &&
        getNodeUpdateStatus(node.data.documentNode, node.data.template.template) === 'updatable',
      isNodeOpen: node.type === 'invocation' ? node.data.documentNode.data.isOpen : null,
      nodeId: node.id,
      x: event.clientX,
      y: event.clientY,
    });
  }, []);

  const onPaneContextMenu = useCallback(
    (event: ReactMouseEvent | globalThis.MouseEvent) => {
      if (!flowInstance) {
        return;
      }

      event.preventDefault();
      if (
        event.target instanceof Element &&
        event.target.closest('.react-flow__nodesselection') &&
        getActionNodeIds().length > 0
      ) {
        setContextMenu({
          kind: 'node',
          canUpdate: false,
          isNodeOpen: null,
          x: event.clientX,
          y: event.clientY,
        });
        return;
      }

      setContextMenu({
        kind: 'pane',
        position: flowInstance.screenToFlowPosition({ x: event.clientX, y: event.clientY }),
        x: event.clientX,
        y: event.clientY,
      });
    },
    [flowInstance, getActionNodeIds]
  );

  const onEditorContextMenuCapture = useCallback(
    (event: ReactMouseEvent<HTMLDivElement>) => {
      if (
        event.target instanceof Element &&
        event.target.closest('.react-flow__nodesselection') &&
        getActionNodeIds().length > 0
      ) {
        event.preventDefault();
        event.stopPropagation();
        setContextMenu({
          kind: 'node',
          canUpdate: false,
          isNodeOpen: null,
          x: event.clientX,
          y: event.clientY,
        });
      }
    },
    [getActionNodeIds]
  );

  const onNodeClick = useCallback(
    (_: ReactMouseEvent, node: WorkflowFlowNode) => {
      if (tool === 'eraser') {
        eraseElements({ edgeIds: [], nodeIds: [node.id] });
      }
    },
    [eraseElements, tool]
  );

  const onEdgeClick = useCallback(
    (_: ReactMouseEvent, edge: WorkflowFlowEdge) => {
      if (tool === 'eraser') {
        eraseElements({ edgeIds: [edge.id], nodeIds: [] });
      }
    },
    [eraseElements, tool]
  );

  // XYFlow applies the node selection through onNodesChange; the edges' highlight follows it here.
  const onSelectionChange = useCallback(
    ({ nodes }: { nodes: WorkflowFlowNode[] }) =>
      applySelectionToModel(
        getSelectedNodeIdSet(nodes),
        nodes.map((node) => node.id),
        false
      ),
    [applySelectionToModel]
  );

  const onNodeMouseEnter = useCallback((_: ReactMouseEvent, node: WorkflowFlowNode) => {
    reportNodeHover(node.id);
  }, []);

  const onNodeMouseLeave = useCallback((_: ReactMouseEvent, node: WorkflowFlowNode) => {
    if (workflowSelectionStore.getSnapshot().hoveredNodeId === node.id) {
      reportNodeHover(null);
    }
  }, []);
  const onMoveEnd = useCallback(
    (_: MouseEvent | TouchEvent | null, viewport: Viewport) => {
      Object.assign(defaultViewport, viewport);
      setWorkflowViewport(viewportKey, viewport);
    },
    [defaultViewport, viewportKey]
  );
  const onFlowInit = useCallback(
    (instance: WorkflowFlowInstance) => {
      const flowInitMark = 'workflow:react-flow-init';

      markWorkbenchPerf(flowInitMark, perfSource);
      measureWorkbenchPerf(
        'workflow:editor-ready-to-react-flow-init',
        perfReadyMarkRef.current,
        perfSource,
        flowInitMark
      );
      measureWorkbenchPerf(
        'workflow:editor-mounted-to-react-flow-init',
        perfMountMarkRef.current,
        perfSource,
        flowInitMark
      );
      setFlowInstance(instance);

      if (isLargeGraph && !isFullGraphMounted && !hasScheduledFullGraphMountRef.current) {
        hasScheduledFullGraphMountRef.current = true;

        window.setTimeout(() => {
          markWorkbenchPerf('workflow:full-graph-expand-start', perfSource);
          setIsFullGraphMounted(true);
        }, 0);
      }
    },
    [isFullGraphMounted, isLargeGraph, markWorkbenchPerf, measureWorkbenchPerf, perfSource]
  );

  const editorCss = useMemo(
    () => ({
      ...flowThemeCss,
      // The toolbar sets the variable on this element, so an opacity change neither renders the flow nor adds a style.
      '& .react-flow__node': { opacity: `var(${NODE_OPACITY_PROPERTY}, 1)` },
      '& .react-flow__edge .react-flow__edge-path': {
        opacity: 0.38,
        transition: 'opacity var(--wb-motion-duration-fast) ease',
      },
      '& .react-flow__edge.selected .react-flow__edge-path, & .react-flow__edge.workflow-selected-node-edge .react-flow__edge-path, & .react-flow__edge:hover .react-flow__edge-path':
        {
          opacity: 1,
        },
      // Direct child only: the image export's offscreen flow sits in this box too.
      '&[data-node-selected] > .react-flow .react-flow__edge:not(.selected, .workflow-selected-node-edge, :hover) .react-flow__edge-path':
        { opacity: 0.25 },
      '& .react-flow__edge.workflow-selected-node-edge .react-flow__edge-path': {
        animation: 'dashdraw var(--wb-motion-duration-slow) linear var(--wb-motion-animation-iteration-count)',
        strokeDasharray: '5',
      },
      // The edge layer is its own stacking context, so sinking it keeps every edge, even elevated ones, under nodes.
      ...(workflowEdgesBehindNodes ? { '& .react-flow__edges': { zIndex: -1 } } : {}),
      ...(tool === 'eraser'
        ? { '& .react-flow__edge, & .react-flow__node, & .react-flow__pane': { cursor: 'crosshair' } }
        : {}),
      ...(tool === 'lasso' ? { '& .react-flow__pane': { cursor: 'crosshair' } } : {}),
    }),
    [tool, workflowEdgesBehindNodes]
  );
  const panOnDrag = useMemo(() => (tool === 'pan' ? true : [1, 2]), [tool]);
  const proOptions = useMemo(() => ({ hideAttribution: true }), []);
  const flowStyle = useMemo(() => ({ background: 'transparent' }), []);
  const onContextMenuAddConnector = useCallback(
    (position: XYPosition) => {
      addConnector(position);
      setContextMenu(null);
    },
    [addConnector]
  );
  const branchAssignableCount = countBranchAssignableNodes(projectGraph, selectedNodeIds);
  const menuNodeIds =
    projectGraph.branches && contextMenu?.kind === 'node' ? getActionNodeIds(contextMenu.nodeId) : null;
  const menuBranchAssignableCount = countBranchAssignableNodes(projectGraph, menuNodeIds);
  const onContextMenuAssignBranch = useCallback(() => {
    if (menuNodeIds) {
      // Mount a newly selected node's picker closed first, so opening it moves focus into the list.
      flushSync(() => selectNodes(menuNodeIds));
      onBranchPickerChange({ open: true });
    }
  }, [menuNodeIds, onBranchPickerChange, selectNodes]);
  const onContextMenuClose = useCallback(() => setContextMenu(null), []);
  const onContextMenuCopy = useCallback(() => {
    copyNodes(contextMenu?.kind === 'node' ? contextMenu.nodeId : undefined);
    setContextMenu(null);
  }, [contextMenu, copyNodes]);
  const onContextMenuDelete = useCallback(() => {
    deleteNodes(contextMenu?.kind === 'node' ? contextMenu.nodeId : undefined);
    setContextMenu(null);
  }, [contextMenu, deleteNodes]);
  const onContextMenuDuplicate = useCallback(() => {
    duplicateNodes(contextMenu?.kind === 'node' ? contextMenu.nodeId : undefined);
    setContextMenu(null);
  }, [contextMenu, duplicateNodes]);
  const onContextMenuFitSelection = useCallback(() => {
    setContextMenu(null);
    if (!flowInstance || contextMenu?.kind !== 'node') {
      return;
    }

    const bounds = getSelectionBounds(flowInstance, getActionNodeIds(contextMenu.nodeId));
    if (bounds) {
      void fitWorkflowBounds(flowInstance, bounds, flowStore.getState(), reduceMotion ? 0 : 300);
    }
  }, [contextMenu, flowInstance, flowStore, getActionNodeIds, reduceMotion]);
  // Only the empty-canvas menu names a point; others paste centered, never on the nodes they were opened on.
  const onContextMenuPaste = useCallback<WorkflowContextMenuPaste>(
    (withConnections, position) => {
      pasteNodes(withConnections, position);
      setContextMenu(null);
    },
    [pasteNodes]
  );
  const onEditorPointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    pointerRef.current = { client: { x: event.clientX, y: event.clientY }, isOverEditor: true };
  }, []);
  const onEditorPointerLeave = useCallback(() => {
    pointerRef.current = { ...pointerRef.current, isOverEditor: false };
  }, []);
  const onContextMenuToggleOpen = useCallback(() => {
    if (contextMenu?.kind === 'node' && contextMenu.nodeId && contextMenu.isNodeOpen !== null) {
      editGraph({ isOpen: !contextMenu.isNodeOpen, nodeId: contextMenu.nodeId, type: 'setNodeIsOpen' });
    }

    setContextMenu(null);
  }, [contextMenu, editGraph]);
  const onContextMenuUpdate = useCallback(() => {
    if (contextMenu?.kind === 'node' && contextMenu.nodeId) {
      editGraph({ nodeIds: [contextMenu.nodeId], templates, type: 'updateNodes' });
    }

    setContextMenu(null);
  }, [contextMenu, editGraph, templates]);
  // Keyed by the id list, so edits and moves that keep the node set hand the minimap the same array.
  const invocationNodeIdKey = useMemo(
    () =>
      projectGraph.nodes
        .filter((node) => node.type === 'invocation')
        .map((node) => node.id)
        .join('\n'),
    [projectGraph.nodes]
  );
  const invocationNodeIds = useMemo(
    () => (invocationNodeIdKey ? invocationNodeIdKey.split('\n') : []),
    [invocationNodeIdKey]
  );
  const updatableNodeCount = useMemo(
    () => getUpdatableNodeIds(projectGraph, templates).length,
    [projectGraph, templates]
  );
  // No id list: the reducer already skips every node that cannot move.
  const onUpdateNodes = useCallback(() => editGraph({ templates, type: 'updateNodes' }), [editGraph, templates]);
  const arrangeScope: 'all' | 'selection' | null =
    selectedNodeIds.length > 1 ? 'selection' : projectGraph.nodes.length > 1 ? 'all' : null;
  const onArrangeNodes = useCallback(() => {
    if (!flowInstance || arrangeScope === null) {
      return;
    }

    const { bounds, positions } = getArrangedLayout(
      projectGraph.nodes,
      projectGraph.edges,
      arrangeScope === 'selection' ? new Set(selectedNodeIds) : null,
      new Map(flowInstance.getNodes().map((node) => [node.id, node.measured]))
    );

    editGraph({
      type: 'setNodePositions',
      positions: frames?.length
        ? Object.fromEntries(Object.entries(positions).map(([id, pos]) => [id, getDropBounds(id, pos)]))
        : positions,
    });
    // The flow shows the new positions after the model rebuilds; the bounds are known now, so fit them directly.
    void fitWorkflowBounds(flowInstance, bounds, flowStore.getState(), reduceMotion ? 0 : 300);
  }, [
    arrangeScope,
    frames,
    getDropBounds,
    editGraph,
    flowInstance,
    flowStore,
    projectGraph.edges,
    projectGraph.nodes,
    reduceMotion,
    selectedNodeIds,
  ]);

  if (isPreparing) {
    return <WorkflowEditorPreparingState edgeCount={projectGraph.edges.length} nodeCount={projectGraph.nodes.length} />;
  }

  if (mountViewport === undefined) {
    return <Box ref={mountContainerRef} bg="bg.inset" h="full" w="full" />;
  }

  const boundaries = (
    <LoopBodyBoundaryOverlay branches={projectGraph.branches} edges={projectGraph.edges} nodes={projectGraph.nodes} />
  );
  return (
    <Box
      ref={attachEditorElement}
      bg="bg.inset"
      css={editorCss}
      data-node-selected={selectedNodeIds.length > 0 ? '' : undefined}
      h="full"
      position="relative"
      w="full"
      onContextMenuCapture={onEditorContextMenuCapture}
      onPointerEnter={onEditorPointerMove}
      onPointerLeave={onEditorPointerLeave}
      onPointerMove={onEditorPointerMove}
      {...pointerToolHandlers}
    >
      {flowInstance ? (
        <WorkflowPngExportRegistration
          complete={onExportComplete}
          prepare={onExportPrepare}
          getBounds={getExportBounds}
        />
      ) : null}
      {branchAssignableCount > 0 ? (
        <BranchAssignment
          disabled={branchAssignableCount !== selectedNodeIds.length}
          graph={projectGraph}
          nodeIds={selectedNodeIds}
          open={branchPickerSelection === selectedNodeIds}
          onOpenChange={onBranchPickerChange}
        />
      ) : null}
      <ReactFlow<WorkflowFlowNode, WorkflowFlowEdge>
        colorMode={getFlowColorMode(themeId)}
        connectionLineType={edgeType === 'step' ? ConnectionLineType.Step : ConnectionLineType.Bezier}
        defaultEdgeOptions={DEFAULT_EDGE_OPTIONS}
        defaultViewport={defaultViewport}
        deleteKeyCode={DELETE_KEY_CODES}
        elevateEdgesOnSelect={!workflowEdgesBehindNodes}
        edges={renderedFlowEdges}
        edgeTypes={edgeTypes}
        isValidConnection={isValidConnection}
        maxZoom={MAX_ZOOM}
        minZoom={MIN_ZOOM}
        nodes={displayedNodes}
        nodeTypes={nodeTypes}
        onlyRenderVisibleElements={isLargeGraph}
        panOnDrag={panOnDrag}
        proOptions={proOptions}
        selectionMode={SelectionMode.Partial}
        selectionOnDrag={tool === 'box-select'}
        snapGrid={SNAP_GRID}
        snapToGrid={workflowSnapToGrid || isSnapHeld}
        style={flowStyle}
        onConnect={onConnect}
        onConnectEnd={onConnectEnd}
        onReconnect={onReconnect}
        onReconnectEnd={onReconnectEnd}
        onReconnectStart={onReconnectStart}
        onEdgeClick={onEdgeClick}
        onEdgesChange={onEdgesChange}
        onInit={onFlowInit}
        onNodeClick={onNodeClick}
        onNodeContextMenu={onNodeContextMenu}
        onNodeMouseEnter={onNodeMouseEnter}
        onNodeMouseLeave={onNodeMouseLeave}
        onNodesChange={onNodesChange}
        onMoveEnd={onMoveEnd}
        onPaneContextMenu={onPaneContextMenu}
        onSelectionChange={onSelectionChange}
      >
        <Background
          bgColor="var(--xy-background-color)"
          color="var(--wb-flow-grid)"
          gap={GRID_SIZE}
          id={`workflow-grid-${backgroundId}`}
          size={1.5}
          variant={BackgroundVariant.Dots}
        />
        {boundaries}
        {frames?.length ? <groupFrames.Deferred fallback={null} render={renderGroupFrames} /> : null}
        <WorkflowEditorToolbar
          arrangeScope={arrangeScope}
          getEditorElement={getEditorElement}
          tool={tool}
          updatableNodeCount={updatableNodeCount}
          onGroupSelection={groupableSelection ? openGroup : undefined}
          onArrangeNodes={onArrangeNodes}
          onFitView={fitView}
          onToolChange={setTool}
          onUpdateNodes={onUpdateNodes}
        />
        {/* An empty graph's minimap is a bare panel that reads as a broken element. */}
        {workflowShowMinimap && projectGraph.nodes.length > 0 && (!isLargeGraph || isMinimapReady) ? (
          <WorkflowEditorMiniMap nodeIds={invocationNodeIds} />
        ) : null}
      </ReactFlow>
      {ExportView ? (
        <ExportView
          containerRef={exportRef}
          frames={frames}
          colorMode={getFlowColorMode(themeId)}
          defaultEdgeOptions={DEFAULT_EDGE_OPTIONS}
          edges={flowEdges}
          edgeTypes={edgeTypes}
          nodes={flowNodes}
          nodeTypes={nodeTypes}
          style={flowStyle}
        >
          {boundaries}
        </ExportView>
      ) : null}
      {flowInstance ? (
        <WorkflowSelectionRequestRuntime
          fitOnMount={fitOnMount}
          flowInstance={flowInstance}
          frames={frames}
          isLargeGraph={isLargeGraph}
          projectId={projectId}
          reduceMotion={reduceMotion}
          selectNodes={selectNodes}
          workflowId={workflowId}
        />
      ) : null}
      {groupMembers && (
        <RenameDialog
          initialName=""
          isOpen
          label={t('widgets.workflow.toolbar.groupName')}
          title={t('widgets.workflow.toolbar.groupSelectedNodes')}
          submitLabel={t('widgets.workflow.toolbar.createGroup')}
          cancelLabel={t('common.cancel')}
          onClose={closeGroup}
          onSubmit={createGroup}
        />
      )}
      {lassoOverlay}
      {eraserOverlay}
      <NodeContextMenu
        canPaste={hasClipboardNodes}
        menuState={contextMenu}
        onAddConnector={onContextMenuAddConnector}
        onClose={onContextMenuClose}
        onCopy={onContextMenuCopy}
        onDelete={onContextMenuDelete}
        onDuplicate={onContextMenuDuplicate}
        onFitSelection={onContextMenuFitSelection}
        onPaste={onContextMenuPaste}
        onToggleOpen={onContextMenuToggleOpen}
        onUpdate={onContextMenuUpdate}
      >
        {menuNodeIds && menuBranchAssignableCount > 0 ? (
          <MenuActionItem
            icon={WorkflowIcon}
            value="assign-branch"
            label={t('nodes.assignBranch')}
            unavailableReason={
              menuBranchAssignableCount === menuNodeIds.length ? undefined : t('nodes.branchAssignmentUnavailable')
            }
            onSelect={onContextMenuAssignBranch}
          />
        ) : null}
      </NodeContextMenu>
    </Box>
  );
};

export const WorkflowEditorView = ({ runtime }: { runtime: WorkflowRuntimeApi }) => {
  // Each project workflow is its own editor mount with its own flow store: a shared store would notify the outgoing
  // flow's nodes of the incoming flow's updates as they unmount. Growing past the large-graph size keeps the mount.
  const flowIdentity = useWorkflowProjectSelector(
    (project) => `${runtime.instanceId}:${project.id}:${project.activeWorkflowId}`
  );

  useEffect(() => {
    ensureInvocationTemplatesLoaded();
  }, []);

  return (
    <Flex direction="column" h="full" minH="0" w="full">
      <Box flex="1" minH="0" position="relative">
        <ReactFlowProvider key={flowIdentity}>
          <WorkflowFlow runtime={runtime} />
        </ReactFlowProvider>
      </Box>
    </Flex>
  );
};

const WorkflowPngExportRegistration = ({
  complete,
  prepare,
  getBounds,
}: Parameters<typeof registerWorkflowPngExportHost>[0]) => {
  useMountEffect(() => registerWorkflowPngExportHost({ complete, prepare, getBounds }));
  return null;
};
