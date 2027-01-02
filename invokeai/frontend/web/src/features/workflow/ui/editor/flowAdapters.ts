import type {
  FieldType,
  FieldInputTemplate,
  FieldOutputTemplate,
  InvocationTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowConnectorNode,
  WorkflowCurrentImageNode,
  WorkflowEdge,
  WorkflowInvocationNode,
  WorkflowNode,
  WorkflowNotesNode,
  WorkflowRect,
} from '@features/workflow/contracts';
import type { Edge as FlowEdge, Node as FlowNode } from '@xyflow/react';
import type { CSSProperties } from 'react';

import { LOOP_LINKAGE_STROKE } from '@features/workflow/ui/loopLinkage';
import {
  CONNECTOR_INPUT_HANDLE,
  CONNECTOR_OUTPUT_HANDLE,
  createWorkflowGraphIndex,
  getBridgingConnectorIds,
  getFieldTypeColor,
  getFieldTypeLabel,
  getEdgesWithLoopLinkageAliases,
  getForLoopBodyBoundaries,
  getNodeInputTemplates,
  getWorkflowSourceFieldType,
  getWorkflowTargetFieldType,
  judgeWorkflowFields,
  unionWorkflowBounds,
  type WorkflowGraphIndex,
  type WorkflowNodeFieldStates,
} from '@features/workflow/utility';

/** Rebuilds from the document, keeping unchanged identities and selection; nodes need no workbench subscriptions. */

/** A node without a template is unknown only once templates have loaded; until then it is waiting. */
export type InvocationTemplateStatus = 'error' | 'loaded' | 'loading';

export type InvocationFlowNode = FlowNode<
  {
    canUseCache: boolean;
    documentNode: WorkflowInvocationNode;
    connectedSourceHandles: string[];
    connectedTargetHandles: readonly string[];
    /** Every input a stored edge targets, even one the compiler resolves to nothing: those handles stay mounted. */
    edgedTargetHandles: readonly string[];
    exposedFieldNames: string[];
    /** Null without a template. */
    fieldStates: WorkflowNodeFieldStates | null;
    /** Large workflows render unselected nodes without field controls until selected. */
    isCompact: boolean;
    template: InvocationNodeTemplateView | null;
    templateStatus: InvocationTemplateStatus;
  },
  'invocation'
>;
export type NotesFlowNode = FlowNode<{ documentNode: WorkflowNotesNode }, 'notes'>;
export type CurrentImageFlowNode = FlowNode<{ documentNode: WorkflowCurrentImageNode }, 'current_image'>;
export type ConnectorFlowNode = FlowNode<
  { documentNode: WorkflowConnectorNode; inputFieldType: FieldType | null; outputFieldType: FieldType | null },
  'connector'
>;
export type WorkflowFlowNode = InvocationFlowNode | NotesFlowNode | CurrentImageFlowNode | ConnectorFlowNode;

const EMPTY_NAMES: string[] = [];
const EMPTY_NODE_IDS = new Set<string>();
const NO_TEMPLATES: InvocationTemplates = {};
const SELECTED_NODE_EDGE_CLASS = 'workflow-selected-node-edge';
const SELECTED_NODE_EDGE_STYLE: CSSProperties = { strokeWidth: 2 };

const sameNames = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((name, i) => name === b[i]);

export interface InvocationNodeTemplateView {
  inputTemplates: FieldInputTemplate[];
  outputTemplates: FieldOutputTemplate[];
  template: InvocationTemplate;
}

const sortByUiOrder = <T extends { uiOrder?: number | null }>(templates: T[]): T[] =>
  [...templates].sort((a, b) => (a.uiOrder ?? Number.MAX_SAFE_INTEGER) - (b.uiOrder ?? Number.MAX_SAFE_INTEGER));

const createInvocationNodeTemplateView = (
  template: InvocationTemplate,
  inputs: FieldInputTemplate[] = Object.values(template.inputs)
): InvocationNodeTemplateView => ({
  inputTemplates: sortByUiOrder(inputs.filter((input) => !input.uiHidden)),
  outputTemplates: Object.values(template.outputs),
  template,
});

const dynamicTemplateViewCache = new WeakMap<
  InvocationTemplate,
  WeakMap<NonNullable<WorkflowInvocationNode['data']['dynamicInputTemplates']>, InvocationNodeTemplateView>
>();

const getInvocationNodeTemplateView = (
  template: InvocationNodeTemplateView,
  node: WorkflowInvocationNode
): InvocationNodeTemplateView => {
  const { dynamicInputTemplates } = node.data;

  if (!dynamicInputTemplates || Object.keys(dynamicInputTemplates).length === 0) {
    return template;
  }

  let cached = dynamicTemplateViewCache.get(template.template);

  if (!cached) {
    cached = new WeakMap();
    dynamicTemplateViewCache.set(template.template, cached);
  }

  const existing = cached.get(dynamicInputTemplates);

  if (existing) {
    return existing;
  }

  const view = createInvocationNodeTemplateView(template.template, getNodeInputTemplates(node, template.template));
  cached.set(dynamicInputTemplates, view);

  return view;
};

const templateViewCache = new WeakMap<InvocationTemplates, Map<string, InvocationNodeTemplateView>>();

const getInvocationNodeTemplateViews = (
  templates: InvocationTemplates | undefined
): Map<string, InvocationNodeTemplateView> => {
  if (!templates) {
    return new Map();
  }

  const cached = templateViewCache.get(templates);

  if (cached) {
    return cached;
  }

  const views = new Map<string, InvocationNodeTemplateView>();

  for (const template of Object.values(templates)) {
    views.set(template.type, createInvocationNodeTemplateView(template));
  }

  templateViewCache.set(templates, views);

  return views;
};

const getConnectedSourceHandlesByNode = (document: ProjectGraphState): Map<string, string[]> => {
  const byNode = new Map<string, string[]>();

  for (const edge of document.edges) {
    const handles = byNode.get(edge.source);

    if (handles) {
      handles.push(edge.sourceHandle);
    } else {
      byNode.set(edge.source, [edge.sourceHandle]);
    }
  }

  for (const handles of byNode.values()) {
    handles.sort();
  }

  return byNode;
};

const getEdgedTargetHandlesByNode = (document: ProjectGraphState): Map<string, string[]> => {
  const byNode = new Map<string, string[]>();

  for (const edge of document.edges) {
    if (!edge.targetHandle) {
      continue;
    }

    const names = byNode.get(edge.target);

    if (!names) {
      byNode.set(edge.target, [edge.targetHandle]);
    } else if (!names.includes(edge.targetHandle)) {
      names.push(edge.targetHandle);
    }
  }

  for (const names of byNode.values()) {
    names.sort();
  }

  return byNode;
};

const getExposedFieldsByNode = (document: ProjectGraphState): Map<string, string[]> => {
  const byNode = new Map<string, string[]>();

  for (const element of Object.values(document.form.elements)) {
    if (element.type === 'node-field') {
      const { fieldName, nodeId } = element.data.fieldIdentifier;

      const fields = byNode.get(nodeId);

      if (fields) {
        fields.push(fieldName);
      } else {
        byNode.set(nodeId, [fieldName]);
      }
    }
  }

  for (const fields of byNode.values()) {
    fields.sort();
  }

  return byNode;
};

/** The previous array when every element is unchanged, so a rebuild that changes nothing keeps xyflow's input. */
const reuseUnchanged = <T>(next: T[], previous: readonly T[]): T[] =>
  next.length === previous.length && next.every((item, index) => item === previous[index]) ? (previous as T[]) : next;

export const toFlowNodes = (
  document: ProjectGraphState,
  previousNodes: WorkflowFlowNode[] = [],
  templates?: InvocationTemplates,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges),
  isCompact = false,
  canUseCache = false,
  templateStatus: InvocationTemplateStatus = 'loaded',
  hasAutoBoard = false
): WorkflowFlowNode[] => {
  const previousById = new Map(previousNodes.map((node) => [node.id, node]));
  const judgement = judgeWorkflowFields(document, templates ?? NO_TEMPLATES, { hasAutoBoard });
  const connectedSourcesByNode = getConnectedSourceHandlesByNode(document);
  const edgedHandlesByNode = getEdgedTargetHandlesByNode(document);
  const exposedByNode = getExposedFieldsByNode(document);
  const templateViews = getInvocationNodeTemplateViews(templates);

  const nodes = document.nodes.map((documentNode): WorkflowFlowNode => {
    const previous = previousById.get(documentNode.id);
    const selected = previous?.selected ?? false;
    // Rebuilt nodes keep their measured size so xyflow does not treat them as unmeasured (0x0) until remeasured.
    const measured = previous?.measured;

    if (documentNode.type === 'invocation') {
      const connectedSourceHandles = connectedSourcesByNode.get(documentNode.id) ?? EMPTY_NAMES;
      const connectedTargetHandles = judgement.connectedInputs.get(documentNode.id) ?? EMPTY_NAMES;
      const edgedTargetHandles = edgedHandlesByNode.get(documentNode.id) ?? EMPTY_NAMES;
      const exposedFieldNames = exposedByNode.get(documentNode.id) ?? EMPTY_NAMES;
      const baseTemplate = templateViews.get(documentNode.data.type);
      const template = baseTemplate ? getInvocationNodeTemplateView(baseTemplate, documentNode) : null;
      const fieldStates = judgement.nodes.get(documentNode.id) ?? null;

      if (
        previous?.type === 'invocation' &&
        previous.data.canUseCache === canUseCache &&
        previous.data.documentNode === documentNode &&
        previous.data.fieldStates === fieldStates &&
        previous.data.isCompact === isCompact &&
        previous.data.template === template &&
        previous.data.templateStatus === templateStatus &&
        sameNames(previous.data.connectedSourceHandles, connectedSourceHandles) &&
        sameNames(previous.data.connectedTargetHandles, connectedTargetHandles) &&
        sameNames(previous.data.edgedTargetHandles, edgedTargetHandles) &&
        sameNames(previous.data.exposedFieldNames, exposedFieldNames)
      ) {
        return previous;
      }

      return {
        data: {
          canUseCache,
          connectedSourceHandles,
          connectedTargetHandles,
          documentNode,
          edgedTargetHandles,
          exposedFieldNames,
          fieldStates,
          isCompact,
          template,
          templateStatus,
        },
        id: documentNode.id,
        measured,
        position: documentNode.position,
        selected,
        type: 'invocation' as const,
      };
    }

    if (documentNode.type === 'notes') {
      if (previous?.type === 'notes' && previous.data.documentNode === documentNode) {
        return previous;
      }

      return {
        data: { documentNode },
        id: documentNode.id,
        measured,
        position: documentNode.position,
        selected,
        type: 'notes' as const,
      };
    }

    if (documentNode.type === 'connector') {
      const inputFieldType = templates
        ? (getWorkflowTargetFieldType(document, templates, documentNode.id, CONNECTOR_INPUT_HANDLE, index) ?? null)
        : null;
      const outputFieldType = templates
        ? (getWorkflowSourceFieldType(document, templates, documentNode.id, CONNECTOR_OUTPUT_HANDLE, index) ?? null)
        : null;

      if (
        previous?.type === 'connector' &&
        previous.data.documentNode === documentNode &&
        previous.data.inputFieldType === inputFieldType &&
        previous.data.outputFieldType === outputFieldType
      ) {
        return previous;
      }

      return {
        data: { documentNode, inputFieldType, outputFieldType },
        id: documentNode.id,
        measured,
        position: documentNode.position,
        selected,
        type: 'connector' as const,
      };
    }

    if (previous?.type === 'current_image' && previous.data.documentNode === documentNode) {
      return previous;
    }

    return {
      data: { documentNode },
      id: documentNode.id,
      measured,
      position: documentNode.position,
      selected,
      type: 'current_image' as const,
    };
  });

  return reuseUnchanged(nodes, previousNodes);
};

export const withNodeSelection = (nodes: WorkflowFlowNode[], selectedIds: Set<string>): WorkflowFlowNode[] => {
  const next = nodes.map((node) => {
    const selected = selectedIds.has(node.id);

    if ((node.selected ?? false) === selected) {
      return node;
    }

    // Narrowed per branch so TS keeps the node type / data correlation through the spread.
    if (node.type === 'invocation') {
      return { ...node, selected };
    }

    if (node.type === 'notes') {
      return { ...node, selected };
    }

    if (node.type === 'connector') {
      return { ...node, selected };
    }

    return { ...node, selected };
  });

  return reuseUnchanged(next, nodes);
};

export type FlowEdgeType = 'default' | 'step';
export type WorkflowFlowEdgeType = FlowEdgeType | 'loop_linkage';

/** The edge component names the edge from these facts, so the copy follows the UI language. */
export interface WorkflowEdgeData extends Record<string, unknown> {
  /** On the one edge drawn between two collapsed nodes: every document edge it stands for, itself first. */
  collapsedEdgeIds?: string[];
  /** The carried field type's name; null for a loop linkage or a type no template declares. */
  fieldTypeLabel: string | null;
  pathType: FlowEdgeType;
  isBatch?: boolean;
  isLoopLinkage?: boolean;
  stroke: string;
  strokeDasharray?: string;
  strokeWidth: number;
}

export type WorkflowFlowEdge = FlowEdge<WorkflowEdgeData, WorkflowFlowEdgeType>;

const UNKNOWN_EDGE_DATA = (pathType: FlowEdgeType): WorkflowEdgeData => ({
  fieldTypeLabel: null,
  pathType,
  stroke: 'var(--xy-edge-stroke)',
  strokeWidth: 2,
});

const getWorkflowEdgeFieldType = (
  document: ProjectGraphState,
  templates: InvocationTemplates | undefined,
  edge: WorkflowEdge,
  index: WorkflowGraphIndex
): FieldType | null => {
  if (!templates) {
    return null;
  }

  return (
    getWorkflowSourceFieldType(document, templates, edge.source, edge.sourceHandle, index) ??
    getWorkflowTargetFieldType(document, templates, edge.target, edge.targetHandle, index) ??
    null
  );
};

export const getWorkflowEdgeData = (
  document: ProjectGraphState,
  edge: WorkflowEdge,
  pathType: FlowEdgeType,
  templates?: InvocationTemplates,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): WorkflowEdgeData => {
  if (edge.type === 'loop_linkage') {
    return {
      fieldTypeLabel: null,
      isLoopLinkage: true,
      pathType,
      stroke: LOOP_LINKAGE_STROKE,
      strokeDasharray: '6 4',
      strokeWidth: 2,
    };
  }

  const fieldType = getWorkflowEdgeFieldType(document, templates, edge, index);

  if (!fieldType) {
    return UNKNOWN_EDGE_DATA(pathType);
  }

  const strokeDasharray = fieldType.batch
    ? '2 5'
    : fieldType.cardinality === 'COLLECTION'
      ? '8 4'
      : fieldType.cardinality === 'SINGLE_OR_COLLECTION'
        ? '8 3 2 3'
        : undefined;

  return {
    fieldTypeLabel: getFieldTypeLabel(fieldType),
    isBatch: fieldType.batch,
    pathType,
    stroke: getFieldTypeColor(fieldType),
    strokeDasharray,
    strokeWidth: fieldType.cardinality === 'SINGLE' && !fieldType.batch ? 2 : 2.5,
  };
};

const isSameEdgeData = (a: WorkflowEdgeData | undefined, b: WorkflowEdgeData): boolean =>
  sameNames(a?.collapsedEdgeIds ?? EMPTY_NAMES, b.collapsedEdgeIds ?? EMPTY_NAMES) &&
  a?.fieldTypeLabel === b.fieldTypeLabel &&
  a.isBatch === b.isBatch &&
  a.isLoopLinkage === b.isLoopLinkage &&
  a.pathType === b.pathType &&
  a.stroke === b.stroke &&
  a.strokeDasharray === b.strokeDasharray &&
  a.strokeWidth === b.strokeWidth;

const isCollapsedInvocation = (node: WorkflowNode | undefined): boolean =>
  node?.type === 'invocation' && !node.data.isOpen;

export interface CollapsedEdgeLayout {
  collapsedNodeIds: ReadonlySet<string>;
  /** Each edge between two collapsed nodes, keyed to all edges between that pair in document order; the first draws. */
  groupByEdge: ReadonlyMap<string, readonly string[]>;
}

const NO_COLLAPSED_EDGES: CollapsedEdgeLayout = { collapsedNodeIds: new Set(), groupByEdge: new Map() };
const collapsedEdgeLayoutCache = new WeakMap<
  ProjectGraphState['nodes'],
  { edges: ProjectGraphState['edges']; layout: CollapsedEdgeLayout }
>();

/** Cached per document nodes and edges, which change identity only when the graph changes. */
export const getCollapsedEdgeLayout = (document: Pick<ProjectGraphState, 'edges' | 'nodes'>): CollapsedEdgeLayout => {
  const cached = collapsedEdgeLayoutCache.get(document.nodes);

  if (cached?.edges === document.edges) {
    return cached.layout;
  }

  const collapsedNodeIds = new Set(document.nodes.filter(isCollapsedInvocation).map((node) => node.id));
  const groups = new Map<string, string[]>();

  if (collapsedNodeIds.size > 0) {
    for (const edge of document.edges) {
      if (edge.type !== 'loop_linkage' && collapsedNodeIds.has(edge.source) && collapsedNodeIds.has(edge.target)) {
        const key = `${edge.source}\u0000${edge.target}`;
        const group = groups.get(key);

        if (group) {
          group.push(edge.id);
        } else {
          groups.set(key, [edge.id]);
        }
      }
    }
  }

  const groupByEdge = new Map<string, readonly string[]>();

  for (const ids of groups.values()) {
    for (const id of ids) {
      groupByEdge.set(id, ids);
    }
  }

  const layout = collapsedNodeIds.size > 0 ? { collapsedNodeIds, groupByEdge } : NO_COLLAPSED_EDGES;
  collapsedEdgeLayoutCache.set(document.nodes, { edges: document.edges, layout });

  return layout;
};

export const withCollapsedEdgeSiblings = (
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  edgeIds: readonly string[]
): string[] => {
  const { groupByEdge } = getCollapsedEdgeLayout(document);

  return groupByEdge.size === 0 ? [...edgeIds] : [...new Set(edgeIds.flatMap((id) => groupByEdge.get(id) ?? [id]))];
};

/**
 * A collapsed group follows its drawn edge. Changes to hidden members are dropped: xyflow reports them only because
 * their state differs, and they would overturn the drawn edge.
 */
export const withCollapsedGroupSelection = <Change extends { id?: string; type: string }>(
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  changes: readonly Change[],
  edges: readonly { id: string; selected?: boolean }[]
): (Change | { id: string; selected: boolean; type: 'select' })[] => {
  const { groupByEdge } = getCollapsedEdgeLayout(document);

  if (groupByEdge.size === 0 || !changes.some((change) => change.type === 'select')) {
    return [...changes];
  }

  const drawnChanges = new Map<string, boolean>();
  const touchedGroups = new Set<readonly string[]>();
  const kept = changes.filter((change) => {
    const group = change.type === 'select' && change.id !== undefined ? groupByEdge.get(change.id) : undefined;

    if (!group) {
      return true;
    }

    touchedGroups.add(group);

    if (group[0] === change.id) {
      drawnChanges.set(change.id, (change as unknown as { selected: boolean }).selected);
      return true;
    }

    return false;
  });

  if (touchedGroups.size === 0) {
    return kept;
  }

  const isSelected = new Map(edges.map((edge) => [edge.id, edge.selected ?? false]));
  const memberChanges: { id: string; selected: boolean; type: 'select' }[] = [];

  for (const group of touchedGroups) {
    const drawnId = group[0]!;
    const selected = drawnChanges.get(drawnId) ?? isSelected.get(drawnId) ?? false;

    for (const id of group.slice(1)) {
      if ((isSelected.get(id) ?? false) !== selected) {
        memberChanges.push({ id, selected, type: 'select' });
      }
    }
  }

  return [...kept, ...memberChanges];
};

/** An end at a collapsed node's merged port stands for every field, so it cannot be dragged; an open end can. */
const getReconnectableEnds = (
  edge: WorkflowEdge,
  collapsedNodeIds: ReadonlySet<string>
): WorkflowFlowEdge['reconnectable'] => {
  const isSourceCollapsed = collapsedNodeIds.has(edge.source);
  const isTargetCollapsed = collapsedNodeIds.has(edge.target);

  return isSourceCollapsed && isTargetCollapsed
    ? false
    : isSourceCollapsed
      ? 'target'
      : isTargetCollapsed
        ? 'source'
        : undefined;
};

export const toFlowEdges = (
  document: ProjectGraphState,
  previousEdges: WorkflowFlowEdge[] = [],
  edgeType: FlowEdgeType = 'default',
  selectedNodeIds: Set<string> = EMPTY_NODE_IDS,
  templates?: InvocationTemplates,
  reduceMotion = false,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): WorkflowFlowEdge[] => {
  const previousById = new Map(previousEdges.map((edge) => [edge.id, edge]));
  const { collapsedNodeIds, groupByEdge } = getCollapsedEdgeLayout(document);

  const edges = getEdgesWithLoopLinkageAliases(document.nodes, document.edges, index).map((edge) => {
    const previous = previousById.get(edge.id);
    const collapsedGroup = groupByEdge.get(edge.id);
    const hidden = collapsedGroup !== undefined && collapsedGroup[0] !== edge.id ? true : undefined;
    const typedData = getWorkflowEdgeData(document, edge, edgeType, templates, index);
    // The edge keeps its own type data, so a view drawing every node open (the image export) draws it as itself.
    const data: WorkflowEdgeData = collapsedGroup ? { ...typedData, collapsedEdgeIds: [...collapsedGroup] } : typedData;
    const reconnectable = getReconnectableEnds(edge, collapsedNodeIds);
    const selected = collapsedGroup
      ? collapsedGroup.some((id) => previousById.get(id)?.selected)
      : (previous?.selected ?? false);
    const flowType: WorkflowFlowEdgeType = edge.type === 'loop_linkage' ? 'loop_linkage' : edgeType;
    const isConnectedToSelectedNode = selectedNodeIds.has(edge.source) || selectedNodeIds.has(edge.target);
    const animated = isConnectedToSelectedNode && !reduceMotion ? true : undefined;
    const className = isConnectedToSelectedNode ? SELECTED_NODE_EDGE_CLASS : undefined;
    const style = isConnectedToSelectedNode ? SELECTED_NODE_EDGE_STYLE : undefined;

    if (
      previous &&
      previous.type === flowType &&
      previous.source === edge.source &&
      previous.sourceHandle === edge.sourceHandle &&
      previous.target === edge.target &&
      previous.targetHandle === edge.targetHandle &&
      previous.animated === animated &&
      previous.className === className &&
      previous.hidden === hidden &&
      previous.reconnectable === reconnectable &&
      (previous.selected ?? false) === selected &&
      isSameEdgeData(previous.data, data) &&
      previous.style === style
    ) {
      return previous;
    }

    return {
      id: edge.id,
      animated,
      className,
      data,
      hidden,
      reconnectable,
      selected,
      source: edge.source,
      sourceHandle: edge.sourceHandle,
      style,
      target: edge.target,
      targetHandle: edge.targetHandle,
      type: flowType,
    };
  });

  return reuseUnchanged(edges, previousEdges);
};

export const BODY_BOUNDARY_PADDING = 24;

// Persisted graphs may carry unvalidated branch metadata.
type GroupGraph = Pick<ProjectGraphState, 'nodes' | 'edges'> & { branches?: unknown };

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const isNodeIds = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((id) => typeof id === 'string');

export const getGroupSelection = ({ nodes, edges, branches }: GroupGraph, selection: string[]) => {
  if (!selection.length) {
    return null;
  }
  const loops = getForLoopBodyBoundaries(nodes, edges);
  if (selection.length === 1 && !loops.length && !branches) {
    return null;
  }
  const index = createWorkflowGraphIndex(nodes, edges);
  const { nodesById } = index;
  const ids = new Set(selection);
  const boundaryIds = new Set<string>();
  const bodies = loops.map(({ bodyNodeIds }) => ({ members: bodyNodeIds, outlined: bodyNodeIds }));
  // A branch owns both arms, including members with no data edges.
  for (const [owner, pair] of Object.entries(isRecord(branches) ? branches : {})) {
    if (
      !isRecord(pair) ||
      typeof pair.return_id !== 'string' ||
      !isNodeIds(pair.true_members) ||
      !isNodeIds(pair.false_members)
    ) {
      continue;
    }
    const entry = nodesById.get(owner);
    const join = nodesById.get(pair.return_id);
    if (
      entry?.type !== 'invocation' ||
      entry.data.type !== 'branch' ||
      join?.type !== 'invocation' ||
      join.data.type !== 'branch_return'
    ) {
      continue;
    }
    const outlined = [...pair.true_members, ...pair.false_members].filter((id) => nodesById.has(id));
    bodies.push({ members: [owner, pair.return_id, ...outlined], outlined });
  }

  // Selected connectors can trigger a body even when they lead to an endpoint outside its outline.
  const connectors = selection.map((id) => nodesById.get(id)).filter((node) => node?.type === 'connector');
  const byNode = new Map<string, typeof bodies>();
  for (const body of bodies) {
    const triggers = connectors.length
      ? [...body.members, ...getBridgingConnectorIds(connectors, index, new Set(body.members))]
      : body.members;
    for (const id of triggers) {
      const containing = byNode.get(id);
      if (containing) {
        containing.push(body);
      } else {
        byNode.set(id, [body]);
      }
    }
  }
  // Follow shared members transitively, including loops inside branch arms.
  const bodyIds = new Set<string>();
  const pending = new Set(bodies);
  for (const id of ids) {
    const node = nodesById.get(id);
    if (!node || node.visualGroup) {
      return null;
    }
    for (const body of byNode.get(id) ?? []) {
      if (pending.delete(body)) {
        for (const member of body.members) {
          ids.add(member);
          bodyIds.add(member);
        }
        body.outlined.forEach((member) => boundaryIds.add(member));
      }
    }
  }

  if (ids.size < 2) {
    return null;
  }
  // Include the remaining bridges after all overlapping bodies have expanded.
  if (bodyIds.size) {
    for (const id of getBridgingConnectorIds(nodes, index, bodyIds)) {
      if (nodesById.get(id)?.visualGroup) {
        return null;
      }
      ids.add(id);
    }
  }
  return { nodeIds: [...ids], boundaryIds: [...boundaryIds] };
};

export const getGroupBounds = (
  { nodeIds, boundaryIds }: NonNullable<ReturnType<typeof getGroupSelection>>,
  measure: (ids: string[]) => WorkflowRect | null
) => {
  const bounds = measure(nodeIds);
  if (!bounds || !boundaryIds.length) {
    return bounds;
  }
  const body = boundaryIds.length === nodeIds.length ? bounds : measure(boundaryIds);
  if (!body) {
    return null;
  }
  const padding = BODY_BOUNDARY_PADDING;
  // The caption sits above the dashed outline, below the group's drag handle.
  return unionWorkflowBounds(bounds, {
    x: body.x - padding,
    y: body.y - 2 * padding,
    width: body.width + 2 * padding,
    height: body.height + 3 * padding,
  });
};
