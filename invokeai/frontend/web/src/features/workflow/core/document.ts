import type { SeedMode } from '@platform/core/seed';

import { createItemId } from '@platform/browser/randomUuid';

import type {
  ContainerFormElement,
  FieldIdentifier,
  InvocationTemplate,
  InvocationTemplates,
  NodeFieldFormElement,
  ProjectGraphState,
  WorkflowBranches,
  WorkflowCurrentImageNode,
  WorkflowConnectorNode,
  WorkflowEdge,
  WorkflowFieldInstance,
  WorkflowForm,
  WorkflowFormElement,
  WorkflowInvocationNode,
  WorkflowMetadata,
  WorkflowNode,
  WorkflowNotesNode,
  WorkflowRect,
  WorkflowVisualGroup,
  XYPosition,
} from './types';

import { isWorkflowGeneratorVariant } from './batch';
import {
  beginCallSavedWorkflowSwitch,
  CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX,
  clearSavedWorkflowDynamicFields,
  setCallSavedWorkflowStatus,
  syncCallSavedWorkflowFields,
  type SavedWorkflowDynamicField,
} from './callSavedWorkflow';
import {
  getConnectorDeletionSpliceConnections,
  getBridgingConnectorIds,
  type ResolvedConnectorSource,
  resolveWorkflowEdgeSourceIndexed,
} from './connectors';
import { isHiDiffusionNode, isHiDiffusionRatioField, normalizeHiDiffusionInputs } from './fields';
import { getForLoopBodyBoundaries, LOOP_LINKAGE_FIELD } from './forLoops';
import { createWorkflowGraphIndex, type WorkflowGraphIndex } from './graphIndex';
import { isInvocationNode, isNotesNode, isWorkflowBranches, normalizeCurrentImageSize } from './types';
import { canBeBranchMember } from './validation';

const now = (): string => new Date().toISOString();

export const createWorkflowId = (prefix: string): string => createItemId(prefix);

export const createWorkflowForm = (): WorkflowForm => {
  const rootElementId = createWorkflowId('container');
  const root: ContainerFormElement = {
    data: { children: [], layout: 'column' },
    id: rootElementId,
    type: 'container',
  };

  return { elements: { [rootElementId]: root }, rootElementId };
};

export const createProjectGraph = (id: string, name = 'Untitled Workflow'): ProjectGraphState => ({
  author: '',
  contact: '',
  description: '',
  edges: [],
  form: createWorkflowForm(),
  id,
  name,
  nodes: [],
  notes: '',
  tags: '',
  updatedAt: now(),
  version: 2,
  workflowVersion: '1.0.0',
});

export const cloneProjectGraph = (document: ProjectGraphState): ProjectGraphState => structuredClone(document);

export type WorkflowGraphElements = Pick<ProjectGraphState, 'branches' | 'nodes' | 'edges'>;

export const WORKFLOW_BRANCH_ARMS = ['true', 'false'] as const;
type WorkflowBranchArm = (typeof WORKFLOW_BRANCH_ARMS)[number];

export const countBranchAssignableNodes = (
  { branches, nodes, edges }: WorkflowGraphElements,
  nodeIds: readonly string[] | null
): number => {
  if (!nodeIds?.length || !branches || !Object.keys(branches).length) {
    return 0;
  }
  const { nodesById } = createWorkflowGraphIndex(nodes, edges);
  return nodeIds.reduce((count, id) => {
    const node = nodesById.get(id);
    return node && canBeBranchMember(node) ? count + 1 : count;
  }, 0);
};

const isBranchPair = (entry: WorkflowNode | undefined, join: WorkflowNode | undefined): boolean =>
  entry?.type === 'invocation' &&
  entry.data.type === 'branch' &&
  join?.type === 'invocation' &&
  join.data.type === 'branch_return';

export const getWorkflowBranchPairs = (
  { branches, nodes, edges }: WorkflowGraphElements,
  index?: WorkflowGraphIndex
) => {
  if (!branches) {
    return [];
  }
  const { nodesById } = index ?? createWorkflowGraphIndex(nodes, edges);
  return Object.entries(branches).map(([ownerId, pair], index) => {
    const entry = nodesById.get(ownerId);
    const join = nodesById.get(pair.return_id);
    const position = index + 1;
    return {
      ownerId,
      pair,
      position,
      branchName: entry?.data.label.trim(),
      complete: isBranchPair(entry, join),
    };
  });
};

export const getWorkflowBranchNodes = (document: WorkflowGraphElements, index: WorkflowGraphIndex) => {
  const branchNodes = new Map<string, { branchPosition: number; branchName?: string; branchArm?: WorkflowBranchArm }>();
  for (const { ownerId, pair, branchName, position: branchPosition } of getWorkflowBranchPairs(document, index)) {
    branchNodes.set(ownerId, { branchPosition });
    branchNodes.set(pair.return_id, { branchName, branchPosition });
    for (const branchArm of WORKFLOW_BRANCH_ARMS) {
      const member = { branchName, branchArm, branchPosition };
      for (const id of pair[`${branchArm}_members`]) {
        branchNodes.set(id, member);
      }
    }
  }
  return branchNodes;
};

export interface WorkflowBranchBody {
  arm: WorkflowBranchArm;
  bodyNodeIds: string[];
  branchName?: string;
  ownerId: string;
  position: number;
}

export const getWorkflowBranchBodies = (document: WorkflowGraphElements): WorkflowBranchBody[] => {
  const bodies: WorkflowBranchBody[] = [];
  for (const { ownerId, pair, branchName, position } of getWorkflowBranchPairs(document)) {
    for (const arm of WORKFLOW_BRANCH_ARMS) {
      const bodyNodeIds = pair[`${arm}_members`];
      if (bodyNodeIds.length) {
        bodies.push({ arm, bodyNodeIds, branchName, ownerId, position });
      }
    }
  }
  return bodies;
};

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null;

// Persisted graphs may carry unvalidated branch metadata.
type GroupGraph = Pick<ProjectGraphState, 'nodes' | 'edges'> & { branches?: unknown };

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
  for (const [owner, pair] of Object.entries(isRecord(branches) && !Array.isArray(branches) ? branches : {})) {
    if (
      !isRecord(pair) ||
      Array.isArray(pair) ||
      typeof pair.return_id !== 'string' ||
      !isNodeIds(pair.true_members) ||
      !isNodeIds(pair.false_members)
    ) {
      continue;
    }
    const entry = nodesById.get(owner);
    const join = nodesById.get(pair.return_id);
    if (!isBranchPair(entry, join)) {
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

export interface WorkflowGraphSelection extends WorkflowGraphElements {
  /** Wires from outside the selection, kept only when pasting with connections. */
  incomingEdges: WorkflowEdge[];
}

const isLoopLinkageEdge = (edge: WorkflowEdge): boolean =>
  edge.type === 'loop_linkage' || edge.targetHandle === LOOP_LINKAGE_FIELD;

export const getWorkflowGraphSelection = (
  document: ProjectGraphState,
  selectedIds: ReadonlySet<string>,
  mode: 'copy' | 'duplicate' = 'copy'
): WorkflowGraphSelection | null => {
  const index = createWorkflowGraphIndex(document.nodes, document.edges);
  const bridges = getBridgingConnectorIds(document.nodes, index, selectedIds);
  const nodes = document.nodes.filter(({ id }) => selectedIds.has(id) || bridges.has(id));
  const copiedIds = new Set(nodes.map(({ id }) => id));
  const branches = new Map<string, WorkflowBranches[string]>();
  const pairedReturns = new Set<string>();
  for (const [owner, pair] of Object.entries(document.branches ?? {})) {
    const paired = copiedIds.has(owner);
    if (paired !== copiedIds.has(pair.return_id)) {
      return null;
    }
    if (!paired && mode === 'copy') {
      continue;
    }
    const true_members = pair.true_members.filter((id) => copiedIds.has(id));
    const false_members = pair.false_members.filter((id) => copiedIds.has(id));
    if (paired || true_members.length || false_members.length) {
      branches.set(owner, { return_id: pair.return_id, true_members, false_members });
      pairedReturns.add(pair.return_id);
    }
  }
  for (const node of nodes) {
    if (
      isInvocationNode(node) &&
      ((node.data.type === 'branch' && !branches.has(node.id)) ||
        (node.data.type === 'branch_return' && !pairedReturns.has(node.id)))
    ) {
      return null;
    }
  }
  const edges: WorkflowEdge[] = [];
  const incomingEdges: WorkflowEdge[] = [];

  for (const edge of document.edges) {
    if (!copiedIds.has(edge.target)) {
      continue;
    }

    if (copiedIds.has(edge.source)) {
      edges.push(edge);
    } else if (mode === 'copy' && !isLoopLinkageEdge(edge)) {
      // A For links to exactly one ForReturn, so a pasted ForReturn never takes the original's linkage.
      incomingEdges.push(edge);
    }
  }

  return { edges, incomingEdges, nodes, ...(branches.size && { branches: Object.fromEntries(branches) }) };
};

export const cloneWorkflowGraphElements = (
  selection: WorkflowGraphSelection,
  offset: XYPosition,
  withConnections = false
): WorkflowGraphElements => {
  const { nodes, edges, branches } = structuredClone({
    nodes: selection.nodes,
    edges: withConnections ? [...selection.edges, ...selection.incomingEdges] : selection.edges,
    branches: selection.branches,
  });
  const ids = new Map<string, string>();
  for (const node of nodes) {
    const id = createWorkflowId(node.type === 'invocation' ? node.data.type : node.type);
    ids.set(node.id, id);
    node.id = id;
    node.position = { x: node.position.x + offset.x, y: node.position.y + offset.y };
    // A pasted fragment starts unattached, including when its source lives in this same workflow.
    delete node.visualGroup;
  }
  // Every internal endpoint was selected. Incoming edges retain their outside source.
  const remap = (id: string) => ids.get(id) ?? id;
  for (const edge of edges) {
    edge.id = createWorkflowId('edge');
    edge.source = remap(edge.source);
    edge.target = remap(edge.target);
  }
  if (!branches) {
    return { edges, nodes };
  }
  return {
    edges,
    nodes,
    branches: Object.fromEntries(
      Object.entries(branches).map(([id, pair]) => [
        remap(id),
        {
          return_id: remap(pair.return_id),
          true_members: pair.true_members.map(remap),
          false_members: pair.false_members.map(remap),
        },
      ])
    ),
  };
};

export const UNMEASURED_WORKFLOW_NODE_SIZE = { height: 160, width: 288 };

export const isWorkflowGroupFrame = (value: unknown): value is WorkflowVisualGroup =>
  isRecord(value) &&
  typeof value.id === 'string' &&
  !!value.id.trim() &&
  typeof value.label === 'string' &&
  !!value.label.trim() &&
  Number.isFinite(value.x) &&
  Number.isFinite(value.y) &&
  typeof value.width === 'number' &&
  Number.isFinite(value.width) &&
  value.width > 0 &&
  typeof value.height === 'number' &&
  Number.isFinite(value.height) &&
  value.height > 0;

const frameAround = (bounds: WorkflowRect): WorkflowRect => ({
  x: bounds.x - 16,
  y: bounds.y - 48,
  width: bounds.width + 32,
  height: bounds.height + 64,
});

// Early group documents kept membership on nodes without storing a frame or measured node sizes.
export const restoreWorkflowGroupFrames = (doc: ProjectGraphState): ProjectGraphState => {
  const stored = new Set(doc.visualGroups?.map((group) => group.id));
  const missing = new Map<string, WorkflowVisualGroup>();
  for (const node of doc.nodes) {
    const group = node.visualGroup;
    if (!group || stored.has(group.id)) {
      continue;
    }
    const bounds = frameAround({ ...node.position, ...UNMEASURED_WORKFLOW_NODE_SIZE });
    const previous = missing.get(group.id);
    if (!previous) {
      missing.set(group.id, { ...group, ...bounds });
    } else {
      Object.assign(previous, unionWorkflowBounds(previous, bounds));
    }
  }
  return missing.size ? { ...doc, visualGroups: [...(doc.visualGroups ?? []), ...missing.values()] } : doc;
};

export const unionWorkflowBounds = (a: WorkflowRect, b: WorkflowRect): WorkflowRect => {
  const x = Math.min(a.x, b.x),
    y = Math.min(a.y, b.y);
  return {
    x,
    y,
    width: Math.max(a.x + a.width, b.x + b.width) - x,
    height: Math.max(a.y + a.height, b.y + b.height) - y,
  };
};

export const withWorkflowGroupBounds = (
  nodes: WorkflowRect | null,
  groups?: readonly WorkflowRect[]
): WorkflowRect | null =>
  groups?.reduce<WorkflowRect | null>(
    (bounds, group) => (bounds ? unionWorkflowBounds(bounds, group) : group),
    nodes
  ) ?? nodes;

const groupAtDrop = (rect: WorkflowRect, currentId: string | undefined, frames: WorkflowVisualGroup[]) => {
  const right = rect.x + rect.width,
    bottom = rect.y + rect.height;
  const current = frames.find((frame) => frame.id === currentId);
  if (
    current &&
    right > current.x &&
    rect.x < current.x + current.width &&
    bottom > current.y &&
    rect.y < current.y + current.height
  ) {
    return current;
  }
  return frames.find(
    (frame) =>
      rect.x >= frame.x && rect.y >= frame.y && right <= frame.x + frame.width && bottom <= frame.y + frame.height
  );
};

const isNodeLike = (value: unknown): boolean =>
  isRecord(value) &&
  typeof value.id === 'string' &&
  typeof value.type === 'string' &&
  (value.visualGroup === undefined ||
    (isRecord(value.visualGroup) &&
      typeof value.visualGroup.id === 'string' &&
      value.visualGroup.id.trim().length > 0 &&
      typeof value.visualGroup.label === 'string' &&
      value.visualGroup.label.trim().length > 0)) &&
  isRecord(value.position) &&
  typeof value.position.x === 'number' &&
  typeof value.position.y === 'number' &&
  isRecord(value.data) &&
  (value.type !== 'invocation' || (typeof value.data.type === 'string' && isRecord(value.data.inputs)));

const isFormElementLike = (value: unknown): boolean => {
  if (!isRecord(value) || typeof value.id !== 'string' || typeof value.type !== 'string') {
    return false;
  }

  const data = value.data;

  switch (value.type) {
    case 'container':
      return (
        isRecord(data) &&
        (data.layout === 'row' || data.layout === 'column') &&
        Array.isArray(data.children) &&
        data.children.every((child) => typeof child === 'string')
      );
    case 'node-field':
      return (
        isRecord(data) &&
        isRecord(data.fieldIdentifier) &&
        typeof data.fieldIdentifier.nodeId === 'string' &&
        typeof data.fieldIdentifier.fieldName === 'string'
      );
    case 'heading':
    case 'text':
      return isRecord(data) && typeof data.content === 'string';
    case 'divider':
      return true;
    default:
      return false;
  }
};

const isEdgeLike = (value: unknown): boolean =>
  isRecord(value) &&
  typeof value.id === 'string' &&
  typeof value.source === 'string' &&
  typeof value.target === 'string';

const isFormLike = (value: unknown): boolean =>
  isRecord(value) &&
  typeof value.rootElementId === 'string' &&
  isRecord(value.elements) &&
  isRecord(value.elements[value.rootElementId]) &&
  (value.elements[value.rootElementId] as Record<string, unknown>).type === 'container' &&
  Object.values(value.elements).every(isFormElementLike);

const METADATA_KEYS = ['author', 'contact', 'description', 'name', 'notes', 'tags', 'workflowVersion'] as const;

/**
 * Reads a persisted version-2 document. Authored content lacking the editor's structure is refused (`null`), never
 * replaced; only missing metadata strings are filled in.
 */
export const readPersistedProjectGraph = (candidate: unknown): ProjectGraphState | null => {
  if (
    !isRecord(candidate) ||
    candidate.version !== 2 ||
    typeof candidate.id !== 'string' ||
    candidate.id.length === 0 ||
    !Array.isArray(candidate.nodes) ||
    !candidate.nodes.every(isNodeLike) ||
    (candidate.visualGroups !== undefined &&
      (!Array.isArray(candidate.visualGroups) ||
        !candidate.visualGroups.every(isWorkflowGroupFrame) ||
        new Set(candidate.visualGroups.map((group) => group.id)).size !== candidate.visualGroups.length)) ||
    !Array.isArray(candidate.edges) ||
    !candidate.edges.every(isEdgeLike) ||
    (candidate.branches !== undefined && !isWorkflowBranches(candidate.branches)) ||
    !isFormLike(candidate.form)
  ) {
    return null;
  }

  if (METADATA_KEYS.every((key) => typeof candidate[key] === 'string') && typeof candidate.updatedAt === 'string') {
    return restoreWorkflowGroupFrames(candidate as unknown as ProjectGraphState);
  }

  const filled: Record<string, unknown> = { ...candidate };

  for (const key of METADATA_KEYS) {
    if (typeof filled[key] !== 'string') {
      filled[key] = key === 'workflowVersion' ? '1.0.0' : '';
    }
  }

  if (typeof filled.updatedAt !== 'string') {
    filled.updatedAt = now();
  }

  return restoreWorkflowGroupFrames(filled as unknown as ProjectGraphState);
};

/** Before version 2 only the empty Phase-1 placeholder was persisted; any other unrecognised graph is refused. */
export const readLegacyPlaceholderGraph = (candidate: unknown): ProjectGraphState | null => {
  if (!isRecord(candidate)) {
    return createProjectGraph(createWorkflowId('workflow'));
  }

  const hasAuthoredContent = Array.isArray(candidate.nodes)
    ? candidate.nodes.length > 0
    : candidate.nodes !== undefined;

  if ((candidate.version !== undefined && candidate.version !== 1) || hasAuthoredContent) {
    return null;
  }

  return createProjectGraph(
    typeof candidate.id === 'string' && candidate.id ? candidate.id : createWorkflowId('workflow')
  );
};

/** Nodes whose whole purpose is a gallery image start saving to the gallery; every other output stays intermediate. */
const GALLERY_OUTPUT_NODE_TYPES: ReadonlySet<string> = new Set(['save_image', 'save_image_to_file']);

export const buildInvocationNode = (template: InvocationTemplate, position: XYPosition): WorkflowInvocationNode => {
  const inputs: Record<string, WorkflowFieldInstance> = {};

  for (const inputTemplate of Object.values(template.inputs)) {
    inputs[inputTemplate.name] = {
      label: '',
      name: inputTemplate.name,
      value: inputTemplate.default === undefined ? undefined : structuredClone(inputTemplate.default),
    };
  }

  return {
    data: {
      inputs,
      isIntermediate: !GALLERY_OUTPUT_NODE_TYPES.has(template.type),
      isOpen: true,
      label: '',
      nodePack: template.nodePack,
      notes: '',
      type: template.type,
      useCache: template.useCache,
      version: template.version,
      ...(template.type === 'call_saved_workflow' ? { callSavedWorkflowStatus: 'ready' as const } : {}),
    },
    id: createWorkflowId(template.type),
    position,
    type: 'invocation',
  };
};

export const buildNotesNode = (position: XYPosition): WorkflowNotesNode => ({
  data: { label: 'Notes', notes: '' },
  id: createWorkflowId('notes'),
  position,
  type: 'notes',
});

export const buildCurrentImageNode = (position: XYPosition): WorkflowCurrentImageNode => ({
  data: { label: 'Current Image' },
  id: createWorkflowId('current-image'),
  position,
  type: 'current_image',
});

export const buildConnectorNode = (position: XYPosition): WorkflowConnectorNode => ({
  data: { label: '' },
  id: createWorkflowId('connector'),
  position,
  type: 'connector',
});

const getRootContainer = (form: WorkflowForm): ContainerFormElement => {
  const root = form.elements[form.rootElementId];

  if (root?.type === 'container') {
    return root;
  }

  // A malformed form (bad import, old persistence) recovers as an empty root.
  const recovered = createWorkflowForm();

  return recovered.elements[recovered.rootElementId] as ContainerFormElement;
};

const collectDescendantIds = (form: WorkflowForm, elementId: string): string[] => {
  const element = form.elements[elementId];

  if (!element || element.type !== 'container') {
    return [elementId];
  }

  return [elementId, ...element.data.children.flatMap((childId) => collectDescendantIds(form, childId))];
};

const appendToRoot = (form: WorkflowForm, element: WorkflowFormElement): WorkflowForm => {
  const root = getRootContainer(form);
  const rooted = { ...element, parentId: root.id };

  return {
    elements: {
      ...form.elements,
      [root.id]: { ...root, data: { ...root.data, children: [...root.data.children, rooted.id] } },
      [rooted.id]: rooted,
    },
    rootElementId: root.id,
  };
};

const removeFormElement = (form: WorkflowForm, elementId: string): WorkflowForm => {
  if (elementId === form.rootElementId || !form.elements[elementId]) {
    return form;
  }

  const removedIds = new Set(collectDescendantIds(form, elementId));
  const elements: Record<string, WorkflowFormElement> = {};

  for (const [id, element] of Object.entries(form.elements)) {
    if (removedIds.has(id)) {
      continue;
    }

    elements[id] =
      element.type === 'container'
        ? {
            ...element,
            data: { ...element.data, children: element.data.children.filter((childId) => !removedIds.has(childId)) },
          }
        : element;
  }

  return { ...form, elements };
};

/** No-ops on unknown ids, non-container targets, or a container dropped into its own subtree. */
const moveFormElementTo = (form: WorkflowForm, elementId: string, parentId: string, index: number): WorkflowForm => {
  const element = form.elements[elementId];
  const nextParent = form.elements[parentId];

  if (
    !element ||
    elementId === form.rootElementId ||
    !nextParent ||
    nextParent.type !== 'container' ||
    collectDescendantIds(form, elementId).includes(parentId)
  ) {
    return form;
  }

  const previousParent = element.parentId ? form.elements[element.parentId] : undefined;

  if (!previousParent || previousParent.type !== 'container') {
    return form;
  }

  const previousIndex = previousParent.data.children.indexOf(elementId);
  const withoutElement = previousParent.data.children.filter((childId) => childId !== elementId);
  // Removing the element above the drop point shifts the target index back one.
  const adjustedIndex =
    previousParent.id === nextParent.id && previousIndex !== -1 && previousIndex < index ? index - 1 : index;
  const targetChildren = previousParent.id === nextParent.id ? withoutElement : [...nextParent.data.children];
  const clampedIndex = Math.min(Math.max(0, adjustedIndex), targetChildren.length);

  targetChildren.splice(clampedIndex, 0, elementId);

  const elements: Record<string, WorkflowFormElement> = {
    ...form.elements,
    [elementId]: { ...element, parentId: nextParent.id },
    [previousParent.id]: { ...previousParent, data: { ...previousParent.data, children: withoutElement } },
  };

  elements[nextParent.id] = {
    ...(elements[nextParent.id] as ContainerFormElement),
    data: { ...(elements[nextParent.id] as ContainerFormElement).data, children: targetChildren },
  };

  return { ...form, elements };
};

const moveFormElement = (form: WorkflowForm, elementId: string, direction: -1 | 1): WorkflowForm => {
  const element = form.elements[elementId];
  const parent = element?.parentId ? form.elements[element.parentId] : getRootContainer(form);

  if (!element || !parent || parent.type !== 'container') {
    return form;
  }

  const index = parent.data.children.indexOf(elementId);
  const nextIndex = index + direction;

  if (index === -1 || nextIndex < 0 || nextIndex >= parent.data.children.length) {
    return form;
  }

  const children = [...parent.data.children];

  children[index] = children[nextIndex] as string;
  children[nextIndex] = elementId;

  return {
    ...form,
    elements: { ...form.elements, [parent.id]: { ...parent, data: { ...parent.data, children } } },
  };
};

export const findNodeFieldElement = (
  form: WorkflowForm,
  fieldIdentifier: FieldIdentifier
): WorkflowFormElement | undefined =>
  Object.values(form.elements).find(
    (element) =>
      element.type === 'node-field' &&
      element.data.fieldIdentifier.nodeId === fieldIdentifier.nodeId &&
      element.data.fieldIdentifier.fieldName === fieldIdentifier.fieldName
  );

export const isFieldExposed = (form: WorkflowForm, fieldIdentifier: FieldIdentifier): boolean =>
  findNodeFieldElement(form, fieldIdentifier) !== undefined;

const removeNodeFieldElements = (form: WorkflowForm, removedNodeIds: Set<string>): WorkflowForm =>
  Object.values(form.elements)
    .filter((element) => element.type === 'node-field' && removedNodeIds.has(element.data.fieldIdentifier.nodeId))
    .reduce((nextForm, element) => removeFormElement(nextForm, element.id), form);

export type WorkflowNodeUpdateStatus = 'current' | 'updatable' | 'incompatible' | 'newer';

type Version = [number, number, number];

/** `1.2.3`, with an optional `v`, a missing patch, or a prerelease tag (custom node packs use them). */
const parseVersion = (version: string): Version | null => {
  const match = /^v?(\d+)\.(\d+)(?:\.(\d+))?(?:[-+][\w.-]+)?$/.exec(version.trim());

  return match ? [Number(match[1]), Number(match[2]), Number(match[3] ?? 0)] : null;
};

const compareVersions = (a: Version, b: Version): number => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

/** Only a same-major template merges safely: a major bump means a value-preserving merge would leave it invalid. */
export const getNodeUpdateStatus = (
  node: WorkflowInvocationNode,
  template: InvocationTemplate
): WorkflowNodeUpdateStatus => {
  if (node.data.type !== template.type) {
    return 'incompatible';
  }

  if (node.data.version === template.version) {
    return 'current';
  }

  const nodeVersion = parseVersion(node.data.version);
  const templateVersion = parseVersion(template.version);

  if (!nodeVersion || !templateVersion || nodeVersion[0] !== templateVersion[0]) {
    return 'incompatible';
  }

  const order = compareVersions(nodeVersion, templateVersion);

  return order === 0 ? 'current' : order > 0 ? 'newer' : 'updatable';
};

/** Node types whose undeclared inputs the backend accepts (`extra='allow'`), so an update must carry them over. */
const EXTRA_INPUT_NODE_TYPES = new Set(['core_metadata']);

export const nodeAcceptsExtraInputs = (type: string): boolean => EXTRA_INPUT_NODE_TYPES.has(type);

interface InvocationNodeUpdate {
  node: WorkflowInvocationNode;
  droppedInputNames: string[];
  /** Inputs whose exposed form elements now belong to another input (`collection` → `images`). */
  renamedInputs: Record<string, string>;
}

/** Unversioned execution graphs need the same value migration as older authored workflows. */
export const migrateImageCollectionInputValues = (
  inputs: Record<string, WorkflowFieldInstance>,
  template: InvocationTemplate,
  isCollectionConnected: boolean
): void => {
  const collection = inputs.collection;
  const images = inputs.images;

  if (
    images &&
    collection &&
    Array.isArray(collection.value) &&
    !(Array.isArray(images.value) && images.value.length > 0) &&
    !isCollectionConnected
  ) {
    inputs.images = { ...images, value: collection.value };
    inputs.collection = { ...collection, value: structuredClone(template.inputs.collection?.default) };
  }
};

export const migrateMiniMaxH3NumFramesValue = (
  inputs: Record<string, WorkflowFieldInstance>,
  template: InvocationTemplate
): void => {
  const frames = inputs.num_frames;
  const frameTemplate = template.inputs.num_frames;

  if (frames && frameTemplate?.options && typeof frames.value === 'number') {
    const choice = String(frames.value);

    inputs.num_frames = {
      ...frames,
      value: frameTemplate.options.includes(choice) ? choice : frameTemplate.default,
    };
  }
};

/** Template defaults under the node's own values; undeclared inputs drop (dynamic and extra aside); the id stays. */
const updateInvocationNodeToTemplate = (
  node: WorkflowInvocationNode,
  template: InvocationTemplate,
  connectedInputNames: ReadonlySet<string>
): InvocationNodeUpdate => {
  const fresh = buildInvocationNode(template, node.position);
  const inputs: Record<string, WorkflowFieldInstance> = {};
  const renamedInputs: Record<string, string> = {};
  const droppedInputNames: string[] = [];

  for (const [name, freshInstance] of Object.entries(fresh.data.inputs)) {
    const existing = node.data.inputs[name];

    inputs[name] = existing
      ? { ...freshInstance, ...existing, value: existing.value === undefined ? freshInstance.value : existing.value }
      : freshInstance;
  }

  for (const [name, instance] of Object.entries(node.data.inputs)) {
    if (name in inputs) {
      continue;
    }

    if (
      nodeAcceptsExtraInputs(node.data.type) ||
      node.data.dynamicInputTemplates?.[name] !== undefined ||
      name.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX)
    ) {
      inputs[name] = instance;
    } else {
      droppedInputNames.push(name);
    }
  }

  if (isHiDiffusionNode(node.data.type) && template.inputs.hidiffusion_auto_ratios) {
    normalizeHiDiffusionInputs(inputs, node.data.inputs, connectedInputNames);
  }

  const sourceVersion = parseVersion(node.data.version);

  // `image_collection` 1.0.2 moved its direct list from `collection` to `images`; a connected `collection` keeps
  // feeding the node and is left alone.
  if (node.data.type === 'image_collection' && sourceVersion && compareVersions(sourceVersion, [1, 0, 2]) < 0) {
    if (inputs.images) {
      renamedInputs.collection = 'images';
    }
    migrateImageCollectionInputValues(inputs, template, connectedInputNames.has('collection'));
  }

  // `minimax_h3_denoise` 1.3.0 turned the free frame count into a choice list; a count still on the grid becomes that
  // choice, anything else falls back to the default.
  if (node.data.type === 'minimax_h3_denoise' && sourceVersion && compareVersions(sourceVersion, [1, 3, 0]) < 0) {
    migrateMiniMaxH3NumFramesValue(inputs, template);
  }

  return {
    droppedInputNames,
    node: { ...node, data: { ...node.data, inputs, version: template.version } },
    renamedInputs,
  };
};

export interface WorkflowNodesUpdate {
  document: ProjectGraphState;
  updatedNodeIds: string[];
  /** Nodes whose template is newer by a major or older than the node; they need deleting and re-adding. */
  skippedNodeIds: string[];
  droppedEdgeIds: string[];
  droppedFormElementIds: string[];
}

export const getUpdatableNodeIds = (document: Pick<ProjectGraphState, 'nodes'>, templates: InvocationTemplates) =>
  document.nodes.flatMap((node) => {
    const template = isInvocationNode(node) ? templates[node.data.type] : undefined;

    return isInvocationNode(node) && template && getNodeUpdateStatus(node, template) === 'updatable' ? [node.id] : [];
  });

/** Returns the same document when nothing changed. */
export const updateWorkflowNodes = (
  document: ProjectGraphState,
  templates: InvocationTemplates,
  nodeIds?: readonly string[]
): WorkflowNodesUpdate => {
  const wanted = nodeIds ? new Set(nodeIds) : null;
  const updatedNodeIds: string[] = [];
  const skippedNodeIds: string[] = [];
  const droppedByNode = new Map<string, Set<string>>();
  const renamedByNode = new Map<string, Record<string, string>>();
  // One pass over the edges; a per-node scan is quadratic on the large graphs the load path opens.
  const connectedInputsByNode = new Map<string, Set<string>>();

  for (const edge of document.edges) {
    if (edge.targetHandle) {
      const handles = connectedInputsByNode.get(edge.target) ?? new Set<string>();

      handles.add(edge.targetHandle);
      connectedInputsByNode.set(edge.target, handles);
    }
  }

  const nodes = document.nodes.map((node) => {
    if (!isInvocationNode(node) || (wanted && !wanted.has(node.id))) {
      return node;
    }

    const template = templates[node.data.type];

    if (!template) {
      return node;
    }

    const status = getNodeUpdateStatus(node, template);

    if (status === 'current') {
      return node;
    }

    if (status !== 'updatable') {
      skippedNodeIds.push(node.id);
      return node;
    }

    const update = updateInvocationNodeToTemplate(node, template, connectedInputsByNode.get(node.id) ?? new Set());

    updatedNodeIds.push(node.id);

    if (update.droppedInputNames.length > 0) {
      droppedByNode.set(node.id, new Set(update.droppedInputNames));
    }

    if (Object.keys(update.renamedInputs).length > 0) {
      renamedByNode.set(node.id, update.renamedInputs);
    }

    return update.node;
  });

  if (updatedNodeIds.length === 0) {
    return { document, droppedEdgeIds: [], droppedFormElementIds: [], skippedNodeIds, updatedNodeIds };
  }

  const droppedEdgeIds = document.edges
    .filter((edge) => edge.targetHandle && droppedByNode.get(edge.target)?.has(edge.targetHandle))
    .map((edge) => edge.id);
  const droppedEdgeIdSet = new Set(droppedEdgeIds);
  const edges = document.edges.filter((edge) => !droppedEdgeIdSet.has(edge.id));
  const droppedFormElementIds: string[] = [];
  let form = document.form;

  for (const element of Object.values(document.form.elements)) {
    if (element.type !== 'node-field') {
      continue;
    }

    const { fieldName, nodeId } = element.data.fieldIdentifier;
    const renamedTo = renamedByNode.get(nodeId)?.[fieldName];

    if (renamedTo) {
      // The renamed input may already be exposed; one element per field keeps the form lookups unambiguous.
      if (findNodeFieldElement(form, { fieldName: renamedTo, nodeId })) {
        form = removeFormElement(form, element.id);
      } else {
        form = {
          ...form,
          elements: {
            ...form.elements,
            [element.id]: { ...element, data: { ...element.data, fieldIdentifier: { fieldName: renamedTo, nodeId } } },
          },
        };
      }
    } else if (droppedByNode.get(nodeId)?.has(fieldName)) {
      form = removeFormElement(form, element.id);
      droppedFormElementIds.push(element.id);
    }
  }

  return {
    document: { ...document, edges, form, nodes },
    droppedEdgeIds,
    droppedFormElementIds,
    skippedNodeIds,
    updatedNodeIds,
  };
};

export type ProjectGraphAction =
  | { type: 'addNode'; node: WorkflowNode }
  | {
      type: 'addNodeAndEdge';
      node: WorkflowNode;
      pairedReturn?: WorkflowInvocationNode;
      edge: WorkflowEdge | WorkflowEdge[];
    }
  | ({ type: 'addGraphElements' } & WorkflowGraphElements)
  | { type: 'setBranchMembership'; nodeIds: string[]; ownerId: string | null; arm: 'true' | 'false' }
  | { type: 'groupNodes'; nodeIds: string[]; groupId: string; label: string; bounds: WorkflowRect }
  | { type: 'ungroupNodes'; groupId: string }
  | { type: 'moveGroup'; groupId: string; x: number; y: number }
  | { type: 'removeNodes'; nodeIds: string[] }
  | { type: 'setNodePosition'; nodeId: string; position: XYPosition }
  | {
      type: 'setNodePositions';
      positions: Record<string, XYPosition & Partial<Pick<WorkflowRect, 'width' | 'height'>>>;
      fromDrag?: boolean;
    }
  | { type: 'setNodeLabel'; nodeId: string; label: string }
  | { type: 'setCurrentImageNodeSize'; nodeId: string; width: number | undefined; height: number | undefined }
  | { type: 'setNodeNotes'; nodeId: string; notes: string }
  | { type: 'setNodeIsOpen'; nodeId: string; isOpen: boolean }
  | { type: 'setNodeIsIntermediate'; nodeId: string; isIntermediate: boolean }
  | { type: 'setNodeUseCache'; nodeId: string; useCache: boolean }
  | { type: 'setFieldValue'; nodeId: string; fieldName: string; value: unknown }
  /** Moves nodes to their templates' versions; the reducer has no template access, so the action carries them. */
  | { type: 'updateNodes'; templates: InvocationTemplates; nodeIds?: readonly string[] }
  | {
      type: 'syncCallSavedWorkflowFields';
      nodeId: string;
      fields: SavedWorkflowDynamicField[];
      edgeIdsToRemove: string[];
      status?: 'loading' | 'ready' | 'error';
    }
  | { type: 'setCallSavedWorkflowStatus'; nodeId: string; status: 'loading' | 'ready' | 'error' }
  | { type: 'retryCallSavedWorkflow'; nodeId: string }
  | { type: 'setFieldLabel'; nodeId: string; fieldName: string; label: string }
  | { type: 'setFieldDescription'; nodeId: string; fieldName: string; description: string }
  | { type: 'setFieldSeedMode'; nodeId: string; fieldName: string; seedMode: SeedMode }
  | { type: 'addEdge'; edge: WorkflowEdge }
  | { type: 'reconnectEdge'; edgeId: string; edge: WorkflowEdge }
  | { type: 'removeEdges'; edgeIds: string[] }
  | { type: 'exposeField'; fieldIdentifier: FieldIdentifier }
  | { type: 'unexposeField'; fieldIdentifier: FieldIdentifier }
  | { type: 'removeFormElement'; elementId: string }
  | { type: 'moveFormElement'; elementId: string; direction: -1 | 1 }
  | { type: 'moveFormElementTo'; elementId: string; parentId: string; index: number }
  | {
      type: 'addFormElement';
      elementType: 'heading' | 'text' | 'divider' | 'container';
      content?: string;
      layout?: 'row' | 'column';
    }
  | { type: 'setFormElementContent'; elementId: string; content: string }
  | { type: 'setNodeFieldShowDescription'; elementId: string; showDescription: boolean }
  | { type: 'setNodeFieldShowShuffle'; elementId: string; showShuffle: boolean }
  /** Replaces the element's control settings bag, already serialized in the legacy shape by the caller. */
  | { type: 'setNodeFieldSettings'; elementId: string; settings: Record<string, unknown> }
  | { type: 'setContainerLayout'; elementId: string; layout: 'row' | 'column' }
  | { type: 'setMetadata'; patch: Partial<WorkflowMetadata> }
  /** A committed rename (a dialog, an adopted template name): one undo step of its own, unlike typing a name. */
  | { type: 'renameWorkflow'; name: string };

const undoLabels: Partial<Record<ProjectGraphAction['type'], string>> = {
  addEdge: 'Connect workflow fields',
  reconnectEdge: 'Reconnect workflow fields',
  addFormElement: 'Edit workflow form',
  addGraphElements: 'Paste workflow nodes',
  addNode: 'Add workflow node',
  addNodeAndEdge: 'Add workflow node',
  exposeField: 'Add workflow field to form',
  moveFormElement: 'Edit workflow form',
  moveFormElementTo: 'Edit workflow form',
  removeEdges: 'Disconnect workflow fields',
  removeFormElement: 'Edit workflow form',
  groupNodes: 'Group workflow nodes',
  ungroupNodes: 'Ungroup workflow nodes',
  moveGroup: 'Move workflow group',
  removeNodes: 'Delete workflow nodes',
  setBranchMembership: 'Change branch membership',
  renameWorkflow: 'Rename workflow',
  setContainerLayout: 'Edit workflow form',
  setCurrentImageNodeSize: 'Resize workflow current image node',
  setFieldDescription: 'Edit workflow field description',
  setFieldLabel: 'Rename workflow field',
  setFieldSeedMode: 'Change workflow seed mode',
  setFieldValue: 'Edit workflow field value',
  setFormElementContent: 'Edit workflow form',
  setMetadata: 'Edit workflow details',
  setNodeFieldShowDescription: 'Edit workflow form',
  setNodeFieldSettings: 'Edit workflow form',
  setNodeFieldShowShuffle: 'Edit workflow form',
  setNodePositions: 'Arrange workflow nodes',
  setNodeIsIntermediate: 'Change workflow node output saving',
  setNodeLabel: 'Rename workflow node',
  setNodeNotes: 'Edit workflow node notes',
  setNodeUseCache: 'Change workflow node caching',
  unexposeField: 'Remove workflow field from form',
  updateNodes: 'Update workflow nodes',
};

export interface ProjectGraphUndoEntry {
  label: string;
  /** Present for edits that arrive as a stream (typing, dragging): consecutive edits with one key fold into one undo step. */
  mergeKey?: string;
}

const isScalarList = (value: unknown): boolean =>
  Array.isArray(value) && value.every((item) => typeof item === 'string' || typeof item === 'number' || item === null);

const getGeneratorVariant = (value: unknown): string | null => {
  const type = typeof value === 'object' && value !== null ? (value as { type?: unknown }).type : undefined;

  return typeof type === 'string' && isWorkflowGeneratorVariant(type) ? type : null;
};

const getUndoMergeKey = (action: ProjectGraphAction): string | undefined => {
  switch (action.type) {
    case 'setFieldDescription':
    case 'setFieldLabel':
      return `${action.type}:${action.nodeId}:${action.fieldName}`;
    case 'setFieldValue':
      // Typing and dragging stream; a pick (model, board, switch, image list) is its own step.
      if (action.fieldName === 'workflow_id') {
        return undefined;
      }

      if (typeof action.value === 'string' || typeof action.value === 'number' || isScalarList(action.value)) {
        return `${action.type}:${action.nodeId}:${action.fieldName}`;
      }

      const variant = getGeneratorVariant(action.value);

      return variant ? `${action.type}:${action.nodeId}:${action.fieldName}:${variant}` : undefined;
    case 'setCurrentImageNodeSize':
      // Resetting to default size is an explicit action, not part of a continuous resize stream.
      return action.width === undefined && action.height === undefined ? undefined : `${action.type}:${action.nodeId}`;
    case 'setNodeLabel':
    case 'setNodeNotes':
      return `${action.type}:${action.nodeId}`;
    case 'setFormElementContent':
    case 'setNodeFieldSettings':
      return `${action.type}:${action.elementId}`;
    case 'setMetadata':
      return `${action.type}:${Object.keys(action.patch).sort().join(',')}`;
    default:
      return undefined;
  }
};

/** The undo entry an action earns, or null when the edit should not create one (positions, disclosure state). */
export const getProjectGraphUndoEntry = (
  action: ProjectGraphAction,
  previous?: ProjectGraphState
): ProjectGraphUndoEntry | null => {
  // A drop in a graph with frames can also change membership. Undo the whole selection together.
  if (action.type === 'setNodePositions' && action.fromDrag) {
    return previous?.visualGroups?.length ? { label: 'Move workflow nodes' } : null;
  }
  const label = undoLabels[action.type];

  if (!label) {
    return null;
  }

  const mergeKey = getUndoMergeKey(action);

  return mergeKey ? { label, mergeKey } : { label };
};

const updateNode = (
  document: ProjectGraphState,
  nodeId: string,
  getNode: (node: WorkflowNode) => WorkflowNode
): ProjectGraphState => ({
  ...document,
  nodes: document.nodes.map((node) => (node.id === nodeId ? getNode(node) : node)),
});

const updateInvocationNode = (
  document: ProjectGraphState,
  nodeId: string,
  getNode: (node: WorkflowInvocationNode) => WorkflowInvocationNode
): ProjectGraphState => updateNode(document, nodeId, (node) => (isInvocationNode(node) ? getNode(node) : node));

const setFieldInstance = (
  document: ProjectGraphState,
  nodeId: string,
  fieldName: string,
  getInstance: (instance: WorkflowFieldInstance) => WorkflowFieldInstance
): ProjectGraphState =>
  updateInvocationNode(document, nodeId, (node) => {
    const instance = node.data.inputs[fieldName] ?? { label: '', name: fieldName };

    return {
      ...node,
      data: { ...node.data, inputs: { ...node.data.inputs, [fieldName]: getInstance(instance) } },
    };
  });

const patchNodeFieldElement = (
  document: ProjectGraphState,
  elementId: string,
  patch: Partial<Omit<NodeFieldFormElement['data'], 'fieldIdentifier'>>
): ProjectGraphState => {
  const element = document.form.elements[elementId];

  if (!element || element.type !== 'node-field') {
    return document;
  }

  return {
    ...document,
    form: {
      ...document.form,
      elements: { ...document.form.elements, [element.id]: { ...element, data: { ...element.data, ...patch } } },
    },
  };
};

const addEdgeToDocument = (document: ProjectGraphState, edge: WorkflowEdge): ProjectGraphState => {
  // A non-collect input holds at most one connection; connecting replaces it.
  const targetNode = document.nodes.find((node) => node.id === edge.target);
  const keepsExisting =
    targetNode && isInvocationNode(targetNode) && targetNode.data.type === 'collect' && edge.targetHandle === 'item';
  const edges = keepsExisting
    ? document.edges
    : document.edges.filter(
        (existingEdge) => !(existingEdge.target === edge.target && existingEdge.targetHandle === edge.targetHandle)
      );

  return { ...document, edges: [...edges, edge] };
};

const updateMembership = (
  branches: WorkflowBranches,
  nodeIds: Set<string>,
  remaining: Set<string>,
  ownerId?: string | null,
  arm?: 'true' | 'false'
): WorkflowBranches | undefined => {
  let next = branches;
  for (const [id, pair] of Object.entries(branches)) {
    const members = {
      ...pair,
      true_members: pair.true_members.filter((member) => !nodeIds.has(member)),
      false_members: pair.false_members.filter((member) => !nodeIds.has(member)),
    };
    if (id === ownerId && arm) {
      members[`${arm}_members`].push(...nodeIds);
    }
    // Keep broken pairs visible and blocked until all surviving nodes are deleted or explicitly unassigned.
    const empty =
      !remaining.has(id) &&
      !remaining.has(pair.return_id) &&
      !members.true_members.length &&
      !members.false_members.length;
    if (
      !empty &&
      members.true_members.length === pair.true_members.length &&
      members.false_members.length === pair.false_members.length
    ) {
      continue;
    }
    if (next === branches) {
      next = { ...branches };
    }
    if (empty) {
      delete next[id];
    } else {
      next[id] = members;
    }
  }
  return Object.keys(next).length ? next : undefined;
};

export const projectGraphReducer = (document: ProjectGraphState, action: ProjectGraphAction): ProjectGraphState => {
  const next = applyProjectGraphAction(document, action);

  return next === document ? document : { ...next, updatedAt: now() };
};

const applyProjectGraphAction = (document: ProjectGraphState, action: ProjectGraphAction): ProjectGraphState => {
  switch (action.type) {
    case 'addNode': {
      return { ...document, nodes: [...document.nodes, action.node] };
    }
    case 'addNodeAndEdge': {
      const { node, pairedReturn } = action;
      if (document.nodes.some((existing) => existing.id === node.id || existing.id === pairedReturn?.id)) {
        return document;
      }

      const documentWithNode = { ...document, nodes: [...document.nodes, node] };
      if (pairedReturn) {
        documentWithNode.nodes.push(pairedReturn);
        documentWithNode.branches = {
          ...document.branches,
          [node.id]: { false_members: [], return_id: pairedReturn.id, true_members: [] },
        };
      }
      return (Array.isArray(action.edge) ? action.edge : [action.edge]).reduce(addEdgeToDocument, documentWithNode);
    }
    case 'addGraphElements': {
      if (action.nodes.length === 0 && action.edges.length === 0) {
        return document;
      }

      // Guards id collisions (a stale paste after undo): existing ids win; duplicates drop with their edges.
      const index = createWorkflowGraphIndex(document.nodes, document.edges);
      const nodes = action.nodes.filter((node) => !index.nodesById.has(node.id));

      if (nodes.length === 0) {
        return document;
      }

      const acceptedNodesById = new Map(nodes.map((node) => [node.id, node]));
      const droppedNodeIds = new Set(
        action.nodes.filter((node) => index.nodesById.has(node.id)).map((node) => node.id)
      );
      const existingEdgeIds = new Set(document.edges.map((edge) => edge.id));
      const members = new Set(
        Object.values(document.branches ?? {}).flatMap((pair) => [...pair.true_members, ...pair.false_members])
      );
      const sourceCache = new Map<string, ResolvedConnectorSource | null>();
      const filledInputs = new Set<string>();
      const edges = action.edges.filter((edge) => {
        const target = acceptedNodesById.get(edge.target);
        if (!target || existingEdgeIds.has(edge.id)) {
          return false;
        }
        if (!acceptedNodesById.has(edge.source)) {
          if (!index.nodesById.has(edge.source) || droppedNodeIds.has(edge.source)) {
            return false;
          }
          // A source may have joined an arm since Copy. Its private outputs cannot feed pasted nodes.
          const source = members.size ? resolveWorkflowEdgeSourceIndexed(edge, index, undefined, sourceCache) : null;
          if (source && members.has(source.nodeId)) {
            return false;
          }
        }

        // A non-collect input holds at most one connection, as in `addEdgeToDocument`.
        if (isInvocationNode(target) && target.data.type === 'collect' && edge.targetHandle === 'item') {
          return true;
        }

        const inputKey = `${edge.target}\u0000${edge.targetHandle}`;

        if (filledInputs.has(inputKey)) {
          return false;
        }

        filledInputs.add(inputKey);
        return true;
      });

      let branches = document.branches;
      if (action.branches) {
        if (droppedNodeIds.size) {
          return document;
        }
        branches = { ...document.branches, ...action.branches };
        for (const [id, pair] of Object.entries(action.branches)) {
          if (acceptedNodesById.has(id)) {
            if (!acceptedNodesById.has(pair.return_id) || Object.hasOwn(document.branches ?? {}, id)) {
              return document;
            }
            continue;
          }
          // A member duplicated in place still belongs to its source pair, including a broken one.
          const existing = document.branches?.[id];
          if (!existing || existing.return_id !== pair.return_id || acceptedNodesById.has(pair.return_id)) {
            return document;
          }
          branches[id] = {
            return_id: pair.return_id,
            true_members: [...existing.true_members, ...pair.true_members],
            false_members: [...existing.false_members, ...pair.false_members],
          };
        }
      }
      return {
        ...document,
        ...(branches && { branches }),
        edges: [...document.edges, ...edges],
        nodes: [...document.nodes, ...nodes],
      };
    }
    case 'setBranchMembership': {
      if (!document.branches || (action.ownerId !== null && !Object.hasOwn(document.branches, action.ownerId))) {
        return document;
      }
      const remaining = new Set(document.nodes.map(({ id }) => id));
      const branches = updateMembership(
        document.branches,
        new Set(action.nodeIds),
        remaining,
        action.ownerId,
        action.arm
      );
      return branches === document.branches ? document : { ...document, branches };
    }
    case 'groupNodes': {
      const ids = new Set(action.nodeIds);
      const members = document.nodes.filter((node) => ids.has(node.id));
      const label = action.label.trim();
      if (
        !action.groupId.trim() ||
        !label ||
        members.length < 2 ||
        members.length !== ids.size ||
        members.some((node) => node.visualGroup) ||
        document.visualGroups?.some((group) => group.id === action.groupId)
      ) {
        return document;
      }
      const visualGroup = { id: action.groupId, label };
      const frame = { ...visualGroup, ...frameAround(action.bounds) };
      if (!isWorkflowGroupFrame(frame)) {
        return document;
      }
      return {
        ...document,
        visualGroups: [...(document.visualGroups ?? []), frame],
        nodes: document.nodes.map((node) => (ids.has(node.id) ? { ...node, visualGroup } : node)),
      };
    }
    case 'moveGroup': {
      if (
        (!action.x && !action.y) ||
        !Number.isFinite(action.x) ||
        !Number.isFinite(action.y) ||
        !document.visualGroups?.some((group) => group.id === action.groupId)
      ) {
        return document;
      }
      return {
        ...document,
        visualGroups: document.visualGroups.map((group) =>
          group.id === action.groupId ? { ...group, x: group.x + action.x, y: group.y + action.y } : group
        ),
        nodes: document.nodes.map((node) =>
          node.visualGroup?.id === action.groupId
            ? { ...node, position: { x: node.position.x + action.x, y: node.position.y + action.y } }
            : node
        ),
      };
    }
    case 'ungroupNodes': {
      if (!document.visualGroups?.some((group) => group.id === action.groupId)) {
        return document;
      }
      return {
        ...document,
        visualGroups: document.visualGroups.filter((group) => group.id !== action.groupId),
        nodes: document.nodes.map((node) => {
          if (node.visualGroup?.id !== action.groupId) {
            return node;
          }
          const { visualGroup: _group, ...member } = node;
          return member;
        }),
      };
    }
    case 'removeNodes': {
      const removedNodeIds = new Set(action.nodeIds);

      if (removedNodeIds.size === 0) {
        return document;
      }

      const removedConnectorIds = new Set(
        document.nodes.filter((node) => removedNodeIds.has(node.id) && node.type === 'connector').map((node) => node.id)
      );
      const spliceEdges = [...removedConnectorIds].flatMap((connectorId) =>
        getConnectorDeletionSpliceConnections(connectorId, document.nodes, document.edges, removedConnectorIds)
      );
      const remainingNodeIds = new Set(
        document.nodes.filter((node) => !removedNodeIds.has(node.id)).map((node) => node.id)
      );
      const existingEdgeKeys = new Set(
        document.edges.map((edge) => `${edge.source}:${edge.sourceHandle}->${edge.target}:${edge.targetHandle}`)
      );
      const edges = document.edges.filter(
        (edge) => !removedNodeIds.has(edge.source) && !removedNodeIds.has(edge.target)
      );

      for (const edge of spliceEdges) {
        const key = `${edge.source}:${edge.sourceHandle}->${edge.target}:${edge.targetHandle}`;
        if (remainingNodeIds.has(edge.source) && remainingNodeIds.has(edge.target) && !existingEdgeKeys.has(key)) {
          existingEdgeKeys.add(key);
          edges.push(edge);
        }
      }

      return {
        ...document,
        edges,
        form: removeNodeFieldElements(document.form, removedNodeIds),
        ...(document.branches && { branches: updateMembership(document.branches, removedNodeIds, remainingNodeIds) }),
        nodes: document.nodes.filter((node) => !removedNodeIds.has(node.id)),
      };
    }
    case 'setNodePosition': {
      return updateNode(document, action.nodeId, (node) => ({ ...node, position: { ...action.position } }));
    }
    case 'setNodePositions': {
      let moved = false;
      const nodes = document.nodes.map((node) => {
        const destination = Object.hasOwn(action.positions, node.id) ? action.positions[node.id] : null;
        if (!destination) {
          return node;
        }
        const position = { x: destination.x, y: destination.y };
        const samePosition = position.x === node.position.x && position.y === node.position.y;
        const frames = document.visualGroups;
        const target = frames?.length
          ? groupAtDrop(
              {
                ...position,
                width: destination.width ?? UNMEASURED_WORKFLOW_NODE_SIZE.width,
                height: destination.height ?? UNMEASURED_WORKFLOW_NODE_SIZE.height,
              },
              node.visualGroup?.id,
              frames
            )
          : undefined;
        if (target?.id === node.visualGroup?.id) {
          if (samePosition) {
            return node;
          }
          moved = true;
          return { ...node, position };
        }
        moved = true;
        const { visualGroup: _previous, ...rest } = node;
        return { ...rest, position, ...(target && { visualGroup: { id: target.id, label: target.label } }) };
      });

      return moved ? { ...document, nodes } : document;
    }
    case 'updateNodes': {
      return updateWorkflowNodes(document, action.templates, action.nodeIds).document;
    }
    case 'setCurrentImageNodeSize': {
      const current = document.nodes.find((node) => node.id === action.nodeId);
      if (!current || current.type !== 'current_image') {
        return document;
      }
      const { height, width } = normalizeCurrentImageSize(action.width, action.height);
      if (current.data.width === width && current.data.height === height) {
        return document;
      }
      return updateNode(document, action.nodeId, (node) => {
        if (node.type !== 'current_image') {
          return node;
        }
        return {
          ...node,
          data: {
            label: node.data.label,
            ...(height === undefined ? {} : { height }),
            ...(width === undefined ? {} : { width }),
          },
        };
      });
    }
    case 'setNodeLabel': {
      // Narrowed per branch so TS keeps the node type / data correlation through the spread.
      return updateNode(document, action.nodeId, (node) => {
        if (isInvocationNode(node)) {
          return { ...node, data: { ...node.data, label: action.label } };
        }

        if (isNotesNode(node)) {
          return { ...node, data: { ...node.data, label: action.label } };
        }

        return { ...node, data: { ...node.data, label: action.label } };
      });
    }
    case 'setNodeNotes': {
      return updateNode(document, action.nodeId, (node) => {
        if (isInvocationNode(node)) {
          return { ...node, data: { ...node.data, notes: action.notes } };
        }

        if (isNotesNode(node)) {
          return { ...node, data: { ...node.data, notes: action.notes } };
        }

        return node;
      });
    }
    case 'setNodeIsOpen': {
      return updateInvocationNode(document, action.nodeId, (node) => ({
        ...node,
        data: { ...node.data, isOpen: action.isOpen },
      }));
    }
    case 'setNodeIsIntermediate': {
      return updateInvocationNode(document, action.nodeId, (node) => ({
        ...node,
        data: { ...node.data, isIntermediate: action.isIntermediate },
      }));
    }
    case 'setNodeUseCache': {
      return updateInvocationNode(document, action.nodeId, (node) => ({
        ...node,
        data: { ...node.data, useCache: action.useCache },
      }));
    }
    case 'setFieldValue': {
      const node = document.nodes.find((candidate) => candidate.id === action.nodeId);
      const isCallRetarget =
        action.fieldName === 'workflow_id' &&
        node !== undefined &&
        isInvocationNode(node) &&
        node.data.type === 'call_saved_workflow' &&
        node.data.inputs.workflow_id?.value !== action.value;
      // A cleared call exposes nothing, so its dynamic inputs and their connections go now. A newly selected workflow
      // keeps them until its signature arrives; the sync then keeps only the connections that signature accepts.
      const nextDocument = !isCallRetarget
        ? document
        : typeof action.value === 'string' && action.value.trim()
          ? beginCallSavedWorkflowSwitch(document, action.nodeId, action.value)
          : clearSavedWorkflowDynamicFields(document, action.nodeId);

      return setFieldInstance(nextDocument, action.nodeId, action.fieldName, (instance) => ({
        ...instance,
        value:
          node &&
          isInvocationNode(node) &&
          isHiDiffusionNode(node.data.type) &&
          isHiDiffusionRatioField(action.fieldName) &&
          (action.value ?? null) === null
            ? 0
            : action.value,
      }));
    }
    case 'syncCallSavedWorkflowFields': {
      return syncCallSavedWorkflowFields(document, action.nodeId, action.fields, action.edgeIdsToRemove, action.status);
    }
    case 'setCallSavedWorkflowStatus': {
      return setCallSavedWorkflowStatus(document, action.nodeId, action.status);
    }
    case 'retryCallSavedWorkflow': {
      return setCallSavedWorkflowStatus(document, action.nodeId, 'loading');
    }
    case 'setFieldLabel': {
      return setFieldInstance(document, action.nodeId, action.fieldName, (instance) => ({
        ...instance,
        label: action.label,
        labelOverride: action.label !== '',
      }));
    }
    case 'setFieldDescription': {
      return setFieldInstance(document, action.nodeId, action.fieldName, (instance) => ({
        ...instance,
        description: action.description || undefined,
        descriptionOverride: action.description !== '',
      }));
    }
    case 'setFieldSeedMode': {
      // Omit fixed mode to preserve legacy document shape and default behavior.
      return setFieldInstance(document, action.nodeId, action.fieldName, (instance) => {
        const { seedMode: _, ...withoutSeedMode } = instance;
        return action.seedMode === 'fixed' ? withoutSeedMode : { ...instance, seedMode: action.seedMode };
      });
    }
    case 'addEdge': {
      return addEdgeToDocument(document, action.edge);
    }
    case 'reconnectEdge': {
      if (!document.edges.some((edge) => edge.id === action.edgeId)) {
        return document;
      }

      return addEdgeToDocument(
        { ...document, edges: document.edges.filter((edge) => edge.id !== action.edgeId) },
        action.edge
      );
    }
    case 'removeEdges': {
      const removedEdgeIds = new Set(action.edgeIds);

      if (removedEdgeIds.size === 0) {
        return document;
      }

      return { ...document, edges: document.edges.filter((edge) => !removedEdgeIds.has(edge.id)) };
    }
    case 'exposeField': {
      if (isFieldExposed(document.form, action.fieldIdentifier)) {
        return document;
      }

      return {
        ...document,
        form: appendToRoot(document.form, {
          data: { fieldIdentifier: { ...action.fieldIdentifier }, showDescription: false, showShuffle: false },
          id: createWorkflowId('node-field'),
          type: 'node-field',
        }),
      };
    }
    case 'unexposeField': {
      const element = findNodeFieldElement(document.form, action.fieldIdentifier);

      if (!element) {
        return document;
      }

      return { ...document, form: removeFormElement(document.form, element.id) };
    }
    case 'removeFormElement': {
      return { ...document, form: removeFormElement(document.form, action.elementId) };
    }
    case 'moveFormElement': {
      const form = moveFormElement(document.form, action.elementId, action.direction);

      return form === document.form ? document : { ...document, form };
    }
    case 'moveFormElementTo': {
      const form = moveFormElementTo(document.form, action.elementId, action.parentId, action.index);

      return form === document.form ? document : { ...document, form };
    }
    case 'addFormElement': {
      const element: WorkflowFormElement =
        action.elementType === 'divider'
          ? { id: createWorkflowId('divider'), type: 'divider' }
          : action.elementType === 'container'
            ? {
                data: { children: [], layout: action.layout ?? 'column' },
                id: createWorkflowId('container'),
                type: 'container',
              }
            : {
                data: { content: action.content ?? '' },
                id: createWorkflowId(action.elementType),
                type: action.elementType,
              };

      return { ...document, form: appendToRoot(document.form, element) };
    }
    case 'setFormElementContent': {
      const element = document.form.elements[action.elementId];

      if (!element || (element.type !== 'heading' && element.type !== 'text')) {
        return document;
      }

      return {
        ...document,
        form: {
          ...document.form,
          elements: {
            ...document.form.elements,
            [element.id]: { ...element, data: { ...element.data, content: action.content } },
          },
        },
      };
    }
    case 'setNodeFieldSettings': {
      return patchNodeFieldElement(document, action.elementId, { settings: { ...action.settings } });
    }
    case 'setContainerLayout': {
      const element = document.form.elements[action.elementId];

      if (!element || element.type !== 'container') {
        return document;
      }

      return {
        ...document,
        form: {
          ...document.form,
          elements: {
            ...document.form.elements,
            [element.id]: { ...element, data: { ...element.data, layout: action.layout } },
          },
        },
      };
    }
    case 'setNodeFieldShowDescription': {
      return patchNodeFieldElement(document, action.elementId, { showDescription: action.showDescription });
    }
    case 'setNodeFieldShowShuffle': {
      const settings = document.form.elements[action.elementId];
      const legacySettings = settings?.type === 'node-field' ? settings.data.settings : undefined;

      return patchNodeFieldElement(document, action.elementId, {
        showShuffle: action.showShuffle,
        ...(legacySettings ? { settings: { ...legacySettings, showShuffle: action.showShuffle } } : {}),
      });
    }
    case 'setMetadata': {
      return { ...document, ...action.patch };
    }
    case 'renameWorkflow': {
      return document.name === action.name ? document : { ...document, name: action.name };
    }
  }
};

export const getFormChildren = (form: WorkflowForm, containerId?: string): WorkflowFormElement[] => {
  const container = form.elements[containerId ?? form.rootElementId];

  if (!container || container.type !== 'container') {
    return [];
  }

  return container.data.children.flatMap((childId) => {
    const child = form.elements[childId];

    return child ? [child] : [];
  });
};
