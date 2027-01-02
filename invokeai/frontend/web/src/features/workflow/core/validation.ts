import type {
  FieldInputTemplate,
  FieldOutputTemplate,
  FieldType,
  InvocationTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowEdge,
  WorkflowInvocationNode,
  WorkflowNode,
} from './types';

import { isExecutableInvocationType } from './batch';
import {
  CONNECTOR_INPUT_HANDLE,
  CONNECTOR_OUTPUT_HANDLE,
  resolveConnectorSourceIndexed,
  resolveConnectorTargetsIndexed,
  resolveLoopLinkagePath,
} from './connectors';
import {
  BRANCH_LINKAGE_FIELD,
  getCanonicalWorkflowEdges,
  getWorkflowExecutionPlan,
  LOOP_LINKAGE_FIELD,
} from './forLoops';
import { createWorkflowGraphIndex, type WorkflowGraphIndex } from './graphIndex';
import { getNodeInputTemplate } from './inputTemplates';
import {
  createWorkflowIssue,
  isWorkflowIssueReason,
  type WorkflowIssueReason,
  type WorkflowReadinessIssueKind,
} from './readinessIssues';
import { isConnectorNode, isInvocationNode } from './types';

/** Resolve connector passthrough types from the first upstream invocation output before validating connections. */

const isSingle = (type: FieldType): boolean => type.cardinality === 'SINGLE';
const isCollection = (type: FieldType): boolean => type.cardinality === 'COLLECTION';
const isSingleOrCollection = (type: FieldType): boolean => type.cardinality === 'SINGLE_OR_COLLECTION';

const isSameShape = (a: FieldType, b: FieldType): boolean =>
  a.name === b.name && a.cardinality === b.cardinality && a.batch === b.batch;

/** Types are equal when either declared or `ui_type`-original sides match. */
export const areFieldTypesEqual = (a: FieldType, b: FieldType): boolean =>
  isSameShape(a, b) ||
  (b.originalType !== undefined && isSameShape(a, b.originalType)) ||
  (a.originalType !== undefined && isSameShape(a.originalType, b)) ||
  (a.originalType !== undefined && b.originalType !== undefined && isSameShape(a.originalType, b.originalType));

export const validateConnectionTypes = (sourceType: FieldType, targetType: FieldType): boolean => {
  if (areFieldTypesEqual(sourceType, targetType)) {
    return true;
  }

  if (sourceType.batch !== targetType.batch) {
    return false;
  }

  const isCollectionItemToNonCollection = sourceType.name === 'CollectionItemField' && !isCollection(targetType);
  const isNonCollectionToCollectionItem = isSingle(sourceType) && targetType.name === 'CollectionItemField';
  const isAnythingToSingleOrCollectionOfSameBaseType =
    isSingleOrCollection(targetType) && sourceType.name === targetType.name;
  const isGenericCollectionToAnyCollectionOrSingleOrCollection =
    sourceType.name === 'CollectionField' && !isSingle(targetType);
  const isCollectionToGenericCollection = targetType.name === 'CollectionField' && isCollection(sourceType);

  const doesCardinalityMatch =
    (isSingle(sourceType) && isSingle(targetType)) ||
    (isCollection(sourceType) && isCollection(targetType)) ||
    (isCollection(sourceType) && isSingleOrCollection(targetType)) ||
    (isSingleOrCollection(sourceType) && isSingleOrCollection(targetType)) ||
    (isSingle(sourceType) && isSingleOrCollection(targetType));

  const isIntToFloat = sourceType.name === 'IntegerField' && targetType.name === 'FloatField';
  const isIntToString = sourceType.name === 'IntegerField' && targetType.name === 'StringField';
  const isFloatToString = sourceType.name === 'FloatField' && targetType.name === 'StringField';
  const isSubTypeMatch = doesCardinalityMatch && (isIntToFloat || isIntToString || isFloatToString);

  const isTargetAnyType = targetType.name === 'AnyField';
  // An Any output may hold any value, so like the backend it connects to inputs of any cardinality.
  const isSourceAnyType = sourceType.name === 'AnyField';

  return (
    isCollectionItemToNonCollection ||
    isNonCollectionToCollectionItem ||
    isAnythingToSingleOrCollectionOfSameBaseType ||
    isGenericCollectionToAnyCollectionOrSingleOrCollection ||
    isCollectionToGenericCollection ||
    isSubTypeMatch ||
    isTargetAnyType ||
    isSourceAnyType
  );
};

const edgesBySourceCache = new WeakMap<WorkflowEdge[], Map<string, WorkflowEdge[]>>();

const getEdgesBySource = (edges: WorkflowEdge[]): Map<string, WorkflowEdge[]> => {
  const cached = edgesBySourceCache.get(edges);
  if (cached) {
    return cached;
  }

  const bySource = new Map<string, WorkflowEdge[]>();

  for (const edge of edges) {
    const list = bySource.get(edge.source);
    if (list) {
      list.push(edge);
    } else {
      bySource.set(edge.source, [edge]);
    }
  }

  edgesBySourceCache.set(edges, bySource);
  return bySource;
};

/** True if adding source→target would close a cycle: target must not already reach source. */
export const wouldCreateCycle = (
  sourceNodeId: string,
  targetNodeId: string,
  edges: WorkflowEdge[],
  index?: WorkflowGraphIndex,
  ignoredEdgeId?: string
): boolean => {
  if (sourceNodeId === targetNodeId) {
    return true;
  }

  const edgesBySource = index ? index.edgesBySource : getEdgesBySource(edges);
  const visited = new Set<string>();
  const stack = [targetNodeId];

  while (stack.length > 0) {
    const nodeId = stack.pop() as string;

    if (nodeId === sourceNodeId) {
      return true;
    }

    if (visited.has(nodeId)) {
      continue;
    }

    visited.add(nodeId);

    const outgoing = edgesBySource.get(nodeId);
    if (!outgoing) {
      continue;
    }

    for (const edge of outgoing) {
      if (edge.type === 'loop_linkage' || (ignoredEdgeId !== undefined && edge.id === ignoredEdgeId)) {
        continue;
      }
      stack.push(edge.target);
    }
  }

  return false;
};

export const canBeBranchMember = (node: WorkflowNode): boolean =>
  isInvocationNode(node) &&
  isExecutableInvocationType(node.data.type) &&
  !['branch', 'branch_return', 'iterate', 'for', 'for_return', 'workflow_return'].includes(node.data.type);

const isDataOutput = (type: string, field: string): boolean =>
  type !== 'branch_return' && (type !== 'branch' || field === 'value');

type BranchDocument = Pick<ProjectGraphState, 'nodes' | 'edges' | 'branches'>;

type BranchArm = { entry: string; target: string; field: string };
type BranchIssue = (kind: WorkflowReadinessIssueKind, nodeId: string) => WorkflowIssueReason;

const indexBranchOwners = (
  branches: NonNullable<BranchDocument['branches']>,
  byId: Map<string, WorkflowInvocationNode>,
  templates: InvocationTemplates,
  issue: BranchIssue
): Map<string, BranchArm> | WorkflowIssueReason => {
  const returns = new Set<string>();
  const owners = new Map<string, BranchArm>();

  for (const [entry, spec] of Object.entries(branches)) {
    const target = spec.return_id;
    if (byId.get(entry)?.data.type !== 'branch' || byId.get(target)?.data.type !== 'branch_return') {
      const member = [...spec.true_members, ...spec.false_members].find((id) => byId.has(id));
      return member ? issue('branchOrphanMember', member) : issue('branchPair', byId.has(entry) ? entry : target);
    }
    if (!templates.branch || !templates.branch_return) {
      return templates.branch
        ? createWorkflowIssue('unknownNodeType', { type: 'branch_return' }, { nodeId: target })
        : createWorkflowIssue('unknownNodeType', { type: 'branch' }, { nodeId: entry });
    }
    if (returns.has(target)) {
      return issue('branchPair', entry);
    }
    returns.add(target);
    for (const arm of ['true', 'false'] as const) {
      const owner = { entry, target, field: `${arm}_input` };
      for (const id of spec[`${arm}_members`]) {
        const member = byId.get(id);
        if (!member || !canBeBranchMember(member) || !Object.hasOwn(templates, member.data.type) || owners.has(id)) {
          return issue('branchMember', id);
        }
        owners.set(id, owner);
      }
    }
  }
  for (const node of byId.values()) {
    if (
      (node.data.type === 'branch' && !Object.hasOwn(branches, node.id)) ||
      (node.data.type === 'branch_return' && !returns.has(node.id))
    ) {
      return issue('branchPair', node.id);
    }
  }
  return owners;
};

const isKnownBranchType = (type: FieldType): boolean =>
  !['AnyField', 'CollectionField', 'CollectionItemField', 'EnumField'].includes(type.originalType?.name ?? type.name);

// Simultaneous Collect inputs need one item type. Unknown values add no constraint.
const hasMixedCollectorTypes = (types: ReadonlySet<FieldType>): boolean => {
  const names = new Set<string>();
  for (const type of types) {
    if (isKnownBranchType(type)) {
      names.add(type.originalType?.name ?? type.name);
    }
  }
  if (names.size === 2 && names.has('IntegerField') && (names.has('FloatField') || names.has('BooleanField'))) {
    return false;
  }
  return names.size > 1;
};

interface BranchFieldType extends FieldType {
  // A collected item can itself be a collection.
  itemType?: BranchFieldType;
}

interface BranchResult {
  types?: Set<BranchFieldType>;
  branchId?: string;
  // Collection depth (zero for a bare None) to the offending Branch Return.
  missingResults?: Map<number, string>;
}

export const resolveWorkflowBranches = (
  document: BranchDocument,
  templates: InvocationTemplates,
  mode: 'editing' | 'execution' = 'execution'
): { owners: Map<string, BranchArm>; merged: Map<string, BranchResult> } | WorkflowIssueReason | null => {
  if (
    !document.branches &&
    !document.nodes.some((n) => isInvocationNode(n) && (n.data.type === 'branch' || n.data.type === 'branch_return'))
  ) {
    return null;
  }

  const nodes = document.nodes.filter(isInvocationNode);
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const issue: BranchIssue = (kind, nodeId) => {
    const node = byId.get(nodeId);
    return createWorkflowIssue(
      kind,
      { node: node?.data.label || (node && templates[node.data.type]?.title) || nodeId },
      { nodeId }
    );
  };
  const owners = indexBranchOwners(document.branches ?? {}, byId, templates, issue);
  if (!(owners instanceof Map)) {
    return owners;
  }

  const invalidCondition = (node: WorkflowInvocationNode) =>
    createWorkflowIssue(
      'invalidInput',
      { node: node.data.label || 'Branch', field: 'condition' },
      { nodeId: node.id, fieldName: 'condition' }
    );
  const plan = getWorkflowExecutionPlan(document);
  if (!plan.order) {
    const member = plan.cycle.find((id, index, cycle) => {
      const arm = owners.get(id);
      return arm && (arm.entry === cycle.at(index - 1) || arm.target === cycle[(index + 1) % cycle.length]);
    });
    return member ? issue('branchCycle', member) : createWorkflowIssue('cycle');
  }
  const edges = getCanonicalWorkflowEdges(document);
  const incoming = new Map<string, (typeof edges)[number][]>();
  const loopReturns = new Map<string, string>();
  for (const edge of edges) {
    const { source, destination } = edge;
    if (edge.type === 'loop_linkage') {
      if (
        source.field === LOOP_LINKAGE_FIELD &&
        destination.field === LOOP_LINKAGE_FIELD &&
        byId.get(destination.node_id)?.data.type === 'for_return'
      ) {
        loopReturns.set(source.node_id, destination.node_id);
      }
      continue;
    }
    if (
      !isDataOutput(byId.get(source.node_id)!.data.type, source.field) ||
      (destination.field === BRANCH_LINKAGE_FIELD && byId.get(destination.node_id)?.data.type === 'branch_return')
    ) {
      return issue('branchOutput', source.node_id);
    }
    const owner = owners.get(source.node_id);
    if (
      owner &&
      owner !== owners.get(destination.node_id) &&
      (owner.target !== destination.node_id || owner.field !== destination.field)
    ) {
      return issue('branchWire', source.node_id);
    }
    const inputs = incoming.get(destination.node_id);
    if (inputs) {
      inputs.push(edge);
    } else {
      incoming.set(destination.node_id, [edge]);
    }
  }
  // Follow the data wires in precedence order. An Any output on a join, If or Collect must not
  // conceal a concrete result that is incompatible with a destination further downstream.
  const depths = new Map<string, number>();
  const merged = new Map<string, BranchResult>();
  // Reuse equivalent types so reconverging paths cannot multiply entries.
  const typesByShape = new Map<string, BranchFieldType>();
  const collectedTypes = new Map<BranchFieldType, BranchFieldType>();
  const normalizeType = (type: FieldType): BranchFieldType => {
    const original = type.originalType;
    const key = JSON.stringify([
      type.name,
      type.cardinality,
      type.batch,
      type.nullable === true,
      original?.name,
      original?.cardinality,
      original?.batch,
      original?.nullable === true,
    ]);
    const normalized = typesByShape.get(key) ?? type;
    typesByShape.set(key, normalized);
    return normalized;
  };
  const collectType = (itemType: BranchFieldType): BranchFieldType => {
    const existing = collectedTypes.get(itemType);
    if (existing) {
      return existing;
    }
    const collection: BranchFieldType = {
      name: itemType.originalType?.name ?? itemType.name,
      cardinality: 'COLLECTION',
      batch: false,
      itemType,
    };
    collectedTypes.set(itemType, collection);
    return collection;
  };
  for (const id of plan.order) {
    const node = byId.get(id)!;
    const type = node.data.type;
    const inputs = incoming.get(id) ?? [];
    if (type === 'branch') {
      const literal = node.data.inputs.condition?.value;
      if (literal !== undefined && typeof literal !== 'boolean') {
        return invalidCondition(node);
      }
    }
    if (type === 'branch_return' && (node.data.inputs[BRANCH_LINKAGE_FIELD]?.value ?? null) !== null) {
      return issue('branchOutput', id);
    }
    const armInputs =
      type === 'branch_return' || type === 'if'
        ? inputs.filter((edge) => edge.destination.field === 'true_input' || edge.destination.field === 'false_input')
        : [];
    if (
      type === 'branch_return' &&
      (armInputs.length !== inputs.length ||
        new Set(armInputs.map((e) => e.destination.field)).size !== inputs.length ||
        ['true_input', 'false_input'].some((key) => (node.data.inputs[key]?.value ?? null) !== null))
    ) {
      return issue('branchResult', id);
    }
    const propagates = type === 'branch_return' || type === 'collect' || (type === 'if' && armInputs.length === 2);
    let types = propagates ? new Set<BranchFieldType>() : undefined;
    let branchId = type === 'branch_return' ? id : undefined;
    let missingResults =
      mode === 'execution' && type === 'branch_return' && armInputs.length < 2 ? new Map([[0, id]]) : undefined;
    let singleIteratorStream = false;
    let depth = 0;
    for (const { source, destination } of inputs) {
      const upstream = byId.get(source.node_id)!;
      const sourceType = upstream.data.type;
      const field = destination.field;
      const collectsItem = type === 'collect' && field === 'item';
      const iteratesCollection = type === 'iterate' && field === 'collection';
      if (collectsItem) {
        singleIteratorStream = inputs.length === 1 && sourceType === 'iterate' && source.field === 'item';
      }
      const output = templates[sourceType]?.outputs[source.field];
      if (type === 'branch_return' && (!output || !isExecutableInvocationType(sourceType))) {
        return issue('branchResult', id);
      }
      // For iteration values remain local even through Collect. Only final outputs leave that loop.
      let inputDepth = depths.get(upstream.id) ?? 0;
      if (sourceType === 'for' && output?.outputScope !== 'final') {
        inputDepth = Infinity;
      }
      if (sourceType === 'iterate') {
        inputDepth++;
      }
      if (collectsItem && sourceType !== 'for') {
        inputDepth--;
      }
      depth = Math.max(depth, inputDepth);

      // Branch and For publish results from their paired return nodes.
      let originId: string | undefined = document.branches?.[upstream.id]?.return_id ?? upstream.id;
      if (sourceType === 'for' && source.field === 'output_collection') {
        originId = loopReturns.get(upstream.id);
      } else if (
        sourceType === 'for_return' ||
        ((sourceType === 'iterate' || sourceType === 'for') && source.field !== 'item')
      ) {
        originId = undefined;
      }
      const origin = originId !== undefined ? merged.get(originId) : undefined;
      if (!types && !origin && type !== 'branch') {
        continue;
      }
      const possible: Iterable<BranchFieldType> = origin?.types?.size
        ? origin.types
        : output
          ? [types ? normalizeType(output.type) : output.type]
          : [];
      const target = getNodeInputTemplate(node, templates[type], field);
      if (
        type === 'branch' &&
        (inputs.length > 1 ||
          field !== 'condition' ||
          !output ||
          !target ||
          [...possible].some((t) => !validateConnectionTypes(t, target.type)))
      ) {
        return invalidCondition(node);
      }
      for (const value of possible) {
        // Collect.item accepts whole lists even though its editor type describes a scalar item.
        if (origin?.branchId && target && !collectsItem && !validateConnectionTypes(value, target.type)) {
          return issue('branchResult', origin.branchId);
        }
        if (iteratesCollection && origin?.branchId && isKnownBranchType(value)) {
          const declared = value.originalType ?? value;
          const item =
            value.itemType ??
            (isCollection(declared)
              ? normalizeType({ name: declared.name, cardinality: 'SINGLE', batch: declared.batch })
              : undefined);
          if (item) {
            branchId = origin.branchId;
            (types ??= new Set()).add(item);
          }
        } else if (type === 'collect' || field === 'true_input' || field === 'false_input') {
          branchId ??= origin?.branchId;
          if (type === 'if' && origin?.branchId && !types) {
            const fallback = templates[type]?.outputs.value?.type;
            types = new Set(fallback ? [normalizeType(fallback)] : []);
          }
          types?.add(collectsItem ? collectType(value) : value);
        }
      }
      if (!origin?.missingResults) {
        continue;
      }
      let depthChange: number | undefined;
      if (
        collectsItem ||
        (type === 'for_return' && field === 'output') ||
        ((type === 'collection_zip' || type === 'collection_cartesian') && (field === 'first' || field === 'second'))
      ) {
        depthChange = 1;
      } else if (iteratesCollection || (type === 'for' && field === 'collection')) {
        depthChange = -1;
      } else if (
        (type === 'collect' && field === 'collection') ||
        (type === 'collection_concat' && (field === 'first' || field === 'second')) ||
        ((type === 'branch_return' || type === 'if') && (field === 'true_input' || field === 'false_input'))
      ) {
        depthChange = 0;
      }
      for (const [missingDepth, branchReturn] of origin.missingResults) {
        if (
          target &&
          (missingDepth === 0
            ? target.type.nullable !== true
            : target.objectOnly === true ||
              (!collectsItem && !['AnyField', 'CollectionField'].includes(target.type.name)))
        ) {
          return issue('branchMissingResult', branchReturn);
        }
        if (depthChange === undefined || missingDepth + depthChange < 0) {
          continue;
        }
        const outputDepth = missingDepth + depthChange;
        missingResults ??= new Map();
        if (!missingResults.has(outputDepth)) {
          missingResults.set(outputDepth, branchReturn);
        }
      }
    }
    depths.set(id, depth);
    if (depth && (type === 'branch' || type === 'branch_return' || owners.has(id))) {
      return issue('branchFrame', id);
    }
    if (types || missingResults) {
      // A single Iterate stream only emits items from the collection chosen by the Branch.
      if (type === 'collect' && branchId && types && !singleIteratorStream && hasMixedCollectorTypes(types)) {
        return issue('branchResult', branchId);
      }
      merged.set(id, { types, branchId, missingResults });
    }
  }
  return { owners, merged };
};

export const validateBranches = (
  document: BranchDocument,
  templates: InvocationTemplates
): WorkflowIssueReason | null => {
  const result = resolveWorkflowBranches(document, templates);
  return isWorkflowIssueReason(result) ? result : null;
};

export interface ConnectionCandidate {
  sourceNodeId: string;
  sourceHandle: string;
  targetNodeId: string;
  targetHandle: string;
}

/** Multiple inbound edges are only meaningful for the collect node's `item` input. */
const allowsMultipleInboundEdges = (node: WorkflowNode, fieldName: string): boolean =>
  isInvocationNode(node) && node.data.type === 'collect' && fieldName === 'item';

export const getCompatibleInputTemplate = (
  template: InvocationTemplate,
  sourceType: FieldType | null
): FieldInputTemplate | null => {
  const inputTemplates = Object.values(template.inputs).sort(
    (a, b) => (a.uiOrder ?? Number.MAX_SAFE_INTEGER) - (b.uiOrder ?? Number.MAX_SAFE_INTEGER)
  );

  return (
    inputTemplates.find(
      (inputTemplate) =>
        !inputTemplate.uiHidden &&
        !(template.type === 'branch_return' && inputTemplate.name === BRANCH_LINKAGE_FIELD) &&
        // Skip internal inputs for unresolved source guesses, but retain them for known matching types such as
        // MetadataField.
        !(sourceType === null && inputTemplate.fieldKind === 'internal') &&
        inputTemplate.input !== 'direct' &&
        (sourceType === null || validateConnectionTypes(sourceType, inputTemplate.type))
    ) ?? null
  );
};

export const getCompatibleOutputTemplate = (
  template: InvocationTemplate,
  targetType: FieldType | null
): FieldOutputTemplate | null => {
  return (
    Object.values(template.outputs).find(
      (outputTemplate) =>
        !outputTemplate.uiHidden &&
        isDataOutput(template.type, outputTemplate.name) &&
        (targetType === null || validateConnectionTypes(outputTemplate.type, targetType))
    ) ?? null
  );
};

const isSameFieldType = (left: FieldType, right: FieldType): boolean =>
  left.name === right.name && left.cardinality === right.cardinality && left.batch === right.batch;

const getCommonConnectorTargetType = (
  connectorId: string,
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  templates: InvocationTemplates,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): FieldType | null => {
  const targets = resolveConnectorTargetsIndexed(connectorId, index, templates);

  if (targets.length === 0 || targets.some((target) => target.type === null)) {
    return null;
  }

  const firstType = targets[0]?.type;

  return firstType && targets.every((target) => target.type !== null && isSameFieldType(firstType, target.type))
    ? firstType
    : null;
};

const getSourceFieldType = (
  node: WorkflowNode,
  handle: string,
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  templates: InvocationTemplates,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): FieldType | null | undefined => {
  if (isInvocationNode(node)) {
    return templates[node.data.type]?.outputs[handle]?.type;
  }

  if (isConnectorNode(node) && handle === CONNECTOR_OUTPUT_HANDLE) {
    const source = resolveConnectorSourceIndexed(node.id, index, templates);

    return source ? source.type : getCommonConnectorTargetType(node.id, document, templates, index);
  }

  return undefined;
};

export const getWorkflowSourceFieldType = (
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  templates: InvocationTemplates,
  sourceNodeId: string,
  sourceHandle: string,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): FieldType | null | undefined => {
  const sourceNode = index.nodesById.get(sourceNodeId);

  return sourceNode ? getSourceFieldType(sourceNode, sourceHandle, document, templates, index) : undefined;
};

const getTargetFieldType = (
  node: WorkflowNode,
  handle: string,
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  templates: InvocationTemplates,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): FieldType | null | undefined => {
  if (isInvocationNode(node)) {
    const inputTemplate = getNodeInputTemplate(node, templates[node.data.type], handle);

    return inputTemplate && inputTemplate.input !== 'direct' ? inputTemplate.type : undefined;
  }

  if (isConnectorNode(node) && handle === CONNECTOR_INPUT_HANDLE) {
    const targetType = getCommonConnectorTargetType(node.id, document, templates, index);

    if (targetType) {
      return targetType;
    }

    return resolveConnectorSourceIndexed(node.id, index, templates)?.type ?? null;
  }

  return undefined;
};

export const getWorkflowTargetFieldType = (
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  templates: InvocationTemplates,
  targetNodeId: string,
  targetHandle: string,
  index: WorkflowGraphIndex = createWorkflowGraphIndex(document.nodes, document.edges)
): FieldType | null | undefined => {
  const targetNode = index.nodesById.get(targetNodeId);

  return targetNode ? getTargetFieldType(targetNode, targetHandle, document, templates, index) : undefined;
};

const hasValidSourceHandle = (node: WorkflowNode, handle: string, templates: InvocationTemplates): boolean => {
  if (isInvocationNode(node)) {
    return isDataOutput(node.data.type, handle) && templates[node.data.type]?.outputs[handle] !== undefined;
  }

  return isConnectorNode(node) && handle === CONNECTOR_OUTPUT_HANDLE;
};

const isLoopLinkageHandle = (handle: string): boolean => handle === LOOP_LINKAGE_FIELD;

interface LoopLinkageOwnership {
  forNodeId: string;
  returnNodeId: string;
}

const getLoopLinkageOwnerships = (document: Pick<ProjectGraphState, 'edges' | 'nodes'>): LoopLinkageOwnership[] => {
  const ownerships: LoopLinkageOwnership[] = [];

  for (const edge of document.edges) {
    if (
      edge.type === 'loop_linkage' &&
      edge.sourceHandle === LOOP_LINKAGE_FIELD &&
      edge.targetHandle === LOOP_LINKAGE_FIELD
    ) {
      ownerships.push({ forNodeId: edge.source, returnNodeId: edge.target });
      continue;
    }

    if (edge.type !== 'default' || edge.targetHandle !== LOOP_LINKAGE_FIELD) {
      continue;
    }

    const path = resolveLoopLinkagePath(edge, document.nodes, document.edges);
    if (path) {
      ownerships.push({ forNodeId: path.forNodeId, returnNodeId: path.returnNodeId });
    }
  }

  return ownerships;
};

const hasLoopLinkageOwnershipConflict = (
  candidate: LoopLinkageOwnership,
  existingOwnerships: LoopLinkageOwnership[]
): boolean =>
  existingOwnerships.some(
    (ownership) => ownership.forNodeId === candidate.forNodeId || ownership.returnNodeId === candidate.returnNodeId
  );

const getConnectorTerminalEdges = (connectorId: string, index: WorkflowGraphIndex): WorkflowEdge[] => {
  const pendingConnectorIds = [connectorId];
  const visitedConnectorIds = new Set<string>();
  const terminalEdges: WorkflowEdge[] = [];

  while (pendingConnectorIds.length > 0) {
    const currentConnectorId = pendingConnectorIds.pop();
    if (currentConnectorId === undefined || visitedConnectorIds.has(currentConnectorId)) {
      continue;
    }

    visitedConnectorIds.add(currentConnectorId);

    for (const edge of index.connectorOutputsById.get(currentConnectorId) ?? []) {
      const targetNode = index.nodesById.get(edge.target);
      if (targetNode && isConnectorNode(targetNode) && edge.targetHandle === CONNECTOR_INPUT_HANDLE) {
        pendingConnectorIds.push(targetNode.id);
      } else {
        terminalEdges.push(edge);
      }
    }
  }

  return terminalEdges;
};

const isValidLoopLinkageConnection = (
  sourceNode: WorkflowNode,
  sourceHandle: string,
  targetNode: WorkflowNode,
  targetHandle: string,
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  index: WorkflowGraphIndex,
  templates: InvocationTemplates
): boolean => {
  const existingOwnerships = getLoopLinkageOwnerships(document);

  if (isInvocationNode(sourceNode) && isInvocationNode(targetNode)) {
    const isDirectLinkage =
      sourceNode.data.type === 'for' &&
      targetNode.data.type === 'for_return' &&
      sourceHandle === LOOP_LINKAGE_FIELD &&
      targetHandle === LOOP_LINKAGE_FIELD;

    return (
      isDirectLinkage &&
      !hasLoopLinkageOwnershipConflict({ forNodeId: sourceNode.id, returnNodeId: targetNode.id }, existingOwnerships)
    );
  }

  if (isInvocationNode(sourceNode) && isConnectorNode(targetNode)) {
    if (
      sourceNode.data.type === 'for' &&
      sourceHandle === LOOP_LINKAGE_FIELD &&
      targetHandle === CONNECTOR_INPUT_HANDLE
    ) {
      if (existingOwnerships.some((ownership) => ownership.forNodeId === sourceNode.id)) {
        return false;
      }

      const candidateEdge: WorkflowEdge = {
        id: '__candidate-loop-linkage__',
        source: sourceNode.id,
        sourceHandle,
        target: targetNode.id,
        targetHandle,
        type: 'default',
      };
      const terminalEdges = getConnectorTerminalEdges(targetNode.id, index);
      if (terminalEdges.length === 0) {
        return true;
      }

      const candidatePaths = terminalEdges.map((edge) =>
        resolveLoopLinkagePath(edge, document.nodes, [...document.edges, candidateEdge])
      );

      return (
        candidatePaths.length === 1 &&
        candidatePaths[0] !== null &&
        !hasLoopLinkageOwnershipConflict(candidatePaths[0], existingOwnerships)
      );
    }

    return false;
  }

  if (isConnectorNode(sourceNode) && isInvocationNode(targetNode)) {
    if (
      targetNode.data.type !== 'for_return' ||
      targetHandle !== LOOP_LINKAGE_FIELD ||
      sourceHandle !== CONNECTOR_OUTPUT_HANDLE
    ) {
      return false;
    }

    const resolvedSource = resolveConnectorSourceIndexed(sourceNode.id, index, templates);
    const resolvedSourceNode = resolvedSource ? index.nodesById.get(resolvedSource.nodeId) : undefined;

    if (existingOwnerships.some((ownership) => ownership.returnNodeId === targetNode.id)) {
      return false;
    }

    if (resolvedSource === null) {
      return true;
    }

    const candidateEdge: WorkflowEdge = {
      id: '__candidate-loop-linkage__',
      source: sourceNode.id,
      sourceHandle,
      target: targetNode.id,
      targetHandle,
      type: 'default',
    };
    const stagedEdges = [...document.edges, candidateEdge];
    const candidatePath = resolveLoopLinkagePath(candidateEdge, document.nodes, stagedEdges);

    return (
      resolvedSourceNode !== undefined &&
      isInvocationNode(resolvedSourceNode) &&
      resolvedSourceNode.data.type === 'for' &&
      resolvedSource.fieldName === LOOP_LINKAGE_FIELD &&
      candidatePath !== null &&
      !hasLoopLinkageOwnershipConflict(candidatePath, existingOwnerships)
    );
  }

  if (
    isConnectorNode(sourceNode) &&
    isConnectorNode(targetNode) &&
    sourceHandle === CONNECTOR_OUTPUT_HANDLE &&
    targetHandle === CONNECTOR_INPUT_HANDLE
  ) {
    const resolvedSource = resolveConnectorSourceIndexed(sourceNode.id, index, templates);
    if (resolvedSource?.fieldName !== LOOP_LINKAGE_FIELD) {
      return false;
    }

    const candidateEdge: WorkflowEdge = {
      id: '__candidate-loop-linkage__',
      source: sourceNode.id,
      sourceHandle,
      target: targetNode.id,
      targetHandle,
      type: 'default',
    };
    const terminalEdges = getConnectorTerminalEdges(targetNode.id, index);
    if (terminalEdges.length === 0) {
      return true;
    }

    const candidatePaths = terminalEdges.map((edge) =>
      resolveLoopLinkagePath(edge, document.nodes, [...document.edges, candidateEdge])
    );

    return (
      candidatePaths.length === 1 &&
      candidatePaths[0] !== null &&
      !hasLoopLinkageOwnershipConflict(candidatePaths[0], existingOwnerships)
    );
  }

  return false;
};

const ignoredEdgeDocumentCache = new WeakMap<WorkflowEdge[], { edges: WorkflowEdge[]; ignoredEdgeId: string }>();

const getEdgesWithoutIgnored = (edges: WorkflowEdge[], ignoredEdgeId: string): WorkflowEdge[] => {
  const cached = ignoredEdgeDocumentCache.get(edges);
  if (cached && cached.ignoredEdgeId === ignoredEdgeId) {
    return cached.edges;
  }

  const filtered = edges.filter((edge) => edge.id !== ignoredEdgeId);
  ignoredEdgeDocumentCache.set(edges, { edges: filtered, ignoredEdgeId });
  return filtered;
};

export interface ValidateConnectionOptions {
  ignoredEdgeId?: string;
}

/** Returns a human-readable rejection reason, or null when the connection is valid. */
export const validateConnection = (
  candidate: ConnectionCandidate,
  document: BranchDocument,
  templates: InvocationTemplates,
  options?: ValidateConnectionOptions
): string | null => {
  const { sourceHandle, sourceNodeId, targetHandle, targetNodeId } = candidate;
  const ignoredEdgeId = options?.ignoredEdgeId;

  if (sourceNodeId === targetNodeId) {
    return 'A node cannot connect to itself.';
  }

  const baseIndex = createWorkflowGraphIndex(document.nodes, document.edges);
  const sourceNode = baseIndex.nodesById.get(sourceNodeId);
  const targetNode = baseIndex.nodesById.get(targetNodeId);

  if (!sourceNode || !targetNode) {
    return 'Both ends of a connection must be workflow nodes.';
  }

  if (
    !hasValidSourceHandle(sourceNode, sourceHandle, templates) ||
    (isInvocationNode(targetNode) && targetNode.data.type === 'branch_return' && targetHandle === BRANCH_LINKAGE_FIELD)
  ) {
    return 'One of the fields has no known definition.';
  }

  const needsFilteredGraph =
    ignoredEdgeId !== undefined &&
    (isConnectorNode(sourceNode) ||
      isConnectorNode(targetNode) ||
      isLoopLinkageHandle(sourceHandle) ||
      isLoopLinkageHandle(targetHandle));

  const effectiveEdges = needsFilteredGraph ? getEdgesWithoutIgnored(document.edges, ignoredEdgeId) : document.edges;
  const effectiveDocument = needsFilteredGraph ? { edges: effectiveEdges, nodes: document.nodes } : document;
  const index = needsFilteredGraph ? createWorkflowGraphIndex(document.nodes, effectiveEdges) : baseIndex;
  const effectiveIgnoredEdgeId = needsFilteredGraph ? undefined : ignoredEdgeId;

  const sourceConnectorLoopLinkage =
    isConnectorNode(sourceNode) &&
    sourceHandle === CONNECTOR_OUTPUT_HANDLE &&
    resolveConnectorSourceIndexed(sourceNode.id, index, templates)?.fieldName === LOOP_LINKAGE_FIELD;

  if (isLoopLinkageHandle(sourceHandle) || isLoopLinkageHandle(targetHandle) || sourceConnectorLoopLinkage) {
    if (
      !isValidLoopLinkageConnection(
        sourceNode,
        sourceHandle,
        targetNode,
        targetHandle,
        effectiveDocument,
        index,
        templates
      )
    ) {
      return 'For loop linkage must connect a For to its ForReturn.';
    }
  }

  if (document.branches && !isLoopLinkageHandle(targetHandle)) {
    const edges = ignoredEdgeId === undefined ? document.edges : getEdgesWithoutIgnored(document.edges, ignoredEdgeId);
    // Let the user connect a consumer before wiring both arms. Readiness checks missing results.
    const issue = resolveWorkflowBranches(
      {
        ...document,
        edges: [
          ...edges,
          { id: 'candidate', type: 'default', source: sourceNodeId, sourceHandle, target: targetNodeId, targetHandle },
        ],
      },
      templates,
      'editing'
    );
    if (
      isWorkflowIssueReason(issue) &&
      !isWorkflowIssueReason(resolveWorkflowBranches(document, templates, 'editing'))
    ) {
      return issue.workflowIssue.message;
    }
  }

  if (isConnectorNode(targetNode)) {
    if (targetHandle !== CONNECTOR_INPUT_HANDLE) {
      return 'Connectors only accept input on their left handle.';
    }

    if (
      index.edgesByTarget
        .get(targetNodeId)
        ?.some((edge) => edge.id !== effectiveIgnoredEdgeId && edge.targetHandle === targetHandle)
    ) {
      return 'Connector already has an input.';
    }

    const sourceFieldType = getSourceFieldType(sourceNode, sourceHandle, effectiveDocument, templates, index);
    const targetFieldTypes = resolveConnectorTargetsIndexed(targetNodeId, index, templates)
      .map((target) => target.type)
      .filter((type): type is FieldType => type !== null);

    for (const targetFieldType of targetFieldTypes) {
      if (sourceFieldType && !validateConnectionTypes(sourceFieldType, targetFieldType)) {
        return `${sourceFieldType.name} cannot connect to ${targetFieldType.name}.`;
      }
    }

    if (wouldCreateCycle(sourceNodeId, targetNodeId, effectiveEdges, index, effectiveIgnoredEdgeId)) {
      return 'This connection would create a cycle.';
    }

    return null;
  }

  if (!isInvocationNode(targetNode)) {
    return 'The target node cannot receive connections.';
  }

  const targetTemplate = templates[targetNode.data.type];
  const sourceFieldType = getSourceFieldType(sourceNode, sourceHandle, effectiveDocument, templates, index);
  const targetField = getNodeInputTemplate(targetNode, targetTemplate, targetHandle);

  if (sourceFieldType === undefined || !targetField) {
    return 'One of the fields has no known definition.';
  }

  if (targetField.input === 'direct') {
    return `${targetField.title} only accepts direct values, not connections.`;
  }

  const isDuplicate = index.edgesBySource
    .get(sourceNodeId)
    ?.some(
      (edge) =>
        edge.id !== effectiveIgnoredEdgeId &&
        edge.source === sourceNodeId &&
        edge.sourceHandle === sourceHandle &&
        edge.target === targetNodeId &&
        edge.targetHandle === targetHandle
    );

  if (isDuplicate) {
    return 'This connection already exists.';
  }

  const hasInboundEdge = index.edgesByTarget
    .get(targetNodeId)
    ?.some((edge) => edge.id !== effectiveIgnoredEdgeId && edge.targetHandle === targetHandle);

  if (hasInboundEdge && !allowsMultipleInboundEdges(targetNode, targetHandle)) {
    return `${targetField.title} already has a connection.`;
  }

  if (sourceFieldType && !validateConnectionTypes(sourceFieldType, targetField.type)) {
    return `${sourceFieldType.name} cannot connect to ${targetField.type.name}.`;
  }

  if (wouldCreateCycle(sourceNodeId, targetNodeId, effectiveEdges, index, effectiveIgnoredEdgeId)) {
    return 'This connection would create a cycle.';
  }

  return null;
};
