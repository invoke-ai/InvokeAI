import type {
  FieldType,
  InvocationTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowConnectorNode,
  WorkflowEdge,
  WorkflowInvocationNode,
} from '@features/workflow/contracts';

import {
  buildCurrentImageNode,
  CONNECTOR_INPUT_HANDLE,
  CONNECTOR_OUTPUT_HANDLE,
  createProjectGraph,
} from '@features/workflow/utility';
import { describe, expect, it } from 'vitest';

import {
  getCollapsedEdgeLayout,
  getWorkflowEdgeData,
  toFlowEdges,
  toFlowNodes,
  withCollapsedEdgeSiblings,
  withCollapsedGroupSelection,
  withNodeSelection,
} from './flowAdapters';

const single = (name: string): FieldType => ({ batch: false, cardinality: 'SINGLE', name });
const collection = (name: string): FieldType => ({ batch: false, cardinality: 'COLLECTION', name });

const createTemplate = (outputType: FieldType = single('IntegerField')): InvocationTemplate => ({
  category: 'test',
  classification: 'stable',
  description: '',
  inputs: {
    a: {
      default: undefined,
      description: '',
      exclusiveMaximum: null,
      exclusiveMinimum: null,
      fieldKind: 'input',
      input: 'any',
      maximum: null,
      minimum: null,
      multipleOf: null,
      name: 'a',
      options: null,
      required: true,
      title: 'A',
      type: outputType,
      uiChoiceLabels: null,
      uiComponent: null,
      uiHidden: false,
      uiModelBase: null,
      uiModelFormat: null,
      uiModelType: null,
      uiOrder: null,
    },
  },
  nodePack: 'invokeai',
  outputType: 'test',
  outputs: {
    value: { description: '', name: 'value', title: 'Value', type: outputType },
  },
  tags: [],
  title: 'Add',
  type: 'add',
  useCache: true,
  version: '1.0.0',
});

const createTemplates = (outputType?: FieldType): InvocationTemplates => ({ add: createTemplate(outputType) });

const createNode = (id: string): WorkflowInvocationNode => ({
  data: {
    inputs: {},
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
  position: { x: 0, y: 0 },
  type: 'invocation',
});

const createEdge = (
  id: string,
  source: string,
  target: string,
  sourceHandle = 'value',
  targetHandle = 'a'
): WorkflowEdge => ({
  id,
  source,
  sourceHandle,
  target,
  targetHandle,
  type: 'default',
});

const createConnector = (id: string): WorkflowConnectorNode => ({
  data: { label: '' },
  id,
  position: { x: 0, y: 0 },
  type: 'connector',
});

const createDoc = (overrides?: Partial<ProjectGraphState>): ProjectGraphState => ({
  ...createProjectGraph('adapters-test'),
  edges: [createEdge('e1', 'a', 'b')],
  nodes: [createNode('a'), createNode('b')],
  ...overrides,
});

describe('flowAdapters identity preservation', () => {
  it('reuses unchanged node objects across rebuilds (memo-friendly)', () => {
    const doc = createDoc();
    const first = toFlowNodes(doc);
    const second = toFlowNodes(doc, first);

    expect(second[0]).toBe(first[0]);
    expect(second[1]).toBe(first[1]);
  });

  it('replaces only the node whose document node changed', () => {
    const doc = createDoc();
    const templates = createTemplates();
    const first = toFlowNodes(doc, [], templates);
    const movedNodeB = { ...doc.nodes[1]!, position: { x: 50, y: 50 } };
    const second = toFlowNodes({ ...doc, nodes: [doc.nodes[0]!, movedNodeB] }, first, templates);

    expect(second[0]).toBe(first[0]);
    expect(second[1]).not.toBe(first[1]);
  });

  it('keeps the measured size when a node is rebuilt after a document change', () => {
    const doc = createDoc();
    const first = toFlowNodes(doc).map((node) => ({ ...node, measured: { height: 120, width: 288 } }));
    const movedNodeB = { ...doc.nodes[1]!, position: { x: 50, y: 50 } };
    const second = toFlowNodes({ ...doc, nodes: [doc.nodes[0]!, movedNodeB] }, first as typeof first);

    expect(second[1]?.measured).toEqual({ height: 120, width: 288 });
  });

  it('recomputes a node when its incoming connections change', () => {
    const doc = createDoc();
    const first = toFlowNodes(doc);
    // Drop the edge into node b; its connectedTargetHandles must update.
    const second = toFlowNodes({ ...doc, edges: [] }, first);
    const nodeB = second[1];

    expect(nodeB?.type === 'invocation' && nodeB.data.connectedTargetHandles).toEqual([]);
    expect(second[1]).not.toBe(first[1]);
    // Node a lost its outgoing handle metadata, so it must also update.
    expect(second[0]).not.toBe(first[0]);
    expect(second[0]?.type === 'invocation' && second[0].data.connectedSourceHandles).toEqual([]);
  });

  it('precomputes connected source handles onto invocation node data', () => {
    const doc = createDoc();
    const nodes = toFlowNodes(doc);
    const source = nodes[0];
    const target = nodes[1];

    expect(source?.type === 'invocation' ? source.data.connectedSourceHandles : []).toEqual(['value']);
    expect(target?.type === 'invocation' ? target.data.connectedSourceHandles : []).toEqual([]);
  });

  it('precomputes exposed field names onto invocation node data', () => {
    const doc = createDoc();
    const exposed = {
      ...doc,
      form: {
        ...doc.form,
        elements: {
          ...doc.form.elements,
          'field-1': {
            data: { fieldIdentifier: { fieldName: 'a', nodeId: 'b' }, showDescription: false, showShuffle: false },
            id: 'field-1',
            parentId: doc.form.rootElementId,
            type: 'node-field' as const,
          },
        },
      },
    };
    const nodes = toFlowNodes(exposed);
    const nodeB = nodes[1];

    expect(nodeB?.type === 'invocation' && nodeB.data.exposedFieldNames).toEqual(['a']);
  });

  it('marks invocation nodes compact for large workflow rendering', () => {
    const doc = createDoc();
    const normal = toFlowNodes(doc);
    const compact = toFlowNodes(doc, normal, undefined, undefined, true);
    const compactAgain = toFlowNodes(doc, compact, undefined, undefined, true);

    expect(normal[0]?.type === 'invocation' && normal[0].data.isCompact).toBe(false);
    expect(compact[0]?.type === 'invocation' && compact[0].data.isCompact).toBe(true);
    expect(compact[0]).not.toBe(normal[0]);
    expect(compactAgain[0]).toBe(compact[0]);
  });

  it('carries the template status onto invocation nodes and rebuilds them only when it changes', () => {
    const doc = createDoc();
    const loading = toFlowNodes(doc, [], undefined, undefined, false, false, 'loading');
    const stillLoading = toFlowNodes(doc, loading, undefined, undefined, false, false, 'loading');
    const failed = toFlowNodes(doc, stillLoading, undefined, undefined, false, false, 'error');

    expect(loading[0]?.type === 'invocation' && loading[0].data.templateStatus).toBe('loading');
    expect(stillLoading[0]).toBe(loading[0]);
    expect(failed[0]?.type === 'invocation' && failed[0].data.templateStatus).toBe('error');
    expect(failed[0]).not.toBe(loading[0]);
  });

  it('precomputes resolved connector field types onto connector node data', () => {
    const fieldType = single('ImageField');
    const templates = createTemplates(fieldType);
    const doc = createDoc({
      edges: [
        createEdge('e1', 'a', 'c', 'value', CONNECTOR_INPUT_HANDLE),
        createEdge('e2', 'c', 'b', CONNECTOR_OUTPUT_HANDLE, 'a'),
      ],
      nodes: [createNode('a'), createConnector('c'), createNode('b')],
    });
    const untyped = toFlowNodes(doc);
    const typed = toFlowNodes(doc, untyped, templates);
    const connector = typed[1];

    expect(connector?.type).toBe('connector');
    expect(connector?.type === 'connector' && connector.data.inputFieldType).toBe(fieldType);
    expect(connector?.type === 'connector' && connector.data.outputFieldType).toBe(fieldType);
    expect(connector).not.toBe(untyped[1]);
    expect(toFlowNodes(doc, typed, templates)[1]).toBe(connector);
  });

  it('precomputes stable invocation template views onto invocation node data', () => {
    const doc = createDoc();
    const templates = createTemplates();
    const first = toFlowNodes(doc, [], templates);
    const second = toFlowNodes(doc, first, templates);
    const node = first[0];

    expect(node?.type === 'invocation' ? node.data.template?.template.title : null).toBe('Add');
    expect(node?.type === 'invocation' ? node.data.template?.inputTemplates.map((input) => input.name) : []).toEqual([
      'a',
    ]);
    expect(second[0]).toBe(first[0]);
  });

  it('does not mark a target as connected through an unresolved connector output', () => {
    const doc = createDoc({
      edges: [createEdge('e1', 'c', 'b', CONNECTOR_OUTPUT_HANDLE, 'a')],
      nodes: [createConnector('c'), createNode('b')],
    });
    const nodes = toFlowNodes(doc);
    const target = nodes.find((node) => node.id === 'b');

    expect(target?.type).toBe('invocation');
    expect(target?.type === 'invocation' ? target.data.connectedTargetHandles : []).toEqual([]);
  });

  it('carries selection across rebuilds and toggles it without copying unchanged nodes', () => {
    const doc = createDoc();
    const selected = withNodeSelection(toFlowNodes(doc), new Set(['a']));

    expect(selected[0]?.selected).toBe(true);

    const rebuilt = toFlowNodes(doc, selected);

    expect(rebuilt[0]?.selected).toBe(true);

    // Re-applying the same selection set returns identical node objects.
    const reselected = withNodeSelection(selected, new Set(['a']));

    expect(reselected[0]).toBe(selected[0]);
  });

  it('builds current_image nodes and reuses them when unchanged', () => {
    const currentImage = buildCurrentImageNode({ x: 0, y: 0 });
    const doc = createDoc({ nodes: [createNode('a'), currentImage] });
    const first = toFlowNodes(doc);

    expect(first[1]?.type).toBe('current_image');
    expect(toFlowNodes(doc, first)[1]).toBe(first[1]);
  });

  it('reuses unchanged edge objects but replaces edges on type change', () => {
    const doc = createDoc();
    const first = toFlowEdges(doc, [], 'default');
    const same = toFlowEdges(doc, first, 'default');

    expect(same[0]).toBe(first[0]);

    const restyled = toFlowEdges(doc, first, 'step');

    expect(restyled[0]).not.toBe(first[0]);
    expect(restyled[0]?.type).toBe('step');
  });

  it('adds field type metadata for custom edge rendering', () => {
    const doc = createDoc();
    const edge = toFlowEdges(doc, [], 'default', new Set(), createTemplates())[0];

    expect(edge?.data).toMatchObject({
      fieldTypeLabel: 'Integer',
      pathType: 'default',
      stroke: '#f87171',
      strokeWidth: 2,
    });
  });

  it('uses line pattern metadata for collection field types', () => {
    const doc = createDoc();
    const data = getWorkflowEdgeData(doc, doc.edges[0]!, 'step', createTemplates(collection('ImageField')));

    expect(data).toMatchObject({
      fieldTypeLabel: 'Image Collection',
      pathType: 'step',
      stroke: '#c4b5fd',
      strokeDasharray: '8 4',
      strokeWidth: 2.5,
    });
  });

  it('draws a stable, read-only Branch link from ownership alone, only while both boundaries exist', () => {
    const entry = createNode('entry');
    entry.data.type = 'branch';
    const join = createNode('join');
    join.data.type = 'branch_return';
    const document = createDoc({
      nodes: [entry, join, createNode('consumer')],
      branches: { entry: { true_members: [], false_members: [], return_id: join.id } },
      edges: [createEdge('output', entry.id, 'consumer')],
    });
    const drawn = toFlowEdges(document);
    const link = drawn.find((edge) => edge.sourceHandle === 'branch_linkage');
    expect(link).toMatchObject({
      data: { strokeDasharray: '6 4' },
      deletable: false,
      focusable: false,
      reconnectable: false,
      selectable: false,
      source: entry.id,
      target: join.id,
      targetHandle: 'branch_linkage',
    });
    expect(document.edges).toHaveLength(1);
    expect(toFlowEdges(document, drawn)).toBe(drawn);
    const afterDeletion = toFlowEdges({ ...document, nodes: document.nodes.filter((node) => node !== join) }, drawn);
    expect(afterDeletion.map(({ id }) => id)).toEqual(['output']);
  });

  it('retains Branch link endpoints in compact mode without exposing hidden outputs on either node', () => {
    const entry = createNode('a');
    entry.data.type = 'branch';
    const join = createNode('b');
    join.data.type = 'branch_return';
    const doc = createDoc({
      branches: { a: { true_members: [], false_members: [], return_id: 'b' } },
      nodes: [entry, join],
      edges: [],
    });
    const branch = { ...createTemplate(), type: 'branch' };
    branch.outputs.selected = { ...branch.outputs.value!, name: 'selected', uiHidden: true };
    branch.outputs.branch_linkage = { ...branch.outputs.value!, name: 'branch_linkage' };
    const branch_return = { ...createTemplate(), type: 'branch_return' };
    branch_return.outputs.value!.uiHidden = true;
    const [source, target] = toFlowNodes(doc, [], { branch, branch_return }, undefined, true);
    expect(source?.type === 'invocation' && source.data.connectedSourceHandles).toEqual(['branch_linkage']);
    expect(target?.type === 'invocation' && target.data.connectedTargetHandles).toEqual(['branch_linkage']);
    expect(
      source?.type === 'invocation' && source.data.template?.outputTemplates.map(({ name }) => name)
    ).not.toContain('selected');
    expect(target?.type === 'invocation' && target.data.template?.outputTemplates).toEqual([]);
  });

  it('renders direct loop linkage edges with their dedicated flow type and style', () => {
    const doc = createDoc({
      edges: [{ ...createEdge('link', 'a', 'value', 'b', 'a'), type: 'loop_linkage' }],
    });
    const rendered = toFlowEdges(doc, [], 'step', new Set(), createTemplates());

    expect(rendered[0]).toMatchObject({
      data: { fieldTypeLabel: null, isLoopLinkage: true, stroke: '#22c55e', strokeDasharray: '6 4' },
      type: 'loop_linkage',
    });
  });

  it('replaces edges when templates resolve their field type styling', () => {
    const doc = createDoc();
    const untyped = toFlowEdges(doc, [], 'default');
    const typed = toFlowEdges(doc, untyped, 'default', new Set(), createTemplates());

    expect(typed[0]).not.toBe(untyped[0]);
    expect(untyped[0]?.data?.fieldTypeLabel).toBeNull();
    expect(typed[0]?.data?.fieldTypeLabel).toBe('Integer');
  });

  it('styles edges connected to selected nodes without persisting the highlight after deselection', () => {
    const doc = createDoc();
    const highlighted = toFlowEdges(doc, [], 'default', new Set(['a']));

    expect(highlighted[0]?.animated).toBe(true);
    expect(highlighted[0]?.className).toBe('workflow-selected-node-edge');
    // Let xyflow elevate selected edges; extra z-index lets wide interaction paths intercept selected-node controls.
    expect(highlighted[0]?.zIndex).toBeUndefined();
    expect(highlighted[0]?.style).toEqual({ strokeWidth: 2 });
    expect(toFlowEdges(doc, highlighted, 'default', new Set(['a']))[0]).toBe(highlighted[0]);

    const cleared = toFlowEdges(doc, highlighted, 'default');

    expect(cleared[0]).not.toBe(highlighted[0]);
    expect(cleared[0]?.animated).toBeUndefined();
    expect(cleared[0]?.className).toBeUndefined();
    expect(cleared[0]?.style).toBeUndefined();
  });

  it('keeps selected-node edge styling but disables edge animation when motion is reduced', () => {
    const doc = createDoc();
    const highlighted = toFlowEdges(doc, [], 'default', new Set(['a']), undefined, true);

    expect(highlighted[0]?.animated).toBeUndefined();
    expect(highlighted[0]?.className).toBe('workflow-selected-node-edge');
    expect(highlighted[0]?.style).toEqual({ strokeWidth: 2 });
  });
});

describe('collapsed edges', () => {
  const collapsed = (id: string): WorkflowInvocationNode => ({
    ...createNode(id),
    data: { ...createNode(id).data, isOpen: false },
  });
  // a and b are collapsed with two edges between them; c is open, fed by collapsed a.
  const doc = createDoc({
    edges: [createEdge('ab1', 'a', 'b'), createEdge('ab2', 'a', 'b', 'value', 'b2'), createEdge('ac', 'a', 'c')],
    nodes: [collapsed('a'), collapsed('b'), createNode('c')],
  });

  it('draws the edges between two collapsed nodes as one, with its count, and leaves the rest as they are', () => {
    const edges = toFlowEdges(doc, [], 'default', undefined, createTemplates());
    const byId = new Map(edges.map((edge) => [edge.id, edge]));

    expect(byId.get('ab1')?.hidden).toBeUndefined();
    expect(byId.get('ab1')?.data?.collapsedEdgeIds).toEqual(['ab1', 'ab2']);
    expect(byId.get('ab2')?.hidden).toBe(true);
    expect(byId.get('ac')?.hidden).toBeUndefined();
    expect(byId.get('ac')?.data?.collapsedEdgeIds).toBeUndefined();
    // Every flow edge keeps its document endpoints: collapsing changes only how they draw.
    expect(
      edges.map(({ id, source, sourceHandle, target, targetHandle }) => ({
        id,
        source,
        sourceHandle,
        target,
        targetHandle,
      }))
    ).toEqual(
      doc.edges.map(({ id, source, sourceHandle, target, targetHandle }) => ({
        id,
        source,
        sourceHandle,
        target,
        targetHandle,
      }))
    );
  });

  it('keeps each edge’s own type data, so a view drawing every node open draws it as itself', () => {
    const typed = toFlowEdges(doc, [], 'default', undefined, createTemplates());
    const open = toFlowEdges(
      { ...doc, nodes: [createNode('a'), createNode('b'), createNode('c')] },
      [],
      'default',
      undefined,
      createTemplates()
    );

    for (const edge of typed) {
      const { collapsedEdgeIds: _collapsedEdgeIds, ...data } = edge.data ?? {};
      expect(data).toEqual(open.find((other) => other.id === edge.id)?.data);
    }
  });

  it('lets no end at a merged port be dragged, and keeps the open end of a single edge movable', () => {
    const fed = { ...doc, edges: [...doc.edges, createEdge('cb', 'c', 'b')] };
    const ends = new Map(
      toFlowEdges(fed, [], 'default', undefined, createTemplates()).map((edge) => [edge.id, edge.reconnectable])
    );

    expect(ends.get('ab1')).toBe(false);
    expect(ends.get('ab2')).toBe(false);
    expect(ends.get('ac')).toBe('target');
    expect(ends.get('cb')).toBe('source');
    expect(toFlowEdges(createDoc(), [], 'default', undefined, createTemplates())[0]?.reconnectable).toBeUndefined();
  });

  it('selects a group as one, so its drawn edge and the edges it stands for always agree', () => {
    // An edge selected while both nodes were open stays selected when they collapse: so is the rest of its group.
    const openDoc = { ...doc, nodes: [createNode('a'), createNode('b'), createNode('c')] };
    const selectedWhileOpen = toFlowEdges(openDoc).map((edge) => ({ ...edge, selected: edge.id === 'ab2' }));
    const collapsedEdges = toFlowEdges(doc, selectedWhileOpen);

    expect(collapsedEdges.filter((edge) => edge.selected).map((edge) => edge.id)).toEqual(['ab1', 'ab2']);
    expect(collapsedEdges.find((edge) => edge.id === 'ac')?.selected).toBe(false);
  });

  it('selects a group by its drawn edge, ignoring changes xyflow reports for the hidden edges', () => {
    const state = (selected: string[]) => ['ab1', 'ab2', 'ac'].map((id) => ({ id, selected: selected.includes(id) }));
    const select = (id: string, selected: boolean) => ({ id, selected, type: 'select' as const });

    expect(getCollapsedEdgeLayout(doc)).toBe(getCollapsedEdgeLayout(doc));
    // Selecting the drawn edge selects the edge it hides.
    expect(withCollapsedGroupSelection(doc, [select('ab1', true), select('ac', false)], state(['ac']))).toEqual([
      select('ab1', true),
      select('ac', false),
      select('ab2', true),
    ]);
    // Clicking the selected drawn edge again: xyflow reports only the hidden edge's deselect. The group stays.
    expect(withCollapsedGroupSelection(doc, [select('ab2', false)], state(['ab1', 'ab2']))).toEqual([]);
    // Clicking the drawn edge of a half-selected group (a hidden edge selected with others): xyflow selects it and
    // deselects the rest, the hidden edge among them. That deselect is dropped: the group is selected, the rest not.
    expect(
      withCollapsedGroupSelection(
        doc,
        [select('ab1', true), select('ab2', false), select('ac', false)],
        state(['ab2', 'ac'])
      )
    ).toEqual([select('ab1', true), select('ac', false)]);
    // Clearing everything deselects the drawn edge, and so the group.
    expect(
      withCollapsedGroupSelection(
        doc,
        [select('ab1', false), select('ab2', false), select('ac', false)],
        state(['ab1', 'ab2', 'ac'])
      )
    ).toEqual([select('ab1', false), select('ac', false), select('ab2', false)]);
    // Nothing collapsed: the changes pass through.
    const open = [select('e1', true)];
    expect(withCollapsedGroupSelection(createDoc(), open, [{ id: 'e1', selected: false }])).toEqual(open);
  });

  it('restores every edge when either node opens', () => {
    const opened = { ...doc, nodes: [createNode('a'), collapsed('b'), createNode('c')] };
    const edges = toFlowEdges(opened, toFlowEdges(doc), 'default', undefined, createTemplates());

    expect(edges.every((edge) => edge.hidden === undefined && edge.data?.collapsedEdgeIds === undefined)).toBe(true);
  });

  it('widens a collapsed edge to every edge it stands for, and leaves other edges alone', () => {
    expect(withCollapsedEdgeSiblings(doc, ['ab2'])).toEqual(['ab1', 'ab2']);
    expect(withCollapsedEdgeSiblings(doc, ['ac', 'ab1'])).toEqual(['ac', 'ab1', 'ab2']);
    expect(
      withCollapsedEdgeSiblings({ ...doc, nodes: [createNode('a'), collapsed('b'), createNode('c')] }, ['ab1'])
    ).toEqual(['ab1']);
  });
});
