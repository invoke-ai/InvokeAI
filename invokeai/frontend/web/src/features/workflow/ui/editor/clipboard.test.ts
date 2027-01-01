import type {
  ProjectGraphState,
  WorkflowConnectorNode,
  WorkflowEdge,
  WorkflowInvocationNode,
} from '@features/workflow/contracts';

import { createProjectGraph, projectGraphReducer } from '@features/workflow/utility';
import { describe, expect, it } from 'vitest';

import { buildDuplicateElements, buildPasteElements, copyNodesToClipboard, hasClipboardNodes } from './clipboard';

const createNode = (id: string, x: number, y: number, type = 'add'): WorkflowInvocationNode => ({
  data: {
    inputs: { a: { label: '', name: 'a', value: 1 } },
    isIntermediate: true,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    type,
    useCache: true,
    version: '1.0.0',
  },
  id,
  position: { x, y },
  type: 'invocation',
});

const createEdge = (id: string, source: string, target: string): WorkflowEdge => ({
  id,
  source,
  sourceHandle: 'value',
  target,
  targetHandle: 'a',
  type: 'default',
});

const createConnector = (id: string): WorkflowConnectorNode => ({
  data: { label: '' },
  id,
  position: { x: 50, y: 0 },
  type: 'connector',
});

const connectorEdge = (id: string, source: string, target: string): WorkflowEdge => ({
  id,
  source,
  sourceHandle: source.startsWith('connector') ? 'out' : 'value',
  target,
  targetHandle: target.startsWith('connector') ? 'in' : 'a',
  type: 'default',
});

const createDoc = (): ProjectGraphState => ({
  ...createProjectGraph('clipboard-test'),
  edges: [createEdge('edge-1', 'node-a', 'node-b'), createEdge('edge-2', 'node-outside', 'node-a')],
  nodes: [createNode('node-a', 0, 0), createNode('node-b', 100, 50), createNode('node-outside', -200, 0)],
});

const createBranchDoc = (): ProjectGraphState => {
  const doc = createDoc();
  doc.branches = { entry: { false_members: ['raw'], return_id: 'join', true_members: ['node-a', 'node-b'] } };
  doc.edges.push(
    { ...createEdge('on', 'node-b', 'join'), targetHandle: 'true_input' },
    { ...createEdge('off', 'raw', 'join'), targetHandle: 'false_input' }
  );
  doc.nodes.push(
    createNode('entry', 0, 300, 'branch'),
    createNode('join', 600, 300, 'branch_return'),
    createNode('raw', 300, 500)
  );
  return doc;
};

describe('workflow clipboard', () => {
  it('remaps branch relationships while detaching copied nodes from their visual group', () => {
    const ids = ['entry', 'join', 'node-a', 'node-b', 'raw'];
    const doc = projectGraphReducer(createBranchDoc(), {
      type: 'groupNodes',
      bounds: { x: 0, y: 0, width: 888, height: 660 },
      groupId: 'frame',
      label: 'Branch',
      nodeIds: ids,
    });
    expect(copyNodesToClipboard(doc, ids)).toBe(5);
    for (const copy of [buildPasteElements(), buildDuplicateElements(doc, ids)!]) {
      const [a, b, entry, join, raw] = copy.nodes.map(({ id }) => id);
      expect(copy.nodes.every(({ id }) => !ids.includes(id))).toBe(true);
      expect(copy.branches).toEqual({
        [entry!]: { false_members: [raw], return_id: join, true_members: [a, b] },
      });
      expect(copy.edges.map(({ source, target }) => [source, target])).toEqual([
        [a, b],
        [b, join],
        [raw, join],
      ]);
      const next = projectGraphReducer(doc, { ...copy, type: 'addGraphElements' });
      expect(next.nodes.filter(({ visualGroup }) => visualGroup?.id === 'frame').map(({ id }) => id)).toEqual(
        doc.nodes.filter(({ id }) => ids.includes(id)).map(({ id }) => id)
      );
      expect(next.visualGroups).toEqual(doc.visualGroups);
      expect(next.branches).toEqual({ ...doc.branches, ...copy.branches });
    }
  });

  it('declines a lone endpoint without overwriting the clipboard, even if its pair is missing', () => {
    const doc = createBranchDoc();
    copyNodesToClipboard(createDoc(), ['node-a']);
    expect(copyNodesToClipboard(doc, ['entry', 'node-a'])).toBeNull();
    expect(buildDuplicateElements(doc, ['join'])).toBeNull();
    expect(copyNodesToClipboard({ ...doc, branches: undefined }, ['join'])).toBeNull();
    expect(buildPasteElements().nodes).toHaveLength(1);
  });

  it('copies a pair with only its selected members and no incoming wires from omitted members', () => {
    const doc = createBranchDoc();
    const ids = ['entry', 'join', 'node-a'];
    expect(copyNodesToClipboard(doc, ids)).toBe(3);
    const paste = buildPasteElements({ withConnections: true });
    for (const copy of [paste, buildDuplicateElements(doc, ids)!]) {
      const [a, entry, join] = copy.nodes.map(({ id }) => id);
      expect(copy.branches).toEqual({ [entry!]: { false_members: [], return_id: join, true_members: [a] } });
    }
    const next = projectGraphReducer(doc, { ...paste, type: 'addGraphElements' });
    expect(next.edges.slice(doc.edges.length)).toMatchObject([{ source: 'node-outside', target: paste.nodes[0]!.id }]);
  });

  it('detaches copied members, even after endpoint deletion', () => {
    const doc = createBranchDoc();
    const broken = projectGraphReducer(doc, { type: 'removeNodes', nodeIds: ['entry', 'join'] });
    for (const graph of [doc, broken]) {
      const ids = ['node-a', 'node-b', 'raw'];
      expect(copyNodesToClipboard(graph, ids)).toBe(3);
      const paste = buildPasteElements();
      expect(paste.branches).toBeUndefined();
      expect(paste.edges).toMatchObject([{ source: paste.nodes[0]!.id, target: paste.nodes[1]!.id }]);
    }
  });

  it('keeps in-place duplicates in their original arms, even after endpoint deletion', () => {
    const doc = createBranchDoc();
    const broken = projectGraphReducer(doc, { type: 'removeNodes', nodeIds: ['entry', 'join'] });
    for (const graph of [doc, broken]) {
      const duplicate = buildDuplicateElements(graph, ['node-a', 'node-b', 'raw'])!;
      const [a, b, raw] = duplicate.nodes.map(({ id }) => id);
      const next = projectGraphReducer(graph, { ...duplicate, type: 'addGraphElements' });
      expect(next.branches?.entry).toEqual({
        false_members: ['raw', raw],
        return_id: 'join',
        true_members: ['node-a', 'node-b', a, b],
      });
      expect(graph.branches?.entry?.true_members).toEqual(['node-a', 'node-b']);
    }
  });

  it('does not resurrect a broken pair or insert detached duplicates after its last members leave', () => {
    const broken = projectGraphReducer(createBranchDoc(), { type: 'removeNodes', nodeIds: ['entry', 'join'] });
    const duplicate = buildDuplicateElements(broken, ['node-a'])!;
    const detached = projectGraphReducer(broken, {
      type: 'setBranchMembership',
      ownerId: null,
      arm: 'true',
      nodeIds: ['node-a', 'node-b', 'raw'],
    });
    expect(detached.branches).toBeUndefined();
    expect(projectGraphReducer(detached, { ...duplicate, type: 'addGraphElements' })).toBe(detached);
  });

  it('drops incoming connections through connectors whose source joined an arm after copying', () => {
    const doc = createBranchDoc();
    doc.nodes.push(createConnector('connector'));
    doc.edges = [
      connectorEdge('outside-to-c', 'node-outside', 'connector'),
      connectorEdge('c-to-b', 'connector', 'node-b'),
    ];
    expect(copyNodesToClipboard(doc, ['node-b'])).toBe(1);
    const assigned = projectGraphReducer(doc, {
      type: 'setBranchMembership',
      ownerId: 'entry',
      arm: 'true',
      nodeIds: ['node-outside'],
    });
    const paste = buildPasteElements({ withConnections: true });
    const next = projectGraphReducer(assigned, { ...paste, type: 'addGraphElements' });
    expect(next.nodes).toContainEqual(paste.nodes[0]);
    expect(next.edges).toEqual(doc.edges);
  });

  it('copies selected nodes with only their internal edges', () => {
    const copiedCount = copyNodesToClipboard(createDoc(), ['node-a', 'node-b']);

    expect(copiedCount).toBe(2);
    expect(hasClipboardNodes()).toBe(true);

    const { edges, nodes } = buildPasteElements();

    expect(nodes).toHaveLength(2);
    // The edge from node-outside is not part of the copied set.
    expect(edges).toHaveLength(1);
  });

  it('pastes and duplicates group members independently of their original frame', () => {
    const doc = createDoc();
    doc.nodes[0]!.visualGroup = { id: 'frame', label: 'References' };

    copyNodesToClipboard(doc, ['node-a']);
    for (const { nodes } of [buildPasteElements(), buildDuplicateElements(doc, ['node-a'])!]) {
      expect(nodes).toHaveLength(1);
      expect(nodes[0]).not.toHaveProperty('visualGroup');
    }
    expect(doc.nodes[0]?.visualGroup?.id).toBe('frame');
  });

  it('pastes with fresh ids, remapped edges, and offset positions', () => {
    copyNodesToClipboard(createDoc(), ['node-a', 'node-b']);

    const { edges, nodes } = buildPasteElements();
    const pastedIds = new Set(nodes.map((node) => node.id));

    expect(pastedIds.has('node-a')).toBe(false);
    expect(pastedIds.has('node-b')).toBe(false);
    expect(edges[0]?.id).not.toBe('edge-1');
    expect(pastedIds.has(edges[0]?.source ?? '')).toBe(true);
    expect(pastedIds.has(edges[0]?.target ?? '')).toBe(true);
    expect(nodes[0]?.position).toEqual({ x: 32, y: 32 });

    // Pasting twice yields fresh ids each time.
    const second = buildPasteElements();

    expect(second.nodes.every((node) => !pastedIds.has(node.id))).toBe(true);
  });

  it('anchors the pasted group on an explicit position, preserving relative layout', () => {
    copyNodesToClipboard(createDoc(), ['node-a', 'node-b']);

    const { nodes } = buildPasteElements({ placement: { align: 'top-left', point: { x: 500, y: 500 } } });

    expect(nodes.map((node) => node.position)).toEqual([
      { x: 500, y: 500 },
      { x: 600, y: 550 },
    ]);
  });

  it("centers the group's node positions on a point, preserving relative layout", () => {
    copyNodesToClipboard(createDoc(), ['node-a', 'node-b']);

    const { nodes } = buildPasteElements({ placement: { align: 'center', point: { x: 500, y: 500 } } });

    // Positions span (0,0)–(100,50); their middle (50,25) lands on the point.
    expect(nodes.map((node) => node.position)).toEqual([
      { x: 450, y: 475 },
      { x: 550, y: 525 },
    ]);
  });

  it('keeps edges from outside nodes only when pasting with connections', () => {
    copyNodesToClipboard(createDoc(), ['node-a']);

    expect(buildPasteElements().edges).toEqual([]);

    const { edges, nodes } = buildPasteElements({ withConnections: true });

    expect(edges).toHaveLength(1);
    expect(edges[0]).toMatchObject({ source: 'node-outside', target: nodes[0]?.id });
    expect(edges[0]?.id).not.toBe('edge-2');
  });

  it('never carries a loop linkage into a pasted copy', () => {
    copyNodesToClipboard(
      {
        ...createDoc(),
        edges: [
          { ...createEdge('linkage', 'node-outside', 'node-a'), targetHandle: 'loop_linkage', type: 'loop_linkage' },
          { ...createEdge('aliased-linkage', 'node-outside', 'node-a'), targetHandle: 'loop_linkage' },
        ],
      },
      ['node-a']
    );

    expect(buildPasteElements({ withConnections: true }).edges).toEqual([]);
  });

  it('copies an unselected connector that bridges two copied nodes', () => {
    const doc: ProjectGraphState = {
      ...createProjectGraph('clipboard-connector-test'),
      edges: [
        connectorEdge('a-to-c1', 'node-a', 'connector-1'),
        connectorEdge('c1-to-c2', 'connector-1', 'connector-2'),
        connectorEdge('c2-to-b', 'connector-2', 'node-b'),
        connectorEdge('outside-to-c3', 'node-outside', 'connector-3'),
        connectorEdge('c3-to-b', 'connector-3', 'node-b'),
        connectorEdge('a-to-c4', 'node-a', 'connector-4'),
        connectorEdge('c4-to-outside', 'connector-4', 'node-outside'),
      ],
      nodes: [
        createNode('node-a', 0, 0),
        createNode('node-b', 100, 50),
        createNode('node-outside', -200, 0),
        createConnector('connector-1'),
        createConnector('connector-2'),
        createConnector('connector-3'),
        createConnector('connector-4'),
      ],
    };

    expect(copyNodesToClipboard(doc, ['node-a', 'node-b'])).toBe(2);

    const { edges, nodes } = buildPasteElements();
    const originalIdByPastedId = new Map(
      nodes.map((node, index) => [node.id, ['node-a', 'node-b', 'connector-1', 'connector-2'][index]])
    );

    // Connectors 3 (fed from outside) and 4 (leading outside) do not bridge the copy.
    expect(nodes.map((node) => node.type)).toEqual(['invocation', 'invocation', 'connector', 'connector']);
    expect(
      edges.map((edge) => `${originalIdByPastedId.get(edge.source)}->${originalIdByPastedId.get(edge.target)}`)
    ).toEqual(['node-a->connector-1', 'connector-1->connector-2', 'connector-2->node-b']);
  });

  it('duplicates in place without touching the clipboard', () => {
    copyNodesToClipboard(createDoc(), ['node-a']);

    const { edges, nodes } = buildDuplicateElements(createDoc(), ['node-a', 'node-b'])!;

    expect(nodes).toHaveLength(2);
    expect(edges).toHaveLength(1);
    expect(buildPasteElements().nodes).toHaveLength(1);
  });

  it('copying nothing leaves the clipboard untouched', () => {
    copyNodesToClipboard(createDoc(), ['node-a']);

    expect(copyNodesToClipboard(createDoc(), ['missing-node'])).toBe(0);
    expect(buildPasteElements().nodes).toHaveLength(1);
  });
});
