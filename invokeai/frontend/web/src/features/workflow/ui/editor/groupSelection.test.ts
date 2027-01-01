import type { WorkflowEdge, WorkflowInvocationNode } from '@features/workflow/contracts';

import {
  buildConnectorNode,
  createProjectGraph,
  getGroupSelection,
  projectGraphReducer,
} from '@features/workflow/utility';
import { getNodesBounds } from '@xyflow/react';
import { describe, expect, it } from 'vitest';

import { getGroupBounds } from './flowAdapters';

const node = (id: string, type = 'integer'): WorkflowInvocationNode => ({
  id,
  type: 'invocation',
  position: { x: 0, y: 0 },
  data: {
    type,
    inputs: {},
    isIntermediate: true,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    useCache: true,
    version: '1.0.0',
  },
});
const nodes = [node('start', 'for'), node('body'), node('end', 'for_return'), node('outside')];
const edges: WorkflowEdge[] = [
  { id: 'iteration', type: 'default', source: 'start', sourceHandle: 'item', target: 'body', targetHandle: 'value' },
  { id: 'output', type: 'default', source: 'body', sourceHandle: 'value', target: 'end', targetHandle: 'output' },
  {
    id: 'pair',
    type: 'loop_linkage',
    source: 'start',
    sourceHandle: 'loop_linkage',
    target: 'end',
    targetHandle: 'loop_linkage',
  },
  {
    id: 'consumer',
    type: 'default',
    source: 'start',
    sourceHandle: 'collection',
    target: 'outside',
    targetHandle: 'value',
  },
];

describe('named group selection', () => {
  it.each(['start', 'body', 'end'])(
    'includes only the loop from %s, unless a member already belongs to a frame',
    (id) => {
      const selection = getGroupSelection({ nodes, edges }, [id]);
      expect(selection?.nodeIds.sort()).toEqual(['body', 'end', 'start']);
      const assigned = nodes.map((n) => (n.id === 'end' ? { ...n, visualGroup: { id: 'g', label: 'Existing' } } : n));
      expect(getGroupSelection({ nodes: assigned, edges }, [id])).toBeNull();
    }
  );

  it('leaves single ordinary nodes ungroupable and preserves explicit selections outside the loop', () => {
    expect(getGroupSelection({ nodes, edges }, ['outside'])).toBeNull();
    expect(getGroupSelection({ nodes, edges }, ['body', 'outside', 'start'])?.nodeIds.sort()).toEqual([
      'body',
      'end',
      'outside',
      'start',
    ]);
  });

  it('ignores malformed persisted branches and pairs with unrelated endpoints', () => {
    const graph = { nodes: [...nodes, node('branch', 'branch'), node('join', 'branch_return')], edges };
    const pair = { return_id: 'join', true_members: ['body'], false_members: [] };
    for (const branches of [
      { branch: null },
      { branch: { return_id: 'join' } },
      { branch: { ...pair, true_members: 'body' } },
      { branch: { ...pair, false_members: [null] } },
      { branch: { ...pair, return_id: 'outside' } },
      { outside: pair },
    ]) {
      expect(getGroupSelection({ ...graph, branches }, ['body'])?.nodeIds.sort()).toEqual(['body', 'end', 'start']);
    }
  });

  it.each(['entry', 'join', 'resize', 'pass'])(
    'frames and moves the branch and its internal connector from %s',
    (id) => {
      const graph = {
        ...createProjectGraph('branch'),
        nodes: [
          node('entry', 'branch'),
          { ...node('resize', 'img_resize'), position: { x: 300, y: 0 } },
          { ...buildConnectorNode({ x: 450, y: -250 }), id: 'pass' },
          { ...node('join', 'branch_return'), position: { x: 600, y: 0 } },
          { ...node('fallback', 'image'), position: { x: 1000, y: 0 } },
        ],
        edges: [
          { id: 'a', type: 'default', source: 'resize', sourceHandle: 'image', target: 'pass', targetHandle: 'in' },
          { id: 'b', type: 'default', source: 'pass', sourceHandle: 'out', target: 'join', targetHandle: 'true_input' },
          {
            id: 'c',
            type: 'default',
            source: 'fallback',
            sourceHandle: 'image',
            target: 'join',
            targetHandle: 'false_input',
          },
        ] satisfies WorkflowEdge[],
        branches: { entry: { return_id: 'join', true_members: ['resize'], false_members: [] } },
      };
      const selection = getGroupSelection(graph, [id])!;
      expect(selection.nodeIds.sort()).toEqual(['entry', 'join', 'pass', 'resize']);
      expect(selection.boundaryIds).toEqual(['resize']);
      const bounds = getGroupBounds(selection, (ids) =>
        getNodesBounds(
          graph.nodes
            .filter((n) => ids.includes(n.id))
            .map(({ id, position }) => ({ id, position, data: {}, width: 100, height: 100 }))
        )
      )!;
      expect(bounds).toEqual({ x: 0, y: -250, width: 700, height: 374 });

      const grouped = projectGraphReducer(graph, {
        type: 'groupNodes',
        groupId: 'g',
        label: 'Select size',
        nodeIds: selection.nodeIds,
        bounds,
      });
      const moved = projectGraphReducer(grouped, { type: 'moveGroup', groupId: 'g', x: 10, y: 0 });
      expect(moved.nodes.map((n) => n.position.x)).toEqual([10, 310, 460, 610, 1000]);
    }
  );

  it('includes both arms and nested loops alongside malformed pairs and stale references', () => {
    const graph = {
      nodes: [...nodes, node('branch', 'branch'), node('join', 'branch_return'), node('disconnected')],
      edges,
      branches: {
        malformed: null,
        branch: { return_id: 'join', true_members: ['body'], false_members: ['disconnected', 'removed'] },
        stale: { return_id: 'missing', true_members: ['disconnected', 'outside'], false_members: [] },
      },
    };
    const all = ['body', 'branch', 'disconnected', 'end', 'join', 'start'];
    for (const id of all) {
      const group = getGroupSelection(graph, [id])!;
      expect(group.nodeIds.sort()).toEqual(all);
      expect(group.boundaryIds.sort()).toEqual(['body', 'disconnected', 'end', 'start']);
    }
    const selection = getGroupSelection(graph, ['branch'])!;
    const bounds = getGroupBounds(selection, (ids) =>
      ids.includes('join') ? { x: 0, y: 100, width: 900, height: 200 } : { x: 300, y: 100, width: 300, height: 200 }
    );
    expect(bounds).toEqual({ x: 0, y: 52, width: 900, height: 272 });
  });
});
