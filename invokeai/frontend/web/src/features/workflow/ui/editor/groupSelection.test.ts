import type { WorkflowEdge, WorkflowInvocationNode } from '@features/workflow/contracts';

import { describe, expect, it } from 'vitest';

import { getGroupBounds, getGroupSelection } from './flowAdapters';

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

  it('includes both branch arms, their pair and nested loops without absorbing stale references', () => {
    const graph = {
      nodes: [...nodes, node('branch', 'branch'), node('join', 'branch_return'), node('disconnected')],
      edges,
      branches: {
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
