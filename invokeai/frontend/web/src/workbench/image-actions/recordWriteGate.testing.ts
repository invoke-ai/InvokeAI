/** Graph normalization and failure text shared by the image and video record write gates. */

import type { BackendGraphContract } from '@features/generation/contracts';

import { areJsonValuesStructurallyEqual } from '@platform/core/json';

type Json = Record<string, unknown>;

interface NormalizedNode {
  type: unknown;
  fields: Json;
}

export interface NormalizedGraph {
  nodes: NormalizedNode[];
  edges: Json[];
}

export const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

/**
 * What a run reads from the graph: no graph id, no metadata node or its edges, no literal an edge overwrites at run
 * time (`_set_node_inputs` in graph_execution_runtime.py; collect and iterate take theirs from edges only), node ids by
 * insertion order since `createId` ids are random.
 */
export const normalizeGraph = (backendGraph: BackendGraphContract): NormalizedGraph => {
  const kept = Object.values(clone(backendGraph.nodes)).filter((node) => node.type !== 'core_metadata');
  const ids = new Map(kept.map((node, index) => [node.id, `n${index}`]));
  const edges = backendGraph.edges.filter((edge) => ids.has(edge.source.node_id) && ids.has(edge.destination.node_id));
  const fed = new Set(edges.map((edge) => `${edge.destination.node_id}\0${edge.destination.field}`));

  return {
    edges: edges.map((edge) => ({
      destination: { field: edge.destination.field, node: ids.get(edge.destination.node_id) },
      source: { field: edge.source.field, node: ids.get(edge.source.node_id) },
      type: edge.type ?? 'default',
    })),
    nodes: kept.map(({ id, type, ...fields }) => {
      const read: Json = {};

      if (type !== 'collect' && type !== 'iterate') {
        for (const [field, value] of Object.entries(fields)) {
          if (!fed.has(`${id}\0${field}`)) {
            read[field] = value;
          }
        }
      }

      return { fields: read, type };
    }),
  };
};

/** Where two graphs differ, as `type.field` for a changed field and `+type` / `-type` for a node only one has. */
export const graphHint = (before: NormalizedGraph, after: NormalizedGraph): string => {
  const hints: string[] = [];

  if (before.nodes.length !== after.nodes.length) {
    const counts = new Map<string, number>();

    for (const { type } of after.nodes) {
      counts.set(String(type), (counts.get(String(type)) ?? 0) + 1);
    }

    for (const { type } of before.nodes) {
      counts.set(String(type), (counts.get(String(type)) ?? 0) - 1);
    }

    for (const [type, count] of counts) {
      if (count !== 0) {
        hints.push(`${count > 0 ? '+' : '-'}${type}`);
      }
    }
  } else {
    before.nodes.forEach((node, index) => {
      const other = after.nodes[index]!;

      if (node.type !== other.type) {
        hints.push(`${String(node.type)} -> ${String(other.type)}`);
        return;
      }

      for (const field of new Set([...Object.keys(node.fields), ...Object.keys(other.fields)])) {
        if (!areJsonValuesStructurallyEqual(node.fields[field], other.fields[field])) {
          hints.push(`${String(node.type)}.${field}`);
        }
      }
    });
  }

  if (hints.length === 0) {
    hints.push('edges');
  }

  return hints.slice(0, 4).join(', ');
};

export const show = (value: unknown): string => {
  const text =
    value && typeof value === 'object' && 'key' in value && typeof value.key === 'string'
      ? `model ${value.key}`
      : (JSON.stringify(value) ?? 'undefined');

  return text.length > 70 ? `${text.slice(0, 67)}...` : text;
};
