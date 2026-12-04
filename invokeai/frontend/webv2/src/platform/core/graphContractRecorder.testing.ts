/** Records the node types, edge fields and literal inputs of compiled graphs into the cross-stack contract JSON. */

interface RecordableGraph {
  nodes: Record<string, { type: string; [field: string]: unknown }>;
  edges: { source: { node_id: string; field: string }; destination: { node_id: string; field: string } }[];
}

interface NodeFields {
  inputs: Set<string>;
  literals: Map<string, Map<string, unknown>>;
  outputs: Set<string>;
}

interface RecorderOptions {
  /**
   * Whether to keep an object (or array) value so the backend validates it against the field's annotation. Off by
   * default: most object values are model identifiers and images from the fixtures, which would churn the snapshot
   * and say nothing about the contract. Opt in for builders that construct their own structured values.
   */
  keepObject?: (field: string, value: object) => boolean;
}

export const createGraphContractRecorder = ({ keepObject }: RecorderOptions = {}) => {
  const fields: Record<string, NodeFields> = {};
  const connections = new Set<string>();
  const fieldsFor = (nodeType: string) =>
    (fields[nodeType] ??= { inputs: new Set(), literals: new Map(), outputs: new Set() });

  return {
    record(graph: RecordableGraph): void {
      for (const node of Object.values(graph.nodes)) {
        const { literals } = fieldsFor(node.type);

        for (const [field, value] of Object.entries(node)) {
          // `id` and `type` address the node rather than feed it, and an undefined value is not serialized into the
          // request at all: the builders use it to mean "leave the default".
          if (field === 'id' || field === 'type' || value === undefined) {
            continue;
          }

          const values = literals.get(field) ?? new Map<string, unknown>();
          literals.set(field, values);

          // Objects are model identifiers and images from the fixtures unless the caller opts a value in.
          if (value === null || typeof value !== 'object' || keepObject?.(field, value)) {
            values.set(JSON.stringify(value), value);
          }
        }
      }

      for (const edge of graph.edges) {
        const source = graph.nodes[edge.source.node_id]!.type;
        const destination = graph.nodes[edge.destination.node_id]!.type;

        fieldsFor(source).outputs.add(edge.source.field);
        fieldsFor(destination).inputs.add(edge.destination.field);
        // The connection by node TYPE, so the Python side can ask the backend whether the two field types are
        // compatible. Field names alone are not enough: a float wired into an int is two valid names and a graph the
        // queue refuses at enqueue.
        connections.add([source, edge.source.field, destination, edge.destination.field].join(' '));
      }
    },

    /** The snapshot text; `byBase` is whatever per-architecture (or per-operation) index the caller keeps. */
    serialize(comment: string, byBase: Record<string, unknown>): string {
      const contract = {
        connections: [...connections].sort(),
        _comment: comment,
        byBase,
        fieldsByNodeType: Object.fromEntries(
          Object.entries(fields)
            .sort(([a], [b]) => a.localeCompare(b))
            .map(([nodeType, { inputs, literals, outputs }]) => [
              nodeType,
              {
                inputs: [...inputs].sort(),
                literalInputs: Object.fromEntries(
                  [...literals]
                    .sort(([a], [b]) => a.localeCompare(b))
                    .map(([field, values]) => [
                      field,
                      [...values].sort(([a], [b]) => a.localeCompare(b)).map(([, value]) => value),
                    ])
                ),
                outputs: [...outputs].sort(),
              },
            ])
        ),
      };

      return `${JSON.stringify(contract, null, 2)}\n`;
    },
  };
};
