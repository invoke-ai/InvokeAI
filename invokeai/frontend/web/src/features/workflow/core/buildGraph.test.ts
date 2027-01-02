import openapi from '@api/openapi.json';
import { parseOpenApiToTemplates } from '@features/workflow/data/templates';
import { describe, expect, it, vi } from 'vitest';

import type * as Connectors from './connectors';
import type { FieldInputTemplate, InvocationTemplate, InvocationTemplatesSnapshot, ProjectGraphState } from './types';

import {
  compileProjectGraph,
  getProjectGraphReadiness,
  isSeedInputField,
  planWorkflowSubmission,
  type ProjectGraphReadinessOptions,
} from './buildGraph';
import { CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX } from './callSavedWorkflow';
import { getResolvedWorkflowEdgesIndexed } from './connectors';
import {
  buildConnectorNode,
  buildInvocationNode,
  buildNotesNode,
  createProjectGraph,
  projectGraphReducer,
} from './document';
import { isNamedAutoBoard } from './fields';
import { previewGraphToDocument, storedGraphToDocument } from './graphToDocument';
import { getLayerWorkflowOutputAvailability } from './layerWorkflow';
import { formatWorkflowReadinessReason } from './readinessIssues';
import { resolveWorkflowBranches, validateConnection } from './validation';
import {
  parseWorkflowJson,
  serializeWorkflowJson,
  stringifyWorkflowJson,
  serializeWorkflowJsonForSubmission,
} from './workflowJson';

vi.mock('./connectors', async (importOriginal) => {
  const actual = await importOriginal<typeof Connectors>();

  return { ...actual, getResolvedWorkflowEdgesIndexed: vi.fn(actual.getResolvedWorkflowEdgesIndexed) };
});

const input = (name: string, overrides: Partial<FieldInputTemplate> = {}): FieldInputTemplate => ({
  default: undefined,
  description: '',
  exclusiveMaximum: null,
  exclusiveMinimum: null,
  fieldKind: 'input',
  input: 'any',
  maximum: null,
  minimum: null,
  multipleOf: null,
  name,
  options: null,
  required: false,
  title: name,
  type: { batch: false, cardinality: 'SINGLE', name: 'StringField' },
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
  ...overrides,
});

const template = (type: string, inputs: Record<string, FieldInputTemplate>): InvocationTemplate => ({
  category: 'test',
  classification: 'stable',
  description: '',
  inputs,
  nodePack: 'invokeai',
  outputs: {
    out: {
      description: '',
      name: 'out',
      title: 'Out',
      type: { batch: false, cardinality: 'SINGLE', name: 'StringField' },
    },
  },
  outputType: `${type}_output`,
  tags: [],
  title: type,
  type,
  useCache: true,
  version: '1.0.0',
});

const templates = {
  sink: template('sink', {
    board: input('board', { type: { batch: false, cardinality: 'SINGLE', name: 'BoardField' } }),
    text: input('text', { required: true }),
  }),
  source: template('source', { value: input('value', { default: 'hello', required: true }) }),
};

const loadedSnapshot: InvocationTemplatesSnapshot = { error: null, status: 'loaded', templates };

const buildDocument = (): { doc: ProjectGraphState; sinkId: string; sourceId: string } => {
  const sourceNode = buildInvocationNode(templates.source, { x: 0, y: 0 });
  const sinkNode = buildInvocationNode(templates.sink, { x: 10, y: 0 });
  let doc = createProjectGraph('compile-test');

  doc = projectGraphReducer(doc, { node: sourceNode, type: 'addNode' });
  doc = projectGraphReducer(doc, { node: sinkNode, type: 'addNode' });
  doc = projectGraphReducer(doc, { node: buildNotesNode({ x: 0, y: 100 }), type: 'addNode' });
  doc = projectGraphReducer(doc, {
    edge: {
      id: 'e1',
      source: sourceNode.id,
      sourceHandle: 'out',
      target: sinkNode.id,
      targetHandle: 'text',
      type: 'default',
    },
    type: 'addEdge',
  });

  return { doc, sinkId: sinkNode.id, sourceId: sourceNode.id };
};

/** Readiness with each reason in its English wording, so expectations read as the user would. */
const readinessInEnglish = (
  document: ProjectGraphState,
  templatesSnapshot: InvocationTemplatesSnapshot,
  options: Partial<ProjectGraphReadinessOptions> = {}
) => {
  const readiness = getProjectGraphReadiness(document, templatesSnapshot, { hasAutoBoard: false, ...options });

  return { ...readiness, reasons: readiness.reasons.map(formatWorkflowReadinessReason) };
};

describe('getProjectGraphReadiness', () => {
  it('requires loaded templates and at least one node', () => {
    const empty = createProjectGraph('empty');

    expect(readinessInEnglish(empty, { error: null, status: 'loading', templates: {} }).reasons[0]).toMatch(
      /still loading/
    );
    expect(readinessInEnglish(empty, loadedSnapshot).reasons[0]).toMatch(/no nodes/);
  });

  it('treats resolved connector output edges as connected required inputs, resolving the document once', () => {
    const sourceNode = buildInvocationNode(templates.source, { x: 0, y: 0 });
    const sinkNode = buildInvocationNode(templates.sink, { x: 10, y: 0 });
    const connector = buildConnectorNode({ x: 5, y: 0 });
    let doc = createProjectGraph('connector-readiness');

    doc = projectGraphReducer(doc, { node: sourceNode, type: 'addNode' });
    doc = projectGraphReducer(doc, { node: sinkNode, type: 'addNode' });
    doc = projectGraphReducer(doc, { node: connector, type: 'addNode' });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'connector-in',
        source: sourceNode.id,
        sourceHandle: 'out',
        target: connector.id,
        targetHandle: 'in',
        type: 'default',
      },
      type: 'addEdge',
    });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'connector-out',
        source: connector.id,
        sourceHandle: 'out',
        target: sinkNode.id,
        targetHandle: 'text',
        type: 'default',
      },
      type: 'addEdge',
    });
    vi.mocked(getResolvedWorkflowEdgesIndexed).mockClear();

    expect(readinessInEnglish(doc, loadedSnapshot)).toEqual({ batch: null, canInvoke: true, reasons: [] });
    planWorkflowSubmission(doc, templates, { batchCount: 1 });
    // Readiness, field judgement, loop validation and compilation share the snapshot's one resolution.
    expect(getResolvedWorkflowEdgesIndexed).toHaveBeenCalledTimes(1);
  });

  it('lets Invoke run a required board exactly when the compiled graph supplies one', () => {
    const boarded = template('boarded', {
      board: input('board', { required: true, type: { batch: false, cardinality: 'SINGLE', name: 'BoardField' } }),
    });
    const built = { ...buildInvocationNode(boarded, { x: 0, y: 0 }), id: 'boarded' };
    const withValue = (value: unknown) => ({ board: { label: '', name: 'board', value } });
    const snapshot: InvocationTemplatesSnapshot = { error: null, status: 'loaded', templates: { boarded } };
    const inputsByCase = {
      absent: {},
      auto: withValue('auto'),
      chosen: withValue({ board_id: 'chosen' }),
      cleared: withValue(null),
      none: withValue('none'),
      unset: withValue(undefined),
    };
    const boardsFor = (autoBoardId: string) =>
      Object.fromEntries(
        Object.entries(inputsByCase).map(([name, inputs]) => {
          const node = { ...built, data: { ...built.data, inputs } };
          const document = { ...createProjectGraph('required-board'), nodes: [node] };
          const { canInvoke } = getProjectGraphReadiness(document, snapshot, {
            hasAutoBoard: isNamedAutoBoard(autoBoardId),
          });
          const { backendGraph } = compileProjectGraph(document, { boarded }, { autoBoardId });
          const board = backendGraph.nodes[node.id]?.board;

          expect(canInvoke, `${name} with ${autoBoardId}`).toBe(board !== undefined);

          return [name, (board as { board_id: string } | undefined)?.board_id];
        })
      );

    expect(boardsFor('none')).toEqual({ chosen: 'chosen' });
    expect(boardsFor('team')).toEqual({
      absent: 'team',
      auto: 'team',
      chosen: 'chosen',
      cleared: 'team',
      unset: 'team',
    });
  });

  it('reports missing required inputs and unknown node types', () => {
    const { doc, sourceId } = buildDocument();
    const withEmptyString = projectGraphReducer(doc, {
      fieldName: 'value',
      nodeId: sourceId,
      type: 'setFieldValue',
      value: '',
    });

    expect(readinessInEnglish(withEmptyString, loadedSnapshot)).toEqual({
      batch: null,
      canInvoke: true,
      reasons: [],
    });

    const withMissingValue = projectGraphReducer(doc, {
      fieldName: 'value',
      nodeId: sourceId,
      type: 'setFieldValue',
      value: undefined,
    });

    expect(readinessInEnglish(withMissingValue, loadedSnapshot).reasons[0]).toMatch(/missing required input/);

    const unknownTemplates: InvocationTemplatesSnapshot = {
      error: null,
      status: 'loaded',
      templates: { source: templates.source },
    };

    expect(readinessInEnglish(doc, unknownTemplates).reasons[0]).toMatch(/Unknown node type "sink"/);
  });

  it('treats only explicitly externally satisfied connection inputs as ready', () => {
    const connectionTemplate = template('connection-sink', {
      image: input('image', {
        input: 'connection',
        required: true,
        title: 'Layer image',
        type: { batch: false, cardinality: 'SINGLE', name: 'ImageField' },
      }),
      mask: input('mask', {
        input: 'connection',
        required: true,
        title: 'Mask image',
        type: { batch: false, cardinality: 'SINGLE', name: 'ImageField' },
      }),
    });
    const node = buildInvocationNode(connectionTemplate, { x: 0, y: 0 });
    const doc = { ...createProjectGraph('external-input'), nodes: [{ ...node, id: 'sink' }] };
    const snapshot: InvocationTemplatesSnapshot = {
      error: null,
      status: 'loaded',
      templates: { 'connection-sink': connectionTemplate },
    };

    expect(readinessInEnglish(doc, snapshot, { externallySatisfiedInputs: new Set(['sink:image']) })).toEqual({
      batch: null,
      canInvoke: false,
      reasons: ['"connection-sink" is missing a connection for "Mask image".'],
    });
    expect(
      readinessInEnglish(doc, snapshot, {
        externallySatisfiedInputs: new Set(['sink:image', 'sink:mask']),
      })
    ).toEqual({ batch: null, canInvoke: true, reasons: [] });
  });
});

describe('compileProjectGraph', () => {
  it('compiles nodes and edges, omitting notes nodes and connected direct values', () => {
    const { doc, sinkId, sourceId } = buildDocument();
    const withStaleValue = projectGraphReducer(doc, {
      fieldName: 'text',
      nodeId: sinkId,
      type: 'setFieldValue',
      value: 'stale direct value',
    });
    const compiled = compileProjectGraph(withStaleValue, templates);
    const backendGraph = compiled.backendGraph;

    expect(backendGraph).toBeDefined();
    expect(Object.keys(backendGraph?.nodes ?? {}).sort()).toEqual([sinkId, sourceId].sort());
    expect(backendGraph?.nodes[sourceId]).toMatchObject({ type: 'source', use_cache: true, value: 'hello' });
    // The connected input's direct value must not be sent alongside the edge.
    expect(backendGraph?.nodes[sinkId]).not.toHaveProperty('text');
    expect(backendGraph?.edges).toEqual([
      { destination: { field: 'text', node_id: sinkId }, source: { field: 'out', node_id: sourceId }, type: 'default' },
    ]);
  });

  it('resolves Auto and an unset board to the auto-add board and leaves None Uncategorized', () => {
    const { doc, sinkId } = buildDocument();
    const withBoard = (value: unknown) =>
      compileProjectGraph(
        projectGraphReducer(doc, { fieldName: 'board', nodeId: sinkId, type: 'setFieldValue', value }),
        templates,
        {
          autoBoardId: 'auto-board',
        }
      ).backendGraph?.nodes[sinkId];

    expect(withBoard('auto')).toMatchObject({ board: { board_id: 'auto-board' } });
    expect(withBoard(undefined)).toMatchObject({ board: { board_id: 'auto-board' } });
    expect(withBoard('none')).not.toHaveProperty('board');
    expect(withBoard({ board_id: 'board-1' })).toMatchObject({ board: { board_id: 'board-1' } });

    // An auto-add board of Uncategorized resolves Auto to no board at all.
    const toUncategorized = projectGraphReducer(doc, {
      fieldName: 'board',
      nodeId: sinkId,
      type: 'setFieldValue',
      value: 'auto',
    });

    expect(
      compileProjectGraph(toUncategorized, templates, { autoBoardId: 'none' }).backendGraph?.nodes[sinkId]
    ).not.toHaveProperty('board');
  });

  it('preserves auto/none board sentinels only in Call Saved Workflow inputs', () => {
    const callTemplate = template('call_saved_workflow', {
      workflow_id: input('workflow_id', { type: { batch: false, cardinality: 'SINGLE', name: 'StringField' } }),
    });
    const callNode = buildInvocationNode(callTemplate, { x: 0, y: 0 });
    const dynamicBoardName = `${CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX}${callNode.id}::board`;
    callNode.data.dynamicInputTemplates = {
      [dynamicBoardName]: input(dynamicBoardName, {
        type: { batch: false, cardinality: 'SINGLE', name: 'BoardField' },
      }),
    };
    callNode.data.inputs[dynamicBoardName] = { label: 'Board', name: dynamicBoardName, value: 'auto' };
    const document = { ...createProjectGraph('call-saved-workflow-board'), nodes: [callNode] };
    const graph = compileProjectGraph(document, { call_saved_workflow: callTemplate }).backendGraph;

    expect(graph.nodes[callNode.id]).not.toHaveProperty(dynamicBoardName);
    expect(graph.nodes[callNode.id]).toMatchObject({
      workflow_inputs: { [dynamicBoardName]: 'auto' },
    });
    // The child workflow's Auto resolves like this workflow's own; None stays a sentinel for its builder.
    const resolved = compileProjectGraph(
      document,
      { call_saved_workflow: callTemplate },
      { autoBoardId: 'auto-board' }
    );

    expect(resolved.backendGraph.nodes[callNode.id]).toMatchObject({
      workflow_inputs: { [dynamicBoardName]: { board_id: 'auto-board' } },
    });

    callNode.data.inputs[dynamicBoardName] = { label: 'Board', name: dynamicBoardName, value: 'none' };

    expect(
      compileProjectGraph(document, { call_saved_workflow: callTemplate }, { autoBoardId: 'auto-board' }).backendGraph
        .nodes[callNode.id]
    ).toMatchObject({ workflow_inputs: { [dynamicBoardName]: 'none' } });
  });

  it('resolves connector chains into executable backend edges', () => {
    const sourceNode = buildInvocationNode(templates.source, { x: 0, y: 0 });
    const sinkNode = buildInvocationNode(templates.sink, { x: 10, y: 0 });
    const connector = buildConnectorNode({ x: 5, y: 0 });
    let doc = createProjectGraph('connector-compile');

    doc = projectGraphReducer(doc, { node: sourceNode, type: 'addNode' });
    doc = projectGraphReducer(doc, { node: sinkNode, type: 'addNode' });
    doc = projectGraphReducer(doc, { node: connector, type: 'addNode' });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'connector-in',
        source: sourceNode.id,
        sourceHandle: 'out',
        target: connector.id,
        targetHandle: 'in',
        type: 'default',
      },
      type: 'addEdge',
    });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'connector-out',
        source: connector.id,
        sourceHandle: 'out',
        target: sinkNode.id,
        targetHandle: 'text',
        type: 'default',
      },
      type: 'addEdge',
    });

    expect(compileProjectGraph(doc, templates).backendGraph?.edges).toEqual([
      {
        destination: { field: 'text', node_id: sinkNode.id },
        source: { field: 'out', node_id: sourceNode.id },
        type: 'default',
      },
    ]);
  });

  it('preserves the direct loop_linkage edge type in the queue graph', () => {
    const loopTemplates = parseOpenApiToTemplates(openapi);
    const forNode = buildInvocationNode(loopTemplates.for, { x: 0, y: 0 });
    const returnNode = buildInvocationNode(loopTemplates.for_return, { x: 100, y: 0 });
    let doc = createProjectGraph('loop-compile');

    doc = projectGraphReducer(doc, { node: forNode, type: 'addNode' });
    doc = projectGraphReducer(doc, { node: returnNode, type: 'addNode' });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'item',
        source: forNode.id,
        sourceHandle: 'item',
        target: returnNode.id,
        targetHandle: 'output',
        type: 'default',
      },
      type: 'addEdge',
    });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'linkage',
        source: forNode.id,
        sourceHandle: 'loop_linkage',
        target: returnNode.id,
        targetHandle: 'loop_linkage',
        type: 'loop_linkage',
      },
      type: 'addEdge',
    });

    const graph = compileProjectGraph(doc, loopTemplates).backendGraph;

    expect(graph.edges).toEqual([
      {
        destination: { field: 'output', node_id: returnNode.id },
        source: { field: 'item', node_id: forNode.id },
        type: 'default',
      },
      {
        destination: { field: 'loop_linkage', node_id: returnNode.id },
        source: { field: 'loop_linkage', node_id: forNode.id },
        type: 'loop_linkage',
      },
    ]);
  });
});

describe('planWorkflowSubmission', () => {
  /** These graphs have no batch nodes, so a plan is always produced. */
  const planSubmission = (...args: Parameters<typeof planWorkflowSubmission>) => {
    const result = planWorkflowSubmission(...args);

    if (!result) {
      throw new Error('Expected a submission plan');
    }

    return result;
  };

  const SEED_MAX = 4_294_967_295;
  const seedInput = input('seed', {
    default: 0,
    maximum: SEED_MAX,
    minimum: 0,
    type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
  });
  const seededTemplates = {
    integer: template('integer', {
      value: input('value', { default: 0, type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' } }),
    }),
    noise: template('noise', { seed: seedInput, width: input('width', { default: 512 }) }),
  };
  const seededTemplate = seededTemplates.noise;

  const buildSeeded = (nodes: Array<{ seed?: number; seedMode?: 'random' | 'fixed' | 'increment' | 'decrement' }>) => {
    let doc = createProjectGraph('seed-plan');
    const ids: string[] = [];

    for (const [index, config] of nodes.entries()) {
      const node = buildInvocationNode(seededTemplate, { x: index * 100, y: 0 });

      ids.push(node.id);
      doc = projectGraphReducer(doc, { node, type: 'addNode' });

      if (config.seed !== undefined) {
        doc = projectGraphReducer(doc, {
          fieldName: 'seed',
          nodeId: node.id,
          type: 'setFieldValue',
          value: config.seed,
        });
      }

      if (config.seedMode) {
        doc = projectGraphReducer(doc, {
          fieldName: 'seed',
          nodeId: node.id,
          seedMode: config.seedMode,
          type: 'setFieldSeedMode',
        });
      }
    }

    return { doc, ids };
  };

  it('starts each stepping seed at its authored value and leaves fixed seeds as authored', () => {
    const { doc, ids } = buildSeeded([
      { seed: 42, seedMode: 'increment' },
      { seed: 100, seedMode: 'decrement' },
      { seed: 5 },
    ]);
    const plan = planSubmission(doc, seededTemplates, { batchCount: 3 });

    expect(plan.seeds).toEqual([
      { fieldName: 'seed', nodeId: ids[0], seed: 42, seedStep: 1 },
      { fieldName: 'seed', nodeId: ids[1], seed: 100, seedStep: -1 },
    ]);
    // Every node carries its first run's seed as a constant; the fixed one stays as authored.
    expect(plan.graph.backendGraph.nodes[ids[0] as string]?.seed).toBe(42);
    expect(plan.graph.backendGraph.nodes[ids[2] as string]?.seed).toBe(5);
    expect(plan.graph.nodes.find((node) => node.id === ids[1])?.inputs.seed).toBe(100);
  });

  it('draws a random start into the graph and keeps the entered seed', () => {
    const { doc, ids } = buildSeeded([
      { seed: 42, seedMode: 'random' },
      { seed: 42, seedMode: 'random' },
    ]);
    // A constant draw: the graph id generator shares the random source, so a queue of draws would skew.
    const random = vi.spyOn(Math, 'random').mockReturnValue(0.25);
    const start = Math.floor(0.25 * SEED_MAX);

    try {
      const plan = planSubmission(doc, seededTemplates, { batchCount: 2 });

      expect(plan.seeds).toEqual([
        { fieldName: 'seed', nodeId: ids[0], seed: start, seedStep: 1 },
        { fieldName: 'seed', nodeId: ids[1], seed: start, seedStep: 1 },
      ]);
      expect(plan.graph.backendGraph.nodes[ids[0] as string]?.seed).toBe(start);
      // The document keeps the entered seed in reserve.
      expect(doc.nodes[0]).toMatchObject({ data: { inputs: { seed: { value: 42 } } } });
    } finally {
      random.mockRestore();
    }
  });
});

describe('seed inputs', () => {
  const seed = (overrides: Partial<FieldInputTemplate> = {}) =>
    input('seed', {
      maximum: 4_294_967_295,
      minimum: 0,
      type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
      ...overrides,
    });

  it('recognises the scalar integer a node declares as seed over the seed range', () => {
    expect(isSeedInputField(seed())).toBe(true);
    // The title is what a user edits; the name and range are what the backend declared.
    expect(isSeedInputField(seed({ title: 'Noise seed' }))).toBe(true);
  });

  it('recognises a seed that declares no upper bound, but not one with a tighter bound', () => {
    expect(isSeedInputField(seed({ maximum: null, minimum: null }))).toBe(true);
    expect(isSeedInputField(seed({ maximum: 100 }))).toBe(false);
  });
});

describe('integer Literal enum values in the compiled graph', () => {
  const literalEnumSchema = {
    components: {
      schemas: {
        IntegerOutput: {
          class: 'output',
          properties: { type: { const: 'integer_output' }, value: { field_kind: 'output', type: 'integer' } },
          type: 'object',
        },
        MaxSeqLenInvocation: {
          class: 'invocation',
          output: { $ref: '#/components/schemas/IntegerOutput' },
          properties: {
            max_seq_len: {
              default: 512,
              enum: [256, 512],
              field_kind: 'input',
              orig_required: false,
              title: 'Max Seq Length',
              type: 'integer',
            },
            type: { default: 'max_seq_len_invocation' },
          },
          title: 'MaxSeqLen',
          type: 'object',
        },
      },
    },
  };

  it('sends a numeric Literal enum value', () => {
    const parsedTemplates = parseOpenApiToTemplates(literalEnumSchema);
    const parsedTemplate = parsedTemplates.max_seq_len_invocation;

    if (!parsedTemplate) {
      throw new Error('fixture template was not parsed');
    }

    const node = buildInvocationNode(parsedTemplate, { x: 0, y: 0 });
    const doc = projectGraphReducer(createProjectGraph('literal-enum'), { node, type: 'addNode' });

    expect(compileProjectGraph(doc, parsedTemplates).backendGraph?.nodes[node.id]).toMatchObject({
      max_seq_len: 512,
    });
  });
});

describe('batch nodes', () => {
  const list = (name: string, typeName: string): FieldInputTemplate =>
    input(name, { required: true, type: { batch: true, cardinality: 'COLLECTION', name: typeName } });
  const batchTemplates = {
    ...templates,
    float_batch: template('float_batch', {
      batch_group_id: input('batch_group_id', {
        default: 'None',
        options: ['None', 'Group 1'],
        type: { batch: false, cardinality: 'SINGLE', name: 'EnumField' },
      }),
      floats: list('floats', 'FloatField'),
    }),
    float_generator: template('float_generator', {
      generator: input('generator', {
        default: { count: 10, start: 0, step: 0.1, type: 'float_generator_arithmetic_sequence' },
        input: 'direct',
        required: true,
        type: { batch: false, cardinality: 'SINGLE', name: 'FloatGeneratorField' },
      }),
    }),
    noise: template('noise', {
      cfg: input('cfg', { default: 7, type: { batch: false, cardinality: 'SINGLE', name: 'FloatField' } }),
      seed: input('seed', {
        default: 0,
        maximum: 4_294_967_295,
        minimum: 0,
        type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
      }),
    }),
  };
  const snapshot: InvocationTemplatesSnapshot = { error: null, status: 'loaded', templates: batchTemplates };
  const build = (floats: number[], generator?: Record<string, unknown>) => {
    const noise = buildInvocationNode(batchTemplates.noise, { x: 0, y: 0 });
    const batch = buildInvocationNode(batchTemplates.float_batch, { x: 0, y: 100 });
    let doc = createProjectGraph('batch-plan');

    doc = projectGraphReducer(doc, { node: noise, type: 'addNode' });
    doc = projectGraphReducer(doc, { node: batch, type: 'addNode' });
    doc = projectGraphReducer(doc, { fieldName: 'floats', nodeId: batch.id, type: 'setFieldValue', value: floats });
    doc = projectGraphReducer(doc, {
      edge: {
        id: 'b->n',
        source: batch.id,
        sourceHandle: 'value',
        target: noise.id,
        targetHandle: 'cfg',
        type: 'default',
      },
      type: 'addEdge',
    });

    if (generator) {
      const gen = buildInvocationNode(batchTemplates.float_generator, { x: 0, y: 200 });

      doc = projectGraphReducer(doc, { node: gen, type: 'addNode' });
      doc = projectGraphReducer(doc, {
        fieldName: 'generator',
        nodeId: gen.id,
        type: 'setFieldValue',
        value: generator,
      });
      doc = projectGraphReducer(doc, {
        edge: {
          id: 'g->b',
          source: gen.id,
          sourceHandle: 'floats',
          target: batch.id,
          targetHandle: 'floats',
          type: 'default',
        },
        type: 'addEdge',
      });
    }

    return { batchId: batch.id, doc, noiseId: noise.id };
  };

  it('refuses a batch whose runs would overflow the queue before anything is submitted', () => {
    const { doc } = build([1.5, 2.5]);

    expect(readinessInEnglish(doc, snapshot, { batchCount: 5_000 })).toEqual({
      batch: { size: 2 },
      canInvoke: true,
      reasons: [],
    });
    expect(readinessInEnglish(doc, snapshot, { batchCount: 5_001 })).toMatchObject({
      canInvoke: false,
      reasons: ['This batch would queue 10,002 sessions; the queue accepts at most 10,000.'],
    });
  });

  it("compiles the executable graph without batch or generator nodes and keeps the fed input's static value", () => {
    const { batchId, doc, noiseId } = build([1.5, 2.5], {
      count: 3,
      start: 1,
      step: 1,
      type: 'float_generator_arithmetic_sequence',
    });
    const compiled = compileProjectGraph(doc, batchTemplates);

    expect(Object.keys(compiled.backendGraph.nodes)).toEqual([noiseId]);
    expect(compiled.backendGraph.edges).toEqual([]);
    expect(compiled.backendGraph.nodes[noiseId]?.cfg).toBe(7);
    expect(compiled.nodes.map((node) => node.id)).not.toContain(batchId);
  });

  it('plans batch data beside the seed walk, sized for every session, and nothing while the batch is blocked', () => {
    const { doc, noiseId } = build([1.5, 2.5]);
    const stepping = projectGraphReducer(doc, {
      fieldName: 'seed',
      nodeId: noiseId,
      seedMode: 'increment',
      type: 'setFieldSeedMode',
    });
    const plan = planWorkflowSubmission(stepping, batchTemplates, { batchCount: 3 });

    expect(plan).toMatchObject({
      batchCount: 3,
      batchData: [[{ fieldName: 'cfg', items: [1.5, 2.5], nodeId: noiseId }]],
      batchSize: 2,
      seeds: [{ fieldName: 'seed', nodeId: noiseId, seed: 0, seedStep: 1 }],
    });
    expect(planWorkflowSubmission(build([]).doc, batchTemplates, { batchCount: 1 })).toBeNull();
    expect(planWorkflowSubmission(doc, batchTemplates, { batchCount: 6_000 })).toBeNull();
  });
});

describe('structured branches', () => {
  const real = parseOpenApiToTemplates(openapi);
  const snapshot = { error: null, status: 'loaded', templates: real } as const;
  const branches = { entry: { return_id: 'join', true_members: ['enhance', 'call'], false_members: [] } };
  const node = (id: string, type: string, values: Record<string, unknown> = {}) => {
    const built = buildInvocationNode(real[type]!, { x: 0, y: 0 });
    built.id = id;
    for (const [name, value] of Object.entries(values)) {
      built.data.inputs[name]!.value = value;
    }
    return built;
  };
  const wire = (source: string, target: string, targetHandle: string, sourceHandle = 'value') => ({
    source,
    sourceHandle,
    target,
    targetHandle,
    type: 'default' as const,
    id: `${source}-${target}-${targetHandle}`,
  });
  const specimen = (): ProjectGraphState => ({
    ...createProjectGraph('enhance'),
    branches: structuredClone(branches),
    nodes: [
      node('raw', 'string', { value: 'raw' }),
      node('observer', 'string'),
      node('entry', 'branch'),
      node('enhance', 'text_llm', {
        text_llm_model: { key: 'llm', name: 'LLM', hash: 'x', base: 'any', type: 'text_llm' },
      }),
      node('call', 'call_saved_workflow', { workflow_id: 'child' }),
      node('join', 'branch_return'),
      node('collect', 'collect'),
      node('legacy', 'if', { condition: true, false_input: 'other' }),
      node('return', 'workflow_return'),
      { ...buildConnectorNode({ x: 50, y: 0 }), id: 'pass' },
    ],
    edges: [
      wire('raw', 'observer', 'value'),
      wire('raw', 'enhance', 'prompt'),
      wire('enhance', 'join', 'true_input'),
      wire('raw', 'pass', 'in'),
      wire('pass', 'join', 'false_input', 'out'),
      wire('entry', 'legacy', 'true_input'),
      wire('entry', 'collect', 'item'),
    ],
  });

  it('preserves the detached call and pair through library, file, submission and graph recall', () => {
    const doc = specimen();
    const saved = serializeWorkflowJson(doc);
    const exported = JSON.parse(stringifyWorkflowJson(doc));
    const workflow = serializeWorkflowJsonForSubmission(doc);
    const compiled = compileProjectGraph(doc, real);
    const graph = compiled.backendGraph;
    const files = [saved, exported, workflow].map((payload) => parseWorkflowJson(payload).document);
    for (const parsed of [
      ...files,
      storedGraphToDocument(graph, real).document,
      previewGraphToDocument(compiled, real).document,
    ]) {
      expect.soft(parsed.branches).toEqual(branches);
      expect(
        parsed.edges.filter((edge) => edge.source === 'entry').map((edge) => [edge.sourceHandle, edge.target])
      ).toEqual([
        ['value', 'legacy'],
        ['value', 'collect'],
      ]);
    }
    expect.soft(graph.branches).toEqual(branches);
    expect(
      graph.edges.filter((edge) => edge.source.node_id === 'entry').map((edge) => edge.destination.node_id)
    ).toEqual(['legacy', 'collect']);
    expect(graph.edges.some((edge) => edge.source.node_id === 'join')).toBe(false);
    expect(graph.nodes.join).not.toHaveProperty('branch_linkage');
    expect(
      graph.edges.filter((e) => e.destination.node_id === 'join').map((e) => [e.source.node_id, e.destination.field])
    ).toEqual([
      ['enhance', 'true_input'],
      ['raw', 'false_input'],
    ]);
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
  });

  it.each([
    'integer_batch',
    'float_generator',
    'branch',
    'branch_return',
    'iterate',
    'for',
    'for_return',
    'workflow_return',
  ])('rejects %s as a member before compilation can drop it', (type) => {
    const doc = specimen();
    doc.nodes.push(node('blocked', type));
    doc.branches!.entry!.false_members.push('blocked');
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toMatch(/only one arm/);
    expect(() => compileProjectGraph(doc, real)).toThrow(/only one arm/);
  });

  it.each(['missing member', 'repeated member', 'duplicate owner', 'missing owner', 'missing return', 'orphan return'])(
    'blocks %s instead of releasing detached work',
    (fault) => {
      const doc = specimen();
      const record = doc.branches!.entry!;
      if (fault === 'missing member') {
        record.true_members.push('gone');
      }
      if (fault === 'repeated member') {
        record.false_members.push('call');
      }
      if (fault === 'duplicate owner') {
        doc.nodes.push(node('also', 'branch'));
        doc.branches!.also = { ...record };
      }
      if (fault === 'missing owner') {
        delete doc.branches;
      }
      if (fault === 'missing return') {
        doc.nodes = doc.nodes.filter((n) => n.id !== 'join');
      }
      if (fault === 'orphan return') {
        doc.nodes.push(node('orphan', 'branch_return'));
      }
      expect.soft(readinessInEnglish(doc, snapshot).canInvoke).toBe(false);
      expect(() => compileProjectGraph(doc, real)).toThrow(/unpaired|Outside any branch|one arm/);
    }
  );

  it.each(['condition', 'output'])('identifies the member that creates an implicit %s cycle', (side) => {
    const doc = specimen();
    const flag = node('flag', side === 'condition' ? 'boolean' : 'string');
    flag.data.label = 'Choose size';
    doc.nodes.push(flag);
    doc.edges.push(side === 'condition' ? wire('flag', 'entry', 'condition') : wire('entry', 'flag', 'value'));
    expect(readinessInEnglish(doc, snapshot).canInvoke).toBe(true);
    doc.branches = { entry: { ...doc.branches!.entry!, false_members: ['flag'] } };
    expect(getProjectGraphReadiness(doc, snapshot, { hasAutoBoard: false }).reasons).toMatchObject([
      {
        workflowIssue: {
          messageKey: 'nodes.readiness.branchCycle',
          nodeId: 'flag',
          messageValues: { node: 'Choose size' },
        },
      },
    ]);
    expect(() => compileProjectGraph(doc, real)).toThrow(/Choose size/);
  });

  it('leads from an incomplete pair to a surviving member, then its unpaired endpoint', () => {
    const doc = specimen();
    doc.nodes = doc.nodes.filter((candidate) => candidate.id !== 'entry');
    const reasons = () => getProjectGraphReadiness(doc, snapshot, { hasAutoBoard: false }).reasons;
    expect(reasons()).toMatchObject([
      { workflowIssue: { messageKey: 'nodes.readiness.branchOrphanMember', nodeId: 'enhance' } },
    ]);
    doc.branches!.entry!.true_members = [];
    expect(reasons()).toMatchObject([{ workflowIssue: { messageKey: 'nodes.readiness.branchPair', nodeId: 'join' } }]);
  });

  it.each(['true_input', 'false_input', 'both'])('allows %s to be unwired, keeping owned side effects', (socket) => {
    const doc = specimen();
    doc.edges = doc.edges.filter(
      (edge) => edge.target !== 'join' || (socket !== 'both' && socket !== edge.targetHandle)
    );
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    const graph = compileProjectGraph(doc, real).backendGraph;
    expect(graph.branches).toEqual(branches);
    expect(graph.edges.filter((edge) => edge.destination.node_id === 'join')).toHaveLength(socket === 'both' ? 0 : 1);
  });

  it.each([
    ['add', 'a', 'integer', 'value'],
    ['iterate', 'collection', 'integer_collection', 'collection'],
    ['img_resize', 'image', 'image', 'image'],
    ['state_merge', 'values', null, ''],
    ['add', 'b', null, ''],
  ] as const)('rejects an unwired result at %s.%s before submission', (sink, field, source, output) => {
    const doc = specimen();
    doc.nodes.push(node('sink', sink));
    doc.edges = [wire('entry', 'sink', field)];
    if (source) {
      doc.nodes.push(node('source', source, source === 'image' ? { image: { image_name: 'test.png' } } : {}));
      doc.edges.push(wire('source', 'join', 'true_input', output));
    }
    expect(getProjectGraphReadiness(doc, snapshot, { hasAutoBoard: false }).reasons).toMatchObject([
      { workflowIssue: { messageKey: 'nodes.readiness.branchMissingResult', nodeId: 'join' } },
    ]);
    expect(() => compileProjectGraph(doc, real)).toThrow(/Wire both arms/);
  });

  it('allows an unwired result at an explicitly nullable integer input', () => {
    const doc = specimen();
    doc.nodes.push(node('int', 'integer'), node('metadata', 'core_metadata'));
    doc.edges = [wire('int', 'join', 'false_input'), wire('entry', 'metadata', 'width')];
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    expect(compileProjectGraph(doc, real).backendGraph.edges).toHaveLength(2);
  });

  it.each(['if', 'collect', 'iterate'])('tracks a missing value through %s to a typed destination', (via) => {
    const doc = specimen();
    doc.edges = doc.edges.filter((edge) => edge.targetHandle !== 'false_input' && edge.target !== 'observer');
    if (via === 'if') {
      doc.edges.push(wire('legacy', 'observer', 'value'));
    } else if (via === 'collect') {
      doc.nodes.push(node('strings', 'string_collection'));
      doc.edges.push(wire('collect', 'strings', 'collection', 'collection'));
    } else {
      doc.nodes.push(node('iterator', 'iterate'));
      doc.edges.push(
        wire('collect', 'iterator', 'collection', 'collection'),
        wire('iterator', 'observer', 'value', 'item')
      );
    }
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('Wire both arms');
    expect(() => compileProjectGraph(doc, real)).toThrow(/Wire both arms/);
  });

  const unwired = (): ProjectGraphState => ({
    ...createProjectGraph('unwired-result'),
    branches: { entry: { return_id: 'join', true_members: [], false_members: [] } },
    nodes: [node('entry', 'branch', { condition: false }), node('join', 'branch_return'), node('int', 'integer')],
    edges: [wire('int', 'join', 'true_input')],
  });

  const expectMissingResult = (doc: ProjectGraphState) => {
    expect
      .soft(getProjectGraphReadiness(doc, snapshot, { hasAutoBoard: false }).reasons)
      .toMatchObject([{ workflowIssue: { messageKey: 'nodes.readiness.branchMissingResult', nodeId: 'join' } }]);
    expect.soft(() => compileProjectGraph(doc, real)).toThrow(/Wire both arms/);
  };

  it.each([
    ['state_merge', 'values', false],
    ['workflow_return_get', 'values', false],
    ['state_set', 'value', true],
    ['collection_concat', 'first', true],
  ] as const)('validates a collected missing Branch result at %s.%s', (type, field, acceptsCollection) => {
    const doc = unwired();
    doc.nodes.push(node('collect', 'collect'), node('sink', type));
    doc.edges.push(wire('entry', 'collect', 'item'), wire('collect', 'sink', field, 'collection'));

    if (acceptsCollection) {
      expect.soft(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
      expect(() => compileProjectGraph(doc, real)).not.toThrow();
    } else {
      expectMissingResult(doc);
    }
  });

  it('deduplicates equivalent collection types as paths reconverge', () => {
    const doc = unwired();
    let sources = ['entry'];
    for (let level = 0; level < 4; level++) {
      const targets = [`left-${level}`, `right-${level}`];
      for (const target of targets) {
        doc.nodes.push(node(target, 'collect'));
        doc.edges.push(...sources.map((source) => wire(source, target, 'item', level ? 'collection' : 'value')));
      }
      sources = targets;
    }
    const result = resolveWorkflowBranches(doc, real);
    expect(result && 'merged' in result && result.merged.get('left-3')?.types?.size).toBe(1);
  });

  it.each(['direct', 'collected'])('checks %s branch collection item types through Iterate', (path) => {
    const doc = unwired();
    const direct = path === 'direct';
    doc.nodes.push(
      direct ? node('text', 'string_collection', { collection: ['text'] }) : node('text', 'string', { value: 'text' }),
      node('iterator', 'iterate'),
      node('sum', 'add')
    );
    const output = direct ? 'collection' : 'value';
    doc.edges = [wire('text', 'join', 'true_input', output), wire('text', 'join', 'false_input', output)];
    if (direct) {
      doc.edges.push(wire('entry', 'iterator', 'collection'));
    } else {
      doc.nodes.push(node('collect', 'collect'));
      doc.edges.push(wire('entry', 'collect', 'item'), wire('collect', 'iterator', 'collection', 'collection'));
    }
    doc.edges.push(wire('iterator', 'sum', 'a', 'item'));
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect.soft(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);

    doc.edges = doc.edges.map((edge) => (edge.source === 'iterator' ? { ...edge, sourceHandle: 'index' } : edge));
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
  });

  it.each(['first', 'second'])('checks missing results passed through collection concatenation via %s', (port) => {
    const doc = unwired();
    doc.nodes.push(
      node('collect', 'collect'),
      node('concat', 'collection_concat'),
      node('items', 'iterate'),
      node('sum', 'add')
    );
    doc.edges.push(
      wire('entry', 'collect', 'item'),
      wire('collect', 'concat', port, 'collection'),
      wire('concat', 'items', 'collection', 'collection'),
      wire('items', 'sum', 'a', 'item')
    );
    expectMissingResult(doc);
  });

  it.each([
    ['collection_zip', 'first'],
    ['collection_zip', 'second'],
    ['collection_cartesian', 'first'],
    ['collection_cartesian', 'second'],
  ] as const)('checks a missing result nested in a pair from %s.%s', (type, port) => {
    const doc = unwired();
    doc.nodes.push(
      node('collect', 'collect'),
      node('pairs', type, { [port === 'first' ? 'second' : 'first']: [2] }),
      node('iterate', 'iterate'),
      node('integers', 'integer_collection')
    );
    doc.edges.push(
      wire('entry', 'collect', 'item'),
      wire('collect', 'pairs', port, 'collection'),
      wire('pairs', 'iterate', 'collection', 'collection'),
      wire('iterate', 'integers', 'collection', 'item')
    );
    expectMissingResult(doc);

    doc.nodes = doc.nodes.filter((candidate) => candidate.id !== 'integers');
    doc.nodes.push(node('pair', 'iterate'), node('metadata', 'core_metadata'));
    doc.edges = doc.edges.filter((edge) => edge.target !== 'integers');
    doc.edges.push(wire('iterate', 'pair', 'collection', 'item'), wire('pair', 'metadata', 'width', 'item'));
    expect.soft(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    expect(() => compileProjectGraph(doc, real)).not.toThrow();
  });

  it('collects items from alternate Branch collections and still checks typed consumers', () => {
    const doc = unwired();
    doc.nodes.push(
      node('ints', 'integer_collection', { collection: [1] }),
      node('text', 'string_collection', { collection: ['text'] }),
      node('iterate', 'iterate'),
      node('collect', 'collect')
    );
    const inputs = [
      wire('ints', 'join', 'true_input', 'collection'),
      wire('text', 'join', 'false_input', 'collection'),
      wire('entry', 'iterate', 'collection'),
      wire('iterate', 'collect', 'item', 'item'),
    ];
    doc.edges = inputs;
    for (const edge of inputs) {
      expect
        .soft(
          validateConnection(
            {
              sourceNodeId: edge.source,
              sourceHandle: edge.sourceHandle,
              targetNodeId: edge.target,
              targetHandle: edge.targetHandle,
            },
            { ...doc, edges: inputs.filter((candidate) => candidate !== edge) },
            real
          )
        )
        .toBeNull();
    }
    expect.soft(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    expect.soft(() => compileProjectGraph(doc, real)).not.toThrow();

    doc.nodes.push(node('typed', 'integer_collection'));
    doc.edges = [...inputs, wire('collect', 'typed', 'collection', 'collection')];
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect.soft(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);

    doc.edges = [...inputs, wire('int', 'collect', 'item')];
    expect(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);
  });

  it('checks For.item through an If and leaves the other iteration outputs usable', () => {
    const doc = unwired();
    doc.nodes.push(
      node('collect', 'collect'),
      node('loop', 'for'),
      node('end', 'for_return'),
      node('legacy', 'if', { condition: true, false_input: 0 }),
      node('sum', 'add'),
      node('read', 'state_get', { default: true }),
      { ...buildConnectorNode({ x: 0, y: 0 }), id: 'pass' }
    );
    doc.edges.push(
      wire('entry', 'collect', 'item'),
      wire('collect', 'loop', 'collection', 'collection'),
      { ...wire('loop', 'end', 'loop_linkage', 'loop_linkage'), type: 'loop_linkage' },
      wire('loop', 'pass', 'in', 'item'),
      wire('pass', 'legacy', 'true_input', 'out'),
      wire('legacy', 'sum', 'a'),
      wire('sum', 'end', 'output'),
      wire('loop', 'sum', 'b', 'total'),
      wire('loop', 'read', 'state', 'state'),
      wire('read', 'end', 'continue_condition')
    );
    expectMissingResult(doc);

    doc.edges = doc.edges.map((edge) => (edge.target === 'pass' ? { ...edge, sourceHandle: 'index' } : edge));
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    expect(() => compileProjectGraph(doc, real)).not.toThrow();
  });

  it('checks values appended by the matching For Return after connecting the linkage last', () => {
    const doc = unwired();
    doc.nodes.push(
      node('loop', 'for', { collection: [1] }),
      node('end', 'for_return'),
      node('iterator', 'iterate'),
      node('sum', 'add'),
      node('read', 'state_get'),
      { ...buildConnectorNode({ x: 0, y: 0 }), id: 'link' }
    );
    doc.edges.push(
      wire('loop', 'link', 'in', 'loop_linkage'),
      wire('loop', 'end', 'state', 'state'),
      wire('entry', 'end', 'output'),
      wire('loop', 'iterator', 'collection', 'output_collection'),
      wire('iterator', 'sum', 'a', 'item'),
      wire('loop', 'read', 'state', 'final_state')
    );
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).not.toContain('Wire both arms');
    doc.edges = [...doc.edges, wire('link', 'end', 'loop_linkage', 'out')];
    expectMissingResult(doc);

    doc.edges = doc.edges.map((edge) => (edge.source === 'iterator' ? { ...edge, sourceHandle: 'index' } : edge));
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    expect(() => compileProjectGraph(doc, real)).not.toThrow();
  });

  it('preserves nested collections containing an unwired result through Collect and Iterate', () => {
    const doc = unwired();
    doc.nodes.push(
      node('inner', 'collect'),
      node('outer', 'collect'),
      node('append', 'collect'),
      node('iterator', 'iterate'),
      node('concat', 'collection_concat')
    );
    doc.edges.push(
      wire('entry', 'inner', 'item'),
      wire('inner', 'outer', 'item', 'collection'),
      wire('outer', 'append', 'collection', 'collection'),
      wire('append', 'iterator', 'collection', 'collection'),
      wire('iterator', 'concat', 'first', 'item')
    );
    expect.soft(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
    expect(() => compileProjectGraph(doc, real)).not.toThrow();
  });

  it.each([
    ['wrong socket', wire('enhance', 'join', 'false_input'), 'matching Branch Return'],
    ['leak through connector', wire('enhance', 'pass', 'in'), 'matching Branch Return'],
    ['duplicate result', wire('raw', 'join', 'true_input'), 'at most one'],
    ['mistyped condition', wire('raw', 'entry', 'condition'), 'invalid input'],
    ['implicit cycle', wire('entry', 'call', 'workflow_id'), 'cycle'],
    ['return output', wire('join', 'observer', 'value'), 'final output of Branch'],
    ['hidden selection', wire('entry', 'observer', 'value', 'selected'), 'final output of Branch'],
    ['linkage output', wire('entry', 'observer', 'value', 'branch_linkage'), 'final output of Branch'],
    ['linkage input', wire('raw', 'join', 'branch_linkage'), 'final output of Branch'],
  ] as const)('blocks a %s during readiness and compilation', (fault, edge, reason) => {
    const doc = specimen();
    if (fault !== 'duplicate result') {
      doc.edges = doc.edges.filter((e) => !(e.target === edge.target && e.targetHandle === edge.targetHandle));
    }
    doc.edges.push(edge);
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain(reason);
    expect(() => compileProjectGraph(doc, real)).toThrow(reason);
  });

  it.each([
    ['join', 'true_input', 'at most one'],
    ['join', 'branch_linkage', 'final output of Branch'],
    ['entry', 'condition', 'invalid input'],
  ])('refuses invalid literals on %s.%s even when a result is wired', (id, field, reason) => {
    const doc = specimen();
    const boundary = doc.nodes.find((candidate) => candidate.id === id)!;
    if (boundary.type !== 'invocation') {
      throw new Error('Expected a boundary invocation');
    }
    boundary.data.inputs[field]!.value = 'mistyped';
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain(reason);
    expect(() => compileProjectGraph(doc, real)).toThrow(reason);
  });

  it('does not let an unwired arm hide an incompatible result on another arm', () => {
    const doc = specimen();
    doc.edges = doc.edges.filter((e) => e.target !== 'join' && e.target !== 'observer');
    doc.nodes.push(node('image', 'image', { image: { image_name: 'demo.png' } }));
    doc.edges.push(wire('image', 'join', 'true_input', 'image'), wire('entry', 'observer', 'value'));
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);
  });

  it('requires an Iterate input to be collected before selection', () => {
    const doc = specimen();
    doc.nodes.push(node('items', 'iterate'), node('values', 'string_collection'));
    doc.edges.push(
      wire('values', 'items', 'collection', 'collection'),
      wire('items', 'enhance', 'system_prompt', 'item')
    );
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('outside the loop');
    expect(() => compileProjectGraph(doc, real)).toThrow(/outside the loop/);
  });

  it('retains collection element types through Collect and a Branch Return', () => {
    const doc = specimen();
    doc.nodes.push(node('capture', 'collect'), node('wrong', 'image_collection'));
    doc.edges = [
      wire('raw', 'capture', 'item'),
      wire('capture', 'join', 'false_input', 'collection'),
      wire('entry', 'wrong', 'collection'),
    ];
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);
  });

  it('does not let a Branch mix incompatible item types in an untyped Collect', () => {
    const doc = specimen();
    doc.nodes.push(node('image', 'image', { image: { image_name: 'demo.png' } }));
    doc.edges = doc.edges.filter((edge) => edge.targetHandle !== 'false_input');
    doc.edges.push(wire('image', 'join', 'false_input', 'image'));
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);
  });

  it('checks the source behind an existing If after Branch Return', () => {
    const doc = specimen();
    doc.nodes.push(node('wrong', 'image'));
    doc.edges.push(wire('raw', 'legacy', 'false_input'), wire('legacy', 'wrong', 'image'));
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);
  });

  it.each(['wired', 'unwired'])('checks a Branch collection through an outer If with its other arm %s', (otherArm) => {
    const doc = unwired();
    doc.nodes.push(
      node('ints', 'integer_collection', { collection: [1] }),
      node('unknown', 'if'),
      node('outer', 'if'),
      node('sum', 'add')
    );
    doc.edges = [
      wire('ints', 'join', 'true_input', 'collection'),
      wire('unknown', 'join', 'false_input'),
      wire('entry', 'outer', 'true_input'),
      ...(otherArm === 'wired' ? [wire('int', 'outer', 'false_input')] : []),
    ];
    expect
      .soft(
        validateConnection(
          { sourceNodeId: 'outer', sourceHandle: 'value', targetNodeId: 'sum', targetHandle: 'a' },
          doc,
          real
        )
      )
      .toMatch(/match every destination/);
    doc.edges = [...doc.edges, wire('outer', 'sum', 'a')];
    expect.soft(readinessInEnglish(doc, snapshot).reasons.join(' ')).toContain('match every destination');
    expect.soft(() => compileProjectGraph(doc, real)).toThrow(/match every destination/);

    doc.edges = doc.edges.map((edge) => (edge.source === 'ints' ? wire('int', 'join', 'true_input') : edge));
    expect(readinessInEnglish(doc, snapshot).reasons).toEqual([]);
  });

  it('requires both legacy If arms to guarantee a downstream Branch image output', () => {
    const doc = unwired();
    doc.branches!.outer = { return_id: 'result', true_members: [], false_members: [] };
    doc.nodes.push(
      node('source', 'image', { image: { image_name: 'demo.png' } }),
      node('maybe', 'if'),
      node('outer', 'branch'),
      node('result', 'branch_return')
    );
    doc.edges = [
      wire('source', 'join', 'true_input', 'image'),
      wire('source', 'join', 'false_input', 'image'),
      wire('entry', 'maybe', 'true_input'),
      wire('maybe', 'result', 'true_input'),
      wire('source', 'result', 'false_input', 'image'),
    ];
    const outputIds = () => getLayerWorkflowOutputAvailability(doc, real).outputs.map(({ nodeId }) => nodeId);
    expect.soft(outputIds()).toEqual(['entry']);
    doc.edges = [...doc.edges, wire('source', 'maybe', 'false_input', 'image')];
    expect(outputIds()).toEqual(['entry', 'outer']);
  });

  it('does not drop missing boundary types during direct compilation', () => {
    const { branch_return: _unavailable, ...remaining } = real;
    const doc = specimen();
    expect(
      getProjectGraphReadiness(doc, { ...snapshot, templates: remaining }, { hasAutoBoard: false }).reasons
    ).toMatchObject([{ workflowIssue: { messageKey: 'nodes.readiness.unknownNodeType', nodeId: 'join' } }]);
    expect(() => compileProjectGraph(doc, remaining)).toThrow(/Unknown node type "branch_return"/);
  });
});
