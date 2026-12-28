import openapi from '@api/openapi.json';
import { parseOpenApiToTemplates } from '@features/workflow/data/templates';
import { describe, expect, it } from 'vitest';

import type {
  FieldType,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowConnectorNode,
  WorkflowEdge,
  WorkflowInvocationNode,
} from './types';

import {
  getCompatibleInputTemplate,
  getCompatibleOutputTemplate,
  getWorkflowSourceFieldType,
  getWorkflowTargetFieldType,
  validateConnection,
  validateConnectionTypes,
  wouldCreateCycle,
} from './validation';

const single = (name: string): FieldType => ({ batch: false, cardinality: 'SINGLE', name });
const collection = (name: string): FieldType => ({ batch: false, cardinality: 'COLLECTION', name });
const singleOrCollection = (name: string): FieldType => ({ batch: false, cardinality: 'SINGLE_OR_COLLECTION', name });

describe('validateConnectionTypes', () => {
  it('accepts equal types and rejects mismatched names', () => {
    expect(validateConnectionTypes(single('ImageField'), single('ImageField'))).toBe(true);
    expect(validateConnectionTypes(single('ImageField'), single('LatentsField'))).toBe(false);
  });

  it('applies numeric/string subtype promotions with matching cardinality', () => {
    expect(validateConnectionTypes(single('IntegerField'), single('FloatField'))).toBe(true);
    expect(validateConnectionTypes(single('FloatField'), single('StringField'))).toBe(true);
    expect(validateConnectionTypes(single('FloatField'), single('IntegerField'))).toBe(false);
    expect(validateConnectionTypes(collection('IntegerField'), single('FloatField'))).toBe(false);
  });

  it('handles SINGLE_OR_COLLECTION targets and generic collections', () => {
    expect(validateConnectionTypes(single('StringField'), singleOrCollection('StringField'))).toBe(true);
    expect(validateConnectionTypes(collection('StringField'), singleOrCollection('StringField'))).toBe(true);
    expect(validateConnectionTypes(collection('StringField'), collection('CollectionField'))).toBe(true);
    expect(validateConnectionTypes(single('CollectionField'), collection('ImageField'))).toBe(true);
  });

  it('rejects batch/non-batch mixes', () => {
    // A generator's list only feeds a batch node's list, and a plain list never can.
    expect(
      validateConnectionTypes(
        { ...collection('FloatField'), batch: true },
        { ...collection('FloatField'), batch: true }
      )
    ).toBe(true);
    expect(validateConnectionTypes(collection('FloatField'), { ...collection('FloatField'), batch: true })).toBe(false);
    expect(validateConnectionTypes({ ...single('IntegerField'), batch: true }, single('IntegerField'))).toBe(false);
    expect(validateConnectionTypes(single('AnyField'), { ...collection('FloatField'), batch: true })).toBe(false);
  });
});

describe('cycle detection', () => {
  const edges: WorkflowEdge[] = [
    { id: 'e1', source: 'a', sourceHandle: 'out', target: 'b', targetHandle: 'in', type: 'default' },
    { id: 'e2', source: 'b', sourceHandle: 'out', target: 'c', targetHandle: 'in', type: 'default' },
  ];

  it('detects when a new connection would close a loop', () => {
    expect(wouldCreateCycle('c', 'a', edges)).toBe(true);
    expect(wouldCreateCycle('a', 'c', edges)).toBe(false);
  });
});

const makeNode = (id: string, type: string): WorkflowInvocationNode => ({
  data: {
    inputs: {},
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
  position: { x: 0, y: 0 },
  type: 'invocation',
});

const makeConnector = (id: string): WorkflowConnectorNode => ({
  data: { label: 'Connector' },
  id,
  position: { x: 0, y: 0 },
  type: 'connector',
});

const templates: InvocationTemplates = {
  collect: {
    category: 'util',
    classification: 'stable',
    description: '',
    inputs: {
      item: {
        default: undefined,
        description: '',
        exclusiveMaximum: null,
        exclusiveMinimum: null,
        fieldKind: 'input',
        input: 'connection',
        maximum: null,
        minimum: null,
        multipleOf: null,
        name: 'item',
        options: null,
        required: true,
        title: 'Item',
        type: { batch: false, cardinality: 'SINGLE', name: 'CollectionItemField' },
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
    outputs: {},
    outputType: 'collect_output',
    tags: [],
    title: 'Collect',
    type: 'collect',
    useCache: true,
    version: '1.0.0',
  },
  number: {
    category: 'math',
    classification: 'stable',
    description: '',
    inputs: {
      value: {
        default: 0,
        description: '',
        exclusiveMaximum: null,
        exclusiveMinimum: null,
        fieldKind: 'input',
        input: 'any',
        maximum: null,
        minimum: null,
        multipleOf: null,
        name: 'value',
        options: null,
        required: false,
        title: 'Value',
        type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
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
    outputs: {
      value: {
        description: '',
        name: 'value',
        title: 'Value',
        type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
      },
    },
    outputType: 'integer_output',
    tags: [],
    title: 'Number',
    type: 'number',
    useCache: true,
    version: '1.0.0',
  },
};

const loopTemplates = parseOpenApiToTemplates(openapi);

describe('getCompatibleInputTemplate', () => {
  it('returns the first visible connectable input by UI order', () => {
    const baseInput = templates.number.inputs.value;
    const template = {
      ...templates.number,
      inputs: {
        direct: { ...baseInput, input: 'direct' as const, name: 'direct', title: 'Direct', uiOrder: 0 },
        hidden: { ...baseInput, name: 'hidden', title: 'Hidden', uiHidden: true, uiOrder: 1 },
        late: { ...baseInput, name: 'late', title: 'Late', uiOrder: 3 },
        early: { ...baseInput, name: 'early', title: 'Early', uiOrder: 2 },
      },
    };

    expect(getCompatibleInputTemplate(template, single('IntegerField'))?.name).toBe('early');
    expect(getCompatibleInputTemplate(template, single('ImageField'))).toBeNull();
    expect(getCompatibleInputTemplate(template, null)?.name).toBe('early');
  });

  it('skips internal-kind inputs when the source type is unresolved', () => {
    // Unresolved source types must not default to metadata merely because it sorts before authored fields.
    const baseInput = templates.number.inputs.value;
    const metadata = {
      ...baseInput,
      fieldKind: 'internal' as const,
      input: 'connection' as const,
      name: 'metadata',
      type: { batch: false, cardinality: 'SINGLE' as const, name: 'MetadataField' },
    };
    const template = {
      ...templates.number,
      inputs: { metadata, value: { ...baseInput, name: 'value' } },
    };

    expect(getCompatibleInputTemplate(template, null)?.name).toBe('value');
  });
});

describe('getWorkflowSourceFieldType', () => {
  it('resolves typed and untyped connector outputs', () => {
    const document: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
      edges: [],
      nodes: [makeConnector('connector')],
    };

    expect(getWorkflowSourceFieldType(document, templates, 'connector', 'out')).toBeNull();

    const upstreamDocument: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
      edges: [
        {
          id: 'e1',
          source: 'n1',
          sourceHandle: 'value',
          target: 'connector',
          targetHandle: 'in',
          type: 'default',
        },
      ],
      nodes: [makeNode('n1', 'number'), makeConnector('connector')],
    };

    expect(getWorkflowSourceFieldType(upstreamDocument, templates, 'connector', 'out')).toEqual(single('IntegerField'));
  });
});

describe('getCompatibleOutputTemplate', () => {
  it('returns the first output compatible with the target type', () => {
    expect(getCompatibleOutputTemplate(templates.number, single('IntegerField'))?.name).toBe('value');
    expect(getCompatibleOutputTemplate(templates.number, single('ImageField'))).toBeNull();
  });

  it('does not offer hidden ForReturn outputs for a collection input', () => {
    expect(getCompatibleOutputTemplate(loopTemplates.for_return, loopTemplates.for.inputs.collection.type)).toBeNull();
  });
});

describe('getWorkflowTargetFieldType', () => {
  it('resolves connectable invocation inputs and connector inputs', () => {
    const document: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
      edges: [],
      nodes: [makeNode('n1', 'number'), makeConnector('connector')],
    };

    expect(getWorkflowTargetFieldType(document, templates, 'n1', 'value')).toEqual(single('IntegerField'));
    expect(getWorkflowTargetFieldType(document, templates, 'connector', 'in')).toBeNull();
  });
});

describe('validateConnection', () => {
  const baseDocument: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
    edges: [],
    nodes: [makeNode('n1', 'number'), makeNode('n2', 'number'), makeNode('c1', 'collect')],
  };

  it('accepts a valid connection', () => {
    expect(
      validateConnection(
        { sourceHandle: 'value', sourceNodeId: 'n1', targetHandle: 'value', targetNodeId: 'n2' },
        baseDocument,
        templates
      )
    ).toBeNull();
  });

  it('rejects a second edge into an occupied input, except for collect item', () => {
    const document = {
      ...baseDocument,
      edges: [
        {
          id: 'e1',
          source: 'n1',
          sourceHandle: 'value',
          target: 'n2',
          targetHandle: 'value',
          type: 'default' as const,
        },
        { id: 'e2', source: 'n1', sourceHandle: 'value', target: 'c1', targetHandle: 'item', type: 'default' as const },
      ],
    };

    expect(
      validateConnection(
        { sourceHandle: 'value', sourceNodeId: 'n2', targetHandle: 'value', targetNodeId: 'n2' },
        document,
        templates
      )
    ).not.toBeNull();
    expect(
      validateConnection(
        { sourceHandle: 'value', sourceNodeId: 'n2', targetHandle: 'item', targetNodeId: 'c1' },
        document,
        templates
      )
    ).toBeNull();
  });

  it('accepts connectors as pass-through routing nodes', () => {
    const connectorDocument: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
      edges: [
        {
          id: 'connector-in',
          source: 'n1',
          sourceHandle: 'value',
          target: 'connector-1',
          targetHandle: 'in',
          type: 'default',
        },
      ],
      nodes: [makeNode('n1', 'number'), makeNode('n2', 'number'), makeConnector('connector-1')],
    };

    expect(
      validateConnection(
        { sourceHandle: 'out', sourceNodeId: 'connector-1', targetHandle: 'value', targetNodeId: 'n2' },
        connectorDocument,
        templates
      )
    ).toBeNull();
  });

  it.each([
    ['collect', 'collection'],
    ['for', 'output_collection'],
    ['for', 'index'],
  ])('accepts %s.%s as ForReturn.output', (sourceType, sourceHandle) => {
    expect(
      validateConnection(
        { sourceHandle, sourceNodeId: 'source', targetHandle: 'output', targetNodeId: 'return' },
        { edges: [], nodes: [makeNode('source', sourceType), makeNode('return', 'for_return')] },
        loopTemplates
      )
    ).toBeNull();
  });

  it('rejects a For connection that would give one For two loop owners', () => {
    const document = {
      ...baseDocument,
      nodes: [makeNode('for', 'for'), makeNode('return-1', 'for_return'), makeNode('return-2', 'for_return')],
      edges: [
        {
          id: 'existing-linkage',
          source: 'for',
          sourceHandle: 'loop_linkage',
          target: 'return-1',
          targetHandle: 'loop_linkage',
          type: 'loop_linkage' as const,
        },
      ],
    };

    expect(
      validateConnection(
        {
          sourceHandle: 'loop_linkage',
          sourceNodeId: 'for',
          targetHandle: 'loop_linkage',
          targetNodeId: 'return-2',
        },
        document,
        loopTemplates
      )
    ).toMatch(/For loop linkage/);
  });

  it('rejects connector input sources incompatible with an existing downstream target', () => {
    const stringTemplates: InvocationTemplates = {
      ...templates,
      text: {
        ...templates.number,
        inputs: {
          value: { ...templates.number.inputs.value, type: single('StringField') },
        },
        outputs: {
          value: { ...templates.number.outputs.value, type: single('StringField') },
        },
        type: 'text',
      },
    };
    const connectorDocument: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
      edges: [
        {
          id: 'connector-out',
          source: 'connector-1',
          sourceHandle: 'out',
          target: 'n1',
          targetHandle: 'value',
          type: 'default',
        },
      ],
      nodes: [makeNode('n1', 'number'), makeNode('text-1', 'text'), makeConnector('connector-1')],
    };

    expect(
      validateConnection(
        { sourceHandle: 'value', sourceNodeId: 'text-1', targetHandle: 'in', targetNodeId: 'connector-1' },
        connectorDocument,
        stringTemplates
      )
    ).toMatch(/StringField cannot connect to IntegerField/);
  });
});

it('validates either editing order for a typed Branch final output through a connector', () => {
  const nodes = [
    makeNode('entry', 'branch'),
    makeNode('join', 'branch_return'),
    makeNode('image', 'image'),
    makeNode('text', 'string'),
    makeConnector('pass'),
  ];
  const branches = { entry: { return_id: 'join', true_members: ['image'], false_members: [] } };
  const edges: WorkflowEdge[] = [
    { id: '1', type: 'default', source: 'image', sourceHandle: 'image', target: 'join', targetHandle: 'true_input' },
    { id: '2', type: 'default', source: 'entry', sourceHandle: 'value', target: 'pass', targetHandle: 'in' },
    { id: '3', type: 'default', source: 'pass', sourceHandle: 'out', target: 'text', targetHandle: 'value' },
  ];
  for (const edge of edges) {
    expect
      .soft(
        validateConnection(
          {
            sourceNodeId: edge.source,
            sourceHandle: edge.sourceHandle,
            targetNodeId: edge.target,
            targetHandle: edge.targetHandle,
          },
          { nodes, edges: edges.filter((e) => e !== edge), branches },
          loopTemplates
        )
      )
      .toMatch(/match every destination/);
  }
});

it('offers only data handles for automatic Branch wiring', () => {
  const entry = loopTemplates.branch!;
  const join = loopTemplates.branch_return!;
  expect.soft(getCompatibleInputTemplate(entry, null)?.name).toBe('condition');
  expect.soft(getCompatibleOutputTemplate(entry, null)).toMatchObject({ name: 'value', outputScope: 'final' });
  expect.soft(getCompatibleInputTemplate(join, null)?.name).toMatch(/^(true|false)_input$/);
  expect(getCompatibleOutputTemplate(join, null)).toBeNull();
});
