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
  getEditorConnectionRefusal,
  getWorkflowSourceFieldType,
  getWorkflowTargetFieldType,
  validateConnection,
  type ValidateConnectionOptions,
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

describe('validateConnection into node settings', () => {
  const makeFlag = (id: string) => makeNode(id, 'boolean');
  const document: Pick<ProjectGraphState, 'edges' | 'nodes'> = {
    edges: [],
    nodes: [makeFlag('flag'), makeFlag('other'), makeNode('image', 'blank_image'), makeNode('text', 'string')],
  };
  const connect = (
    targetHandle: string,
    options?: Parameters<typeof validateConnection>[3],
    sourceNodeId = 'flag',
    targetNodeId = 'image',
    from: Pick<ProjectGraphState, 'edges' | 'nodes'> = document
  ) =>
    validateConnection(
      { sourceHandle: 'value', sourceNodeId, targetHandle, targetNodeId },
      from,
      loopTemplates,
      options
    );

  it('accepts a boolean into either setting of a node that offers them', () => {
    expect(connect('use_cache')).toBeNull();
    expect(connect('is_intermediate')).toBeNull();
    expect(getWorkflowTargetFieldType(document, loopTemplates, 'image', 'is_intermediate')).toEqual(
      single('BooleanField')
    );
  });

  it('refuses a node without an image output, and a source that is not boolean', () => {
    expect(connect('use_cache', undefined, 'flag', 'other')).toMatch(/no known definition/);
    expect(connect('is_intermediate', undefined, 'text')).toMatch(/StringField cannot connect to BooleanField/);
  });

  it('resolves the type a connector must carry to feed a setting', () => {
    const throughConnector = {
      edges: [
        {
          id: 'c-out',
          source: 'conn',
          sourceHandle: 'out',
          target: 'image',
          targetHandle: 'is_intermediate',
          type: 'default' as const,
        },
      ],
      nodes: [...document.nodes, makeConnector('conn')],
    };

    expect(getWorkflowTargetFieldType(throughConnector, loopTemplates, 'conn', 'in')).toEqual(single('BooleanField'));
    expect(connect('in', undefined, 'text', 'conn', throughConnector)).toMatch(
      /StringField cannot connect to BooleanField/
    );
  });

  it('keeps one inbound edge per setting', () => {
    const connected = {
      ...document,
      edges: [
        {
          id: 'e1',
          source: 'flag',
          sourceHandle: 'value',
          target: 'image',
          targetHandle: 'is_intermediate',
          type: 'default' as const,
        },
      ],
    };

    expect(connect('is_intermediate', undefined, 'other', 'image', connected)).toMatch(/already has a connection/);
    expect(connect('use_cache', undefined, 'other', 'image', connected)).toBeNull();
  });

  const edgeOf = (id: string, source: string, sourceHandle: string, target: string, targetHandle: string) => ({
    id,
    source,
    sourceHandle,
    target,
    targetHandle,
    type: 'default' as const,
  });
  const nonAdmin = { canUseCache: false };

  it('refuses a new connection into Use cache without the right, and any change to an existing one', () => {
    const connected = { ...document, edges: [edgeOf('e1', 'flag', 'value', 'image', 'use_cache')] };

    expect(connect('use_cache', nonAdmin)).toMatch(/administrator/);
    expect(connect('is_intermediate', nonAdmin)).toBeNull();
    expect(connect('use_cache', { canUseCache: true, ignoredEdgeId: 'e1' }, 'other', 'image', connected)).toBeNull();
    // Swapping the source of the edge that feeds Use cache is a new connection.
    expect(connect('use_cache', { ...nonAdmin, ignoredEdgeId: 'e1' }, 'other', 'image', connected)).toMatch(
      /administrator/
    );
    // Dropping the dragged end back on the same two ends changes nothing.
    expect(connect('use_cache', { ...nonAdmin, ignoredEdgeId: 'e1' }, 'flag', 'image', connected)).toBeNull();
  });

  describe('through connectors', () => {
    const chain = (settingHandle: string, depth: number) => {
      const ids = Array.from({ length: depth }, (_, index) => `conn${index}`);
      const edges = [
        ...ids.slice(0, -1).map((id, index) => edgeOf(`link${index}`, id, 'out', ids[index + 1]!, 'in')),
        edgeOf('c-out', ids.at(-1)!, 'out', 'image', settingHandle),
      ];

      return { edges, nodes: [...document.nodes, ...ids.map(makeConnector)] };
    };

    it.each([1, 2])('refuses a boolean into an empty chain of %i connector(s) that feeds Use cache', (depth) => {
      const fed = chain('use_cache', depth);

      expect(connect('in', nonAdmin, 'flag', 'conn0', fed)).toMatch(/administrator/);
      expect(connect('in', { canUseCache: true }, 'flag', 'conn0', fed)).toBeNull();
      expect(connect('in', undefined, 'flag', 'conn0', fed)).toBeNull();
    });

    it('lets a non-admin feed Save to Gallery through a connector', () => {
      expect(connect('in', nonAdmin, 'flag', 'conn0', chain('is_intermediate', 2))).toBeNull();
    });

    it('refuses moving the source of an edge into a feeding connector, and accepts leaving it', () => {
      const { nodes, edges } = chain('use_cache', 1);
      const fed = { edges: [...edges, edgeOf('in-edge', 'flag', 'value', 'conn0', 'in')], nodes };

      expect(connect('in', { ...nonAdmin, ignoredEdgeId: 'in-edge' }, 'other', 'conn0', fed)).toMatch(/administrator/);
      expect(connect('in', { ...nonAdmin, ignoredEdgeId: 'in-edge' }, 'flag', 'conn0', fed)).toBeNull();
    });
  });

  describe.each([true, false])('the editor decision with Validate connections %s', (validateConnections) => {
    const refusal = (
      candidate: { sourceNodeId: string; targetNodeId: string; targetHandle: string },
      from: Pick<ProjectGraphState, 'edges' | 'nodes'>,
      options: ValidateConnectionOptions = nonAdmin
    ) =>
      getEditorConnectionRefusal({ sourceHandle: 'value', ...candidate }, from, loopTemplates, {
        ...options,
        validateConnections,
      });

    // The restriction is on the switch and its wiring; what an administrator wired in stays an ordinary input.
    const wired = {
      edges: [
        edgeOf('e1', 'flag', 'value', 'image', 'use_cache'),
        edgeOf('c-out', 'conn0', 'out', 'second', 'use_cache'),
      ],
      nodes: [...document.nodes, makeNode('second', 'blank_image'), makeConnector('conn0')],
    };

    it.each([
      ['another Boolean into the value of the Boolean that feeds it', 'other', 'flag', 'value', undefined, false],
      ['a Boolean into Use cache', 'flag', 'third', 'use_cache', undefined, true],
      ['a Boolean into a connector that feeds Use cache', 'flag', 'conn0', 'in', undefined, true],
      ['another source for the feeding edge', 'other', 'image', 'use_cache', 'e1', true],
      ['another target for the feeding edge', 'flag', 'image', 'is_intermediate', 'e1', true],
    ] as const)(
      'for a non-admin, connecting %s',
      (_case, sourceNodeId, targetNodeId, targetHandle, ignoredEdgeId, isRefused) => {
        const from = { ...wired, nodes: [...wired.nodes, makeNode('third', 'blank_image')] };
        const reason = refusal({ sourceNodeId, targetHandle, targetNodeId }, from, { ...nonAdmin, ignoredEdgeId });

        if (isRefused) {
          expect(reason).toMatch(/administrator/);
        } else {
          expect(reason).toBeNull();
        }
      }
    );

    it('refuses a non-admin swapping the source of an existing Use cache edge, and allows an admin', () => {
      const connected = { ...document, edges: [edgeOf('e1', 'flag', 'value', 'image', 'use_cache')] };
      const swap = { sourceNodeId: 'other', targetHandle: 'use_cache', targetNodeId: 'image' };

      expect(refusal(swap, connected, { ...nonAdmin, ignoredEdgeId: 'e1' })).toMatch(/administrator/);
      expect(refusal(swap, connected, { canUseCache: true, ignoredEdgeId: 'e1' })).toBeNull();
    });

    it('refuses a non-admin moving the target of a Use cache edge, and allows an admin', () => {
      const connected = { ...document, edges: [edgeOf('e1', 'flag', 'value', 'image', 'use_cache')] };
      const options = { ...nonAdmin, ignoredEdgeId: 'e1' };
      const moveTo = (targetNodeId: string, targetHandle: string) => ({
        sourceNodeId: 'flag',
        targetHandle,
        targetNodeId,
      });

      expect(refusal(moveTo('image', 'is_intermediate'), connected, options)).toMatch(/administrator/);
      expect(refusal(moveTo('text', 'value'), connected, options)).toMatch(/administrator/);
      expect(refusal(moveTo('image', 'use_cache'), connected, options)).toBeNull();
      expect(refusal(moveTo('image', 'is_intermediate'), connected, { ...options, canUseCache: true })).toBeNull();
      expect(refusal(moveTo('text', 'value'), connected, { ...options, canUseCache: true }) ?? '').not.toMatch(
        /administrator/
      );
    });

    it('refuses a non-admin moving an edge away from a connector that feeds Use cache, and allows an admin', () => {
      const fed = {
        edges: [
          edgeOf('c-out', 'conn0', 'out', 'image', 'use_cache'),
          edgeOf('in-edge', 'flag', 'value', 'conn0', 'in'),
        ],
        nodes: [...document.nodes, makeConnector('conn0'), makeConnector('conn1')],
      };
      const options = { ...nonAdmin, ignoredEdgeId: 'in-edge' };
      const away = { sourceNodeId: 'flag', targetHandle: 'in', targetNodeId: 'conn1' };
      const same = { sourceNodeId: 'flag', targetHandle: 'in', targetNodeId: 'conn0' };

      expect(refusal(away, fed, options)).toMatch(/administrator/);
      expect(refusal(same, fed, options)).toBeNull();
      expect(refusal(away, fed, { ...options, canUseCache: true })).toBeNull();
    });

    it('refuses a non-admin connecting a Boolean into an empty connector that feeds Use cache, and allows an admin', () => {
      const fed = {
        edges: [edgeOf('c-out', 'conn0', 'out', 'image', 'use_cache')],
        nodes: [...document.nodes, makeConnector('conn0')],
      };
      const into = { sourceNodeId: 'flag', targetHandle: 'in', targetNodeId: 'conn0' };

      expect(refusal(into, fed)).toMatch(/administrator/);
      expect(refusal(into, fed, { canUseCache: true })).toBeNull();
    });
  });
});
