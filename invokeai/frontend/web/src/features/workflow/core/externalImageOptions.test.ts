import type { ExternalModelOption } from '@features/models';

import { getExternalOptionTexts } from '@features/generation/settings';
import { describe, expect, it } from 'vitest';

import type { FieldInputTemplate, InvocationTemplates, WorkflowInvocationNode } from './types';

import { compileProjectGraph } from './buildGraph';
import { CONNECTOR_INPUT_HANDLE, CONNECTOR_OUTPUT_HANDLE } from './connectorHandles';
import { buildConnectorNode, buildInvocationNode, createProjectGraph, projectGraphReducer } from './document';
import {
  EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
  EXTERNAL_OPTION_PROVIDER_DEFAULT,
  getExternalOptionEdgeIdsToRemove,
  getExternalOptionFields,
  getWorkflowNodeProviderOptions,
  isExternalOptionNodeCurrent,
  foldExternalProviderOptions,
  isExternalOptionTemplateCurrent,
  syncExternalOptionFields,
} from './externalImageOptions';
import { storedGraphToDocument } from './graphToDocument';
import { validateConnection } from './validation';
import { parseWorkflowJson, serializeWorkflowJson } from './workflowJson';

const field = (name: string, typeName: string, overrides: Partial<FieldInputTemplate> = {}): FieldInputTemplate => ({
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
  type: { batch: false, cardinality: 'SINGLE', name: typeName },
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
  ...overrides,
});

const primitive = (
  type: string,
  typeName: string,
  output: { options?: string[]; originalTypeName?: string } = {}
): InvocationTemplates[string] => ({
  category: 'primitives',
  classification: 'stable',
  description: '',
  inputs: { value: field('value', typeName) },
  nodePack: 'invokeai',
  outputType: `${type}_output`,
  outputs: {
    value: {
      description: '',
      name: 'value',
      title: 'Value',
      ...(output.options ? { options: output.options } : {}),
      type: {
        batch: false,
        cardinality: 'SINGLE',
        name: typeName,
        ...(output.originalTypeName
          ? { originalType: { batch: false, cardinality: 'SINGLE', name: output.originalTypeName } }
          : {}),
      },
    },
  },
  tags: [],
  title: type,
  type,
  useCache: true,
  version: '1.0.0',
});

const templates: InvocationTemplates = {
  [EXTERNAL_IMAGE_GENERATION_NODE_TYPE]: {
    category: 'image',
    classification: 'stable',
    description: '',
    inputs: { model: field('model', 'ModelIdentifierField'), prompt: field('prompt', 'StringField', { default: '' }) },
    nodePack: 'invokeai',
    outputType: 'image_output',
    outputs: {},
    tags: [],
    title: 'External Image Generation',
    type: EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
    useCache: false,
    version: '1.0.0',
  },
  // An Iterate item: its values are not known in advance.
  iterate_item: primitive('iterate_item', 'CollectionItemField'),
  float: primitive('float', 'FloatField'),
  image: primitive('image', 'ImageField'),
  scheduler: primitive('scheduler', 'SchedulerField', {
    options: ['euler', 'ddim', 'heun'],
    originalTypeName: 'EnumField',
  }),
  string: primitive('string', 'StringField'),
  // An enum output whose three choices are all among QUALITY's.
  tier: primitive('tier', 'EnumField', { options: ['auto', 'high'] }),
};

const QUALITY: ExternalModelOption = {
  default: 'auto',
  key: 'quality',
  label: 'Quality',
  type: 'enum',
  values: ['auto', 'high'],
};
const TEMPERATURE: ExternalModelOption = {
  key: 'temperature',
  label: 'Temperature',
  max: 2,
  min: 0,
  nullable: true,
  type: 'number',
};
const FIDELITY: ExternalModelOption = {
  key: 'input_fidelity',
  label: 'Input fidelity',
  nullable: true,
  type: 'enum',
  values: ['low', 'high'],
};
const textsIn = (language: string, providerDefaultLabel: string) => ({
  getTexts: (option: ExternalModelOption) => getExternalOptionTexts(option, language),
  providerDefaultLabel,
});
const LABELS = textsIn('en', 'Provider default');

const nodeOf = (document: ReturnType<typeof createProjectGraph>): WorkflowInvocationNode =>
  document.nodes.find((node): node is WorkflowInvocationNode => node.type === 'invocation')!;

const withNode = (options: ExternalModelOption[]) => {
  const node = buildInvocationNode(templates[EXTERNAL_IMAGE_GENERATION_NODE_TYPE]!, { x: 0, y: 0 });
  node.id = 'external-1';
  node.data.inputs.model = { label: '', name: 'model', value: { key: 'm1' } };

  return syncExternalOptionFields(
    { ...createProjectGraph('wf'), nodes: [node] },
    node.id,
    getExternalOptionFields(options, LABELS)
  );
};

describe('external image generation option inputs', () => {
  it('derives one direct input per declared option, a nullable enum offering the provider default', () => {
    const [quality, fidelity, temperature] = getExternalOptionFields([QUALITY, FIDELITY, TEMPERATURE], LABELS);

    expect(quality?.fieldTemplate).toMatchObject({ input: 'any', options: ['auto', 'high'], required: true });
    expect(quality?.initialValue).toBe('auto');
    expect(fidelity?.fieldTemplate.options).toEqual([EXTERNAL_OPTION_PROVIDER_DEFAULT, 'low', 'high']);
    expect(fidelity?.initialValue).toBe(EXTERNAL_OPTION_PROVIDER_DEFAULT);
    expect(temperature?.fieldTemplate).toMatchObject({ maximum: 2, minimum: 0, required: false });
    expect(temperature?.initialValue).toBeUndefined();
  });

  it('keeps compatible values and written labels when the model changes, and drops options it no longer declares', () => {
    let document = withNode([QUALITY, TEMPERATURE]);
    document = projectGraphReducer(document, {
      fieldName: 'external_option::quality',
      nodeId: 'external-1',
      type: 'setFieldValue',
      value: 'high',
    });
    document = projectGraphReducer(document, {
      fieldName: 'external_option::quality',
      label: 'Fidelity of render',
      nodeId: 'external-1',
      type: 'setFieldLabel',
    });
    document = syncExternalOptionFields(document, 'external-1', getExternalOptionFields([QUALITY, FIDELITY], LABELS));

    const inputs = nodeOf(document).data.inputs;

    expect(inputs['external_option::quality']).toMatchObject({ label: 'Fidelity of render', value: 'high' });
    expect(inputs['external_option::temperature']).toBeUndefined();
    expect(Object.keys(nodeOf(document).data.dynamicInputTemplates ?? {})).toEqual([
      'external_option::quality',
      'external_option::input_fidelity',
    ]);

    const narrowed = syncExternalOptionFields(
      document,
      'external-1',
      getExternalOptionFields([{ ...QUALITY, values: ['auto', 'low'] }], LABELS)
    );

    expect(nodeOf(narrowed).data.inputs['external_option::quality']?.value).toBe('auto');
  });

  it('folds the set options into provider_options at build and survives the workflow JSON round trip', () => {
    let document = withNode([QUALITY, TEMPERATURE, FIDELITY]);
    document = projectGraphReducer(document, {
      fieldName: 'external_option::temperature',
      nodeId: 'external-1',
      type: 'setFieldValue',
      value: 0.4,
    });

    const restored = parseWorkflowJson(serializeWorkflowJson(document)).document;
    const graphNode = compileProjectGraph(restored, templates).backendGraph.nodes['external-1']!;

    expect(graphNode.provider_options).toEqual({ input_fidelity: null, quality: 'auto', temperature: 0.4 });
    expect(graphNode).not.toHaveProperty('external_option::quality');
    expect(Object.keys(nodeOf(restored).data.dynamicInputTemplates ?? {})).toHaveLength(3);
  });

  it('writes the folded options into the serialized document so a child run reads them', () => {
    const document = projectGraphReducer(withNode([QUALITY, TEMPERATURE]), {
      fieldName: 'external_option::quality',
      nodeId: 'external-1',
      type: 'setFieldValue',
      value: 'high',
    });
    const [node] = (serializeWorkflowJson(document).nodes as Array<{ data: WorkflowInvocationNode['data'] }>) ?? [];

    expect(node?.data.inputs.provider_options?.value).toEqual({ quality: 'high', temperature: null });
  });

  it('keeps the recalled options through the document a Generate image becomes, before and after the sync', () => {
    const graph = {
      edges: [],
      nodes: {
        'external-1': {
          id: 'external-1',
          model: { key: 'm1' },
          provider_options: { input_fidelity: null, quality: 'high', temperature: null },
          type: EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
        },
      },
    };
    const { document } = storedGraphToDocument(graph, templates);
    const saved = serializeWorkflowJson(document);
    const restored = parseWorkflowJson(saved).document;

    expect(
      (saved.nodes as Array<{ data: WorkflowInvocationNode['data'] }>)[0]?.data.inputs.provider_options?.value
    ).toEqual({ input_fidelity: null, quality: 'high', temperature: null });
    expect(compileProjectGraph(restored, templates).backendGraph.nodes['external-1']?.provider_options).toEqual({
      input_fidelity: null,
      quality: 'high',
      temperature: null,
    });

    const synced = syncExternalOptionFields(
      restored,
      'external-1',
      getExternalOptionFields([QUALITY, TEMPERATURE, FIDELITY], LABELS)
    );
    const inputs = nodeOf(synced).data.inputs;

    expect(inputs['external_option::quality']?.value).toBe('high');
    expect(inputs['external_option::input_fidelity']?.value).toBe(EXTERNAL_OPTION_PROVIDER_DEFAULT);
    expect(inputs['external_option::temperature']?.value).toBeUndefined();
    expect(inputs.provider_options).toBeUndefined();
    expect(compileProjectGraph(synced, templates).backendGraph.nodes['external-1']?.provider_options).toEqual({
      input_fidelity: null,
      quality: 'high',
      temperature: null,
    });
  });

  it('seeds only a missing input; an existing input that became invalid starts from the declaration', () => {
    const document = withNode([QUALITY]);
    const node = nodeOf(document);
    const stale = {
      ...document,
      nodes: [
        {
          ...node,
          data: {
            ...node.data,
            inputs: {
              ...node.data.inputs,
              'external_option::quality': { label: 'Quality', name: 'external_option::quality', value: 'gone' },
              provider_options: { label: '', name: 'provider_options', value: { quality: 'high' } },
            },
          },
        },
      ],
    };
    const synced = syncExternalOptionFields(stale, 'external-1', getExternalOptionFields([QUALITY], LABELS));

    expect(nodeOf(synced).data.inputs['external_option::quality']?.value).toBe('auto');
  });

  it('sends no options for a node whose model arrives over an edge', () => {
    const document = withNode([QUALITY]);
    const connected = {
      ...document,
      edges: [
        {
          id: 'e1',
          source: 'loader',
          sourceHandle: 'model',
          target: 'external-1',
          targetHandle: 'model',
          type: 'default' as const,
        },
      ],
    };

    expect(getWorkflowNodeProviderOptions(nodeOf(connected), connected.edges)).toEqual({});
    expect(getWorkflowNodeProviderOptions(nodeOf(document), document.edges)).toEqual({ quality: 'auto' });
  });

  it('ignores display-only texts when judging whether the inputs are current', () => {
    const [english] = getExternalOptionFields([QUALITY], LABELS);
    const [german] = getExternalOptionFields(
      [{ ...QUALITY, translations: { de: { label: 'Qualität' } } }],
      textsIn('de', 'Anbieter')
    );
    const [changed] = getExternalOptionFields([{ ...QUALITY, values: ['auto', 'low'] }], LABELS);

    expect(isExternalOptionTemplateCurrent(english?.fieldTemplate, german!.fieldTemplate)).toBe(true);
    expect(isExternalOptionTemplateCurrent(english?.fieldTemplate, changed!.fieldTemplate)).toBe(false);
  });

  it('seeds a recalled null as unset, not as the catalog default of a nullable number', () => {
    const warm: ExternalModelOption = { ...TEMPERATURE, default: 0.7 };
    const { document } = storedGraphToDocument(
      {
        edges: [],
        nodes: {
          'external-1': {
            id: 'external-1',
            model: { key: 'm1' },
            provider_options: { temperature: null },
            type: EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
          },
        },
      },
      templates
    );
    const synced = syncExternalOptionFields(document, 'external-1', getExternalOptionFields([warm], LABELS));

    expect(nodeOf(synced).data.inputs['external_option::temperature']?.value).toBeUndefined();
    expect(compileProjectGraph(synced, templates).backendGraph.nodes['external-1']?.provider_options).toEqual({
      temperature: null,
    });
  });

  it('syncs a recalled node once even when its model now declares no options, dropping the carried ones', () => {
    const { document } = storedGraphToDocument(
      {
        edges: [],
        nodes: {
          'external-1': {
            id: 'external-1',
            model: { key: 'm1' },
            provider_options: { quality: 'high' },
            type: EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
          },
        },
      },
      templates
    );

    expect(isExternalOptionNodeCurrent(nodeOf(document), [])).toBe(false);

    const synced = syncExternalOptionFields(document, 'external-1', []);

    expect(isExternalOptionNodeCurrent(nodeOf(synced), [])).toBe(true);
    expect(compileProjectGraph(synced, templates).backendGraph.nodes['external-1']?.provider_options).toEqual({});
  });

  describe('connected options', () => {
    const addSource = (document: ReturnType<typeof createProjectGraph>, sourceType: string) => {
      const source = buildInvocationNode(templates[sourceType]!, { x: 0, y: 0 });
      source.id = `${sourceType}-1`;

      return { ...document, nodes: [...document.nodes, source] };
    };
    const edgeTo = (sourceId: string, handle: string, sourceHandle = 'value') => ({
      id: `edge-${sourceId}-${handle}`,
      source: sourceId,
      sourceHandle,
      target: 'external-1',
      targetHandle: handle,
      type: 'default' as const,
    });
    const connectTo = (document: ReturnType<typeof createProjectGraph>, sourceType: string, handle: string) => ({
      ...addSource(document, sourceType),
      edges: [...document.edges, edgeTo(`${sourceType}-1`, handle)],
    });

    it('offers the option inputs for connections and rejects a source whose type does not fit', () => {
      const document = addSource(addSource(addSource(withNode([QUALITY, TEMPERATURE]), 'float'), 'string'), 'image');
      const check = (sourceNodeId: string, targetHandle: string) =>
        validateConnection(
          { sourceHandle: 'value', sourceNodeId, targetHandle, targetNodeId: 'external-1' },
          document,
          templates
        );

      expect(check('float-1', 'external_option::temperature')).toBeNull();
      expect(check('string-1', 'external_option::temperature')).toMatch(/cannot connect/);
      // The server checks an enum value against its choices, so a String may drive it.
      expect(check('string-1', 'external_option::quality')).toBeNull();
      expect(check('image-1', 'external_option::quality')).toMatch(/cannot connect/);
    });

    it('connects an enum source only when every one of its choices is one of the option, and judges unknown values on the server', () => {
      const document = ['scheduler', 'tier', 'string', 'iterate_item'].reduce(addSource, withNode([QUALITY, FIDELITY]));
      const check = (sourceNodeId: string, targetHandle: string) =>
        validateConnection(
          { sourceHandle: 'value', sourceNodeId, targetHandle, targetNodeId: 'external-1' },
          document,
          templates
        );

      expect(check('scheduler-1', 'external_option::quality')).toMatch(/does not accept every value/);
      expect(check('scheduler-1', 'external_option::input_fidelity')).toMatch(/does not accept every value/);
      expect(check('tier-1', 'external_option::quality')).toBeNull();
      // A nullable option's provider-default choice does not widen what a source may send.
      expect(check('tier-1', 'external_option::input_fidelity')).toMatch(/does not accept every value/);
      expect(check('string-1', 'external_option::quality')).toBeNull();
      expect(check('iterate_item-1', 'external_option::quality')).toBeNull();
    });

    it('judges an enum source through connectors, in whichever order the two halves are wired', () => {
      const [toFirst, toSecond] = [buildConnectorNode({ x: 0, y: 0 }), buildConnectorNode({ x: 0, y: 0 })];
      const base = ['scheduler', 'tier'].reduce(addSource, withNode([QUALITY]));
      const chain = { ...base, nodes: [...base.nodes, toFirst, toSecond] };
      const wire = (source: string, sourceHandle: string, target: string, targetHandle: string) => ({
        id: `${source}-${target}-${targetHandle}`,
        source,
        sourceHandle,
        target,
        targetHandle,
        type: 'default' as const,
      });
      const between = wire(toFirst.id, CONNECTOR_OUTPUT_HANDLE, toSecond.id, CONNECTOR_INPUT_HANDLE);
      const intoOption = wire(toSecond.id, CONNECTOR_OUTPUT_HANDLE, 'external-1', 'external_option::quality');
      const check = (edges: (typeof between)[], source: string, sourceHandle: string, target: string, handle: string) =>
        validateConnection(
          { sourceHandle, sourceNodeId: source, targetHandle: handle, targetNodeId: target },
          { ...chain, edges },
          templates
        );

      for (const [sourceId, reason] of [
        ['scheduler-1', /does not accept every value/],
        ['tier-1', null],
      ] as const) {
        const intoConnector = wire(sourceId, 'value', toFirst.id, CONNECTOR_INPUT_HANDLE);
        const results = [
          // The source is wired first, the option last.
          check(
            [intoConnector, between],
            toSecond.id,
            CONNECTOR_OUTPUT_HANDLE,
            'external-1',
            'external_option::quality'
          ),
          // The option is wired first, the source last.
          check([between, intoOption], sourceId, 'value', toFirst.id, CONNECTOR_INPUT_HANDLE),
        ];

        for (const result of results) {
          if (reason) {
            expect(result).toMatch(reason);
          } else {
            expect(result).toBeNull();
          }
        }
      }
    });

    it('rejects a batch node as the source of an option, directly or through a connector', () => {
      const batchTemplates = { ...templates, float_batch: primitive('float_batch', 'FloatField') };
      const batch = buildInvocationNode(batchTemplates.float_batch, { x: 0, y: 0 });
      const connector = buildConnectorNode({ x: 0, y: 0 });
      const base = withNode([TEMPERATURE]);
      const document = {
        ...base,
        edges: [
          {
            id: 'batch-connector',
            source: batch.id,
            sourceHandle: 'value',
            target: connector.id,
            targetHandle: CONNECTOR_INPUT_HANDLE,
            type: 'default' as const,
          },
        ],
        nodes: [...base.nodes, batch, connector],
      };

      for (const [sourceNodeId, sourceHandle] of [
        [batch.id, 'value'],
        [connector.id, CONNECTOR_OUTPUT_HANDLE],
      ] as const) {
        expect(
          validateConnection(
            { sourceHandle, sourceNodeId, targetHandle: 'external_option::temperature', targetNodeId: 'external-1' },
            document,
            batchTemplates
          )
        ).toMatch(/batch node/);
      }
    });

    it('leaves ordinary enum inputs alone: an enum output still connects to one with fewer choices', () => {
      const sink: InvocationTemplates[string] = {
        ...primitive('enum_sink', 'EnumField'),
        inputs: { value: field('value', 'EnumField', { options: ['euler'] }) },
      };
      const sinkTemplates = { ...templates, enum_sink: sink };
      const document = addSource(
        { ...createProjectGraph('wf'), nodes: [buildInvocationNode(sink, { x: 0, y: 0 })] },
        'scheduler'
      );

      expect(
        validateConnection(
          {
            sourceHandle: 'value',
            sourceNodeId: 'scheduler-1',
            targetHandle: 'value',
            targetNodeId: document.nodes[0]!.id,
          },
          document,
          sinkTemplates
        )
      ).toBeNull();
    });

    it('removes the edge of an enum source when a new model narrows the option below its choices', () => {
      const document = connectTo(withNode([QUALITY]), 'tier', 'external_option::quality');
      const widened = getExternalOptionFields([{ ...QUALITY, values: ['auto', 'high', 'low'] }], LABELS);
      const narrowed = getExternalOptionFields([{ ...QUALITY, values: ['auto', 'low'] }], LABELS);

      expect(getExternalOptionEdgeIdsToRemove(document, 'external-1', widened, templates)).toEqual([]);
      expect(getExternalOptionEdgeIdsToRemove(document, 'external-1', narrowed, templates)).toEqual([
        'edge-tier-1-external_option::quality',
      ]);
    });

    it('sends a connected option as an edge and leaves it out of provider_options, a stale direct value included', () => {
      let document = withNode([QUALITY, TEMPERATURE]);
      document = projectGraphReducer(document, {
        fieldName: 'external_option::temperature',
        nodeId: 'external-1',
        type: 'setFieldValue',
        value: 0.4,
      });
      document = connectTo(document, 'float', 'external_option::temperature');

      const compiled = compileProjectGraph(document, templates).backendGraph;

      expect(compiled.nodes['external-1']?.provider_options).toEqual({ quality: 'auto' });
      expect(compiled.edges).toContainEqual({
        destination: { field: 'external_option::temperature', node_id: 'external-1' },
        source: { field: 'value', node_id: 'float-1' },
        type: 'default',
      });

      const folded = foldExternalProviderOptions(document);

      // The save keeps the direct value; the edge overrides it at run time.
      expect(nodeOf(folded).data.inputs.provider_options?.value).toEqual({ quality: 'auto', temperature: 0.4 });
      expect(folded.edges).toEqual(document.edges);
    });

    it('keeps the direct value when a connector with nothing upstream is wired into an option', () => {
      let document = withNode([QUALITY, TEMPERATURE]);
      document = projectGraphReducer(document, {
        fieldName: 'external_option::temperature',
        nodeId: 'external-1',
        type: 'setFieldValue',
        value: 0.4,
      });
      const connector = buildConnectorNode({ x: 0, y: 0 });
      document = {
        ...document,
        edges: [edgeTo(connector.id, 'external_option::temperature', CONNECTOR_OUTPUT_HANDLE)],
        nodes: [...document.nodes, connector],
      };

      const compiled = compileProjectGraph(document, templates).backendGraph;

      expect(compiled.edges).toEqual([]);
      expect(compiled.nodes['external-1']?.provider_options).toEqual({ quality: 'auto', temperature: 0.4 });
    });

    it('leaves the carried options of a node not yet synced untouched when a connected key is compiled out', () => {
      const node = buildInvocationNode(templates[EXTERNAL_IMAGE_GENERATION_NODE_TYPE]!, { x: 0, y: 0 });
      node.id = 'external-1';
      node.data.inputs.model = { label: '', name: 'model', value: { key: 'unknown-model' } };
      node.data.inputs.provider_options = {
        label: '',
        name: 'provider_options',
        value: { quality: 'high', temperature: 0.4 },
      };
      const document = connectTo(
        { ...createProjectGraph('wf'), nodes: [node] },
        'float',
        'external_option::temperature'
      );

      const compiled = compileProjectGraph(document, templates).backendGraph;

      expect(compiled.nodes['external-1']?.provider_options).toEqual({ quality: 'high' });
      expect(nodeOf(document).data.inputs.provider_options?.value).toEqual({ quality: 'high', temperature: 0.4 });
    });

    it('keeps edges from a source of unknown type and edges kept as stored when a graph opens without a workflow', () => {
      const document = connectTo(withNode([QUALITY]), 'float', 'external_option::quality');
      const fields = getExternalOptionFields([QUALITY], LABELS);
      const withoutPack = { ...templates };
      delete withoutPack.float;

      expect(getExternalOptionEdgeIdsToRemove(document, 'external-1', fields, withoutPack)).toEqual([]);

      const { document: opened } = storedGraphToDocument(
        {
          edges: [
            {
              destination: { field: 'external_option::temperature', node_id: 'external-1' },
              source: { field: 'value', node_id: 'float-1' },
            },
            {
              destination: { field: 'nonsense', node_id: 'external-1' },
              source: { field: 'value', node_id: 'float-1' },
            },
          ],
          nodes: {
            'external-1': { id: 'external-1', model: { key: 'm1' }, type: EXTERNAL_IMAGE_GENERATION_NODE_TYPE },
            'float-1': { id: 'float-1', type: 'float', value: 1 },
          },
        },
        templates
      );

      expect(opened.edges.map((edge) => edge.targetHandle)).toEqual(['external_option::temperature']);
    });

    it('removes edges into options the new model does not declare or whose source type no longer fits', () => {
      let document = withNode([QUALITY, TEMPERATURE]);
      document = connectTo(document, 'float', 'external_option::temperature');
      document = connectTo(document, 'image', 'external_option::quality');
      const narrowed = getExternalOptionFields([TEMPERATURE], LABELS);
      const retyped = getExternalOptionFields([{ ...TEMPERATURE, type: 'boolean' }], LABELS);

      expect(
        getExternalOptionEdgeIdsToRemove(
          document,
          'external-1',
          getExternalOptionFields([QUALITY, TEMPERATURE], LABELS),
          templates
        )
      ).toEqual(['edge-image-1-external_option::quality']);
      expect(getExternalOptionEdgeIdsToRemove(document, 'external-1', narrowed, templates)).toEqual([
        'edge-image-1-external_option::quality',
      ]);
      expect(getExternalOptionEdgeIdsToRemove(document, 'external-1', retyped, templates)).toEqual([
        'edge-float-1-external_option::temperature',
        'edge-image-1-external_option::quality',
      ]);
      expect(getExternalOptionEdgeIdsToRemove(document, 'external-1', [], templates)).toHaveLength(2);

      const synced = syncExternalOptionFields(document, 'external-1', narrowed, [
        'edge-image-1-external_option::quality',
      ]);

      expect(synced.edges.map((edge) => edge.id)).toEqual(['edge-float-1-external_option::temperature']);
    });
  });
});
