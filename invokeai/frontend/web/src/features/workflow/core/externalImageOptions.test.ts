import type { ExternalModelOption } from '@features/models';

import { getExternalOptionTexts } from '@features/generation/settings';
import { describe, expect, it } from 'vitest';

import type { FieldInputTemplate, InvocationTemplates, WorkflowInvocationNode } from './types';

import { compileProjectGraph } from './buildGraph';
import { buildInvocationNode, createProjectGraph, projectGraphReducer } from './document';
import {
  EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
  EXTERNAL_OPTION_PROVIDER_DEFAULT,
  getExternalOptionFields,
  getWorkflowNodeProviderOptions,
  isExternalOptionNodeCurrent,
  isExternalOptionTemplateCurrent,
  syncExternalOptionFields,
} from './externalImageOptions';
import { storedGraphToDocument } from './graphToDocument';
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

    expect(quality?.fieldTemplate).toMatchObject({ input: 'direct', options: ['auto', 'high'], required: true });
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
});
