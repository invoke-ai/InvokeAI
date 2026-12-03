import type { FieldInputTemplate, InvocationTemplate } from '@features/workflow/contracts';

import { buildInvocationNode, createProjectGraph } from '@features/workflow/utility';
import { describe, expect, it } from 'vitest';

import { getInvalidNodeFieldElementIds } from './formSectionStatus';

const dynamicInput: FieldInputTemplate = {
  default: '',
  description: 'Dynamic input',
  exclusiveMaximum: null,
  exclusiveMinimum: null,
  fieldKind: 'input',
  input: 'any',
  maximum: null,
  minimum: null,
  multipleOf: null,
  name: 'dynamic_input',
  options: null,
  required: true,
  title: 'Dynamic input',
  type: { batch: false, cardinality: 'SINGLE', name: 'StringField' },
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
};

const callSavedWorkflowTemplate: InvocationTemplate = {
  category: 'workflow',
  classification: 'stable',
  description: '',
  inputs: {},
  nodePack: 'invokeai',
  outputs: {},
  outputType: 'call_saved_workflow_output',
  tags: [],
  title: 'Call Saved Workflow',
  type: 'call_saved_workflow',
  useCache: true,
  version: '1.0.0',
};

describe('getInvalidNodeFieldElementIds', () => {
  it('validates a form field through its persisted dynamic input template', () => {
    const node = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    node.id = 'call';
    node.data.dynamicInputTemplates = { dynamic_input: dynamicInput };
    node.data.inputs.dynamic_input = { label: 'Dynamic input', name: 'dynamic_input', value: 'ready' };
    const document = createProjectGraph('form-builder-dynamic-input');
    document.nodes = [node];
    const root = document.form.elements[document.form.rootElementId];

    if (root?.type !== 'container') {
      throw new Error('Expected a form root container.');
    }

    root.data.children.push('dynamic-field');
    document.form.elements['dynamic-field'] = {
      data: {
        fieldIdentifier: { fieldName: 'dynamic_input', nodeId: node.id },
        showDescription: false,
        showShuffle: false,
      },
      id: 'dynamic-field',
      parentId: root.id,
      type: 'node-field',
    };

    expect(
      getInvalidNodeFieldElementIds(document, 'loaded', { call_saved_workflow: callSavedWorkflowTemplate })
    ).toEqual(new Set());
  });

  it('flags a HiDiffusion ratio field when T2 exceeds T1', () => {
    const ratioField = (name: string): FieldInputTemplate => ({
      ...dynamicInput,
      default: 0.4,
      maximum: 1,
      minimum: 0,
      name,
      required: false,
      title: name,
      type: { batch: false, cardinality: 'SINGLE', name: 'FloatField' },
    });
    const denoiseTemplate: InvocationTemplate = {
      ...callSavedWorkflowTemplate,
      inputs: {
        hidiffusion: {
          ...dynamicInput,
          default: false,
          name: 'hidiffusion',
          required: false,
          title: 'HiDiffusion',
          type: { batch: false, cardinality: 'SINGLE', name: 'BooleanField' },
        },
        hidiffusion_auto_ratios: {
          ...dynamicInput,
          default: false,
          name: 'hidiffusion_auto_ratios',
          required: false,
          title: 'Auto Ratios',
          type: { batch: false, cardinality: 'SINGLE', name: 'BooleanField' },
        },
        hidiffusion_raunet: {
          ...dynamicInput,
          default: true,
          name: 'hidiffusion_raunet',
          required: false,
          title: 'RAUNet',
          type: { batch: false, cardinality: 'SINGLE', name: 'BooleanField' },
        },
        hidiffusion_t1_ratio: ratioField('hidiffusion_t1_ratio'),
        hidiffusion_t2_ratio: ratioField('hidiffusion_t2_ratio'),
      },
      title: 'Denoise Latents',
      type: 'denoise_latents',
    };
    const node = buildInvocationNode(denoiseTemplate, { x: 0, y: 0 });
    node.id = 'denoise';
    node.data.inputs.hidiffusion = { label: '', name: 'hidiffusion', value: true };
    node.data.inputs.hidiffusion_auto_ratios = { label: '', name: 'hidiffusion_auto_ratios', value: false };
    node.data.inputs.hidiffusion_raunet = { label: '', name: 'hidiffusion_raunet', value: true };
    node.data.inputs.hidiffusion_t1_ratio = { label: '', name: 'hidiffusion_t1_ratio', value: 0.2 };
    node.data.inputs.hidiffusion_t2_ratio = { label: '', name: 'hidiffusion_t2_ratio', value: 0.8 };
    const document = createProjectGraph('form-builder-hidiffusion');
    document.nodes = [node];
    const root = document.form.elements[document.form.rootElementId];
    if (root?.type !== 'container') {
      throw new Error('Expected a form root container.');
    }
    root.data.children.push('t2-field');
    document.form.elements['t2-field'] = {
      data: {
        fieldIdentifier: { fieldName: 'hidiffusion_t2_ratio', nodeId: node.id },
        showDescription: false,
        showShuffle: false,
      },
      id: 't2-field',
      parentId: root.id,
      type: 'node-field',
    };

    expect(getInvalidNodeFieldElementIds(document, 'loaded', { denoise_latents: denoiseTemplate })).toEqual(
      new Set(['t2-field'])
    );

    node.data.inputs.hidiffusion_t2_ratio = { label: '', name: 'hidiffusion_t2_ratio', value: 0.1 };
    expect(getInvalidNodeFieldElementIds(document, 'loaded', { denoise_latents: denoiseTemplate })).toEqual(new Set());
  });
});
