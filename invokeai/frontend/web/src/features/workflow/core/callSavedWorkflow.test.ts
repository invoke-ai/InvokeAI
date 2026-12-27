import { describe, expect, it } from 'vitest';

import type {
  FieldInputTemplate,
  InvocationTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowInvocationNode,
} from './types';

import { compileProjectGraph, getProjectGraphReadiness } from './buildGraph';
import {
  CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX,
  getSavedWorkflowDynamicEdgeIdsToRemove,
  getSavedWorkflowDynamicFields,
  type SavedWorkflowDynamicField,
  syncCallSavedWorkflowFields,
} from './callSavedWorkflow';
import { CONNECTOR_OUTPUT_HANDLE } from './connectorHandles';
import { buildConnectorNode, buildInvocationNode, createProjectGraph, projectGraphReducer } from './document';
import { formatWorkflowReadinessReason } from './readinessIssues';
import { parseWorkflowJson, serializeWorkflowJson } from './workflowJson';

const field = (name: string, typeName: string, overrides: Partial<FieldInputTemplate> = {}): FieldInputTemplate => ({
  default: typeName === 'IntegerField' ? 0 : '',
  description: `The ${name} field`,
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
  title: name === 'a' ? 'Left Addend' : 'B',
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

const addTemplate: InvocationTemplate = {
  category: 'math',
  classification: 'stable',
  description: 'Adds values',
  inputs: { a: field('a', 'IntegerField'), b: field('b', 'IntegerField') },
  nodePack: 'invokeai',
  outputType: 'integer_output',
  outputs: {
    value: {
      description: '',
      name: 'value',
      title: 'Value',
      type: { batch: false, cardinality: 'SINGLE', name: 'IntegerField' },
    },
  },
  tags: [],
  title: 'Add',
  type: 'add',
  useCache: true,
  version: '1.0.0',
};

const callSavedWorkflowTemplate: InvocationTemplate = {
  category: 'workflow',
  classification: 'stable',
  description: 'Calls a saved workflow',
  inputs: {
    workflow_id: field('workflow_id', 'SavedWorkflowField', { default: '' }),
    workflow_inputs: field('workflow_inputs', 'AnyField', { default: {}, uiHidden: true }),
  },
  nodePack: 'invokeai',
  outputType: 'image_output',
  outputs: {},
  tags: [],
  title: 'Call Saved Workflow',
  type: 'call_saved_workflow',
  useCache: true,
  version: '1.0.0',
};

const templates: InvocationTemplates = {
  add: addTemplate,
  call_saved_workflow: callSavedWorkflowTemplate,
};

const buildChildWorkflow = (): ProjectGraphState => {
  const childNode = buildInvocationNode(addTemplate, { x: 0, y: 0 });
  childNode.id = 'node-1';
  childNode.data.inputs.a = { label: 'Left Addend', name: 'a', value: 23 };
  childNode.data.inputs.b = { label: '', name: 'b', value: 2 };

  let document = createProjectGraph('child-workflow', 'Child Workflow');
  document = projectGraphReducer(document, { node: childNode, type: 'addNode' });
  document = projectGraphReducer(document, {
    fieldIdentifier: { fieldName: 'a', nodeId: childNode.id },
    type: 'exposeField',
  });
  document = projectGraphReducer(document, {
    fieldIdentifier: { fieldName: 'b', nodeId: childNode.id },
    type: 'exposeField',
  });
  return document;
};

const dynamicFieldName = (fieldName: string): string =>
  `${CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX}node-1::${fieldName}`;

describe('Call Saved Workflow dynamic fields', () => {
  it('ports the ordered exposed fields with child labels and defaults', () => {
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);

    expect(fields.map((item) => item.fieldName)).toEqual([dynamicFieldName('a'), dynamicFieldName('b')]);
    expect(fields.map((item) => item.fieldTemplate.title)).toEqual(['Left Addend', 'B']);
    expect(fields.map((item) => item.initialValue)).toEqual([23, 2]);
    expect(fields[0]?.fieldTemplate.input).toBe('any');
  });

  it('uses the child description after clearing a parent description', () => {
    const child = projectGraphReducer(buildChildWorkflow(), {
      description: '',
      fieldName: 'a',
      nodeId: 'node-1',
      type: 'setFieldDescription',
    });

    const fields = getSavedWorkflowDynamicFields(child, templates);

    expect(fields[0]?.description).toBe('The a field');
    expect(fields[0]?.fieldTemplate.description).toBe('The a field');
  });

  it('preserves compatible dynamic values and resets incompatible values', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const firstFields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    const first = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      firstFields,
      []
    );
    const edited = projectGraphReducer(first, {
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldValue',
      value: 99,
    });
    const incompatible = firstFields.map((item) =>
      item.fieldName === dynamicFieldName('a')
        ? {
            ...item,
            fieldTemplate: { ...item.fieldTemplate, type: { ...item.fieldTemplate.type, name: 'StringField' } },
            initialValue: 'new default',
          }
        : item
    );
    const second = syncCallSavedWorkflowFields(edited, callNode.id, incompatible, []);
    const node = second.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.inputs[dynamicFieldName('a')]?.value).toBe('new default');
    expect(node?.data.inputs[dynamicFieldName('b')]?.value).toBe(2);
  });

  it('resets dynamic values when same-type bounds or enum options become incompatible', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    const first = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    const narrowerFields = fields.map((field) =>
      field.fieldName === dynamicFieldName('a')
        ? { ...field, fieldTemplate: { ...field.fieldTemplate, maximum: 10 }, initialValue: 5 }
        : field
    );
    const narrowed = syncCallSavedWorkflowFields(first, callNode.id, narrowerFields, []);
    const narrowedNode = narrowed.nodes.find((node) => node.id === callNode.id);
    expect(narrowedNode?.type === 'invocation' && narrowedNode.data.inputs[dynamicFieldName('a')]?.value).toBe(5);

    const enumField = {
      ...fields[0]!,
      fieldTemplate: {
        ...fields[0]!.fieldTemplate,
        options: [1, 2],
        type: { batch: false, cardinality: 'SINGLE' as const, name: 'EnumField' },
      },
      initialValue: 2,
    };
    const withEnum = syncCallSavedWorkflowFields(
      { ...createProjectGraph('enum-parent'), nodes: [callNode] },
      callNode.id,
      [enumField],
      []
    );
    const changedEnum = syncCallSavedWorkflowFields(
      withEnum,
      callNode.id,
      [{ ...enumField, fieldTemplate: { ...enumField.fieldTemplate, options: [3, 4] }, initialValue: 3 }],
      []
    );
    const changedNode = changedEnum.nodes.find((node) => node.id === callNode.id);
    expect(changedNode?.type === 'invocation' && changedNode.data.inputs[dynamicFieldName('a')]?.value).toBe(3);
  });

  it('preserves presentation overrides when an incompatible value is reset', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    let document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    document = projectGraphReducer(document, {
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldValue',
      value: 99,
    });
    document = projectGraphReducer(document, {
      fieldName: dynamicFieldName('a'),
      label: 'Custom label',
      nodeId: callNode.id,
      type: 'setFieldLabel',
    });
    document = projectGraphReducer(document, {
      description: 'Custom description',
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldDescription',
    });

    const narrowedFields = fields.map((field) =>
      field.fieldName === dynamicFieldName('a')
        ? { ...field, fieldTemplate: { ...field.fieldTemplate, maximum: 10 }, initialValue: 5 }
        : field
    );
    const resynced = syncCallSavedWorkflowFields(document, callNode.id, narrowedFields, []);
    const node = resynced.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({
      description: 'Custom description',
      descriptionOverride: true,
      label: 'Custom label',
      labelOverride: true,
      value: 5,
    });
  });

  it('honors explicit label overrides while restoring a cleared description', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const initial = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates).map((field) =>
      field.fieldName === dynamicFieldName('a')
        ? { ...field, description: '', fieldTemplate: { ...field.fieldTemplate, description: '' } }
        : field
    );
    let parent = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      initial,
      []
    );
    parent = projectGraphReducer(parent, {
      description: '',
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldDescription',
    });
    parent = projectGraphReducer(parent, {
      fieldName: dynamicFieldName('a'),
      label: 'Left Addend',
      nodeId: callNode.id,
      type: 'setFieldLabel',
    });
    const refreshed = syncCallSavedWorkflowFields(
      parent,
      callNode.id,
      initial.map((field) =>
        field.fieldName === dynamicFieldName('a')
          ? {
              ...field,
              description: 'New child description',
              fieldTemplate: { ...field.fieldTemplate, description: 'New child description', title: 'New child label' },
              label: 'New child label',
            }
          : field
      ),
      []
    );
    const node = refreshed.nodes.find((candidate) => candidate.id === callNode.id);
    expect(node?.type === 'invocation' && node.data.inputs[dynamicFieldName('a')]).toMatchObject({
      description: 'New child description',
      descriptionOverride: false,
      label: 'Left Addend',
      labelOverride: true,
    });
  });

  it('preserves dynamic values and user presentation overrides after JSON reload', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    let document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    document = projectGraphReducer(document, {
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldValue',
      value: 99,
    });
    document = projectGraphReducer(document, {
      fieldName: dynamicFieldName('a'),
      label: 'Custom label',
      nodeId: callNode.id,
      type: 'setFieldLabel',
    });
    document = projectGraphReducer(document, {
      description: 'Custom description',
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldDescription',
    });

    const reloaded = parseWorkflowJson(serializeWorkflowJson(document)).document;
    const resynced = syncCallSavedWorkflowFields(reloaded, callNode.id, fields, []);
    const node = resynced.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({
      description: 'Custom description',
      label: 'Custom label',
      value: 99,
    });
  });

  it('preserves valid values while refreshing generated presentation from parents without templates', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    callNode.data.inputs[dynamicFieldName('a')] = {
      description: 'Persisted description',
      label: 'Persisted label',
      name: dynamicFieldName('a'),
      value: 99,
    };
    callNode.data.inputs[dynamicFieldName('b')] = {
      label: '',
      name: dynamicFieldName('b'),
      value: 'not an integer',
    };

    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    const document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('legacy-parent'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    const node = document.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({
      description: 'Persisted description',
      label: 'Left Addend',
      value: 99,
    });
    expect(node?.data.inputs[dynamicFieldName('b')]).toMatchObject({
      label: 'B',
      value: 2,
    });
  });

  it('preserves an explicit label override from a parent without templates', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    callNode.data.inputs[dynamicFieldName('a')] = {
      label: 'Custom label',
      labelOverride: true,
      name: dynamicFieldName('a'),
      value: 99,
    };

    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    const document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('legacy-parent'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    const node = document.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({ label: 'Custom label', labelOverride: true });
  });

  it('refreshes generated descriptions after clearing an explicit description', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const initialFields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    let document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      initialFields,
      []
    );
    const updatedFields = initialFields.map((field) =>
      field.fieldName === dynamicFieldName('a')
        ? {
            ...field,
            description: 'Updated child description',
            fieldTemplate: { ...field.fieldTemplate, description: 'Updated child description' },
          }
        : field
    );

    document = syncCallSavedWorkflowFields(document, callNode.id, updatedFields, []);
    let node = document.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);
    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({ description: 'Updated child description' });

    document = projectGraphReducer(document, {
      description: '',
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldDescription',
    });
    const changedAgain = updatedFields.map((field) =>
      field.fieldName === dynamicFieldName('a')
        ? {
            ...field,
            description: 'Another child description',
            fieldTemplate: { ...field.fieldTemplate, description: 'Another child description' },
          }
        : field
    );

    document = syncCallSavedWorkflowFields(document, callNode.id, changedAgain, []);
    node = document.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);
    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({
      description: 'Another child description',
      descriptionOverride: false,
    });
  });

  it('deduplicates duplicate child form fields before syncing', () => {
    const child = buildChildWorkflow();
    const root = child.form.elements[child.form.rootElementId];
    const firstField = Object.values(child.form.elements).find(
      (element) => element.type === 'node-field' && element.data.fieldIdentifier.fieldName === 'a'
    );

    expect(root?.type).toBe('container');
    expect(firstField?.type).toBe('node-field');

    if (root?.type !== 'container' || firstField?.type !== 'node-field') {
      return;
    }

    child.form.elements.duplicate = { ...firstField, id: 'duplicate' };
    root.data.children.push('duplicate');

    const fields = getSavedWorkflowDynamicFields(child, templates);

    expect(fields.map((item) => item.fieldName)).toEqual([dynamicFieldName('a'), dynamicFieldName('b')]);
  });

  it('marks a selected Call Saved Workflow as not ready until its child is synchronized', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const document = projectGraphReducer(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      { fieldName: 'workflow_id', nodeId: callNode.id, type: 'setFieldValue', value: 'child-1' }
    );
    const readiness = getProjectGraphReadiness(
      document,
      { error: null, status: 'loaded', templates },
      { hasAutoBoard: false }
    );

    expect(readiness.canInvoke).toBe(false);
    expect(readiness.reasons.map(formatWorkflowReadinessReason)).toContain(
      '"Call Saved Workflow" is still loading its saved workflow\'s inputs.'
    );
  });

  it('blocks empty and incompatible Call Saved Workflow selections', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    const emptyReadiness = getProjectGraphReadiness(
      { ...createProjectGraph('empty-selection'), nodes: [callNode] },
      { error: null, status: 'loaded', templates },
      { hasAutoBoard: false }
    );
    const selected = projectGraphReducer(
      { ...createProjectGraph('incompatible-selection'), nodes: [callNode] },
      { fieldName: 'workflow_id', nodeId: callNode.id, type: 'setFieldValue', value: 'child-1' }
    );
    const incompatible = projectGraphReducer(selected, {
      nodeId: callNode.id,
      status: 'error',
      type: 'setCallSavedWorkflowStatus',
    });

    expect(emptyReadiness.canInvoke).toBe(false);
    expect(emptyReadiness.reasons.map(formatWorkflowReadinessReason)).toEqual([
      '"Call Saved Workflow" requires a saved workflow.',
    ]);
    expect(
      getProjectGraphReadiness(
        incompatible,
        { error: null, status: 'loaded', templates },
        { hasAutoBoard: false }
      ).reasons.map(formatWorkflowReadinessReason)
    ).toEqual(['The saved workflow "Call Saved Workflow" calls is unavailable or incompatible.']);
  });

  it('removes dynamic edges whose exposed field disappeared or changed type', () => {
    const source = buildInvocationNode(addTemplate, { x: 0, y: 0 });
    source.id = 'source-1';
    const target = buildInvocationNode(callSavedWorkflowTemplate, { x: 100, y: 0 });
    target.id = 'call-1';
    const document = {
      ...createProjectGraph('parent'),
      nodes: [source, target],
      edges: [
        {
          id: 'edge-a',
          source: source.id,
          sourceHandle: 'value',
          target: target.id,
          targetHandle: dynamicFieldName('a'),
          type: 'default' as const,
        },
      ],
    };

    expect(getSavedWorkflowDynamicEdgeIdsToRemove(document, target.id, [], templates)).toEqual(['edge-a']);
  });

  it('packs dynamic literals into workflow_inputs and removes connected literals', () => {
    const source = buildInvocationNode(addTemplate, { x: 0, y: 0 });
    source.id = 'source-1';
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 100, y: 0 });
    callNode.id = 'call-1';
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    let document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [source, callNode] },
      callNode.id,
      fields,
      []
    );
    document = projectGraphReducer(document, {
      fieldName: dynamicFieldName('a'),
      nodeId: callNode.id,
      type: 'setFieldValue',
      value: 42,
    });

    const literalGraph = compileProjectGraph(document, templates);
    expect(literalGraph.backendGraph.nodes[callNode.id]).toMatchObject({
      workflow_inputs: { [dynamicFieldName('a')]: 42, [dynamicFieldName('b')]: 2 },
    });

    document = projectGraphReducer(document, {
      edge: {
        id: 'edge-a',
        source: source.id,
        sourceHandle: 'value',
        target: callNode.id,
        targetHandle: dynamicFieldName('a'),
        type: 'default',
      },
      type: 'addEdge',
    });
    const connectedGraph = compileProjectGraph(document, templates);

    expect(connectedGraph.backendGraph.nodes[callNode.id]).toMatchObject({
      workflow_inputs: { [dynamicFieldName('b')]: 2 },
    });
    expect(connectedGraph.backendGraph.nodes[callNode.id]).not.toHaveProperty(
      `workflow_inputs.${dynamicFieldName('a')}`
    );
  });

  it('checks required dynamic fields when determining workflow readiness', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    callNode.data.inputs.workflow_id = { label: '', name: 'workflow_id', value: 'child-1' };
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates).map((field) => ({
      ...field,
      fieldTemplate: { ...field.fieldTemplate, required: true },
      initialValue: undefined,
    }));
    const document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    const readiness = getProjectGraphReadiness(
      document,
      { error: null, status: 'loaded', templates },
      { hasAutoBoard: false }
    );

    expect(readiness.canInvoke).toBe(false);
    expect(readiness.reasons.map(formatWorkflowReadinessReason)).toContain(
      '"Call Saved Workflow" is missing required input "Left Addend".'
    );
  });

  /** A call to `child-1` with an upstream node wired into both of its exposed inputs. */
  const buildConnectedCall = (): ProjectGraphState => {
    const source = buildInvocationNode(addTemplate, { x: 0, y: 0 });
    source.id = 'source-1';
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 100, y: 0 });
    callNode.id = 'call-1';
    callNode.data.inputs.workflow_id = { label: '', name: 'workflow_id', value: 'child-1' };
    let document = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent'), nodes: [source, callNode] },
      callNode.id,
      getSavedWorkflowDynamicFields(buildChildWorkflow(), templates),
      []
    );

    for (const fieldName of ['a', 'b']) {
      document = projectGraphReducer(document, {
        edge: {
          id: `edge-${fieldName}`,
          source: source.id,
          sourceHandle: 'value',
          target: callNode.id,
          targetHandle: dynamicFieldName(fieldName),
          type: 'default',
        },
        type: 'addEdge',
      });
    }

    return document;
  };
  const findCallNode = (document: ProjectGraphState) =>
    document.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === 'call-1');

  it('keeps dynamic inputs and their connections while a newly selected workflow loads', () => {
    const document = buildConnectedCall();
    const changed = projectGraphReducer(document, {
      fieldName: 'workflow_id',
      nodeId: 'call-1',
      type: 'setFieldValue',
      value: 'workflow-2',
    });
    const node = findCallNode(changed);

    // Which connections still fit is only known once the new signature arrives; the sync decides then.
    expect(changed.edges.map((edge) => edge.id)).toEqual(['edge-a', 'edge-b']);
    expect(Object.keys(node?.data.dynamicInputTemplates ?? {})).toEqual([dynamicFieldName('a'), dynamicFieldName('b')]);
    expect(node?.data.inputs.workflow_id?.value).toBe('workflow-2');
    expect(node?.data.callSavedWorkflowStatus).toBe('loading');
  });

  /** `child-1`'s fields as another workflow saved from it declares them: same identities, its own defaults. */
  const copiedChildFields = () =>
    getSavedWorkflowDynamicFields(buildChildWorkflow(), templates).map((field) => ({
      ...field,
      initialValue: field.fieldName === dynamicFieldName('a') ? 5 : 7,
    }));
  const selectWorkflow = (document: ProjectGraphState, value: string) =>
    projectGraphReducer(document, { fieldName: 'workflow_id', nodeId: 'call-1', type: 'setFieldValue', value });
  const syncWith = (document: ProjectGraphState, fields: SavedWorkflowDynamicField[]) =>
    syncCallSavedWorkflowFields(
      document,
      'call-1',
      fields,
      getSavedWorkflowDynamicEdgeIdsToRemove(document, 'call-1', fields, templates)
    );
  const dynamicValues = (document: ProjectGraphState) => {
    const inputs = findCallNode(document)?.data.inputs ?? {};

    return [inputs[dynamicFieldName('a')]?.value, inputs[dynamicFieldName('b')]?.value];
  };

  it("takes another workflow's own values on a switch but keeps edited values through a refresh", () => {
    const edited = projectGraphReducer(buildConnectedCall(), {
      fieldName: dynamicFieldName('a'),
      nodeId: 'call-1',
      type: 'setFieldValue',
      value: 42,
    });

    // A refresh of the same workflow with new defaults keeps what the user set.
    expect(dynamicValues(syncWith(edited, copiedChildFields()))).toEqual([42, 2]);

    // Another workflow sharing the field identities starts from its own defaults; its connections still carry over.
    const switched = syncWith(selectWorkflow(edited, 'child-2'), copiedChildFields());
    expect(dynamicValues(switched)).toEqual([5, 7]);
    expect(switched.edges.map((edge) => edge.id)).toEqual(['edge-a', 'edge-b']);
    expect(findCallNode(switched)?.data.callSavedWorkflowFieldsFrom).toBeUndefined();

    // Selecting the original again before the other one loaded is no switch at all.
    const returned = syncWith(selectWorkflow(selectWorkflow(edited, 'child-2'), 'child-1'), copiedChildFields());
    expect(dynamicValues(returned)).toEqual([42, 2]);
  });

  it("removes the previous workflow's inputs when the newly selected one fails, but not on a failure of its own", () => {
    const failed = projectGraphReducer(selectWorkflow(buildConnectedCall(), 'missing'), {
      nodeId: 'call-1',
      status: 'error',
      type: 'setCallSavedWorkflowStatus',
    });

    expect(failed.edges).toEqual([]);
    expect(findCallNode(failed)?.data.dynamicInputTemplates).toEqual({});
    expect(findCallNode(failed)?.data.callSavedWorkflowStatus).toBe('error');

    // The inputs describe the selection itself: a transient failure must not cost its connections.
    const transient = projectGraphReducer(buildConnectedCall(), {
      nodeId: 'call-1',
      status: 'error',
      type: 'setCallSavedWorkflowStatus',
    });

    expect(transient.edges.map((edge) => edge.id)).toEqual(['edge-a', 'edge-b']);
    expect(Object.keys(findCallNode(transient)?.data.dynamicInputTemplates ?? {})).toHaveLength(2);
  });

  it("saves a node mid-switch as a fresh selection, not the previous workflow's inputs under the new id", () => {
    const exposed = projectGraphReducer(buildConnectedCall(), {
      fieldIdentifier: { fieldName: dynamicFieldName('a'), nodeId: 'call-1' },
      type: 'exposeField',
    });
    const reloaded = parseWorkflowJson(serializeWorkflowJson(selectWorkflow(exposed, 'child-2'))).document;
    const node = findCallNode(reloaded);

    expect(node?.data.inputs.workflow_id?.value).toBe('child-2');
    expect(node?.data.callSavedWorkflowStatus).toBe('loading');
    expect(node?.data.callSavedWorkflowFieldsFrom).toBeUndefined();
    expect(
      Object.keys(node?.data.inputs ?? {}).filter((name) => name.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX))
    ).toEqual([]);
    expect(node?.data.dynamicInputTemplates ?? {}).toEqual({});
    expect(reloaded.edges).toEqual([]);
    expect(Object.values(reloaded.form.elements).filter((element) => element.type === 'node-field')).toEqual([]);

    // The reopened node then takes the selected workflow's own values, as the switch would have.
    expect(dynamicValues(syncWith(reloaded, copiedChildFields()))).toEqual([5, 7]);

    // Inputs that belong to the selection survive a save unchanged.
    const kept = findCallNode(parseWorkflowJson(serializeWorkflowJson(exposed)).document);
    expect(Object.keys(kept?.data.dynamicInputTemplates ?? {})).toEqual([dynamicFieldName('a'), dynamicFieldName('b')]);
  });

  it('removes connections from an unconnected connector into inputs the next signature lacks', () => {
    const connector = buildConnectorNode({ x: 50, y: 0 });
    connector.id = 'connector-1';
    const base = buildConnectedCall();
    const document: ProjectGraphState = {
      ...base,
      edges: ['a', 'b'].map((fieldName) => ({
        id: `edge-${fieldName}`,
        source: connector.id,
        sourceHandle: CONNECTOR_OUTPUT_HANDLE,
        target: 'call-1',
        targetHandle: dynamicFieldName(fieldName),
        type: 'default' as const,
      })),
      nodes: [...base.nodes, connector],
    };
    const onlyA = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates).filter(
      (field) => field.fieldName === dynamicFieldName('a')
    );

    // Nothing upstream gives the connector a type to check, so its connection stays only while its input exists.
    expect(getSavedWorkflowDynamicEdgeIdsToRemove(document, 'call-1', onlyA, templates)).toEqual(['edge-b']);
  });

  it('removes dynamic inputs and their connections when the selection is cleared', () => {
    const changed = projectGraphReducer(buildConnectedCall(), {
      fieldName: 'workflow_id',
      nodeId: 'call-1',
      type: 'setFieldValue',
      value: '',
    });
    const node = findCallNode(changed);

    expect(changed.edges).toEqual([]);
    expect(node?.data.dynamicInputTemplates).toEqual({});
    expect(
      Object.keys(node?.data.inputs ?? {}).some((name) => name.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX))
    ).toBe(false);
    expect(node?.data.callSavedWorkflowStatus).toBe('ready');
  });

  it('retries a failed selection when the same workflow is chosen again', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    callNode.data.callSavedWorkflowStatus = 'error';
    const document = { ...createProjectGraph('parent'), nodes: [callNode] };

    const retried = projectGraphReducer(document, { nodeId: callNode.id, type: 'retryCallSavedWorkflow' });
    const node = retried.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.callSavedWorkflowStatus).toBe('loading');
  });
});

describe('Call Saved Workflow labels across a reload', () => {
  // Preserve labelOverride through reload so dynamic-template reconciliation and autosave cannot erase user labels.
  it('keeps a user label when a template-less parent is saved and reloaded', () => {
    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });

    callNode.id = 'call-1';
    callNode.data.inputs[dynamicFieldName('a')] = {
      label: 'My Addend',
      labelOverride: true,
      name: dynamicFieldName('a'),
      value: 99,
    };

    const reloaded = parseWorkflowJson(
      serializeWorkflowJson({ ...createProjectGraph('legacy-parent'), nodes: [callNode] })
    ).document;
    const fields = getSavedWorkflowDynamicFields(buildChildWorkflow(), templates);
    const synced = syncCallSavedWorkflowFields(reloaded, callNode.id, fields, []);
    const node = synced.nodes.find((candidate): candidate is WorkflowInvocationNode => candidate.id === callNode.id);

    expect(node?.data.inputs[dynamicFieldName('a')]).toMatchObject({ label: 'My Addend', value: 99 });
  });

  it('orders child fields inside collapsible sections and prunes retired dynamic fields from parent collapsibles', () => {
    let child = buildChildWorkflow();
    child = projectGraphReducer(child, { content: 'Inputs', elementType: 'collapsible', type: 'addFormElement' });
    const childSection = Object.values(child.form.elements).find((element) => element.type === 'collapsible')!;
    const childFields = Object.values(child.form.elements).filter((element) => element.type === 'node-field');
    for (const [index, element] of [...childFields].reverse().entries()) {
      child = projectGraphReducer(child, {
        elementId: element.id,
        index,
        parentId: childSection.id,
        type: 'moveFormElementTo',
      });
    }

    const fields = getSavedWorkflowDynamicFields(child, templates);
    expect(fields.map((item) => item.fieldName)).toEqual([dynamicFieldName('b'), dynamicFieldName('a')]);

    const callNode = buildInvocationNode(callSavedWorkflowTemplate, { x: 0, y: 0 });
    callNode.id = 'call-1';
    let parent = syncCallSavedWorkflowFields(
      { ...createProjectGraph('parent-collapsible'), nodes: [callNode] },
      callNode.id,
      fields,
      []
    );
    parent = projectGraphReducer(parent, { content: 'Call Group', elementType: 'collapsible', type: 'addFormElement' });
    const parentSection = Object.values(parent.form.elements).find((element) => element.type === 'collapsible')!;
    for (const fieldName of [dynamicFieldName('a'), dynamicFieldName('b')]) {
      parent = projectGraphReducer(parent, {
        fieldIdentifier: { fieldName, nodeId: callNode.id },
        type: 'exposeField',
      });
    }
    for (const [index, element] of Object.values(parent.form.elements)
      .filter((candidate) => candidate.type === 'node-field')
      .entries()) {
      parent = projectGraphReducer(parent, {
        elementId: element.id,
        index,
        parentId: parentSection.id,
        type: 'moveFormElementTo',
      });
    }

    const pruned = syncCallSavedWorkflowFields(parent, callNode.id, fields.slice(0, 1), []);
    const updatedSection = pruned.form.elements[parentSection.id];
    expect(updatedSection?.type === 'collapsible' && updatedSection.data.children).toHaveLength(1);
    const survivingId = updatedSection?.type === 'collapsible' ? updatedSection.data.children[0]! : '';
    const surviving = pruned.form.elements[survivingId];
    expect(surviving?.type === 'node-field' && surviving.data.fieldIdentifier.fieldName).toBe(dynamicFieldName('b'));
  });
});
