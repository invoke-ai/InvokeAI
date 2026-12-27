import type { ProjectGraphState } from '@features/workflow/contracts';

import openapi from '@api/openapi.json';
import { parseOpenApiToTemplates } from '@features/workflow/data/templates';
import { getProjectGraphReadiness } from '@features/workflow/graph';
import {
  buildConnectorNode,
  buildInvocationNode,
  createProjectGraph,
  isWorkflowIssueReason,
  judgeWorkflowFields,
  projectGraphReducer,
  type ProjectGraphAction,
} from '@features/workflow/utility';
import { expect, it } from 'vitest';

import { toFlowNodes } from './editor/flowAdapters';
import { getInvalidNodeFieldElementIds } from './linear/formSectionStatus';

const templates = parseOpenApiToTemplates(openapi);

const FIELD_READINESS_KEYS = new Set(
  [
    'batchEmpty',
    'invalidInput',
    'missingConnection',
    'missingInput',
    'savedWorkflowRequired',
    'savedWorkflowUnavailable',
  ].map((kind) => `nodes.readiness.${kind}`)
);

const buildFixture = (): ProjectGraphState => {
  const invocation = (id: string, type: string) => ({ ...buildInvocationNode(templates[type]!, { x: 0, y: 0 }), id });
  const connector = { ...buildConnectorNode({ x: 0, y: 0 }), id: 'via' };
  const setValue = (nodeId: string, fieldName: string, value: unknown): ProjectGraphAction => ({
    fieldName,
    nodeId,
    type: 'setFieldValue',
    value,
  });
  const expose = (nodeId: string, fieldName: string): ProjectGraphAction => ({
    fieldIdentifier: { fieldName, nodeId },
    type: 'exposeField',
  });
  const actions: ProjectGraphAction[] = [
    ...['denoise_latents', 'integer', 'integer_batch', 'float_batch', 'call_saved_workflow', 'string'].map(
      (type): ProjectGraphAction => ({ node: invocation(type, type), type: 'addNode' })
    ),
    { node: connector, type: 'addNode' },
    {
      edge: { id: 'in', source: 'integer', sourceHandle: 'value', target: 'via', targetHandle: 'in', type: 'default' },
      type: 'addEdge',
    },
    {
      edge: {
        id: 'out',
        source: 'via',
        sourceHandle: 'out',
        target: 'denoise_latents',
        targetHandle: 'steps',
        type: 'default',
      },
      type: 'addEdge',
    },
    setValue('denoise_latents', 'steps', 'many'),
    setValue('denoise_latents', 'hidiffusion', true),
    setValue('denoise_latents', 'hidiffusion_auto_ratios', false),
    setValue('denoise_latents', 'hidiffusion_t1_ratio', 0.2),
    setValue('denoise_latents', 'hidiffusion_t2_ratio', 0.5),
    setValue('integer', 'value', 80),
    setValue('integer_batch', 'integers', [1, 'two']),
    expose('integer', 'value'),
    expose('string', 'value'),
    expose('denoise_latents', 'hidiffusion_t1_ratio'),
    expose('call_saved_workflow', 'workflow_id'),
  ];
  const document = actions.reduce(projectGraphReducer, createProjectGraph('surfaces'));
  const limitedElementId = Object.values(document.form.elements).find(
    (element) => element.type === 'node-field' && element.data.fieldIdentifier.nodeId === 'integer'
  )!.id;

  return projectGraphReducer(document, {
    elementId: limitedElementId,
    settings: { max: 50 },
    type: 'setNodeFieldSettings',
  });
};

it('blames the same fields for Invoke readiness, editor rows and builder markers', () => {
  const document = buildFixture();
  const key = (nodeId: string, fieldName: string) => `${nodeId}.${fieldName}`;
  const blamed = new Set(
    getProjectGraphReadiness(
      document,
      { error: null, status: 'loaded', templates },
      { hasAutoBoard: false }
    ).reasons.flatMap((reason) =>
      isWorkflowIssueReason(reason) &&
      FIELD_READINESS_KEYS.has(reason.workflowIssue.messageKey) &&
      reason.workflowIssue.nodeId !== undefined &&
      reason.workflowIssue.fieldName !== undefined
        ? [key(reason.workflowIssue.nodeId, reason.workflowIssue.fieldName)]
        : []
    )
  );
  const flowIssues = toFlowNodes(document, [], templates).flatMap((node) =>
    node.type === 'invocation' ? (node.data.fieldStates?.issues ?? []).map((issue) => ({ issue, nodeId: node.id })) : []
  );
  const reported = new Set(flowIssues.map(({ issue, nodeId }) => key(nodeId, issue.fieldName)));
  const marked = new Set(
    flowIssues.flatMap(({ issue, nodeId }) => issue.markedFieldNames.map((name) => key(nodeId, name)))
  );
  const exposed = new Set(
    Object.values(document.form.elements).flatMap((element) =>
      element.type === 'node-field'
        ? [key(element.data.fieldIdentifier.nodeId, element.data.fieldIdentifier.fieldName)]
        : []
    )
  );
  const markerKeys = new Set(
    [...getInvalidNodeFieldElementIds(document, 'loaded', templates, { hasAutoBoard: false })].map((elementId) => {
      const element = document.form.elements[elementId];

      return element?.type === 'node-field'
        ? key(element.data.fieldIdentifier.nodeId, element.data.fieldIdentifier.fieldName)
        : elementId;
    })
  );

  expect(blamed).toEqual(reported);
  for (const expected of [
    'denoise_latents.hidiffusion_t2_ratio',
    'integer.value',
    'integer_batch.integers',
    'float_batch.floats',
    'call_saved_workflow.workflow_id',
  ]) {
    expect(blamed).toContain(expected);
  }
  expect(blamed).not.toContain('denoise_latents.steps');
  expect(markerKeys).toEqual(
    new Set(['integer.value', 'denoise_latents.hidiffusion_t1_ratio', 'call_saved_workflow.workflow_id'])
  );
  expect(markerKeys).toEqual(new Set([...exposed].filter((field) => marked.has(field))));
});

it('gives each card exposing a field its own limits, and blames the field when any card refuses its value', () => {
  const actions: ProjectGraphAction[] = [
    { node: { ...buildInvocationNode(templates.integer!, { x: 0, y: 0 }), id: 'integer' }, type: 'addNode' },
    { fieldName: 'value', nodeId: 'integer', type: 'setFieldValue', value: 8 },
    { fieldIdentifier: { fieldName: 'value', nodeId: 'integer' }, type: 'exposeField' },
  ];
  const exposed = actions.reduce(projectGraphReducer, createProjectGraph('twice'));
  const first = Object.values(exposed.form.elements).find((element) => element.type === 'node-field')!;
  // The builder exposes a field once; an imported form can hold a second card for it.
  const twice: ProjectGraphState = {
    ...exposed,
    form: { ...exposed.form, elements: { ...exposed.form.elements, second: { ...first, id: 'second' } } },
  };
  const limited = [
    { elementId: first.id, max: 10 },
    { elementId: 'second', max: 5 },
  ].reduce(
    (document, { elementId, max }) =>
      projectGraphReducer(document, { elementId, settings: { max }, type: 'setNodeFieldSettings' }),
    twice
  );
  const fieldIn = (document: ProjectGraphState) =>
    judgeWorkflowFields(document, templates, { hasAutoBoard: false }).nodes.get('integer')!.fields.get('value')!;
  const field = fieldIn(limited);

  expect(field.formTemplates.get(first.id)!.maximum).toBe(10);
  expect(field.formTemplates.get('second')!.maximum).toBe(5);
  expect(field.template.maximum).toBe(5);
  expect(field.issue?.code).toBe('outsideFormLimits');
  expect(getInvalidNodeFieldElementIds(limited, 'loaded', templates, { hasAutoBoard: false })).toEqual(
    new Set([first.id, 'second'])
  );

  const loosened = projectGraphReducer(limited, {
    elementId: 'second',
    settings: { max: 9 },
    type: 'setNodeFieldSettings',
  });

  expect(fieldIn(loosened).issue).toBeNull();
});

it.each([true, false])('agrees on a required board left on Auto while Auto names a board: %s', (hasAutoBoard) => {
  const [type, base] = Object.entries(templates).find(([, { inputs }]) => inputs.board?.type.name === 'BoardField')!;
  const boardTemplates = {
    [type]: { ...base, inputs: { board: { ...base.inputs.board!, required: true } } },
  };
  const actions: ProjectGraphAction[] = [
    { node: { ...buildInvocationNode(boardTemplates[type]!, { x: 0, y: 0 }), id: 'boarded' }, type: 'addNode' },
    { fieldName: 'board', nodeId: 'boarded', type: 'setFieldValue', value: 'auto' },
    { fieldIdentifier: { fieldName: 'board', nodeId: 'boarded' }, type: 'exposeField' },
  ];
  const document = actions.reduce(projectGraphReducer, createProjectGraph('board'));
  const [row] = toFlowNodes(document, [], boardTemplates, undefined, false, false, 'loaded', hasAutoBoard);

  expect({
    invoke: getProjectGraphReadiness(
      document,
      { error: null, status: 'loaded', templates: boardTemplates },
      { hasAutoBoard }
    ).canInvoke,
    markers: getInvalidNodeFieldElementIds(document, 'loaded', boardTemplates, { hasAutoBoard }).size === 0,
    row: row?.type === 'invocation' && row.data.fieldStates?.issues.length === 0,
  }).toEqual({ invoke: hasAutoBoard, markers: hasAutoBoard, row: hasAutoBoard });
});
