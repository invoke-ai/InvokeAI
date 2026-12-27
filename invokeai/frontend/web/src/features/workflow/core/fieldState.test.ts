import { describe, expect, it } from 'vitest';

import type {
  FieldInputTemplate,
  FieldType,
  InvocationTemplate,
  WorkflowEdge,
  WorkflowForm,
  WorkflowInvocationNode,
  WorkflowNode,
} from './types';

import { getRandomWorkflowFieldValue, isWorkflowFieldValueValid } from './fields';
import { judgeWorkflowFields } from './fieldState';

const type = (name: string, cardinality: FieldType['cardinality'] = 'SINGLE'): FieldType => ({
  batch: false,
  cardinality,
  name,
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
  type: type('StringField'),
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
  ...overrides,
});

const template = (nodeType: string, inputs: FieldInputTemplate[]): InvocationTemplate => ({
  category: 'test',
  classification: 'stable',
  description: '',
  inputs: Object.fromEntries(inputs.map((field) => [field.name, field])),
  nodePack: 'invokeai',
  outputs: { out: { description: '', name: 'out', title: 'Out', type: type('StringField') } },
  outputType: `${nodeType}_output`,
  tags: [],
  title: nodeType,
  type: nodeType,
  useCache: true,
  version: '1.0.0',
});

const ratio = (name: string) => input(name, { maximum: 1, minimum: 0, type: type('FloatField') });

const templates = {
  boarded: template('boarded', [input('board', { required: true, type: type('BoardField') })]),
  call_saved_workflow: template('call_saved_workflow', [input('workflow_id', { type: type('SavedWorkflowField') })]),
  denoise_latents: template('denoise_latents', [
    input('hidiffusion', { type: type('BooleanField') }),
    input('hidiffusion_raunet', { type: type('BooleanField') }),
    input('hidiffusion_auto_ratios', { input: 'direct', type: type('BooleanField') }),
    ratio('hidiffusion_t1_ratio'),
    ratio('hidiffusion_t2_ratio'),
  ]),
  float: template('float', [input('value', { type: type('FloatField') })]),
  integer_batch: template('integer_batch', [
    input('integers', { maxItems: 2, required: true, type: type('IntegerField', 'COLLECTION') }),
  ]),
  sink: template('sink', [
    input('steps', { maximum: 100, minimum: 1, type: type('IntegerField') }),
    input('text', { input: 'connection', required: true }),
    input('secret', { required: true, type: type('EnumField'), uiHidden: true }),
  ]),
  source: template('source', []),
};

const node = (
  id: string,
  nodeType: string,
  values: Record<string, unknown> = {},
  data: Partial<WorkflowInvocationNode['data']> = {}
): WorkflowInvocationNode => ({
  data: {
    inputs: Object.fromEntries(Object.entries(values).map(([name, value]) => [name, { label: '', name, value }])),
    isIntermediate: true,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    type: nodeType,
    useCache: true,
    version: '1.0.0',
    ...data,
  },
  id,
  position: { x: 0, y: 0 },
  type: 'invocation',
});

const edge = (id: string, source: string, sourceHandle: string, target: string, targetHandle: string) =>
  ({ id, source, sourceHandle, target, targetHandle, type: 'default' }) as WorkflowEdge;

const form = (exposed: { fieldName: string; nodeId: string; settings?: Record<string, unknown> }[]): WorkflowForm => ({
  elements: {
    root: {
      data: { children: exposed.map((_, index) => `field-${index}`), layout: 'column' },
      id: 'root',
      type: 'container',
    },
    ...Object.fromEntries(
      exposed.map(({ fieldName, nodeId, settings }, index) => [
        `field-${index}`,
        {
          data: { fieldIdentifier: { fieldName, nodeId }, settings, showDescription: false, showShuffle: false },
          id: `field-${index}`,
          type: 'node-field' as const,
        },
      ])
    ),
  },
  rootElementId: 'root',
});

const judge = (nodes: WorkflowNode[], edges: WorkflowEdge[] = [], exposed: Parameters<typeof form>[0] = []) =>
  judgeWorkflowFields({ edges, form: form(exposed), nodes }, templates, { hasAutoBoard: false });

const RATIO_ORDER = 'HiDiffusion T2 ratio must be less than or equal to the T1 ratio.';

describe('judgeWorkflowFields', () => {
  it('validates against the bounds the exposing form element sets, and says when only the form refuses', () => {
    const sink = node('sink', 'sink', { secret: 'x', steps: 80 });
    const outsideForm = judge([sink], [], [{ fieldName: 'steps', nodeId: 'sink', settings: { max: 50 } }]);
    const steps = outsideForm.nodes.get('sink')!.fields.get('steps')!;

    expect(steps.template.maximum).toBe(50);
    expect(steps.nodeTemplate.maximum).toBe(100);
    expect(steps.issue).toMatchObject({ code: 'outsideFormLimits', kind: 'invalidValue' });
    expect(judge([sink]).nodes.get('sink')!.fields.get('steps')!.issue).toBeNull();

    const belowNode = judge(
      [node('sink', 'sink', { secret: 'x', steps: 0 })],
      [],
      [{ fieldName: 'steps', nodeId: 'sink', settings: { max: 50 } }]
    );

    expect(belowNode.nodes.get('sink')!.fields.get('steps')!.issue).toEqual({
      kind: 'invalidValue',
      reason: 'Invalid value.',
    });
  });

  it('judges a hidden input though no row shows it', () => {
    const states = judge([node('sink', 'sink', { steps: 5 })]).nodes.get('sink')!;

    expect(states.issues).toContainEqual({
      fieldName: 'secret',
      issue: { kind: 'missingValue', reason: 'Required value.' },
      markedFieldNames: ['secret'],
    });
  });

  it('counts a connection through connectors only when an invocation output feeds it', () => {
    const fed = judge(
      [
        node('source', 'source'),
        { data: { label: '' }, id: 'via', position: { x: 0, y: 0 }, type: 'connector' },
        node('sink', 'sink', { secret: 'x' }),
      ],
      [edge('in', 'source', 'out', 'via', 'in'), edge('out', 'via', 'out', 'sink', 'text')]
    );

    expect(fed.connectedInputs.get('sink')).toEqual(['text']);
    expect(fed.nodes.get('sink')!.fields.get('text')).toMatchObject({ isConnected: true, issue: null });

    const dangling = judge(
      [
        { data: { label: '' }, id: 'via', position: { x: 0, y: 0 }, type: 'connector' },
        node('sink', 'sink', { secret: 'x' }),
      ],
      [edge('out', 'via', 'out', 'sink', 'text')]
    );

    expect(dangling.nodes.get('sink')!.fields.get('text')).toMatchObject({
      isConnected: false,
      issue: { kind: 'missingConnection', reason: 'Required connection.' },
    });
  });

  it('lets a reversed HiDiffusion ratio order stand in for both ratios, reported once on T2', () => {
    const manual = { hidiffusion: true, hidiffusion_auto_ratios: false, hidiffusion_raunet: true };
    const states = judge([
      node('denoise', 'denoise_latents', { ...manual, hidiffusion_t1_ratio: 0.3, hidiffusion_t2_ratio: 0.5 }),
    ]).nodes.get('denoise')!;
    const t1 = states.fields.get('hidiffusion_t1_ratio')!;
    const t2 = states.fields.get('hidiffusion_t2_ratio')!;

    expect(t1.issue).toEqual({ kind: 'invalidValue', reason: RATIO_ORDER });
    expect(t2.issue).toEqual({ kind: 'invalidValue', reason: RATIO_ORDER });
    expect(states.issues).toEqual([
      {
        fieldName: 'hidiffusion_t2_ratio',
        issue: { kind: 'invalidValue', reason: RATIO_ORDER },
        markedFieldNames: ['hidiffusion_t1_ratio', 'hidiffusion_t2_ratio'],
      },
    ]);
    expect(t1.template.minimum).toBe(0.5);
    expect(t2.template.maximum).toBe(0.3);
    expect(t1.isLocked).toBe(false);
  });

  it('locks automatic HiDiffusion ratios and shows a cleared one as zero', () => {
    const states = judge([
      node('denoise', 'denoise_latents', {
        hidiffusion: true,
        hidiffusion_auto_ratios: true,
        hidiffusion_t1_ratio: null,
      }),
    ]).nodes.get('denoise')!;

    expect(states.fields.get('hidiffusion_t1_ratio')).toMatchObject({ isLocked: true, value: 0 });
    expect(states.fields.get('hidiffusion_t2_ratio')!.isLocked).toBe(true);
    expect(states.issues).toEqual([]);
  });

  it("requires a batch node's own list to hold items, then applies the collection rules", () => {
    const issueFor = (integers: unknown) =>
      judge([node('batch', 'integer_batch', { integers })])
        .nodes.get('batch')!
        .fields.get('integers')!.issue;

    expect(issueFor([1, 'two'])).toEqual({ kind: 'invalidValue', reason: 'Item 2 is invalid.' });
    expect(issueFor([1, 2, 3])).toEqual({ kind: 'invalidValue', reason: 'Allows at most 2 items.' });
    expect(issueFor([])).toEqual({ kind: 'missingValue', reason: 'Required value.' });
    expect(issueFor(undefined)).toEqual({ kind: 'missingValue', reason: 'Required value.' });
  });

  it.each([
    ['', undefined, { kind: 'missingValue', reason: 'Required value.' }],
    ['workflow-1', 'loading', null],
    [
      'workflow-1',
      'error',
      {
        code: 'savedWorkflowUnavailable',
        kind: 'invalidValue',
        reason: 'Saved workflow is unavailable or incompatible.',
      },
    ],
  ] as const)(
    'gates a Call Saved Workflow node on its selection (%s, %s) before judging its inputs',
    (workflowId, status, workflowIdIssue) => {
      const dynamic = input('saved_workflow_input::child::text', { required: true, type: type('EnumField') });
      const states = judge([
        node(
          'call',
          'call_saved_workflow',
          { workflow_id: workflowId },
          { callSavedWorkflowStatus: status, dynamicInputTemplates: { [dynamic.name]: dynamic } }
        ),
      ]).nodes.get('call')!;

      expect(states.fields.get('workflow_id')!.issue).toEqual(workflowIdIssue);
      expect(states.fields.get(dynamic.name)!.issue).toBeNull();
      expect(states.issues).toHaveLength(workflowIdIssue ? 1 : 0);
    }
  );

  it('judges the dynamic inputs of a ready Call Saved Workflow node by their own templates', () => {
    const dynamic = input('saved_workflow_input::child::text', { required: true, type: type('EnumField') });
    const states = judge([
      node(
        'call',
        'call_saved_workflow',
        { workflow_id: 'workflow-1' },
        { callSavedWorkflowStatus: 'ready', dynamicInputTemplates: { [dynamic.name]: dynamic } }
      ),
    ]).nodes.get('call')!;

    expect([...states.fields.keys()]).toEqual(['workflow_id', dynamic.name]);
    expect(states.fields.get(dynamic.name)!.issue).toEqual({ kind: 'missingValue', reason: 'Required value.' });
  });

  it('keeps an untouched node’s states across edits elsewhere, and rejudges a node whose inputs change', () => {
    const exposed = form([{ fieldName: 'steps', nodeId: 'b', settings: { max: 50 } }]);
    const a = node('a', 'sink', { secret: 'x', steps: 1 });
    const b = node('b', 'sink', { secret: 'x', steps: 80 });
    const before = judgeWorkflowFields({ edges: [], form: exposed, nodes: [a, b] }, templates, { hasAutoBoard: false });
    const editedA = node('a', 'sink', { secret: 'x', steps: 2 });
    const after = judgeWorkflowFields({ edges: [], form: exposed, nodes: [editedA, b] }, templates, {
      hasAutoBoard: false,
    });

    expect(after.nodes.get('b')).toBe(before.nodes.get('b'));
    expect(after.nodes.get('a')).not.toBe(before.nodes.get('a'));

    const loosened = judgeWorkflowFields(
      { edges: [], form: form([{ fieldName: 'steps', nodeId: 'b', settings: { max: 90 } }]), nodes: [editedA, b] },
      templates,
      { hasAutoBoard: false }
    );

    expect(loosened.nodes.get('a')).toBe(after.nodes.get('a'));
    expect(loosened.nodes.get('b')!.fields.get('steps')!.issue).toBeNull();
  });

  it('rejudges only required boards when Auto starts or stops naming one, and keeps both answers', () => {
    const document = {
      edges: [],
      form: form([]),
      nodes: [node('sink', 'sink', { secret: 'x' }), node('boarded', 'boarded', { board: 'auto' })],
    };
    const unnamed = judgeWorkflowFields(document, templates, { hasAutoBoard: false });
    const named = judgeWorkflowFields(document, templates, { hasAutoBoard: true });

    expect(unnamed.nodes.get('boarded')!.fields.get('board')!.issue).toEqual({
      kind: 'missingValue',
      reason: 'Required value.',
    });
    expect(named.nodes.get('boarded')!.issues).toEqual([]);
    expect(named.nodes.get('sink')).toBe(unnamed.nodes.get('sink'));
    expect(judgeWorkflowFields(document, templates, { hasAutoBoard: false })).toBe(unnamed);

    const edited = { ...document, nodes: [...document.nodes] };

    expect(judgeWorkflowFields(edited, templates, { hasAutoBoard: true }).nodes.get('boarded')).toBe(
      named.nodes.get('boarded')
    );
  });

  it.each([
    ['steps 2 and 3', { step: 2 }, { step: 3 }, false],
    ['steps 3 and 2', { step: 3 }, { step: 2 }, false],
    ['steps 2 and 4', { step: 2 }, { step: 4 }, true],
    ['steps 4 and 2', { step: 4 }, { step: 2 }, true],
    ['ranges that overlap', { max: 8 }, { min: 4 }, true],
    ['ranges that do not', { max: 4 }, { min: 8 }, false],
  ] as const)('offers Shuffle only when every card takes its values: %s', (_case, first, second, canShuffle) => {
    const field = judge(
      [node('sink', 'sink', { secret: 'x', steps: 12 })],
      [],
      [first, second].map((settings) => ({
        fieldName: 'steps',
        nodeId: 'sink',
        settings: { max: 12, min: 0, ...settings },
      }))
    )
      .nodes.get('sink')!
      .fields.get('steps')!;

    expect(field.canShuffle).toBe(canShuffle);

    if (canShuffle) {
      for (const draw of [0, 0.2, 0.5, 0.999]) {
        const value = getRandomWorkflowFieldValue(field.template, () => draw);

        expect([...field.formTemplates.values()].map((limits) => isWorkflowFieldValueValid(limits, value))).toEqual([
          true,
          true,
        ]);
      }
    }
  });

  it('keeps a shuffled value valid on cards that set only a negative maximum', () => {
    const judgeValue = (value: number) =>
      judge(
        [node('float', 'float', { value })],
        [],
        [-1, -2].map((max) => ({ fieldName: 'value', nodeId: 'float', settings: { max } }))
      )
        .nodes.get('float')!
        .fields.get('value')!;
    const field = judgeValue(-3);

    expect(field.issue).toBeNull();
    expect(field.canShuffle).toBe(true);
    expect(judgeValue(getRandomWorkflowFieldValue(field.template, () => 0.2)).issue).toBeNull();
  });

  it('withholds Shuffle when the companion HiDiffusion ratio leaves a card no value', () => {
    const withT1Max = (max: number) =>
      judge(
        [
          node('denoise', 'denoise_latents', {
            hidiffusion: true,
            hidiffusion_auto_ratios: false,
            hidiffusion_t1_ratio: 0.6,
            hidiffusion_t2_ratio: 0.5,
          }),
        ],
        [],
        [{ fieldName: 'hidiffusion_t1_ratio', nodeId: 'denoise', settings: { max } }]
      )
        .nodes.get('denoise')!
        .fields.get('hidiffusion_t1_ratio')!.canShuffle;

    expect(withT1Max(0.8)).toBe(true);
    expect(withT1Max(0.3)).toBe(false);
  });
});
