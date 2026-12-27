import type {
  FieldInputTemplate,
  InvocationTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowInvocationNode,
} from './types';

import { getWorkflowBatchCollectionField } from './batch';
import { getCallSavedWorkflowGate } from './callSavedWorkflow';
import {
  getWorkflowCollectionInvalidReason,
  getWorkflowFieldIssue,
  isHiDiffusionNode,
  isHiDiffusionRatioField,
  isRequiredBoardField,
  isShuffleableField,
  WORKFLOW_FIELD_MISSING_VALUE,
  type WorkflowFieldContext,
  type WorkflowFieldIssue,
} from './fields';
import { getCanonicalWorkflowEdges } from './forLoops';
import { applyNodeFieldFormSettings, getNodeFieldFormSettings, isTemplateWithinLimits } from './formFieldSettings';
import { getNodeInputTemplates } from './inputTemplates';
import { isInvocationNode } from './types';

export interface WorkflowFieldState {
  /** As the node declares it: a template input or a Call Saved Workflow dynamic one. */
  nodeTemplate: FieldInputTemplate;
  /** Narrowed by every exposing form element's settings and node rules; node rows, shuffle, seed detection read it. */
  template: FieldInputTemplate;
  /** Per exposing form element id: narrowed by that element's settings alone and by node rules, for its own control. */
  formTemplates: ReadonlyMap<string, FieldInputTemplate>;
  /** `template` holds only values every exposing element accepts, so a random one is valid on each card. */
  canShuffle: boolean;
  isConnected: boolean;
  /** A node rule holds the value (automatic HiDiffusion ratios); the control shows disabled. */
  isLocked: boolean;
  /** The value a control shows (a HiDiffusion ratio's null reads 0). */
  value: unknown;
  issue: WorkflowFieldIssue | null;
}

export interface WorkflowReportedFieldIssue {
  fieldName: string;
  issue: WorkflowFieldIssue;
  /** The rows the issue marks: its own, or both HiDiffusion ratios for their order. */
  markedFieldNames: readonly string[];
}

export interface WorkflowNodeFieldStates {
  /** Every declared input, hidden ones included: template order, then dynamic inputs. */
  fields: ReadonlyMap<string, WorkflowFieldState>;
  /** Each distinct issue once. */
  issues: readonly WorkflowReportedFieldIssue[];
}

export interface WorkflowFieldJudgement {
  /** Per target invocation node id, sorted; resolved through connectors, so it needs no templates. */
  connectedInputs: ReadonlyMap<string, readonly string[]>;
  /** Invocation nodes whose type has a template. */
  nodes: ReadonlyMap<string, WorkflowNodeFieldStates>;
}

type JudgedDocument = Pick<ProjectGraphState, 'edges' | 'form' | 'nodes'>;

interface FormFieldBinding {
  elementId: string;
  fieldName: string;
  settings: Record<string, unknown> | undefined;
}

const HIDIFFUSION_RATIO_FIELDS = ['hidiffusion_t1_ratio', 'hidiffusion_t2_ratio'] as const;
/** Invoke has always reported the ratio order on T2. */
const HIDIFFUSION_RATIO_REPORTED_FIELD = 'hidiffusion_t2_ratio';

const OUTSIDE_FORM_LIMITS: WorkflowFieldIssue = {
  code: 'outsideFormLimits',
  kind: 'invalidValue',
  reason: 'Outside the range or step set in the form.',
};
const SAVED_WORKFLOW_UNAVAILABLE: WorkflowFieldIssue = {
  code: 'savedWorkflowUnavailable',
  kind: 'invalidValue',
  reason: 'Saved workflow is unavailable or incompatible.',
};

const EMPTY_NAMES: readonly string[] = [];
const EMPTY_BINDINGS: readonly FormFieldBinding[] = [];
const EMPTY_FORM_TEMPLATES: ReadonlyMap<string, FieldInputTemplate> = new Map();

const areHiDiffusionRatiosAutomatic = (node: WorkflowInvocationNode): boolean => {
  const auto = node.data.inputs.hidiffusion_auto_ratios?.value;
  return typeof auto === 'boolean'
    ? auto
    : node.data.inputs.hidiffusion_t1_ratio?.value === null && node.data.inputs.hidiffusion_t2_ratio?.value === null;
};

/** True while both ratios apply manually: HiDiffusion and RAU-Net on, ratios not automatic. */
const areHiDiffusionRatiosManual = (node: WorkflowInvocationNode): boolean =>
  isHiDiffusionNode(node.data.type) &&
  !areHiDiffusionRatiosAutomatic(node) &&
  node.data.inputs.hidiffusion?.value === true &&
  node.data.inputs.hidiffusion_raunet?.value !== false;

const getHiDiffusionRatioOrderIssue = (node: WorkflowInvocationNode, connected: ReadonlySet<string>): string | null => {
  if (
    !areHiDiffusionRatiosManual(node) ||
    ['hidiffusion', 'hidiffusion_raunet', ...HIDIFFUSION_RATIO_FIELDS].some((name) => connected.has(name))
  ) {
    return null;
  }
  const t1 = node.data.inputs.hidiffusion_t1_ratio?.value ?? 0;
  const t2 = node.data.inputs.hidiffusion_t2_ratio?.value ?? 0;
  return typeof t1 === 'number' && typeof t2 === 'number' && t2 > t1
    ? 'HiDiffusion T2 ratio must be less than or equal to the T1 ratio.'
    : null;
};

/** Each ratio's control is bounded by its companion's value, so the order holds while editing. */
const getHiDiffusionRatioTemplate = (
  node: WorkflowInvocationNode,
  template: FieldInputTemplate,
  connected: ReadonlySet<string>
): FieldInputTemplate => {
  if (!areHiDiffusionRatiosManual(node)) {
    return template;
  }
  const companion = template.name === 'hidiffusion_t1_ratio' ? 'hidiffusion_t2_ratio' : 'hidiffusion_t1_ratio';
  const value = node.data.inputs[companion]?.value;
  if (connected.has(companion) || typeof value !== 'number') {
    return template;
  }
  return template.name === 'hidiffusion_t1_ratio'
    ? { ...template, minimum: Math.max(template.minimum ?? 0, value) }
    : { ...template, maximum: Math.min(template.maximum ?? 1, value) };
};

/** A value the node accepts but any exposing element's limits refuse is outside the form; every card shows it. */
const getValueIssue = (
  nodeTemplate: FieldInputTemplate,
  formLimits: readonly FieldInputTemplate[],
  field: Omit<Parameters<typeof getWorkflowFieldIssue>[0], 'template'>
): WorkflowFieldIssue | null =>
  getWorkflowFieldIssue({ ...field, template: nodeTemplate }) ??
  (formLimits.some(
    (limits) => limits !== nodeTemplate && getWorkflowFieldIssue({ ...field, template: limits }) !== null
  )
    ? OUTSIDE_FORM_LIMITS
    : null);

const judgeNodeFields = (
  node: WorkflowInvocationNode,
  invocationTemplate: InvocationTemplate,
  connectedNames: readonly string[],
  bindings: readonly FormFieldBinding[],
  { hasAutoBoard }: WorkflowFieldContext
): WorkflowNodeFieldStates => {
  const connected = new Set(connectedNames);
  const gate = getCallSavedWorkflowGate(node);
  const isHiDiffusion = isHiDiffusionNode(node.data.type);
  const ratiosLocked = isHiDiffusion && areHiDiffusionRatiosAutomatic(node);
  const ratioOrderIssue = isHiDiffusion ? getHiDiffusionRatioOrderIssue(node, connected) : null;
  const batchCollectionField = getWorkflowBatchCollectionField(node.data.type);
  const fields = new Map<string, WorkflowFieldState>();
  const issues: WorkflowReportedFieldIssue[] = [];

  for (const nodeTemplate of getNodeInputTemplates(node, invocationTemplate)) {
    const { name } = nodeTemplate;
    const instanceValue = node.data.inputs[name]?.value;
    const isConnected = connected.has(name);
    const isRatio = isHiDiffusion && isHiDiffusionRatioField(name);
    // Validation reads the form's bounds; the companion bound only steers controls, the order rule judges it.
    const toControlTemplate = (template: FieldInputTemplate) =>
      isRatio ? getHiDiffusionRatioTemplate(node, template, connected) : template;
    const formLimits: FieldInputTemplate[] = [];
    const formTemplates = new Map<string, FieldInputTemplate>();
    let template = nodeTemplate;

    for (const binding of bindings) {
      if (binding.fieldName !== name) {
        continue;
      }

      const settings = getNodeFieldFormSettings(binding.settings, nodeTemplate);
      const limits = applyNodeFieldFormSettings(nodeTemplate, settings);

      formLimits.push(limits);
      formTemplates.set(binding.elementId, toControlTemplate(limits));
      // Conflicting elements (step 2 then 3, min 20 then max 5) keep the first one's limit; `canShuffle` tells them apart.
      template = applyNodeFieldFormSettings(template, settings);
    }

    template = toControlTemplate(template);

    let issue: WorkflowFieldIssue | null;

    if (gate !== null) {
      issue =
        name !== 'workflow_id' || gate === 'loading'
          ? null
          : gate === 'required'
            ? WORKFLOW_FIELD_MISSING_VALUE
            : SAVED_WORKFLOW_UNAVAILABLE;
    } else if (isRatio && ratioOrderIssue !== null) {
      issue = { kind: 'invalidValue', reason: ratioOrderIssue };
    } else if (name === batchCollectionField && !isConnected) {
      // Templates declare no item minimum for a batch list, yet an unset or empty one cannot run.
      if (!Array.isArray(instanceValue) || instanceValue.length === 0) {
        issue = WORKFLOW_FIELD_MISSING_VALUE;
      } else {
        const reason = getWorkflowCollectionInvalidReason(nodeTemplate, instanceValue);
        issue = reason === null ? null : { kind: 'invalidValue', reason };
      }
    } else {
      issue = getValueIssue(nodeTemplate, formLimits, { hasAutoBoard, isConnected, value: instanceValue });
    }

    fields.set(name, {
      canShuffle:
        isShuffleableField(template) && formLimits.every((limits) => isTemplateWithinLimits(template, limits)),
      formTemplates: formTemplates.size === 0 ? EMPTY_FORM_TEMPLATES : formTemplates,
      isConnected,
      isLocked: isRatio && ratiosLocked,
      issue,
      nodeTemplate,
      template,
      value: isRatio ? (instanceValue ?? 0) : instanceValue,
    });

    if (issue === null) {
      continue;
    }

    if (isRatio && ratioOrderIssue !== null) {
      if (name === HIDIFFUSION_RATIO_REPORTED_FIELD) {
        issues.push({ fieldName: name, issue, markedFieldNames: HIDIFFUSION_RATIO_FIELDS });
      }
    } else {
      issues.push({ fieldName: name, issue, markedFieldNames: [name] });
    }
  }

  return { fields, issues };
};

interface NodeJudgementEntry {
  bindings: readonly FormFieldBinding[];
  connectedNames: readonly string[];
  invocationTemplate: InvocationTemplate;
  /** By `hasAutoBoard`; one object under both unless the node has a required board. */
  states: Map<boolean, WorkflowNodeFieldStates>;
}

const sameNames = (a: readonly string[], b: readonly string[]): boolean =>
  a === b || (a.length === b.length && a.every((name, index) => name === b[index]));

const sameBindings = (a: readonly FormFieldBinding[], b: readonly FormFieldBinding[]): boolean =>
  a === b ||
  (a.length === b.length &&
    a.every(
      ({ elementId, fieldName, settings }, index) =>
        elementId === b[index]?.elementId && fieldName === b[index].fieldName && settings === b[index].settings
    ));

const nodeJudgementCache = new WeakMap<WorkflowInvocationNode, NodeJudgementEntry>();
const documentJudgementCache = new WeakMap<
  JudgedDocument['nodes'],
  {
    edges: JudgedDocument['edges'];
    form: JudgedDocument['form'];
    /** By `hasAutoBoard`, so callers that differ (a layer run, the editor) do not evict each other. */
    judgements: Map<boolean, WorkflowFieldJudgement>;
    templates: InvocationTemplates;
  }
>();

const getConnectedInputs = (document: JudgedDocument): Map<string, string[]> => {
  const byNode = new Map<string, string[]>();

  for (const { destination } of getCanonicalWorkflowEdges(document)) {
    const names = byNode.get(destination.node_id);

    if (!names) {
      byNode.set(destination.node_id, [destination.field]);
    } else if (!names.includes(destination.field)) {
      names.push(destination.field);
    }
  }

  for (const names of byNode.values()) {
    names.sort();
  }

  return byNode;
};

const getFormBindingsByNode = (form: JudgedDocument['form']): Map<string, FormFieldBinding[]> => {
  const byNode = new Map<string, FormFieldBinding[]>();

  for (const element of Object.values(form.elements)) {
    if (element.type !== 'node-field') {
      continue;
    }

    const { fieldName, nodeId } = element.data.fieldIdentifier;
    const binding = { elementId: element.id, fieldName, settings: element.data.settings };
    const bindings = byNode.get(nodeId);

    if (bindings) {
      bindings.push(binding);
    } else {
      byNode.set(nodeId, [binding]);
    }
  }

  return byNode;
};

/**
 * Every input field's effective template, connection and issue, for Invoke readiness and every editor surface alike.
 * Cached per document and per node: an in-place edit after judging returns the stale judgement.
 */
export const judgeWorkflowFields = (
  document: JudgedDocument,
  templates: InvocationTemplates,
  context: WorkflowFieldContext
): WorkflowFieldJudgement => {
  const { hasAutoBoard } = context;
  const cached = documentJudgementCache.get(document.nodes);
  const judgements =
    cached && cached.edges === document.edges && cached.form === document.form && cached.templates === templates
      ? cached.judgements
      : new Map<boolean, WorkflowFieldJudgement>();
  const judged = judgements.get(hasAutoBoard);

  if (judged) {
    return judged;
  }

  const connectedInputs = getConnectedInputs(document);
  const bindingsByNode = getFormBindingsByNode(document.form);
  const nodes = new Map<string, WorkflowNodeFieldStates>();

  for (const node of document.nodes) {
    if (!isInvocationNode(node)) {
      continue;
    }

    const invocationTemplate = Object.hasOwn(templates, node.data.type) ? templates[node.data.type] : undefined;

    if (!invocationTemplate) {
      continue;
    }

    const connectedNames = connectedInputs.get(node.id) ?? EMPTY_NAMES;
    const bindings = bindingsByNode.get(node.id) ?? EMPTY_BINDINGS;
    const previous = nodeJudgementCache.get(node);
    const statesByAutoBoard =
      previous &&
      previous.invocationTemplate === invocationTemplate &&
      sameNames(previous.connectedNames, connectedNames) &&
      sameBindings(previous.bindings, bindings)
        ? previous.states
        : new Map<boolean, WorkflowNodeFieldStates>();
    let states = statesByAutoBoard.get(hasAutoBoard);

    if (!states) {
      states = judgeNodeFields(node, invocationTemplate, connectedNames, bindings, context);
      statesByAutoBoard.set(hasAutoBoard, states);

      if (![...states.fields.values()].some((field) => isRequiredBoardField(field.nodeTemplate))) {
        statesByAutoBoard.set(!hasAutoBoard, states);
      }

      nodeJudgementCache.set(node, { bindings, connectedNames, invocationTemplate, states: statesByAutoBoard });
    }

    nodes.set(node.id, states);
  }

  const judgement: WorkflowFieldJudgement = { connectedInputs, nodes };
  judgements.set(hasAutoBoard, judgement);
  documentJudgementCache.set(document.nodes, { edges: document.edges, form: document.form, judgements, templates });

  return judgement;
};
