import type {
  FieldInputTemplate,
  InvocationTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowInvocationNode,
} from './types';

import { getWorkflowBatchCollectionField } from './batch';
import { getCallSavedWorkflowGate } from './callSavedWorkflow';
import { getResolvedWorkflowEdgesIndexed } from './connectors';
import {
  getWorkflowCollectionInvalidReason,
  getWorkflowFieldIssue,
  isHiDiffusionNode,
  isHiDiffusionRatioField,
  WORKFLOW_FIELD_MISSING_VALUE,
  type WorkflowFieldIssue,
} from './fields';
import { applyNodeFieldFormSettings, getNodeFieldFormSettings } from './formFieldSettings';
import { createWorkflowGraphIndex } from './graphIndex';
import { getNodeInputTemplates } from './inputTemplates';
import { isInvocationNode } from './types';

export interface WorkflowFieldState {
  /** As the node declares it: a template input or a Call Saved Workflow dynamic one. */
  nodeTemplate: FieldInputTemplate;
  /** Narrowed by the exposing form element's settings and by node rules; controls, shuffle and seed detection read it. */
  template: FieldInputTemplate;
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
  /** Per target node id, sorted; resolved through connectors, so it needs no templates. */
  connectedInputs: ReadonlyMap<string, readonly string[]>;
  /** Invocation nodes whose type has a template. */
  nodes: ReadonlyMap<string, WorkflowNodeFieldStates>;
}

type JudgedDocument = Pick<ProjectGraphState, 'edges' | 'form' | 'nodes'>;
type FormSettingsByField = ReadonlyMap<string, Record<string, unknown>>;

const HIDIFFUSION_RATIO_FIELDS = ['hidiffusion_t1_ratio', 'hidiffusion_t2_ratio'] as const;
/** Invoke has always reported the ratio order on T2. */
const HIDIFFUSION_RATIO_REPORTED_FIELD = 'hidiffusion_t2_ratio';

const OUTSIDE_FORM_LIMITS: WorkflowFieldIssue = {
  kind: 'invalidValue',
  reason: 'Outside the range or step set in the form.',
};
const SAVED_WORKFLOW_UNAVAILABLE: WorkflowFieldIssue = {
  kind: 'invalidValue',
  reason: 'Saved workflow is unavailable or incompatible.',
};

const EMPTY_NAMES: readonly string[] = [];
const EMPTY_SETTINGS: FormSettingsByField = new Map();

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

const getValueIssue = (
  nodeTemplate: FieldInputTemplate,
  formTemplate: FieldInputTemplate,
  isConnected: boolean,
  value: unknown
): WorkflowFieldIssue | null => {
  const issue = getWorkflowFieldIssue({ isConnected, template: formTemplate, value });

  return issue?.kind === 'invalidValue' &&
    formTemplate !== nodeTemplate &&
    getWorkflowFieldIssue({ isConnected, template: nodeTemplate, value }) === null
    ? OUTSIDE_FORM_LIMITS
    : issue;
};

const judgeNodeFields = (
  node: WorkflowInvocationNode,
  invocationTemplate: InvocationTemplate,
  connectedNames: readonly string[],
  formSettings: FormSettingsByField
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
    const settings = formSettings.get(name);
    // Validation reads the form's bounds; the companion bound only steers the control, the order rule judges it.
    const formTemplate = settings
      ? applyNodeFieldFormSettings(nodeTemplate, getNodeFieldFormSettings(settings, nodeTemplate))
      : nodeTemplate;
    const isRatio = isHiDiffusion && isHiDiffusionRatioField(name);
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
        const reason = getWorkflowCollectionInvalidReason(formTemplate, instanceValue);
        issue = reason === null ? null : { kind: 'invalidValue', reason };
      }
    } else {
      issue = getValueIssue(nodeTemplate, formTemplate, isConnected, instanceValue);
    }

    fields.set(name, {
      isConnected,
      isLocked: isRatio && ratiosLocked,
      issue,
      nodeTemplate,
      template: isRatio ? getHiDiffusionRatioTemplate(node, formTemplate, connected) : formTemplate,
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
  connectedNames: readonly string[];
  formSettings: FormSettingsByField;
  invocationTemplate: InvocationTemplate;
  states: WorkflowNodeFieldStates;
}

const sameNames = (a: readonly string[], b: readonly string[]): boolean =>
  a === b || (a.length === b.length && a.every((name, index) => name === b[index]));

const sameSettings = (a: FormSettingsByField, b: FormSettingsByField): boolean =>
  a === b || (a.size === b.size && [...a].every(([name, settings]) => b.get(name) === settings));

const nodeJudgementCache = new WeakMap<WorkflowInvocationNode, NodeJudgementEntry>();
const documentJudgementCache = new WeakMap<
  JudgedDocument['nodes'],
  {
    edges: JudgedDocument['edges'];
    form: JudgedDocument['form'];
    judgement: WorkflowFieldJudgement;
    templates: InvocationTemplates;
  }
>();

const getConnectedInputs = (document: JudgedDocument): Map<string, string[]> => {
  const byNode = new Map<string, string[]>();
  const index = createWorkflowGraphIndex(document.nodes, document.edges);

  for (const edge of getResolvedWorkflowEdgesIndexed(document.edges, index)) {
    const names = byNode.get(edge.target);

    if (!names) {
      byNode.set(edge.target, [edge.targetHandle]);
    } else if (!names.includes(edge.targetHandle)) {
      names.push(edge.targetHandle);
    }
  }

  for (const names of byNode.values()) {
    names.sort();
  }

  return byNode;
};

/** The first form element exposing a field narrows it; only elements carrying settings matter. */
const getFormSettingsByNode = (form: JudgedDocument['form']): Map<string, Map<string, Record<string, unknown>>> => {
  const byNode = new Map<string, Map<string, Record<string, unknown>>>();
  const seen = new Set<string>();

  for (const element of Object.values(form.elements)) {
    if (element.type !== 'node-field') {
      continue;
    }

    const { fieldName, nodeId } = element.data.fieldIdentifier;
    const key = `${nodeId}\u0000${fieldName}`;

    if (seen.has(key)) {
      continue;
    }

    seen.add(key);

    if (element.data.settings) {
      let fields = byNode.get(nodeId);

      if (!fields) {
        fields = new Map();
        byNode.set(nodeId, fields);
      }

      fields.set(fieldName, element.data.settings);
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
  templates: InvocationTemplates
): WorkflowFieldJudgement => {
  const cached = documentJudgementCache.get(document.nodes);

  if (cached && cached.edges === document.edges && cached.form === document.form && cached.templates === templates) {
    return cached.judgement;
  }

  const connectedInputs = getConnectedInputs(document);
  const formSettingsByNode = getFormSettingsByNode(document.form);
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
    const formSettings = formSettingsByNode.get(node.id) ?? EMPTY_SETTINGS;
    const previous = nodeJudgementCache.get(node);

    if (
      previous &&
      previous.invocationTemplate === invocationTemplate &&
      sameNames(previous.connectedNames, connectedNames) &&
      sameSettings(previous.formSettings, formSettings)
    ) {
      nodes.set(node.id, previous.states);
      continue;
    }

    const states = judgeNodeFields(node, invocationTemplate, connectedNames, formSettings);
    nodeJudgementCache.set(node, { connectedNames, formSettings, invocationTemplate, states });
    nodes.set(node.id, states);
  }

  const judgement: WorkflowFieldJudgement = { connectedInputs, nodes };
  documentJudgementCache.set(document.nodes, { edges: document.edges, form: document.form, judgement, templates });

  return judgement;
};
