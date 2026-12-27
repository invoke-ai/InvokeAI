import type {
  FieldInputTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowForm,
  WorkflowFormElement,
  WorkflowInvocationNode,
} from './types';

import { getResolvedWorkflowEdges } from './connectors';
import { getEffectiveWorkflowFieldDescription, isDirectInputField, isWorkflowFieldValueValid } from './fields';
import { isFormContainerElement, isInvocationNode, withFormContainerChildren } from './types';
import { validateConnectionTypes } from './validation';

/** Prefix used by the backend to distinguish child-workflow inputs from node inputs. */
export const CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX = 'saved_workflow_input::';

export type CallSavedWorkflowStatus = 'loading' | 'ready' | 'error';

export interface SavedWorkflowDynamicField {
  fieldName: string;
  fieldTemplate: FieldInputTemplate;
  label: string;
  description: string;
  initialValue: unknown;
  settings?: Record<string, unknown>;
}

const getFormElementsInOrder = (form: WorkflowForm): WorkflowFormElement[] => {
  const ordered: WorkflowFormElement[] = [];
  const visited = new Set<string>();

  const visit = (elementId: string): void => {
    if (visited.has(elementId)) {
      return;
    }

    const element = form.elements[elementId];

    if (!element) {
      return;
    }

    visited.add(elementId);
    ordered.push(element);

    if (isFormContainerElement(element)) {
      element.data.children.forEach(visit);
    }
  };

  visit(form.rootElementId);
  return ordered;
};

const getDynamicFieldName = (nodeId: string, fieldName: string): string =>
  `${CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX}${nodeId}::${fieldName}`;

const cloneDynamicFieldTemplate = (
  fieldName: string,
  template: FieldInputTemplate,
  label: string,
  description: string
): FieldInputTemplate => ({
  ...template,
  description,
  input: 'any',
  name: fieldName,
  title: label,
  uiHidden: false,
  uiOrder: null,
});

export const getSavedWorkflowDynamicFields = (
  workflow: ProjectGraphState | undefined,
  templates: InvocationTemplates
): SavedWorkflowDynamicField[] => {
  if (!workflow) {
    return [];
  }

  const dynamicFields: SavedWorkflowDynamicField[] = [];
  const seenFieldNames = new Set<string>();

  for (const element of getFormElementsInOrder(workflow.form)) {
    if (element.type !== 'node-field') {
      continue;
    }

    const { fieldName, nodeId } = element.data.fieldIdentifier;
    const node = workflow.nodes.find((candidate) => candidate.id === nodeId);

    if (!node || !isInvocationNode(node)) {
      continue;
    }

    const field = node.data.inputs[fieldName];
    const fieldTemplate = templates[node.data.type]?.inputs[fieldName];

    if (!field || !fieldTemplate || !isDirectInputField(fieldTemplate)) {
      continue;
    }

    const dynamicFieldName = getDynamicFieldName(nodeId, fieldName);

    if (seenFieldNames.has(dynamicFieldName)) {
      continue;
    }

    seenFieldNames.add(dynamicFieldName);
    const label = field.label || fieldTemplate.title || fieldName;
    const description = getEffectiveWorkflowFieldDescription(field, fieldTemplate);

    dynamicFields.push({
      description,
      fieldName: dynamicFieldName,
      fieldTemplate: cloneDynamicFieldTemplate(dynamicFieldName, fieldTemplate, label, description),
      initialValue: field.value,
      label,
      settings: element.data.settings,
    });
  }

  return dynamicFields;
};

export type CallSavedWorkflowGate = 'loading' | 'required' | 'unavailable';

/** What keeps a Call Saved Workflow node from running before its inputs are judged; null for other nodes. */
export const getCallSavedWorkflowGate = (node: WorkflowInvocationNode): CallSavedWorkflowGate | null => {
  if (node.data.type !== 'call_saved_workflow') {
    return null;
  }

  const workflowId = node.data.inputs.workflow_id?.value;

  if (typeof workflowId !== 'string' || workflowId.trim() === '') {
    return 'required';
  }

  if (node.data.callSavedWorkflowStatus === 'loading' || node.data.callSavedWorkflowStatus === undefined) {
    return 'loading';
  }

  return node.data.callSavedWorkflowStatus === 'error' ? 'unavailable' : null;
};

export const getSelectedSavedWorkflow = <T extends { workflow_id: string }>(
  workflowId: string | null | undefined,
  workflow: T | undefined
): T | undefined => (workflowId && workflow?.workflow_id === workflowId ? workflow : undefined);

export const shouldSyncSavedWorkflowDynamicFields = ({
  workflowId,
  workflow,
}: {
  workflowId: string | null | undefined;
  workflow: ProjectGraphState | undefined;
}): boolean => !workflowId || workflow !== undefined;

/**
 * Edges the next signature cannot take: into an input it lacks, or from a source type it refuses. An edge from a
 * connector with nothing upstream has no type, so it stays while its input does.
 */
export const getSavedWorkflowDynamicEdgeIdsToRemove = (
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  nodeId: string,
  fields: SavedWorkflowDynamicField[],
  templates: InvocationTemplates
): string[] => {
  const nextFieldTemplates = new Map(fields.map((field) => [field.fieldName, field.fieldTemplate]));
  const resolvedEdges = new Map(
    getResolvedWorkflowEdges(document.nodes, document.edges, templates).map((edge) => [edge.id, edge])
  );

  return document.edges.flatMap((edge) => {
    if (
      edge.type !== 'default' ||
      edge.target !== nodeId ||
      !edge.targetHandle.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX)
    ) {
      return [];
    }

    const targetTemplate = nextFieldTemplates.get(edge.targetHandle);

    if (!targetTemplate || targetTemplate.input === 'direct') {
      return [edge.id];
    }

    const resolved = resolvedEdges.get(edge.id);

    if (!resolved) {
      return [];
    }

    const sourceNode = document.nodes.find((node) => node.id === resolved.source);
    const sourceTemplate = sourceNode && isInvocationNode(sourceNode) ? templates[sourceNode.data.type] : undefined;
    const sourceField = sourceTemplate?.outputs[resolved.sourceHandle];

    return sourceField && validateConnectionTypes(sourceField.type, targetTemplate.type) ? [] : [edge.id];
  });
};

const sameFieldType = (left: FieldInputTemplate, right: FieldInputTemplate): boolean =>
  left.type.name === right.type.name &&
  left.type.cardinality === right.type.cardinality &&
  left.type.batch === right.type.batch;

const removeFormElement = (form: WorkflowForm, elementId: string): WorkflowForm => {
  const removed = form.elements[elementId];

  if (!removed || elementId === form.rootElementId) {
    return form;
  }

  const elements = Object.fromEntries(Object.entries(form.elements).filter(([id]) => id !== elementId));

  for (const [id, element] of Object.entries(elements)) {
    if (isFormContainerElement(element) && element.data.children.includes(elementId)) {
      elements[id] = withFormContainerChildren(
        element,
        element.data.children.filter((childId) => childId !== elementId)
      );
    }
  }

  return { ...form, elements };
};

/**
 * A refresh of the same workflow keeps compatible values and label/description overrides. After a switch every field
 * starts from the new workflow's values; only connections carry over, filtered by `edgeIdsToRemove`.
 */
export const syncCallSavedWorkflowFields = (
  document: ProjectGraphState,
  nodeId: string,
  fields: SavedWorkflowDynamicField[],
  edgeIdsToRemove: string[],
  status: CallSavedWorkflowStatus = 'ready'
): ProjectGraphState => {
  const node = document.nodes.find((candidate) => candidate.id === nodeId);

  if (!node || !isInvocationNode(node) || node.data.type !== 'call_saved_workflow') {
    return document;
  }

  const { callSavedWorkflowFieldsFrom, ...data } = node.data;
  const isSwitch = callSavedWorkflowFieldsFrom !== undefined;
  const uniqueFields = fields.filter(
    (field, index) => fields.findIndex((candidate) => candidate.fieldName === field.fieldName) === index
  );
  const nextFieldNames = new Set(uniqueFields.map((field) => field.fieldName));
  const previousTemplates = isSwitch ? {} : (data.dynamicInputTemplates ?? {});
  const nextInputs: typeof data.inputs = {};
  const nextTemplates: NonNullable<typeof data.dynamicInputTemplates> = {};

  for (const [name, instance] of Object.entries(data.inputs)) {
    if (!name.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX)) {
      nextInputs[name] = instance;
    }
  }

  for (const field of uniqueFields) {
    const previous = isSwitch ? undefined : data.inputs[field.fieldName];
    const previousTemplate = previousTemplates[field.fieldName];
    const keepValue =
      previous !== undefined &&
      (!previousTemplate || sameFieldType(previousTemplate, field.fieldTemplate)) &&
      isWorkflowFieldValueValid(field.fieldTemplate, previous.value);
    const labelOverridden =
      previous &&
      (previous.labelOverride === true ||
        (previousTemplate !== undefined && previous.label !== previousTemplate.title));
    const descriptionOverridden =
      previous &&
      (previous.descriptionOverride === true ||
        (previous.descriptionOverride === undefined &&
          (previousTemplate !== undefined
            ? (previous.description ?? '') !== previousTemplate.description
            : (previous.description ?? '') !== '')));
    const label = labelOverridden && previous ? previous.label : field.label;
    const description = descriptionOverridden && previous ? previous.description : field.description;

    nextTemplates[field.fieldName] = field.fieldTemplate;
    nextInputs[field.fieldName] = {
      ...(keepValue ? previous : {}),
      description,
      ...(descriptionOverridden ? { descriptionOverride: true } : {}),
      label,
      ...(labelOverridden ? { labelOverride: true } : {}),
      name: field.fieldName,
      value: keepValue ? previous.value : field.initialValue,
    };
  }

  const nextNode: WorkflowInvocationNode = {
    ...node,
    data: { ...data, callSavedWorkflowStatus: status, dynamicInputTemplates: nextTemplates, inputs: nextInputs },
  };

  const removedEdgeIds = new Set(edgeIdsToRemove);
  const nextForm = Object.values(document.form.elements)
    .filter(
      (element) =>
        element.type === 'node-field' &&
        element.data.fieldIdentifier.nodeId === nodeId &&
        element.data.fieldIdentifier.fieldName.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX) &&
        !nextFieldNames.has(element.data.fieldIdentifier.fieldName)
    )
    .reduce((form, element) => removeFormElement(form, element.id), document.form);

  return {
    ...document,
    edges: document.edges.filter((edge) => !removedEdgeIds.has(edge.id)),
    form: nextForm,
    nodes: document.nodes.map((candidate) => (candidate.id === nodeId ? nextNode : candidate)),
  };
};

/** For a cleared selection, or a newly selected workflow that failed to load. */
export const clearSavedWorkflowDynamicFields = (
  document: ProjectGraphState,
  nodeId: string,
  status: CallSavedWorkflowStatus = 'ready'
): ProjectGraphState => {
  const node = document.nodes.find((candidate) => candidate.id === nodeId);

  if (!node || !isInvocationNode(node) || node.data.type !== 'call_saved_workflow') {
    return document;
  }

  const edgeIds = document.edges
    .filter((edge) => edge.target === nodeId && edge.targetHandle.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX))
    .map((edge) => edge.id);

  return syncCallSavedWorkflowFields(
    {
      ...document,
      nodes: document.nodes.map((candidate) =>
        candidate.id === nodeId && isInvocationNode(candidate)
          ? { ...candidate, data: { ...candidate.data, dynamicInputTemplates: {} } }
          : candidate
      ),
    },
    nodeId,
    [],
    edgeIds,
    status
  );
};

const getSelectedWorkflowId = (node: WorkflowInvocationNode): string => {
  const value = node.data.inputs.workflow_id?.value;

  return typeof value === 'string' ? value : '';
};

/** Keeps the dynamic inputs until the signature arrives; reselecting their workflow first makes them current. */
export const beginCallSavedWorkflowSwitch = (
  document: ProjectGraphState,
  nodeId: string,
  workflowId: string
): ProjectGraphState => {
  const node = document.nodes.find((candidate) => candidate.id === nodeId);

  if (!node || !isInvocationNode(node) || node.data.type !== 'call_saved_workflow') {
    return document;
  }

  const { callSavedWorkflowFieldsFrom, ...data } = node.data;
  const fieldsFrom = callSavedWorkflowFieldsFrom ?? getSelectedWorkflowId(node);
  const nextNode: WorkflowInvocationNode = {
    ...node,
    data: {
      ...data,
      callSavedWorkflowStatus: 'loading',
      ...(fieldsFrom === workflowId ? {} : { callSavedWorkflowFieldsFrom: fieldsFrom }),
    },
  };

  return { ...document, nodes: document.nodes.map((candidate) => (candidate.id === nodeId ? nextNode : candidate)) };
};

export const setCallSavedWorkflowStatus = (
  document: ProjectGraphState,
  nodeId: string,
  status: CallSavedWorkflowStatus
): ProjectGraphState => {
  const node = document.nodes.find((candidate) => candidate.id === nodeId);

  if (!node || !isInvocationNode(node) || node.data.type !== 'call_saved_workflow') {
    return document;
  }

  // A failed load leaves the previous workflow's inputs describing nothing, so they go; the selection's own inputs
  // survive a transient revalidation error.
  if (status === 'error' && node.data.callSavedWorkflowFieldsFrom !== undefined) {
    return clearSavedWorkflowDynamicFields(document, nodeId, 'error');
  }

  if (node.data.callSavedWorkflowStatus === status) {
    return document;
  }

  return {
    ...document,
    nodes: document.nodes.map((candidate) =>
      candidate.id === nodeId && isInvocationNode(candidate)
        ? { ...candidate, data: { ...candidate.data, callSavedWorkflowStatus: status } }
        : candidate
    ),
  };
};
