import type { InvocationTemplates, ProjectGraphState, WorkflowFormElement } from '@features/workflow/contracts';
import type { InvocationTemplatesSnapshot } from '@features/workflow/react';

import { isFormContainerElement, isInvocationNode } from '@features/workflow/contracts';
import {
  applyNodeFieldFormSettings,
  getFormChildren,
  getHiDiffusionRatioOrderIssue,
  getNodeFieldFormSettings,
  getResolvedWorkflowEdges,
  getWorkflowFieldInvalidReason,
  isHiDiffusionRatioField,
} from '@features/workflow/utility';

const EMPTY_CONNECTED_FIELDS: ReadonlySet<string> = new Set();

/** Same field/template validation as NodeFieldControl, including connected inputs, authored bounds, and HiDiffusion ratios. */
export const getInvalidNodeFieldElementIds = (
  projectGraph: ProjectGraphState,
  templatesStatus: InvocationTemplatesSnapshot['status'],
  templates: InvocationTemplates
): Set<string> => {
  const invalidElementIds = new Set<string>();
  if (templatesStatus !== 'loaded') {
    return invalidElementIds;
  }

  const nodesById = new Map(projectGraph.nodes.filter(isInvocationNode).map((node) => [node.id, node]));
  const connectedFieldsByNode = new Map<string, Set<string>>();
  for (const edge of getResolvedWorkflowEdges(projectGraph.nodes, projectGraph.edges)) {
    let fields = connectedFieldsByNode.get(edge.target);
    if (!fields) {
      fields = new Set<string>();
      connectedFieldsByNode.set(edge.target, fields);
    }
    fields.add(edge.targetHandle);
  }

  for (const element of Object.values(projectGraph.form.elements)) {
    if (element.type !== 'node-field') {
      continue;
    }

    const { fieldName, nodeId } = element.data.fieldIdentifier;
    const node = nodesById.get(nodeId);
    if (!node) {
      invalidElementIds.add(element.id);
      continue;
    }

    const template = node.data.dynamicInputTemplates?.[fieldName] ?? templates[node.data.type]?.inputs[fieldName];
    if (!template) {
      invalidElementIds.add(element.id);
      continue;
    }

    const connectedFields = connectedFieldsByNode.get(nodeId) ?? EMPTY_CONNECTED_FIELDS;
    const ratioIssue = isHiDiffusionRatioField(fieldName) ? getHiDiffusionRatioOrderIssue(node, connectedFields) : null;
    if (ratioIssue !== null) {
      invalidElementIds.add(element.id);
      continue;
    }

    const effectiveTemplate = applyNodeFieldFormSettings(
      template,
      getNodeFieldFormSettings(element.data.settings, template)
    );
    if (
      getWorkflowFieldInvalidReason({
        isConnected: connectedFields.has(fieldName),
        template: effectiveTemplate,
        value: node.data.inputs[fieldName]?.value,
      }) !== null
    ) {
      invalidElementIds.add(element.id);
    }
  }

  return invalidElementIds;
};

export const sectionHasInvalidField = (
  elements: readonly WorkflowFormElement[],
  projectGraph: ProjectGraphState,
  invalidIds: ReadonlySet<string>,
  visited: Set<string> = new Set()
): boolean =>
  elements.some((element) => {
    if (element.type === 'node-field') {
      return invalidIds.has(element.id);
    }
    if (!isFormContainerElement(element) || visited.has(element.id)) {
      return false;
    }
    visited.add(element.id);
    return sectionHasInvalidField(getFormChildren(projectGraph.form, element.id), projectGraph, invalidIds, visited);
  });
