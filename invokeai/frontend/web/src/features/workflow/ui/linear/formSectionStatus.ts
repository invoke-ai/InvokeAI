import type { InvocationTemplates, ProjectGraphState, WorkflowFormElement } from '@features/workflow/contracts';
import type { InvocationTemplatesSnapshot } from '@features/workflow/react';

import { isFormContainerElement } from '@features/workflow/contracts';
import { getFormChildren, judgeWorkflowFields, type WorkflowFieldContext } from '@features/workflow/utility';

export const getInvalidNodeFieldElementIds = (
  projectGraph: ProjectGraphState,
  templatesStatus: InvocationTemplatesSnapshot['status'],
  templates: InvocationTemplates,
  context: WorkflowFieldContext
): Set<string> => {
  const invalidElementIds = new Set<string>();

  if (templatesStatus !== 'loaded') {
    return invalidElementIds;
  }

  const judgement = judgeWorkflowFields(projectGraph, templates, context);

  for (const element of Object.values(projectGraph.form.elements)) {
    if (element.type !== 'node-field') {
      continue;
    }

    const { fieldName, nodeId } = element.data.fieldIdentifier;
    const state = judgement.nodes.get(nodeId)?.fields.get(fieldName);

    if (!state || state.issue !== null) {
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
