import type { WorkflowForm, WorkflowFormElement } from './types';

export const collectDescendantIds = (form: WorkflowForm, elementId: string): string[] => {
  const element = form.elements[elementId];

  if (!element || element.type !== 'container') {
    return [elementId];
  }

  return [elementId, ...element.data.children.flatMap((childId) => collectDescendantIds(form, childId))];
};

/** Removes the element and everything inside it; the root and unknown ids stay untouched. */
export const removeFormElement = (form: WorkflowForm, elementId: string): WorkflowForm => {
  if (elementId === form.rootElementId || !form.elements[elementId]) {
    return form;
  }

  const removedIds = new Set(collectDescendantIds(form, elementId));
  const elements: Record<string, WorkflowFormElement> = {};

  for (const [id, element] of Object.entries(form.elements)) {
    if (removedIds.has(id)) {
      continue;
    }

    elements[id] =
      element.type === 'container'
        ? {
            ...element,
            data: { ...element.data, children: element.data.children.filter((childId) => !removedIds.has(childId)) },
          }
        : element;
  }

  return { ...form, elements };
};
