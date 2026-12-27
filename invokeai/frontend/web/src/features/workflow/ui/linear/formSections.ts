const SECTION_STATE_KEY = 'formSectionsOpen';
// Keep recent workflow preferences without accumulating every retired working-copy ID in a project.
const MAX_WORKFLOW_SECTION_STATES = 64;

const setOwn = <T>(record: Record<string, T>, key: string, value: T): void => {
  Object.defineProperty(record, key, { configurable: true, enumerable: true, value, writable: true });
};

/** Safe lookup against prototype keys (`constructor`, `toString`, `__proto__`) in imported workflow/element IDs. */
export const isFormSectionOpen = (openSections: Readonly<Record<string, boolean>>, sectionId: string): boolean =>
  Object.hasOwn(openSections, sectionId) ? Boolean(openSections[sectionId]) : true;

/** Widget workspace values are personal and project-scoped, unlike the shared authored workflow form. */
export const getFormSectionOpenState = (
  workflowValues: Record<string, unknown> | undefined,
  workflowId: string
): Record<string, boolean> => {
  const all = workflowValues?.[SECTION_STATE_KEY];
  const current = isRecord(all) && Object.hasOwn(all, workflowId) ? all[workflowId] : null;
  if (!isRecord(current)) {
    return {};
  }
  const result: Record<string, boolean> = {};
  for (const [id, value] of Object.entries(current)) {
    if (typeof value === 'boolean') {
      setOwn(result, id, value);
    }
  }
  return result;
};

export const updateFormSectionOpenState = (
  workflowValues: Record<string, unknown> | undefined,
  workflowId: string,
  sectionId: string,
  open: boolean,
  validSectionIds?: ReadonlySet<string>
): Record<string, unknown> => {
  const stored = workflowValues?.[SECTION_STATE_KEY];
  const all = isRecord(stored) ? stored : {};
  const nextAll: Record<string, unknown> = {};
  for (const [id, value] of Object.entries(all)
    .filter(([id]) => id !== workflowId)
    .slice(-(MAX_WORKFLOW_SECTION_STATES - 1))) {
    setOwn(nextAll, id, value);
  }
  const previous = getFormSectionOpenState(workflowValues, workflowId);
  const nextWorkflowState: Record<string, boolean> = {};
  for (const [id, value] of Object.entries(previous)) {
    if (!validSectionIds || validSectionIds.has(id)) {
      setOwn(nextWorkflowState, id, value);
    }
  }
  setOwn(nextWorkflowState, sectionId, open);
  setOwn(nextAll, workflowId, nextWorkflowState);
  return { [SECTION_STATE_KEY]: nextAll };
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value);
