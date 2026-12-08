import type { TFunction } from 'i18next';

import { describe, expect, it, vi } from 'vitest';

import type { GenerateChangeUi } from './generateUndo';

import { applyGeneratePromptTemplate } from './generateCommands';

const template = { id: 'portrait', name: 'Portrait', negativePrompt: '', positivePrompt: 'portrait of {prompt}' };

const fakeUi = () => {
  let values: Record<string, unknown> = { promptTemplate: null, promptTemplateViewMode: true };
  const undoable = vi.fn();
  const ui = {
    notifications: { error: vi.fn(), info: vi.fn(), undoable },
    settings: {
      patchGenerateSettings: (patch: object) => {
        values = { ...values, ...patch };
      },
      readGenerateValues: () => values,
    },
  } as unknown as GenerateChangeUi;

  return { read: () => values, ui, undoable };
};

const t = ((key: string) => key) as TFunction;

describe('applyGeneratePromptTemplate', () => {
  it('offers Undo for choosing or clearing a template, and re-choosing the applied one only leaves the merged view', () => {
    const { read, ui, undoable } = fakeUi();

    applyGeneratePromptTemplate({ projectId: 'p', t, template, ui });
    expect(read()).toMatchObject({ promptTemplate: template, promptTemplateViewMode: false });
    expect(undoable).toHaveBeenLastCalledWith('widgets.generate.promptTemplateApplied', expect.anything());

    ui.settings.patchGenerateSettings({ promptTemplateViewMode: true }, 'p');
    applyGeneratePromptTemplate({ projectId: 'p', t, template, ui });
    expect(read()).toMatchObject({ promptTemplate: template, promptTemplateViewMode: false });
    expect(undoable).toHaveBeenCalledTimes(1);

    applyGeneratePromptTemplate({ projectId: 'p', t, template: null, ui });
    expect(read()).toMatchObject({ promptTemplate: null });
    expect(undoable).toHaveBeenLastCalledWith('widgets.generate.promptTemplateCleared', expect.anything());
  });
});
