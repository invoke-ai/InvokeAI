import type { GenerationModelCatalogItem } from '@features/generation/core/contracts';
import type { GeneratePresetRecord } from '@features/generation/core/generatePresets';
import type { PromptTemplateSnapshot } from '@features/generation/core/promptTemplates';
import type { GenerateSettings } from '@features/generation/core/types';
import type { TFunction } from 'i18next';

import { resolveGeneratePreset } from '@features/generation/core/generatePresets';
import { getPromptTemplatePatch, sanitizePromptTemplateSnapshot } from '@features/generation/core/promptTemplates';

import { flushGenerateDrafts } from './generateDraftRegistry';
import { commitGenerateChangeWithUndo, type GenerateChangeUi } from './generateUndo';
import { describeModelSwitchChanges } from './modelSelectionNotice';

/**
 * Applies a preset to a project's Generate settings with an Undo, or reports why it cannot; true once applied. The
 * Presets popover and the command palette share it.
 */
export const applyGeneratePreset = ({
  locale,
  models,
  onUndone,
  preset,
  projectId,
  t,
  ui,
}: {
  locale: string | undefined;
  models: readonly GenerationModelCatalogItem[];
  /** Runs after an Undo that restored something, for state the caller keeps beside the settings. */
  onUndone?: () => void;
  preset: GeneratePresetRecord;
  projectId: string;
  t: TFunction;
  ui: GenerateChangeUi;
}): boolean => {
  // Flush so the preset lands on what the user saw, not a debounce behind it.
  flushGenerateDrafts();
  const resolution = resolveGeneratePreset({
    currentValues: ui.settings.readGenerateValues(projectId) ?? {},
    models,
    preset,
  });

  if (resolution.status !== 'ready') {
    ui.notifications.error(
      t(
        resolution.status === 'modelMissing'
          ? 'widgets.generate.presetModelMissing'
          : 'widgets.generate.presetUnreadable'
      ),
      preset.label
    );
    return false;
  }

  commitGenerateChangeWithUndo({
    // What the preset holds that its model cannot use now, told as a switch to that model would tell it.
    message: describeModelSwitchChanges(resolution.result, t, locale).join(' '),
    ...(onUndone ? { onUndone } : {}),
    patch: resolution.patch,
    projectId,
    t,
    title: t('widgets.generate.presetApplied', { name: preset.label }),
    ui,
  });
  return true;
};

/**
 * Chooses a prompt template, or clears it with null, with a prompt-slot Undo. Choosing the template already applied
 * changes nothing that generates, so it only leaves the merged view, silently.
 */
export const applyGeneratePromptTemplate = ({
  projectId,
  t,
  template,
  ui,
  write,
}: {
  projectId: string;
  t: TFunction;
  template: PromptTemplateSnapshot | null;
  ui: GenerateChangeUi;
  /** The form's own commit inside the form; the project's settings otherwise. */
  write?: (patch: Partial<GenerateSettings>) => void;
}): void => {
  const patch = getPromptTemplatePatch(template);
  flushGenerateDrafts();
  const previous = sanitizePromptTemplateSnapshot(ui.settings.readGenerateValues(projectId)?.promptTemplate);

  if (template?.id === previous?.id) {
    (write ?? ((next) => ui.settings.patchGenerateSettings(next, projectId)))(patch);
    return;
  }

  commitGenerateChangeWithUndo({
    patch,
    projectId,
    slot: 'prompt',
    t,
    title: template
      ? t('widgets.generate.promptTemplateApplied', { name: template.name })
      : t('widgets.generate.promptTemplateCleared', { name: previous?.name ?? '' }),
    ui,
    ...(write ? { write } : {}),
  });
};
