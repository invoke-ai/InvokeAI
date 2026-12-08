import type { GenerateSettings } from '@features/generation/core/types';
import type { TFunction } from 'i18next';

import { getGenerateValuesRevertPatch } from '@features/generation/core/settings';
import { areJsonValuesStructurallyEqual } from '@platform/core/json';

import type { GenerationUiAdapter } from './GenerationUiContext';

import { flushGenerateDrafts } from './generateDraftRegistry';

/**
 * Generate's Undo slots, one pair per project. A newer Undo in a slot withdraws the older, since undoing an older step
 * after a newer one would leave a mix of both. Whole-form changes (a model switch, a preset, Apply model defaults,
 * Reset everything) share one slot; prompt changes that Ctrl+Z in the prompt cannot undo (a template choice, a history
 * entry, a rewrite) share the other.
 */
export const getGenerateSettingsUndoKey = (projectId: string): string => `generate-settings:${projectId}`;
export const getGeneratePromptUndoKey = (projectId: string): string => `generate-prompt:${projectId}`;

/** What a Generate change and its Undo need of the Generation port; the command palette supplies it too. */
export interface GenerateChangeUi {
  notifications: Pick<GenerationUiAdapter['notifications'], 'error' | 'info' | 'undoable'>;
  settings: GenerationUiAdapter['settings'];
}

interface GenerateUndoOffer {
  /** The project's stored values after the change. */
  after: object;
  /** The project's stored values before the change. */
  before: object;
  message?: string;
  projectId: string;
  slot: 'prompt' | 'settings';
  t: TFunction;
  title: string;
  ui: GenerateChangeUi;
  /**
   * The change only makes sense whole (a template merged into the prompt): once any key it set has changed since, the
   * Undo does nothing. Otherwise it puts back the keys still holding what the change wrote and leaves the rest.
   */
  isWhole?: boolean;
  /** Runs after an Undo that restored something, for state the caller keeps beside the settings. */
  onUndone?: () => void;
}

/**
 * The entries of `revertPatch` whose key still holds what the change wrote, so restoring them never discards a later
 * edit; null when the project is gone. Typing still inside a draft's debounce counts as an edit since, so drafts flush
 * before the comparison.
 */
export const readStillAppliedRevert = (
  settings: Pick<GenerationUiAdapter['settings'], 'readGenerateValues'>,
  projectId: string,
  revertPatch: Readonly<Record<string, unknown>>,
  written: object
): [string, unknown][] | null => {
  flushGenerateDrafts();
  const current = settings.readGenerateValues(projectId);
  const writtenValues = written as Readonly<Record<string, unknown>>;

  return current
    ? Object.entries(revertPatch).filter(([key]) => areJsonValuesStructurallyEqual(current[key], writtenValues[key]))
    : null;
};

/**
 * Reports a Generate change that already happened, with an Undo that restores the earlier value of each key the change
 * set. A key edited since keeps the edit, so an Undo never discards later work; with nothing left to restore it says
 * so. No toast when the change set nothing.
 */
export const offerGenerateUndo = ({
  after,
  before,
  isWhole = false,
  message,
  onUndone,
  projectId,
  slot,
  t,
  title,
  ui,
}: GenerateUndoOffer): void => {
  const revertPatch = getGenerateValuesRevertPatch(before, after);

  if (Object.keys(revertPatch).length === 0) {
    return;
  }

  ui.notifications.undoable(title, {
    ...(message ? { message } : {}),
    onUndo: () => {
      const stillApplied = readStillAppliedRevert(ui.settings, projectId, revertPatch, after);

      if (
        stillApplied &&
        stillApplied.length > 0 &&
        (!isWhole || stillApplied.length === Object.keys(revertPatch).length)
      ) {
        ui.settings.patchGenerateSettings(Object.fromEntries(stillApplied), projectId);
        onUndone?.();
      } else {
        ui.notifications.info(t('widgets.generate.undoStale'));
      }
    },
    projectId,
    supersedes: slot === 'prompt' ? getGeneratePromptUndoKey(projectId) : getGenerateSettingsUndoKey(projectId),
  });
};

interface GenerateChangeCommit extends Omit<GenerateUndoOffer, 'after' | 'before' | 'slot'> {
  patch: Partial<GenerateSettings>;
  /** Defaults to the settings slot, where whole-form and setting changes share one Undo. */
  slot?: GenerateUndoOffer['slot'];
  /** Writes the patch; the project's settings by default, the form's own commit inside the form. */
  write?: (patch: Partial<GenerateSettings>) => void;
}

/**
 * Writes a Generate change and offers its Undo. Drafts flush first, so the change lands on what the user sees and
 * the Undo restores exactly that.
 */
export const commitGenerateChangeWithUndo = ({
  patch,
  projectId,
  slot = 'settings',
  ui,
  write = (next) => ui.settings.patchGenerateSettings(next, projectId),
  ...offer
}: GenerateChangeCommit): void => {
  flushGenerateDrafts();
  const before = ui.settings.readGenerateValues(projectId) ?? {};

  write(patch);
  offerGenerateUndo({ ...offer, after: { ...before, ...patch }, before, projectId, slot, ui });
};
