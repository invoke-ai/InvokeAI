/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop */
import type { GenerateSettings } from '@features/generation/core/types';
import type { ChangeEvent, RefObject } from 'react';

import { Box, Checkbox, HStack, Icon, Input, InputGroup, Popover, Portal, Text } from '@chakra-ui/react';
import {
  getGenerateModelSelectionResult,
  isSupportedGenerateModel,
} from '@features/generation/core/baseGenerationPolicies';
import { GENERATE_TOOL_MODEL_PICK_KEYS, normalizeGenerateSettings } from '@features/generation/core/settings';
import { resolveGenerateWidgetValues } from '@features/generation/settings';
import { Button, IconButton } from '@platform/ui/Button';
import {
  focusListRow,
  ListItem,
  ListItemEditForm,
  ListItemUndo,
  type PendingDeletes,
  usePendingDeleteController,
  usePendingDeletes,
} from '@platform/ui/list/ListItem';
import { ListStack } from '@platform/ui/list/ListStack';
import { PopoverContent, PopoverListHeader, PopoverListSearch, PopoverListTitle } from '@platform/ui/Popover';
import { Scrollable } from '@platform/ui/Scrollable';
import { Tooltip } from '@platform/ui/Tooltip';
import { BookmarkIcon, PlusIcon, SaveIcon, SearchIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import type { GeneratePresetRecord } from './GenerationUiContext';

import { flushGenerateDrafts } from './generateDraftRegistry';
import { getGenerateFormCommitPatch } from './generateFormViewModel';
import { offerGenerateUndo } from './generateUndo';
import { useGenerateValues, useGenerationUi } from './GenerationUiContext';
import { describeModelSwitchChanges } from './modelSelectionNotice';

const POPOVER_POSITIONING = { placement: 'bottom-end' } as const;
const SEARCH_START_ELEMENT = <Icon as={SearchIcon} boxSize="3" color="fg.subtle" />;
const PRESET_ICON = <Icon as={BookmarkIcon} boxSize="3.5" color="fg.subtle" flexShrink={0} />;
const LIST_CONTENT_PROPS = { p: '1' } as const;
/** Below this many presets, a search box is more furniture than help. */
const SEARCH_VISIBLE_MIN_PRESETS = 6;

/** The preset edited in place of its row; null while a new one is composed from the current settings. */
type PresetEditorSubject = { preset: GeneratePresetRecord | null };

/** What "include prompts" covers: the prompt text and the template applied to it, with their panel arrangement. */
const PRESET_PROMPT_KEYS = [
  'negativePrompt',
  'negativePromptEnabled',
  'negativePromptHeightPx',
  'positivePrompt',
  'positivePromptHeightPx',
  'promptTemplate',
  'promptTemplateViewMode',
] as const satisfies readonly (keyof GenerateSettings)[];

/** Settings newer than some saved presets: a preset without one keeps the current value instead of the default. */
const PRESET_NEWER_KEYS = ['dynamicPromptsEnabled'] as const satisfies readonly (keyof GenerateSettings)[];

/**
 * A preset's settings; one saved without prompts keeps the current prompts, one saved before a newer setting keeps the
 * current value of it, and everything else comes from the preset.
 */
const getPresetSettings = (current: object, preset: GeneratePresetRecord): GenerateSettings | null => {
  const currentValues = current as Record<string, unknown>;

  return normalizeGenerateSettings({
    ...Object.fromEntries([...PRESET_PROMPT_KEYS, ...PRESET_NEWER_KEYS].map((key) => [key, currentValues[key]])),
    ...preset.values,
  });
};

/** The keys a preset leaves as they are: the prompts when saved without them, and settings newer than it. */
const getPresetKeptKeys = (preset: GeneratePresetRecord): readonly string[] => [
  ...('positivePrompt' in preset.values ? [] : PRESET_PROMPT_KEYS),
  ...PRESET_NEWER_KEYS.filter((key) => !(key in preset.values)),
];

/** Ignore presentation and non-applied keys, including seed unless its mode is fixed, and the keys a preset keeps. */
const getPresetComparisonKey = (settings: GenerateSettings, keptKeys: readonly string[] = []): string => {
  const comparable: Record<string, unknown> = { ...settings };

  delete comparable.batchCount;

  for (const key of GENERATE_TOOL_MODEL_PICK_KEYS) {
    delete comparable[key];
  }

  delete comparable.negativePromptHeightPx;
  delete comparable.positivePromptHeightPx;
  delete comparable.promptTemplateViewMode;

  if (settings.seedMode !== 'fixed') {
    delete comparable.seed;
  }

  for (const key of keptKeys) {
    delete comparable[key];
  }

  return JSON.stringify(comparable);
};

/**
 * A preset's comparison key, read once per preset: it leaves out the keys the preset keeps (prompts it was saved
 * without, settings newer than it), which match whatever is current. Placeholder prompts let it normalize on its own.
 */
const getStoredPresetKey = (preset: GeneratePresetRecord): { key: string; keptKeys: readonly string[] } | null => {
  const withoutPrompts = !('positivePrompt' in preset.values);
  const keptKeys = getPresetKeptKeys(preset);
  const settings = normalizeGenerateSettings(
    withoutPrompts ? { negativePrompt: '', positivePrompt: '', ...preset.values } : preset.values
  );

  return settings ? { key: getPresetComparisonKey(settings, keptKeys), keptKeys } : null;
};

/** What a preset stores of `settings`: without the prompts unless `includePrompts`. */
const getPresetValues = (settings: GenerateSettings, includePrompts: boolean): Record<string, unknown> => {
  const values: Record<string, unknown> = { ...settings };

  if (!includePrompts) {
    for (const key of PRESET_PROMPT_KEYS) {
      delete values[key];
    }
  }

  return values;
};

/** Puts the caret in the form's name field as it opens. */
const focusOnMount = (element: HTMLElement | null) => element?.focus();

/** In place of a preset's row, its name; at the top of the list, a new preset's name and whether it keeps the prompts. */
const PresetForm = ({
  includePrompts: initialIncludePrompts,
  preset,
  onCancel,
  onSubmit,
}: {
  includePrompts: boolean;
  preset: GeneratePresetRecord | null;
  onCancel: () => void;
  onSubmit: (label: string, includePrompts: boolean) => void;
}) => {
  const { t } = useTranslation();
  const [label, setLabel] = useState(preset?.label ?? '');
  const [includePrompts, setIncludePrompts] = useState(initialIncludePrompts);
  const handleSubmit = useCallback(() => {
    if (label.trim()) {
      onSubmit(label.trim(), includePrompts);
    }
  }, [includePrompts, label, onSubmit]);
  const handleLabelChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => setLabel(event.currentTarget.value),
    []
  );
  const handleIncludePromptsChange = useCallback(
    (event: { checked: boolean | 'indeterminate' }) => setIncludePrompts(event.checked === true),
    []
  );

  // Only a new preset chooses whether to keep the prompts; a rename leaves what it saved.
  const includePromptsField = useMemo(
    () =>
      preset ? null : (
        <Checkbox.Root checked={includePrompts} ps="1" size="sm" onCheckedChange={handleIncludePromptsChange}>
          <Checkbox.HiddenInput />
          <Checkbox.Control>
            <Checkbox.Indicator />
          </Checkbox.Control>
          <Checkbox.Label>{t('widgets.generate.presetIncludePrompts')}</Checkbox.Label>
        </Checkbox.Root>
      ),
    [handleIncludePromptsChange, includePrompts, preset, t]
  );

  return (
    <ListItemEditForm
      below={includePromptsField}
      isSubmitDisabled={!label.trim()}
      label={preset ? `${t('common.edit')}: ${preset.label}` : t('widgets.generate.savePresetTitle')}
      layout="inline"
      submitLabel={preset ? t('common.save') : t('widgets.generate.savePresetAction')}
      onCancel={onCancel}
      onSubmit={handleSubmit}
    >
      <Input
        ref={focusOnMount}
        aria-label={t('widgets.generate.presetName')}
        autoComplete="off"
        placeholder={t('widgets.generate.presetName')}
        flex="1"
        minW="0"
        size="sm"
        value={label}
        onChange={handleLabelChange}
      />
    </ListItemEditForm>
  );
};

const getPresetKey = (preset: GeneratePresetRecord) => preset.id;

/** The presets as rows, edited in place; a delete waits out its Undo row, open or closed. */
const PresetList = ({
  activePresetId,
  canUpdate,
  deletes,
  editor,
  includePrompts,
  listRef,
  presets,
  onApply,
  onCancelEdit,
  onEdit,
  onSubmitEdit,
  onUpdate,
}: {
  activePresetId: string | null;
  canUpdate: boolean;
  deletes: PendingDeletes<GeneratePresetRecord>;
  editor: PresetEditorSubject | null;
  includePrompts: boolean;
  listRef: RefObject<HTMLDivElement | null>;
  presets: readonly GeneratePresetRecord[];
  onApply: (preset: GeneratePresetRecord) => void;
  onCancelEdit: () => void;
  onEdit: (preset: GeneratePresetRecord) => void;
  onSubmitEdit: (label: string, includePrompts: boolean) => void;
  onUpdate: (preset: GeneratePresetRecord) => void;
}) => {
  const { t } = useTranslation();
  const formFor = (preset: GeneratePresetRecord | null) => (
    <PresetForm
      key={preset?.id ?? 'new'}
      includePrompts={includePrompts}
      preset={preset}
      onCancel={onCancelEdit}
      onSubmit={onSubmitEdit}
    />
  );

  return (
    <Scrollable contentProps={LIST_CONTENT_PROPS} maxH="16rem">
      <Box ref={listRef}>
        <ListStack label={t('widgets.generate.presets')}>
          {editor?.preset === null ? formFor(null) : null}
          {presets.map((preset) => {
            if (editor?.preset?.id === preset.id) {
              return formFor(preset);
            }

            const status = deletes.status(preset.id);

            return status ? (
              <ListItemUndo
                key={preset.id}
                deletes={deletes}
                density="compact"
                itemKey={preset.id}
                leading={PRESET_ICON}
                title={preset.label}
              />
            ) : (
              <ListItem
                key={preset.id}
                density="compact"
                extraActions={[
                  {
                    disabled: !canUpdate,
                    icon: SaveIcon,
                    label: t('widgets.generate.updatePresetFromCurrent'),
                    onSelect: () => onUpdate(preset),
                    value: 'update',
                  },
                ]}
                isActive={preset.id === activePresetId}
                itemKey={preset.id}
                leading={PRESET_ICON}
                marksActive
                title={preset.label}
                onDelete={(row) => deletes.remove(preset, row)}
                onEdit={() => onEdit(preset)}
                onPress={() => onApply(preset)}
              />
            );
          })}
        </ListStack>
      </Box>
    </Scrollable>
  );
};

/** Catalog changes use the same resolve/patch path as model selection. */
export const GeneratePresetsPopover = () => {
  const { i18n, t } = useTranslation();
  const ui = useGenerationUi();
  const [isOpen, setIsOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const listRef = useRef<HTMLDivElement>(null);
  const saveButtonRef = useRef<HTMLButtonElement>(null);
  const [editor, setEditor] = useState<PresetEditorSubject | null>(null);
  // Outlives the popover, so a delete keeps its Undo window through a close or a search with no matches.
  const deleteController = usePendingDeleteController({ getKey: getPresetKey });
  const removePreset = useCallback((preset: GeneratePresetRecord) => ui.presets.remove(preset.id), [ui.presets]);
  // The active preset is derived from the settings, which a delete leaves alone: Undo brings it back as active.
  const deletes = usePendingDeletes(deleteController, { commit: removePreset });
  // Tooltip and Popover must share the trigger ID to preserve anchoring.
  const triggerId = useId();
  const triggerIds = useMemo(() => ({ trigger: triggerId }), [triggerId]);

  const models = ui.models.catalog;
  const projectId = ui.project.activeProjectId;
  const presets = ui.presets.presets;
  const supportedModels = useMemo(() => models.filter(isSupportedGenerateModel), [models]);
  const generateValues = useGenerateValues();
  const settings = useMemo(() => normalizeGenerateSettings(generateValues), [generateValues]);
  const canSave = supportedModels.some((model) => model.key === settings?.modelKey);

  const filteredPresets = useMemo(() => {
    const term = searchTerm.trim().toLowerCase();

    return term ? presets.filter((preset) => preset.label.toLowerCase().includes(term)) : presets;
  }, [presets, searchTerm]);

  // Serialized equality requires canonical key order. Presets normalize once per catalog change, not per edit.
  const presetKeys = useMemo(() => presets.map(getStoredPresetKey), [presets]);
  const activePreset = useMemo(() => {
    if (!settings) {
      return null;
    }

    // Presets keep only a few distinct sets of keys, so the current settings are keyed once per set.
    const currentKeys = new Map<string, string>();
    const getCurrentKey = (keptKeys: readonly string[]) => {
      const signature = keptKeys.join();
      const known = currentKeys.get(signature);

      if (known !== undefined) {
        return known;
      }

      const key = getPresetComparisonKey(settings, keptKeys);

      currentKeys.set(signature, key);
      return key;
    };
    const index = presetKeys.findIndex((stored) => stored !== null && stored.key === getCurrentKey(stored.keptKeys));

    return index >= 0 ? (presets[index] ?? null) : null;
  }, [presetKeys, presets, settings]);

  // The preset last applied or saved in this project; Update overwrites it once the settings stop matching it. An
  // apply's Undo puts back the one loaded before it.
  const [loaded, setLoaded] = useState<{ presetId: string; projectId: typeof projectId } | null>(null);
  const loadedIndex = loaded?.projectId === projectId ? presets.findIndex((p) => p.id === loaded.presetId) : -1;
  const loadedPreset = presets[loadedIndex] ?? null;
  const loadedKey = presetKeys[loadedIndex];
  const currentLoadedKey = settings && loadedKey ? getPresetComparisonKey(settings, loadedKey.keptKeys) : null;
  // A pending delete would take the updated preset with it.
  const isLoadedPresetDeleting = loadedPreset !== null && deletes.status(loadedPreset.id) !== null;
  const canUpdate =
    canSave && !isLoadedPresetDeleting && currentLoadedKey !== null && currentLoadedKey !== loadedKey?.key;

  const handleOpenChange = useCallback((event: { open: boolean }) => {
    setIsOpen(event.open);

    if (!event.open) {
      setSearchTerm('');
      setEditor(null);
    }
  }, []);
  const handleSearchChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => setSearchTerm(event.currentTarget.value),
    []
  );

  const applyPreset = useCallback(
    (record: GeneratePresetRecord) => {
      // Flush so Undo restores what the user saw, not a debounce behind it.
      flushGenerateDrafts();
      const before = ui.generateValues.getSnapshot();
      const normalized = getPresetSettings(before, record);

      if (!normalized) {
        ui.notifications.error(t('widgets.generate.presetUnreadable'), record.label);
        return;
      }

      const model = supportedModels.find((candidate) => candidate.key === normalized.modelKey);

      if (!model) {
        ui.notifications.error(t('widgets.generate.presetModelMissing'), record.label);
        return;
      }

      const result = getGenerateModelSelectionResult({ currentValues: normalized, model, models });
      const resolved = resolveGenerateWidgetValues({ models, storedValues: { ...result.settings, model } });

      if (!resolved) {
        ui.notifications.error(t('widgets.generate.presetUnreadable'), record.label);
        return;
      }

      const patch = getGenerateFormCommitPatch(resolved.values);
      // What the preset holds that its model cannot use now, told as a switch to that model would tell it.
      const message = describeModelSwitchChanges(result, t, i18n.resolvedLanguage).join(' ');

      ui.settings.patchGenerateSettings(patch, projectId);
      offerGenerateUndo({
        after: { ...before, ...patch },
        before,
        message,
        // Only while this apply's preset is still the target; a Save since keeps its own.
        onUndone: () =>
          setLoaded((current) =>
            current?.presetId === record.id && current.projectId === projectId ? loaded : current
          ),
        projectId,
        slot: 'settings',
        t,
        title: t('widgets.generate.presetApplied', { name: record.label }),
        ui,
      });
      setLoaded({ presetId: record.id, projectId });
      setIsOpen(false);
    },
    [i18n.resolvedLanguage, loaded, models, projectId, supportedModels, t, ui]
  );

  const openNewPreset = useCallback(() => setEditor({ preset: null }), []);
  const openEditor = useCallback((preset: GeneratePresetRecord) => setEditor({ preset }), []);
  /** Back to the rows, focus on the one the form was for, else on Save preset: the row mounts in the same commit. */
  const closeEditor = useCallback((presetId: string | null) => {
    flushSync(() => setEditor(null));

    if (presetId === null || !focusListRow(listRef.current, presetId)) {
      saveButtonRef.current?.focus();
    }
  }, []);
  const cancelEditor = useCallback(() => closeEditor(editor?.preset?.id ?? null), [closeEditor, editor]);
  const submitEditor = useCallback(
    (label: string, includePrompts: boolean) => {
      if (editor?.preset) {
        ui.presets.rename(editor.preset.id, label);
        closeEditor(editor.preset.id);
        return;
      }

      // Flush so the snapshot carries what the user sees, not a debounce behind it.
      flushGenerateDrafts();
      const snapshot = normalizeGenerateSettings(ui.generateValues.getSnapshot());

      if (!snapshot) {
        return;
      }

      const saved = ui.presets.save(label, getPresetValues(snapshot, includePrompts));

      setLoaded({ presetId: saved.id, projectId });

      if (includePrompts !== ui.presets.includePrompts) {
        ui.presets.setIncludePrompts(includePrompts);
      }

      closeEditor(saved.id);
    },
    [closeEditor, editor, projectId, ui.generateValues, ui.presets]
  );

  // Keeps the preset's choice about prompts, with an Undo.
  const updatePreset = useCallback(
    (preset: GeneratePresetRecord) => {
      flushGenerateDrafts();
      const snapshot = normalizeGenerateSettings(ui.generateValues.getSnapshot());

      if (!snapshot) {
        return;
      }

      const { id, label, values: previous } = preset;
      const { update } = ui.presets;

      update(id, getPresetValues(snapshot, 'positivePrompt' in previous));
      ui.notifications.undoable(t('widgets.generate.presetUpdated', { name: label }), {
        onUndo: () => update(id, previous),
        // A later update's Undo withdraws this one, which would discard it.
        supersedes: `generate-preset-update:${id}`,
      });
    },
    [t, ui.generateValues, ui.notifications, ui.presets]
  );
  const updateLoadedPreset = useCallback(() => {
    if (loadedPreset) {
      updatePreset(loadedPreset);
    }
  }, [loadedPreset, updatePreset]);
  const updateLabel = loadedPreset
    ? t('widgets.generate.updatePresetNamed', { name: loadedPreset.label })
    : t('widgets.generate.updatePreset');

  const presetsLabel = t('widgets.generate.presets');
  // Tooltip and accessible name carry the visible preset label (label-in-name).
  const triggerLabel = activePreset ? `${presetsLabel} · ${activePreset.label}` : presetsLabel;

  return (
    <Popover.Root
      ids={triggerIds}
      lazyMount
      open={isOpen}
      positioning={POPOVER_POSITIONING}
      unmountOnExit
      onOpenChange={handleOpenChange}
    >
      <Tooltip content={triggerLabel} ids={triggerIds}>
        <Popover.Trigger asChild>
          <IconButton
            aria-label={triggerLabel}
            color="fg.muted"
            px={activePreset ? '1' : '0'}
            size="sm"
            variant="ghost"
            w={activePreset ? 'auto' : '6'}
          >
            <Icon as={BookmarkIcon} boxSize="3.5" />
            {activePreset ? (
              <Text as="span" fontSize="xs" maxW="8rem" truncate>
                {activePreset.label}
              </Text>
            ) : null}
          </IconButton>
        </Popover.Trigger>
      </Tooltip>
      <Portal>
        <Popover.Positioner>
          <PopoverContent w="22rem">
            <Popover.Body p="0">
              <PopoverListHeader>
                <PopoverListTitle label={presetsLabel}>
                  <HStack gap="0.5">
                    <Tooltip content={updateLabel}>
                      <IconButton
                        aria-label={updateLabel}
                        disabled={!canUpdate}
                        size="sm"
                        variant="ghost"
                        onClick={updateLoadedPreset}
                      >
                        <SaveIcon />
                      </IconButton>
                    </Tooltip>
                    <Button ref={saveButtonRef} disabled={!canSave} size="sm" variant="ghost" onClick={openNewPreset}>
                      <PlusIcon />
                      {t('widgets.generate.savePresetTitle')}
                    </Button>
                  </HStack>
                </PopoverListTitle>
                {presets.length >= SEARCH_VISIBLE_MIN_PRESETS ? (
                  <PopoverListSearch>
                    <InputGroup startElement={SEARCH_START_ELEMENT}>
                      <Input
                        aria-label={t('widgets.generate.searchPresets')}
                        placeholder={t('widgets.generate.searchPresets')}
                        value={searchTerm}
                        onChange={handleSearchChange}
                      />
                    </InputGroup>
                  </PopoverListSearch>
                ) : null}
              </PopoverListHeader>
              {presets.length === 0 && editor === null ? (
                <Text color="fg.subtle" fontSize="md" p="3">
                  {t('widgets.generate.presetsEmpty')}
                </Text>
              ) : filteredPresets.length === 0 && editor?.preset !== null ? (
                <Text color="fg.subtle" fontSize="md" p="3">
                  {t('widgets.generate.presetsNoMatches')}
                </Text>
              ) : (
                <PresetList
                  activePresetId={activePreset?.id ?? null}
                  canUpdate={canSave}
                  deletes={deletes}
                  editor={editor}
                  includePrompts={ui.presets.includePrompts}
                  listRef={listRef}
                  presets={filteredPresets}
                  onApply={applyPreset}
                  onCancelEdit={cancelEditor}
                  onEdit={openEditor}
                  onSubmitEdit={submitEditor}
                  onUpdate={updatePreset}
                />
              )}
            </Popover.Body>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
