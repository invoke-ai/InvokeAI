import type { ListRowProps } from '@platform/ui/list/List';
import type { ListSection } from '@platform/ui/list/listRows';
import type { SettingLayer } from '@platform/ui/settings/contracts';
import type { HotkeyCategory, HotkeyDefinition } from '@workbench/hotkeys';
import type { KeyboardLayout } from '@workbench/hotkeys/physical';

import { HStack, Icon, Input, InputGroup, Kbd, Stack, Text } from '@chakra-ui/react';
import { Button, IconButton } from '@platform/ui';
import { EmptyState } from '@platform/ui/EmptyState';
import { List } from '@platform/ui/list/List';
import { listRowsFromSections } from '@platform/ui/list/listRows';
import { SettingLayerIndicator } from '@platform/ui/settings/SettingLayerIndicator';
import {
  firstPartyHotkeyCatalog,
  formatHotkeyForPlatform,
  mergeHotkeyCatalog,
  useExtensionHotkeyDefinitions,
} from '@workbench/hotkeys';
import { canScopesOverlap } from '@workbench/hotkeys/hotkeyPlan';
import { ShortcutKeyGlyph } from '@workbench/hotkeys/keyGlyphs';
import { profileShortcut, recordPhysicalShortcut, shortcutIdentity } from '@workbench/hotkeys/physical';
import { decodeShortcut, encodeShortcut } from '@workbench/hotkeys/shortcutCodec';
import { patchWorkbenchPreferences, useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { CheckIcon, PlusIcon, RotateCcwIcon, SearchIcon, Trash2Icon, XIcon } from 'lucide-react';
import { Fragment, useCallback, useDeferredValue, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { HotkeyLayoutSelector } from './HotkeyLayoutSelector';

type HotkeyConflict = { hotkey: HotkeyDefinition; title: string };

/** A rebound hotkey; its row's own reset button changes it back, so the dot only marks it. */
const CHANGED_LAYER: SettingLayer = { state: 'default' };

/** The scope a binding answers in, named for the shadowing note: a widget's label, or the focused panel. */
const SCOPE_LABEL_KEYS: Record<HotkeyCategory, string> = {
  app: 'hotkeys.scopes.focusedPanel',
  canvas: 'hotkeys.categories.canvas',
  gallery: 'hotkeys.categories.gallery',
  queue: 'hotkeys.categories.queue',
  viewer: 'hotkeys.categories.viewer',
  workflows: 'hotkeys.categories.workflows',
};

interface HotkeyEntry {
  hotkey: HotkeyDefinition;
  effectiveKeys: string[];
  isCustomized: boolean;
}

const CATEGORY_LABEL_KEYS: Record<HotkeyCategory, string> = {
  app: 'hotkeys.categories.app',
  canvas: 'hotkeys.categories.canvas',
  gallery: 'hotkeys.categories.gallery',
  queue: 'hotkeys.categories.queue',
  viewer: 'hotkeys.categories.viewer',
  workflows: 'hotkeys.categories.workflows',
};

const CATEGORY_ORDER: HotkeyCategory[] = ['app', 'canvas', 'workflows', 'viewer', 'gallery', 'queue'];

const SEARCH_START_ELEMENT = <Icon as={SearchIcon} boxSize="3.5" />;
const NO_MATCHES_ICON = <Icon as={SearchIcon} />;

const getEntryKey = (entry: HotkeyEntry): string => entry.hotkey.id;

const nonEmptyKeys = (keys: string[]): string[] => keys.filter(Boolean);

const titleFromId = (id: string): string =>
  id
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replaceAll('.', ' ')
    .split(' ')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');

const getHotkeyTitle = (hotkey: HotkeyDefinition): string => hotkey.title || titleFromId(hotkey.id);

const getScopeRank = (hotkey: HotkeyDefinition): number => {
  if (hotkey.scope.kind === 'instance') {
    return 400;
  }

  if (hotkey.scope.kind === 'widget') {
    return 300;
  }

  if (hotkey.scope.kind === 'focused-region') {
    return 200;
  }

  return 100;
};

/**
 * Same key, narrower scope: while its widget (or panel) has focus, `narrow` takes the key from `broad`. Not a conflict
 * either way, since each still works elsewhere, but worth saying on both rows.
 */
const shadows = (narrow: HotkeyDefinition, broad: HotkeyDefinition): boolean =>
  getScopeRank(narrow) > getScopeRank(broad) &&
  (broad.scope.kind === 'global' || broad.scope.kind === 'focused-region');

const identity = (value: string, layout: KeyboardLayout): string | undefined => {
  const saved = decodeShortcut(value);
  const binding = typeof saved === 'string' ? profileShortcut(saved, layout) : saved;
  return 'code' in binding ? shortcutIdentity(binding) : undefined;
};

const buildConflictMap = (
  catalog: HotkeyDefinition[],
  customHotkeys: Record<string, string[]>,
  layout: KeyboardLayout
): Map<string, HotkeyConflict[]> => {
  const conflicts = new Map<string, HotkeyConflict[]>();

  for (const hotkey of catalog) {
    const effectiveKeys = nonEmptyKeys(customHotkeys[hotkey.id] ?? hotkey.defaultKeys);

    for (const key of effectiveKeys) {
      const physical = identity(key, layout);
      if (!physical) {
        continue;
      }
      const entries = conflicts.get(physical) ?? [];

      entries.push({ hotkey, title: getHotkeyTitle(hotkey) });
      conflicts.set(physical, entries);
    }
  }

  return conflicts;
};

const isHotkeyCustomized = (hotkey: HotkeyDefinition, customHotkeys: Record<string, string[]>): boolean =>
  Object.prototype.hasOwnProperty.call(customHotkeys, hotkey.id);

const buildSections = ({
  catalog,
  customHotkeys,
  searchTerm,
  t,
}: {
  catalog: HotkeyDefinition[];
  customHotkeys: Record<string, string[]>;
  searchTerm: string;
  t: (key: string) => string;
}): ListSection<HotkeyEntry>[] => {
  const needle = searchTerm.trim().toLowerCase();
  const sections: ListSection<HotkeyEntry>[] = [];

  for (const category of CATEGORY_ORDER) {
    const hotkeys = catalog
      .filter((hotkey) => hotkey.category === category)
      .filter((hotkey) => {
        if (!needle) {
          return true;
        }

        const haystack = [
          getHotkeyTitle(hotkey),
          hotkey.description,
          hotkey.id,
          hotkey.defaultKeys.map((key) => formatHotkeyForPlatform(key).join('+')).join(' '),
          customHotkeys[hotkey.id]?.map((key) => formatHotkeyForPlatform(key).join('+')).join(' '),
        ]
          .filter(Boolean)
          .join(' ')
          .toLowerCase();

        return haystack.includes(needle);
      });

    sections.push({
      items: hotkeys.map((hotkey) => ({
        effectiveKeys: nonEmptyKeys(customHotkeys[hotkey.id] ?? hotkey.defaultKeys),
        hotkey,
        isCustomized: isHotkeyCustomized(hotkey, customHotkeys),
      })),
      key: category,
      label: t(CATEGORY_LABEL_KEYS[category]),
    });
  }

  return sections;
};

export const HotkeysSettingsSection = () => {
  const { t } = useTranslation();
  const customHotkeys = useWorkbenchPreferenceSelector((preferences) => preferences.customHotkeys);
  const layout = useWorkbenchPreferenceSelector((preferences) => preferences.hotkeyLayout ?? 'us');
  const extensionHotkeys = useExtensionHotkeyDefinitions();
  const [searchTerm, setSearchTerm] = useState('');
  const deferredSearchTerm = useDeferredValue(searchTerm);
  const definitions = useMemo(() => mergeHotkeyCatalog(firstPartyHotkeyCatalog, extensionHotkeys), [extensionHotkeys]);
  const catalog = useMemo(
    () =>
      definitions.map((definition) => ({
        ...definition,
        defaultKeys: definition.defaultKeys.map((key) => encodeShortcut(profileShortcut(key, layout))),
      })),
    [definitions, layout]
  );
  const rows = useMemo(
    () =>
      listRowsFromSections(buildSections({ catalog, customHotkeys, searchTerm: deferredSearchTerm, t }), getEntryKey),
    [catalog, customHotkeys, deferredSearchTerm, t]
  );
  const conflictMap = useMemo(() => buildConflictMap(catalog, customHotkeys, layout), [catalog, customHotkeys, layout]);
  const modifiedCount = Object.keys(customHotkeys).length;

  const saveHotkey = useCallback(
    (hotkeyId: string, keys: string[]) => {
      void patchWorkbenchPreferences({ customHotkeys: { ...customHotkeys, [hotkeyId]: nonEmptyKeys(keys) } });
    },
    [customHotkeys]
  );

  const resetHotkey = useCallback(
    (hotkeyId: string) => {
      const next = { ...customHotkeys };

      delete next[hotkeyId];
      void patchWorkbenchPreferences({ customHotkeys: next });
    },
    [customHotkeys]
  );

  const resetAll = useCallback(() => {
    void patchWorkbenchPreferences({ customHotkeys: {} });
  }, []);
  const resetAllButton = useMemo(
    () => (
      <Button disabled={modifiedCount === 0} size="md" flexShrink="0" variant="outline" onClick={resetAll}>
        <RotateCcwIcon />
        {t('hotkeys.resetAll')}
      </Button>
    ),
    [modifiedCount, resetAll, t]
  );
  const handleSearchChange = useCallback((event: { currentTarget: { value: string } }) => {
    setSearchTerm(event.currentTarget.value);
  }, []);

  const emptyState = useMemo(() => <EmptyState icon={NO_MATCHES_ICON} title={t('hotkeys.noMatches')} />, [t]);
  const renderItem = useCallback(
    (entry: HotkeyEntry, rowProps: ListRowProps) => (
      <HotkeyListRow
        key={entry.effectiveKeys.join('\n')}
        conflictMap={conflictMap}
        effectiveKeys={entry.effectiveKeys}
        hotkey={entry.hotkey}
        isCustomized={entry.isCustomized}
        layout={layout}
        positionInSet={rowProps.positionInSet}
        setSize={rowProps.setSize}
        onReset={resetHotkey}
        onSave={saveHotkey}
      />
    ),
    [conflictMap, layout, resetHotkey, saveHotkey]
  );

  return (
    <Stack h="full" minH="0">
      <HStack align="start" justify="space-between" flexWrap="wrap" gap="3">
        <Stack gap="0.5" flex="1 1 20rem" minW="0">
          <Text color="fg" fontSize="lg" fontWeight="600">
            {t('hotkeys.title')}
          </Text>
          <Text color="fg.muted" fontSize="md">
            {t('hotkeys.description')}
          </Text>
        </Stack>
        <HStack ms="auto" minW="0" maxW="full">
          <HotkeyLayoutSelector catalog={definitions} trailingAction={resetAllButton} />
        </HStack>
      </HStack>

      <InputGroup startElement={SEARCH_START_ELEMENT}>
        <Input
          aria-label={t('hotkeys.searchPlaceholder')}
          placeholder={t('hotkeys.searchPlaceholder')}
          value={searchTerm}
          onChange={handleSearchChange}
        />
      </InputGroup>

      <List
        density="comfortable"
        dividers
        emptyState={emptyState}
        estimatedRowHeight={64}
        label={t('hotkeys.bindings')}
        renderItem={renderItem}
        rowHeight="measured"
        rows={rows}
        // The Settings dialog body paints bg.subtle; pinned category headers must match it.
        surface="bg.subtle"
      />
    </Stack>
  );
};

const HotkeyListRow = ({
  conflictMap,
  effectiveKeys,
  hotkey,
  isCustomized,
  layout,
  onReset,
  onSave,
  positionInSet,
  setSize,
}: {
  conflictMap: Map<string, HotkeyConflict[]>;
  effectiveKeys: string[];
  hotkey: HotkeyDefinition;
  isCustomized: boolean;
  layout: KeyboardLayout;
  onReset: (hotkeyId: string) => void;
  onSave: (hotkeyId: string, keys: string[]) => void;
  positionInSet: number;
  setSize: number;
}) => {
  const { t } = useTranslation();
  const [draftKeys, setDraftKeys] = useState(effectiveKeys);
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const isEditing = editingIndex !== null;
  const isDirty = draftKeys.join('\n') !== effectiveKeys.join('\n');
  const identities = draftKeys.map((key) => identity(key, layout));
  const inactive = draftKeys.some((key, index) => Boolean(key) && identities[index] === undefined);
  const inactiveConflict = draftKeys.some((key) => {
    const saved = decodeShortcut(key);
    return typeof saved !== 'string' && 'legacy' in saved && saved.reason === 'conflict';
  });
  const comparableIdentities = identities.filter((key) => key !== undefined);
  const hasDuplicate = new Set(comparableIdentities).size !== comparableIdentities.length;
  const matchesByKey = identities.map((key) =>
    key ? (conflictMap.get(key) ?? []).filter((entry) => entry.hotkey.id !== hotkey.id) : []
  );
  const sameKey = matchesByKey.flat();
  const conflict = sameKey.find((entry) => canScopesOverlap(hotkey, entry.hotkey));
  const shadowed = sameKey.find((entry) => shadows(hotkey, entry.hotkey));
  const shadowedBy = sameKey.find((entry) => shadows(entry.hotkey, hotkey));
  const canSave = !hasDuplicate && !conflict && (isDirty || isEditing);
  const defaultIdentities = hotkey.defaultKeys.map((key) => identity(key, layout));
  const isModified =
    effectiveKeys.length !== defaultIdentities.length ||
    effectiveKeys.some((key) => !defaultIdentities.includes(identity(key, layout)));

  const updateDraftKey = useCallback((index: number, key: string) => {
    setDraftKeys((current) => current.map((candidate, candidateIndex) => (candidateIndex === index ? key : candidate)));
  }, []);

  const deleteDraftKey = useCallback((index: number) => {
    setDraftKeys((current) => current.filter((_key, candidateIndex) => candidateIndex !== index));
    setEditingIndex(null);
  }, []);

  const addDraftKey = useCallback(() => {
    setDraftKeys((current) => [...current, '']);
    setEditingIndex(draftKeys.length);
  }, [draftKeys.length]);

  const cancelEdit = useCallback(() => {
    setDraftKeys(effectiveKeys);
    setEditingIndex(null);
  }, [effectiveKeys]);

  const saveEdit = useCallback(() => {
    if (!canSave) {
      return;
    }

    onSave(hotkey.id, draftKeys);
    setEditingIndex(null);
  }, [canSave, draftKeys, hotkey.id, onSave]);

  const disableHotkey = useCallback(() => {
    onSave(hotkey.id, []);
    setEditingIndex(null);
  }, [hotkey.id, onSave]);
  const resetThisHotkey = useCallback(() => onReset(hotkey.id), [hotkey.id, onReset]);

  const cancelChipEdit = useCallback(() => setEditingIndex(null), []);

  return (
    // An inline editor, not a ListItem: its controls keep their own tab order inside the list.
    <HStack
      align="flex-start"
      aria-posinset={positionInSet}
      aria-setsize={setSize}
      gap="3"
      px="2"
      py="2"
      role="listitem"
    >
      <Stack flex="1" gap="1" minW="0">
        <HStack gap="2">
          <Text color="fg" fontSize="lg" fontWeight="600" truncate>
            {getHotkeyTitle(hotkey)}
          </Text>
          {isModified ? <SettingLayerIndicator label={getHotkeyTitle(hotkey)} layer={CHANGED_LAYER} /> : null}
        </HStack>
        <Text color="fg.muted" fontSize="xs" truncate>
          {hotkey.description ?? hotkey.id}
        </Text>
        {inactive && (
          <Text color="fg.error" fontSize="xs">
            {t(inactiveConflict ? 'hotkeys.inactiveConflict' : 'hotkeys.inactiveUnmapped')}
          </Text>
        )}
        {conflict ? (
          <Text color="fg.error" fontSize="xs">
            {t('hotkeys.conflictsWith', { title: conflict.title })}
          </Text>
        ) : hasDuplicate ? (
          <Text color="fg.error" fontSize="xs">
            {t('hotkeys.duplicateBinding')}
          </Text>
        ) : shadowed ? (
          <Text color="fg.warning" fontSize="xs">
            {t('hotkeys.shadows', { scope: t(SCOPE_LABEL_KEYS[hotkey.category]), title: shadowed.title })}
          </Text>
        ) : shadowedBy ? (
          <Text color="fg.warning" fontSize="xs">
            {t('hotkeys.shadowedBy', {
              scope: t(SCOPE_LABEL_KEYS[shadowedBy.hotkey.category]),
              title: shadowedBy.title,
            })}
          </Text>
        ) : null}
      </Stack>
      <Stack align="end" gap="1.5" maxW="58%">
        <HStack gap="1.5" justify="end" wrap="wrap">
          {draftKeys.length > 0 ? (
            draftKeys.map((key, index) => (
              <HotkeyChipItem
                key={`${index}:${key}`}
                cancelChipEdit={cancelChipEdit}
                deleteDraftKey={deleteDraftKey}
                editingIndex={editingIndex}
                hotkey={key}
                index={index}
                hasIssue={
                  Boolean(key) &&
                  (!identities[index] ||
                    (matchesByKey[index]?.some((entry) => canScopesOverlap(hotkey, entry.hotkey)) ?? false))
                }
                setEditingIndex={setEditingIndex}
                updateDraftKey={updateDraftKey}
              />
            ))
          ) : (
            <Text color="fg.muted" fontSize="xs">
              {t('hotkeys.disabled')}
            </Text>
          )}
          <IconButton aria-label={t('hotkeys.addHotkey')} variant="ghost" onClick={addDraftKey}>
            <PlusIcon />
          </IconButton>
        </HStack>
        <HStack gap="1">
          {isEditing || isDirty ? (
            <>
              <IconButton aria-label={t('hotkeys.cancelEdit')} variant="ghost" onClick={cancelEdit}>
                <XIcon />
              </IconButton>
              <IconButton aria-label={t('hotkeys.saveEdit')} disabled={!canSave} variant="ghost" onClick={saveEdit}>
                <CheckIcon />
              </IconButton>
            </>
          ) : null}
          {effectiveKeys.length > 0 ? (
            <Button variant="ghost" onClick={disableHotkey}>
              {t('hotkeys.disable')}
            </Button>
          ) : null}
          {isCustomized ? (
            <IconButton aria-label={t('hotkeys.resetHotkey')} variant="ghost" onClick={resetThisHotkey}>
              <RotateCcwIcon />
            </IconButton>
          ) : null}
        </HStack>
      </Stack>
    </HStack>
  );
};

const HotkeyChip = ({
  editing,
  hotkey,
  hasIssue,
  onCancel,
  onDelete,
  onEdit,
  onRecord,
}: {
  editing: boolean;
  hotkey: string;
  hasIssue: boolean;
  onCancel: () => void;
  onDelete: () => void;
  onEdit: () => void;
  onRecord: (hotkey: string) => void;
}) => {
  const { t } = useTranslation();
  useEffect(() => {
    if (!editing) {
      return;
    }

    const onKeyDown = (event: KeyboardEvent) => {
      event.preventDefault();
      event.stopPropagation();

      if (event.key === 'Escape') {
        onCancel();
        return;
      }

      const nextHotkey = recordPhysicalShortcut(event);

      if (nextHotkey) {
        onRecord(encodeShortcut(nextHotkey));
        onCancel();
      }
    };
    const blockKeyUp = (event: KeyboardEvent) => {
      event.preventDefault();
      event.stopPropagation();
    };

    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('keyup', blockKeyUp, true);

    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('keyup', blockKeyUp, true);
    };
  }, [editing, onCancel, onRecord]);

  if (editing) {
    return (
      <HStack borderColor="accent.solid" borderWidth="1px" gap="1" px="2" py="1" rounded="md">
        <Text color="accent.solid" fontSize="xs" fontStyle="italic">
          {t('hotkeys.pressKeys')}
        </Text>
        <IconButton
          aria-label={t('hotkeys.deleteHotkey')}
          colorPalette="red"
          size="sm"
          variant="ghost"
          onClick={onDelete}
        >
          <Trash2Icon />
        </IconButton>
      </HStack>
    );
  }

  return (
    <Button
      colorPalette={hasIssue ? 'red' : undefined}
      borderColor={hasIssue ? 'border.error' : undefined}
      type="button"
      onClick={onEdit}
      variant="outline"
    >
      {formatHotkeyForPlatform(hotkey).map((part, index, parts) => (
        <Fragment key={`${part}:${index}`}>
          <Kbd textTransform="lowercase">
            <ShortcutKeyGlyph fallback={part} part={part} />
          </Kbd>
          {index < parts.length - 1 ? (
            <Text color="fg.muted" fontSize="xs">
              +
            </Text>
          ) : null}
        </Fragment>
      ))}
    </Button>
  );
};

const HotkeyChipItem = ({
  cancelChipEdit,
  deleteDraftKey,
  editingIndex,
  hotkey,
  index,
  hasIssue,
  setEditingIndex,
  updateDraftKey,
}: {
  cancelChipEdit: () => void;
  deleteDraftKey: (index: number) => void;
  editingIndex: number | null;
  hotkey: string;
  index: number;
  hasIssue: boolean;
  setEditingIndex: (index: number) => void;
  updateDraftKey: (index: number, key: string) => void;
}) => {
  const handleDelete = useCallback(() => deleteDraftKey(index), [deleteDraftKey, index]);
  const handleEdit = useCallback(() => setEditingIndex(index), [index, setEditingIndex]);
  const handleRecord = useCallback((nextKey: string) => updateDraftKey(index, nextKey), [index, updateDraftKey]);

  return (
    <HotkeyChip
      editing={editingIndex === index}
      hotkey={hotkey}
      hasIssue={hasIssue}
      onCancel={cancelChipEdit}
      onDelete={handleDelete}
      onEdit={handleEdit}
      onRecord={handleRecord}
    />
  );
};
