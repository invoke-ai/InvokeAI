import type { KeyboardLayout } from '@workbench/hotkeys/physical';
import type { HotkeyDefinition } from '@workbench/hotkeys/types';
import type { ComponentProps, ReactNode } from 'react';

import { createListCollection, HStack, Stack, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { Select } from '@platform/ui/Select';
import { Tooltip } from '@platform/ui/Tooltip';
import { getHotkeyPlan } from '@workbench/hotkeys/hotkeyPlan';
import { isKeyboardLayout } from '@workbench/hotkeys/physical';
import { encodeShortcut } from '@workbench/hotkeys/shortcutCodec';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { patchWorkbenchPreferences, useWorkbenchSettingsSelector } from './store';

const HOTKEY_LAYOUTS = {
  us: 'US QWERTY',
  de: 'German QWERTZ',
  fr: 'French AZERTY',
} satisfies Record<KeyboardLayout, string>;

const LAYOUT_OPTIONS = createListCollection({
  items: Object.entries(HOTKEY_LAYOUTS).map(([value, label]) => ({ value, label })),
});
const HIDDEN_TOOLTIP = { display: 'none' } as const;
const LAYOUT_MENU_STYLE = {
  borderColor: 'border.subtle',
  borderWidth: '1px',
  css: {
    '& [role="option"]': { whiteSpace: 'nowrap' },
    '& [role="option"][aria-selected="true"]': { bg: 'bg.muted' },
  },
} as const;
const LAYOUT_MENU_POSITIONING = {
  placement: 'bottom-start',
  boundary: [],
  strategy: 'fixed',
  sameWidth: true,
} satisfies ComponentProps<typeof Select>['positioning'];
const LAYOUT_VALUE_STYLE = { textAlign: 'start' } as const;
const APPLY_HOVER_STYLE = { bg: 'accent.solid/90' } as const;
const APPLY_DISABLED_STYLE = { bg: 'bg.muted', color: 'fg.muted', opacity: 1, transitionProperty: 'none' } as const;

interface Props {
  catalog: readonly HotkeyDefinition[];
  label?: string;
  onConflicts?: () => void;
  trailingAction?: ReactNode;
}

export const HotkeyLayoutSelector = ({ catalog, label, onConflicts, trailingAction }: Props) => {
  const { t } = useTranslation();
  const layoutLabel = label ?? t('hotkeys.defaultLayout');
  const saved = useWorkbenchSettingsSelector((s) => s.preferences.hotkeyLayout ?? 'us');
  const customHotkeys = useWorkbenchSettingsSelector((s) => s.preferences.customHotkeys);
  const ready = useWorkbenchSettingsSelector((s) => s.status === 'ready');
  const [draft, setDraft] = useState<KeyboardLayout>();
  const [isLayoutOpen, setIsLayoutOpen] = useState(false);
  const onLayoutOpenChange = useCallback(({ open }: { open: boolean }) => setIsLayoutOpen(open), []);
  const layout = draft ?? saved;
  const selectedLayout = useMemo(() => [layout], [layout]);
  const plan = useMemo(
    () => getHotkeyPlan({ hotkeyLayout: layout, customHotkeys: customHotkeys ?? {} }, catalog),
    [layout, customHotkeys, catalog]
  );
  const canApply = ready && (plan.needsMigration || layout !== saved);
  const change = useCallback(({ value }: { value: string[] }) => {
    const next = value[0];
    if (isKeyboardLayout(next)) {
      setDraft(next);
    }
  }, []);
  const apply = useCallback(() => {
    const migration = plan.needsMigration
      ? {
          customHotkeys: Object.fromEntries(
            Object.entries(plan.custom).map(([id, entries]) => [id, entries.map(encodeShortcut)])
          ),
        }
      : {};
    void patchWorkbenchPreferences({ hotkeyLayout: layout, ...migration });
    setDraft(undefined);
  }, [layout, plan]);
  return (
    <Stack gap="1" align="start" minW="0" flex={trailingAction ? undefined : '1 1 20rem'}>
      <HStack flexWrap="wrap" gap="1.5">
        <Text textStyle="md" fontWeight="medium">
          {layoutLabel}
        </Text>
        <HStack gap="1.5" minW="0">
          <Tooltip
            content={t(plan.needsMigration ? 'hotkeys.layoutMigration' : 'hotkeys.layoutHint')}
            contentProps={isLayoutOpen ? HIDDEN_TOOLTIP : undefined}
            disabled={isLayoutOpen}
            keepsRootWhenDisabled
          >
            <Select
              aria-label={layoutLabel}
              collection={LAYOUT_OPTIONS}
              contentProps={LAYOUT_MENU_STYLE}
              disabled={!ready}
              fitContent
              itemIndicator={false}
              portalled={false}
              positioning={LAYOUT_MENU_POSITIONING}
              size="md"
              width="9.5rem"
              valueTextProps={LAYOUT_VALUE_STYLE}
              value={selectedLayout}
              onOpenChange={onLayoutOpenChange}
              onValueChange={change}
            />
          </Tooltip>
          <Button
            size="md"
            textStyle="md"
            px="2"
            flexShrink="0"
            variant="solid"
            bg="accent.solid"
            color="accent.contrast"
            _hover={APPLY_HOVER_STYLE}
            _disabled={APPLY_DISABLED_STYLE}
            disabled={!canApply}
            onClick={apply}
          >
            {t('hotkeys.applyLayout')}
          </Button>
          {trailingAction}
        </HStack>
      </HStack>
      {plan.needsMigration && (
        <Text alignSelf="stretch" textAlign={trailingAction ? 'end' : 'start'} textStyle="sm" color="fg.warning">
          {t('hotkeys.layoutMigrationPending')}
        </Text>
      )}
      {plan.conflicts.size > 0 &&
        (onConflicts ? (
          <Button
            variant="plain"
            color="fg.error"
            textStyle="sm"
            whiteSpace="normal"
            height="auto"
            textAlign="start"
            px="0"
            onClick={onConflicts}
          >
            {t('hotkeys.layoutConflict')}
          </Button>
        ) : (
          <Text role="status" alignSelf="stretch" textAlign="end" textStyle="sm" color="fg.error">
            {t('hotkeys.layoutConflict')}
          </Text>
        ))}
    </Stack>
  );
};
