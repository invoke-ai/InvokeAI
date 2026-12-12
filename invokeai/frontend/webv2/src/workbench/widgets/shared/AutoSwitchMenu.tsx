import type { SystemStyleObject } from '@chakra-ui/react';
import type { ViewerAutoSwitchMode } from '@workbench/settings/contracts';

import { Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import {
  ActivityIcon,
  CheckIcon,
  CirclePauseIcon,
  GalleryHorizontalEndIcon,
  LocateOffIcon,
  type LucideIcon,
} from 'lucide-react';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

/** The menu's items in display order. */
const AUTO_SWITCH_MODES = ['off', 'progress', 'latest'] as const satisfies readonly ViewerAutoSwitchMode[];

/** `never` while a mode is unlisted, so a new policy mode fails to compile until listed. */
type AutoSwitchMode =
  Exclude<ViewerAutoSwitchMode, (typeof AUTO_SWITCH_MODES)[number]> extends never ? ViewerAutoSwitchMode : never;

/** Both widgets name the modes with the staging bar's keys, so existing translations carry over. */
const MODE_LABEL_KEYS: Record<AutoSwitchMode, string> = {
  latest: 'widgets.canvas.staging.autoSwitchLatest',
  off: 'widgets.canvas.staging.autoSwitchOff',
  progress: 'widgets.canvas.staging.autoSwitchProgress',
};

/** Icons by meaning; Pin is not Off because the filmstrip already marks pinned sessions with it. */
const MODE_ICONS: Record<AutoSwitchMode, LucideIcon> = {
  latest: GalleryHorizontalEndIcon,
  off: LocateOffIcon,
  progress: ActivityIcon,
};

/** Trigger styles per host: a widget header's ghost buttons or a floating toolbar's working size. */
const TRIGGER_CHROME = {
  header: { button: { color: 'fg.muted', size: 'sm' } },
  toolbar: { button: { size: 'md' } },
} as const;

/** A paused trigger names what resumes it: the next Invoke to where this view shows results, or a comparison ending. */
const PAUSED_LABEL_KEYS = {
  canvas: 'widgets.canvas.staging.autoSwitchPausedCanvas',
  compare: 'widgets.canvas.staging.autoSwitchPausedCompare',
  gallery: 'widgets.canvas.staging.autoSwitchPausedGallery',
} as const;

interface AutoSwitchMenuProps {
  value: AutoSwitchMode;
  /** While a pick holds following: what resumes it besides choosing a mode. */
  pausedUntil: keyof typeof PAUSED_LABEL_KEYS | null;
  onChange: (mode: AutoSwitchMode) => void;
  positioning: { placement: 'bottom-end' | 'top-end' };
  /** `full` shows the current mode beside the icon; `compact` is the icon alone, named by its tooltip. */
  density: 'compact' | 'full';
  /** Which neighbouring controls the trigger matches; `toolbar` by default. */
  chrome?: keyof typeof TRIGGER_CHROME;
  /** A host's container rules for the trigger and its mode text, such as the staging bar's narrow collapse. */
  triggerCss?: SystemStyleObject;
  valueCss?: SystemStyleObject;
}

/** What switches the view to new work: a menu of the modes, with the current one checked. */
export const AutoSwitchMenu = ({
  chrome = 'toolbar',
  density,
  pausedUntil,
  positioning,
  triggerCss,
  value,
  valueCss,
  onChange,
}: AutoSwitchMenuProps) => {
  const { t } = useTranslation();
  const ids = useTooltipTriggerIds();
  const title = t('widgets.canvas.staging.autoSwitch');
  const modeLabel = t(MODE_LABEL_KEYS[value]);
  // Names the current mode on the trigger and its tooltip, so a compact, icon-only trigger still says it.
  const currentLabel = pausedUntil
    ? t(PAUSED_LABEL_KEYS[pausedUntil], { mode: modeLabel })
    : t('widgets.canvas.staging.autoSwitchCurrent', { mode: modeLabel });
  const TriggerIcon = pausedUntil ? CirclePauseIcon : MODE_ICONS[value];
  const handleValueChange = useCallback(
    ({ value }: { value: string }) => {
      const mode = AUTO_SWITCH_MODES.find((candidate) => candidate === value);

      if (mode) {
        onChange(mode);
      }
    },
    [onChange]
  );

  return (
    <Menu.Root ids={ids} positioning={positioning}>
      <Tooltip content={currentLabel} ids={ids}>
        <Menu.Trigger asChild>
          <Button
            aria-label={currentLabel}
            css={triggerCss}
            // Icon alone, it is square like the icon buttons beside it.
            px={density === 'compact' ? '0' : undefined}
            variant="ghost"
            {...TRIGGER_CHROME[chrome].button}
          >
            <TriggerIcon aria-hidden />
            {density === 'full' ? (
              <Text css={valueCss} fontSize="md">
                {pausedUntil ? t('widgets.canvas.staging.autoSwitchPausedValue', { mode: modeLabel }) : modeLabel}
              </Text>
            ) : null}
          </Button>
        </Menu.Trigger>
      </Tooltip>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="8rem" py="1">
            <Menu.RadioItemGroup value={value} onValueChange={handleValueChange}>
              <Menu.ItemGroupLabel>{title}</Menu.ItemGroupLabel>
              {AUTO_SWITCH_MODES.map((mode) => (
                <Menu.RadioItem key={mode} value={mode}>
                  <Menu.ItemIndicator>
                    <CheckIcon size={12} />
                  </Menu.ItemIndicator>
                  <Icon aria-hidden as={MODE_ICONS[mode]} boxSize="3.5" color="fg.subtle" flexShrink={0} />
                  <Menu.ItemText fontSize="md">{t(MODE_LABEL_KEYS[mode])}</Menu.ItemText>
                </Menu.RadioItem>
              ))}
            </Menu.RadioItemGroup>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};
