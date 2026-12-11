import type { HotkeyDefinition } from '@workbench/hotkeys/types';

import { useExitPresence } from '@platform/react/useExitRetainedValue';
import { isModalPresent } from '@platform/ui/modalPresence';
import { OPEN_COMMAND_PALETTE_HOTKEY, OPEN_SETTINGS_HOTKEY } from '@workbench/hotkeys/catalog';
import { acceptsHotkeyPress, MOD_KEY_LABEL, toTinykeysBinding } from '@workbench/hotkeys/keys';
import { applyCustomHotkeys } from '@workbench/hotkeys/resolve';
import { useWorkbenchPreferences, useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { lazy, Suspense, useEffect, useEffectEvent } from 'react';
import { tinykeys } from 'tinykeys';

import { closeCommandPalette, toggleCommandPalette, useIsCommandPaletteOpen } from './paletteStore';
import { SETTINGS_ENTRY_DEPS } from './settingsEntryDeps';

const LazyLaunchpadCommandPaletteDialog = lazy(() => import('./LaunchpadCommandPaletteDialog'));

/** Binds one app-wide command on the launchpad, where the editor's hotkey runtime is not mounted. */
const useLaunchpadHotkey = (definition: HotkeyDefinition, onPress: () => void): void => {
  const customHotkeys = useWorkbenchPreferenceSelector((preferences) => preferences.customHotkeys);
  const { keys } = applyCustomHotkeys(definition, customHotkeys);

  const handlePress = useEffectEvent((event: KeyboardEvent, key: string) => {
    // The same checks as the editor's hotkey runtime, so a binding fires alike on both routes.
    if (!acceptsHotkeyPress(event, key)) {
      return;
    }
    // Claimed even under a dialog, where the command waits: the browser's own meaning (its settings tab) never applies.
    event.preventDefault();
    if (definition.allowInModal || !isModalPresent(event)) {
      onPress();
    }
  });

  useEffect(() => {
    if (keys.length === 0) {
      return;
    }

    const bindings = Object.fromEntries(
      keys.map((key) => [toTinykeysBinding(key), (event: KeyboardEvent): void => handlePress(event, key)])
    );

    return tinykeys(window, bindings, { ignore: () => false });
  }, [keys]);
};

/** Launchpad's app-wide shortcuts and lazy palette host; the dialog stays mounted while it animates closed. */
export const LaunchpadCommandPalette = ({ onOpenPreferences }: { onOpenPreferences: () => void }) => {
  const isOpen = useIsCommandPaletteOpen();
  const dialog = useExitPresence(isOpen);

  useLaunchpadHotkey(OPEN_COMMAND_PALETTE_HOTKEY, toggleCommandPalette);
  useLaunchpadHotkey(OPEN_SETTINGS_HOTKEY, onOpenPreferences);

  return dialog.isMounted ? (
    <MountedLaunchpadCommandPalette key={dialog.generation} isOpen={isOpen} onExitComplete={dialog.release} />
  ) : null;
};

const MountedLaunchpadCommandPalette = ({
  isOpen,
  onExitComplete,
}: {
  isOpen: boolean;
  onExitComplete: () => void;
}) => {
  const preferences = useWorkbenchPreferences();

  return (
    <Suspense fallback={null}>
      <LazyLaunchpadCommandPaletteDialog
        isOpen={isOpen}
        modifierKeyLabel={MOD_KEY_LABEL}
        preferences={preferences}
        settingsEntryDeps={SETTINGS_ENTRY_DEPS}
        onClose={closeCommandPalette}
        onExitComplete={onExitComplete}
      />
    </Suspense>
  );
};
