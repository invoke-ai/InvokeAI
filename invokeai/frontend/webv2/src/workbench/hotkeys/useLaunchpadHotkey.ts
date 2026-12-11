import { isModalPresent } from '@platform/ui/modalPresence';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { useEffect, useEffectEvent } from 'react';
import { tinykeys } from 'tinykeys';

import type { HotkeyDefinition } from './types';

import { acceptsHotkeyPress, toTinykeysBinding } from './keys';
import { applyCustomHotkeys } from './resolve';

/** Binds one app-wide command on the launchpad, where the editor's hotkey runtime is not mounted. */
export const useLaunchpadHotkey = (definition: HotkeyDefinition, onPress: () => void): void => {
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
