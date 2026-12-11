import { useExitPresence } from '@platform/react/useExitRetainedValue';
import { OPEN_COMMAND_PALETTE_HOTKEY } from '@workbench/hotkeys/catalog';
import { MOD_KEY_LABEL } from '@workbench/hotkeys/keys';
import { useLaunchpadHotkey } from '@workbench/hotkeys/useLaunchpadHotkey';
import { useWorkbenchPreferences } from '@workbench/settings/store';
import { lazy, Suspense } from 'react';

import { closeCommandPalette, toggleCommandPalette, useIsCommandPaletteOpen } from './paletteStore';
import { SETTINGS_ENTRY_DEPS } from './settingsEntryDeps';

const LazyLaunchpadCommandPaletteDialog = lazy(() => import('./LaunchpadCommandPaletteDialog'));

/** Lightweight Launchpad runtime and lazy dialog host; the dialog stays mounted while it animates closed. */
export const LaunchpadCommandPalette = () => {
  const isOpen = useIsCommandPaletteOpen();
  const dialog = useExitPresence(isOpen);

  useLaunchpadHotkey(OPEN_COMMAND_PALETTE_HOTKEY, toggleCommandPalette);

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
