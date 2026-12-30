import type { WorkbenchPreferences } from '@workbench/settings/contracts';

import type { HotkeyDefinition } from './types';

import { planHotkeys } from './physical';
import { decodeShortcut } from './shortcutCodec';

export const getHotkeyPlan = (
  { hotkeyLayout = 'us', customHotkeys }: Pick<WorkbenchPreferences, 'hotkeyLayout' | 'customHotkeys'>,
  catalog: readonly HotkeyDefinition[]
) => {
  let needsMigration = false;
  const custom = Object.fromEntries(
    Object.entries(customHotkeys).map(([id, entries]) => [
      id,
      entries.map((value) => {
        const entry = decodeShortcut(value);
        if (typeof entry === 'string') {
          needsMigration = true;
        }
        return entry;
      }),
    ])
  );
  return { ...planHotkeys({ layout: hotkeyLayout, catalog, custom }), needsMigration };
};
