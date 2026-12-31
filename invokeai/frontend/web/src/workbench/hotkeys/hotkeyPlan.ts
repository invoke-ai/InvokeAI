import type { WorkbenchPreferences } from '@workbench/settings/contracts';

import type { KeyboardLayout } from './physical';
import type { PhysicalShortcut, SavedShortcut } from './shortcutCodec';
import type { HotkeyDefinition } from './types';

import { IS_MAC_OS } from './keys';
import { profileShortcut, shortcutIdentity } from './physical';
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

interface Candidate {
  definition: HotkeyDefinition;
  index: number;
  legacy?: string;
  customized: boolean;
}

export const planHotkeys = ({
  layout,
  catalog,
  custom,
  isMacOs = IS_MAC_OS,
}: {
  layout: KeyboardLayout;
  catalog: readonly HotkeyDefinition[];
  custom: Readonly<Record<string, readonly (string | SavedShortcut)[]>>;
  isMacOs?: boolean;
}) => {
  // Strings exist only before the first confirmation. Never reinterpret rejected or already physical assignments.
  const migrated = new Map<PhysicalShortcut, string>();
  const overrides: Record<string, SavedShortcut[]> = Object.fromEntries(
    Object.entries(custom).map(([id, entries]) => {
      const seen = new Set<string>();
      const assignments: SavedShortcut[] = [];
      for (const original of entries) {
        if (typeof original !== 'string') {
          assignments.push(original);
          continue;
        }
        const entry = profileShortcut(original, layout);
        if ('code' in entry) {
          const identity = shortcutIdentity(entry, isMacOs);
          if (seen.has(identity)) {
            continue;
          }
          seen.add(identity);
          migrated.set(entry, original);
        }
        assignments.push(entry);
      }
      return [id, assignments];
    })
  );
  const bindings = new Map<string, SavedShortcut[]>();
  const conflicts = new Map<string, Set<number>>();
  const groups = new Map<string, Candidate[]>();
  const flag = (id: string, index: number) => {
    const indices = conflicts.get(id) ?? new Set<number>();
    indices.add(index);
    conflicts.set(id, indices);
  };

  for (const definition of catalog) {
    const { id, defaultKeys } = definition;
    const customized = Object.hasOwn(overrides, id);
    const entries = customized ? overrides[id]! : defaultKeys.map((key) => profileShortcut(key, layout));
    bindings.set(id, entries);
    entries.forEach((entry, index) => {
      if ('legacy' in entry) {
        flag(id, index);
        return;
      }
      const identity = shortcutIdentity(entry, isMacOs);
      const group = groups.get(identity) ?? [];
      group.push({ definition, index, customized, legacy: migrated.get(entry) });
      groups.set(identity, group);
    });
  }

  for (const group of groups.values()) {
    for (const candidate of group) {
      const { definition, index, legacy, customized } = candidate;
      if (!customized) {
        continue;
      }
      for (const other of group) {
        if (other === candidate || !canScopesOverlap(definition, other.definition)) {
          continue;
        }
        if (legacy !== undefined && other.customized) {
          overrides[definition.id]![index] = { legacy, reason: 'conflict' };
          flag(definition.id, index);
        } else if (!other.customized || other.legacy === undefined) {
          // Existing custom bindings stay active. Resolution already prefers them at equal scope.
          flag(definition.id, index);
          flag(other.definition.id, other.index);
        }
      }
    }
  }
  return { custom: overrides, bindings, conflicts };
};

export const canScopesOverlap = (left: HotkeyDefinition, right: HotkeyDefinition): boolean => {
  if (left.scope.kind !== right.scope.kind) {
    return false;
  }

  if (left.scope.kind === 'global' && right.scope.kind === 'global') {
    return true;
  }

  if (left.scope.kind === 'widget' && right.scope.kind === 'widget') {
    const rightTypeIds = right.scope.typeIds;

    return left.scope.typeIds.some((typeId) => rightTypeIds.includes(typeId));
  }

  if (left.scope.kind === 'instance' && right.scope.kind === 'instance') {
    return left.scope.instanceId === right.scope.instanceId;
  }

  if (left.scope.kind === 'focused-region' && right.scope.kind === 'focused-region') {
    const { floatingInstanceId: leftWindow, region: leftRegion } = left.scope;
    const { floatingInstanceId: rightWindow, region: rightRegion } = right.scope;

    // A shortcut for any focused region meets every other; one for a floating window meets only that window's.
    if ((!leftRegion && !leftWindow) || (!rightRegion && !rightWindow)) {
      return true;
    }

    return leftWindow || rightWindow ? leftWindow === rightWindow : leftRegion === rightRegion;
  }

  return false;
};
