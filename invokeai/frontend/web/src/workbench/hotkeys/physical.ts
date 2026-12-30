import type { Modifier, PhysicalShortcut, SavedShortcut } from './shortcutCodec';
import type { HotkeyDefinition } from './types';

import { IS_MAC_OS, isShortcutEvent, normalizeHotkeyString, SYMBOL_CODES } from './keys';
import { MODIFIER_ORDER } from './shortcutCodec';

export type KeyboardLayout = 'us' | 'de' | 'fr';
export type { PhysicalShortcut, SavedShortcut } from './shortcutCodec';
export type PhysicalOverrides = Record<string, SavedShortcut[]>;

const namedCodes = new Map(
  [
    'ArrowLeft',
    'ArrowUp',
    'ArrowDown',
    'ArrowRight',
    'Escape',
    'Backspace',
    'Delete',
    'Enter',
    'Space',
    'Tab',
    'Home',
    'End',
    'PageUp',
    'PageDown',
    'Insert',
    'PrintScreen',
    'Pause',
    'CapsLock',
    'ScrollLock',
    'NumLock',
    'ContextMenu',
  ].map((code) => [code.toLowerCase(), code])
);
for (const direction of ['Left', 'Up', 'Down', 'Right']) {
  namedCodes.set(direction.toLowerCase(), `Arrow${direction}`);
}
namedCodes.set('esc', 'Escape');

// Profile defaults use one physical key per action, even where typing its glyph requires AltGr.
const positions: Record<KeyboardLayout, Record<string, string>> = {
  us: {},
  de: { z: 'KeyY', y: 'KeyZ', '-': 'Slash', '/': 'Minus' },
  fr: { a: 'KeyQ', q: 'KeyA', z: 'KeyW', w: 'KeyZ', m: 'Semicolon', ',': 'KeyM', '.': 'Comma', ';': 'Period' },
};

// Additional legends only interpret old character-only assignments. They never participate in dispatch.
const legends: Record<KeyboardLayout, Record<string, string>> = {
  us: {
    ...Object.fromEntries(
      Array.from('йцукенгшщзхъфывапролджэячсмитьбюё', (letter, i) => {
        const us = "qwertyuiop[]asdfghjkl;'zxcvbnm,.`"[i]!;
        return [letter, SYMBOL_CODES.get(us) ?? `Key${us.toUpperCase()}`];
      })
    ),
    å: 'BracketLeft',
    ü: 'BracketLeft',
    õ: 'BracketRight',
    ö: 'Semicolon',
    ä: 'Quote',
  },
  de: { ü: 'BracketLeft', ö: 'Semicolon', ä: 'Quote', ß: 'Minus' },
  fr: { é: 'Digit2', è: 'Digit7', ç: 'Digit9', à: 'Digit0', ù: 'Quote' },
};

const profileCode = (key: string, layout: KeyboardLayout): string | undefined => {
  if (/^[a-z]$/.test(key) || SYMBOL_CODES.has(key)) {
    return positions[layout][key] ?? SYMBOL_CODES.get(key) ?? `Key${key.toUpperCase()}`;
  }
  if (/^\d$/.test(key)) {
    return `Digit${key}`;
  }
  if (/^f(?:[1-9]|1\d|2[0-4])$/.test(key)) {
    return key.toUpperCase();
  }
  return namedCodes.get(key) ?? (Object.hasOwn(legends[layout], key) ? legends[layout][key] : undefined);
};

export const profileShortcut = (value: string, layout: KeyboardLayout): SavedShortcut => {
  const parts = normalizeHotkeyString(value).split('+');
  const key = parts.pop()!;
  const code = profileCode(key, layout);
  const modifiers = MODIFIER_ORDER.filter((modifier) => parts.includes(modifier));
  const label = value
    .split('+')
    .filter((part) => !MODIFIER_ORDER.some((modifier) => modifier === part.trim().toLowerCase()));
  if (!code || label.length !== 1 || modifiers.length !== parts.length) {
    return { legacy: value, reason: 'unknown' };
  }
  return { code, modifiers, label: label[0]!.trim() };
};

export const recordPhysicalShortcut = (event: KeyboardEvent, isMacOs = IS_MAC_OS): PhysicalShortcut | null => {
  const { code, key, ctrlKey, metaKey, shiftKey, altKey } = event;
  // Firefox reports Option as AltGraph on macOS. Elsewhere AltGraph may be text input.
  if (
    !code ||
    code === 'Unidentified' ||
    !isShortcutEvent(event, isMacOs) ||
    /^(?:Shift|Control|Alt|Meta)(?:Left|Right)$/.test(code)
  ) {
    return null;
  }
  const modifiers: Modifier[] = [];
  if (isMacOs ? metaKey : ctrlKey) {
    modifiers.push('mod');
  }
  if (isMacOs ? ctrlKey : metaKey) {
    modifiers.push(isMacOs ? 'ctrl' : 'meta');
  }
  if (shiftKey) {
    modifiers.push('shift');
  }
  if (altKey) {
    modifiers.push('alt');
  }
  const label = !key.trim() || key === 'Dead' || key === 'Unidentified' ? code : key;
  return { code, modifiers, label };
};

export const shortcutIdentity = (binding: PhysicalShortcut, isMacOs = IS_MAC_OS): string =>
  toPlatformHotkey([...binding.modifiers, binding.code].join('+'), isMacOs);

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
  const overrides: PhysicalOverrides = Object.fromEntries(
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
        if (legacy !== undefined) {
          overrides[definition.id]![index] = { legacy, reason: 'conflict' };
          flag(definition.id, index);
        } else if (other.legacy === undefined) {
          // Existing custom bindings stay active. Resolution already prefers them at equal scope.
          flag(definition.id, index);
          flag(other.definition.id, other.index);
        }
      }
    }
  }
  return { custom: overrides, bindings, conflicts };
};

/** Platform keys (`mod` is Cmd or Ctrl), so `mod+x` and `ctrl+x` resolve as one press, not shadowing each other. */
export const toPlatformHotkey = (hotkey: string, isMacOs = IS_MAC_OS): string =>
  normalizeHotkeyString(
    hotkey
      .split('+')
      .map((part) => (part.trim().toLowerCase() === 'mod' ? (isMacOs ? 'meta' : 'ctrl') : part))
      .join('+')
  );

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
