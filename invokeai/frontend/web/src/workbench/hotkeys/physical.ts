import type { Modifier, PhysicalShortcut, SavedShortcut } from './shortcutCodec';

import { IS_MAC_OS, isShortcutEvent, normalizeHotkeyString, SYMBOL_CODES } from './keys';
import { MODIFIER_ORDER } from './shortcutCodec';

export type KeyboardLayout = 'us' | 'de' | 'fr';
export type { PhysicalShortcut } from './shortcutCodec';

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

export const isKeyboardLayout = (value: unknown): value is KeyboardLayout =>
  typeof value === 'string' && Object.hasOwn(positions, value);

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

/** Platform keys (`mod` is Cmd or Ctrl), so `mod+x` and `ctrl+x` resolve as one press, not shadowing each other. */
export const toPlatformHotkey = (hotkey: string, isMacOs = IS_MAC_OS): string =>
  normalizeHotkeyString(
    hotkey
      .split('+')
      .map((part) => (part.trim().toLowerCase() === 'mod' ? (isMacOs ? 'meta' : 'ctrl') : part))
      .join('+')
  );
