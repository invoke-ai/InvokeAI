import type { Modifier } from './shortcutCodec';

import { MODIFIER_ORDER, decodeShortcut } from './shortcutCodec';

const KEY_ALIASES: Record<string, string> = {
  ' ': 'space',
  arrowdown: 'arrowdown',
  arrowleft: 'arrowleft',
  arrowright: 'arrowright',
  arrowup: 'arrowup',
  del: 'delete',
  escape: 'esc',
  return: 'enter',
};

/** Punctuation bindings store US glyphs and match only their physical codes. */
export const SYMBOL_CODES: ReadonlyMap<string, string> = new Map([
  ['`', 'Backquote'],
  ["'", 'Quote'],
  [';', 'Semicolon'],
  ['[', 'BracketLeft'],
  [']', 'BracketRight'],
  ['.', 'Period'],
  [',', 'Comma'],
  ['/', 'Slash'],
  ['\\', 'Backslash'],
  ['-', 'Minus'],
  ['=', 'Equal'],
]);

export const IS_MAC_OS =
  typeof navigator !== 'undefined' &&
  (
    (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ??
    navigator.platform ??
    ''
  )
    .toLowerCase()
    .includes('mac');

export const normalizeHotkeyString = (hotkey: string): string => {
  if (typeof decodeShortcut(hotkey) !== 'string') {
    return hotkey;
  }
  const parts = hotkey
    .split('+')
    .map((part) => part.trim().toLowerCase())
    .filter(Boolean)
    .map((part) => KEY_ALIASES[part] ?? part);
  const modifiers = parts
    .filter((part) => MODIFIER_ORDER.includes(part as (typeof MODIFIER_ORDER)[number]))
    .sort((left, right) => MODIFIER_ORDER.indexOf(left as never) - MODIFIER_ORDER.indexOf(right as never));
  const key = parts.find((part) => !MODIFIER_ORDER.includes(part as (typeof MODIFIER_ORDER)[number]));

  return key ? [...modifiers, key].join('+') : '';
};

export const isShortcutEvent = (event: KeyboardEvent, isMacOs = IS_MAC_OS): boolean =>
  !event.isComposing &&
  event.keyCode !== 229 &&
  (!event.getModifierState?.('AltGraph') || (isMacOs && event.altKey) || (event.ctrlKey && event.altKey));

const NUMPAD_NAVIGATION_KEYS = new Set([
  'ArrowLeft',
  'ArrowRight',
  'ArrowUp',
  'ArrowDown',
  'Home',
  'End',
  'PageUp',
  'PageDown',
  'Insert',
  'Delete',
]);

// The numeric keypad shares named navigation keys when NumLock is off.
export const shortcutCode = (code: string, key: string): string => {
  if (code === 'NumpadEnter') {
    return 'Enter';
  }
  if (/^Numpad[0-9]$/.test(code) || code === 'NumpadDecimal') {
    if (NUMPAD_NAVIGATION_KEYS.has(key)) {
      return key;
    }
    if (code !== 'NumpadDecimal' && /^[0-9]$/.test(key)) {
      return `Digit${code.at(-1)}`;
    }
  }
  return code;
};

const physicalBinding = (code: string, ctrl: boolean, meta: boolean, shift: boolean, alt: boolean): string =>
  `${ctrl ? 'Control+' : ''}${meta ? 'Meta+' : ''}${shift ? 'Shift+' : ''}${alt ? 'Alt+' : ''}${code}`;

const compileShortcuts = (hotkeys: readonly string[], isMacOs: boolean) => {
  const bindings = new Map<string, string[]>();
  for (const hotkey of new Set(hotkeys)) {
    const saved = decodeShortcut(hotkey);
    if (typeof saved === 'string' || 'legacy' in saved) {
      continue;
    }
    const held = (modifier: Modifier) => saved.modifiers.includes(modifier);
    const binding = physicalBinding(
      shortcutCode(saved.code, saved.label),
      held('ctrl') || (!isMacOs && held('mod')),
      held('meta') || (isMacOs && held('mod')),
      held('shift'),
      held('alt')
    );
    const matches = bindings.get(binding) ?? [];
    matches.push(hotkey);
    bindings.set(binding, matches);
  }
  return bindings;
};

// tinykeys also compares event.key. Confirm the physical position and exact modifier flags.
const matchShortcuts = (bindings: ReadonlyMap<string, string[]>, event: KeyboardEvent, isMacOs: boolean): string[] =>
  isShortcutEvent(event, isMacOs) && !isMacOptionTextInput(event, isMacOs)
    ? (bindings.get(
        physicalBinding(shortcutCode(event.code, event.key), event.ctrlKey, event.metaKey, event.shiftKey, event.altKey)
      ) ?? [])
    : [];

export const createHotkeyMatcher = (hotkeys: readonly string[], isMacOs = IS_MAC_OS) => {
  const bindings = compileShortcuts(hotkeys, isMacOs);
  return (event: KeyboardEvent) => matchShortcuts(bindings, event, isMacOs);
};

export const toTinykeysBindings = (
  hotkeys: readonly string[],
  onPress: (event: KeyboardEvent, hotkey: string) => void | false
): Record<string, (event: KeyboardEvent) => void> => {
  const bindings = compileShortcuts(hotkeys, IS_MAC_OS);
  const handler = (event: KeyboardEvent): void => {
    for (const hotkey of matchShortcuts(bindings, event, IS_MAC_OS)) {
      if (onPress(event, hotkey) !== false) {
        return;
      }
    }
  };
  return Object.fromEntries(
    [...bindings.keys()].map((binding) => [binding.replace(/Digit([0-9])$/, '(Digit$1|Numpad$1)'), handler])
  );
};

/** The `mod` key's platform name; a bare modifier normalizes to nothing, so use this rather than formatting 'mod'. */
export const MOD_KEY_LABEL = IS_MAC_OS ? 'cmd' : 'ctrl';

const formatPart = (part: string, isMacOs: boolean): string => {
  const named = part
    .trim()
    .toLowerCase()
    .replace('mod', isMacOs ? 'cmd' : 'ctrl');
  return isMacOs ? named.replace('alt', 'option') : named;
};

/** Fixed pointer gestures may use a bare modifier instead of a complete hotkey chord. */
export const formatHotkeyPartForPlatform = (part: string): string => formatPart(part, IS_MAC_OS);

/** Apple's menu order, Control Option Shift Command; normalization keeps its own order for comparison. */
const MAC_DISPLAY_MODIFIER_RANK: Record<string, number> = { cmd: 3, ctrl: 0, meta: 3, option: 1, shift: 2 };

export const formatHotkeyForPlatform = (hotkey: string, isMacOs: boolean = IS_MAC_OS): string[] => {
  const saved = decodeShortcut(hotkey);
  const parts =
    typeof saved === 'string'
      ? normalizeHotkeyString(hotkey)
          .split('+')
          .filter(Boolean)
          .map((part) => formatPart(part, isMacOs))
      : 'legacy' in saved
        ? saved.legacy
            .split('+')
            .filter(Boolean)
            .map((part) => formatPart(part, isMacOs))
        : [...saved.modifiers.map((part) => formatPart(part, isMacOs)), saved.label];

  if (!isMacOs) {
    return parts;
  }

  const key = parts.at(-1)!;
  const modifiers = parts.slice(0, -1).sort((a, b) => MAC_DISPLAY_MODIFIER_RANK[a]! - MAC_DISPLAY_MODIFIER_RANK[b]!);
  return [...modifiers, key];
};

/** Text labels: adjacent modifier glyphs on macOS, word labels joined by + elsewhere. */
const MAC_KEY_LABELS: Record<string, string> = {
  alt: '⌥',
  cmd: '⌘',
  ctrl: '⌃',
  enter: '↵',
  option: '⌥',
  shift: '⇧',
};

const OTHER_KEY_LABELS: Record<string, string> = {
  alt: 'Alt',
  ctrl: 'Ctrl',
  enter: 'Enter',
  meta: 'Win',
  shift: 'Shift',
};

/** One formatted part's text label, for render sites that draw icons for some keys and need text for the rest. */
export const formatHotkeyPartLabel = (part: string, isMacOs: boolean = IS_MAC_OS): string =>
  (isMacOs ? MAC_KEY_LABELS[part.toLowerCase()] : OTHER_KEY_LABELS[part.toLowerCase()]) ?? part.toUpperCase();

/** A binding as one line of text, e.g. ⌘K on macOS and Ctrl+K elsewhere, for tooltips and inline copy. */
export const formatHotkeyLabel = (hotkey: string, isMacOs: boolean = IS_MAC_OS): string =>
  formatHotkeyForPlatform(hotkey, isMacOs)
    .map((part) => formatHotkeyPartLabel(part, isMacOs))
    .join(isMacOs ? '' : '+');

const ARIA_KEY_LABELS: Record<string, string> = {
  alt: 'Alt',
  cmd: 'Meta',
  ctrl: 'Control',
  enter: 'Enter',
  option: 'Alt',
  shift: 'Shift',
};

export const formatHotkeyAriaLabel = (hotkey: string, isMacOs: boolean = IS_MAC_OS): string =>
  formatHotkeyForPlatform(hotkey, isMacOs)
    .map((part) => ARIA_KEY_LABELS[part.toLowerCase()] ?? (part.length === 1 ? part.toUpperCase() : part))
    .join('+');

/** Inputs that take no typed text: a switch or checkbox owning focus has no native undo/shortcut to protect. */
const NON_TEXT_INPUT_TYPES = new Set([
  'button',
  'checkbox',
  'color',
  'file',
  'image',
  'radio',
  'range',
  'reset',
  'submit',
]);

/** What a focused radio group or slider does with a key itself: move its selection or value. */
const NATIVE_CONTROL_KEYS = new Set(['ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'End', 'Home']);
const ACTIVATION_KEYS = new Set([' ', 'Enter']);
/** Controls a bare Space or Enter activates natively: buttons, links, toggles, tabs, menu items, options. */
const ACTIVATABLE_CONTROL_SELECTOR = [
  'a[href]',
  'button',
  'input[type="button"]',
  'input[type="checkbox"]',
  'input[type="radio"]',
  'input[type="reset"]',
  'input[type="submit"]',
  'summary',
  '[role="button"]',
  '[role="checkbox"]',
  '[role="link"]',
  '[role="menuitem"]',
  '[role="menuitemcheckbox"]',
  '[role="menuitemradio"]',
  '[role="option"]',
  '[role="switch"]',
  '[role="tab"]',
].join(', ');

/** A focused radio, slider, button, link, toggle or tab owns its unmodified navigation and activation keys. */
export const isNativeControlKeyPress = (event: KeyboardEvent): boolean =>
  !event.ctrlKey &&
  !event.metaKey &&
  !event.altKey &&
  typeof Element !== 'undefined' &&
  event.target instanceof Element &&
  ((NATIVE_CONTROL_KEYS.has(event.key) &&
    event.target.closest('input[type="radio"], input[type="range"], [role="radiogroup"], [role="slider"]') !== null) ||
    (ACTIVATION_KEYS.has(event.key) && event.target.matches(ACTIVATABLE_CONTROL_SELECTOR)));

export const isEditableHotkeyTarget = (target: EventTarget | null): boolean => {
  if (typeof HTMLElement === 'undefined') {
    return false;
  }

  if (!(target instanceof HTMLElement)) {
    return false;
  }

  const editable = target.closest('input, textarea, select, [contenteditable="true"]');

  return (
    editable !== null &&
    !(editable.tagName === 'INPUT' && NON_TEXT_INPUT_TYPES.has((editable as HTMLInputElement).type))
  );
};

const isMacOptionTextInput = (event: KeyboardEvent, isMacOs: boolean): boolean =>
  isMacOs &&
  event.altKey &&
  !event.ctrlKey &&
  !event.metaKey &&
  (event.key === 'Dead' || /^.$/u.test(event.key)) &&
  isEditableHotkeyTarget(event.target);
