import { createKeybindingsHandler } from 'tinykeys';
import { describe, expect, it } from 'vitest';

import { getRegionFocusDefaultKey } from './catalog';
import {
  createHotkeyMatcher,
  formatHotkeyAriaLabel,
  formatHotkeyForPlatform,
  formatHotkeyLabel,
  normalizeHotkeyString,
  toTinykeysBindings,
} from './keys';
import { profileShortcut, recordPhysicalShortcut } from './physical';
import { encodeShortcut, decodeShortcut } from './shortcutCodec';

const press = (init: {
  key: string;
  code: string;
  altKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
}): KeyboardEvent =>
  ({
    altKey: false,
    ctrlKey: false,
    metaKey: false,
    shiftKey: false,
    ...init,
    getModifierState: (modifier: string) =>
      (modifier === 'Alt' && init.altKey === true) ||
      (modifier === 'Control' && init.ctrlKey === true) ||
      (modifier === 'Meta' && init.metaKey === true) ||
      (modifier === 'Shift' && init.shiftKey === true),
  }) as unknown as KeyboardEvent;

describe('hotkey keys', () => {
  it('normalizes modifier order and aliases', () => {
    expect(normalizeHotkeyString('Shift+Mod+Enter')).toBe('mod+shift+enter');
    expect(normalizeHotkeyString('escape')).toBe('esc');
    expect(normalizeHotkeyString('Alt+ArrowUp')).toBe('alt+arrowup');
  });

  it('dispatches only the physical key regardless of the character and keeps exact modifiers', () => {
    const shortcuts = ['q', 'a', 'shift+q', '[', 'alt+['].map((key) => encodeShortcut(profileShortcut(key, 'us')));
    const fired: string[] = [];
    const handle = createKeybindingsHandler(
      toTinykeysBindings(shortcuts, (_event, key) => {
        fired.push(key);
      })
    );
    handle(press({ code: 'KeyQ', key: 'a' }));
    handle(press({ code: 'KeyQ', key: 'Й', shiftKey: true }));
    handle(press({ code: 'BracketLeft', key: 'х' }));
    handle(press({ code: 'BracketLeft', key: 'ü', altKey: true }));
    handle(press({ code: 'Digit8', key: '[', altKey: true, ctrlKey: true }));
    handle({ ...press({ code: 'KeyA', key: 'a' }), isComposing: true } as KeyboardEvent);
    expect(fired).toEqual([shortcuts[0], shortcuts[2], shortcuts[3], shortcuts[4]]);
  });

  it('shares digits and named navigation with the numpad through the runtime bindings', () => {
    const shortcuts = ['ctrl+enter', '1', 'end'].map((key) => encodeShortcut(profileShortcut(key, 'us')));
    const fired: string[] = [];
    const handle = createKeybindingsHandler(
      toTinykeysBindings(shortcuts, (_event, key) => {
        fired.push(key);
      })
    );
    handle(press({ code: 'NumpadEnter', key: 'Enter', ctrlKey: true }));
    handle(press({ code: 'Numpad1', key: '1' }));
    handle(press({ code: 'Numpad1', key: 'End' }));
    expect(fired).toEqual(shortcuts);
    const recorded = recordPhysicalShortcut(press({ code: 'NumpadEnter', key: 'Enter', ctrlKey: true }), false);
    expect(recorded).toEqual({ code: 'Enter', label: 'Enter', modifiers: ['mod'] });
    expect(formatHotkeyLabel(encodeShortcut({ ...recorded!, modifiers: ['mod'] }), true)).toBe('⌘↵');
    expect(recordPhysicalShortcut(press({ code: 'CapsLock', key: 'Control', ctrlKey: true }), false)).toBeNull();
  });

  it('distinguishes Firefox Option from AltGraph typing on the physical bracket key', () => {
    const option = {
      ...press({ code: 'BracketLeft', key: '«', altKey: true }),
      getModifierState: (name: string) => ['AltGraph', 'Alt'].includes(name),
    } as unknown as KeyboardEvent;
    const token = encodeShortcut(recordPhysicalShortcut(option, true)!);
    expect(createHotkeyMatcher([token], true)(option)).toEqual([token]);
    expect(createHotkeyMatcher([token], false)(option)).toEqual([]);
    const plain = {
      ...option,
      altKey: false,
      getModifierState: (name: string) => name === 'AltGraph',
    } as unknown as KeyboardEvent;
    expect(recordPhysicalShortcut(plain, false)).toBeNull();
    expect(createHotkeyMatcher([token], false)(plain)).toEqual([]);
  });

  it('keeps label delimiters out of dispatch and ignores malformed or unresolved assignments', () => {
    const saved = recordPhysicalShortcut(press({ code: 'Equal', key: '+', shiftKey: true }))!;
    const token = encodeShortcut(saved);
    expect(decodeShortcut(token)).toEqual(saved);
    expect(formatHotkeyForPlatform(token, false)).toEqual(['shift', '+']);
    const rejected = encodeShortcut({ legacy: 'shift+=', reason: 'conflict' });
    expect(
      createHotkeyMatcher(['@1:broken', rejected, token])(press({ code: 'Equal', key: '=', shiftKey: true }))
    ).toEqual([token]);
    expect(formatHotkeyForPlatform(rejected)).toEqual(['shift', '=']);
  });

  it('shows macOS modifiers in Control, Option, Shift, Command order and leaves other platforms alone', () => {
    expect(formatHotkeyForPlatform(getRegionFocusDefaultKey('left', true), true)).toEqual(['ctrl', 'cmd', 'arrowleft']);
    expect(formatHotkeyForPlatform('mod+shift+alt+ctrl+z', true)).toEqual(['ctrl', 'option', 'shift', 'cmd', 'z']);
    expect(formatHotkeyForPlatform('mod+shift+alt+z', false)).toEqual(['ctrl', 'shift', 'alt', 'z']);
  });

  it('labels a binding as adjacent glyphs on macOS and +-joined words elsewhere', () => {
    expect(formatHotkeyLabel('mod+enter', true)).toBe('⌘↵');
    expect(formatHotkeyLabel('mod+k', true)).toBe('⌘K');
    expect(formatHotkeyLabel('alt+mod+enter', true)).toBe('⌥⌘↵');
    expect(formatHotkeyLabel('mod+enter', false)).toBe('Ctrl+Enter');
    expect(formatHotkeyLabel('alt+mod+enter', false)).toBe('Ctrl+Alt+Enter');
  });

  it('formats a binding for aria-keyshortcuts', () => {
    expect(formatHotkeyAriaLabel('mod+enter', true)).toBe('Meta+Enter');
    expect(formatHotkeyAriaLabel('alt+mod+s', true)).toBe('Alt+Meta+S');
    expect(formatHotkeyAriaLabel('alt+mod+s', false)).toBe('Control+Alt+S');
  });
});
