import { createKeybindingsHandler } from 'tinykeys';
import { describe, expect, it } from 'vitest';

import { getRegionFocusDefaultKey } from './catalog';
import {
  eventToHotkeyString,
  formatHotkeyAriaLabel,
  formatHotkeyForPlatform,
  acceptsHotkeyPress,
  formatHotkeyLabel,
  isHotkeyPress,
  normalizeHotkeyString,
  toTinykeysBinding,
  toTinykeysBindings,
} from './keys';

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

  it('converts normalized keys to tinykeys syntax', () => {
    expect(toTinykeysBinding('mod+enter')).toBe('$mod+Enter');
    expect(toTinykeysBinding('alt+]')).toBe('Alt+BracketRight');
    expect(toTinykeysBinding('.')).toBe('Period');
  });

  it('matches letters and digits by character or physical position', () => {
    expect(toTinykeysBinding('mod+alt+n')).toBe('$mod+Alt+(n|KeyN)');
    expect(toTinykeysBinding('ctrl+alt+1')).toBe('Control+Alt+(1|Digit1)');
    expect(toTinykeysBinding('alt+a')).toBe('Alt+(a|KeyA)');
    expect(toTinykeysBinding('alt+1')).toBe('Alt+(1|Digit1)');
    expect(toTinykeysBinding('mod+n')).toBe('$mod+(n|KeyN)');
  });

  it('fires Cmd+Option+N on macOS, where Option turns the key into a dead key', () => {
    expect(isHotkeyPress(press({ altKey: true, code: 'KeyN', key: 'Dead', metaKey: true }), 'meta+alt+n')).toBe(true);
    expect(isHotkeyPress(press({ altKey: true, code: 'KeyN', key: '˜', metaKey: true }), 'meta+alt+n')).toBe(true);
    expect(isHotkeyPress(press({ altKey: true, code: 'KeyM', key: 'µ', metaKey: true }), 'meta+alt+n')).toBe(false);
  });

  it('leaves Option+A to type å: an Alt chord alone matches only its character', () => {
    expect(isHotkeyPress(press({ altKey: true, code: 'KeyA', key: 'å' }), 'alt+a', true)).toBe(false);
    expect(isHotkeyPress(press({ altKey: true, code: 'KeyA', key: 'a' }), 'alt+a')).toBe(true);
  });

  it.each([
    { code: 'KeyS', key: 'ы', binding: 's' },
    { code: 'KeyS', key: 'Ы', shiftKey: true, binding: 'shift+s' },
    { code: 'KeyZ', key: 'я', ctrlKey: true, binding: 'ctrl+z' },
    { code: 'KeyV', key: 'м', ctrlKey: true, binding: 'ctrl+v' },
    { code: 'Digit1', key: '&', binding: '1' },
  ])('matches and records $key by position', ({ binding, ...init }) => {
    const event = press(init);
    expect(isHotkeyPress(event, binding)).toBe(true);
    expect(eventToHotkeyString(event, false)).toBe(binding.replace('ctrl+', 'mod+'));
    expect(isHotkeyPress({ ...event, isComposing: true } as KeyboardEvent, binding)).toBe(false);
  });

  it('prefers a typed shortcut when it competes with the physical letter', () => {
    const fired: string[] = [];
    const handler = createKeybindingsHandler(
      toTinykeysBindings(['q', 'a', 's', 'ы'], (_event, key) => {
        fired.push(key);
      })
    );
    const azerty = press({ code: 'KeyQ', key: 'a' });
    expect(isHotkeyPress(azerty, 'q')).toBe(true);
    expect(eventToHotkeyString(azerty)).toBe('a');
    handler(azerty);
    handler(press({ code: 'KeyS', key: 'ы' }));
    expect(fired).toEqual(['a', 'ы']);
  });

  it('reads AltGr as Alt, as tinykeys does, except for a press matched by position', () => {
    // Browsers report AltGr for Ctrl+Alt on AltGr layouts.
    const withAltGr = (init: Parameters<typeof press>[0] & { ctrlKey?: boolean }) =>
      ({
        ...press(init),
        ctrlKey: init.ctrlKey === true,
        getModifierState: (modifier: string) =>
          modifier === 'AltGraph' ||
          modifier === 'Alt' ||
          (modifier === 'Control' && init.ctrlKey === true) ||
          (modifier === 'Meta' && init.metaKey === true),
      }) as unknown as KeyboardEvent;

    expect(
      acceptsHotkeyPress(withAltGr({ altKey: true, code: 'Enter', ctrlKey: true, key: 'Enter' }), 'alt+mod+enter')
    ).toBe(true);
    expect(acceptsHotkeyPress(withAltGr({ altKey: true, code: 'Digit1', key: '1' }), 'alt+1')).toBe(true);
    expect(isHotkeyPress(withAltGr({ altKey: true, code: 'Digit1', key: '1' }), 'alt+1')).toBe(
      navigator.platform !== 'Win32'
    );
    // AltGr+N types ń: not Cmd/Ctrl+Alt+N by position.
    expect(isHotkeyPress(withAltGr({ altKey: true, code: 'KeyN', key: 'ń', metaKey: true }), 'meta+alt+n')).toBe(false);
  });

  describe('symbol bindings', () => {
    it('leaves AltGraph punctuation to typing and keeps Ctrl+Alt shortcuts', () => {
      const typing = {
        ...press({ code: 'BracketLeft', key: '«' }),
        getModifierState: (name: string) => name === 'AltGraph',
      } as KeyboardEvent;
      expect(eventToHotkeyString(typing)).toBe('');
      expect(isHotkeyPress(typing, '[')).toBe(false);
      expect(isHotkeyPress(typing, 'alt+[')).toBe(false);
      const chord = {
        ...press({ code: 'BracketLeft', key: '«', ctrlKey: true, altKey: true }),
        getModifierState: (name: string) => ['AltGraph', 'Alt', 'Control'].includes(name),
      } as KeyboardEvent;
      expect(eventToHotkeyString(chord, false)).toBe('mod+alt+[');
      expect(isHotkeyPress(chord, 'ctrl+alt+[')).toBe(true);
    });

    it('ignores a symbol typed on a different physical key', () => {
      const altGr = {
        ...press({ altKey: true, ctrlKey: true, code: 'Digit8', key: '[' }),
        getModifierState: (name: string) => ['AltGraph', 'Alt', 'Control'].includes(name),
      } as KeyboardEvent;
      expect(isHotkeyPress(altGr, '[')).toBe(false);
      expect(eventToHotkeyString(altGr)).toBe('');
      expect(isHotkeyPress(press({ code: 'NumpadDecimal', key: '.' }), '.')).toBe(false);
      const slash = press({ code: 'Slash', key: '.' });
      expect(isHotkeyPress(slash, '.')).toBe(false);
      const fired: string[] = [];
      createKeybindingsHandler(
        toTinykeysBindings(['.', '/'], (_event, hotkey) => {
          fired.push(hotkey);
        })
      )(slash);
      expect(fired).toEqual(['/']);
    });

    it('prefers a physical bracket shortcut over the letter typed on that key', () => {
      const fired: string[] = [];
      const handler = createKeybindingsHandler(
        toTinykeysBindings(['х', '['], (_event, hotkey) => {
          fired.push(hotkey);
        })
      );
      handler(press({ code: 'BracketLeft', key: 'х' }));
      expect(fired).toEqual(['[']);
    });

    it.each([
      ['BracketLeft', 'х', '['],
      ['BracketRight', '+', ']'],
      ['Backquote', 'ё', '`'],
      ['Quote', 'э', "'"],
      ['Semicolon', 'ж', ';'],
      ['Comma', 'б', ','],
      ['Period', 'ю', '.'],
      ['Slash', '.', '/'],
      ['Backslash', '#', '\\'],
      ['Minus', 'ß', '-'],
      ['Equal', 'Dead', '='],
    ])('records and matches %s by position', (code, key, binding) => {
      const event = press({ code, key });
      expect(eventToHotkeyString(event)).toBe(binding);
      expect(isHotkeyPress(event, binding)).toBe(true);
      const shifted = press({ code, key, shiftKey: true });
      expect(eventToHotkeyString(shifted)).toBe(`shift+${binding}`);
      expect(isHotkeyPress(shifted, `shift+${binding}`)).toBe(true);
      expect(isHotkeyPress(shifted, binding)).toBe(false);
    });

    it('keeps chord modifiers on a localized bracket key', () => {
      const event = press({ code: 'BracketLeft', key: 'Х', ctrlKey: true, shiftKey: true });
      expect(isHotkeyPress(event, 'ctrl+shift+[')).toBe(true);
      expect(isHotkeyPress(event, 'ctrl+[')).toBe(false);
      expect(eventToHotkeyString(event, false)).toBe('mod+shift+[');
    });
  });

  it('records a typed letter as typed, and a dead key or symbol by its position', () => {
    expect(eventToHotkeyString(press({ altKey: true, code: 'KeyN', key: 'Dead', metaKey: true }), true)).toBe(
      'mod+alt+n'
    );
    expect(eventToHotkeyString(press({ altKey: true, code: 'KeyQ', key: 'a' }), false)).toBe('alt+a');
    const polish = {
      ...press({ altKey: true, code: 'KeyN', key: 'ń' }),
      ctrlKey: true,
      getModifierState: (modifier: string) => modifier === 'AltGraph' || modifier === 'Alt' || modifier === 'Control',
    } as unknown as KeyboardEvent;
    expect(eventToHotkeyString(polish, false)).toBe('mod+alt+ń');
    expect(acceptsHotkeyPress(polish, 'mod+alt+ń')).toBe(true);
    expect(eventToHotkeyString(press({ altKey: true, code: 'KeyA', key: 'å' }), true)).toBe('alt+å');
  });

  it('ignores IME composition events when recording hotkeys', () => {
    expect(eventToHotkeyString({ isComposing: true, key: 'a' } as KeyboardEvent)).toBe('');
    expect(eventToHotkeyString({ key: 'Process', keyCode: 229 } as KeyboardEvent)).toBe('');
  });

  it('records both Control and Command, so the macOS region-focus default can be recorded back', () => {
    const event = { ctrlKey: true, key: 'ArrowLeft', metaKey: true } as KeyboardEvent;

    expect(eventToHotkeyString(event, true)).toBe(normalizeHotkeyString(getRegionFocusDefaultKey('left', true)));
    expect(eventToHotkeyString({ ctrlKey: true, key: 'ArrowLeft' } as KeyboardEvent, true)).toBe('ctrl+arrowleft');
  });

  it('records both Control and Meta outside macOS, with Control as the primary modifier', () => {
    const event = { ctrlKey: true, key: 'ArrowLeft', metaKey: true } as KeyboardEvent;

    expect(eventToHotkeyString(event, false)).toBe('mod+meta+arrowleft');
    expect(eventToHotkeyString({ key: 'ArrowLeft', metaKey: true } as KeyboardEvent, false)).toBe('meta+arrowleft');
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
