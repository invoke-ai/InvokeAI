import { describe, expect, it } from 'vitest';

import type { HotkeyDefinition, HotkeyScope } from './types';

import { firstPartyHotkeyCatalog } from './catalog';
import { planHotkeys } from './hotkeyPlan';
import { profileShortcut, recordPhysicalShortcut, shortcutIdentity } from './physical';

const command = (
  id: string,
  defaultKeys: string[] = [],
  scope: HotkeyScope = { kind: 'global' }
): HotkeyDefinition => ({
  id,
  commandId: id,
  title: id,
  scope,
  category: 'app',
  defaultKeys,
});

describe('physical shortcut plans', () => {
  it('keeps AZERTY labels separate from position, including Firefox Option on macOS', () => {
    const azerty = { code: 'KeyA', key: 'q' } as KeyboardEvent;
    expect(recordPhysicalShortcut(azerty)).toEqual({ code: 'KeyA', label: 'q', modifiers: [] });
    const option = {
      code: 'BracketRight',
      key: '»',
      altKey: true,
      getModifierState: (name: string) => name === 'AltGraph',
    } as unknown as KeyboardEvent;
    expect(recordPhysicalShortcut(option, true)).toEqual({ code: 'BracketRight', label: '»', modifiers: ['alt'] });
    expect(recordPhysicalShortcut(option, false)).toBeNull();
    expect(recordPhysicalShortcut({ ...azerty, isComposing: true } as KeyboardEvent)).toBeNull();
  });

  it.each(['us', 'de', 'fr'] as const)(
    'maps every shipped default on %s and keeps the bracket pair together',
    (layout) => {
      const { bindings } = planHotkeys({ layout, catalog: firstPartyHotkeyCatalog, custom: {} });
      for (const [id, entries] of bindings) {
        expect(
          entries.filter((entry) => 'legacy' in entry),
          id
        ).toEqual([]);
      }
      expect(profileShortcut('[', layout)).toMatchObject({ code: 'BracketLeft' });
      expect(profileShortcut('alt+]', layout)).toMatchObject({ code: 'BracketRight', modifiers: ['alt'] });
    }
  );

  it('previews from original labels, then keeps applied custom positions across profile changes', () => {
    const catalog = [command('one'), command('two', ['shift+z'])];
    const custom = { one: ['Ctrl+Z'], missing: [], unknown: ['unmapped'] };
    const de = planHotkeys({ layout: 'de', catalog, custom });
    const fr = planHotkeys({ layout: 'fr', catalog, custom });
    expect(de.custom.one).toEqual([{ code: 'KeyY', modifiers: ['ctrl'], label: 'Z' }]);
    expect(fr.custom.one).toEqual([{ code: 'KeyW', modifiers: ['ctrl'], label: 'Z' }]);
    expect(de.custom.missing).toEqual([]);
    expect(de.custom.unknown).toEqual([{ legacy: 'unmapped', reason: 'unknown' }]);
    const applied = planHotkeys({ layout: 'fr', catalog, custom: de.custom });
    expect(applied.custom).toEqual(de.custom);
    expect(applied.bindings.get('two')).toEqual([{ code: 'KeyW', modifiers: ['shift'], label: 'z' }]);
  });

  it('maps shifted legacy US symbols but leaves ambiguous Option glyphs for reassignment', () => {
    expect(profileShortcut('mod+shift+!', 'us')).toEqual({ code: 'Digit1', label: '!', modifiers: ['mod', 'shift'] });
    expect(profileShortcut('shift+?', 'us')).toEqual({ code: 'Slash', label: '?', modifiers: ['shift'] });
    expect(profileShortcut('shift++', 'us')).toEqual({ code: 'Equal', label: '+', modifiers: ['shift'] });
    expect(profileShortcut('alt+å', 'us')).toEqual({ legacy: 'alt+å', reason: 'unknown' });
  });

  it('keeps the first legacy alias per command and reports later conflicts at the compacted index', () => {
    const plan = planHotkeys({
      layout: 'us',
      catalog: [command('one'), command('two')],
      custom: { one: ['s', 'ы', 'я'], two: ['z'] },
    });
    expect(plan.custom.one).toEqual([
      { code: 'KeyS', label: 's', modifiers: [] },
      { legacy: 'я', reason: 'conflict' },
    ]);
    expect(plan.conflicts.get('one')).toEqual(new Set([1]));
  });

  it('rejects both sides of a legacy collision without disabling unrelated alternatives or narrower scopes', () => {
    const catalog = [command('one'), command('two'), command('three', [], { kind: 'widget', typeIds: ['canvas'] })];
    const plan = planHotkeys({
      layout: 'us',
      catalog,
      custom: { one: ['mod+z', 'х'], two: ['ctrl+Я'], three: ['ctrl+z'] },
      isMacOs: false,
    });
    expect(plan.custom.one).toEqual([
      { legacy: 'mod+z', reason: 'conflict' },
      { code: 'BracketLeft', label: 'х', modifiers: [] },
    ]);
    expect(plan.bindings.get('two')).toEqual([{ legacy: 'ctrl+Я', reason: 'conflict' }]);
    expect(plan.conflicts).toEqual(
      new Map([
        ['one', new Set([0])],
        ['two', new Set([0])],
      ])
    );
    expect(planHotkeys({ layout: 'us', catalog, custom: plan.custom }).custom).toEqual(plan.custom);
  });

  it('keeps the custom assignment active when migration or a profile collides with a default', () => {
    const catalog = [command('undo', ['mod+z']), command('action')];
    const preview = planHotkeys({ layout: 'us', catalog, custom: { action: ['ctrl+я'] }, isMacOs: false });
    const action = { code: 'KeyZ', label: 'я', modifiers: ['ctrl'] } as const;
    expect(preview.custom.action).toEqual([action]);
    expect(preview.conflicts.size).toBe(2);
    const custom = { action: [action] };
    const active = planHotkeys({ layout: 'us', catalog, custom, isMacOs: false });
    expect(active.bindings.get('action')).toEqual([action]);
    expect(active.conflicts.size).toBe(2);
    expect(planHotkeys({ layout: 'de', catalog, custom, isMacOs: false }).conflicts.size).toBe(0);
    expect(planHotkeys({ layout: 'us', catalog, custom, isMacOs: true }).conflicts.size).toBe(0);
    expect(shortcutIdentity(action, false)).toBe('ctrl+keyz');
  });
});
