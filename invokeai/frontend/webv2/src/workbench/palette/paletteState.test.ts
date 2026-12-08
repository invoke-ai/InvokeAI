import { describe, expect, it, vi } from 'vitest';

import {
  changePaletteSelection,
  commitPaletteQuery,
  createInitialPaletteState,
  enterPaletteActions,
  enterPaletteScope,
  enterPaletteStage,
  leavePaletteOverlay,
  replacePaletteQuery,
  returnPaletteToRoot,
} from './paletteState';

describe('palette state transitions', () => {
  it('replaces and commits a query without preserving a stale selection', () => {
    const selected = changePaletteSelection(createInitialPaletteState(), 'row-1');
    const typed = replacePaletteQuery(selected, 'sunset');

    expect(typed).toEqual({ activeRowId: null, debouncedQuery: '', mode: { kind: 'root' }, query: 'sunset' });
    expect(commitPaletteQuery(typed, 'sunset')).toEqual({ ...typed, debouncedQuery: 'sunset' });
  });

  it('enters scopes and stages with complete, non-contradictory state', () => {
    expect(enterPaletteScope('images', 'cats')).toEqual({
      activeRowId: null,
      debouncedQuery: 'cats',
      mode: { kind: 'scoped', providerKey: 'images' },
      query: 'cats',
    });

    const stage = { options: [{ apply: vi.fn(), id: 'dark', isCurrent: true, label: 'Dark' }], title: 'Theme' };
    expect(enterPaletteStage(stage, 'stage:dark')).toEqual({
      activeRowId: 'stage:dark',
      debouncedQuery: '',
      mode: { kind: 'stage', stage },
      query: '',
    });
  });

  it('restores the exact results an action list was opened from', () => {
    const target = { group: 'Images', id: 'image:1', isPersistentRecent: true, run: vi.fn(), title: 'Cat' };
    // The typed query is still debouncing: the list returns to what it showed, not to an unsearched draft.
    const scoped = replacePaletteQuery(enterPaletteScope('images', 'cat'), 'cats');
    const actions = enterPaletteActions(scoped, target, { activeRowId: 'image:1', debouncedQuery: 'cat' });

    expect(actions).toMatchObject({ activeRowId: null, debouncedQuery: '', query: '' });
    expect(leavePaletteOverlay(actions)).toEqual({
      activeRowId: 'image:1',
      debouncedQuery: 'cat',
      mode: { kind: 'scoped', providerKey: 'images' },
      query: 'cats',
    });
    expect(leavePaletteOverlay(enterPaletteScope('images', 'cat'))).toEqual(createInitialPaletteState());
  });

  it('returns to a fresh root state', () => {
    expect(returnPaletteToRoot()).toEqual(createInitialPaletteState());
  });

  it('preserves state identity when the requested row is already selected', () => {
    const state = changePaletteSelection(createInitialPaletteState(), 'row-1');

    expect(changePaletteSelection(state, 'row-1')).toBe(state);
  });
});
