import { describe, expect, it } from 'vitest';

import {
  setWarpGrid,
  splitWarp,
  toggleWarpAnchorsIndependent,
  toggleWarpSelectionLink,
  warpGridOf,
  warpSelectionFacts,
} from './warpEdits';
import { createWarp } from './warpMap';

const DOMAIN = { height: 100, width: 100, x: 0, y: 0 };

describe('warp selection facts', () => {
  // A 3 × 3 grid has 4 × 4 anchors: 0 is a corner, 1 sits on the top edge on a vertical split, 5 is interior.
  const grid = setWarpGrid(createWarp(DOMAIN), 3, 3);

  it('tells which selection commands apply', () => {
    expect(warpSelectionFacts(grid, [0])).toEqual({ canLink: false, canRemoveSplit: false, linked: false });
    expect(warpSelectionFacts(grid, [0, 1])).toEqual({ canLink: true, canRemoveSplit: true, linked: true });
    expect(warpSelectionFacts(createWarp(DOMAIN), [0, 1, 2, 3])).toEqual({
      canLink: false,
      canRemoveSplit: false,
      linked: false,
    });
  });

  it('reports mixed handles when only some selected anchors are independent', () => {
    const warp = toggleWarpAnchorsIndependent(grid, [5]);
    expect(warpSelectionFacts(warp, [5]).linked).toBe(false);
    expect(warpSelectionFacts(warp, [0, 5, 6]).linked).toBe('mixed');
  });

  it('links a mixed selection, then unlinks it once every anchor is linked', () => {
    const mixed = toggleWarpAnchorsIndependent(grid, [5]);
    const linked = toggleWarpSelectionLink(mixed, [0, 5, 6]);
    expect(linked.mesh!.independent.slice(5, 7)).toEqual([false, false]);
    expect(linked.mesh!.independent[0]).toBe(true);
    const unlinked = toggleWarpSelectionLink(linked, [0, 5, 6]);
    expect(unlinked.mesh!.independent.slice(5, 7)).toEqual([true, true]);
  });
});

describe('warp grid', () => {
  it('counts patches and whether the splits are evenly spaced', () => {
    expect(warpGridOf(createWarp(DOMAIN))).toEqual({ cols: 1, rows: 1, uniform: true });
    expect(warpGridOf(setWarpGrid(createWarp(DOMAIN), 4, 2))).toEqual({ cols: 4, rows: 2, uniform: true });
    expect(warpGridOf(splitWarp(createWarp(DOMAIN), { x: 0.3, y: 0.5 }, 'crosswise'))).toEqual({
      cols: 2,
      rows: 2,
      uniform: false,
    });
  });
});
