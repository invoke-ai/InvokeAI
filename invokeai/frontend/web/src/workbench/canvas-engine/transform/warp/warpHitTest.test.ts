import type { Mat2d } from '@workbench/canvas-engine/types';

import { describe, expect, it } from 'vitest';

import type { LayerWarp } from './warpContracts';

import { splitWarp } from './warpEdits';
import { warpTargetAt } from './warpHitTest';
import { createWarp } from './warpMap';
import { anchorIndex } from './warpMesh';

const toScreen: Mat2d = { a: 2, b: 0, c: 0, d: 2, e: 5, f: 5 };

describe('warpTargetAt', () => {
  it('quad modes: corners over edges, then inside, else nothing', () => {
    const warp = createWarp({ height: 10, width: 10, x: 0, y: 0 });
    const at = (x: number, y: number) =>
      warpTargetAt({ mode: 'distort', point: { x, y }, selection: [], toScreen, warp });
    expect(at(10, 6)).toEqual({ corner: 'nw', kind: 'corner' });
    expect(at(15, 3)).toEqual({ edge: 'n', kind: 'edge' });
    expect(at(15, 15)).toEqual({ kind: 'inside' });
    expect(at(60, 60)).toBeNull();
  });

  it('warp mode: selected handles, anchors, other handles, split lines, then the surface', () => {
    const warp: LayerWarp = splitWarp(
      createWarp({ height: 30, width: 30, x: 0, y: 0 }),
      { x: 0.5, y: 0.5 },
      'vertical'
    );
    const mesh = warp.mesh!;
    const nw = anchorIndex(mesh, 0, 0);
    const at = (x: number, y: number, selection: number[] = []) =>
      warpTargetAt({ mode: 'warp', point: { x, y }, selection, toScreen, warp });

    expect(at(9, 5)).toEqual({ anchorIndex: nw, kind: 'anchor' });
    expect(at(9, 5, [nw])).toEqual({ controlIndex: 1, kind: 'handle' });
    expect(at(15, 9)).toEqual({ controlIndex: 1, kind: 'handle' });

    const line = at(36, 35);
    expect(line).toMatchObject({ axis: 'u', kind: 'line', lineIndex: 1 });
    expect(line?.kind === 'line' && line.frame.x).toBe(0.5);

    const surface = at(50, 47);
    expect(surface?.kind).toBe('surface');
    if (surface?.kind === 'surface') {
      expect(surface.frame.x).toBeCloseTo(0.75, 9);
      expect(surface.frame.y).toBeCloseTo(0.7, 9);
    }
    expect(at(90, 90)).toBeNull();
  });
});
