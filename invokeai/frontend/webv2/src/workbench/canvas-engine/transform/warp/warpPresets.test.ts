import type { Vec2 } from '@workbench/canvas-engine/types';

import { describe, expect, it } from 'vitest';

import { isMeshIdentity } from './warpMesh';
import { presetMesh, WARP_STYLES } from './warpPresets';

const size = { height: 60, width: 150 };

/** Row-major 4 × 4 net, rows and columns swapped along with x and y. */
const transpose = (points: readonly Vec2[]): Vec2[] =>
  points.map((_, k) => {
    const p = points[(k % 4) * 4 + Math.floor(k / 4)]!;
    return { x: p.y, y: p.x };
  });

/** The top edge's Bezier at its middle. */
const topMiddle = (points: readonly Vec2[]): Vec2 => {
  const [a, b, c, d] = points as [Vec2, Vec2, Vec2, Vec2];
  return { x: (a.x + 3 * b.x + 3 * c.x + d.x) / 8, y: (a.y + 3 * b.y + 3 * c.y + d.y) / 8 };
};

describe('presetMesh', () => {
  it.each(WARP_STYLES)('%s is the identity at zero and finite at the extremes', (style) => {
    for (const orientation of ['horizontal', 'vertical'] as const) {
      expect(isMeshIdentity(presetMesh({ bend: 0, horizontal: 0, orientation, style, vertical: 0 }, size))).toBe(true);
      for (const bend of [-100, 100]) {
        const mesh = presetMesh({ bend, horizontal: bend, orientation, style, vertical: -bend }, size);
        expect(mesh.points).toHaveLength(16);
        expect(mesh.points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
        expect(isMeshIdentity(presetMesh({ bend, horizontal: 0, orientation, style, vertical: 0 }, size))).toBe(false);
      }
    }
  });

  it('bends vertically as the transpose of the horizontal style on the swapped box; Twist ignores orientation', () => {
    const swapped = { height: size.width, width: size.height };
    for (const style of WARP_STYLES) {
      const preset = { bend: 40, horizontal: 0, style, vertical: 0 };
      const vertical = presetMesh({ ...preset, orientation: 'vertical' }, size).points;
      const expected =
        style === 'twist'
          ? presetMesh({ ...preset, orientation: 'horizontal' }, size).points
          : transpose(presetMesh({ ...preset, orientation: 'horizontal' }, swapped).points);
      expect(vertical).toEqual(expected.map((p) => ({ x: expect.closeTo(p.x, 12), y: expect.closeTo(p.y, 12) })));
    }
  });

  it('lifts the top of an Arc at a positive bend and lowers it at a negative one', () => {
    const arc = (bend: number) =>
      topMiddle(presetMesh({ bend, horizontal: 0, orientation: 'horizontal', style: 'arc', vertical: 0 }, size).points);
    expect(arc(50).y).toBeLessThan(0);
    expect(arc(-50).y).toBeGreaterThan(0);
  });
});
