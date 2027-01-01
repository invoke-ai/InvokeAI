import { describe, expect, it } from 'vitest';

import type { WarpQuad } from './warpContracts';

import { applyHomography, invertHomography, squareToQuad } from './homography';

describe('squareToQuad', () => {
  const quad: WarpQuad = [
    { x: 10, y: 5 },
    { x: 130, y: 20 },
    { x: 110, y: 90 },
    { x: -5, y: 70 },
  ];

  it('maps the unit square onto the quad and inverts back', () => {
    const h = squareToQuad(quad)!;
    const unit = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
    ];
    unit.forEach((p, i) => {
      const q = applyHomography(h, p);
      expect(q.x).toBeCloseTo(quad[i]!.x, 9);
      expect(q.y).toBeCloseTo(quad[i]!.y, 9);
    });
    const inside = { x: 0.3, y: 0.7 };
    const back = applyHomography(invertHomography(h)!, applyHomography(h, inside));
    expect(back.x).toBeCloseTo(inside.x, 12);
    expect(back.y).toBeCloseTo(inside.y, 12);
  });

  it('refuses a quad collapsed onto a line', () => {
    expect(
      squareToQuad([
        { x: 0, y: 0 },
        { x: 1, y: 1 },
        { x: 2, y: 2 },
        { x: 3, y: 3 },
      ])
    ).toBeNull();
  });
});
