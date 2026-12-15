import { describe, expect, it } from 'vitest';

import type { WarpQuad } from './warpContracts';

import { dragQuadCorner, dragQuadEdge } from './warpQuad';

const square: WarpQuad = [
  { x: 0, y: 0 },
  { x: 100, y: 0 },
  { x: 100, y: 100 },
  { x: 0, y: 100 },
];

describe('dragQuadCorner', () => {
  it('moves the corner freely, or along the dominant axis', () => {
    expect(dragQuadCorner(square, 'se', { x: 10, y: -4 }, { constraint: 'free', mirror: false })[2]).toEqual({
      x: 110,
      y: 96,
    });
    expect(dragQuadCorner(square, 'se', { x: 10, y: -4 }, { constraint: 'axis', mirror: false })[2]).toEqual({
      x: 110,
      y: 100,
    });
  });

  it('slides along the adjacent side it moves most along, and mirrors the diagonal corner', () => {
    const quad = dragQuadCorner(square, 'ne', { x: 3, y: 20 }, { constraint: 'side', mirror: true });
    expect(quad).toEqual([
      { x: 0, y: 0 },
      { x: 100, y: 20 },
      { x: 100, y: 100 },
      { x: 0, y: 80 },
    ]);
  });

  it('perspective moves the partner on the dragged side the opposite way', () => {
    const quad = dragQuadCorner(square, 'nw', { x: 15, y: 2 }, { constraint: 'perspective', mirror: true });
    expect(quad).toEqual([
      { x: 15, y: 0 },
      { x: 85, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ]);
  });
});

describe('dragQuadEdge', () => {
  it('moves both corners freely, or slides them along the edge with the opposite edge mirrored', () => {
    expect(dragQuadEdge(square, 'e', { x: 10, y: 5 }, { constraint: 'free', mirror: false })).toEqual([
      { x: 0, y: 0 },
      { x: 110, y: 5 },
      { x: 110, y: 105 },
      { x: 0, y: 100 },
    ]);
    expect(dragQuadEdge(square, 'n', { x: 10, y: 5 }, { constraint: 'slide', mirror: true })).toEqual([
      { x: 10, y: 0 },
      { x: 110, y: 0 },
      { x: 90, y: 100 },
      { x: -10, y: 100 },
    ]);
  });
});
