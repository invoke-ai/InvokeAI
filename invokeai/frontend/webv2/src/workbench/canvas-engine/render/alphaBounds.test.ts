import type { AlphaPixels } from '@workbench/canvas-engine/render/alphaBounds';

import { isEmpty } from '@workbench/canvas-engine/math/rect';
import { alphaBounds, hasVisiblePixels } from '@workbench/canvas-engine/render/alphaBounds';
import { describe, expect, it } from 'vitest';

const buffer = (width: number, height: number): AlphaPixels & { data: Uint8ClampedArray } => ({
  data: new Uint8ClampedArray(Math.max(0, width * height * 4)),
  height,
  width,
});

const setAlpha = (pixels: AlphaPixels, x: number, y: number, alpha: number): void => {
  pixels.data[(y * pixels.width + x) * 4 + 3] = alpha;
};

describe('alphaBounds', () => {
  it('returns an empty rect for a fully transparent buffer', () => {
    expect(isEmpty(alphaBounds(buffer(10, 10)))).toBe(true);
  });

  it('returns a 1x1 rect at a single opaque pixel', () => {
    const pixels = buffer(10, 10);
    setAlpha(pixels, 3, 5, 255);
    expect(alphaBounds(pixels)).toEqual({ height: 1, width: 1, x: 3, y: 5 });
  });

  it('returns the bounding box of a ring, not the ring itself', () => {
    const pixels = buffer(8, 8);
    for (let i = 2; i <= 5; i += 1) {
      setAlpha(pixels, i, 2, 255);
      setAlpha(pixels, i, 5, 255);
      setAlpha(pixels, 2, i, 255);
      setAlpha(pixels, 5, i, 255);
    }
    expect(alphaBounds(pixels)).toEqual({ height: 4, width: 4, x: 2, y: 2 });
  });

  it('returns the bounding box of an L-shape spanning both extremes', () => {
    const pixels = buffer(6, 6);
    setAlpha(pixels, 0, 5, 255);
    setAlpha(pixels, 5, 5, 255);
    setAlpha(pixels, 0, 0, 255);
    expect(alphaBounds(pixels)).toEqual({ height: 6, width: 6, x: 0, y: 0 });
  });

  it('treats alpha 1 as content', () => {
    const pixels = buffer(4, 4);
    setAlpha(pixels, 1, 2, 1);
    expect(alphaBounds(pixels)).toEqual({ height: 1, width: 1, x: 1, y: 2 });
  });

  it('reads only the alpha channel — opaque RGB with alpha 0 is empty', () => {
    const pixels = buffer(4, 4);
    for (let index = 0; index < pixels.data.length; index += 4) {
      pixels.data[index] = 255;
      pixels.data[index + 1] = 255;
      pixels.data[index + 2] = 255;
    }
    expect(isEmpty(alphaBounds(pixels))).toBe(true);
  });

  it('returns the whole buffer when every pixel is opaque', () => {
    const pixels = buffer(5, 3);
    pixels.data.fill(255);
    expect(alphaBounds(pixels)).toEqual({ height: 3, width: 5, x: 0, y: 0 });
  });

  it('finds the rightmost pixel even when a later row is narrower', () => {
    const pixels = buffer(10, 3);
    setAlpha(pixels, 1, 0, 255);
    setAlpha(pixels, 6, 0, 255);
    setAlpha(pixels, 4, 1, 255);
    setAlpha(pixels, 9, 2, 255);
    expect(alphaBounds(pixels)).toEqual({ height: 3, width: 9, x: 1, y: 0 });
  });

  it('finds a row whose only pixel sits exactly at the running maxX', () => {
    const pixels = buffer(8, 2);
    setAlpha(pixels, 5, 0, 255);
    setAlpha(pixels, 5, 1, 255);
    expect(alphaBounds(pixels)).toEqual({ height: 2, width: 1, x: 5, y: 0 });
  });

  it('returns an empty rect for non-positive dimensions', () => {
    expect(isEmpty(alphaBounds(buffer(0, 0)))).toBe(true);
    expect(isEmpty(alphaBounds({ data: new Uint8ClampedArray(0), height: 4, width: -1 }))).toBe(true);
  });

  it('rejects a buffer too short to describe its dimensions', () => {
    expect(() => alphaBounds({ data: new Uint8ClampedArray(4 * 4 * 4 - 1), height: 4, width: 4 })).toThrow(
      'RGBA pixel buffer is shorter than its dimensions require.'
    );
  });

  it('ignores bytes beyond width * height * 4', () => {
    const pixels: AlphaPixels = { data: new Uint8ClampedArray(4 * 4 * 4 + 64), height: 4, width: 4 };
    pixels.data.fill(255, 4 * 4 * 4);
    expect(isEmpty(alphaBounds(pixels))).toBe(true);
  });

  it('matches a whole-buffer reference scan on random sparse buffers, word-aligned or not', () => {
    let seed = 7;
    const random = (limit: number): number => {
      seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648;
      return seed % limit;
    };
    for (let trial = 0; trial < 400; trial += 1) {
      const width = 1 + random(24);
      const height = 1 + random(24);
      const shift = trial % 2;
      const data = new Uint8ClampedArray(width * height * 4 + shift).subarray(shift);
      for (let dot = random(6); dot > 0; dot -= 1) {
        data[random(width * height) * 4 + 3] = 1 + random(255);
      }
      let reference = { maxX: -1, maxY: -1, minX: width, minY: height };
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          if (data[(y * width + x) * 4 + 3] !== 0) {
            reference = {
              maxX: Math.max(reference.maxX, x),
              maxY: Math.max(reference.maxY, y),
              minX: Math.min(reference.minX, x),
              minY: Math.min(reference.minY, y),
            };
          }
        }
      }
      const expected =
        reference.maxX < 0
          ? { height: 0, width: 0, x: 0, y: 0 }
          : {
              height: reference.maxY - reference.minY + 1,
              width: reference.maxX - reference.minX + 1,
              x: reference.minX,
              y: reference.minY,
            };
      expect(alphaBounds({ data, height, width })).toEqual(expected);
    }
  });
});

describe('hasVisiblePixels', () => {
  it('agrees with alphaBounds emptiness across representative buffers', () => {
    const single = buffer(6, 6);
    setAlpha(single, 5, 0, 1);
    const opaque = buffer(3, 3);
    opaque.data.fill(255);
    const cases: AlphaPixels[] = [buffer(6, 6), single, opaque, buffer(0, 0)];
    for (const pixels of cases) {
      expect(hasVisiblePixels(pixels)).toBe(!isEmpty(alphaBounds(pixels)));
    }
  });

  it('finds alpha in the final pixel', () => {
    const pixels = buffer(4, 4);
    setAlpha(pixels, 3, 3, 1);
    expect(hasVisiblePixels(pixels)).toBe(true);
  });

  it('rejects a buffer too short to prove that it has no visible pixels', () => {
    expect(() => hasVisiblePixels({ data: new Uint8ClampedArray(4 * 4 * 4 - 1), height: 4, width: 4 })).toThrow(
      'RGBA pixel buffer is shorter than its dimensions require.'
    );
  });
});
