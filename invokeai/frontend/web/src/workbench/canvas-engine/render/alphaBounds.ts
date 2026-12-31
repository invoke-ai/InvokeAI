/**
 * Bounds include every nonzero-alpha pixel, preserving faint content rather than applying the mask-outline solidity
 * threshold.
 */

import type { Rect } from '@workbench/canvas-engine/types';

/** Structural RGBA buffer compatible with ImageData; only alpha is read. */
export interface AlphaPixels {
  readonly data: Uint8ClampedArray;
  readonly height: number;
  readonly width: number;
}

const EMPTY_RECT: Rect = { height: 0, width: 0, x: 0, y: 0 };

const hasNonPositiveDimensions = (pixels: AlphaPixels): boolean => pixels.width <= 0 || pixels.height <= 0;

/** Fail closed: incomplete readback must never be allowed to prove pixel emptiness. */
const assertCompleteBuffer = (pixels: AlphaPixels): void => {
  if (pixels.data.length < pixels.width * pixels.height * 4) {
    throw new RangeError('RGBA pixel buffer is shorter than its dimensions require.');
  }
};

/** The alpha byte of one RGBA pixel read as a native-endian 32-bit word. */
const ALPHA_MASK = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1 ? 0xff000000 : 0x000000ff;

/**
 * One alpha-masked word per pixel, so each test reads a whole pixel. ImageData is always word-aligned; an unaligned
 * buffer is copied once rather than branching per pixel.
 */
const pixelWords = (pixels: AlphaPixels): Uint32Array => {
  const { data } = pixels;
  const count = pixels.width * pixels.height;
  if (data.byteOffset % 4 === 0) {
    return new Uint32Array(data.buffer, data.byteOffset, count);
  }
  return new Uint32Array(data.slice(0, count * 4).buffer);
};

/** True when any pixel has non-zero alpha. Early-exits, so cheaper than {@link alphaBounds}. */
export const hasVisiblePixels = (pixels: AlphaPixels): boolean => {
  if (hasNonPositiveDimensions(pixels)) {
    return false;
  }
  assertCompleteBuffer(pixels);
  const words = pixelWords(pixels);
  for (let index = 0; index < words.length; index += 1) {
    if ((words[index]! & ALPHA_MASK) !== 0) {
      return true;
    }
  }
  return false;
};

/**
 * Tight bounds of the non-transparent pixels, in the BUFFER's own coordinates (the caller translates by its surface
 * origin). Empty rect when every pixel is alpha 0. Edge-inclusive: one opaque pixel yields a 1x1 rect.
 *
 * Scans inward from each edge and stops at the first visible pixel, so the cost tracks the transparent margin rather
 * than the buffer area: a cache that is already tight costs about one row and column per side.
 */
export const alphaBounds = (pixels: AlphaPixels): Rect => {
  if (hasNonPositiveDimensions(pixels)) {
    return EMPTY_RECT;
  }
  assertCompleteBuffer(pixels);
  const { width } = pixels;
  const words = pixelWords(pixels);
  const count = words.length;
  let first = 0;
  while (first < count && (words[first]! & ALPHA_MASK) === 0) {
    first += 1;
  }
  if (first === count) {
    return EMPTY_RECT;
  }
  let last = count - 1;
  while ((words[last]! & ALPHA_MASK) === 0) {
    last -= 1;
  }
  const minY = Math.floor(first / width);
  const maxY = Math.floor(last / width);
  // Every row in [minY, maxY] only needs testing left of the running minX and right of the running maxX.
  let minX = Math.min(first - minY * width, last - maxY * width);
  let maxX = Math.max(first - minY * width, last - maxY * width);
  for (let row = minY * width; row <= maxY * width; row += width) {
    for (let x = 0; x < minX; x += 1) {
      if ((words[row + x]! & ALPHA_MASK) !== 0) {
        minX = x;
        break;
      }
    }
    for (let x = width - 1; x > maxX; x -= 1) {
      if ((words[row + x]! & ALPHA_MASK) !== 0) {
        maxX = x;
        break;
      }
    }
  }
  return { height: maxY - minY + 1, width: maxX - minX + 1, x: minX, y: minY };
};
