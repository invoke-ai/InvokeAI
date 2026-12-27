/**
 * Display-only control transparency matches legacy LightnessToAlphaFilter: alpha becomes min(existing alpha, (min RGB +
 * max RGB)/2), dropping dark backgrounds. Generation omits this effect and composites the control image at full
 * opacity.
 */

import type { Rect } from '@workbench/canvas-engine/types';

import type { RasterBackend, RasterSurface } from './raster';

/** In-place RGBA alpha = min(existing alpha, HSL lightness); RGB is unchanged. */
export const applyLightnessToAlpha = (data: Uint8ClampedArray): void => {
  for (let i = 0; i + 3 < data.length; i += 4) {
    const a = data[i + 3]!;
    if (a === 0) {
      continue;
    }
    const r = data[i]!;
    const g = data[i + 1]!;
    const b = data[i + 2]!;
    const min = r < g ? (r < b ? r : b) : g < b ? g : b;
    const max = r > g ? (r > b ? r : b) : g > b ? g : b;
    const lightness = (min + max) * 0.5;
    if (lightness < a) {
      data[i + 3] = lightness;
    }
  }
};

/** `region` (surface-local) refreshes only that rect of a same-size `target`; null rebuilds the whole surface. */
export const renderControlTransparency = (
  backend: RasterBackend,
  cache: RasterSurface,
  width: number,
  height: number,
  target: RasterSurface | null = null,
  region: Rect | null = null
): RasterSurface => {
  const out = target ?? backend.createSurface(width, height);
  const resized = out.width !== width || out.height !== height;
  if (resized) {
    out.resize(width, height);
  }
  const rect = !resized && target && region ? region : { height, width, x: 0, y: 0 };
  if (rect.width <= 0 || rect.height <= 0) {
    return out;
  }
  const ctx = out.ctx;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = 'source-over';
  // Reading the source directly skips a draw-then-readback through `out`; pixels past the source read transparent.
  const imageData = cache.ctx.getImageData(rect.x, rect.y, rect.width, rect.height);
  applyLightnessToAlpha(imageData.data);
  ctx.putImageData(imageData, rect.x, rect.y);
  return out;
};
