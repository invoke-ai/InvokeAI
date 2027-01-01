/** Raster sizes the warp kernel accepts; warp validity keeps every layer-local bake inside them. */

export const MAX_WARP_SOURCE_PIXELS = 8192 * 8192;
export const MAX_WARP_OUTPUT_PIXELS = 8192 * 8192;
/** Bounds a single row, so band scratch stays small for the long thin sizes the pixel caps allow. */
export const MAX_WARP_SIDE = 16_384;

export const isWarpSizeWithinLimits = (width: number, height: number, maxPixels: number): boolean =>
  width <= MAX_WARP_SIDE && height <= MAX_WARP_SIDE && width * height <= maxPixels;
