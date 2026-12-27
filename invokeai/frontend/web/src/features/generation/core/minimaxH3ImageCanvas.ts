/** `invokeai/backend/minimax_h3_image/packing.py`: below this area the model renders poorly, so a larger canvas is used. */
const MIN_GENERATION_AREA = 2048 * 2048;

/** Python's `round`: halves go to the even neighbour, which `Math.round` does not do. */
const roundHalfToEven = (value: number): number => {
  const floor = Math.floor(value);
  const diff = value - floor;

  if (diff === 0.5) {
    return floor % 2 === 0 ? floor : floor + 1;
  }

  return diff < 0.5 ? floor : floor + 1;
};

/**
 * The canvas a `width x height` image is generated on, as `generation_canvas_size` computes it: an image below 2048 x
 * 2048 pixels grows at its aspect ratio, and both sides round to the grid. Each side is capped at `max`, the most the
 * denoise node accepts, which bends the ratio only for extreme shapes.
 */
export const getMiniMaxH3ImageCanvasSize = (
  size: { width: number; height: number },
  grid: number,
  max: number
): { width: number; height: number } => {
  const scale = Math.max(1, Math.sqrt(MIN_GENERATION_AREA / (size.width * size.height)));
  const toGrid = (side: number) => Math.min(max, Math.max(grid, roundHalfToEven((side * scale) / grid) * grid));

  return { height: toGrid(size.height), width: toGrid(size.width) };
};
