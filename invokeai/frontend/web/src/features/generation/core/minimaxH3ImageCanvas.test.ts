import { describe, expect, it } from 'vitest';

import { getMiniMaxH3ImageCanvasSize } from './minimaxH3ImageCanvas';

describe('getMiniMaxH3ImageCanvasSize', () => {
  // `tests/backend/minimax_h3_image/test_packing.py::test_generation_canvas_size_table`, as (height, width) there.
  it.each([
    [2048, 2048, 2048, 2048],
    [1024, 1024, 2048, 2048],
    [512, 512, 2048, 2048],
    [768, 1024, 1760, 2368],
    [4096, 4096, 4096, 4096],
    [3000, 3000, 3008, 3008],
    // The table's 6464 is capped at the node's 6272.
    [1000, 100, 6272, 640],
    [1, 1, 2048, 2048],
  ])('puts a %i x %i request (width x height) on a %i x %i canvas', (width, height, canvasWidth, canvasHeight) => {
    expect(getMiniMaxH3ImageCanvasSize({ height, width }, 32, 6272)).toEqual({
      height: canvasHeight,
      width: canvasWidth,
    });
  });

  it('rounds a half-grid side to the even multiple, as Python does', () => {
    // 2064 / 32 = 64.5 -> 64 (Python round), where Math.round gives 65; 2096 / 32 = 65.5 -> 66.
    expect(getMiniMaxH3ImageCanvasSize({ height: 2048, width: 2064 }, 32, 6272)).toEqual({ height: 2048, width: 2048 });
    expect(getMiniMaxH3ImageCanvasSize({ height: 2048, width: 2096 }, 32, 6272)).toEqual({ height: 2048, width: 2112 });
  });
});
