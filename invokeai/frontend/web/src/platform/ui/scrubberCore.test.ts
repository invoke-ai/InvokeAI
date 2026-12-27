import { describe, expect, it } from 'vitest';

import { getTickValues } from './scrubberCore';

describe('getTickValues', () => {
  it.each([
    ['one per step on a short track', [1, 6, 1], [2, 3, 4, 5]],
    ['tens on a percentage', [0, 100, 1], [10, 20, 30, 40, 50, 60, 70, 80, 90]],
    ['round decimals', [-1, 2, 0.05], [-0.5, 0, 0.5, 1, 1.5]],
    ['pixel sizes', [64, 2048, 8], [256, 512, 768, 1024, 1280, 1536, 1792]],
    ['whole steps when no round interval fits', [0, 60, 3], [6, 12, 18, 24, 30, 36, 42, 48, 54]],
    ['steps from the minimum when round values are off the grid', [9, 121, 8], [25, 41, 57, 73, 89, 105]],
    ['nothing on an empty track', [5, 5, 1], []],
  ] as const)('puts %s', (_, [min, max, step], expected) => {
    expect(getTickValues(min, max, step)).toEqual(expected);
  });

  it('follows 1-2-5 on a log track', () => {
    expect(getTickValues(1, 600, 1, true)).toEqual([2, 5, 10, 20, 50, 100, 200, 500]);
  });
});
