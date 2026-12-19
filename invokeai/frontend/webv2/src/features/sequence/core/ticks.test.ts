import { describe, expect, it } from 'vitest';

import { isAllowedFps, nearestAllowedFps, snapToFrame } from './ticks';

describe('snapToFrame', () => {
  it('rounds to the nearest whole frame', () => {
    expect(snapToFrame(44_000, { den: 1, num: 24 })).toBe(30_000);
    expect(snapToFrame(46_000, { den: 1, num: 24 })).toBe(60_000);
    // A 29.97 fps frame is exactly 24 024 ticks.
    expect(snapToFrame(720_000, { den: 1001, num: 30000 })).toBe(30 * 24_024);
  });
});

describe('frame rates', () => {
  it.each([
    [{ den: 1, num: 24 }, true],
    [{ den: 1001, num: 30000 }, true],
    [{ den: 1, num: 14 }, false],
    [{ den: 1, num: 7 }, false],
  ])('allows %o: %s', (fps, allowed) => {
    expect(isAllowedFps(fps)).toBe(allowed);
  });

  it.each([
    [29.97, { den: 1001, num: 30000 }],
    [23.976, { den: 1001, num: 24000 }],
    [59.94, { den: 1001, num: 60000 }],
    [24, { den: 1, num: 24 }],
    [25, { den: 1, num: 25 }],
    [30, { den: 1, num: 30 }],
    [16, { den: 1, num: 16 }],
    [14, { den: 1, num: 15 }],
    [0.5, { den: 1, num: 1 }],
    [1e9, { den: 1, num: 240 }],
    [Infinity, null],
    [Number.NaN, null],
    [0, null],
    [-24, null],
  ])('maps %s fps to %o', (rate, fps) => {
    expect(nearestAllowedFps(rate)).toEqual(fps);
  });
});
