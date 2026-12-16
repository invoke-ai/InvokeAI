import { describe, expect, it } from 'vitest';

import {
  fitPps,
  formatTimecode,
  parseTimecode,
  MAX_PPS,
  MIN_PPS,
  ppsToSlider,
  pxToTicks,
  rulerSteps,
  sliderToPps,
  snapDelta,
  ticksToPx,
} from './timelineScale';

const SECOND = 720_000;
const FPS_24 = { den: 1, num: 24 };
const NTSC_30 = { den: 1001, num: 30_000 };

describe('time and pixels', () => {
  it('convert both ways at the zoom', () => {
    expect(ticksToPx(2 * SECOND, 40)).toBe(80);
    expect(pxToTicks(80, 40)).toBe(2 * SECOND);
    expect(pxToTicks(ticksToPx(12_345, 37), 37)).toBe(12_345);
  });

  it('map the zoom slider logarithmically over 6-200 px/s', () => {
    expect(sliderToPps(0)).toBe(MIN_PPS);
    expect(sliderToPps(1)).toBeCloseTo(MAX_PPS);
    expect(sliderToPps(0.5)).toBeCloseTo(Math.sqrt(MIN_PPS * MAX_PPS));
    expect(ppsToSlider(sliderToPps(0.3))).toBeCloseTo(0.3);
    expect(ppsToSlider(1000)).toBe(1);
  });

  it('fit the sequence into the view within the zoom range', () => {
    expect(fitPps(800, 20 * SECOND)).toBe(40);
    expect(fitPps(800, 3600 * SECOND)).toBe(MIN_PPS);
    expect(fitPps(800, 0)).toBe(MAX_PPS);
  });
});

describe('ruler steps', () => {
  it('space labels at least 64 px apart and show frames once they are 6 px wide', () => {
    expect(rulerSteps(160, FPS_24)).toEqual({ label: SECOND, minor: SECOND / 24 });
    expect(rulerSteps(100, FPS_24)).toEqual({ label: SECOND, minor: SECOND / 4 });
    expect(rulerSteps(40, FPS_24)).toEqual({ label: 2 * SECOND, minor: SECOND / 4 });
    expect(rulerSteps(6, null)).toEqual({ label: 15 * SECOND, minor: SECOND });
  });

  it('skip frame ticks that do not divide a second', () => {
    expect(rulerSteps(160, NTSC_30).minor).toBe(SECOND / 4);
  });

  it('format timecode with frames, or hundredths without a rate', () => {
    expect(formatTimecode(61 * SECOND + 5 * (SECOND / 24), FPS_24)).toBe('01:01.05');
    expect(formatTimecode(SECOND / 2, null)).toBe('00:00.50');
  });
});

describe('snapDelta', () => {
  it('moves the nearest edge onto a target within the threshold', () => {
    expect(snapDelta(95, [0, 50], [100, 200], 10)).toBe(100);
    expect(snapDelta(147, [0, 50], [100, 200], 10)).toBe(150);
    expect(snapDelta(120, [0, 50], [100, 200], 10)).toBe(120);
  });
});

describe('parseTimecode', () => {
  it.each([
    ['24', { den: 1, num: 24 }],
    ['25', { den: 1, num: 25 }],
    ['29.97', { den: 1001, num: 30000 }],
  ])('reads back every frame it shows at %s fps', (_name, fps) => {
    const frame = (SECOND * fps.den) / fps.num;
    for (let index = 0; index < 4000; index += 7) {
      expect(parseTimecode(formatTimecode(index * frame, fps), fps)).toBe(index * frame);
    }
  });

  it('takes unpadded fields and refuses what no frame shows', () => {
    const fps = { den: 1, num: 24 };
    expect(parseTimecode(' 0:1.5 ', fps)).toBe(SECOND + 5 * (SECOND / 24));
    expect(parseTimecode('00:01.24', fps)).toBeNull();
    expect(parseTimecode('00:61.00', fps)).toBeNull();
    expect(parseTimecode('1.5', fps)).toBeNull();
    // Past what a tick count holds exactly.
    expect(parseTimecode('999999999999:00.00', fps)).toBeNull();
  });
});
