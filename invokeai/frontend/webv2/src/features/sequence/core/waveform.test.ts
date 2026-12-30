import { describe, expect, it } from 'vitest';

import { clipEnvelope, waveformColumns, type WaveformSpan, type WaveformView } from './waveform';

const SECOND = 720_000;
const BUCKET = SECOND / 100;
// Long enough that its fade-out never reaches the columns drawn.
const SPAN: WaveformSpan = { in: 0, length: 100 * SECOND };
const VIEW: WaveformView = { devicePixelRatio: 1, fromPx: 0, pps: 100, toPx: 4 };

const columns = (peaks: number[], span: Partial<WaveformSpan>, view: Partial<WaveformView>) =>
  [...waveformColumns(Uint8Array.from(peaks), 100, { ...SPAN, ...span }, { ...VIEW, ...view })].map(
    (level) => Math.round(level * 1000) / 1000
  );

describe('waveformColumns', () => {
  it('draws one bucket per column at 100 px/s and the loudest of each pair at 50 px/s', () => {
    expect(columns([255, 51, 102, 0], {}, {})).toEqual([1, 0.2, 0.4, 0]);
    expect(columns([51, 255, 0, 102], {}, { pps: 50, toPx: 2 })).toEqual([1, 0.4]);
  });

  it('repeats the bucket under each column when zoomed past 100 px/s', () => {
    // At 400 px/s a bucket is 4 px; starting at 4 px keeps the clip's edge fade out of the way.
    expect(columns([0, 255, 0], {}, { fromPx: 4, pps: 400, toPx: 12 })).toEqual([1, 1, 1, 1, 0, 0, 0, 0]);
  });

  it('covers both buckets a column straddles when the clip starts mid-bucket', () => {
    expect(columns([0, 255, 0, 0], { in: BUCKET / 2 }, { toPx: 3 })).toEqual([1, 1, 0]);
  });

  it('draws device-pixel columns from the window start, and nothing past the table', () => {
    expect(columns([0, 0, 255], {}, { devicePixelRatio: 2, fromPx: 2, toPx: 4 })).toEqual([1, 1, 0, 0]);
  });

  it('scales by gain and clips at full height', () => {
    expect(columns([255, 102], { gainDb: 20 * Math.log10(0.5) }, { toPx: 2 })).toEqual([0.5, 0.2]);
    expect(columns([255, 102], { gainDb: 6 }, { toPx: 2 })[0]).toBe(1);
  });
});

describe('clipEnvelope', () => {
  const span = { in: 0, length: 10 * SECOND };

  it('ramps linearly over the fade-in and fade-out', () => {
    const faded = { ...span, fadeIn: SECOND, fadeOut: 2 * SECOND };
    expect(clipEnvelope(faded, 0)).toBe(0);
    expect(clipEnvelope(faded, SECOND / 2)).toBe(0.5);
    expect(clipEnvelope(faded, 5 * SECOND)).toBe(1);
    expect(clipEnvelope(faded, 9 * SECOND)).toBe(0.5);
    expect(clipEnvelope(faded, 10 * SECOND)).toBe(0);
  });

  it("fades the edges over the render's 5 ms when the clip has no fades", () => {
    expect(clipEnvelope(span, SECOND / 400)).toBe(0.5);
    expect(clipEnvelope(span, SECOND / 100)).toBe(1);
  });

  it('applies gain on top of a fade', () => {
    expect(clipEnvelope({ ...span, fadeIn: SECOND, gainDb: 20 * Math.log10(2) }, SECOND / 4)).toBeCloseTo(0.5);
  });
});
