import { TICKS_PER_SECOND } from './ticks';

// The render fades every clip edge it is not given a fade for over this long, so the drawing does too.
const EDGE_FADE_TICKS = TICKS_PER_SECOND / 200;

/** The part of an audio clip a waveform draws, with the level changes the render applies to it. */
export interface WaveformSpan {
  /** Source time of the clip's first tick. */
  in: number;
  /** Clip length in ticks. */
  length: number;
  gainDb?: number;
  fadeIn?: number;
  fadeOut?: number;
}

/** Amplitude factor `offset` ticks into the clip: gain times linear fade ramps, as the render's `volume` and `afade`. */
export const clipEnvelope = (span: WaveformSpan, offset: number): number => {
  const fadeIn = Math.min(span.fadeIn || EDGE_FADE_TICKS, span.length);
  const fadeOut = Math.min(span.fadeOut || EDGE_FADE_TICKS, span.length);
  const ramp = Math.min(1, offset / fadeIn, (span.length - offset) / fadeOut);
  return 10 ** ((span.gainDb ?? 0) / 20) * Math.max(0, ramp);
};

export interface WaveformView {
  pps: number;
  /** The clip-relative CSS px range drawn. */
  fromPx: number;
  toPx: number;
  devicePixelRatio: number;
}

/**
 * One height per device-pixel column of [fromPx, toPx), 0..1: the loudest peak bucket the column covers (the bucket
 * under it when zoomed past one bucket per column) times the clip's envelope at the column's middle.
 */
export const waveformColumns = (
  peaks: Uint8Array,
  peaksPerSecond: number,
  span: WaveformSpan,
  view: WaveformView
): Float32Array => {
  const { devicePixelRatio: dpr, pps } = view;
  const columns = new Float32Array(Math.max(0, Math.round((view.toPx - view.fromPx) * dpr)));
  const ticksPerPx = TICKS_PER_SECOND / pps;
  const bucketsPerTick = peaksPerSecond / TICKS_PER_SECOND;
  for (let column = 0; column < columns.length; column += 1) {
    const x0 = view.fromPx + column / dpr;
    const x1 = x0 + 1 / dpr;
    const first = Math.floor((span.in + x0 * ticksPerPx) * bucketsPerTick);
    const end = Math.min(peaks.length, Math.max(first + 1, Math.ceil((span.in + x1 * ticksPerPx) * bucketsPerTick)));
    let peak = 0;
    for (let bucket = Math.max(0, first); bucket < end; bucket += 1) {
      peak = Math.max(peak, peaks[bucket]!);
    }
    columns[column] = Math.min(1, (peak / 255) * clipEnvelope(span, ((x0 + x1) / 2) * ticksPerPx));
  }
  return columns;
};
