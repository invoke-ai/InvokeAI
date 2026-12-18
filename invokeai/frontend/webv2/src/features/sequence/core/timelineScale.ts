import type { FrameRate } from './ticks';

import { TICKS_PER_SECOND } from './ticks';

export const MIN_PPS = 6;
export const MAX_PPS = 160;

export const clampPps = (pps: number): number => Math.min(MAX_PPS, Math.max(MIN_PPS, pps));

export const ticksToPx = (ticks: number, pps: number): number => (ticks / TICKS_PER_SECOND) * pps;

export const pxToTicks = (px: number, pps: number): number => Math.round((px / pps) * TICKS_PER_SECOND);

/** The zoom slider is logarithmic: equal slider steps scale pixels per second by equal ratios. */
export const ppsToSlider = (pps: number): number => Math.log(clampPps(pps) / MIN_PPS) / Math.log(MAX_PPS / MIN_PPS);

export const sliderToPps = (position: number): number => clampPps(MIN_PPS * (MAX_PPS / MIN_PPS) ** position);

export const fitPps = (viewPx: number, durationTicks: number): number =>
  durationTicks > 0 ? clampPps(viewPx / (durationTicks / TICKS_PER_SECOND)) : MAX_PPS;

const LABEL_SECONDS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
const MIN_LABEL_PX = 64;
const MIN_TICK_PX = 6;

/**
 * Ruler spacing in ticks: labels at least 64 px apart, and the finest minor step at least 6 px apart that divides
 * the label step — whole frames once they are that wide, else fractions of a second.
 */
export const rulerSteps = (pps: number, fps: FrameRate | null): { label: number; minor: number } => {
  const labelSeconds = LABEL_SECONDS.find((seconds) => seconds * pps >= MIN_LABEL_PX) ?? LABEL_SECONDS.at(-1)!;
  const label = labelSeconds * TICKS_PER_SECOND;
  const candidates = [
    ...(fps ? [(TICKS_PER_SECOND * fps.den) / fps.num] : []),
    ...[0.25, 0.5, 1, 5, 10, 30, 60].map((seconds) => seconds * TICKS_PER_SECOND),
  ];
  const minor =
    candidates.find((ticks) => label % ticks === 0 && ticksToPx(ticks, pps) >= MIN_TICK_PX && ticks <= label) ?? label;
  return { label, minor };
};

/** `mm:ss.ff` with frames when the sequence has a rate, else hundredths of a second. */
export const formatTimecode = (ticks: number, fps: FrameRate | null): string => {
  const seconds = Math.floor(ticks / TICKS_PER_SECOND);
  const rest = ticks - seconds * TICKS_PER_SECOND;
  const fraction = fps
    ? Math.floor((rest * fps.num) / (TICKS_PER_SECOND * fps.den))
    : Math.floor((rest * 100) / TICKS_PER_SECOND);
  const pad = (value: number) => String(value).padStart(2, '0');
  return `${pad(Math.floor(seconds / 60))}:${pad(seconds % 60)}.${pad(fraction)}`;
};

/** The tick `formatTimecode` shows as `text` (`MM:SS.FF`), or null when no frame shows that way. */
export const parseTimecode = (text: string, fps: FrameRate): number | null => {
  const match = /^(\d+):(\d{1,2})\.(\d{1,3})$/.exec(text.trim());
  if (!match) {
    return null;
  }
  const [minutes, seconds, fraction] = match.slice(1).map(Number) as [number, number, number];
  const frame = (TICKS_PER_SECOND * fps.den) / fps.num;
  // The first frame starting at or after the earliest tick that shows this fraction.
  const earliest =
    (minutes * 60 + seconds) * TICKS_PER_SECOND + Math.ceil((fraction * TICKS_PER_SECOND * fps.den) / fps.num);
  const ticks = Math.ceil(earliest / frame) * frame;
  const pad = (value: number) => String(value).padStart(2, '0');
  // Past 2^53 ticks (the render's own bound) times stop being exact.
  return Number.isSafeInteger(ticks) &&
    formatTimecode(ticks, fps) === `${pad(minutes)}:${pad(seconds)}.${pad(fraction)}`
    ? ticks
    : null;
};

/**
 * Adjusts a drag `delta` so the nearest moving edge lands on a target within `threshold` ticks; unchanged when none is
 * that close.
 */
export const snapDelta = (
  delta: number,
  edges: readonly number[],
  targets: readonly number[],
  threshold: number
): number => {
  let best = delta;
  let distance = threshold;
  for (const edge of edges) {
    for (const target of targets) {
      const gap = Math.abs(target - (edge + delta));
      if (gap <= distance) {
        distance = gap;
        best = target - edge;
      }
    }
  }
  return best;
};
