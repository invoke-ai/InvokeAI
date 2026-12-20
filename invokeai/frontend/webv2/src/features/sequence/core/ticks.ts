export const TICKS_PER_SECOND = 720_000;

/** A frame rate as `num / den` frames per second, e.g. 30000/1001 for 29.97. */
export type FrameRate = { num: number; den: number };

export const frameTicks = ({ num, den }: FrameRate): number => (TICKS_PER_SECOND * den) / num;

/** A rate is allowed when its frame is a whole number of ticks, so sums of frame times stay on the grid. */
export const isAllowedFps = ({ num, den }: FrameRate): boolean =>
  Number.isInteger(num) && Number.isInteger(den) && num > 0 && den > 0 && (TICKS_PER_SECOND * den) % num === 0;

export const isOnFrame = (ticks: number, fps: FrameRate): boolean => ticks % frameTicks(fps) === 0;

export const snapToFrame = (ticks: number, fps: FrameRate): number => {
  const frame = frameTicks(fps);
  return Math.round(ticks / frame) * frame;
};

/** Ticks in the longest whole number of sequence frames that fits in `seconds`, but never less than one frame. */
export const floorToFrame = (seconds: number, fps: FrameRate): number => {
  const frame = frameTicks(fps);
  // The epsilon keeps an exact ratio such as 81 / 16 s at 24 fps from flooring one frame short.
  return Math.max(1, Math.floor((seconds * TICKS_PER_SECOND) / frame + 1e-9)) * frame;
};

const NTSC_RATES: FrameRate[] = [24, 30, 48, 60, 120].map((base) => ({ den: 1001, num: base * 1000 }));
const WHOLE_RATES: FrameRate[] = Array.from({ length: 240 }, (_, index) => index + 1)
  .filter((num) => TICKS_PER_SECOND % num === 0)
  .map((num) => ({ den: 1, num }));

/**
 * The allowed rate for a media or model rate, or null for a rate that is not positive and finite: the NTSC rational
 * within 0.01 fps (29.97 -> 30000/1001), else the nearest whole rate up to 240 whose frame is whole ticks (14 -> 15;
 * ties go to the faster rate).
 */
export const nearestAllowedFps = (rate: number): FrameRate | null => {
  if (!Number.isFinite(rate) || rate <= 0) {
    return null;
  }
  const ntsc = NTSC_RATES.find((fps) => Math.abs(rate - fps.num / fps.den) < 0.01);
  return (
    ntsc ?? WHOLE_RATES.reduce((best, fps) => (Math.abs(fps.num - rate) <= Math.abs(best.num - rate) ? fps : best))
  );
};
