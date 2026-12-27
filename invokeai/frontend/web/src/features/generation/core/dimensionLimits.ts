/** The size limits generation shares; a leaf so provider policy can read them too. An architecture raises its own maximum through the served `max_dimension`; this is the cap everywhere else. */
export const MIN_DIMENSION = 64;
export const DEFAULT_MAX_DIMENSION = 4096;
/** The scrub range covers everyday sizes; typing still reaches the architecture's maximum. */
const DIMENSION_SLIDER_MAX = 2048;

/** An architecture that renders past the default cap gets a track reaching twice its native side, so its range stays usable. */
export const getDimensionSliderMax = ({
  grid,
  max,
  optimal,
}: {
  grid: number;
  max: number;
  optimal: number;
}): number =>
  max > DEFAULT_MAX_DIMENSION
    ? Math.min(max, Math.max(DIMENSION_SLIDER_MAX, Math.floor((optimal * 2) / grid) * grid))
    : DIMENSION_SLIDER_MAX;
