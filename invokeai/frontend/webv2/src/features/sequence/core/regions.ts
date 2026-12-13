import type { Region } from './document';
import type { FrameRate } from './ticks';

import { segmentCount } from './document';
import { floorToFrame, TICKS_PER_SECOND } from './ticks';

export type RegionMode = 'txt2vid' | 'first-frame' | 'last-frame' | 'first-last' | 'extend';

/** A model's frame rate and the frame counts it accepts: `multiple * k + offset` (LTX-2 8k+1, Wan 4k+1). */
export type ModelFrameGrid = { fps: number; frameGrid: { multiple: number; offset: number }; maxFrames: number };

export const regionMode = (region: Region): RegionMode => {
  if (region.kind !== 'free') {
    return region.kind === 'extend' ? 'extend' : 'first-last';
  }
  const [only, ...rest] = region.keyframes;
  if (!only) {
    return 'txt2vid';
  }
  if (rest.length > 0) {
    return 'first-last';
  }
  return only.at === 0 ? 'first-frame' : 'last-frame';
};

/** Segment boundaries in region ticks: keyframe positions when each gap is a segment, else the whole region. */
const segmentBounds = (region: Region): number[] =>
  segmentCount(region) > 1 ? region.keyframes.map((keyframe) => keyframe.at) : [0, region.duration];

// At least one grid step, so no segment asks the model for a still image.
const gridFrames = (ticks: number, { fps, frameGrid: { multiple, offset } }: ModelFrameGrid): number =>
  Math.max(1, Math.round(((ticks / TICKS_PER_SECOND) * fps - offset) / multiple)) * multiple + offset;

export const segmentFrameCounts = (region: Region, grid: ModelFrameGrid): number[] => {
  const bounds = segmentBounds(region);
  return bounds.slice(1).map((end, index) => Math.min(gridFrames(end - bounds[index]!, grid), grid.maxFrames));
};

/**
 * Shortens segments longer than the model's maximum to whole sequence frames; later keyframes and the region's end
 * move earlier to match.
 */
export const fitRegionToModel = (region: Region, grid: ModelFrameGrid, sequenceFps: FrameRate): Region => {
  const bounds = segmentBounds(region);
  const maxTicks = floorToFrame(grid.maxFrames / grid.fps, sequenceFps);
  const cuts = bounds.slice(1).map((end, index) => ({ end, ticks: Math.max(0, end - bounds[index]! - maxTicks) }));
  const shiftAt = (at: number) => cuts.reduce((sum, cut) => (cut.end <= at ? sum + cut.ticks : sum), 0);
  const total = cuts.reduce((sum, cut) => sum + cut.ticks, 0);
  if (total === 0) {
    return region;
  }
  return {
    ...region,
    duration: region.duration - total,
    keyframes: region.keyframes.map((keyframe) => ({ ...keyframe, at: keyframe.at - shiftAt(keyframe.at) })),
  };
};
