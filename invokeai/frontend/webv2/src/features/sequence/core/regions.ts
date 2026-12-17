import type { Clip, Region } from './document';
import type { FrameRate } from './ticks';

import { clipEnd, segmentCount } from './document';
import { floorToFrame, TICKS_PER_SECOND } from './ticks';

export type RegionMode = 'txt2vid' | 'first-frame' | 'last-frame' | 'first-last' | 'extend';

/** A model's frame rate, longest run, and its frame-count rule: `snap` returns the accepted count nearest a request. */
export type ModelFrameGrid = { fps: number; maxFrames: number; snap: (frames: number) => number };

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
export const segmentBounds = (region: Region): number[] =>
  segmentCount(region) > 1 ? region.keyframes.map((keyframe) => keyframe.at) : [0, region.duration];

export const segmentFrameCounts = (region: Region, grid: ModelFrameGrid): number[] => {
  const bounds = segmentBounds(region);
  return bounds
    .slice(1)
    .map((end, index) => Math.min(grid.snap(((end - bounds[index]!) / TICKS_PER_SECOND) * grid.fps), grid.maxFrames));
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

/** An accepted segment's video and where it plays: from its tick `in`, at sequence time `start`, for at most `span`. */
export interface AcceptedSegment {
  in: number;
  segmentId: string;
  span: number;
  start: number;
  videoName: string;
}

export const acceptedSegments = (region: Region): AcceptedSegment[] => {
  const bounds = segmentBounds(region);
  return region.segments.flatMap((segment, index) => {
    const accepted = segment.candidates.find((candidate) => candidate.id === segment.acceptedCandidateId);
    const videoName = accepted?.videoName;
    return videoName
      ? [
          {
            in: accepted.in ?? 0,
            segmentId: segment.id,
            span: bounds[index + 1]! - bounds[index]!,
            start: region.start + bounds[index]!,
            videoName,
          },
        ]
      : [];
  });
};

/** How long an accepted segment plays: its span, cut to its video from `in` floored to whole sequence frames once known. */
export const segmentPlayTicks = (segment: AcceptedSegment, videoTicks: number | undefined, frame: number): number =>
  videoTicks === undefined
    ? segment.span
    : Math.max(0, Math.min(segment.span, Math.floor((videoTicks - segment.in) / frame) * frame));

/**
 * Where a soundtrack take plays over its clip: the take starts at the in point its run saw, which a trim since may have
 * moved. `length` is whole sequence frames, and not positive when the two no longer meet.
 */
export const placeSoundtrack = (clip: Clip, sourceIn: number | undefined, videoTicks: number, frame: number) => {
  const offset = clip.source.in - (sourceIn ?? clip.source.in);
  const from = Math.max(0, offset);
  const start = clip.start + Math.max(0, -offset);
  return { in: from, length: Math.floor(Math.min(videoTicks - from, clipEnd(clip) - start) / frame) * frame, start };
};

/** The take the staging strip acts on: the one chosen there, else the accepted one, else the newest. */
export const highlightedTake = ({ acceptedCandidateId, candidates }: Region['segments'][number], chosenId?: string) =>
  candidates.find((candidate) => candidate.id === chosenId) ??
  candidates.find((candidate) => candidate.id === acceptedCandidateId) ??
  candidates.at(-1);

/**
 * The length nearest `length` ticks that the model makes as a whole run and that fits in `room` ticks, in sequence
 * frames; null when none fits. A first-to-last-frame run lands on its last keyframe only at its own length.
 */
export const modelSpanTicks = (length: number, room: number, grid: ModelFrameGrid, fps: FrameRate): number | null => {
  let best: number | null = null;
  for (let count = 1; count <= grid.maxFrames; count += 1) {
    const frames = grid.snap(count);
    // Floored: a span longer than the run would show a black frame before the picture after it.
    const ticks = floorToFrame(frames / grid.fps, fps);
    if (
      frames <= grid.maxFrames &&
      ticks <= room &&
      (best === null || Math.abs(ticks - length) < Math.abs(best - length))
    ) {
      best = ticks;
    }
  }
  return best;
};

/** The prompt a segment's run takes: its own, else the region's, else `fallback` (the Video panel's). */
export const segmentPrompt = (region: Region, index: number, fallback: string): string =>
  region.segments[index]?.prompt?.trim() || region.prompt.trim() || fallback;

/** The prompt the segment playing at sequence time `at` runs on, as `segmentPrompt`. */
export const promptAt = (region: Region, at: number, fallback: string): string => {
  const index = segmentBounds(region).filter((bound) => region.start + bound <= at).length - 1;
  return segmentPrompt(region, Math.min(Math.max(index, 0), region.segments.length - 1), fallback);
};
