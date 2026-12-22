import type { SequenceDocument, Track } from './document';
import type { FrameRate } from './ticks';

import { clipEnd } from './document';
import { acceptedSegments, segmentPlayTicks } from './regions';
import { TICKS_PER_SECOND } from './ticks';
import { frameTicks } from './timelineGesture';

export type RenderMode = 'preview' | 'high_quality';
/** Ticks; null renders the whole sequence. */
export type RenderRange = { start: number; end: number } | null;

/** The one-node backend graph; shaped as the queue's backend graph without importing it into this pure core. */
export interface RenderGraph {
  edges: never[];
  id: string;
  nodes: Record<string, { id: string; type: string; [field: string]: unknown }>;
}

// The backend's limits; refused here so the dialog says why instead of the queue item failing.
/** MAX_CLIPS in invokeai/app/util/sequence_render_graph.py. */
export const MAX_RENDER_CLIPS = 500;
/** The rendered-duration cap in invokeai/app/util/sequence_render_graph.py (4 hours). */
export const MAX_RENDER_TICKS = 4 * 60 * 60 * TICKS_PER_SECOND;

export type RenderBlocker = 'tooManyClips' | 'emptyRange' | 'tooLong';

export interface RenderSummary {
  /** Why the backend would refuse this render; null when it can run. */
  blocker: RenderBlocker | null;
  durationTicks: number;
  fps: FrameRate;
  height: number;
  /** Names of hidden video tracks and muted audio tracks with clips in the range: left out of the render. */
  hiddenTracks: string[];
  mutedTracks: string[];
  /** Audio tracks with clips in the range left out because another audio track is soloed. */
  unsoloedTracks: string[];
  /** The range the backend renders: in/out cut at the sequence end; null for the whole sequence. */
  range: RenderRange;
  /** Regions in the range with no accepted segment: left out, so what plays under them shows. */
  gapRegions: number;
  width: number;
}

export const formatFps = ({ den, num }: FrameRate) => String(Math.round((num / den) * 100) / 100);

type Span = { end: number; start: number; trackId: string };

/**
 * What the backend renders, as spans: every clip, and each accepted region segment as a video clip from the segment's
 * start, cut to its video once `mediaTicks` knows its length (sequence_render_graph.py `_region_clips`, `place_regions`).
 */
const renderedSpans = (doc: SequenceDocument, mediaTicks: Readonly<Record<string, number>>): Span[] => [
  ...doc.clips.map((clip) => ({ end: clipEnd(clip), start: clip.start, trackId: clip.trackId })),
  ...doc.regions.flatMap((region) =>
    acceptedSegments(region)
      .map((segment) => ({
        end: segment.start + segmentPlayTicks(segment, mediaTicks[segment.videoName], frameTicks(doc)),
        start: segment.start,
        trackId: region.trackId,
      }))
      .filter((span) => span.end > span.start)
  ),
];

/** Where a render ends: the end of the last clip or accepted region segment, as the backend measures it. */
export const sequenceEnd = (doc: SequenceDocument, mediaTicks: Readonly<Record<string, number>> = {}): number =>
  Math.max(0, ...renderedSpans(doc, mediaTicks).map((span) => span.end));

/** What a render of `range` in `mode` produces; null for a sequence without a format (no clip has set one). */
export const renderSummary = (
  doc: SequenceDocument,
  range: RenderRange,
  mode: RenderMode,
  mediaTicks: Readonly<Record<string, number>> = {}
): RenderSummary | null => {
  if (!doc.format) {
    return null;
  }
  const spans = renderedSpans(doc, mediaTicks);
  const start = range?.start ?? 0;
  const end = Math.min(range?.end ?? Infinity, sequenceEnd(doc, mediaTicks));
  const overlaps = (from: number, to: number) => from < end && start < to;
  const anySolo = doc.tracks.some((track) => track.kind === 'audio' && track.solo);
  const leftOut = (kind: 'video' | 'audio', isLeftOut: (track: Track) => boolean) =>
    doc.tracks
      .filter(
        (track) =>
          track.kind === kind &&
          isLeftOut(track) &&
          spans.some((span) => span.trackId === track.id && overlaps(span.start, span.end))
      )
      .map((track) => track.name);
  // Preview renders at half size, kept even for the encoder.
  // output_size in invokeai/app/util/sequence_render_graph.py: preview halves, and both round down to even.
  const scale = (size: number) => Math.max(2, mode === 'preview' ? Math.floor(size / 4) * 2 : Math.floor(size / 2) * 2);

  const blocker: RenderBlocker | null =
    spans.length > MAX_RENDER_CLIPS
      ? 'tooManyClips'
      : start >= end
        ? 'emptyRange'
        : end - start > MAX_RENDER_TICKS
          ? 'tooLong'
          : null;

  return {
    blocker,
    durationTicks: Math.max(0, end - start),
    fps: doc.format.fps,
    height: scale(doc.format.height),
    hiddenTracks: leftOut('video', (track) => track.off),
    mutedTracks: leftOut('audio', (track) => track.off),
    range: range && { end, start },
    gapRegions: doc.regions.filter(
      (region) => acceptedSegments(region).length === 0 && overlaps(region.start, region.start + region.duration)
    ).length,
    unsoloedTracks: leftOut('audio', (track) => anySolo && !track.off && !track.solo),
    width: scale(doc.format.width),
  };
};

/** The backend `sequence_render` node over a frozen copy of `doc`; a null board leaves the video Uncategorized. */
export const buildRenderGraph = (
  doc: SequenceDocument,
  range: RenderRange,
  mode: RenderMode,
  boardId: string | null
): RenderGraph => ({
  edges: [],
  id: 'sequence-render-graph',
  nodes: {
    sequence_render: {
      ...(boardId === null ? {} : { board: { board_id: boardId } }),
      id: 'sequence_render',
      is_intermediate: false,
      mode,
      range_end: range?.end ?? null,
      range_start: range?.start ?? null,
      sequence: JSON.stringify(doc),
      type: 'sequence_render',
      use_cache: false,
    },
  },
});

export interface RenderRequest {
  /** The graph for the board the port resolves at submit time (null: Uncategorized). */
  buildGraph: (boardId: string | null) => RenderGraph;
  height: number;
  label: string;
  width: number;
}

/** Queues a render in the project the timeline edits; App composes it beside the project port. */
export interface SequenceRenderPort {
  /**
   * The cached guess at the board a render goes to, for display: id null is Uncategorized; name null while the
   * board is not cached. The port resolves the board again when it submits.
   */
  renderBoard(): { id: string | null; name: string | null };
  submitRender(request: RenderRequest): void;
}
