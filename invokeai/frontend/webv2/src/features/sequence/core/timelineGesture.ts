import type { Clip, SequenceDocument } from './document';
import type { ClipPreview, TimelineState } from './timelineStore';

import { clipEnd } from './document';
import { frameTicks as ticksPerFrame } from './ticks';
import { pxToTicks, snapDelta } from './timelineScale';

/** A press moves less than this before it becomes a drag, so a click never snaps a clip. */
export const DRAG_THRESHOLD_PX = 4;
const SNAP_PX = 8;

export type ClipEdge = ClipPreview['edge'];

export const partnerOf = (clips: readonly Clip[], clip: Clip): Clip | undefined =>
  clip.linkId === null ? undefined : clips.find((other) => other.linkId === clip.linkId && other.id !== clip.id);

/** A sound-only sequence has no format yet; it still steps by a visible frame. */
const NO_FORMAT_FPS = { den: 1, num: 24 };

export const frameTicks = (doc: SequenceDocument): number => ticksPerFrame(doc.format?.fps ?? NO_FORMAT_FPS);

/** Room on the clip's own track before and after it, ignoring the clips that move with it. */
const neighbours = (doc: SequenceDocument, clip: Clip, moving: ReadonlySet<string>) => {
  const others = doc.clips.filter((other) => other.trackId === clip.trackId && !moving.has(other.id));
  return {
    after: Math.min(...others.filter((other) => other.start >= clipEnd(clip)).map((other) => other.start)),
    before: Math.max(0, ...others.filter((other) => clipEnd(other) <= clip.start).map(clipEnd)),
  };
};

/**
 * How far an edge of a clip and its linked partner may trim, in ticks: never before timeline 0, the start of the
 * source, a neighbouring clip or (for `out`) the end of known source media, and never shorter than one frame.
 */
export const trimRange = (
  doc: SequenceDocument,
  clip: Clip,
  edge: 'in' | 'out',
  mediaTicks: Readonly<Record<string, number>>
): { min: number; max: number } => {
  const partner = partnerOf(doc.clips, clip);
  const group = partner ? [clip, partner] : [clip];
  const moving = new Set(group.map((member) => member.id));
  const frame = frameTicks(doc);
  let min = Number.NEGATIVE_INFINITY;
  let max = Number.POSITIVE_INFINITY;
  for (const member of group) {
    const room = neighbours(doc, member, moving);
    const length = member.source.out - member.source.in;
    if (edge === 'in') {
      min = Math.max(min, 0 - member.source.in, room.before - member.start);
      max = Math.min(max, length - frame);
    } else {
      const sourceEnd = mediaTicks[member.source.videoName] ?? Number.POSITIVE_INFINITY;
      min = Math.max(min, frame - length);
      max = Math.min(max, sourceEnd - member.source.out, room.after - clipEnd(member));
    }
  }
  return { max, min };
};

const clamp = (value: number, { max, min }: { min: number; max: number }) => Math.min(max, Math.max(min, value));

/** The preview for dragging `edge` of a clip `dx` pixels, over the lane `laneTrackId` (null: none of its kind). */
export const gesturePreview = (
  state: Pick<TimelineState, 'document' | 'mediaTicks' | 'playhead' | 'pps' | 'snap'>,
  { clipId, edge }: { clipId: string; edge: ClipEdge },
  dx: number,
  laneTrackId: string | null
): ClipPreview | null => {
  const doc = state.document;
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return null;
  }
  const partner = partnerOf(doc.clips, clip);
  const moving = new Set([clip.id, partner?.id]);
  const targets = [
    state.playhead,
    ...doc.clips.filter((other) => !moving.has(other.id)).flatMap((other) => [other.start, clipEnd(other)]),
  ];
  const raw = pxToTicks(dx, state.pps);
  const snap = (edges: number[]) => (state.snap ? snapDelta(raw, edges, targets, pxToTicks(SNAP_PX, state.pps)) : raw);
  if (edge === 'move') {
    const delta = Math.max(snap([clip.start, clipEnd(clip)]), -Math.min(clip.start, partner?.start ?? clip.start));
    return { clipId, delta, edge, trackId: laneTrackId ?? clip.trackId };
  }
  const range = trimRange(doc, clip, edge, state.mediaTicks);
  return {
    clipId,
    delta: clamp(snap([edge === 'in' ? clip.start : clipEnd(clip)]), range),
    edge,
    trackId: clip.trackId,
  };
};

/** The next track of the clip's kind above (-1) or below (1), if any. */
export const adjacentTrackId = (doc: SequenceDocument, clip: Clip, direction: -1 | 1): string | undefined => {
  const sameKind = doc.tracks.filter((track) => track.kind === clip.source.stream);
  return sameKind[sameKind.findIndex((track) => track.id === clip.trackId) + direction]?.id;
};
