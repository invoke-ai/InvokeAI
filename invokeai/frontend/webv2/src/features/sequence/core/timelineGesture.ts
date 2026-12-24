import type { Clip, SequenceDocument } from './document';
import type { ClipPreview, TimelineSpan, TimelineState } from './timelineStore';

import { clipEnd } from './document';
import { frameTicks as ticksPerFrame, snapToFrame } from './ticks';
import { pxToTicks, snapDelta } from './timelineScale';

/** A press moves less than this before it becomes a drag, so a click never snaps a clip. */
export const DRAG_THRESHOLD_PX = 4;
const SNAP_PX = 8;

export type ClipEdge = ClipPreview['edge'];

export const partnerOf = (clips: readonly Clip[], clip: Clip): Clip | undefined =>
  clip.linkId === null ? undefined : clips.find((other) => other.linkId === clip.linkId && other.id !== clip.id);

/** Whether a linked partner follows a trim of `edge`: only where it lines up with the clip on the timeline. */
export const trimsWith = (clip: Clip, partner: Clip | undefined, edge: 'in' | 'out'): partner is Clip =>
  !!partner && (edge === 'in' ? partner.start === clip.start : clipEnd(partner) === clipEnd(clip));

/**
 * A picture's linked sound that lies inside it at `edge` without lining up (a take's sound, cut to its model's frames):
 * a trim of the picture past the sound's edge cuts the sound there, and stops a frame short of its far edge.
 */
export const insidePartner = (clip: Clip, partner: Clip | undefined, edge: 'in' | 'out'): Clip | undefined =>
  clip.source.stream === 'video' &&
  partner?.source.stream === 'audio' &&
  (edge === 'in' ? partner.start > clip.start : clipEnd(partner) < clipEnd(clip)) &&
  partner.start < clipEnd(clip) &&
  clipEnd(partner) > clip.start
    ? partner
    : undefined;

/** A sound-only sequence has no format yet; it still steps by a visible frame. */
const NO_FORMAT_FPS = { den: 1, num: 24 };

export const frameTicks = (doc: SequenceDocument): number => ticksPerFrame(doc.format?.fps ?? NO_FORMAT_FPS);

const onFrame = (doc: SequenceDocument, ticks: number) => (doc.format ? snapToFrame(ticks, doc.format.fps) : ticks);

/** The clip or region `id` names, as the stretch of its track it covers; what a span can lie over. */
export const spanItem = (
  doc: SequenceDocument,
  id: string
): { id: string; start: number; end: number; trackId: string } | undefined => {
  const clip = doc.clips.find((candidate) => candidate.id === id);
  if (clip) {
    return { end: clipEnd(clip), id, start: clip.start, trackId: clip.trackId };
  }
  const region = doc.regions.find((candidate) => candidate.id === id);
  return region && { end: region.start + region.duration, id, start: region.start, trackId: region.trackId };
};

/** The span of a range drag from `a` to `b` over a clip or region: frame-snapped, inside it, at least a frame long. */
export const spanBetween = (
  doc: SequenceDocument,
  item: { id: string; start: number; end: number },
  a: number,
  b: number
): TimelineSpan => {
  const frame = frameTicks(doc);
  const start = clamp(onFrame(doc, Math.min(a, b)), { max: item.end - frame, min: item.start });
  return {
    end: clamp(onFrame(doc, Math.max(a, b)), { max: item.end, min: start + frame }),
    itemId: item.id,
    start,
  };
};

/** Moves one edge of a span, keeping the other where it is and the span inside its item; null without the item. */
export const moveSpanEdge = (
  doc: SequenceDocument,
  span: TimelineSpan,
  edge: 'start' | 'end',
  at: number
): TimelineSpan | null => {
  const item = spanItem(doc, span.itemId);
  if (!item) {
    return null;
  }
  const frame = frameTicks(doc);
  return edge === 'start'
    ? { ...span, start: clamp(onFrame(doc, at), { max: span.end - frame, min: item.start }) }
    : { ...span, end: clamp(onFrame(doc, at), { max: item.end, min: span.start + frame }) };
};

/** Room on the clip's own track before and after it, ignoring the clips that move with it. */
const neighbours = (doc: SequenceDocument, clip: Clip, moving: ReadonlySet<string>) => {
  const others = doc.clips.filter((other) => other.trackId === clip.trackId && !moving.has(other.id));
  return {
    after: Math.min(...others.filter((other) => other.start >= clipEnd(clip)).map((other) => other.start)),
    before: Math.max(0, ...others.filter((other) => clipEnd(other) <= clip.start).map(clipEnd)),
  };
};

/**
 * How far an edge of a clip and its linked partner (when it follows, see `trimsWith`) may trim, in ticks: never before timeline 0, the start of the
 * source, a neighbouring clip or (for `out`) the end of known source media, and never shorter than one frame.
 */
export const trimRange = (
  doc: SequenceDocument,
  clip: Clip,
  edge: 'in' | 'out',
  mediaTicks: Readonly<Record<string, number>>,
  alone = false
): { min: number; max: number } => {
  const partner = alone ? undefined : partnerOf(doc.clips, clip);
  const group = trimsWith(clip, partner, edge) ? [clip, partner] : [clip];
  const moving = new Set(group.map((member) => member.id));
  const frame = frameTicks(doc);
  let min = Number.NEGATIVE_INFINITY;
  let max = Number.POSITIVE_INFINITY;
  const inside = insidePartner(clip, partner, edge);
  if (inside) {
    // The inside sound keeps a frame: the clip's edge stops a frame short of the sound's far edge.
    if (edge === 'in') {
      max = clipEnd(inside) - frame - clip.start;
    } else {
      min = inside.start + frame - clipEnd(clip);
    }
  }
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
  state: Pick<TimelineState, 'document' | 'linkedSelection' | 'mediaTicks' | 'playhead' | 'pps' | 'snap'>,
  { clipId, edge }: { clipId: string; edge: ClipEdge },
  dx: number,
  laneTrackId: string | null
): ClipPreview | null => {
  const doc = state.document;
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return null;
  }
  const partner = state.linkedSelection ? partnerOf(doc.clips, clip) : undefined;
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
  const range = trimRange(doc, clip, edge, state.mediaTicks, !state.linkedSelection);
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
