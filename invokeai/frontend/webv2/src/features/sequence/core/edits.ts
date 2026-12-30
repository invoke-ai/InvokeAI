import { createItemId } from '@platform/browser/randomUuid';

import type {
  BlendingType,
  Clip,
  ClipFramesMode,
  Keyframe,
  Region,
  SequenceDocument,
  Track,
  Transition,
} from './document';
import type { FrameRate } from './ticks';

import { clipEnd, contentEnd, isBlending, parseSequenceDocument, segmentCount } from './document';
import {
  acceptedSegments,
  fitRegionToModel,
  modelSpanTicks,
  placeSoundtrack,
  segmentBounds,
  segmentPlayTicks,
  type ModelFrameGrid,
} from './regions';
import { MAX_RENDER_TICKS } from './render';
import { frameTicks as ticksPerFrame, nearestAllowedFps, snapToFrame, TICKS_PER_SECOND } from './ticks';
import { frameTicks, insidePartner, trimsWith } from './timelineGesture';

export type EditError =
  | { code: 'not-found'; id: string }
  | { code: 'invalid'; issues: string[] }
  | { code: 'locked'; trackId: string };

/** `blockedRegionIds`: attached regions that could not follow their clip and were marked `sourceChanged` instead. */
export type EditResult =
  | { ok: true; document: SequenceDocument; blockedRegionIds: string[] }
  | { ok: false; error: EditError };

const notFound = (id: string): EditResult => ({ error: { code: 'not-found', id }, ok: false });
const invalid = (issue: string): EditResult => ({ error: { code: 'invalid', issues: [issue] }, ok: false });

const snap = (doc: SequenceDocument, ticks: number): number =>
  doc.format ? snapToFrame(ticks, doc.format.fps) : ticks;

const partnerOf = (doc: SequenceDocument, clip: Clip): Clip | undefined =>
  clip.linkId === null ? undefined : doc.clips.find((other) => other.linkId === clip.linkId && other.id !== clip.id);

/** The source time a keyframe link points at now, or null when the clip no longer shows that frame. */
export const linkedSourceTime = (link: NonNullable<Keyframe['link']>, clip: Clip | undefined): number | null => {
  if (!clip) {
    return null;
  }
  if (link.edge) {
    return link.edge === 'first' ? clip.source.in : clip.source.out;
  }
  return link.sourceAt >= clip.source.in && link.sourceAt < clip.source.out ? link.sourceAt : null;
};

const overlapsOnTrack = (
  doc: SequenceDocument,
  trackId: string,
  start: number,
  end: number,
  ignoreIds: ReadonlySet<string>
) =>
  [
    ...doc.clips.map((clip) => ({
      end: clipEnd(clip),
      id: clip.id,
      start: clip.start,
      trackId: clip.trackId,
    })),
    ...doc.regions.map((region) => ({ ...region, end: region.start + region.duration })),
  ].some((item) => item.trackId === trackId && !ignoreIds.has(item.id) && item.start < end && start < item.end);

const markFirstLinkedKeyframe = (region: Region): Region => {
  const index = region.keyframes.findIndex((keyframe) => keyframe.link);
  return {
    ...region,
    keyframes: region.keyframes.map((keyframe, other) =>
      other === index ? { ...keyframe, sourceChanged: true } : keyframe
    ),
  };
};

// Link bookkeeping and source flags may change under a lock; content may not.
const lockedContent = ({ hideName: _hideName, ...region }: Region) =>
  JSON.stringify({
    ...region,
    attach: null,
    keyframes: region.keyframes.map(({ at, id, image }) => ({ at, id, image })),
  });

/** The locked track an edit touches, comparing clips and regions before and after by id. */
const touchedLockedTrack = (prev: SequenceDocument, next: SequenceDocument): string | undefined => {
  const locked = new Set(prev.tracks.filter((track) => track.locked).map((track) => track.id));
  const touched = <T extends { id: string; trackId: string }>(
    before: T[],
    after: T[],
    content: (item: T) => string
  ) => {
    const afterById = new Map(after.map((item) => [item.id, item]));
    const beforeIds = new Set(before.map((item) => item.id));
    return [
      ...before.flatMap((item) => {
        const other = afterById.get(item.id);
        return other && content(other) === content(item) ? [] : [item.trackId, ...(other ? [other.trackId] : [])];
      }),
      ...after.filter((item) => !beforeIds.has(item.id)).map((item) => item.trackId),
    ];
  };
  // A transition sits on its clips' track.
  const transitionsOf = (doc: SequenceDocument) =>
    doc.transitions.map((transition) => ({
      ...transition,
      trackId: doc.clips.find((clip) => clip.id === transition.fromClipId)?.trackId ?? '',
    }));
  return [
    ...touched(prev.clips, next.clips, ({ frames: _frames, hideName: _hideName, ...clip }) =>
      JSON.stringify({ ...clip, linkId: null })
    ),
    ...touched(prev.regions, next.regions, lockedContent),
    ...touched(transitionsOf(prev), transitionsOf(next), (transition) => JSON.stringify(transition)),
  ].find((trackId) => locked.has(trackId));
};

/**
 * Rejects edits to locked tracks, moves attached regions with their clip's end, flags keyframes whose linked frame
 * changed, and validates. Regions attached to one clip move together or are all blocked (left in place, first linked
 * keyframe marked); a region on a locked track blocks its group. A blocked region the edited clip would then overlap
 * fails the edit as `invalid`: blocking keeps an edit only when the region's old place is still free.
 */
const commit = (prev: SequenceDocument, next: SequenceDocument): EditResult => {
  const lockedTrackId = touchedLockedTrack(prev, next);
  if (lockedTrackId !== undefined) {
    return { error: { code: 'locked', trackId: lockedTrackId }, ok: false };
  }
  const lockedTracks = new Set(next.tracks.filter((track) => track.locked).map((track) => track.id));
  const prevClips = new Map(prev.clips.map((clip) => [clip.id, clip]));
  const nextClips = new Map(next.clips.map((clip) => [clip.id, clip]));

  const shifts = new Map<string, number>();
  for (const [clipId, after] of nextClips) {
    const before = prevClips.get(clipId);
    if (before && clipEnd(after) !== clipEnd(before)) {
      shifts.set(clipId, clipEnd(after) - clipEnd(before));
    }
  }
  // The sound a region's accepted takes added, where it sits before this edit moves the region.
  const takeSounds = (region: Region | undefined) =>
    (region ? acceptedSegments(region) : []).flatMap(
      (segment) => next.clips.find((clip) => isTakeSound(clip, segment.videoName, segment.start)) ?? []
    );
  const groups = [...shifts].map(([clipId, shift]) => {
    const regions = next.regions.filter((region) => region.attach?.clipId === clipId);
    return { ids: new Set(regions.map((region) => region.id)), shift, sounds: regions.flatMap(takeSounds) };
  });
  // Block groups until every moving group fits the final layout, so the outcome does not depend on order.
  const shiftsOf = (active: typeof groups) =>
    new Map(active.flatMap((group) => [...group.ids].map((id) => [id, group.shift] as const)));
  let moving = groups.filter((group) => group.ids.size > 0);
  for (;;) {
    const shiftOf = shiftsOf(moving);
    const soundShiftOf = new Map(
      moving.flatMap((group) => group.sounds.map((sound) => [sound.id, group.shift] as const))
    );
    const layout = {
      ...next,
      clips: next.clips.map((clip) => ({ ...clip, start: clip.start + (soundShiftOf.get(clip.id) ?? 0) })),
      regions: next.regions.map((region) => ({ ...region, start: region.start + (shiftOf.get(region.id) ?? 0) })),
    };
    // A group moves only if its regions and their takes' sound all fit where they land.
    const fits = (item: { id: string; start: number; trackId: string }, end: number, ignore: ReadonlySet<string>) =>
      !lockedTracks.has(item.trackId) &&
      item.start >= 0 &&
      !overlapsOnTrack(layout, item.trackId, item.start, end, ignore);
    const fitting = moving.filter((group) => {
      const own = new Set([...group.ids, ...group.sounds.map((sound) => sound.id)]);
      return (
        layout.regions
          .filter((region) => group.ids.has(region.id))
          .every((region) => fits(region, region.start + region.duration, own)) &&
        layout.clips.filter((clip) => own.has(clip.id)).every((clip) => fits(clip, clipEnd(clip), own))
      );
    });
    if (fitting.length === moving.length) {
      break;
    }
    moving = fitting;
  }
  const shifted = shiftsOf(moving);
  const blocked = new Set(groups.filter((group) => !moving.includes(group)).flatMap((group) => [...group.ids]));

  const regions = next.regions.map((original) => {
    let region = original;
    const shift = shifted.get(region.id);
    if (region.attach && !nextClips.has(region.attach.clipId)) {
      region = { ...region, attach: null };
    } else if (blocked.has(region.id)) {
      region = markFirstLinkedKeyframe(region);
    } else if (shift) {
      region = { ...region, start: region.start + shift };
    }
    // An extension's take continues its clip from where the clip ended when it was made.
    const extended = region.kind === 'extend' ? nextClips.get(region.attach?.clipId ?? '') : undefined;
    const clipOutBefore = region.kind === 'extend' ? prevClips.get(region.attach?.clipId ?? '')?.source.out : undefined;
    // True when the take no longer continues the clip's out, false when this edit brings the out back to it.
    const stale = (segment: Region['segments'][number]) => {
      const sourceOut = segment.candidates.find((candidate) => candidate.id === segment.acceptedCandidateId)?.sourceOut;
      if (extended === undefined || sourceOut === undefined) {
        return undefined;
      }
      return sourceOut !== extended.source.out ? true : clipOutBefore !== sourceOut ? false : undefined;
    };
    return {
      ...region,
      keyframes: region.keyframes.map((keyframe) =>
        keyframe.link && linkedSourceTime(keyframe.link, nextClips.get(keyframe.link.clipId)) !== keyframe.link.sourceAt
          ? { ...keyframe, sourceChanged: true }
          : keyframe
      ),
      segments: region.segments.map((segment) => {
        const outOfDate = stale(segment);
        return outOfDate !== undefined && outOfDate !== segment.outOfDate ? { ...segment, outOfDate } : segment;
      }),
    };
  });

  // A region a ripple or its clip moved takes its takes' sound along, as `editRegion` does for its own moves. Attached
  // groups were fitted with their sound above. A ripple's region has already moved, so sound with no room where it
  // would land (other sound, a locked track) stays where it was, an ordinary clip now, rather than refuse the edit.
  let clips = next.clips;
  for (const region of regions) {
    const before = prev.regions.find((other) => other.id === region.id);
    const shift = before ? region.start - before.start : 0;
    for (const sound of shift === 0 ? [] : takeSounds(before)) {
      const start = sound.start + shift;
      const placed = { ...next, clips, regions };
      if (
        shifted.has(region.id) ||
        (!lockedTracks.has(sound.trackId) &&
          start >= 0 &&
          !overlapsOnTrack(placed, sound.trackId, start, start + clipEnd(sound) - sound.start, new Set([sound.id])))
      ) {
        clips = clips.map((clip) => (clip.id === sound.id ? { ...clip, start } : clip));
      }
    }
  }

  // A soundtrack was made for the part of the video its clip showed; showing more of it than that makes it stale.
  clips = clips.map((clip) => {
    const soundtrack = clip.soundtrack;
    const take = soundtrack?.candidates.find((candidate) => candidate.id === soundtrack.acceptedCandidateId);
    const outgrown =
      take?.sourceIn !== undefined &&
      take.sourceOut !== undefined &&
      (clip.source.in < take.sourceIn || clip.source.out > take.sourceOut);
    return soundtrack && outgrown && !soundtrack.outOfDate
      ? { ...clip, soundtrack: { ...soundtrack, outOfDate: true } }
      : clip;
  });

  const document = { ...next, clips, regions };
  const parsed = parseSequenceDocument(document);
  return parsed.ok
    ? { blockedRegionIds: [...blocked], document, ok: true }
    : { error: { code: 'invalid', issues: parsed.issues }, ok: false };
};

type MediaFormat = { width: number; height: number; fps: number };

// Snaps the timeline end, not `out`, so clips that touched still touch; keeps one frame and fades within the length.
const snapClip = (clip: Clip, fps: FrameRate): Clip => {
  const start = snapToFrame(clip.start, fps);
  const sourceIn = snapToFrame(clip.source.in, fps);
  const length = Math.max(snapToFrame(clipEnd(clip), fps) - start, ticksPerFrame(fps));
  const fadeIn = clip.fadeIn === undefined ? undefined : Math.min(snapToFrame(clip.fadeIn, fps), length);
  const fadeOut =
    clip.fadeOut === undefined ? undefined : Math.min(snapToFrame(clip.fadeOut, fps), length - (fadeIn ?? 0));
  return { ...clip, fadeIn, fadeOut, source: { ...clip.source, in: sourceIn, out: sourceIn + length }, start };
};

/**
 * `doc` with a format: its own, or one from `media` that also snaps the sound clips placed before any picture. Null
 * when the media's frame rate is not usable.
 */
const withFormat = (doc: SequenceDocument, media: MediaFormat): SequenceDocument | null => {
  if (doc.format) {
    return doc;
  }
  const fps = nearestAllowedFps(media.fps);
  return (
    fps && {
      ...doc,
      // Sound whose start and end snap to one frame (a sliver of at most about a frame, left by a split or trim) would
      // collide with its neighbour, so it goes; on a locked track it stays and the edit reports what it overlaps.
      clips: doc.clips
        .filter(
          (clip) =>
            snapToFrame(clipEnd(clip), fps) > snapToFrame(clip.start, fps) ||
            doc.tracks.some((track) => track.id === clip.trackId && track.locked)
        )
        .map((clip) => snapClip(clip, fps)),
      format: { fps, height: media.height, width: media.width },
    }
  );
};

/**
 * The first video clip or region sets the sequence format from its media; later ones never change it. A sound clip
 * needs no format and its `media` is not read; it snaps to the frame grid once there is one.
 */
export const addClip = (doc: SequenceDocument, clip: Clip, media: MediaFormat): EditResult => {
  const base = clip.source.stream === 'video' ? withFormat(doc, media) : doc;
  if (!base) {
    return invalid(`frame rate ${media.fps} is not usable`);
  }
  const added = base.format ? snapClip(clip, base.format.fps) : clip;
  // Against `base`: snapping earlier sound to a new grid is no edit of a locked track.
  return commit(base, { ...base, clips: [...base.clips, added] });
};

/** `model` supplies the format when the region is the sequence's first picture. */
export const addRegion = (doc: SequenceDocument, region: Region, model: MediaFormat): EditResult => {
  const base = withFormat(doc, model);
  if (!base?.format) {
    return invalid(`frame rate ${model.fps} is not usable`);
  }
  const fps = base.format.fps;
  const at = (ticks: number) => snapToFrame(ticks, fps);
  const added = {
    ...region,
    duration: at(region.duration),
    keyframes: region.keyframes.map((keyframe) => ({
      ...keyframe,
      at: at(keyframe.at),
      link: keyframe.link && { ...keyframe.link, sourceAt: at(keyframe.link.sourceAt) },
    })),
    start: at(region.start),
  };
  return commit(base, { ...base, regions: [...base.regions, added] });
};

/**
 * The region the main Invoke makes in the Video editor with nothing selected, in one edit: free, on the first video
 * track holding nothing (passing over locked and hidden ones), else on a new video track after the last one; from `at`, as long
 * as the model's run of `numFrames` frames; `images` (the Video panel's start and end frames) become keyframes at its
 * ends. `model` sets the format when the region is the sequence's first item.
 */
export const addInvokeRegion = (
  doc: SequenceDocument,
  regionId: string,
  at: number,
  run: { grid: ModelFrameGrid; model: MediaFormat; numFrames: number },
  images: { first: string | null; last: string | null }
): EditResult => {
  const fps = doc.format?.fps ?? nearestAllowedFps(run.model.fps);
  const duration = fps && modelSpanTicks((run.numFrames / run.grid.fps) * TICKS_PER_SECOND, Infinity, run.grid, fps);
  if (!duration) {
    return invalid(`frame rate ${run.model.fps} is not usable`);
  }
  const isEmpty = (trackId: string) =>
    !doc.clips.some((clip) => clip.trackId === trackId) && !doc.regions.some((region) => region.trackId === trackId);
  let trackId = doc.tracks.find(
    (track) => track.kind === 'video' && !track.locked && !track.off && isEmpty(track.id)
  )?.id;
  let current = doc;
  if (trackId === undefined) {
    trackId = createItemId('track');
    const added = addTrack(doc, 'video', trackId, doc.tracks.map((track) => track.kind).lastIndexOf('video') + 1);
    if (!added.ok) {
      return added;
    }
    current = added.document;
  }
  const keyframe = (offset: number, imageName: string): Keyframe => ({
    at: offset,
    id: createItemId('keyframe'),
    image: { imageName },
    link: null,
    sourceChanged: false,
  });
  const keyframes = [
    ...(images.first ? [keyframe(0, images.first)] : []),
    ...(images.last ? [keyframe(duration, images.last)] : []),
  ];
  return addRegion(current, { ...createFreeRegion(trackId, at, duration, keyframes), id: regionId }, run.model);
};

/** Moves a clip (optionally to another track); its linked partner moves by the same amount on its own track. */
export const moveClip = (
  doc: SequenceDocument,
  clipId: string,
  start: number,
  trackId?: string,
  alone = false
): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const delta = snap(doc, start) - clip.start;
  const partnerId = (alone ? undefined : partnerOf(doc, clip))?.id;
  const clips = doc.clips.map((other) => {
    if (other.id === clipId) {
      return { ...other, start: other.start + delta, trackId: trackId ?? other.trackId };
    }
    return other.id === partnerId ? { ...other, start: other.start + delta } : other;
  });
  return commit(doc, { ...doc, clips });
};

/**
 * A blend's earlier sound when its later sound starts before it on their track: the render plays clips in start order,
 * so the earlier one would start inside the later one, which no render can blend.
 */
const soundBlendedOutOfOrder = (doc: SequenceDocument, transition: Transition): Clip | undefined => {
  const [from, to] = [transition.fromClipId, transition.toClipId].map((id) => doc.clips.find((c) => c.id === id));
  const [earlier, later] = [from && partnerOf(doc, from), to && partnerOf(doc, to)];
  return isBlending(transition) && earlier && later && earlier.trackId === later.trackId && later.start < earlier.start
    ? earlier
    : undefined;
};

/** Refuses `next` when it puts a blend's sounds out of order (`soundBlendedOutOfOrder`) that `prev`, if given, had in order. */
const soundsOutOfOrder = (next: SequenceDocument, prev?: SequenceDocument): EditResult | undefined => {
  for (const transition of next.transitions) {
    const earlier = soundBlendedOutOfOrder(next, transition);
    if (earlier && !(prev && soundBlendedOutOfOrder(prev, transition))) {
      return invalid(`transition ${transition.id} blends the sound ${earlier.id} up to its end`);
    }
  }
  return undefined;
};

/** `clip` in `doc`, its fades fitted: one a transition hides, by fading that side itself, goes when both no longer fit. */
const withoutUnfitHiddenFades = (doc: SequenceDocument, clip: Clip): Clip => {
  if ((clip.fadeIn ?? 0) + (clip.fadeOut ?? 0) <= clip.source.out - clip.source.in) {
    return clip;
  }
  const blend = soundBlend(doc, clip);
  const fitted = { ...clip };
  for (const key of ['fadeIn', 'fadeOut'] as const) {
    if (blend[key] !== undefined) {
      delete fitted[key];
    }
  }
  return fitted;
};

/** Sets a clip's source in or out point; trimming `in` keeps the clip's timeline end fixed. A partner lined up at that edge trims alike. */
export const trimClip = (
  doc: SequenceDocument,
  clipId: string,
  edge: 'in' | 'out',
  sourceTime: number,
  alone = false
): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const delta = snap(doc, sourceTime) - clip.source[edge];
  // A partner whose edge sits elsewhere (an L-cut's sound, a cut piece's whole sound) keeps it.
  const partner = alone ? undefined : partnerOf(doc, clip);
  const partnerId = trimsWith(clip, partner, edge) ? partner.id : undefined;
  // A picture's sound inside it (a take's, cut to its model's frames) is cut where the picture's edge passes its own;
  // one reaching past the picture (an L-cut's sound) keeps its edge, and trimming a sound never cuts its picture.
  const start = edge === 'in' ? clip.start + delta : clip.start;
  const end = edge === 'out' ? clipEnd(clip) + delta : clipEnd(clip);
  const inside = insidePartner(clip, partner, edge);
  const frame = frameTicks(doc);
  // As the drag stops (`trimRange`): the sound keeps a frame, whatever the size of the trim.
  if (inside && (edge === 'in' ? start > clipEnd(inside) - frame : end < inside.start + frame)) {
    return invalid(`trimming ${clipId} would leave its sound ${inside.id} under a frame`);
  }
  const cutsPartner = inside !== undefined && (edge === 'in' ? inside.start < start : clipEnd(inside) > end);
  const clips = doc.clips.map((other) => {
    if (other.id === clipId || other.id === partnerId) {
      return {
        ...other,
        source: { ...other.source, [edge]: other.source[edge] + delta },
        start: edge === 'in' ? other.start + delta : other.start,
      };
    }
    if (cutsPartner && other.id === inside.id) {
      return edge === 'in'
        ? { ...other, source: { ...other.source, in: other.source.in + start - other.start }, start }
        : { ...other, source: { ...other.source, out: other.source.out - (clipEnd(other) - end) } };
    }
    return other;
  });
  const fitted = clips.map((other, index) =>
    other === doc.clips[index] ? other : withoutUnfitHiddenFades(doc, other)
  );
  return soundsOutOfOrder({ ...doc, clips: fitted }, doc) ?? commit(doc, { ...doc, clips: fitted });
};

/** Splits a clip, and its linked partner when it spans the same point, at a timeline time. */
export const splitClip = (doc: SequenceDocument, clipId: string, at: number): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const time = snap(doc, at);
  const inside = (candidate: Clip) => candidate.start < time && time < clipEnd(candidate);
  if (!inside(clip)) {
    return invalid(`split point ${time} is outside clip ${clipId}`);
  }
  const partner = partnerOf(doc, clip);
  const halves = [clip, ...(partner && inside(partner) ? [partner] : [])];
  const rightLinkId = halves.length === 2 ? createItemId('link') : null;
  const rightIds = new Map(halves.map((half) => [half.id, createItemId('clip')]));
  const cuts = new Map(halves.map((half) => [half.id, half.source.in + time - half.start]));
  const clampFade = (fade: number | undefined, length: number) =>
    fade === undefined ? undefined : Math.min(fade, length);

  const clips = doc.clips.flatMap((other) => {
    const cut = cuts.get(other.id);
    if (cut === undefined) {
      return [other];
    }
    return [
      {
        ...other,
        fadeIn: clampFade(other.fadeIn, cut - other.source.in),
        fadeOut: undefined,
        source: { ...other.source, out: cut },
      },
      {
        ...other,
        fadeIn: undefined,
        fadeOut: clampFade(other.fadeOut, other.source.out - cut),
        id: rightIds.get(other.id)!,
        linkId: rightLinkId,
        // The soundtrack's takes and their sound stay with the left piece.
        soundtrack: undefined,
        source: { ...other.source, in: cut },
        start: time,
      },
    ];
  });
  // A link keeps pointing at the half that still shows its frame.
  const relink = (keyframe: Keyframe): Keyframe => {
    const link = keyframe.link;
    const cut = link ? cuts.get(link.clipId) : undefined;
    if (!link || cut === undefined) {
      return keyframe;
    }
    const right = link.edge ? link.edge === 'last' : link.sourceAt >= cut;
    return right ? { ...keyframe, link: { ...link, clipId: rightIds.get(link.clipId)! } } : keyframe;
  };
  const regions = doc.regions.map((region) => ({
    ...region,
    attach:
      region.attach && rightIds.has(region.attach.clipId)
        ? { ...region.attach, clipId: rightIds.get(region.attach.clipId)! }
        : region.attach,
    keyframes: region.keyframes.map(relink),
  }));
  const transitions = doc.transitions.map((transition) =>
    rightIds.has(transition.fromClipId)
      ? { ...transition, fromClipId: rightIds.get(transition.fromClipId)! }
      : transition
  );
  return commit(doc, { ...doc, clips, regions, transitions });
};

/**
 * Removes a clip and, unless `alone`, its linked partner, with their transitions and those transitions' bridge regions,
 * with the sound the bridges' takes added. The format and in/out reset once no video clip or region remains, so the
 * next picture may set another.
 */
export const removeClip = (doc: SequenceDocument, clipId: string, alone = false): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const partnerId = partnerOf(doc, clip)?.id;
  const removed = new Set([clipId, alone ? undefined : partnerId]);
  const kept = (transition: Transition) => !removed.has(transition.fromClipId) && !removed.has(transition.toClipId);
  const transitions = doc.transitions.filter(kept);
  const droppedRegionIds = new Set(doc.transitions.filter((transition) => !kept(transition)).map((t) => t.regionId));
  // A dropped bridge's take sound goes with it, as on setTransitionType.
  const sounds = new Set(
    doc.regions.filter((region) => droppedRegionIds.has(region.id)).flatMap((region) => bridgeSounds(doc, region))
  );
  // A keyframe keeps its copied image but no longer follows a clip that is gone; it stays flagged until dismissed.
  const regions = doc.regions
    .filter((region) => !droppedRegionIds.has(region.id))
    .map((region) => ({
      ...region,
      keyframes: region.keyframes.map((keyframe) =>
        keyframe.link && removed.has(keyframe.link.clipId) ? { ...keyframe, link: null, sourceChanged: true } : keyframe
      ),
    }));
  const clips = doc.clips
    .filter((other) => !removed.has(other.id) && !sounds.has(other.id))
    .map((other) => (other.id === partnerId ? { ...other, linkId: null } : other));
  const result = commit(doc, {
    ...doc,
    clips,
    ...(regions.length === 0 && clips.every((other) => other.source.stream === 'audio')
      ? { format: null, inOut: null }
      : {}),
    regions,
    transitions,
  });
  // Deleted alone, a blended picture leaves its sound overlapping the next one with no transition to allow it.
  const dropped = alone ? doc.transitions.find((transition) => isBlending(transition) && !kept(transition)) : undefined;
  return !result.ok && result.error.code === 'invalid' && dropped
    ? invalid(`transition ${dropped.id} blends the sound of ${clipId}`)
    : result;
};

/**
 * Slides every clip and region on `fixed`'s track starting at or after `from` (but `fixed`, the transition's earlier
 * clip, which may start there when the transition spans all of it), and the linked partners of moved clips, by
 * `delta`. Regions attached to a moved clip are left to `commit`, which moves them with their clip's end.
 */
const ripple = (doc: SequenceDocument, fixed: Clip, from: number, delta: number): SequenceDocument => {
  const trackId = fixed.trackId;
  const moved = new Set(
    doc.clips
      .filter((clip) => clip.trackId === trackId && clip.start >= from && clip.id !== fixed.id)
      .map((clip) => clip.id)
  );
  for (const clip of doc.clips.filter((other) => moved.has(other.id))) {
    const partner = partnerOf(doc, clip);
    if (partner) {
      moved.add(partner.id);
    }
  }
  return {
    ...doc,
    clips: doc.clips.map((clip) => (moved.has(clip.id) ? { ...clip, start: clip.start + delta } : clip)),
    regions: doc.regions.map((region) =>
      region.trackId === trackId && region.start >= from && !(region.attach && moved.has(region.attach.clipId))
        ? { ...region, start: region.start + delta }
        : region
    ),
  };
};

const DEFAULT_TRANSITION_TICKS = TICKS_PER_SECOND;

/** 1 s, at most half the shorter clip, on the frame grid; 0 when half the shorter clip is under one frame. */
export const defaultTransitionTicks = (doc: SequenceDocument, from: Clip, to: Clip): number => {
  const frame = frameTicks(doc);
  const shorter = Math.min(from.source.out - from.source.in, to.source.out - to.source.in);
  return Math.floor(Math.min(DEFAULT_TRANSITION_TICKS, shorter / 2) / frame) * frame;
};

/**
 * Joins a clip to the clip that starts where it ends on its track with a blending transition, sliding that clip and
 * everything after it on the track (with linked partners) left by the duration, so the two overlap by exactly it.
 * The default duration is `defaultTransitionTicks`; clips too short for one frame of it are refused.
 */
export const addTransition = (
  doc: SequenceDocument,
  fromClipId: string,
  type: BlendingType,
  duration?: number
): EditResult => {
  const from = doc.clips.find((clip) => clip.id === fromClipId);
  if (!from) {
    return notFound(fromClipId);
  }
  const to = doc.clips.find((clip) => clip.trackId === from.trackId && clip.start === clipEnd(from));
  if (!to) {
    return invalid(`clip ${fromClipId} has no clip starting where it ends`);
  }
  if (doc.transitions.some((transition) => transition.fromClipId === from.id || transition.toClipId === to.id)) {
    return invalid(`clip ${fromClipId} or the next clip already has a transition`);
  }
  const length = duration === undefined ? defaultTransitionTicks(doc, from, to) : snap(doc, duration);
  if (length <= 0) {
    return invalid(`clip ${fromClipId} or the next clip is too short for a transition`);
  }
  const transition: Transition = {
    duration: length,
    fromClipId,
    id: createItemId('transition'),
    regionId: null,
    toClipId: to.id,
    type,
  };
  const next = { ...ripple(doc, from, to.start, -length), transitions: [...doc.transitions, transition] };
  return soundsOutOfOrder(next) ?? commit(doc, next);
};

/** Issue prefix for a transition removal whose slide back would overlap another item. */
export const SLIDE_BACK_BLOCKED = 'slide back blocked';

/** Removes a transition; a blending one slides its later clip and everything after it back right by its duration. */
export const removeTransition = (doc: SequenceDocument, transitionId: string): EditResult => {
  const transition = doc.transitions.find((candidate) => candidate.id === transitionId);
  if (!transition) {
    return notFound(transitionId);
  }
  const from = doc.clips.find((clip) => clip.id === transition.fromClipId);
  const to = doc.clips.find((clip) => clip.id === transition.toClipId);
  const rest = doc.transitions.filter((other) => other.id !== transitionId);
  const next = from && to && isBlending(transition) ? ripple(doc, from, to.start, transition.duration) : doc;
  const result = commit(doc, { ...next, transitions: rest });
  // Only the slide back can collide: something now sits where the later clips would return to.
  return !result.ok && result.error.code === 'invalid' && next !== doc
    ? { error: { code: 'invalid', issues: [`${SLIDE_BACK_BLOCKED}: ${result.error.issues.join('; ')}`] }, ok: false }
    : result;
};

/**
 * Sets a blending transition's duration, its clips' overlap (a frame up to the shorter clip), sliding the later clip
 * and everything after it on the track (with linked partners) by the change.
 */
export const setTransitionDuration = (doc: SequenceDocument, transitionId: string, duration: number): EditResult => {
  const transition = doc.transitions.find((candidate) => candidate.id === transitionId);
  const from = doc.clips.find((clip) => clip.id === transition?.fromClipId);
  const to = doc.clips.find((clip) => clip.id === transition?.toClipId);
  if (!transition || !from || !to) {
    return notFound(transitionId);
  }
  if (!isBlending(transition)) {
    return invalid(`transition ${transitionId} is not a blending transition`);
  }
  const length = snap(doc, duration);
  const max = Math.min(from.source.out - from.source.in, to.source.out - to.source.in);
  if (!(length >= frameTicks(doc) && length <= max)) {
    return invalid(`transition ${transitionId} must last a frame to ${max} ticks`);
  }
  const transitions = doc.transitions.map((other) =>
    other.id === transitionId ? { ...other, duration: length } : other
  );
  const next = { ...ripple(doc, from, to.start, transition.duration - length), transitions };
  return soundsOutOfOrder(next) ?? commit(doc, next);
};

/**
 * The duration `setTransitionDuration` takes for `wanted`, found by trying it: `wanted` (kept to a frame up to the
 * shorter clip) where it fits, else one on the way there from the current duration whose next frame is refused, and
 * `stopped`. What fits can have gaps, as a sound slides over a shorter one and clears it again: the search halves
 * between a duration that fits and one that does not, so it ends at the edge of a gap all the same. Null when the transition or its
 * clips are missing, or the current duration itself is refused (a document saved with its sounds out of order).
 */
export const fitTransitionDuration = (
  doc: SequenceDocument,
  transitionId: string,
  wanted: number
): { duration: number; stopped: boolean } | null => {
  const transition = doc.transitions.find((candidate) => candidate.id === transitionId);
  const from = doc.clips.find((clip) => clip.id === transition?.fromClipId);
  const to = doc.clips.find((clip) => clip.id === transition?.toClipId);
  const fits = (duration: number) => setTransitionDuration(doc, transitionId, duration).ok;
  if (!transition || !from || !to || !fits(transition.duration)) {
    return null;
  }
  const frame = frameTicks(doc);
  const longest = Math.min(from.source.out - from.source.in, to.source.out - to.source.in);
  const target = Math.max(frame, Math.min(Math.floor(longest / frame) * frame, snap(doc, wanted)));
  const met = setTransitionDuration(doc, transitionId, target);
  // A locked track refuses every duration alike: nothing on the way there is the reason, and the edit names the lock.
  if (met.ok || met.error.code === 'locked') {
    return { duration: target, stopped: false };
  }
  let duration = transition.duration;
  let refused = target;
  while (Math.abs(refused - duration) > frame) {
    const middle = snap(doc, (duration + refused) / 2);
    if (fits(middle)) {
      duration = middle;
    } else {
      refused = middle;
    }
  }
  return { duration, stopped: true };
};

/** A blending transition lets linked sounds overlap, so a link change that leaves them overlapping unlinked is refused. */
const commitLinks = (doc: SequenceDocument, clips: Clip[]): EditResult => {
  const result = commit(doc, { ...doc, clips });
  const changed = new Set(clips.filter((clip, index) => clip.linkId !== doc.clips[index]!.linkId).map((c) => c.id));
  const transition = doc.transitions.find(
    (candidate) => isBlending(candidate) && (changed.has(candidate.fromClipId) || changed.has(candidate.toClipId))
  );
  return !result.ok && transition
    ? invalid(`transition ${transition.id} joins a clip whose link would change`)
    : result;
};

/** Starts the issue when a generated transition cannot blend again: its clips are on different tracks. */
export const TRANSITION_APART = 'transition clips apart';

/** Sets a blending type; on a generated transition, its bridge goes and the later clips slide back to overlap again. */
export const setTransitionType = (doc: SequenceDocument, transitionId: string, type: BlendingType): EditResult => {
  const transition = doc.transitions.find((candidate) => candidate.id === transitionId);
  if (!transition) {
    return notFound(transitionId);
  }
  const from = doc.clips.find((clip) => clip.id === transition.fromClipId);
  const to = doc.clips.find((clip) => clip.id === transition.toClipId);
  const transitions = doc.transitions.map((other) =>
    other.id === transitionId ? { ...other, regionId: null, type } : other
  );
  if (isBlending(transition)) {
    return commit(doc, { ...doc, transitions });
  }
  if (transition.type !== 'generate' || !from || !to) {
    return invalid(`transition ${transitionId} is not a blending or generated transition`);
  }
  if (from.trackId !== to.trackId) {
    return invalid(`${TRANSITION_APART}: ${transitionId}`);
  }
  // The bridge goes, and the sound its takes added with it.
  const bridge = doc.regions.find((region) => region.id === transition.regionId);
  const sounds = new Set(bridge ? bridgeSounds(doc, bridge) : []);
  const unbridged = {
    ...doc,
    clips: doc.clips.filter((clip) => !sounds.has(clip.id)),
    regions: doc.regions.filter((region) => region.id !== transition.regionId),
  };
  const back = clipEnd(from) - transition.duration - to.start;
  return commit(doc, { ...ripple(unbridged, from, to.start, back), transitions });
};

/**
 * Turns a blending transition into a generated one: the overlap opens into a gap as long as the blend (the later clip
 * and everything after it on the track, with linked partners, slide on), filled by a bridge region from the earlier
 * clip's last frame (`images.before`) to the later clip's first (`images.after`), attached to the earlier clip.
 */
export const generateTransition = (
  doc: SequenceDocument,
  transitionId: string,
  images: { before: string; after: string }
): EditResult => {
  const transition = doc.transitions.find((candidate) => candidate.id === transitionId);
  const from = doc.clips.find((clip) => clip.id === transition?.fromClipId);
  const to = doc.clips.find((clip) => clip.id === transition?.toClipId);
  if (!transition || !from || !to) {
    return notFound(transitionId);
  }
  if (!isBlending(transition)) {
    return invalid(`transition ${transitionId} is not a blending transition`);
  }
  const length = transition.duration;
  const keyframe = (at: number, imageName: string, link: Keyframe['link']): Keyframe => ({
    at,
    id: createItemId('keyframe'),
    image: { imageName },
    link,
    sourceChanged: false,
  });
  const region: Region = withSegments({
    attach: { clipId: from.id, edge: 'end' },
    duration: length,
    id: createItemId('region'),
    keyframes: [
      keyframe(0, images.before, {
        clipId: from.id,
        edge: 'last',
        sourceAt: from.source.out,
        videoName: from.source.videoName,
      }),
      keyframe(length, images.after, {
        clipId: to.id,
        edge: 'first',
        sourceAt: to.source.in,
        videoName: to.source.videoName,
      }),
    ],
    kind: 'bridge',
    prompt: '',
    segments: [],
    settings: null,
    start: clipEnd(from),
    trackId: from.trackId,
  });
  const opened = ripple(doc, from, to.start, 2 * length);
  return commit(doc, {
    ...opened,
    regions: [...opened.regions, region],
    transitions: doc.transitions.map((other) =>
      other.id === transitionId ? { ...other, regionId: region.id, type: 'generate' } : other
    ),
  });
};

/** Adds a generated transition after a clip in one edit: `addTransition`'s default dissolve, then `generateTransition`. */
export const addGeneratedTransition = (
  doc: SequenceDocument,
  fromClipId: string,
  images: { before: string; after: string }
): EditResult => {
  const added = addTransition(doc, fromClipId, 'dissolve');
  if (!added.ok) {
    return added;
  }
  const transition = added.document.transitions.find((candidate) => candidate.fromClipId === fromClipId)!;
  const generated = generateTransition(added.document, transition.id, images);
  return generated.ok
    ? { ...generated, blockedRegionIds: [...new Set([...added.blockedRegionIds, ...generated.blockedRegionIds])] }
    : generated;
};

/** Links one video and one audio clip, dropping any link either had before. */
export const linkClips = (doc: SequenceDocument, clipIdA: string, clipIdB: string): EditResult => {
  if (clipIdA === clipIdB) {
    return invalid(`clip ${clipIdA} cannot link to itself`);
  }
  const pair = [clipIdA, clipIdB].map((id) => doc.clips.find((clip) => clip.id === id));
  const missing = [clipIdA, clipIdB].find((_, index) => !pair[index]);
  if (missing !== undefined) {
    return notFound(missing);
  }
  const oldLinks = new Set(pair.map((clip) => clip!.linkId).filter((linkId) => linkId !== null));
  const linkId = createItemId('link');
  const clips = doc.clips.map((clip) => {
    if (clip.id === clipIdA || clip.id === clipIdB) {
      return { ...clip, linkId };
    }
    return clip.linkId !== null && oldLinks.has(clip.linkId) ? { ...clip, linkId: null } : clip;
  });
  return commitLinks(doc, clips);
};

export const unlinkClip = (doc: SequenceDocument, clipId: string): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const clips = doc.clips.map((other) =>
    other.id === clipId || (clip.linkId !== null && other.linkId === clip.linkId) ? { ...other, linkId: null } : other
  );
  return commitLinks(doc, clips);
};

/** Replaces a keyframe's image with its linked source frame; accepted segments using that keyframe go out of date. */
export const updateKeyframeFromSource = (
  doc: SequenceDocument,
  regionId: string,
  keyframeId: string,
  imageName: string
): EditResult => {
  const region = doc.regions.find((candidate) => candidate.id === regionId);
  const index = region?.keyframes.findIndex((keyframe) => keyframe.id === keyframeId) ?? -1;
  if (!region || index < 0) {
    return notFound(region ? keyframeId : regionId);
  }
  const keyframe = region.keyframes[index]!;
  const sourceAt =
    keyframe.link &&
    linkedSourceTime(
      keyframe.link,
      doc.clips.find((clip) => clip.id === keyframe.link!.clipId)
    );
  if (!keyframe.link || sourceAt === null) {
    return invalid(`keyframe ${keyframeId} has no source frame`);
  }
  // Segment i spans keyframes i..i+1; a single-segment region uses every keyframe.
  const touches = (segmentIndex: number) =>
    segmentCount(region) === 1 || segmentIndex === index || segmentIndex === index - 1;
  const updated: Region = {
    ...region,
    keyframes: region.keyframes.map((other) =>
      other.id === keyframeId
        ? { ...other, image: { imageName }, link: { ...keyframe.link!, sourceAt }, sourceChanged: false }
        : other
    ),
    segments: region.segments.map((segment, segmentIndex) =>
      segment.acceptedCandidateId !== null && touches(segmentIndex) ? { ...segment, outOfDate: true } : segment
    ),
  };
  return commit(doc, { ...doc, regions: doc.regions.map((other) => (other.id === regionId ? updated : other)) });
};

type TrackKind = Track['kind'];

const nextTrackName = (doc: SequenceDocument, kind: TrackKind): string => {
  const prefix = kind === 'video' ? 'V' : 'A';
  const names = new Set(doc.tracks.map((track) => track.name));
  let number = 1;
  while (names.has(`${prefix}${number}`)) {
    number += 1;
  }
  return `${prefix}${number}`;
};

/** Adds a track at `at` in the track order, the end by default. */
export const addTrack = (
  doc: SequenceDocument,
  kind: TrackKind,
  trackId = createItemId('track'),
  at = doc.tracks.length
): EditResult => {
  const track: Track = { id: trackId, kind, locked: false, name: nextTrackName(doc, kind), off: false, solo: false };
  return commit(doc, { ...doc, tracks: [...doc.tracks.slice(0, at), track, ...doc.tracks.slice(at)] });
};

/**
 * Where sound placed with a picture on `pictureTrackId` goes, so the pair stays together: the first audio track with
 * room among those directly below the picture's track, or (`trackId` undefined) a new one at `at`, after them. A
 * locked one is passed over, and so is a muted or (while another is soloed) unsoloed one, as sound there would not be
 * heard; but while a track elsewhere is soloed a new track would not be heard either, so the first unlocked one with
 * room is used before one is added.
 */
export const soundTrack = (
  doc: SequenceDocument,
  pictureTrackId: string,
  start: number,
  length: number
): { at: number; trackId?: string } => {
  const anySolo = doc.tracks.some((track) => track.kind === 'audio' && track.solo);
  let at = doc.tracks.findIndex((track) => track.id === pictureTrackId) + 1;
  let unheard: string | undefined;
  for (let track = doc.tracks[at]; track?.kind === 'audio'; track = doc.tracks[++at]) {
    if (track.locked || overlapsOnTrack(doc, track.id, start, start + length, new Set())) {
      continue;
    }
    if (!track.off && (!anySolo || track.solo)) {
      return { at, trackId: track.id };
    }
    unheard ??= track.id;
  }
  return anySolo && unheard !== undefined ? { at, trackId: unheard } : { at };
};

/** `off` hides a video track or mutes an audio one; flags change even on a locked track. */
export const updateTrack = (
  doc: SequenceDocument,
  trackId: string,
  patch: Partial<Pick<Track, 'locked' | 'off' | 'solo'>>
): EditResult =>
  doc.tracks.some((track) => track.id === trackId)
    ? commit(doc, {
        ...doc,
        tracks: doc.tracks.map((track) => (track.id === trackId ? { ...track, ...patch } : track)),
      })
    : notFound(trackId);

/**
 * Sets how one clip draws on the timeline, even on a locked track; its linked partner keeps its own. A `frames` key
 * set to undefined returns the clip to the timeline's default.
 */
export const setClipAppearance = (
  doc: SequenceDocument,
  clipId: string,
  appearance: { frames?: ClipFramesMode; hideName?: boolean }
): EditResult => {
  if (!doc.clips.some((clip) => clip.id === clipId)) {
    return notFound(clipId);
  }
  const clips = doc.clips.map((clip) => {
    if (clip.id !== clipId) {
      return clip;
    }
    // Assigned in place, so a setting that does not change leaves the clip's JSON, and so the undo history, alone.
    const next: Clip = { ...clip };
    if ('frames' in appearance) {
      if (appearance.frames === undefined) {
        delete next.frames;
      } else {
        next.frames = appearance.frames;
      }
    }
    if (appearance.hideName) {
      next.hideName = true;
    } else if ('hideName' in appearance) {
      delete next.hideName;
    }
    return next;
  });
  return commit(doc, { ...doc, clips });
};

/** The clip that plays a clip's sound and carries its gain and fades: itself if audio, else its linked sound. */
export const soundClipOf = (doc: SequenceDocument, clip: Clip): Clip | undefined =>
  clip.source.stream === 'audio' ? clip : partnerOf(doc, clip);

export const GAIN_DB_RANGE = { max: 12, min: -60 } as const;

type SoundBlend = { fadeIn?: number; fadeOut?: number };
const NO_BLEND: SoundBlend = {};
const soundBlendCache = new WeakMap<SequenceDocument, Map<string, SoundBlend>>();

/**
 * The blend durations that fade a sound clip's start and end in place of its own fades: a blending transition's, where
 * its clips' linked sounds overlap on one track by it, as sequence_render_graph.py joins them.
 */
export const soundBlend = (doc: SequenceDocument, sound: Clip): SoundBlend => {
  let blends = soundBlendCache.get(doc);
  if (!blends) {
    blends = new Map();
    for (const transition of doc.transitions.filter(isBlending)) {
      const [from, to] = [transition.fromClipId, transition.toClipId].map((id) => doc.clips.find((c) => c.id === id));
      const [a, b] = [from && partnerOf(doc, from), to && partnerOf(doc, to)];
      if (a && b && a.trackId === b.trackId && b.start === clipEnd(a) - transition.duration) {
        blends.set(a.id, { ...blends.get(a.id), fadeOut: transition.duration });
        blends.set(b.id, { ...blends.get(b.id), fadeIn: transition.duration });
      }
    }
    soundBlendCache.set(doc, blends);
  }
  return blends.get(sound.id) ?? NO_BLEND;
};

/**
 * Sets the gain (dB) and fades (ticks, on the frame grid, kept within the clip together) of a clip's sound clip; 0
 * removes a setting.
 */
export const setClipSound = (
  doc: SequenceDocument,
  clipId: string,
  sound: { gainDb?: number; fadeIn?: number; fadeOut?: number }
): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const target = soundClipOf(doc, clip);
  if (!target) {
    return invalid(`clip ${clipId} has no sound`);
  }
  const { gainDb, fadeIn, fadeOut } = sound;
  if (gainDb !== undefined && !(gainDb >= GAIN_DB_RANGE.min && gainDb <= GAIN_DB_RANGE.max)) {
    return invalid(`gain ${gainDb} dB is outside ${GAIN_DB_RANGE.min} to ${GAIN_DB_RANGE.max}`);
  }
  if ([fadeIn, fadeOut].some((fade) => fade !== undefined && !Number.isFinite(fade))) {
    return invalid(`clip ${clipId} fades must be finite`);
  }
  const blend = soundBlend(doc, target);
  const blended = (['fadeIn', 'fadeOut'] as const).filter((key) => blend[key] !== undefined);
  const refused = blended.find((key) => sound[key]);
  if (refused) {
    return invalid(`transition fades the sound of ${clipId} at its ${refused === 'fadeIn' ? 'start' : 'end'}`);
  }
  const length = target.source.out - target.source.in;
  // Assigned in place, so a value that does not change leaves the clip's JSON, and so the undo history, alone.
  const next: Clip = { ...target };
  const assign = (key: 'gainDb' | 'fadeIn' | 'fadeOut', value: number) => {
    if (value === 0) {
      delete next[key];
    } else {
      next[key] = value;
    }
  };
  // The render ignores a fade on a blended side: a stored one waits for the transition to go, and gives way below.
  const kept = (key: 'fadeIn' | 'fadeOut') => (blend[key] === undefined ? (next[key] ?? 0) : 0);
  const fade = (ticks: number, room: number) => Math.min(Math.max(0, snap(doc, ticks)), room);
  if (gainDb !== undefined) {
    assign('gainDb', gainDb);
  }
  if (fadeIn !== undefined) {
    assign('fadeIn', fade(fadeIn, length - (fadeOut === undefined ? kept('fadeOut') : 0)));
  }
  if (fadeOut !== undefined) {
    assign('fadeOut', fade(fadeOut, length - kept('fadeIn')));
  }
  const fitted = withoutUnfitHiddenFades(doc, next);
  return commit(doc, { ...doc, clips: doc.clips.map((other) => (other.id === target.id ? fitted : other)) });
};

/** Shows or hides a region's title on the timeline, even on a locked track. */
export const setRegionHideName = (doc: SequenceDocument, regionId: string, hideName: boolean): EditResult => {
  if (!doc.regions.some((region) => region.id === regionId)) {
    return notFound(regionId);
  }
  const regions = doc.regions.map((region) => {
    if (region.id !== regionId) {
      return region;
    }
    const { hideName: _hideName, ...shown } = region;
    return hideName ? { ...shown, hideName: true as const } : shown;
  });
  return commit(doc, { ...doc, regions });
};

/** Removes an empty, unlocked track; the timeline keeps at least one track of each kind for drops to land on. */
export const removeTrack = (doc: SequenceDocument, trackId: string): EditResult => {
  const track = doc.tracks.find((candidate) => candidate.id === trackId);
  if (!track) {
    return notFound(trackId);
  }
  const blocker = removeTrackBlocker(doc, track);
  if (blocker === 'locked') {
    return { error: { code: 'locked', trackId }, ok: false };
  }
  if (blocker) {
    return invalid(`track ${trackId} ${blocker === 'notEmpty' ? 'is not empty' : 'is the last of its kind'}`);
  }
  return commit(doc, { ...doc, tracks: doc.tracks.filter((other) => other.id !== trackId) });
};

/** Why a track cannot be removed, or null. */
export const removeTrackBlocker = (doc: SequenceDocument, track: Track): 'locked' | 'notEmpty' | 'last' | null => {
  if (track.locked) {
    return 'locked';
  }
  if (
    doc.clips.some((clip) => clip.trackId === track.id) ||
    doc.regions.some((region) => region.trackId === track.id)
  ) {
    return 'notEmpty';
  }
  return doc.tracks.some((other) => other.kind === track.kind && other.id !== track.id) ? null : 'last';
};

/** Moves a track to `index` in the track order; video and audio tracks may be in any order. */
export const moveTrack = (doc: SequenceDocument, trackId: string, index: number): EditResult => {
  const track = doc.tracks.find((candidate) => candidate.id === trackId);
  if (!track) {
    return notFound(trackId);
  }
  if (!Number.isInteger(index) || index < 0 || index >= doc.tracks.length) {
    return invalid(`track index ${index} is out of range`);
  }
  const tracks = doc.tracks.filter((other) => other.id !== trackId);
  tracks.splice(index, 0, track);
  return commit(doc, { ...doc, tracks });
};

/**
 * A gallery video as the timeline places it; `audio: 'only'` is an audio upload stored as a waveform video, and
 * `audio: 'none'` a video with no sound track.
 */
export type PlacedVideo = MediaFormat & { durationSeconds: number; name: string; audio: 'linked' | 'only' | 'none' };

const STREAMS_PLACED: Record<PlacedVideo['audio'], readonly TrackKind[]> = {
  linked: ['video', 'audio'],
  none: ['video'],
  only: ['audio'],
};

/**
 * Places a video at `start`, its picture and its sound (linked, if it has both) on the tracks `placement` picks for a
 * drop on `trackId` (null: below the tracks). One document change, so one undo step.
 */
export const placeVideo = (
  doc: SequenceDocument,
  video: PlacedVideo,
  { start, trackId }: { start: number; trackId: string | null }
): EditResult => {
  const length = Math.round(video.durationSeconds * TICKS_PER_SECOND);
  const streams = STREAMS_PLACED[video.audio];
  const target = doc.tracks.find((track) => track.id === trackId);
  let result: EditResult = { blockedRegionIds: [], document: doc, ok: true };
  const clipIds: string[] = [];
  const placedOn: string[] = [];
  for (const [index, stream] of streams.entries()) {
    const current: SequenceDocument = result.document;
    const place = placement(current, stream, target, index > 0 ? placedOn[0]! : null, start, length);
    let placeOn = place.trackId;
    if (placeOn === undefined) {
      placeOn = createItemId('track');
      result = addTrack(current, stream, placeOn, place.at);
      if (!result.ok) {
        return result;
      }
    }
    const clipId = createItemId('clip');
    clipIds.push(clipId);
    placedOn.push(placeOn);
    const clip: Clip = {
      id: clipId,
      linkId: null,
      source: { in: 0, out: length, stream, videoName: video.name },
      start,
      trackId: placeOn,
    };
    result = addClip(result.document, clip, video);
    if (!result.ok) {
      return result;
    }
  }
  if (clipIds.length === 2) {
    result = linkClips(result.document, clipIds[0]!, clipIds[1]!);
  }
  return result;
};

/**
 * The track a placed stream goes on, or (`trackId` undefined) where a new one goes. The drop's track when of the
 * stream's kind; sound beside its picture, or beside a video track dropped on; a picture dropped on an audio track on
 * the first free video track, else a new one right above that audio track's run. A drop below the tracks: the end.
 */
const placement = (
  doc: SequenceDocument,
  stream: TrackKind,
  target: Track | undefined,
  pictureTrackId: string | null,
  start: number,
  length: number
): { at?: number; trackId?: string } => {
  if (target?.kind === stream) {
    return { trackId: target.id };
  }
  if (stream === 'audio' && (pictureTrackId ?? target)) {
    return soundTrack(doc, pictureTrackId ?? target!.id, start, length);
  }
  if (!target) {
    return {};
  }
  const free = doc.tracks.find(
    (track) =>
      track.kind === 'video' &&
      !track.locked &&
      !track.off &&
      !overlapsOnTrack(doc, track.id, start, start + length, new Set())
  );
  let at = doc.tracks.indexOf(target);
  while (doc.tracks[at - 1]?.kind === 'audio') {
    at -= 1;
  }
  return free ? { trackId: free.id } : { at };
};

/** Places videos one after another from `start` as one document change; a drop below the tracks shares one new track. */
export const placeVideos = (
  doc: SequenceDocument,
  videos: readonly PlacedVideo[],
  { start, trackId }: { start: number; trackId: string | null }
): EditResult => {
  const first = videos[0];
  if (!first) {
    return invalid('no videos to place');
  }
  let result: EditResult = { blockedRegionIds: [], document: doc, ok: true };
  let target = trackId;
  if (target === null) {
    target = createItemId('track');
    result = addTrack(doc, first.audio === 'only' ? 'audio' : 'video', target);
  }
  let at = start;
  for (const video of videos) {
    if (!result.ok) {
      return result;
    }
    const length = Math.round(video.durationSeconds * TICKS_PER_SECOND);
    at = firstGap(result.document, target, at, length);
    result = placeVideo(result.document, video, { start: at, trackId: target });
    at += length;
  }
  return result;
};

/** The first start at or after `start` where `length` ticks fit on the track: a drop onto a clip lands after it. */
const firstGap = (doc: SequenceDocument, trackId: string, start: number, length: number): number => {
  const items = [
    ...doc.clips.filter((clip) => clip.trackId === trackId).map((clip) => ({ end: clipEnd(clip), start: clip.start })),
    ...doc.regions
      .filter((region) => region.trackId === trackId)
      .map((region) => ({ end: region.start + region.duration, start: region.start })),
  ].sort((a, b) => a.start - b.start);
  let at = start;
  for (const item of items) {
    if (item.start < at + length && at < item.end) {
      at = item.end;
    }
  }
  return at;
};

const newSegment = (): Region['segments'][number] => ({
  acceptedCandidateId: null,
  candidates: [],
  id: createItemId('segment'),
  outOfDate: false,
});

/** One segment per keyframe gap; segments survive while their count does. */
const withSegments = (region: Region): Region =>
  region.segments.length === segmentCount(region)
    ? region
    : { ...region, segments: Array.from({ length: segmentCount(region) }, newSegment) };

/** A free region with no keyframes, ready for `addRegion`. */
export const createFreeRegion = (trackId: string, start: number, duration: number, keyframes: Keyframe[] = []) =>
  withSegments({
    attach: null,
    duration,
    id: createItemId('region'),
    keyframes,
    kind: 'free',
    prompt: '',
    segments: [],
    settings: null,
    start,
    trackId,
  });

/** An extend region after a video clip, attached to its end: it continues the clip from its out point. */
export const extendClip = (doc: SequenceDocument, clipId: string, duration: number): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  if (clip.source.stream !== 'video') {
    return invalid(`clip ${clipId} has no picture to extend`);
  }
  const region = withSegments({
    attach: { clipId, edge: 'end' },
    duration: snap(doc, duration),
    id: createItemId('region'),
    keyframes: [],
    kind: 'extend',
    prompt: '',
    segments: [],
    settings: null,
    start: clipEnd(clip),
    trackId: clip.trackId,
  });
  return commit(doc, { ...doc, regions: [...doc.regions, region] });
};

export type RegenerateSpanProblem = 'edge' | 'transition' | 'bothEnds' | 'locked';

/** Why `regenerateSpan` would refuse this span, in terms a person can act on; null when it can cut it. */
export const regenerateSpanProblem = (
  doc: SequenceDocument,
  clipId: string,
  start: number,
  end: number
): RegenerateSpanProblem | null => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  const [from, to] = [snap(doc, start), snap(doc, end)];
  if (!clip || clip.source.stream !== 'video' || !(clip.start < from && from < to && to < clipEnd(clip))) {
    return 'edge';
  }
  if (doc.tracks.find((track) => track.id === clip.trackId)?.locked) {
    return 'locked';
  }
  const entering = doc.transitions.find((transition) => transition.toClipId === clipId);
  const leaving = doc.transitions.find((transition) => transition.fromClipId === clipId);
  // The whole sound stays linked to the piece whose blend overlaps its partner's; one sound cannot follow both pieces.
  if (entering && leaving && isBlending(entering) && isBlending(leaving)) {
    return 'bothEnds';
  }
  // A generated transition's clips do not overlap, so it covers none of either.
  const covered = (transition: Transition | undefined) =>
    transition && isBlending(transition) ? transition.duration : 0;
  return from < clip.start + covered(entering) || to > clipEnd(clip) - covered(leaving) ? 'transition' : null;
};

/**
 * Cuts the picture of a video clip between `start` and `end` out and fills the gap with a region from the frame before
 * it (`images.before`) to the frame after it (`images.after`). The clip's sound stays whole and in place: unlinked,
 * so editing either picture piece leaves it alone, unless a blend at one end needs it linked to that end's piece
 * (sound overlapping across a blend is allowed only between linked partners).
 */
export const regenerateSpan = (
  doc: SequenceDocument,
  clipId: string,
  start: number,
  end: number,
  images: { before: string; after: string }
): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const problem = regenerateSpanProblem(doc, clipId, start, end);
  if (problem === 'locked') {
    return { error: { code: 'locked', trackId: clip.trackId }, ok: false };
  }
  if (problem) {
    return invalid(`span cannot be regenerated: ${problem}`);
  }
  const [from, to] = [snap(doc, start), snap(doc, end)];
  const linkSide = doc.transitions.some((transition) => transition.fromClipId === clipId && isBlending(transition))
    ? 'right'
    : doc.transitions.some((transition) => transition.toClipId === clipId && isBlending(transition))
      ? 'left'
      : null;
  const partner = partnerOf(doc, clip);
  const cutIn = clip.source.in + from - clip.start;
  const cutOut = clip.source.in + to - clip.start;
  const rightId = createItemId('clip');
  const left: Clip = {
    ...clip,
    fadeIn: clip.fadeIn === undefined ? undefined : Math.min(clip.fadeIn, cutIn - clip.source.in),
    fadeOut: undefined,
    linkId: linkSide === 'left' ? clip.linkId : null,
    source: { ...clip.source, out: cutIn },
  };
  const right: Clip = {
    ...clip,
    fadeIn: undefined,
    fadeOut: clip.fadeOut === undefined ? undefined : Math.min(clip.fadeOut, clip.source.out - cutOut),
    id: rightId,
    linkId: linkSide === 'right' ? clip.linkId : null,
    soundtrack: undefined,
    source: { ...clip.source, in: cutOut },
    start: to,
  };
  // As in `splitClip`: what follows the clip's end, or shows a frame after the cut, now belongs to the right piece.
  const relink = (keyframe: Keyframe): Keyframe =>
    keyframe.link?.clipId === clipId && (keyframe.link.edge === 'last' || keyframe.link.sourceAt >= cutOut)
      ? { ...keyframe, link: { ...keyframe.link, clipId: rightId } }
      : keyframe;
  const { videoName } = clip.source;
  const keyframe = (at: number, imageName: string, link: Keyframe['link']): Keyframe => ({
    at,
    id: createItemId('keyframe'),
    image: { imageName },
    link,
    sourceChanged: false,
  });
  const region: Region = {
    ...createFreeRegion(clip.trackId, from, to - from, [
      keyframe(0, images.before, { clipId, edge: 'last', sourceAt: cutIn, videoName }),
      keyframe(to - from, images.after, { clipId: rightId, edge: 'first', sourceAt: cutOut, videoName }),
    ]),
    keepsSound: true,
  };
  return commit(doc, {
    ...doc,
    clips: doc.clips.flatMap((other) =>
      other.id === clipId
        ? [left, right]
        : other.id === partner?.id && !linkSide
          ? [{ ...other, linkId: null }]
          : [other]
    ),
    regions: [
      ...doc.regions.map((other) => ({
        ...other,
        attach: other.attach?.clipId === clipId ? { ...other.attach, clipId: rightId } : other.attach,
        keyframes: other.keyframes.map(relink),
      })),
      region,
    ],
    transitions: doc.transitions.map((transition) =>
      transition.fromClipId === clipId ? { ...transition, fromClipId: rightId } : transition
    ),
  });
};

/** Starts the issue when a region would end past the longest render. */
export const PAST_LONGEST_RENDER = 'past the longest render';

/** Starts the issue when a region edit would put its take's sound over another clip; the track id follows. */
export const TAKE_SOUND_BLOCKED = 'take sound blocked';

const editRegion = (
  doc: SequenceDocument,
  regionId: string,
  change: (region: Region) => Region,
  extra: (next: SequenceDocument) => SequenceDocument = (next) => next
): EditResult => {
  const region = doc.regions.find((candidate) => candidate.id === regionId);
  if (!region) {
    return notFound(regionId);
  }
  const updated = withSegments(change(region));
  // An accepted take's sound plays with its picture: it moves as far as the take does, and stops where it stops.
  const before = acceptedSegments(region);
  const kept = new Map<string, Clip>();
  for (const after of acceptedSegments(updated)) {
    const earlier = before.find((other) => other.segmentId === after.segmentId && other.videoName === after.videoName);
    const sound = earlier && doc.clips.find((clip) => isTakeSound(clip, earlier.videoName, earlier.start));
    if (!sound) {
      continue;
    }
    const length = Math.min(sound.source.out - sound.source.in, after.span);
    if (sound.start !== after.start || length !== sound.source.out - sound.source.in) {
      kept.set(sound.id, {
        ...sound,
        fadeOut: sound.fadeOut === undefined ? undefined : Math.min(sound.fadeOut, length),
        source: { ...sound.source, out: sound.source.in + length },
        start: after.start,
      });
    }
  }
  const blocked = [...kept.values()].find((sound) =>
    overlapsOnTrack(doc, sound.trackId, sound.start, clipEnd(sound), new Set(kept.keys()))
  );
  if (blocked) {
    return invalid(`${TAKE_SOUND_BLOCKED}: ${blocked.trackId}`);
  }
  const clips = doc.clips.map((clip) => kept.get(clip.id) ?? clip);
  return commit(
    doc,
    extra({ ...doc, clips, regions: doc.regions.map((other) => (other.id === regionId ? updated : other)) })
  );
};

export const moveRegion = (doc: SequenceDocument, regionId: string, start: number, trackId?: string): EditResult =>
  editRegion(doc, regionId, (region) => ({ ...region, start: snap(doc, start), trackId: trackId ?? region.trackId }));

/** Sets a region's length; a keyframe at its end stays at its end. */
export const resizeRegion = (doc: SequenceDocument, regionId: string, duration: number): EditResult =>
  editRegion(doc, regionId, (region) => {
    const length = Math.max(frameTicks(doc), snap(doc, duration));
    return {
      ...region,
      duration: length,
      keyframes: region.keyframes.map((keyframe) =>
        keyframe.at === region.duration && keyframe.at > 0 ? { ...keyframe, at: length } : keyframe
      ),
    };
  });

/**
 * Moves one edge of a region to `at`, short of its neighbours on the track and at least a frame from the other edge.
 * Keyframes stay at its start and end.
 */
export const setRegionEdge = (
  doc: SequenceDocument,
  regionId: string,
  edge: 'start' | 'end',
  at: number
): EditResult =>
  // A region ending past the longest render could never be rendered.
  edge === 'end' && snap(doc, at) > MAX_RENDER_TICKS
    ? invalid(`${PAST_LONGEST_RENDER}: ${at}`)
    : editRegion(doc, regionId, (region) => {
        const frame = frameTicks(doc);
        const end = region.start + region.duration;
        const others = [
          ...doc.clips
            .filter((clip) => clip.trackId === region.trackId)
            .map((clip) => ({ end: clipEnd(clip), start: clip.start })),
          ...doc.regions
            .filter((other) => other.trackId === region.trackId && other.id !== regionId)
            .map((other) => ({ end: other.start + other.duration, start: other.start })),
        ];
        const floor = Math.max(0, ...others.filter((other) => other.end <= region.start).map((other) => other.end));
        const ceiling = Math.min(Infinity, ...others.filter((other) => other.start >= end).map((other) => other.start));
        const from = edge === 'start' ? Math.min(end - frame, Math.max(floor, snap(doc, at))) : region.start;
        const to = edge === 'end' ? Math.max(region.start + frame, Math.min(ceiling, snap(doc, at))) : end;
        const shift = region.start - from;
        return {
          ...region,
          duration: to - from,
          keyframes: region.keyframes.map((keyframe) => ({
            ...keyframe,
            at: keyframe.at === 0 ? 0 : keyframe.at === region.duration ? to - from : keyframe.at + shift,
          })),
          start: from,
        };
      });

/** Shortens a region's segments to the model's longest run (see `fitRegionToModel`). */
export const fitRegion = (doc: SequenceDocument, regionId: string, grid: ModelFrameGrid): EditResult =>
  doc.format
    ? editRegion(doc, regionId, (region) => fitRegionToModel(region, grid, doc.format!.fps))
    : notFound(regionId);

export const setRegionPrompt = (doc: SequenceDocument, regionId: string, prompt: string): EditResult =>
  editRegion(doc, regionId, (region) => ({ ...region, prompt }));

/** Sets the region's Video panel settings (see `Region.settings`) and its prompt in one edit. */
export const setRegionSettings = (
  doc: SequenceDocument,
  regionId: string,
  settings: unknown,
  prompt: string
): EditResult => editRegion(doc, regionId, (region) => ({ ...region, prompt, settings }));

/** Puts an image at the region's start or end, replacing the keyframe already there. */
export const setKeyframe = (
  doc: SequenceDocument,
  regionId: string,
  edge: 'start' | 'end',
  image: Keyframe['image'],
  link: Keyframe['link'] = null
): EditResult =>
  editRegion(doc, regionId, (region) => {
    const at = edge === 'start' ? 0 : region.duration;
    const keyframe: Keyframe = { at, id: createItemId('keyframe'), image, link, sourceChanged: false };
    return {
      ...region,
      keyframes: [...region.keyframes.filter((other) => other.at !== at), keyframe].sort((a, b) => a.at - b.at),
    };
  });

/** Stops a keyframe following its source clip; its image stays. */
export const unlinkKeyframe = (doc: SequenceDocument, regionId: string, keyframeId: string): EditResult =>
  editRegion(doc, regionId, (region) => ({
    ...region,
    keyframes: region.keyframes.map((keyframe) =>
      keyframe.id === keyframeId ? { ...keyframe, link: null, sourceChanged: false } : keyframe
    ),
  }));

/** Stops a region following its clip's end; its keyframe links stay. */
export const detachRegion = (doc: SequenceDocument, regionId: string): EditResult =>
  editRegion(doc, regionId, (region) => ({ ...region, attach: null }));

export const removeKeyframe = (doc: SequenceDocument, regionId: string, keyframeId: string): EditResult =>
  editRegion(doc, regionId, (region) => ({
    ...region,
    keyframes: region.keyframes.filter((keyframe) => keyframe.id !== keyframeId),
  }));

/** Removes a region; the format resets once the sequence is empty. Audio clips its accepts added stay. */
export const removeRegion = (doc: SequenceDocument, regionId: string): EditResult => {
  if (!doc.regions.some((region) => region.id === regionId)) {
    return notFound(regionId);
  }
  const regions = doc.regions.filter((region) => region.id !== regionId);
  return commit(doc, {
    ...doc,
    ...(doc.clips.length === 0 && regions.length === 0 ? { format: null, inOut: null } : {}),
    regions,
    // A generated transition goes with its bridge.
    transitions: doc.transitions.filter((transition) => transition.regionId !== regionId),
  });
};

/**
 * The audio clip an accepted take added: its sound, unlinked, where the take starts (region edits keep it there). A
 * copy of that sound the user placed or moved elsewhere is theirs.
 */
const isTakeSound = (clip: Clip, videoName: string | null | undefined, start: number) =>
  clip.source.stream === 'audio' && clip.linkId === null && clip.source.videoName === videoName && clip.start === start;

/**
 * The ids of the sound clips a bridge's accepted takes added, to go with it. Sound on a locked track stays, an ordinary
 * clip now, rather than refuse the edit, as a ripple leaves it in `commit`.
 */
const bridgeSounds = (doc: SequenceDocument, bridge: Region): string[] => {
  const locked = new Set(doc.tracks.filter((track) => track.locked).map((track) => track.id));
  return acceptedSegments(bridge).flatMap(
    (segment) =>
      doc.clips.find((clip) => isTakeSound(clip, segment.videoName, segment.start) && !locked.has(clip.trackId))?.id ??
      []
  );
};

const segmentStart = (region: Region, segmentId: string): number => {
  const index = region.segments.findIndex((segment) => segment.id === segmentId);
  return region.start + segmentBounds(region)[index]!;
};

const acceptedName = (segment: Region['segments'][number]) =>
  segment.candidates.find((candidate) => candidate.id === segment.acceptedCandidateId)?.videoName;

/**
 * Accepts a candidate for a segment; with `regionId` naming a clip, its soundtrack's (`acceptSoundtrack`). For a
 * region, `soundTicks` (the video's length, when the gallery says it has sound) adds its sound as an unlinked clip
 * beside the region's track (`soundTrack`), replacing the sound the segment's previous accept added.
 */
export const acceptCandidate = (
  doc: SequenceDocument,
  regionId: string,
  segmentId: string,
  candidateId: string,
  soundTicks: number | null
): EditResult => {
  const clip = soundtrackClip(doc, regionId, segmentId);
  if (clip) {
    return acceptSoundtrack(doc, clip, candidateId, soundTicks);
  }
  const region = doc.regions.find((candidate) => candidate.id === regionId);
  const segment = region?.segments.find((candidate) => candidate.id === segmentId);
  const chosen = segment?.candidates.find((candidate) => candidate.id === candidateId);
  if (!region || !segment || !chosen) {
    return notFound(!region ? regionId : !segment ? segmentId : candidateId);
  }
  const start = segmentStart(region, segmentId);
  const previous = acceptedName(segment);
  let next: SequenceDocument = {
    ...doc,
    clips: doc.clips.filter((clip) => !isTakeSound(clip, previous, start)),
    regions: doc.regions.map((other) =>
      other.id === regionId
        ? {
            ...other,
            segments: other.segments.map((s) =>
              s.id === segmentId ? { ...s, acceptedCandidateId: candidateId, outOfDate: false } : s
            ),
          }
        : other
    ),
  };
  const placed = acceptedSegments(next.regions.find((other) => other.id === regionId)!).find(
    (accepted) => accepted.segmentId === segmentId
  );
  const length =
    placed && soundTicks !== null && !region.keepsSound ? segmentPlayTicks(placed, soundTicks, frameTicks(doc)) : 0;
  if (placed && length > 0) {
    const room = withSoundTrack(next, region.trackId, start, length);
    if (!room.ok) {
      return room;
    }
    const sound: Clip = {
      id: createItemId('clip'),
      linkId: null,
      source: { in: placed.in, out: placed.in + length, stream: 'audio', videoName: placed.videoName },
      start,
      trackId: room.trackId,
    };
    next = { ...room.document, clips: [...room.document.clips, sound] };
  }
  return commit(doc, next);
};

/** `doc` with an audio track beside `pictureTrackId` that has room (`soundTrack`), added when none has. */
const withSoundTrack = (
  doc: SequenceDocument,
  pictureTrackId: string,
  start: number,
  length: number
): { ok: true; document: SequenceDocument; trackId: string } | { ok: false; error: EditError } => {
  const beside = soundTrack(doc, pictureTrackId, start, length);
  if (beside.trackId !== undefined) {
    return { document: doc, ok: true, trackId: beside.trackId };
  }
  const trackId = createItemId('track');
  const added = addTrack(doc, 'audio', trackId, beside.at);
  return added.ok ? { document: added.document, ok: true, trackId } : added;
};

/** Gives a video clip a soundtrack segment for runs to fill; a clip that has one keeps it. */
export const addSoundtrack = (doc: SequenceDocument, clipId: string): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  if (clip.source.stream !== 'video') {
    return invalid(`clip ${clipId} has no picture to make a soundtrack for`);
  }
  return commit(doc, {
    ...doc,
    clips: doc.clips.map((other) =>
      other.id === clipId ? { ...other, soundtrack: clip.soundtrack ?? newSegment() } : other
    ),
  });
};

/**
 * The sound an accepted soundtrack take placed: the clip's partner when it plays the take, else, once unlinked (by
 * Unlink or a cut), an unlinked sound of the take's video.
 */
const soundtrackSound = (doc: SequenceDocument, clip: Clip & { soundtrack: Region['segments'][number] }) => {
  const taken = acceptedName(clip.soundtrack);
  const partner = partnerOf(doc, clip);
  const sourceIn = clip.soundtrack.candidates.find(
    (candidate) => candidate.id === clip.soundtrack.acceptedCandidateId
  )?.sourceIn;
  // The timeline time of the take's first frame: the clip's time for the source time the run began at.
  const anchor = clip.start - clip.source.in + (sourceIn ?? clip.source.in);
  return taken === undefined
    ? undefined
    : partner?.source.videoName === taken
      ? partner
      : doc.clips.find(
          (other) =>
            other.source.stream === 'audio' &&
            other.linkId === null &&
            other.source.videoName === taken &&
            // Where the take put it, as trims keep it: its start in the take lines up with the run's in point.
            other.start - other.source.in === anchor &&
            other.start < clipEnd(clip) &&
            clipEnd(other) > clip.start
        );
};

/**
 * Accepts a soundtrack take: its sound replaces the clip's linked sound (Undo brings that back), lined up with the
 * frames the clip shows, which a trim since the run may have moved.
 */
const acceptSoundtrack = (
  doc: SequenceDocument,
  clip: Clip & { soundtrack: Region['segments'][number] },
  candidateId: string,
  soundTicks: number | null
): EditResult => {
  const chosen = clip.soundtrack.candidates.find((candidate) => candidate.id === candidateId);
  if (!chosen?.videoName) {
    return notFound(candidateId);
  }
  // shortcut: the run starts on the media frame the in point falls in, so its sound can lead the picture by under a
  // frame of the media; place it by the media's rate if that is ever heard.
  // shortcut: the take is cut down to LTX-2's 8n + 1 frames, so its sound can end up to 7 frames before the clip
  // does, and trimming the clip out later does not stretch it; generate again for a longer clip.
  const { in: soundIn, length, start } = placeSoundtrack(clip, chosen.sourceIn, soundTicks ?? 0, frameTicks(doc));
  if (length <= 0) {
    return invalid(`${TAKE_TOO_SHORT}: ${clip.id}`);
  }
  const partner = partnerOf(doc, clip);
  const previous = soundtrackSound(doc, clip);
  const linkId = clip.linkId ?? createItemId('link');
  const cleared: SequenceDocument = {
    ...doc,
    clips: doc.clips.flatMap((other) => {
      if (other.id === partner?.id || other.id === previous?.id) {
        return [];
      }
      return other.id === clip.id
        ? [{ ...other, linkId, soundtrack: { ...clip.soundtrack, acceptedCandidateId: candidateId, outOfDate: false } }]
        : [other];
    }),
  };
  const room = withSoundTrack(cleared, clip.trackId, start, length);
  if (!room.ok) {
    return room;
  }
  // The new take keeps the level the user gave the sound it replaces.
  const prior = previous ?? partner;
  const fadeIn = prior?.fadeIn && Math.min(prior.fadeIn, length);
  const fadeOut = prior?.fadeOut && Math.min(prior.fadeOut, length - (fadeIn ?? 0));
  const sound: Clip = {
    id: createItemId('clip'),
    linkId,
    source: { in: soundIn, out: soundIn + length, stream: 'audio', videoName: chosen.videoName },
    start,
    trackId: room.trackId,
    ...(prior?.gainDb ? { gainDb: prior.gainDb } : {}),
    ...(fadeIn ? { fadeIn } : {}),
    ...(fadeOut ? { fadeOut } : {}),
  };
  return commit(doc, { ...room.document, clips: [...room.document.clips, sound] });
};

/** Drops soundtrack takes; dropping the accepted one removes its sound and unlinks the clip. */
const discardSoundtrack = (
  doc: SequenceDocument,
  clip: Clip & { soundtrack: Region['segments'][number] },
  candidateIds: readonly string[]
): EditResult => {
  const dropped = new Set(candidateIds);
  const soundtrack = clip.soundtrack;
  const unaccepts = soundtrack.acceptedCandidateId !== null && dropped.has(soundtrack.acceptedCandidateId);
  const sound = unaccepts ? soundtrackSound(doc, clip) : undefined;
  const unlinks = sound !== undefined && sound.linkId !== null;
  return commit(doc, {
    ...doc,
    clips: doc.clips.flatMap((other) => {
      if (other.id === sound?.id) {
        return [];
      }
      return other.id === clip.id
        ? [
            {
              ...other,
              linkId: unlinks ? null : other.linkId,
              soundtrack: {
                ...soundtrack,
                acceptedCandidateId: unaccepts ? null : soundtrack.acceptedCandidateId,
                candidates: soundtrack.candidates.filter((candidate) => !dropped.has(candidate.id)),
              },
            },
          ]
        : [other];
    }),
  });
};

/** The clip whose soundtrack segment `segmentId` is, when `clipId` names one. */
const soundtrackClip = (doc: SequenceDocument, clipId: string, segmentId: string) => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  return clip?.soundtrack?.id === segmentId ? (clip as Clip & { soundtrack: Region['segments'][number] }) : undefined;
};

/**
 * Drops candidates from a segment (a soundtrack's when `regionId` names a clip); dropping the accepted one un-accepts
 * it and removes the sound it added.
 */
export const discardCandidates = (
  doc: SequenceDocument,
  regionId: string,
  segmentId: string,
  candidateIds: readonly string[]
): EditResult => {
  const clip = soundtrackClip(doc, regionId, segmentId);
  if (clip) {
    return discardSoundtrack(doc, clip, candidateIds);
  }
  const region = doc.regions.find((candidate) => candidate.id === regionId);
  const segment = region?.segments.find((candidate) => candidate.id === segmentId);
  if (!region || !segment) {
    return notFound(!region ? regionId : segmentId);
  }
  const dropped = new Set(candidateIds);
  const unaccepts = segment.acceptedCandidateId !== null && dropped.has(segment.acceptedCandidateId);
  const previous = acceptedName(segment);
  const start = segmentStart(region, segmentId);
  return editRegion(
    doc,
    regionId,
    (current) => ({
      ...current,
      segments: current.segments.map((s) =>
        s.id === segmentId
          ? {
              ...s,
              acceptedCandidateId: unaccepts ? null : s.acceptedCandidateId,
              candidates: s.candidates.filter((candidate) => !dropped.has(candidate.id)),
            }
          : s
      ),
    }),
    (next) => (unaccepts ? { ...next, clips: next.clips.filter((clip) => !isTakeSound(clip, previous, start)) } : next)
  );
};

/** The issue prefix when a region still has a part without an accepted take. */
export const REGION_NOT_ACCEPTED = 'region not accepted';
/** The issue prefix when a take is too short to play one sequence frame. */
export const TAKE_TOO_SHORT = 'take too short';

/**
 * Replaces a region whose every part has an accepted take with ordinary clips on its track: each plays its take from
 * the start for as long as the region showed it, linked to the take's sound when that is still where the take starts.
 * Other takes and transitions made for the region go with it. `mediaTicks`: each take's length, where known.
 */
export const convertRegionToClips = (
  doc: SequenceDocument,
  regionId: string,
  mediaTicks: Readonly<Record<string, number>>
): EditResult => {
  const region = doc.regions.find((candidate) => candidate.id === regionId);
  if (!region) {
    return notFound(regionId);
  }
  const accepted = acceptedSegments(region);
  if (accepted.length !== region.segments.length) {
    return invalid(`${REGION_NOT_ACCEPTED}: ${regionId}`);
  }
  const frame = frameTicks(doc);
  if (accepted.some((segment) => segmentPlayTicks(segment, mediaTicks[segment.videoName], frame) <= 0)) {
    return invalid(`${TAKE_TOO_SHORT}: ${regionId}`);
  }
  const links = new Map<string, string>();
  const pictures = accepted.map((segment): Clip => {
    const sound = doc.clips.find((clip) => isTakeSound(clip, segment.videoName, segment.start));
    const linkId = sound ? createItemId('link') : null;
    if (sound && linkId) {
      links.set(sound.id, linkId);
    }
    return {
      id: createItemId('clip'),
      linkId,
      source: {
        in: segment.in,
        out: segment.in + segmentPlayTicks(segment, mediaTicks[segment.videoName], frame),
        stream: 'video',
        videoName: segment.videoName,
      },
      start: segment.start,
      trackId: region.trackId,
    };
  });
  return commit(doc, {
    ...doc,
    clips: [...doc.clips.map((clip) => ({ ...clip, linkId: links.get(clip.id) ?? clip.linkId })), ...pictures],
    regions: doc.regions.filter((other) => other.id !== regionId),
    transitions: doc.transitions.filter((transition) => transition.regionId !== regionId),
  });
};

export type SpanOnClipsProblem = 'noTake' | 'needsTakes' | 'locked';

/**
 * What `regenerateSpan` cuts for a range span: over a clip, the document and span as they are; over a region, the
 * document with the region's takes converted to clips (`convertRegionToClips`) and the span on the clip playing there.
 */
export const spanOnClips = (
  doc: SequenceDocument,
  span: { itemId: string; start: number; end: number },
  mediaTicks: Readonly<Record<string, number>>
): { document: SequenceDocument; clipId: string } | { problem: SpanOnClipsProblem } => {
  const region = doc.regions.find((candidate) => candidate.id === span.itemId);
  if (!region) {
    return { clipId: span.itemId, document: doc };
  }
  const covers = (start: number, end: number) => start <= span.start && span.start < end;
  if (!acceptedSegments(region).some((segment) => covers(segment.start, segment.start + segment.span))) {
    return { problem: 'noTake' };
  }
  const converted = convertRegionToClips(doc, region.id, mediaTicks);
  if (!converted.ok) {
    if (converted.error.code === 'locked') {
      return { problem: 'locked' };
    }
    const unaccepted = converted.error.code === 'invalid' && converted.error.issues[0]?.startsWith(REGION_NOT_ACCEPTED);
    return { problem: unaccepted ? 'needsTakes' : 'noTake' };
  }
  const clip = converted.document.clips.find(
    (candidate) =>
      candidate.trackId === region.trackId &&
      candidate.source.stream === 'video' &&
      covers(candidate.start, clipEnd(candidate))
  );
  return clip ? { clipId: clip.id, document: converted.document } : { problem: 'noTake' };
};

/** Free ticks on a track from `at` to the next clip or region; 0 when `at` is inside one. */
export const roomAt = (doc: SequenceDocument, trackId: string, at: number): number => {
  const items = [
    ...doc.clips.filter((clip) => clip.trackId === trackId).map((clip) => ({ end: clipEnd(clip), start: clip.start })),
    ...doc.regions
      .filter((region) => region.trackId === trackId)
      .map((region) => ({ end: region.start + region.duration, start: region.start })),
  ];
  if (items.some((item) => item.start <= at && at < item.end)) {
    return 0;
  }
  return Math.min(Infinity, ...items.filter((item) => item.start > at).map((item) => item.start - at));
};

const unchanged = (doc: SequenceDocument): EditResult => ({ blockedRegionIds: [], document: doc, ok: true });

/**
 * Sets in to out, its ends snapped to the frame grid; null clears it. A range that would be empty, or a sequence
 * without a format, leaves the document as it is.
 */
export const setInOut = (doc: SequenceDocument, range: { start: number; end: number } | null): EditResult => {
  if (!range) {
    return commit(doc, { ...doc, inOut: null });
  }
  const start = Math.max(0, snap(doc, range.start));
  const end = snap(doc, range.end);
  return doc.format && start < end ? commit(doc, { ...doc, inOut: { end, start } }) : unchanged(doc);
};

/**
 * Marks in (`start`) at the start of the frame under `at`, or out (`end`) after it, so the range includes that frame
 * either way. The other end stays while it lies on its own side, else becomes the content's end, or zero; with no
 * content the document is left as it is.
 */
export const markInOut = (doc: SequenceDocument, edge: 'start' | 'end', at: number): EditResult => {
  if (contentEnd(doc) === 0) {
    return unchanged(doc);
  }
  const frame = frameTicks(doc);
  const mark = Math.floor(at / frame) * frame;
  const current = doc.inOut;
  return edge === 'start'
    ? setInOut(doc, { end: current && current.end > mark ? current.end : contentEnd(doc), start: mark })
    : setInOut(doc, { end: mark + frame, start: current && current.start <= mark ? current.start : 0 });
};
