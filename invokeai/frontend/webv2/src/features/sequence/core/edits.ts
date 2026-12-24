import { createItemId } from '@platform/browser/randomUuid';

import type { Clip, Keyframe, Region, SequenceDocument, Track, Transition } from './document';
import type { FrameRate } from './ticks';

import { clipEnd, parseSequenceDocument, segmentCount } from './document';
import { frameTicks as ticksPerFrame, nearestAllowedFps, snapToFrame, TICKS_PER_SECOND } from './ticks';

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
const linkedSourceTime = (link: NonNullable<Keyframe['link']>, clip: Clip | undefined): number | null => {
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
const lockedContent = (region: Region) =>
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
  return [
    ...touched(prev.clips, next.clips, (clip) => JSON.stringify({ ...clip, linkId: null })),
    ...touched(prev.regions, next.regions, lockedContent),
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
  const groups = [...shifts].map(([clipId, shift]) => ({
    ids: new Set(next.regions.filter((region) => region.attach?.clipId === clipId).map((region) => region.id)),
    shift,
  }));
  // Block groups until every moving group fits the final layout, so the outcome does not depend on order.
  const shiftsOf = (active: typeof groups) =>
    new Map(active.flatMap((group) => [...group.ids].map((id) => [id, group.shift] as const)));
  let moving = groups.filter((group) => group.ids.size > 0);
  for (;;) {
    const shiftOf = shiftsOf(moving);
    const layout = {
      ...next,
      regions: next.regions.map((region) => ({ ...region, start: region.start + (shiftOf.get(region.id) ?? 0) })),
    };
    const fitting = moving.filter((group) =>
      layout.regions
        .filter((region) => group.ids.has(region.id))
        .every(
          (region) =>
            !lockedTracks.has(region.trackId) &&
            region.start >= 0 &&
            !overlapsOnTrack(layout, region.trackId, region.start, region.start + region.duration, group.ids)
        )
    );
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
    return {
      ...region,
      keyframes: region.keyframes.map((keyframe) =>
        keyframe.link && linkedSourceTime(keyframe.link, nextClips.get(keyframe.link.clipId)) !== keyframe.link.sourceAt
          ? { ...keyframe, sourceChanged: true }
          : keyframe
      ),
    };
  });

  const document = { ...next, regions };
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

/** Moves a clip (optionally to another track); its linked partner moves by the same amount on its own track. */
export const moveClip = (doc: SequenceDocument, clipId: string, start: number, trackId?: string): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const delta = snap(doc, start) - clip.start;
  const partnerId = partnerOf(doc, clip)?.id;
  const clips = doc.clips.map((other) => {
    if (other.id === clipId) {
      return { ...other, start: other.start + delta, trackId: trackId ?? other.trackId };
    }
    return other.id === partnerId ? { ...other, start: other.start + delta } : other;
  });
  return commit(doc, { ...doc, clips });
};

/** Sets a clip's source in or out point; trimming `in` keeps the clip's timeline end fixed. The partner trims alike. */
export const trimClip = (doc: SequenceDocument, clipId: string, edge: 'in' | 'out', sourceTime: number): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const delta = snap(doc, sourceTime) - clip.source[edge];
  const partnerId = partnerOf(doc, clip)?.id;
  const clips = doc.clips.map((other) =>
    other.id === clipId || other.id === partnerId
      ? {
          ...other,
          source: { ...other.source, [edge]: other.source[edge] + delta },
          start: edge === 'in' ? other.start + delta : other.start,
        }
      : other
  );
  return commit(doc, { ...doc, clips });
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
 * Removes a clip and its linked partner with their transitions and those transitions' bridge regions. The format and
 * in/out reset once no video clip or region remains, so the next picture may set another.
 */
export const removeClip = (doc: SequenceDocument, clipId: string): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const removed = new Set([clipId, partnerOf(doc, clip)?.id]);
  const clips = doc.clips.filter((other) => !removed.has(other.id));
  const kept = (transition: Transition) => !removed.has(transition.fromClipId) && !removed.has(transition.toClipId);
  const transitions = doc.transitions.filter(kept);
  const droppedRegionIds = new Set(doc.transitions.filter((transition) => !kept(transition)).map((t) => t.regionId));
  // A keyframe keeps its copied image but no longer follows a clip that is gone.
  const regions = doc.regions
    .filter((region) => !droppedRegionIds.has(region.id))
    .map((region) => ({
      ...region,
      keyframes: region.keyframes.map((keyframe) =>
        keyframe.link && removed.has(keyframe.link.clipId)
          ? { ...keyframe, link: null, sourceChanged: false }
          : keyframe
      ),
    }));
  return commit(doc, {
    ...doc,
    clips,
    ...(regions.length === 0 && clips.every((other) => other.source.stream === 'audio')
      ? { format: null, inOut: null }
      : {}),
    regions,
    transitions,
  });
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
  return commit(doc, { ...doc, clips });
};

export const unlinkClip = (doc: SequenceDocument, clipId: string): EditResult => {
  const clip = doc.clips.find((candidate) => candidate.id === clipId);
  if (!clip) {
    return notFound(clipId);
  }
  const clips = doc.clips.map((other) =>
    other.id === clipId || (clip.linkId !== null && other.linkId === clip.linkId) ? { ...other, linkId: null } : other
  );
  return commit(doc, { ...doc, clips });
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

const defaultTrackIndex = (doc: SequenceDocument, kind: TrackKind): number => {
  const firstAudio = doc.tracks.findIndex((other) => other.kind === 'audio');
  return kind === 'audio' || firstAudio < 0 ? doc.tracks.length : firstAudio;
};

/** Adds a track at `at` in the track order; by default a video track goes above the first audio one, audio at the end. */
export const addTrack = (
  doc: SequenceDocument,
  kind: TrackKind,
  trackId = createItemId('track'),
  at = defaultTrackIndex(doc, kind)
): EditResult => {
  const track: Track = { id: trackId, kind, locked: false, name: nextTrackName(doc, kind), off: false, solo: false };
  return commit(doc, { ...doc, tracks: [...doc.tracks.slice(0, at), track, ...doc.tracks.slice(at)] });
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
 * Places a video at `start`: its picture on `trackId` (a new track when null or of the other kind), and its sound,
 * if it has any, linked, on the first audio track with room or a new one. One document change, so one undo step.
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
  for (const [index, stream] of streams.entries()) {
    const current: SequenceDocument = result.document;
    const free = current.tracks.find(
      (track) =>
        track.kind === stream && !track.locked && !overlapsOnTrack(current, track.id, start, start + length, new Set())
    );
    let placeOn = target?.kind === stream ? target.id : index > 0 || target ? free?.id : undefined;
    if (placeOn === undefined) {
      placeOn = createItemId('track');
      result = addTrack(current, stream, placeOn);
      if (!result.ok) {
        return result;
      }
    }
    const clipId = createItemId('clip');
    clipIds.push(clipId);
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
    result = placeVideo(result.document, video, { start: at, trackId: target });
    at += Math.round(video.durationSeconds * TICKS_PER_SECOND);
  }
  return result;
};
