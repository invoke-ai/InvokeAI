import type { Clip, Region, SequenceDocument, Track } from './document';

import { clipEnd, contentEnd } from './document';
import { soundTrack } from './edits';
import { acceptedSegments, highlightedTake, placeSoundtrack, segmentBounds, segmentPlayTicks } from './regions';
import { frameTicks } from './timelineGesture';

/**
 * What one source shows at a tick: `at` is its source time in ticks, `at - t` is constant while it plays, and `key`
 * changes whenever that mapping does, so a player reloads or seeks on a key change only.
 */
export interface MonitorSource {
  at: number;
  /** Source ticks where its clip or take begins: a player starting it early cannot read before this. */
  from: number;
  /** The clip, or the region's segment, it plays for. */
  itemId: string;
  key: string;
  videoName: string;
}
export type MonitorPicture = ({ kind: 'video' } & MonitorSource) | { imageName: string; key: string; kind: 'image' };
export interface MonitorFrame {
  /** Null shows black. */
  picture: MonitorPicture | null;
  /** `volume`: the clip's gain as element volume, 0..1. */
  sound: (MonitorSource & { volume: number }) | null;
}

type MediaTicks = Readonly<Record<string, number>>;

const source = (itemId: string, videoName: string, sourceIn: number, start: number, t: number): MonitorSource => ({
  at: sourceIn + t - start,
  from: sourceIn,
  itemId,
  key: `${itemId}:${videoName}:${sourceIn - start}`,
  videoName,
});

/** Where the earlier of two overlapping clips on one track hands over to the later: the overlap's middle frame. */
const handover = (earlier: Clip, later: Clip, frame: number) =>
  later.start + Math.floor((clipEnd(earlier) - later.start) / 2 / frame) * frame;

/** A transition's incoming clip, or its linked partner: on a shared start it sorts after the outgoing one. */
const isIncoming = (doc: SequenceDocument, clip: Clip) =>
  doc.transitions.some((transition) => {
    const to = doc.clips.find((candidate) => candidate.id === transition.toClipId);
    return to?.id === clip.id || (clip.linkId !== null && to?.linkId === clip.linkId);
  });

/** Clips in time order as the render takes them (sequence_render_graph.py `clips_on_track`). */
const byTrackOrder = (doc: SequenceDocument) => (a: Clip, b: Clip) =>
  a.start - b.start || Number(isIncoming(doc, a)) - Number(isIncoming(doc, b));

/**
 * The track's clip at `t`. Only a blending transition overlaps two clips on a track.
 * shortcut: a dissolve, dip or wipe plays as a hard cut at its middle; composite both pictures to show the blend.
 */
const clipAt = (doc: SequenceDocument, trackId: string, t: number, frame: number): Clip | undefined => {
  const [earlier, later] = doc.clips
    .filter((clip) => clip.trackId === trackId && clip.start <= t && t < clipEnd(clip))
    .sort(byTrackOrder(doc));
  return later && t >= handover(earlier!, later, frame) ? later : earlier;
};

/**
 * An accepted take plays as the render places it (from its candidate `in`, cut to its video's length); a segment
 * without one shows its keyframe at or before `t`, a preview aid the render does not draw. Null falls through to the
 * tracks below, as the render does for a region with nothing to play.
 */
const regionPicture = (region: Region, t: number, media: MediaTicks, frame: number): MonitorPicture | null => {
  const take = acceptedSegments(region).find((segment) => segment.start <= t && t < segment.start + segment.span);
  if (take) {
    return t - take.start < segmentPlayTicks(take, media[take.videoName], frame)
      ? { kind: 'video', ...source(take.segmentId, take.videoName, take.in, take.start, t) }
      : null;
  }
  const keyframe = region.keyframes.filter((candidate) => region.start + candidate.at <= t).at(-1);
  return keyframe
    ? { imageName: keyframe.image.imageName, key: `${keyframe.id}:${keyframe.image.imageName}`, kind: 'image' }
    : null;
};

/**
 * The picture and sound at tick `t`: the topmost shown video track with something there (tracks in document order,
 * as the render stacks them), and the topmost audible audio clip.
 * shortcut: one audio clip sounds at a time; mix every audible clip (Web Audio) to match the render.
 */
export const monitorFrame = (doc: SequenceDocument, t: number, media: MediaTicks = {}): MonitorFrame => {
  const frame = frameTicks(doc);
  let picture: MonitorPicture | null = null;
  for (const track of doc.tracks) {
    if (picture || track.kind !== 'video' || track.off) {
      continue;
    }
    const clip = clipAt(doc, track.id, t, frame);
    picture = clip
      ? { kind: 'video', ...source(clip.id, clip.source.videoName, clip.source.in, clip.start, t) }
      : (doc.regions
          .filter((region) => region.trackId === track.id && region.start <= t && t < region.start + region.duration)
          .map((region) => regionPicture(region, t, media, frame))
          .find(Boolean) ?? null);
  }
  const anySolo = doc.tracks.some((track) => track.kind === 'audio' && track.solo);
  const sound =
    doc.tracks
      .filter((track) => track.kind === 'audio' && !track.off && (!anySolo || track.solo))
      .map((track) => clipAt(doc, track.id, t, frame))
      .find(Boolean) ?? null;
  return {
    picture,
    sound: sound && {
      ...source(sound.id, sound.source.videoName, sound.source.in, sound.start, t),
      // Without the clip: sound plays on across a split, and from a staged take into the clip accepting it adds.
      key: `${sound.source.videoName}:${sound.source.in - sound.start}`,
      // shortcut: a boost plays at full volume and fades are not heard; a Web Audio gain node would play both.
      volume: Math.min(1, 10 ** ((sound.gainDb ?? 0) / 20)),
    },
  };
};

/** One candidate of a region's segment, or of a clip's soundtrack. */
export interface TakeRef {
  candidateId: string;
  /** The region, or for a soundtrack the clip. */
  itemId: string;
  segmentId: string;
}

const withAccepted = (region: Region, segmentId: string, candidateId: string): Region => ({
  ...region,
  segments: region.segments.map((segment) =>
    segment.id === segmentId ? { ...segment, acceptedCandidateId: candidateId } : segment
  ),
});

/** Where `take` would play once accepted, and from which tick of its video; null when it is gone or has no length. */
const placeTake = (doc: SequenceDocument, { candidateId, itemId, segmentId }: TakeRef, media: MediaTicks) => {
  const frame = frameTicks(doc);
  const region = doc.regions.find((candidate) => candidate.id === itemId);
  if (region) {
    const placed = acceptedSegments(withAccepted(region, segmentId, candidateId)).find(
      (segment) => segment.segmentId === segmentId
    );
    const length = placed ? segmentPlayTicks(placed, media[placed.videoName], frame) : 0;
    return placed && length > 0 ? { ...placed, length } : null;
  }
  const clip = doc.clips.find((candidate) => candidate.id === itemId && candidate.soundtrack?.id === segmentId);
  const chosen = clip?.soundtrack?.candidates.find((candidate) => candidate.id === candidateId);
  if (!clip || !chosen?.videoName) {
    return null;
  }
  const placed = placeSoundtrack(clip, chosen.sourceIn, media[chosen.videoName] ?? Infinity, frame);
  return placed.length > 0 ? { ...placed, videoName: chosen.videoName } : null;
};

/**
 * A document that plays one take alone, where accepting it would put it: its picture, with its own sound or, for a
 * region that keeps the sequence's sound, the audio tracks. In to out is the take's extent, so playback stays in it.
 */
export const takeDocument = (
  doc: SequenceDocument,
  take: TakeRef,
  hasSound: boolean,
  media: MediaTicks
): SequenceDocument | null => {
  const placed = placeTake(doc, take, media);
  if (!placed) {
    return null;
  }
  const keepsSound = doc.regions.some((region) => region.id === take.itemId && region.keepsSound);
  const { length, start, videoName } = placed;
  const part = (stream: Track['kind']) => {
    const id = `${take.segmentId}:${stream}`;
    const track: Track = { id, kind: stream, locked: false, name: '', off: false, solo: false };
    const source = { in: placed.in, out: placed.in + length, stream, videoName };
    return { clip: { id, linkId: null, source, start, trackId: id }, track };
  };
  const parts = [part('video'), ...(hasSound && !keepsSound ? [part('audio')] : [])];
  return {
    ...doc,
    // The sequence's pictures stay, trackless, so clips blending into each other hand over their sound as they do there.
    clips: [...parts.map(({ clip }) => clip), ...(keepsSound ? doc.clips : [])],
    inOut: { end: start + length, start },
    regions: [],
    tracks: [
      ...parts.map(({ track }) => track),
      ...(keepsSound ? doc.tracks.filter(({ kind }) => kind === 'audio') : []),
    ],
    transitions: keepsSound ? doc.transitions : [],
  };
};

/** The highlighted take of every region part without an accepted one, where it has a video. */
export const stagedTakes = (doc: SequenceDocument, chosenTakes: Readonly<Record<string, string>>) =>
  doc.regions.flatMap((region) =>
    region.segments.flatMap((segment) => {
      const take = segment.acceptedCandidateId === null ? highlightedTake(segment, chosenTakes[segment.id]) : undefined;
      return take?.videoName
        ? [{ candidateId: take.id, itemId: region.id, segmentId: segment.id, videoName: take.videoName }]
        : [];
    })
  );

/**
 * `doc` as if its staged takes were accepted, for the monitor; `doc` itself without any. Unlike `acceptCandidate` it
 * cannot refuse, and its ids follow from the take, so a player does not reload the sound on an unrelated edit. A take
 * sounds once `mediaSound` says its video does, and one that cannot be played (null) is passed over.
 */
export const withStagedTakes = (
  doc: SequenceDocument,
  chosenTakes: Readonly<Record<string, string>>,
  media: MediaTicks,
  mediaSound: Readonly<Record<string, boolean | null>>
): SequenceDocument => {
  let next = doc;
  for (const take of stagedTakes(doc, chosenTakes)) {
    const placed = placeTake(doc, take, media);
    const region = doc.regions.find((candidate) => candidate.id === take.itemId)!;
    if (!placed || mediaSound[take.videoName] === null) {
      continue;
    }
    next = {
      ...next,
      regions: next.regions.map((other) =>
        other.id === region.id ? withAccepted(other, take.segmentId, take.candidateId) : other
      ),
    };
    if (region.keepsSound || !mediaSound[take.videoName]) {
      continue;
    }
    const { length, start, videoName } = placed;
    const id = `${take.segmentId}:${take.candidateId}`;
    const { at, trackId = id } = soundTrack(next, region.trackId, start, length);
    const source = { in: placed.in, out: placed.in + length, stream: 'audio' as const, videoName };
    const added: Track = { id, kind: 'audio', locked: false, name: '', off: false, solo: false };
    next = {
      ...next,
      clips: [...next.clips, { id, linkId: null, source, start, trackId }],
      tracks: trackId === id ? [...next.tracks.slice(0, at), added, ...next.tracks.slice(at)] : next.tracks,
    };
  }
  return next;
};

const pictureKey = (doc: SequenceDocument, t: number, media: MediaTicks) =>
  monitorFrame(doc, t, media).picture?.key ?? null;

/**
 * The first tick after `t` where the picture changes, for preloading; sound edges do not count. A gap shorter than a
 * frame is looked through to the picture after it: clip lengths are rounded media durations, so a cut can leave one.
 * Null when the picture never changes after `t`.
 */
export const nextPictureChange = (doc: SequenceDocument, t: number, media: MediaTicks = {}): number | null => {
  const frame = frameTicks(doc);
  const edges = new Set<number>();
  for (const track of doc.tracks) {
    const clips = doc.clips.filter((clip) => clip.trackId === track.id).sort(byTrackOrder(doc));
    clips.forEach((clip, index) => {
      edges.add(clip.start).add(clipEnd(clip));
      const next = clips[index + 1];
      if (next && next.start < clipEnd(clip)) {
        edges.add(handover(clip, next, frame));
      }
    });
  }
  for (const region of doc.regions) {
    edges.add(region.start + region.duration);
    segmentBounds(region).forEach((bound) => edges.add(region.start + bound));
    acceptedSegments(region).forEach((take) =>
      edges.add(take.start + segmentPlayTicks(take, media[take.videoName], frame))
    );
  }
  const later = [...edges].filter((edge) => edge > t).sort((a, b) => a - b);
  const current = pictureKey(doc, t, media);
  for (const [index, edge] of later.entries()) {
    const key = pictureKey(doc, edge, media);
    // Other edges (a sound's end, another track) can fall inside such a gap too.
    const slipGap =
      key === null &&
      later.slice(index + 1).some((after) => after - edge < frame && pictureKey(doc, after, media) !== null);
    if (key !== current && !slipGap) {
      return edge;
    }
  }
  return null;
};

/**
 * Where playback stops and End goes: the start of the last frame before `end` (the content's), so the picture stays up.
 * `end` is the first tick past the content, so the last frame is the one `end - 1` lies in.
 */
export const lastFrame = (doc: SequenceDocument, end = contentEnd(doc)): number => {
  const frame = frameTicks(doc);
  return Math.max(0, Math.floor((end - 1) / frame) * frame);
};

export interface PlayRange {
  start: number;
  end: number;
}

/**
 * What Play plays, once or looped: in to out cut to the content, or the whole content without in to out or when it
 * encloses none of it. Null without content.
 */
export const playRange = (doc: SequenceDocument): PlayRange | null => {
  const end = contentEnd(doc);
  const start = doc.inOut?.start ?? 0;
  const stop = Math.min(doc.inOut?.end ?? end, end);
  if (start < stop) {
    return { end: stop, start };
  }
  return end > 0 ? { end, start: 0 } : null;
};

/**
 * The next picture change after `t` (inside `range`): `at` is when it comes, `shows` the tick it shows. Looping, the
 * range's end is always one: playback wraps there to the start. Null when the picture never changes.
 */
export const nextLoopChange = (
  doc: SequenceDocument,
  t: number,
  range: PlayRange | null,
  media: MediaTicks = {}
): { at: number; shows: number; wraps: boolean } | null => {
  const next = nextPictureChange(doc, t, media);
  if (range && (next === null || next >= range.end)) {
    return { at: range.end, shows: range.start, wraps: true };
  }
  return next === null ? null : { at: next, shows: next, wraps: false };
};
