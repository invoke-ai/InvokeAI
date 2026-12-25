import { z } from 'zod';

import { isAllowedFps, isOnFrame } from './ticks';

const zId = z.string().min(1);
const zTicks = z.number().int().nonnegative();
const zCount = z.number().int().positive();

const zTrack = z.strictObject({
  id: zId,
  kind: z.enum(['video', 'audio']),
  locked: z.boolean(),
  name: z.string(),
  off: z.boolean(),
  solo: z.boolean(),
});

/** The pictures a video clip draws on the timeline; here, not with the tile layout, so the schema loads alone. */
export const CLIP_FRAMES_MODES = ['none', 'head', 'headTail', 'filmstrip'] as const;
export type ClipFramesMode = (typeof CLIP_FRAMES_MODES)[number];

const zSegment = z.strictObject({
  acceptedCandidateId: zId.nullable(),
  candidates: z.array(
    z.strictObject({
      id: zId,
      // Ticks into the video where the take starts: an extension's video holds its source first. Absent, the take
      // starts at the video's first frame.
      in: zTicks.optional(),
      queueItemId: z.string(),
      // A soundtrack's: the in point of the clip it was made for (see `sourceOut`). Absent on other takes.
      sourceIn: zTicks.optional(),
      // An extension's or a soundtrack's: the out point of the clip it was made for, so a take made before the clip
      // changed reads as stale. Absent on a region's other takes, which never go stale this way.
      sourceOut: zTicks.optional(),
      seed: z.number().int(),
      videoName: z.string().min(1).nullable(),
    })
  ),
  // Every video ever offered here, discarded ones too, so a run's end delivering them again brings none back. Not
  // under `videoName`: that key pins media in the server's reference index. Absent, nothing has been offered yet.
  delivered: z.array(z.string()).optional(),
  id: zId,
  outOfDate: z.boolean(),
});

const zClip = z.strictObject({
  fadeIn: zTicks.optional(),
  fadeOut: zTicks.optional(),
  // How the clip draws; absent, the timeline's defaults.
  frames: z.enum(CLIP_FRAMES_MODES).optional(),
  gainDb: z.number().finite().optional(),
  hideName: z.literal(true).optional(),
  id: zId,
  linkId: zId.nullable(),
  // Media names stay under `videoName`/`imageName`: the server's media-reference index finds only those keys.
  source: z.strictObject({ in: zTicks, out: zTicks, stream: z.enum(['video', 'audio']), videoName: z.string().min(1) }),
  // A video clip's generated soundtrack takes; absent until one is asked for. An accepted take's sound is also a plain
  // linked clip.
  soundtrack: zSegment.optional(),
  start: zTicks,
  trackId: zId,
});

const zTransition = z.strictObject({
  duration: zTicks,
  fromClipId: zId,
  id: zId,
  regionId: zId.nullable(),
  toClipId: zId,
  type: z.enum(['generate', 'dissolve', 'dip', 'wipe', 'cut']),
});

const zKeyframe = z.strictObject({
  // Ticks from the region's start, so moving a region never rewrites its keyframes.
  at: zTicks,
  id: zId,
  image: z.strictObject({ imageName: z.string().min(1) }),
  // `sourceAt` is source time; an edge link stores the clip's source `in` (first) or `out` (last) boundary.
  link: z
    .strictObject({ clipId: zId, edge: z.enum(['first', 'last']).optional(), sourceAt: zTicks, videoName: z.string() })
    .nullable(),
  sourceChanged: z.boolean(),
});

const zRegion = z.strictObject({
  attach: z.strictObject({ clipId: zId, edge: z.literal('end') }).nullable(),
  duration: z.number().int().positive(),
  // Draws without its title, like a clip's; absent, the title shows.
  hideName: z.literal(true).optional(),
  id: zId,
  keyframes: z.array(zKeyframe),
  // A region cut into a clip's picture whose sound stays on the timeline; its takes bring no sound of their own.
  // Absent, accepting a take places its sound, if any.
  keepsSound: z.literal(true).optional(),
  kind: z.enum(['free', 'extend', 'bridge']),
  // The positive prompt the region's runs take, and its name on the timeline.
  prompt: z.string(),
  segments: z.array(zSegment),
  // The Video panel's other values for the region's runs, read by the timeline as the panel reads its own; null (or
  // anything it cannot read) takes the panel's.
  settings: z.unknown(),
  start: zTicks,
  trackId: zId,
});

/** The version this build reads and writes. A newer build that changes the document's shape raises it. */
const SCHEMA_VERSION = 1;

// Strict: an older build refuses a document with fields it does not know instead of dropping them when it saves.
const zSequenceDocument = z.strictObject({
  clips: z.array(zClip),
  // Set by the first video clip or region; null while the sequence holds only sound.
  format: z
    .strictObject({ fps: z.strictObject({ den: zCount, num: zCount }), height: zCount, width: zCount })
    .nullable(),
  id: zId,
  inOut: z.strictObject({ end: zTicks, start: zTicks }).nullable(),
  regions: z.array(zRegion),
  schemaVersion: z.literal(SCHEMA_VERSION),
  tracks: z.array(zTrack),
  transitions: z.array(zTransition),
});

export type SequenceDocument = z.infer<typeof zSequenceDocument>;
export type Track = z.infer<typeof zTrack>;
export type Clip = z.infer<typeof zClip>;
export type Region = z.infer<typeof zRegion>;
export type Keyframe = z.infer<typeof zKeyframe>;
export type Transition = z.infer<typeof zTransition>;
export type BlendingType = Extract<Transition['type'], 'dissolve' | 'dip' | 'wipe'>;

export const BLENDING_TYPES: readonly BlendingType[] = ['dissolve', 'dip', 'wipe'];

export const isBlending = (transition: Transition): transition is Transition & { type: BlendingType } =>
  (BLENDING_TYPES as readonly string[]).includes(transition.type);

const clipLength = (clip: Clip): number => clip.source.out - clip.source.in;

export const clipEnd = (clip: Clip): number => clip.start + clipLength(clip);

/** The end of the last clip or region: where the timeline's content, and its playback, ends. */
export const contentEnd = (doc: SequenceDocument): number =>
  Math.max(0, ...doc.clips.map(clipEnd), ...doc.regions.map((region) => region.start + region.duration));

/** Every segment that takes candidates: the regions' parts and the video clips' soundtracks. */
export const allSegments = (doc: SequenceDocument) => [
  ...doc.regions.flatMap((region) => region.segments),
  ...doc.clips.flatMap((clip) => (clip.soundtrack ? [clip.soundtrack] : [])),
];

/** One segment per keyframe gap for a free region with 2+ keyframes; one otherwise. */
export const segmentCount = (region: Region): number =>
  region.kind === 'free' && region.keyframes.length >= 2 ? region.keyframes.length - 1 : 1;

/** Invariants the schema cannot express; empty when the document is consistent. */
export const validateSequence = (doc: SequenceDocument): string[] => {
  const issues: string[] = [];
  const ids = new Set<string>();
  const claim = (id: string) => (ids.has(id) ? issues.push(`duplicate id ${id}`) : ids.add(id));
  const tracks = new Map(doc.tracks.map((track) => [track.id, track]));
  const fps = doc.format?.fps;
  const offGrid = (...ticks: (number | undefined)[]) =>
    fps !== undefined && ticks.some((tick) => tick !== undefined && !isOnFrame(tick, fps));
  if (fps && !isAllowedFps(fps)) {
    issues.push(`frame rate ${fps.num}/${fps.den} has no whole-tick frame`);
  }
  if (!doc.format && (doc.clips.some((clip) => clip.source.stream === 'video') || doc.regions.length > 0)) {
    issues.push('a sequence with video clips or regions needs a format');
  }
  if (doc.inOut && !doc.format) {
    issues.push('in/out needs a format');
  }
  if (doc.inOut && offGrid(doc.inOut.start, doc.inOut.end)) {
    issues.push('in/out is off the sequence frame grid');
  }
  // In/out may pass the content's end: removing or trimming the last clip must not invalidate it.
  if (doc.inOut && doc.inOut.start >= doc.inOut.end) {
    issues.push('in must precede out');
  }
  const spans = new Map<string, { id: string; start: number; end: number }[]>();
  const occupy = (trackId: string, id: string, start: number, end: number) => {
    const items = spans.get(trackId) ?? [];
    items.push({ end, id, start });
    spans.set(trackId, items);
  };

  claim(doc.id);
  for (const track of doc.tracks) {
    claim(track.id);
  }

  const linkGroups = new Map<string, Clip[]>();
  for (const clip of doc.clips) {
    claim(clip.id);
    if (tracks.get(clip.trackId)?.kind !== clip.source.stream) {
      issues.push(`clip ${clip.id} needs a track of its ${clip.source.stream} stream`);
    }
    if (clip.source.in >= clip.source.out) {
      issues.push(`clip ${clip.id} source in must precede out`);
    }
    if (offGrid(clip.start, clip.source.in, clip.source.out, clip.fadeIn, clip.fadeOut)) {
      issues.push(`clip ${clip.id} is off the sequence frame grid`);
    }
    if ((clip.fadeIn ?? 0) + (clip.fadeOut ?? 0) > clipLength(clip)) {
      issues.push(`clip ${clip.id} fades are longer than the clip`);
    }
    occupy(clip.trackId, clip.id, clip.start, clipEnd(clip));
    if (clip.soundtrack) {
      if (clip.source.stream !== 'video') {
        issues.push(`clip ${clip.id} has a soundtrack but no picture`);
      }
      claim(clip.soundtrack.id);
      clip.soundtrack.candidates.forEach((candidate) => claim(candidate.id));
    }
    if (clip.linkId !== null) {
      const group = linkGroups.get(clip.linkId) ?? [];
      group.push(clip);
      linkGroups.set(clip.linkId, group);
    }
  }
  for (const [linkId, group] of linkGroups) {
    if (group.length > 2 || (group.length === 2 && group[0]!.source.stream === group[1]!.source.stream)) {
      issues.push(`link ${linkId} must pair one video and one audio clip`);
    }
  }

  const clipIds = new Set(doc.clips.map((clip) => clip.id));
  for (const region of doc.regions) {
    claim(region.id);
    if (tracks.get(region.trackId)?.kind !== 'video') {
      issues.push(`region ${region.id} needs a video track`);
    }
    if (region.attach && !clipIds.has(region.attach.clipId)) {
      issues.push(`region ${region.id} is attached to a missing clip`);
    }
    occupy(region.trackId, region.id, region.start, region.start + region.duration);
    if (
      offGrid(
        region.start,
        region.duration,
        ...region.keyframes.flatMap((keyframe) => [keyframe.at, keyframe.link?.sourceAt]),
        ...region.segments.flatMap((segment) => segment.candidates.map((candidate) => candidate.in))
      )
    ) {
      issues.push(`region ${region.id} is off the sequence frame grid`);
    }
    const [first, ...rest] = region.keyframes;
    const last = rest.at(-1);
    // A lone keyframe is a first or last frame; two or more span the whole region, so segments cover all of it.
    if (
      first &&
      (last ? first.at !== 0 || last.at !== region.duration : first.at !== 0 && first.at !== region.duration)
    ) {
      issues.push(`region ${region.id} keyframes must sit at its start and end`);
    }
    // A bridge joins two frames; an extend continues to an optional last frame.
    if (
      (region.kind === 'bridge' && region.keyframes.length !== 2) ||
      (region.kind === 'extend' && (region.keyframes.length > 1 || (first && first.at !== region.duration)))
    ) {
      issues.push(`region ${region.id} has the wrong keyframes for a ${region.kind} region`);
    }
    region.keyframes.forEach((keyframe, index) => {
      claim(keyframe.id);
      if (keyframe.link && !clipIds.has(keyframe.link.clipId)) {
        issues.push(`keyframe ${keyframe.id} links a missing clip`);
      }
      if (keyframe.at > region.duration || (index > 0 && keyframe.at <= region.keyframes[index - 1]!.at)) {
        issues.push(`keyframe ${keyframe.id} is out of order or outside region ${region.id}`);
      }
    });
    if (region.segments.length !== segmentCount(region)) {
      issues.push(`region ${region.id} needs ${segmentCount(region)} segments`);
    }
    for (const segment of region.segments) {
      claim(segment.id);
      segment.candidates.forEach((candidate) => claim(candidate.id));
      if (
        segment.acceptedCandidateId !== null &&
        !segment.candidates.some((candidate) => candidate.id === segment.acceptedCandidateId)
      ) {
        issues.push(`segment ${segment.id} accepts a missing candidate`);
      }
    }
  }

  const regionsById = new Map(doc.regions.map((region) => [region.id, region]));
  const clipsById = new Map(doc.clips.map((clip) => [clip.id, clip]));
  const partnerOf = (clip: Clip) =>
    clip.linkId === null ? undefined : linkGroups.get(clip.linkId)?.find((other) => other.id !== clip.id);
  const bridged = new Set<string>();
  const froms = new Set<string>();
  const tos = new Set<string>();
  // Pairs `from|to` whose overlap a blending transition allows: its clips and, on one track, their linked partners.
  const blended = new Set<string>();
  const overlapsBy = (from: Clip, to: Clip, duration: number) =>
    from.trackId === to.trackId && to.start === clipEnd(from) - duration;
  for (const transition of doc.transitions) {
    claim(transition.id);
    if (transition.regionId !== null) {
      if (bridged.has(transition.regionId)) {
        issues.push(`region ${transition.regionId} belongs to more than one transition`);
      }
      bridged.add(transition.regionId);
    }
    if (offGrid(transition.duration)) {
      issues.push(`transition ${transition.id} is off the sequence frame grid`);
    }
    if (froms.has(transition.fromClipId) || tos.has(transition.toClipId)) {
      issues.push(`transition ${transition.id} joins a clip that already has a transition on that side`);
    }
    froms.add(transition.fromClipId);
    tos.add(transition.toClipId);
    const region = transition.regionId === null ? undefined : regionsById.get(transition.regionId);
    if (transition.regionId !== null && !region) {
      issues.push(`transition ${transition.id} references a missing region`);
    }
    const [from, to] = [clipsById.get(transition.fromClipId), clipsById.get(transition.toClipId)];
    if (!from || !to) {
      issues.push(`transition ${transition.id} references a missing clip`);
      continue;
    }
    if (from === to || from.source.stream !== 'video' || to.source.stream !== 'video') {
      issues.push(`transition ${transition.id} needs two video clips`);
      continue;
    }
    if (transition.type !== 'generate' && [from, to].some((clip) => transition.duration > clipLength(clip))) {
      issues.push(`transition ${transition.id} is longer than a clip it joins`);
    }
    // Where the later clip sits: flush (cut) or overlapping by the blend, on one track. A generated transition's bridge
    // region follows the earlier clip; the later clip may move away, and the transition then cannot blend again.
    if (transition.type === 'cut' && (to.trackId !== from.trackId || to.start !== clipEnd(from))) {
      issues.push(`transition ${transition.id} needs its clips to touch on one track`);
    } else if (transition.type !== 'cut' && transition.type !== 'generate') {
      if (transition.duration <= 0 || !overlapsBy(from, to, transition.duration)) {
        issues.push(`transition ${transition.id} needs its clips to overlap on one video track by its duration`);
      }
      blended.add(`${from.id}|${to.id}`);
      const [fromPartner, toPartner] = [partnerOf(from), partnerOf(to)];
      if (fromPartner && toPartner && overlapsBy(fromPartner, toPartner, transition.duration)) {
        blended.add(`${fromPartner.id}|${toPartner.id}`);
      }
    }
  }

  // Sweep by start, keeping only the earlier items that still run past it; a valid track keeps that set tiny.
  for (const items of spans.values()) {
    let running: typeof items = [];
    for (const item of [...items].sort((a, b) => a.start - b.start)) {
      running = running.filter((earlier) => earlier.end > item.start);
      for (const earlier of running) {
        if (!blended.has(`${earlier.id}|${item.id}`) && !blended.has(`${item.id}|${earlier.id}`)) {
          issues.push(`${item.id} overlaps ${earlier.id}`);
        }
      }
      running.push(item);
    }
  }

  return issues;
};

/** `unsupported-version`: written by a newer build; keep it as it is. `invalid`: unreadable at any version. */
export type ParseResult =
  | { ok: true; document: SequenceDocument }
  | { ok: false; reason: 'unsupported-version' | 'invalid'; issues: string[] };

export const parseSequenceDocument = (value: unknown): ParseResult => {
  const version = (value as { schemaVersion?: unknown } | null)?.schemaVersion;
  // shortcut: no migrations while 1 is the only version; the first shape change adds them here.
  if (typeof version === 'number' && version > SCHEMA_VERSION) {
    return {
      issues: [`schema version ${version} is newer than ${SCHEMA_VERSION}`],
      ok: false,
      reason: 'unsupported-version',
    };
  }
  const parsed = zSequenceDocument.safeParse(value);
  if (!parsed.success) {
    return {
      issues: parsed.error.issues.map((issue) => `${issue.path.join('.')}: ${issue.message}`),
      ok: false,
      reason: 'invalid',
    };
  }
  const issues = validateSequence(parsed.data);
  return issues.length === 0 ? { document: parsed.data, ok: true } : { issues, ok: false, reason: 'invalid' };
};

// Here, not in a module of its own: the queue routes results at boot, and this module is already loaded then.
type Segment = Region['segments'][number];
type Candidate = Segment['candidates'][number];

/**
 * The segment a queued run generates for; `in`, `sourceIn` and `sourceOut` go to its candidates (see there).
 * `regionId` names the region, or for a soundtrack the clip.
 */
export interface SegmentTarget {
  in?: number;
  regionId: string;
  segmentId: string;
  sequenceId: string;
  sourceIn?: number;
  sourceOut?: number;
}

/**
 * The stored sequence with a run's videos added to its target segment as candidates; the value itself when the
 * segment is gone, every video was offered there before (discarded ones included), or the value does not parse.
 * Candidates only add, so no revision fence: a run finishing after its region was edited still offers its videos.
 * `index` is a video's place in the run's batch, null when unknown; `seedAt` gives the seed at a place.
 */
export const addSegmentCandidates = (
  stored: unknown,
  target: SegmentTarget,
  queueItemId: string,
  videos: readonly { videoName: string; index: number | null }[],
  seedAt: (index: number) => number
): unknown => {
  const parsed = parseSequenceDocument(stored);
  if (!parsed.ok || parsed.document.id !== target.sequenceId) {
    return stored;
  }
  const document = parsed.document;
  const soundtrack = document.clips.find((clip) => clip.id === target.regionId)?.soundtrack;
  const segment =
    document.regions
      .find((region) => region.id === target.regionId)
      ?.segments.find((candidate) => candidate.id === target.segmentId) ??
    (soundtrack?.id === target.segmentId ? soundtrack : undefined);
  if (!segment) {
    return stored;
  }
  const known = new Set([...(segment.delivered ?? []), ...segment.candidates.map((candidate) => candidate.videoName)]);
  const fresh = videos.filter(
    (video, index) =>
      !known.has(video.videoName) && videos.findIndex((other) => other.videoName === video.videoName) === index
  );
  if (fresh.length === 0) {
    return stored;
  }
  const earlier = segment.candidates.filter((candidate) => candidate.queueItemId === queueItemId).length;
  const added: Candidate[] = fresh.map((video, position) => ({
    id: `candidate-${video.videoName}`,
    ...(target.in === undefined ? {} : { in: target.in }),
    queueItemId,
    ...(target.sourceIn === undefined ? {} : { sourceIn: target.sourceIn }),
    ...(target.sourceOut === undefined ? {} : { sourceOut: target.sourceOut }),
    // shortcut: without its batch place a video is assumed to follow the ones still offered (seed + n × step), which
    // drifts after a discard; read the video's metadata if that matters.
    seed: seedAt(video.index ?? earlier + position),
    videoName: video.videoName,
  }));
  return withCandidates(document, new Map([[target.segmentId, added]]));
};

/** `doc` with candidates appended to the segments it still has, and remembered as delivered; `doc` when none is new. */
export const withCandidates = (doc: SequenceDocument, arrivals: ReadonlyMap<string, Candidate[]>): SequenceDocument => {
  let changed = false;
  const add = (segment: Segment): Segment => {
    const known = new Set(segment.candidates.map((candidate) => candidate.id));
    const added = (arrivals.get(segment.id) ?? []).filter((candidate) => !known.has(candidate.id));
    if (added.length === 0) {
      return segment;
    }
    changed = true;
    const names = added.flatMap((candidate) => (candidate.videoName ? [candidate.videoName] : []));
    return {
      ...segment,
      candidates: [...segment.candidates, ...added],
      delivered: [...new Set([...(segment.delivered ?? []), ...names])],
    };
  };
  const regions = doc.regions.map((region) =>
    region.segments.some((segment) => arrivals.has(segment.id))
      ? { ...region, segments: region.segments.map(add) }
      : region
  );
  const clips = doc.clips.map((clip) =>
    clip.soundtrack && arrivals.has(clip.soundtrack.id) ? { ...clip, soundtrack: add(clip.soundtrack) } : clip
  );
  return changed ? { ...doc, clips, regions } : doc;
};
