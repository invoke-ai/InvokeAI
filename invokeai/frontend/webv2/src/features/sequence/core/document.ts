import { z } from 'zod';

import { isAllowedFps, isOnFrame } from './ticks';

const zId = z.string().min(1);
const zTicks = z.number().int().nonnegative();
const zPositive = z.number().finite().positive();
const zCount = z.number().int().positive();

const zTrack = z.object({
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

const zClip = z.object({
  fadeIn: zTicks.optional(),
  fadeOut: zTicks.optional(),
  // View settings, kept without a schema version raise: a build that strips them only shows the timeline defaults.
  frames: z.enum(CLIP_FRAMES_MODES).optional(),
  gainDb: z.number().finite().optional(),
  hideName: z.literal(true).optional(),
  id: zId,
  linkId: zId.nullable(),
  // Media names stay under `videoName`/`imageName`: the server's media-reference index finds only those keys.
  source: z.object({ in: zTicks, out: zTicks, stream: z.enum(['video', 'audio']), videoName: z.string().min(1) }),
  start: zTicks,
  trackId: zId,
});

const zTransition = z.object({
  duration: zTicks,
  fromClipId: zId,
  id: zId,
  regionId: zId.nullable(),
  toClipId: zId,
  type: z.enum(['generate', 'dissolve', 'dip', 'wipe', 'cut']),
});

const zKeyframe = z.object({
  // Ticks from the region's start, so moving a region never rewrites its keyframes.
  at: zTicks,
  id: zId,
  image: z.object({ imageName: z.string().min(1) }),
  // `sourceAt` is source time; an edge link stores the clip's source `in` (first) or `out` (last) boundary.
  link: z
    .object({ clipId: zId, edge: z.enum(['first', 'last']).optional(), sourceAt: zTicks, videoName: z.string() })
    .nullable(),
  sourceChanged: z.boolean(),
});

const zSegment = z.object({
  acceptedCandidateId: zId.nullable(),
  candidates: z.array(
    z.object({ id: zId, queueItemId: z.string(), seed: z.number().int(), videoName: z.string().min(1).nullable() })
  ),
  id: zId,
  outOfDate: z.boolean(),
  prompt: z.string().nullable(),
});

const zRegion = z.object({
  attach: z.object({ clipId: zId, edge: z.literal('end') }).nullable(),
  duration: z.number().int().positive(),
  id: zId,
  keyframes: z.array(zKeyframe),
  kind: z.enum(['free', 'extend', 'bridge']),
  prompt: z.string(),
  segments: z.array(zSegment),
  settings: z.unknown(),
  start: zTicks,
  trackId: zId,
});

const zSequenceDocument = z.object({
  clips: z.array(zClip),
  // `setById`: the clip or region whose media or model chose the format.
  format: z
    .object({ fps: z.object({ den: zCount, num: zCount }), height: zPositive, setById: zId, width: zPositive })
    .nullable(),
  id: zId,
  inOut: z.object({ end: zTicks, start: zTicks }).nullable(),
  regions: z.array(zRegion),
  schemaVersion: z.literal(1),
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
  if (!doc.format && (doc.clips.length > 0 || doc.regions.length > 0)) {
    issues.push('a sequence with clips or regions needs a format');
  }
  if (doc.inOut && !doc.format) {
    issues.push('in/out needs a format');
  }
  if (doc.inOut && offGrid(doc.inOut.start, doc.inOut.end)) {
    issues.push('in/out is off the sequence frame grid');
  }
  const spans = new Map<string, { id: string; start: number; end: number }[]>();
  const occupy = (trackId: string, id: string, start: number, end: number) =>
    spans.set(trackId, [...(spans.get(trackId) ?? []), { end, id, start }]);

  claim(doc.id);
  doc.tracks.forEach((track, index) => {
    claim(track.id);
    if (track.kind === 'video' && doc.tracks[index - 1]?.kind === 'audio') {
      issues.push(`video track ${track.id} follows an audio track`);
    }
  });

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
    if (clip.linkId !== null) {
      linkGroups.set(clip.linkId, [...(linkGroups.get(clip.linkId) ?? []), clip]);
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
        ...region.keyframes.flatMap((keyframe) => [keyframe.at, keyframe.link?.sourceAt])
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
    }
  }

  const regionIds = new Set(doc.regions.map((region) => region.id));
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
    const [from, to] = [clipsById.get(transition.fromClipId), clipsById.get(transition.toClipId)];
    if (!from || !to) {
      issues.push(`transition ${transition.id} references a missing clip`);
    } else if ([from, to].some((clip) => transition.duration > clipLength(clip))) {
      issues.push(`transition ${transition.id} is longer than a clip it joins`);
    } else if (isBlending(transition)) {
      if (
        from === to ||
        from.source.stream !== 'video' ||
        transition.duration <= 0 ||
        !overlapsBy(from, to, transition.duration)
      ) {
        issues.push(`transition ${transition.id} needs its clips to overlap on one video track by its duration`);
      }
      blended.add(`${from.id}|${to.id}`);
      const [fromPartner, toPartner] = [partnerOf(from), partnerOf(to)];
      if (fromPartner && toPartner && overlapsBy(fromPartner, toPartner, transition.duration)) {
        blended.add(`${fromPartner.id}|${toPartner.id}`);
      }
    }
    if (transition.regionId !== null && !regionIds.has(transition.regionId)) {
      issues.push(`transition ${transition.id} references a missing region`);
    }
  }

  for (const items of spans.values()) {
    const sorted = [...items].sort((a, b) => a.start - b.start);
    sorted.forEach((item, index) => {
      for (const earlier of sorted.slice(0, index)) {
        const allowed = blended.has(`${earlier.id}|${item.id}`) || blended.has(`${item.id}|${earlier.id}`);
        if (item.start < earlier.end && !allowed) {
          issues.push(`${item.id} overlaps ${earlier.id}`);
        }
      }
    });
  }

  return issues;
};

export type ParseResult = { ok: true; document: SequenceDocument } | { ok: false; issues: string[] };

export const parseSequenceDocument = (value: unknown): ParseResult => {
  const parsed = zSequenceDocument.safeParse(value);
  if (!parsed.success) {
    return { issues: parsed.error.issues.map((issue) => `${issue.path.join('.')}: ${issue.message}`), ok: false };
  }
  const issues = validateSequence(parsed.data);
  return issues.length === 0 ? { document: parsed.data, ok: true } : { issues, ok: false };
};
