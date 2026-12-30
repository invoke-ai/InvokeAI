import type { Clip, Region, SequenceDocument, Track } from '@features/sequence/core/document';
import type { EditResult } from '@features/sequence/core/edits';
import type { ModelFrameGrid } from '@features/sequence/core/regions';
import type { VideoRegionBinding, VideoRegionView, VideoSourceClip, VideoWidgetValues } from '@features/video';
import type { TFunction } from 'i18next';

import { galleryImages, galleryItems } from '@features/gallery';
import {
  addInvokeRegion,
  addSoundtrack,
  fitRegion,
  resizeRegion,
  setRegionSettings,
} from '@features/sequence/core/edits';
import { highlightedTake, regionMode, segmentBounds, segmentFrameCounts } from '@features/sequence/core/regions';
import { type FrameRate, snapToFrame, TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import {
  createDefaultVideoWidgetValues,
  createVideoConditioningClip,
  createVideoSourceClip,
  deriveReferenceExtendClip,
  getEffectiveVideoModel,
  getVideoDimensions,
  getVideoModelPolicy,
  getVideoModelSelectionResult,
  isSupportedVideoModel,
  isVideoModeSupported,
  MINIMAX_H3_FPS,
  normalizeVideoWidgetValues,
  REFERENCE_EXTEND_ANCHOR_CONDITIONING,
  snapVideoNumFrames,
  syncVideoWidgetValuesWithModels,
  wanMotionFps,
} from '@features/video';
import { createItemId } from '@platform/browser/randomUuid';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { toaster } from '@platform/ui/toaster';
import { useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { SequenceGenerationPort, VideoModelCatalog } from './SequenceProjectContext';

import { useSequenceGeneration, useSequenceRuns } from './SequenceProjectContext';
import { isTimelineSessionOpen, useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

type VideoModel = NonNullable<VideoWidgetValues['model']>;

/** The Video panel model's frame rule at the rate it runs: the panel's own where the family lets it change. */
export const modelGrid = (values: VideoWidgetValues & { model: VideoModel }): ModelFrameGrid => {
  const policy = getVideoModelPolicy(values.model, values);
  const frames = policy.frames;
  return {
    fps: policy.fps.editable ? values.fps : policy.fps.defaultValue,
    maxFrames: frames.kind === 'grid' ? frames.max : Math.max(...frames.choices),
    snap: (count) => snapVideoNumFrames(values.model, count),
  };
};

/** The format a first region gives the sequence: the size and rate the Video panel would generate. */
export const modelFormat = (values: VideoWidgetValues & { model: VideoModel }) => {
  const size = getVideoDimensions(values.model, values);
  return size && { fps: modelGrid(values).fps, height: size.height, width: size.width };
};

type FrameImage = VideoWidgetValues['firstFrameImage'];

/** The clip an extend region continues: the one it is attached to. */
const extendedClip = (doc: SequenceDocument, region: Region): Clip | undefined =>
  region.kind === 'extend' ? doc.clips.find((clip) => clip.id === region.attach?.clipId) : undefined;

/**
 * The frames a clip of `frames` at `inFps` has once resampled to `outFps` (frames repeated or dropped, duration kept):
 * the count whose duration is nearest. Mirrors the backend `video_resample` node's formula, operation for operation, so
 * both get the same count from the same rates.
 */
export const resampledFrameCount = (frames: number, inFps: number, outFps: number): number =>
  Math.max(1, Math.floor((frames * outFps) / inFps + 0.5));

/** The model an extension runs: its family, and for Wan its variant, which sets the rate it makes motion for. */
export type ExtendModel = { base: string; variant?: string | null } | undefined;

/**
 * How an extension's video lines up with the timeline, by family (features/video/core/graph.ts): the rate it plays at,
 * the source frames before its take starts, the new frames the join takes, and the frames a run of `model` frames adds
 * to the video. The video is the source, then the new clip, crossfaded over the new clip's opening frames.
 */
const extendTiming = (model: ExtendModel, source: VideoSourceClip, contextFrames: number) => {
  const base = model?.base;
  const frames = source.endFrame - source.startFrame + 1;
  const asMade = (model: number) => model;
  if (base === 'ltx-2') {
    // The new clip opens by replaying the source's last `contextFrames`, which the join crossfades into the source.
    return { added: asMade, fps: source.fps, inFrames: frames, loss: contextFrames };
  }
  if (base === 'minimax-h3') {
    // H3 always plays at 24 fps; its clip opens on the source's last frame and the take starts on the second blend frame.
    return { added: asMade, fps: MINIMAX_H3_FPS, inFrames: frames - 1, loss: 1 };
  }
  // Wan: as H3, but at the source's rate: the new clip, made at its variant's rate, is resampled to it before the join. The
  // node resamples to the rate the server probed, which it reports to two decimals (29.97 for 30000/1001), as the
  // gallery does; rounding the same way keeps an exact rate from tipping the count over a half.
  const probed = Math.round(source.fps * 100) / 100;
  return {
    added: (made: number) => resampledFrameCount(made, wanMotionFps(model?.variant), probed),
    fps: source.fps,
    inFrames: frames - 1,
    loss: 1,
  };
};

/**
 * The model's frame rule counted in an extension's new frames after its take starts, at the rate the video plays: what
 * an extend region fits to.
 */
export const extendGrid = (
  model: ExtendModel,
  grid: ModelFrameGrid,
  source: VideoSourceClip,
  contextFrames: number
): ModelFrameGrid => {
  const { added, fps, loss } = extendTiming(model, source, contextFrames);
  // The model count nearest a count of new frames: they scale by the ratio `added` resamples at.
  const perModelFrame = added(grid.maxFrames) / grid.maxFrames;
  return {
    fps,
    maxFrames: added(grid.maxFrames) - loss,
    snap: (count) => added(grid.snap((count + loss) / perModelFrame)) - loss,
  };
};

/** The frames an extend run asks for, so its new frames fill `duration` ticks, and where its take starts (`in`). */
export const extendRun = (
  model: ExtendModel,
  grid: ModelFrameGrid,
  source: VideoSourceClip,
  contextFrames: number,
  duration: number,
  sequenceFps: FrameRate
): { in: number; numFrames: number } => {
  const { added, fps, inFrames, loss } = extendTiming(model, source, contextFrames);
  // The nearest sequence frame to the seam; the video must then last `duration` past it, which may be past the seam.
  const start = snapToFrame((inFrames / fps) * TICKS_PER_SECOND, sequenceFps);
  // The new frames the video needs past the take's start.
  const needed = Math.ceil(((start + duration) / TICKS_PER_SECOND) * fps - 1e-9) - inFrames;
  // The least the model accepts that adds at least those; its longest when none does.
  let numFrames = grid.maxFrames;
  for (let count = 1; count <= grid.maxFrames; count += 1) {
    if (added(grid.snap(count)) - loss >= needed) {
      numFrames = grid.snap(count);
      break;
    }
  }
  return { in: start, numFrames };
};

/** The source frames a clip shows: from the first to the last one starting before its out point, within the media. */
export const clipShownFrames = (clip: Clip, media: VideoSourceClip): { endFrame: number; startFrame: number } => {
  const at = (ticks: number) => (ticks / TICKS_PER_SECOND) * media.fps;
  const endFrame = Math.max(0, Math.min(media.numFrames - 1, Math.ceil(at(clip.source.out) - 1e-6) - 1));
  return { endFrame, startFrame: Math.max(0, Math.min(Math.floor(at(clip.source.in) + 1e-6), endFrame)) };
};

/** Frames an extension's source keeps past those its join blends, so an estimate a frame off still finds them. */
const EXTEND_TAIL_MARGIN = 2;

/**
 * An extension's source: the clip's last shown frames, `minFrames` and a small margin (the join reads no more), reaching
 * back before the clip when it shows fewer than `minFrames`; null when the media has no frames that far back.
 */
export const extendSource = (clip: Clip, media: VideoSourceClip, minFrames: number): VideoSourceClip | null => {
  const shown = clipShownFrames(clip, media);
  const startFrame = Math.min(
    Math.max(shown.startFrame, shown.endFrame + 1 - minFrames - EXTEND_TAIL_MARGIN),
    shown.endFrame + 1 - minFrames
  );
  return startFrame < 0 ? null : { ...media, endFrame: shown.endFrame, startFrame };
};

type VideoValues = VideoWidgetValues & { model: VideoModel };
type GalleryVideo = {
  durationSeconds: number;
  fps?: number;
  hasAudio?: boolean | null;
  height: number;
  name: string;
  width: number;
};

/** Why a clip cannot be extended from its media, as `widgets.timeline.region` keys. */
export type ExtensionProblem = 'sourceUnknownFps' | 'sourceTooShort';

/**
 * What an extend region's run needs: its source, the frame rule its length fits, and the clip's out point it continues;
 * or why the media cannot give it. Frame indices come from the media's rate, so an unknown one refuses the run.
 */
export const extensionOf = (
  values: VideoValues,
  clip: Clip,
  media: GalleryVideo
):
  | { problem: ExtensionProblem }
  | {
      grid: ModelFrameGrid;
      run: (duration: number, sequenceFps: FrameRate) => { in: number; numFrames: number };
      silent: boolean;
      source: VideoSourceClip;
      sourceOut: number;
    } => {
  if (!media.fps || !Number.isFinite(media.fps) || media.fps <= 0) {
    return { problem: 'sourceUnknownFps' };
  }
  const model = getEffectiveVideoModel(values.model, values);
  const base = model?.base;
  const contextFrames = values.ltx2ExtendContextFrames;
  // The join needs its crossfade's frames from the source.
  const whole = createVideoSourceClip(media);
  const tail = extendSource(clip, whole, base === 'ltx-2' ? contextFrames : 2);
  if (!tail) {
    return { problem: 'sourceTooShort' };
  }
  // A reference to the clip's end takes as many of the frames it shows as the model reads, not only the join's.
  const source = extendsByReference(values)
    ? { ...tail, startFrame: Math.min(tail.startFrame, clipShownFrames(clip, whole).startFrame) }
    : tail;
  return {
    grid: extendGrid(model, modelGrid(values), source, contextFrames),
    run: (duration: number, sequenceFps: FrameRate) =>
      extendRun(model, modelGrid(values), source, contextFrames, duration, sequenceFps),
    // Known silent: a tail reference asking for its sound would fail in the backend.
    silent: media.hasAudio === false,
    source,
    sourceOut: clip.source.out,
  };
};

/** Whether the model continues a clip from a reference to its end (H3 Ref2VA), not from its frames. */
export const extendsByReference = (values: VideoValues) =>
  getVideoModelPolicy(values.model, values).references?.extend === true &&
  !isVideoModeSupported(getEffectiveVideoModel(values.model, values), 'extend');

/**
 * The sequence's size and rate standing in for a clip's media until the gallery is read: only for the Generate blocker,
 * which therefore never blocks on the media's frame rate or frame count. The run reads the gallery's media and refuses
 * (sourceUnknownFps, sourceTooShort) and validates again with it.
 */
export const stubMedia = (doc: SequenceDocument, clip: Clip): GalleryVideo => ({
  durationSeconds: clip.source.out / TICKS_PER_SECOND,
  fps: doc.format ? doc.format.fps.num / doc.format.fps.den : 1,
  height: doc.format?.height ?? 0,
  name: clip.source.videoName,
  width: doc.format?.width ?? 0,
});

/**
 * A region's `settings`: its Video panel values less what the region holds itself (its prompt, its length, and its
 * keyframes as first and last frames), the media its runs leave out, and the prompt boxes' heights, which stay the
 * panel's.
 */
export const toRegionSettings = (values: VideoWidgetValues): Record<string, unknown> => {
  const {
    conditioningClip: _clip,
    firstFrameImage: _first,
    lastFrameImage: _last,
    negativePromptHeightPx: _negativeHeight,
    numFrames: _frames,
    positivePrompt: _prompt,
    positivePromptHeightPx: _positiveHeight,
    sourceVideo: _source,
    ...settings
  } = values;
  return { ...settings, references: values.references.filter((reference) => !isExtendAnchor(reference)) };
};

/** The Initial Video's linked tail reference (`getInitialVideoPatch`): part of the video to extend, which regions leave out. */
const isExtendAnchor = (reference: VideoWidgetValues['references'][number]) =>
  reference.kind === 'video' && reference.fromSourceVideo === true;

/** The references a region's runs take: those of a model whose references stand apart from its frames (H3 Ref2VA). */
export const regionReferences = (values: VideoWidgetValues) =>
  values.model && getVideoModelPolicy(values.model, values).references
    ? values.references.filter((reference) => !isExtendAnchor(reference))
    : [];

/** A region's length in its model's frames, as the Video panel's Frames field shows it while the region is bound. */
// Snapped as `segmentFrameCounts` snaps a run's (unrounded): a raw count off the grid would fail the panel's frame check.
const regionFrames = (region: Region, values: VideoWidgetValues) => {
  if (!values.model) {
    return 0;
  }
  const grid = modelGrid({ ...values, model: values.model });
  return grid.snap((region.duration / TICKS_PER_SECOND) * grid.fps);
};

/** A region's saved settings, healed as the panel heals its own; null when it has none this build reads, or no model. */
export const parseRegionSettings = (settings: unknown): VideoWidgetValues | null => {
  const values = normalizeVideoWidgetValues(settings);
  return values?.model ? values : null;
};

/**
 * The Video panel's values for a region: its settings, else the panel's own (`panel`), with its prompt (the panel's
 * while it has neither), its keyframes at its ends as first and last frames (sized as the sequence until a run reads
 * them), and the panel's prompt box heights. A saved model no longer installed gives way to the panel's.
 */
export const regionPanelValues = (
  doc: SequenceDocument,
  region: Region,
  panel: VideoWidgetValues,
  models: VideoModelCatalog | undefined
): VideoRegionView => {
  const saved = parseRegionSettings(region.settings);
  const savedModel = saved?.model;
  const modelMissing =
    !!savedModel && !!models && !models.some((model) => model.key === savedModel.key && isSupportedVideoModel(model));
  // The panel's model, as the panel runs it, stands in; what it cannot carry over is named, not dropped.
  const standIn =
    saved && modelMissing && panel.model && models
      ? getVideoModelSelectionResult({
          currentSettings: saved,
          h3TaskOverride: panel.h3TaskOverride,
          model: panel.model,
          models,
        })
      : null;
  const base = standIn && panel.model ? { ...standIn.settings, model: panel.model } : (saved ?? panel);
  const frameAt = (at: number) => {
    const keyframe = region.keyframes.find((candidate) => candidate.at === at);
    return keyframe
      ? { height: doc.format?.height ?? 0, image_name: keyframe.image.imageName, width: doc.format?.width ?? 0 }
      : null;
  };
  const merged: VideoWidgetValues = {
    ...base,
    conditioningClip: null,
    firstFrameImage: frameAt(0),
    lastFrameImage: frameAt(region.duration),
    negativePromptHeightPx: panel.negativePromptHeightPx,
    positivePrompt: saved || region.prompt ? region.prompt : panel.positivePrompt,
    positivePromptHeightPx: panel.positivePromptHeightPx,
    sourceVideo: null,
  };
  const values = models ? syncVideoWidgetValuesWithModels(merged, models) : merged;
  // A model switch keeps every LoRA and the sync drops those the model cannot use. One not installed is gone whatever
  // the model, so it is no reason to refuse this one.
  const lostLoras = standIn
    ? merged.loras.filter(
        ({ model: lora }) =>
          models!.some((model) => model.key === lora.key) && !values.loras.some((kept) => kept.model.key === lora.key)
      ).length
    : 0;
  return {
    locked: doc.tracks.some((track) => track.id === region.trackId && track.locked),
    lost: [...(standIn?.losses ?? []), ...(lostLoras > 0 ? [{ count: lostLoras, key: 'loras' as const }] : [])],
    modelMissing,
    name: region.prompt.trim(),
    values: { ...values, numFrames: regionFrames(region, values) },
  };
};

/**
 * `values` saved into a region in one edit: its settings and prompt, and with `resize` (a Frames edit) its length, to
 * `values.numFrames` on its model's grid. Its keyframes are the timeline's to edit.
 */
export const setRegionPanelValues = (
  doc: SequenceDocument,
  regionId: string,
  values: VideoWidgetValues,
  resize = false
): EditResult => {
  const saved = setRegionSettings(doc, regionId, toRegionSettings(values), values.positivePrompt);
  const region = saved.ok ? saved.document.regions.find((candidate) => candidate.id === regionId) : undefined;
  if (!saved.ok || !region || !values.model || !resize || values.numFrames === regionFrames(region, values)) {
    return saved;
  }
  // shortcut: an extension's length follows the model's grid, not its join's (`extendGrid`); its run fits it anyway.
  const grid = modelGrid({ ...values, model: values.model });
  const resized = resizeRegion(saved.document, regionId, (grid.snap(values.numFrames) / grid.fps) * TICKS_PER_SECOND);
  return resized.ok
    ? { ...resized, blockedRegionIds: [...saved.blockedRegionIds, ...resized.blockedRegionIds] }
    : resized;
};

/** A region as the Video panel would show it (`fresh`: given the panel's values now, not as last rendered). */
const regionView = (port: SequenceGenerationPort, doc: SequenceDocument, region: Region, fresh = false) =>
  regionPanelValues(
    doc,
    region,
    (fresh ? port.readVideoValues() : port.videoValues) ?? createDefaultVideoWidgetValues(port.models),
    port.models
  );

/** A region's values for a run (`fresh`: the panel's as they are now, not as last rendered); null without a model. */
export const regionValues = (
  port: SequenceGenerationPort,
  doc: SequenceDocument,
  region: Region,
  fresh = false
): VideoValues | null => {
  const { values } = regionView(port, doc, region, fresh);
  return values.model ? (values as VideoValues) : null;
};

/** `command`, with the region it makes (found by `regionIdOf`) starting on `values`: their settings and prompt. */
export const withRegionSettings =
  (
    values: VideoWidgetValues | null,
    command: (document: SequenceDocument) => EditResult,
    regionIdOf: (document: SequenceDocument) => string | undefined
  ) =>
  (document: SequenceDocument): EditResult => {
    const made = command(document);
    const regionId = made.ok ? regionIdOf(made.document) : undefined;
    if (!made.ok || !values || regionId === undefined) {
      return made;
    }
    const seeded = setRegionSettings(made.document, regionId, toRegionSettings(values), values.positivePrompt);
    return seeded.ok ? { ...seeded, blockedRegionIds: made.blockedRegionIds } : made;
  };

/**
 * The region's Video panel values for each segment: its frames at the segment's ends, its length, and the references
 * its model takes, the same for every segment, with an extension's tail reference when its model extends by reference;
 * its other conditioning is dropped.
 */
export const segmentValues = (
  values: VideoValues,
  region: Region,
  imageOf: (imageName: string) => FrameImage,
  extension: { source: VideoSourceClip; numFrames: number; silent?: boolean } | null
): VideoWidgetValues[] => {
  const grid = modelGrid(values);
  const bounds = segmentBounds(region);
  const references = regionReferences(values);
  const anchored = extension && extendsByReference(values) ? withExtendAnchor(values, references, extension) : null;
  const frameAt = (at: number) => {
    const keyframe = region.keyframes.find((candidate) => candidate.at === at);
    return keyframe ? imageOf(keyframe.image.imageName) : null;
  };
  return segmentFrameCounts(region, grid).map((numFrames, index) => ({
    ...values,
    autoDuration: false,
    conditioningClip: null,
    // shortcut: the prompt goes as typed; expand dynamic prompts the way the Video panel's Invoke does once asked for.
    dynamicPromptsEnabled: false,
    firstFrameImage: frameAt(bounds[index]!),
    fps: grid.fps,
    lastFrameImage: frameAt(bounds[index + 1]!),
    numFrames: extension?.numFrames ?? numFrames,
    references: anchored ?? references,
    sourceVideo: extension?.source ?? null,
  }));
};

/**
 * `references` and a fresh tail reference to the clip's end, null when no video slot is left for it. Derived per run,
 * never saved; unlike the panel's (`applyReferenceExtendSourceVideo`) it never adopts a user's reference to the same
 * video, and it reaches back only over the frames the clip shows.
 */
const withExtendAnchor = (
  values: VideoValues,
  references: VideoWidgetValues['references'],
  extension: { source: VideoSourceClip; numFrames: number; silent?: boolean }
): VideoWidgetValues['references'] | null => {
  const maxVideos = getVideoModelPolicy(values.model, values).references!.maxVideos;
  if (references.filter((reference) => reference.kind === 'video').length >= maxVideos) {
    return null;
  }
  const shown = extension.source;
  // Derived as if the media began at the clip's in point, so its budget stays on the grid, then moved back.
  const tail = deriveReferenceExtendClip(
    { ...shown, endFrame: shown.endFrame - shown.startFrame, startFrame: 0 },
    extension.numFrames
  );
  return [
    ...references,
    {
      clip: { ...shown, startFrame: shown.startFrame + tail.startFrame },
      conditioning: extension.silent ? 'video' : REFERENCE_EXTEND_ANCHOR_CONDITIONING,
      fromSourceVideo: true,
      kind: 'video',
    },
  ];
};

/** Why segments cannot run: an extension by reference with no slot left for the clip's end, else the panel's checks. */
const segmentsRefusal = (
  t: TFunction,
  port: SequenceGenerationPort,
  values: VideoValues,
  segments: VideoWidgetValues[]
): string | undefined =>
  segments.some(
    (segment) => segment.sourceVideo && extendsByReference(values) && !segment.references.some(isExtendAnchor)
  )
    ? t('widgets.timeline.region.referenceExtendFull', { model: values.model.name })
    : segments.flatMap((segment) => port.validate(segment))[0];

/**
 * The media in `values` a run from the timeline leaves out (`segmentValues`, `soundtrackValues`), less what it `keeps`:
 * first and last frames (a region's keyframes), and references its model takes.
 */
export const mediaLeftOut = (
  values: VideoWidgetValues | null,
  keeps: { frames?: boolean; references?: boolean } = {}
): ('frames' | 'sourceVideo' | 'conditioningClip' | 'references')[] =>
  values
    ? [
        !keeps.frames && (values.firstFrameImage || values.lastFrameImage) ? ('frames' as const) : null,
        values.sourceVideo || values.references.some(isExtendAnchor) ? ('sourceVideo' as const) : null,
        values.conditioningClip ? ('conditioningClip' as const) : null,
        values.references.filter((reference) => !isExtendAnchor(reference)).length >
        (keeps.references ? regionReferences(values).length : 0)
          ? ('references' as const)
          : null,
      ].filter((item) => item !== null)
    : [];

/**
 * The Video panel values for a clip's soundtrack: the panel's prompt and model, conditioned on the frames the clip
 * shows (the video role, which keeps the picture and generates sound); the panel's other conditioning is dropped.
 */
export const soundtrackValues = (values: VideoValues, clip: Clip, media: GalleryVideo): VideoWidgetValues => {
  return {
    ...values,
    autoDuration: false,
    conditioningClip: {
      ...createVideoConditioningClip(media),
      role: 'video',
      trim: clipShownFrames(clip, createVideoSourceClip(media)),
    },
    dynamicPromptsEnabled: false,
    firstFrameImage: null,
    lastFrameImage: null,
    references: [],
    sourceVideo: null,
  };
};

/** The panel's values with a model, or null; `fresh` reads them now, as a run must, rather than as last rendered. */
const withModel = (port: SequenceGenerationPort, fresh = false) => {
  const values = fresh ? port.readVideoValues() : port.videoValues;
  return values?.model ? (values as VideoWidgetValues & { model: VideoModel }) : null;
};

/**
 * `command`, with the region it makes (found by `regionIdOf`) starting on `values` (`withRegionSettings`) and fitted
 * to their model in the same edit: the run started on it then fits nothing, so the region and its fit are one undo step.
 */
export const withRegionFit =
  (
    values: VideoWidgetValues | null,
    command: (document: SequenceDocument) => EditResult,
    regionIdOf: (document: SequenceDocument) => string | undefined
  ) =>
  (document: SequenceDocument): EditResult => {
    const made = withRegionSettings(values, command, regionIdOf)(document);
    const regionId = made.ok ? regionIdOf(made.document) : undefined;
    if (!made.ok || !values?.model || regionId === undefined) {
      return made;
    }
    const fitted = fitRegion(made.document, regionId, modelGrid({ ...values, model: values.model }));
    return fitted.ok ? { ...fitted, blockedRegionIds: [...made.blockedRegionIds, ...fitted.blockedRegionIds] } : made;
  };

/** Why a region whose model is missing cannot run on the panel's in its place: what that would drop. */
const lostText = (t: TFunction, lost: VideoRegionView['lost']) =>
  t('widgets.timeline.region.modelLosses', {
    labels: lost.map(({ count, key }) => t(`widgets.video.switchModelLosses.${key}`, { count })).join(', '),
  });

/**
 * Why another run cannot take over a region's values (`fresh`: with the panel's as they are now); null when it can. The
 * values themselves are already the stand-in's (`regionValues`), so nothing after this sees what they lack.
 */
export const regionLoss = (
  t: TFunction,
  port: SequenceGenerationPort,
  doc: SequenceDocument,
  region: Region,
  fresh = false
): string | null => {
  const { lost, values } = regionView(port, doc, region, fresh);
  if (lost.length > 0) {
    return lostText(t, lost);
  }
  // With no model to stand in either, the region's settings would go whole.
  return region.settings && !values.model ? (blockerText(t, 'needsModel', region) ?? null) : null;
};

/** Why a region cannot generate now; null when it can. Keyframe sizes stand in as the sequence's until submit. */
export const blocker = (
  t: TFunction,
  port: SequenceGenerationPort,
  doc: SequenceDocument,
  region: Region
): string | null => {
  const { lost, values: shown } = regionView(port, doc, region);
  if (lost.length > 0) {
    return lostText(t, lost);
  }
  const values = shown.model ? (shown as VideoValues) : null;
  if (!values) {
    return 'needsModel';
  }
  const byReference = region.kind === 'extend' && extendsByReference(values);
  const references = byReference || regionReferences(values).length > 0;
  if (byReference && region.keyframes.length > 0) {
    return t('widgets.timeline.region.referenceExtendKeyframes', { model: values.model.name });
  }
  // References take the place of frames and of a video to extend (`resolveVideoMode`): a run would drop them.
  if (!byReference && references && (region.keyframes.length > 0 || region.kind !== 'free')) {
    return 'referencesWithKeyframes';
  }
  if (
    !isVideoModeSupported(getEffectiveVideoModel(values.model, values), references ? 'reference' : regionMode(region))
  ) {
    return 'modeUnsupported';
  }
  const clip = extendedClip(doc, region);
  if (region.kind === 'extend' && !clip) {
    return 'needsSource';
  }
  const size = doc.format ?? { height: 0, width: 0 };
  const extension = clip && doc.format && extensionOf(values, clip, stubMedia(doc, clip));
  // The stub's rate and frame count are the sequence's, not the media's: what the media can give is the run's to say.
  if (extension && 'problem' in extension) {
    return null;
  }
  const segments = segmentValues(
    values,
    region,
    (image_name) => ({ height: size.height, image_name, width: size.width }),
    extension
      ? { numFrames: extension.run(region.duration, doc.format!.fps).numFrames, source: extension.source }
      : null
  );
  return segmentsRefusal(t, port, values, segments) ?? null;
};

/**
 * While the timeline shows, hands the Video panel the selected region to edit (`VideoRegionBinding`), again whenever
 * the region changes (an edit, undo), and nothing once none is selected or the timeline goes. Typing still in a draft
 * is committed first, to the values it was typed into.
 */
export const useRegionPanelBinding = () => {
  const store = useTimelineStore();
  // Its notices speak the language shown when it runs, so the bindings (and targets pinned from them) can live as long
  // as the timeline.
  const edit = useTimelineEdit();
  const { bindPanel } = useSequenceGeneration();
  useMountEffect(() => {
    // Once the timeline closes, its store is saved nowhere: a binding the panel still holds then reads nothing.
    let open = true;
    const bind = (regionId: string): VideoRegionBinding => ({
      read: (panel, models) => {
        if (!open) {
          return null;
        }
        const { document } = store.getSnapshot();
        const region = document.regions.find((candidate) => candidate.id === regionId);
        return region ? regionPanelValues(document, region, panel, models) : null;
      },
      regionId,
      release: () => {
        if (store.getSnapshot().selectedId === regionId) {
          store.select(null);
        }
      },
      write: (values, changed) =>
        void edit(
          (doc) => setRegionPanelValues(doc, regionId, values, changed.includes('numFrames')),
          `settings:${regionId}:${[...changed].sort().join(',')}`
        ),
    });
    // The selected region and its track, whose lock the panel shows.
    let shown: [Region, Track | undefined] | null = null;
    let flushing = false;
    const selected = (): [Region, Track | undefined] | null => {
      const { document, selectedId } = store.getSnapshot();
      const region = document.regions.find((candidate) => candidate.id === selectedId);
      return region ? [region, document.tracks.find((track) => track.id === region.trackId)] : null;
    };
    const publish = () => {
      const next = selected();
      if (flushing || (next?.[0] === shown?.[0] && next?.[1] === shown?.[1])) {
        return;
      }
      if (next?.[0].id !== shown?.[0].id) {
        // Its edits land through the binding still published, so the store changes under this call: read it again.
        flushing = true;
        flushWorkbenchDrafts();
        flushing = false;
      }
      shown = selected();
      bindPanel(shown && bind(shown[0].id));
    };
    publish();
    const stop = store.subscribe(publish);
    return () => {
      stop();
      flushing = true;
      flushWorkbenchDrafts();
      open = false;
      bindPanel(null);
    };
  });
};

/**
 * Runs an edit that may remove regions (deleting one, or a clip with its bridges); once they are gone, quietly stops
 * their runs still queued, as Accept does.
 */
export const useRegionRemovingEdit = () => {
  const edit = useTimelineEdit();
  const store = useTimelineStore();
  const port = useSequenceRuns();
  return useCallback(
    (command: (document: SequenceDocument) => EditResult) => {
      const before = store.getSnapshot().document.regions;
      const error = edit(command);
      // The timeline closed during the caller's awaits: the edit is never saved, so the project keeps the regions.
      if (!isTimelineSessionOpen(store)) {
        return error;
      }
      const kept = new Set(store.getSnapshot().document.regions.map((region) => region.id));
      const segmentIds = new Set(
        before.filter((region) => !kept.has(region.id)).flatMap((region) => region.segments.map(({ id }) => id))
      );
      // Callers may run this after awaits, from a menu gone meanwhile: the runs queued since count too.
      const runs = port
        .readPending()
        .filter((item) => segmentIds.has(item.segmentId))
        .map((item) => item.queueItemId);
      if (runs.length > 0) {
        port.cancel(runs, true);
      }
      return error;
    },
    [edit, port, store]
  );
};

const running = new WeakMap<object, Set<string>>();

/** Runs one task per key on a timeline at a time: a second request while the first reads frames or images does nothing. */
export const runOnce = async (timeline: object, key: string, task: () => Promise<void>) => {
  const keys = running.get(timeline) ?? new Set<string>();
  running.set(timeline, keys);
  if (keys.has(key)) {
    return;
  }
  keys.add(key);
  try {
    await task();
  } finally {
    keys.delete(key);
  }
};

/** `runOnce` on this timeline, for actions started from menus that close while they run. */
export const useTimelineOnce = () => {
  const store = useTimelineStore();
  return useCallback((key: string, task: () => Promise<void>) => runOnce(store, key, task), [store]);
};

/** Runs one task at a time for this component: a second request while frames or images are read does nothing. */
export const useOneAtATime = () => {
  const busy = useRef(false);
  return useCallback(async (task: () => Promise<void>) => {
    if (busy.current) {
      return;
    }
    busy.current = true;
    try {
      await task();
    } finally {
      busy.current = false;
    }
  }, []);
};

/**
 * A take's length in ticks, remembered for the timeline, and whether it has sound, from the gallery; null, said in a
 * toast, when it cannot be read.
 */
export const useTakeLookup = () => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  return useCallback(
    async (videoName: string) => {
      const video = await galleryItems.resolve({ kind: 'video', name: videoName }).catch(() => null);
      if (video?.kind !== 'video') {
        toaster.create({ title: t('widgets.timeline.region.takeMissing'), type: 'error' });
        return null;
      }
      const ticks = Math.round(video.durationSeconds * TICKS_PER_SECOND);
      // As when a video is placed: sound the gallery has not ruled out is kept.
      const hasSound = video.hasAudio !== false;
      store.rememberMedia(videoName, ticks, hasSound);
      return { hasSound, ticks };
    },
    [store, t]
  );
};

/** Plays a segment's highlighted take in the monitor, or the one given; a segment without a video plays nothing. */
export const usePlayTake = () => {
  const store = useTimelineStore();
  const lookUp = useTakeLookup();
  return useCallback(
    async (itemId: string, segment: Region['segments'][number], candidateId?: string) => {
      const take = highlightedTake(segment, candidateId ?? store.getSnapshot().chosenTakes[segment.id]);
      const request = take?.videoName && store.requestAudition({ candidateId: take.id, itemId, segmentId: segment.id });
      if (!take?.videoName || !request) {
        return;
      }
      const media = await lookUp(take.videoName);
      if (media) {
        store.startAudition(request, media.hasSound);
      } else if (store.getSnapshot().audition === request) {
        store.endAudition();
      }
    },
    [lookUp, store]
  );
};

// What a run is built from, its settings and prompt included: takes arriving and how the region draws (its hidden
// name) do not count.
const withoutCandidates = (region: Region | undefined) =>
  region && { ...region, hideName: undefined, segments: region.segments.map(({ id }) => ({ id })) };

/** Whether a region converts the same: takes arriving do not count, a different one accepted does. */
export const sameRegionTakes = (before: Region, after: Region | undefined) => {
  const accepted = (region: Region) => ({
    ...region,
    segments: region.segments.map(({ candidates, delivered: _delivered, ...segment }) => ({
      ...segment,
      take: candidates.find((candidate) => candidate.id === segment.acceptedCandidateId),
    })),
  });
  return after !== undefined && JSON.stringify(accepted(after)) === JSON.stringify(accepted(before));
};

/** A blocker as the Generate button and its notices say it. */
const blockerText = (t: TFunction, reason: string | null, region: Region | undefined) =>
  reason === 'needsModel' ||
  reason === 'modeUnsupported' ||
  reason === 'needsSource' ||
  reason === 'referencesWithKeyframes'
    ? t(`widgets.timeline.region.${reason}`, { mode: region ? regionMode(region) : '' })
    : (reason ?? undefined);

/**
 * Queues a region's run, every part or only `segmentId`'s, as its Generate does, one request per region at a time: the region is fitted to the model
 * first, and what stops the run on the way (a missing source or keyframe, an edit meanwhile, a refusal) is a notice.
 */
const useRegionRun = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  return useCallback(
    // One lookup per region on the timeline: its Generate and an action's automatic run cannot queue it twice.
    (regionId: string, segmentId?: string, prepend = false) =>
      runOnce(store, `run:${regionId}`, async () => {
        // The panel's prompt waits out its typing debounce in a draft: it is what runs, as with the main Invoke.
        flushWorkbenchDrafts();
        const before = store.getSnapshot().document;
        const clip = before.regions
          .filter((candidate) => candidate.id === regionId)
          .map((candidate) => extendedClip(before, candidate))[0];
        // An extension's length fits the rate and frames of its source's join, read from the gallery first.
        const media =
          clip && (await galleryItems.resolve({ kind: 'video', name: clip.source.videoName }).catch(() => null));
        if (clip && media?.kind !== 'video') {
          toaster.create({ title: t('widgets.timeline.region.sourceMissing'), type: 'error' });
          return;
        }
        // Read now, after the lookup: an edit meanwhile is what runs. Invoke from the Video panel runs this in the same
        // turn its prompt draft is flushed.
        const unfitted = store.getSnapshot().document;
        const region = unfitted.regions.find((candidate) => candidate.id === regionId);
        const view = region && regionView(port, unfitted, region, true);
        if (view && view.lost.length > 0) {
          toaster.create({
            description: lostText(t, view.lost),
            title: t('widgets.timeline.region.cannotGenerate'),
            type: 'warning',
          });
          return;
        }
        const values = view?.values.model ? (view.values as VideoValues) : null;
        if (!values || !region || !unfitted.format) {
          return;
        }
        const extension = clip && media?.kind === 'video' ? extensionOf(values, clip, media) : null;
        if (extension && 'problem' in extension) {
          toaster.create({ title: t(`widgets.timeline.region.${extension.problem}`), type: 'warning' });
          return;
        }
        // A region without settings of its own, or whose model is gone, keeps what it runs on: the panel's values, or
        // the model standing in. A region on a locked track runs on them as they are; the lock is read as it commits.
        const saveAndFit = (current: SequenceDocument): EditResult => {
          const now = current.regions.find((candidate) => candidate.id === regionId);
          const isSaved =
            current.tracks.some((track) => track.id === now?.trackId && track.locked) ||
            parseRegionSettings(now?.settings)?.model?.key === values.model.key;
          const saved = isSaved
            ? null
            : setRegionSettings(current, regionId, toRegionSettings(values), values.positivePrompt);
          if (saved && !saved.ok) {
            return saved;
          }
          return fitRegion(saved?.document ?? current, regionId, extension?.grid ?? modelGrid(values));
        };
        // Planned, not saved: a run refused below leaves the region as it was.
        const planned = saveAndFit(unfitted);
        if (!planned.ok) {
          // Refused again, with the notice saying why.
          edit(saveAndFit);
          return;
        }
        const { document } = planned;
        const fitted = document.regions.find((candidate) => candidate.id === regionId);
        if (!fitted || !document.format) {
          return;
        }
        const names = [...new Set(fitted.keyframes.map((keyframe) => keyframe.image.imageName))];
        const images = await Promise.all(names.map((name) => galleryImages.resolve(name).catch(() => null)));
        if (images.some((image) => image === null)) {
          toaster.create({ title: t('widgets.timeline.region.keyframeMissing'), type: 'error' });
          return;
        }
        const extended = extension?.run(fitted.duration, document.format.fps);
        const after = store.getSnapshot().document;
        const current = after.regions.find((candidate) => candidate.id === regionId);
        // What the run would make is read from the region before the lookup; an edit meanwhile makes it something else.
        if (
          JSON.stringify(withoutCandidates(current)) !== JSON.stringify(withoutCandidates(region)) ||
          JSON.stringify(clip && extendedClip(after, region)) !== JSON.stringify(clip)
        ) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        const byName = new Map(images.map((image) => [image!.imageName, image!]));
        const segments = segmentValues(
          values,
          fitted,
          (name) => {
            const image = byName.get(name)!;
            return { height: image.height, image_name: name, width: image.width };
          },
          extension && extended
            ? { numFrames: extended.numFrames, silent: extension.silent, source: extension.source }
            : null
        );
        const refusal = segmentsRefusal(t, port, values, segments);
        if (refusal) {
          toaster.create({ description: refusal, title: t('widgets.timeline.region.cannotGenerate'), type: 'warning' });
          return;
        }
        // Every check passed: the settings and fitted length are saved as the run goes, unless the timeline closed
        // during the lookups and its store is saved nowhere.
        if (!isTimelineSessionOpen(store) || edit(saveAndFit)) {
          return;
        }
        port.submit(
          segments
            .map((segment, index) => ({
              target: {
                ...(extension && extended ? { in: extended.in, sourceOut: extension.sourceOut } : {}),
                regionId,
                segmentId: fitted.segments[index]!.id,
                sequenceId: document.id,
              },
              values: segment,
            }))
            .filter(({ target }) => segmentId === undefined || target.segmentId === segmentId),
          prepend
        );
      }),
    [edit, port, store, t]
  );
};

/** The region's Generate: what it queues, why it cannot, and the action, which fits the region to the model first. */
export const useRegionGenerate = (regionId: string) => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const region = useTimeline(
    (state) => state.document.regions.find((candidate) => candidate.id === regionId),
    Object.is
  );
  const doc = useTimeline((state) => state.document, Object.is);
  const unavailableReason = blockerText(t, region ? blocker(t, port, doc, region) : 'needsModel', region);
  const segments = region?.segments.length ?? 1;
  const count = (region && regionValues(port, doc, region)?.batchCount) ?? 1;
  // A range picked on the region is regenerated from its own section: this says it is not.
  const isSpanned = useTimeline((state) => state.span?.itemId === regionId);
  const label = isSpanned
    ? t('widgets.timeline.region.generateWhole', { count })
    : segments > 1
      ? t('widgets.timeline.region.generateSegments', { count, segments })
      : t('widgets.timeline.region.generate', { count });

  const start = useRegionRun();
  /** Generates every part, or only `segmentId`'s; `prepend` queues ahead of other pending work (Invoke Front). */
  const run = useCallback(
    (segmentId?: string, prepend?: boolean) => start(regionId, segmentId, prepend),
    [regionId, start]
  );

  return { label, run, unavailableReason };
};

/**
 * Starts a region just made by an action (Regenerate selection, a generated transition) on its run, as its Generate
 * would; a blocker is a notice, and the region stays for the strip's Generate once it is cleared.
 */
export const useGenerateNewRegion = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const start = useRegionRun();
  return useCallback(
    /** `prepend` queues ahead of the user's other pending work (Invoke Front). */
    async (regionId: string, prepend = false) => {
      const doc = store.getSnapshot().document;
      const region = doc.regions.find((candidate) => candidate.id === regionId);
      const reason = region ? blocker(t, port, doc, region) : null;
      if (reason) {
        toaster.create({
          description: blockerText(t, reason, region),
          title: t('widgets.timeline.region.cannotGenerate'),
          type: 'warning',
        });
        return;
      }
      if (region) {
        await start(regionId, undefined, prepend);
      }
    },
    [port, start, store, t]
  );
};

/**
 * Invoke's new region (`addInvokeRegion`) for the Video panel's `values`, which it starts on; null without a format to
 * give it.
 */
const placeInvokeRegion = (doc: SequenceDocument, values: VideoValues, regionId: string, at: number) => {
  const model = doc.format
    ? { fps: doc.format.fps.num / doc.format.fps.den, height: doc.format.height, width: doc.format.width }
    : modelFormat(values);
  const place = (current: SequenceDocument) =>
    addInvokeRegion(
      current,
      regionId,
      at,
      { grid: modelGrid(values), model: model!, numFrames: values.numFrames },
      { first: values.firstFrameImage?.image_name ?? null, last: values.lastFrameImage?.image_name ?? null }
    );
  return model && withRegionSettings(values, place, () => regionId)(doc);
};

const PROBE_REGION_ID = 'invoke-probe';

/**
 * The main Invoke into the Video editor with no region selected: why it cannot run (undefined when it can), and the
 * run, which adds a region at the playhead for the Video panel's run (`addInvokeRegion`), selects it and generates
 * into it as its Generate would.
 */
export const useNewRegionInvoke = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const generate = useGenerateNewRegion();
  const doc = useTimeline((state) => state.document, Object.is);
  const values = withModel(port);
  // Judged on the region it would add; where it starts changes nothing a run checks.
  const probe = values && placeInvokeRegion(doc, values, PROBE_REGION_ID, 0);
  const region = probe?.ok ? probe.document.regions.find((candidate) => candidate.id === PROBE_REGION_ID) : undefined;
  const unavailableReason = blockerText(
    t,
    !values
      ? 'needsModel'
      : probe?.ok && region
        ? blocker(t, port, probe.document, region)
        : // No grid to start an empty sequence on; any other refusal says its own reason.
          !doc.format && !modelFormat(values)
          ? t('widgets.timeline.region.noFormat')
          : t('widgets.timeline.region.cannotGenerate'),
    region
  );
  // A session swapped or closed during the lookup holds a store nothing saves or shows. Not the claim's release: a claim
  // is also published anew when its words change, which must not drop a run already under way.
  const mounted = useRef(true);
  useMountEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  });
  const run = useCallback(
    async (prepend: boolean) => {
      const owner = captureAccountScope();
      // Read now: Invoke runs this in the same turn it flushes the panel's prompt draft.
      const fresh = withModel(port, true);
      if (!fresh) {
        return;
      }
      // The frames that become its keyframes are read, and the run checked at their sizes, before the region is added,
      // so a refusal leaves the timeline as it was.
      const names = [fresh.firstFrameImage?.image_name, fresh.lastFrameImage?.image_name].filter(
        (name): name is string => name !== undefined
      );
      const images = await Promise.all(names.map((name) => galleryImages.resolve(name).catch(() => null)));
      if (!isAccountScopeCurrent(owner) || !mounted.current) {
        return;
      }
      if (images.some((image) => image === null)) {
        toaster.create({ title: t('widgets.timeline.region.keyframeMissing'), type: 'error' });
        return;
      }
      const byName = new Map(images.map((image) => [image!.imageName, image!]));
      const regionId = createItemId('region');
      const { document, playhead } = store.getSnapshot();
      const placed = placeInvokeRegion(document, fresh, regionId, playhead);
      const made = placed?.ok ? placed.document.regions.find((candidate) => candidate.id === regionId) : undefined;
      if (!placed?.ok || !made) {
        return;
      }
      const reason =
        blocker(t, port, placed.document, made) ??
        segmentValues(
          fresh,
          made,
          (name) => {
            const image = byName.get(name)!;
            return { height: image.height, image_name: name, width: image.width };
          },
          null
        ).flatMap((segment) => port.validate(segment))[0];
      if (reason) {
        toaster.create({
          description: blockerText(t, reason, made),
          title: t('widgets.timeline.region.cannotGenerate'),
          type: 'warning',
        });
        return;
      }
      if (edit((current) => placeInvokeRegion(current, fresh, regionId, playhead) ?? placed)) {
        return;
      }
      store.select(regionId);
      await generate(regionId, prepend);
    },
    [edit, generate, port, store, t]
  );
  return { run, unavailableReason };
};

/**
 * Generate soundtrack on a video clip: why it cannot (null when it can), and the action, which gives the clip a
 * soundtrack segment and queues the panel's batch for it; its takes then stage as a region's do.
 */
export const useSoundtrackGenerate = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const blocker = useCallback(
    (doc: SequenceDocument, clip: Clip): string | null => {
      const track = doc.tracks.find((candidate) => candidate.id === clip.trackId);
      if (track?.locked) {
        return t('widgets.timeline.notices.locked', { track: track.name });
      }
      const values = withModel(port);
      if (!values) {
        return t('widgets.timeline.region.needsModel');
      }
      if (!isVideoModeSupported(getEffectiveVideoModel(values.model, values), 'video-to-audio')) {
        return t('widgets.timeline.clipMenu.soundtrackNoModel');
      }
      // The model's own refusal, such as a clip too short or too long for one run.
      return port.validate(soundtrackValues(values, clip, stubMedia(doc, clip)))[0] ?? null;
    },
    [port, t]
  );
  // shortcut: runs for a clip deleted meanwhile are not cancelled; their results find no segment and are dropped.
  const run = useCallback(
    (clipId: string) =>
      runOnce(store, `soundtrack:${clipId}`, async () => {
        const owner = captureAccountScope();
        // The panel as it was at the click, as a region's Generate takes it.
        const values = withModel(port, true);
        const clip = store.getSnapshot().document.clips.find((candidate) => candidate.id === clipId);
        if (!values || !clip || blocker(store.getSnapshot().document, clip)) {
          return;
        }
        const media = await galleryItems.resolve({ kind: 'video', name: clip.source.videoName }).catch(() => null);
        if (!isAccountScopeCurrent(owner)) {
          return;
        }
        if (media?.kind !== 'video') {
          toaster.create({ title: t('widgets.timeline.region.sourceMissing'), type: 'error' });
          return;
        }
        // The trim is in frames of the clip's media; a guessed rate would condition on other frames.
        if (!media.fps) {
          toaster.create({ title: t('widgets.timeline.region.sourceFpsUnknown'), type: 'error' });
          return;
        }
        const now = store.getSnapshot().document.clips.find((candidate) => candidate.id === clipId);
        const asRun = (shown: Clip | undefined) => shown && JSON.stringify({ ...shown, soundtrack: undefined });
        if (asRun(now) !== asRun(clip)) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        const segment = soundtrackValues(values, clip, media);
        const refusal = port.validate(segment)[0];
        if (refusal) {
          toaster.create({ description: refusal, title: t('widgets.timeline.region.cannotGenerate'), type: 'warning' });
          return;
        }
        if (!isTimelineSessionOpen(store) || edit((doc) => addSoundtrack(doc, clipId))) {
          return;
        }
        store.select(clipId);
        const { document } = store.getSnapshot();
        const segmentId = document.clips.find((candidate) => candidate.id === clipId)?.soundtrack?.id;
        if (segmentId) {
          port.submit([
            {
              target: {
                regionId: clipId,
                segmentId,
                sequenceId: document.id,
                sourceIn: clip.source.in,
                sourceOut: clip.source.out,
              },
              values: segment,
            },
          ]);
        }
      }),
    [blocker, edit, port, store, t]
  );
  return { blocker, run };
};
