import type { Region, SequenceDocument } from '@features/sequence/core/document';
import type { EditResult } from '@features/sequence/core/edits';
import type { ModelFrameGrid } from '@features/sequence/core/regions';
import type { VideoWidgetValues } from '@features/video';

import { galleryImages } from '@features/gallery';
import { fitRegion } from '@features/sequence/core/edits';
import { regionMode, segmentBounds, segmentFrameCounts } from '@features/sequence/core/regions';
import {
  getEffectiveVideoModel,
  getVideoDimensions,
  getVideoModelPolicy,
  isVideoModeSupported,
  snapVideoNumFrames,
} from '@features/video';
import { toaster } from '@platform/ui/toaster';
import { useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { SequenceGenerationPort } from './SequenceProjectContext';

import { useSequenceGeneration, useSequenceRuns } from './SequenceProjectContext';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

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

/**
 * The Video panel values for each segment: the region's prompt (empty keeps the panel's), its frames at the segment's
 * ends, and its length; the panel's other conditioning is dropped so the region's keyframes decide the mode.
 */
const segmentValues = (
  values: VideoWidgetValues & { model: VideoModel },
  region: Region,
  imageOf: (imageName: string) => FrameImage
): VideoWidgetValues[] => {
  const grid = modelGrid(values);
  const bounds = segmentBounds(region);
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
    numFrames,
    positivePrompt: region.prompt.trim() || values.positivePrompt,
    references: [],
    sourceVideo: null,
  }));
};

const withModel = (port: SequenceGenerationPort) => {
  const values = port.videoValues;
  return values?.model ? (values as VideoWidgetValues & { model: VideoModel }) : null;
};

/** Why a region cannot generate now; null when it can. Keyframe sizes stand in as the sequence's until submit. */
const blocker = (port: SequenceGenerationPort, doc: SequenceDocument, region: Region): string | null => {
  const values = withModel(port);
  if (!values) {
    return 'needsModel';
  }
  if (!isVideoModeSupported(getEffectiveVideoModel(values.model, values), regionMode(region))) {
    return 'modeUnsupported';
  }
  const size = doc.format ?? { height: 0, width: 0 };
  const reasons = segmentValues(values, region, (image_name) => ({
    height: size.height,
    image_name,
    width: size.width,
  })).flatMap((segment) => port.validate(segment));
  return reasons[0] ?? null;
};

/** Runs an edit that removes a region; once it is gone, quietly stops its runs still queued, as Accept does. */
export const useRegionRemovingEdit = () => {
  const edit = useTimelineEdit();
  const store = useTimelineStore();
  const port = useSequenceRuns();
  return useCallback(
    (regionId: string, command: (document: SequenceDocument) => EditResult) => {
      const segmentIds = new Set(
        store
          .getSnapshot()
          .document.regions.find((region) => region.id === regionId)
          ?.segments.map((segment) => segment.id)
      );
      const error = edit(command);
      const runs = port.pending.filter((item) => segmentIds.has(item.segmentId)).map((item) => item.queueItemId);
      if (!store.getSnapshot().document.regions.some((region) => region.id === regionId) && runs.length > 0) {
        port.cancel(runs, true);
      }
      return error;
    },
    [edit, port, store]
  );
};

/** Runs one task at a time: a second request while frames or images are read does nothing. */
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

// What a run is built from: takes arriving and how the region draws (its hidden name) do not count.
const withoutCandidates = (region: Region | undefined) =>
  region && { ...region, hideName: undefined, segments: region.segments.map(({ id }) => id) };

/** The region's Generate: what it queues, why it cannot, and the action, which fits the region to the model first. */
export const useRegionGenerate = (regionId: string) => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const region = useTimeline(
    (state) => state.document.regions.find((candidate) => candidate.id === regionId),
    Object.is
  );
  const doc = useTimeline((state) => state.document, Object.is);
  const reason = region ? blocker(port, doc, region) : 'needsModel';
  const unavailableReason =
    reason === 'needsModel' || reason === 'modeUnsupported'
      ? t(`widgets.timeline.region.${reason}`, { mode: region ? regionMode(region) : '' })
      : (reason ?? undefined);
  const segments = region?.segments.length ?? 1;
  const count = port.videoValues?.batchCount ?? 1;
  const label =
    segments > 1
      ? t('widgets.timeline.region.generateSegments', { count, segments })
      : t('widgets.timeline.region.generate', { count });

  const once = useOneAtATime();
  const run = useCallback(
    () =>
      once(async () => {
        const values = withModel(port);
        if (!values || edit((current) => fitRegion(current, regionId, modelGrid(values)))) {
          return;
        }
        const { document } = store.getSnapshot();
        const fitted = document.regions.find((candidate) => candidate.id === regionId);
        if (!fitted) {
          return;
        }
        const names = [...new Set(fitted.keyframes.map((keyframe) => keyframe.image.imageName))];
        const images = await Promise.all(names.map((name) => galleryImages.resolve(name).catch(() => null)));
        if (images.some((image) => image === null)) {
          toaster.create({ title: t('widgets.timeline.region.keyframeMissing'), type: 'error' });
          return;
        }
        const current = store.getSnapshot().document.regions.find((candidate) => candidate.id === regionId);
        // What the run would make is read from the region before the lookup; an edit meanwhile makes it something else.
        if (JSON.stringify(withoutCandidates(current)) !== JSON.stringify(withoutCandidates(fitted))) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        const byName = new Map(images.map((image) => [image!.imageName, image!]));
        const segments = segmentValues(values, fitted, (name) => {
          const image = byName.get(name)!;
          return { height: image.height, image_name: name, width: image.width };
        });
        const refusal = segments.flatMap((segment) => port.validate(segment))[0];
        if (refusal) {
          toaster.create({ description: refusal, title: t('widgets.timeline.region.cannotGenerate'), type: 'warning' });
          return;
        }
        port.submit(
          segments.map((segment, index) => ({
            target: { regionId, segmentId: fitted.segments[index]!.id, sequenceId: document.id },
            values: segment,
          }))
        );
      }),
    [edit, once, port, regionId, store, t]
  );

  return { label, run, unavailableReason };
};
