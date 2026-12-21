import type { Clip, SequenceDocument } from '@features/sequence/core/document';
import type { TimelineSpan } from '@features/sequence/core/timelineStore';

import { galleryItems, galleryTransfers } from '@features/gallery';
import { clipEnd } from '@features/sequence/core/document';
import {
  addRegion,
  createFreeRegion,
  regenerateSpan,
  regenerateSpanProblem,
  roomAt,
} from '@features/sequence/core/edits';
import { modelSpanTicks } from '@features/sequence/core/regions';
import { snapToFrame, TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { frameTicks } from '@features/sequence/core/timelineGesture';
import { createItemId } from '@platform/browser/randomUuid';
import { type AccountScope, captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { toaster } from '@platform/ui/toaster';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import { grabVideoFrames } from './grabVideoFrame';
import { modelFormat, modelGrid, useOneAtATime } from './regionGeneration';
import { useSequenceGeneration } from './SequenceProjectContext';
import { useTimelineEdit, useTimelineStore } from './TimelineContext';

const DEFAULT_REGION_TICKS = 5 * TICKS_PER_SECOND;

/** What a new region gives `addRegion`: the sequence's format, else the Video panel model's; null without either. */
const useRegionFormat = () => {
  const port = useSequenceGeneration();
  return useCallback(
    (doc: SequenceDocument) => {
      if (doc.format) {
        return { fps: doc.format.fps.num / doc.format.fps.den, height: doc.format.height, width: doc.format.width };
      }
      const values = port.videoValues;
      return values?.model ? modelFormat({ ...values, model: values.model }) : null;
    },
    [port]
  );
};

/** The frames of a video at source times `ticks`, kept in the gallery as intermediate images; null for each that fails. */
const keepFrames = async (
  videoName: string,
  ticks: readonly number[],
  owner: AccountScope
): Promise<(string | null)[]> => {
  const video = await galleryItems.resolve({ kind: 'video', name: videoName }).catch(() => null);
  const frames =
    video?.kind === 'video'
      ? await grabVideoFrames(
          video.fullUrl,
          ticks.map((at) => at / TICKS_PER_SECOND)
        )
      : ticks.map(() => null);
  return Promise.all(
    frames.map(async (frame) => {
      const uploaded = frame
        ? await galleryTransfers
            .upload(new File([frame], `${videoName}-frame.png`, { type: 'image/png' }), 'none', {
              isIntermediate: true,
              signal: owner.signal,
            })
            .catch(() => null)
        : null;
      return uploaded?.imageName ?? null;
    })
  );
};

/** Whether `clip` is still in the document exactly as it was when a grab for it began. */
const isUnchanged = (doc: SequenceDocument, clip: Clip) =>
  JSON.stringify(doc.clips.find((candidate) => candidate.id === clip.id)) === JSON.stringify(clip);

/** Adds a region of up to 5 s at `at` on a video track, cut short by whatever follows it there. */
export const useNewRegion = () => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const formatOf = useRegionFormat();
  return useCallback(
    (trackId: string, at: number) => {
      const doc = store.getSnapshot().document;
      const format = formatOf(doc);
      if (!format) {
        toaster.create({ title: t('widgets.timeline.region.needsModel'), type: 'warning' });
        return;
      }
      const start = doc.format ? snapToFrame(at, doc.format.fps) : at;
      const length = Math.min(DEFAULT_REGION_TICKS, roomAt(doc, trackId, start));
      if (length < frameTicks(doc)) {
        toaster.create({ title: t('widgets.timeline.region.noRoom'), type: 'warning' });
        return;
      }
      const region = createFreeRegion(trackId, start, length);
      if (!edit((current) => addRegion(current, region, format))) {
        store.select(region.id);
      }
    },
    [edit, formatOf, store, t]
  );
};

/** A region right after a video clip, starting from the clip's last frame (grabbed here and kept in the gallery). */
export const useGenerateAfterClip = () => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const formatOf = useRegionFormat();
  const once = useOneAtATime();
  return useCallback(
    (clip: Clip) =>
      once(async () => {
        const owner = captureAccountScope();
        const doc = store.getSnapshot().document;
        const start = clip.start + clip.source.out - clip.source.in;
        const length = Math.min(DEFAULT_REGION_TICKS, roomAt(doc, clip.trackId, start));
        const format = formatOf(doc);
        if (!format || length < frameTicks(doc)) {
          return;
        }
        const { videoName } = clip.source;
        // Mid-frame, so the seek cannot land on the frame before.
        const [imageName] = await keepFrames(videoName, [clip.source.out - frameTicks(doc) / 2], owner);
        if (!isAccountScopeCurrent(owner)) {
          return;
        }
        if (!imageName) {
          toaster.create({ title: t('widgets.timeline.region.grabFailed'), type: 'error' });
          return;
        }
        if (!isUnchanged(store.getSnapshot().document, clip)) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        const region = createFreeRegion(clip.trackId, start, length, [
          {
            at: 0,
            id: createItemId('keyframe'),
            image: { imageName },
            link: { clipId: clip.id, edge: 'last', sourceAt: clip.source.out, videoName },
            sourceChanged: false,
          },
        ]);
        if (!edit((current) => addRegion(current, region, format))) {
          store.select(region.id);
        }
      }),
    [edit, formatOf, once, store, t]
  );
};

/**
 * Regenerate selection: where the span would end (its length fitted to a run the Video panel model makes, when it has
 * one), or why it cannot be regenerated; and the action, which grabs the frames on either side before the cut.
 */
export const useRegenerateSpan = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const plan = useCallback(
    (doc: SequenceDocument, span: TimelineSpan): { end: number } | { reason: string } => {
      const clip = doc.clips.find((candidate) => candidate.id === span.clipId);
      const problem = regenerateSpanProblem(doc, span.clipId, span.start, span.end);
      if (problem || !clip || !doc.format) {
        const track = doc.tracks.find((candidate) => candidate.id === clip?.trackId)?.name ?? '';
        return {
          reason:
            problem === 'locked'
              ? t('widgets.timeline.notices.locked', { track })
              : t(`widgets.timeline.span.${problem ?? 'edge'}`),
        };
      }
      const values = port.videoValues;
      if (!values?.model) {
        return { end: span.end };
      }
      const grid = modelGrid({ ...values, model: values.model });
      // Short of a frame of the clip after it, and of any transition out of the clip.
      const leaving = doc.transitions.find((transition) => transition.fromClipId === clip.id)?.duration ?? 0;
      const room = clipEnd(clip) - Math.max(frameTicks(doc), leaving) - span.start;
      const ticks = modelSpanTicks(span.end - span.start, room, grid, doc.format.fps);
      return ticks === null ? { reason: t('widgets.timeline.span.noFit') } : { end: span.start + ticks };
    },
    [port, t]
  );
  const once = useOneAtATime();
  const run = useCallback(
    (span: TimelineSpan) =>
      once(async () => {
        const owner = captureAccountScope();
        const doc = store.getSnapshot().document;
        const planned = plan(doc, span);
        const clip = doc.clips.find((candidate) => candidate.id === span.clipId);
        if (!clip || !('end' in planned)) {
          return;
        }
        const half = frameTicks(doc) / 2;
        const source = (at: number) => clip.source.in + at - clip.start;
        const [before, after] = await keepFrames(
          clip.source.videoName,
          [source(span.start) - half, source(planned.end) + half],
          owner
        );
        if (!isAccountScopeCurrent(owner)) {
          return;
        }
        if (!before || !after) {
          toaster.create({ title: t('widgets.timeline.region.grabFailed'), type: 'error' });
          return;
        }
        // The cut lands at offsets into the clip as it was; a clip moved or trimmed meanwhile would be cut elsewhere.
        if (!isUnchanged(store.getSnapshot().document, clip)) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        if (!edit((current) => regenerateSpan(current, clip.id, span.start, planned.end, { after, before }))) {
          const region = store
            .getSnapshot()
            .document.regions.find((candidate) => candidate.trackId === clip.trackId && candidate.start === span.start);
          store.setSpan(null);
          store.select(region?.id ?? null);
        }
      }),
    [edit, once, plan, store, t]
  );
  return { plan, run };
};
