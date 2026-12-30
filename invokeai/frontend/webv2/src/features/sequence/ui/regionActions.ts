import type { Clip, Keyframe, SequenceDocument } from '@features/sequence/core/document';
import type { TimelineSpan } from '@features/sequence/core/timelineStore';

import { galleryItems, galleryTransfers } from '@features/gallery';
import { clipEnd, isBlending } from '@features/sequence/core/document';
import {
  addGeneratedTransition,
  addRegion,
  createFreeRegion,
  extendClip,
  generateTransition,
  linkedSourceTime,
  regenerateSpan,
  regenerateSpanProblem,
  roomAt,
  spanOnClips,
  updateKeyframeFromSource,
} from '@features/sequence/core/edits';
import { acceptedSegments, modelSpanTicks } from '@features/sequence/core/regions';
import { snapToFrame, TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { frameTicks, spanItem } from '@features/sequence/core/timelineGesture';
import { getEffectiveVideoModel, getVideoPlaybackFps, isVideoModeSupported } from '@features/video';
import { createItemId } from '@platform/browser/randomUuid';
import { type AccountScope, captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { toaster } from '@platform/ui/toaster';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import { grabVideoFrames } from './grabVideoFrame';
import {
  extendsByReference,
  extensionOf,
  modelFormat,
  modelGrid,
  regionLoss,
  regionValues,
  sameRegionTakes,
  useGenerateNewRegion,
  useOneAtATime,
  useRegionRemovingEdit,
  useTimelineOnce,
  withRegionFit,
  withRegionSettings,
} from './regionGeneration';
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
  const port = useSequenceGeneration();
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
      const add = (current: SequenceDocument) => addRegion(current, region, format);
      if (!edit(withRegionSettings(port.readVideoValues(), add, () => region.id))) {
        store.select(region.id);
      }
    },
    [edit, formatOf, port, store, t]
  );
};

/** A region right after a video clip, starting from the clip's last frame (grabbed here and kept in the gallery). */
export const useGenerateAfterClip = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const formatOf = useRegionFormat();
  const once = useTimelineOnce();
  return useCallback(
    (clip: Clip) =>
      once(`after:${clip.id}`, async () => {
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
        const region = {
          ...createFreeRegion(clip.trackId, start, length, [
            {
              at: 0,
              id: createItemId('keyframe'),
              image: { imageName },
              link: { clipId: clip.id, edge: 'last' as const, sourceAt: clip.source.out, videoName },
              sourceChanged: false,
            },
          ]),
          attach: { clipId: clip.id, edge: 'end' as const },
        };
        const add = (current: SequenceDocument) => addRegion(current, region, format);
        if (!edit(withRegionSettings(port.readVideoValues(), add, () => region.id))) {
          store.select(region.id);
        }
      }),
    [edit, formatOf, once, port, store, t]
  );
};

/**
 * Extend: an extend region after a video clip, continuing it from its out point, as long as the Video panel model's
 * run (cut to the room after the clip); or why it cannot.
 */
export const useExtendClip = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const plan = useCallback(
    (doc: SequenceDocument, clip: Clip): { length: number } | { reason: string } => {
      const track = doc.tracks.find((candidate) => candidate.id === clip.trackId);
      if (track?.locked) {
        return { reason: t('widgets.timeline.notices.locked', { track: track.name }) };
      }
      const values = port.videoValues;
      if (!values?.model) {
        return { reason: t('widgets.timeline.region.needsModel') };
      }
      if (
        !isVideoModeSupported(getEffectiveVideoModel(values.model, values), 'extend') &&
        !extendsByReference({ ...values, model: values.model })
      ) {
        return { reason: t('widgets.timeline.clipMenu.extendNoModel') };
      }
      const grid = modelGrid({ ...values, model: values.model });
      const room = roomAt(doc, clip.trackId, clipEnd(clip));
      const length =
        doc.format && modelSpanTicks((values.numFrames / grid.fps) * TICKS_PER_SECOND, room, grid, doc.format.fps);
      return length ? { length } : { reason: t('widgets.timeline.clipMenu.generateAfterNoRoom') };
    },
    [port, t]
  );
  const once = useTimelineOnce();
  const run = useCallback(
    (clip: Clip) =>
      once(`extend:${clip.id}`, async () => {
        const owner = captureAccountScope();
        // The run reads the clip's media; say now, not at Generate, when the gallery no longer has it.
        const media = await galleryItems.resolve({ kind: 'video', name: clip.source.videoName }).catch(() => null);
        if (!isAccountScopeCurrent(owner)) {
          return;
        }
        if (media?.kind !== 'video') {
          toaster.create({ title: t('widgets.timeline.region.sourceMissing'), type: 'error' });
          return;
        }
        const doc = store.getSnapshot().document;
        const values = port.videoValues;
        if (!('length' in plan(doc, clip)) || !values?.model || !doc.format) {
          return;
        }
        // As long as the run's new frames: the panel's frames less those the join spends on the source.
        const extension = extensionOf({ ...values, model: values.model }, clip, media);
        if ('problem' in extension) {
          toaster.create({ title: t(`widgets.timeline.region.${extension.problem}`), type: 'warning' });
          return;
        }
        const { grid } = extension;
        const length = modelSpanTicks(
          (values.numFrames / getVideoPlaybackFps(values.model, { ...values, sourceVideo: extension.source })) *
            TICKS_PER_SECOND,
          roomAt(doc, clip.trackId, clipEnd(clip)),
          grid,
          doc.format.fps
        );
        if (!length) {
          return;
        }
        const extensionId = (latest: SequenceDocument) =>
          latest.regions.find((candidate) => candidate.kind === 'extend' && candidate.attach?.clipId === clip.id)?.id;
        const extend = (current: SequenceDocument) => extendClip(current, clip.id, length);
        if (edit(withRegionSettings(port.readVideoValues(), extend, extensionId))) {
          return;
        }
        store.select(extensionId(store.getSnapshot().document) ?? null);
      }),
    [edit, once, plan, port, store, t]
  );
  return { plan, run };
};

/** A transition to open into a bridge: an existing blend's id, or a clip to add one after (`addGeneratedTransition`). */
export type BridgeTarget = { clipId: string } | { transitionId: string };

const bridgeEdit = (target: BridgeTarget, images: { before: string; after: string }) => (doc: SequenceDocument) =>
  'clipId' in target
    ? addGeneratedTransition(doc, target.clipId, images)
    : generateTransition(doc, target.transitionId, images);

const transitionOf = (doc: SequenceDocument, target: BridgeTarget) =>
  doc.transitions.find((candidate) =>
    'clipId' in target ? candidate.fromClipId === target.clipId : candidate.id === target.transitionId
  );

/** The clips either side of the bridge: those of the blend, or the clip and the one starting where it ends. */
const bridgeClips = (doc: SequenceDocument, target: BridgeTarget) => {
  if ('transitionId' in target) {
    const transition = transitionOf(doc, target);
    return {
      from: doc.clips.find((clip) => clip.id === transition?.fromClipId),
      to: doc.clips.find((clip) => clip.id === transition?.toClipId),
    };
  }
  const from = doc.clips.find((clip) => clip.id === target.clipId);
  return { from, to: from && doc.clips.find((clip) => clip.trackId === from.trackId && clip.start === clipEnd(from)) };
};

/**
 * Generate on a transition, or on a clip's Add transition: why the bridge cannot open (null when it can), and the
 * action, which grabs the frames either side of the blend first and then starts the bridge's run.
 */
export const useGenerateTransition = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const blocker = useCallback(
    (doc: SequenceDocument, target: BridgeTarget): string | null => {
      const result = bridgeEdit(target, { after: 'after.png', before: 'before.png' })(doc);
      if (result.ok) {
        return null;
      }
      const track = doc.tracks.find(
        (candidate) => result.error.code === 'locked' && candidate.id === result.error.trackId
      );
      return track
        ? t('widgets.timeline.notices.locked', { track: track.name })
        : t('widgets.timeline.transitionMenu.generateNoRoom');
    },
    [t]
  );
  const once = useTimelineOnce();
  const generate = useGenerateNewRegion();
  const run = useCallback(
    (target: BridgeTarget) => {
      const { from, to } = bridgeClips(store.getSnapshot().document, target);
      // Keyed by the earlier clip: from its menu or its blend's, one bridge after it at a time.
      return once(`bridge:${from?.id}`, async () => {
        const owner = captureAccountScope();
        const doc = store.getSnapshot().document;
        if (!from || !to || blocker(doc, target)) {
          return;
        }
        const half = frameTicks(doc) / 2;
        const [[before], [after]] = await Promise.all([
          keepFrames(from.source.videoName, [from.source.out - half], owner),
          keepFrames(to.source.videoName, [to.source.in + half], owner),
        ]);
        if (!isAccountScopeCurrent(owner)) {
          return;
        }
        if (!before || !after) {
          toaster.create({ title: t('widgets.timeline.region.grabFailed'), type: 'error' });
          return;
        }
        const now = store.getSnapshot().document;
        if (!isUnchanged(now, from) || !isUnchanged(now, to)) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        if (
          edit(
            withRegionFit(
              port.readVideoValues(),
              bridgeEdit(target, { after, before }),
              (made) => transitionOf(made, target)?.regionId ?? undefined
            )
          )
        ) {
          return;
        }
        const regionId = transitionOf(store.getSnapshot().document, target)?.regionId ?? null;
        store.select(regionId);
        if (regionId) {
          await generate(regionId);
        }
      });
    },
    [blocker, edit, generate, once, port, store, t]
  );
  return { blocker, run };
};

/** Update from source: the frame a keyframe's link points at now, grabbed and kept, becomes its image. */
export const useUpdateKeyframeFromSource = () => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const once = useOneAtATime();
  return useCallback(
    (regionId: string, keyframe: Keyframe) =>
      once(async () => {
        const owner = captureAccountScope();
        const doc = store.getSnapshot().document;
        const { link } = keyframe;
        const clip = doc.clips.find((candidate) => candidate.id === link?.clipId);
        const at = link && linkedSourceTime(link, clip);
        if (!link || !clip || at === null) {
          return;
        }
        // Mid-frame, inside the clip: an out point is the end of its last frame.
        const half = frameTicks(doc) / 2;
        const [imageName] = await keepFrames(
          clip.source.videoName,
          [link.edge === 'last' ? at - half : at + half],
          owner
        );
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
        edit((current) => updateKeyframeFromSource(current, regionId, keyframe.id, imageName));
      }),
    [edit, once, store, t]
  );
};

/**
 * Regenerate selection: where the span would end (its length fitted to a run its model makes, when it has one), or why it cannot be regenerated; and the action, which grabs the frames on either side before the cut and then starts the new region's run.
 */
export const useRegenerateSpan = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const plan = useCallback(
    (
      given: SequenceDocument,
      span: TimelineSpan,
      mediaTicks: Readonly<Record<string, number>>
    ): { end: number } | { reason: string } => {
      const on = spanOnClips(given, span, mediaTicks);
      if ('problem' in on) {
        const track = given.tracks.find((candidate) => candidate.id === spanItem(given, span.itemId)?.trackId);
        return {
          reason:
            on.problem === 'locked'
              ? t('widgets.timeline.notices.locked', { track: track?.name ?? '' })
              : on.problem === 'needsTakes'
                ? t('widgets.timeline.region.convertNeedsTakes')
                : t('widgets.timeline.span.noTake'),
        };
      }
      const doc = on.document;
      const clip = doc.clips.find((candidate) => candidate.id === on.clipId);
      const problem = regenerateSpanProblem(doc, on.clipId, span.start, span.end);
      if (problem || !clip || !doc.format) {
        const track = doc.tracks.find((candidate) => candidate.id === clip?.trackId)?.name ?? '';
        return {
          reason:
            problem === 'locked'
              ? t('widgets.timeline.notices.locked', { track })
              : t(`widgets.timeline.span.${problem ?? 'edge'}`),
        };
      }
      // The new region runs on the settings of the region the span is on, else on the Video panel's.
      const source = given.regions.find((candidate) => candidate.id === span.itemId);
      const loss = source && regionLoss(t, port, given, source);
      if (loss) {
        return { reason: loss };
      }
      const values = source ? regionValues(port, given, source) : port.videoValues;
      if (!values?.model) {
        return { end: span.end };
      }
      const grid = modelGrid({ ...values, model: values.model });
      // Short of a frame of the clip after it, and of any transition out of the clip.
      const out = doc.transitions.find((transition) => transition.fromClipId === clip.id);
      // A generated transition's clips do not overlap.
      const leaving = out && isBlending(out) ? out.duration : 0;
      const room = clipEnd(clip) - Math.max(frameTicks(doc), leaving) - span.start;
      const ticks = modelSpanTicks(span.end - span.start, room, grid, doc.format.fps);
      return ticks === null ? { reason: t('widgets.timeline.span.noFit') } : { end: span.start + ticks };
    },
    [port, t]
  );
  const once = useOneAtATime();
  const generate = useGenerateNewRegion();
  const removingEdit = useRegionRemovingEdit();
  const run = useCallback(
    (span: TimelineSpan) =>
      once(async () => {
        const owner = captureAccountScope();
        const start = store.getSnapshot().document;
        const region = start.regions.find((candidate) => candidate.id === span.itemId);
        // A region's takes become clips as long as their videos play, so those lengths are read first.
        const known = store.getSnapshot().mediaTicks;
        const missing = (region ? acceptedSegments(region) : [])
          .map((segment) => segment.videoName)
          .filter((name) => !Object.hasOwn(known, name));
        const items = await Promise.all(
          missing.map((name) => galleryItems.resolve({ kind: 'video', name }).catch(() => null))
        );
        if (!isAccountScopeCurrent(owner)) {
          return;
        }
        for (const [index, item] of items.entries()) {
          if (item?.kind !== 'video') {
            toaster.create({ title: t('widgets.timeline.region.convertTakeMissing'), type: 'error' });
            return;
          }
          store.rememberMedia(missing[index]!, Math.round(item.durationSeconds * TICKS_PER_SECOND));
        }
        const { document: current, mediaTicks } = store.getSnapshot();
        const planned = plan(current, span, mediaTicks);
        const on = spanOnClips(current, span, mediaTicks);
        if ('problem' in on || !('end' in planned)) {
          return;
        }
        const doc = on.document;
        const clip = doc.clips.find((candidate) => candidate.id === on.clipId)!;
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
        const now = store.getSnapshot().document;
        const unchanged = region
          ? sameRegionTakes(
              region,
              now.regions.find((candidate) => candidate.id === region.id)
            )
          : isUnchanged(now, clip);
        if (!unchanged) {
          toaster.create({ title: t('widgets.timeline.region.changedDuringGrab'), type: 'warning' });
          return;
        }
        const regenerated = (latest: SequenceDocument) =>
          latest.regions.find((candidate) => candidate.trackId === clip.trackId && candidate.start === span.start)?.id;
        const uncut = (latest: SequenceDocument) => {
          // Conversion makes new clip ids each time: the clip is found again in the latest document's conversion.
          const fresh = spanOnClips(latest, span, mediaTicks);
          return 'problem' in fresh
            ? regenerateSpan(latest, span.itemId, span.start, planned.end, { after, before })
            : regenerateSpan(fresh.document, fresh.clipId, span.start, planned.end, { after, before });
        };
        // The new region starts on the settings and prompt of the region it was cut from, else on the Video panel's.
        const latest = region && now.regions.find((candidate) => candidate.id === region.id);
        // The panel's model, which stands in for a missing one, can have changed since the plan.
        const loss = latest && regionLoss(t, port, now, latest, true);
        if (loss) {
          toaster.create({ description: loss, title: t('widgets.timeline.region.cannotGenerate'), type: 'warning' });
          return;
        }
        const values = latest ? regionValues(port, now, latest, true) : port.readVideoValues();
        const cut = withRegionFit(values, uncut, regenerated);
        if (!(region ? removingEdit(cut) : edit(cut))) {
          const regionId = regenerated(store.getSnapshot().document);
          store.setSpan(null);
          store.select(regionId ?? null);
          if (regionId) {
            await generate(regionId);
          }
        }
      }),
    [edit, generate, once, plan, port, removingEdit, store, t]
  );
  return { plan, run };
};
