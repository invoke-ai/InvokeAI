import type { VideoConditioningRole } from '@features/video';
import type { SocketHub } from '@platform/transport/socketHub';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { getProjectWidgetValues } from '@workbench/widgetState';

import type { PlaceableVideo } from './index';
import type { PendingRecallEvent, RecallApplyContext, RecallRevealContext, RecallRuntime } from './recallEventRuntime';

// Through the package entry, not the modules: the gallery's actions share them, and importing them directly from this
// lazy runtime would split them out of the image-actions chunk into one more request on every editor route.
import {
  appendReferenceVideo,
  applyVideoRecallMetadata,
  findRecalledVideoModel,
  getCurrentVideoValues,
  placeConditioningClip,
  placeInitialVideo,
  placeVideoImage,
} from './index';
import { bringRecallWidgetToFront, createRecallEventRuntime, submitRecallInvocation } from './recallEventRuntime';

/** The `video` of a `video_recall_requested` event: a gallery video, as the backend describes it. */
interface VideoRecallEventVideo {
  duration: number;
  fps: number | null;
  height: number;
  media_origin: string | null;
  video_name: string;
  width: number;
}

/** The `image` of a `video_recall_requested` event: a gallery image, as the backend describes it. */
interface VideoRecallEventImage {
  height: number;
  image_name: string;
  width: number;
}

/** Wire payload of the backend's `video_recall_requested` socket event (`POST /api/v1/recall/video`). */
export type VideoRecallRequestedEvent = { user_id: string } & (
  | {
      action: 'parameters';
      /** Queue a generation after applying, under this local queue item id. */
      invoke_id?: string | null;
      mode: 'recall' | 'remix';
      /** Resolved fields keyed like the video metadata record. */
      parameters: Record<string, unknown>;
      strict: boolean;
    }
  | { action: 'initial_video' | 'reference_video'; video: VideoRecallEventVideo }
  | { action: 'conditioning_video'; conditioning_role: VideoConditioningRole; video: VideoRecallEventVideo }
  | { action: 'image'; append: boolean; image: VideoRecallEventImage }
);

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isPositiveNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0;

const isEventVideo = (value: unknown): value is VideoRecallEventVideo =>
  isRecord(value) &&
  typeof value.video_name === 'string' &&
  isPositiveNumber(value.width) &&
  isPositiveNumber(value.height) &&
  typeof value.duration === 'number' &&
  Number.isFinite(value.duration) &&
  value.duration >= 0 &&
  (value.fps === null || isPositiveNumber(value.fps)) &&
  (value.media_origin === null || typeof value.media_origin === 'string');

const isEventImage = (value: unknown): value is VideoRecallEventImage =>
  isRecord(value) &&
  typeof value.image_name === 'string' &&
  isPositiveNumber(value.width) &&
  isPositiveNumber(value.height);

export const isVideoRecallRequestedEvent = (payload: unknown): payload is VideoRecallRequestedEvent => {
  if (!isRecord(payload) || typeof payload.user_id !== 'string') {
    return false;
  }
  if (payload.action === 'parameters') {
    return (
      (payload.mode === 'recall' || payload.mode === 'remix') &&
      typeof payload.strict === 'boolean' &&
      isRecord(payload.parameters)
    );
  }

  if (payload.action === 'image') {
    return typeof payload.append === 'boolean' && isEventImage(payload.image);
  }

  if (payload.action === 'conditioning_video') {
    return (
      (payload.conditioning_role === 'audio' || payload.conditioning_role === 'video') && isEventVideo(payload.video)
    );
  }

  return (payload.action === 'initial_video' || payload.action === 'reference_video') && isEventVideo(payload.video);
};

const toPlaceableVideo = (video: VideoRecallEventVideo): PlaceableVideo => ({
  durationSeconds: video.duration,
  fps: video.fps ?? undefined,
  height: video.height,
  mediaOrigin: video.media_origin ?? undefined,
  name: video.video_name,
  width: video.width,
});

const IMAGE_PLACED_TITLES = {
  firstFrame: 'widgets.video.placement.firstFrameSet',
  lastFrame: 'widgets.video.placement.lastFrameSet',
  reference: 'widgets.video.placement.referenceImageAdded',
} as const;

/**
 * Apply `video_recall_requested` events to their arrival-time project's Video panel: recall or remix parameters, set
 * the Initial Video, append a reference video, set the conditioning clip, or place an image as a reference or frame.
 * The panel's model is never switched to make a video fit; a placement it cannot take is declined with a notice. The
 * Video widget is revealed when the project is still the one on screen.
 */
export const createVideoRecallRuntime = ({
  commands,
  getSessionUserId,
  hub,
  queries,
  replay,
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'generation' | 'notifications' | 'widgets'>;
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'emit' | 'on'>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>;
  replay?: readonly PendingRecallEvent[];
  reveal: RecallRevealContext;
  /** Resolves against the current language at call time; captured once, at attach. */
  t: TFunction;
}): RecallRuntime => {
  const apply = async (event: VideoRecallRequestedEvent, context: RecallApplyContext): Promise<void> => {
    const { models, owner, projectId } = context;
    const readVideoValues = () => {
      const project = queries.getProject(projectId);
      return project ? getProjectWidgetValues(project, 'video') : null;
    };
    const videoValues = readVideoValues();

    // The project closed while the event waited.
    if (!videoValues) {
      context.failInvoke('project_changed');
      return;
    }

    let applied = false;
    let droppedMedia: string[] = [];
    const invokeId = event.action === 'parameters' ? event.invoke_id : null;

    // A generation on the panel's previous model would be a different video; refuse before touching the panel.
    if (invokeId && event.action === 'parameters' && findRecalledVideoModel(event.parameters, models) === null) {
      context.failInvoke('not_applied', [{ field: 'model', reason: 'not installed or not a usable video model' }]);
      return;
    }

    if (event.action === 'parameters') {
      applied = await applyVideoRecallMetadata({
        commands,
        emptyNotice: {
          message: t('widgets.video.externalRecall.nothingAppliedDescription'),
          title: t('widgets.video.externalRecall.nothingApplied'),
        },
        getVideoValues: () => readVideoValues() ?? {},
        kind: event.mode === 'remix' ? 'remix' : 'all',
        metadata: event.parameters,
        models,
        onDroppedMedia: (names) => {
          droppedMedia = names;
        },
        owner,
        partial: !event.strict,
        projectId,
        requireGenerationMode: false,
        t,
      });

      // A remix asks for a new take, which a fixed seed would not give; increment and decrement already vary it.
      const current = applied && event.mode === 'remix' ? readVideoValues() : null;
      if (current && getCurrentVideoValues({ models, videoValues: current }).seedMode === 'fixed') {
        commands.widgets.patchValues('video', { seedMode: 'random' }, projectId);
      }
    } else if (event.action === 'initial_video') {
      const placement = placeInitialVideo({ models, video: toPlaceableVideo(event.video), videoValues });

      if (placement.status === 'full') {
        commands.notifications.add({
          kind: 'info',
          message: t('widgets.video.placement.initialVideoFull'),
          title: t('widgets.video.referenceExtendCapFull'),
        });
      } else {
        commands.widgets.patchValues('video', placement.patch, projectId);
        commands.notifications.add(
          placement.usable
            ? { kind: 'success', title: t('widgets.video.placement.initialVideoSet') }
            : {
                kind: 'info',
                message: t('widgets.video.placement.initialVideoUnused'),
                title: t('widgets.video.placement.initialVideoSet'),
              }
        );
        applied = true;
      }
    } else if (event.action === 'image') {
      const placement = placeVideoImage({
        append: event.append,
        image: { height: event.image.height, image_name: event.image.image_name, width: event.image.width },
        models,
        videoValues,
      });

      if (placement.status === 'placed') {
        commands.widgets.patchValues('video', placement.patch, projectId);
        commands.notifications.add(
          placement.displaced
            ? {
                kind: 'info',
                message: t('widgets.video.placement.imageDisplaced'),
                title: t(IMAGE_PLACED_TITLES[placement.slot]),
              }
            : { kind: 'success', title: t(IMAGE_PLACED_TITLES[placement.slot]) }
        );
        applied = true;
      } else {
        commands.notifications.add({
          kind: 'info',
          message: t(
            placement.status === 'full'
              ? 'widgets.video.placement.imageFull'
              : 'widgets.video.placement.imageUnsupported'
          ),
          title: t('widgets.video.placement.imageNotPlaced'),
        });
      }
    } else if (event.action === 'conditioning_video') {
      const placement = placeConditioningClip({
        models,
        role: event.conditioning_role,
        video: toPlaceableVideo(event.video),
        videoValues,
      });

      if (placement.status === 'placed') {
        commands.widgets.patchValues('video', placement.patch, projectId);
        commands.notifications.add(
          placement.displaced
            ? {
                kind: 'info',
                message: t('widgets.video.placement.conditioningClipDisplaced'),
                title: t('widgets.video.placement.conditioningClipSet'),
              }
            : { kind: 'success', title: t('widgets.video.placement.conditioningClipSet') }
        );
        applied = true;
      } else {
        commands.notifications.add({
          kind: 'info',
          message: t(
            placement.status === 'no-picture'
              ? 'widgets.video.placement.conditioningClipNoPicture'
              : 'widgets.video.placement.conditioningClipUnsupported'
          ),
          title: t('widgets.video.placement.conditioningClipNotSet'),
        });
      }
    } else {
      const placement = appendReferenceVideo({ models, video: toPlaceableVideo(event.video), videoValues });

      if (placement.status === 'appended') {
        commands.widgets.patchValues('video', placement.patch, projectId);
        commands.notifications.add({ kind: 'success', title: t('widgets.video.placement.referenceAdded') });
        applied = true;
      } else {
        commands.notifications.add({
          kind: 'info',
          message: t(
            placement.status === 'full'
              ? 'widgets.video.placement.referenceFull'
              : 'widgets.video.placement.referenceUnsupported'
          ),
          title: t('widgets.video.placement.referenceNotAdded'),
        });
      }
    }

    // The value patch itself routes the project's invocation to Video, where the user lets edits route it.
    if (applied) {
      bringRecallWidgetToFront({ commands, owner, projectId, queries, reveal, typeId: 'video' });
    }
    if (invokeId && event.action === 'parameters') {
      // The backend already refused names it could not use; a recall the panel could not apply refuses the rest.
      if (droppedMedia.length > 0) {
        context.failInvoke(
          'not_applied',
          droppedMedia.map((name) => ({ field: 'media', reason: `${name}: missing or unusable with this model` }))
        );
        return;
      }
      // Fail closed: only a recall that applied (or had nothing to apply) may generate. A false apply (a failed lookup,
      // an error) left the panel as it was, which is not what was asked for.
      if (!applied && Object.keys(event.parameters).length > 0) {
        context.failInvoke('not_applied', [
          { field: 'parameters', reason: 'the Video panel could not apply them; the tab shows why' },
        ]);
        return;
      }
      await submitRecallInvocation({
        // The caller compares the settings used with its request; the panel keeps no list of what it adjusted.
        adjusted: [],
        commands,
        context,
        invokeId,
        queries,
        sourceId: 'video',
        t,
      });
    }
  };

  return createRecallEventRuntime({
    apply,
    area: 'video-recall',
    commands,
    eventName: 'video_recall_requested',
    getSessionUserId,
    hub,
    isEvent: isVideoRecallRequestedEvent,
    queries,
    replay,
  });
};
