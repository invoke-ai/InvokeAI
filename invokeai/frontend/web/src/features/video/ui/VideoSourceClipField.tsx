import type { GalleryItem } from '@features/gallery';
import type { VideoSourceClip } from '@features/video/core/types';

import { Stack, Text } from '@chakra-ui/react';
import { GalleryMediaSlot, type GalleryMediaSlotLabels, type GalleryMediaSlotValue } from '@features/gallery/mediaSlot';
import { createVideoSourceClip, MIN_VIDEO_TRIM_FRAMES } from '@features/video/core/settings';
import { Field } from '@platform/ui';
import { memo, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { ClipTrimRange } from './ClipTrimRange';
import { useVideoUiActions } from './VideoUiContext';

const DROP_ID = 'video-source-clip';
const VIDEO_ONLY = ['video'] as const;

const areSourceClipsEquivalent = (left: VideoSourceClip | null, right: VideoSourceClip | null): boolean =>
  (left === null && right === null) ||
  (left?.video_name === right?.video_name &&
    left?.startFrame === right?.startFrame &&
    left?.endFrame === right?.endFrame &&
    // The bound thumbnails seek at frame/fps, so a same-name clip hydrated with a different probed rate must re-render.
    left?.fps === right?.fps);

export const VideoSourceClipField = memo(
  function VideoSourceClipField({
    disabled = false,
    disabledReason,
    onChange,
    sourceVideo,
  }: {
    disabled?: boolean;
    /** Shown in place of the field's affordances while disabled (mutual exclusion). */
    disabledReason?: string;
    onChange: (clip: VideoSourceClip | null) => void;
    sourceVideo: VideoSourceClip | null;
  }) {
    const { t } = useTranslation();
    const { findInGallery } = useVideoUiActions();
    const slotLabels = useMemo<Partial<GalleryMediaSlotLabels>>(
      () => ({ drop: t('widgets.video.dropInitialVideo') }),
      [t]
    );
    const slotValue = useMemo<GalleryMediaSlotValue | null>(
      () =>
        sourceVideo
          ? { height: sourceVideo.height, kind: 'video', name: sourceVideo.video_name, width: sourceVideo.width }
          : null,
      [sourceVideo]
    );
    const handleSlotChange = useCallback(
      (item: GalleryItem | null) => {
        if (item === null) {
          onChange(null);
        } else if (item.kind === 'video') {
          onChange(createVideoSourceClip(item));
        }
      },
      [onChange]
    );

    const setBounds = useCallback(
      (bounds: { endFrame: number; startFrame: number }) => {
        if (sourceVideo) {
          onChange({ ...sourceVideo, ...bounds });
        }
      },
      [onChange, sourceVideo]
    );
    const numFrames = sourceVideo?.numFrames ?? 0;
    const wholeClip = useMemo(() => [0, Math.max(0, numFrames - 1)] as const, [numFrames]);

    // Both bounds reference one gallery record; expose one find control.
    const videoName = sourceVideo?.video_name;
    const findClipInGallery = useCallback(() => {
      if (videoName !== undefined) {
        findInGallery({ kind: 'video', name: videoName });
      }
    }, [findInGallery, videoName]);

    return (
      <Stack gap="2">
        <GalleryMediaSlot
          accept={VIDEO_ONLY}
          disabled={disabled}
          disabledReason={disabledReason}
          dropId={DROP_ID}
          labels={slotLabels}
          value={slotValue}
          onChange={handleSlotChange}
        />
        {sourceVideo ? (
          <Stack gap="2">
            {/* Show the disabled reason even when a clip is already set. */}
            {disabled && disabledReason ? (
              <Text color="fg.muted" fontSize="xs" textWrap="pretty">
                {disabledReason}
              </Text>
            ) : null}
            <Field helpText={t('widgets.video.trimHelp')} label={t('widgets.video.trim')}>
              <ClipTrimRange
                clip={sourceVideo}
                defaultRange={wholeClip}
                disabled={disabled}
                minFrames={MIN_VIDEO_TRIM_FRAMES}
                onChange={setBounds}
                onFindInGallery={findClipInGallery}
              />
            </Field>
          </Stack>
        ) : null}
      </Stack>
    );
  },
  (previous, next) =>
    previous.onChange === next.onChange &&
    previous.disabled === next.disabled &&
    previous.disabledReason === next.disabledReason &&
    areSourceClipsEquivalent(previous.sourceVideo, next.sourceVideo)
);
