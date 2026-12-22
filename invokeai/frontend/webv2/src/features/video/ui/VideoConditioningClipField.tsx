import type { GalleryItem } from '@features/gallery';
import type { VideoConditioningClip, VideoConditioningRole } from '@features/video/core/types';

import { createListCollection, Stack, Text } from '@chakra-ui/react';
import { GalleryMediaSlot, type GalleryMediaSlotLabels, type GalleryMediaSlotValue } from '@features/gallery/mediaSlot';
import { areFrameImagesHeld, createVideoConditioningClip } from '@features/video/core/settings';
import { Field, Select } from '@platform/ui';
import { memo, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { useVideoUiActions } from './VideoUiContext';

/**
 * The whole-modality conditioning slot: a clip whose soundtrack the model generates a picture for, or whose picture it
 * generates a soundtrack for. One slot with a role, because LTX-2 holds exactly one modality clean and samples the
 * other. Start and end images can anchor the generated picture in the soundtrack role only, so while they are set the
 * picture role is closed. No trim controls: a range arrives only by recalling a timeline soundtrack, and `derivedText`
 * states it.
 */

const DROP_ID = 'video-conditioning-clip';
const VIDEO_ONLY = ['video'] as const;

export const VideoConditioningClipField = memo(
  function VideoConditioningClipField({
    conditioningClip,
    disabled = false,
    disabledReason,
    derivedText,
    pictureRoleDisabledReason,
    onChange,
  }: {
    conditioningClip: VideoConditioningClip | null;
    disabled?: boolean;
    /** Shown in place of the field's affordances while disabled (mutual exclusion). */
    disabledReason?: string;
    /** What the clip works out to — length, and the rate it will run at. */
    derivedText?: string;
    /** Set while the picture role is unavailable because frames are held. */
    pictureRoleDisabledReason?: string;
    onChange: (conditioning: VideoConditioningClip | null) => void;
  }) {
    const { t } = useTranslation();
    const { findInGallery, pinTarget, readValues } = useVideoUiActions();
    // The values a drop begun now lands in, read when it lands.
    const landing = useMemo(() => pinTarget?.().readValues ?? readValues, [pinTarget, readValues]);
    const slotLabels = useMemo<Partial<GalleryMediaSlotLabels>>(
      () => ({ drop: t('widgets.video.dropConditioningClip') }),
      [t]
    );
    const slotValue = useMemo<GalleryMediaSlotValue | null>(
      () =>
        conditioningClip
          ? {
              height: conditioningClip.clip.height,
              kind: 'video',
              name: conditioningClip.clip.video_name,
              width: conditioningClip.clip.width,
            }
          : null,
      [conditioningClip]
    );
    const roleCollection = useMemo(
      () =>
        createListCollection({
          items: [
            { label: t('widgets.video.conditioningRoleAudio'), value: 'audio' },
            {
              disabled: pictureRoleDisabledReason !== undefined,
              label: t('widgets.video.conditioningRoleVideo'),
              value: 'video',
            },
          ],
        }),
      [pictureRoleDisabledReason, t]
    );
    const roleValue = useMemo(() => (conditioningClip ? [conditioningClip.role] : []), [conditioningClip]);

    const handleSlotChange = useCallback(
      (item: GalleryItem | null) => {
        if (item === null) {
          onChange(null);
        } else if (item.kind === 'video') {
          // Read when the drop lands, not when it began: a frame picked meanwhile must not be cleared by a picture
          // role.
          onChange(createVideoConditioningClip(item, { framesHeld: areFrameImagesHeld(landing()) }));
        }
      },
      [landing, onChange]
    );
    // Like every other media slot, the clip gets a way back to its gallery record.
    const videoName = conditioningClip?.clip.video_name;
    const handleFind = useCallback(() => {
      if (videoName !== undefined) {
        findInGallery({ kind: 'video', name: videoName });
      }
    }, [findInGallery, videoName]);
    const handleRoleChange = useCallback(
      ({ value }: { value: string[] }) => {
        const role = value[0];

        if (conditioningClip && (role === 'audio' || role === 'video')) {
          onChange({ ...conditioningClip, role: role satisfies VideoConditioningRole });
        }
      },
      [conditioningClip, onChange]
    );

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
          onFind={handleFind}
        />
        {conditioningClip ? (
          <Field
            helpText={
              conditioningClip.role === 'video'
                ? `${t('widgets.video.conditioningRoleVideoHelp')}${derivedText ? ` ${derivedText}` : ''}`
                : [derivedText, pictureRoleDisabledReason].filter(Boolean).join(' ') || undefined
            }
            label={t('widgets.video.conditioningRole')}
          >
            <Select
              collection={roleCollection}
              disabled={disabled}
              value={roleValue}
              onValueChange={handleRoleChange}
            />
          </Field>
        ) : (
          <Text color="fg.muted" fontSize="xs" textWrap="pretty">
            {t('widgets.video.conditioningClipHelp')}
          </Text>
        )}
      </Stack>
    );
  },
  (previous, next) =>
    previous.onChange === next.onChange &&
    previous.disabled === next.disabled &&
    previous.disabledReason === next.disabledReason &&
    previous.derivedText === next.derivedText &&
    previous.pictureRoleDisabledReason === next.pictureRoleDisabledReason &&
    previous.conditioningClip?.clip.video_name === next.conditioningClip?.clip.video_name &&
    previous.conditioningClip?.role === next.conditioningClip?.role &&
    previous.conditioningClip?.trim === next.conditioningClip?.trim
);
