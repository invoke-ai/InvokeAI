import type { VideoSourceClip } from '@features/video/core/types';

import { HStack, Stack, Text } from '@chakra-ui/react';
import { galleryVideoUrls } from '@features/gallery/utility';
import { RangeScrubberField, type ScrubberRange } from '@platform/ui/RangeScrubberField';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { PlayClipSpanButton } from './PlayClipSpanButton';
import { TrimBoundThumb } from './TrimBoundThumb';

/** A clip's trim: the frames at both bounds with the selected length between them, over one draggable range. */
export const ClipTrimRange = ({
  clip,
  defaultRange,
  disabled = false,
  minFrames,
  onChange,
  onFindInGallery,
}: {
  clip: VideoSourceClip;
  defaultRange?: Readonly<ScrubberRange>;
  disabled?: boolean;
  minFrames: number;
  onChange: (bounds: { endFrame: number; startFrame: number }) => void;
  onFindInGallery: () => void;
}) => {
  const { i18n, t } = useTranslation();
  const { endFrame, fps, numFrames, startFrame, video_name: name } = clip;
  const src = galleryVideoUrls.full(name);
  // Bounds are inclusive.
  const frames = Math.max(0, endFrame - startFrame + 1);
  const seconds = useMemo(
    () => new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 1, minimumFractionDigits: 1 }),
    [i18n.language]
  );
  const value = useMemo<ScrubberRange>(() => [startFrame, endFrame], [endFrame, startFrame]);
  const handleChange = useCallback(
    // A typed fraction is not a frame, and generation refuses one.
    ([start, end]: ScrubberRange) => onChange({ endFrame: Math.round(end), startFrame: Math.round(start) }),
    [onChange]
  );

  return (
    <Stack gap="1.5" w="full">
      <HStack gap="1" justify="space-between">
        <TrimBoundThumb
          fps={fps}
          frame={startFrame}
          label={t('widgets.video.trimStartShort')}
          name={name}
          src={src}
          onFindInGallery={onFindInGallery}
        />
        <Stack align="center" flex="1" fontVariantNumeric="tabular-nums" gap="0" minW="0" whiteSpace="nowrap">
          <PlayClipSpanButton clip={clip} />
          {Number.isFinite(fps) && fps > 0 ? (
            <Text fontSize="sm" lineHeight="short">
              {t('widgets.video.trimLengthSeconds', { seconds: seconds.format(frames / fps) })}
            </Text>
          ) : null}
          <Text color="fg.muted" fontSize="xs" lineHeight="short">
            {t('widgets.video.trimLengthFrames', { count: frames })}
          </Text>
        </Stack>
        <TrimBoundThumb fps={fps} frame={endFrame} label={t('widgets.video.trimEndShort')} src={src} />
      </HStack>
      <RangeScrubberField
        defaultValue={defaultRange}
        disabled={disabled}
        endLabel={t('widgets.video.trimEnd')}
        label={t('widgets.video.trim')}
        labelHidden
        max={Math.max(0, numFrames - 1)}
        min={0}
        minGap={minFrames - 1}
        startLabel={t('widgets.video.trimStart')}
        step={1}
        value={value}
        onChange={handleChange}
      />
    </Stack>
  );
};
