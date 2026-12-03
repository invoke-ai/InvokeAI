import { Flex, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { useCallback, useRef, useState, type CSSProperties, type MouseEvent, type RefObject } from 'react';
import { useTranslation } from 'react-i18next';

import type { VideoFrameCopyResult } from './videoFrameCopyKeys';

import {
  copyVideoFrame,
  createVideoErrorRecovery,
  isVideoFrameCopyAvailable,
  type VideoErrorRecovery,
} from './videoFrameUtils';

const VIDEO_FAILURE_POSTER_STYLE: CSSProperties = {
  display: 'block',
  height: '100%',
  inset: 0,
  objectFit: 'contain',
  position: 'absolute',
  width: '100%',
};

export const useVideoMediaHandlers = ({
  getAccountEpoch,
  isExtraCurrent,
  onCopyAvailabilityChange,
  refreshCookie,
  videoRef,
}: {
  getAccountEpoch: () => number;
  isExtraCurrent?: () => boolean;
  onCopyAvailabilityChange?: (isAvailable: boolean) => void;
  refreshCookie: () => Promise<boolean>;
  videoRef: RefObject<HTMLVideoElement | null>;
}) => {
  const [hasFailed, setHasFailed] = useState(false);
  const recoveryRef = useRef<VideoErrorRecovery | null>(null);

  const getRecovery = useCallback(() => {
    if (!recoveryRef.current) {
      recoveryRef.current = createVideoErrorRecovery({
        getAccountEpoch,
        onFailedChange: setHasFailed,
        refreshCookie,
      });
    }
    return recoveryRef.current;
  }, [getAccountEpoch, refreshCookie]);

  const publishCopyAvailability = useCallback(() => {
    onCopyAvailabilityChange?.(isVideoFrameCopyAvailable(videoRef.current));
  }, [onCopyAvailabilityChange, videoRef]);

  const copyCurrentFrame = useCallback((): Promise<VideoFrameCopyResult> => {
    const video = videoRef.current;
    const accountEpoch = getAccountEpoch();
    return copyVideoFrame(
      video,
      () => videoRef.current === video && getAccountEpoch() === accountEpoch && (!isExtraCurrent || isExtraCurrent())
    );
  }, [getAccountEpoch, isExtraCurrent, videoRef]);

  const handleVideoError = useCallback(() => {
    publishCopyAvailability();
    const video = videoRef.current;
    getRecovery().handleError(video, () => videoRef.current === video && (!isExtraCurrent || isExtraCurrent()));
  }, [getRecovery, isExtraCurrent, publishCopyAvailability, videoRef]);

  const handleRetry = useCallback(() => {
    getRecovery().retry(videoRef.current);
    publishCopyAvailability();
  }, [getRecovery, publishCopyAvailability, videoRef]);

  return { copyCurrentFrame, handleRetry, handleVideoError, hasFailed, publishCopyAvailability };
};

interface VideoFailureOverlayProps {
  height: number;
  onRetry: (event: MouseEvent<HTMLButtonElement>) => void;
  poster: string;
  size: 'compact' | 'full';
  testId?: string;
  width: number;
}

export const VideoFailureOverlay = ({ height, onRetry, poster, size, testId, width }: VideoFailureOverlayProps) => {
  const { t } = useTranslation();
  const isCompact = size === 'compact';

  return (
    <>
      <img
        aria-hidden="true"
        alt=""
        draggable={false}
        height={height}
        src={poster}
        style={VIDEO_FAILURE_POSTER_STYLE}
        width={width}
      />
      <Flex
        align="center"
        bg="blackAlpha.700"
        data-testid={testId}
        direction="column"
        gap={isCompact ? '2.5' : '3'}
        inset="0"
        justify="center"
        position="absolute"
        px={isCompact ? '3' : undefined}
        textAlign={isCompact ? 'center' : undefined}
      >
        <Text color="white" fontSize={isCompact ? 'sm' : 'lg'} fontWeight="semibold">
          {t('common.videoPlayer.videoFailed')}
        </Text>
        <Button aria-label={t('common.retry')} size={isCompact ? 'sm' : 'lg'} onClick={onRetry}>
          {t('common.retry')}
        </Button>
      </Flex>
    </>
  );
};
