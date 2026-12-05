import type { CSSProperties, MouseEvent } from 'react';

import { Flex, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { useTranslation } from 'react-i18next';

const VIDEO_FAILURE_POSTER_STYLE: CSSProperties = {
  display: 'block',
  height: '100%',
  inset: 0,
  objectFit: 'contain',
  position: 'absolute',
  width: '100%',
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
