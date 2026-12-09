import type { SystemStyleObject } from '@chakra-ui/react';

import { StreamingImageFrame } from '@platform/ui/streaming-image/StreamingImageFrame';
import { progressImageToStreamingSource } from '@platform/ui/streaming-image/streamingImageSource';

const QUEUE_ITEM_THUMBNAIL_SX: SystemStyleObject = {
  boxShadow: 'inset 0 0 0 1px {colors.border.subtle}',
} as const;

export const QueueItemThumbnail = ({
  liveImage,
  boxSize = '8',
  rounded = 'md',
}: {
  liveImage?: { dataUrl: string; width: number; height: number } | null;
  boxSize?: string;
  rounded?: string;
}) => (
  <StreamingImageFrame
    bg="bg.subtle"
    boxSize={boxSize}
    css={QUEUE_ITEM_THUMBNAIL_SX}
    flexShrink={0}
    liveImage={progressImageToStreamingSource(liveImage)}
    rounded={rounded}
  />
);
