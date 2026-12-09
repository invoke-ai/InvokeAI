import type { QueueResultRef } from '@features/queue/core/lane';

import { Box, chakra, Icon } from '@chakra-ui/react';
import { absolutizeApiUrl } from '@platform/transport/http';
import { PlayIcon } from 'lucide-react';

export const resultThumbnailUrl = ({ kind, name }: QueueResultRef) =>
  absolutizeApiUrl(`/api/v1/${kind === 'video' ? 'videos' : 'images'}/i/${encodeURIComponent(name)}/thumbnail`);

const VIDEO_MARK_SHADOW = { filter: 'drop-shadow(0 0 2px rgb(0 0 0 / 0.6))' } as const;

/** Another person's results are not in the viewer's gallery, so an administrator sees a placeholder. */
export const ResultThumb = ({
  boxSize,
  isForeign,
  resultRef,
}: {
  boxSize: string;
  isForeign: boolean;
  resultRef: QueueResultRef | null;
}) => {
  if (isForeign || !resultRef) {
    return <Box bg="bg.subtle" borderColor="border" borderWidth="1px" boxSize={boxSize} flexShrink={0} rounded="sm" />;
  }

  return (
    <Box boxSize={boxSize} flexShrink={0} position="relative">
      <chakra.img
        alt=""
        bg="bg.subtle"
        boxSize="full"
        decoding="async"
        loading="lazy"
        objectFit="cover"
        rounded="sm"
        src={resultThumbnailUrl(resultRef)}
      />
      {resultRef.kind === 'video' ? (
        <Icon
          as={PlayIcon}
          aria-hidden
          bottom="0.5"
          boxSize="3"
          color="white"
          css={VIDEO_MARK_SHADOW}
          fill="currentColor"
          left="0.5"
          position="absolute"
        />
      ) : null}
    </Box>
  );
};
