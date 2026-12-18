import type { FrameRate } from '@features/sequence/core/ticks';

import { Badge } from '@chakra-ui/react';
import { formatTimecode } from '@features/sequence/core/timelineScale';
import { useMemo } from 'react';

/** The length a clip or region covers while one of its edges is dragged, floating over that edge. */
export const ResizeReadout = ({ edgePx, fps, ticks }: { edgePx: number; fps: FrameRate | null; ticks: number }) => {
  const style = useMemo(() => ({ left: edgePx }), [edgePx]);
  return (
    <Badge
      data-resize-readout=""
      fontVariantNumeric="tabular-nums"
      pointerEvents="none"
      position="absolute"
      style={style}
      top="50%"
      // Centred on the edge, but never past the lane's start, where the track headers would cover it.
      transform={edgePx < 40 ? 'translateY(-50%)' : 'translate(-50%, -50%)'}
      variant="solid"
      // Above every clip of the lane, whose layers count up from 0.
      zIndex="1000"
    >
      {formatTimecode(ticks, fps)}
    </Badge>
  );
};
