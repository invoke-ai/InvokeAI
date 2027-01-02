import type { BoxProps, StackProps } from '@chakra-ui/react';

import { Box, Stack } from '@chakra-ui/react';
import { forwardRef } from 'react';

/** Clips at the canvas edge, with the inset as padding, so the bars' shadows are not cut off at their own edges. */
export const BOTTOM_OVERLAY_LAYOUT = {
  inset: '0',
  overflow: 'hidden',
  p: '2',
  pointerEvents: 'none',
  position: 'absolute',
  zIndex: '3',
} satisfies BoxProps;

export const BOTTOM_OVERLAY_STACK_LAYOUT = {
  align: 'center',
  h: 'full',
  justifyContent: 'flex-end',
  minH: '0',
} satisfies StackProps;

/** Stretch staging to canvas width so thumbnails scroll while contained bars remain centered. */
export const BOTTOM_STAGING_SLOT_LAYOUT = {
  flexShrink: '0',
  minW: '0',
  w: 'full',
} satisfies BoxProps;

const Root = forwardRef<HTMLDivElement, BoxProps>(({ children, ...props }, ref) => (
  <Box ref={ref} {...BOTTOM_OVERLAY_LAYOUT} {...props}>
    <Stack {...BOTTOM_OVERLAY_STACK_LAYOUT} gap="2">
      {children}
    </Stack>
  </Box>
));
Root.displayName = 'CanvasBottomOverlay.Root';

const Staging = (props: BoxProps) => <Box {...BOTTOM_STAGING_SLOT_LAYOUT} {...props} />;

export const CanvasBottomOverlay = { Root, Staging };
