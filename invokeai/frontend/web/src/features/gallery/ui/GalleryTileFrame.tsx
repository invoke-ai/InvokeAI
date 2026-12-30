import type { BoxProps, SystemStyleObject } from '@chakra-ui/react';
import type { GalleryItem } from '@features/gallery/core/items';
import type { GalleryThumbnailFit } from '@features/gallery/core/settings';
import type { ReactNode, Ref } from 'react';

import { Badge, Box } from '@chakra-ui/react';
import { formatGalleryVideoDuration } from '@features/gallery/core/items';
import { PlayIcon } from 'lucide-react';
import { useMemo } from 'react';

/** The box drawn around the media's own rect, inside the square cell. */
export const GALLERY_TILE_MEDIA_SELECTOR = '[data-gallery-tile-media]';

/**
 * Hover tints the whole square cell; the media box keeps the border, selection and focus ring. Overlays stay on the
 * cell's corners, on the scrim below.
 */
const TILE_CSS: SystemStyleObject = {
  _hover: { bg: 'bg.hover' },
  '&[data-menu-open]': { bg: 'bg.hover' },
  '&:hover .gallery-thumb-overlay, &:focus-within .gallery-thumb-overlay': { opacity: 1 },
  // The tile an open context menu acts on: a neutral ring with a keyline, apart from the accent selection and focus.
  [`&[data-menu-open] ${GALLERY_TILE_MEDIA_SELECTOR}`]: {
    borderColor: 'fg',
    _after: {
      borderRadius: 'sm',
      boxShadow: 'inset 0 0 0 1px {colors.bg}',
      content: '""',
      inset: 0,
      pointerEvents: 'none',
      position: 'absolute',
      zIndex: 1,
    },
  },
};

/**
 * Overlays sit on media of any colour, in either theme: a dark scrim with white text reads over all of it without the
 * glare of a light chip on every tile. No backdrop blur: the grid shows hundreds of these while it scrolls.
 */
export const GALLERY_OVERLAY_CSS: SystemStyleObject = {
  bg: 'blackAlpha.700',
  color: 'white',
  _hover: { bg: 'blackAlpha.800' },
};

/** Panoramas and strips stop here and cover-crop, so a dense cell never shrinks them to a sliver. */
const MAX_MEDIA_RATIO = 3;

/**
 * Aspect fit sizes the media box to the media's ratio (clamped) when known; else it fills the cell and letterboxes.
 */
export const getGalleryTileMediaRatio = (
  { height, width }: { height: number; width: number },
  fit: GalleryThumbnailFit
): number | null =>
  fit === 'aspect' && width > 0 && height > 0
    ? Math.min(MAX_MEDIA_RATIO, Math.max(1 / MAX_MEDIA_RATIO, width / height))
    : null;

const MEDIA_CSS: SystemStyleObject = {
  '&:focus-within': { outline: '2px solid {colors.accent.solid}', outlineOffset: '-2px' },
};
/**
 * One band over the border and 1px of the media: a ring drawn inside the border shows a seam at each corner. An outline
 * paints beneath positioned children, so those step behind it within the box's own stacking context.
 */
const SELECTED_MEDIA_CSS: SystemStyleObject = {
  '& > *': { zIndex: -1 },
  isolation: 'isolate',
  outline: '3px solid {colors.accent.solid}',
  outlineOffset: '-3px',
};

export interface GalleryTileMediaProps {
  children?: ReactNode;
  fit: GalleryThumbnailFit;
  height: number;
  isSelected: boolean;
  width: number;
}

/**
 * The bordered box around the media's own rect, inside a tile's square cell; it carries the border, selection ring and
 * focus ring. Centred in the flex cell, its width alone fixes its rect: a portrait box narrows to the ratio and its
 * aspect-ratio brings the height back to the cell's, so it is sized before the media loads, without a jump.
 */
export const GalleryTileMedia = ({ children, fit, height, isSelected, width }: GalleryTileMediaProps) => {
  const ratio = getGalleryTileMediaRatio({ height, width }, fit) ?? 1;
  // Inline: per-item ratios would otherwise each add stylesheet rules on the virtualized grid's hot path.
  const style = useMemo(
    () => ({ aspectRatio: String(ratio), width: ratio >= 1 ? '100%' : `${String(ratio * 100)}%` }),
    [ratio]
  );

  return (
    <Box
      bg="bg"
      borderColor={isSelected ? 'accent.solid' : 'border.subtle'}
      borderWidth="2px"
      css={isSelected ? SELECTED_MEDIA_CSS : MEDIA_CSS}
      data-gallery-tile-media=""
      flexShrink={0}
      overflow="hidden"
      position="relative"
      rounded="sm"
      style={style}
    >
      {children}
    </Box>
  );
};

const BADGE_TRANSITION = 'opacity var(--wb-motion-duration-medium) ease';

export interface GalleryTileFrameProps extends Omit<BoxProps, 'children'> {
  alwaysShowDimensions?: boolean;
  /** A `GalleryTileMedia` with the image, then overlays (badges, star toggle) on the square cell's corners. */
  children?: ReactNode;
  item: GalleryItem;
  ref?: Ref<HTMLDivElement>;
}

/** Caller CSS composes with shared tile styling; shell props remain invariant. */
export const GalleryTileFrame = ({
  alwaysShowDimensions = false,
  children,
  css,
  item,
  ...boxProps
}: GalleryTileFrameProps) => {
  const duration = item.kind === 'video' ? formatGalleryVideoDuration(item.durationSeconds) : null;
  const tileCss = useMemo(() => [TILE_CSS, css].filter((entry) => entry !== undefined), [css]);

  return (
    <Box
      {...boxProps}
      alignItems="center"
      aspectRatio={1}
      css={tileCss}
      display="flex"
      justifyContent="center"
      minW="0"
      position="relative"
      rounded="sm"
      transition="background-color var(--wb-motion-duration-fast) ease"
      // A shift-click beside the image extends the selection; it must not select badge or nearby text.
      userSelect="none"
      w="full"
    >
      {children}
      {item.kind === 'image' && item.width > 0 && item.height > 0 ? (
        <Badge
          bottom="1"
          className="gallery-thumb-overlay"
          css={GALLERY_OVERLAY_CSS}
          insetInlineStart="1"
          opacity={alwaysShowDimensions ? 1 : 0}
          pointerEvents="none"
          position="absolute"
          transition={BADGE_TRANSITION}
          variant="solid"
          zIndex="1"
        >
          {item.width}x{item.height}
        </Badge>
      ) : null}
      {duration !== null ? (
        <Badge
          bottom="1"
          css={GALLERY_OVERLAY_CSS}
          display="flex"
          fontVariantNumeric="tabular-nums"
          gap="1"
          insetInlineStart="1"
          pointerEvents="none"
          position="absolute"
          variant="solid"
          zIndex="1"
        >
          <PlayIcon aria-hidden="true" fill="currentColor" size="1em" />
          {duration}
        </Badge>
      ) : null}
    </Box>
  );
};
