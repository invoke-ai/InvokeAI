import type { SystemStyleObject } from '@chakra-ui/react';

import { Avatar as ChakraAvatar } from '@chakra-ui/react';

export type AvatarSize = 'xs' | 'sm' | 'md';

const SIZES: Record<AvatarSize, { box: string; font: string }> = {
  xs: { box: '5', font: 'xs' },
  sm: { box: '6', font: 'xs' },
  md: { box: '8', font: 'md' },
};

const PALETTES = ['blue', 'cyan', 'green', 'orange', 'pink', 'purple', 'teal', 'yellow'] as const;

/** FNV-1a: the same key always lands on the same palette, whatever else is on screen. */
const paletteFor = (key: string): (typeof PALETTES)[number] => {
  let hash = 0x811c9dc5;

  for (let index = 0; index < key.length; index += 1) {
    hash = Math.imul(hash ^ key.charCodeAt(index), 0x01000193);
  }

  return PALETTES[(hash >>> 0) % PALETTES.length]!;
};

/** Trimmed to the capitals' ink, so the circle centres the letters rather than their line box. */
const INITIALS: SystemStyleObject = { textBox: 'trim-both cap alphabetic' };

export interface AvatarProps {
  /** Initials come from it. */
  name: string;
  /** A stable identity (an account id) picks the colour; without one the avatar uses the accent. */
  colorKey?: string;
  size?: AvatarSize;
}

/** Decorative: the name it stands for is always shown or announced beside it. */
export const Avatar = ({ colorKey, name, size = 'sm' }: AvatarProps) => {
  const { box, font } = SIZES[size];
  const palette = colorKey === undefined ? undefined : paletteFor(colorKey);

  return (
    <ChakraAvatar.Root
      aria-hidden
      bg={palette ? 'colorPalette.subtle' : 'accent.subtle'}
      boxSize={box}
      color={palette ? 'colorPalette.fg' : 'fg'}
      colorPalette={palette}
      flexShrink={0}
      size="sm"
    >
      <ChakraAvatar.Fallback css={INITIALS} fontSize={font} name={name} />
    </ChakraAvatar.Root>
  );
};
