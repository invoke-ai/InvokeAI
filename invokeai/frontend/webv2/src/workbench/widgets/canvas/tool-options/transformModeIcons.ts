import { createLucideIcon, type LucideIconNode } from 'lucide-react';

type Point = readonly [x: number, y: number];

/** A quad outline with a filled handle on each corner, on Lucide's 24px grid. */
const quadNode = (corners: readonly [Point, Point, Point, Point], outline?: string): LucideIconNode[] => [
  ['path', { d: outline ?? `M${corners.map(([x, y]) => `${x} ${y}`).join('L')}Z`, key: 'outline' }],
  ...corners.map(([cx, cy], index): LucideIconNode => [
    'circle',
    { cx, cy, fill: 'currentColor', key: `c${index}`, r: 1.5 },
  ]),
];

export const FreeTransformIcon = createLucideIcon({
  name: 'free-transform',
  node: quadNode([
    [5, 5],
    [19, 5],
    [19, 19],
    [5, 19],
  ]),
});

export const SkewTransformIcon = createLucideIcon({
  name: 'skew-transform',
  node: quadNode([
    [8, 5],
    [21, 5],
    [16, 19],
    [3, 19],
  ]),
});

export const DistortTransformIcon = createLucideIcon({
  name: 'distort-transform',
  node: quadNode([
    [4, 4],
    [19, 6],
    [21, 20],
    [6, 17],
  ]),
});

export const PerspectiveTransformIcon = createLucideIcon({
  name: 'perspective-transform',
  node: quadNode([
    [8, 5],
    [16, 5],
    [21, 19],
    [3, 19],
  ]),
});

export const WarpTransformIcon = createLucideIcon({
  name: 'warp-transform',
  node: quadNode(
    [
      [4, 5],
      [20, 5],
      [20, 19],
      [4, 19],
    ],
    'M4 5C9 1 15 9 20 5V19C15 23 9 15 4 19Z'
  ),
});
