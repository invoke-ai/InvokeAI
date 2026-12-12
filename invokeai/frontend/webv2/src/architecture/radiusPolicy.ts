import { collectStyleLiterals } from './tsSourceAnalysis';

const RETIRED_RADII = new Set(['2xs', 'md', 'control', 'xl', '2xl', '3xl', '4xl', 'l1', 'l2', 'l3']);
const RADIUS_PROPERTY = /^(?:rounded[A-Za-z]*|border[A-Za-z]*Radius)$/u;
const LENGTH = /^\d*\.?\d+(?:px|rem|em)$/u;
const RETIRED_REFERENCE = /\bradii\.(2xs|md|control|xl|2xl|3xl|4xl|l1|l2|l3)\b/gu;
const SCALE = 'radii are "xs" (2px), "sm" (5px) or "lg" (8px)';

const lineColumn = (source: string, index: number): [number, number] => {
  const before = source.slice(0, index).split('\n');
  return [before.length, (before.at(-1)?.length ?? 0) + 1];
};

/**
 * The theme collapses every radius name onto three steps; retired names and raw lengths would let the scale drift
 * again. Chakra accepts arbitrary CSS strings, so its generated types cannot reject them.
 */
export const checkRadiusSource = (sourcePath: string, source: string): string[] => [
  ...collectStyleLiterals(sourcePath, source, (property) => RADIUS_PROPERTY.test(property))
    .filter(({ value }) => {
      const token = value.replace(/\s*!important$/u, '');
      return RETIRED_RADII.has(token) || (LENGTH.test(token) && Number.parseFloat(token) !== 0);
    })
    .map(
      ({ column, line, property, value }) => `${sourcePath}:${line}:${column}: ${property} uses "${value}"; ${SCALE}.`
    ),
  ...[...source.matchAll(RETIRED_REFERENCE)].map((match) => {
    const [line, column] = lineColumn(source, match.index);
    return `${sourcePath}:${line}:${column}: references retired "radii.${match[1]}"; ${SCALE}.`;
  }),
];
