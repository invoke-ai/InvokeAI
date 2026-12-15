import { collectStyleLiterals } from './tsSourceAnalysis';

const isTypographyProperty = (property: string): boolean => property === 'fontSize' || property === 'textStyle';

/** Chakra accepts arbitrary CSS strings, so its generated types cannot reject the retired token. */
export const checkTypographySource = (sourcePath: string, source: string): string[] =>
  collectStyleLiterals(sourcePath, source, isTypographyProperty)
    .filter(({ value }) => value === '2xs')
    .map(
      ({ column, line, property }) =>
        `${sourcePath}:${line}:${column}: ${property} uses retired typography token "2xs"; use "xs" for 10px type.`
    );
