import { afterAll, describe, expect, it } from 'vitest';

import { isProductionSourcePath } from './dependencyPolicy';
import { checkRadiusSource } from './radiusPolicy';
import { closeSourceAnalysis, primeSourceAnalysis } from './tsSourceAnalysis';

const sources = import.meta.glob('../**/*.{ts,tsx}', {
  eager: true,
  import: 'default',
  query: '?raw',
}) as Record<string, string>;

afterAll(closeSourceAnalysis);

describe('radius scale', () => {
  it('rejects retired names, raw lengths and retired token references', () => {
    expect(
      checkRadiusSource(
        'View.tsx',
        [
          '<Box rounded="md" />;',
          "const a = { borderTopRadius: open ? 'xl' : 'sm' };",
          '<Box borderRadius="3px" />;',
          "const b = { borderRadius: 'control !important' };",
          "const c = { width: 'calc(100% + {radii.control})' };",
        ].join('\n')
      )
    ).toEqual([
      'View.tsx:1:14: rounded uses "md"; radii are "xs" (2px), "sm" (5px) or "lg" (8px).',
      'View.tsx:2:37: borderTopRadius uses "xl"; radii are "xs" (2px), "sm" (5px) or "lg" (8px).',
      'View.tsx:3:19: borderRadius uses "3px"; radii are "xs" (2px), "sm" (5px) or "lg" (8px).',
      'View.tsx:4:27: borderRadius uses "control !important"; radii are "xs" (2px), "sm" (5px) or "lg" (8px).',
      'View.tsx:5:34: references retired "radii.control"; radii are "xs" (2px), "sm" (5px) or "lg" (8px).',
    ]);
  });

  it('allows the scale, shapes and resets, and other properties that share the names', () => {
    expect(
      checkRadiusSource(
        'allowed.tsx',
        `
          <Box rounded={isMaximized ? 'none' : 'lg'} borderRadius="full" roundedTop="xs" fontSize="md" />;
          const styles = { borderRadius: '0 !important', borderEndRadius: 'calc({radii.sm} - 1px)', size: 'md' };
        `
      )
    ).toEqual([]);
  });

  it('keeps production radii on the scale', () => {
    const entries = Object.entries(sources)
      .map(([path, source]) => [path.replace(/^\.\.\//, ''), source] as const)
      .filter(([path]) => isProductionSourcePath(path) && !path.startsWith('architecture/radiusPolicy'));

    primeSourceAnalysis(entries);
    const violations = entries.flatMap(([path, source]) => checkRadiusSource(path, source));
    expect(violations).toEqual([]);
  }, 30_000);
});
