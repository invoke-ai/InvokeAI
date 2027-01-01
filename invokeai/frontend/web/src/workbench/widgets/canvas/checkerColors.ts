import { system } from '@theme/system';
import { type CheckerColors, DEFAULT_CHECKER_COLORS } from '@workbench/canvas-engine/api';

export const CHECKER_TOKEN_A = 'bg.inset';
export const CHECKER_TOKEN_B = 'bg.subtle';

/** The `var(--chakra-colors-…)` reference for a semantic color token, or `null` if unknown. */
const cssVarRef = (token: string): string | null => {
  const varName = system.tokens.getByName(`colors.${token}`)?.extensions.cssVar?.var;
  return varName ? `var(${varName})` : null;
};

/** Non-empty and not fully transparent, which is what a browser returns when a var fails to resolve. */
export const isUsableColor = (value: string | null | undefined): value is string =>
  typeof value === 'string' && value.trim() !== '' && value !== 'transparent' && value !== 'rgba(0, 0, 0, 0)';

export const pickCheckerColor = (resolved: string | null | undefined, fallback: string): string =>
  isUsableColor(resolved) ? resolved : fallback;

export const resolveCanvasBackgroundColors = (): { checker: CheckerColors; grid: { coarse: string; fine: string } } => {
  const fallbackGrid = { coarse: '#3f4047', fine: '#323237' };
  if (typeof document === 'undefined' || typeof getComputedStyle !== 'function' || !document.body) {
    return { checker: DEFAULT_CHECKER_COLORS, grid: fallbackGrid };
  }
  const probe = document.createElement('div');
  probe.style.display = 'none';
  document.body.appendChild(probe);
  try {
    const read = (token: string, fallback: string): string => {
      const ref = cssVarRef(token);
      if (!ref) {
        return fallback;
      }
      probe.style.backgroundColor = ref;
      return pickCheckerColor(getComputedStyle(probe).backgroundColor, fallback);
    };
    const background = read(CHECKER_TOKEN_A, DEFAULT_CHECKER_COLORS.a);
    const gridColor = read('fg.grid', fallbackGrid.coarse);
    const root = document.documentElement;
    const isLight = getComputedStyle(root).colorScheme === 'light';
    const dimGrid = !isLight && root.dataset.theme !== 'ultradark';
    const mixWithBackground = (weight: number) => `color-mix(in srgb, ${gridColor}, ${background} ${weight}%)`;
    return {
      checker: { a: background, b: read(CHECKER_TOKEN_B, DEFAULT_CHECKER_COLORS.b) },
      grid: {
        coarse: dimGrid ? mixWithBackground(40) : gridColor,
        fine: mixWithBackground(isLight ? 50 : dimGrid ? 75 : 60),
      },
    };
  } finally {
    probe.remove();
  }
};
