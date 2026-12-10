export type WorkbenchThemeId = 'studio' | 'classic' | 'light' | 'osakaJade' | 'mono' | 'ultradark';

/** Keep the ramp absolute: 50 lightest, 950 darkest, matching Chakra gray. */
export type NeutralStep = 50 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 950;

/**
 * Inset, fill, grid and control stay explicit because their elevation order varies by theme. Dark themes use step 400
 * only for `fg.subtle`: keep it at 4.5:1 or better on step 800, the panel surface.
 */
export interface ThemeColors {
  neutral: Record<NeutralStep, string>;
  /** Invoke identity (lime). Two seeds; the palette's other steps derive in `system.ts`. */
  brand: { solid: string; contrast: string };
  accent: { solid: string; contrast: string };
  danger: string;
  success: string;
  warning: string;
  inset: string;
  fill: string;
  grid: string;
  control: string;
}

export interface ThemeDefinition {
  id: WorkbenchThemeId;
  label: string;
  description: string;
  colorScheme: 'dark' | 'light';
  colors: ThemeColors;
  /** 0–100 lean from foreground toward accent: near-grey surfaces want a trace, strongly tinted ones more. */
  interactionTint: number;
}

// Zero-chroma surfaces: any tint around the canvas skews color judgment. Lime is the only hue, and it means "Invoke"
// (the generate action, live progress, the mark); selection and focus stay neutral and bright.
const studio: ThemeColors = {
  neutral: {
    50: 'oklch(96% 0 0)',
    100: 'oklch(91.5% 0 0)',
    200: 'oklch(82.5% 0 0)',
    300: 'oklch(73.5% 0 0)',
    400: 'oklch(64% 0 0)',
    500: 'oklch(42% 0 0)',
    600: 'oklch(36.5% 0 0)',
    700: 'oklch(31.5% 0 0)',
    800: 'oklch(26.3% 0 0)',
    900: 'oklch(21.3% 0 0)',
    950: 'oklch(16.5% 0 0)',
  },
  brand: { solid: 'oklch(92.041% 0.2103 116.59)', contrast: 'oklch(16.5% 0 0)' },
  accent: { solid: 'oklch(82.5% 0 0)', contrast: 'oklch(16.5% 0 0)' },
  danger: 'oklch(71% 0.125 22)',
  success: 'oklch(79% 0.125 150)',
  warning: 'oklch(80% 0.115 78)',
  inset: 'oklch(16.5% 0 0)',
  fill: 'oklch(33.5% 0 0)',
  grid: 'oklch(36% 0 0)',
  control: 'oklch(31.5% 0 0)',
};

// A near-neutral cool grey: enough blue to sit with the accent, not enough to read as a blue interface.
const classic: ThemeColors = {
  neutral: {
    50: 'oklch(96% 0.004 264)',
    100: 'oklch(91.5% 0.005 264)',
    200: 'oklch(82.5% 0.008 264)',
    300: 'oklch(73.5% 0.011 264)',
    400: 'oklch(64% 0.015 264)',
    500: 'oklch(42% 0.014 264)',
    600: 'oklch(36.5% 0.013 264)',
    700: 'oklch(31.5% 0.012 264)',
    800: 'oklch(26.3% 0.011 264)',
    900: 'oklch(21.3% 0.009 264)',
    950: 'oklch(16.5% 0.008 264)',
  },
  brand: { solid: 'oklch(92.041% 0.2103 116.59)', contrast: 'oklch(16.5% 0.008 264)' },
  accent: { solid: 'oklch(77.738% 0.1 231.76)', contrast: 'oklch(16.5% 0.008 264)' },
  // Status hues carry more colour than the greyer surfaces they sit on, at one shared lightness band.
  danger: 'oklch(71% 0.125 22)',
  success: 'oklch(79% 0.125 150)',
  warning: 'oklch(80% 0.115 78)',
  inset: 'oklch(16.5% 0.008 264)',
  // Keep fill visibly above control surfaces so ghost hovers do not disappear.
  fill: 'oklch(33.5% 0.012 264)',
  grid: 'oklch(36% 0.013 264)',
  control: 'oklch(31.5% 0.012 264)',
};

const light: ThemeColors = {
  neutral: {
    50: 'oklch(99.4% 0.002 264)',
    100: 'oklch(97% 0.003 264)',
    200: 'oklch(96% 0.0038 264)',
    300: 'oklch(90.5% 0.0065 264)',
    400: 'oklch(84% 0.0095 264)',
    500: 'oklch(63% 0.014 264)',
    600: 'oklch(53.5% 0.016 264)',
    700: 'oklch(45% 0.017 264)',
    800: 'oklch(35% 0.015 264)',
    900: 'oklch(27% 0.013 264)',
    950: 'oklch(22.5% 0.013 264)',
  },
  brand: { solid: 'oklch(92.041% 0.2103 116.59)', contrast: 'oklch(22.5% 0.013 264)' },
  accent: { solid: 'oklch(54.615% 0.2152 262.88)', contrast: 'oklch(100% 0 0)' },
  danger: 'oklch(55.509% 0.1707 24.62)',
  success: 'oklch(53% 0.15 150)',
  warning: 'oklch(60% 0.13 72)',
  inset: 'oklch(96% 0.0038 264)',
  fill: 'oklch(95.5% 0.005 264)',
  grid: 'oklch(88.5% 0.0075 264)',
  control: 'oklch(93.5% 0.005 264)',
};

const osakaJade: ThemeColors = {
  neutral: {
    50: 'oklch(92% 0.028 178)',
    100: 'oklch(87.5% 0.03 178)',
    200: 'oklch(79% 0.033 179)',
    300: 'oklch(70.5% 0.036 180)',
    400: 'oklch(60.5% 0.037 181)',
    500: 'oklch(36.5% 0.038 182)',
    600: 'oklch(28.5% 0.03 183)',
    700: 'oklch(25.5% 0.026 183)',
    800: 'oklch(21% 0.021 184)',
    900: 'oklch(18.5% 0.017 184)',
    950: 'oklch(16.5% 0.015 184)',
  },
  brand: { solid: 'oklch(81% 0.145 165)', contrast: 'oklch(17% 0.028 175)' },
  accent: { solid: 'oklch(72% 0.105 195)', contrast: 'oklch(16.5% 0.024 195)' },
  danger: 'oklch(69.5% 0.147 33)',
  success: 'oklch(78% 0.15 155)',
  warning: 'oklch(80% 0.12 78)',
  inset: 'oklch(16.5% 0.015 184)',
  fill: 'oklch(28.5% 0.032 182)',
  grid: 'oklch(34.5% 0.035 182)',
  control: 'oklch(25.5% 0.026 183)',
};

const mono: ThemeColors = {
  neutral: {
    50: 'oklch(93.1% 0 0)',
    100: 'oklch(88.789% 0 0)',
    200: 'oklch(80.168% 0 0)',
    300: 'oklch(71.547% 0 0)',
    400: 'oklch(61% 0 0)',
    500: 'oklch(34.846% 0 0)',
    600: 'oklch(28.908% 0 0)',
    700: 'oklch(27.274% 0 0)',
    800: 'oklch(22.213% 0 0)',
    900: 'oklch(20.019% 0 0)',
    950: 'oklch(18.22% 0 0)',
  },
  brand: { solid: 'oklch(93.1% 0 0)', contrast: 'oklch(18.22% 0 0)' },
  accent: { solid: 'oklch(68.622% 0 0)', contrast: 'oklch(18.22% 0 0)' },
  danger: 'oklch(71.115% 0.0934 19.64)',
  success: 'oklch(76% 0.06 150)',
  warning: 'oklch(79% 0.07 80)',
  inset: 'oklch(18.22% 0 0)',
  fill: 'oklch(28.908% 0 0)',
  grid: 'oklch(32.897% 0 0)',
  control: 'oklch(27.274% 0 0)',
};

const ultradark: ThemeColors = {
  neutral: {
    50: 'oklch(89% 0.008 250)',
    100: 'oklch(84.5% 0.008 250)',
    200: 'oklch(75.5% 0.007 250)',
    300: 'oklch(66.5% 0.007 250)',
    400: 'oklch(58% 0.006 250)',
    500: 'oklch(27% 0.005 250)',
    600: 'oklch(21% 0.004 250)',
    700: 'oklch(19% 0.004 250)',
    800: 'oklch(14.5% 0.003 250)',
    900: 'oklch(11.5% 0.003 250)',
    950: 'oklch(0% 0 0)',
  },
  brand: { solid: 'oklch(93.444% 0.19 125.56)', contrast: 'oklch(15% 0.004 250)' },
  accent: { solid: 'oklch(80.623% 0.1248 228.24)', contrast: 'oklch(17.416% 0.0256 235.84)' },
  danger: 'oklch(71.161% 0.1812 22.84)',
  success: 'oklch(76.5% 0.16 150.5)',
  warning: 'oklch(79.5% 0.13 80)',
  inset: 'oklch(0% 0 0)',
  fill: 'oklch(21.8% 0.004 250)',
  grid: 'oklch(24% 0.004 250)',
  control: 'oklch(19% 0.004 250)',
};

/** Registry order is Settings display order. */
export const THEMES: ThemeDefinition[] = [
  {
    id: 'studio',
    label: 'Studio',
    description: 'Neutral gray surfaces that keep color judgment true.',
    colorScheme: 'dark',
    colors: studio,
    interactionTint: 15,
  },
  {
    id: 'classic',
    label: 'Classic',
    description: 'The legacy blue-on-graphite workbench.',
    colorScheme: 'dark',
    colors: classic,
    interactionTint: 15,
  },
  {
    id: 'light',
    label: 'Light',
    description: 'Bright, high-contrast surfaces for daylight work.',
    colorScheme: 'light',
    colors: light,
    interactionTint: 55,
  },
  {
    id: 'ultradark',
    label: 'Ultra Dark',
    description: 'Pure-black OLED surfaces for low-light rooms.',
    colorScheme: 'dark',
    colors: ultradark,
    interactionTint: 55,
  },
  {
    id: 'mono',
    label: 'Mono',
    description: 'Neutral grayscale with no color cast.',
    colorScheme: 'dark',
    colors: mono,
    interactionTint: 55,
  },
  {
    id: 'osakaJade',
    label: 'Osaka Jade',
    description: 'Deep jade stone with a cool green accent.',
    colorScheme: 'dark',
    colors: osakaJade,
    interactionTint: 55,
  },
];

const defaultTheme = THEMES[0];

if (!defaultTheme) {
  throw new Error('At least one workbench theme must be defined.');
}

export const DEFAULT_THEME = defaultTheme;

export const DEFAULT_THEME_ID: WorkbenchThemeId = DEFAULT_THEME.id;

export const THEMES_BY_ID: Record<WorkbenchThemeId, ThemeDefinition> = THEMES.reduce(
  (accumulator, theme) => {
    accumulator[theme.id] = theme;
    return accumulator;
  },
  {} as Record<WorkbenchThemeId, ThemeDefinition>
);

export const isWorkbenchThemeId = (value: unknown): value is WorkbenchThemeId =>
  typeof value === 'string' && Object.prototype.hasOwnProperty.call(THEMES_BY_ID, value);

/** Renamed themes keep working for preferences persisted under the old id. */
const LEGACY_THEME_IDS: Record<string, WorkbenchThemeId> = {
  forest: 'osakaJade',
};

export const resolveWorkbenchThemeId = (value: unknown): WorkbenchThemeId | null => {
  if (isWorkbenchThemeId(value)) {
    return value;
  }

  return typeof value === 'string' ? (LEGACY_THEME_IDS[value] ?? null) : null;
};

const surfaceOf = (theme: ThemeDefinition): string =>
  theme.colorScheme === 'light' ? theme.colors.neutral[50] : theme.colors.neutral[900];

export const previewSwatches = (theme: ThemeDefinition): [string, string, string, string] => [
  surfaceOf(theme),
  theme.colors.control,
  theme.colors.brand.solid,
  theme.colors.accent.solid,
];
