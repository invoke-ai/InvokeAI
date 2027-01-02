import type { PreviewDensity } from './previewDensity';

/** The bar under Preview's stage: the filmstrip, or the compare toolbar in its place. */
export const PREVIEW_DOCK_BAR_PROPS = {
  bg: 'bg.subtle',
  borderColor: 'border.subtle',
  borderTopWidth: '1px',
  boxSizing: 'content-box',
  flexShrink: 0,
  p: '1.5',
  w: 'auto',
} as const;

/** Thumbnail size, and so the bar's height inside its padding. Minimal Preview has no filmstrip and shares compact's. */
export const getPreviewDockBarSize = (density: PreviewDensity): string => (density === 'full' ? '12' : '8');
