const below = (px: number) => `@media (max-width: ${px - 1}px)` as const;

const hideBelow = (px: number) => ({ [below(px)]: { display: 'none' } }) as const;

export const HIDE_BELOW_HINT_WIDTH = hideBelow(1440);

export const HIDE_BELOW_PRESET_LABEL_WIDTH = hideBelow(1280);

export const HIDE_BELOW_PROJECT_NAME_WIDTH = hideBelow(1024);

/** Below this equal side columns may be narrower than their controls. */
export const TOPBAR_NARROW_MEDIA = below(1024);
