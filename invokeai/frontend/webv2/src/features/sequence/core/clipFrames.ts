import { pxToTicks } from './timelineScale';

export const CLIP_FRAMES_MODES = ['none', 'head', 'headTail', 'filmstrip'] as const;
export type ClipFramesMode = (typeof CLIP_FRAMES_MODES)[number];

/** A picture drawn in a clip: `left` in px from the clip's left edge, `at` the source time it shows, on a frame. */
export interface FrameTile {
  at: number;
  left: number;
}

export interface FrameTileLayout {
  /** Source span the clip shows, in ticks. */
  in: number;
  out: number;
  /** One sequence frame in ticks; requested times are floored to it so redraws ask for the same frames. */
  frame: number;
  pps: number;
  tilePx: number;
  widthPx: number;
  /** The part of the clip inside the scroll viewport, in px from its left edge. */
  visibleLeft: number;
  visibleRight: number;
}

/** The tiles a clip draws for `mode`: only those within one tile of the visible part, so cost follows the viewport. */
export const clipFrameTiles = (mode: ClipFramesMode, layout: FrameTileLayout): FrameTile[] => {
  const { frame, pps, tilePx, widthPx } = layout;
  const lastFrame = Math.max(layout.in, Math.floor((layout.out - frame) / frame) * frame);
  const at = (offsetPx: number) =>
    Math.min(lastFrame, Math.max(layout.in, Math.floor((layout.in + pxToTicks(offsetPx, pps)) / frame) * frame));
  const from = layout.visibleLeft - tilePx;
  const to = layout.visibleRight + tilePx;
  const shown = (left: number) => left < to && left + tilePx > from;

  if (mode === 'filmstrip') {
    const first = Math.max(0, Math.floor(from / tilePx));
    const end = Math.min(Math.ceil(widthPx / tilePx), Math.ceil(to / tilePx));
    return Array.from({ length: Math.max(0, end - first) }, (_, index) => {
      const left = (first + index) * tilePx;
      return { at: at(left), left };
    });
  }
  const tiles = mode === 'none' ? [] : [{ at: layout.in, left: 0 }];
  // A clip narrower than two tiles has no room for a tail beside its head.
  if (mode === 'headTail' && widthPx >= 2 * tilePx) {
    tiles.push({ at: lastFrame, left: widthPx - tilePx });
  }
  return tiles.filter((tile) => shown(tile.left));
};

/**
 * Frame picture URLs by key, least recently used evicted past `limit`; every URL it drops is revoked. A key `pinned`
 * reports as on screen is never evicted, so the cache may exceed `limit` by the pictures shown.
 */
export const createFrameUrlCache = (limit: number, pinned: (key: string) => boolean = () => false) => {
  const urls = new Map<string, string>();
  return {
    get: (key: string): string | undefined => {
      const url = urls.get(key);
      if (url !== undefined) {
        urls.delete(key);
        urls.set(key, url);
      }
      return url;
    },
    /** Reads without counting as a use, for render-time snapshots. */
    peek: (key: string): string | undefined => urls.get(key),
    set: (key: string, url: string) => {
      const previous = urls.get(key);
      if (previous !== undefined && previous !== url) {
        URL.revokeObjectURL(previous);
      }
      urls.delete(key);
      urls.set(key, url);
      for (const [oldest, oldUrl] of urls) {
        if (urls.size <= limit) {
          break;
        }
        if (!pinned(oldest)) {
          urls.delete(oldest);
          URL.revokeObjectURL(oldUrl);
        }
      }
    },
    clear: () => {
      urls.forEach((url) => URL.revokeObjectURL(url));
      urls.clear();
    },
  };
};
