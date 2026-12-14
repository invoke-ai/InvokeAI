import { afterEach, describe, expect, it, vi } from 'vitest';

import { clipFrameTiles, createFrameUrlCache, type FrameTileLayout } from './clipFrames';

const SECOND = 720_000;
const FRAME = SECOND / 24;
// At 50 px/s one 80 px tile spans 1.6 s, 38.4 frames.
const LAYOUT: FrameTileLayout = {
  frame: FRAME,
  in: 10 * SECOND,
  out: 70 * SECOND,
  pps: 50,
  tilePx: 80,
  visibleLeft: 0,
  visibleRight: 1000,
  widthPx: 3000,
};

describe('clipFrameTiles', () => {
  it('draws nothing for none and the first frame at the left edge for head', () => {
    expect(clipFrameTiles('none', LAYOUT)).toEqual([]);
    expect(clipFrameTiles('head', LAYOUT)).toEqual([{ at: 10 * SECOND, left: 0 }]);
  });

  it('adds the last frame at the right edge for head and tail, only when both fit', () => {
    const atEnd = { ...LAYOUT, visibleLeft: 2500, visibleRight: 3000 };
    expect(clipFrameTiles('headTail', atEnd)).toEqual([{ at: 70 * SECOND - FRAME, left: 2920 }]);
    expect(clipFrameTiles('headTail', { ...LAYOUT, visibleLeft: 0, visibleRight: 3000 })).toEqual([
      { at: 10 * SECOND, left: 0 },
      { at: 70 * SECOND - FRAME, left: 2920 },
    ]);
    expect(clipFrameTiles('headTail', { ...LAYOUT, out: 10 * SECOND + 3 * SECOND, widthPx: 150 })).toEqual([
      { at: 10 * SECOND, left: 0 },
    ]);
  });

  it('leaves out a head scrolled out of view', () => {
    expect(clipFrameTiles('head', { ...LAYOUT, visibleLeft: 500, visibleRight: 1500 })).toEqual([]);
  });

  it('tiles a filmstrip only across the visible part plus one tile, each on the frame at its left edge', () => {
    const tiles = clipFrameTiles('filmstrip', { ...LAYOUT, visibleLeft: 1000, visibleRight: 1400 });
    expect(tiles.map((tile) => tile.left)).toEqual([880, 960, 1040, 1120, 1200, 1280, 1360, 1440]);
    // 880 px is 17.6 s into the clip: frame 422.4, floored to 422.
    expect(tiles[0]).toEqual({ at: 10 * SECOND + 422 * FRAME, left: 880 });
  });

  it('asks for the same frames at a scroll that shows the same tiles', () => {
    const a = clipFrameTiles('filmstrip', { ...LAYOUT, visibleLeft: 1000, visibleRight: 1400 });
    const b = clipFrameTiles('filmstrip', { ...LAYOUT, visibleLeft: 1010, visibleRight: 1410 });
    expect(b).toEqual(a);
  });

  it('keeps a filmstrip of an hour-long clip at full zoom to the viewport', () => {
    const hour = { ...LAYOUT, in: 0, out: 3600 * SECOND, pps: 160, widthPx: 3600 * 160 };
    expect(clipFrameTiles('filmstrip', { ...hour, visibleLeft: 300_000, visibleRight: 301_000 })).toHaveLength(15);
  });
});

describe('createFrameUrlCache', () => {
  afterEach(() => vi.restoreAllMocks());

  it('evicts the least recently used URL past its limit and revokes it', () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const cache = createFrameUrlCache(2);
    cache.set('a', 'blob:a');
    cache.set('b', 'blob:b');
    cache.get('a');
    cache.set('c', 'blob:c');
    expect(revoke).toHaveBeenCalledExactlyOnceWith('blob:b');
    expect(cache.peek('b')).toBeUndefined();
    expect(cache.peek('a')).toBe('blob:a');
  });

  it('keeps a pinned URL past its limit, evicting the oldest unpinned one instead', () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const cache = createFrameUrlCache(2, (key) => key === 'a');
    cache.set('a', 'blob:a');
    cache.set('b', 'blob:b');
    cache.set('c', 'blob:c');
    expect(revoke).toHaveBeenCalledExactlyOnceWith('blob:b');
    expect(cache.peek('a')).toBe('blob:a');
  });

  it('revokes every URL it holds when cleared', () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const cache = createFrameUrlCache(5);
    cache.set('a', 'blob:a');
    cache.set('b', 'blob:b');
    cache.clear();
    expect(revoke.mock.calls).toEqual([['blob:a'], ['blob:b']]);
    expect(cache.peek('a')).toBeUndefined();
  });
});
