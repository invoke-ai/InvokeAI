import type { GalleryItem } from '@features/gallery';

import { GALLERY_MAX_ROWS } from '@features/gallery/queries';
import { describe, expect, it } from 'vitest';

import { getVideoFrameCopyNotice } from './PreviewWidgetView';
import { getPreviewSelectedPage, mergePreviewBoardItems } from './usePreviewNavigation';

describe('getPreviewSelectedPage', () => {
  const selectedImageQuery = {
    boardId: 'none',
    galleryView: 'images' as const,
    imageOrderDir: 'DESC' as const,
    itemBoard: false,
    mediaKind: null,
    page: 3,
    paginationMode: 'infinite' as const,
    searchTerm: '',
    semanticKey: 'text:sunset',
    starredOnly: false,
  };

  it('centers matching semantic navigation on the selected result page', () => {
    expect(
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationSearchTerm: '',
        navigationStarredOnly: false,
        navigationBoardId: 'none',
        navigationMediaKind: null,
        navigationSemanticKey: 'text:sunset',
        selectedImageQuery,
      })
    ).toBe(3);
  });

  it('does not reuse a result position after the semantic query changes', () => {
    expect(
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationSearchTerm: '',
        navigationStarredOnly: false,
        navigationBoardId: 'none',
        navigationMediaKind: null,
        navigationSemanticKey: 'text:dawn',
        selectedImageQuery,
      })
    ).toBe(0);

    expect(
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationSearchTerm: '',
        navigationStarredOnly: false,
        navigationBoardId: 'different-board',
        navigationMediaKind: null,
        navigationSemanticKey: 'text:sunset',
        selectedImageQuery,
      })
    ).toBe(0);
  });

  it('reuses a ranked page only while the ranking navigates the media kind it was stamped in', () => {
    const pageFor = (stamped: 'image' | 'video' | null, navigated: 'image' | 'video' | null) =>
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationSearchTerm: '',
        navigationStarredOnly: false,
        navigationBoardId: 'none',
        navigationMediaKind: navigated,
        navigationSemanticKey: 'text:sunset',
        selectedImageQuery: { ...selectedImageQuery, mediaKind: stamped },
      });

    expect(pageFor(null, null)).toBe(3);
    expect(pageFor('video', 'video')).toBe(3);
    expect(pageFor(null, 'video')).toBe(0);
    expect(pageFor('video', null)).toBe(0);
    expect(pageFor('image', 'video')).toBe(0);
  });

  it('follows the filtered ranking when the description stays the same', () => {
    const pageFor = (navigationSearchTerm: string, navigationStarredOnly: boolean) =>
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationBoardId: 'none',
        navigationMediaKind: null,
        navigationSemanticKey: 'text:sunset',
        navigationSearchTerm,
        navigationStarredOnly,
        selectedImageQuery: { ...selectedImageQuery, searchTerm: 'from:7d', starredOnly: true },
      });
    expect(pageFor('from:7d', true)).toBe(3);
    expect(pageFor('from:7d', false)).toBe(0);
    expect(pageFor('date:today', true)).toBe(0);
  });

  it('keeps an ordinary listing on its stamped page, whose media kind it navigates', () => {
    expect(
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationSearchTerm: '',
        navigationStarredOnly: false,
        navigationBoardId: 'none',
        navigationMediaKind: 'video',
        navigationSemanticKey: '',
        selectedImageQuery: { ...selectedImageQuery, mediaKind: 'video', semanticKey: null },
      })
    ).toBe(3);
  });

  it('does not reinterpret a semantic result page as an ordinary board page', () => {
    expect(
      getPreviewSelectedPage({
        galleryPage: 0,
        navigationSearchTerm: '',
        navigationStarredOnly: false,
        navigationBoardId: 'none',
        navigationMediaKind: null,
        navigationSemanticKey: '',
        selectedImageQuery,
      })
    ).toBe(0);
  });
});

describe('mergePreviewBoardItems', () => {
  const item = (kind: GalleryItem['kind'], name: string, createdAt: string, starred = false): GalleryItem => {
    const base = {
      boardId: 'none',
      category: 'general' as const,
      createdAt,
      fullUrl: `/${kind}/${name}`,
      height: 64,
      isIntermediate: false,
      name,
      starred,
      thumbnailUrl: `/${kind}/${name}/thumbnail`,
      width: 64,
    };

    return kind === 'video' ? { ...base, durationSeconds: 1, kind } : { ...base, kind };
  };

  it('deduplicates and chronologically merges optimistic items in either direction', () => {
    const oldest = item('image', 'oldest', '2026-07-21T00:00:01.000Z');
    const middle = item('image', 'middle', '2026-07-21T00:00:02.000Z');
    const newest = item('image', 'newest', '2026-07-21T00:00:03.000Z');

    expect(mergePreviewBoardItems([newest, oldest], [middle, newest], 'DESC')).toEqual([newest, middle, oldest]);
    expect(mergePreviewBoardItems([oldest, newest], [middle, oldest], 'ASC')).toEqual([oldest, middle, newest]);
  });

  it('preserves relevance order for a ranked list', () => {
    const first = item('image', 'first', '2026-07-21T00:00:01.000Z');
    const second = item('image', 'second', '2026-07-21T00:00:03.000Z', true);
    const third = item('image', 'third', '2026-07-21T00:00:02.000Z');
    const optimistic = item('image', 'optimistic', '2026-07-21T00:00:09.000Z');

    expect(mergePreviewBoardItems([first, second, third], [], 'DESC', { isRanked: true })).toEqual([
      first,
      second,
      third,
    ]);
    expect(mergePreviewBoardItems([first, second, third], [optimistic], 'DESC')).toEqual([
      optimistic,
      second,
      third,
      first,
    ]);
  });

  it('anchors a selection that the ranking does not contain, rather than losing the cursor', () => {
    const ranked = item('image', 'ranked', '2026-07-21T00:00:01.000Z');
    const outsider = item('image', 'outsider', '2026-07-21T00:00:09.000Z');

    expect(mergePreviewBoardItems([ranked], [outsider], 'DESC', { isRanked: true })).toEqual([outsider, ranked]);
    expect(mergePreviewBoardItems([ranked], [ranked], 'DESC', { isRanked: true })).toEqual([ranked]);
  });

  it('merges chronologically past starred items', () => {
    const starred = item('video', 'starred', '2026-07-21T00:00:01.000Z', true);
    const optimistic = item('image', 'optimistic', '2026-07-21T00:00:03.000Z');
    const existing = item('video', 'existing', '2026-07-21T00:00:02.000Z');

    expect(mergePreviewBoardItems([starred, existing], [optimistic], 'DESC')).toEqual([optimistic, existing, starred]);
  });

  it('uses the server kind/name tie-breakers for equal timestamps in both directions', () => {
    const createdAt = '2026-07-21T00:00:01.000Z';
    const imageA = item('image', 'a', createdAt);
    const imageZ = item('image', 'z', createdAt);
    const videoA = item('video', 'a', createdAt);
    const videoZ = item('video', 'z', createdAt);

    expect(mergePreviewBoardItems([videoA, imageZ], [videoZ, imageA], 'ASC')).toEqual([imageA, imageZ, videoA, videoZ]);
    expect(mergePreviewBoardItems([imageA, videoZ], [imageZ, videoA], 'DESC')).toEqual([
      videoZ,
      videoA,
      imageZ,
      imageA,
    ]);
  });

  it('keeps same-name media independent and bounds the merged Gallery window', () => {
    const backend = Array.from({ length: GALLERY_MAX_ROWS }, (_, index) =>
      item('image', `backend-${index}`, new Date(index * 1_000).toISOString())
    );
    const optimistic = Array.from({ length: 60 }, (_, index) =>
      item('video', `optimistic-${index}`, new Date((GALLERY_MAX_ROWS + index) * 1_000).toISOString())
    );
    backend[GALLERY_MAX_ROWS - 1] = item('image', 'shared', new Date((GALLERY_MAX_ROWS - 1) * 1_000).toISOString());
    optimistic[0] = item('video', 'shared', new Date((GALLERY_MAX_ROWS + 1) * 1_000).toISOString());

    const merged = mergePreviewBoardItems(backend, optimistic, 'DESC');

    expect(merged).toHaveLength(GALLERY_MAX_ROWS);
    expect(merged[0]?.name).toBe('optimistic-59');
    expect(merged).toContainEqual(expect.objectContaining({ kind: 'image', name: 'shared' }));
    expect(merged).toContainEqual(expect.objectContaining({ kind: 'video', name: 'shared' }));
  });
});

describe('getVideoFrameCopyNotice', () => {
  it.each([
    [{ ok: true } as const, 'success', 'common.videoPlayer.copyCurrentFrameSuccess'],
    [{ ok: false, reason: 'unsupported' } as const, 'error', 'common.videoPlayer.copyCurrentFrameUnsupported'],
    [{ ok: false, reason: 'not-ready' } as const, 'error', 'common.videoPlayer.copyCurrentFrameNotReady'],
    [{ ok: false, reason: 'draw-failed' } as const, 'error', 'common.videoPlayer.copyCurrentFrameDrawFailed'],
    [{ ok: false, reason: 'encode-failed' } as const, 'error', 'common.videoPlayer.copyCurrentFrameEncodeFailed'],
    [{ ok: false, reason: 'clipboard-failed' } as const, 'error', 'common.videoPlayer.copyCurrentFrameWriteFailed'],
    [{ ok: false, reason: 'stale' } as const, 'error', 'common.videoPlayer.copyCurrentFrameStale'],
  ])('maps %o to one localized notification', (result, kind, key) => {
    expect(getVideoFrameCopyNotice(result, (translationKey) => translationKey)).toEqual({ kind, title: key });
  });
});
