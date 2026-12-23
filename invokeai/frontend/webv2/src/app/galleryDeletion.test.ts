import type { GalleryImageItem } from '@features/gallery/contracts';
import type { GalleryDeletion } from '@features/gallery/queries';

import { QueryClient } from '@tanstack/react-query';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { describe, expect, it, vi } from 'vitest';

import { applyGalleryDeletion } from './GalleryRealtimeRuntime';

const BOARD = 'board-1';
const image = (name: string): GalleryImageItem => ({
  boardId: BOARD,
  category: 'general',
  createdAt: '2026-07-30T00:00:00.000Z',
  fullUrl: `/${name}/full`,
  height: 64,
  isIntermediate: false,
  kind: 'image',
  name,
  starred: false,
  thumbnailUrl: `/${name}/thumbnail`,
  width: 64,
});
const still = (image_name: string) => ({ height: 64, image_name, width: 64 });
const clip = (video_name: string) => ({
  endFrame: 9,
  fps: 24,
  height: 64,
  numFrames: 10,
  startFrame: 0,
  video_name,
  width: 64,
});

const setup = () => {
  const store = createWorkbenchStore();
  const { gallery, projects, widgets } = store.commands;
  const queryClient = new QueryClient();
  const persistence = { applyWithoutSaving: vi.fn((_getProjects: unknown, change: () => void) => change()) };

  projects.create();
  const projectIds = store.getSnapshot().projects.map((project) => project.id);

  for (const projectId of projectIds) {
    gallery.selectItem(image('gone.png'), projectId);
    widgets.patchValues('gallery', { autoAddBoardId: BOARD, selectedBoardId: BOARD }, projectId, 'system');
    widgets.patchValues('upscale', { inputImage: still('gone.png') }, projectId, 'system');
    widgets.patchValues(
      'video',
      {
        firstFrameImage: still('gone.png'),
        lastFrameImage: still('kept.png'),
        references: [
          { detail: 'max', image: still('gone.png'), kind: 'image' },
          { detail: 'max', image: still('kept.png'), kind: 'image' },
          { clip: clip('gone.mp4'), conditioning: 'video', kind: 'video' },
        ],
        sourceVideo: clip('gone.mp4'),
      },
      projectId,
      'system'
    );
  }

  return {
    apply: (deletion: Partial<GalleryDeletion>) =>
      applyGalleryDeletion(
        { persistence, queryClient, store },
        { deletedBoardId: null, imageNames: [], isOwn: false, videoNames: [], ...deletion }
      ),
    gallery,
    persistence,
    projectIds,
    queryClient,
    store,
    values: (widgetId: 'gallery' | 'upscale' | 'video') =>
      store.getSnapshot().projects.map((project) => getProjectWidgetValues(project, widgetId)),
  };
};

describe('a deletion the server announces', () => {
  it.each([
    ['delete_media', null, BOARD],
    ['delete_board', BOARD, 'none'],
  ])('%s clears the media from every open project, and again changes nothing', (_tool, deletedBoardId, board) => {
    const { apply, store, values } = setup();
    const deletion = { deletedBoardId, imageNames: ['gone.png'], videoNames: ['gone.mp4'] };

    apply(deletion);

    expect(values('gallery')).toHaveLength(2);
    for (const gallery of values('gallery')) {
      expect(gallery).toMatchObject({ selectedBoardId: board, selectedImage: null, selectedImageName: null });
      expect(gallery.autoAddBoardId).toBe(deletedBoardId ? null : BOARD);
    }
    for (const upscale of values('upscale')) {
      expect(upscale.inputImage).toBeNull();
    }
    for (const video of values('video')) {
      expect(video).toMatchObject({
        firstFrameImage: null,
        lastFrameImage: { image_name: 'kept.png' },
        references: [{ image: { image_name: 'kept.png' } }],
        sourceVideo: null,
      });
    }

    const settled = store.getSnapshot().projects;

    apply(deletion);
    expect(store.getSnapshot().projects).toBe(settled);
  });

  it('keeps the selection of a board deleted without its media, off the board', () => {
    const { apply, values } = setup();

    apply({ deletedBoardId: BOARD });

    for (const gallery of values('gallery')) {
      expect(gallery).toMatchObject({ selectedBoardId: 'none', selectedImage: { boardId: 'none', name: 'gone.png' } });
    }
  });

  it("keeps the comparison this tab's own deletion holds for its successor, and closes any other", () => {
    const { apply, gallery, projectIds, values } = setup();
    const [here, elsewhere] = projectIds;

    for (const projectId of projectIds) {
      gallery.setCompareItem(image('reference.png'), projectId);
    }
    gallery.removeItems(['image:gone.png'], { keepComparisonForSuccessor: true, projectId: here });
    // Selected again meanwhile, so there the announcement is what closes the comparison.
    gallery.selectItem(image('gone.png'), elsewhere);
    gallery.setCompareItem(image('reference.png'), elsewhere);

    apply({ imageNames: ['gone.png'] });

    expect(values('gallery').map(({ compareImage }) => (compareImage as { name: string } | null)?.name)).toEqual([
      'reference.png',
      undefined,
    ]);
  });

  it('saves only what a deletion of its own changed', () => {
    const { apply, persistence, values } = setup();

    apply({ deletedBoardId: BOARD, imageNames: ['gone.png'], isOwn: true });
    expect(persistence.applyWithoutSaving).not.toHaveBeenCalled();
    expect(values('gallery')[0]).toMatchObject({ selectedBoardId: 'none', selectedImage: null });

    apply({ videoNames: ['gone.mp4'] });
    expect(persistence.applyWithoutSaving).toHaveBeenCalledOnce();
    expect(values('video')[0]).toMatchObject({ sourceVideo: null });
  });
});
