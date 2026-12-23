import type { GalleryDeletion } from '@features/gallery/queries';
import type { QueryClient } from '@tanstack/react-query';
import type { SyncedWorkbenchPersistence } from '@workbench/projects/syncedPersistence';
import type { WorkbenchInternalStore } from '@workbench/workbenchStore';

import { toGalleryItemKey } from '@features/gallery/contracts';
import { createGalleryRealtimeRuntime, invalidateGallery } from '@features/gallery/queries';
import { getSessionUserId } from '@features/identity';
import { removeDeletedQueueResultImages } from '@features/queue';
import { isWebv2QueueItemOrigin } from '@features/queue/contracts';
import { useMountEffect } from '@platform/react/useMountEffect';
import { socketHub } from '@platform/transport/socketHub';
import { useQueryClient } from '@tanstack/react-query';
import { isEditableHotkeyTarget } from '@workbench/hotkeys/keys';
import { attachExternalGenerationReveal } from '@workbench/image-actions/recallParametersBridge';
import {
  useWorkbenchCommands,
  useWorkbenchInternalStore,
  useWorkbenchPersistenceService,
  useWorkbenchQueries,
} from '@workbench/WorkbenchContext';

/**
 * What deleting media here clears, for a deletion announced by the server, in every open project. This tab's own
 * deletions are announced to it too, before or after their response, so a second run must change nothing. Only the
 * tab whose user deleted the media saves the projects: any other would conflict with it.
 */
export const applyGalleryDeletion = (
  {
    persistence,
    queryClient,
    store,
  }: {
    persistence: Pick<SyncedWorkbenchPersistence, 'applyWithoutSaving'>;
    queryClient: QueryClient;
    store: Pick<WorkbenchInternalStore, 'commands' | 'getState'>;
  },
  { deletedBoardId, imageNames, isOwn, videoNames }: GalleryDeletion
): void => {
  const { gallery } = store.commands;
  const clear = (): void => {
    // First, so the board's own cleanup finds nothing left that would close a comparison waiting for a successor.
    gallery.removeItems(
      [
        ...imageNames.map((name) => toGalleryItemKey({ kind: 'image', name })),
        ...videoNames.map((name) => toGalleryItemKey({ kind: 'video', name })),
      ],
      { keepWaitingComparison: true }
    );

    if (deletedBoardId !== null) {
      gallery.reconcileDeletedBoardOutcome({
        boardId: deletedBoardId,
        deletedBoardImageNames: [],
        deletedBoardVideoNames: [],
        deletedImageNames: [],
        deletedVideoNames: [],
        failedImageNames: [],
        failedVideoNames: [],
      });
    }
  };

  removeDeletedQueueResultImages(queryClient, imageNames);
  if (isOwn) {
    clear();
  } else {
    persistence.applyWithoutSaving(() => store.getState().projects, clear);
  }
};

/**
 * App-owned composition: uploads, gallery changes and own-account socket completions refresh the Gallery in visible tabs. Only external
 * origins whose batch asked for reveal can change Gallery selection.
 */
export const GalleryRealtimeRuntime = () => {
  const queryClient = useQueryClient();
  const commands = useWorkbenchCommands();
  const queries = useWorkbenchQueries();
  const store = useWorkbenchInternalStore();
  const persistence = useWorkbenchPersistenceService();

  useMountEffect(() => {
    const revealer = attachExternalGenerationReveal({
      context: {
        commands,
        // A field keeps focus when the user switches to another window, such as the chatbot beside Invoke.
        isEditingText: () => document.hasFocus() && isEditableHotkeyTarget(document.activeElement),
        isVisible: () => document.visibilityState === 'visible',
        onVisibilityChange: (listener) => {
          document.addEventListener('visibilitychange', listener);
          return () => document.removeEventListener('visibilitychange', listener);
        },
        queries,
        queryClient,
      },
    });
    const runtime = createGalleryRealtimeRuntime({
      backend: socketHub,
      getSessionUserId,
      invalidate: () => invalidateGallery(queryClient),
      isClientQueueItemOrigin: isWebv2QueueItemOrigin,
      onDeletion: (deletion) => applyGalleryDeletion({ persistence, queryClient, store }, deletion),
      onRevealRequest: revealer.request,
      isVisible: () => document.visibilityState === 'visible',
      onVisibilityChange: (listener) => {
        document.addEventListener('visibilitychange', listener);
        return () => document.removeEventListener('visibilitychange', listener);
      },
    });

    runtime.start();

    return () => {
      runtime.dispose();
      revealer.dispose();
    };
  });

  return null;
};
