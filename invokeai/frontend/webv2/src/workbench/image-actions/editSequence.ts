import type { GalleryMediaMetadata, GalleryVideoItem } from '@features/gallery';

import { galleryItems } from '@features/gallery';
import { galleryKeys } from '@features/gallery/queries';
import { parseSequenceDocument } from '@features/sequence';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { useQuery } from '@tanstack/react-query';
import { getProjectLibrary, refreshProjectLibrary, useProjectLibrarySelector } from '@workbench/projects/library';
import { useProjectActions } from '@workbench/projects/useProjectActions';
import { useWorkbenchCommands, useWorkbenchQueries } from '@workbench/WorkbenchContext';
import { useCallback } from 'react';

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

/** The frozen document a sequence render was made from; null for any other video. */
export const readRenderedSequence = (
  metadata: GalleryMediaMetadata | null | undefined
): Record<string, unknown> | null => {
  const render = metadata?.sequence_render;
  const sequence = isRecord(render) ? render.sequence : null;
  return isRecord(sequence) ? sequence : null;
};

/**
 * Edit sequence on a rendered video: opens the project that made it in Video Edit when the user can open it, else
 * restores the frozen sequence as a new project when this build can read it (`none` otherwise). Null until known.
 */
export const useEditSequence = (item: GalleryVideoItem, sequence: Record<string, unknown>) => {
  const owner = captureAccountScope();
  const commands = useWorkbenchCommands();
  const queries = useWorkbenchQueries();
  const { openProject } = useProjectActions();
  const summaries = useProjectLibrarySelector((snapshot) => snapshot.summaries);
  const projectQuery = useQuery({
    queryFn: async ({ signal }) => {
      const [record] = await Promise.all([
        galleryItems.resolve({ kind: 'video', name: item.name }, AbortSignal.any([signal, owner.signal])),
        // The library lists the projects this account can open; Home and the project switcher load it.
        getProjectLibrary().status === 'ready' ? null : refreshProjectLibrary(),
      ]);
      assertAccountScopeCurrent(owner);
      const projectId = record.kind === 'video' ? (record.projectId ?? null) : null;
      // A listing loaded earlier can predate the project (made or shared since); read it again once before Restore.
      if (
        projectId !== null &&
        !queries.getProject(projectId) &&
        !getProjectLibrary().summaries.some((summary) => summary.id === projectId)
      ) {
        await refreshProjectLibrary();
        assertAccountScopeCurrent(owner);
      }
      return projectId;
    },
    queryKey: galleryKeys.videoProject(owner, item.name),
    retry: false,
    // A video's project never changes; whether it can be opened is checked again by opening it.
    staleTime: Infinity,
  });
  const projectId = projectQuery.data ?? null;
  const name =
    projectId === null
      ? null
      : (queries.getProject(projectId)?.name ?? summaries.find((summary) => summary.id === projectId)?.name ?? null);

  const open = useCallback(async () => {
    if (projectId === null || name === null) {
      return;
    }
    await openProject(projectId, name);
    // Opening reports its own failure; the preset changes only for the project it opened.
    if (queries.getSnapshot().activeProject.id === projectId) {
      void commands.layout.activatePreset('video-edit');
    }
  }, [commands, name, openProject, projectId, queries]);

  // Only a sequence this build reads is restored; a broken or newer one would be a project the timeline cannot edit.
  const restorable = parseSequenceDocument(sequence).ok;
  const restore = useCallback(() => {
    const project = commands.projects.create();
    commands.sequence.set(project.id, structuredClone(sequence));
    void commands.layout.activatePreset('video-edit');
  }, [commands, sequence]);

  if (!projectQuery.isSuccess) {
    return null;
  }
  if (name !== null) {
    return { kind: 'open', run: open } as const;
  }
  return restorable ? ({ kind: 'restore', run: restore } as const) : ({ kind: 'none' } as const);
};
