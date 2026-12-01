import type { InstructUiAdapter } from '@features/instruct';
import type { EditRun } from '@workbench/editSubmission';
import type { WorkbenchQueueItem } from '@workbench/queueHistoryContracts';
import type { ReactNode } from 'react';

import { getGalleryAutoAddBoardId } from '@features/gallery/contracts';
import { uploadGalleryFiles } from '@features/gallery/picker';
import { canAddToCachedGalleryBoard, ensureGalleryBoardDestinations } from '@features/gallery/queries';
import {
  getReferenceNumber,
  InstructUiProvider,
  createDefaultInstructValues,
  normalizeInstructValues,
  resolveInstructPatch,
  syncInstructValuesWithModels,
} from '@features/instruct';
import { getModelsSnapshot, useModelsSelector } from '@features/models';
import {
  getArchitectureCapabilitiesSnapshot,
  useArchitectureCapabilitiesSelector,
} from '@features/models/architecturesStore';
import { getDeterminateProgressFraction } from '@features/queue/contracts';
import { useItemProgress } from '@features/queue/react';
import { createLogger } from '@platform/logging/logger';
import { useQueryClient } from '@tanstack/react-query';
import { submitActiveInvocation } from '@workbench/activeInvocationSubmission';
import { hasUnreadableEditHistory } from '@workbench/editEntry';
import { getEditRunImageNames, resolveEditRun, toInstructTreeView } from '@workbench/editSubmission';
import { getNodeItemIds } from '@workbench/editTreeRouting';
import { formatHotkeyLabel } from '@workbench/hotkeys/keys';
import { useFindGalleryItem } from '@workbench/image-actions/useFindGalleryItem';
import { getEditableEditTree, getEditNode, listEditImageNames } from '@workbench/projectEditTree';
import { getProjectSyncSnapshot } from '@workbench/projects/syncStore';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { describeCanvasInvocationFailure } from '@workbench/widgets/canvas/invoke/canvasInvocationFailure';
import { getProjectWidgetInstance, getProjectWidgetValues } from '@workbench/widgetState';
import {
  useActiveProjectSelector,
  useWidgetValuesSelector,
  useWorkbenchCommands,
  useWorkbenchQueries,
} from '@workbench/WorkbenchContext';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

type StepRuns = InstructUiAdapter['stepRuns'];

const EMPTY_RUNS: StepRuns = {};
const EMPTY_NAMES: ReadonlySet<string> = new Set();
const PASTE_SHORTCUT = formatHotkeyLabel('mod+v');
const instructLogger = createLogger({ area: 'instruct', namespace: 'generation' });

/** Each unfinished Edit step's run: waiting for a slot or executing. */
const getStepRuns = (items: readonly WorkbenchQueueItem[]): StepRuns => {
  const runs: Record<string, 'queued' | 'running'> = {};

  for (const item of items) {
    const submission = (item.snapshot as Partial<WorkbenchQueueItem['snapshot']>).backendSubmission;

    if (
      submission?.kind === 'generate' &&
      submission.edit &&
      (item.status === 'pending' || item.status === 'running')
    ) {
      runs[submission.edit.stepId] = item.status === 'running' ? 'running' : 'queued';
    }
  }

  return Object.keys(runs).length === 0 ? EMPTY_RUNS : runs;
};

const ItemProgress: InstructUiAdapter['ItemProgress'] = ({ children, itemId }) => {
  const progress = useItemProgress(itemId);

  // Zero is still starting up, the same as everywhere else progress shows.
  return children(progress && { ...progress, percentage: getDeterminateProgressFraction(progress.percentage) });
};

const areRunsEqual = (left: Readonly<Record<string, unknown>>, right: Readonly<Record<string, unknown>>): boolean => {
  const keys = Object.keys(left);

  return keys.length === Object.keys(right).length && keys.every((key) => left[key] === right[key]);
};

/** Which models can edit depends on the architecture table too, so nothing is judged before both have arrived. */
const getLoadedModels = () => {
  const snapshot = getModelsSnapshot();

  return snapshot.status === 'loaded' && getArchitectureCapabilitiesSnapshot().status === 'loaded'
    ? snapshot.models
    : undefined;
};

/** The stored values as the installed models allow them; before the catalog loads, as stored. */
const readSyncedValues = (raw: Record<string, unknown>) => {
  const values = normalizeInstructValues(raw);
  const models = getLoadedModels();

  return models ? syncInstructValuesWithModels(values, models) : values;
};

/** Edit owns its instruction, references and settings in widget values and its history in the project's edit tree. */
export const InstructUiAdapterProvider = ({ children }: { children: ReactNode }) => {
  const project = useActiveProjectSelector(
    (activeProject) => ({
      editTree: activeProject.editTree,
      projectId: activeProject.id,
      rawValues: getProjectWidgetInstance(activeProject, 'instruct')?.state.values ?? {},
      nodeItemIds: getNodeItemIds(activeProject.queue.items),
      stepRuns: getStepRuns(activeProject.queue.items),
    }),
    (left, right) =>
      left.projectId === right.projectId &&
      left.rawValues === right.rawValues &&
      left.editTree === right.editTree &&
      areRunsEqual(left.stepRuns, right.stepRuns) &&
      areRunsEqual(left.nodeItemIds, right.nodeItemIds)
  );
  const { nodeItemIds, projectId, rawValues, stepRuns } = project;
  const antialiasProgressImages = useWorkbenchPreferenceSelector((preferences) => preferences.antialiasProgressImages);
  const galleryValues = useWidgetValuesSelector('gallery', (values) => values, Object.is);
  const commands = useWorkbenchCommands();
  const queries = useWorkbenchQueries();
  const queryClient = useQueryClient();
  const models = useModelsSelector((snapshot) => snapshot.models);
  const modelsStatus = useModelsSelector((snapshot) => snapshot.status);
  const capabilitiesStatus = useArchitectureCapabilitiesSelector((snapshot) => snapshot.status);
  const findInGallery = useFindGalleryItem();
  const { t } = useTranslation();
  const tree = useMemo(() => {
    const editable = getEditableEditTree(project.editTree);

    return editable ? toInstructTreeView(editable) : null;
  }, [project.editTree]);
  const values = useMemo(() => {
    const stored = normalizeInstructValues(rawValues);

    return modelsStatus === 'loaded' && capabilitiesStatus === 'loaded'
      ? syncInstructValuesWithModels(stored, models)
      : stored;
  }, [capabilitiesStatus, models, modelsStatus, rawValues]);

  // What the panel shows right after a reset: the stored defaults, followed to the installed models like any value.
  const canReset = useMemo(() => {
    const defaults =
      modelsStatus === 'loaded' && capabilitiesStatus === 'loaded'
        ? syncInstructValuesWithModels(createDefaultInstructValues(), models)
        : createDefaultInstructValues();

    return project.editTree !== undefined || JSON.stringify(values) !== JSON.stringify(defaults);
  }, [capabilitiesStatus, models, modelsStatus, project.editTree, values]);
  const reset = useCallback<InstructUiAdapter['reset']>(
    () => commands.edit.reset({ projectId }),
    [commands, projectId]
  );
  const patchValues = useCallback<InstructUiAdapter['patchValues']>(
    (patch) =>
      commands.widgets.patchValues(
        'instruct',
        // The panel shows the synced values, so a patch computed from them starts from them too: from the stored ones,
        // a fresh project (no model stored yet) would drop every settings change.
        typeof patch === 'function'
          ? (current) => ({ ...resolveInstructPatch(current, patch, getLoadedModels()) })
          : patch,
        projectId
      ),
    [commands, projectId]
  );
  const readValues = useCallback<InstructUiAdapter['readValues']>(() => {
    const target = queries.getProject(projectId);

    return readSyncedValues(target ? getProjectWidgetValues(target, 'instruct') : {});
  }, [projectId, queries]);
  const reportError = useCallback<InstructUiAdapter['reportError']>(
    (message) => commands.notifications.reportError({ area: 'instruct', message, namespace: 'generation' }),
    [commands]
  );
  const [missing, setMissing] = useState<{ names: ReadonlySet<string>; projectId: string }>({
    names: new Set(),
    projectId,
  });
  const missingImages = missing.projectId === projectId ? missing.names : EMPTY_NAMES;
  const submitRoute = useCallback(
    (editRun?: EditRun) =>
      submitActiveInvocation({
        commands,
        ...(editRun ? { editRun } : {}),
        formatCanvasInvocationFailure: (failure) => describeCanvasInvocationFailure(t, failure),
        formatUpscaleMetadataFailure: (name) => t('widgets.gallery.itemActions.upscale.metadataFailed', { name }),
        getModels: getLoadedModels,
        queries,
        sourceId: 'instruct',
      }),
    [commands, queries, t]
  );
  const submit = useCallback<InstructUiAdapter['submit']>(async () => {
    const target = queries.getProject(projectId);
    const { references } = target ? readSyncedValues(getProjectWidgetValues(target, 'instruct')) : values;
    const unavailable = references.findIndex((reference) => missingImages.has(reference.image_name));

    // Leaving one out would shift the numbers the instruction refers to ("Image 3"), so the step waits for the user.
    if (unavailable >= 0) {
      reportError(t('widgets.instruct.referenceUnavailable', { number: getReferenceNumber(unavailable) }));

      return;
    }

    await submitRoute();
  }, [missingImages, projectId, queries, reportError, submitRoute, t, values]);
  const cancelStep = useCallback<InstructUiAdapter['cancelStep']>(
    (stepId) => {
      const item = queries.getProject(projectId)?.queue.items.find((candidate) => {
        const submission = (candidate.snapshot as Partial<WorkbenchQueueItem['snapshot']>).backendSubmission;

        return submission?.kind === 'generate' && submission.edit?.stepId === stepId;
      });

      if (item) {
        commands.queue.cancel(projectId, item.id, null);
      }
    },
    [commands, projectId, queries]
  );
  const runAgain = useCallback<InstructUiAdapter['runAgain']>(
    async (nodeId) => {
      const target = queries.getProject(projectId);
      const editable = target ? getEditableEditTree(target.editTree) : null;
      const node = editable ? getEditNode(editable, nodeId) : undefined;

      if (!editable || !node?.parentId) {
        return;
      }

      // The step's own references and mask; their sizes are read again.
      let resolution: ReturnType<typeof resolveEditRun>;

      try {
        const names = getEditRunImageNames(node);
        const found = names.length
          ? await import('@features/gallery').then(({ galleryImages }) => galleryImages.resolveMany(names))
          : [];

        resolution = resolveEditRun(editable, node, found);
      } catch {
        reportError(t('widgets.instruct.rerunFailed'));

        return;
      }

      if (resolution?.kind === 'referenceUnavailable') {
        reportError(t('widgets.instruct.rerunReferenceUnavailable', { number: getReferenceNumber(resolution.index) }));
      } else if (resolution?.kind === 'maskUnavailable') {
        reportError(t('widgets.instruct.rerunMaskUnavailable'));
      } else if (resolution) {
        // The step is built from the node itself; the composer, its references and its continue point are not touched.
        // The settings are the ones the panel holds now.
        await submitRoute(resolution.run);
      }
    },
    [projectId, queries, reportError, submitRoute, t]
  );
  const getUploadBoardId = useCallback(async () => {
    const pending = ensureGalleryBoardDestinations(queryClient);

    if (pending) {
      await pending;
    }

    return (
      getGalleryAutoAddBoardId(galleryValues, (boardId) => canAddToCachedGalleryBoard(boardId, queryClient)) ?? 'none'
    );
  }, [galleryValues, queryClient]);
  const uploadFile = useCallback<InstructUiAdapter['uploadFile']>(
    async (file) => {
      const selectedBoardId = await getUploadBoardId();
      const [item] = await uploadGalleryFiles([file], {
        boards: [],
        notifications: {
          add: (notification) => commands.notifications.add(notification),
          reportError: commands.notifications.reportError,
        },
        queryClient,
        selectedBoardId,
        t,
      });

      return item?.kind === 'image' ? { height: item.height, image_name: item.name, width: item.width } : null;
    },
    [commands, getUploadBoardId, queryClient, t]
  );
  const uploadMask = useCallback<InstructUiAdapter['uploadMask']>(
    async (blob) => {
      try {
        const { galleryTransfers } = await import('@features/gallery');
        const uploaded = await galleryTransfers.uploadUnlisted(
          new File([blob], 'edit-mask.png', { type: 'image/png' })
        );

        commands.edit.rememberUnsentMask(projectId, uploaded.imageName);

        return { height: uploaded.height, image_name: uploaded.imageName, width: uploaded.width };
      } catch (error) {
        if (error instanceof Error && error.name === 'AbortError') {
          return null;
        }
        reportError(t('widgets.instruct.maskUploadFailed'));

        return null;
      }
    },
    [commands, projectId, reportError, t]
  );
  const discardMask = useCallback<InstructUiAdapter['discardMask']>(
    (imageName) => {
      if (!queries.isUnsentEditMask(projectId, imageName)) {
        return;
      }

      // Asked once: a mask found in use stays, as one whose check or delete fails does.
      commands.edit.forgetUnsentMask(projectId, imageName);
      const refs = [{ kind: 'image', name: imageName }] as const;
      // The checks the gallery's own deletion runs: saved documents, workflows, the queue and other accounts on the
      // server, and every project loaded in this tab as it is now (a copy shares the mask by name).
      const host = {
        getLoadedProjects: () => queries.getSnapshot().projects,
        getSyncBase: (targetProjectId: string) => getProjectSyncSnapshot().projects[targetProjectId],
        openProjectId: projectId,
      };
      const warn = (message: string, details: { error?: unknown; imageNames?: string[] }) =>
        instructLogger.warn({
          ...(details.error === undefined ? {} : { error: details.error }),
          ...(details.imageNames ? { context: { imageNames: details.imageNames } } : {}),
          message,
          name: 'instruct.mask-discard-failed',
        });

      void Promise.all([
        import('@workbench/image-actions/mediaUsageReport'),
        import('@features/gallery/mediaUsage'),
        import('@features/gallery'),
      ])
        .then(async ([{ isUsedInLoadedProjects, resolveMediaUsage }, { isGalleryMediaUnused }, gallery]) => {
          const report = await resolveMediaUsage({ kind: 'items', refs }, host);

          // The answer can be seconds old: a use added in this tab since keeps it too.
          if (!isGalleryMediaUnused(report) || isUsedInLoadedProjects(refs, host)) {
            return;
          }

          const { failedImageNames } = await gallery.galleryOrganization.deleteImages([imageName]);

          if (failedImageNames.length > 0) {
            warn('A replaced Edit mask could not be deleted.', { imageNames: failedImageNames });
          }
        })
        // Left on the server, unlisted: nothing the user sees depends on it.
        .catch((error: unknown) => warn('A replaced Edit mask could not be checked or deleted.', { error }));
    },
    [commands, projectId, queries]
  );
  const openImage = useCallback<InstructUiAdapter['openImage']>(
    (imageName) => findInGallery({ kind: 'image', name: imageName }),
    [findInGallery]
  );
  const abandonStep = useCallback<InstructUiAdapter['abandonStep']>(
    (stepId) => commands.edit.abandonStep({ projectId, stepId }),
    [commands, projectId]
  );
  const selectChild = useCallback<InstructUiAdapter['selectChild']>(
    (branchId, childId) => commands.edit.selectChild({ branchId, childId, projectId }),
    [commands, projectId]
  );
  const startFromImage = useCallback<InstructUiAdapter['startFromImage']>(
    (image) =>
      commands.edit.start({
        projectId,
        source: { height: image.height, imageName: image.image_name, width: image.width },
      }),
    [commands, projectId]
  );
  // Names already looked up per project, so a name is asked about once, however often the history changes.
  const lookedUp = useRef(new Map<string, Set<string>>());
  const namesKey = useMemo(() => {
    const editable = getEditableEditTree(project.editTree);
    const names = new Set([
      ...(editable ? listEditImageNames(editable) : []),
      // The composer's references and mask too: one that is not available blocks the step.
      ...values.references.map((reference) => reference.image_name),
      ...(values.mask ? [values.mask.image_name] : []),
    ]);

    return [...names].join('|');
  }, [project.editTree, values.mask, values.references]);

  // Images the gallery does not return (deleted elsewhere, or not shown to this user: the lookup cannot tell) are only
  // remembered for this session. Nothing is written to the project: a hidden image is not a deleted one.
  useEffect(() => {
    const done = lookedUp.current.get(projectId) ?? new Set<string>();
    const names = namesKey ? namesKey.split('|').filter((name) => !done.has(name)) : [];

    if (names.length === 0) {
      return;
    }

    names.forEach((name) => done.add(name));
    lookedUp.current.set(projectId, done);
    void import('@features/gallery')
      .then(async ({ GALLERY_REQUEST_MAX_NAMES, galleryImages }) => {
        const found = new Set<string>();

        for (let offset = 0; offset < names.length; offset += GALLERY_REQUEST_MAX_NAMES) {
          const batch = await galleryImages.resolveMany(names.slice(offset, offset + GALLERY_REQUEST_MAX_NAMES));

          batch.forEach((entry) => found.add(entry.imageName));
        }

        const gone = names.filter((name) => !found.has(name));

        if (gone.length > 0) {
          setMissing((previous) => ({
            names: new Set([...(previous.projectId === projectId ? previous.names : []), ...gone]),
            projectId,
          }));
        }
      })
      // A failed lookup says nothing about the images: ask again when the names next change.
      .catch(() => names.forEach((name) => done.delete(name)));
  }, [namesKey, projectId]);

  const hasUnreadableHistory = hasUnreadableEditHistory({ editTree: project.editTree });
  const adapter = useMemo<InstructUiAdapter>(
    () => ({
      abandonStep,
      antialiasProgressImages,
      canReset,
      hasUnreadableHistory,
      missingImages,
      cancelStep,
      discardMask,
      nodeItemIds,
      openImage,
      pasteShortcut: PASTE_SHORTCUT,
      patchValues,
      projectId,
      readValues,
      reportError,
      reset,
      runAgain,
      selectChild,
      startFromImage,
      stepRuns,
      submit,
      tree,
      uploadFile,
      uploadMask,
      ItemProgress,
      values,
    }),
    [
      abandonStep,
      antialiasProgressImages,
      canReset,
      hasUnreadableHistory,
      missingImages,
      cancelStep,
      discardMask,
      openImage,
      patchValues,
      projectId,
      readValues,
      reportError,
      reset,
      runAgain,
      selectChild,
      startFromImage,
      stepRuns,
      submit,
      tree,
      uploadFile,
      uploadMask,
      nodeItemIds,
      values,
    ]
  );

  return <InstructUiProvider adapter={adapter}>{children}</InstructUiProvider>;
};
