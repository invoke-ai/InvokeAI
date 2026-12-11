import type { GenerateChangeUi } from '@features/generation/react';
import type { ModelConfig } from '@features/models';
import type { QueryClient } from '@tanstack/react-query';
import type { recallImageIntoProject } from '@workbench/image-actions/executeImageRecall';
import type { addImageAsReferenceImage, sendGalleryImagesToCanvas } from '@workbench/image-actions/useImageActions';
import type { Notify } from '@workbench/useNotify';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import {
  applyGeneratePreset,
  applyGeneratePromptTemplate,
  commitGenerateChangeWithUndo,
  flushGenerateDrafts,
} from '@features/generation/react';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { getProjectWidgetValues } from '@workbench/widgetState';

import type { GenerationCommandDeps } from './generationCommands';
import type { PaletteImageActions } from './paletteProviders';

/** Only what the actions call: importing the whole barrel would keep every re-export alive in the boot chunks. */
export interface ImageActionsModule {
  addImageAsReferenceImage: typeof addImageAsReferenceImage;
  recallImageIntoProject: typeof recallImageIntoProject;
  sendGalleryImagesToCanvas: typeof sendGalleryImagesToCanvas;
}

/** A project's stored Generate values, or null once it is closed. */
export const readProjectGenerateValues = (
  queries: Pick<WorkbenchQueries, 'getProject'>,
  projectId: string
): Record<string, unknown> | null => {
  const project = queries.getProject(projectId);

  return project ? getProjectWidgetValues(project, 'generate') : null;
};

export interface PaletteImageActionDeps {
  commands: WorkbenchCommands;
  queries: WorkbenchQueries;
  /** The gallery's action module, which the editor has loaded already. */
  loadImageActions: () => Promise<ImageActionsModule>;
  /** Settles once the model catalog has loaded or failed; `readModels` then answers. */
  loadModels: () => Promise<void>;
  /** The loaded catalog, or null when it failed to load. */
  readModels: () => ModelConfig[] | null;
  notify: Pick<Notify, 'error' | 'info' | 'success'>;
  /** Opens a widget in the active project. */
  openWidget: (typeId: 'canvas' | 'generate') => void;
  queryClient: QueryClient;
  t: TFunction;
}

interface ImageActionPress {
  owner: ReturnType<typeof captureAccountScope>;
  projectId: string;
}

/**
 * The image results' actions. Each binds the account and the active project at the press and carries them through
 * the module and catalog loads: a switch of account meanwhile drops the action, and a project switch leaves it writing
 * to the project it was pressed in, or dropped if that project closed.
 */
export const createPaletteImageActions = (deps: PaletteImageActionDeps): PaletteImageActions => {
  const { commands, notify, queries, t } = deps;
  /** Opens a widget only while the pressed project is still the one on screen. */
  const openIn = (projectId: string, typeId: 'canvas' | 'generate') => () => {
    if (queries.isActiveProject(projectId)) {
      deps.openWidget(typeId);
    }
  };

  const run = (
    needsModels: boolean,
    action: (module: ImageActionsModule, press: ImageActionPress, models: ModelConfig[]) => Promise<unknown> | void
  ) => {
    const press: ImageActionPress = {
      owner: captureAccountScope(),
      projectId: queries.getSnapshot().activeProject.id,
    };

    void Promise.all([deps.loadImageActions(), needsModels ? deps.loadModels() : undefined])
      .then(([module]) => {
        if (!isAccountScopeCurrent(press.owner) || !queries.getProject(press.projectId)) {
          return;
        }

        const models = deps.readModels();

        if (needsModels && models === null) {
          notify.error(t('models.couldNotLoad'));
          return;
        }

        return action(module, press, models ?? []);
      })
      .catch((error: unknown) => {
        if (isAccountScopeCurrent(press.owner)) {
          commands.notifications.reportError({
            area: 'command-palette',
            message: error instanceof Error ? error.message : String(error),
            namespace: 'gallery',
          });
        }
      });
  };

  return {
    addReferenceImage: (image) =>
      run(true, ({ addImageAsReferenceImage }, { projectId }, models) => {
        const status = addImageAsReferenceImage({
          generateValues: readProjectGenerateValues(queries, projectId) ?? {},
          generation: commands.generation,
          image,
          models,
          openGenerate: openIn(projectId, 'generate'),
          projectId,
        });

        // The gallery's menu item is disabled without room; here the user learns why nothing was added.
        if (status === 'appended') {
          notify.success(t('widgets.canvas.contextMenu.referenceImageAdded'));
        } else if (status === 'full') {
          notify.info(t('widgets.canvas.contextMenu.referenceImageFull'));
        } else {
          notify.info(t('widgets.canvas.contextMenu.referenceImageUnsupported'));
        }
      }),
    recall: (image, kind) =>
      run(true, ({ recallImageIntoProject }, { owner, projectId }, models) =>
        recallImageIntoProject({
          commands,
          // Re-read on every call: recall awaits the image record, and edits made meanwhile must survive.
          getGenerateValues: () => readProjectGenerateValues(queries, projectId) ?? {},
          getProject: () => queries.getProject(projectId) ?? null,
          image,
          kind,
          models,
          openGenerate: openIn(projectId, 'generate'),
          owner,
          projectId,
          queries,
          queryClient: deps.queryClient,
          t,
        })
      ),
    sendToCanvas: (image) =>
      run(false, ({ sendGalleryImagesToCanvas }, { projectId }) =>
        sendGalleryImagesToCanvas({
          commands,
          destination: 'raster',
          images: [image],
          openCanvas: openIn(projectId, 'canvas'),
          projectId,
          queries,
          t,
        })
      ),
  };
};

/**
 * How the typed Generate commands read and write the active project: each run reads fresh values and writes, with its
 * Undo, to the project active at the press.
 */
export const createGenerationCommandActions = ({
  generation,
  locale,
  notify,
  queries,
  readModels,
  t,
}: {
  generation: Pick<WorkbenchCommands['generation'], 'patchSettings'>;
  locale: string | undefined;
  notify: Pick<Notify, 'error' | 'info' | 'undoable'>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>;
  /** The loaded catalog; empty while it loads or after it failed. */
  readModels: () => readonly ModelConfig[];
  t: TFunction;
}): Pick<GenerationCommandDeps, 'applyPreset' | 'applyTemplate' | 'commit' | 'notifyInfo' | 'readContext'> => {
  const ui: GenerateChangeUi = {
    notifications: notify,
    settings: {
      patchGenerateSettings: generation.patchSettings,
      readGenerateValues: (projectId) => readProjectGenerateValues(queries, projectId),
    },
  };
  const getActiveProjectId = () => queries.getSnapshot().activeProject.id;

  return {
    applyPreset: (preset) =>
      void applyGeneratePreset({ locale, models: readModels(), preset, projectId: getActiveProjectId(), t, ui }),
    applyTemplate: (template) => applyGeneratePromptTemplate({ projectId: getActiveProjectId(), t, template, ui }),
    commit: ({ patch, projectId, title }) => commitGenerateChangeWithUndo({ patch, projectId, t, title, ui }),
    notifyInfo: (message) => notify.info(message),
    readContext: () => {
      // Drafts flush first, so a run resolves against what the user sees.
      flushGenerateDrafts();
      const project = queries.getSnapshot().activeProject;

      return {
        currentValues: getProjectWidgetValues(project, 'generate'),
        isCanvasFrame: project.invocation.sourceId === 'canvas',
        models: readModels(),
        projectId: project.id,
      };
    },
  };
};
