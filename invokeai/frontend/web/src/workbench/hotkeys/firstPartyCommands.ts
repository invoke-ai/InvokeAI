import type { GalleryVideoItem } from '@features/gallery';
import type { AccountScope } from '@platform/state/accountLifecycle';
import type { WorkbenchFocusTarget } from '@workbench/focusRegions';
import type { ImageRecallKind } from '@workbench/image-actions/imageRecall';
import type { VideoRecallKind } from '@workbench/image-actions/videoRecall';
import type { ResultDestination } from '@workbench/invocationContracts';
import type { WidgetRegion } from '@workbench/layoutContracts';
import type { Project } from '@workbench/projectContracts';
import type { RegisteredWidget } from '@workbench/widgetContracts';
import type { WorkbenchWidgetCommands } from '@workbench/workbenchStore';

import {
  adjustFocusedPromptAttention,
  flushGenerateDrafts,
  focusPositivePrompt,
  promptHistoryNavigation,
} from '@features/generation/react';
import { ensureModelsLoaded, getModelsSnapshot, openModelManager } from '@features/models';
import { requestQueueAction } from '@features/queue/reveal';
import { useInvocationTemplatesSelector } from '@features/workflow/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { useQueryClient } from '@tanstack/react-query';
import { submitActiveInvocation } from '@workbench/activeInvocationSubmission';
import { useWorkbenchFocus, useWorkbenchFocusTarget } from '@workbench/focusRegions';
import { builtInLayoutPresetDescriptors } from '@workbench/layoutPresets';
import { toggleCommandPalette } from '@workbench/palette/paletteStore';
import { openWorkbenchSettings } from '@workbench/settings/settingsDialogStore';
import { getWorkbenchPreferences } from '@workbench/settings/store';
import { openProjectSwitcher } from '@workbench/shell/topbar/projectSwitcherStore';
import { openWidgetsDialog } from '@workbench/shell/widgetsDialogStore';
import {
  cycleRegionWidget,
  getOpenableWidgetPlacement,
  openWidgetPlacement,
  revealWidgetBeside,
  toggleCenterPreview,
} from '@workbench/widgetPlacementCommands';
import { getWidgetPlacementProject } from '@workbench/widgetPlacementMeta';
import { getWidgetsForRegion } from '@workbench/widgetRegistry';
import { describeCanvasInvocationFailure } from '@workbench/widgets/canvas/invoke/canvasInvocationFailure';
import { getPreviewMetadataOpen } from '@workbench/widgets/preview/previewSettings';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useWorkbenchCommands, useWorkbenchExtensions, useWorkbenchQueries } from '@workbench/WorkbenchContext';
import { resolvePanelToggle } from '@workbench/workbenchState';
import { useTranslation } from 'react-i18next';

import { regionFocusHotkeys, widgetCycleHotkeys } from './catalog';

const layoutPresetCommands = builtInLayoutPresetDescriptors.map(({ hotkeyId, preset }) => ({
  id: `app.${hotkeyId}`,
  presetId: preset.id,
  title: `${preset.label} layout`,
}));

const imageRecallCommands: Record<string, ImageRecallKind> = {
  'gallery.remix': 'remix',
  'viewer.recallAll': 'all',
  'viewer.recallPrompts': 'prompts',
  'viewer.recallSeed': 'seed',
  'viewer.remix': 'remix',
  'viewer.useSize': 'dimensions',
};

/** The same keys on a selected video; it has no CLIP skip, and its size verb is `size`. */
const videoRecallKinds: Partial<Record<ImageRecallKind, VideoRecallKind>> = {
  all: 'all',
  dimensions: 'size',
  prompts: 'prompts',
  remix: 'remix',
  seed: 'seed',
};

export const FIRST_PARTY_APP_COMMAND_IDS = [
  ...regionFocusHotkeys.map(({ commandId }) => commandId),
  ...widgetCycleHotkeys.map(({ commandId }) => commandId),
  'app.invoke',
  'app.invokeFront',
  'app.invokeToOtherDestination',
  'app.openCommandPalette',
  'app.openProjectSwitcher',
  'app.openSettings',
  'app.saveLayoutPreset',
  ...layoutPresetCommands.map(({ id }) => id),
  'app.cancelQueueItem',
  'app.clearQueue',
  'app.selectGenerateTab',
  'app.selectCanvasTab',
  'app.selectUpscalingTab',
  'app.selectWorkflowsTab',
  'app.switchWorkflowView',
  'app.selectModelsTab',
  'app.selectQueueTab',
  'app.openWidgets',
  'app.promptHistoryPrev',
  'app.promptHistoryNext',
  'app.promptWeightUp',
  'app.promptWeightDown',
  'app.focusPrompt',
  'app.toggleLeftPanel',
  'app.toggleRightPanel',
  'app.undoLayoutChange',
  'app.redoLayoutChange',
  'app.resetPanelLayout',
  'app.togglePanels',
  'app.togglePreview',
] as const;

export const FIRST_PARTY_IMAGE_RECALL_COMMAND_IDS = Object.keys(imageRecallCommands);
/** Loads the selected image's embedded workflow; shares the recall commands' selected-image lookup. */
const LOAD_WORKFLOW_COMMAND_ID = 'viewer.loadWorkflow';
const TOGGLE_DETAILS_COMMAND_ID = 'viewer.toggleMetadata';

export const FIRST_PARTY_COMMAND_IDS = [
  ...FIRST_PARTY_APP_COMMAND_IDS,
  ...Object.keys(imageRecallCommands),
  LOAD_WORKFLOW_COMMAND_ID,
  TOGGLE_DETAILS_COMMAND_ID,
] as const;

/**
 * Toggles Preview's details. Pressed where Preview is out of sight (the Gallery), it brings Preview into view with its
 * details open, never over the region the key was pressed in, and leaves focus there to keep browsing.
 */
export const toggleItemDetails = ({
  focusTarget,
  getWidgetsForRegion,
  project,
  widgets,
}: {
  focusTarget: WorkbenchFocusTarget | null;
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  project: Project;
  widgets: WorkbenchWidgetCommands;
}): void => {
  const preview = revealWidgetBeside({
    getWidgetsForRegion,
    keepFrontRegion: focusTarget?.kind === 'region' ? focusTarget.region : undefined,
    keepFrontWindow: focusTarget?.kind === 'floating' ? focusTarget.instanceId : undefined,
    project,
    typeId: 'preview',
    widgets,
  });

  // Preview cannot be shown: a stored flip would change nothing visible.
  if (preview === null) {
    return;
  }

  widgets.patchValues(
    'preview',
    (values) => ({ metadataOpen: preview === 'revealed' || !getPreviewMetadataOpen(values) }),
    project.id
  );
};

const getAvailableModels = () => {
  const snapshot = getModelsSnapshot();
  return snapshot.status === 'loaded' ? snapshot.models : undefined;
};

export const useRegisterFirstPartyCommands = () => {
  const commands = useWorkbenchCommands();
  const { commands: commandApi } = useWorkbenchExtensions();
  const queries = useWorkbenchQueries();
  const focus = useWorkbenchFocus();
  const getFocusTarget = useWorkbenchFocusTarget();
  const { t } = useTranslation();
  const { layout, notifications, widgets } = commands;
  const queryClient = useQueryClient();
  useInvocationTemplatesSelector((snapshot) => snapshot.status);

  useMountEffect(() => {
    void ensureModelsLoaded();
  });

  /** Submits the active route; `destinationOverride` and `prepend` apply to this run only, never persisted. */
  const submitInvocation = async (destinationOverride?: ResultDestination, prepend = false) => {
    await submitActiveInvocation({
      commands,
      destinationOverride,
      formatCanvasInvocationFailure: (failure) => describeCanvasInvocationFailure(t, failure),
      formatUpscaleMetadataFailure: (name) => t('widgets.gallery.itemActions.upscale.metadataFailed', { name }),
      getModels: getAvailableModels,
      ...(prepend ? { prepend } : {}),
      queries,
    });
  };

  const notifyNoImageSelected = () =>
    notifications.add({
      actions: [{ kind: 'open-widget', widgetId: 'gallery' }],
      kind: 'info',
      message: t('widgets.generate.selectImageOrVideoFirst'),
      title: t('widgets.generate.nothingSelected'),
    });

  const loadSelectedItemWorkflow = async () => {
    const owner = captureAccountScope();
    const [{ executeLoadMediaWorkflow }, { getSelectedGalleryItem }] = await Promise.all([
      import('@workbench/image-actions/executeImageRecall'),
      import('@workbench/image-actions/selectedImage'),
    ]);

    if (!isAccountScopeCurrent(owner)) {
      return;
    }

    const activeProject = queries.getSnapshot().activeProject;
    const item = getSelectedGalleryItem(activeProject);

    if (!item) {
      notifyNoImageSelected();
      return;
    }

    await executeLoadMediaWorkflow({
      isProjectActive: () => queries.isActiveProject(activeProject.id),
      media: { kind: item.kind, name: item.name },
      notifications,
      openWorkflowEditor: () =>
        openWidgetPlacement({
          getWidgetsForRegion,
          options: { preferredRegions: ['center'], requireCenterView: true },
          typeId: 'workflow',
          widgets,
        }).ok,
      t,
    });
  };

  const recallSelectedImage = async (kind: ImageRecallKind) => {
    const owner = captureAccountScope();

    try {
      const [{ executeImageRecall }, { getSelectedGalleryImage, getSelectedGalleryItem }] = await Promise.all([
        import('@workbench/image-actions/executeImageRecall'),
        import('@workbench/image-actions/selectedImage'),
      ]);

      assertAccountScopeCurrent(owner);
      const activeProject = queries.getSnapshot().activeProject;
      const image = getSelectedGalleryImage(activeProject);

      if (!image) {
        const item = getSelectedGalleryItem(activeProject);
        const videoKind = videoRecallKinds[kind];

        if (item?.kind === 'video' && videoKind) {
          await recallSelectedVideo(item, videoKind, owner, activeProject.id);
        } else {
          notifyNoImageSelected();
        }
        return;
      }

      let isRecalledIntoEdit = false;
      const didRecall = await executeImageRecall({
        commands,
        editRecall: async (input) => {
          const { recallIntoEdit } = await import('@workbench/image-actions/editRecall');

          const outcome = await recallIntoEdit(
            {
              commands,
              getProject: queries.getProject,
              isActiveProject: queries.isActiveProject,
              projectId: activeProject.id,
            },
            input
          );

          isRecalledIntoEdit = outcome !== 'declined';

          return outcome;
        },
        // Re-read on every call: recall awaits the image record, and a snapshot from the keypress would overwrite edits
        // and recalls committed meanwhile.
        getGenerateValues: () => {
          const project = queries.getProject(activeProject.id);

          return project ? getProjectWidgetValues(project, 'generate') : {};
        },
        canvasTarget: {
          commands,
          projectId: activeProject.id,
          getProject: () =>
            queries.isActiveProject(activeProject.id) ? (queries.getProject(activeProject.id) ?? null) : null,
        },
        image,
        isCanvasFrame: activeProject.invocation.sourceId === 'canvas',
        kind,
        models: getAvailableModels() ?? [],
        owner,
        projectId: activeProject.id,
        queryClient,
        t,
      });

      assertAccountScopeCurrent(owner);
      if (didRecall && !isRecalledIntoEdit && queries.isActiveProject(activeProject.id)) {
        openWidgetPlacement({
          getWidgetsForRegion,
          options: { preferredRegions: ['left'] },
          typeId: 'generate',
          widgets,
        });
      }
    } catch (error) {
      if (!isAccountScopeCurrent(owner)) {
        return;
      }

      throw error;
    }
  };

  const recallSelectedVideo = async (
    item: GalleryVideoItem,
    kind: VideoRecallKind,
    owner: AccountScope,
    projectId: string
  ) => {
    // Through the entry the gallery's actions already load on every editor route: naming the module itself would split
    // it out of their chunk, at two more boot requests.
    const { executeVideoRecall } = await import('@workbench/image-actions');

    assertAccountScopeCurrent(owner);
    const didRecall = await executeVideoRecall({
      commands,
      // Re-read on every call, as for images: recall awaits the video's metadata.
      getVideoValues: () => {
        const project = queries.getProject(projectId);

        return project ? getProjectWidgetValues(project, 'video') : {};
      },
      item,
      kind,
      models: getAvailableModels() ?? [],
      owner,
      projectId,
      queryClient,
      t,
    });

    assertAccountScopeCurrent(owner);
    if (didRecall && queries.isActiveProject(projectId)) {
      openWidgetPlacement({ getWidgetsForRegion, options: { preferredRegions: ['left'] }, typeId: 'video', widgets });
    }
  };

  const switchWorkflowView = () => {
    const project = queries.getSnapshot().activeProject;
    const target = getFocusTarget();
    const graphRegions = ['center', 'bottom'] as const;
    const isWorkflow = (instanceId: string) => project.widgetInstances[instanceId]?.typeId === 'workflow';
    const hasWorkflow = (region: 'center' | 'bottom' | 'left') =>
      project.widgetRegions[region].instanceIds.some(isWorkflow);
    const visibleWorkflow = (region: 'center' | 'bottom' | 'left') => {
      const { activeInstanceId, instanceIds, isCollapsed } = project.widgetRegions[region];
      const panelOpen = region === 'center' || project.layout.panels[region === 'left' ? 'isLeftOpen' : 'isBottomOpen'];

      return panelOpen && !isCollapsed && instanceIds.includes(activeInstanceId) && isWorkflow(activeInstanceId)
        ? activeInstanceId
        : null;
    };
    const fromGraph =
      target?.kind === 'floating'
        ? isWorkflow(target.instanceId)
        : (target?.region === 'center' || target?.region === 'bottom') && visibleWorkflow(target.region) !== null;
    const floatingWorkflow = Object.keys(project.floatingWidgets ?? {}).find(isWorkflow);
    const region = fromGraph ? 'left' : (graphRegions.find(visibleWorkflow) ?? graphRegions.find(hasWorkflow));

    if (!region && floatingWorkflow) {
      widgets.revealFloating(floatingWorkflow);
      focus.focusFloating(floatingWorkflow);
      return;
    }

    const destination = region ?? 'center';
    const visibleInstance = visibleWorkflow(destination);

    if (visibleInstance) {
      focus.focusRegion(destination, undefined, visibleInstance);
      return;
    }

    // Opening an unplaced view could dock the graph's floating window.
    if (floatingWorkflow && !hasWorkflow(destination)) {
      return;
    }

    const placedCenterGraph =
      destination === 'center' ? project.widgetRegions.center.instanceIds.find(isWorkflow) : undefined;
    if (placedCenterGraph) {
      if (
        getOpenableWidgetPlacement({
          getWidgetsForRegion,
          options: { preferredRegions: ['center'] },
          typeId: 'workflow',
        })
      ) {
        // Use the center picker's instance selection to keep the left panel in view.
        widgets.select({ projectId: project.id, region: 'center', widgetId: placedCenterGraph });
        focus.focusRegion('center', undefined, placedCenterGraph);
      }
      return;
    }

    // The Workflow preset uses a separate graph instance so opening the center leaves the form active.
    if (!region && hasWorkflow('left')) {
      const leftInstanceId = project.widgetRegions.left.activeInstanceId;
      const graphInstanceId = ['workflow:center', 'workflow:bottom', 'workflow'].find(
        (id) => id !== leftInstanceId && isWorkflow(id)
      );

      if (
        graphInstanceId &&
        getOpenableWidgetPlacement({
          getWidgetsForRegion,
          options: { preferredRegions: ['center'] },
          typeId: 'workflow',
        })
      ) {
        widgets.toggle({ projectId: project.id, region: 'center', widgetId: graphInstanceId });
        focus.focusRegion('center', undefined, graphInstanceId);
      }
      return;
    }

    const opened = openWidgetPlacement({
      getWidgetsForRegion,
      options: { preferredRegions: [destination] },
      projectId: project.id,
      typeId: 'workflow',
      widgets,
    });

    if (opened.ok) {
      const { activeInstanceId } = queries.getSnapshot().activeProject.widgetRegions[destination];
      focus.focusRegion(destination, undefined, activeInstanceId);
    }
  };

  useMountEffect(() =>
    commandApi.register({
      handler: toggleCommandPalette,
      id: 'app.openCommandPalette',
      title: 'Open Command Palette',
    })
  );

  useMountEffect(() => {
    const disposers = [
      ...regionFocusHotkeys.map(({ commandId, direction, title }) =>
        commandApi.register({
          handler: () => focus.focusAdjacentRegion(direction),
          id: commandId,
          title,
        })
      ),
      ...widgetCycleHotkeys.map(({ commandId, direction, title }) =>
        commandApi.register({
          handler: () => {
            const target = getFocusTarget();
            if (target?.kind !== 'region') {
              return;
            }
            const project = queries.getSnapshot().activeProject;
            const { region } = target;
            const panels = project.layout.panels;
            const isOpen =
              region === 'center' ||
              (region === 'left' ? panels.isLeftOpen : region === 'right' ? panels.isRightOpen : panels.isBottomOpen);
            if (!isOpen || project.widgetRegions[region].isCollapsed) {
              return;
            }
            const instanceId = cycleRegionWidget({
              direction,
              getWidgetsForRegion,
              project: getWidgetPlacementProject(project),
              region,
              widgets,
            });
            if (instanceId) {
              focus.focusRegion(region, undefined, instanceId);
            }
          },
          id: commandId,
          title,
        })
      ),
      commandApi.register({ handler: () => submitInvocation(), id: 'app.invoke', title: 'Invoke' }),
      commandApi.register({
        handler: () => submitInvocation(undefined, true),
        id: 'app.invokeFront',
        title: 'Invoke front',
      }),
      commandApi.register({
        handler: () => {
          const { destination } = queries.getSnapshot().activeProject.invocation;

          void submitInvocation(destination === 'canvas' ? 'gallery' : 'canvas');
        },
        id: 'app.invokeToOtherDestination',
        title: 'Invoke to the other destination',
      }),
      commandApi.register({
        handler: openProjectSwitcher,
        id: 'app.openProjectSwitcher',
        title: 'Open project switcher',
      }),
      commandApi.register({
        handler: () => openWorkbenchSettings(),
        id: 'app.openSettings',
        title: 'Open settings',
      }),
      commandApi.register({
        handler: () => layout.savePreset(queries.getSnapshot().activeProject.layout.presetId),
        id: 'app.saveLayoutPreset',
        title: 'Save changes to the active layout preset',
      }),
      ...layoutPresetCommands.map(({ id, presetId, title }) =>
        commandApi.register({ handler: () => void layout.activatePreset(presetId), id, title })
      ),
      // The queue menus' own actions: scoped like them, and confirming by the same rules.
      commandApi.register({
        handler: () => requestQueueAction('cancel-current'),
        id: 'app.cancelQueueItem',
        title: 'Cancel current or next queue item',
      }),
      commandApi.register({
        handler: () => requestQueueAction('cancel-all'),
        id: 'app.clearQueue',
        title: 'Cancel all queue items',
      }),
      commandApi.register({
        handler: () =>
          openWidgetPlacement({
            getWidgetsForRegion,
            options: { preferredRegions: ['left'] },
            typeId: 'generate',
            widgets,
          }),
        id: 'app.selectGenerateTab',
        title: 'Open Generate',
      }),
      commandApi.register({
        handler: () =>
          openWidgetPlacement({
            getWidgetsForRegion,
            options: { preferredRegions: ['center'], requireCenterView: true },
            typeId: 'canvas',
            widgets,
          }),
        id: 'app.selectCanvasTab',
        title: 'Open Canvas',
      }),
      commandApi.register({
        handler: () =>
          openWidgetPlacement({
            getWidgetsForRegion,
            options: { preferredRegions: ['left'] },
            typeId: 'upscale',
            widgets,
          }),
        id: 'app.selectUpscalingTab',
        title: 'Open Upscale',
      }),
      commandApi.register({
        handler: () =>
          openWidgetPlacement({
            getWidgetsForRegion,
            options: { preferredRegions: ['center'], requireCenterView: true },
            typeId: 'workflow',
            widgets,
          }),
        id: 'app.selectWorkflowsTab',
        title: 'Open Workflow editor',
      }),
      commandApi.register({
        handler: switchWorkflowView,
        id: 'app.switchWorkflowView',
        title: 'Switch workflow view',
      }),
      commandApi.register({
        handler: () => openModelManager({ projectId: queries.getSnapshot().activeProject.id }),
        id: 'app.selectModelsTab',
        title: 'Open Model Manager',
      }),
      commandApi.register({
        handler: () =>
          openWidgetPlacement({
            getWidgetsForRegion,
            options: { preferredRegions: ['right', 'bottom'] },
            typeId: 'queue',
            widgets,
          }),
        id: 'app.selectQueueTab',
        title: 'Open Queue',
      }),
      commandApi.register({ handler: openWidgetsDialog, id: 'app.openWidgets', title: 'Show widgets' }),
      commandApi.register({
        handler: () => {
          openWidgetPlacement({
            getWidgetsForRegion,
            options: { preferredRegions: ['left'] },
            typeId: 'generate',
            widgets,
          });
          window.requestAnimationFrame(() => focusPositivePrompt());
        },
        id: 'app.focusPrompt',
        title: 'Focus prompt',
      }),
      commandApi.register({
        handler: () => {
          flushGenerateDrafts();

          const project = queries.getSnapshot().activeProject;

          promptHistoryNavigation.navigate({
            direction: -1,
            models: getAvailableModels(),
            patchValues: (values, projectId) => widgets.patchValues('generate', values, projectId),
            projectId: project.id,
            promptHistory: project.promptHistory,
            values: getProjectWidgetValues(project, 'generate'),
          });
        },
        id: 'app.promptHistoryPrev',
        title: 'Previous prompt history item',
      }),
      commandApi.register({
        handler: () => {
          flushGenerateDrafts();

          const project = queries.getSnapshot().activeProject;

          promptHistoryNavigation.navigate({
            direction: 1,
            models: getAvailableModels(),
            patchValues: (values, projectId) => widgets.patchValues('generate', values, projectId),
            projectId: project.id,
            promptHistory: project.promptHistory,
            values: getProjectWidgetValues(project, 'generate'),
          });
        },
        id: 'app.promptHistoryNext',
        title: 'Next prompt history item',
      }),
      commandApi.register({
        handler: () => adjustFocusedPromptAttention('increment', getWorkbenchPreferences().preferNumericAttentionStyle),
        id: 'app.promptWeightUp',
        title: 'Increase prompt weight',
      }),
      commandApi.register({
        handler: () => adjustFocusedPromptAttention('decrement', getWorkbenchPreferences().preferNumericAttentionStyle),
        id: 'app.promptWeightDown',
        title: 'Decrease prompt weight',
      }),
      commandApi.register({
        handler: () => {
          const toggle = resolvePanelToggle(queries.getSnapshot().activeProject.widgetRegions, ['left']);

          for (const region of toggle.regions) {
            layout.setRegionCollapsed(region, toggle.shouldCollapse);
          }
        },
        id: 'app.toggleLeftPanel',
        title: 'Toggle left panel',
      }),
      commandApi.register({
        handler: () => {
          const toggle = resolvePanelToggle(queries.getSnapshot().activeProject.widgetRegions, ['right']);

          for (const region of toggle.regions) {
            layout.setRegionCollapsed(region, toggle.shouldCollapse);
          }
        },
        id: 'app.toggleRightPanel',
        title: 'Toggle right panel',
      }),
      // Steps back or forward through the active project's layout history; with none left, the key does nothing.
      commandApi.register({ handler: () => layout.undo(), id: 'app.undoLayoutChange', title: 'Undo layout change' }),
      commandApi.register({ handler: () => layout.redo(), id: 'app.redoLayoutChange', title: 'Redo layout change' }),
      commandApi.register({
        handler: layout.reset,
        id: 'app.resetPanelLayout',
        title: 'Revert layout to saved preset',
      }),
      commandApi.register({
        handler: () => {
          const toggle = resolvePanelToggle(queries.getSnapshot().activeProject.widgetRegions, [
            'left',
            'right',
            'bottom',
          ]);

          for (const region of toggle.regions) {
            layout.setRegionCollapsed(region, toggle.shouldCollapse);
          }
        },
        id: 'app.togglePanels',
        title: 'Toggle panels',
      }),
      commandApi.register({
        handler: () =>
          toggleCenterPreview({
            getWidgetsForRegion,
            project: getWidgetPlacementProject(queries.getSnapshot().activeProject),
            widgets,
          }),
        id: 'app.togglePreview',
        title: 'Toggle preview in center',
      }),
      ...Object.entries(imageRecallCommands).map(([id, kind]) =>
        commandApi.register({ handler: () => recallSelectedImage(kind), id, title: id })
      ),
      commandApi.register({
        handler: () => loadSelectedItemWorkflow(),
        id: LOAD_WORKFLOW_COMMAND_ID,
        title: 'Load workflow from image or video',
      }),
      commandApi.register({
        handler: () =>
          toggleItemDetails({
            focusTarget: getFocusTarget(),
            getWidgetsForRegion,
            project: queries.getSnapshot().activeProject,
            widgets,
          }),
        id: TOGGLE_DETAILS_COMMAND_ID,
        title: 'Toggle details',
      }),
    ];

    return () => {
      disposers.forEach((dispose) => dispose());
    };
  });
};
