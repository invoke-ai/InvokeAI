import { getSessionUserId } from '@features/identity';
import { useMountEffect } from '@platform/react/useMountEffect';
import { socketHub } from '@platform/transport/socketHub';
import { isEditableHotkeyTarget } from '@workbench/hotkeys/keys';
import {
  attachCanvasRecallRequestRuntime,
  attachRecallParametersRuntime,
  attachVideoRecallRuntime,
} from '@workbench/image-actions/recallParametersBridge';
import { useWorkbenchInternalStore, useWorkbenchLiveCanvasEngines } from '@workbench/WorkbenchContext';
import { useWorkbenchWidgetRegistry } from '@workbench/WorkbenchWidgetRegistryContext';
import { useTranslation } from 'react-i18next';

/**
 * App-owned composition: external `POST /api/v1/recall` updates land in the active project's Generate panel, `POST
 * /api/v1/recall/video` updates in its Video panel, and canvas recall requests in its Canvas; each brings its panel to
 * the front. The editor registers itself so canvas requests target the tab the user last worked in.
 */
export const RecallParametersRuntime = () => {
  const store = useWorkbenchInternalStore();
  const liveEngines = useWorkbenchLiveCanvasEngines();
  const { getWidgetsForRegion } = useWorkbenchWidgetRegistry();
  // Captured once at mount; i18next resolves it against the current language at each call.
  const { t } = useTranslation();

  useMountEffect(() => {
    const reveal = {
      getWidgetsForRegion,
      isEditingText: () => isEditableHotkeyTarget(document.activeElement),
    };
    const recall = attachRecallParametersRuntime({
      commands: store.commands,
      getSessionUserId,
      hub: socketHub,
      liveEngines,
      queries: store.queries,
      reveal,
      t,
    });
    const videoRecall = attachVideoRecallRuntime({
      commands: store.commands,
      getSessionUserId,
      hub: socketHub,
      queries: store.queries,
      reveal,
      t,
    });
    const canvasRecall = attachCanvasRecallRequestRuntime({
      commands: store.commands,
      editor: { document, window },
      getSessionUserId,
      hub: socketHub,
      liveEngines,
      queries: store.queries,
      reveal,
      t,
    });

    return () => {
      recall.dispose();
      videoRecall.dispose();
      canvasRecall.dispose();
    };
  });

  return null;
};
