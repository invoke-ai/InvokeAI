import { getSessionUserId } from '@features/identity';
import { useMountEffect } from '@platform/react/useMountEffect';
import { socketHub } from '@platform/transport/socketHub';
import { isEditableHotkeyTarget } from '@workbench/hotkeys/keys';
import {
  attachRecallParametersRuntime,
  attachVideoRecallRuntime,
  registerInvokeTarget,
} from '@workbench/image-actions/recallParametersBridge';
import { useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useWorkbenchWidgetRegistry } from '@workbench/WorkbenchWidgetRegistryContext';
import { useTranslation } from 'react-i18next';

/**
 * App-owned composition: external `POST /api/v1/recall` updates land in the active project's Generate panel, and `POST
 * /api/v1/recall/video` updates in its Video panel; each brings its panel to the front. The tab also offers itself as
 * the one a requested generation (an MCP `generate_*` call) is queued from.
 */
export const RecallParametersRuntime = () => {
  const store = useWorkbenchInternalStore();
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

    const unregister = registerInvokeTarget({
      hasFocus: () => document.hasFocus(),
      hub: socketHub,
      // visibilitychange fires on the document and bubbles to the window.
      isVisible: () => document.visibilityState === 'visible',
      target: window,
    });

    return () => {
      unregister();
      recall.dispose();
      videoRecall.dispose();
    };
  });

  return null;
};
