import type { WidgetManifest } from '@workbench/widgetContracts';

import { createDeferredResource } from '@workbench/deferredResource';
import { WandSparklesIcon } from 'lucide-react';

import { canvasSettingsContribution } from './settingsContribution';

/** The Generate form's canvas controls, one chunk. The canvas widget's load includes it, so both are ready together. */
export const canvasSlotsResource = createDeferredResource(() => import('./GenerateCanvasSections'));

export const canvasWidgetManifest: WidgetManifest = {
  allowMultiple: false,
  allowedRegions: ['center'],
  failurePolicy: { isolateRenderFailure: true, onRegistrationFailure: 'disable' },
  graphBearing: { defaultGraphId: 'canvas-graph', sourceId: 'canvas', surfaces: ['center'] },
  icon: WandSparklesIcon,
  id: 'canvas',
  label: (t) => t('widgets.labels.canvas'),
  load: async () => {
    const [{ widgetImplementation }] = await Promise.all([
      import('./implementation'),
      // The Generate form shows these controls beside the canvas; it reports their failure itself.
      canvasSlotsResource.load().catch(() => undefined),
    ]);

    return widgetImplementation;
  },
  settings: canvasSettingsContribution,
  version: 1,
};
