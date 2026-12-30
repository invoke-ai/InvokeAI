import type { WidgetManifest } from '@workbench/widgetContracts';

import { ImageSparklesIcon } from 'lucide-react';

const SETTING_KEYWORDS = {
  applyModelDefaultsOnSwitch: 'model switch defaults steps guidance cfg scheduler',
  useCpuNoise: 'seed noise',
  useNsfwChecker: 'safety blur output',
  useWatermark: 'output',
} as const;

export const generateWidgetManifest: WidgetManifest = {
  allowMultiple: false,
  allowedRegions: ['left'],
  failurePolicy: { isolateRenderFailure: true, onRegistrationFailure: 'disable' },
  graphBearing: { defaultGraphId: 'generate-graph', sourceId: 'generate', surfaces: ['left'] },
  icon: ImageSparklesIcon,
  id: 'generate',
  label: (t) => t('widgets.labels.generate'),
  // Project settings rather than this widget's values (see `PROJECT_SETTINGS_OWNER`): the generation flags apply to every
  // generation the project runs (Canvas and Upscale included).
  settings: {
    id: 'generate',
    label: (t) => t('widgets.labels.generate'),
    fields: (['useCpuNoise', 'useNsfwChecker', 'useWatermark', 'applyModelDefaultsOnSwitch'] as const).map((id) => ({
      id,
      label: (t) => t(`settings.catalog.${id}.label`),
      description: (t) => t(`settings.catalog.${id}.description`),
      keywords: SETTING_KEYWORDS[id],
      kind: 'boolean',
      scope: 'project',
    })),
    quick: ['useCpuNoise', 'useNsfwChecker', 'useWatermark', 'applyModelDefaultsOnSwitch'],
    load: () => import('./settingsBindings'),
  },
  load: () =>
    import('@features/generation/widget').then((module) => ({
      headerActions: module.GenerateHeaderActions,
      view: module.GenerateWidgetView,
    })),
  version: 1,
};
