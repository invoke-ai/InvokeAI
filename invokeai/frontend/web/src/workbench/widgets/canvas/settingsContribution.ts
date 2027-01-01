import type { SettingDefinition, SettingsContribution } from '@platform/ui/settings/contracts';

import {
  CANVAS_BACKGROUND_STYLE_KEY,
  CANVAS_BACKGROUND_STYLES,
  CANVAS_CHECKERBOARD_KEY,
  CANVAS_SCROLL_INPUT_KEY,
  CANVAS_SCROLL_INPUTS,
  CANVAS_SETTINGS,
} from './canvasSettings';

const backgroundStyleField: SettingDefinition = {
  group: (t) => t('widgets.canvas.settings.sections.display'),
  id: CANVAS_BACKGROUND_STYLE_KEY,
  kind: 'select',
  label: (t) => t('widgets.canvas.settings.backgroundStyle'),
  options: CANVAS_BACKGROUND_STYLES.map((value) => ({
    label: (t) => t(`widgets.canvas.settings.backgroundStyleOptions.${value}`),
    value,
  })),
  scope: 'project',
};

const fields: SettingDefinition[] = [
  {
    description: (t) => t('widgets.canvas.settings.scrollInputDescription'),
    group: (t) => t('widgets.canvas.settings.sections.behavior'),
    id: CANVAS_SCROLL_INPUT_KEY,
    keywords: 'trackpad touchpad mouse wheel pinch zoom pan',
    kind: 'select',
    label: (t) => t('widgets.canvas.settings.scrollInput'),
    options: CANVAS_SCROLL_INPUTS.map((value) => ({
      label: (t) => t(`widgets.canvas.settings.scrollInputOptions.${value}`),
      value,
    })),
    scope: 'project',
  },
  ...CANVAS_SETTINGS.flatMap((setting): SettingDefinition[] => {
    const field: SettingDefinition = {
      group: (t) => t(`widgets.canvas.settings.sections.${setting.section}`),
      id: setting.key,
      kind: 'boolean',
      label: (t) => t(setting.labelKey),
      scope: 'project',
      keywords: setting.key === CANVAS_CHECKERBOARD_KEY ? 'transparency background' : undefined,
    };
    return setting.key === CANVAS_CHECKERBOARD_KEY ? [field, backgroundStyleField] : [field];
  }),
];

export const canvasSettingsContribution: SettingsContribution = {
  id: 'canvas',
  label: (t) => t('widgets.labels.canvas'),
  fields,
  quick: [CANVAS_SCROLL_INPUT_KEY, ...CANVAS_SETTINGS.map((setting) => setting.key)],
  load: () => import('./settingsBindings'),
};
