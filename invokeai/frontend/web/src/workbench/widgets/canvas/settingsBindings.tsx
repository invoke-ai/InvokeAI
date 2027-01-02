import type { ResolvedValues } from '@platform/core/resolvedValues';
import type { SettingFieldProps } from '@platform/ui/settings/contracts';

import { SettingControl } from '@platform/ui/settings/SettingControl';
import { readBuiltIn, useLayeredSetting } from '@workbench/settings/useLayeredSetting';
import { useCallback } from 'react';

import {
  CANVAS_BACKGROUND_STYLE_KEY,
  CANVAS_BACKGROUND_STYLES,
  CANVAS_SCROLL_INPUT_KEY,
  CANVAS_SETTINGS,
  isCanvasScrollInput,
  readCanvasBackgroundStyle,
  readCanvasBooleanSetting,
  readCanvasScrollInput,
} from './canvasSettings';

export const Field = ({ field, surface, target }: SettingFieldProps) => {
  const isBackgroundStyle = field.id === CANVAS_BACKGROUND_STYLE_KEY;
  const isScrollInput = field.id === CANVAS_SCROLL_INPUT_KEY;
  const definition = CANVAS_SETTINGS.find((setting) => setting.key === field.id);
  const read = useCallback(
    (values: ResolvedValues): boolean | string => {
      if (isBackgroundStyle) {
        return readCanvasBackgroundStyle(values);
      }
      return isScrollInput
        ? readCanvasScrollInput(values)
        : definition
          ? readCanvasBooleanSetting(values, definition)
          : false;
    },
    [definition, isBackgroundStyle, isScrollInput]
  );
  const { disabled, layer, set, value } = useLayeredSetting<boolean | string>(
    'canvas',
    field.id,
    target,
    read,
    readBuiltIn(read),
    field
  );
  const onChange = useCallback(
    (next: boolean | string | number) => {
      if (isBackgroundStyle) {
        if (CANVAS_BACKGROUND_STYLES.some((style) => style === next)) {
          set(String(next));
        }
      } else if (isScrollInput) {
        if (isCanvasScrollInput(next)) {
          set(next);
        }
      } else if (definition && typeof next === 'boolean') {
        set(next);
      }
    },
    [definition, isBackgroundStyle, isScrollInput, set]
  );
  return (
    <SettingControl
      layer={layer}
      disabled={disabled}
      field={field}
      surface={surface}
      value={value}
      onChange={onChange}
    />
  );
};
