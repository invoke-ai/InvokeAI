import type { ColorSampleSize } from '@workbench/canvas-engine/api';
import type { ToolFormProps, ToolPropertyForm } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { useColorPickerOptions } from '@workbench/widgets/canvas/engineStoreHooks';
import { PropertySegmentedRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

type SampleSizeValue = `${ColorSampleSize}`;

const ColorPickerSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const options = useColorPickerOptions(engine);
  const sizeOptions = useMemo(
    () =>
      [
        { label: t('widgets.canvas.toolOptions.sampleSizePoint'), value: '1' },
        { label: t('widgets.canvas.toolOptions.sampleSize3'), value: '3' },
        { label: t('widgets.canvas.toolOptions.sampleSize5'), value: '5' },
      ] satisfies { label: string; value: SampleSizeValue }[],
    [t]
  );
  const onSizeChange = useCallback(
    (next: SampleSizeValue) =>
      engine.interaction.set('colorPickerOptions', { ...options, sampleSize: Number(next) as ColorSampleSize }),
    [engine, options]
  );
  return (
    <PropertySegmentedRow
      label={t('widgets.canvas.toolOptions.sampleSize')}
      options={sizeOptions}
      value={`${options.sampleSize}`}
      onValueChange={onSizeChange}
    />
  );
};

export const colorPickerForm: ToolPropertyForm = {
  groups: [
    { body: ColorPickerSettings, hideLabel: true, id: 'color-picker', labelKey: 'widgets.properties.groups.settings' },
  ],
  id: 'colorPicker',
};
