import type { SelectionOp } from '@workbench/canvas-engine/api';
import type {
  ToolFormProps,
  ToolPropertyForm,
  ToolPropertyGroup,
} from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { createListCollection, Text } from '@chakra-ui/react';
import { Select } from '@platform/ui/Select';
import { useLassoOptions, useMarqueeOptions, useMaskLassoOptions } from '@workbench/widgets/canvas/engineStoreHooks';
import {
  PropertyControlRow,
  PropertySegmentedRow,
} from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { usePickedTool } from '@workbench/widgets/canvas/tool-presentation/usePickedTool';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { SelectionActions, SelectionOpModeButtons } from './SelectionOptionsRow';

/** Share selection rows across lasso/marquee to preserve DOM identity while the picked tool's stores supply values. */
const SelectionModeSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const isMarquee = usePickedTool(engine) === 'marquee';
  const lasso = useLassoOptions(engine);
  const marquee = useMarqueeOptions(engine);

  const shapeOptions = useMemo(
    () =>
      isMarquee
        ? [
            { label: t('widgets.canvas.toolOptions.shapeRect'), value: 'rect' },
            { label: t('widgets.canvas.toolOptions.shapeEllipse'), value: 'ellipse' },
          ]
        : [
            { label: t('widgets.canvas.toolOptions.lassoFreehand'), value: 'freehand' },
            { label: t('widgets.canvas.toolOptions.lassoPolygon'), value: 'polygon' },
          ],
    [isMarquee, t]
  );
  const shapeValue = isMarquee ? marquee.kind : lasso.shape;
  const onShapeChange = useCallback(
    (next: string) => {
      if (isMarquee) {
        engine.interaction.set('marqueeOptions', { ...marquee, kind: next as typeof marquee.kind });
      } else {
        engine.interaction.set('lassoOptions', { ...lasso, shape: next as typeof lasso.shape });
      }
    },
    [engine, isMarquee, lasso, marquee]
  );
  const mode = isMarquee ? marquee.mode : lasso.mode;
  const onModeChange = useCallback(
    (next: SelectionOp) => {
      if (isMarquee) {
        engine.interaction.set('marqueeOptions', { ...marquee, mode: next });
      } else {
        engine.interaction.set('lassoOptions', { ...lasso, mode: next });
      }
    },
    [engine, isMarquee, lasso, marquee]
  );
  return (
    <>
      <PropertySegmentedRow
        label={t('widgets.properties.rows.shape')}
        options={shapeOptions}
        value={shapeValue}
        onValueChange={onShapeChange}
      />
      <PropertyControlRow label={t('widgets.properties.rows.mode')}>
        <SelectionOpModeButtons mode={mode} onModeChange={onModeChange} />
      </PropertyControlRow>
    </>
  );
};

/** Shared literals: the same objects in both forms, so the rows' DOM survives the switch. */
const MODE_GROUP: ToolPropertyGroup = {
  body: SelectionModeSettings,
  id: 'selection-mode',
  labelKey: 'widgets.properties.groups.selection',
};
const ACTIONS_GROUP: ToolPropertyGroup = {
  body: SelectionActions,
  id: 'selection-actions',
  labelKey: 'widgets.canvas.toolOptions.selectionActions',
};

export const lassoForm: ToolPropertyForm = {
  groups: [MODE_GROUP, ACTIONS_GROUP],
  id: 'lasso',
};

export const marqueeForm: ToolPropertyForm = {
  groups: [MODE_GROUP, ACTIONS_GROUP],
  id: 'marquee',
};

const MaskLassoSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const options = useMaskLassoOptions(engine);
  const modes = useMemo(
    () =>
      createListCollection<{ label: string; value: SelectionOp }>({
        items: [
          { label: t('widgets.canvas.toolOptions.selectionAdd'), value: 'add' },
          { label: t('widgets.canvas.toolOptions.selectionReplace'), value: 'replace' },
          { label: t('widgets.canvas.toolOptions.selectionSubtract'), value: 'subtract' },
          { label: t('widgets.canvas.toolOptions.selectionIntersect'), value: 'intersect' },
        ],
      }),
    [t]
  );
  const modeValue = useMemo(() => [options.mode], [options.mode]);
  const shapes = useMemo(
    () => [
      { label: t('widgets.canvas.toolOptions.lassoFreehand'), value: 'freehand' },
      { label: t('widgets.canvas.toolOptions.lassoPolygon'), value: 'polygon' },
    ],
    [t]
  );
  const onShapeChange = useCallback(
    (shape: string) => {
      if (shape === 'freehand' || shape === 'polygon') {
        engine.interaction.set('maskLassoOptions', { ...options, shape });
      }
    },
    [engine, options]
  );
  const onModeChange = useCallback(
    ({ items }: { items: { value: SelectionOp }[] }) => {
      const mode = items[0]?.value;
      if (mode) {
        engine.interaction.set('maskLassoOptions', { ...options, mode });
      }
    },
    [engine, options]
  );
  return (
    <>
      <PropertySegmentedRow
        label={t('widgets.properties.rows.shape')}
        options={shapes}
        value={options.shape}
        onValueChange={onShapeChange}
      />
      <PropertyControlRow label={t('widgets.properties.rows.mode')}>
        <Select
          aria-label={t('widgets.properties.rows.mode')}
          collection={modes}
          value={modeValue}
          onValueChange={onModeChange}
        />
      </PropertyControlRow>
      <Text color="fg.muted" fontSize="sm">
        {t('widgets.canvas.toolOptions.lassoDrawToMaskHint')}
      </Text>
    </>
  );
};

export const maskLassoForm: ToolPropertyForm = {
  groups: [{ body: MaskLassoSettings, id: 'mask-lasso-mode', labelKey: 'widgets.properties.groups.selection' }],
  id: 'maskLasso',
};
