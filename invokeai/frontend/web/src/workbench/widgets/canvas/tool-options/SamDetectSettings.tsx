/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop */
import type { SamDetectInput } from '@workbench/canvas-operations/api';
import type { KeyboardEvent } from 'react';

import { Input, Stack, Text } from '@chakra-ui/react';
import { ClassToggles } from '@features/models/classToggles';
import { DETECT_MAX_OBJECTS, isSam3Detector, toObjectDetectorRef } from '@features/models/objectDetectors';
import { ModelSelect } from '@features/models/react';
import { Field } from '@platform/ui/Field';
import { SliderNumberField } from '@platform/ui/SliderNumberField';
import { PropertyControlRow, PropertySwitchRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useId } from 'react';
import { useTranslation } from 'react-i18next';

const DETECTOR_MODEL_TYPES = ['object_detector', 'sam3'] as const;
const MIN_SCORE = 0.05;
const MAX_SCORE = 0.95;

/** What detect mode looks for and how its result is split into masks. */
export const SamDetectSettings = ({
  disabled,
  input,
  objectCount,
  separateObjects,
  onChange,
  onSeparateObjectsChange,
  onTextKeyDown,
}: {
  disabled: boolean;
  input: SamDetectInput;
  objectCount: number | null;
  separateObjects: boolean;
  onChange: (input: SamDetectInput) => void;
  onSeparateObjectsChange: (value: boolean) => void;
  onTextKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
}) => {
  const { t } = useTranslation();
  const textLabelId = useId();
  const { detector } = input;
  const scoreLabel = t('widgets.layers.selectObject.minScore');
  return (
    <>
      <Field disabled={disabled} label={t('widgets.layers.selectObject.detector')} labelPlacement="inside">
        <ModelSelect
          installAction
          modelTypes={DETECTOR_MODEL_TYPES}
          scopeLabel={t('widgets.layers.selectObject.detectorModelsScope')}
          value={detector?.key ?? null}
          onChange={(model) => onChange({ ...input, detector: model ? toObjectDetectorRef(model) : null })}
        />
      </Field>
      {detector?.labels ? (
        <ClassToggles
          key={detector.key}
          classes={detector.labels}
          disabled={disabled}
          picked={input.labels}
          onChange={(labels) => onChange({ ...input, labels })}
        />
      ) : detector ? (
        <PropertyControlRow label={t('widgets.layers.selectObject.detectText')} labelId={textLabelId}>
          <Input
            aria-labelledby={textLabelId}
            autoComplete="off"
            disabled={disabled}
            gridColumn="2 / -1"
            placeholder={t('widgets.layers.selectObject.detectTextPlaceholder')}
            value={input.text}
            onChange={(event) => onChange({ ...input, text: event.currentTarget.value })}
            onKeyDown={onTextKeyDown}
          />
        </PropertyControlRow>
      ) : null}
      <Stack gap="1">
        <Text color="fg.muted">{scoreLabel}</Text>
        <SliderNumberField
          ariaLabel={scoreLabel}
          disabled={disabled}
          max={MAX_SCORE}
          min={MIN_SCORE}
          step={0.05}
          value={input.scoreThreshold}
          onChange={(scoreThreshold) => {
            // A half-typed value such as "0." is left in the field until it is in range.
            if (scoreThreshold >= MIN_SCORE && scoreThreshold <= MAX_SCORE) {
              onChange({ ...input, scoreThreshold });
            }
          }}
        />
      </Stack>
      {isSam3Detector(detector) ? null : (
        <PropertySwitchRow
          checked={input.outline}
          disabled={disabled}
          label={t('widgets.layers.selectObject.outline')}
          onCheckedChange={(outline) => onChange({ ...input, outline })}
        />
      )}
      <PropertySwitchRow
        checked={separateObjects}
        disabled={disabled}
        label={t('widgets.layers.selectObject.separateObjects')}
        onCheckedChange={onSeparateObjectsChange}
      />
      {/* Stays mounted so that the count is announced when it arrives. */}
      <Text aria-live="polite" color="fg.muted" fontSize="sm" role="status">
        {objectCount === null
          ? null
          : t(
              objectCount === DETECT_MAX_OBJECTS
                ? 'widgets.layers.selectObject.objectsFoundLimit'
                : 'widgets.layers.selectObject.objectsFound',
              { count: objectCount }
            )}
      </Text>
    </>
  );
};
