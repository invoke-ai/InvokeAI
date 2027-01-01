/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop */
import type { SamDetectInput } from '@workbench/canvas-operations/api';
import type { KeyboardEvent } from 'react';

import { Flex, Input, Stack, Text } from '@chakra-ui/react';
import { ModelSelect } from '@features/models/react';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { Scrollable } from '@platform/ui/Scrollable';
import { SliderNumberField } from '@platform/ui/SliderNumberField';
import { DETECT_MAX_OBJECTS, isSam3Detector, toObjectDetectorRef } from '@workbench/canvas-operations/api';
import { PropertyControlRow, PropertySwitchRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

const DETECTOR_MODEL_TYPES = ['object_detector', 'sam3'] as const;
const MIN_SCORE = 0.05;
const MAX_SCORE = 0.95;
/** Longer class lists get a filter and a bounded height. */
const UNFILTERED_CLASS_LIMIT = 12;

/** The detector's classes as toggles; picked ones stay in view while filtering. */
const ClassToggles = ({
  classes,
  disabled,
  picked,
  onChange,
}: {
  classes: readonly string[];
  disabled: boolean;
  picked: readonly string[];
  onChange: (picked: string[]) => void;
}) => {
  const { t } = useTranslation();
  const labelId = useId();
  const [filter, setFilter] = useState('');
  // Un-picked while the filter hides it: listed until the filter changes, so the focused toggle stays.
  const [kept, setKept] = useState<readonly string[]>([]);
  const isLong = classes.length > UNFILTERED_CLASS_LIMIT;
  const query = filter.trim().toLowerCase();
  const pickedSet = new Set(picked);
  const matches = (name: string) => name.toLowerCase().includes(query);
  const shown = classes.filter((name) => pickedSet.has(name) || kept.includes(name) || matches(name));
  const toggle = (name: string) => {
    if (pickedSet.has(name)) {
      setKept([...kept, name]);
      onChange(picked.filter((other) => other !== name));
    } else {
      onChange([...picked, name]);
    }
  };
  const toggles = (
    <Flex aria-labelledby={labelId} gap="1" role="group" wrap="wrap">
      {shown.map((name) => {
        const pressed = pickedSet.has(name);
        return (
          <Button
            key={name}
            aria-pressed={pressed}
            disabled={disabled}
            maxW="full"
            size="xs"
            variant={pressed ? 'solid' : 'outline'}
            onClick={() => toggle(name)}
          >
            <Text as="span" truncate>
              {name}
            </Text>
          </Button>
        );
      })}
    </Flex>
  );
  return (
    <Stack gap="1">
      <Text color="fg.muted" id={labelId}>
        {t('widgets.layers.selectObject.classes')}
      </Text>
      {isLong ? (
        <>
          <Input
            aria-label={t('widgets.layers.selectObject.filterClasses')}
            autoComplete="off"
            placeholder={t('widgets.layers.selectObject.filterClasses')}
            value={filter}
            onChange={(event) => {
              setFilter(event.currentTarget.value);
              setKept([]);
            }}
          />
          <Scrollable maxH="10rem">{toggles}</Scrollable>
          <Text aria-live="polite" color="fg.muted" fontSize="sm">
            {classes.some(matches) ? null : t('widgets.layers.selectObject.noClassesMatch')}
          </Text>
        </>
      ) : (
        toggles
      )}
      {picked.length === 0 ? (
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.layers.selectObject.pickClass')}
        </Text>
      ) : null}
    </Stack>
  );
};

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
