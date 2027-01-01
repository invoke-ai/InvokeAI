/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { FeatureHintId } from '@platform/ui/hints';

import { chakra, Flex, Input, Stack, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { FeatureHint } from '@platform/ui/hints';
import { Scrollable } from '@platform/ui/Scrollable';
import { TriangleAlertIcon } from 'lucide-react';
import { useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** Longer class lists get a filter and a bounded height. */
const UNFILTERED_CLASS_LIMIT = 12;

/** An object detector's classes as toggles; picked ones stay in view while filtering. */
export const ClassToggles = ({
  classes,
  disabled = false,
  hint,
  picked,
  showPickHint = true,
  onChange,
}: {
  classes: readonly string[];
  disabled?: boolean;
  /** Opens a hint card when the label is hovered. */
  hint?: FeatureHintId;
  picked: readonly string[];
  /** Off where the host words a missing pick itself. */
  showPickHint?: boolean;
  onChange: (picked: string[]) => void;
}) => {
  const { t } = useTranslation();
  const labelId = useId();
  const [filter, setFilter] = useState('');
  // Un-picked while the filter hides it, or unknown to the detector: listed until the filter or the detector changes,
  // so the focused toggle stays.
  const classKey = classes.join('\n');
  const [keptState, setKept] = useState<{ classKey: string; names: readonly string[] }>({ classKey, names: [] });
  const kept = keptState.classKey === classKey ? keptState.names : [];
  const isLong = classes.length > UNFILTERED_CLASS_LIMIT;
  const query = filter.trim().toLowerCase();
  // A pick stands for the class it spells, whatever the case; an exact spelling keeps its own class.
  const classSet = new Set(classes);
  const byLowerCase = new Map(classes.map((name) => [name.toLowerCase(), name]));
  const classOf = (pick: string) => (classSet.has(pick) ? pick : byLowerCase.get(pick.toLowerCase()));
  const pickedSet = new Set(picked.map((pick) => classOf(pick) ?? pick));
  const unknown = [...new Set([...picked, ...kept])].filter((name) => classOf(name) === undefined);
  const matches = (name: string) => name.toLowerCase().includes(query);
  const shown = classes.filter((name) => pickedSet.has(name) || kept.includes(name) || matches(name));
  const toggle = (name: string) => {
    if (pickedSet.has(name)) {
      setKept({ classKey, names: [...kept, name] });
      onChange(picked.filter((pick) => (classOf(pick) ?? pick) !== name));
    } else {
      onChange([...picked, name]);
    }
  };
  const label = <chakra.span>{t('widgets.layers.selectObject.classes')}</chakra.span>;
  const toggles = (
    <Flex aria-labelledby={labelId} gap="1" role="group" wrap="wrap">
      {[...unknown, ...shown].map((name) => {
        const pressed = pickedSet.has(name);
        const isUnknown = !classSet.has(name);
        return (
          <Button
            key={name}
            aria-label={isUnknown ? t('widgets.layers.selectObject.unknownClass', { name }) : undefined}
            aria-pressed={pressed}
            colorPalette={isUnknown ? 'orange' : undefined}
            disabled={disabled}
            maxW="full"
            size="xs"
            variant={isUnknown ? (pressed ? 'subtle' : 'outline') : pressed ? 'solid' : 'outline'}
            onClick={() => toggle(name)}
          >
            {isUnknown ? <TriangleAlertIcon aria-hidden="true" /> : null}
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
        {hint ? <FeatureHint hint={hint}>{label}</FeatureHint> : label}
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
              setKept({ classKey, names: [] });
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
      {showPickHint && picked.length === 0 ? (
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.layers.selectObject.pickClass')}
        </Text>
      ) : null}
    </Stack>
  );
};
