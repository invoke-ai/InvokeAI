/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop */
import type { AutoInpaintRule } from '@features/generation/core/types';

import { Box, HStack, Icon, Input, Stack, Text, Textarea } from '@chakra-ui/react';
import {
  createAutoInpaintRule,
  DEFAULT_AUTO_INPAINT_MAX_OBJECTS,
  DEFAULT_AUTO_INPAINT_SCORE,
  DEFAULT_AUTO_INPAINT_STRENGTH,
  getAutoInpaintRulePrompt,
  getAutoInpaintRuleTargets,
  MAX_AUTO_INPAINT_MAX_OBJECTS,
  MAX_AUTO_INPAINT_SCORE,
  MAX_AUTO_INPAINT_STRENGTH,
  MIN_AUTO_INPAINT_MAX_OBJECTS,
  MIN_AUTO_INPAINT_SCORE,
  MIN_AUTO_INPAINT_STRENGTH,
} from '@features/generation/core/autoInpaint';
import { ClassToggles } from '@features/models/classToggles';
import {
  carryDetectLabels,
  isSam3Detector,
  type ObjectDetectorModel,
  toObjectDetectorRef,
} from '@features/models/objectDetectors';
import { Button, IconButton } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { InfoTip } from '@platform/ui/InfoTip';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { ArrowDownIcon, ArrowUpIcon, ChevronDownIcon, ChevronRightIcon, Trash2Icon } from 'lucide-react';
import { useId } from 'react';
import { useTranslation } from 'react-i18next';

import { GenerationModelSelect as ModelSelect } from './GenerationUiContext';
import { GenerateFieldContextMenu } from './shared/GenerateFieldContextMenu';
import { GenerateIssueButton, GenerateIssueNotes } from './shared/GenerateIssues';
import { GenerateToggleSwitch } from './shared/GenerateToggleSwitch';

const KEY = 'widgets.generate.autoInpaint';
const DETECTOR_MODEL_TYPES = ['object_detector', 'sam3'];

export type AutoInpaintRuleAction = 'delete' | 'down' | 'up';

const NUMBER_FIELDS = [
  {
    defaultValue: DEFAULT_AUTO_INPAINT_STRENGTH,
    hint: 'autoInpaintStrength',
    issue: 'autoInpaintStrength',
    key: 'strength',
    label: 'strength',
    max: MAX_AUTO_INPAINT_STRENGTH,
    min: MIN_AUTO_INPAINT_STRENGTH,
    step: 0.05,
  },
  {
    defaultValue: DEFAULT_AUTO_INPAINT_SCORE,
    hint: 'autoInpaintScore',
    issue: 'autoInpaintScore',
    key: 'scoreThreshold',
    label: 'minScore',
    max: MAX_AUTO_INPAINT_SCORE,
    min: MIN_AUTO_INPAINT_SCORE,
    step: 0.05,
  },
  {
    defaultValue: DEFAULT_AUTO_INPAINT_MAX_OBJECTS,
    hint: 'autoInpaintMaxObjects',
    issue: 'autoInpaintMaxObjects',
    key: 'maxObjects',
    label: 'maxObjects',
    max: MAX_AUTO_INPAINT_MAX_OBJECTS,
    min: MIN_AUTO_INPAINT_MAX_OBJECTS,
    step: 1,
  },
] as const;

/** One rule: a header that names and reorders it, and its settings while open. */
export const AutoInpaintRuleCard = ({
  isFirst,
  isLast,
  isOpen,
  number,
  onAction,
  onChange,
  onOpenChange,
  rule,
}: {
  isFirst: boolean;
  isLast: boolean;
  isOpen: boolean;
  number: number;
  onAction: (action: AutoInpaintRuleAction) => void;
  /** `debounced` for typing and dragging. */
  onChange: (patch: Partial<AutoInpaintRule>, debounced?: boolean) => void;
  onOpenChange: (open: boolean) => void;
  rule: AutoInpaintRule;
}) => {
  const { t } = useTranslation();
  const bodyId = useId();
  const { detector } = rule;
  const targets = getAutoInpaintRuleTargets(rule).join(', ') || t(`${KEY}.nothingPicked`);
  const prompt = getAutoInpaintRulePrompt({ ...rule, prompt: '' });
  const placeholder =
    prompt.source === 'main'
      ? t(`${KEY}.placeholderMain`)
      : prompt.source === 'class'
        ? prompt.text
        : t(`${KEY}.placeholderHitClass`);
  const hasOwnPrompt = rule.prompt.trim() !== '';
  const notes = (...messageKeys: string[]) => (
    <GenerateIssueNotes autoInpaintRuleId={rule.id} messageKeys={messageKeys} section="refiner" />
  );
  const actions = [
    { action: 'up', disabled: isFirst, icon: ArrowUpIcon, label: t(`${KEY}.moveUp`, { number }) },
    { action: 'down', disabled: isLast, icon: ArrowDownIcon, label: t(`${KEY}.moveDown`, { number }) },
    { action: 'delete', disabled: false, icon: Trash2Icon, label: t(`${KEY}.delete`, { number }) },
  ] as const;

  return (
    <Box borderWidth="1px" data-rule-id={rule.id} minW="0" role="listitem" rounded="l2">
      <HStack gap="0" minW="0" p="0.5">
        <Button
          aria-controls={isOpen ? bodyId : undefined}
          aria-expanded={isOpen}
          data-rule-action="toggle"
          flex="1"
          gap="1.5"
          justifyContent="flex-start"
          minW="0"
          px="1"
          size="sm"
          variant="ghost"
          onClick={() => onOpenChange(!isOpen)}
        >
          <Icon as={isOpen ? ChevronDownIcon : ChevronRightIcon} boxSize="3" flexShrink={0} />
          <Text as="span" color="fg.muted" flexShrink={0} fontVariantNumeric="tabular-nums">
            <Text as="span" srOnly>
              {t(`${KEY}.rule`, { number })}
            </Text>
            <Text aria-hidden as="span">
              {number}
            </Text>
          </Text>
          <Text as="span" flex="1" minW="0" textAlign="start" truncate>
            {targets}
          </Text>
          <Text as="span" color="fg.muted" flexShrink={0} fontVariantNumeric="tabular-nums">
            {rule.strength.toFixed(2)}
          </Text>
        </Button>
        {/* Open, each issue sits at its control. */}
        {isOpen ? null : <GenerateIssueButton autoInpaintRuleId={rule.id} section="refiner" />}
        {actions.map(({ action, disabled, icon, label }) => (
          <IconButton
            key={action}
            aria-label={label}
            data-rule-action={action}
            disabled={disabled}
            size="xs"
            tooltip={label}
            variant="ghost"
            onClick={() => onAction(action)}
          >
            <Icon as={icon} boxSize="3" />
          </IconButton>
        ))}
      </HStack>

      {isOpen ? (
        <Stack gap="2.5" id={bodyId} p="2" pt="1">
          <Stack gap="1">
            <Field hint="autoInpaintDetector" label={t(`${KEY}.detector`)} labelPlacement="inside">
              <ModelSelect
                installAction
                modelTypes={DETECTOR_MODEL_TYPES}
                scopeLabel={t('widgets.layers.selectObject.detectorModelsScope')}
                value={detector?.key ?? null}
                onChange={(model) => {
                  if (!model) {
                    onChange({ detector: null });
                    return;
                  }

                  const next = model as unknown as ObjectDetectorModel;
                  const nextDetector = toObjectDetectorRef(next);
                  const carried = carryDetectLabels(rule.labels, nextDetector);

                  onChange({
                    detector: nextDetector,
                    labels: carried.length > 0 ? carried : createAutoInpaintRule([next]).labels,
                  });
                }}
              />
            </Field>
            {notes('autoInpaintNoDetector', 'autoInpaintDetectorNotInstalled')}
          </Stack>

          {detector ? (
            <Stack gap="1">
              {detector.labels ? (
                <ClassToggles
                  key={detector.key}
                  classes={detector.labels}
                  hint="autoInpaintClasses"
                  picked={rule.labels}
                  showPickHint={false}
                  onChange={(labels) => onChange({ labels })}
                />
              ) : (
                <Field hint="autoInpaintFindText" label={t(`${KEY}.findText`)}>
                  <Input
                    autoComplete="off"
                    placeholder={t('widgets.layers.selectObject.detectTextPlaceholder')}
                    value={rule.text}
                    onChange={(event) => onChange({ text: event.currentTarget.value }, true)}
                  />
                </Field>
              )}
              {notes('autoInpaintNoClass', 'autoInpaintUnknownClass', 'autoInpaintNoText')}
            </Stack>
          ) : null}

          <Field
            label={t(`${KEY}.prompt`)}
            labelEnd={
              // The auto margin keeps the button beside the label instead of at the row's far end.
              <Box marginInlineEnd="auto">
                <InfoTip content={t(`${KEY}.promptInfo`)} label={t(`${KEY}.promptInfoLabel`)} />
              </Box>
            }
          >
            <Textarea
              autoresize
              maxH="8rem"
              placeholder={placeholder}
              rows={2}
              value={rule.prompt}
              onChange={(event) => onChange({ prompt: event.currentTarget.value }, true)}
            />
          </Field>

          <GenerateToggleSwitch
            checked={rule.useMainPrompt}
            disabled={hasOwnPrompt}
            helpText={hasOwnPrompt ? t(`${KEY}.ownPromptWins`) : undefined}
            hint="autoInpaintUseMainPrompt"
            label={t(`${KEY}.useMainPrompt`)}
            onCheckedChange={(useMainPrompt) => onChange({ useMainPrompt })}
          />

          {NUMBER_FIELDS.map(({ defaultValue, hint, issue, key, label, max, min, step }) => (
            <Stack key={key} gap="1">
              <GenerateFieldContextMenu
                copyValue={() => String(rule[key])}
                fieldLabel={t(`${KEY}.${label}`)}
                isAtDefault={rule[key] === defaultValue}
                onReset={() => onChange({ [key]: defaultValue })}
              >
                <ScrubberField
                  defaultValue={defaultValue}
                  hint={hint}
                  label={t(`${KEY}.${label}`)}
                  max={max}
                  min={min}
                  step={step}
                  value={rule[key]}
                  onChange={(value) => {
                    if (Number.isFinite(value)) {
                      const clamped = Math.min(max, Math.max(min, value));

                      onChange({ [key]: key === 'maxObjects' ? Math.round(clamped) : clamped }, true);
                    }
                  }}
                />
              </GenerateFieldContextMenu>
              {notes(issue)}
            </Stack>
          ))}

          {/* SAM 3's masks are outlines already. */}
          {isSam3Detector(detector) ? null : (
            <GenerateToggleSwitch
              checked={rule.outline}
              hint="autoInpaintOutline"
              label={t(`${KEY}.outline`)}
              onCheckedChange={(outline) => onChange({ outline })}
            />
          )}
        </Stack>
      ) : null}
    </Box>
  );
};
