import type { GenerationModelCatalogItem as ModelConfig } from '@features/generation/contracts';
import type { ComponentModelConfig, GenerateModelConfig, GenerateSettings } from '@features/generation/core/types';

import { Box, Stack } from '@chakra-ui/react';
import {
  getComponentPolicyContext,
  getComponentSectionPolicy,
  getComponentSlotIssue,
  getEmptyComponentSupplier,
  type ComponentPolicyContext,
  type ComponentSlotPolicy,
} from '@features/generation/core/baseGenerationPolicies';
import { getMossImageEngramTable } from '@features/generation/core/componentCompatibility';
import { GENERATE_COMPONENT_VALUE_KEYS } from '@features/generation/core/componentSlots';
import { describeGenerationIssue } from '@features/generation/core/generationIssues';
import {
  clampMossImageEngramStrength,
  DEFAULT_ANIMA_INPAINT_ADAPTER_WEIGHT,
  DEFAULT_MOSS_IMAGE_ENGRAM_STRENGTH,
  isMainModelConfig,
  isModelIdentifierConfig,
  isVaeModelConfig,
  MAX_ANIMA_INPAINT_ADAPTER_WEIGHT,
  MAX_MOSS_IMAGE_ENGRAM_STRENGTH,
  MIN_ANIMA_INPAINT_ADAPTER_WEIGHT,
} from '@features/generation/core/settings';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { Field } from '@platform/ui';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { Fragment, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { type GenerateDraft, pickGenerateSettings } from './generateDebounce';
import { GenerationModelSelect as ModelSelect } from './GenerationUiContext';
import { GenerateCollapsibleSection } from './shared/GenerateCollapsibleSection';
import { GenerateIssueNotes, useGenerateSectionIssues } from './shared/GenerateIssues';
import { GenerateToggleSwitch } from './shared/GenerateToggleSwitch';

interface GenerateComponentsSectionProps {
  draft: GenerateDraft;
  selectedModel: GenerateModelConfig | undefined;
  onCommit: (patch: Partial<GenerateSettings>) => void;
}

const toComponentModel = (model: ModelConfig | null): ComponentModelConfig | null =>
  isModelIdentifierConfig(model) ? model : null;

const selectComponentSettings = pickGenerateSettings([
  ...GENERATE_COMPONENT_VALUE_KEYS,
  'animaInpaintAdapterEnabled',
  'animaInpaintAdapterWeight',
  'flux3PromptUpsamplerEnabled',
  'mossImageEngramStrength',
  'pidMode',
]);

const ComponentPicker = ({
  ctx,
  onChange,
  slot,
}: {
  ctx: ComponentPolicyContext;
  onChange: (model: ModelConfig | null) => void;
  slot: ComponentSlotPolicy;
}) => {
  const { t } = useTranslation();
  const value = ctx.selectedComponents[slot.key];
  const filter = useCallback((model: ModelConfig) => slot.filter?.(model, ctx) ?? false, [ctx, slot]);
  const modelTypes = useMemo(() => [...slot.modelTypes], [slot.modelTypes]);
  const isIncompatible = Boolean(value && slot.filter && !filter(value as ModelConfig));
  const isRequired = Boolean(slot.required?.(ctx));
  const slotIssue = getComponentSlotIssue(slot, ctx);
  // Issues other rules aim at this slot (references that need the tower) show here too, beside its own message.
  const componentIssues = useGenerateSectionIssues('components');
  const fieldIssues = useMemo(
    () => componentIssues.filter((issue) => issue.target.field === slot.key),
    [componentIssues, slot.key]
  );
  const shownIssue = fieldIssues.find((issue) => issue.message === slotIssue) ?? fieldIssues[0];
  const error = slotIssue ?? (shownIssue ? describeGenerationIssue(t, shownIssue) : undefined);
  // A slot that names an incompatible selection keeps it visible, so the error has a value to point at and clear.
  const selectedValue = value && (!isIncompatible || slot.incompatibleMessage) ? value.key : null;
  const supplier = getEmptyComponentSupplier(ctx.model, ctx.selectedComponents, slot.key);
  const label = slot.labelKey ? t(slot.labelKey) : slot.label;
  const helpText = slot.helpTextKey ? t(slot.helpTextKey) : slot.helpText;
  const placeholder = slot.placeholderKey ? t(slot.placeholderKey) : slot.placeholder;
  const emptyPlaceholder =
    placeholder ??
    (supplier ? t('widgets.generate.componentFrom', { name: supplier.name }) : t('widgets.generate.modelDefault'));

  return (
    // A fix button carries the issue id itself; without one this wrapper does, so a reveal lands on the slot.
    <Box data-issue-id={shownIssue && !shownIssue.fix ? shownIssue.id : undefined}>
      <Field label={label} labelPlacement="inside" helpText={helpText} error={error}>
        <ModelSelect
          emptyLabel={!isRequired && (placeholder || supplier) ? emptyPlaceholder : undefined}
          filter={slot.filter ? filter : undefined}
          invalid={Boolean(error)}
          isClearable
          modelTypes={modelTypes}
          placeholder={isRequired ? t('widgets.generate.selectComponent') : emptyPlaceholder}
          relatedTo={ctx.model.key}
          value={selectedValue}
          onChange={onChange}
        />
      </Field>
      <GenerateIssueNotes field={slot.key} fixesOnly section="components" />
    </Box>
  );
};

export const GenerateComponentsSection = ({ draft, onCommit, selectedModel }: GenerateComponentsSectionProps) => {
  const { t } = useTranslation();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectComponentSettings);
  const ctx = useMemo(
    () => (selectedModel ? getComponentPolicyContext(selectedModel, settings) : null),
    [selectedModel, settings]
  );

  const commitSlotValue = useCallback(
    (slot: ComponentSlotPolicy, model: ModelConfig | null) => {
      if (slot.valueKind === 'main') {
        onCommit({ [slot.key]: isMainModelConfig(model) ? model : null });
        return;
      }

      if (slot.valueKind === 'vae') {
        onCommit({ [slot.key]: isVaeModelConfig(model) ? model : null });
        return;
      }

      onCommit({ [slot.key]: toComponentModel(model) });
    },
    [onCommit]
  );

  const onEngramStrengthChange = useCallback(
    (value: number) => {
      if (Number.isFinite(value)) {
        onCommit({ mossImageEngramStrength: clampMossImageEngramStrength(value) });
      }
    },
    [onCommit]
  );

  if (!selectedModel || selectedModel.type === 'external_image_generator') {
    return null;
  }

  const policy = getComponentSectionPolicy(selectedModel, settings);

  if (policy.slots.length === 0) {
    return null;
  }

  return (
    <GenerateCollapsibleSection
      label={t('widgets.generate.components')}
      defaultOpen={policy.defaultOpen}
      sectionId="components"
    >
      <Stack gap="2.5">
        {policy.slots.map((slot) => (
          <Fragment key={slot.key}>
            <ComponentPickerRow commitSlotValue={commitSlotValue} ctx={ctx!} slot={slot} />
            {slot.key === 'mossImageEngramModel' &&
            getMossImageEngramTable(selectedModel, settings.mossImageEngramModel) !== null ? (
              <ScrubberField
                defaultValue={DEFAULT_MOSS_IMAGE_ENGRAM_STRENGTH}
                helpText={t('widgets.generate.mossImageEngramStrengthHelp')}
                label={t('widgets.generate.mossImageEngramStrength')}
                marks={MOSS_IMAGE_ENGRAM_STRENGTH_MARKS}
                max={MAX_MOSS_IMAGE_ENGRAM_STRENGTH}
                min={0}
                step={0.05}
                value={settings.mossImageEngramStrength}
                onChange={onEngramStrengthChange}
              />
            ) : null}
          </Fragment>
        ))}
        {settings.animaInpaintAdapterModel && policy.slots.some((slot) => slot.key === 'animaInpaintAdapterModel') ? (
          <AnimaInpaintAdapterControls
            enabled={settings.animaInpaintAdapterEnabled}
            weight={settings.animaInpaintAdapterWeight}
            onCommit={onCommit}
          />
        ) : null}
        <GenerateIssueNotes section="components" />
      </Stack>
    </GenerateCollapsibleSection>
  );
};

const MOSS_IMAGE_ENGRAM_STRENGTH_MARKS = [0, 1, 2.5];

/** The legacy slider spanned 0 to 2 with these stops; typed values may use the node's full range. */
const ANIMA_INPAINT_ADAPTER_WEIGHT_MARKS = [0, 1, 2];

/** Switching the adapter off keeps its selection and weight, so switching back on restores them. */
const AnimaInpaintAdapterControls = ({
  enabled,
  onCommit,
  weight,
}: {
  enabled: boolean;
  onCommit: (patch: Partial<GenerateSettings>) => void;
  weight: number;
}) => {
  const { t } = useTranslation();
  const onEnabledChange = useCallback(
    (checked: boolean) => onCommit({ animaInpaintAdapterEnabled: checked }),
    [onCommit]
  );
  const onWeightChange = useCallback(
    (value: number) => {
      if (Number.isFinite(value)) {
        onCommit({ animaInpaintAdapterWeight: value });
      }
    },
    [onCommit]
  );

  return (
    <Stack gap="1.5">
      <GenerateToggleSwitch
        checked={enabled}
        helpText={enabled ? undefined : t('widgets.generate.animaInpaintAdapterOffHelp')}
        label={t('widgets.generate.animaInpaintAdapterEnabled')}
        onCheckedChange={onEnabledChange}
      />
      <ScrubberField
        defaultValue={DEFAULT_ANIMA_INPAINT_ADAPTER_WEIGHT}
        disabled={!enabled}
        inputMax={MAX_ANIMA_INPAINT_ADAPTER_WEIGHT}
        inputMin={MIN_ANIMA_INPAINT_ADAPTER_WEIGHT}
        label={t('widgets.generate.animaInpaintAdapterWeight')}
        marks={ANIMA_INPAINT_ADAPTER_WEIGHT_MARKS}
        max={2}
        min={0}
        step={0.05}
        value={weight}
        onChange={onWeightChange}
      />
    </Stack>
  );
};

const ComponentPickerRow = ({
  commitSlotValue,
  ctx,
  slot,
}: {
  commitSlotValue: (slot: ComponentSlotPolicy, model: ModelConfig | null) => void;
  ctx: ComponentPolicyContext;
  slot: ComponentSlotPolicy;
}) => {
  const onChange = useCallback((model: ModelConfig | null) => commitSlotValue(slot, model), [commitSlotValue, slot]);

  return <ComponentPicker ctx={ctx} slot={slot} onChange={onChange} />;
};
