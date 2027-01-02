import type { ExternalOptionValues, GenerateModelConfig, GenerateSettings } from '@features/generation/core/types';
/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { ExternalModelOption } from '@features/models';

import { createListCollection, Input, Stack } from '@chakra-ui/react';
import {
  getApplicableExternalOptions,
  getEffectiveExternalOptionValue,
  getExternalOptionDefault,
  getExternalOptionStartValue,
  getExternalOptionTexts,
  isValidExternalOptionValue,
} from '@features/generation/core/externalOptions';
import { getExternalReferenceImages } from '@features/generation/core/externalProvider';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { Field } from '@platform/ui/Field';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { Select } from '@platform/ui/Select';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { type GenerateDraft, pickGenerateSettings } from './generateDebounce';
import { GenerateCollapsibleSection } from './shared/GenerateCollapsibleSection';
import { GenerateToggleSwitch } from './shared/GenerateToggleSwitch';

interface GenerateProviderOptionsSectionProps {
  draft: GenerateDraft;
  selectedModel: GenerateModelConfig | undefined;
  /** Canvas edits run on the frame content, so options that need an image input apply there too. */
  isCanvasSource?: boolean;
  onCommit: (patch: Partial<GenerateSettings>) => void;
}

const selectProviderSettings = pickGenerateSettings(['externalOptions', 'referenceImages']);

/** The empty value stands for "let the provider decide" on a nullable select. */
const PROVIDER_DEFAULT = '';

interface ExternalOptionFieldProps {
  option: ExternalModelOption;
  value: string | number | boolean | null;
  onChange: (value: string | number | boolean | null) => void;
}

const ExternalOptionField = ({ onChange, option, value }: ExternalOptionFieldProps) => {
  const { i18n, t } = useTranslation();
  const texts = getExternalOptionTexts(option, i18n.resolvedLanguage);
  const helpText = texts.description ?? undefined;
  const collection = useMemo(
    () =>
      option.type === 'enum'
        ? createListCollection({
            items: [
              ...(option.nullable === true
                ? [{ label: t('widgets.generate.providerOptions.providerDefault'), value: PROVIDER_DEFAULT }]
                : []),
              ...(option.values ?? []).map((entry) => ({
                label: getExternalOptionTexts(option, i18n.resolvedLanguage).valueLabel(entry),
                value: entry,
              })),
            ],
          })
        : null,
    [i18n.resolvedLanguage, option, t]
  );

  switch (option.type) {
    case 'enum':
      return (
        <Field label={texts.label} labelPlacement="inside" helpText={helpText}>
          <Select
            aria-label={texts.label}
            collection={collection!}
            value={[typeof value === 'string' ? value : PROVIDER_DEFAULT]}
            onValueChange={({ value: selected }) => {
              const next = selected[0];

              if (next === PROVIDER_DEFAULT) {
                onChange(null);
              } else if (next !== undefined) {
                onChange(next);
              }
            }}
          />
        </Field>
      );
    case 'boolean':
      return (
        <GenerateToggleSwitch
          checked={value === true}
          helpText={helpText}
          label={texts.label}
          onCheckedChange={onChange}
        />
      );
    case 'integer':
    case 'number': {
      const min = option.min ?? 0;
      const max = option.max ?? Math.max(min + 1, typeof value === 'number' ? value : 0);
      const defaultValue = typeof option.default === 'number' ? option.default : getExternalOptionStartValue(option);
      const scrubber =
        typeof value === 'number' ? (
          <ScrubberField
            defaultValue={defaultValue}
            label={texts.label}
            marks={[defaultValue]}
            max={max}
            min={min}
            step={option.step ?? (option.type === 'integer' ? 1 : (max - min) / 100)}
            value={value}
            onChange={(next) => {
              if (Number.isFinite(next)) {
                onChange(Math.min(max, Math.max(min, option.type === 'integer' ? Math.round(next) : next)));
              }
            }}
          />
        ) : null;

      return option.nullable === true ? (
        <GenerateToggleSwitch
          checked={value !== null}
          helpText={helpText}
          label={texts.label}
          onCheckedChange={(checked) => onChange(checked ? getExternalOptionStartValue(option) : null)}
        >
          {scrubber}
        </GenerateToggleSwitch>
      ) : (
        scrubber
      );
    }
    case 'string':
      return (
        <Field label={texts.label} helpText={helpText}>
          <Input value={typeof value === 'string' ? value : ''} onChange={(event) => onChange(event.target.value)} />
        </Field>
      );
  }
};

/** The selected external model's catalog-declared options; hidden for models that declare none. */
export const GenerateProviderOptionsSection = ({
  draft,
  isCanvasSource = false,
  onCommit,
  selectedModel,
}: GenerateProviderOptionsSectionProps) => {
  const { t } = useTranslation();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectProviderSettings);
  const hasImageInputs =
    isCanvasSource || (selectedModel !== undefined && getExternalReferenceImages(settings, selectedModel).length > 0);
  const options = getApplicableExternalOptions(selectedModel, hasImageInputs);

  if (options.length === 0) {
    return null;
  }

  const overrideCount = options.filter(
    (option) => getEffectiveExternalOptionValue(option, settings.externalOptions) !== getExternalOptionDefault(option)
  ).length;
  const commitOption = (option: ExternalModelOption, value: string | number | boolean | null) => {
    if (isValidExternalOptionValue(option, value)) {
      const next: ExternalOptionValues = { ...settings.externalOptions, [option.key]: value };

      onCommit({ externalOptions: next });
    }
  };

  return (
    <GenerateCollapsibleSection
      label={t('widgets.generate.providerOptions.title')}
      defaultOpen
      isChanged={overrideCount > 0}
      sectionId="providerOptions"
      summary={overrideCount > 0 ? [t('widgets.generate.overridesCount', { count: overrideCount })] : undefined}
      resetLabel={t('widgets.generate.sectionMenu.resetProviderOptions')}
      onReset={() =>
        // Values span models: reset the ones shown here, not what another model keeps.
        onCommit({
          externalOptions: Object.fromEntries(
            Object.entries(settings.externalOptions).filter(([key]) => !options.some((option) => option.key === key))
          ),
        })
      }
    >
      <Stack gap="2.5">
        {options.map((option) => (
          <ExternalOptionField
            key={option.key}
            option={option}
            value={getEffectiveExternalOptionValue(option, settings.externalOptions)}
            onChange={(value) => commitOption(option, value)}
          />
        ))}
      </Stack>
    </GenerateCollapsibleSection>
  );
};
