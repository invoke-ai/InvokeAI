import type { GenerationModelCatalogItem as ModelConfig } from '@features/generation/contracts';
/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { GenerateLora, GenerateModelConfig, LoraModelConfig } from '@features/generation/core/types';

import { Box, Stack, Text } from '@chakra-ui/react';
import { isLoraSupported } from '@features/generation/core/baseGenerationPolicies';
import { addConcept, type ConceptUpdate, removeConcept, updateConcept } from '@features/generation/core/conceptList';
import {
  isLoraCompatibleWithModel,
  isLoraModelConfig,
  syncGenerateLorasWithModels,
} from '@features/generation/core/settings';
import { Field, FieldLabel } from '@platform/ui/Field';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import type { GenerateSettingsUpdate } from './generateDebounce';

import { GenerationModelSelect as ModelSelect, useGenerationUi } from './GenerationUiContext';
import { ConceptList, ConceptRow } from './shared/ConceptRow';
import { GenerateIssueButton } from './shared/GenerateIssues';

interface GenerateConceptsContentProps {
  loraModels: LoraModelConfig[];
  loras: GenerateLora[];
  /** The effective positive prompt, for marking triggers it lacks. */
  prompt: string;
  projectId: string;
  selectedModel: GenerateModelConfig | undefined;
  onCommit: (update: GenerateSettingsUpdate) => void;
}

/** Whether a concept is installed; until the catalog has loaded every concept counts as installed. */
export const isConceptInstalled = (
  lora: GenerateLora,
  loraModels: readonly LoraModelConfig[],
  catalogStatus: 'error' | 'idle' | 'loaded' | 'loading'
): boolean => catalogStatus !== 'loaded' || loraModels.some((model) => model.key === lora.model.key);

/** Whether the selected model's graph will load this concept: its family must take LoRAs and match the LoRA. */
export const isCompatibleLora = (lora: GenerateLora, selectedModel: GenerateModelConfig | undefined): boolean =>
  Boolean(selectedModel && isLoraSupported(selectedModel) && isLoraCompatibleWithModel(lora.model, selectedModel));

const LORA_MODEL_TYPES = ['lora'];

export const GenerateConceptsContent = ({
  loraModels,
  loras: draftLoras,
  onCommit,
  projectId,
  prompt,
  selectedModel,
}: GenerateConceptsContentProps) => {
  const { t } = useTranslation();
  const models = useGenerationUi().models;
  const loras = useMemo(() => syncGenerateLorasWithModels(draftLoras, loraModels), [draftLoras, loraModels]);
  // Keyed by the keys alone: a weight scrub rebuilds `loras`, and the picker's catalog memos must survive it.
  const selectedLoraKeyList = loras.map((lora) => lora.model.key).join('\n');
  const selectedLoraKeys = useMemo(
    () => new Set(selectedLoraKeyList === '' ? [] : selectedLoraKeyList.split('\n')),
    [selectedLoraKeyList]
  );

  /** Edits the latest settings' list as the rows show it; an edit that changes nothing leaves the settings untouched. */
  const commitLoras = useCallback(
    (edit: (loras: GenerateLora[]) => GenerateLora[]) => {
      onCommit((settings) => {
        const latest = syncGenerateLorasWithModels(settings.loras, loraModels);
        const next = edit(latest);

        return next === latest ? settings : { ...settings, loras: next };
      });
    },
    [loraModels, onCommit]
  );

  const addLora = useCallback(
    (model: ModelConfig | null) => {
      if (selectedModel && isLoraSupported(selectedModel) && isLoraModelConfig(model)) {
        commitLoras((latest) => addConcept(latest, model, selectedModel));
      }
    },
    [commitLoras, selectedModel]
  );
  const filterCompatibleLoras = useCallback(
    (model: ModelConfig) =>
      Boolean(selectedModel && isLoraModelConfig(model) && isLoraCompatibleWithModel(model, selectedModel)),
    [selectedModel]
  );

  const updateLora = useCallback(
    (modelKey: string, update: ConceptUpdate) => commitLoras((latest) => updateConcept(latest, modelKey, update)),
    [commitLoras]
  );

  const removeLora = useCallback(
    (modelKey: string) => commitLoras((latest) => removeConcept(latest, modelKey)),
    [commitLoras]
  );

  const rows =
    loras.length > 0 ? (
      <Box mx={-1}>
        <ConceptList label={t('widgets.generate.concepts')} projectId={projectId}>
          {loras.map((lora, index) => (
            <ConceptRow
              key={lora.model.key}
              isCompatible={isCompatibleLora(lora, selectedModel)}
              isInstalled={isConceptInstalled(lora, loraModels, models.status)}
              // Only a missing concept gets notes, so installed rows keep their memoized props.
              issue={
                isConceptInstalled(lora, loraModels, models.status) ? undefined : (
                  <GenerateIssueButton conceptKey={lora.model.key} field="concepts" section="guidance" />
                )
              }
              lora={lora}
              models={models}
              prompt={prompt}
              triggerColorIndex={index}
              onRemove={removeLora}
              onUpdate={updateLora}
            />
          ))}
        </ConceptList>
      </Box>
    ) : null;

  if (selectedModel && !isLoraSupported(selectedModel)) {
    // Rows left from another model stay listed, marked incompatible, so they can still be removed.
    return (
      <Stack gap="2">
        <FieldLabel>{t('widgets.generate.concepts')}</FieldLabel>
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.generate.conceptsUnsupported')}
        </Text>
        {rows}
      </Stack>
    );
  }

  return (
    <Stack gap="2">
      <Field
        hint="concepts"
        // Titles the concept list as a whole, as "Reference images" titles the list above it.
        label={t('widgets.generate.concepts')}
        helpText={selectedModel ? undefined : t('widgets.generate.selectMainModelBeforeConcepts')}
      >
        <ModelSelect
          excludeKeys={selectedLoraKeys}
          filter={filterCompatibleLoras}
          modelTypes={LORA_MODEL_TYPES}
          scopeLabel={t('models.scopeConcepts')}
          placeholder={
            selectedModel ? t('widgets.generate.searchCompatibleConcepts') : t('widgets.generate.selectModelFirst')
          }
          relatedTo={selectedModel?.key ?? null}
          value={null}
          onChange={addLora}
        />
      </Field>

      {rows ?? (
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.generate.addConceptsHelp')}
        </Text>
      )}
    </Stack>
  );
};
