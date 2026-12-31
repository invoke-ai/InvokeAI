/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { GenerationModelCatalogItem as ModelConfig } from '@features/generation/contracts';
import type { GenerateModelConfig, GenerateSettings } from '@features/generation/core/types';

import { HStack, Stack, Text } from '@chakra-ui/react';
import {
  getGenerateModelSelectionResult,
  isGenerateModelSelectable,
  isLossyModelSwitch,
} from '@features/generation/core/baseGenerationPolicies';
import { describeGenerationIssue } from '@features/generation/core/generationIssues';
import { getGenerateValuesRevertPatch, isGenerateModelConfig } from '@features/generation/core/settings';
import { areJsonValuesStructurallyEqual } from '@platform/core/json';
import { areArraysEqual, useExternalStoreSelector } from '@platform/state/selectors';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Field } from '@platform/ui/Field';
import { LoadError } from '@platform/ui/LoadError';
import { useCallback, useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { GenerateDraft } from './generateDebounce';
import type { ModelSwitchDefaults } from './shared/modelDefaultsReset';

import { GenerationModelSelect as ModelSelect, useGenerationUi, useIsCanvasSource } from './GenerationUiContext';
import {
  clearGenerateModelSwitchConfirmation,
  describeModelSwitchChanges,
  loadModelSwitchDefaults,
  notifyGenerateModelSwitched,
  requestGenerateModelSwitchConfirmation,
  startModelSwitchPick,
  usePendingGenerateModelSwitch,
} from './modelSelectionNotice';
import { useGenerateSectionIssues } from './shared/GenerateIssues';

const MAIN_MODEL_TYPES = ['main', 'external_image_generator'];

const NO_LINES: string[] = [];

/** The current value of each setting a switch changes. */
type SwitchedValues = Readonly<Record<string, unknown>>;

const coversSwitchedValues = (confirmed: SwitchedValues, current: SwitchedValues): boolean =>
  Object.entries(current).every(
    ([key, value]) => Object.hasOwn(confirmed, key) && areJsonValuesStructurallyEqual(confirmed[key], value)
  );

interface GenerateModelCardProps {
  draft: GenerateDraft;
  isLoadingModels: boolean;
  loadError: string | null;
  models: readonly ModelConfig[];
  selectedModel: GenerateModelConfig | undefined;
  supportedModels: GenerateModelConfig[];
  onCommitSettings: (nextSettings: GenerateSettings) => void;
}

/**
 * This owner picks the model and reports it missing; invocation readiness is validated elsewhere. A switch that only
 * sets choices aside applies at once with Undo; one that removes or resets something asks first, then offers Undo too.
 */
export const GenerateModelCard = ({
  draft,
  isLoadingModels,
  loadError,
  models,
  onCommitSettings,
  selectedModel,
  supportedModels,
}: GenerateModelCardProps) => {
  const { i18n, t } = useTranslation();
  const ui = useGenerationUi();
  const { openManager } = ui.models;
  const projectId = ui.project.activeProjectId;
  const selectId = useId();
  const openManagerForMainModels = useCallback(() => openManager({ modelType: 'main' }), [openManager]);
  const [isRetryingModels, setIsRetryingModels] = useState(false);
  const { refresh: refreshModels } = ui.models;
  const retryModels = useCallback(() => {
    setIsRetryingModels(true);
    return refreshModels().finally(() => setIsRetryingModels(false));
  }, [refreshModels]);
  // Shared with the palette, which asks this card to confirm a lossy switch it cannot show itself.
  const pendingSwitchModel = usePendingGenerateModelSwitch(projectId);
  // On a Canvas source the width and height are the frame, which a switch keeps for a hosted provider.
  const isPendingOnCanvas = useIsCanvasSource(pendingSwitchModel !== null);
  const modelIssues = useGenerateSectionIssues('model');
  const isMissing =
    selectedModel !== undefined && models.length > 0 && !models.some((model) => model.key === selectedModel.key);

  // Constant until a switch awaits confirmation; then the open dialog lists what the latest draft would change.
  const pendingLines = useExternalStoreSelector(
    draft.subscribe,
    draft.getSnapshot,
    (settings: GenerateSettings): string[] =>
      pendingSwitchModel
        ? describeModelSwitchChanges(
            getGenerateModelSelectionResult({
              currentValues: settings,
              isCanvasFrame: isPendingOnCanvas,
              model: pendingSwitchModel,
              models,
            }),
            t,
            i18n.resolvedLanguage,
            'widgets.generate.switchModelLines'
          )
        : NO_LINES,
    areArraysEqual
  );

  const readSwitch = (model: GenerateModelConfig) => {
    const before = draft.getSnapshot();
    const isCanvasFrame = ui.invocationSource.getSnapshot() === 'canvas';
    const result = getGenerateModelSelectionResult({ currentValues: before, isCanvasFrame, model, models });

    return { before, result, switchedValues: getGenerateValuesRevertPatch(before, result.settings) };
  };

  const commitSwitch = (
    model: GenerateModelConfig,
    applyDefaults: ModelSwitchDefaults | 'failed' | null,
    confirmed: SwitchedValues | null
  ) => {
    const { before, result, switchedValues } = readSwitch(model);

    // The draft may have been edited while the defaults loaded, so the switch can lose something nobody confirmed.
    if (isLossyModelSwitch(result) && !(confirmed && coversSwitchedValues(confirmed, switchedValues))) {
      requestGenerateModelSwitchConfirmation({ model, projectId });
      return;
    }

    const defaults =
      typeof applyDefaults === 'function'
        ? applyDefaults(result.settings, model, models, t, i18n.resolvedLanguage)
        : null;
    const settings = defaults?.settings ?? result.settings;
    // The model the draft held, which a switch still loading can have changed since this render.
    const previousModel =
      selectedModel?.key === before.modelKey
        ? selectedModel
        : models.find(
            (candidate): candidate is GenerateModelConfig =>
              candidate.key === before.modelKey && isGenerateModelConfig(candidate)
          );

    onCommitSettings(settings);

    // A first pick has nothing to go back to.
    if (previousModel) {
      const revertPatch = getGenerateValuesRevertPatch({ ...before, model: previousModel }, { ...settings, model });

      notifyGenerateModelSwitched({
        ...(defaults
          ? { defaults: { changes: defaults.message, status: 'applied' as const } }
          : applyDefaults === 'failed'
            ? { defaults: { status: 'failed' as const } }
            : {}),
        locale: i18n.resolvedLanguage,
        model,
        notifications: ui.notifications,
        projectId,
        result,
        revertPatch,
        settings: ui.settings,
        t,
      });
    } else if (applyDefaults === 'failed') {
      ui.notifications.info(
        t('widgets.generate.switchedModel', { name: model.name }),
        t('widgets.generate.switchChanges.defaultsFailed')
      );
    }
  };

  const commitModelSelection = (
    model: GenerateModelConfig,
    isLatestPick: () => boolean,
    confirmed: SwitchedValues | null
  ) => {
    if (!ui.project.applyModelDefaultsOnSwitch) {
      commitSwitch(model, null, confirmed);
      return;
    }

    const { readActiveProjectId } = ui.project;
    // The draft follows the active project, so a pick whose project was left while loading is dropped.
    const commitIfStillActive = (applyDefaults: ModelSwitchDefaults | 'failed') => {
      if (isLatestPick() && readActiveProjectId() === projectId) {
        commitSwitch(model, applyDefaults, confirmed);
      }
    };

    void loadModelSwitchDefaults().then(commitIfStillActive, () => commitIfStillActive('failed'));
  };

  const selectModel = (model: GenerateModelConfig) => {
    // Every pick, the same model included, drops one still loading the model's defaults.
    const isLatestPick = startModelSwitchPick();

    if (model.key === selectedModel?.key) {
      return;
    }

    if (isLossyModelSwitch(readSwitch(model).result)) {
      requestGenerateModelSwitchConfirmation({ model, projectId });
      return;
    }

    commitModelSelection(model, isLatestPick, null);
  };

  const confirmLines = ui.project.applyModelDefaultsOnSwitch
    ? [...pendingLines, t('widgets.generate.switchModelLines.defaults')]
    : pendingLines;
  const focusModelSelect = () => document.getElementById(selectId)?.click();
  const hasNoSupportedModels = !isLoadingModels && !loadError && supportedModels.length === 0;

  return (
    <Stack data-generate-section="model" gap="1" py="1">
      {/* The Field describes the picker with the model's issues, which have no one-step fix: the picker is it. */}
      <Field
        error={modelIssues.length > 0 ? modelIssues.map((issue) => describeGenerationIssue(t, issue)).join(' ') : null}
        hint="model"
        label={t('widgets.generate.model')}
      >
        <ModelSelect
          filter={(model) => isGenerateModelConfig(model) && isGenerateModelSelectable(model)}
          id={selectId}
          isClearable={false}
          modelTypes={MAIN_MODEL_TYPES}
          placeholder={
            isMissing && selectedModel
              ? t('widgets.generate.modelMissingPlaceholder', { name: selectedModel.name })
              : t('widgets.generate.selectModel')
          }
          value={selectedModel?.key ?? null}
          onChange={(model) => {
            if (isGenerateModelConfig(model) && isGenerateModelSelectable(model)) {
              selectModel(model);
            }
          }}
        />
      </Field>

      {isMissing ? (
        <HStack gap="1.5">
          <Button size="sm" variant="outline" onClick={focusModelSelect}>
            {t('widgets.generate.chooseAnotherModel')}
          </Button>
          <Button size="sm" variant="ghost" onClick={openManagerForMainModels}>
            {t('widgets.generate.openModelManager')}
          </Button>
        </HStack>
      ) : null}

      {selectedModel ? null : isLoadingModels ? (
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.generate.loadingModels')}
        </Text>
      ) : loadError ? (
        <LoadError
          detail={loadError}
          isRetrying={isRetryingModels}
          layout="inline"
          message={t('widgets.generate.modelsCouldNotLoad')}
          onRetry={retryModels}
        />
      ) : hasNoSupportedModels ? (
        <Stack gap="1.5">
          <Text color="fg.error" fontSize="xs">
            {t('widgets.generate.noSupportedModels')}
          </Text>
          <Button alignSelf="flex-start" size="sm" variant="outline" onClick={openManagerForMainModels}>
            {t('widgets.generate.openModelManager')}
          </Button>
        </Stack>
      ) : null}

      <ConfirmDialog
        body={
          <Stack gap="1.5">
            <Text fontSize="lg">{t('widgets.generate.switchModelBody', { name: pendingSwitchModel?.name ?? '' })}</Text>
            <Stack as="ul" gap="1" listStyleType="disc" ps="5">
              {confirmLines.map((line) => (
                <Text key={line} as="li" color="fg.muted" fontSize="md">
                  {line}
                </Text>
              ))}
            </Stack>
          </Stack>
        }
        confirmLabel={t('widgets.generate.switchModelConfirm')}
        isOpen={pendingSwitchModel !== null}
        title={t('widgets.generate.switchModelTitle')}
        onClose={clearGenerateModelSwitchConfirmation}
        onConfirm={() => {
          if (pendingSwitchModel) {
            // Close before committing, so the dialog animates out listing what was confirmed, not the switched draft.
            clearGenerateModelSwitchConfirmation();
            commitModelSelection(
              pendingSwitchModel,
              startModelSwitchPick(),
              readSwitch(pendingSwitchModel).switchedValues
            );
          }
        }}
      />
    </Stack>
  );
};
