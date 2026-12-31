import type { GenerationModelCatalogItem as ModelConfig } from '@features/generation/contracts';
import type {
  GenerateLora,
  GenerateModelConfig,
  GenerateSettings,
  LoraModelConfig,
} from '@features/generation/core/types';

import { Flex, Icon, Stack, Text } from '@chakra-ui/react';
import {
  getKrea2EditLoraState,
  isReferenceImageSupported,
  needsEmptyCanvasFrameForReferenceBudget,
} from '@features/generation/core/baseGenerationPolicies';
import { setConceptsEnabled } from '@features/generation/core/conceptList';
import { setReferenceImagesEnabled, syncGenerateLorasWithModels } from '@features/generation/core/settings';
import {
  type GenerateDraft,
  type GenerateSettingsUpdate,
  pickGenerateSettings,
} from '@features/generation/ui/generateDebounce';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { MenuItem } from '@platform/ui/Menu';
import { TriangleAlertIcon } from 'lucide-react';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { GenerateConceptsContent, isCompatibleLora, isConceptInstalled } from './GenerateConceptsSection';
import { useGenerationUi, useIsCanvasSource } from './GenerationUiContext';
import { GenerateReferenceImagesContent } from './reference-images/GenerateReferenceImagesSection';
import { GenerateCollapsibleSection } from './shared/GenerateCollapsibleSection';

interface GenerateGuidanceSectionProps {
  draft: GenerateDraft;
  loraModels: LoraModelConfig[];
  models: readonly ModelConfig[];
  projectId: string;
  selectedModel: GenerateModelConfig | undefined;
  /** Debounced draft-update channel — reference-image edits ride the form's debounce. */
  onReferenceCommit: (update: GenerateSettingsUpdate) => void;
  /** Flushed update channel — concept rows debounce their own weight drafts first. */
  onConceptCommit: (update: GenerateSettingsUpdate) => void;
  onCommitImmediate: (patch: Partial<GenerateSettings>) => void;
}

const selectGuidanceSettings = pickGenerateSettings([
  'loras',
  'qwen3VLEncoderModel',
  'qwen3VLVisionTowerModel',
  'referenceImages',
]);

export const GenerateGuidanceSection = ({
  draft,
  loraModels,
  models,
  onCommitImmediate,
  onConceptCommit,
  onReferenceCommit,
  projectId,
  selectedModel,
}: GenerateGuidanceSectionProps) => {
  const { t } = useTranslation();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectGuidanceSettings);
  const referenceImagesSupported = isReferenceImageSupported(selectedModel, settings);
  const referenceImageCount = settings.referenceImages.length;
  const activeReferenceImages = referenceImagesSupported
    ? settings.referenceImages.filter((image) => image.isEnabled).length
    : 0;
  const ui = useGenerationUi();
  const catalogStatus = ui.models.status;
  const needsEmptyCanvasFrame = useIsCanvasSource(needsEmptyCanvasFrameForReferenceBudget(selectedModel, settings));
  // A concept's own switch is disabled while it cannot load, so the bulk switch passes it by too.
  const canToggleConcept = useCallback(
    (lora: GenerateLora) =>
      isCompatibleLora(lora, selectedModel) && isConceptInstalled(lora, loraModels, catalogStatus),
    [catalogStatus, loraModels, selectedModel]
  );
  const toggleableConcepts = settings.loras.filter(canToggleConcept);
  const activeConcepts = toggleableConcepts.filter((lora) => lora.isEnabled).length;
  const toggleableCount = toggleableConcepts.length + (referenceImagesSupported ? referenceImageCount : 0);
  const hasIncompatible =
    (!referenceImagesSupported && referenceImageCount > 0) ||
    Boolean(selectedModel && settings.loras.some((lora) => !isCompatibleLora(lora, selectedModel)));
  const activeCount = activeReferenceImages + activeConcepts;
  const totalCount = referenceImageCount + settings.loras.length;

  // Whether something here cannot run, or is all switched off, holds open or folded; what is active is a summary. Both
  // read as the title row's own summary text, so a section's state looks the same whichever kind it is.
  const isAllOff = activeCount === 0 && totalCount > 0;
  const status = useMemo(
    () => (
      <Flex align="center" fontSize="sm" gap="2">
        {hasIncompatible ? (
          <Flex as="span" align="center" color="fg.warning" gap="1">
            <Icon as={TriangleAlertIcon} aria-hidden boxSize="3" flexShrink={0} />
            {t('widgets.generate.incompatible')}
          </Flex>
        ) : null}
        {isAllOff ? (
          <Text as="span" color="fg.muted">
            {t('widgets.generate.offCount', { count: totalCount })}
          </Text>
        ) : null}
      </Flex>
    ),
    [hasIncompatible, isAllOff, t, totalCount]
  );
  const summary = useMemo(
    () =>
      activeCount === 0
        ? undefined
        : [
            activeCount === totalCount
              ? t('widgets.generate.activeCount', { count: activeCount })
              : t('widgets.generate.activeOfTotal', { active: activeCount, total: totalCount }),
          ],
    [activeCount, t, totalCount]
  );

  const setAllEnabled = useCallback(
    (isEnabled: boolean) =>
      onConceptCommit((current) => {
        const latestLoras = syncGenerateLorasWithModels(current.loras, loraModels);
        const loras = setConceptsEnabled(latestLoras, isEnabled, canToggleConcept);
        const referenceImages = isReferenceImageSupported(selectedModel, current)
          ? setReferenceImagesEnabled(current.referenceImages, isEnabled)
          : current.referenceImages;

        return loras === latestLoras && referenceImages === current.referenceImages
          ? current
          : { ...current, loras, referenceImages };
      }),
    [canToggleConcept, loraModels, onConceptCommit, selectedModel]
  );
  const disableAll = useCallback(() => setAllEnabled(false), [setAllEnabled]);
  const enableAll = useCallback(() => setAllEnabled(true), [setAllEnabled]);
  const menuItems = useMemo(
    () => (
      <>
        <MenuItem
          unavailableReason={activeCount === 0 ? t('widgets.generate.sectionMenu.disableAllUnavailable') : undefined}
          value="disable-all"
          onSelect={disableAll}
        >
          {t('widgets.generate.sectionMenu.disableAll')}
        </MenuItem>
        <MenuItem
          unavailableReason={
            activeCount === toggleableCount ? t('widgets.generate.sectionMenu.enableAllUnavailable') : undefined
          }
          value="enable-all"
          onSelect={enableAll}
        >
          {t('widgets.generate.sectionMenu.enableAll')}
        </MenuItem>
      </>
    ),
    [activeCount, disableAll, enableAll, t, toggleableCount]
  );

  return (
    <GenerateCollapsibleSection
      label={t('widgets.generate.guidance')}
      defaultOpen
      menuItems={menuItems}
      sectionId="guidance"
      status={status}
      summary={summary}
    >
      <Stack gap="2.5">
        <GenerateReferenceImagesContent
          models={models}
          visionComponents={settings}
          referenceImages={settings.referenceImages}
          selectedModel={selectedModel}
          onCommit={onReferenceCommit}
          onCommitImmediate={onCommitImmediate}
        />
        {needsEmptyCanvasFrame ? (
          <Text color="fg.warning" fontSize="xs" role="status" textWrap="pretty">
            {t('widgets.generate.canvasReferenceImageBudgetHint')}
          </Text>
        ) : null}
        {/* Not blocking: the run works, but without an edit LoRA it only copies the references. */}
        {getKrea2EditLoraState(selectedModel, settings) === 'noLora' ? (
          <Text color="fg.warning" fontSize="xs" role="status" textWrap="pretty">
            {t('widgets.generate.krea2EditReferencesNeedLora')}
          </Text>
        ) : null}
        <GenerateConceptsContent
          loraModels={loraModels}
          loras={settings.loras}
          projectId={projectId}
          selectedModel={selectedModel}
          onCommit={onConceptCommit}
        />
      </Stack>
    </GenerateCollapsibleSection>
  );
};
