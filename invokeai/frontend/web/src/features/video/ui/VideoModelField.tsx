/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop -- the React Compiler memoizes these handlers and elements, as in GenerateModelCard. */
import type { MainModelConfig } from '@features/generation/contracts';
import type { ModelConfig, ModelTaxonomyType } from '@features/models';
import type { VideoWidgetValues } from '@features/video/core/types';
import type {
  VideoModelSelectionResult,
  VideoModelSwitchAdjustment,
  VideoModelSwitchLossKey,
} from '@features/video/core/videoPolicies';
import type { ReactNode } from 'react';

import { Box, HStack, NativeSelect, Stack, Text } from '@chakra-ui/react';
import { isMainModelConfig } from '@features/generation/settings';
import { ModelSelect, useHasModelPickerCandidates } from '@features/models/react';
import { DEFAULT_HOSTED_H3 } from '@features/video/core/settings';
import { getVideoModelSelectionResult, isVideoModelSelectable } from '@features/video/core/videoPolicies';
import { resolveVideoWidgetValues } from '@features/video/core/widgetValues';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { Field } from '@platform/ui';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { toaster } from '@platform/ui/toaster';
import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useVideoUiActions } from './VideoUiContext';

export const VideoChoiceField = ({
  label,
  value,
  onChange,
  children,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  children: ReactNode;
}) => (
  <Field label={label}>
    <NativeSelect.Root>
      <NativeSelect.Field aria-label={label} value={value} onChange={(event) => onChange(event.currentTarget.value)}>
        {children}
      </NativeSelect.Field>
      <NativeSelect.Indicator />
    </NativeSelect.Root>
  </Field>
);

export const VideoServiceField = ({ hosted }: { hosted: boolean }) => {
  const { t } = useTranslation();
  const { patchValues } = useVideoUiActions();
  return (
    <Stack px="2" pt="2">
      <VideoChoiceField
        label={t('widgets.video.hosted.service')}
        value={hosted ? 'minimax' : 'local'}
        onChange={(value) => {
          flushWorkbenchDrafts();
          patchValues((current) =>
            value === 'minimax'
              ? { hostedH3: current.lastHostedH3 ?? { ...DEFAULT_HOSTED_H3 }, lastHostedH3: undefined }
              : { hostedH3: undefined, lastHostedH3: current.hostedH3 }
          );
        }}
      >
        <option value="local">{t('widgets.video.hosted.local')}</option>
        <option value="minimax">{t('widgets.video.hosted.serviceName')}</option>
      </VideoChoiceField>
    </Stack>
  );
};

const MAIN_MODEL_TYPES: readonly ModelTaxonomyType[] = ['main'];

// `labelKey` is spelled out per entry so the translation-key scan checks each one.
const LOSS_LABELS: Record<VideoModelSwitchLossKey, { labelKey: string }> = {
  componentSourceModel: { labelKey: 'widgets.video.switchModelLosses.componentSourceModel' },
  conditioningClip: { labelKey: 'widgets.video.switchModelLosses.conditioningClip' },
  firstFrame: { labelKey: 'widgets.video.switchModelLosses.firstFrame' },
  h3HybridBaseModel: { labelKey: 'widgets.video.switchModelLosses.h3HybridBaseModel' },
  h3TextEncoderModel: { labelKey: 'widgets.video.switchModelLosses.h3TextEncoderModel' },
  h3TransformerModel: { labelKey: 'widgets.video.switchModelLosses.h3TransformerModel' },
  initialVideo: { labelKey: 'widgets.video.switchModelLosses.initialVideo' },
  lastFrame: { labelKey: 'widgets.video.switchModelLosses.lastFrame' },
  ltx2DurationHeadModel: { labelKey: 'widgets.video.switchModelLosses.ltx2DurationHeadModel' },
  ltx2TextEncoderModel: { labelKey: 'widgets.video.switchModelLosses.ltx2TextEncoderModel' },
  references: { labelKey: 'widgets.video.switchModelLosses.references' },
  trimmedInitialVideo: { labelKey: 'widgets.video.switchModelLosses.trimmedInitialVideo' },
  vae: { labelKey: 'widgets.video.switchModelLosses.vae' },
  wanLowNoiseModel: { labelKey: 'widgets.video.switchModelLosses.wanLowNoiseModel' },
  wanT5EncoderModel: { labelKey: 'widgets.video.switchModelLosses.wanT5EncoderModel' },
};

// Adjusted values are named as their controls are labelled, so they can be found on screen.
const ADJUSTMENT_LABELS: Record<VideoModelSwitchAdjustment, { labelKey: string }> = {
  acceleration: { labelKey: 'widgets.video.acceleration' },
  advancedGuidance: { labelKey: 'widgets.video.advancedGuidance' },
  autoDuration: { labelKey: 'widgets.video.autoDuration' },
  cfgLowNoise: { labelKey: 'widgets.video.cfgLowNoise' },
  fps: { labelKey: 'widgets.video.fps' },
  frames: { labelKey: 'widgets.video.frames' },
  steps: { labelKey: 'widgets.video.steps' },
  targetResolution: { labelKey: 'widgets.video.targetResolution' },
};

const findSelectableModel = (models: readonly ModelConfig[], key: string) => {
  const model = models.find((candidate) => candidate.key === key) ?? null;

  return isMainModelConfig(model) && isVideoModelSelectable(model) ? model : null;
};

/**
 * The video model picker. A switch that would discard user-supplied setup waits for confirmation; any other switch
 * applies at once and reports the values it adjusted.
 */
export const VideoModelField = ({
  models,
  modelsLoaded,
  projectId,
  values,
}: {
  models: readonly ModelConfig[];
  modelsLoaded: boolean;
  projectId: string;
  values: VideoWidgetValues;
}) => {
  const { i18n, t } = useTranslation();
  const { patchValues } = useVideoUiActions();
  const hasVideoModels = useHasModelPickerCandidates({ filter: isVideoModelSelectable, modelTypes: MAIN_MODEL_TYPES });
  // The picker keeps its default id, which keys its remembered view and base filter; focus returns through this.
  const pickerRef = useRef<HTMLDivElement>(null);
  // Retain only the target and its project; the dialog previews, and confirmation applies, against live settings.
  const [loadMode, setLoadMode] = useState<'auto' | 'ref2va' | 'fl2va'>('auto');
  const [pendingSwitch, setPendingSwitch] = useState<{
    modelKey: string;
    projectId: string;
    mode: 'auto' | 'ref2va' | 'fl2va';
  } | null>(null);
  const hasH3Checkpoints = models.some(
    (model) => isVideoModelSelectable(model) && model.base === 'minimax-h3' && model.format === 'checkpoint'
  );
  const pickerFilter = (model: ModelConfig) =>
    isVideoModelSelectable(model) &&
    (loadMode === 'auto' || model.base !== 'minimax-h3' || model.format === 'checkpoint');
  const pendingModel =
    pendingSwitch?.projectId === projectId ? findSelectableModel(models, pendingSwitch.modelKey) : null;

  // A target uninstalled while the dialog is open, or a project switch under it, closes it without applying.
  if (pendingSwitch && !pendingModel) {
    setPendingSwitch(null);
  }

  // One transition for the preview, the decision, and the confirmed write, so they cannot disagree. The view shows
  // panel values reconciled with the catalog; stored values are judged the same way.
  const getTransition = (current: VideoWidgetValues, model: MainModelConfig, mode: 'auto' | 'ref2va' | 'fl2va') => {
    const h3TaskOverride = mode === 'auto' ? undefined : mode;
    return getVideoModelSelectionResult({
      currentSettings: resolveVideoWidgetValues(current, modelsLoaded ? models : undefined),
      model,
      models,
      h3TaskOverride,
    });
  };
  const preview = pendingModel ? getTransition(values, pendingModel, pendingSwitch?.mode ?? 'auto') : null;

  const formatList = (labels: string[]) =>
    new Intl.ListFormat(i18n.resolvedLanguage, { style: 'long', type: 'conjunction' }).format(labels);
  const formatAdjustments = (adjustments: readonly VideoModelSwitchAdjustment[]) =>
    formatList(adjustments.map((adjustment) => t(ADJUSTMENT_LABELS[adjustment].labelKey)));

  const selectModel = (candidate: ModelConfig | null) => {
    if (!isMainModelConfig(candidate) || !pickerFilter(candidate)) {
      return;
    }

    // Commit pending concept and prompt drafts first, so the switch is judged against, and keeps, what they hold.
    flushWorkbenchDrafts();

    let result = undefined as VideoModelSelectionResult | undefined;

    // Decide and apply in one functional patch, against the latest stored values rather than this render's.
    patchValues((current) => {
      result = getTransition(current, candidate, loadMode);

      return result.losses.length > 0
        ? {}
        : {
            ...result.settings,
            model: candidate,
          };
    });

    if (!result) {
      return;
    }

    setLoadMode('auto');
    if (result.losses.length > 0) {
      setPendingSwitch({ modelKey: candidate.key, projectId, mode: loadMode });
    } else if (result.adjustments.length > 0) {
      toaster.create({
        description: t('widgets.video.settingsAdjustedDescription', { labels: formatAdjustments(result.adjustments) }),
        title: t('widgets.video.settingsAdjusted'),
        type: 'info',
      });
    }
  };

  const confirmSwitch = () => {
    if (!pendingModel) {
      return;
    }

    flushWorkbenchDrafts();
    // Close before writing, so the dialog animates out showing the list that was confirmed, not the switched panel.
    setPendingSwitch(null);
    // Recompute against the settings as they stand now: they may have changed while the dialog was open.
    patchValues((current) => ({
      ...getTransition(current, pendingModel, pendingSwitch?.mode ?? 'auto').settings,
      model: pendingModel,
    }));
  };

  return (
    <>
      <Field
        error={
          values.model
            ? undefined
            : hasVideoModels === false
              ? t('widgets.video.modelNotInstalled')
              : t('widgets.video.modelRequired')
        }
        hint="model"
        label={t('widgets.video.mainModel')}
      >
        <Box ref={pickerRef} minW="0" w="full">
          <ModelSelect
            filter={pickerFilter}
            installAction
            invalid={!values.model}
            modelTypes={MAIN_MODEL_TYPES}
            placeholder={t('widgets.video.selectModel')}
            value={values.model?.key ?? null}
            pickerHeader={
              hasH3Checkpoints ? (
                <Box px="2" pt="2" pb="1">
                  <Text fontSize="xs" color="fg.muted">
                    {t('widgets.video.h3LoadMode')}
                  </Text>
                  <HStack gap="1" mt="1">
                    {(['auto', 'ref2va', 'fl2va'] as const).map((mode) => (
                      <Button
                        key={mode}
                        size="sm"
                        variant={loadMode === mode ? 'solid' : 'outline'}
                        aria-pressed={loadMode === mode}
                        onClick={() => setLoadMode(mode)}
                      >
                        {mode === 'auto' ? t('widgets.video.h3Detected') : mode === 'ref2va' ? 'Ref2VA' : 'FL2VA'}
                      </Button>
                    ))}
                  </HStack>
                  <Text fontSize="xs" color="fg.muted" mt="1">
                    {t('widgets.video.h3OverrideHelp')}
                  </Text>
                </Box>
              ) : undefined
            }
            onChange={selectModel}
            onPickerClose={() => setLoadMode('auto')}
          />
        </Box>
      </Field>

      <ConfirmDialog
        body={
          preview ? (
            <>
              {preview.losses.length > 0 ? (
                <Text fontSize="lg">
                  {t('widgets.video.switchModelBody', {
                    labels: formatList(preview.losses.map(({ count, key }) => t(LOSS_LABELS[key].labelKey, { count }))),
                    name: pendingModel?.name ?? '',
                  })}
                </Text>
              ) : null}
              {preview.adjustments.length > 0 ? (
                <Text color="fg.muted" fontSize="md">
                  {t('widgets.video.switchModelAdjusts', { labels: formatAdjustments(preview.adjustments) })}
                </Text>
              ) : null}
            </>
          ) : null
        }
        confirmLabel={t('widgets.video.switchModelConfirm')}
        finalFocusEl={() => pickerRef.current?.querySelector<HTMLElement>('[aria-haspopup="listbox"]') ?? null}
        isOpen={pendingModel !== null}
        title={t('widgets.video.switchModelTitle')}
        onClose={() => setPendingSwitch(null)}
        onConfirm={confirmSwitch}
      />
    </>
  );
};
