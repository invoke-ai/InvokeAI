/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-jsx-as-prop */
import type {
  FluxDypePreset,
  GenerateModelConfig,
  GenerateSettings,
  Ideogram4SamplerPreset,
} from '@features/generation/core/types';
import type { ReactNode } from 'react';

import { Box, createListCollection, HStack, Image, Input, Stack, Text } from '@chakra-ui/react';
import {
  getDefaultGenerateSettings,
  getGenerationUiPolicy,
  getGuidanceBoundReason,
  getGuidanceInputMax,
  getGuidanceSliderMax,
  getSchedulerOptions,
} from '@features/generation/core/baseGenerationPolicies';
import { getEffectivePrompts } from '@features/generation/core/promptTemplates';
import {
  DEFAULT_FLUX_DYPE_EXPONENT,
  DEFAULT_FLUX_DYPE_SCALE,
  DEFAULT_MOSS_IMAGE_UNCOND_SKIP_LAYERS,
  DEFAULT_SENSENOVA_IMAGE_CFG_SCALE,
  DEFAULT_SENSENOVA_CRITIQUE_TOKEN_LIMIT,
  DEFAULT_SENSENOVA_MAX_REVISIONS,
  DEFAULT_SENSENOVA_TIMESTEP_SHIFT,
  MAX_SENSENOVA_CRITIQUE_TOKEN_LIMIT,
  MAX_SENSENOVA_MAX_REVISIONS,
  MIN_SENSENOVA_CRITIQUE_TOKEN_LIMIT,
  MIN_SENSENOVA_MAX_REVISIONS,
  DEFAULT_TIMESTEP_SHIFT,
  FLUX_DYPE_PRESETS,
  getDynamicPromptsConfig,
  getEffectiveIdeogram4Sampling,
  IDEOGRAM4_GUIDANCE_MAX,
  IDEOGRAM4_GUIDANCE_MIN,
  IDEOGRAM4_MU_MAX,
  IDEOGRAM4_MU_MIN,
  IDEOGRAM4_SAMPLER_PRESETS,
  IDEOGRAM4_STEPS_MAX,
  IDEOGRAM4_STEPS_MIN,
  isFluxDypePreset,
  isIdeogram4SamplerPreset,
  isValidMossImageSkipLayers,
  MAX_FLUX_DYPE_EXPONENT,
  MAX_FLUX_DYPE_SCALE,
  MAX_KREA2_SEED_VARIANCE_STRENGTH,
  MAX_MOSS_IMAGE_SKIP_LAYER,
  MAX_TIMESTEP_SHIFT,
  MAX_ZIMAGE_SEED_VARIANCE_STRENGTH,
  MIN_TIMESTEP_SHIFT,
  MIN_ZIMAGE_SEED_VARIANCE_RANDOMIZE_PERCENT,
  parseMossImageSkipLayers,
} from '@features/generation/core/settings';
import { useRegisterDraftFlusher } from '@platform/react/draftRegistry';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { Combobox } from '@platform/ui/Combobox';
import { Field } from '@platform/ui/Field';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { Select } from '@platform/ui/Select';
import { SliderNumberField } from '@platform/ui/SliderNumberField';
import { Tooltip } from '@platform/ui/Tooltip';
import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { GenerateConditioningRebalanceField } from './GenerateConditioningRebalanceField';
import { type GenerateDraft, pickGenerateSettings } from './generateDebounce';
import {
  type CanvasDenoisingStrength,
  type GenerationQueueInsights,
  useGenerationQueueInsights,
  useGenerationUi,
} from './GenerationUiContext';
import { GenerateCollapsibleSection } from './shared/GenerateCollapsibleSection';
import { GenerateFieldContextMenu } from './shared/GenerateFieldContextMenu';
import { GenerateIssueNotes } from './shared/GenerateIssues';
import { GenerateToggleSwitch } from './shared/GenerateToggleSwitch';
import { type DefaultSource, getDefaultSource, getFieldResetLabel } from './shared/modelDefaultSettings';
import { SeedField as SharedSeedField, useIdenticalIterationsStatus } from './shared/SeedField';
import { useDynamicPrompts } from './useDynamicPrompts';

const STEPS_SLIDER_MAX = 100;
/** The useful shift range; the input accepts the node's full `ge=0` span up to 10. */
const TIMESTEP_SHIFT_SLIDER_MIN = 1;
const TIMESTEP_SHIFT_SLIDER_MAX = 7;
const TIMESTEP_SHIFT_MARKS = [{ label: String(DEFAULT_TIMESTEP_SHIFT), value: DEFAULT_TIMESTEP_SHIFT }];
/** The exponent's `le=1000` bound is far beyond any documented recipe (0.5–2), so the track stops at 10. */
const DYPE_EXPONENT_SLIDER_MAX = 10;
const formatPercent = (value: number): string => `${value}%`;

interface GenerateRenderSectionProps {
  draft: GenerateDraft;
  selectedModel: GenerateModelConfig | undefined;
  onCommit: (patch: Partial<GenerateSettings>) => void;
  onCommitImmediate: (patch: Partial<GenerateSettings>) => void;
}

const selectRenderSettings = pickGenerateSettings([
  'batchCount',
  'cfgScale',
  'dynamicPromptsCombinatorial',
  'dynamicPromptsEnabled',
  'dynamicPromptsMaxPrompts',
  'dynamicPromptsResample',
  'dynamicPromptsSampleSeed',
  'dynamicPromptsSeedBehaviour',
  'fluxDypeExponent',
  'fluxDypePreset',
  'fluxDypeScale',
  'flux3PromptUpsamplerEnabled',
  'ideogram4ColorPalette',
  'ideogram4GuidanceScale',
  'ideogram4Mu',
  'ideogram4SamplerPreset',
  'ideogram4Steps',
  'krea2RebalanceEnabled',
  'krea2RebalanceMultiplier',
  'krea2RebalanceWeights',
  'krea2SeedVarianceEnabled',
  'krea2SeedVarianceRandomizePercent',
  'krea2SeedVarianceStrength',
  'mossImageUncondSkipLayers',
  // The seed field counts the prompts the effective positive prompt expands to.
  'negativePrompt',
  'positivePrompt',
  'promptTemplate',
  'qwenImageShift',
  'referenceImages',
  'scheduler',
  'seed',
  'seedMode',
  'sensenovaImageCfgScale',
  'sensenovaSelfCorrection',
  'sensenovaMaxRevisions',
  'sensenovaCritiqueTokenLimit',
  'sensenovaTimestepShift',
  'steps',
  'wanGuidanceScaleLowNoise',
  'zImageSeedVarianceEnabled',
  'zImageSeedVarianceRandomizePercent',
  'zImageSeedVarianceStrength',
  'zImageShift',
]);

interface RenderFieldsProps {
  settings: ReturnType<typeof selectRenderSettings>;
  onCommit: GenerateRenderSectionProps['onCommit'];
}

const IDEOGRAM4_PRESET_LABELS: Record<Ideogram4SamplerPreset, string> = {
  V4_DEFAULT_20: 'Default',
  V4_QUALITY_48: 'Quality',
  V4_TURBO_12: 'Turbo',
};

const IDEOGRAM4_PRESET_COLLECTION = createListCollection({
  items: Object.entries(IDEOGRAM4_SAMPLER_PRESETS).map(([value, { steps }]) => ({
    label: `${IDEOGRAM4_PRESET_LABELS[value as Ideogram4SamplerPreset]} (${steps} steps)`,
    value,
  })),
});

const Ideogram4SamplingFields = ({ onCommit, settings }: RenderFieldsProps) => {
  const { t } = useTranslation();

  return (
    <>
      <Field label={t('widgets.generate.ideogram4SamplerPreset')} labelPlacement="inside">
        <Select
          aria-label={t('widgets.generate.ideogram4SamplerPreset')}
          collection={IDEOGRAM4_PRESET_COLLECTION}
          value={[settings.ideogram4SamplerPreset]}
          onValueChange={({ value }) => {
            const preset = value[0];

            if (isIdeogram4SamplerPreset(preset)) {
              onCommit({ ideogram4SamplerPreset: preset });
            }
          }}
        />
      </Field>
      {/* Null inherits the preset; switches avoid numeric sentinels. */}
      <GenerateToggleSwitch
        checked={settings.ideogram4Steps !== null}
        helpText={t('widgets.generate.ideogram4PresetDerived')}
        label={t('widgets.generate.ideogram4Steps')}
        onCheckedChange={(checked) => onCommit({ ideogram4Steps: checked ? 48 : null })}
      >
        {settings.ideogram4Steps !== null ? (
          <SliderNumberField
            ariaLabel={t('widgets.generate.ideogram4Steps')}
            max={IDEOGRAM4_STEPS_MAX}
            min={IDEOGRAM4_STEPS_MIN}
            step={1}
            value={settings.ideogram4Steps}
            onChange={(value) => onCommit({ ideogram4Steps: value })}
          />
        ) : null}
      </GenerateToggleSwitch>
      <GenerateToggleSwitch
        checked={settings.ideogram4GuidanceScale !== null}
        helpText={t('widgets.generate.ideogram4PresetDerived')}
        label={t('widgets.generate.ideogram4GuidanceScale')}
        onCheckedChange={(checked) => onCommit({ ideogram4GuidanceScale: checked ? 5 : null })}
      >
        {settings.ideogram4GuidanceScale !== null ? (
          <SliderNumberField
            ariaLabel={t('widgets.generate.ideogram4GuidanceScale')}
            max={IDEOGRAM4_GUIDANCE_MAX}
            min={IDEOGRAM4_GUIDANCE_MIN}
            step={0.1}
            value={settings.ideogram4GuidanceScale}
            onChange={(value) => onCommit({ ideogram4GuidanceScale: value })}
          />
        ) : null}
      </GenerateToggleSwitch>
      <GenerateToggleSwitch
        checked={settings.ideogram4Mu !== null}
        helpText={t('widgets.generate.ideogram4MuHelp')}
        label={t('widgets.generate.ideogram4Mu')}
        onCheckedChange={(checked) => onCommit({ ideogram4Mu: checked ? 1 : null })}
      >
        {settings.ideogram4Mu !== null ? (
          <SliderNumberField
            ariaLabel={t('widgets.generate.ideogram4Mu')}
            max={IDEOGRAM4_MU_MAX}
            min={IDEOGRAM4_MU_MIN}
            step={0.1}
            value={settings.ideogram4Mu}
            onChange={(value) => onCommit({ ideogram4Mu: value })}
          />
        ) : null}
      </GenerateToggleSwitch>
      <Field label={t('widgets.generate.ideogram4ColorPalette')} helpText={t('widgets.generate.ideogram4ColorHelp')}>
        <Input
          value={settings.ideogram4ColorPalette.join(', ')}
          onChange={(event) =>
            onCommit({
              ideogram4ColorPalette: event.target.value
                .split(',')
                .map((entry) => entry.trim())
                .filter((entry) => entry !== ''),
            })
          }
        />
      </Field>
    </>
  );
};

const formatSkipLayers = (layers: readonly number[]): string => layers.join(', ');

const isSameSkipLayers = (left: readonly number[], right: readonly number[]): boolean =>
  left.length === right.length && left.every((layer, index) => layer === right[index]);

/** Text typed into the skip-layer field, and the stored list from before the edit began. */
interface SkipLayersDraft {
  text: string;
  layers: readonly number[];
}

/**
 * The blocks MOSS-Image's negative branch skips. Typing only edits a draft, with its error shown while the text is not
 * a list of blocks; the list commits when the field loses focus or drafts flush before Invoke. Text that is not a list
 * then restores the list from before the edit, so no prefix typed on the way ever commits. Either way the field then
 * shows the stored list unique and ascending: exactly what is sent. A stored list changed from elsewhere (recall,
 * reset, preset) replaces the draft typed over the old one. CFG 1 runs no negative branch, so the field rests disabled
 * there.
 */
const MossImageSkipLayersField = ({
  onCommitImmediate,
  settings,
}: {
  settings: RenderFieldsProps['settings'];
  /** Immediate, so a commit made while drafts flush is in the settings Invoke reads. */
  onCommitImmediate: (patch: Partial<GenerateSettings>) => void;
}) => {
  const { t } = useTranslation();
  const [draft, setDraft] = useState<SkipLayersDraft | null>(null);
  const stored = settings.mossImageUncondSkipLayers;
  const activeDraft = draft && isSameSkipLayers(draft.layers, stored) ? draft : null;
  const text = activeDraft?.text ?? formatSkipLayers(stored);
  const parsed = parseMossImageSkipLayers(text);
  const isValid = parsed !== null && isValidMossImageSkipLayers(parsed);
  const label = t('widgets.generate.mossImageSkipLayers');
  const isCfgOff = settings.cfgScale <= 1;

  const finishEditing = () => {
    if (activeDraft && isValid && !isSameSkipLayers(parsed, activeDraft.layers)) {
      onCommitImmediate({ mossImageUncondSkipLayers: parsed });
    }
    setDraft(null);
  };

  useRegisterDraftFlusher(finishEditing);

  return (
    <GenerateFieldContextMenu
      copyValue={() => formatSkipLayers(stored)}
      fieldLabel={label}
      // Disabled while CFG is off, when the layers are not used: no change to undo then.
      isAtDefault={isCfgOff || isSameSkipLayers(stored, DEFAULT_MOSS_IMAGE_UNCOND_SKIP_LAYERS)}
      onReset={() => {
        setDraft(null);
        onCommitImmediate({ mossImageUncondSkipLayers: [...DEFAULT_MOSS_IMAGE_UNCOND_SKIP_LAYERS] });
      }}
      resetLabel={t('widgets.generate.resetToDefault')}
    >
      <Field
        disabled={isCfgOff}
        error={
          isCfgOff || isValid
            ? null
            : t('widgets.generate.mossImageSkipLayersInvalid', { max: MAX_MOSS_IMAGE_SKIP_LAYER })
        }
        helpText={
          isCfgOff
            ? t('widgets.generate.mossImageSkipLayersCfgOff')
            : t('widgets.generate.mossImageSkipLayersHelp', {
                defaultLayers: formatSkipLayers(DEFAULT_MOSS_IMAGE_UNCOND_SKIP_LAYERS),
                max: MAX_MOSS_IMAGE_SKIP_LAYER,
              })
        }
        label={label}
      >
        <Input
          aria-label={label}
          value={text}
          onBlur={finishEditing}
          onChange={(event) => setDraft({ layers: activeDraft?.layers ?? stored, text: event.target.value })}
        />
      </Field>
    </GenerateFieldContextMenu>
  );
};

/** Null low-noise guidance inherits main guidance. */
const WanLowNoiseGuidanceField = ({ onCommit, settings }: RenderFieldsProps) => {
  const { t } = useTranslation();

  return (
    <GenerateToggleSwitch
      checked={settings.wanGuidanceScaleLowNoise !== null}
      helpText={t('widgets.generate.wanGuidanceLowNoiseHelp')}
      label={t('widgets.generate.wanGuidanceLowNoise')}
      onCheckedChange={(checked) => onCommit({ wanGuidanceScaleLowNoise: checked ? settings.cfgScale : null })}
    >
      {settings.wanGuidanceScaleLowNoise !== null ? (
        <SliderNumberField
          ariaLabel={t('widgets.generate.wanGuidanceLowNoise')}
          max={20}
          min={1}
          step={0.1}
          value={settings.wanGuidanceScaleLowNoise}
          onChange={(value) => onCommit({ wanGuidanceScaleLowNoise: value })}
        />
      ) : null}
    </GenerateToggleSwitch>
  );
};

/** Off by default: every new prompt loads a 9B model. The model slot appears in Components while this is on. */
const Flux3PromptUpsamplerField = ({ onCommit, settings }: RenderFieldsProps) => {
  const { t } = useTranslation();

  return (
    <GenerateToggleSwitch
      checked={settings.flux3PromptUpsamplerEnabled}
      helpText={t('widgets.generate.flux3PromptUpsamplerHelp')}
      label={t('widgets.generate.flux3PromptUpsampler')}
      onCheckedChange={(flux3PromptUpsamplerEnabled) => onCommit({ flux3PromptUpsamplerEnabled })}
    />
  );
};

/**
 * Perturbs conditioning between seeds — a variation concern, so it sits by the seed. Krea-2 and Z-Image each have their
 * own enhancer node with the same three settings.
 */
const SeedVarianceFields = ({
  enabled,
  maxStrength,
  minRandomizePercent,
  onChange,
  randomizePercent,
  strength,
}: {
  enabled: boolean;
  maxStrength: number;
  minRandomizePercent: number;
  randomizePercent: number;
  strength: number;
  onChange: (patch: { enabled?: boolean; randomizePercent?: number; strength?: number }) => void;
}) => {
  const { t } = useTranslation();

  return (
    <>
      <GenerateToggleSwitch
        checked={enabled}
        helpText={t('widgets.generate.seedVarianceHelp')}
        hint="seedVariance"
        label={t('widgets.generate.seedVariance')}
        onCheckedChange={(checked) => onChange({ enabled: checked })}
      />
      {enabled ? (
        <>
          <ScrubberField
            hint="seedVarianceStrength"
            label={t('widgets.generate.seedVarianceStrength')}
            max={maxStrength}
            min={0}
            step={0.05}
            value={strength}
            onChange={(value) => onChange({ strength: value })}
          />
          <ScrubberField
            formatValue={formatPercent}
            hint="seedVarianceRandomize"
            label={t('widgets.generate.seedVarianceRandomize')}
            max={100}
            min={minRandomizePercent}
            step={1}
            value={randomizePercent}
            onChange={(value) => onChange({ randomizePercent: value })}
          />
        </>
      ) : null}
    </>
  );
};

const Krea2SeedVarianceFields = ({ onCommit, settings }: RenderFieldsProps) => (
  <SeedVarianceFields
    enabled={settings.krea2SeedVarianceEnabled}
    maxStrength={MAX_KREA2_SEED_VARIANCE_STRENGTH}
    minRandomizePercent={0}
    randomizePercent={settings.krea2SeedVarianceRandomizePercent}
    strength={settings.krea2SeedVarianceStrength}
    onChange={({ enabled, randomizePercent, strength }) =>
      onCommit({
        ...(enabled === undefined ? {} : { krea2SeedVarianceEnabled: enabled }),
        ...(randomizePercent === undefined ? {} : { krea2SeedVarianceRandomizePercent: randomizePercent }),
        ...(strength === undefined ? {} : { krea2SeedVarianceStrength: strength }),
      })
    }
  />
);

const ZImageSeedVarianceFields = ({ onCommit, settings }: RenderFieldsProps) => (
  <SeedVarianceFields
    enabled={settings.zImageSeedVarianceEnabled}
    maxStrength={MAX_ZIMAGE_SEED_VARIANCE_STRENGTH}
    minRandomizePercent={MIN_ZIMAGE_SEED_VARIANCE_RANDOMIZE_PERCENT}
    randomizePercent={settings.zImageSeedVarianceRandomizePercent}
    strength={settings.zImageSeedVarianceStrength}
    onChange={({ enabled, randomizePercent, strength }) =>
      onCommit({
        ...(enabled === undefined ? {} : { zImageSeedVarianceEnabled: enabled }),
        ...(randomizePercent === undefined ? {} : { zImageSeedVarianceRandomizePercent: randomizePercent }),
        ...(strength === undefined ? {} : { zImageSeedVarianceStrength: strength }),
      })
    }
  />
);

/** Preset labels name the trigger condition, which the backend IDs leave implicit. */
const FLUX_DYPE_PRESET_LABEL_KEYS: Record<FluxDypePreset, string> = {
  '4k': 'widgets.generate.dypePreset4k',
  area: 'widgets.generate.dypePresetArea',
  auto: 'widgets.generate.dypePresetAuto',
  manual: 'widgets.generate.dypePresetManual',
  off: 'widgets.generate.dypePresetOff',
};

/** The scale and exponent only reach the node under the manual preset, so they only show then. */
const FluxDypeFields = ({ onCommit, settings }: RenderFieldsProps) => {
  const { t } = useTranslation();
  const presetCollection = useMemo(
    () =>
      createListCollection({
        items: FLUX_DYPE_PRESETS.map((value) => ({ label: t(FLUX_DYPE_PRESET_LABEL_KEYS[value]), value })),
      }),
    [t]
  );

  return (
    <>
      <Field hint="dypePreset" label={t('widgets.generate.dypePreset')} labelPlacement="inside">
        <Select
          aria-label={t('widgets.generate.dypePreset')}
          collection={presetCollection}
          value={[settings.fluxDypePreset]}
          onValueChange={({ value }) => {
            const preset = value[0];

            if (isFluxDypePreset(preset)) {
              onCommit({ fluxDypePreset: preset });
            }
          }}
        />
      </Field>
      {settings.fluxDypePreset === 'manual' ? (
        <>
          <ScrubberField
            defaultValue={DEFAULT_FLUX_DYPE_SCALE}
            label={t('widgets.generate.dypeScale')}
            marks={[DEFAULT_FLUX_DYPE_SCALE]}
            max={MAX_FLUX_DYPE_SCALE}
            min={0}
            step={0.1}
            value={settings.fluxDypeScale}
            onChange={(value) => onCommit({ fluxDypeScale: value })}
          />
          <ScrubberField
            defaultValue={DEFAULT_FLUX_DYPE_EXPONENT}
            inputMax={MAX_FLUX_DYPE_EXPONENT}
            label={t('widgets.generate.dypeExponent')}
            marks={[DEFAULT_FLUX_DYPE_EXPONENT]}
            max={DYPE_EXPONENT_SLIDER_MAX}
            min={0}
            step={0.1}
            value={settings.fluxDypeExponent}
            onChange={(value) => onCommit({ fluxDypeExponent: value })}
          />
        </>
      ) : null}
    </>
  );
};

/** Null lets the denoise node derive the shift from the image size; the override starts at the Lightning value. */
const TimestepShiftField = ({
  helpText,
  onChange,
  shift,
}: {
  helpText: string;
  shift: number | null;
  onChange: (shift: number | null) => void;
}) => {
  const { t } = useTranslation();

  return (
    <GenerateToggleSwitch
      checked={shift !== null}
      helpText={helpText}
      hint="timestepShift"
      label={t('widgets.generate.timestepShift')}
      onCheckedChange={(checked) => onChange(checked ? DEFAULT_TIMESTEP_SHIFT : null)}
    >
      {shift !== null ? (
        <SliderNumberField
          ariaLabel={t('widgets.generate.timestepShift')}
          marks={TIMESTEP_SHIFT_MARKS}
          max={TIMESTEP_SHIFT_SLIDER_MAX}
          min={TIMESTEP_SHIFT_SLIDER_MIN}
          numberInputMax={MAX_TIMESTEP_SHIFT}
          numberInputMin={MIN_TIMESTEP_SHIFT}
          step={0.1}
          value={shift}
          // The input reports each keystroke, so typing 0.5 passes through 0. Settings read a shift outside its bounds
          // as auto, which would drop the override mid-edit; the input clamps it on blur instead.
          onChange={(next) => {
            if (next >= MIN_TIMESTEP_SHIFT && next <= MAX_TIMESTEP_SHIFT) {
              onChange(next);
            }
          }}
        />
      ) : null}
    </GenerateToggleSwitch>
  );
};

const selectSeedHistory = (insights: GenerationQueueInsights) => insights.seedHistory;

/** Clicking an executed seed switches to fixed mode. */
const SeedField = ({ onCommit, settings }: RenderFieldsProps) => {
  const { t } = useTranslation();
  const seedHistory = useGenerationQueueInsights(selectSeedHistory);
  // Share expansion queries so seed counts match submission without duplicate fetches.
  const expansion = useDynamicPrompts(getEffectivePrompts(settings).positivePrompt, getDynamicPromptsConfig(settings));

  return (
    <SharedSeedField
      batchCount={settings.batchCount}
      label={t('common.seed')}
      promptCount={expansion.prompts.length}
      seed={settings.seed}
      seedBehaviour={settings.dynamicPromptsSeedBehaviour}
      seedMode={settings.seedMode}
      onCommit={onCommit}
    >
      {seedHistory.length > 0 ? (
        <HStack gap="1" pt="0.5">
          <Text color="fg.subtle" fontSize="xs">
            {t('widgets.generate.recentSeeds')}
          </Text>
          {seedHistory.map((item) => (
            <Tooltip key={item.seed} content={t('widgets.generate.useSeed', { seed: item.seed })}>
              <Box
                aria-label={t('widgets.generate.useSeed', { seed: item.seed })}
                as="button"
                bg="bg.emphasized"
                borderColor={
                  settings.seedMode !== 'random' && settings.seed === item.seed ? 'accent.solid' : 'border.subtle'
                }
                borderWidth="1px"
                boxSize="5"
                overflow="hidden"
                rounded="3px"
                onClick={() => onCommit({ seed: item.seed, seedMode: 'fixed' })}
              >
                {item.thumbnailUrl ? (
                  <Image alt="" boxSize="full" draggable={false} objectFit="cover" src={item.thumbnailUrl} />
                ) : null}
              </Box>
            </Tooltip>
          ))}
        </HStack>
      ) : null}
    </SharedSeedField>
  );
};

const RENDER_RESET_LABEL_KEYS = {
  withScheduler: {
    base: 'widgets.generate.sectionMenu.resetStepsGuidanceAndSchedulerBase',
    mixed: 'widgets.generate.sectionMenu.resetStepsGuidanceAndSchedulerMixed',
    model: 'widgets.generate.sectionMenu.resetStepsGuidanceAndScheduler',
  },
  withoutScheduler: {
    base: 'widgets.generate.sectionMenu.resetStepsAndGuidanceBase',
    mixed: 'widgets.generate.sectionMenu.resetStepsAndGuidanceMixed',
    model: 'widgets.generate.sectionMenu.resetStepsAndGuidance',
  },
} as const satisfies Record<string, Record<DefaultSource, string>>;

export const GenerateRenderSection = ({
  draft,
  onCommit,
  onCommitImmediate,
  selectedModel,
}: GenerateRenderSectionProps) => {
  const { t } = useTranslation();
  const { CanvasDenoisingStrength: CanvasDenoisingStrengthSlot, models, project } = useGenerationUi();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectRenderSettings);
  const modelDefaults = selectedModel ? getDefaultGenerateSettings(selectedModel) : null;
  const uiPolicy = getGenerationUiPolicy(selectedModel);
  const familyBase = selectedModel && selectedModel.type !== 'external_image_generator' ? selectedModel.base : null;
  const isIdeogram4 = familyBase === 'ideogram-4';
  const hasSenseNovaReferences = settings.referenceImages.some(
    ({ config, isEnabled }) => isEnabled && config.type === 'sensenova_reference_image' && config.image !== null
  );
  const sampling = isIdeogram4
    ? getEffectiveIdeogram4Sampling(settings)
    : { guidanceScale: settings.cfgScale, steps: settings.steps };
  const guidanceLabel = isIdeogram4 ? t('widgets.generate.ideogram4GuidanceScale') : uiPolicy.guidanceLabel;

  // Cap both input and track at the architecture ceiling without crossing the floor.
  const guidanceInputMax = getGuidanceInputMax(uiPolicy.guidanceMax);
  const guidanceSliderMax = getGuidanceSliderMax(uiPolicy.guidanceMin, uiPolicy.guidanceMax);
  // Validate recalled/persisted values inline because they bypass model-selection clamps.
  const guidanceError = selectedModel ? getGuidanceBoundReason(selectedModel, settings.cfgScale) : null;

  const commitNumber = (key: 'cfgScale' | 'steps', value: number) => {
    if (!Number.isFinite(value)) {
      return;
    }

    onCommit({ [key]: value });
  };

  const seedStatus = useIdenticalIterationsStatus(settings.batchCount, uiPolicy.seedVisible ? settings.seedMode : null);
  const seedSummary = uiPolicy.seedVisible
    ? settings.seedMode === 'random'
      ? t('common.seedMode.random')
      : settings.seedMode === 'fixed'
        ? settings.seed
        : t('widgets.generate.seedSummary', {
            mode: t(`common.seedMode.${settings.seedMode}`),
            seed: settings.seed,
          })
    : null;

  // The model-governed values this section shows, as the header's reset-all restores them; null when it shows none.
  const modelDefaultsPatch: Partial<GenerateSettings> | null =
    modelDefaults && !uiPolicy.samplingFixed
      ? {
          cfgScale: modelDefaults.cfgScale,
          steps: modelDefaults.steps,
          ...(uiPolicy.schedulerVisible ? { scheduler: modelDefaults.scheduler } : {}),
        }
      : null;
  const isAtModelDefaults =
    modelDefaultsPatch !== null &&
    Object.entries(modelDefaultsPatch).every(([key, value]) => settings[key as keyof typeof settings] === value);
  const resetLabel = (setting: 'scheduler' | 'steps' | 'cfgScale') =>
    getFieldResetLabel(setting, selectedModel, models.getBaseLabel, t);
  const sectionSettings: ('scheduler' | 'steps' | 'cfgScale')[] = uiPolicy.schedulerVisible
    ? ['steps', 'cfgScale', 'scheduler']
    : ['steps', 'cfgScale'];
  const sectionSource = selectedModel ? getDefaultSource(selectedModel, sectionSettings) : 'base';
  const baseLabel = selectedModel?.type === 'main' ? models.getBaseLabel(selectedModel.base) : null;
  // An external model's fallbacks belong to no base, so they are plain defaults.
  const sectionResetLabel =
    sectionSource !== 'model' && baseLabel === null
      ? t('widgets.generate.sectionMenu.reset')
      : t(RENDER_RESET_LABEL_KEYS[uiPolicy.schedulerVisible ? 'withScheduler' : 'withoutScheduler'][sectionSource], {
          base: baseLabel,
          // Named as the field is: CFG, or Guidance on distilled-guidance models.
          guidance: uiPolicy.guidanceLabel,
        });

  const renderFields = (strengthField: ReactNode) => (
    <>
      {!isIdeogram4 && !uiPolicy.samplingFixed ? (
        <>
          <GenerateFieldContextMenu
            fieldLabel={t('widgets.generate.steps')}
            copyValue={() => String(settings.steps)}
            isAtDefault={modelDefaults !== null && settings.steps === modelDefaults.steps}
            resetLabel={resetLabel('steps')}
            onReset={modelDefaults ? () => onCommit({ steps: modelDefaults.steps }) : undefined}
          >
            <ScrubberField
              defaultValue={modelDefaults?.steps}
              hint="steps"
              inputMax={Number.MAX_SAFE_INTEGER}
              label={t('widgets.generate.steps')}
              marks={modelDefaults ? [modelDefaults.steps] : undefined}
              max={STEPS_SLIDER_MAX}
              min={1}
              step={1}
              value={settings.steps}
              onChange={(steps) => commitNumber('steps', steps)}
            />
          </GenerateFieldContextMenu>
          <GenerateFieldContextMenu
            fieldLabel={uiPolicy.guidanceLabel}
            copyValue={() => String(settings.cfgScale)}
            isAtDefault={modelDefaults !== null && settings.cfgScale === modelDefaults.cfgScale}
            resetLabel={resetLabel('cfgScale')}
            onReset={modelDefaults ? () => onCommit({ cfgScale: modelDefaults.cfgScale }) : undefined}
          >
            <ScrubberField
              defaultValue={modelDefaults?.cfgScale}
              error={guidanceError}
              hint="guidance"
              inputMax={guidanceInputMax}
              label={uiPolicy.guidanceLabel}
              marks={modelDefaults ? [modelDefaults.cfgScale] : undefined}
              max={guidanceSliderMax}
              min={uiPolicy.guidanceMin}
              step={0.5}
              value={settings.cfgScale}
              onChange={(cfgScale) => commitNumber('cfgScale', cfgScale)}
            />
          </GenerateFieldContextMenu>
          {/* The scrubber shows the message; this adds its one-step fix. */}
          <GenerateIssueNotes field="cfgScale" fixesOnly section="render" />
        </>
      ) : null}
      {familyBase === 'sensenova' ? (
        <GenerateFieldContextMenu
          fieldLabel={t('widgets.generate.sensenovaImageCfg')}
          copyValue={() => String(settings.sensenovaImageCfgScale)}
          isAtDefault={settings.sensenovaImageCfgScale === DEFAULT_SENSENOVA_IMAGE_CFG_SCALE}
          resetLabel={t('widgets.generate.resetToDefault')}
          onReset={() => onCommit({ sensenovaImageCfgScale: DEFAULT_SENSENOVA_IMAGE_CFG_SCALE })}
        >
          <ScrubberField
            defaultValue={DEFAULT_SENSENOVA_IMAGE_CFG_SCALE}
            helpText={t('widgets.generate.sensenovaImageCfgHelp')}
            inputMax={getGuidanceInputMax(null)}
            label={t('widgets.generate.sensenovaImageCfg')}
            max={10}
            min={1}
            step={0.1}
            value={settings.sensenovaImageCfgScale}
            onChange={(sensenovaImageCfgScale) => onCommit({ sensenovaImageCfgScale })}
          />
        </GenerateFieldContextMenu>
      ) : null}
      {strengthField}
      {familyBase === 'sensenova' ? (
        <GenerateFieldContextMenu
          fieldLabel={t('widgets.generate.timestepShift')}
          copyValue={() => String(settings.sensenovaTimestepShift)}
          isAtDefault={settings.sensenovaTimestepShift === DEFAULT_SENSENOVA_TIMESTEP_SHIFT}
          resetLabel={t('widgets.generate.resetToDefault')}
          onReset={() => onCommit({ sensenovaTimestepShift: DEFAULT_SENSENOVA_TIMESTEP_SHIFT })}
        >
          <ScrubberField
            defaultValue={DEFAULT_SENSENOVA_TIMESTEP_SHIFT}
            helpText={t('widgets.generate.sensenovaTimestepShiftHelp')}
            inputMax={MAX_TIMESTEP_SHIFT}
            inputMin={MIN_TIMESTEP_SHIFT}
            label={t('widgets.generate.timestepShift')}
            max={TIMESTEP_SHIFT_SLIDER_MAX}
            min={TIMESTEP_SHIFT_SLIDER_MIN}
            step={0.1}
            value={settings.sensenovaTimestepShift}
            onChange={(sensenovaTimestepShift) => onCommit({ sensenovaTimestepShift })}
          />
        </GenerateFieldContextMenu>
      ) : null}
      {familyBase === 'sensenova' ? (
        <GenerateToggleSwitch
          checked={settings.sensenovaSelfCorrection && !hasSenseNovaReferences}
          disabled={hasSenseNovaReferences}
          helpText={t(
            hasSenseNovaReferences
              ? 'widgets.generate.sensenovaSelfCorrectionReferencesHelp'
              : project.invocationSourceId === 'canvas'
                ? 'widgets.generate.sensenovaSelfCorrectionCanvasHelp'
                : 'widgets.generate.sensenovaSelfCorrectionHelp'
          )}
          label={t(
            project.invocationSourceId === 'canvas'
              ? 'widgets.generate.sensenovaSelfCorrectionCanvas'
              : 'widgets.generate.sensenovaSelfCorrection'
          )}
          onCheckedChange={(sensenovaSelfCorrection) => onCommit({ sensenovaSelfCorrection })}
        />
      ) : null}
      {familyBase === 'sensenova' && project.invocationSourceId === 'canvas' ? (
        <Text color="fg.subtle" fontSize="xs">
          {t('widgets.generate.sensenovaSelfCorrectionCanvasNotice')}
        </Text>
      ) : null}
      {familyBase === 'sensenova' && settings.sensenovaSelfCorrection && !hasSenseNovaReferences ? (
        <>
          <GenerateFieldContextMenu
            fieldLabel={t('widgets.generate.sensenovaMaxRevisions')}
            copyValue={() => String(settings.sensenovaMaxRevisions)}
            isAtDefault={settings.sensenovaMaxRevisions === DEFAULT_SENSENOVA_MAX_REVISIONS}
            resetLabel={t('widgets.generate.resetToDefault')}
            onReset={() => onCommit({ sensenovaMaxRevisions: DEFAULT_SENSENOVA_MAX_REVISIONS })}
          >
            <ScrubberField
              defaultValue={DEFAULT_SENSENOVA_MAX_REVISIONS}
              helpText={t('widgets.generate.sensenovaMaxRevisionsHelp')}
              inputMax={MAX_SENSENOVA_MAX_REVISIONS}
              inputMin={MIN_SENSENOVA_MAX_REVISIONS}
              label={t('widgets.generate.sensenovaMaxRevisions')}
              max={MAX_SENSENOVA_MAX_REVISIONS}
              min={MIN_SENSENOVA_MAX_REVISIONS}
              step={1}
              value={settings.sensenovaMaxRevisions}
              onChange={(sensenovaMaxRevisions) =>
                onCommit({ sensenovaMaxRevisions: Math.round(sensenovaMaxRevisions) })
              }
            />
          </GenerateFieldContextMenu>
          <GenerateFieldContextMenu
            fieldLabel={t('widgets.generate.sensenovaCritiqueTokenLimit')}
            copyValue={() => String(settings.sensenovaCritiqueTokenLimit)}
            isAtDefault={settings.sensenovaCritiqueTokenLimit === DEFAULT_SENSENOVA_CRITIQUE_TOKEN_LIMIT}
            resetLabel={t('widgets.generate.resetToDefault')}
            onReset={() => onCommit({ sensenovaCritiqueTokenLimit: DEFAULT_SENSENOVA_CRITIQUE_TOKEN_LIMIT })}
          >
            <ScrubberField
              defaultValue={DEFAULT_SENSENOVA_CRITIQUE_TOKEN_LIMIT}
              helpText={t('widgets.generate.sensenovaCritiqueTokenLimitHelp')}
              inputMax={MAX_SENSENOVA_CRITIQUE_TOKEN_LIMIT}
              inputMin={MIN_SENSENOVA_CRITIQUE_TOKEN_LIMIT}
              label={t('widgets.generate.sensenovaCritiqueTokenLimit')}
              max={MAX_SENSENOVA_CRITIQUE_TOKEN_LIMIT}
              min={MIN_SENSENOVA_CRITIQUE_TOKEN_LIMIT}
              step={512}
              value={settings.sensenovaCritiqueTokenLimit}
              onChange={(sensenovaCritiqueTokenLimit) =>
                onCommit({ sensenovaCritiqueTokenLimit: Math.round(sensenovaCritiqueTokenLimit) })
              }
            />
          </GenerateFieldContextMenu>
        </>
      ) : null}
      {familyBase === 'moss-image' ? (
        <MossImageSkipLayersField settings={settings} onCommitImmediate={onCommitImmediate} />
      ) : null}
      {familyBase === 'krea-2' ? (
        <GenerateConditioningRebalanceField
          settings={settings}
          onCommit={onCommit}
          onCommitImmediate={onCommitImmediate}
        />
      ) : null}
      {familyBase === 'wan' ? <WanLowNoiseGuidanceField settings={settings} onCommit={onCommit} /> : null}
      {familyBase === 'z-image' ? (
        <TimestepShiftField
          helpText={t('widgets.generate.timestepShiftHelp')}
          shift={settings.zImageShift}
          onChange={(zImageShift) => onCommit({ zImageShift })}
        />
      ) : null}
      {familyBase === 'qwen-image' ? (
        <TimestepShiftField
          helpText={t('widgets.generate.qwenImageShiftHelp')}
          shift={settings.qwenImageShift}
          onChange={(qwenImageShift) => onCommit({ qwenImageShift })}
        />
      ) : null}
      {familyBase === 'flux' ? <FluxDypeFields settings={settings} onCommit={onCommit} /> : null}
      {familyBase === 'flux3' ? <Flux3PromptUpsamplerField settings={settings} onCommit={onCommit} /> : null}
      {uiPolicy.schedulerVisible ? (
        <GenerateFieldContextMenu
          fieldLabel={t('widgets.generate.scheduler')}
          copyValue={() => settings.scheduler}
          isAtDefault={modelDefaults !== null && settings.scheduler === modelDefaults.scheduler}
          resetLabel={resetLabel('scheduler')}
          onReset={modelDefaults ? () => onCommit({ scheduler: modelDefaults.scheduler }) : undefined}
        >
          <Field hint="scheduler" label={t('widgets.generate.scheduler')} labelPlacement="inside">
            <Combobox
              aria-label={t('widgets.generate.scheduler')}
              options={getSchedulerOptions(selectedModel, settings.scheduler)}
              value={settings.scheduler}
              onValueChange={(scheduler) => onCommit({ scheduler })}
            />
          </Field>
        </GenerateFieldContextMenu>
      ) : null}
      {isIdeogram4 ? <Ideogram4SamplingFields settings={settings} onCommit={onCommit} /> : null}
      {uiPolicy.seedVisible ? <SeedField settings={settings} onCommit={onCommit} /> : null}
      {familyBase === 'krea-2' ? <Krea2SeedVarianceFields settings={settings} onCommit={onCommit} /> : null}
      {familyBase === 'z-image' ? <ZImageSeedVarianceFields settings={settings} onCommit={onCommit} /> : null}
    </>
  );

  const renderSection = (canvas: CanvasDenoisingStrength | null) => (
    <GenerateCollapsibleSection
      label={t('widgets.generate.render')}
      defaultOpen={false}
      isChanged={modelDefaultsPatch !== null && !isAtModelDefaults}
      sectionId="render"
      status={seedStatus}
      summary={
        uiPolicy.samplingFixed
          ? [canvas?.summary, seedSummary]
          : [sampling.steps, `${guidanceLabel} ${sampling.guidanceScale}`, canvas?.summary, seedSummary]
      }
      onReset={modelDefaultsPatch ? () => onCommit(modelDefaultsPatch) : undefined}
      // The seed, strength and family fields keep their values: only these have model defaults to return to.
      resetLabel={sectionResetLabel}
    >
      <Stack gap="2.5">
        <GenerateIssueNotes section="render" />
        {renderFields(canvas?.field ?? null)}
      </Stack>
    </GenerateCollapsibleSection>
  );

  // Hosted and SenseNova edits use image conditioning rather than the Canvas latent denoising strength.
  return project.invocationSourceId === 'canvas' &&
    selectedModel?.type !== 'external_image_generator' &&
    familyBase !== 'sensenova' ? (
    <CanvasDenoisingStrengthSlot>{renderSection}</CanvasDenoisingStrengthSlot>
  ) : (
    renderSection(null)
  );
};
