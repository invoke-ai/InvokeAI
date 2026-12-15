import type { ModelConfig, ModelTaxonomyType } from '@features/models';
import type { UpscaleWidgetValues } from '@features/upscale/core/types';

import { useFieldContext } from '@chakra-ui/react';
import { ModelSelect, useHasModelPickerCandidates } from '@features/models/react';
import {
  getSrCanvasIssue,
  isFlux1Vae,
  isSrFactor,
  SR_CREATIVITY_MAX,
  SR_CREATIVITY_MIN,
  SR_FACTORS,
  srModelNeedsVae,
} from '@features/upscale/core/settings';
import { Field } from '@platform/ui/Field';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { SegmentedControl, type SegmentedControlProps } from '@platform/ui/SegmentedControl';
import { memo, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

const SR_MODEL_TYPES: readonly ModelTaxonomyType[] = ['kandinsky_image_sr'];
const VAE_MODEL_TYPES: readonly ModelTaxonomyType[] = ['vae'];
const SR_CREATIVITY_MARKS = [SR_CREATIVITY_MIN, 4, SR_CREATIVITY_MAX];
const SR_FACTOR_OPTIONS = SR_FACTORS.map((factor) => ({ label: `${factor}×`, value: String(factor) }));

/** Field gives its description and invalid state only to its own inputs; the segment group's root takes them here. */
const FieldSegmentedControl = (props: SegmentedControlProps) => {
  const field = useFieldContext();

  return (
    <SegmentedControl aria-describedby={field?.ariaDescribedby} aria-invalid={field?.invalid || undefined} {...props} />
  );
};

type UpscaleSrModelFieldsProps = Pick<
  UpscaleWidgetValues,
  'inputImage' | 'srCreativity' | 'srFactor' | 'srModel' | 'srVae'
> & {
  onPatch: (patch: Partial<UpscaleWidgetValues>) => void;
  onSelectModel: (model: ModelConfig | null) => void;
};

/** SR model mode's part of Source & treatment: the model, the VAE a transformer-only build lacks, Scale, Creativity. */
export const UpscaleSrModelFields = memo(function UpscaleSrModelFields({
  inputImage,
  onPatch,
  onSelectModel,
  srCreativity,
  srFactor,
  srModel,
  srVae,
}: UpscaleSrModelFieldsProps) {
  const { t } = useTranslation();
  const hasSrModels = useHasModelPickerCandidates({ modelTypes: SR_MODEL_TYPES });
  const hasFlux1Vaes = useHasModelPickerCandidates({ filter: isFlux1Vae, modelTypes: VAE_MODEL_TYPES });
  // A Diffusers folder decodes with its own VAE, so the picker shows only for a build that has none.
  const needsVae = srModel !== null && srModelNeedsVae(srModel);
  const set = useMemo(
    () => ({
      creativity: (value: number) => onPatch({ srCreativity: value }),
      factor: (value: string) => {
        const factor = Number(value);

        if (isSrFactor(factor)) {
          onPatch({ srFactor: factor });
        }
      },
      vae: (model: ModelConfig | null) => onPatch({ srVae: isFlux1Vae(model) ? model : null }),
    }),
    [onPatch]
  );
  const scaleLabel = t('widgets.upscale.scale');
  const creativityLabel = t('widgets.upscale.creativity');
  // The node's canvas limit, named before queueing rather than after the run fails.
  const scaleError = !isSrFactor(srFactor)
    ? `${scaleLabel} must be 1, 2 or 4.`
    : inputImage
      ? (getSrCanvasIssue(inputImage, srFactor) ?? undefined)
      : undefined;
  const creativityError =
    Number.isInteger(srCreativity) && srCreativity >= SR_CREATIVITY_MIN && srCreativity <= SR_CREATIVITY_MAX
      ? undefined
      : `${creativityLabel} must be a whole number between ${SR_CREATIVITY_MIN} and ${SR_CREATIVITY_MAX}.`;

  return (
    <>
      <Field
        error={
          srModel
            ? undefined
            : hasSrModels === false
              ? t('widgets.upscale.srModelNotInstalled')
              : t('widgets.upscale.srModelRequired')
        }
        helpText={srModel ? t('widgets.upscale.srModelHelp') : undefined}
        hint="srModel"
        label={t('widgets.upscale.srModel')}
      >
        <ModelSelect
          installAction
          invalid={!srModel}
          modelTypes={SR_MODEL_TYPES}
          placeholder={t('widgets.upscale.selectSrModel')}
          value={srModel?.key ?? null}
          onChange={onSelectModel}
        />
      </Field>
      {needsVae ? (
        <Field
          error={
            srVae
              ? undefined
              : hasFlux1Vaes === false
                ? t('widgets.upscale.srVaeNotInstalled')
                : t('widgets.upscale.srVaeRequired')
          }
          helpText={srVae ? t('widgets.upscale.srVaeHelp') : undefined}
          hint="vae"
          label={t('widgets.upscale.srVae')}
        >
          <ModelSelect
            filter={isFlux1Vae}
            installAction
            invalid={!srVae}
            modelTypes={VAE_MODEL_TYPES}
            placeholder={t('widgets.upscale.selectSrVae')}
            scopeLabel={t('widgets.upscale.srVaeScope')}
            value={srVae?.key ?? null}
            onChange={set.vae}
          />
        </Field>
      ) : null}
      <Field error={scaleError} helpText={t('widgets.upscale.srScaleHelp')} hint="upscaleScale" label={scaleLabel}>
        <FieldSegmentedControl
          ariaLabel={scaleLabel}
          options={SR_FACTOR_OPTIONS}
          value={String(srFactor)}
          onChange={set.factor}
        />
      </Field>
      <ScrubberField
        error={creativityError}
        helpText={t('widgets.upscale.srCreativityHelp')}
        hint="srCreativity"
        label={creativityLabel}
        marks={SR_CREATIVITY_MARKS}
        max={SR_CREATIVITY_MAX}
        min={SR_CREATIVITY_MIN}
        step={1}
        value={srCreativity}
        onChange={set.creativity}
      />
    </>
  );
});
