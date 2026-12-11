/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop */
import type { GenerateModelConfig, GenerateSettings } from '@features/generation/core/types';

import { createListCollection } from '@chakra-ui/react';
import {
  type ExternalFixedSize,
  findExternalResolutionPreset,
  getExternalAspectRatioSizes,
  getExternalFixedSizePatch,
  getExternalFixedSizes,
  getExternalResolutionPresets,
  isExternalTextOnlyCanvasModel,
  resolveExternalCanvasRequestSize,
} from '@features/generation/core/externalProvider';
import { Field } from '@platform/ui/Field';
import { Select } from '@platform/ui/Select';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

type SizeSettings = Pick<GenerateSettings, 'externalImageSize' | 'height' | 'width'>;

interface ExternalSizeSelectProps {
  /** The size is the Canvas frame, which the Canvas generates at the provider size nearest it. */
  isCanvasFrame: boolean;
  model: GenerateModelConfig | undefined;
  settings: SizeSettings;
  onCommit: (patch: Partial<GenerateSettings>) => void;
}

const presetKey = (preset: { aspect_ratio: string; image_size: string }): string =>
  `${preset.aspect_ratio}|${preset.image_size}`;

/** A preset's key, or a per-ratio size's ratio, as the options are keyed. */
const fixedSizeKey = (size: ExternalFixedSize): string =>
  size.imageSize === null
    ? size.aspectRatio
    : presetKey({ aspect_ratio: size.aspectRatio, image_size: size.imageSize });

/**
 * A hosted provider's own size table: named sizes per ratio (Gemini 3's `1K`/`2K`/`4K`), or one fixed size per ratio.
 * Renders nothing for free-form providers and local models. A size typed by hand shows as custom.
 */
export const ExternalSizeSelect = ({ isCanvasFrame, model, onCommit, settings }: ExternalSizeSelectProps) => {
  const { t } = useTranslation();
  // One table per model: the policy reads fresh arrays off the record, so the record is the memo key.
  const { collection, fixedSizes, presets, ratioSizes } = useMemo(() => {
    const presets = getExternalResolutionPresets(model);
    const ratioSizes = getExternalAspectRatioSizes(model);

    return {
      collection: createListCollection({
        items:
          presets.length > 0
            ? presets.map((preset) => ({ label: preset.label, value: presetKey(preset) }))
            : ratioSizes.map(([ratio, size]) => ({ label: `${ratio} (${size.width}×${size.height})`, value: ratio })),
      }),
      fixedSizes: getExternalFixedSizes(model),
      presets,
      ratioSizes,
    };
  }, [model]);

  if (presets.length === 0 && ratioSizes.length === 0) {
    return null;
  }

  const currentPreset = presets.length > 0 ? findExternalResolutionPreset(settings, model) : null;
  const currentRatio =
    presets.length > 0
      ? null
      : (ratioSizes.find(([, size]) => size.width === settings.width && size.height === settings.height)?.[0] ?? null);
  const value = currentPreset ? [presetKey(currentPreset)] : currentRatio ? [currentRatio] : [];
  // Hosted providers have no grid, so on a Canvas route the width and height are the frame itself.
  const canvasRequest =
    isCanvasFrame && model && value.length === 0 ? resolveExternalCanvasRequestSize(model, settings) : null;
  const canvasHelpKey =
    canvasRequest && canvasRequest.width * settings.height === canvasRequest.height * settings.width
      ? 'widgets.generate.providerSizeCanvasResizeHelp'
      : model && isExternalTextOnlyCanvasModel(model)
        ? 'widgets.generate.providerSizeCanvasCropTextHelp'
        : 'widgets.generate.providerSizeCanvasCropHelp';

  return (
    <Field
      label={t('widgets.generate.providerSize')}
      helpText={
        canvasRequest
          ? t(canvasHelpKey, { height: canvasRequest.height, width: canvasRequest.width })
          : t('widgets.generate.providerSizeHelp')
      }
    >
      <Select
        aria-label={t('widgets.generate.providerSize')}
        collection={collection}
        value={value}
        valueTextProps={{ placeholder: t('widgets.generate.providerSizeCustom') }}
        onValueChange={({ value: next }) => {
          const size = fixedSizes.find((candidate) => fixedSizeKey(candidate) === next[0]);

          if (size) {
            onCommit(getExternalFixedSizePatch(size));
          }
        }}
      />
    </Field>
  );
};
