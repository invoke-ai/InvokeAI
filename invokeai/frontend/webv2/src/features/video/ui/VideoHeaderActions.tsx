/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import { Icon } from '@chakra-ui/react';
import { GenerationSectionJumpMenu } from '@features/generation/components';
import { useModelsSelector } from '@features/models';
import { getVideoSettingsWithModelDefaults } from '@features/video/core/videoPolicies';
import { resolveVideoWidgetValues } from '@features/video/core/widgetValues';
import { IconButton, Tooltip } from '@platform/ui';
import { RotateCcwIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import { useRegionBoundVideoUi } from './regionBoundVideoUi';
import { areVideoValuesEqual } from './videoComparators';
import { useVideoUi } from './VideoUiContext';

const sortLorasByKey = <T extends { model: { key: string } }>(loras: readonly T[]): T[] =>
  [...loras].sort((a, b) => a.model.key.localeCompare(b.model.key));

export const VideoHeaderActions = ({ instance }: { instance?: { id: string } }) => {
  const { t } = useTranslation();
  const { patchValues, rawValues, region } = useRegionBoundVideoUi(useVideoUi());
  const models = useModelsSelector((snapshot) => snapshot.models);
  // Wait for authoritative catalog data so reset cannot remove a valid accelerator pair.
  const modelsLoaded = useModelsSelector((snapshot) => snapshot.status) === 'loaded';
  const values = resolveVideoWidgetValues(rawValues, modelsLoaded ? models : undefined);
  const model = values.model;
  // A timeline region's length is its own, not a setting to reset: Frames shows it.
  const defaults =
    modelsLoaded && model
      ? {
          ...getVideoSettingsWithModelDefaults(values, model, models),
          model,
          ...(region ? { numFrames: values.numFrames } : {}),
        }
      : null;
  // LoRA order is insertion history, not a model-governed setting; compare as sets.
  const isAtModelDefaults = defaults
    ? areVideoValuesEqual(
        { ...values, loras: sortLorasByKey(values.loras) },
        { ...defaults, loras: sortLorasByKey(defaults.loras) }
      )
    : true;
  const label = t('widgets.video.resetAllToModelDefaults');

  const resetToModelDefaults = () => {
    if (defaults) {
      patchValues({ ...defaults });
    }
  };

  return (
    <>
      <GenerationSectionJumpMenu panelId={instance?.id} />
      <Tooltip content={label}>
        <IconButton
          aria-label={label}
          disabled={isAtModelDefaults || Boolean(region?.locked || region?.lost.length)}
          size="sm"
          variant="ghost"
          onClick={resetToModelDefaults}
        >
          <Icon as={RotateCcwIcon} boxSize="3.5" />
        </IconButton>
      </Tooltip>
    </>
  );
};
