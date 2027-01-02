import type { ModelConfig } from '@features/models/core/types';
import type { TFunction } from 'i18next';

import { Badge } from '@chakra-ui/react';
import { getModelBaseColorPalette, getModelBaseLabel } from '@features/models/core/baseIdentity';
import { getModelFormatLabel } from '@features/models/core/taxonomy';
import { useTranslation } from 'react-i18next';

export const ModelBaseBadge = ({ base }: { base: ModelConfig['base'] }) => (
  <Badge colorPalette={getModelBaseColorPalette(base)} flexShrink={0} fontSize="xs" size="lg" variant="surface">
    {getModelBaseLabel(base)}
  </Badge>
);

export const ModelFormatBadge = ({ format }: { format: ModelConfig['format'] }) => (
  <Badge colorPalette="gray" flexShrink={0} fontSize="xs" size="lg" variant="surface">
    {getModelFormatLabel(format)}
  </Badge>
);

export const MissingFileBadge = () => {
  const { t } = useTranslation();

  return (
    <Badge colorPalette="red" flexShrink={0} fontSize="xs" size="lg" variant="surface">
      {t('models.missingFile')}
    </Badge>
  );
};

/** A hosted model that cannot generate; the label says why. */
export const LockedModelBadge = ({ label }: { label: string }) => (
  <Badge colorPalette="orange" flexShrink={0} fontSize="xs" size="lg" variant="surface">
    {label}
  </Badge>
);

/** Short reason a hosted model is locked, or null; the detail view spells it out. */
export const getExternalLockLabel = (
  model: Pick<ModelConfig, 'definition_missing' | 'locked_version'>,
  t: TFunction
): string | null =>
  model.definition_missing
    ? t('models.externalLock.definitionMissing')
    : model.locked_version
      ? t('models.externalLock.requiresVersion', { version: model.locked_version })
      : null;
