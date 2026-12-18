import { canFilterGalleryStars } from '@features/gallery/core/semanticImageQuery';
import { ToggleIconButton } from '@platform/ui/Button';
import { StarIcon } from 'lucide-react';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import { useGalleryWidget } from './GalleryWidgetContext';

export const GalleryStarredFilterToggle = () => {
  const { t } = useTranslation();
  const { actions, gallery } = useGalleryWidget();
  const isUnavailable = !canFilterGalleryStars(gallery.semanticImageQuery);
  const handleCheckedChange = useCallback(
    (checked: boolean) => {
      if (!isUnavailable) {
        actions.setStarredOnly(checked);
      }
    },
    [actions, isUnavailable]
  );

  return (
    <ToggleIconButton
      aria-disabled={isUnavailable || undefined}
      checked={gallery.starredOnly && !isUnavailable}
      data-gallery-starred-filter-toggle
      flexShrink={0}
      icon={StarIcon}
      label={t('widgets.gallery.starredOnly')}
      size="md"
      tooltip={t(isUnavailable ? 'widgets.gallery.starredOnlyUnavailable' : 'widgets.gallery.starredOnlyTooltip')}
      onCheckedChange={handleCheckedChange}
    />
  );
};
