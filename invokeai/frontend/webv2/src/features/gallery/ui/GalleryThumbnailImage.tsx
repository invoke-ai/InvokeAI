import type { CSSProperties } from 'react';

import { Center } from '@chakra-ui/react';
import { ImageOffIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import { useGalleryImageRecovery } from './useGalleryImageRecovery';

/**
 * A compact, non-interactive thumbnail for surfaces outside the grid (filmstrip, deletion dialog, recent outputs). It
 * reports failures to the shared recovery probe and shows an icon in place of an image whose file the server says is
 * gone. An empty `alt` marks the thumbnail decorative; its stand-in is then hidden from assistive technology too.
 */
export const GalleryThumbnailImage = ({
  alt,
  draggable = false,
  loading,
  style,
  url,
}: {
  alt: string;
  draggable?: boolean;
  loading?: 'eager' | 'lazy';
  style?: CSSProperties;
  url: string;
}) => {
  const { t } = useTranslation();
  const { isMissing, onError, src } = useGalleryImageRecovery(url);

  if (isMissing) {
    return (
      <Center
        aria-hidden={alt === '' ? true : undefined}
        aria-label={alt === '' ? undefined : t('widgets.gallery.missingFile.title')}
        bg="bg.muted"
        color="fg.muted"
        h="full"
        role={alt === '' ? undefined : 'img'}
        w="full"
      >
        <ImageOffIcon aria-hidden="true" size={16} />
      </Center>
    );
  }

  return <img alt={alt} draggable={draggable} loading={loading} src={src} style={style} onError={onError} />;
};
