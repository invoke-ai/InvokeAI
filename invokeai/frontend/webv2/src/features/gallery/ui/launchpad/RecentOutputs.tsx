import type { GalleryImage } from '@features/gallery/core/types';

import { Box, Flex, SimpleGrid, Skeleton, Text } from '@chakra-ui/react';
import { ALL_READABLE_BOARDS_ID, listPaletteImages } from '@features/gallery/data/backend';
import { getGalleryImageThumbnailUrl } from '@features/gallery/data/imageUrls';
import { GalleryThumbnailImage } from '@features/gallery/ui/useGalleryImageRecovery';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

/** Read account-wide recent output directly from the backend; widget recents are project-scoped. */

const OUTPUT_COUNT = 8;
const GRID_COLUMNS = { base: 4, md: 8 } as const;

export const RecentOutputs = () => {
  const { t } = useTranslation();
  const [images, setImages] = useState<GalleryImage[] | null>(null);

  useMountEffect(() => {
    const owner = captureAccountScope();

    void listPaletteImages({
      boardId: ALL_READABLE_BOARDS_ID,
      galleryView: 'images',
      limit: OUTPUT_COUNT,
      searchTerm: '',
      signal: owner.signal,
    })
      .then((page) => {
        if (isAccountScopeCurrent(owner)) {
          setImages(page.images);
        }
      })
      .catch(() => {
        if (isAccountScopeCurrent(owner)) {
          setImages([]);
        }
      });
  });

  if (images !== null && images.length === 0) {
    return null;
  }

  return (
    <Flex direction="column" gap="3">
      <Text fontWeight="700">{t('launchpad.home.recentOutputs')}</Text>
      <SimpleGrid columns={GRID_COLUMNS} gap="2">
        {images === null
          ? Array.from({ length: OUTPUT_COUNT }, (_value, index) => (
              <Skeleton aspectRatio={1} key={index} rounded="md" />
            ))
          : images.map((image) => <RecentOutput image={image} key={image.imageName} />)}
      </SimpleGrid>
    </Flex>
  );
};

const RECENT_OUTPUT_STYLE = { height: '100%', objectFit: 'cover', width: '100%' } as const;

const RecentOutput = ({ image }: { image: GalleryImage }) => (
  <Box aspectRatio={1} bg="bg.muted" overflow="hidden" rounded="md">
    <GalleryThumbnailImage alt="" style={RECENT_OUTPUT_STYLE} url={getGalleryImageThumbnailUrl(image.imageName)} />
  </Box>
);
