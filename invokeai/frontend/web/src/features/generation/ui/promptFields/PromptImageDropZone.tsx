import type { GenerationSelectedImage } from '@features/generation/ui/GenerationUiContext';
import type { ReactNode } from 'react';

import { Box, Text } from '@chakra-ui/react';
import { useDndContext, useDndMonitor } from '@dnd-kit/core';
import { galleryImageUrls, isGalleryImageDragData, useGalleryImageDroppable } from '@features/gallery/utility';
import { DropZone } from '@platform/ui';
import { useId } from 'react';
import { useTranslation } from 'react-i18next';

const DROP_DATA = { kind: 'prompt-image' } as const;

export interface DroppedPromptImage {
  /** The dropped image, or null when the popover should follow the gallery selection. */
  image: GenerationSelectedImage | null;
  /** Hands the popover back to the gallery selection once it is done with the drop. */
  onClear: () => void;
}

/** Apart from the field: dnd-kit's context changes whenever any draggable or droppable in the app comes or goes. */
export const PromptImageDropZone = ({
  children,
  disabled,
  onDropImage,
}: {
  children: ReactNode;
  disabled: boolean;
  onDropImage: (image: GenerationSelectedImage) => void;
}) => {
  const { t } = useTranslation();
  const dropId = useId();
  const { active } = useDndContext();
  const { isOver, setNodeRef } = useGalleryImageDroppable({ data: DROP_DATA, disabled, id: dropId });
  const isDragActive = !disabled && isGalleryImageDragData(active?.data.current);

  useDndMonitor({
    onDragEnd: (event) => {
      const data = event.active.data.current;

      if (event.over?.id !== dropId || !isGalleryImageDragData(data)) {
        return;
      }

      // The popover describes one image, so a multi-image drag describes its first.
      const [first] = data.items;

      onDropImage({
        imageName: first.name,
        imageUrl: galleryImageUrls.full(first.name),
        thumbnailUrl: galleryImageUrls.thumbnail(first.name),
      });
    },
  });

  return (
    <Box ref={setNodeRef} position="relative">
      {children}
      {/* Keep pointer events off; dnd-kit targets the wrapper. */}
      {isDragActive ? (
        <DropZone
          alignItems="center"
          display="flex"
          inset="0"
          isOver={isOver}
          justifyContent="center"
          pointerEvents="none"
          position="absolute"
          variant="overlay"
          zIndex="2"
        >
          <Text color="fg" fontSize="lg" fontWeight="700" textAlign="center">
            {t('widgets.generate.dropImageToPrompt')}
          </Text>
        </DropZone>
      ) : null}
    </Box>
  );
};
