import { Center, HStack, Stack, Text } from '@chakra-ui/react';
import { Button, IconButton } from '@platform/ui/Button';
import { ImageOffIcon, Trash2Icon, WrenchIcon } from 'lucide-react';
import { useCallback, type MouseEvent } from 'react';
import { useTranslation } from 'react-i18next';

interface GalleryMissingFileActions {
  /** Null unless the caller is an administrator, who can remove every missing record in Gallery maintenance. */
  onOpenMaintenance: (() => void) | null;
  /** Runs the host's deletion flow, which confirms and which the server authorizes per image. */
  onRemove: (() => void) | null;
}

/** What replaces a tile's image when its file is gone. The tile's own button wraps it, so it holds no controls. */
export const GalleryMissingTileVisual = () => {
  const { t } = useTranslation();

  return (
    <Center
      bg="bg.subtle"
      color="fg.muted"
      flexDirection="column"
      gap="1"
      h="full"
      inset="0"
      position="absolute"
      px="1"
      w="full"
    >
      <ImageOffIcon aria-hidden="true" />
      <Text fontSize="xs" lineClamp={2} textAlign="center">
        {t('widgets.gallery.missingFile.title')}
      </Text>
    </Center>
  );
};

const stopPropagation = (event: MouseEvent) => event.stopPropagation();

/** Beside a missing tile's button, as the star toggle is: pointer-only, the item menu has the keyboard path. */
export const GalleryMissingTileActions = ({ onOpenMaintenance, onRemove }: GalleryMissingFileActions) => {
  const { t } = useTranslation();
  const handleRemove = useCallback(
    (event: MouseEvent) => {
      event.stopPropagation();
      onRemove?.();
    },
    [onRemove]
  );
  const handleOpenMaintenance = useCallback(
    (event: MouseEvent) => {
      event.stopPropagation();
      onOpenMaintenance?.();
    },
    [onOpenMaintenance]
  );

  if (!onRemove && !onOpenMaintenance) {
    return null;
  }

  return (
    <HStack bottom="1" gap="1" insetInlineEnd="1" position="absolute" zIndex="1">
      {onOpenMaintenance ? (
        <IconButton
          aria-label={t('widgets.gallery.missingFile.maintenance')}
          size="xs"
          tabIndex={-1}
          tooltip={t('widgets.gallery.missingFile.maintenance')}
          variant="solid"
          onAuxClick={stopPropagation}
          onClick={handleOpenMaintenance}
          onDoubleClick={stopPropagation}
        >
          <WrenchIcon />
        </IconButton>
      ) : null}
      {onRemove ? (
        <IconButton
          aria-label={t('widgets.gallery.missingFile.remove')}
          colorPalette="red"
          size="xs"
          tabIndex={-1}
          tooltip={t('widgets.gallery.missingFile.remove')}
          variant="solid"
          onAuxClick={stopPropagation}
          onClick={handleRemove}
          onDoubleClick={stopPropagation}
        >
          <Trash2Icon />
        </IconButton>
      ) : null}
    </HStack>
  );
};

/** The viewer's stand-in for an image whose file is gone. */
export const GalleryMissingFileNotice = ({
  name,
  onOpenMaintenance,
  onRemove,
}: GalleryMissingFileActions & { name: string }) => {
  const { t } = useTranslation();

  return (
    <Center data-gallery-missing-file="" flex="1" minH="0" p="4">
      <Stack align="center" color="fg.muted" gap="3" maxW="full" textAlign="center">
        <ImageOffIcon aria-hidden="true" size={40} />
        <Stack gap="0.5" minW="0">
          <Text color="fg" fontSize="lg" fontWeight="medium" role="status">
            {t('widgets.gallery.missingFile.title')}
          </Text>
          <Text fontSize="md" overflowWrap="anywhere">
            {name}
          </Text>
        </Stack>
        {onRemove || onOpenMaintenance ? (
          <HStack gap="2" justify="center" wrap="wrap">
            {onRemove ? (
              <Button colorPalette="red" size="sm" variant="outline" onClick={onRemove}>
                <Trash2Icon />
                {t('widgets.gallery.missingFile.remove')}
              </Button>
            ) : null}
            {onOpenMaintenance ? (
              <Button size="sm" variant="outline" onClick={onOpenMaintenance}>
                <WrenchIcon />
                {t('widgets.gallery.missingFile.maintenance')}
              </Button>
            ) : null}
          </HStack>
        ) : null}
      </Stack>
    </Center>
  );
};
