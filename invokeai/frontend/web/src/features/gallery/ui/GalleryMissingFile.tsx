import { Center, HStack, Stack, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { ImageOffIcon, Trash2Icon, WrenchIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

interface GalleryMissingFileActions {
  /** Null unless the caller is an administrator, who can remove every missing record in Gallery maintenance. */
  onOpenMaintenance: (() => void) | null;
  /** Runs the host's deletion flow, which confirms and which the server authorizes per image. */
  onRemove: () => void;
}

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
          {/* Announced by the Preview's live region, which is mounted before this text arrives. */}
          <Text color="fg" fontSize="lg" fontWeight="medium">
            {t('widgets.gallery.missingFile.title')}
          </Text>
          <Text fontSize="md" overflowWrap="anywhere">
            {name}
          </Text>
          <Text fontSize="sm">{t('widgets.gallery.missingFile.hint')}</Text>
        </Stack>
        <HStack gap="2" justify="center" wrap="wrap">
          <Button size="sm" variant="outline" onClick={onRemove}>
            <Trash2Icon />
            {t('widgets.gallery.missingFile.remove')}
          </Button>
          {onOpenMaintenance ? (
            <Button size="sm" variant="outline" onClick={onOpenMaintenance}>
              <WrenchIcon />
              {t('widgets.gallery.missingFile.maintenance')}
            </Button>
          ) : null}
        </HStack>
      </Stack>
    </Center>
  );
};
