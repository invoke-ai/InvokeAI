import { Code, HStack, Icon, Popover, Portal, Stack, Text } from '@chakra-ui/react';
import { INSET_BUTTON_PROPS, IconButton } from '@platform/ui/Button';
import { PopoverContent, PopoverTitle } from '@platform/ui/Popover';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { CircleHelpIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

const HELP_POSITIONING = { placement: 'bottom-end' } as const;

/** The `key:value` forms `parseDateTokens` accepts, as shown in the help popover. */
const DATE_TOKEN_EXAMPLES = [
  { descriptionKey: 'widgets.gallery.searchHelpFrom', key: 'from:2026-07-14' },
  { descriptionKey: 'widgets.gallery.searchHelpTo', key: 'to:yesterday' },
  { descriptionKey: 'widgets.gallery.searchHelpDate', key: 'date:today' },
  { descriptionKey: 'widgets.gallery.searchHelpRelative', key: 'from:7d' },
] as const;

export const GallerySearchHelp = ({ semantic = false }: { semantic?: boolean }) => {
  const { t } = useTranslation();
  const triggerIds = useTooltipTriggerIds();

  return (
    <Popover.Root ids={triggerIds} lazyMount positioning={HELP_POSITIONING} unmountOnExit>
      <Tooltip content={t('widgets.gallery.searchHelpTitle')} ids={triggerIds}>
        <Popover.Trigger asChild>
          <IconButton
            {...INSET_BUTTON_PROPS}
            aria-label={t('widgets.gallery.searchHelpTitle')}
            color="fg.subtle"
            variant="ghost"
          >
            <Icon as={CircleHelpIcon} boxSize="3.5" />
          </IconButton>
        </Popover.Trigger>
      </Tooltip>
      <Portal>
        <Popover.Positioner>
          <PopoverContent maxW="18rem" p="3">
            <Stack gap="2">
              <PopoverTitle>{t('widgets.gallery.searchHelpTitle')}</PopoverTitle>
              <Text color="fg.muted" fontSize="xs">
                {t('widgets.gallery.searchHelpIntro')}
              </Text>
              <Text color="fg.muted" fontSize="xs">
                {t('widgets.gallery.searchHelpDates')}
              </Text>
              <Stack gap="1.5">
                {DATE_TOKEN_EXAMPLES.map(({ descriptionKey, key }) => (
                  <HStack key={key} align="start" gap="2">
                    <Code flexShrink={0} fontSize="xs" px="1">
                      {key}
                    </Code>
                    <Text color="fg.muted" fontSize="xs">
                      {t(descriptionKey)}
                    </Text>
                  </HStack>
                ))}
              </Stack>
              {semantic ? (
                <Stack gap="1">
                  <Text color="fg.muted" fontSize="xs">
                    {t('widgets.gallery.searchHelpSemantic')}
                  </Text>
                  <HStack gap="1">
                    <Code fontSize="xs" px="1">
                      semantic:dog
                    </Code>
                    <Code fontSize="xs" px="1">
                      semantic:"red fox"
                    </Code>
                  </HStack>
                </Stack>
              ) : null}
              <Text color="fg.muted" fontSize="xs">
                {t('widgets.gallery.searchHelpDrop')}
              </Text>
            </Stack>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
