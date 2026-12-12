/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import { Icon, Input, Popover, Portal, Stack, Text } from '@chakra-ui/react';
import { Button, PopoverContent } from '@platform/ui';
import { ArrowRightIcon, KeyRoundIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export const AccessTokenPopover = ({
  onChange,
  onManageKeys,
  value,
}: {
  onChange: (value: string) => void;
  onManageKeys: () => void;
  value: string;
}) => {
  const { t } = useTranslation('catalog');

  return (
    <Popover.Root lazyMount positioning={{ placement: 'bottom-end' }}>
      <Popover.Trigger asChild>
        <Button size="md" variant="outline">
          <Icon as={KeyRoundIcon} boxSize="3.5" color={value.trim() ? 'accent.fg' : 'fg.muted'} />
          {value.trim() === '' ? t('models.importPanel.tokenMissing') : t('models.importPanel.tokenSet')}
        </Button>
      </Popover.Trigger>
      <Portal>
        <Popover.Positioner>
          <PopoverContent w="20rem" maxW="90vw">
            <Popover.Body p="3">
              <Stack gap="2">
                <Text fontSize="md" fontWeight="600">
                  {t('models.accessToken')}
                </Text>
                <Input
                  aria-label={t('models.accessToken')}
                  placeholder={t('models.accessTokenPlaceholder')}
                  type="password"
                  value={value}
                  onChange={(event) => onChange(event.currentTarget.value)}
                />
                <Text color="fg.muted" fontSize="md">
                  {t('models.accessTokenHelp')}
                </Text>
                <Button alignSelf="start" size="sm" variant="plain" colorPalette="accent" onClick={onManageKeys}>
                  {t('models.manageApiKeys')}
                  <Icon as={ArrowRightIcon} boxSize="3" />
                </Button>
              </Stack>
            </Popover.Body>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
