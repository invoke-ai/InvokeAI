import type { ReactNode } from 'react';

import { HStack, Text } from '@chakra-ui/react';
import { IconButton, INSET_BUTTON_PROPS } from '@platform/ui/Button';
import { POPOVER_TITLE_STYLE } from '@platform/ui/Popover';
import { ArrowLeftIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export const PANEL_HEADER_CONTROL_HEIGHT = '6';

/** `onBack` marks an editor that took over a list popover's body; it returns to the list as Cancel does. */
export const PromptPanelHeader = ({
  children,
  label,
  onBack,
}: {
  label: string;
  children?: ReactNode;
  onBack?: () => void;
}) => {
  const { t } = useTranslation();

  return (
    <HStack justify="space-between" minH={PANEL_HEADER_CONTROL_HEIGHT}>
      <HStack gap="1" minW="0">
        {onBack ? (
          // Outdented by its own inset, so the arrow sits on the body's text column.
          <IconButton
            {...INSET_BUTTON_PROPS}
            aria-label={t('common.back')}
            ms="-1"
            tooltip={t('common.back')}
            variant="ghost"
            onClick={onBack}
          >
            <ArrowLeftIcon />
          </IconButton>
        ) : null}
        <Text {...POPOVER_TITLE_STYLE}>{label}</Text>
      </HStack>
      {children}
    </HStack>
  );
};
