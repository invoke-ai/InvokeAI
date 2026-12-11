import type { ReactNode } from 'react';

import { HStack, Text } from '@chakra-ui/react';
import { POPOVER_TITLE_STYLE } from '@platform/ui/Popover';

export const PANEL_HEADER_CONTROL_HEIGHT = '6';

export const PromptPanelHeader = ({ children, label }: { label: string; children?: ReactNode }) => (
  <HStack justify="space-between" minH={PANEL_HEADER_CONTROL_HEIGHT}>
    <Text {...POPOVER_TITLE_STYLE}>{label}</Text>
    {children}
  </HStack>
);
