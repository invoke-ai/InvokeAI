import type { ComponentProps, ReactNode } from 'react';

import { HStack, Icon, Separator, Stack, Text, type StackProps } from '@chakra-ui/react';

import { IconButton } from './Button';

const TOOLBAR_TOOLTIP_PLACEMENT = 'right';

export const Toolbar = ({ children, direction = 'column', ...stackProps }: StackProps) => (
  <Stack
    aria-orientation={direction === 'column' ? 'vertical' : 'horizontal'}
    bg="bg.subtle"
    borderColor="border.subtle"
    borderWidth="1px"
    direction={direction}
    gap="0.5"
    p="1"
    role="toolbar"
    rounded="lg"
    shadow="sm"
    {...stackProps}
  >
    {children}
  </Stack>
);

export const ToolbarButton = ({
  icon,
  isActive,
  label,
  tooltip,
  ...buttonProps
}: {
  icon: React.ElementType;
  /** Sticky-tool styling; omit for one-shot action buttons. */
  isActive?: boolean;
  label: string;
  /** Richer tooltip content (a shortcut, a help line); the label alone by default. */
  tooltip?: ReactNode;
} & Omit<ComponentProps<typeof IconButton>, 'aria-label' | 'aria-labelledby' | 'tooltip' | 'tooltipPlacement'>) => (
  <IconButton
    aria-label={label}
    aria-pressed={isActive}
    tooltip={tooltip ?? label}
    tooltipPlacement={TOOLBAR_TOOLTIP_PLACEMENT}
    variant={isActive ? 'subtle' : 'ghost'}
    {...buttonProps}
  >
    <Icon as={icon} boxSize="3.5" />
  </IconButton>
);

export const ToolbarSeparator = ({ direction = 'column' }: { direction?: 'column' | 'row' }) => (
  // Plus the toolbar's 2px gap, this sits as far from its neighbours as the buttons sit from the toolbar's edge.
  <Separator
    borderColor="border.subtle"
    my={direction === 'column' ? '0.5' : undefined}
    mx={direction === 'row' ? '0.5' : undefined}
    orientation={direction === 'column' ? 'horizontal' : 'vertical'}
  />
);

/** A tool's tooltip: its name with the key that selects it as keycaps, over an optional help line. */
export const ToolbarTooltip = ({
  children,
  description,
  label,
}: {
  /** Keycaps for the tool's binding; nothing while unbound. */
  children?: ReactNode;
  description?: string;
  label: string;
}) => (
  <Stack gap="1" maxW="16rem">
    <HStack gap="1.5">
      <Text>{label}</Text>
      {children}
    </HStack>
    {description ? (
      <Text color="fg.muted" fontSize="sm">
        {description}
      </Text>
    ) : null}
  </Stack>
);
