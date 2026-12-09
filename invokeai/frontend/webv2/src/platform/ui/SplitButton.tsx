import type { ComponentProps, ReactNode } from 'react';

import { Menu, Portal } from '@chakra-ui/react';
import { ChevronDownIcon } from 'lucide-react';
import { useCallback, useState } from 'react';

import { Button } from './Button';
import { Group } from './Group';
import { MenuContent } from './Menu';
import { Tooltip, useTooltipTriggerIds } from './Tooltip';

type ButtonProps = ComponentProps<typeof Button>;

export interface SplitButtonProps extends Pick<
  ButtonProps,
  'aria-label' | 'colorPalette' | 'css' | 'size' | 'unavailableReason' | 'variant'
> {
  children: ReactNode;
  disabled?: boolean;
  menuLabel: string;
  menu: ReactNode;
  positioning?: ComponentProps<typeof Menu.Root>['positioning'];
  tooltip?: ReactNode;
  onClick: () => void;
}

export const SplitButton = ({
  children,
  colorPalette,
  css,
  disabled,
  menu,
  menuLabel,
  positioning,
  size,
  tooltip,
  unavailableReason,
  variant,
  onClick,
  'aria-label': ariaLabel,
}: SplitButtonProps) => {
  const triggerIds = useTooltipTriggerIds();
  const [isOpen, setIsOpen] = useState(false);
  const onOpenChange = useCallback((details: { open: boolean }) => setIsOpen(details.open), []);
  const primary = (
    <Button
      aria-label={ariaLabel}
      colorPalette={colorPalette}
      css={css}
      disabled={disabled}
      size={size}
      unavailableReason={unavailableReason}
      variant={variant}
      onClick={onClick}
    >
      {children}
    </Button>
  );

  return (
    <Menu.Root ids={triggerIds} lazyMount positioning={positioning} unmountOnExit onOpenChange={onOpenChange}>
      <Group attached flexShrink="0">
        {tooltip && !unavailableReason ? <Tooltip content={tooltip}>{primary}</Tooltip> : primary}
        {/* Shut while open: the tip would cover the menu's first item. */}
        <Tooltip content={menuLabel} disabled={isOpen} ids={triggerIds}>
          <Menu.Trigger asChild>
            <Button
              aria-label={menuLabel}
              colorPalette={colorPalette}
              disabled={disabled}
              minW="0"
              px="0"
              size={size}
              variant={variant}
              w="6"
            >
              <ChevronDownIcon />
            </Button>
          </Menu.Trigger>
        </Tooltip>
      </Group>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="13rem" py="1">
            {menu}
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};
