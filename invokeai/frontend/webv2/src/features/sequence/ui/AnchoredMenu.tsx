import type { ReactNode } from 'react';

import { Menu, Portal } from '@chakra-ui/react';
import { MenuContent } from '@platform/ui/Menu';
import { useCallback, useMemo } from 'react';

/** A menu opened at a pointer or keyboard point. */
export const AnchoredMenu = ({
  anchor,
  children,
  isOpen,
  onClose,
  onExitComplete,
}: {
  anchor: { x: number; y: number };
  children: ReactNode;
  isOpen: boolean;
  onClose: () => void;
  onExitComplete: () => void;
}) => {
  const positioning = useMemo(
    () => ({
      getAnchorRect: () => ({ height: 1, width: 1, x: anchor.x, y: anchor.y }),
      placement: 'bottom-start' as const,
    }),
    [anchor]
  );
  const handleOpenChange = useCallback(({ open }: { open: boolean }) => !open && onClose(), [onClose]);
  return (
    <Menu.Root
      lazyMount
      open={isOpen}
      positioning={positioning}
      unmountOnExit
      onExitComplete={onExitComplete}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="12rem">{children}</MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};
