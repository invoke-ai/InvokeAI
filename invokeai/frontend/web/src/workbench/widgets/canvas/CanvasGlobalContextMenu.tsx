import type { ReactNode } from 'react';

import { Menu, Portal } from '@chakra-ui/react';
import { MenuContent } from '@platform/ui';
import { pointMenuPositioning } from '@platform/ui/Menu';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import type { CanvasContextMenuTarget } from './canvasContextMenu';

export const CanvasGlobalContextMenu = ({
  children,
  onClose,
  target,
}: {
  children: ReactNode;
  onClose: () => void;
  target: CanvasContextMenuTarget;
}) => {
  const { t } = useTranslation();
  const { x, y } = target;
  const positioning = useMemo(() => pointMenuPositioning(() => ({ x, y })), [x, y]);
  const onOpenChange = useCallback(
    (details: { open: boolean }) => {
      if (!details.open) {
        onClose();
      }
    },
    [onClose]
  );

  return (
    <Menu.Root lazyMount open positioning={positioning} unmountOnExit onOpenChange={onOpenChange}>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="14rem" py="1">
            <Menu.ItemGroup>
              <Menu.ItemGroupLabel color="fg.subtle" fontSize="xs" textTransform="uppercase">
                {t('widgets.labels.canvas')}
              </Menu.ItemGroupLabel>
              {children}
            </Menu.ItemGroup>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};
