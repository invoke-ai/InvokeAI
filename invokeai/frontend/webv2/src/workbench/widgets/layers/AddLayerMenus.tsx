import type { ComponentProps } from 'react';

import { HStack, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { PlusIcon } from 'lucide-react';
import { Fragment, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import type { AddLayerItemId } from './addLayerMenu';
import type { LayerSurfaceAnchor } from './layerRowCommands';

import { ADD_LAYER_MENU, isAddLayerItemAvailable } from './addLayerMenu';
import { LAYER_KIND_ICONS } from './layerTypeIcon';
import { useAddLayer } from './useAddLayer';
import { useSelectedModelBase } from './useSelectedModelBase';

type MenuPositioning = ComponentProps<typeof Menu.Root>['positioning'];

const BUTTON_MENU_POSITIONING = { placement: 'top-start' } as const;

/** Share grouped add-layer choices between the footer and empty-area menus; useAddLayer owns creation. */
const AddLayerMenuItems = () => {
  const { t } = useTranslation();
  const addLayer = useAddLayer();
  const base = useSelectedModelBase();

  const handleSelect = useCallback((id: AddLayerItemId) => () => addLayer(id), [addLayer]);

  return (
    <MenuContent minW="12rem">
      {ADD_LAYER_MENU.map((group, groupIndex) => (
        <Fragment key={group.titleKey}>
          {groupIndex > 0 ? <Menu.Separator borderColor="border.subtle" /> : null}
          <Menu.ItemGroup>
            <Menu.ItemGroupLabel color="fg.subtle" fontSize="xs" textTransform="uppercase">
              {t(group.titleKey)}
            </Menu.ItemGroupLabel>
            {group.items
              .filter((item) => isAddLayerItemAvailable(item.id, base))
              .map((item) => {
                const ItemIcon = LAYER_KIND_ICONS[item.id];
                return (
                  <Menu.Item key={item.id} value={item.id} onSelect={handleSelect(item.id)}>
                    <HStack gap="2" minW="0" w="full">
                      <Icon as={ItemIcon} boxSize="3.5" color="fg.subtle" flexShrink={0} />
                      <Text flex="1">{t(item.labelKey)}</Text>
                    </HStack>
                  </Menu.Item>
                );
              })}
          </Menu.ItemGroup>
        </Fragment>
      ))}
    </MenuContent>
  );
};

/** The footer's "+": every add-layer choice, opening upward. */
export const AddLayerMenuButton = ({ disabled }: { disabled: boolean }) => {
  const { t } = useTranslation();
  const ids = useTooltipTriggerIds();
  const label = t('widgets.layers.addLayer');

  return (
    <Menu.Root ids={ids} lazyMount positioning={BUTTON_MENU_POSITIONING} unmountOnExit>
      <Tooltip content={label} ids={ids} placement="top">
        <Menu.Trigger asChild>
          <IconButton aria-label={label} color="fg.muted" disabled={disabled} size="sm" variant="ghost">
            <PlusIcon />
          </IconButton>
        </Menu.Trigger>
      </Tooltip>
      <Portal>
        <Menu.Positioner>
          <AddLayerMenuItems />
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

/** The same add-layer menu opened at a right-click in the tree's empty space. */
export const AddLayerContextMenu = ({ anchor, onClose }: { anchor: LayerSurfaceAnchor; onClose: () => void }) => {
  const positioning = useMemo<MenuPositioning>(
    () => ({ getAnchorRect: () => anchor, placement: 'bottom-start' }),
    [anchor]
  );
  const handleOpenChange = useCallback(
    (details: { open: boolean }) => {
      if (!details.open) {
        onClose();
      }
    },
    [onClose]
  );

  return (
    <Menu.Root lazyMount open positioning={positioning} unmountOnExit onOpenChange={handleOpenChange}>
      <Portal>
        <Menu.Positioner>
          <AddLayerMenuItems />
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};
