import type { CanvasAdjustmentEntry } from '@workbench/canvas-engine/api';
import type { CanvasEngineHandle } from '@workbench/canvas-operations/react';
import type { LucideIcon } from 'lucide-react';

import { Box, HStack, Menu, Portal, Text } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { usePreparedCommit } from '@workbench/widgets/canvas/useStructuralCommit';
import { FolderPlusIcon, LockIcon, LockOpenIcon, SunMediumIcon, Trash2Icon } from 'lucide-react';
import { memo, useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import type { AddLayerItemId } from './addLayerMenu';

import { AddLayerMenuButton } from './AddLayerMenus';
import {
  addAdjustment,
  deleteLayers,
  groupLayers,
  setLayersLocked,
  useCanAddAdjustment,
  useLayerCommandAvailability,
  useLayerCommandDeps,
  useLayersLockState,
} from './layerCommands';
import { ADJUSTMENT_ADD_ITEMS, adjustmentAddActionId } from './layerContextActions';
import { LAYER_KIND_ICONS } from './layerTypeIcon';
import { useAddLayer } from './useAddLayer';

const MENU_POSITIONING = { placement: 'top-start' } as const;

// Named as actions: a bare icon in a toolbar needs "New …", where the add menu's items sit under its "+".
const QUICK_ADD_ITEMS: readonly { id: AddLayerItemId; labelKey: string }[] = [
  { id: 'raster', labelKey: 'widgets.layers.footer.newRasterLayer' },
  { id: 'control', labelKey: 'widgets.layers.footer.newControlLayer' },
  { id: 'inpaint_mask', labelKey: 'widgets.layers.footer.newInpaintMask' },
  { id: 'regional_guidance', labelKey: 'widgets.layers.footer.newRegionalGuidance' },
];

interface LayersPanelFooterProps {
  degraded: boolean;
  editingLocked: boolean;
  engine: CanvasEngineHandle | null;
  /** The panel's selection, which the footer's commands act on. */
  selectedIds: readonly string[];
}

const LayersPanelFooterComponent = ({ degraded, editingLocked, engine, selectedIds }: LayersPanelFooterProps) => {
  const { t } = useTranslation();
  const deps = useLayerCommandDeps(engine);
  const commitPrepared = usePreparedCommit(engine);
  const available = useLayerCommandAvailability(engine, selectedIds);
  const lockState = useLayersLockState(engine, selectedIds);
  const allLocked = lockState === 'locked';
  const adjustable = useCanAddAdjustment(engine, selectedIds);
  const handleAddAdjustment = useCallback(
    (type: CanvasAdjustmentEntry['type']) => addAdjustment(commitPrepared, t, selectedIds[0]!, type),
    [commitPrepared, selectedIds, t]
  );
  const handleLock = useCallback(
    () => setLayersLocked(commitPrepared, t, selectedIds, !allLocked),
    [allLocked, commitPrepared, selectedIds, t]
  );
  const handleGroup = useCallback(() => groupLayers(deps, selectedIds), [deps, selectedIds]);
  const handleDelete = useCallback(() => deleteLayers(deps, selectedIds), [deps, selectedIds]);
  return (
    <Box borderColor="border.subtle" borderTopWidth="1px">
      {degraded ? (
        <Text color="fg.muted" fontSize="xs" pt="1" px="2">
          {t('widgets.layers.footer.degraded')}
        </Text>
      ) : null}
      <HStack columnGap="2" flexWrap="wrap" justify="space-between" minH="10" px="2" py="1" rowGap="0.5">
        <HStack gap="0.5">
          <AddLayerMenuButton disabled={editingLocked} />
          <QuickAddButtons disabled={editingLocked} />
          <Box aria-hidden bg="border.subtle" flexShrink={0} h="4" mx="1" w="1px" />
          <AddAdjustmentMenuButton adjustable={adjustable} disabled={editingLocked} onAdd={handleAddAdjustment} />
        </HStack>
        <HStack gap="0.5">
          <IconButton
            aria-label={t('widgets.layers.actions.lockSelected')}
            aria-pressed={allLocked}
            color={allLocked ? 'fg' : 'fg.muted'}
            disabled={editingLocked || lockState === 'none'}
            size="sm"
            tooltip={t('widgets.layers.actions.lockSelected')}
            tooltipPlacement="top"
            variant="ghost"
            onClick={handleLock}
          >
            {allLocked ? <LockIcon /> : <LockOpenIcon />}
          </IconButton>
          <FooterAction
            disabled={editingLocked || !available.group}
            icon={FolderPlusIcon}
            label={t('widgets.layers.actions.groupSelected')}
            onRun={handleGroup}
          />
          <FooterAction
            colorPalette="red"
            disabled={editingLocked || !available.delete}
            icon={Trash2Icon}
            label={t('widgets.layers.actions.deleteSelected')}
            onRun={handleDelete}
          />
        </HStack>
      </HStack>
    </Box>
  );
};

const QuickAddButtons = ({ disabled }: { disabled: boolean }) => {
  const { t } = useTranslation();
  const addLayer = useAddLayer();
  const handleAdd = useCallback((id: AddLayerItemId) => () => addLayer(id), [addLayer]);
  return QUICK_ADD_ITEMS.map((item) => (
    <FooterAction
      key={item.id}
      disabled={disabled}
      icon={LAYER_KIND_ICONS[item.id]}
      label={t(item.labelKey)}
      onRun={handleAdd(item.id)}
    />
  ));
};

const AddAdjustmentMenuButton = ({
  adjustable,
  disabled,
  onAdd,
}: {
  /** Whether the selection is one node that takes adjustments; otherwise the button says what to select. */
  adjustable: boolean;
  disabled: boolean;
  onAdd: (type: CanvasAdjustmentEntry['type']) => void;
}) => {
  const { t } = useTranslation();
  const ids = useTooltipTriggerIds();
  const label = t('widgets.layers.menu.addAdjustment');
  const handleSelect = useCallback((type: CanvasAdjustmentEntry['type']) => () => onAdd(type), [onAdd]);
  if (!adjustable) {
    return (
      <IconButton
        aria-label={label}
        color="fg.muted"
        disabled={disabled}
        size="sm"
        tooltip={label}
        tooltipPlacement="top"
        unavailableReason={disabled ? undefined : t('widgets.layers.footer.adjustmentTarget')}
        variant="ghost"
      >
        <SunMediumIcon />
      </IconButton>
    );
  }
  return (
    <Menu.Root ids={ids} lazyMount positioning={MENU_POSITIONING} unmountOnExit>
      <Tooltip content={label} ids={ids} placement="top">
        <Menu.Trigger asChild>
          <IconButton aria-label={label} color="fg.muted" disabled={disabled} size="sm" variant="ghost">
            <SunMediumIcon />
          </IconButton>
        </Menu.Trigger>
      </Tooltip>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="13rem" py="1">
            {ADJUSTMENT_ADD_ITEMS.map((item) => (
              <MenuActionItem
                key={item.type}
                icon={item.icon}
                label={t(item.labelKey)}
                value={adjustmentAddActionId(item)}
                onSelect={handleSelect(item.type)}
              />
            ))}
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const FooterAction = ({
  colorPalette,
  disabled,
  icon: ActionIcon,
  label,
  onRun,
}: {
  colorPalette?: string;
  disabled: boolean;
  icon: LucideIcon;
  label: string;
  onRun: () => void;
}) => (
  <IconButton
    aria-label={label}
    color={colorPalette ? undefined : 'fg.muted'}
    colorPalette={colorPalette}
    disabled={disabled}
    size="sm"
    tooltip={label}
    tooltipPlacement="top"
    variant="ghost"
    onClick={onRun}
  >
    <ActionIcon />
  </IconButton>
);

export const LayersPanelFooter = memo(LayersPanelFooterComponent);
