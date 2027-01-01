import type { FeatureHintId } from '@platform/ui/hints/hintRegistry';
import type { CanvasDocumentContractV3, LayerStackKind } from '@workbench/canvas-engine/api';
import type { KeyboardEvent, MouseEvent } from 'react';

import { Box, Flex, HStack, Icon, Text, VisuallyHidden } from '@chakra-ui/react';
import { INSET_BUTTON_PROPS, IconButton, Tooltip } from '@platform/ui';
import { FEATURE_HINT_FIELD_PROPS, FeatureHint } from '@platform/ui/hints/FeatureHint';
import { rowFocusRing } from '@theme/recipes';
import { ChevronDownIcon } from 'lucide-react';
import { memo, useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { LayerRowCommands } from './layerRowCommands';

import { anchorFromPoint } from './layerRowCommands';
import { LAYER_PANEL_CONTROL_GAP, LAYER_PANEL_END_INSET } from './LayerRowSurface';
import { useLayerStackActions, type LayerStackActionsEngine } from './useLayerStackActions';

const STACK_HINTS: Record<LayerStackKind, FeatureHintId> = {
  control: 'layerStackControl',
  inpaint_mask: 'layerStackInpaintMask',
  raster: 'layerStackRaster',
  regional_guidance: 'layerStackRegionalGuidance',
  vector: 'layerStackVector',
};

/** Trimmed to the capitals, so they centre on the row's icons; clipped sideways only, so accents still draw. */
const CAPITALS_CSS = {
  minW: '0',
  overflow: 'clip visible',
  textBox: 'trim-both cap alphabetic',
  textOverflow: 'ellipsis',
  whiteSpace: 'nowrap',
} as const;

interface LayerStackHeaderProps {
  collapsed: boolean;
  commands: LayerRowCommands;
  document: CanvasDocumentContractV3;
  editingLocked: boolean;
  engine: LayerStackActionsEngine | null;
  focused: boolean;
  leafCount: number;
  rowKey: string;
  posInSet: number;
  setSize: number;
  stack: LayerStackKind;
  /** A pinned copy is visual only; the tree's own header stays the accessible one. */
  pinned?: boolean;
}

const stopPropagation = (event: { stopPropagation: () => void }): void => event.stopPropagation();

/** Headers own the roving tree stop, and the focused one its hint's; other buttons are in the Shift+F10 menu. */
const LayerStackHeaderComponent = ({
  collapsed,
  commands,
  document,
  editingLocked,
  engine,
  focused,
  leafCount,
  pinned = false,
  posInSet,
  rowKey,
  setSize,
  stack,
}: LayerStackHeaderProps) => {
  const { t } = useTranslation();
  const actions = useLayerStackActions(stack, document, engine, editingLocked);
  const exportStatus = actions.find((action) => action.status)?.status;
  const handleToggle = useCallback(
    (event: { stopPropagation: () => void }) => {
      event.stopPropagation();
      commands.toggleCollapse(stack);
    },
    [commands, stack]
  );
  const handleClick = useCallback(() => commands.toggleCollapse(stack), [commands, stack]);
  const handleFocus = useCallback(() => commands.focus(rowKey), [commands, rowKey]);
  const element = useRef<HTMLDivElement | null>(null);
  // A pressed control never takes focus from the tree item.
  const keepFocus = useCallback((event: MouseEvent<HTMLElement>) => {
    event.preventDefault();
    element.current?.focus();
  }, []);
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLElement>) => {
      if (event.target === event.currentTarget) {
        commands.keyDown(rowKey, event);
      }
    },
    [commands, rowKey]
  );
  const handleContextMenu = useCallback(
    (event: MouseEvent<HTMLElement>) => {
      event.preventDefault();
      commands.openStackMenu(stack, anchorFromPoint(event.clientX, event.clientY));
    },
    [commands, stack]
  );
  const hintId = STACK_HINTS[stack];
  const descriptionId = `layer-stack-hint-${stack}`;
  return (
    <Box
      ref={element}
      aria-describedby={pinned ? undefined : descriptionId}
      aria-expanded={!collapsed}
      aria-hidden={pinned || undefined}
      // The name repeats the visible count, unbracketed: a name that omits visible text fails Axe's
      // label-content-name-mismatch, which ignores parentheticals.
      aria-label={`${t(`widgets.layers.groups.${stack}`)} ${leafCount}`}
      aria-level={1}
      aria-posinset={posInSet}
      aria-setsize={setSize}
      bg={pinned ? 'bg.panel' : 'transparent'}
      data-layer-row-id={pinned ? undefined : rowKey}
      h="full"
      role={pinned ? undefined : 'treeitem'}
      rounded="sm"
      tabIndex={pinned ? undefined : focused ? 0 : -1}
      _focusVisible={rowFocusRing}
      onClick={handleClick}
      onContextMenu={handleContextMenu}
      onFocus={pinned ? undefined : handleFocus}
      onKeyDown={pinned ? undefined : handleKeyDown}
      {...FEATURE_HINT_FIELD_PROPS}
    >
      {pinned ? null : <VisuallyHidden id={descriptionId}>{t(`hints.${hintId}.paragraphs.0`)}</VisuallyHidden>}
      <HStack gap="1" h="full" pe={LAYER_PANEL_END_INSET} ps="0">
        <IconButton
          {...INSET_BUTTON_PROPS}
          aria-label={t(collapsed ? 'widgets.layers.groupActions.expand' : 'widgets.layers.groupActions.collapse')}
          color="fg.muted"
          tabIndex={-1}
          variant="ghost"
          onClick={handleToggle}
          onMouseDown={keepFocus}
        >
          <Icon
            as={ChevronDownIcon}
            boxSize="3.5"
            transform={collapsed ? 'rotate(-90deg)' : undefined}
            transitionDuration="fast"
            transitionProperty="transform"
          />
        </IconButton>
        {/* The title shrinks to its text so the hint follows it; the end padding keeps the hint off the actions. */}
        <Flex align="center" flex="1" fontSize="xs" gap="1.5" minW="0" pe="5">
          <FeatureHint hint={hintId} triggerTabIndex={focused && !pinned ? 0 : -1}>
            <Text css={CAPITALS_CSS} color="fg.muted" fontWeight="700" textTransform="uppercase" userSelect="none">
              {t(`widgets.layers.groups.${stack}`)}
            </Text>
            {/* Flex hides this space; it keeps label and count separate words in the text Axe compares. */}{' '}
            <Text
              css={CAPITALS_CSS}
              color="fg.subtle"
              flexShrink={0}
              fontVariantNumeric="tabular-nums"
              ms="1.5"
              userSelect="none"
            >
              {leafCount}
            </Text>
          </FeatureHint>
        </Flex>
        <HStack gap={LAYER_PANEL_CONTROL_GAP} onClick={stopPropagation} onMouseDown={keepFocus}>
          {exportStatus && (
            <Text role="status" color="fg.muted" fontSize="xs" maxW="7rem" truncate>
              {exportStatus}
            </Text>
          )}
          {actions.map((action) => (
            <Tooltip key={action.id} content={action.label}>
              <IconButton
                {...INSET_BUTTON_PROPS}
                aria-label={action.label}
                color="fg.muted"
                disabled={action.disabled}
                tabIndex={-1}
                variant="ghost"
                onClick={action.run}
              >
                <Icon as={action.icon} boxSize="3.5" />
              </IconButton>
            </Tooltip>
          ))}
        </HStack>
      </HStack>
    </Box>
  );
};

export const LayerStackHeader = memo(LayerStackHeaderComponent);
