import type {
  CanvasCoreStoreCapability,
  CanvasToolCapability,
  ShapeToolKind,
  ToolId,
} from '@workbench/canvas-engine/api';
import type { KeyboardLayout } from '@workbench/hotkeys/physical';
import type { HotkeyDefinition } from '@workbench/hotkeys/types';

import { Box, Stack, Text } from '@chakra-ui/react';
import { Toolbar, ToolbarButton } from '@platform/ui/Toolbar';
import { GradientIcon } from '@platform/ui/VendoredIcon';
import { useExtensionHotkeyDefinitions } from '@workbench/hotkeys/extensionHotkeys';
import { formatHotkeyLabel } from '@workbench/hotkeys/keys';
import { applyCustomHotkeys } from '@workbench/hotkeys/resolve';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import {
  BrushIcon,
  EraserIcon,
  HandIcon,
  LassoIcon,
  MousePointer2Icon,
  ScalingIcon,
  ScanIcon,
  SquareDashedMousePointerIcon,
  TypeIcon,
  SplinePointerIcon,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, type ElementType, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { SHAPE_KIND_ORDER, SHAPE_KIND_PRESENTATION } from './canvasToolCommands';
import { useCanvasActiveTool, useShapeOptions } from './engineStoreHooks';
import { recordSelectFamilyTool, useSelectFamilyTool, type SelectFamilyTool } from './toolFamilyStore';
import { ToolFamilyButton, type ToolFlyoutItem } from './ToolStripFlyout';

type ToolStripEngine = CanvasCoreStoreCapability & { readonly tools: CanvasToolCapability };

interface ToolStripButtonProps {
  engine: ToolStripEngine;
  /** One help line under the title, for a tool whose key is not a plain binding (the Frame tool's C). */
  description?: string;
  /** The tool's first effective binding, shown with its name; none while unbound. */
  hotkey?: string;
  icon: ElementType;
  label: string;
  toolId: ToolId;
}

/** A tool's tooltip: its name with the key that selects it, and an optional help line. */
const useToolTooltip = (label: string, hotkey: string | undefined, description?: string): ReactNode => {
  const { t } = useTranslation();
  const title = hotkey ? t('widgets.canvas.tools.withHotkey', { hotkey: formatHotkeyLabel(hotkey), label }) : label;
  return useMemo(
    () =>
      description ? (
        <Stack gap="0.5" maxW="16rem">
          <Text>{title}</Text>
          <Text color="fg.muted" fontSize="sm">
            {description}
          </Text>
        </Stack>
      ) : (
        title
      ),
    [description, title]
  );
};

/** One sticky tool button: active state comes from core stores; click drives the tool capability. */
const ToolStripButton = ({ description, engine, hotkey, icon, label, toolId }: ToolStripButtonProps) => {
  const activeTool = useCanvasActiveTool(engine);
  const onClick = useCallback(() => engine.tools.setTool(toolId), [engine, toolId]);
  const tooltip = useToolTooltip(label, hotkey, description);

  return (
    <ToolbarButton icon={icon} isActive={activeTool === toolId} label={label} tooltip={tooltip} onClick={onClick} />
  );
};

/** The Shape slot: one tool id, the flyout switching which kind the next drag draws. */
const ShapeFamilyButton = ({ engine, hotkey }: { engine: ToolStripEngine; hotkey: string | undefined }) => {
  const { t } = useTranslation();
  const activeTool = useCanvasActiveTool(engine);
  const options = useShapeOptions(engine);
  const items: ToolFlyoutItem[] = useMemo(
    () =>
      SHAPE_KIND_ORDER.map((kind) => ({
        // One key selects the Shape tool and cycles its kinds; each entry shows it.
        hotkeys: hotkey ? [hotkey] : undefined,
        icon: SHAPE_KIND_PRESENTATION[kind].icon,
        id: kind,
        label: t(SHAPE_KIND_PRESENTATION[kind].labelKey),
      })),
    [hotkey, t]
  );
  const onActivate = useCallback(() => engine.tools.setTool('shape'), [engine]);
  const onSelectSubtool = useCallback(
    (id: string) => {
      engine.interaction.set('shapeOptions', { ...options, kind: id as ShapeToolKind });
      engine.tools.setTool('shape');
    },
    [engine, options]
  );
  return (
    <ToolFamilyButton
      currentId={options.kind}
      icon={SHAPE_KIND_PRESENTATION[options.kind].icon}
      isActive={activeTool === 'shape'}
      items={items}
      label={t('widgets.canvas.tools.shape')}
      onActivate={onActivate}
      onSelectSubtool={onSelectSubtool}
    />
  );
};

/** A tool's effective bindings from the canvas widget's registered hotkeys; none outside a workbench. */
const toolHotkeys = (
  definitions: readonly HotkeyDefinition[],
  customHotkeys: Record<string, string[]>,
  hotkeyLayout: KeyboardLayout,
  hotkeyId: string
): string[] | undefined => {
  const definition = definitions.find((hotkey) => hotkey.id === hotkeyId);
  return definition ? applyCustomHotkeys(definition, customHotkeys, hotkeyLayout).keys : undefined;
};

/** The Select slot: marquee and lasso as one family; the slot stands for the last one used. */
const SelectFamilyButton = ({ engine }: { engine: ToolStripEngine }) => {
  const { t } = useTranslation();
  const activeTool = useCanvasActiveTool(engine);
  const stored = useSelectFamilyTool();
  // A hotkey or programmatic switch into the family also becomes its memory.
  useEffect(() => {
    if (activeTool === 'marquee' || activeTool === 'lasso') {
      recordSelectFamilyTool(activeTool);
    }
  }, [activeTool]);
  const current: SelectFamilyTool = activeTool === 'marquee' || activeTool === 'lasso' ? activeTool : stored;
  const hotkeyDefinitions = useExtensionHotkeyDefinitions();
  const customHotkeys = useWorkbenchPreferenceSelector((preferences) => preferences.customHotkeys);
  const hotkeyLayout = useWorkbenchPreferenceSelector((preferences) => preferences.hotkeyLayout) ?? 'us';
  const items: ToolFlyoutItem[] = useMemo(
    () => [
      {
        description: t('widgets.canvas.tools.marqueeHelp'),
        icon: SquareDashedMousePointerIcon,
        id: 'marquee',
        label: t('widgets.canvas.tools.marquee'),
        hotkeys: toolHotkeys(hotkeyDefinitions, customHotkeys, hotkeyLayout, 'canvas.tool.marquee'),
      },
      {
        description: t('widgets.canvas.tools.lassoHelp'),
        icon: LassoIcon,
        id: 'lasso',
        label: t('widgets.canvas.tools.lasso'),
        hotkeys: toolHotkeys(hotkeyDefinitions, customHotkeys, hotkeyLayout, 'canvas.tool.lasso'),
      },
    ],
    [customHotkeys, hotkeyDefinitions, hotkeyLayout, t]
  );
  const onActivate = useCallback(() => engine.tools.setTool(current), [current, engine]);
  const onSelectSubtool = useCallback(
    (id: string) => {
      recordSelectFamilyTool(id as SelectFamilyTool);
      engine.tools.setTool(id as ToolId);
    },
    [engine]
  );
  return (
    <ToolFamilyButton
      currentId={current}
      icon={current === 'lasso' ? LassoIcon : SquareDashedMousePointerIcon}
      isActive={activeTool === 'marquee' || activeTool === 'lasso'}
      items={items}
      label={t(current === 'lasso' ? 'widgets.canvas.tools.lasso' : 'widgets.canvas.tools.marquee')}
      onActivate={onActivate}
      onSelectSubtool={onSelectSubtool}
    />
  );
};

/** Clears the center region's floating chrome, whose inset already includes the gap below the islands. */
const TOOL_STRIP_TOP = 'var(--wb-center-chrome-inset, var(--chakra-spacing-2))';

/** Every tool stays available while a generation runs or its results wait for review. */
const ToolStripRoot = ({ engine }: { engine: ToolStripEngine }) => {
  const { t } = useTranslation();
  const hotkeyDefinitions = useExtensionHotkeyDefinitions();
  const customHotkeys = useWorkbenchPreferenceSelector((preferences) => preferences.customHotkeys);
  const hotkeyLayout = useWorkbenchPreferenceSelector((preferences) => preferences.hotkeyLayout) ?? 'us';
  const hotkeyFor = (hotkeyId: string) => toolHotkeys(hotkeyDefinitions, customHotkeys, hotkeyLayout, hotkeyId)?.[0];

  return (
    <Box left="2" position="absolute" top={TOOL_STRIP_TOP} zIndex="2">
      <Toolbar aria-label={t('widgets.canvas.tools.label')}>
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.view')}
          icon={HandIcon}
          label={t('widgets.canvas.tools.view')}
          toolId="view"
        />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.move')}
          icon={MousePointer2Icon}
          label={t('widgets.canvas.tools.move')}
          toolId="move"
        />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.transformSelected')}
          icon={ScalingIcon}
          label={t('widgets.canvas.tools.transform')}
          toolId="transform"
        />
        <ToolStripButton
          description={t('widgets.canvas.tools.bboxHoldHelp')}
          engine={engine}
          // C, held or tapped, is the engine's own key for the Frame tool; a custom binding shows first when set.
          hotkey={hotkeyFor('canvas.tool.bbox') ?? 'c'}
          icon={ScanIcon}
          label={t('widgets.canvas.tools.bbox')}
          toolId="bbox"
        />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.brush')}
          icon={BrushIcon}
          label={t('widgets.canvas.tools.brush')}
          toolId="brush"
        />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.eraser')}
          icon={EraserIcon}
          label={t('widgets.canvas.tools.eraser')}
          toolId="eraser"
        />
        <ShapeFamilyButton engine={engine} hotkey={hotkeyFor('canvas.tool.shape')} />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.gradient')}
          icon={GradientIcon}
          label={t('widgets.canvas.tools.gradient')}
          toolId="gradient"
        />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.text')}
          icon={TypeIcon}
          label={t('widgets.canvas.tools.text')}
          toolId="text"
        />
        <SelectFamilyButton engine={engine} />
        <ToolStripButton
          engine={engine}
          hotkey={hotkeyFor('canvas.tool.spline')}
          icon={SplinePointerIcon}
          label={t('widgets.canvas.tools.spline')}
          toolId="spline"
        />
      </Toolbar>
    </Box>
  );
};

export const ToolStrip = Object.assign(ToolStripRoot, { Button: ToolStripButton });
