import type { Project } from '@workbench/projectContracts';
import type { ReactNode } from 'react';

import { Box, Flex, Icon } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { ResizeHandle } from '@platform/ui/ResizeHandle';
import { SEGMENT_TABS_HEIGHT_PX, SegmentTabs, segmentTabsPanelId, segmentTabsTabId } from '@platform/ui/SegmentTabs';
import { Tooltip } from '@platform/ui/Tooltip';
import { getDocumentNode } from '@workbench/canvas-engine/api';
import { useCanvasEngine, type CanvasEngineHandle } from '@workbench/canvas-operations/react';
import { useCanvasHasFloatingSelection, useCanvasOperation } from '@workbench/widgets/canvas/engineStoreHooks';
import { usePickedTool } from '@workbench/widgets/canvas/tool-presentation/usePickedTool';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { ChevronDownIcon, ChevronUpIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';

import type {
  LayerColorPaneId,
  LayerColorPaneLayout,
  LayerEditorPaneAvailability,
  LayerEditorPaneId,
  LayerEditorPaneLayout,
  PaneBlockLayout,
} from './editorPaneLayout';

import { ColorPane } from './ColorPane';
import {
  clampColorPaneSize,
  clampLayerEditorPaneSize,
  COLOR_PANE_MAX_SIZE_PX,
  COLOR_PANE_MIN_SIZE_PX,
  LAYER_EDITOR_PANE_MAX_SIZE_PX,
  LAYER_EDITOR_PANE_MIN_SIZE_PX,
  shownLayerEditorPane,
} from './editorPaneLayout';
import { LayerPane } from './LayerSection';
import { OverviewPane } from './OverviewPane';
import { SwatchesPane } from './SwatchesPane';
import { ToolPane, toolHasForm } from './ToolPane';
import { TransformPane } from './TransformPane';

/** Parity with the shell panels: releasing at the floor stops there; collapse asks for a real push past it. */
const COLLAPSE_OVERSHOOT_PX = 80;
// While a drag is past the collapse point the block previews its strip, so its expanded floor must let go.
const ARMED_BLOCK_CSS = { '&[data-collapse-armed]': { minHeight: `${SEGMENT_TABS_HEIGHT_PX}px` } };
// An open pane is the resting state here, so it takes none of the ghost button's open fill.
const DISCLOSURE_CSS = { '&[aria-expanded="true"]:not(:hover)': { bg: 'transparent' } };

interface PaneBlockLabels {
  collapse: string;
  expand: string;
  resize: string;
  tabs: string;
}

/** Fixed pane blocks docked at either edge, resizable and collapsible; not movable widgets. */
const LayerPaneBlock = ({
  activePane,
  blockId,
  children,
  clampSize,
  edge,
  labels,
  layout,
  maxSizePx,
  minSizePx,
  onLayoutChange,
  onSelectPane,
  panes,
}: {
  activePane: string;
  blockId: string;
  children: ReactNode;
  clampSize: (next: number) => number;
  edge: 'top' | 'bottom';
  labels: PaneBlockLabels;
  layout: PaneBlockLayout;
  maxSizePx: number;
  minSizePx: number;
  onLayoutChange: (next: PaneBlockLayout) => void;
  onSelectPane: (pane: string) => void;
  panes: ReadonlyArray<{ disabled?: boolean; id: string; label: string }>;
}) => {
  const { isCollapsed, sizePx } = layout;
  const blockRef = useRef<HTMLDivElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const panelId = segmentTabsPanelId(blockId);

  const patch = useCallback(
    (next: Partial<PaneBlockLayout>) => onLayoutChange({ ...layout, ...next }),
    [layout, onLayoutChange]
  );
  const toggle = useCallback(() => patch({ isCollapsed: !isCollapsed }), [isCollapsed, patch]);
  const commitSize = useCallback((next: number) => patch({ sizePx: clampSize(next) }), [clampSize, patch]);
  const collapse = useMemo(
    () => ({
      at: minSizePx - COLLAPSE_OVERSHOOT_PX,
      onCollapse: (source: 'keyboard' | 'pointer') => {
        // The separator unmounts, so keyboard focus moves to the strip first.
        if (source === 'keyboard') {
          toggleRef.current?.focus();
        }
        patch({ isCollapsed: true });
      },
      preview: SEGMENT_TABS_HEIGHT_PX,
    }),
    [minSizePx, patch]
  );
  const collapseLabel = isCollapsed ? labels.expand : labels.collapse;
  const collapseIcon =
    edge === 'top' ? (isCollapsed ? ChevronDownIcon : ChevronUpIcon) : isCollapsed ? ChevronUpIcon : ChevronDownIcon;
  const separator = !isCollapsed ? (
    <ResizeHandle
      collapse={collapse}
      label={labels.resize}
      max={maxSizePx}
      min={minSizePx}
      orientation="horizontal"
      pane={edge === 'top' ? 'before' : 'after'}
      paneRef={blockRef}
      sizeProperty="flexBasis"
      value={sizePx}
      onCommit={commitSize}
    />
  ) : null;
  const collapseButton = useMemo(
    () => (
      <Tooltip content={collapseLabel}>
        <IconButton
          ref={toggleRef}
          aria-expanded={!isCollapsed}
          aria-label={collapseLabel}
          color="fg.muted"
          size="sm"
          variant="ghost"
          css={DISCLOSURE_CSS}
          onClick={toggle}
        >
          <Icon as={collapseIcon} boxSize="3.5" />
        </IconButton>
      </Tooltip>
    ),
    [collapseIcon, collapseLabel, isCollapsed, toggle]
  );
  const strip = (
    <SegmentTabs
      activeId={activePane}
      ariaLabel={labels.tabs}
      idBase={blockId}
      showActivePanel={!isCollapsed}
      tabs={panes}
      trailing={collapseButton}
      onSelect={onSelectPane}
    />
  );
  const panel = !isCollapsed ? (
    <Box
      aria-labelledby={segmentTabsTabId(blockId, activePane)}
      flex="1"
      id={panelId}
      minH="0"
      overflow="hidden"
      role="tabpanel"
    >
      {children}
    </Box>
  ) : null;

  // Expanded, the separator draws the dividing line; collapsed, the strip keeps a border.
  const block = (
    <Flex
      ref={blockRef}
      borderColor="border.subtle"
      data-layer-pane-block={blockId}
      css={ARMED_BLOCK_CSS}
      data-pane-collapsed={isCollapsed ? '' : undefined}
      direction="column"
      flex={isCollapsed ? '0 0 auto' : `0 1 ${sizePx}px`}
      // Expanded, a block never squeezes below its minimum: a short panel scrolls instead of hiding its content.
      minH={`${isCollapsed ? SEGMENT_TABS_HEIGHT_PX : minSizePx}px`}
      overflow="hidden"
      {...(isCollapsed ? (edge === 'top' ? { borderBottomWidth: '1px' } : { borderTopWidth: '1px' }) : {})}
    >
      {strip}
      {panel}
    </Flex>
  );

  return edge === 'top' ? (
    <>
      {block}
      {separator}
    </>
  ) : (
    <>
      {separator}
      {block}
    </>
  );
};

const EDITOR_PANES: ReadonlyArray<{ id: LayerEditorPaneId; labelKey: string }> = [
  { id: 'layer', labelKey: 'widgets.labels.layer' },
  { id: 'tool', labelKey: 'widgets.labels.tool' },
  { id: 'transform', labelKey: 'widgets.labels.transform' },
  { id: 'overview', labelKey: 'widgets.labels.overview' },
];

type EditorPanesProps = {
  layout: LayerEditorPaneLayout;
  onLayoutChange: (next: LayerEditorPaneLayout) => void;
};

const selectHasSelectedNode = (project: Project): boolean => {
  const { document } = project.canvas;
  return getDocumentNode(document, document.selectedLayerId) !== null;
};

const useHasTransformSession = (engine: CanvasEngineHandle): boolean => {
  const subscribe = useCallback(
    (listener: () => void) => engine.interaction.subscribe('transformSession', listener),
    [engine]
  );
  const read = useCallback(() => engine.interaction.get('transformSession') !== null, [engine]);
  return useSyncExternalStore(subscribe, read, read);
};

export const LayerEditorPanes = (props: EditorPanesProps) => {
  const engine = useCanvasEngine();
  return engine ? <EngineEditorPanes {...props} engine={engine} /> : <NoEngineEditorPanes {...props} />;
};

const NO_ENGINE_EMPTY: LayerEditorPaneAvailability = { layer: false, tool: false, transform: false };
const NO_ENGINE_WITH_SELECTION: LayerEditorPaneAvailability = { layer: true, tool: false, transform: true };

const NoEngineEditorPanes = (props: EditorPanesProps) => {
  const hasNode = useActiveProjectSelector(selectHasSelectedNode);
  return <EditorPanesBlock {...props} available={hasNode ? NO_ENGINE_WITH_SELECTION : NO_ENGINE_EMPTY} />;
};

const EngineEditorPanes = ({ engine, ...props }: EditorPanesProps & { engine: CanvasEngineHandle }) => {
  const hasNode = useActiveProjectSelector(selectHasSelectedNode);
  const pickedTool = usePickedTool(engine);
  const operationRunning = useCanvasOperation(engine).status === 'active';
  const hasTransformSession = useHasTransformSession(engine);
  const hasFloat = useCanvasHasFloatingSelection(engine);
  const transformPending = hasTransformSession || hasFloat;
  const available = useMemo<LayerEditorPaneAvailability>(
    () => ({
      // A running operation leads the Layer pane, so it always has one to show it on.
      layer: hasNode || operationRunning,
      tool: toolHasForm(pickedTool),
      transform: hasNode || transformPending,
    }),
    [hasNode, operationRunning, pickedTool, transformPending]
  );
  return <EditorPanesBlock {...props} available={available} />;
};

const EditorPanesBlock = ({
  available,
  layout,
  onLayoutChange,
}: EditorPanesProps & { available: LayerEditorPaneAvailability }) => {
  const { t } = useTranslation();
  const shown = shownLayerEditorPane(layout, available);
  const panes = useMemo(
    () =>
      EDITOR_PANES.map(({ id, labelKey }) => ({
        disabled: id !== 'overview' && !available[id],
        id,
        label: t(labelKey),
      })),
    [available, t]
  );
  const labels = useMemo<PaneBlockLabels>(
    () => ({
      collapse: t('widgets.layers.panes.collapse'),
      expand: t('widgets.layers.panes.expand'),
      resize: t('widgets.layers.panes.resize'),
      tabs: t('widgets.layers.panes.tabs'),
    }),
    [t]
  );
  const onSelectPane = useCallback(
    (pane: string) =>
      onLayoutChange(
        pane === shown
          ? { ...layout, isCollapsed: !layout.isCollapsed }
          : { ...layout, activePane: pane as LayerEditorPaneId, isCollapsed: false }
      ),
    [layout, onLayoutChange, shown]
  );
  const onBlockLayoutChange = useCallback(
    (next: PaneBlockLayout) => onLayoutChange({ ...layout, ...next }),
    [layout, onLayoutChange]
  );

  return (
    <LayerPaneBlock
      activePane={shown}
      blockId="layer-editor-pane"
      clampSize={clampLayerEditorPaneSize}
      edge="bottom"
      labels={labels}
      layout={layout}
      maxSizePx={LAYER_EDITOR_PANE_MAX_SIZE_PX}
      minSizePx={LAYER_EDITOR_PANE_MIN_SIZE_PX}
      onLayoutChange={onBlockLayoutChange}
      onSelectPane={onSelectPane}
      panes={panes}
    >
      {shown === 'tool' ? (
        <ToolPane />
      ) : shown === 'transform' ? (
        <TransformPane />
      ) : shown === 'overview' ? (
        <OverviewPane />
      ) : (
        <LayerPane />
      )}
    </LayerPaneBlock>
  );
};

const COLOR_PANES: ReadonlyArray<{ id: LayerColorPaneId; labelKey: string }> = [
  { id: 'color', labelKey: 'widgets.labels.color' },
  { id: 'swatches', labelKey: 'widgets.labels.swatches' },
];

export const LayerColorPane = ({
  layout,
  onLayoutChange,
}: {
  layout: LayerColorPaneLayout;
  onLayoutChange: (next: LayerColorPaneLayout) => void;
}) => {
  const { t } = useTranslation();
  const { activePane } = layout;
  const panes = useMemo(() => COLOR_PANES.map(({ id, labelKey }) => ({ id, label: t(labelKey) })), [t]);
  const labels = useMemo<PaneBlockLabels>(
    () => ({
      collapse: t('widgets.layers.colorPane.collapse'),
      expand: t('widgets.layers.colorPane.expand'),
      resize: t('widgets.layers.colorPane.resize'),
      tabs: t('widgets.layers.colorPane.tabs'),
    }),
    [t]
  );
  const onSelectPane = useCallback(
    (pane: string) =>
      onLayoutChange(
        pane === layout.activePane
          ? { ...layout, isCollapsed: !layout.isCollapsed }
          : { ...layout, activePane: pane as LayerColorPaneId, isCollapsed: false }
      ),
    [layout, onLayoutChange]
  );
  const onBlockLayoutChange = useCallback(
    (next: PaneBlockLayout) => onLayoutChange({ ...layout, ...next }),
    [layout, onLayoutChange]
  );

  return (
    <LayerPaneBlock
      activePane={activePane}
      blockId="layer-color-pane"
      clampSize={clampColorPaneSize}
      edge="top"
      labels={labels}
      layout={layout}
      maxSizePx={COLOR_PANE_MAX_SIZE_PX}
      minSizePx={COLOR_PANE_MIN_SIZE_PX}
      onLayoutChange={onBlockLayoutChange}
      onSelectPane={onSelectPane}
      panes={panes}
    >
      {activePane === 'swatches' ? <SwatchesPane /> : <ColorPane />}
    </LayerPaneBlock>
  );
};
