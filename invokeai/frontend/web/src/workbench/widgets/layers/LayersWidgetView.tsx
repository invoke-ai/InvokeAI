import type { CanvasEngineHandle } from '@workbench/canvas-operations/react';
import type { WidgetRuntimeStateApi, WidgetViewProps } from '@workbench/widgetContracts';

import { Flex, Icon, Stack, Text } from '@chakra-ui/react';
import { isEventFromOwnDom } from '@platform/react/isEventFromOwnDom';
import { useMountEffect } from '@platform/react/useMountEffect';
import { SegmentTabs, segmentTabsPanelId, segmentTabsTabId } from '@platform/ui/SegmentTabs';
import { getDocumentIndex } from '@workbench/canvas-engine/api';
import { getCanvasOperations } from '@workbench/canvas-operations/api';
import { useCanvasEngine } from '@workbench/canvas-operations/react';
import { setLayerPanelFilter, useLayerPanelState } from '@workbench/layerPanelState';
import { useCanvasProjectMutationDispatch } from '@workbench/useCanvasProjectMutationDispatch';
import { useCanvasDocumentEditingLocked } from '@workbench/widgets/canvas/engineStoreHooks';
import {
  useActiveProjectId,
  useActiveProjectSelector,
  useWidgetInstanceValuesSelector,
} from '@workbench/WorkbenchContext';
import { LayersIcon } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import { useTranslation } from 'react-i18next';

import type { LayerSurfaceAnchor } from './layerRowCommands';
import type { LayerColorPaneLayout, LayerEditorPaneLayout, LayerTreeTabId } from './panes/editorPaneLayout';

import { AddLayerContextMenu } from './AddLayerMenus';
import { LayerBlendRow } from './LayerBlendRow';
import { reconcileLayerChildSelection } from './layerChildSelection';
import { LAYER_PANEL_DEGRADE_THRESHOLD } from './layerPanelRows';
import { useCurrentLayerPropertiesRequest } from './layerPropertiesRequestStore';
import { anchorFromPoint } from './layerRowCommands';
import { LayersNameFilterRow, LayersNameFilterToggle, useLayersNameFilter } from './LayersNameFilter';
import { LayersPanelFooter } from './LayersPanelFooter';
import { LayersTree } from './LayersTree';
import { buildLayerStackRows } from './layerTreeRows';
import {
  areColorPaneLayoutsEqual,
  areLayerEditorPaneLayoutsEqual,
  layoutAfterToolPick,
  readColorPaneLayout,
  readLayerEditorPaneLayout,
  readLayerTreeTab,
} from './panes/editorPaneLayout';
import { HistoryPane } from './panes/HistoryPane';
import { LayerColorPane, LayerEditorPanes } from './panes/LayerEditorPanes';
import { toolHasForm } from './panes/ToolPane';
import { useCanvasCompanionHotkeys } from './useCanvasCompanionHotkeys';

const TREE_TABS_ID_BASE = 'layer-tree';
// Within the panel's 13rem minimum, this leaves room for the filter row and the footer's notice.
const TREE_MIN_HEIGHT = '5rem';
const TREE_TABS: ReadonlyArray<{ id: LayerTreeTabId; labelKey: string }> = [
  { id: 'layers', labelKey: 'widgets.labels.layers' },
  { id: 'history', labelKey: 'widgets.labels.history' },
];

export const LayersWidgetView = ({ runtime }: WidgetViewProps) => {
  const { t } = useTranslation();
  const engine = useCanvasEngine();
  const projectId = useActiveProjectId();
  const dispatch = useCanvasProjectMutationDispatch();
  const editingLocked = useCanvasDocumentEditingLocked(engine);
  const document = useActiveProjectSelector((project) => project.canvas.document);
  const { selectedLayerId } = document;

  const panel = useLayerPanelState(projectId, selectedLayerId);
  useEffect(() => reconcileLayerChildSelection(projectId, document), [document, projectId]);
  const expandedGroupIds = useMemo(() => new Set(panel.expandedGroupIds), [panel.expandedGroupIds]);
  const stacks = useMemo(
    () => buildLayerStackRows(document.stacks, expandedGroupIds, panel.filter),
    [document.stacks, expandedGroupIds, panel.filter]
  );
  const nodeCount = getDocumentIndex(document).nodes.length;
  const degraded = nodeCount > LAYER_PANEL_DEGRADE_THRESHOLD;

  useCanvasCompanionHotkeys(runtime, engine);
  const handleFilter = useCallback(
    (filter: string) => setLayerPanelFilter(projectId, selectedLayerId, filter),
    [projectId, selectedLayerId]
  );
  const paneLayout = useWidgetInstanceValuesSelector(
    runtime.instanceId,
    readLayerEditorPaneLayout,
    areLayerEditorPaneLayoutsEqual
  );
  const handlePaneLayout = useCallback(
    (next: LayerEditorPaneLayout) => runtime.state.patch({ editorPanes: next }),
    [runtime.state]
  );
  const colorPaneLayout = useWidgetInstanceValuesSelector(
    runtime.instanceId,
    readColorPaneLayout,
    areColorPaneLayoutsEqual
  );
  const handleColorPaneLayout = useCallback(
    (next: LayerColorPaneLayout) => runtime.state.patch({ colorPane: next }),
    [runtime.state]
  );
  const treeTab = useWidgetInstanceValuesSelector(runtime.instanceId, readLayerTreeTab);
  const handleTreeTab = useCallback((tab: LayerTreeTabId) => runtime.state.patch({ treeTab: tab }), [runtime.state]);
  const treeTabs = useMemo(() => TREE_TABS.map(({ id, labelKey }) => ({ id, label: t(labelKey) })), [t]);
  const filterToggleRef = useRef<HTMLButtonElement>(null);
  const nameFilter = useLayersNameFilter(panel.filter, handleFilter, filterToggleRef);
  const filterToggle = useMemo(
    () =>
      treeTab === 'layers' ? (
        <LayersNameFilterToggle ref={filterToggleRef} checked={nameFilter.shown} onCheckedChange={nameFilter.toggle} />
      ) : undefined,
    [nameFilter.shown, nameFilter.toggle, treeTab]
  );
  const propertiesRequest = useCurrentLayerPropertiesRequest();
  useEffect(() => {
    if (propertiesRequest && treeTab === 'history') {
      runtime.state.patch({ treeTab: 'layers' });
    }
  }, [propertiesRequest, runtime.state, treeTab]);
  const revealProperties = useCallback(
    (layerId: string) => {
      dispatch({ id: layerId, type: 'setCanvasSelectedLayer' });
      runtime.state.patch({ editorPanes: { ...paneLayout, activePane: 'layer', isCollapsed: false } });
    },
    [dispatch, paneLayout, runtime.state]
  );
  const [addMenuAnchor, setAddMenuAnchor] = useState<LayerSurfaceAnchor | null>(null);
  const handleEmptyAreaContextMenu = useCallback((event: MouseEvent<HTMLElement>) => {
    // Layer menus and their dialogs are portalled; a right-click in them is theirs.
    if (
      event.defaultPrevented ||
      !isEventFromOwnDom(event) ||
      (event.target as HTMLElement).closest('[role="treeitem"]')
    ) {
      return;
    }
    event.preventDefault();
    setAddMenuAnchor(anchorFromPoint(event.clientX, event.clientY));
  }, []);
  const closeAddMenu = useCallback(() => setAddMenuAnchor(null), []);

  return (
    <Stack gap="0" h="full" minH="0">
      <LayerColorPane layout={colorPaneLayout} onLayoutChange={handleColorPaneLayout} />
      <SegmentTabs
        activeId={treeTab}
        ariaLabel={t('widgets.layers.treeTabs')}
        idBase={TREE_TABS_ID_BASE}
        tabs={treeTabs}
        trailing={filterToggle}
        onSelect={handleTreeTab}
      />
      <Flex
        aria-labelledby={segmentTabsTabId(TREE_TABS_ID_BASE, treeTab)}
        direction="column"
        flex="1"
        gap="0.5"
        id={segmentTabsPanelId(TREE_TABS_ID_BASE)}
        minH="13rem"
        overflow="hidden"
        role="tabpanel"
      >
        {treeTab === 'history' ? (
          <HistoryPane />
        ) : (
          <>
            {nameFilter.shown ? (
              <LayersNameFilterRow
                filter={panel.filter}
                takeFocusRequest={nameFilter.takeFocusRequest}
                onDismiss={nameFilter.dismiss}
                onFilterChange={handleFilter}
                onFocusWithin={nameFilter.keepOpen}
              />
            ) : null}
            <LayerBlendRow engine={engine} />
            {nodeCount === 0 ? (
              <Flex
                align="center"
                borderColor="border.subtle"
                borderStyle="dashed"
                borderWidth="1px"
                color="fg.subtle"
                direction="column"
                flex="1"
                gap="2"
                justify="center"
                minH={TREE_MIN_HEIGHT}
                mx="2"
                px="4"
                rounded="sm"
                onContextMenu={handleEmptyAreaContextMenu}
              >
                <Icon as={LayersIcon} boxSize="6" />
                <Text fontSize="xs" textAlign="center">
                  {t('widgets.layers.empty')}
                </Text>
              </Flex>
            ) : (
              <Flex direction="column" flex="1" minH={TREE_MIN_HEIGHT} onContextMenu={handleEmptyAreaContextMenu}>
                <LayersTree
                  degraded={degraded}
                  dispatch={dispatch}
                  document={document}
                  editingLocked={editingLocked}
                  engine={engine}
                  panel={panel}
                  projectId={projectId}
                  stacks={stacks}
                  onRevealProperties={revealProperties}
                />
              </Flex>
            )}
            <LayersPanelFooter
              degraded={degraded}
              editingLocked={editingLocked}
              engine={engine}
              selectedIds={panel.selectedIds}
            />
            {addMenuAnchor ? <AddLayerContextMenu anchor={addMenuAnchor} onClose={closeAddMenu} /> : null}
          </>
        )}
      </Flex>
      <LayerEditorPanes layout={paneLayout} onLayoutChange={handlePaneLayout} />
      {engine ? (
        <ToolPickFeed
          key={`${identityKey(engine)}:${identityKey(runtime.state)}`}
          engine={engine}
          state={runtime.state}
        />
      ) : null}
    </Stack>
  );
};

/** Keyed by engine and widget-state identity, so each pair subscribes once for its whole life. */
const ToolPickFeed = ({ engine, state }: { engine: CanvasEngineHandle; state: WidgetRuntimeStateApi }) => {
  useMountEffect(() => {
    const operations = getCanvasOperations(engine);
    return operations.subscribePickedTool(() => {
      const toolId = operations.getPickedTool();
      const current = readLayerEditorPaneLayout(state.getSnapshot());
      const next = layoutAfterToolPick(current, toolId, toolHasForm(toolId));
      if (next !== current) {
        state.patch({ editorPanes: next });
      }
    });
  });
  return null;
};

// Created on first use: a module-scope global constructor call would make this module side-effectful.
let identityKeys: WeakMap<object, number> | null = null;
let nextIdentityKey = 0;

const identityKey = (value: object): number => {
  identityKeys ??= new WeakMap();
  let key = identityKeys.get(value);
  if (key === undefined) {
    key = nextIdentityKey++;
    identityKeys.set(value, key);
  }
  return key;
};
