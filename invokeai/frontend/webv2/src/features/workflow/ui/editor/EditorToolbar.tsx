import { Box, Icon, Popover, Portal, Stack, Text } from '@chakra-ui/react';
import {
  useWorkflowNotifications,
  useWorkflowPreferencesSelector,
  useWorkflowProjectSelector,
  useWorkflowShortcutLabel,
} from '@features/workflow/ui/WorkflowUiContext';
import { IconButton, PopoverContent, Toolbar, ToolbarButton, ToolbarSeparator, Tooltip } from '@platform/ui';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { useReactFlow } from '@xyflow/react';
import {
  BlendIcon,
  BoxSelectIcon,
  CameraIcon,
  EraserIcon,
  HandIcon,
  LassoIcon,
  LayoutGridIcon,
  CircleArrowUpIcon,
  MaximizeIcon,
  ZoomInIcon,
  ZoomOutIcon,
} from 'lucide-react';
import { useCallback, useId, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { WORKFLOW_FIT_PADDING } from './flowInstanceStore';
import { exportWorkflowPng, useWorkflowPngExportState } from './workflowPngExport';

/**
 * Pane drag follows the selected pan/box/lasso tool; eraser clicks delete. Shift selects while panning, and middle
 * mouse pans during box selection.
 */
export type EditorTool = 'pan' | 'box-select' | 'lasso' | 'eraser';

const TOOLS: { helpKey: string; hotkeyId: string; icon: typeof HandIcon; id: EditorTool; labelKey: string }[] = [
  {
    helpKey: 'widgets.workflow.toolbar.panHelp',
    hotkeyId: 'workflows.panTool',
    icon: HandIcon,
    id: 'pan',
    labelKey: 'widgets.workflow.toolbar.pan',
  },
  {
    helpKey: 'widgets.workflow.toolbar.boxSelectHelp',
    hotkeyId: 'workflows.boxSelectTool',
    icon: BoxSelectIcon,
    id: 'box-select',
    labelKey: 'widgets.workflow.toolbar.boxSelect',
  },
  {
    helpKey: 'widgets.workflow.toolbar.lassoHelp',
    hotkeyId: 'workflows.lassoTool',
    icon: LassoIcon,
    id: 'lasso',
    labelKey: 'widgets.workflow.toolbar.lasso',
  },
  {
    helpKey: 'widgets.workflow.toolbar.eraserHelp',
    hotkeyId: 'workflows.eraserTool',
    icon: EraserIcon,
    id: 'eraser',
    labelKey: 'widgets.workflow.toolbar.eraser',
  },
];

const POPOVER_POSITIONING = { placement: 'right' } as const;
const TOOLTIP_POSITIONING = { placement: 'right-start' } as const;

const formatPercent = (value: number): string => `${value}%`;

/**
 * Clears the center region's floating chrome, whose inset already includes the gap below the islands. In the left and
 * bottom panels the variable is undefined and the strip falls back to its own top margin.
 */
const EDITOR_TOOLBAR_TOP = 'var(--wb-center-chrome-inset, var(--chakra-spacing-2))';

export const EditorToolbar = ({
  arrangeScope = null,
  nodeOpacity,
  tool,
  updatableNodeCount = 0,
  onArrangeNodes,
  onNodeOpacityChange,
  onToolChange,
  onUpdateNodes,
}: {
  /** What Arrange would lay out: the selection, the whole graph, or nothing (fewer than two nodes). */
  arrangeScope?: 'all' | 'selection' | null;
  nodeOpacity: number;
  tool: EditorTool;
  /** Nodes with a newer same-major template; the update button shows only while there are some. */
  updatableNodeCount?: number;
  onArrangeNodes?: () => void;
  onNodeOpacityChange: (opacity: number) => void;
  onToolChange: (tool: EditorTool) => void;
  onUpdateNodes?: () => void;
}) => {
  const { t } = useTranslation();
  const { fitView, zoomIn, zoomOut } = useReactFlow();
  const reduceMotion = useWorkflowPreferencesSelector((preferences) => preferences.reduceMotion);
  const workflowName = useWorkflowProjectSelector((project) => project.activeWorkflow.document.name);
  const notifications = useWorkflowNotifications();
  const opacityTriggerId = useId();
  const exportButtonRef = useRef<HTMLButtonElement>(null);
  const { isExporting: isExportingWorkflow } = useWorkflowPngExportState();
  const fitViewDuration = reduceMotion ? 0 : 300;
  const opacityIds = useMemo(() => ({ trigger: opacityTriggerId }), [opacityTriggerId]);
  const onZoomInClick = useCallback(() => void zoomIn(), [zoomIn]);
  const onZoomOutClick = useCallback(() => void zoomOut(), [zoomOut]);
  const onFitViewClick = useCallback(
    () => void fitView({ duration: fitViewDuration, padding: WORKFLOW_FIT_PADDING }),
    [fitView, fitViewDuration]
  );
  const onExportWorkflowClick = useCallback(() => {
    const hadFocus = document.activeElement === exportButtonRef.current;

    void exportWorkflowPng({ notifications, t, workflowName }).then(() => {
      // The busy camera is disabled, which drops its focus; return it unless focus has moved on since.
      if (hadFocus && document.activeElement === document.body) {
        exportButtonRef.current?.focus();
      }
    });
  }, [notifications, t, workflowName]);
  const fitViewRef = useRef<HTMLButtonElement>(null);
  // The update button leaves with the last outdated node; keyboard focus steps to its stable neighbour first.
  const onUpdateNodesClick = useCallback(() => {
    fitViewRef.current?.focus();
    onUpdateNodes?.();
  }, [onUpdateNodes]);
  const onOpacityChange = useCallback((percent: number) => onNodeOpacityChange(percent / 100), [onNodeOpacityChange]);

  return (
    <Box data-workflow-export-control="true" left="2" position="absolute" top={EDITOR_TOOLBAR_TOP} zIndex="5">
      <Toolbar>
        {TOOLS.map(({ helpKey, hotkeyId, icon, id, labelKey }) => (
          <EditorToolButton
            key={id}
            help={t(helpKey)}
            hotkeyId={hotkeyId}
            icon={icon}
            id={id}
            isActive={tool === id}
            label={t(labelKey)}
            onToolChange={onToolChange}
          />
        ))}
        <ToolbarSeparator />
        <ToolbarButton icon={ZoomInIcon} label={t('widgets.workflow.toolbar.zoomIn')} onClick={onZoomInClick} />
        <ToolbarButton icon={ZoomOutIcon} label={t('widgets.workflow.toolbar.zoomOut')} onClick={onZoomOutClick} />
        <ToolbarButton
          ref={fitViewRef}
          icon={MaximizeIcon}
          label={t('widgets.workflow.toolbar.fitView')}
          onClick={onFitViewClick}
        />
        <ToolbarButton
          disabled={arrangeScope === null}
          icon={LayoutGridIcon}
          label={
            arrangeScope === 'selection'
              ? t('widgets.workflow.toolbar.arrangeSelectedNodes')
              : t('widgets.workflow.toolbar.arrangeNodes')
          }
          onClick={onArrangeNodes}
        />
        <ToolbarButton
          ref={exportButtonRef}
          aria-busy={isExportingWorkflow}
          disabled={isExportingWorkflow}
          icon={CameraIcon}
          label={t('widgets.workflow.exportAsPng')}
          loading={isExportingWorkflow}
          onClick={onExportWorkflowClick}
        />
        {updatableNodeCount > 0 ? (
          <>
            <ToolbarSeparator />
            <ToolbarButton
              color="fg.warning"
              icon={CircleArrowUpIcon}
              label={t('nodes.updateAllNodes', { count: updatableNodeCount })}
              onClick={onUpdateNodesClick}
            />
          </>
        ) : null}
        <ToolbarSeparator />
        <Popover.Root ids={opacityIds} positioning={POPOVER_POSITIONING}>
          <Tooltip
            content={t('widgets.workflow.toolbar.nodeOpacity')}
            ids={opacityIds}
            positioning={TOOLTIP_POSITIONING}
          >
            <Popover.Trigger asChild>
              {/* A plain button, because asChild would clone ToolbarButton's Tooltip wrapper. Match xs sizing so one
                  child cannot stretch the column. */}
              <IconButton
                aria-label={t('widgets.workflow.toolbar.nodeOpacity')}
                aria-pressed={nodeOpacity < 1}
                variant={nodeOpacity < 1 ? 'subtle' : 'ghost'}
              >
                <Icon as={BlendIcon} boxSize="3.5" />
              </IconButton>
            </Popover.Trigger>
          </Tooltip>
          <Portal>
            <Popover.Positioner>
              <PopoverContent w="12rem">
                <Popover.Body p="1">
                  <ScrubberField
                    defaultValue={100}
                    formatValue={formatPercent}
                    label={t('widgets.workflow.toolbar.nodeOpacity')}
                    max={100}
                    min={20}
                    step={5}
                    value={Math.round(nodeOpacity * 100)}
                    onChange={onOpacityChange}
                  />
                </Popover.Body>
              </PopoverContent>
            </Popover.Positioner>
          </Portal>
        </Popover.Root>
      </Toolbar>
    </Box>
  );
};

/** A tool button whose tooltip names the tool and the key that selects it over a help line, as on the Canvas. */
const EditorToolButton = ({
  help,
  hotkeyId,
  icon,
  id,
  isActive,
  label,
  onToolChange,
}: {
  help: string;
  hotkeyId: string;
  icon: typeof HandIcon;
  id: EditorTool;
  isActive: boolean;
  label: string;
  onToolChange: (tool: EditorTool) => void;
}) => {
  const { t } = useTranslation();
  const hotkey = useWorkflowShortcutLabel(hotkeyId);
  const onClick = useCallback(() => onToolChange(id), [id, onToolChange]);
  const title = hotkey ? t('widgets.workflow.toolbar.withHotkey', { hotkey, label }) : label;
  const tooltip = useMemo(
    () => (
      <Stack gap="0.5" maxW="16rem">
        <Text>{title}</Text>
        <Text color="fg.muted" fontSize="sm">
          {help}
        </Text>
      </Stack>
    ),
    [help, title]
  );

  return <ToolbarButton icon={icon} isActive={isActive} label={label} tooltip={tooltip} onClick={onClick} />;
};
