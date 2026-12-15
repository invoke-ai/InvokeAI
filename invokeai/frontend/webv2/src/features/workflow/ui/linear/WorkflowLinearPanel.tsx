import { Box, Flex, HStack } from '@chakra-ui/react';
import { ensureInvocationTemplatesLoaded } from '@features/workflow/react';
import { useWorkflowHostCommands, useWorkflowProjectSelector } from '@features/workflow/ui/WorkflowUiContext';
import { useMountEffect } from '@platform/react/useMountEffect';
import {
  Scrollable,
  SEGMENT_TABS_HEIGHT_PX,
  SegmentTabs,
  segmentTabsPanelId,
  segmentTabsTabId,
  type SegmentTab,
} from '@platform/ui';
import { ResizeHandle } from '@platform/ui/ResizeHandle';
import { useCallback, useId, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { FormBuilderTab } from './FormBuilderTab';
import { LinearFormView } from './LinearFormView';
import { NodeInspector } from './NodeInspector';
import { WorkflowDetailsTab } from './WorkflowDetailsTab';
import { WorkflowJsonTab } from './WorkflowJsonTab';

type PanelMode = 'view' | 'edit';
type EditTab = 'form' | 'details' | 'json';

/** Inspector share of the edit panel's height, as a percentage; the content keeps at least a quarter. */
const DEFAULT_INSPECTOR_SIZE_PCT = 35;
const MIN_INSPECTOR_SIZE_PCT = 12;
const MAX_INSPECTOR_SIZE_PCT = 75;

export interface WorkflowPanelState {
  editTab: EditTab;
  inspectorSizePct: number;
  mode: PanelMode;
}

const getPanelMode = (values: Record<string, unknown>): PanelMode => (values.panelMode === 'edit' ? 'edit' : 'view');

const getEditTab = (values: Record<string, unknown>): EditTab =>
  values.editTab === 'details' || values.editTab === 'json' ? values.editTab : 'form';

const getInspectorSizePct = (values: Record<string, unknown>): number =>
  typeof values.inspectorSizePct === 'number' && Number.isFinite(values.inspectorSizePct)
    ? Math.min(MAX_INSPECTOR_SIZE_PCT, Math.max(MIN_INSPECTOR_SIZE_PCT, values.inspectorSizePct))
    : DEFAULT_INSPECTOR_SIZE_PCT;

export const getWorkflowPanelState = (values: Record<string, unknown>): WorkflowPanelState => ({
  editTab: getEditTab(values),
  inspectorSizePct: getInspectorSizePct(values),
  mode: getPanelMode(values),
});

export const areWorkflowPanelStatesEqual = (left: WorkflowPanelState, right: WorkflowPanelState): boolean =>
  left.mode === right.mode && left.editTab === right.editTab && left.inspectorSizePct === right.inspectorSizePct;

/** Wire the caller's panel with segmentTabsPanelId/segmentTabsTabId. */
export const PanelModeToggle = ({
  idBase,
  mode,
  onChange,
}: {
  idBase: string;
  mode: PanelMode;
  onChange: (mode: PanelMode) => void;
}) => {
  const { t } = useTranslation();
  const tabs = useMemo<SegmentTab<PanelMode>[]>(
    () => [
      { id: 'view', label: t('common.view') },
      { id: 'edit', label: t('common.edit') },
    ],
    [t]
  );

  return (
    <SegmentTabs
      activeId={mode}
      ariaLabel={t('widgets.workflow.panelMode')}
      idBase={idBase}
      isCompact
      tabs={tabs}
      onSelect={onChange}
    />
  );
};

export const WorkflowLinearPanel = () => {
  const { t } = useTranslation();
  const { editTab, inspectorSizePct, mode } = useWorkflowProjectSelector((project) =>
    getWorkflowPanelState(project.workflowValues)
  );
  const { widgets } = useWorkflowHostCommands();

  useMountEffect(() => {
    ensureInvocationTemplatesLoaded();
  });

  const patchValues = useCallback(
    (values: Record<string, unknown>) => widgets.patchValues('workflow', values),
    [widgets]
  );
  const onPanelModeChange = useCallback((panelMode: PanelMode) => patchValues({ panelMode }), [patchValues]);
  const onEditTabChange = useCallback((tab: EditTab) => patchValues({ editTab: tab }), [patchValues]);
  const modeTabsId = useId();
  const editTabsId = useId();
  const editTabs = useMemo<SegmentTab<EditTab>[]>(
    () => [
      { id: 'form', label: t('widgets.workflow.form') },
      { id: 'details', label: t('widgets.workflow.details') },
      { id: 'json', label: t('common.json') },
    ],
    [t]
  );

  return (
    <Flex direction="column" flex="1" h="full" minH="0">
      <HStack borderBottomWidth="1px" flexShrink={0} h={`${SEGMENT_TABS_HEIGHT_PX}px`} justify="space-between" px="1.5">
        <PanelModeToggle idBase={modeTabsId} mode={mode} onChange={onPanelModeChange} />
        {mode === 'edit' ? (
          <SegmentTabs
            activeId={editTab}
            ariaLabel={t('common.edit')}
            idBase={editTabsId}
            isCompact
            tabs={editTabs}
            onSelect={onEditTabChange}
          />
        ) : null}
      </HStack>
      <Flex
        aria-labelledby={segmentTabsTabId(modeTabsId, mode)}
        direction="column"
        flex="1"
        id={segmentTabsPanelId(modeTabsId)}
        minH="0"
        role="tabpanel"
      >
        {mode === 'view' ? (
          <WorkflowLinearViewContent />
        ) : (
          <WorkflowLinearEditContent
            editTab={editTab}
            inspectorSizePct={inspectorSizePct}
            patchValues={patchValues}
            tabsId={editTabsId}
          />
        )}
      </Flex>
    </Flex>
  );
};

const WorkflowLinearViewContent = () => {
  const { t } = useTranslation();
  const projectGraph = useWorkflowProjectSelector((project) => project.projectGraph);

  return (
    <Scrollable flex="1" label={t('widgets.workflow.panelContent')} minH="0">
      <LinearFormView projectGraph={projectGraph} />
    </Scrollable>
  );
};

const WorkflowLinearEditContent = ({
  editTab,
  inspectorSizePct,
  patchValues,
  tabsId,
}: {
  editTab: EditTab;
  inspectorSizePct: number;
  patchValues: (values: Record<string, unknown>) => void;
  tabsId: string;
}) => {
  const { t } = useTranslation();
  const projectGraph = useWorkflowProjectSelector((project) => project.projectGraph);
  const inspectorRef = useRef<HTMLDivElement>(null);
  const onCommitInspectorSize = useCallback(
    (inspectorSizePct: number) => patchValues({ inspectorSizePct }),
    [patchValues]
  );

  return (
    <Flex direction="column" flex="1" minH="0">
      <Box
        aria-labelledby={segmentTabsTabId(tabsId, editTab)}
        flex="1"
        id={segmentTabsPanelId(tabsId)}
        minH="0"
        minW="0"
        overflow="hidden"
        role="tabpanel"
      >
        {editTab === 'json' ? (
          <WorkflowJsonTab projectGraph={projectGraph} />
        ) : (
          <Scrollable flex="1" h="full" label={t('widgets.workflow.panelContent')} minH="0" minW="0" w="full">
            {editTab === 'form' ? (
              <FormBuilderTab projectGraph={projectGraph} />
            ) : (
              <WorkflowDetailsTab metadata={projectGraph} />
            )}
          </Scrollable>
        )}
      </Box>
      <ResizeHandle
        label={t('widgets.workflow.resizeNodeInspector')}
        max={MAX_INSPECTOR_SIZE_PCT}
        min={MIN_INSPECTOR_SIZE_PCT}
        orientation="horizontal"
        pane="after"
        paneRef={inspectorRef}
        sizeProperty="flexBasis"
        unit="%"
        value={inspectorSizePct}
        onCommit={onCommitInspectorSize}
      />
      <Box ref={inspectorRef} flex={`0 0 ${inspectorSizePct}%`} minH="0" overflow="hidden">
        <NodeInspector projectGraph={projectGraph} />
      </Box>
    </Flex>
  );
};
