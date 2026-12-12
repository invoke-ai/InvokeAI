import type {
  InvocationTemplate,
  ProjectGraphState,
  WorkflowInvocationNode,
  WorkflowNode,
} from '@features/workflow/contracts';
import type { ChangeEvent } from 'react';

import { Box, Flex, HStack, Image, Stack, Text } from '@chakra-ui/react';
import { FindInGalleryThumbnailButton } from '@features/gallery/mediaSlot';
import { useGalleryItemContextMenu } from '@features/gallery/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { useInvocationTemplatesSelector } from '@features/workflow/react';
import { workflowSelectionStore } from '@features/workflow/ui/editor/selectionStore';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import {
  useWorkflowHostCommands,
  useWorkflowNodeExecutionState,
  useWorkflowProjectSelector,
  useWorkflowUi,
} from '@features/workflow/ui/WorkflowUiContext';
import {
  formatOutputFieldValue,
  getNodeUpdateStatus,
  getWorkflowBatchGroupId,
  isWorkflowBatchNodeType,
} from '@features/workflow/utility';
import {
  Button,
  JsonPreview,
  Scrollable,
  SEGMENT_TABS_HEIGHT_PX,
  SegmentTabs,
  segmentTabsPanelId,
  segmentTabsTabId,
} from '@platform/ui';
import { ResizableTextarea } from '@platform/ui/ResizableTextarea';
import { useCallback, useId, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

const INSPECTOR_TABS = ['details', 'outputs', 'data', 'template'] as const;
type InspectorTab = (typeof INSPECTOR_TABS)[number];

const NOTES_HEIGHT_PX = 56;

const getInspectorTab = (values: Record<string, unknown>): InspectorTab =>
  values.inspectorTab === 'outputs' || values.inspectorTab === 'data' || values.inspectorTab === 'template'
    ? values.inspectorTab
    : 'details';

const DetailRow = ({ label, value }: { label: string; value: string }) => (
  <HStack align="start" gap="2">
    <Text color="fg.subtle" flexShrink={0} fontSize="xs" minW="16">
      {label}
    </Text>
    <Text fontSize="xs" minW="0" wordBreak="break-word">
      {value}
    </Text>
  </HStack>
);

const JsonBlock = ({ label, value }: { label: string; value: unknown }) => <JsonPreview label={label} value={value} />;

/** " (Group 1)" or " (no group)" after a batch node's title; empty for every other node. */
const getBatchGroupSuffix = (node: WorkflowInvocationNode, t: ReturnType<typeof useTranslation>['t']): string => {
  if (!isWorkflowBatchNodeType(node.data.type)) {
    return '';
  }

  const groupId = getWorkflowBatchGroupId(node);

  return ` (${groupId === 'None' ? t('nodes.noBatchGroup') : groupId})`;
};

/** The version row's action: update in place when the template allows it, otherwise say why not. */
const NodeUpdateRow = ({ node, template }: { node: WorkflowInvocationNode; template: InvocationTemplate }) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const status = getNodeUpdateStatus(node, template);
  // The button leaves once the node is current; keyboard focus steps to the inspector's active tab first.
  const onUpdate = useCallback(
    (event: React.MouseEvent<HTMLButtonElement>) => {
      event.currentTarget
        .closest('[data-node-inspector]')
        ?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')
        ?.focus();
      editGraph({ nodeIds: [node.id], templates: { [template.type]: template }, type: 'updateNodes' });
    },
    [editGraph, node.id, template]
  );

  if (status === 'current') {
    return null;
  }

  const versions = { from: node.data.version, to: template.version };

  return (
    <HStack align="start" gap="2">
      {/* Aligned with the detail values: an empty label cell the width of the label column. */}
      <Box flexShrink={0} minW="16" />
      {status === 'updatable' ? (
        <Button size="sm" variant="outline" onClick={onUpdate}>
          {t('nodes.updateNodeTo', { version: template.version })}
        </Button>
      ) : (
        <Text color="fg.warning" fontSize="xs">
          {status === 'newer'
            ? t('nodes.nodeNewerThanBackend', versions)
            : t('nodes.nodeVersionIncompatible', versions)}
        </Text>
      )}
    </HStack>
  );
};

const DetailsTab = ({ node, template }: { node: WorkflowInvocationNode; template: InvocationTemplate | undefined }) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const onNotesChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) =>
      editGraph({ nodeId: node.id, notes: event.currentTarget.value, type: 'setNodeNotes' }),
    [editGraph, node.id]
  );

  return (
    <Stack gap="2">
      <DetailRow
        label={t('widgets.workflow.title')}
        value={`${node.data.label || template?.title || node.data.type}${getBatchGroupSuffix(node, t)}`}
      />
      <DetailRow label={t('widgets.workflow.type')} value={node.data.type} />
      <DetailRow label={t('widgets.workflow.version')} value={node.data.version} />
      {template ? <NodeUpdateRow node={node} template={template} /> : null}
      {template ? <DetailRow label={t('widgets.workflow.class')} value={template.classification} /> : null}
      {template ? <DetailRow label={t('widgets.workflow.pack')} value={template.nodePack} /> : null}
      {template?.description ? <DetailRow label={t('widgets.workflow.about')} value={template.description} /> : null}
      <Stack gap="1">
        <Text color="fg.subtle" fontSize="xs">
          {t('widgets.workflow.notes')}
        </Text>
        <ResizableTextarea
          aria-label={t('widgets.workflow.nodeNotes')}
          defaultHeightPx={NOTES_HEIGHT_PX}
          fontSize="xs"
          minHeightPx={NOTES_HEIGHT_PX}
          placeholder={t('widgets.workflow.nodeNotesPlaceholder')}
          resizeHandleAriaLabel={t('widgets.workflow.resizeNotes')}
          value={node.data.notes}
          onChange={onNotesChange}
        />
      </Stack>
    </Stack>
  );
};

const OutputImage = ({ imageName }: { imageName: string }) => {
  const { t } = useTranslation();
  const { findInGallery } = useWorkflowUi();
  const onFind = useCallback(() => findInGallery({ kind: 'image', name: imageName }), [findInGallery, imageName]);
  const onContextMenu = useGalleryItemContextMenu({ kind: 'image', name: imageName });

  return (
    <Box className="group" position="relative" onContextMenu={onContextMenu}>
      <Image
        alt={t('widgets.workflow.outputImage')}
        bg="bg.muted"
        h="10rem"
        objectFit="contain"
        rounded="sm"
        src={galleryImageUrls.thumbnail(imageName)}
        w="full"
      />
      <FindInGalleryThumbnailButton name={imageName} onFind={onFind} />
    </Box>
  );
};

const OutputsTab = ({ nodeId, template }: { nodeId: string; template: InvocationTemplate | undefined }) => {
  const { t } = useTranslation();
  const execution = useWorkflowNodeExecutionState(nodeId);
  const outputs = template ? Object.values(template.outputs) : [];

  if (!execution) {
    return (
      <Stack gap="2">
        <Text color="fg.subtle" fontSize="xs">
          {t('widgets.workflow.noRunRecorded')}
        </Text>
        {outputs.length > 0 ? (
          <Stack gap="1">
            <Text color="fg.subtle" fontSize="xs">
              {t('widgets.workflow.declaredOutputs')}
            </Text>
            {outputs.map((output) => (
              <DetailRow key={output.name} label={output.title} value={output.type.name} />
            ))}
          </Stack>
        ) : null}
      </Stack>
    );
  }

  // The store keeps the previous run's result while a node runs or fails; showing it under a "Running…" or "Failed"
  // line would pass it off as this run's.
  const hasResult =
    execution.status === 'completed' && execution.latestOutput !== null && execution.latestOutput !== undefined;

  return (
    <Stack gap="2">
      <DetailRow
        label={t('widgets.workflow.status')}
        value={
          execution.status === 'failed' && execution.error
            ? `${t('widgets.workflow.runStatus.failed')} — ${execution.error}`
            : t(`widgets.workflow.runStatus.${execution.status}`)
        }
      />
      {execution.status === 'completed' && execution.outputImageName ? (
        <OutputImage imageName={execution.outputImageName} />
      ) : null}
      {hasResult ? (
        <>
          {outputs.map((output) => (
            <DetailRow
              key={output.name}
              label={output.title}
              value={formatOutputFieldValue(execution.latestOutput, output.name)?.full ?? '—'}
            />
          ))}
          <JsonBlock label={t('widgets.workflow.latestOutput')} value={execution.latestOutput} />
        </>
      ) : null}
    </Stack>
  );
};

const InspectorBody = ({ node, tab }: { node: WorkflowNode; tab: InspectorTab }) => {
  const { t } = useTranslation();
  const templates = useInvocationTemplatesSelector((snapshot) => snapshot.templates);

  if (node.type === 'notes' || node.type === 'current_image' || node.type === 'connector') {
    const typeLabel =
      node.type === 'notes'
        ? t('widgets.workflow.notesNode')
        : node.type === 'current_image'
          ? t('widgets.workflow.currentImageNode')
          : t('widgets.workflow.connectorNode');

    return tab === 'data' ? (
      <JsonBlock label={t('widgets.workflow.nodeData')} value={node.data} />
    ) : (
      <DetailRow label={t('widgets.workflow.type')} value={typeLabel} />
    );
  }

  const template = templates[node.data.type];

  switch (tab) {
    case 'details':
      return <DetailsTab node={node} template={template} />;
    case 'outputs':
      return <OutputsTab nodeId={node.id} template={template} />;
    case 'data':
      return <JsonBlock label={t('widgets.workflow.nodeData')} value={node.data} />;
    case 'template':
      return template ? (
        <JsonBlock label={t('widgets.workflow.nodeTemplate')} value={template} />
      ) : (
        <Text color="fg.subtle" fontSize="xs">
          {t('widgets.workflow.noTemplateKnown', { type: node.data.type })}
        </Text>
      );
  }
};

export const NodeInspector = ({ projectGraph }: { projectGraph: ProjectGraphState }) => {
  const { t } = useTranslation();
  const workflowWidgetValues = useWorkflowProjectSelector((project) => project.workflowValues);
  const { widgets } = useWorkflowHostCommands();
  const selectedNodeIds = workflowSelectionStore.useSelector((snapshot) => snapshot.selectedNodeIds);
  const tab = getInspectorTab(workflowWidgetValues);
  const selectedNode = projectGraph.nodes.find((node) => node.id === selectedNodeIds[0]);
  const onSelectTab = useCallback(
    (inspectorTab: InspectorTab) => widgets.patchValues('workflow', { inspectorTab }),
    [widgets]
  );
  const tabsId = useId();
  const tabs = useMemo(
    () => INSPECTOR_TABS.map((id) => ({ id, label: t(`widgets.workflow.inspectorTabs.${id}`) })),
    [t]
  );

  return (
    <Flex data-node-inspector="" direction="column" h="full" minH="0">
      <HStack
        borderBottomWidth="1px"
        flexShrink={0}
        h={`${SEGMENT_TABS_HEIGHT_PX}px`}
        justify="space-between"
        pe="1.5"
        ps="3"
      >
        <Text color="fg.muted" fontSize="xs" fontWeight="600" minW="0" textTransform="uppercase" truncate>
          {t('widgets.workflow.nodeInspector')}
        </Text>
        <SegmentTabs
          activeId={tab}
          ariaLabel={t('widgets.workflow.nodeInspector')}
          idBase={tabsId}
          isCompact
          tabs={tabs}
          onSelect={onSelectTab}
        />
      </HStack>
      <Scrollable flex="1" label={t('widgets.workflow.selectedNodeInspector')} minH="0">
        <Stack aria-labelledby={segmentTabsTabId(tabsId, tab)} id={segmentTabsPanelId(tabsId)} p="3" role="tabpanel">
          {selectedNode ? (
            <InspectorBody node={selectedNode} tab={tab} />
          ) : (
            <Text color="fg.subtle" fontSize="xs">
              {t('widgets.workflow.selectNodeToInspect')}
            </Text>
          )}
        </Stack>
      </Scrollable>
    </Flex>
  );
};
