import type { NodeProps } from '@xyflow/react';

import { Box, Input, Text } from '@chakra-ui/react';
import { getWorkflowNodeChromeProps, useIsWorkflowImageExport } from '@features/workflow/ui/nodeChrome';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { ResizableTextarea } from '@platform/ui/ResizableTextarea';
import { memo, useCallback, type ChangeEvent } from 'react';
import { useTranslation } from 'react-i18next';

import type { NotesFlowNode as NotesFlowNodeType } from './flowAdapters';

const NOTE_HEIGHT_PX = 80;

const NotesSnapshotNode = ({ data }: NodeProps<NotesFlowNodeType>) => {
  const node = data.documentNode;

  return (
    <Box
      bg="bg.subtle"
      data-workflow-export-static-node-content="true"
      data-workflow-node-shell="true"
      p="2"
      rounded="lg"
      w="16rem"
      {...getWorkflowNodeChromeProps({ selected: false })}
    >
      <MiddleTruncate
        data-workflow-export-node-title="true"
        fontSize="xs"
        fontWeight="700"
        mb="1.5"
        text={node.data.label}
      />
      {node.data.notes ? (
        <Text fontSize="xs" overflowWrap="anywhere" whiteSpace="pre-wrap">
          {node.data.notes}
        </Text>
      ) : null}
    </Box>
  );
};

const NotesEditorNode = ({ data, selected }: NodeProps<NotesFlowNodeType>) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const node = data.documentNode;
  const onLabelChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) =>
      editGraph({ label: event.currentTarget.value, nodeId: node.id, type: 'setNodeLabel' }),
    [editGraph, node.id]
  );
  const onNotesChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) =>
      editGraph({ nodeId: node.id, notes: event.currentTarget.value, type: 'setNodeNotes' }),
    [editGraph, node.id]
  );

  return (
    <Box
      bg="bg.subtle"
      data-is-selected={selected}
      data-workflow-node-shell="true"
      p="2"
      rounded="lg"
      w="16rem"
      {...getWorkflowNodeChromeProps({ selected })}
    >
      <Input
        aria-label={t('widgets.workflow.noteTitle')}
        className="nodrag"
        fontWeight="700"
        mb="1.5"
        value={node.data.label}
        variant="flushed"
        onChange={onLabelChange}
      />
      <ResizableTextarea
        aria-label={t('widgets.workflow.noteText')}
        className="nodrag nowheel"
        defaultHeightPx={NOTE_HEIGHT_PX}
        fontSize="xs"
        minHeightPx={NOTE_HEIGHT_PX}
        placeholder={t('widgets.workflow.noteTextPlaceholder')}
        resizeHandleAriaLabel={t('widgets.workflow.resizeNotes')}
        value={node.data.notes}
        onChange={onNotesChange}
      />
    </Box>
  );
};

const NotesFlowNodeComponent = (props: NodeProps<NotesFlowNodeType>) => {
  const isWorkflowImageExport = useIsWorkflowImageExport();

  return isWorkflowImageExport ? <NotesSnapshotNode {...props} /> : <NotesEditorNode {...props} />;
};

export const NotesFlowNode = memo(NotesFlowNodeComponent);
